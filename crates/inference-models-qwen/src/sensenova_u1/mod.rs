//! SenseNova U1 (`NEOChatModel`): ViT-free native multimodal model (understanding branch).
//!
//! Replaces the ViT with a patch embedding, GELU, and 2x2 convolutional downsample straight
//! into a Qwen3-shaped text decoder with three-axis RoPE (temporal `rope_theta` + spatial
//! `rope_theta_hw`) and split temporal/spatial Q/K RMSNorm. Generation `_mot_gen` weights
//! are dropped.

use std::any::Any;
use std::sync::Arc;

use inference_quant::{QuantMethod, QuantizedConfig, ShardedVarBuilder, linear_no_bias};
use inference_tensor::{
    DType, Device, Module, Result, Tensor,
    nn::{Conv2d, Conv2dConfig, Embedding},
};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, Sdpa, SdpaParams},
    device_map::DeviceMapper,
    kv_cache::{EitherCache, NormalCache},
    layers::{Activation, RmsNorm, RotaryEmbedding, conv2d},
    model::{
        BlockDiffusionMixin, IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata,
    },
    paged_attention::{AttentionImplementation, KvCacheLayout, ModelConfigMetadata},
    serde_default_fn,
    speculative::SpeculativeTargetMixin,
};

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f32, default_rope_theta, 1_000_000.0);
serde_default_fn!(f32, default_rope_theta_hw, 10_000.0);
serde_default_fn!(usize, default_max_pos, 8192);
serde_default_fn!(usize, default_patch_size, 14);
serde_default_fn!(usize, default_channels, 3);
serde_default_fn!(bool, default_false, false);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct SenseNovaVisionConfig {
    pub hidden_size: usize,
    #[serde(default = "default_channels")]
    pub in_channels: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct SenseNovaU1Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_rope_theta_hw")]
    pub rope_theta_hw: f32,
    #[serde(default)]
    pub hidden_act: Activation,
    #[serde(default = "default_false")]
    pub tie_word_embeddings: bool,
    pub vision_config: SenseNovaVisionConfig,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl SenseNovaU1Config {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }
}

struct NeoPatchEncoder {
    patch_embed: Conv2d,
    downsample: Conv2d,
}

impl NeoPatchEncoder {
    fn load(
        v_cfg: &SenseNovaVisionConfig,
        text_hidden: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let patch_embed = conv2d(
            v_cfg.in_channels,
            v_cfg.hidden_size,
            v_cfg.patch_size,
            Conv2dConfig {
                stride: v_cfg.patch_size,
                ..Default::default()
            },
            vb.pp("patch_embed"),
        )?;
        let downsample = conv2d(
            v_cfg.hidden_size,
            text_hidden,
            2,
            Conv2dConfig {
                stride: 2,
                ..Default::default()
            },
            vb.pp("downsample"),
        )?;
        Ok(Self {
            patch_embed,
            downsample,
        })
    }

    fn forward(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let h = Activation::Gelu.forward(&self.patch_embed.forward(pixel_values)?)?;
        let d = self.downsample.forward(&h)?;
        d.flatten_from(2)?.transpose(1, 2)
    }
}

struct SenseNovaLayer {
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
    rope_t: Arc<RotaryEmbedding>,
    rope_hw: Arc<RotaryEmbedding>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sdpa_params: SdpaParams,
    act: Activation,
}

impl SenseNovaLayer {
    #[allow(clippy::cast_precision_loss)]
    fn load(
        cfg: &SenseNovaU1Config,
        vb: ShardedVarBuilder,
        rope_t: Arc<RotaryEmbedding>,
        rope_hw: Arc<RotaryEmbedding>,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let head_dim = cfg.head_dim();
        let kv_heads = cfg.kv_heads();
        let kv_dim = kv_heads * head_dim;
        let qcfg = &cfg.quantization_config;
        let attn = vb.pp("self_attn");
        let mlp = vb.pp("mlp");
        Ok(Self {
            input_layernorm: RmsNorm::new(h, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
            post_attention_layernorm: RmsNorm::new(
                h,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            q_proj: linear_no_bias(
                h,
                cfg.num_attention_heads * head_dim,
                qcfg,
                attn.pp("q_proj"),
            )?,
            k_proj: linear_no_bias(h, kv_dim, qcfg, attn.pp("k_proj"))?,
            v_proj: linear_no_bias(h, kv_dim, qcfg, attn.pp("v_proj"))?,
            o_proj: linear_no_bias(
                cfg.num_attention_heads * head_dim,
                h,
                qcfg,
                attn.pp("o_proj"),
            )?,
            q_norm: RmsNorm::new(head_dim, cfg.rms_norm_eps, attn.pp("q_norm"))?,
            k_norm: RmsNorm::new(head_dim, cfg.rms_norm_eps, attn.pp("k_norm"))?,
            gate_proj: linear_no_bias(h, cfg.intermediate_size, qcfg, mlp.pp("gate_proj"))?,
            up_proj: linear_no_bias(h, cfg.intermediate_size, qcfg, mlp.pp("up_proj"))?,
            down_proj: linear_no_bias(cfg.intermediate_size, h, qcfg, mlp.pp("down_proj"))?,
            rope_t,
            rope_hw,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: kv_heads,
            head_dim,
            sdpa_params: SdpaParams {
                n_kv_groups: cfg.num_attention_heads / kv_heads,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            },
            act: cfg.hidden_act,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        kv_cache: &mut crate::kv_cache::KvCache,
        ctx: &ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let (bs, seq_len, _) = xs.dims3()?;
        let h = self.input_layernorm.forward(xs)?;
        let q = self
            .q_proj
            .forward(&h)?
            .reshape((bs, seq_len, self.num_heads, self.head_dim))?;
        let k =
            self.k_proj
                .forward(&h)?
                .reshape((bs, seq_len, self.num_kv_heads, self.head_dim))?;
        let v = self
            .v_proj
            .forward(&h)?
            .reshape((bs, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let q = self.q_norm.forward(&q)?.transpose(1, 2)?;
        let k = self.k_norm.forward(&k)?.transpose(1, 2)?;

        let half = self.head_dim / 2;
        let offset = ctx.seqlen_offsets()[0];
        #[allow(clippy::cast_possible_truncation)]
        let positions = Tensor::arange(offset as u32, (offset + seq_len) as u32, xs.device())?
            .unsqueeze(0)?
            .expand((bs, seq_len))?
            .to_dtype(DType::U32)?;
        let (qt, kt) =
            self.rope_t
                .forward(&q.narrow(3, 0, half)?, &k.narrow(3, 0, half)?, &positions)?;
        let (qhw, khw) = self.rope_hw.forward(
            &q.narrow(3, half, half)?,
            &k.narrow(3, half, half)?,
            &positions,
        )?;
        let q = Tensor::cat(&[&qt, &qhw], 3)?;
        let k = Tensor::cat(&[&kt, &khw], 3)?;
        let (k, v) = kv_cache.append(&k.contiguous()?, &v.contiguous()?)?;
        let attn = Sdpa.run_attention(
            &q,
            &k,
            &v,
            &AttentionMask::CausalFlash,
            Some(ctx.flash_params()),
            &self.sdpa_params,
        )?;
        let attn = attn.transpose(1, 2)?.contiguous()?.reshape((
            bs,
            seq_len,
            self.num_heads * self.head_dim,
        ))?;
        let xs = (xs + self.o_proj.forward(&attn)?)?;

        let h = self.post_attention_layernorm.forward(&xs)?;
        let gate = self.act.forward(&self.gate_proj.forward(&h)?)?;
        let up = self.up_proj.forward(&h)?;
        xs + self.down_proj.forward(&(gate * up)?)?
    }
}

pub struct SenseNovaU1Model {
    vision: NeoPatchEncoder,
    embed_tokens: Embedding,
    layers: Vec<SenseNovaLayer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    meta: ModelConfigMetadata,
    _mapper: Box<dyn DeviceMapper + Send + Sync>,
}

impl SenseNovaU1Model {
    pub fn new(
        cfg: &SenseNovaU1Config,
        vb: ShardedVarBuilder,
        _is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let device = normal_loading_metadata.real_device;
        let vision = NeoPatchEncoder::load(&cfg.vision_config, cfg.hidden_size, vb.pp("vision"))?;
        let m = vb.pp("model");
        let emb_w = m
            .pp("embed_tokens")
            .get((cfg.vocab_size, cfg.hidden_size), "weight")?;
        let dtype = emb_w.dtype();
        let embed_tokens = Embedding::new(emb_w.clone(), cfg.hidden_size);
        let half = cfg.head_dim() / 2;
        let rope_t = Arc::new(RotaryEmbedding::new(
            cfg.rope_theta,
            half,
            cfg.max_position_embeddings,
            &device,
            true,
            dtype,
        )?);
        let rope_hw = Arc::new(RotaryEmbedding::new(
            cfg.rope_theta_hw,
            half,
            cfg.max_position_embeddings,
            &device,
            true,
            dtype,
        )?);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(SenseNovaLayer::load(
                cfg,
                m.pp("layers").pp(i),
                rope_t.clone(),
                rope_hw.clone(),
            )?);
        }
        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, m.pp("norm"))?;
        let lm_head: Arc<dyn QuantMethod> = if cfg.tie_word_embeddings {
            Arc::new(inference_quant::UnquantLinear::new(
                inference_quant::QuantMethodConfig::Unquantized(inference_tensor::nn::Linear::new(
                    emb_w, None,
                )),
            )?)
        } else {
            linear_no_bias(
                cfg.hidden_size,
                cfg.vocab_size,
                &cfg.quantization_config,
                vb.pp("lm_head"),
            )?
        };
        let meta = ModelConfigMetadata {
            max_seq_len: cfg.max_position_embeddings,
            num_layers: cfg.num_hidden_layers,
            hidden_size: cfg.hidden_size,
            num_kv_heads: cfg.kv_heads(),
            num_attn_heads: cfg.num_attention_heads,
            sliding_window: None,
            k_head_dim: cfg.head_dim(),
            v_head_dim: cfg.head_dim(),
            kv_cache_layout: KvCacheLayout::Standard,
        };
        Ok(Self {
            vision,
            embed_tokens,
            layers,
            norm,
            lm_head,
            device,
            cache: EitherCache::Normal(NormalCache::new(
                cfg.num_hidden_layers,
                cfg.max_position_embeddings,
            )),
            max_seq_len: cfg.max_position_embeddings,
            meta,
            _mapper: normal_loading_metadata.mapper,
        })
    }

    pub fn encode_images(&self, pixel_values: &Tensor) -> Result<Tensor> {
        self.vision.forward(pixel_values)
    }
}

impl IsqModel for SenseNovaU1Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
}

impl AnyMoeBaseModelMixin for SenseNovaU1Model {}

impl SpeculativeTargetMixin for SenseNovaU1Model {}

impl BlockDiffusionMixin for SenseNovaU1Model {}

impl MultimodalModel for SenseNovaU1Model {
    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        _model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut xs = if let Some(pv) = pixel_values {
            let img = self.encode_images(&pv)?;
            let txt = self.embed_tokens.forward(input_ids)?;
            Tensor::cat(&[&img, &txt], 1)?
        } else {
            self.embed_tokens.forward(input_ids)?
        };
        let cache = &mut self.cache.normal().0;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(&xs, &mut cache[i], ctx)?;
        }
        let h = self.norm.forward(&xs)?;
        let h = ctx.logits(&h)?;
        self.lm_head.forward(&h)
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn cache(&self) -> &EitherCache {
        &self.cache
    }

    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    fn config(&self) -> &ModelConfigMetadata {
        &self.meta
    }

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(())
    }
}

//! CogVLM (`CogVLMForCausalLM` / CogVLM2-Llama3): Llama decoder with per-layer
//! visual experts (separate QKV/O and gate/up/down for image positions) paired
//! with an EVA-CLIP-style vision encoder, GLU projector, and BOI/EOI embeddings.

use std::any::Any;
use std::sync::Arc;

use inference_quant::{QuantMethod, QuantizedConfig, ShardedVarBuilder, linear_no_bias};
use inference_tensor::{
    DType, Device, Module, Result, Tensor,
    nn::{Conv2d, Conv2dConfig, Embedding, LayerNorm, Linear},
};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, Sdpa, SdpaParams},
    device_map::DeviceMapper,
    kv_cache::{EitherCache, NormalCache},
    layers::{Activation, RmsNorm, RotaryEmbedding, conv2d, layer_norm, linear},
    model::{
        BlockDiffusionMixin, IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata,
    },
    paged_attention::{AttentionImplementation, KvCacheLayout, ModelConfigMetadata},
    serde_default_fn,
    speculative::SpeculativeTargetMixin,
};

serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(f32, default_rope_theta, 10_000.0);
serde_default_fn!(usize, default_max_pos, 4096);
serde_default_fn!(usize, default_patch_size, 14);
serde_default_fn!(usize, default_channels, 3);
serde_default_fn!(bool, default_false, false);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct CogVlmVisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "default_channels")]
    pub in_channels: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    pub image_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub layer_norm_eps: f64,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct CogVlmConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub hidden_act: Activation,
    #[serde(default = "default_false")]
    pub tie_word_embeddings: bool,
    pub vision_config: CogVlmVisionConfig,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl CogVlmConfig {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}

struct EvaClipLayer {
    ln1: LayerNorm,
    ln2: LayerNorm,
    qkv: Linear,
    proj: Linear,
    fc1: Linear,
    fc2: Linear,
    num_heads: usize,
    head_dim: usize,
    sdpa_params: SdpaParams,
}

impl EvaClipLayer {
    #[allow(clippy::cast_precision_loss)]
    fn load(cfg: &CogVlmVisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let head_dim = h / cfg.num_attention_heads;
        Ok(Self {
            ln1: layer_norm(h, cfg.layer_norm_eps, vb.pp("input_layernorm"))?,
            ln2: layer_norm(h, cfg.layer_norm_eps, vb.pp("post_attention_layernorm"))?,
            qkv: linear(h, 3 * h, vb.pp("self_attn").pp("query_key_value"))?,
            proj: linear(h, h, vb.pp("self_attn").pp("dense"))?,
            fc1: linear(h, cfg.intermediate_size, vb.pp("mlp").pp("fc1"))?,
            fc2: linear(cfg.intermediate_size, h, vb.pp("mlp").pp("fc2"))?,
            num_heads: cfg.num_attention_heads,
            head_dim,
            sdpa_params: SdpaParams {
                n_kv_groups: 1,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            },
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (bs, seq_len, h) = xs.dims3()?;
        let qkv = self
            .qkv
            .forward(xs)?
            .reshape((bs, seq_len, 3, self.num_heads, self.head_dim))?;
        let q = qkv.narrow(2, 0, 1)?.squeeze(2)?.transpose(1, 2)?;
        let k = qkv.narrow(2, 1, 1)?.squeeze(2)?.transpose(1, 2)?;
        let v = qkv.narrow(2, 2, 1)?.squeeze(2)?.transpose(1, 2)?;
        let flash = crate::attention::FlashParams::empty(false);
        let attn = Sdpa.run_attention(
            &q,
            &k,
            &v,
            &AttentionMask::None,
            Some(&flash),
            &self.sdpa_params,
        )?;
        let attn = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape((bs, seq_len, h))?;
        let attn = self.proj.forward(&attn)?;
        let xs = (xs + self.ln1.forward(&attn)?)?;
        let mlp = self
            .fc2
            .forward(&Activation::Gelu.forward(&self.fc1.forward(&xs)?)?)?;
        xs + self.ln2.forward(&mlp)?
    }
}

struct EvaClipEncoder {
    patch_proj: Conv2d,
    cls_embedding: Tensor,
    pos_embedding: Tensor,
    layers: Vec<EvaClipLayer>,
}

impl EvaClipEncoder {
    fn load(cfg: &CogVlmVisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let emb = vb.pp("embeddings");
        let patch_proj = conv2d(
            cfg.in_channels,
            cfg.hidden_size,
            cfg.patch_size,
            Conv2dConfig {
                stride: cfg.patch_size,
                ..Default::default()
            },
            emb.pp("patch_embedding"),
        )?;
        let n_patches = (cfg.image_size / cfg.patch_size).pow(2);
        let cls_embedding = emb.get((1, 1, cfg.hidden_size), "cls_embedding")?;
        let pos_embedding = emb.get((1, n_patches + 1, cfg.hidden_size), "position_embedding")?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(EvaClipLayer::load(
                cfg,
                vb.pp("transformer").pp("layers").pp(i),
            )?);
        }
        Ok(Self {
            patch_proj,
            cls_embedding,
            pos_embedding,
            layers,
        })
    }

    fn forward(&self, pixel_values: &Tensor) -> Result<Tensor> {
        let bs = pixel_values.dim(0)?;
        let patches = self
            .patch_proj
            .forward(pixel_values)?
            .flatten_from(2)?
            .transpose(1, 2)?;
        let cls = self.cls_embedding.broadcast_as((bs, 1, patches.dim(2)?))?;
        let mut xs = (Tensor::cat(&[&cls, &patches], 1)? + &self.pos_embedding)?;
        for layer in &self.layers {
            xs = layer.forward(&xs)?;
        }
        xs.narrow(1, 1, xs.dim(1)? - 1)
    }
}

struct GluProjector {
    linear_proj: Linear,
    norm1: LayerNorm,
    dense_h_to_4h: Linear,
    gate_proj: Linear,
    dense_4h_to_h: Linear,
    boi: Tensor,
    eoi: Tensor,
}

impl GluProjector {
    fn load(
        v_hidden: usize,
        t_hidden: usize,
        t_inter: usize,
        vision_vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let vb = vision_vb.pp("linear_proj");
        Ok(Self {
            linear_proj: linear(v_hidden, t_hidden, vb.pp("linear_proj"))?,
            norm1: layer_norm(t_hidden, 1e-5, vb.pp("norm1"))?,
            dense_h_to_4h: linear_no_bias(t_hidden, t_inter, &None, vb.pp("dense_h_to_4h"))?
                .to_linear()?,
            gate_proj: linear_no_bias(t_hidden, t_inter, &None, vb.pp("gate_proj"))?.to_linear()?,
            dense_4h_to_h: linear_no_bias(t_inter, t_hidden, &None, vb.pp("dense_4h_to_h"))?
                .to_linear()?,
            boi: vision_vb
                .get((1, 1, t_hidden), "boi")
                .or_else(|_| vb.get((1, 1, t_hidden), "boi"))?,
            eoi: vision_vb
                .get((1, 1, t_hidden), "eoi")
                .or_else(|_| vb.get((1, 1, t_hidden), "eoi"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let bs = xs.dim(0)?;
        let h = self.norm1.forward(&self.linear_proj.forward(xs)?)?;
        let h = Activation::Gelu.forward(&h)?;
        let gate = Activation::Silu.forward(&self.gate_proj.forward(&h)?)?;
        let up = self.dense_h_to_4h.forward(&h)?;
        let out = self.dense_4h_to_h.forward(&(gate * up)?)?;
        let boi = self.boi.broadcast_as((bs, 1, out.dim(2)?))?;
        let eoi = self.eoi.broadcast_as((bs, 1, out.dim(2)?))?;
        Tensor::cat(&[&boi, &out, &eoi], 1)
    }
}

trait ToLinear {
    fn to_linear(&self) -> Result<Linear>;
}

impl ToLinear for Arc<dyn QuantMethod> {
    fn to_linear(&self) -> Result<Linear> {
        let w = self.dequantize_w()?;
        Ok(Linear::new(w, None))
    }
}

struct CogVlmExpertProj {
    qkv: Arc<dyn QuantMethod>,
    o: Arc<dyn QuantMethod>,
    gate: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
}

struct CogVlmLayer {
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    lang: CogVlmExpertProj,
    vision: CogVlmExpertProj,
    rotary_emb: Arc<RotaryEmbedding>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sdpa_params: SdpaParams,
    act: Activation,
}

impl CogVlmLayer {
    #[allow(clippy::cast_precision_loss)]
    fn load(
        cfg: &CogVlmConfig,
        vb: ShardedVarBuilder,
        rotary_emb: Arc<RotaryEmbedding>,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let kv_dim = cfg.kv_heads() * cfg.head_dim();
        let qkv_out = h + 2 * kv_dim;
        let qcfg = &cfg.quantization_config;
        let attn = vb.pp("self_attn");
        let mlp = vb.pp("mlp");
        let lang = CogVlmExpertProj {
            qkv: linear_no_bias(h, qkv_out, qcfg, attn.pp("language_expert_query_key_value"))?,
            o: linear_no_bias(h, h, qcfg, attn.pp("language_expert_dense"))?,
            gate: linear_no_bias(
                h,
                cfg.intermediate_size,
                qcfg,
                mlp.pp("language_mlp").pp("gate_proj"),
            )?,
            up: linear_no_bias(
                h,
                cfg.intermediate_size,
                qcfg,
                mlp.pp("language_mlp").pp("up_proj"),
            )?,
            down: linear_no_bias(
                cfg.intermediate_size,
                h,
                qcfg,
                mlp.pp("language_mlp").pp("down_proj"),
            )?,
        };
        let vis_qkv_vb = attn.pp("vision_expert_query_key_value");
        let vis_qkv_bias = vis_qkv_vb.contains_tensor("bias");
        let vision = CogVlmExpertProj {
            qkv: inference_quant::linear_b(h, qkv_out, vis_qkv_bias, qcfg, vis_qkv_vb)?,
            o: linear_no_bias(h, h, qcfg, attn.pp("vision_expert_dense"))?,
            gate: linear_no_bias(
                h,
                cfg.intermediate_size,
                qcfg,
                mlp.pp("vision_mlp").pp("gate_proj"),
            )?,
            up: linear_no_bias(
                h,
                cfg.intermediate_size,
                qcfg,
                mlp.pp("vision_mlp").pp("up_proj"),
            )?,
            down: linear_no_bias(
                cfg.intermediate_size,
                h,
                qcfg,
                mlp.pp("vision_mlp").pp("down_proj"),
            )?,
        };
        Ok(Self {
            input_layernorm: RmsNorm::new(h, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
            post_attention_layernorm: RmsNorm::new(
                h,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            lang,
            vision,
            rotary_emb,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.kv_heads(),
            head_dim: cfg.head_dim(),
            sdpa_params: SdpaParams {
                n_kv_groups: cfg.num_attention_heads / cfg.kv_heads(),
                softcap: None,
                softmax_scale: 1.0 / (cfg.head_dim() as f32).sqrt(),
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
        use_vision: bool,
        kv_cache: &mut crate::kv_cache::KvCache,
        ctx: &ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let expert = if use_vision { &self.vision } else { &self.lang };
        let (bs, seq_len, h_dim) = xs.dims3()?;
        let h = self.input_layernorm.forward(xs)?;
        let qkv = expert.qkv.forward(&h)?;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let q = qkv
            .narrow(2, 0, h_dim)?
            .reshape((bs, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = qkv
            .narrow(2, h_dim, kv_dim)?
            .reshape((bs, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = qkv
            .narrow(2, h_dim + kv_dim, kv_dim)?
            .reshape((bs, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        let offset = ctx.seqlen_offsets()[0];
        #[allow(clippy::cast_possible_truncation)]
        let positions = Tensor::arange(offset as u32, (offset + seq_len) as u32, xs.device())?
            .unsqueeze(0)?
            .expand((bs, seq_len))?
            .to_dtype(DType::U32)?;
        let (q, k) = self.rotary_emb.forward(&q, &k, &positions)?;
        let (k, v) = kv_cache.append(&k.contiguous()?, &v.contiguous()?)?;
        let attn = Sdpa.run_attention(
            &q,
            &k,
            &v,
            &AttentionMask::CausalFlash,
            Some(ctx.flash_params()),
            &self.sdpa_params,
        )?;
        let attn = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape((bs, seq_len, h_dim))?;
        let xs = (xs + expert.o.forward(&attn)?)?;

        let h = self.post_attention_layernorm.forward(&xs)?;
        let gate = self.act.forward(&expert.gate.forward(&h)?)?;
        let up = expert.up.forward(&h)?;
        xs + expert.down.forward(&(gate * up)?)?
    }
}

pub struct CogVlmModel {
    vision: EvaClipEncoder,
    linear_proj: GluProjector,
    embed_tokens: Embedding,
    layers: Vec<CogVlmLayer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    meta: ModelConfigMetadata,
    _mapper: Box<dyn DeviceMapper + Send + Sync>,
}

impl CogVlmModel {
    pub fn new(
        cfg: &CogVlmConfig,
        vb: ShardedVarBuilder,
        _is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let device = normal_loading_metadata.real_device;
        let m = vb.pp("model");
        let vision = EvaClipEncoder::load(&cfg.vision_config, m.pp("vision").pp("model"))?;
        let linear_proj = GluProjector::load(
            cfg.vision_config.hidden_size,
            cfg.hidden_size,
            cfg.intermediate_size,
            m.pp("vision"),
        )?;
        let emb_w = m
            .pp("embed_tokens")
            .get((cfg.vocab_size, cfg.hidden_size), "weight")?;
        let dtype = emb_w.dtype();
        let embed_tokens = Embedding::new(emb_w.clone(), cfg.hidden_size);
        let rotary_emb = Arc::new(RotaryEmbedding::new(
            cfg.rope_theta,
            cfg.head_dim(),
            cfg.max_position_embeddings,
            &device,
            true,
            dtype,
        )?);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(CogVlmLayer::load(
                cfg,
                m.pp("layers").pp(i),
                rotary_emb.clone(),
            )?);
        }
        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, m.pp("norm"))?;
        let lm_head: Arc<dyn QuantMethod> = if cfg.tie_word_embeddings {
            Arc::new(inference_quant::UnquantLinear::new(
                inference_quant::QuantMethodConfig::Unquantized(Linear::new(emb_w, None)),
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
            linear_proj,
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
        let feats = self.vision.forward(pixel_values)?;
        self.linear_proj.forward(&feats)
    }
}

impl IsqModel for CogVlmModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
}

impl AnyMoeBaseModelMixin for CogVlmModel {}

impl SpeculativeTargetMixin for CogVlmModel {}

impl BlockDiffusionMixin for CogVlmModel {}

impl MultimodalModel for CogVlmModel {
    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        _model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let (mut xs, use_vision) = if let Some(pv) = pixel_values {
            let img = self.encode_images(&pv)?;
            let txt = self.embed_tokens.forward(input_ids)?;
            (Tensor::cat(&[&img, &txt], 1)?, true)
        } else {
            (self.embed_tokens.forward(input_ids)?, false)
        };
        let cache = &mut self.cache.normal().0;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(&xs, use_vision, &mut cache[i], ctx)?;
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

//! PLaMo 1 (`PlamoForCausalLM`): parallel attention and SwiGLU FFN off a single
//! pre-norm (Phi-2 style) with RoPE.

use std::sync::Arc;

use inference_quant::{QuantMethod, QuantizedConfig, ShardedVarBuilder, linear_no_bias};
use inference_tensor::{DType, Device, Module, Result, Tensor, nn::Embedding};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, Sdpa, SdpaParams},
    device_map::DeviceMapper,
    kv_cache::{EitherCache, NormalCache},
    layers::{RmsNorm, RotaryEmbedding},
    model::{IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    paged_attention::{AttentionImplementation, KvCacheLayout, ModelConfigMetadata},
    serde_default_fn,
    speculative::SpeculativeTargetMixin,
};

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f32, default_rope_theta, 10_000.0);
serde_default_fn!(usize, default_max_pos, 4096);
serde_default_fn!(bool, default_false, false);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct PlamoConfig {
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
    #[serde(default = "default_false")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl PlamoConfig {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }
}

struct PlamoLayer {
    norm: RmsNorm,
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
    rotary_emb: Arc<RotaryEmbedding>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sdpa_params: SdpaParams,
}

impl PlamoLayer {
    fn load(
        cfg: &PlamoConfig,
        vb: ShardedVarBuilder,
        rotary_emb: Arc<RotaryEmbedding>,
    ) -> Result<Self> {
        let q_dim = cfg.num_attention_heads * cfg.head_dim();
        let kv_dim = cfg.kv_heads() * cfg.head_dim();
        let attn_vb = vb.pp("self_attn");
        let mlp_vb = vb.pp("mlp");
        let qcfg = &cfg.quantization_config;
        Ok(Self {
            norm: RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))?,
            q_proj: linear_no_bias(cfg.hidden_size, q_dim, qcfg, attn_vb.pp("q_proj"))?,
            k_proj: linear_no_bias(cfg.hidden_size, kv_dim, qcfg, attn_vb.pp("k_proj"))?,
            v_proj: linear_no_bias(cfg.hidden_size, kv_dim, qcfg, attn_vb.pp("v_proj"))?,
            o_proj: linear_no_bias(q_dim, cfg.hidden_size, qcfg, attn_vb.pp("o_proj"))?,
            gate_proj: linear_no_bias(
                cfg.hidden_size,
                cfg.intermediate_size,
                qcfg,
                mlp_vb.pp("gate_proj"),
            )?,
            up_proj: linear_no_bias(
                cfg.hidden_size,
                cfg.intermediate_size,
                qcfg,
                mlp_vb.pp("up_proj"),
            )?,
            down_proj: linear_no_bias(
                cfg.intermediate_size,
                cfg.hidden_size,
                qcfg,
                mlp_vb.pp("down_proj"),
            )?,
            rotary_emb,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.kv_heads(),
            head_dim: cfg.head_dim(),
            sdpa_params: SdpaParams {
                n_kv_groups: cfg.num_attention_heads / cfg.kv_heads(),
                softcap: None,
                #[allow(clippy::cast_precision_loss)]
                softmax_scale: 1.0 / (cfg.head_dim() as f32).sqrt(),
                sliding_window: None,
                sinks: None,
                chunk: None,
            },
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        kv_cache: &mut crate::kv_cache::KvCache,
        ctx: &ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let (bs, seq_len, _) = xs.dims3()?;
        let normed = self.norm.forward(xs)?;

        let q = self
            .q_proj
            .forward(&normed)?
            .reshape((bs, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(&normed)?
            .reshape((bs, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(&normed)?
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
        let attn = attn.transpose(1, 2)?.contiguous()?.reshape((
            bs,
            seq_len,
            self.num_heads * self.head_dim,
        ))?;
        let attn_out = self.o_proj.forward(&attn)?;

        let g = self.gate_proj.forward(&normed)?.silu()?;
        let u = self.up_proj.forward(&normed)?;
        let mlp_out = self.down_proj.forward(&(g * u)?)?;

        xs + attn_out + mlp_out
    }
}

pub struct PlamoModel {
    embed_tokens: Embedding,
    layers: Vec<PlamoLayer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    kv_cache: EitherCache,
    device: Device,
    _mapper: Box<dyn DeviceMapper + Send + Sync>,
    max_seq_len: usize,
    model_config: ModelConfigMetadata,
}

impl PlamoModel {
    pub fn new(
        cfg: &PlamoConfig,
        vb: ShardedVarBuilder,
        _is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let model_vb = vb.pp("model");
        let emb_w = model_vb
            .pp("embed_tokens")
            .get((cfg.vocab_size, cfg.hidden_size), "weight")?;
        let dtype = emb_w.dtype();
        let embed_tokens = Embedding::new(emb_w.clone(), cfg.hidden_size);
        let rotary_emb = Arc::new(RotaryEmbedding::new(
            cfg.rope_theta,
            cfg.head_dim(),
            cfg.max_position_embeddings,
            &normal_loading_metadata.real_device,
            true,
            dtype,
        )?);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let layers_vb = model_vb.pp("layers");
        for i in 0..cfg.num_hidden_layers {
            layers.push(PlamoLayer::load(
                cfg,
                layers_vb.pp(i),
                Arc::clone(&rotary_emb),
            )?);
        }
        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, model_vb.pp("norm"))?;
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
        let model_config = ModelConfigMetadata {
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
            embed_tokens,
            layers,
            norm,
            lm_head,
            kv_cache: EitherCache::Normal(NormalCache::new(
                cfg.num_hidden_layers,
                cfg.max_position_embeddings,
            )),
            device: normal_loading_metadata.real_device,
            _mapper: normal_loading_metadata.mapper,
            max_seq_len: cfg.max_position_embeddings,
            model_config,
        })
    }
}

impl IsqModel for PlamoModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        vec![]
    }
}

impl NormalModel for PlamoModel {
    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let mut xs = self.embed_tokens.forward(input_ids)?;
        let cache = &mut self.kv_cache.normal().0;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(&xs, &mut cache[i], ctx)?;
        }
        let xs = self.norm.forward(&xs)?;
        let xs = ctx.logits(&xs)?;
        self.lm_head.forward(&xs)
    }

    fn cache(&self) -> &EitherCache {
        &self.kv_cache
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    fn config(&self) -> &ModelConfigMetadata {
        &self.model_config
    }
}

impl AnyMoeBaseModelMixin for PlamoModel {}
impl SpeculativeTargetMixin for PlamoModel {}

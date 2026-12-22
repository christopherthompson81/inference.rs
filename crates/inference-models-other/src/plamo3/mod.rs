//! PLaMo 3 (`Plamo3ForCausalLM`): fused QKV projection, per-head QK RMSNorm,
//! sandwich norms, fused gate/up SwiGLU, and interleaved sliding-window layers
//! with a dedicated local RoPE base (`local_rope_theta`).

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
serde_default_fn!(f32, default_rope_theta, 1_000_000.0);
serde_default_fn!(f32, default_local_rope_theta, 10_000.0);
serde_default_fn!(usize, default_max_pos, 32_768);
serde_default_fn!(bool, default_false, false);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Plamo3Config {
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
    #[serde(default = "default_local_rope_theta", alias = "rope_local_theta")]
    pub local_rope_theta: f32,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub sliding_window_pattern: Option<usize>,
    #[serde(default = "default_false")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl Plamo3Config {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn is_swa(&self, layer_idx: usize) -> bool {
        match (self.sliding_window, self.sliding_window_pattern) {
            (Some(_), Some(pat)) if pat > 0 => !(layer_idx + 1).is_multiple_of(pat),
            (Some(_), None) => true,
            _ => false,
        }
    }
}

struct Plamo3Layer {
    input_layernorm: RmsNorm,
    qkv_proj: Arc<dyn QuantMethod>,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    o_proj: Arc<dyn QuantMethod>,
    post_attention_layernorm: RmsNorm,
    pre_feedforward_layernorm: RmsNorm,
    gate_up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
    post_feedforward_layernorm: RmsNorm,
    rotary_emb: Arc<RotaryEmbedding>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    sdpa_params: SdpaParams,
}

impl Plamo3Layer {
    fn load(
        cfg: &Plamo3Config,
        layer_idx: usize,
        vb: ShardedVarBuilder,
        global_rope: Arc<RotaryEmbedding>,
        local_rope: Arc<RotaryEmbedding>,
    ) -> Result<Self> {
        let q_dim = cfg.num_attention_heads * cfg.head_dim();
        let kv_dim = cfg.kv_heads() * cfg.head_dim();
        let qcfg = &cfg.quantization_config;
        let attn_vb = vb.pp("self_attn");
        let mlp_vb = vb.pp("mlp");
        let is_swa = cfg.is_swa(layer_idx);
        Ok(Self {
            input_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            qkv_proj: linear_no_bias(
                cfg.hidden_size,
                q_dim + 2 * kv_dim,
                qcfg,
                attn_vb.pp("qkv_proj"),
            )?,
            q_norm: RmsNorm::new(cfg.head_dim(), cfg.rms_norm_eps, attn_vb.pp("q_norm"))?,
            k_norm: RmsNorm::new(cfg.head_dim(), cfg.rms_norm_eps, attn_vb.pp("k_norm"))?,
            o_proj: linear_no_bias(q_dim, cfg.hidden_size, qcfg, attn_vb.pp("o_proj"))?,
            post_attention_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            pre_feedforward_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("pre_feedforward_layernorm"),
            )?,
            gate_up_proj: linear_no_bias(
                cfg.hidden_size,
                cfg.intermediate_size * 2,
                qcfg,
                mlp_vb.pp("gate_up_proj"),
            )?,
            down_proj: linear_no_bias(
                cfg.intermediate_size,
                cfg.hidden_size,
                qcfg,
                mlp_vb.pp("down_proj"),
            )?,
            post_feedforward_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_feedforward_layernorm"),
            )?,
            rotary_emb: if is_swa { local_rope } else { global_rope },
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.kv_heads(),
            head_dim: cfg.head_dim(),
            intermediate_size: cfg.intermediate_size,
            sdpa_params: SdpaParams {
                n_kv_groups: cfg.num_attention_heads / cfg.kv_heads(),
                softcap: None,
                #[allow(clippy::cast_precision_loss)]
                softmax_scale: 1.0 / (cfg.head_dim() as f32).sqrt(),
                sliding_window: if is_swa { cfg.sliding_window } else { None },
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
        let h = self.input_layernorm.forward(xs)?;
        let qkv = self.qkv_proj.forward(&h)?;
        let q_dim = self.num_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let q = qkv
            .narrow(2, 0, q_dim)?
            .reshape((bs, seq_len, self.num_heads, self.head_dim))?;
        let k = qkv.narrow(2, q_dim, kv_dim)?.reshape((
            bs,
            seq_len,
            self.num_kv_heads,
            self.head_dim,
        ))?;
        let v = qkv
            .narrow(2, q_dim + kv_dim, kv_dim)?
            .reshape((bs, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        let q = self.q_norm.forward(&q)?.transpose(1, 2)?;
        let k = self.k_norm.forward(&k)?.transpose(1, 2)?;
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
            .reshape((bs, seq_len, q_dim))?;
        let attn = self.o_proj.forward(&attn)?;
        let xs = (xs + self.post_attention_layernorm.forward(&attn)?)?;

        let h = self.pre_feedforward_layernorm.forward(&xs)?;
        let gu = self.gate_up_proj.forward(&h)?;
        let g = gu.narrow(2, 0, self.intermediate_size)?.silu()?;
        let u = gu.narrow(2, self.intermediate_size, self.intermediate_size)?;
        let mlp = self.down_proj.forward(&(g * u)?)?;
        xs + self.post_feedforward_layernorm.forward(&mlp)?
    }
}

pub struct Plamo3Model {
    embed_tokens: Embedding,
    layers: Vec<Plamo3Layer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    kv_cache: EitherCache,
    device: Device,
    _mapper: Box<dyn DeviceMapper + Send + Sync>,
    max_seq_len: usize,
    model_config: ModelConfigMetadata,
}

impl Plamo3Model {
    pub fn new(
        cfg: &Plamo3Config,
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
        let global_rope = Arc::new(RotaryEmbedding::new(
            cfg.rope_theta,
            cfg.head_dim(),
            cfg.max_position_embeddings,
            &normal_loading_metadata.real_device,
            true,
            dtype,
        )?);
        let local_rope = Arc::new(RotaryEmbedding::new(
            cfg.local_rope_theta,
            cfg.head_dim(),
            cfg.max_position_embeddings,
            &normal_loading_metadata.real_device,
            true,
            dtype,
        )?);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let layers_vb = model_vb.pp("layers");
        for i in 0..cfg.num_hidden_layers {
            layers.push(Plamo3Layer::load(
                cfg,
                i,
                layers_vb.pp(i),
                Arc::clone(&global_rope),
                Arc::clone(&local_rope),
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
            sliding_window: cfg.sliding_window,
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

impl IsqModel for Plamo3Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        vec![]
    }
}

impl NormalModel for Plamo3Model {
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

impl AnyMoeBaseModelMixin for Plamo3Model {}
impl SpeculativeTargetMixin for Plamo3Model {}

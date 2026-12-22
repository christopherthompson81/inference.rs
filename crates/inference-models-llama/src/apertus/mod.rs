//! Swiss AI Apertus (`ApertusForCausalLM`): Llama decoder with RMS Q/K norm before
//! RoPE and an ungated MLP using the learned xIELU activation (`alpha_p`, `alpha_n`,
//! `beta`, `eps`).

use std::sync::Arc;

use inference_quant::{QuantMethod, QuantizedConfig, ShardedVarBuilder, linear_no_bias};
use inference_tensor::{DType, Device, Module, Result, Tensor, nn::Embedding};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, Sdpa, SdpaParams},
    device_map::DeviceMapper,
    kv_cache::{EitherCache, NormalCache},
    layers::{Llama3RopeConfig, Llama3RopeSpec, Llama3RotaryEmbedding, RmsNorm, RotaryEmbedding},
    model::{IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    paged_attention::{AttentionImplementation, KvCacheLayout, ModelConfigMetadata},
    serde_default_fn,
    speculative::SpeculativeTargetMixin,
};

serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(f32, default_rope_theta, 12_000_000.0);
serde_default_fn!(usize, default_max_pos, 65_536);
serde_default_fn!(bool, default_false, false);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct ApertusConfig {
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
    #[serde(default)]
    pub rope_scaling: Option<Llama3RopeConfig>,
    #[serde(default)]
    pub rope_parameters: Option<Llama3RopeConfig>,
    #[serde(default = "default_false")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
    #[serde(default)]
    pub xielu_alpha_n: Option<Vec<f64>>,
    #[serde(default)]
    pub xielu_alpha_p: Option<Vec<f64>>,
    #[serde(default)]
    pub xielu_beta: Option<Vec<f64>>,
    #[serde(default)]
    pub xielu_eps: Option<Vec<f64>>,
}

impl ApertusConfig {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }
}

/// Learned xIELU activation:
/// - for x > 0: x * (softplus(alpha_p) * x + beta)
/// - for x <= 0: softplus(alpha_n) * (exp(min(x, eps)) - 1) - softplus(alpha_n) * x + beta * x
struct XIelu {
    alpha_p: f64,
    alpha_n: f64,
    beta: f64,
    eps: f64,
}

impl XIelu {
    fn softplus(v: f64) -> f64 {
        (1.0 + v.exp()).ln()
    }

    fn scalar(vb: &ShardedVarBuilder, name: &str, default: f64) -> f64 {
        vb.get((), name)
            .or_else(|_| vb.get(1, name).and_then(|t| t.squeeze(0)))
            .and_then(|t| t.to_dtype(DType::F32)?.to_scalar::<f32>())
            .map_or(default, f64::from)
    }

    fn load(vb: ShardedVarBuilder, layer_idx: usize, cfg: &ApertusConfig) -> Self {
        let pick = |arr: &Option<Vec<f64>>, name: &str, default: f64| {
            arr.as_ref()
                .and_then(|v| v.get(layer_idx).copied())
                .unwrap_or_else(|| Self::scalar(&vb, name, default))
        };
        let beta = pick(&cfg.xielu_beta, "beta", 0.5);
        let ap = Self::softplus(pick(&cfg.xielu_alpha_p, "alpha_p", 0.8));
        let an = beta + Self::softplus(pick(&cfg.xielu_alpha_n, "alpha_n", 0.8));
        let eps = pick(&cfg.xielu_eps, "eps", -1e-6);
        Self {
            alpha_p: ap,
            alpha_n: an,
            beta,
            eps,
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let orig = xs.dtype();
        let x = xs.to_dtype(DType::F32)?;
        let pos_mask = x.gt(0.0)?;
        let pos = (&x * ((&x * self.alpha_p)? + self.beta)?)?;
        let clamped = x.clamp(f32::NEG_INFINITY, self.eps as f32)?;
        let neg = ((((clamped.exp()? - 1.0)? * self.alpha_n)? - (&x * self.alpha_n)?)?
            + (&x * self.beta)?)?;
        pos_mask.where_cond(&pos, &neg)?.to_dtype(orig)
    }
}

struct ApertusLayer {
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
    act: XIelu,
    rotary_emb: Arc<RotaryEmbedding>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sdpa_params: SdpaParams,
}

impl ApertusLayer {
    #[allow(clippy::cast_precision_loss)]
    fn load(
        cfg: &ApertusConfig,
        layer_idx: usize,
        vb: ShardedVarBuilder,
        rotary_emb: Arc<RotaryEmbedding>,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let head_dim = cfg.head_dim();
        let kv_heads = cfg.kv_heads();
        let q_dim = cfg.num_attention_heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let qcfg = &cfg.quantization_config;
        let attn = vb.pp("self_attn");
        let mlp = vb.pp("mlp");
        Ok(Self {
            input_layernorm: RmsNorm::new(h, cfg.rms_norm_eps, vb.pp("attention_layernorm"))?,
            post_attention_layernorm: RmsNorm::new(
                h,
                cfg.rms_norm_eps,
                vb.pp("feedforward_layernorm"),
            )?,
            q_proj: linear_no_bias(h, q_dim, qcfg, attn.pp("q_proj"))?,
            k_proj: linear_no_bias(h, kv_dim, qcfg, attn.pp("k_proj"))?,
            v_proj: linear_no_bias(h, kv_dim, qcfg, attn.pp("v_proj"))?,
            o_proj: linear_no_bias(q_dim, h, qcfg, attn.pp("o_proj"))?,
            q_norm: RmsNorm::new(head_dim, cfg.rms_norm_eps, attn.pp("q_norm"))?,
            k_norm: RmsNorm::new(head_dim, cfg.rms_norm_eps, attn.pp("k_norm"))?,
            up_proj: linear_no_bias(h, cfg.intermediate_size, qcfg, mlp.pp("up_proj"))?,
            down_proj: linear_no_bias(cfg.intermediate_size, h, qcfg, mlp.pp("down_proj"))?,
            act: XIelu::load(mlp.pp("act_fn"), layer_idx, cfg),
            rotary_emb,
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
        let xs = (xs + self.o_proj.forward(&attn)?)?;

        let h = self.post_attention_layernorm.forward(&xs)?;
        let mlp = self
            .down_proj
            .forward(&self.act.forward(&self.up_proj.forward(&h)?)?)?;
        xs + mlp
    }
}

pub struct ApertusModel {
    embed_tokens: Embedding,
    layers: Vec<ApertusLayer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    meta: ModelConfigMetadata,
    _mapper: Box<dyn DeviceMapper + Send + Sync>,
}

impl ApertusModel {
    pub fn new(
        cfg: &ApertusConfig,
        vb: ShardedVarBuilder,
        _is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let device = normal_loading_metadata.real_device;
        let m = vb.pp("model");
        let emb_w = m
            .pp("embed_tokens")
            .get((cfg.vocab_size, cfg.hidden_size), "weight")?;
        let dtype = emb_w.dtype();
        let embed_tokens = Embedding::new(emb_w.clone(), cfg.hidden_size);
        let rotary_emb = Arc::new(
            Llama3RotaryEmbedding::new(
                dtype,
                Llama3RopeSpec {
                    rope_theta: cfg.rope_theta,
                    head_dim: cfg.head_dim(),
                    max_position_embeddings: cfg.max_position_embeddings,
                    scaling: cfg.rope_scaling.as_ref().or(cfg.rope_parameters.as_ref()),
                },
                &device,
                true,
                None,
            )?
            .into_inner(),
        );
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(ApertusLayer::load(
                cfg,
                i,
                m.pp("layers").pp(i),
                rotary_emb.clone(),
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
}

impl IsqModel for ApertusModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
}

impl AnyMoeBaseModelMixin for ApertusModel {}

impl SpeculativeTargetMixin for ApertusModel {}

impl NormalModel for ApertusModel {
    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let mut xs = self.embed_tokens.forward(input_ids)?;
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
}

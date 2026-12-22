//! Chameleon (`ChameleonForCausalLM` / `ChameleonForConditionalGeneration`) text backbone.
//!
//! Llama decoder with per-head Q/K LayerNorm and optional `swin_norm` (post-norm on
//! attention and MLP sublayers). Image VQ-GAN tokenization is not supported.

use std::sync::Arc;

use inference_quant::{QuantMethod, QuantizedConfig, ShardedVarBuilder, linear_no_bias};
use inference_tensor::{D, DType, Device, Module, Result, Tensor, nn::Embedding};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, Sdpa, SdpaParams},
    device_map::DeviceMapper,
    kv_cache::{EitherCache, NormalCache},
    layers::{Activation, RmsNorm, RotaryEmbedding},
    model::{IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    paged_attention::{AttentionImplementation, KvCacheLayout, ModelConfigMetadata},
    serde_default_fn,
    speculative::SpeculativeTargetMixin,
};

serde_default_fn!(f64, default_rms_norm_eps, 1e-5);
serde_default_fn!(f32, default_rope_theta, 10_000.0);
serde_default_fn!(bool, default_false, false);
serde_default_fn!(bool, default_true, true);
serde_default_fn!(usize, default_max_pos, 4096);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct ChameleonConfig {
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
    #[serde(default = "default_true")]
    pub qk_norm: bool,
    #[serde(default = "default_false")]
    pub swin_norm: bool,
    #[serde(default = "default_false")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl ChameleonConfig {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }
}

/// Per-head LayerNorm matching `ChameleonLayerNorm`: normalizes over the last
/// dimension (`head_dim`), then applies per-head `[num_heads, head_dim]` (or
/// shared `[head_dim]`) affine `weight`/`bias`.
struct ChameleonQkNorm {
    weight: Tensor,
    bias: Tensor,
    eps: f64,
}

impl ChameleonQkNorm {
    fn load(num_heads: usize, head_dim: usize, eps: f64, vb: ShardedVarBuilder) -> Result<Self> {
        let weight = vb
            .get((num_heads, head_dim), "weight")
            .or_else(|_| vb.get(head_dim, "weight"))?;
        let bias = vb
            .get((num_heads, head_dim), "bias")
            .or_else(|_| vb.get(head_dim, "bias"))?;
        Ok(Self { weight, bias, eps })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let orig = xs.dtype();
        let x = xs.to_dtype(DType::F32)?;
        let mean = x.mean_keepdim(D::Minus1)?;
        let centered = x.broadcast_sub(&mean)?;
        let var = centered.sqr()?.mean_keepdim(D::Minus1)?;
        let normed = centered.broadcast_div(&(var + self.eps)?.sqrt()?)?;
        let w = self.weight.to_dtype(DType::F32)?;
        let b = self.bias.to_dtype(DType::F32)?;
        normed.broadcast_mul(&w)?.broadcast_add(&b)?.to_dtype(orig)
    }
}

struct ChameleonLayer {
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    q_norm: Option<ChameleonQkNorm>,
    k_norm: Option<ChameleonQkNorm>,
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
    rotary_emb: Arc<RotaryEmbedding>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sdpa_params: SdpaParams,
    swin_norm: bool,
    act: Activation,
}

impl ChameleonLayer {
    #[allow(clippy::cast_precision_loss)]
    fn load(
        cfg: &ChameleonConfig,
        vb: ShardedVarBuilder,
        rotary_emb: Arc<RotaryEmbedding>,
    ) -> Result<Self> {
        let head_dim = cfg.head_dim();
        let kv_heads = cfg.kv_heads();
        let kv_dim = kv_heads * head_dim;
        let qcfg = &cfg.quantization_config;
        let attn_vb = vb.pp("self_attn");
        let mlp_vb = vb.pp("mlp");
        let (q_norm, k_norm) = if cfg.qk_norm {
            (
                Some(ChameleonQkNorm::load(
                    cfg.num_attention_heads,
                    head_dim,
                    cfg.rms_norm_eps,
                    attn_vb.pp("q_norm"),
                )?),
                Some(ChameleonQkNorm::load(
                    kv_heads,
                    head_dim,
                    cfg.rms_norm_eps,
                    attn_vb.pp("k_norm"),
                )?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            input_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            post_attention_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            q_proj: linear_no_bias(cfg.hidden_size, cfg.hidden_size, qcfg, attn_vb.pp("q_proj"))?,
            k_proj: linear_no_bias(cfg.hidden_size, kv_dim, qcfg, attn_vb.pp("k_proj"))?,
            v_proj: linear_no_bias(cfg.hidden_size, kv_dim, qcfg, attn_vb.pp("v_proj"))?,
            o_proj: linear_no_bias(cfg.hidden_size, cfg.hidden_size, qcfg, attn_vb.pp("o_proj"))?,
            q_norm,
            k_norm,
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
            swin_norm: cfg.swin_norm,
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
        let residual = xs.clone();
        let h = if self.swin_norm {
            xs.clone()
        } else {
            self.input_layernorm.forward(xs)?
        };
        let mut q =
            self.q_proj
                .forward(&h)?
                .reshape((bs, seq_len, self.num_heads, self.head_dim))?;
        let mut k =
            self.k_proj
                .forward(&h)?
                .reshape((bs, seq_len, self.num_kv_heads, self.head_dim))?;
        let v = self
            .v_proj
            .forward(&h)?
            .reshape((bs, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        if let Some(qn) = &self.q_norm {
            q = qn.forward(&q)?;
        }
        if let Some(kn) = &self.k_norm {
            k = kn.forward(&k)?;
        }
        let q = q.transpose(1, 2)?;
        let k = k.transpose(1, 2)?;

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
        let attn = self.o_proj.forward(&attn)?;
        let xs = if self.swin_norm {
            (residual + self.input_layernorm.forward(&attn)?)?
        } else {
            (residual + attn)?
        };

        let residual = xs.clone();
        let h = if self.swin_norm {
            xs.clone()
        } else {
            self.post_attention_layernorm.forward(&xs)?
        };
        let gate = self.act.forward(&self.gate_proj.forward(&h)?)?;
        let up = self.up_proj.forward(&h)?;
        let mlp = self.down_proj.forward(&(gate * up)?)?;
        if self.swin_norm {
            residual + self.post_attention_layernorm.forward(&mlp)?
        } else {
            residual + mlp
        }
    }
}

pub struct ChameleonModel {
    embed_tokens: Embedding,
    layers: Vec<ChameleonLayer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    meta: ModelConfigMetadata,
    _mapper: Box<dyn DeviceMapper + Send + Sync>,
}

impl ChameleonModel {
    pub fn new(
        cfg: &ChameleonConfig,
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
        let rotary_emb = Arc::new(RotaryEmbedding::new(
            cfg.rope_theta,
            cfg.head_dim(),
            cfg.max_position_embeddings,
            &device,
            true,
            dtype,
        )?);
        let layers_vb = m.pp("layers");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(ChameleonLayer::load(
                cfg,
                layers_vb.pp(i),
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

impl IsqModel for ChameleonModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
}

impl AnyMoeBaseModelMixin for ChameleonModel {}

impl SpeculativeTargetMixin for ChameleonModel {}

impl NormalModel for ChameleonModel {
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

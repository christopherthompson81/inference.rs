//! Beam (`BeamForCausalLM`, Reflection): MoE decoder with leading dense layers,
//! interleaved sliding-window RoPE and NoPE full-attention layers, position-dependent
//! query scaling on NoPE layers, per-head sigmoid output gate, QK RMSNorm, sandwich
//! norms, and optional final logit softcapping.

use std::sync::Arc;

use inference_quant::{QuantMethod, QuantizedConfig, ShardedVarBuilder, linear_no_bias};
use inference_tensor::{
    D, DType, Device, Module, Result, Tensor,
    nn::{Embedding, ops},
};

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
serde_default_fn!(usize, default_max_pos, 32_768);
serde_default_fn!(bool, default_false, false);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct BeamConfig {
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
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub sliding_window_pattern: Option<usize>,
    #[serde(default)]
    pub attn_temperature_tuning: Option<f32>,
    #[serde(default)]
    pub floor_scale: Option<f32>,
    #[serde(default)]
    pub num_experts: usize,
    #[serde(default)]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default)]
    pub first_k_dense_replace: usize,
    #[serde(default)]
    pub n_shared_experts: usize,
    #[serde(default)]
    pub final_logit_softcapping: Option<f64>,
    #[serde(default = "default_false")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl BeamConfig {
    pub fn kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn moe_inter(&self) -> usize {
        self.moe_intermediate_size.unwrap_or(self.intermediate_size)
    }

    pub fn is_moe(&self, layer_idx: usize) -> bool {
        self.num_experts > 0 && layer_idx >= self.first_k_dense_replace
    }

    pub fn is_full_nope(&self, layer_idx: usize) -> bool {
        match self.sliding_window_pattern {
            Some(pat) if pat > 0 => (layer_idx + 1).is_multiple_of(pat),
            _ => self.sliding_window.is_none(),
        }
    }
}

struct SwiGlu {
    gate: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
}

impl SwiGlu {
    fn load(
        hidden: usize,
        inter: usize,
        qcfg: &Option<QuantizedConfig>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            gate: linear_no_bias(hidden, inter, qcfg, vb.pp("gate_proj"))?,
            up: linear_no_bias(hidden, inter, qcfg, vb.pp("up_proj"))?,
            down: linear_no_bias(inter, hidden, qcfg, vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let g = self.gate.forward(xs)?.silu()?;
        let u = self.up.forward(xs)?;
        self.down.forward(&(g * u)?)
    }
}

enum BeamMlp {
    Dense(SwiGlu),
    Moe {
        router: Arc<dyn QuantMethod>,
        experts: Vec<SwiGlu>,
        shared: Option<SwiGlu>,
        top_k: usize,
    },
}

impl BeamMlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(mlp) => mlp.forward(xs),
            Self::Moe {
                router,
                experts,
                shared,
                top_k,
            } => {
                let (bs, seq_len, hidden) = xs.dims3()?;
                let flat = xs.reshape((bs * seq_len, hidden))?;
                let logits = router.forward(&flat)?.to_dtype(DType::F32)?;
                let probs = ops::softmax(&logits, D::Minus1)?;
                let probs_vec = probs.to_vec2::<f32>()?;
                let k = (*top_k).min(experts.len());
                let mut rows = Vec::with_capacity(bs * seq_len);
                for (tok_idx, row) in probs_vec.iter().enumerate() {
                    let mut idx_vals: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
                    idx_vals.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let tok = flat.narrow(0, tok_idx, 1)?;
                    let denom: f32 = idx_vals
                        .iter()
                        .take(k)
                        .map(|(_, v)| *v)
                        .sum::<f32>()
                        .max(1e-8);
                    let mut tok_out = Tensor::zeros((1, hidden), xs.dtype(), xs.device())?;
                    for &(e_idx, w) in idx_vals.iter().take(k) {
                        let e_out = experts[e_idx].forward(&tok)?;
                        tok_out = (tok_out + (e_out * f64::from(w / denom))?)?;
                    }
                    rows.push(tok_out);
                }
                let out = Tensor::cat(&rows, 0)?.reshape((bs, seq_len, hidden))?;
                if let Some(shared_mlp) = shared {
                    out + shared_mlp.forward(xs)?
                } else {
                    Ok(out)
                }
            }
        }
    }
}

struct BeamLayer {
    input_layernorm: RmsNorm,
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_gate_proj: Arc<dyn QuantMethod>,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    o_proj: Arc<dyn QuantMethod>,
    post_attention_layernorm: RmsNorm,
    pre_feedforward_layernorm: RmsNorm,
    mlp: BeamMlp,
    post_feedforward_layernorm: RmsNorm,
    rotary_emb: Arc<RotaryEmbedding>,
    is_full_nope: bool,
    attn_temp_tuning: f32,
    floor_scale: f32,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sdpa_params: SdpaParams,
}

impl BeamLayer {
    fn load(
        cfg: &BeamConfig,
        layer_idx: usize,
        vb: ShardedVarBuilder,
        rotary_emb: Arc<RotaryEmbedding>,
    ) -> Result<Self> {
        let q_dim = cfg.num_attention_heads * cfg.head_dim();
        let kv_dim = cfg.kv_heads() * cfg.head_dim();
        let qcfg = &cfg.quantization_config;
        let attn_vb = vb.pp("self_attn");
        let mlp_vb = vb.pp("mlp");
        let is_full_nope = cfg.is_full_nope(layer_idx);
        let mlp = if cfg.is_moe(layer_idx) {
            let mut experts = Vec::with_capacity(cfg.num_experts);
            let exp_vb = mlp_vb.pp("experts");
            for e in 0..cfg.num_experts {
                experts.push(SwiGlu::load(
                    cfg.hidden_size,
                    cfg.moe_inter(),
                    qcfg,
                    exp_vb.pp(e),
                )?);
            }
            let shared = if cfg.n_shared_experts > 0 {
                Some(SwiGlu::load(
                    cfg.hidden_size,
                    cfg.moe_inter() * cfg.n_shared_experts,
                    qcfg,
                    mlp_vb.pp("shared_experts"),
                )?)
            } else {
                None
            };
            BeamMlp::Moe {
                router: linear_no_bias(cfg.hidden_size, cfg.num_experts, qcfg, mlp_vb.pp("gate"))?,
                experts,
                shared,
                top_k: cfg.num_experts_per_tok,
            }
        } else {
            BeamMlp::Dense(SwiGlu::load(
                cfg.hidden_size,
                cfg.intermediate_size,
                qcfg,
                mlp_vb,
            )?)
        };
        Ok(Self {
            input_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            q_proj: linear_no_bias(cfg.hidden_size, q_dim, qcfg, attn_vb.pp("q_proj"))?,
            k_proj: linear_no_bias(cfg.hidden_size, kv_dim, qcfg, attn_vb.pp("k_proj"))?,
            v_proj: linear_no_bias(cfg.hidden_size, kv_dim, qcfg, attn_vb.pp("v_proj"))?,
            o_gate_proj: linear_no_bias(
                cfg.hidden_size,
                cfg.num_attention_heads,
                qcfg,
                attn_vb.pp("gate_proj"),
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
            mlp,
            post_feedforward_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_feedforward_layernorm"),
            )?,
            rotary_emb,
            is_full_nope,
            attn_temp_tuning: cfg.attn_temperature_tuning.unwrap_or(0.0),
            floor_scale: cfg.floor_scale.unwrap_or(8192.0).max(1.0),
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.kv_heads(),
            head_dim: cfg.head_dim(),
            sdpa_params: SdpaParams {
                n_kv_groups: cfg.num_attention_heads / cfg.kv_heads(),
                softcap: None,
                #[allow(clippy::cast_precision_loss)]
                softmax_scale: 1.0 / (cfg.head_dim() as f32).sqrt(),
                sliding_window: if is_full_nope {
                    None
                } else {
                    cfg.sliding_window
                },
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
        let orig = xs.dtype();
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
        let mut q = self.q_norm.forward(&q)?.transpose(1, 2)?;
        let mut k = self.k_norm.forward(&k)?.transpose(1, 2)?;

        let offset = ctx.seqlen_offsets()[0];
        if self.is_full_nope {
            if self.attn_temp_tuning > 0.0 {
                #[allow(clippy::cast_precision_loss)]
                let scales: Vec<f32> = (0..seq_len)
                    .map(|i| {
                        let pos = (offset + i + 1) as f32;
                        ((pos / self.floor_scale).floor() + 1.0).ln() * self.attn_temp_tuning + 1.0
                    })
                    .collect();
                let s = Tensor::from_vec(scales, (1, 1, seq_len, 1), xs.device())?
                    .to_dtype(q.dtype())?;
                q = q.broadcast_mul(&s)?;
            }
        } else {
            #[allow(clippy::cast_possible_truncation)]
            let positions = Tensor::arange(offset as u32, (offset + seq_len) as u32, xs.device())?
                .unsqueeze(0)?
                .expand((bs, seq_len))?
                .to_dtype(DType::U32)?;
            let (qr, kr) = self.rotary_emb.forward(&q, &k, &positions)?;
            q = qr;
            k = kr;
        }

        let (k, v) = kv_cache.append(&k.contiguous()?, &v.contiguous()?)?;
        let attn = Sdpa.run_attention(
            &q,
            &k,
            &v,
            &AttentionMask::CausalFlash,
            Some(ctx.flash_params()),
            &self.sdpa_params,
        )?;
        // Per-head sigmoid output gate.
        let gate = ops::sigmoid(&self.o_gate_proj.forward(&h)?)?
            .reshape((bs, seq_len, self.num_heads, 1))?
            .transpose(1, 2)?
            .to_dtype(orig)?;
        let attn = attn
            .broadcast_mul(&gate)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((bs, seq_len, self.num_heads * self.head_dim))?;
        let attn = self.o_proj.forward(&attn)?;
        let xs = (xs + self.post_attention_layernorm.forward(&attn)?)?;

        let h = self.pre_feedforward_layernorm.forward(&xs)?;
        let mlp = self.mlp.forward(&h)?;
        xs + self.post_feedforward_layernorm.forward(&mlp)?
    }
}

pub struct BeamModel {
    embed_tokens: Embedding,
    layers: Vec<BeamLayer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    final_logit_softcap: Option<f64>,
    kv_cache: EitherCache,
    device: Device,
    _mapper: Box<dyn DeviceMapper + Send + Sync>,
    max_seq_len: usize,
    model_config: ModelConfigMetadata,
}

impl BeamModel {
    pub fn new(
        cfg: &BeamConfig,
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
            layers.push(BeamLayer::load(
                cfg,
                i,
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
            final_logit_softcap: cfg.final_logit_softcapping,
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

impl IsqModel for BeamModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        vec![]
    }
}

impl NormalModel for BeamModel {
    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let mut xs = self.embed_tokens.forward(input_ids)?;
        let cache = &mut self.kv_cache.normal().0;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(&xs, &mut cache[i], ctx)?;
        }
        let xs = self.norm.forward(&xs)?;
        let xs = ctx.logits(&xs)?;
        let mut logits = self.lm_head.forward(&xs)?;
        if let Some(cap) = self.final_logit_softcap
            && cap > 0.0
        {
            logits = ((logits / cap)?.tanh()? * cap)?;
        }
        Ok(logits)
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

impl AnyMoeBaseModelMixin for BeamModel {}
impl SpeculativeTargetMixin for BeamModel {}

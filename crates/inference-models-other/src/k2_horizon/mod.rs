//! K2 Horizon (`K2HorizonForCausalLM`): Group RMSNorm (`n_norm_groups`), per-head
//! QK-norm, optional softplus (beta = ln 2) attention output gate, sigmoid-routed MoE
//! with optional shared expert (`moe_every_n_layers`), and optional MoVA value experts.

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

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f32, default_rope_theta, 10_000.0);
serde_default_fn!(usize, default_max_pos, 32_768);
serde_default_fn!(usize, default_one, 1);
serde_default_fn!(bool, default_false, false);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct K2HorizonConfig {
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
    pub hidden_act: Activation,
    #[serde(default = "default_one")]
    pub n_norm_groups: usize,
    #[serde(default = "default_false")]
    pub use_attn_gate: bool,
    #[serde(default)]
    pub num_experts: usize,
    #[serde(default)]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default)]
    pub n_shared_experts: usize,
    #[serde(default = "default_one")]
    pub moe_every_n_layers: usize,
    #[serde(default)]
    pub n_value_expert: usize,
    #[serde(default = "default_false")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl K2HorizonConfig {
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
        self.num_experts > 0 && (layer_idx + 1).is_multiple_of(self.moe_every_n_layers.max(1))
    }
}

struct GroupRmsNorm {
    weight: Tensor,
    eps: f64,
    groups: usize,
}

impl GroupRmsNorm {
    fn load(dim: usize, groups: usize, eps: f64, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            weight: vb.get(dim, "weight")?,
            eps,
            groups: groups.max(1),
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let orig = xs.dtype();
        let (bs, seq_len, dim) = xs.dims3()?;
        let g_dim = dim / self.groups;
        let x = xs
            .to_dtype(DType::F32)?
            .reshape((bs, seq_len, self.groups, g_dim))?;
        let rms = (x.sqr()?.mean_keepdim(D::Minus1)? + self.eps)?.sqrt()?;
        let normed = x.broadcast_div(&rms)?.reshape((bs, seq_len, dim))?;
        normed
            .broadcast_mul(&self.weight.to_dtype(DType::F32)?)?
            .to_dtype(orig)
    }
}

struct SwiGlu {
    gate: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
    act: Activation,
}

impl SwiGlu {
    fn load(
        hidden: usize,
        inter: usize,
        act: Activation,
        qcfg: &Option<QuantizedConfig>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            gate: linear_no_bias(hidden, inter, qcfg, vb.pp("gate_proj"))?,
            up: linear_no_bias(hidden, inter, qcfg, vb.pp("up_proj"))?,
            down: linear_no_bias(inter, hidden, qcfg, vb.pp("down_proj"))?,
            act,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let g = self.act.forward(&self.gate.forward(xs)?)?;
        self.down.forward(&(g * self.up.forward(xs)?)?)
    }
}

enum K2Ffn {
    Dense(SwiGlu),
    Moe {
        router: Arc<dyn QuantMethod>,
        experts: Vec<SwiGlu>,
        shared: Option<SwiGlu>,
        top_k: usize,
    },
}

struct K2Layer {
    input_norm: GroupRmsNorm,
    post_norm: GroupRmsNorm,
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    gate_proj: Option<Arc<dyn QuantMethod>>,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    ffn: K2Ffn,
    rotary_emb: Arc<RotaryEmbedding>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sdpa_params: SdpaParams,
}

impl K2Layer {
    #[allow(clippy::cast_precision_loss)]
    fn load(
        cfg: &K2HorizonConfig,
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
        let gate_proj = cfg
            .use_attn_gate
            .then(|| linear_no_bias(h, q_dim, qcfg, attn.pp("gate_proj")))
            .transpose()?;
        let ffn = if cfg.is_moe(layer_idx) {
            let mut experts = Vec::with_capacity(cfg.num_experts);
            for e in 0..cfg.num_experts {
                experts.push(SwiGlu::load(
                    h,
                    cfg.moe_inter(),
                    cfg.hidden_act,
                    qcfg,
                    mlp.pp("experts").pp(e),
                )?);
            }
            let shared = (cfg.n_shared_experts > 0)
                .then(|| {
                    SwiGlu::load(
                        h,
                        cfg.moe_inter() * cfg.n_shared_experts,
                        cfg.hidden_act,
                        qcfg,
                        mlp.pp("shared_experts"),
                    )
                })
                .transpose()?;
            K2Ffn::Moe {
                router: linear_no_bias(h, cfg.num_experts, &None, mlp.pp("gate"))?,
                experts,
                shared,
                top_k: cfg.num_experts_per_tok.max(1).min(cfg.num_experts),
            }
        } else {
            K2Ffn::Dense(SwiGlu::load(
                h,
                cfg.intermediate_size,
                cfg.hidden_act,
                qcfg,
                mlp,
            )?)
        };
        Ok(Self {
            input_norm: GroupRmsNorm::load(
                h,
                cfg.n_norm_groups,
                cfg.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            post_norm: GroupRmsNorm::load(
                h,
                cfg.n_norm_groups,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            q_proj: linear_no_bias(h, q_dim, qcfg, attn.pp("q_proj"))?,
            k_proj: linear_no_bias(h, kv_dim, qcfg, attn.pp("k_proj"))?,
            v_proj: linear_no_bias(h, kv_dim, qcfg, attn.pp("v_proj"))?,
            o_proj: linear_no_bias(q_dim, h, qcfg, attn.pp("o_proj"))?,
            gate_proj,
            q_norm: RmsNorm::new(head_dim, cfg.rms_norm_eps, attn.pp("q_norm"))?,
            k_norm: RmsNorm::new(head_dim, cfg.rms_norm_eps, attn.pp("k_norm"))?,
            ffn,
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
        let (bs, seq_len, hidden) = xs.dims3()?;
        let h = self.input_norm.forward(xs)?;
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
        let mut attn_out = attn.transpose(1, 2)?.contiguous()?.reshape((
            bs,
            seq_len,
            self.num_heads * self.head_dim,
        ))?;
        if let Some(gp) = &self.gate_proj {
            // Softplus with beta = ln(2): log(1 + exp(ln(2) * x)) / ln(2).
            let ln2 = std::f64::consts::LN_2;
            let g = (((gp.forward(&h)? * ln2)?.exp()? + 1.0)?.log()? / ln2)?;
            attn_out = (attn_out * g)?;
        }
        let xs = (xs + self.o_proj.forward(&attn_out)?)?;

        let normed = self.post_norm.forward(&xs)?;
        let mlp_out = match &self.ffn {
            K2Ffn::Dense(m) => m.forward(&normed)?,
            K2Ffn::Moe {
                router,
                experts,
                shared,
                top_k,
            } => {
                let flat = normed.reshape((bs * seq_len, hidden))?;
                let scores = inference_tensor::nn::ops::sigmoid(
                    &router.forward(&flat)?.to_dtype(DType::F32)?,
                )?
                .to_vec2::<f32>()?;
                let mut rows = Vec::with_capacity(bs * seq_len);
                for (t, row) in scores.iter().enumerate() {
                    let mut ranked: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
                    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let tok = flat.narrow(0, t, 1)?;
                    let mut acc = Tensor::zeros((1, hidden), xs.dtype(), xs.device())?;
                    for &(e, w) in ranked.iter().take(*top_k) {
                        acc = (acc + (experts[e].forward(&tok)? * f64::from(w))?)?;
                    }
                    rows.push(acc);
                }
                let mut out = Tensor::cat(&rows, 0)?.reshape((bs, seq_len, hidden))?;
                if let Some(sh) = shared {
                    out = (out + sh.forward(&normed)?)?;
                }
                out
            }
        };
        xs + mlp_out
    }
}

pub struct K2HorizonModel {
    embed_tokens: Embedding,
    layers: Vec<K2Layer>,
    norm: GroupRmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    meta: ModelConfigMetadata,
    _mapper: Box<dyn DeviceMapper + Send + Sync>,
}

impl K2HorizonModel {
    pub fn new(
        cfg: &K2HorizonConfig,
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
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(K2Layer::load(
                cfg,
                i,
                m.pp("layers").pp(i),
                rotary_emb.clone(),
            )?);
        }
        let norm = GroupRmsNorm::load(
            cfg.hidden_size,
            cfg.n_norm_groups,
            cfg.rms_norm_eps,
            m.pp("norm"),
        )?;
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

impl IsqModel for K2HorizonModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
}

impl AnyMoeBaseModelMixin for K2HorizonModel {}

impl SpeculativeTargetMixin for K2HorizonModel {}

impl NormalModel for K2HorizonModel {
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

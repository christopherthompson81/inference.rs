//! SmallThinker (`SmallThinkerForCausalLM`): MoE decoder whose router reads the
//! pre-attention-norm layer input (to allow expert prefetching), with ReLU experts,
//! softmax or sigmoid primary routing, and per-layer SWA / NoPE layouts.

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
serde_default_fn!(bool, default_true, true);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct SmallThinkerConfig {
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
    pub sliding_window_layout: Vec<usize>,
    #[serde(default)]
    pub rope_layout: Vec<usize>,
    #[serde(default)]
    pub num_experts: usize,
    #[serde(default)]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default = "default_true")]
    pub moe_primary_router_apply_softmax: bool,
    #[serde(default = "default_false")]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl SmallThinkerConfig {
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

    pub fn layer_window(&self, layer_idx: usize) -> Option<usize> {
        match self.sliding_window_layout.get(layer_idx) {
            Some(&0) => None,
            Some(&1) => self.sliding_window,
            _ => None,
        }
    }

    pub fn uses_rope(&self, layer_idx: usize) -> bool {
        self.rope_layout
            .get(layer_idx)
            .is_none_or(|&flag| flag != 0)
    }
}

struct ReluExpert {
    gate: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
}

impl ReluExpert {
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
        let g = self.gate.forward(xs)?.relu()?;
        let u = self.up.forward(xs)?;
        self.down.forward(&(g * u)?)
    }
}

struct SmallThinkerLayer {
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    router: Arc<dyn QuantMethod>,
    experts: Vec<ReluExpert>,
    top_k: usize,
    apply_softmax: bool,
    rotary_emb: Option<Arc<RotaryEmbedding>>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sdpa_params: SdpaParams,
}

impl SmallThinkerLayer {
    #[allow(clippy::cast_precision_loss)]
    fn load(
        cfg: &SmallThinkerConfig,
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
        let n_exp = cfg.num_experts.max(1);
        let mut experts = Vec::with_capacity(n_exp);
        for e in 0..n_exp {
            experts.push(ReluExpert::load(
                h,
                cfg.moe_inter(),
                qcfg,
                mlp.pp("experts").pp(e),
            )?);
        }
        Ok(Self {
            input_layernorm: RmsNorm::new(h, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
            post_attention_layernorm: RmsNorm::new(
                h,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            q_proj: linear_no_bias(h, q_dim, qcfg, attn.pp("q_proj"))?,
            k_proj: linear_no_bias(h, kv_dim, qcfg, attn.pp("k_proj"))?,
            v_proj: linear_no_bias(h, kv_dim, qcfg, attn.pp("v_proj"))?,
            o_proj: linear_no_bias(q_dim, h, qcfg, attn.pp("o_proj"))?,
            router: linear_no_bias(h, n_exp, &None, mlp.pp("router"))?,
            experts,
            top_k: cfg.num_experts_per_tok.max(1).min(n_exp),
            apply_softmax: cfg.moe_primary_router_apply_softmax,
            rotary_emb: cfg.uses_rope(layer_idx).then_some(rotary_emb),
            num_heads: cfg.num_attention_heads,
            num_kv_heads: kv_heads,
            head_dim,
            sdpa_params: SdpaParams {
                n_kv_groups: cfg.num_attention_heads / kv_heads,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window: cfg.layer_window(layer_idx),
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
        // Router reads pre-attention-norm layer input so experts can be prefetched.
        let router_logits = self
            .router
            .forward(&xs.reshape((bs * seq_len, hidden))?)?
            .to_dtype(DType::F32)?;
        let scores = if self.apply_softmax {
            inference_tensor::nn::ops::softmax_last_dim(&router_logits)?
        } else {
            inference_tensor::nn::ops::sigmoid(&router_logits)?
        };
        let score_host = scores.to_vec2::<f32>()?;

        let h = self.input_layernorm.forward(xs)?;
        let q = self
            .q_proj
            .forward(&h)?
            .reshape((bs, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(&h)?
            .reshape((bs, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(&h)?
            .reshape((bs, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let (q, k) = if let Some(rope) = &self.rotary_emb {
            let offset = ctx.seqlen_offsets()[0];
            #[allow(clippy::cast_possible_truncation)]
            let positions = Tensor::arange(offset as u32, (offset + seq_len) as u32, xs.device())?
                .unsqueeze(0)?
                .expand((bs, seq_len))?
                .to_dtype(DType::U32)?;
            rope.forward(&q, &k, &positions)?
        } else {
            (q, k)
        };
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

        let normed = self
            .post_attention_layernorm
            .forward(&xs)?
            .reshape((bs * seq_len, hidden))?;
        let mut out_rows = Vec::with_capacity(bs * seq_len);
        for (t, row) in score_host.iter().enumerate() {
            let mut ranked: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            let tok = normed.narrow(0, t, 1)?;
            let mut acc = Tensor::zeros((1, hidden), xs.dtype(), xs.device())?;
            for &(e, w) in ranked.iter().take(self.top_k) {
                acc = (acc + (self.experts[e].forward(&tok)? * f64::from(w))?)?;
            }
            out_rows.push(acc);
        }
        let mlp_out = Tensor::cat(&out_rows, 0)?.reshape((bs, seq_len, hidden))?;
        xs + mlp_out
    }
}

pub struct SmallThinkerModel {
    embed_tokens: Embedding,
    layers: Vec<SmallThinkerLayer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    meta: ModelConfigMetadata,
    _mapper: Box<dyn DeviceMapper + Send + Sync>,
}

impl SmallThinkerModel {
    pub fn new(
        cfg: &SmallThinkerConfig,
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
            layers.push(SmallThinkerLayer::load(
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

impl IsqModel for SmallThinkerModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
}

impl AnyMoeBaseModelMixin for SmallThinkerModel {}

impl SpeculativeTargetMixin for SmallThinkerModel {}

impl NormalModel for SmallThinkerModel {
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

//! Shared AFMoE-family MoE decoder covering:
//! - Arcee AFMoE (`AfmoeForCausalLM`, Trinity-Mini / Trinity-Large)
//! - poolside Laguna (`LagunaForCausalLM`, Laguna-XS.2 / Laguna-M.1)
//! - Aleph Alpha Kolibri-1 (`Kolibri1ForCausalLM`)
//!
//! Features: sandwich norms (pre and post on attention & MLP), per-head Q/K RMSNorm,
//! optional sigmoid or softplus attention output gate, muP embedding scaling, leading
//! dense layers, sigmoid routing with bias (either biasing sigmoid scores or biasing
//! raw logits for top-k selection only), optional shared expert, and per-layer
//! sliding-window / NoPE patterns.

use std::sync::Arc;

use inference_quant::{QuantMethod, QuantizedConfig, ShardedVarBuilder, linear_no_bias};
use inference_tensor::{DType, Device, Module, Result, Tensor, nn::Embedding};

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
serde_default_fn!(f64, default_route_scale, 1.0);
serde_default_fn!(usize, default_max_pos, 4096);
serde_default_fn!(bool, default_false, false);
serde_default_fn!(bool, default_true, true);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, inference_json::FromJson)]
#[serde(rename_all = "snake_case")]
pub enum GateKind {
    None,
    #[default]
    Sigmoid,
    Softplus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, inference_json::FromJson)]
#[serde(rename_all = "snake_case")]
pub enum BiasMode {
    /// Add bias to sigmoid scores for top-k selection (AFMoE / Laguna).
    #[default]
    PostSigmoid,
    /// Add bias to raw logits for top-k selection; weights use sigmoid of unbiased logits (Kolibri-1).
    PreSigmoidLogits,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct AfmoeConfig {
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
    #[serde(default = "default_false")]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_false")]
    pub mup_enabled: bool,
    #[serde(default)]
    pub num_dense_layers: usize,
    #[serde(default)]
    pub num_experts: usize,
    #[serde(default)]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default, alias = "num_shared_experts")]
    pub n_shared_experts: usize,
    #[serde(default)]
    pub shared_intermediate_size: Option<usize>,
    #[serde(default = "default_route_scale")]
    pub route_scale: f64,
    #[serde(default = "default_true")]
    pub route_norm: bool,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub gate_kind: GateKind,
    #[serde(default)]
    pub bias_mode: BiasMode,
    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl AfmoeConfig {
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

    pub fn is_sliding(&self, layer_idx: usize) -> bool {
        if let Some(lt) = self.layer_types.get(layer_idx) {
            lt.contains("sliding")
        } else if self.sliding_window.is_some() {
            !(layer_idx + 1).is_multiple_of(4)
        } else {
            false
        }
    }

    pub fn uses_rope(&self, layer_idx: usize) -> bool {
        if self.sliding_window.is_none() && self.layer_types.is_empty() {
            true
        } else {
            self.is_sliding(layer_idx)
        }
    }

    pub fn is_moe(&self, layer_idx: usize) -> bool {
        self.num_experts > 0 && layer_idx >= self.num_dense_layers
    }
}

struct SwiGluMlp {
    gate: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
    act: Activation,
}

impl SwiGluMlp {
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
        let u = self.up.forward(xs)?;
        self.down.forward(&(g * u)?)
    }
}

struct AfmoeMoe {
    router: Arc<dyn QuantMethod>,
    bias: Option<Tensor>,
    experts: Vec<SwiGluMlp>,
    shared: Option<SwiGluMlp>,
    top_k: usize,
    route_scale: f64,
    route_norm: bool,
    bias_mode: BiasMode,
}

impl AfmoeMoe {
    fn load(cfg: &AfmoeConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let qcfg = &cfg.quantization_config;
        let router = linear_no_bias(
            cfg.hidden_size,
            cfg.num_experts,
            &None,
            vb.pp("router").pp("gate"),
        )?;
        let bias = vb
            .get(cfg.num_experts, "expert_bias")
            .or_else(|_| vb.pp("router").get(cfg.num_experts, "expert_bias"))
            .ok();
        let inter = cfg.moe_inter();
        let experts_vb = vb.pp("experts");
        let mut experts = Vec::with_capacity(cfg.num_experts);
        if let (Ok(gu), Ok(dn)) = (
            experts_vb.get(
                (cfg.num_experts, 2 * inter, cfg.hidden_size),
                "gate_up_proj",
            ),
            experts_vb.get((cfg.num_experts, cfg.hidden_size, inter), "down_proj"),
        ) {
            for e in 0..cfg.num_experts {
                let gu_e = gu.narrow(0, e, 1)?.squeeze(0)?;
                let g_w = gu_e.narrow(0, 0, inter)?.contiguous()?;
                let u_w = gu_e.narrow(0, inter, inter)?.contiguous()?;
                let d_w = dn.narrow(0, e, 1)?.squeeze(0)?.contiguous()?;
                experts.push(SwiGluMlp {
                    gate: Arc::new(inference_quant::UnquantLinear::new(
                        inference_quant::QuantMethodConfig::Unquantized(
                            inference_tensor::nn::Linear::new(g_w, None),
                        ),
                    )?),
                    up: Arc::new(inference_quant::UnquantLinear::new(
                        inference_quant::QuantMethodConfig::Unquantized(
                            inference_tensor::nn::Linear::new(u_w, None),
                        ),
                    )?),
                    down: Arc::new(inference_quant::UnquantLinear::new(
                        inference_quant::QuantMethodConfig::Unquantized(
                            inference_tensor::nn::Linear::new(d_w, None),
                        ),
                    )?),
                    act: cfg.hidden_act,
                });
            }
        } else {
            for e in 0..cfg.num_experts {
                experts.push(SwiGluMlp::load(
                    cfg.hidden_size,
                    inter,
                    cfg.hidden_act,
                    qcfg,
                    experts_vb.pp(e),
                )?);
            }
        }
        let shared = if cfg.n_shared_experts > 0 {
            let shared_inter = cfg
                .shared_intermediate_size
                .unwrap_or(cfg.moe_inter() * cfg.n_shared_experts);
            Some(SwiGluMlp::load(
                cfg.hidden_size,
                shared_inter,
                cfg.hidden_act,
                qcfg,
                vb.pp("shared_experts"),
            )?)
        } else {
            None
        };
        Ok(Self {
            router,
            bias,
            experts,
            shared,
            top_k: cfg.num_experts_per_tok.max(1).min(cfg.num_experts),
            route_scale: cfg.route_scale,
            route_norm: cfg.route_norm,
            bias_mode: cfg.bias_mode,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (bs, seq_len, hidden) = xs.dims3()?;
        let flat = xs.reshape((bs * seq_len, hidden))?;
        let raw_logits = self.router.forward(&flat)?.to_dtype(DType::F32)?;
        let sigmoid_scores = inference_tensor::nn::ops::sigmoid(&raw_logits)?;
        let select_scores = match (&self.bias, self.bias_mode) {
            (Some(b), BiasMode::PostSigmoid) => {
                sigmoid_scores.broadcast_add(&b.to_dtype(DType::F32)?)?
            }
            (Some(b), BiasMode::PreSigmoidLogits) => {
                raw_logits.broadcast_add(&b.to_dtype(DType::F32)?)?
            }
            (None, _) => sigmoid_scores.clone(),
        };

        let sel_host = select_scores.to_vec2::<f32>()?;
        let wt_host = sigmoid_scores.to_vec2::<f32>()?;
        let mut out_rows = Vec::with_capacity(bs * seq_len);
        for t in 0..(bs * seq_len) {
            let mut ranked: Vec<(usize, f32)> = sel_host[t].iter().copied().enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top: Vec<(usize, f32)> = ranked
                .iter()
                .take(self.top_k)
                .map(|&(e, _)| (e, wt_host[t][e]))
                .collect();
            let norm: f32 = if self.route_norm {
                top.iter().map(|&(_, w)| w).sum::<f32>().max(1e-12)
            } else {
                1.0
            };
            let tok = flat.narrow(0, t, 1)?;
            let mut acc = Tensor::zeros((1, hidden), xs.dtype(), xs.device())?;
            for (e, w) in top {
                let scale = f64::from(w / norm) * self.route_scale;
                let contrib = (self.experts[e].forward(&tok)? * scale)?;
                acc = (acc + contrib)?;
            }
            out_rows.push(acc);
        }
        let mut out = Tensor::cat(&out_rows, 0)?.reshape((bs, seq_len, hidden))?;
        if let Some(shared) = &self.shared {
            out = (out + shared.forward(xs)?)?;
        }
        Ok(out)
    }
}

enum AfmoeFfn {
    Dense(SwiGluMlp),
    Moe(AfmoeMoe),
}

struct AfmoeLayer {
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
    pre_mlp_layernorm: RmsNorm,
    post_mlp_layernorm: RmsNorm,
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    gate_proj: Option<Arc<dyn QuantMethod>>,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    ffn: AfmoeFfn,
    rotary_emb: Option<Arc<RotaryEmbedding>>,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    sdpa_params: SdpaParams,
    gate_kind: GateKind,
}

impl AfmoeLayer {
    #[allow(clippy::cast_precision_loss)]
    fn load(
        cfg: &AfmoeConfig,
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
        let gate_proj = match cfg.gate_kind {
            GateKind::None => None,
            GateKind::Sigmoid | GateKind::Softplus => {
                Some(linear_no_bias(h, q_dim, qcfg, attn.pp("gate_proj"))?)
            }
        };
        let ffn = if cfg.is_moe(layer_idx) {
            AfmoeFfn::Moe(AfmoeMoe::load(cfg, vb.pp("mlp"))?)
        } else {
            AfmoeFfn::Dense(SwiGluMlp::load(
                h,
                cfg.intermediate_size,
                cfg.hidden_act,
                qcfg,
                vb.pp("mlp"),
            )?)
        };
        let sliding_window = if cfg.is_sliding(layer_idx) {
            cfg.sliding_window
        } else {
            None
        };
        Ok(Self {
            input_layernorm: RmsNorm::new(h, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
            post_attention_layernorm: RmsNorm::new(
                h,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            pre_mlp_layernorm: RmsNorm::new(h, cfg.rms_norm_eps, vb.pp("pre_mlp_layernorm"))
                .or_else(|_| {
                    RmsNorm::new(h, cfg.rms_norm_eps, vb.pp("pre_feedforward_layernorm"))
                })?,
            post_mlp_layernorm: RmsNorm::new(h, cfg.rms_norm_eps, vb.pp("post_mlp_layernorm"))
                .or_else(|_| {
                    RmsNorm::new(h, cfg.rms_norm_eps, vb.pp("post_feedforward_layernorm"))
                })?,
            q_proj: linear_no_bias(h, q_dim, qcfg, attn.pp("q_proj"))?,
            k_proj: linear_no_bias(h, kv_dim, qcfg, attn.pp("k_proj"))?,
            v_proj: linear_no_bias(h, kv_dim, qcfg, attn.pp("v_proj"))?,
            o_proj: linear_no_bias(q_dim, h, qcfg, attn.pp("o_proj"))?,
            gate_proj,
            q_norm: RmsNorm::new(head_dim, cfg.rms_norm_eps, attn.pp("q_norm"))?,
            k_norm: RmsNorm::new(head_dim, cfg.rms_norm_eps, attn.pp("k_norm"))?,
            ffn,
            rotary_emb: cfg.uses_rope(layer_idx).then_some(rotary_emb),
            num_heads: cfg.num_attention_heads,
            num_kv_heads: kv_heads,
            head_dim,
            sdpa_params: SdpaParams {
                n_kv_groups: cfg.num_attention_heads / kv_heads,
                softcap: None,
                softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                sliding_window,
                sinks: None,
                chunk: None,
            },
            gate_kind: cfg.gate_kind,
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
        let mut attn_out = attn.transpose(1, 2)?.contiguous()?.reshape((
            bs,
            seq_len,
            self.num_heads * self.head_dim,
        ))?;
        if let Some(gp) = &self.gate_proj {
            let g = gp.forward(&h)?;
            let g = match self.gate_kind {
                GateKind::Sigmoid => inference_tensor::nn::ops::sigmoid(&g)?,
                GateKind::Softplus => (g.exp()? + 1.0)?.log()?,
                GateKind::None => unreachable!(),
            };
            attn_out = (attn_out * g)?;
        }
        let attn_out = self.o_proj.forward(&attn_out)?;
        let xs = (xs + self.post_attention_layernorm.forward(&attn_out)?)?;

        let h = self.pre_mlp_layernorm.forward(&xs)?;
        let mlp_out = match &self.ffn {
            AfmoeFfn::Dense(m) => m.forward(&h)?,
            AfmoeFfn::Moe(m) => m.forward(&h)?,
        };
        xs + self.post_mlp_layernorm.forward(&mlp_out)?
    }
}

pub struct AfmoeModel {
    embed_tokens: Embedding,
    embed_scale: Option<f64>,
    layers: Vec<AfmoeLayer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    meta: ModelConfigMetadata,
    _mapper: Box<dyn DeviceMapper + Send + Sync>,
}

impl AfmoeModel {
    #[allow(clippy::cast_precision_loss)]
    pub fn new(
        cfg: &AfmoeConfig,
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
            layers.push(AfmoeLayer::load(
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
            embed_scale: cfg.mup_enabled.then(|| (cfg.hidden_size as f64).sqrt()),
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

impl IsqModel for AfmoeModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }
}

impl AnyMoeBaseModelMixin for AfmoeModel {}

impl SpeculativeTargetMixin for AfmoeModel {}

impl NormalModel for AfmoeModel {
    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let mut xs = self.embed_tokens.forward(input_ids)?;
        if let Some(scale) = self.embed_scale {
            xs = (xs * scale)?;
        }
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

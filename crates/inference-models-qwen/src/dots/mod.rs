//! rednote dots.llm1 (`Dots1ForCausalLM`) and dots.ocr (`DotsOCRForCausalLM`).
//!
//! `dots.llm1` pairs Qwen3-style GQA attention with Q/K RMSNorm and DeepSeek-V3-style sigmoid
//! `noaux_tc` MoE routing (expert bias, `routed_scaling_factor`, `norm_topk_prob`, shared experts,
//! dense prefix layers).

pub mod ocr;

use std::sync::Arc;

use inference_quant::{QuantMethod, QuantizedConfig, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, IndexOp, Module, Result, Tensor};
use serde::Serialize;

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, Sdpa, SdpaParams},
    kv_cache::{EitherCache, NormalCache},
    layers::{RmsNorm, embedding},
    model::{IsqModel, ModelForwardContext, NormalLoadingMetadata, NormalModel},
    paged_attention::{AttentionImplementation, ModelConfigMetadata},
    serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
};

serde_default_fn!(f64, default_rms_norm_eps, 1e-6);
serde_default_fn!(f64, default_rope_theta, 50_000.0);
serde_default_fn!(f64, default_routed_scaling, 1.0);
serde_default_fn!(usize, default_first_k_dense, 1);
serde_default_fn!(usize, default_shared_experts, 2);
serde_default_fn!(bool, default_norm_topk_prob, true);

#[derive(Debug, Clone, Serialize, inference_json::FromJson)]
pub struct Dots1Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default)]
    pub head_dim: Option<usize>,
    pub max_position_embeddings: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,

    // MoE fields
    #[serde(default, alias = "num_experts")]
    pub n_routed_experts: usize,
    #[serde(default, alias = "top_k")]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_shared_experts", alias = "num_shared_experts")]
    pub n_shared_experts: usize,
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
    #[serde(default = "default_first_k_dense")]
    pub first_k_dense_replace: usize,
    #[serde(default = "default_routed_scaling")]
    pub routed_scaling_factor: f64,
    #[serde(default = "default_norm_topk_prob")]
    pub norm_topk_prob: bool,

    #[serde(default)]
    pub quantization_config: Option<QuantizedConfig>,
}

impl Dots1Config {
    pub fn num_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
            .filter(|&d| d > 0)
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.n_routed_experts > 1 && layer_idx >= self.first_k_dense_replace
    }

    pub fn expert_intermediate_size(&self) -> usize {
        self.moe_intermediate_size.unwrap_or(self.intermediate_size)
    }
}

fn apply_rope(xs: &Tensor, rope_theta: f64, offset: usize) -> Result<Tensor> {
    let (_, _, s, d) = xs.dims4()?;
    let half = d / 2;
    let d_f64 = f64::from(u32::try_from(d).map_err(inference_tensor::Error::wrap)?);
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| {
            let idx = f64::from(u32::try_from(i * 2).expect("head_dim fits u32"));
            #[allow(clippy::cast_possible_truncation)]
            {
                (1.0 / rope_theta.powf(idx / d_f64)) as f32
            }
        })
        .collect();
    let mut cos = Vec::with_capacity(s * half);
    let mut sin = Vec::with_capacity(s * half);
    for pos in offset..(offset + s) {
        let p = f64::from(u32::try_from(pos).map_err(inference_tensor::Error::wrap)?);
        for &f in &inv_freq {
            let angle = p * f64::from(f);
            #[allow(clippy::cast_possible_truncation)]
            {
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
    }
    let cos = Tensor::from_vec(cos, (1, 1, s, half), xs.device())?.to_dtype(xs.dtype())?;
    let sin = Tensor::from_vec(sin, (1, 1, s, half), xs.device())?.to_dtype(xs.dtype())?;
    let x1 = xs.narrow(D::Minus1, 0, half)?;
    let x2 = xs.narrow(D::Minus1, half, half)?;
    let r1 = (x1.broadcast_mul(&cos)? - x2.broadcast_mul(&sin)?)?;
    let r2 = (x1.broadcast_mul(&sin)? + x2.broadcast_mul(&cos)?)?;
    Tensor::cat(&[r1, r2], D::Minus1)
}

fn causal_mask(q_len: usize, k_len: usize, dtype: DType, device: &Device) -> Result<Tensor> {
    let offset = k_len.saturating_sub(q_len);
    let mut data = vec![f32::NEG_INFINITY; q_len * k_len];
    for r in 0..q_len {
        let q_pos = offset + r;
        for c in 0..=q_pos.min(k_len.saturating_sub(1)) {
            data[r * k_len + c] = 0.0;
        }
    }
    Tensor::from_vec(data, (1, 1, q_len, k_len), device)?.to_dtype(dtype)
}

struct Dots1Attention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_theta: f64,
    scale: f32,
}

impl Dots1Attention {
    fn new(cfg: &Dots1Config, vb: ShardedVarBuilder) -> Result<Self> {
        let num_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.num_kv_heads();
        let head_dim = cfg.head_dim();
        let q_out = num_heads * head_dim;
        let kv_out = num_kv_heads * head_dim;
        let scale_f64 =
            1.0 / f64::from(u32::try_from(head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;
        Ok(Self {
            q_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                q_out,
                &cfg.quantization_config,
                false,
                vb.pp("q_proj"),
            )?,
            k_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                kv_out,
                &cfg.quantization_config,
                false,
                vb.pp("k_proj"),
            )?,
            v_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                kv_out,
                &cfg.quantization_config,
                false,
                vb.pp("v_proj"),
            )?,
            o_proj: ReplicatedLayer::new(
                q_out,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("o_proj"),
            )?,
            q_norm: RmsNorm::new(head_dim, cfg.rms_norm_eps, vb.pp("q_norm"))?,
            k_norm: RmsNorm::new(head_dim, cfg.rms_norm_eps, vb.pp("k_norm"))?,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta: cfg.rope_theta,
            scale,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        kv_cache: &mut crate::kv_cache::KvCache,
        offset: usize,
    ) -> Result<Tensor> {
        let (b, s, _) = xs.dims3()?;
        let q = self
            .q_norm
            .forward(
                &self
                    .q_proj
                    .forward(xs)?
                    .reshape((b, s, self.num_heads, self.head_dim))?,
            )?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_norm
            .forward(&self.k_proj.forward(xs)?.reshape((
                b,
                s,
                self.num_kv_heads,
                self.head_dim,
            ))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let q = apply_rope(&q, self.rope_theta, offset)?;
        let k = apply_rope(&k, self.rope_theta, offset)?;
        let (k, v) = kv_cache.append(&k.contiguous()?, &v.contiguous()?)?;
        let k_len = k.dim(2)?;
        let mask = AttentionMask::Custom(causal_mask(s, k_len, q.dtype(), q.device())?);
        let sdpa_params = SdpaParams {
            n_kv_groups: self.num_heads / self.num_kv_heads,
            softcap: None,
            softmax_scale: self.scale,
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let attn = Sdpa
            .run_attention(&q, &k, &v, &mask, None, &sdpa_params)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&attn)
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("q_norm").add(&self.q_norm);
        uvb.pp("k_norm").add(&self.k_norm);
    }
}

struct Dots1Mlp {
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
}

impl Dots1Mlp {
    fn new(
        hidden_size: usize,
        intermediate_size: usize,
        qcfg: &Option<QuantizedConfig>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            gate_proj: ReplicatedLayer::new(
                hidden_size,
                intermediate_size,
                qcfg,
                false,
                vb.pp("gate_proj"),
            )?,
            up_proj: ReplicatedLayer::new(
                hidden_size,
                intermediate_size,
                qcfg,
                false,
                vb.pp("up_proj"),
            )?,
            down_proj: ReplicatedLayer::new(
                intermediate_size,
                hidden_size,
                qcfg,
                false,
                vb.pp("down_proj"),
            )?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = (self.gate_proj.forward(xs)?.silu()? * self.up_proj.forward(xs)?)?;
        self.down_proj.forward(&h)
    }
}

struct Dots1Moe {
    gate: Arc<dyn QuantMethod>,
    bias: Option<Vec<f32>>,
    experts: Vec<Dots1Mlp>,
    shared: Option<Dots1Mlp>,
    top_k: usize,
    scaling: f64,
    norm_topk: bool,
}

impl Dots1Moe {
    fn new(cfg: &Dots1Config, vb: ShardedVarBuilder) -> Result<Self> {
        let gate = ReplicatedLayer::new(
            cfg.hidden_size,
            cfg.n_routed_experts,
            &None,
            false,
            vb.pp("gate"),
        )?;
        let bias = if crate::layers::contains_tensor_or_weight_source(
            &vb.pp("gate"),
            "e_score_correction_bias",
        ) {
            Some(
                vb.pp("gate")
                    .set_dtype(DType::F32)
                    .get(cfg.n_routed_experts, "e_score_correction_bias")?
                    .to_vec1::<f32>()?,
            )
        } else {
            None
        };
        let exp_inter = cfg.expert_intermediate_size();
        let mut experts = Vec::with_capacity(cfg.n_routed_experts);
        for e in 0..cfg.n_routed_experts {
            experts.push(Dots1Mlp::new(
                cfg.hidden_size,
                exp_inter,
                &cfg.quantization_config,
                vb.pp("experts").pp(e),
            )?);
        }
        let shared = if cfg.n_shared_experts > 0 {
            Some(Dots1Mlp::new(
                cfg.hidden_size,
                exp_inter * cfg.n_shared_experts,
                &cfg.quantization_config,
                vb.pp("shared_experts"),
            )?)
        } else {
            None
        };
        Ok(Self {
            gate,
            bias,
            experts,
            shared,
            top_k: cfg.num_experts_per_tok.max(1).min(cfg.n_routed_experts),
            scaling: cfg.routed_scaling_factor,
            norm_topk: cfg.norm_topk_prob,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, h) = xs.dims3()?;
        let flat = xs.reshape((b * s, h))?;
        let logits = self.gate.forward(&flat)?.to_dtype(DType::F32)?;
        let raw_probs = inference_tensor::nn::ops::sigmoid(&logits)?.to_vec2::<f32>()?;
        let mut acc = Tensor::zeros((b * s, h), xs.dtype(), xs.device())?;
        for (tok, raw) in raw_probs.iter().enumerate() {
            let mut order: Vec<(usize, f32)> = raw
                .iter()
                .enumerate()
                .map(|(i, &r)| (i, r + self.bias.as_ref().map_or(0.0, |b| b[i])))
                .collect();
            order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let picked = &order[..self.top_k];
            let sum: f32 = if self.norm_topk {
                picked
                    .iter()
                    .map(|&(ei, _)| raw[ei])
                    .sum::<f32>()
                    .max(1e-12)
            } else {
                1.0
            };
            let t_in = flat.i(tok)?.unsqueeze(0)?;
            let mut t_out = Tensor::zeros((1, h), xs.dtype(), xs.device())?;
            for &(ei, _) in picked {
                let scale = f64::from(raw[ei] / sum) * self.scaling;
                t_out = (t_out + (self.experts[ei].forward(&t_in)? * scale)?)?;
            }
            acc = acc.slice_assign(&[tok..tok + 1, 0..h], &t_out)?;
        }
        let mut out = acc.reshape((b, s, h))?;
        if let Some(shared) = &self.shared {
            out = (out + shared.forward(xs)?)?;
        }
        Ok(out)
    }
}

enum Dots1Ffn {
    Dense(Dots1Mlp),
    Moe(Dots1Moe),
}

impl Dots1Ffn {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(d) => d.forward(xs),
            Self::Moe(m) => m.forward(xs),
        }
    }
}

struct Dots1Layer {
    input_layernorm: RmsNorm,
    attn: Dots1Attention,
    post_attention_layernorm: RmsNorm,
    mlp: Dots1Ffn,
}

impl Dots1Layer {
    fn new(cfg: &Dots1Config, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let mlp = if cfg.is_moe_layer(layer_idx) {
            Dots1Ffn::Moe(Dots1Moe::new(cfg, vb.pp("mlp"))?)
        } else {
            Dots1Ffn::Dense(Dots1Mlp::new(
                cfg.hidden_size,
                cfg.intermediate_size,
                &cfg.quantization_config,
                vb.pp("mlp"),
            )?)
        };
        Ok(Self {
            input_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            attn: Dots1Attention::new(cfg, vb.pp("self_attn"))?,
            post_attention_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            mlp,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        kv_cache: &mut crate::kv_cache::KvCache,
        offset: usize,
    ) -> Result<Tensor> {
        let h = (xs
            + self
                .attn
                .forward(&self.input_layernorm.forward(xs)?, kv_cache, offset)?)?;
        &h + self
            .mlp
            .forward(&self.post_attention_layernorm.forward(&h)?)?
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("input_layernorm").add(&self.input_layernorm);
        self.attn.residual_tensors(uvb.pp("self_attn"));
        uvb.pp("post_attention_layernorm")
            .add(&self.post_attention_layernorm);
    }
}

pub struct Dots1Model {
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<Dots1Layer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    dtype: DType,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    cfg: ModelConfigMetadata,
}

impl Dots1Model {
    pub fn new(
        cfg: &Dots1Config,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let vb_m = vb.pp("model");
        let embed_tokens = embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            vb_m.pp("embed_tokens"),
            &cfg.quantization_config,
        )?;
        let vb_l = vb_m.pp("layers");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Dots1Layer::new(cfg, i, vb_l.pp(i))?);
        }
        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb_m.pp("norm"))?;
        let lm_head = if cfg.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.vocab_size,
                &cfg.quantization_config,
                false,
                vb.pp("lm_head"),
            )?
        };
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            lm_head,
            dtype: vb.dtype(),
            device: normal_loading_metadata.real_device,
            cache: EitherCache::Normal(NormalCache::new(
                cfg.num_hidden_layers,
                cfg.max_position_embeddings,
            )),
            max_seq_len: cfg.max_position_embeddings,
            cfg: ModelConfigMetadata {
                max_seq_len: cfg.max_position_embeddings,
                num_layers: cfg.num_hidden_layers,
                hidden_size: cfg.hidden_size,
                num_kv_heads: cfg.num_kv_heads(),
                num_attn_heads: cfg.num_attention_heads,
                sliding_window: None,
                k_head_dim: cfg.head_dim(),
                v_head_dim: cfg.head_dim(),
                kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
            },
        })
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let offset = ctx.seqlen_offsets()[0];
        let cache = &mut self.cache.normal().0;
        let mut xs = self.embed_tokens.embedding_forward(input_ids, self.dtype)?;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(&xs, &mut cache[i], offset)?;
        }
        let xs = self.norm.forward(&xs)?;
        let xs = ctx.logits(&xs)?;
        ctx.lm_head(&*self.lm_head, &xs)
    }
}

impl crate::speculative::SpeculativeTargetMixin for Dots1Model {}

impl crate::model::BlockDiffusionMixin for Dots1Model {}

impl NormalModel for Dots1Model {
    fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        self.forward(input_ids, ctx)
    }

    fn cache(&self) -> &EitherCache {
        &self.cache
    }

    fn device(&self) -> &Device {
        &self.device
    }

    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    fn config(&self) -> &ModelConfigMetadata {
        &self.cfg
    }
}

impl IsqModel for Dots1Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_m = uvb.pp("model");
        uvb_m.pp("norm").add(&self.norm);
        for (i, layer) in self.layers.iter().enumerate() {
            layer.residual_tensors(uvb_m.pp("layers").pp(i));
        }
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for Dots1Model {}

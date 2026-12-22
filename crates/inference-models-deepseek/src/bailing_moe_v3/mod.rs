//! inclusionAI Ling 3.0 (`BailingMoeV3ForCausalLM`) and Ling 3.0 VL
//! (`BailingMoeV3VLForConditionalGeneration`): hybrid KDA linear attention + gated MLA full
//! attention with group-limited sigmoid MoE, plus the shared Qwen3-VL vision tower with a
//! norm-only merger and 2-layer projector MLP.

pub mod config;

use std::any::Any;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

use inference_nn::vision::qwen3_vl::Qwen3VLVisionModel;
use inference_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, IndexOp, Module, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, Sdpa, SdpaParams},
    kv_cache::{EitherCache, NormalCache},
    layers::{RmsNorm, embedding},
    media_inputs::media::place_token_features,
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel},
    paged_attention::{
        AttentionImplementation, ModelConfigMetadata, encoder_cache::EncoderCacheManager,
    },
    utils::unvarbuilder::UnVarBuilder,
};

pub use config::{BailingMoeV3Config, BailingMoeV3VlConfig};

const MODEL_VL: &str = "Ling3VL";
const ENCODER_CACHE_ENTRIES: usize = 32;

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

/// Gated MLA full attention with a head-wise sigmoid output gate (`o_gate_proj`).
struct GatedMla {
    q_a_proj: Arc<dyn QuantMethod>,
    q_a_layernorm: RmsNorm,
    q_b_proj: Arc<dyn QuantMethod>,
    kv_a_proj: Arc<dyn QuantMethod>,
    kv_a_layernorm: RmsNorm,
    kv_b_proj: Arc<dyn QuantMethod>,
    o_gate_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    num_heads: usize,
    q_head_dim: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    kv_lora_rank: usize,
    scale: f32,
}

impl GatedMla {
    fn new(cfg: &BailingMoeV3Config, vb: ShardedVarBuilder) -> Result<Self> {
        let q_head_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
        let q_out = cfg.num_attention_heads * q_head_dim;
        let kv_out = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let kv_b_out = cfg.num_attention_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim);
        let o_in = cfg.num_attention_heads * cfg.v_head_dim;
        let scale_f64 = 1.0
            / f64::from(u32::try_from(q_head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;
        Ok(Self {
            q_a_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.q_lora_rank,
                &cfg.quantization_config,
                false,
                vb.pp("q_a_proj"),
            )?,
            q_a_layernorm: RmsNorm::new(cfg.q_lora_rank, cfg.rms_norm_eps, vb.pp("q_a_layernorm"))?,
            q_b_proj: ReplicatedLayer::new(
                cfg.q_lora_rank,
                q_out,
                &cfg.quantization_config,
                false,
                vb.pp("q_b_proj"),
            )?,
            kv_a_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                kv_out,
                &cfg.quantization_config,
                false,
                vb.pp("kv_a_proj_with_mqa"),
            )?,
            kv_a_layernorm: RmsNorm::new(
                cfg.kv_lora_rank,
                cfg.rms_norm_eps,
                vb.pp("kv_a_layernorm"),
            )?,
            kv_b_proj: ReplicatedLayer::new(
                cfg.kv_lora_rank,
                kv_b_out,
                &cfg.quantization_config,
                false,
                vb.pp("kv_b_proj"),
            )?,
            o_gate_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.num_attention_heads,
                &cfg.quantization_config,
                false,
                vb.pp("o_gate_proj"),
            )?,
            o_proj: ReplicatedLayer::new(
                o_in,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("o_proj"),
            )?,
            num_heads: cfg.num_attention_heads,
            q_head_dim,
            qk_nope_head_dim: cfg.qk_nope_head_dim,
            qk_rope_head_dim: cfg.qk_rope_head_dim,
            v_head_dim: cfg.v_head_dim,
            kv_lora_rank: cfg.kv_lora_rank,
            scale,
        })
    }

    fn forward(&self, xs: &Tensor, kv_cache: &mut crate::kv_cache::KvCache) -> Result<Tensor> {
        let (b, s, _) = xs.dims3()?;
        let q = self
            .q_b_proj
            .forward(&self.q_a_layernorm.forward(&self.q_a_proj.forward(xs)?)?)?
            .reshape((b, s, self.num_heads, self.q_head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let kv_raw = self.kv_a_proj.forward(xs)?;
        let c_kv =
            self.kv_a_layernorm
                .forward(&kv_raw.narrow(D::Minus1, 0, self.kv_lora_rank)?)?;
        let k_rope = kv_raw
            .narrow(D::Minus1, self.kv_lora_rank, self.qk_rope_head_dim)?
            .unsqueeze(1)?
            .expand((b, self.num_heads, s, self.qk_rope_head_dim))?;
        let kv_b = self
            .kv_b_proj
            .forward(&c_kv)?
            .reshape((
                b,
                s,
                self.num_heads,
                self.qk_nope_head_dim + self.v_head_dim,
            ))?
            .transpose(1, 2)?;
        let k_nope = kv_b.narrow(D::Minus1, 0, self.qk_nope_head_dim)?;
        let v = kv_b
            .narrow(D::Minus1, self.qk_nope_head_dim, self.v_head_dim)?
            .contiguous()?;
        let k = Tensor::cat(&[k_nope, k_rope], D::Minus1)?.contiguous()?;
        let (k, v) = kv_cache.append(&k, &v)?;
        let k_len = k.dim(2)?;
        let mask = AttentionMask::Custom(causal_mask(s, k_len, q.dtype(), q.device())?);
        let sdpa_params = SdpaParams {
            n_kv_groups: 1,
            softcap: None,
            softmax_scale: self.scale,
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let attn = Sdpa
            .run_attention(&q, &k, &v, &mask, None, &sdpa_params)?
            .transpose(1, 2)?
            .contiguous()?;
        let gate = inference_tensor::nn::ops::sigmoid(&self.o_gate_proj.forward(xs)?)?
            .reshape((b, s, self.num_heads, 1))?;
        let gated = attn
            .broadcast_mul(&gate)?
            .reshape((b, s, self.num_heads * self.v_head_dim))?;
        self.o_proj.forward(&gated)
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("q_a_layernorm").add(&self.q_a_layernorm);
        uvb.pp("kv_a_layernorm").add(&self.kv_a_layernorm);
    }
}

/// Kimi Delta Attention (KDA) linear recurrence with safe decay gate lower bound.
struct BailingKda {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    g_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    num_heads: usize,
    head_dim: usize,
}

impl BailingKda {
    fn new(cfg: &BailingMoeV3Config, vb: ShardedVarBuilder) -> Result<Self> {
        let num_heads = cfg.num_attention_heads;
        let head_dim = cfg.v_head_dim;
        let inner = num_heads * head_dim;
        Ok(Self {
            q_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                inner,
                &cfg.quantization_config,
                false,
                vb.pp("q_proj"),
            )?,
            k_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                inner,
                &cfg.quantization_config,
                false,
                vb.pp("k_proj"),
            )?,
            v_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                inner,
                &cfg.quantization_config,
                false,
                vb.pp("v_proj"),
            )?,
            g_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                num_heads,
                &cfg.quantization_config,
                false,
                vb.pp("g_proj"),
            )?,
            o_proj: ReplicatedLayer::new(
                inner,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("o_proj"),
            )?,
            num_heads,
            head_dim,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, _) = xs.dims3()?;
        let q = self
            .q_proj
            .forward(xs)?
            .reshape((b, s, self.num_heads, self.head_dim))?;
        let k = self
            .k_proj
            .forward(xs)?
            .reshape((b, s, self.num_heads, self.head_dim))?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b, s, self.num_heads, self.head_dim))?;
        // Safe decay gate bounded in [0.01, 0.99] for numerical stability.
        let gate =
            ((inference_tensor::nn::ops::sigmoid(&self.g_proj.forward(xs)?)? * 0.98)? + 0.01)?;
        let mut state = Tensor::zeros(
            (b, self.num_heads, self.head_dim, self.head_dim),
            xs.dtype(),
            xs.device(),
        )?;
        let mut outs = Vec::with_capacity(s);
        for t in 0..s {
            let qt = q.i((.., t, .., ..))?;
            let kt = k.i((.., t, .., ..))?;
            let vt = v.i((.., t, .., ..))?;
            let gt = gate.i((.., t, ..))?.reshape((b, self.num_heads, 1, 1))?;
            let kv = kt.unsqueeze(3)?.matmul(&vt.unsqueeze(2)?)?;
            state = (state.broadcast_mul(&gt)? + kv)?;
            let ot = qt.unsqueeze(2)?.matmul(&state)?.squeeze(2)?;
            outs.push(ot.unsqueeze(1)?);
        }
        let y = Tensor::cat(&outs, 1)?.reshape((b, s, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&y)
    }
}

enum V3Mixer {
    Mla(GatedMla),
    Kda(BailingKda),
}

impl V3Mixer {
    fn forward(&self, xs: &Tensor, kv_cache: &mut crate::kv_cache::KvCache) -> Result<Tensor> {
        match self {
            Self::Mla(m) => m.forward(xs, kv_cache),
            Self::Kda(k) => k.forward(xs),
        }
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        if let Self::Mla(m) = self {
            m.residual_tensors(uvb);
        }
    }
}

struct V3Mlp {
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
}

impl V3Mlp {
    fn new(
        hidden_size: usize,
        intermediate_size: usize,
        qcfg: &Option<inference_quant::QuantizedConfig>,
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

struct V3Moe {
    gate: Arc<dyn QuantMethod>,
    experts: Vec<V3Mlp>,
    shared: Option<V3Mlp>,
    top_k: usize,
    n_group: usize,
    topk_group: usize,
    scaling: f64,
    norm_topk: bool,
}

impl V3Moe {
    fn new(cfg: &BailingMoeV3Config, vb: ShardedVarBuilder) -> Result<Self> {
        let gate = ReplicatedLayer::new(
            cfg.hidden_size,
            cfg.num_experts,
            &None,
            false,
            vb.pp("gate"),
        )?;
        let exp_inter = cfg.expert_intermediate_size();
        let mut experts = Vec::with_capacity(cfg.num_experts);
        for e in 0..cfg.num_experts {
            experts.push(V3Mlp::new(
                cfg.hidden_size,
                exp_inter,
                &cfg.quantization_config,
                vb.pp("experts").pp(e),
            )?);
        }
        let shared = if cfg.num_shared_experts > 0 {
            Some(V3Mlp::new(
                cfg.hidden_size,
                exp_inter * cfg.num_shared_experts,
                &cfg.quantization_config,
                vb.pp("shared_experts"),
            )?)
        } else {
            None
        };
        Ok(Self {
            gate,
            experts,
            shared,
            top_k: cfg.top_k.max(1).min(cfg.num_experts),
            n_group: cfg.n_group.max(1),
            topk_group: cfg.topk_group.max(1),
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
            let n = raw.len();
            let ng = self.n_group.min(n).max(1);
            let gs = n / ng;
            let allowed: Vec<usize> = if ng > 1 && self.topk_group < ng && gs > 0 {
                let mut g_scores: Vec<(usize, f32)> = (0..ng)
                    .map(|g| {
                        let slice = &raw[g * gs..(g + 1) * gs];
                        (g, slice.iter().copied().fold(f32::NEG_INFINITY, f32::max))
                    })
                    .collect();
                g_scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                let mut ids = Vec::with_capacity(self.topk_group * gs);
                for &(g, _) in g_scores.iter().take(self.topk_group) {
                    ids.extend(g * gs..(g + 1) * gs);
                }
                ids
            } else {
                (0..n).collect()
            };
            let mut cands: Vec<(usize, f32)> = allowed.into_iter().map(|i| (i, raw[i])).collect();
            cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let picked: Vec<usize> = cands.into_iter().take(self.top_k).map(|(i, _)| i).collect();
            let sum: f32 = if self.norm_topk {
                picked.iter().map(|&ei| raw[ei]).sum::<f32>().max(1e-12)
            } else {
                1.0
            };
            let t_in = flat.i(tok)?.unsqueeze(0)?;
            let mut t_out = Tensor::zeros((1, h), xs.dtype(), xs.device())?;
            for &ei in &picked {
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

enum V3Ffn {
    Dense(V3Mlp),
    Moe(V3Moe),
}

impl V3Ffn {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(d) => d.forward(xs),
            Self::Moe(m) => m.forward(xs),
        }
    }
}

struct V3Layer {
    input_layernorm: RmsNorm,
    mixer: V3Mixer,
    post_attention_layernorm: RmsNorm,
    mlp: V3Ffn,
}

impl V3Layer {
    fn new(cfg: &BailingMoeV3Config, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let mixer = if cfg.is_full_attention_layer(layer_idx) {
            V3Mixer::Mla(GatedMla::new(cfg, vb.pp("attention"))?)
        } else {
            V3Mixer::Kda(BailingKda::new(cfg, vb.pp("linear_attn"))?)
        };
        let mlp = if cfg.is_moe_layer(layer_idx) {
            V3Ffn::Moe(V3Moe::new(cfg, vb.pp("mlp"))?)
        } else {
            V3Ffn::Dense(V3Mlp::new(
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
            mixer,
            post_attention_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            mlp,
        })
    }

    fn forward(&self, xs: &Tensor, kv_cache: &mut crate::kv_cache::KvCache) -> Result<Tensor> {
        let h = (xs
            + self
                .mixer
                .forward(&self.input_layernorm.forward(xs)?, kv_cache)?)?;
        &h + self
            .mlp
            .forward(&self.post_attention_layernorm.forward(&h)?)?
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("input_layernorm").add(&self.input_layernorm);
        self.mixer.residual_tensors(uvb.pp("attention"));
        uvb.pp("post_attention_layernorm")
            .add(&self.post_attention_layernorm);
    }
}

pub struct BailingMoeV3Model {
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<V3Layer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    dtype: DType,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    cfg: ModelConfigMetadata,
}

impl BailingMoeV3Model {
    pub fn new(
        cfg: &BailingMoeV3Config,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let vb_m = vb.pp("model");
        let embed_tokens = embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            vb_m.pp("word_embeddings"),
            &cfg.quantization_config,
        )?;
        let vb_l = vb_m.pp("layers");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(V3Layer::new(cfg, i, vb_l.pp(i))?);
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
                num_kv_heads: cfg.num_attention_heads,
                num_attn_heads: cfg.num_attention_heads,
                sliding_window: None,
                k_head_dim: cfg.qk_nope_head_dim + cfg.qk_rope_head_dim,
                v_head_dim: cfg.v_head_dim,
                kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
            },
        })
    }

    pub fn get_input_embeddings(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens.embedding_forward(input_ids, self.dtype)
    }

    pub fn forward_embeds(
        &self,
        embeds: Tensor,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let cache = &mut self.cache.normal().0;
        let mut xs = embeds;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(&xs, &mut cache[i])?;
        }
        let xs = self.norm.forward(&xs)?;
        let xs = ctx.logits(&xs)?;
        ctx.lm_head(&*self.lm_head, &xs)
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let xs = self.get_input_embeddings(input_ids)?;
        self.forward_embeds(xs, ctx)
    }
}

impl crate::speculative::SpeculativeTargetMixin for BailingMoeV3Model {}

impl crate::model::BlockDiffusionMixin for BailingMoeV3Model {}

impl NormalModel for BailingMoeV3Model {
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

impl IsqModel for BailingMoeV3Model {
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

impl AnyMoeBaseModelMixin for BailingMoeV3Model {}

/// Ling 3.0 VL (`BailingMoeV3VLForConditionalGeneration`):
/// shared `Qwen3VLVisionModel` + top-level 2-layer projector MLP into `BailingMoeV3Model`.
pub struct BailingMoeV3VlModel {
    vision: Qwen3VLVisionModel,
    proj_fc1: Arc<dyn QuantMethod>,
    proj_fc2: Arc<dyn QuantMethod>,
    text: BailingMoeV3Model,
    image_token_id: u32,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
}

pub struct BailingMoeV3VlSpecificArgs {
    pub grid_thw: Option<Tensor>,
}

impl BailingMoeV3VlModel {
    pub fn new(
        cfg: &BailingMoeV3VlConfig,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let mut cfg = cfg.clone();
        cfg.propagate_quantization_config();
        let dev = normal_loading_metadata.real_device.clone();
        let tower_vb = vb.clone().without_lora_registry().set_device(dev);
        let vision = Qwen3VLVisionModel::new(&cfg.vision_config, tower_vb.pp("vision_tower"))?;
        let vis_out = cfg.vision_config.out_hidden_size;
        let text_h = cfg.text_config.hidden_size;
        let proj_vb = tower_vb.pp("multi_modal_projector");
        let proj_fc1 = ReplicatedLayer::new(
            vis_out,
            text_h,
            &cfg.quantization_config,
            false,
            proj_vb.pp("linear_fc1"),
        )?;
        let proj_fc2 = ReplicatedLayer::new(
            text_h,
            text_h,
            &cfg.quantization_config,
            false,
            proj_vb.pp("linear_fc2"),
        )?;
        let text = BailingMoeV3Model::new(
            &cfg.text_config,
            vb.pp("language_model"),
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self {
            vision,
            proj_fc1,
            proj_fc2,
            text,
            image_token_id: cfg.image_token_id,
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_ENTRIES))),
        })
    }

    pub fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        grid_thw: Option<&Tensor>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut embeds = self.text.get_input_embeddings(input_ids)?;
        let device = embeds.device().clone();
        if let (Some(pixel_values), Some(grid_thw)) = (pixel_values, grid_thw) {
            let (vis, _) = self.vision.forward(&pixel_values, grid_thw)?;
            let projected = self
                .proj_fc2
                .forward(&self.proj_fc1.forward(&vis)?.gelu()?)?
                .to_device(&device)?
                .to_dtype(embeds.dtype())?;
            embeds = place_token_features(
                &embeds,
                input_ids,
                self.image_token_id,
                &projected,
                MODEL_VL,
            )?;
        }
        self.text.forward_embeds(embeds, ctx)
    }
}

impl crate::speculative::SpeculativeTargetMixin for BailingMoeV3VlModel {}

impl crate::model::BlockDiffusionMixin for BailingMoeV3VlModel {}

impl MultimodalModel for BailingMoeV3VlModel {
    fn supports_packed_prefill(&self) -> bool {
        false
    }

    fn supports_mixed_media_batches(&self) -> bool {
        false
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let args: BailingMoeV3VlSpecificArgs = *model_specific_args
            .downcast()
            .expect("Cannot downcast into `BailingMoeV3VlSpecificArgs`");
        self.forward(input_ids, pixel_values, args.grid_thw.as_ref(), ctx)
    }

    fn cache(&self) -> &EitherCache {
        NormalModel::cache(&self.text)
    }

    fn device(&self) -> &Device {
        NormalModel::device(&self.text)
    }

    fn max_seq_len(&self) -> usize {
        NormalModel::max_seq_len(&self.text)
    }

    fn config(&self) -> &ModelConfigMetadata {
        NormalModel::config(&self.text)
    }

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(BailingMoeV3VlSpecificArgs { grid_thw: None })
    }

    fn encoder_cache(&self) -> Option<&Mutex<EncoderCacheManager>> {
        Some(&self.encoder_cache)
    }

    fn encoder_cache_counters(&self) -> Option<(Arc<AtomicUsize>, Arc<AtomicUsize>)> {
        Some(
            self.encoder_cache
                .lock()
                .expect("encoder cache poisoned")
                .counters(),
        )
    }
}

impl IsqModel for BailingMoeV3VlModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let mut tensors = self.text.residual_tensors();
        uvb.pp("vision_tower")
            .extend(self.vision.residual_tensors());
        tensors.extend(uvb.to_safetensors());
        tensors
    }
}

impl AnyMoeBaseModelMixin for BailingMoeV3VlModel {}

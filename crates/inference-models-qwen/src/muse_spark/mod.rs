//! Meta Muse Spark (`MuseSparkForConditionalGeneration`):
//! MoE sibling of Muse Glimmer with latent-space sigmoid MoE (`ffn_latent_down` /
//! `ffn_latent_up`, fused `gate_up_proj`), norm-preserving residual gates, weightless
//! per-head attention output RMSNorm, weightless post-attention norm, scale-then-normalize
//! post-FFN norm, optional Muse Glimmer vision tower reuse, and causal conv pyramid
//! waveform audio tower.

pub mod audio;
pub mod config;

use std::any::Any;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

use inference_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder, softcap};
use inference_tensor::{D, DType, Device, IndexOp, Module, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, Sdpa, SdpaParams},
    kv_cache::{EitherCache, NormalCache},
    layers::{RmsNorm, embedding},
    media_inputs::media::place_token_features,
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata, NormalModel},
    muse_glimmer::vision::VisionModel as MuseGlimmerVisionModel,
    paged_attention::{
        AttentionImplementation, ModelConfigMetadata, encoder_cache::EncoderCacheManager,
    },
    utils::unvarbuilder::UnVarBuilder,
};

pub use audio::MuseSparkAudioTower;
pub use config::{MuseSparkAudioConfig, MuseSparkConfig, MuseSparkTextConfig};

const MODEL: &str = "MuseSpark";
const ENCODER_CACHE_ENTRIES: usize = 32;

fn scaleless_rms_norm(xs: &Tensor, eps: f64) -> Result<Tensor> {
    let dtype = xs.dtype();
    let x = xs.to_dtype(DType::F32)?;
    let var = x.sqr()?.mean_keepdim(D::Minus1)?;
    let inv = (&var + eps)?.recip()?.sqrt()?;
    x.broadcast_mul(&inv)?.to_dtype(dtype)
}

fn causal_mask(
    q_len: usize,
    k_len: usize,
    window: Option<usize>,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    let offset = k_len.saturating_sub(q_len);
    let mut data = vec![f32::NEG_INFINITY; q_len * k_len];
    for r in 0..q_len {
        let q_pos = offset + r;
        let start = window.map_or(0, |w| (q_pos + 1).saturating_sub(w));
        for c in start..=q_pos.min(k_len.saturating_sub(1)) {
            data[r * k_len + c] = 0.0;
        }
    }
    Tensor::from_vec(data, (1, 1, q_len, k_len), device)?.to_dtype(dtype)
}

/// Half-split (`rotate_half`) RoPE matching Muse Spark Q/K storage.
fn apply_rotate_half_rope(xs: &Tensor, rope_theta: f64, offset: usize) -> Result<Tensor> {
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

/// Norm-preserving residual gate:
/// `beta = sigmoid(w / T)`, `alpha = sqrt(max(sigmoid(-w) * (1 + beta), 1e-3))`.
fn residual_gate_blend(x: &Tensor, branch: &Tensor, w: f32, temp: f64) -> Result<Tensor> {
    let t = temp.max(1e-6);
    let wf = f64::from(w);
    let beta = 1.0 / (1.0 + (-wf / t).exp());
    let sig_neg = 1.0 / (1.0 + wf.exp());
    let alpha = (sig_neg * (1.0 + beta)).max(1e-3).sqrt();
    (x * alpha)? + (branch * beta)?
}

struct MuseSparkAttention {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_gate_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    is_sliding: bool,
    window: Option<usize>,
    rope_theta: f64,
    qk_scale_factor: f64,
    rms_norm_eps: f64,
    scale: f32,
}

impl MuseSparkAttention {
    fn new(cfg: &MuseSparkTextConfig, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let q_out = cfg.num_attention_heads * cfg.head_dim;
        let kv_out = cfg.num_key_value_heads * cfg.head_dim;
        let scale_f64 = 1.0
            / f64::from(u32::try_from(cfg.head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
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
            o_gate_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.num_attention_heads,
                &cfg.quantization_config,
                false,
                vb.pp("o_gate_proj"),
            )?,
            o_proj: ReplicatedLayer::new(
                q_out,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("o_proj"),
            )?,
            num_q_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            is_sliding: cfg.is_sliding_layer(layer_idx),
            window: cfg.window_for_layer(layer_idx),
            rope_theta: cfg.rope_theta,
            qk_scale_factor: cfg.qk_scale_factor,
            rms_norm_eps: cfg.rms_norm_eps,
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
        let mut q = self
            .q_proj
            .forward(xs)?
            .reshape((b, s, self.num_q_heads, self.head_dim))?
            .transpose(1, 2)?;
        let mut k = self
            .k_proj
            .forward(xs)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        // Synthesized QK-norm carrying qk_scale_factor.
        q = (scaleless_rms_norm(&q, self.rms_norm_eps)? * self.qk_scale_factor)?;
        k = (scaleless_rms_norm(&k, self.rms_norm_eps)? * self.qk_scale_factor)?;

        // SWA layers use RoPE (rotate_half); global layers are NoPE.
        if self.is_sliding {
            q = apply_rotate_half_rope(&q, self.rope_theta, offset)?;
            k = apply_rotate_half_rope(&k, self.rope_theta, offset)?;
        }
        let q = q.contiguous()?;
        let k = k.contiguous()?;
        let (k, v) = kv_cache.append(&k, &v)?;
        let k_len = k.dim(2)?;

        let mask =
            AttentionMask::Custom(causal_mask(s, k_len, self.window, q.dtype(), q.device())?);
        let params = SdpaParams {
            n_kv_groups: (self.num_q_heads / self.num_kv_heads).max(1),
            softcap: None,
            softmax_scale: self.scale,
            sliding_window: self.window,
            sinks: None,
            chunk: None,
        };
        let attn = Sdpa
            .run_attention(&q, &k, &v, &mask, None, &params)?
            .transpose(1, 2)?
            .contiguous()?;
        // Weightless per-head RMSNorm before sigmoid output gate.
        let normed = scaleless_rms_norm(&attn, self.rms_norm_eps)?;
        let gate = inference_tensor::nn::ops::sigmoid(&self.o_gate_proj.forward(xs)?)?
            .reshape((b, s, self.num_q_heads, 1))?;
        let gated =
            normed
                .broadcast_mul(&gate)?
                .reshape((b, s, self.num_q_heads * self.head_dim))?;
        self.o_proj.forward(&gated)
    }
}

struct LatentExpert {
    gate_up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
    intermediate_size: usize,
}

impl LatentExpert {
    fn new(
        moe_hidden_size: usize,
        moe_intermediate_size: usize,
        qcfg: &Option<inference_quant::QuantizedConfig>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            gate_up_proj: ReplicatedLayer::new(
                moe_hidden_size,
                moe_intermediate_size * 2,
                qcfg,
                false,
                vb.pp("gate_up_proj"),
            )?,
            down_proj: ReplicatedLayer::new(
                moe_intermediate_size,
                moe_hidden_size,
                qcfg,
                false,
                vb.pp("down_proj"),
            )?,
            intermediate_size: moe_intermediate_size,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let gu = self.gate_up_proj.forward(xs)?;
        let gate = gu.narrow(D::Minus1, 0, self.intermediate_size)?;
        let up = gu.narrow(D::Minus1, self.intermediate_size, self.intermediate_size)?;
        let h = (gate.silu()? * up)?;
        self.down_proj.forward(&h)
    }
}

struct MuseSparkLatentMoe {
    router: Arc<dyn QuantMethod>,
    latent_down: Arc<dyn QuantMethod>,
    pre_expert_norm: RmsNorm,
    experts: Vec<LatentExpert>,
    post_expert_norm: RmsNorm,
    latent_up: Arc<dyn QuantMethod>,
    top_k: usize,
    output_multiplier: f64,
    routed_scaling: f64,
    norm_topk: bool,
}

impl MuseSparkLatentMoe {
    fn new(cfg: &MuseSparkTextConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let router = ReplicatedLayer::new(
            cfg.hidden_size,
            cfg.moe_num_experts,
            &None,
            false,
            vb.pp("router"),
        )?;
        let latent_down = ReplicatedLayer::new(
            cfg.hidden_size,
            cfg.moe_hidden_size,
            &cfg.quantization_config,
            false,
            vb.pp("ffn_latent_down"),
        )?;
        let pre_expert_norm = RmsNorm::new(
            cfg.moe_hidden_size,
            cfg.rms_norm_eps,
            vb.pp("pre_expert_norm"),
        )?;
        let mut experts = Vec::with_capacity(cfg.moe_num_experts);
        for e in 0..cfg.moe_num_experts {
            experts.push(LatentExpert::new(
                cfg.moe_hidden_size,
                cfg.moe_intermediate_size,
                &cfg.quantization_config,
                vb.pp("experts").pp(e),
            )?);
        }
        let post_expert_norm = RmsNorm::new(
            cfg.moe_hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_expert_norm"),
        )?;
        let latent_up = ReplicatedLayer::new(
            cfg.moe_hidden_size,
            cfg.hidden_size,
            &cfg.quantization_config,
            false,
            vb.pp("ffn_latent_up"),
        )?;
        Ok(Self {
            router,
            latent_down,
            pre_expert_norm,
            experts,
            post_expert_norm,
            latent_up,
            top_k: cfg.moe_top_k.max(1).min(cfg.moe_num_experts),
            output_multiplier: cfg.output_multiplier,
            routed_scaling: cfg.routed_scaling_factor,
            norm_topk: cfg.norm_topk_prob,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, h) = xs.dims3()?;
        let flat = xs.reshape((b * s, h))?;
        // Router reads the full residual stream; logits scaled by output_multiplier, sigmoid gated.
        let logits = (self.router.forward(&flat)?.to_dtype(DType::F32)? * self.output_multiplier)?;
        let probs = inference_tensor::nn::ops::sigmoid(&logits)?.to_vec2::<f32>()?;

        // Experts run in the narrower latent space.
        let latent = self
            .pre_expert_norm
            .forward(&self.latent_down.forward(&flat)?)?;
        let d_lat = latent.dim(1)?;
        let mut acc = Tensor::zeros((b * s, d_lat), latent.dtype(), latent.device())?;
        for (tok, raw) in probs.iter().enumerate() {
            let mut order: Vec<(usize, f32)> = raw.iter().copied().enumerate().collect();
            order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let picked = &order[..self.top_k];
            let sum: f32 = if self.norm_topk {
                picked.iter().map(|&(_, v)| v).sum::<f32>().max(1e-12)
            } else {
                1.0
            };
            let t_in = latent.i(tok)?.unsqueeze(0)?;
            let mut t_out = Tensor::zeros((1, d_lat), latent.dtype(), latent.device())?;
            for &(ei, val) in picked {
                let scale = f64::from(val / sum) * self.routed_scaling;
                t_out = (t_out + (self.experts[ei].forward(&t_in)? * scale)?)?;
            }
            acc = acc.slice_assign(&[tok..tok + 1, 0..d_lat], &t_out)?;
        }
        let up = self
            .latent_up
            .forward(&self.post_expert_norm.forward(&acc)?)?;
        up.reshape((b, s, h))
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("pre_expert_norm").add(&self.pre_expert_norm);
        uvb.pp("post_expert_norm").add(&self.post_expert_norm);
    }
}

struct MuseSparkLayer {
    input_layernorm: RmsNorm,
    attn: MuseSparkAttention,
    attn_res_gate: f32,
    post_attention_layernorm: RmsNorm,
    moe: MuseSparkLatentMoe,
    post_ffn_scale: Tensor,
    ffn_res_gate: f32,
    rms_norm_eps: f64,
    post_norm_eps: f64,
    gate_temp: f64,
}

impl MuseSparkLayer {
    fn new(cfg: &MuseSparkTextConfig, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let attn_res_gate = vb
            .clone()
            .set_dtype(DType::F32)
            .get(1, "attn_res_gate")
            .and_then(|t| t.to_vec1::<f32>())
            .map_or(0.0, |v| v[0]);
        let ffn_res_gate = vb
            .clone()
            .set_dtype(DType::F32)
            .get(1, "ffn_res_gate")
            .and_then(|t| t.to_vec1::<f32>())
            .map_or(0.0, |v| v[0]);
        let post_ffn_scale = vb
            .clone()
            .set_dtype(DType::F32)
            .get(cfg.hidden_size, "post_ffn_scale")
            .unwrap_or_else(|_| {
                Tensor::ones(cfg.hidden_size, DType::F32, vb.device()).expect("ones")
            });
        Ok(Self {
            input_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            attn: MuseSparkAttention::new(cfg, layer_idx, vb.pp("self_attn"))?,
            attn_res_gate,
            post_attention_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            moe: MuseSparkLatentMoe::new(cfg, vb.pp("mlp"))?,
            post_ffn_scale,
            ffn_res_gate,
            rms_norm_eps: cfg.rms_norm_eps,
            post_norm_eps: cfg.post_norm_eps,
            gate_temp: cfg.residual_gate_temperature,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        kv_cache: &mut crate::kv_cache::KvCache,
        offset: usize,
    ) -> Result<Tensor> {
        let attn_out = self
            .attn
            .forward(&self.input_layernorm.forward(xs)?, kv_cache, offset)?;
        // Weightless post-attention norm.
        let attn_out = scaleless_rms_norm(&attn_out, self.rms_norm_eps)?;
        let h = residual_gate_blend(xs, &attn_out, self.attn_res_gate, self.gate_temp)?;

        let moe_out = self
            .moe
            .forward(&self.post_attention_layernorm.forward(&h)?)?;
        // Scale then normalize with separate post_norm_eps.
        let scaled = moe_out.broadcast_mul(&self.post_ffn_scale.to_dtype(moe_out.dtype())?)?;
        let moe_normed = scaleless_rms_norm(&scaled, self.post_norm_eps)?;
        residual_gate_blend(&h, &moe_normed, self.ffn_res_gate, self.gate_temp)
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("input_layernorm").add(&self.input_layernorm);
        uvb.pp("post_attention_layernorm")
            .add(&self.post_attention_layernorm);
        self.moe.residual_tensors(uvb.pp("mlp"));
    }
}

pub struct MuseSparkTextModel {
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<MuseSparkLayer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    output_multiplier: f64,
    softcap_value: f64,
    dtype: DType,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    cfg: ModelConfigMetadata,
}

impl MuseSparkTextModel {
    pub fn new(
        cfg: &MuseSparkTextConfig,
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
            layers.push(MuseSparkLayer::new(cfg, i, vb_l.pp(i))?);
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
            output_multiplier: cfg.output_multiplier,
            softcap_value: cfg.final_logit_softcapping,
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
                num_kv_heads: cfg.num_key_value_heads,
                num_attn_heads: cfg.num_attention_heads,
                sliding_window: cfg.sliding_window,
                k_head_dim: cfg.head_dim,
                v_head_dim: cfg.head_dim,
                kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
            },
        })
    }

    pub fn get_input_embeddings(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.embed_tokens.embedding_forward(input_ids, self.dtype)
    }

    pub fn forward_embeds(
        &self,
        mut xs: Tensor,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let offset = ctx.seqlen_offsets()[0];
        let cache = &mut self.cache.normal().0;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(&xs, &mut cache[i], offset)?;
        }
        let xs = self.norm.forward(&xs)?;
        let xs = ctx.logits(&xs)?;
        let logits = ctx.lm_head(&*self.lm_head, &xs)?;
        let dtype = logits.dtype();
        #[allow(clippy::cast_possible_truncation)]
        let cap = self.softcap_value as f32;
        softcap(&(logits * self.output_multiplier)?, cap)?.to_dtype(dtype)
    }

    pub fn forward(&self, input_ids: &Tensor, ctx: &mut ModelForwardContext<'_>) -> Result<Tensor> {
        let xs = self.get_input_embeddings(input_ids)?;
        self.forward_embeds(xs, ctx)
    }
}

impl crate::speculative::SpeculativeTargetMixin for MuseSparkTextModel {}

impl crate::model::BlockDiffusionMixin for MuseSparkTextModel {}

impl NormalModel for MuseSparkTextModel {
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

impl IsqModel for MuseSparkTextModel {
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

impl AnyMoeBaseModelMixin for MuseSparkTextModel {}

#[derive(Default)]
pub struct MuseSparkSpecificArgs {
    pub image_grids: Vec<[usize; 3]>,
    pub audio_waveform: Option<Tensor>,
}

pub struct MuseSparkModel {
    vision: Option<MuseGlimmerVisionModel>,
    audio: Option<MuseSparkAudioTower>,
    text: MuseSparkTextModel,
    image_token_id: u32,
    audio_token_id: Option<u32>,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
}

impl MuseSparkModel {
    pub fn new(
        cfg: &MuseSparkConfig,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let mut cfg = cfg.clone();
        cfg.propagate_quantization_config();
        let dev = normal_loading_metadata.real_device.clone();
        let tower_vb = vb.clone().without_lora_registry().set_device(dev);
        let comm = normal_loading_metadata.mapper.get_comm_for(0)?;
        let vision = match &cfg.vision_config {
            Some(vcfg) => Some(MuseGlimmerVisionModel::new(
                vcfg,
                tower_vb.clone(),
                &comm,
                false,
            )?),
            None => None,
        };
        let audio = match &cfg.audio_config {
            Some(acfg) => Some(MuseSparkAudioTower::new(
                acfg,
                cfg.text_config.hidden_size,
                tower_vb.pp("audio_tower"),
            )?),
            None => None,
        };
        let text = MuseSparkTextModel::new(
            &cfg.text_config,
            vb.pp("language_model"),
            normal_loading_metadata,
            attention_mechanism,
        )?;
        Ok(Self {
            vision,
            audio,
            text,
            image_token_id: cfg.image_token_id,
            audio_token_id: cfg.audio_token_id,
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_ENTRIES))),
        })
    }

    pub fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        image_grids: &[[usize; 3]],
        audio_waveform: Option<Tensor>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut embeds = self.text.get_input_embeddings(input_ids)?;
        let device = embeds.device().clone();
        if let (Some(vision), Some(pixel_values)) = (&self.vision, pixel_values) {
            let flat_grids: Vec<u32> = image_grids
                .iter()
                .flat_map(|g| g.iter().map(|&v| u32::try_from(v).unwrap_or(0)))
                .collect();
            let grid_thw = Tensor::from_vec(flat_grids, (image_grids.len(), 3), &device)?;
            let feats = vision
                .forward(&pixel_values, &grid_thw, false)?
                .to_device(&device)?
                .to_dtype(embeds.dtype())?;
            embeds = place_token_features(&embeds, input_ids, self.image_token_id, &feats, MODEL)?;
        }
        if let (Some(audio), Some(wave), Some(audio_tok)) =
            (&self.audio, audio_waveform, self.audio_token_id)
        {
            let feats = audio
                .forward(&wave)?
                .to_device(&device)?
                .to_dtype(embeds.dtype())?;
            embeds = place_token_features(&embeds, input_ids, audio_tok, &feats, MODEL)?;
        }
        self.text.forward_embeds(embeds, ctx)
    }
}

impl crate::speculative::SpeculativeTargetMixin for MuseSparkModel {}

impl crate::model::BlockDiffusionMixin for MuseSparkModel {}

impl MultimodalModel for MuseSparkModel {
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
        let (image_grids, audio_waveform) = model_specific_args
            .downcast_ref::<MuseSparkSpecificArgs>()
            .map_or((Vec::new(), None), |a| {
                (a.image_grids.clone(), a.audio_waveform.clone())
            });
        self.forward(input_ids, pixel_values, &image_grids, audio_waveform, ctx)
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
        Box::new(MuseSparkSpecificArgs::default())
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

impl IsqModel for MuseSparkModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let mut tensors = self.text.residual_tensors();
        if let Some(vision) = &self.vision {
            uvb.pp("vision_tower").extend(vision.residual_tensors());
        }
        if let Some(audio) = &self.audio {
            uvb.pp("audio_tower").extend(audio.residual_tensors());
        }
        tensors.extend(uvb.to_safetensors());
        tensors
    }
}

impl AnyMoeBaseModelMixin for MuseSparkModel {}

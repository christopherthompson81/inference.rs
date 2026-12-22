//! OpenBMB MiniCPM-V 4.6 / 4.7 / MiniCPM-OCR 1.0
//! (`MiniCPMV4_6ForConditionalGeneration`, `MiniCPMV4_7ForConditionalGeneration`,
//! `MiniCPMOcrForConditionalGeneration`):
//! SigLIP body with optional mid-layer 2x2 window ViT merger (`insert_layer_id`, skipped in
//! `"4x"` mode) and final erf-GELU `DownsampleMLP` merger over a Qwen3.5 dense/MoE text tower.

pub mod config;
pub mod vision;

use std::any::Any;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

use inference_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, IndexOp, Module, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, Sdpa, SdpaParams},
    kv_cache::{EitherCache, NormalCache},
    layers::{RmsNorm, embedding},
    media_inputs::media::place_token_features,
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata},
    paged_attention::{
        AttentionImplementation, ModelConfigMetadata, encoder_cache::EncoderCacheManager,
    },
    utils::unvarbuilder::UnVarBuilder,
};

pub use config::{MiniCpmVConfig, MiniCpmVTextConfig, MiniCpmVVisionConfig};
pub use vision::MiniCpmV4VisionModel;

const MODEL: &str = "MiniCPMV";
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

struct TextAttn {
    q_proj: Arc<dyn QuantMethod>,
    k_proj: Arc<dyn QuantMethod>,
    v_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_theta: f64,
    scale: f32,
}

impl TextAttn {
    fn new(cfg: &MiniCpmVTextConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let nq = cfg.num_attention_heads;
        let nkv = cfg.kv_heads();
        let hd = cfg.head_dim();
        let scale_f64 =
            1.0 / f64::from(u32::try_from(hd).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;
        Ok(Self {
            q_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                nq * hd,
                &cfg.quantization_config,
                false,
                vb.pp("q_proj"),
            )?,
            k_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                nkv * hd,
                &cfg.quantization_config,
                false,
                vb.pp("k_proj"),
            )?,
            v_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                nkv * hd,
                &cfg.quantization_config,
                false,
                vb.pp("v_proj"),
            )?,
            o_proj: ReplicatedLayer::new(
                nq * hd,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("o_proj"),
            )?,
            num_q_heads: nq,
            num_kv_heads: nkv,
            head_dim: hd,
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
            .q_proj
            .forward(xs)?
            .reshape((b, s, self.num_q_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self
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
        let q = apply_rope(&q, self.rope_theta, offset)?.contiguous()?;
        let k = apply_rope(&k, self.rope_theta, offset)?.contiguous()?;
        let (k, v) = kv_cache.append(&k, &v)?;
        let k_len = k.dim(2)?;
        let mask = AttentionMask::Custom(causal_mask(s, k_len, q.dtype(), q.device())?);
        let params = SdpaParams {
            n_kv_groups: (self.num_q_heads / self.num_kv_heads).max(1),
            softcap: None,
            softmax_scale: self.scale,
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let attn = Sdpa
            .run_attention(&q, &k, &v, &mask, None, &params)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.num_q_heads * self.head_dim))?;
        self.o_proj.forward(&attn)
    }
}

struct SwiGluMlp {
    gate_proj: Arc<dyn QuantMethod>,
    up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
}

impl SwiGluMlp {
    fn new(
        hidden: usize,
        inter: usize,
        qcfg: &Option<inference_quant::QuantizedConfig>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        Ok(Self {
            gate_proj: ReplicatedLayer::new(hidden, inter, qcfg, false, vb.pp("gate_proj"))?,
            up_proj: ReplicatedLayer::new(hidden, inter, qcfg, false, vb.pp("up_proj"))?,
            down_proj: ReplicatedLayer::new(inter, hidden, qcfg, false, vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = (self.gate_proj.forward(xs)?.silu()? * self.up_proj.forward(xs)?)?;
        self.down_proj.forward(&h)
    }
}

struct SparseMoe {
    gate: Arc<dyn QuantMethod>,
    experts: Vec<SwiGluMlp>,
    top_k: usize,
}

impl SparseMoe {
    fn new(cfg: &MiniCpmVTextConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let gate = ReplicatedLayer::new(
            cfg.hidden_size,
            cfg.n_routed_experts,
            &None,
            false,
            vb.pp("gate"),
        )?;
        let ei = cfg.expert_intermediate_size();
        let mut experts = Vec::with_capacity(cfg.n_routed_experts);
        for e in 0..cfg.n_routed_experts {
            experts.push(SwiGluMlp::new(
                cfg.hidden_size,
                ei,
                &cfg.quantization_config,
                vb.pp("experts").pp(e),
            )?);
        }
        Ok(Self {
            gate,
            experts,
            top_k: cfg.num_experts_per_tok.max(1).min(cfg.n_routed_experts),
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, h) = xs.dims3()?;
        let flat = xs.reshape((b * s, h))?;
        let probs = inference_tensor::nn::ops::softmax_last_dim(
            &self.gate.forward(&flat)?.to_dtype(DType::F32)?,
        )?
        .to_vec2::<f32>()?;
        let mut acc = Tensor::zeros((b * s, h), xs.dtype(), xs.device())?;
        for (tok, row) in probs.iter().enumerate() {
            let mut order: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
            order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let picked = &order[..self.top_k];
            let sum: f32 = picked.iter().map(|&(_, v)| v).sum::<f32>().max(1e-12);
            let t_in = flat.i(tok)?.unsqueeze(0)?;
            let mut t_out = Tensor::zeros((1, h), xs.dtype(), xs.device())?;
            for &(ei, val) in picked {
                t_out = (t_out + (self.experts[ei].forward(&t_in)? * f64::from(val / sum))?)?;
            }
            acc = acc.slice_assign(&[tok..tok + 1, 0..h], &t_out)?;
        }
        acc.reshape((b, s, h))
    }
}

enum TextFfn {
    Dense(SwiGluMlp),
    Moe(SparseMoe),
}

impl TextFfn {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(d) => d.forward(xs),
            Self::Moe(m) => m.forward(xs),
        }
    }
}

struct TextLayer {
    input_layernorm: RmsNorm,
    attn: TextAttn,
    post_attention_layernorm: RmsNorm,
    mlp: TextFfn,
}

impl TextLayer {
    fn new(cfg: &MiniCpmVTextConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let mlp = if cfg.is_moe() {
            TextFfn::Moe(SparseMoe::new(cfg, vb.pp("mlp"))?)
        } else {
            TextFfn::Dense(SwiGluMlp::new(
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
            attn: TextAttn::new(cfg, vb.pp("self_attn"))?,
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
        uvb.pp("post_attention_layernorm")
            .add(&self.post_attention_layernorm);
    }
}

pub struct MiniCpmVModel {
    vision: MiniCpmV4VisionModel,
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<TextLayer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    image_token_id: u32,
    dtype: DType,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    cfg: ModelConfigMetadata,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
}

impl MiniCpmVModel {
    pub fn new(
        cfg: &MiniCpmVConfig,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let mut cfg = cfg.clone();
        cfg.propagate_quantization_config();
        let dev = normal_loading_metadata.real_device;
        let vb_m = vb.pp("model");
        let vis_vb = vb.clone().without_lora_registry().set_device(dev.clone());
        let vision = MiniCpmV4VisionModel::new(
            &cfg.vision_config,
            cfg.text_config.hidden_size,
            vis_vb.pp("vision_tower"),
        )?;
        let tc = &cfg.text_config;
        let vb_lm = vb_m.pp("language_model");
        let embed_tokens = embedding(
            tc.vocab_size,
            tc.hidden_size,
            vb_lm.pp("embed_tokens"),
            &tc.quantization_config,
        )?;
        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for i in 0..tc.num_hidden_layers {
            layers.push(TextLayer::new(tc, vb_lm.pp("layers").pp(i))?);
        }
        let norm = RmsNorm::new(tc.hidden_size, tc.rms_norm_eps, vb_lm.pp("norm"))?;
        let lm_head = if tc.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            ReplicatedLayer::new(
                tc.hidden_size,
                tc.vocab_size,
                &tc.quantization_config,
                false,
                vb.pp("lm_head"),
            )?
        };
        Ok(Self {
            vision,
            embed_tokens,
            layers,
            norm,
            lm_head,
            image_token_id: u32::try_from(cfg.image_token_id)
                .map_err(inference_tensor::Error::wrap)?,
            dtype: vb.dtype(),
            device: dev,
            cache: EitherCache::Normal(NormalCache::new(
                tc.num_hidden_layers,
                tc.max_position_embeddings,
            )),
            max_seq_len: tc.max_position_embeddings,
            cfg: ModelConfigMetadata {
                max_seq_len: tc.max_position_embeddings,
                num_layers: tc.num_hidden_layers,
                hidden_size: tc.hidden_size,
                num_kv_heads: tc.kv_heads(),
                num_attn_heads: tc.num_attention_heads,
                sliding_window: None,
                k_head_dim: tc.head_dim(),
                v_head_dim: tc.head_dim(),
                kv_cache_layout: crate::paged_attention::KvCacheLayout::Standard,
            },
            encoder_cache: Arc::new(Mutex::new(EncoderCacheManager::new(ENCODER_CACHE_ENTRIES))),
        })
    }

    pub fn forward(
        &self,
        input_ids: &Tensor,
        pixel_values: Option<Tensor>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut xs = self.embed_tokens.embedding_forward(input_ids, self.dtype)?;
        if let Some(pixel_values) = pixel_values {
            let feats = self
                .vision
                .forward(&pixel_values)?
                .to_device(xs.device())?
                .to_dtype(xs.dtype())?;
            xs = place_token_features(&xs, input_ids, self.image_token_id, &feats, MODEL)?;
        }
        let offset = ctx.seqlen_offsets()[0];
        let cache = &mut self.cache.normal().0;
        for (i, layer) in self.layers.iter().enumerate() {
            xs = layer.forward(&xs, &mut cache[i], offset)?;
        }
        let xs = self.norm.forward(&xs)?;
        let xs = ctx.logits(&xs)?;
        ctx.lm_head(&*self.lm_head, &xs)
    }
}

impl crate::speculative::SpeculativeTargetMixin for MiniCpmVModel {}
impl crate::model::BlockDiffusionMixin for MiniCpmVModel {}

impl MultimodalModel for MiniCpmVModel {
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
        _model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        self.forward(input_ids, pixel_values, ctx)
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

    fn default_model_specific_args(&self, _input_ids: &Tensor) -> Box<dyn Any> {
        Box::new(())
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

impl IsqModel for MiniCpmVModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp("vision_tower")
            .extend(self.vision.residual_tensors());
        let uvb_lm = uvb.pp("model").pp("language_model");
        uvb_lm.pp("norm").add(&self.norm);
        for (i, layer) in self.layers.iter().enumerate() {
            layer.residual_tensors(uvb_lm.pp("layers").pp(i));
        }
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for MiniCpmVModel {}

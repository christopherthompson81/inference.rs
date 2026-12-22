//! Microsoft Phi-4-reasoning-vision (`Phi4ForCausalLMV`, `model_type: phi4-siglip`):
//! plain Phi-3 text decoder (fused `qkv_proj` and `gate_up_proj`, no RoPE scaling) paired
//! with a SigLIP2 NaFlex vision tower (`hidden_states[-2]`, linear patch embedding, bilinearly
//! resized 2D position embeddings) and a 2-layer GELU MLP projector (`mm_projector.0` / `.2`).

pub mod config;
pub mod vision;

use std::any::Any;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

use inference_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::nn::{Linear, Module};
use inference_tensor::{D, DType, Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, Sdpa, SdpaParams},
    kv_cache::{EitherCache, NormalCache},
    layers::{self, RmsNorm, embedding},
    media_inputs::media::place_token_features,
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata},
    paged_attention::{
        AttentionImplementation, ModelConfigMetadata, encoder_cache::EncoderCacheManager,
    },
    utils::unvarbuilder::UnVarBuilder,
};

pub use config::{Phi4TextConfig, Phi4VisionConfig, Siglip2VisionConfig};
pub use vision::Siglip2NaflexVisionModel;

const MODEL: &str = "Phi4Vision";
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

struct Phi3Attn {
    qkv_proj: Arc<dyn QuantMethod>,
    o_proj: Arc<dyn QuantMethod>,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_theta: f64,
    scale: f32,
}

impl Phi3Attn {
    fn new(cfg: &Phi4TextConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let num_q_heads = cfg.num_attention_heads;
        let num_kv_heads = cfg.kv_heads();
        let head_dim = cfg.head_dim();
        let op_size = (num_q_heads + 2 * num_kv_heads) * head_dim;
        let scale_f64 =
            1.0 / f64::from(u32::try_from(head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;
        Ok(Self {
            qkv_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                op_size,
                &cfg.quantization_config,
                false,
                vb.pp("qkv_proj"),
            )?,
            o_proj: ReplicatedLayer::new(
                num_q_heads * head_dim,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("o_proj"),
            )?,
            num_q_heads,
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
        let qkv = self.qkv_proj.forward(xs)?;
        let q_dim = self.num_q_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let q = qkv
            .narrow(D::Minus1, 0, q_dim)?
            .reshape((b, s, self.num_q_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = qkv
            .narrow(D::Minus1, q_dim, kv_dim)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = qkv
            .narrow(D::Minus1, q_dim + kv_dim, kv_dim)?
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
            .reshape((b, s, q_dim))?;
        self.o_proj.forward(&attn)
    }
}

struct Phi3Mlp {
    gate_up_proj: Arc<dyn QuantMethod>,
    down_proj: Arc<dyn QuantMethod>,
    intermediate_size: usize,
}

impl Phi3Mlp {
    fn new(cfg: &Phi4TextConfig, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            gate_up_proj: ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.intermediate_size * 2,
                &cfg.quantization_config,
                false,
                vb.pp("gate_up_proj"),
            )?,
            down_proj: ReplicatedLayer::new(
                cfg.intermediate_size,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                vb.pp("down_proj"),
            )?,
            intermediate_size: cfg.intermediate_size,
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

struct Phi3Layer {
    input_layernorm: RmsNorm,
    attn: Phi3Attn,
    post_attention_layernorm: RmsNorm,
    mlp: Phi3Mlp,
}

impl Phi3Layer {
    fn new(cfg: &Phi4TextConfig, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            input_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            attn: Phi3Attn::new(cfg, vb.pp("self_attn"))?,
            post_attention_layernorm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
            mlp: Phi3Mlp::new(cfg, vb.pp("mlp"))?,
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

struct Mlp2xGelu {
    fc0: Linear,
    fc2: Linear,
}

impl Mlp2xGelu {
    fn new(in_dim: usize, out_dim: usize, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            fc0: layers::linear(in_dim, out_dim, vb.pp("0"))?,
            fc2: layers::linear(out_dim, out_dim, vb.pp("2"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.fc2.forward(&self.fc0.forward(xs)?.gelu()?)
    }
}

#[derive(Default)]
pub struct Phi4VisionSpecificArgs {
    pub patch_grid: Option<(usize, usize)>,
}

pub struct Phi4VisionModel {
    vision: Siglip2NaflexVisionModel,
    projector: Mlp2xGelu,
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<Phi3Layer>,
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

impl Phi4VisionModel {
    pub fn new(
        cfg: &Phi4VisionConfig,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let mut cfg = cfg.clone();
        cfg.propagate_quantization_config();
        let dev = normal_loading_metadata.real_device;
        let vb_m = vb.pp("model");
        let tower_vb = vb_m.clone().without_lora_registry().set_device(dev.clone());
        let vision =
            Siglip2NaflexVisionModel::new(&cfg.vision_config, tower_vb.pp("vision_tower"))?;
        let projector = Mlp2xGelu::new(
            cfg.vision_config.hidden_size,
            cfg.text_config.hidden_size,
            tower_vb.pp("mm_projector"),
        )?;
        let tc = &cfg.text_config;
        let embed_tokens = embedding(
            tc.vocab_size,
            tc.hidden_size,
            vb_m.pp("embed_tokens"),
            &tc.quantization_config,
        )?;
        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for i in 0..tc.num_hidden_layers {
            layers.push(Phi3Layer::new(tc, vb_m.pp("layers").pp(i))?);
        }
        let norm = RmsNorm::new(tc.hidden_size, tc.rms_norm_eps, vb_m.pp("norm"))?;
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
            projector,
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
        patch_grid: Option<(usize, usize)>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut xs = self.embed_tokens.embedding_forward(input_ids, self.dtype)?;
        if let Some(patches) = pixel_values {
            let n_patches = patches.dim(1)?;
            let (gh, gw) = patch_grid.unwrap_or_else(|| {
                #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
                let side = (n_patches as f64).sqrt().round() as usize;
                (side.max(1), n_patches / side.max(1))
            });
            let vis = self.vision.forward(&patches, gh, gw)?;
            let proj = self
                .projector
                .forward(&vis)?
                .to_device(xs.device())?
                .to_dtype(xs.dtype())?;
            xs = place_token_features(&xs, input_ids, self.image_token_id, &proj, MODEL)?;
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

impl crate::speculative::SpeculativeTargetMixin for Phi4VisionModel {}

impl crate::model::BlockDiffusionMixin for Phi4VisionModel {}

impl MultimodalModel for Phi4VisionModel {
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
        let patch_grid = model_specific_args
            .downcast_ref::<Phi4VisionSpecificArgs>()
            .and_then(|a| a.patch_grid);
        self.forward(input_ids, pixel_values, patch_grid, ctx)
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
        Box::new(Phi4VisionSpecificArgs::default())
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

impl IsqModel for Phi4VisionModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let uvb_m = uvb.pp("model");
        uvb_m
            .pp("vision_tower")
            .extend(self.vision.residual_tensors());
        uvb_m.pp("norm").add(&self.norm);
        for (i, layer) in self.layers.iter().enumerate() {
            layer.residual_tensors(uvb_m.pp("layers").pp(i));
        }
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for Phi4VisionModel {}

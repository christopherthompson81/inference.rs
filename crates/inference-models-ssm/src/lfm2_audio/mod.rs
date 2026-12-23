//! LiquidAI LFM2-Audio (`Lfm2AudioForConditionalGeneration`):
//! FastConformer-style audio encoder (`dw_striding` conv stem + conformer blocks) and adapter
//! feeding the LFM2 causal hybrid backbone (`lfm.*`), plus an optional `depthformer` audio
//! codebook head for interleaved text/audio generation.

pub mod config;

use std::any::Any;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Mutex};

use inference_quant::{Convolution, QuantMethod, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::nn::{Conv1d, Conv1dConfig, LayerNorm, Linear, Module};
use inference_tensor::{D, DType, Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::{AttentionMask, FlashParams, Sdpa, SdpaParams},
    kv_cache::{EitherCache, NormalCache},
    layers::{self, RmsNorm, embedding},
    media_inputs::media::place_token_features,
    model::{IsqModel, ModelForwardContext, MultimodalModel, NormalLoadingMetadata},
    paged_attention::{
        AttentionImplementation, ModelConfigMetadata, encoder_cache::EncoderCacheManager,
    },
    utils::unvarbuilder::UnVarBuilder,
};

pub use config::{
    Lfm2AudioConfig, Lfm2AudioEncoderConfig, Lfm2AudioTextConfig, Lfm2DepthformerConfig,
};

const MODEL: &str = "Lfm2Audio";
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

struct ConformerBlock {
    norm_attn: LayerNorm,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    norm_conv: LayerNorm,
    dw_conv: Conv1d,
    norm_ffn: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
}

impl ConformerBlock {
    fn new(cfg: &Lfm2AudioEncoderConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let d = cfg.d_model;
        let head_dim = cfg.head_dim();
        let scale_f64 =
            1.0 / f64::from(u32::try_from(head_dim).map_err(inference_tensor::Error::wrap)?).sqrt();
        #[allow(clippy::cast_possible_truncation)]
        let scale = scale_f64 as f32;
        let conv_cfg = Conv1dConfig {
            padding: 1,
            stride: 1,
            dilation: 1,
            groups: d,
        };
        Ok(Self {
            norm_attn: layers::layer_norm(d, cfg.layer_norm_eps, vb.pp("norm_attn"))?,
            q_proj: layers::linear(d, d, vb.pp("q_proj"))?,
            k_proj: layers::linear(d, d, vb.pp("k_proj"))?,
            v_proj: layers::linear(d, d, vb.pp("v_proj"))?,
            o_proj: layers::linear(d, d, vb.pp("o_proj"))?,
            norm_conv: layers::layer_norm(d, cfg.layer_norm_eps, vb.pp("norm_conv"))?,
            dw_conv: layers::conv1d(d, d, 3, conv_cfg, vb.pp("dw_conv"))?,
            norm_ffn: layers::layer_norm(d, cfg.layer_norm_eps, vb.pp("norm_ffn"))?,
            fc1: layers::linear(d, cfg.intermediate_size, vb.pp("fc1"))?,
            fc2: layers::linear(cfg.intermediate_size, d, vb.pp("fc2"))?,
            num_heads: cfg.num_attention_heads,
            head_dim,
            scale,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, _) = xs.dims3()?;
        let an = self.norm_attn.forward(xs)?;
        let q = self
            .q_proj
            .forward(&an)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(&an)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(&an)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let params = SdpaParams {
            n_kv_groups: 1,
            softcap: None,
            softmax_scale: self.scale,
            sliding_window: None,
            sinks: None,
            chunk: None,
        };
        let attn = Sdpa
            .run_attention(
                &q,
                &k,
                &v,
                &AttentionMask::None,
                Some(&FlashParams::empty(false)),
                &params,
            )?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.num_heads * self.head_dim))?;
        let h = (xs + self.o_proj.forward(&attn)?)?;

        let cn = self.norm_conv.forward(&h)?.transpose(1, 2)?.contiguous()?;
        let conv = Convolution
            .forward_1d(&self.dw_conv, &cn)?
            .transpose(1, 2)?
            .contiguous()?
            .silu()?;
        let h = (h + conv)?;

        let fn_in = self.norm_ffn.forward(&h)?;
        &h + self.fc2.forward(&self.fc1.forward(&fn_in)?.silu()?)?
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("norm_attn").add(&self.norm_attn);
        uvb.pp("norm_conv").add(&self.norm_conv);
        uvb.pp("norm_ffn").add(&self.norm_ffn);
    }
}

struct Lfm2AudioEncoder {
    sub1: Conv1d,
    sub2: Conv1d,
    blocks: Vec<ConformerBlock>,
    adapter_fc1: Linear,
    adapter_fc2: Linear,
}

impl Lfm2AudioEncoder {
    fn new(
        cfg: &Lfm2AudioEncoderConfig,
        text_hidden_size: usize,
        vb_enc: ShardedVarBuilder,
        vb_adapter: ShardedVarBuilder,
    ) -> Result<Self> {
        let s_cfg = Conv1dConfig {
            padding: 1,
            stride: 2,
            dilation: 1,
            groups: 1,
        };
        let sub1 = layers::conv1d(cfg.n_mels, cfg.d_model, 3, s_cfg, vb_enc.pp("sub1"))?;
        let sub2 = layers::conv1d(cfg.d_model, cfg.d_model, 3, s_cfg, vb_enc.pp("sub2"))?;
        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            blocks.push(ConformerBlock::new(cfg, vb_enc.pp("layers").pp(i))?);
        }
        Ok(Self {
            sub1,
            sub2,
            blocks,
            adapter_fc1: layers::linear(cfg.d_model, text_hidden_size, vb_adapter.pp("fc1"))?,
            adapter_fc2: layers::linear(text_hidden_size, text_hidden_size, vb_adapter.pp("fc2"))?,
        })
    }

    /// Forward mel `[batch, n_mels, frames]` -> `[batch * subsampled_frames, text_hidden_size]`.
    fn forward(&self, mel: &Tensor) -> Result<Tensor> {
        let h = Convolution.forward_1d(&self.sub1, mel)?.silu()?;
        let h = Convolution.forward_1d(&self.sub2, &h)?.silu()?;
        let mut xs = h.transpose(1, 2)?.contiguous()?;
        for block in &self.blocks {
            xs = block.forward(&xs)?;
        }
        let (b, s, d) = xs.dims3()?;
        let flat = xs.reshape((b * s, d))?;
        self.adapter_fc2
            .forward(&self.adapter_fc1.forward(&flat)?.gelu()?)
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        for (i, b) in self.blocks.iter().enumerate() {
            b.residual_tensors(uvb.pp("layers").pp(i));
        }
    }
}

struct CausalShortConv {
    in_proj: Arc<dyn QuantMethod>,
    out_proj: Arc<dyn QuantMethod>,
    taps: Vec<Tensor>,
    hidden_size: usize,
}

impl CausalShortConv {
    fn new(cfg: &Lfm2AudioTextConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let k = cfg.effective_conv_k();
        let weight = vb.pp("conv").get((h, k), "weight")?;
        let mut taps = Vec::with_capacity(k);
        for i in 0..k {
            taps.push(weight.narrow(1, i, 1)?.squeeze(1)?);
        }
        Ok(Self {
            in_proj: ReplicatedLayer::new(
                h,
                3 * h,
                &cfg.quantization_config,
                false,
                vb.pp("in_proj"),
            )?,
            out_proj: ReplicatedLayer::new(
                h,
                h,
                &cfg.quantization_config,
                false,
                vb.pp("out_proj"),
            )?,
            taps,
            hidden_size: h,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, s, h) = xs.dims3()?;
        let bcx = self.in_proj.forward(xs)?;
        let gb = bcx.narrow(D::Minus1, 0, self.hidden_size)?;
        let gc = bcx.narrow(D::Minus1, self.hidden_size, self.hidden_size)?;
        let x = bcx.narrow(D::Minus1, 2 * self.hidden_size, self.hidden_size)?;
        let bx = (gb * x)?;
        let left_pad = self.taps.len().saturating_sub(1);
        let padded = if left_pad > 0 {
            let z = Tensor::zeros((b, left_pad, h), bx.dtype(), bx.device())?;
            Tensor::cat(&[z, bx], 1)?.contiguous()?
        } else {
            bx.contiguous()?
        };
        let mut acc = Tensor::zeros((b, s, h), padded.dtype(), padded.device())?;
        for (i, tap) in self.taps.iter().enumerate() {
            let slice = padded.narrow(1, i, s)?;
            acc = (acc + slice.broadcast_mul(&tap.to_dtype(padded.dtype())?)?)?;
        }
        self.out_proj.forward(&(gc * acc)?)
    }
}

struct CausalGqaAttn {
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

impl CausalGqaAttn {
    fn new(cfg: &Lfm2AudioTextConfig, vb: ShardedVarBuilder) -> Result<Self> {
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
                vb.pp("out_proj"),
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

enum LfmMixer {
    Conv(CausalShortConv),
    Attn(CausalGqaAttn),
}

struct LfmLayer {
    operator_norm: RmsNorm,
    mixer: LfmMixer,
    ffn_norm: RmsNorm,
    w1: Arc<dyn QuantMethod>,
    w2: Arc<dyn QuantMethod>,
    w3: Arc<dyn QuantMethod>,
}

impl LfmLayer {
    fn new(cfg: &Lfm2AudioTextConfig, layer_idx: usize, vb: ShardedVarBuilder) -> Result<Self> {
        let mixer = if cfg.is_conv_layer(layer_idx) {
            LfmMixer::Conv(CausalShortConv::new(cfg, vb.pp("conv"))?)
        } else {
            LfmMixer::Attn(CausalGqaAttn::new(cfg, vb.pp("self_attn"))?)
        };
        let ff = vb.pp("feed_forward");
        Ok(Self {
            operator_norm: RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("operator_norm"))?,
            mixer,
            ffn_norm: RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("ffn_norm"))?,
            w1: ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.intermediate_size,
                &cfg.quantization_config,
                false,
                ff.pp("w1"),
            )?,
            w2: ReplicatedLayer::new(
                cfg.intermediate_size,
                cfg.hidden_size,
                &cfg.quantization_config,
                false,
                ff.pp("w2"),
            )?,
            w3: ReplicatedLayer::new(
                cfg.hidden_size,
                cfg.intermediate_size,
                &cfg.quantization_config,
                false,
                ff.pp("w3"),
            )?,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        kv_cache: &mut crate::kv_cache::KvCache,
        offset: usize,
    ) -> Result<Tensor> {
        let xn = self.operator_norm.forward(xs)?;
        let mix = match &self.mixer {
            LfmMixer::Conv(c) => c.forward(&xn)?,
            LfmMixer::Attn(a) => a.forward(&xn, kv_cache, offset)?,
        };
        let h = (xs + mix)?;
        let hn = self.ffn_norm.forward(&h)?;
        let mlp = self
            .w2
            .forward(&(self.w1.forward(&hn)?.silu()? * self.w3.forward(&hn)?)?)?;
        h + mlp
    }

    fn residual_tensors(&self, uvb: UnVarBuilder) {
        uvb.pp("operator_norm").add(&self.operator_norm);
        uvb.pp("ffn_norm").add(&self.ffn_norm);
    }
}

/// Optional depthformer head predicting audio codebook logits from the LFM hidden state.
pub struct Lfm2Depthformer {
    in_proj: Linear,
    norm: RmsNorm,
    heads: Vec<Linear>,
}

impl Lfm2Depthformer {
    fn new(
        cfg: &Lfm2DepthformerConfig,
        text_hidden_size: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let in_proj = layers::linear(text_hidden_size, cfg.hidden_size, vb.pp("in_proj"))?;
        let norm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))?;
        let mut heads = Vec::with_capacity(cfg.num_codebooks);
        for cb in 0..cfg.num_codebooks {
            heads.push(layers::linear(
                cfg.hidden_size,
                cfg.codebook_size,
                vb.pp("heads").pp(cb),
            )?);
        }
        Ok(Self {
            in_proj,
            norm,
            heads,
        })
    }

    pub fn num_codebooks(&self) -> usize {
        self.heads.len()
    }

    pub fn forward_codebook(&self, hidden: &Tensor, codebook_idx: usize) -> Result<Tensor> {
        let h = self.norm.forward(&self.in_proj.forward(hidden)?)?;
        self.heads[codebook_idx].forward(&h)
    }
}

#[derive(Default)]
pub struct Lfm2AudioSpecificArgs {
    pub audio_mel: Option<Tensor>,
}

pub struct Lfm2AudioModel {
    audio_encoder: Lfm2AudioEncoder,
    embed_tokens: Arc<dyn QuantMethod>,
    layers: Vec<LfmLayer>,
    norm: RmsNorm,
    lm_head: Arc<dyn QuantMethod>,
    depthformer: Option<Lfm2Depthformer>,
    audio_token_id: u32,
    dtype: DType,
    device: Device,
    cache: EitherCache,
    max_seq_len: usize,
    cfg: ModelConfigMetadata,
    encoder_cache: Arc<Mutex<EncoderCacheManager>>,
}

impl Lfm2AudioModel {
    pub fn new(
        cfg: &Lfm2AudioConfig,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        _attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let mut cfg = cfg.clone();
        cfg.propagate_quantization_config();
        let dev = normal_loading_metadata.real_device;
        let enc_vb = vb.clone().without_lora_registry().set_device(dev.clone());
        let audio_encoder = Lfm2AudioEncoder::new(
            &cfg.audio_config,
            cfg.text_config.hidden_size,
            enc_vb.pp("audio_encoder"),
            enc_vb.pp("audio_adapter"),
        )?;
        let depthformer = match &cfg.depthformer_config {
            Some(dc) => Some(Lfm2Depthformer::new(
                dc,
                cfg.text_config.hidden_size,
                enc_vb.pp("depthformer"),
            )?),
            None => None,
        };

        let tc = &cfg.text_config;
        let vb_lfm = vb.pp("lfm");
        let embed_tokens = embedding(
            tc.vocab_size,
            tc.hidden_size,
            vb_lfm.pp("embed_tokens"),
            &tc.quantization_config,
        )?;
        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for i in 0..tc.num_hidden_layers {
            layers.push(LfmLayer::new(tc, i, vb_lfm.pp("layers").pp(i))?);
        }
        let norm = RmsNorm::new(tc.hidden_size, tc.rms_norm_eps, vb_lfm.pp("embedding_norm"))?;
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
            audio_encoder,
            embed_tokens,
            layers,
            norm,
            lm_head,
            depthformer,
            audio_token_id: u32::try_from(cfg.audio_token_id)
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

    pub fn depthformer(&self) -> Option<&Lfm2Depthformer> {
        self.depthformer.as_ref()
    }

    pub fn forward(
        &self,
        input_ids: &Tensor,
        audio_mel: Option<Tensor>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let mut xs = self.embed_tokens.embedding_forward(input_ids, self.dtype)?;
        if let Some(mel) = audio_mel {
            let feats = self
                .audio_encoder
                .forward(&mel)?
                .to_device(xs.device())?
                .to_dtype(xs.dtype())?;
            xs = place_token_features(&xs, input_ids, self.audio_token_id, &feats, MODEL)?;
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

impl crate::speculative::SpeculativeTargetMixin for Lfm2AudioModel {}
impl crate::model::BlockDiffusionMixin for Lfm2AudioModel {}

impl MultimodalModel for Lfm2AudioModel {
    fn supports_packed_prefill(&self) -> bool {
        false
    }

    fn supports_mixed_media_batches(&self) -> bool {
        false
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        _pixel_values: Option<Tensor>,
        model_specific_args: Box<dyn Any>,
        ctx: &mut ModelForwardContext<'_>,
    ) -> Result<Tensor> {
        let audio_mel = model_specific_args
            .downcast_ref::<Lfm2AudioSpecificArgs>()
            .and_then(|a| a.audio_mel.clone());
        self.forward(input_ids, audio_mel, ctx)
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
        Box::new(Lfm2AudioSpecificArgs::default())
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

impl IsqModel for Lfm2AudioModel {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        self.audio_encoder.residual_tensors(uvb.pp("audio_encoder"));
        let uvb_lfm = uvb.pp("lfm");
        uvb_lfm.pp("embedding_norm").add(&self.norm);
        for (i, layer) in self.layers.iter().enumerate() {
            layer.residual_tensors(uvb_lfm.pp("layers").pp(i));
        }
        uvb.to_safetensors()
    }
}

impl AnyMoeBaseModelMixin for Lfm2AudioModel {}

//! The 12 Hz codec's decoder: split RVQ dequantization, a sliding-window transformer, ConvNeXt upsampling and a
//! SnakeBeta vocoder to 24 kHz.

use inference_nn::layers::RmsNorm;
use inference_quant::ShardedVarBuilder;
use inference_tensor::cpu_fallback::ForwardScope;
use inference_tensor::nn::{LayerNorm, Linear, Module};
use inference_tensor::{DType, Device, Result, Tensor};

use super::config::CodecDecoderConfig;
use crate::mimi::{self, CausalConv, CausalTransConv, Names, Rvq, TransformerShape, linear};
use crate::weight_norm::Snake1d;

const CONVNEXT_KERNEL: usize = 7;
const CONVNEXT_EXPANSION: usize = 4;
const CONVNEXT_LN_EPS: f64 = 1e-6;
const RESIDUAL_KERNEL: usize = 7;
const RESIDUAL_DILATIONS: [usize; 3] = [1, 3, 9];
const PRE_CONV_KERNEL: usize = 3;
const DECODER_KERNEL: usize = 7;
/// Frames decoded at once, and the frames of left context each later chunk is decoded with (the reference's).
pub const CHUNK_FRAMES: usize = 300;
pub const CONTEXT_FRAMES: usize = 25;

fn snake(channels: usize, vb: &ShardedVarBuilder) -> Result<Snake1d> {
    Snake1d::of_logs(&vb.get(channels, "alpha")?, &vb.get(channels, "beta")?)
}

pub(crate) struct ConvNeXt {
    dwconv: CausalConv,
    norm: LayerNorm,
    pwconv1: Linear,
    pwconv2: Linear,
    gamma: Tensor,
}

impl ConvNeXt {
    pub(crate) fn new(dim: usize, vb: &ShardedVarBuilder) -> Result<Self> {
        let hidden = CONVNEXT_EXPANSION * dim;
        let norm = vb.pp("norm");
        Ok(Self {
            dwconv: CausalConv::new(
                dim,
                dim,
                CONVNEXT_KERNEL,
                1,
                dim,
                &vb.pp("dwconv").pp("conv"),
            )?,
            norm: LayerNorm::new(
                norm.get(dim, "weight")?,
                norm.get(dim, "bias")?,
                CONVNEXT_LN_EPS,
            ),
            pwconv1: linear(dim, hidden, true, &vb.pp("pwconv1"))?,
            pwconv2: linear(hidden, dim, true, &vb.pp("pwconv2"))?,
            gamma: vb.get(dim, "gamma")?,
        })
    }

    /// `forward` over steps that follow those `past` ends with.
    pub(crate) fn step(&self, xs: &Tensor, past: &mut Option<Tensor>) -> Result<Tensor> {
        let ys = self.dwconv.step(xs, past)?.transpose(1, 2)?;
        let ys = self.pwconv1.forward(&self.norm.forward(&ys)?)?.gelu_erf()?;
        let ys = self.pwconv2.forward(&ys)?.broadcast_mul(&self.gamma)?;
        xs + ys.transpose(1, 2)?
    }
}

impl Module for ConvNeXt {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        self.step(xs, &mut None)
    }
}

struct ResidualUnit {
    act1: Snake1d,
    conv1: CausalConv,
    act2: Snake1d,
    conv2: CausalConv,
}

impl ResidualUnit {
    fn new(dim: usize, dilation: usize, vb: &ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            act1: snake(dim, &vb.pp("act1"))?,
            conv1: CausalConv::new(
                dim,
                dim,
                RESIDUAL_KERNEL,
                dilation,
                1,
                &vb.pp("conv1").pp("conv"),
            )?,
            act2: snake(dim, &vb.pp("act2"))?,
            conv2: CausalConv::new(dim, dim, 1, 1, 1, &vb.pp("conv2").pp("conv"))?,
        })
    }
}

impl Module for ResidualUnit {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let ys = self.conv1.forward(&self.act1.forward(xs)?)?;
        let ys = self.conv2.forward(&self.act2.forward(&ys)?)?;
        ys + xs
    }
}

struct DecoderBlock {
    act: Snake1d,
    upsample: CausalTransConv,
    units: Vec<ResidualUnit>,
}

impl DecoderBlock {
    fn new(in_dim: usize, out_dim: usize, rate: usize, vb: &ShardedVarBuilder) -> Result<Self> {
        let vb = vb.pp("block");
        let units = RESIDUAL_DILATIONS
            .iter()
            .enumerate()
            .map(|(i, &dilation)| ResidualUnit::new(out_dim, dilation, &vb.pp(i + 2)))
            .collect::<Result<_>>()?;
        Ok(Self {
            act: snake(in_dim, &vb.pp(0))?,
            upsample: CausalTransConv::new(in_dim, out_dim, 2 * rate, rate, &vb.pp(1).pp("conv"))?,
            units,
        })
    }
}

impl Module for DecoderBlock {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let mut xs = self.upsample.forward(&self.act.forward(xs)?)?;
        for unit in &self.units {
            xs = unit.forward(&xs)?;
        }
        Ok(xs)
    }
}

// the shared transformer between projections of its own
struct Transformer {
    input_proj: Linear,
    output_proj: Linear,
    inner: mimi::Transformer,
    norm: RmsNorm,
}

impl Transformer {
    fn new(cfg: &CodecDecoderConfig, vb: &ShardedVarBuilder, device: &Device) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let shape = TransformerShape {
            hidden,
            intermediate: cfg.intermediate_size,
            layers: cfg.num_hidden_layers,
            heads: cfg.num_attention_heads,
            kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            act: cfg.hidden_act,
            gated: true,
            eps: cfg.rms_norm_eps,
            theta: cfg.rope_theta,
            max_positions: cfg.max_position_embeddings,
            window: Some(cfg.sliding_window),
        };
        Ok(Self {
            input_proj: linear(cfg.latent_dim, hidden, true, &vb.pp("input_proj"))?,
            output_proj: linear(hidden, cfg.latent_dim, true, &vb.pp("output_proj"))?,
            inner: mimi::Transformer::new(&shape, Names::Transformers, vb, device)?,
            norm: RmsNorm::new(hidden, cfg.rms_norm_eps, vb.pp("norm"))?,
        })
    }

    // `(1, frames, latent)` in and out
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self.inner.forward(&self.input_proj.forward(xs)?)?;
        self.output_proj.forward(&self.norm.forward(&xs)?)
    }
}

pub struct CodecDecoder {
    first: Rvq,
    rest: Rvq,
    semantic: usize,
    pre_conv: CausalConv,
    transformer: Transformer,
    upsample: Vec<(CausalTransConv, ConvNeXt)>,
    decoder_in: CausalConv,
    blocks: Vec<DecoderBlock>,
    out_act: Snake1d,
    out_conv: CausalConv,
    /// Samples per frame.
    pub upsample_rate: usize,
}

impl CodecDecoder {
    /// `vb` is the codec checkpoint's `decoder` prefix.
    pub fn new(cfg: &CodecDecoderConfig, vb: &ShardedVarBuilder, device: &Device) -> Result<Self> {
        let rvq = |count, half: &str| {
            Rvq::new(
                count,
                (cfg.codebook_size, cfg.codebook_dim / 2),
                cfg.codebook_dim,
                &vb.pp("quantizer").pp(half),
            )
        };
        let upsample = cfg
            .upsampling_ratios
            .iter()
            .enumerate()
            .map(|(i, &factor)| {
                let vb = vb.pp("upsample").pp(i);
                Ok((
                    CausalTransConv::new(
                        cfg.latent_dim,
                        cfg.latent_dim,
                        factor,
                        factor,
                        &vb.pp(0).pp("conv"),
                    )?,
                    ConvNeXt::new(cfg.latent_dim, &vb.pp(1))?,
                ))
            })
            .collect::<Result<_>>()?;
        let dvb = vb.pp("decoder");
        let blocks = cfg
            .upsample_rates
            .iter()
            .enumerate()
            .map(|(i, &rate)| {
                DecoderBlock::new(
                    cfg.decoder_dim >> i,
                    cfg.decoder_dim >> (i + 1),
                    rate,
                    &dvb.pp(i + 1),
                )
            })
            .collect::<Result<_>>()?;
        let out_dim = cfg.decoder_dim >> cfg.upsample_rates.len();
        let last = cfg.upsample_rates.len() + 1;
        Ok(Self {
            first: rvq(cfg.num_semantic_quantizers, "rvq_first")?,
            rest: rvq(cfg.num_quantizers - cfg.num_semantic_quantizers, "rvq_rest")?,
            semantic: cfg.num_semantic_quantizers,
            pre_conv: CausalConv::new(
                cfg.codebook_dim,
                cfg.latent_dim,
                PRE_CONV_KERNEL,
                1,
                1,
                &vb.pp("pre_conv").pp("conv"),
            )?,
            transformer: Transformer::new(cfg, &vb.pp("pre_transformer"), device)?,
            upsample,
            decoder_in: CausalConv::new(
                cfg.latent_dim,
                cfg.decoder_dim,
                DECODER_KERNEL,
                1,
                1,
                &dvb.pp(0).pp("conv"),
            )?,
            blocks,
            out_act: snake(out_dim, &dvb.pp(last))?,
            out_conv: CausalConv::new(
                out_dim,
                1,
                DECODER_KERNEL,
                1,
                1,
                &dvb.pp(last + 1).pp("conv"),
            )?,
            upsample_rate: cfg
                .upsample_rates
                .iter()
                .chain(&cfg.upsampling_ratios)
                .product(),
        })
    }

    // codes `(quantizers, frames)` to samples `(frames * upsample_rate)`
    fn decode_chunk(&self, codes: &Tensor) -> Result<Tensor> {
        let quantizers = codes.dim(0)?;
        let hidden = (self.first.decode(&codes.narrow(0, 0, self.semantic)?)?
            + self
                .rest
                .decode(&codes.narrow(0, self.semantic, quantizers - self.semantic)?)?)?;
        let hidden = self.pre_conv.forward(&hidden)?.transpose(1, 2)?;
        let mut xs = self.transformer.forward(&hidden)?.transpose(1, 2)?;
        for (conv, block) in &self.upsample {
            xs = block.forward(&conv.forward(&xs)?)?;
        }
        let mut wav = self.decoder_in.forward(&xs)?;
        for block in &self.blocks {
            wav = block.forward(&wav)?;
        }
        let wav = self.out_conv.forward(&self.out_act.forward(&wav)?)?;
        wav.clamp(-1f32, 1f32)?.flatten_all()
    }

    /// Codes `(quantizers, frames)` (u32) to 24 kHz samples, in the reference's chunks with left context.
    pub fn decode(&self, codes: &Tensor) -> Result<Vec<f32>> {
        let frames = codes.dim(1)?;
        let mut out = Vec::with_capacity(frames * self.upsample_rate);
        let mut start = 0;
        while start < frames {
            let end = (start + CHUNK_FRAMES).min(frames);
            let context = if start > CONTEXT_FRAMES {
                CONTEXT_FRAMES
            } else {
                start
            };
            let wav =
                self.decode_chunk(&codes.narrow(1, start - context, end - start + context)?)?;
            let skip = context * self.upsample_rate;
            let wav = wav
                .narrow(0, skip, wav.dim(0)? - skip)?
                .to_dtype(DType::F32)?;
            out.extend(ForwardScope::outside(|| wav.to_vec1::<f32>())?);
            start = end;
        }
        Ok(out)
    }
}

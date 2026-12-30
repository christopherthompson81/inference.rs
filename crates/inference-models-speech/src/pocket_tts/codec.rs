//! Pocket TTS's and Phonon's Mimi: 12.5 Hz continuous latents to 24 kHz audio, and a voice's audio to latents.

use inference_nn::layers::Activation;
use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::Module;
use inference_tensor::{D, DType, Device, Result, Tensor};

use crate::mimi::{
    CausalConv, FrameUpsample, Names, Seanet, SeanetShape, Transformer, TransformerShape,
};

pub const SAMPLE_RATE: usize = 24_000;
/// Samples of one latent.
pub const HOP: usize = 1920;
const RATIOS: [usize; 3] = [6, 5, 4];
// transformer steps of one latent
const STEPS: usize = 16;
const EPS: f64 = 1e-5;
const THETA: f64 = 10_000.0;
// (width, heads, steps read) of the transformers the releases have
const WIDE: (usize, usize, usize) = (512, 8, 250);
const COMPACT: (usize, usize, usize) = (128, 4, 50);
const MAX_POSITIONS: usize = 16_384;

pub struct Codec {
    output: Tensor,
    upsample: FrameUpsample,
    decoder_transformer: Transformer,
    decoder: Seanet,
    encoder: Option<Encoder>,
}

struct Encoder {
    seanet: Seanet,
    transformer: Transformer,
    downsample: CausalConv,
}

fn transformer(act: Activation, vb: &ShardedVarBuilder, device: &Device) -> Result<Transformer> {
    let vb = vb.pp("transformer");
    let first = vb.pp("layers").pp(0);
    let (intermediate, hidden) = first.pp("linear1").get_unchecked("weight")?.dims2()?;
    let (width, heads, window) = if hidden == COMPACT.0 { COMPACT } else { WIDE };
    let head_dim = width / heads;
    let layers = (0..)
        .take_while(|i| vb.pp("layers").pp(i).contains_tensor("norm1.weight"))
        .count();
    Transformer::new(
        &TransformerShape {
            hidden,
            intermediate,
            layers,
            heads: hidden / head_dim,
            kv_heads: hidden / head_dim,
            head_dim,
            act,
            gated: false,
            eps: EPS,
            theta: THETA,
            max_positions: MAX_POSITIONS,
            window: Some(window),
        },
        Names::Kyutai,
        &vb,
        device,
    )
}

/// A SEANet half's shape, from its first conv's `(out, in, kernel)`.
fn seanet(first: &Tensor, dimension: usize, filters: usize) -> Result<SeanetShape<'static>> {
    Ok(SeanetShape {
        dimension,
        filters,
        ratios: &RATIOS,
        residual_layers: 1,
        dilation_growth: 2,
        kernel: first.dim(2)?,
        residual_kernel: 3,
        last_kernel: 3,
        compress: 2,
        names: Names::Kyutai,
    })
}

impl Codec {
    /// `vb` is the checkpoint's `mimi` prefix. Without voice cloning a checkpoint's encoder is zeros or missing.
    pub fn new(act: Activation, vb: &ShardedVarBuilder, device: &Device) -> Result<Self> {
        let output = vb.pp("quantizer.output_proj").get_unchecked("weight")?;
        let first = vb.pp("decoder.model.0.conv").get_unchecked("weight")?;
        let (widest, dimension, _) = first.dims3()?;
        let decoder = seanet(&first, dimension, widest >> RATIOS.len())?;
        let first = vb.pp("encoder.model.0.conv");
        let first = first
            .contains_tensor("weight")
            .then(|| first.get_unchecked("weight"))
            .transpose()?;
        let peak = |xs: &Tensor| {
            xs.abs()?
                .max_all()?
                .to_dtype(DType::F32)?
                .to_scalar::<f32>()
        };
        let cloning = match &first {
            Some(first) => peak(first)? > 0.0,
            None => false,
        };
        let encoder = first
            .filter(|_| cloning)
            .map(|first| {
                let down = vb.pp("downsample.conv.conv");
                let (latent, dimension, _) = down.get_unchecked("weight")?.dims3()?;
                Ok::<_, inference_tensor::Error>(Encoder {
                    seanet: Seanet::encoder(
                        &seanet(&first, dimension, first.dim(0)?)?,
                        &vb.pp("encoder.model"),
                    )?,
                    transformer: transformer(act, &vb.pp("encoder_transformer"), device)?,
                    downsample: CausalConv::with(
                        dimension,
                        latent,
                        (2 * STEPS, STEPS, 1, 1),
                        false,
                        true,
                        &down,
                    )?,
                })
            })
            .transpose()?;
        Ok(Self {
            output: output.squeeze(2)?,
            upsample: FrameUpsample::new(dimension, STEPS, &vb.pp("upsample.convtr.convtr"))?,
            decoder_transformer: transformer(act, &vb.pp("decoder_transformer"), device)?,
            decoder: Seanet::decoder(&decoder, &vb.pp("decoder.model"))?,
            encoder,
        })
    }

    pub fn encodes(&self) -> bool {
        self.encoder.is_some()
    }

    /// The samples of `latents` `(frames, latent)`.
    pub fn decode(&self, latents: &Tensor) -> Result<Vec<f32>> {
        let xs = latents
            .matmul(&self.output.t()?)?
            .t()?
            .contiguous()?
            .unsqueeze(0)?;
        let xs = self.upsample.forward(&xs)?.transpose(1, 2)?.contiguous()?;
        let xs = self
            .decoder_transformer
            .forward(&xs)?
            .transpose(1, 2)?
            .contiguous()?;
        self.decoder
            .forward(&xs)?
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1()
    }

    /// The latents `(frames, latent)` of 24 kHz samples.
    pub fn encode(&self, samples: &[f32], device: &Device) -> Result<Tensor> {
        let Some(encoder) = &self.encoder else {
            inference_tensor::bail!("this checkpoint has no voice encoder");
        };
        let mut samples = samples.to_vec();
        samples.resize(samples.len().next_multiple_of(HOP), 0.0);
        let len = samples.len();
        let xs = encoder
            .seanet
            .forward(&Tensor::from_vec(samples, (1, 1, len), device)?)?;
        let xs = encoder
            .transformer
            .forward(&xs.transpose(1, 2)?.contiguous()?)?;
        encoder
            .downsample
            .forward(&xs.transpose(1, 2)?.contiguous()?)?
            .squeeze(0)?
            .transpose(D::Minus1, D::Minus2)?
            .contiguous()
    }
}

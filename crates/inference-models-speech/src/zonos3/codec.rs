//! ZAC-1, ZONOS3's codec: a semantic codebook that predicts what it can of the latents, nine more for what is left, and
//! causal transformers from latents to spectra of two resolutions.

use inference_audio::mel::resample_hann_to;
use inference_nn::layers::Activation;
use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Embedding, LayerNorm, Linear, Module};
use inference_tensor::{D, DType, Result, Tensor};

use super::config::{ZacConfig, ZacDecoderConfig};
use crate::kokoro::dsp::istft_centered;
use crate::mimi::{CausalConv, Names, Transformer, TransformerShape, TransformerState, linear};

const KERNEL: usize = 7;
const CONVNEXT_EPS: f64 = 1e-6;
/// The zero crossings each side of the codec's resamplers.
pub(super) const LOWPASS_WIDTH: usize = 16;
// a spectrum's logarithm of the largest magnitude, 100
const LOUDEST: f64 = 4.605_170_185_988_092;
// frames decoded at once, ten seconds: the last stages attend over 16 steps for each
const DECODED: usize = 150;

pub(super) fn layer_norm(width: usize, eps: f64, vb: &ShardedVarBuilder) -> Result<LayerNorm> {
    Ok(LayerNorm::new(
        vb.get(width, "weight")?,
        vb.get(width, "bias")?,
        eps,
    ))
}

/// A convolution of one step as the linear layer it is.
pub(super) fn pointwise(
    from: usize,
    to: usize,
    bias: bool,
    vb: &ShardedVarBuilder,
) -> Result<Linear> {
    let bias = bias.then(|| vb.get(to, "bias")).transpose()?;
    Ok(Linear::new(
        vb.get((to, from, 1), "weight")?.squeeze(2)?,
        bias,
    ))
}

struct ConvNeXtBlock {
    dwconv: CausalConv,
    norm: LayerNorm,
    pwconv1: Linear,
    pwconv2: Linear,
}

/// Causal ConvNeXt blocks over `(1, steps, width)`.
pub(super) struct ConvNeXt(Vec<ConvNeXtBlock>);

impl ConvNeXt {
    /// `vb` holds `layers`.
    pub(super) fn new(
        width: usize,
        inner: usize,
        layers: usize,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        let block = |i: usize| {
            let vb = vb.pp("layers").pp(i);
            let shape = (KERNEL, 1, 1, width);
            Ok(ConvNeXtBlock {
                dwconv: CausalConv::with(width, width, shape, true, false, &vb.pp("dwconv.conv"))?,
                norm: layer_norm(width, CONVNEXT_EPS, &vb.pp("norm"))?,
                pwconv1: linear(width, inner, true, &vb.pp("pwconv1"))?,
                pwconv2: linear(inner, width, true, &vb.pp("pwconv2"))?,
            })
        };
        Ok(Self((0..layers).map(block).collect::<Result<_>>()?))
    }

    /// Over the steps after those `past` was left by.
    pub(super) fn step(&self, xs: &Tensor, past: &mut Vec<Option<Tensor>>) -> Result<Tensor> {
        past.resize(self.0.len(), None);
        let mut xs = xs.clone();
        for (block, past) in self.0.iter().zip(past) {
            let ys = block
                .dwconv
                .step(&xs.transpose(1, 2)?.contiguous()?, past)?
                .transpose(1, 2)?
                .contiguous()?;
            let ys = block.pwconv1.forward(&block.norm.forward(&ys)?)?;
            xs = (xs + block.pwconv2.forward(&ys.gelu_erf()?)?)?;
        }
        Ok(xs)
    }
}

/// One codebook, looked up by direction.
struct Codebook {
    codes: Embedding,
    // the codes over their norms
    directions: Tensor,
    into: Linear,
    out: Linear,
}

impl Codebook {
    fn new(cfg: &ZacConfig, width: usize, vb: &ShardedVarBuilder) -> Result<Self> {
        let codes = vb.get((cfg.codebook_size, cfg.codebook_dim), "codebook.weight")?;
        Ok(Self {
            directions: directions(&codes)?,
            codes: Embedding::new(codes, cfg.codebook_dim),
            into: pointwise(width, cfg.codebook_dim, true, &vb.pp("in_proj"))?,
            out: pointwise(cfg.codebook_dim, width, true, &vb.pp("out_proj"))?,
        })
    }

    /// The codes `(steps)` of `(1, steps, width)`.
    fn encode(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = directions(&self.into.forward(xs)?.squeeze(0)?)?;
        xs.matmul(&self.directions.t()?)?.argmax(D::Minus1)
    }

    /// `(1, steps, width)` of codes `(steps)`.
    fn decode(&self, codes: &Tensor) -> Result<Tensor> {
        self.out.forward(&self.codes.forward(codes)?)?.unsqueeze(0)
    }
}

// torch's `normalize`
const NORM_MIN: f64 = 1e-12;

fn directions(xs: &Tensor) -> Result<Tensor> {
    let norm = xs.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
    xs.broadcast_div(&norm.clamp(NORM_MIN, f64::INFINITY)?)
}

pub struct Quantizer {
    semantic: Codebook,
    head: ConvNeXt,
    head_out: Linear,
    acoustic: Vec<Codebook>,
}

impl Quantizer {
    pub fn new(cfg: &ZacConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let (semantic, latent) = (cfg.semantic_hidden_size, cfg.latent_size);
        let head = vb.pp("semantic_head");
        let acoustic = vb.pp("acoustic_quantizer.quantizers");
        Ok(Self {
            semantic: Codebook::new(cfg, semantic, &vb.pp("semantic_quantizer"))?,
            head: ConvNeXt::new(
                semantic,
                cfg.semantic_head_intermediate_size,
                cfg.semantic_head_num_layers,
                &head,
            )?,
            head_out: pointwise(semantic, latent, true, &head.pp("out_proj"))?,
            acoustic: (0..cfg.num_codebooks - 1)
                .map(|i| Codebook::new(cfg, latent, &acoustic.pp(i)))
                .collect::<Result<_>>()?,
        })
    }

    fn predicted(&self, codes: &Tensor, past: &mut Vec<Option<Tensor>>) -> Result<Tensor> {
        let xs = self.head.step(&self.semantic.decode(codes)?, past)?;
        self.head_out.forward(&xs)
    }

    /// The latents `(1, frames, width)` of codes `(codebooks, frames)`, after the frames `past` was left by.
    fn decode(&self, codes: &Tensor, past: &mut Vec<Option<Tensor>>) -> Result<Tensor> {
        let mut latents = self.predicted(&codes.get(0)?, past)?;
        for (i, codebook) in self.acoustic.iter().enumerate() {
            latents = (latents + codebook.decode(&codes.get(1 + i)?)?)?;
        }
        Ok(latents)
    }

    /// The codes `(codebooks, frames)` of latents and semantic latents `(1, frames, width)`.
    pub fn encode(&self, latents: &Tensor, semantic: &Tensor) -> Result<Tensor> {
        let mut codes = vec![self.semantic.encode(semantic)?];
        let mut left = (latents - self.predicted(&codes[0], &mut Vec::new())?)?;
        for (i, codebook) in self.acoustic.iter().enumerate() {
            let found = codebook.encode(&left)?;
            if i + 1 < self.acoustic.len() {
                left = (left - codebook.decode(&found)?)?;
            }
            codes.push(found);
        }
        Tensor::stack(&codes, 0)
    }
}

/// One width of a half's transformers.
pub(super) struct Stage {
    pub into: Linear,
    pub layers: Transformer,
    pub out: Option<Linear>,
}

pub(super) struct StageShape {
    pub from: usize,
    pub width: usize,
    pub to: Option<usize>,
    pub depth: usize,
    pub window: usize,
    pub head_dim: usize,
    pub mlp_ratio: usize,
    pub eps: f64,
    pub theta: f64,
    pub max_positions: usize,
}

impl Stage {
    pub(super) fn new(shape: &StageShape, vb: &ShardedVarBuilder) -> Result<Self> {
        let width = shape.width;
        let heads = width / shape.head_dim;
        Ok(Self {
            into: linear(shape.from, width, false, &vb.pp("input_proj"))?,
            layers: Transformer::new(
                &TransformerShape {
                    hidden: width,
                    intermediate: width * shape.mlp_ratio,
                    layers: shape.depth,
                    heads,
                    kv_heads: heads,
                    head_dim: shape.head_dim,
                    act: Activation::Gelu,
                    gated: false,
                    eps: shape.eps,
                    theta: shape.theta,
                    max_positions: shape.max_positions,
                    window: Some(shape.window),
                },
                Names::Transformers,
                vb,
                vb.device(),
            )?,
            out: shape
                .to
                .map(|to| linear(width, to, false, &vb.pp("output_proj")))
                .transpose()?,
        })
    }

    pub(super) fn step(&self, xs: &Tensor, state: &mut TransformerState) -> Result<Tensor> {
        let xs = self.layers.run(&self.into.forward(xs)?, Some(state))?;
        self.out
            .as_ref()
            .map_or(Ok(xs.clone()), |out| out.forward(&xs))
    }
}

struct Decoder {
    stages: Vec<Stage>,
    blocks: ConvNeXt,
    norm: LayerNorm,
    // log magnitudes and phases, a head for each FFT size
    heads: Vec<Linear>,
    // the filter that each size's samples go through
    mixer: Vec<Vec<f32>>,
    cfg: ZacDecoderConfig,
}

/// What the decoder keeps of the frames it has read.
struct DecoderPast {
    semantic: Vec<Option<Tensor>>,
    stages: Vec<TransformerState>,
    blocks: Vec<Option<Tensor>>,
}

impl Decoder {
    fn new(cfg: &ZacConfig, max_frames: usize, vb: &ShardedVarBuilder) -> Result<Self> {
        let latent = cfg.latent_size;
        let cfg = &cfg.decoder_config;
        let (mut from, mut positions) = (latent, max_frames);
        let mut stages = Vec::with_capacity(cfg.depths.len());
        for (i, (&width, &depth)) in cfg.hidden_sizes.iter().zip(&cfg.depths).enumerate() {
            let split = cfg.upsampling_ratios.get(i);
            let shape = StageShape {
                from,
                width,
                to: split.map(|_| width),
                depth,
                window: cfg.sliding_windows[i],
                head_dim: cfg.head_dim,
                mlp_ratio: cfg.mlp_ratio,
                eps: cfg.norm_eps,
                theta: cfg.rope_parameters.rope_theta,
                max_positions: positions,
            };
            stages.push(Stage::new(&shape, &vb.pp("stages").pp(i))?);
            let split = split.copied().unwrap_or(1);
            (from, positions) = (width / split, positions * split);
        }
        let head = vb.pp("head");
        let sizes = &cfg.istft_n_ffts;
        let taps = head.get_unchecked("mixer.weight")?.dim(2)?;
        Ok(Self {
            stages,
            blocks: ConvNeXt::new(from, cfg.head_intermediate_size, cfg.head_num_layers, &head)?,
            norm: layer_norm(from, CONVNEXT_EPS, &head.pp("norm"))?,
            heads: sizes
                .iter()
                .enumerate()
                .map(|(i, n_fft)| {
                    linear(
                        from,
                        n_fft + 2,
                        true,
                        &head.pp("branches").pp(i).pp("linear"),
                    )
                })
                .collect::<Result<_>>()?,
            mixer: head
                .get((1, sizes.len(), taps), "mixer.weight")?
                .squeeze(0)?
                .to_vec2()?,
            cfg: cfg.clone(),
        })
    }

    /// Each head's rows `(2 * bins, steps)` for latents `(1, frames, width)`.
    fn spectra(&self, latents: &Tensor, past: &mut DecoderPast) -> Result<Vec<Tensor>> {
        let mut xs = latents.clone();
        for (i, (stage, state)) in self.stages.iter().zip(&mut past.stages).enumerate() {
            xs = stage.step(&xs, state)?;
            if let Some(&split) = self.cfg.upsampling_ratios.get(i) {
                let (b, steps, width) = xs.dims3()?;
                xs = xs.reshape((b, steps * split, width / split))?;
            }
        }
        let xs = self
            .norm
            .forward(&self.blocks.step(&xs, &mut past.blocks)?)?;
        self.heads
            .iter()
            .map(|head| {
                let rows = head.forward(&xs)?.squeeze(0)?.t()?;
                let bins = rows.dim(0)? / 2;
                let magnitudes = rows.narrow(0, 0, bins)?.minimum(LOUDEST)?;
                Tensor::cat(&[&magnitudes, &rows.narrow(0, bins, bins)?], 0)
            })
            .collect()
    }
}

/// `xs` through a filter of an odd length centred on each sample.
fn filtered(xs: &[f32], filter: &[f32], out: &mut [f32]) {
    let half = filter.len() / 2;
    for (i, out) in out.iter_mut().enumerate() {
        let first = half.saturating_sub(i);
        let last = filter.len().min(xs.len() + half - i);
        *out += filter[first..last]
            .iter()
            .zip(&xs[i + first - half..])
            .map(|(a, b)| a * b)
            .sum::<f32>();
    }
}

/// The way from codes to samples, and the codebooks.
pub struct Codec {
    pub quantizer: Quantizer,
    decoder: Decoder,
    cfg: ZacConfig,
}

impl Codec {
    /// `vb` holds `quantizer` and `decoder`; it speaks up to `max_frames`.
    pub fn new(cfg: &ZacConfig, max_frames: usize, vb: &ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            quantizer: Quantizer::new(cfg, &vb.pp("quantizer"))?,
            decoder: Decoder::new(cfg, max_frames, &vb.pp("decoder"))?,
            cfg: cfg.clone(),
        })
    }

    pub fn config(&self) -> &ZacConfig {
        &self.cfg
    }

    /// The latents `(1, frames, width)` of frames.
    pub fn latents(&self, frames: &[Vec<u32>]) -> Result<Tensor> {
        self.latents_after(frames, &mut Vec::new())
    }

    fn latents_after(&self, frames: &[Vec<u32>], past: &mut Vec<Option<Tensor>>) -> Result<Tensor> {
        let device = self.decoder.norm.weight().device();
        let codes = Tensor::new(frames.concat(), device)?
            .reshape((frames.len(), self.cfg.num_codebooks))?
            .t()?
            .contiguous()?;
        self.quantizer.decode(&codes, past)
    }

    /// The samples of frames, a code for each codebook.
    pub fn decode(&self, frames: &[Vec<u32>]) -> Result<Vec<f32>> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let mut past = DecoderPast {
            semantic: Vec::new(),
            stages: self
                .decoder
                .stages
                .iter()
                .map(|_| Default::default())
                .collect(),
            blocks: Vec::new(),
        };
        let sizes = &self.decoder.cfg.istft_n_ffts;
        let mut spectra = sizes
            .iter()
            .map(|n_fft| vec![Vec::new(); n_fft + 2])
            .collect::<Vec<Vec<Vec<f32>>>>();
        for frames in frames.chunks(DECODED) {
            let latents = self.latents_after(frames, &mut past.semantic)?;
            for (rows, some) in spectra
                .iter_mut()
                .zip(self.decoder.spectra(&latents, &mut past)?)
            {
                let some = some.to_dtype(DType::F32)?.to_vec2::<f32>()?;
                rows.iter_mut()
                    .zip(some)
                    .for_each(|(row, some)| row.extend(some));
            }
        }
        let hop = self.decoder.cfg.istft_hop_length;
        let mut mixed = vec![0f32; spectra[0][0].len() * hop];
        for ((rows, &n_fft), filter) in spectra.iter().zip(sizes).zip(&self.decoder.mixer) {
            filtered(&istft_centered(rows, n_fft, hop), filter, &mut mixed);
        }
        let steps: usize = self.decoder.cfg.upsampling_ratios.iter().product();
        let inner = self.cfg.frame_rate * steps * hop;
        #[allow(clippy::cast_possible_truncation)]
        let (inner, rate) = (inner as u32, self.cfg.sampling_rate as u32);
        Ok(resample_hann_to(&mixed, inner, rate, LOWPASS_WIDTH).into_owned())
    }
}

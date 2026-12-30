//! Fish Audio's 44.1 kHz codec: a causal Descript codec with windowed transformers on both sides of its quantizers, one
//! semantic and nine residual. Its file has no config, so every width is read off the tensors.

use std::collections::HashMap;
use std::path::Path;

use inference_quant::{ShardedSafeTensors, ShardedVarBuilder};
use inference_tensor::nn::{Conv1d, Conv1dConfig, ConvTranspose1d, ConvTranspose1dConfig, Module};
use inference_tensor::pickle::PthTensors;
use inference_tensor::{D, DType, Device, Result, Tensor};

use inference_nn::layers::RmsNorm;

use crate::dac::DILATIONS;
use crate::layers::Activation;
use crate::mimi::{
    CausalConv, CausalTransConv, Names, Transformer, TransformerShape, TransformerState,
};
use crate::qwen3_tts::ConvNeXt;
use crate::voxcpm2::{Pasts, Unit};
use crate::weight_norm::Snake1d;

pub const SAMPLE_RATE: usize = 44_100;
const STATE_DICT: &str = "state_dict";
// what a module computes for itself, a square of 16384 flags among it
const BUFFERS: [&str; 2] = ["causal_mask", "freqs_cis"];
const HEAD_DIM: usize = 64;
const EPS: f64 = 1e-5;
const ROPE_THETA: f64 = 10_000.0;
const SNAKE_EPS: f64 = 1e-9;
const UNIT_EPS: f64 = 1e-12;
// the steps a transformer reads, of the encoder's 86 Hz and of the quantizer's 21.5 Hz
const ENCODER_WINDOW: usize = 512;
const FRAME_WINDOW: usize = 128;
const POSITIONS: usize = 32_768;
const FRAME_STRIDE: usize = 2;
// frames decoded at once, three seconds: the widest layers hold 96 channels at 44.1 kHz
const DECODED: usize = 64;
// and heard at once: thirty seconds in one piece took 5 GB
const ENCODED: usize = 64;
pub(super) const ENCODER_LAYERS: &str = "encoder.block.4.block.5.";
pub(super) const PRE_LAYERS: &str = "quantizer.pre_module.";
pub(super) const POST_LAYERS: &str = "quantizer.post_module.";
pub(super) const SEMANTIC: &str = "quantizer.semantic_quantizer.quantizers.0";
pub(super) const RESIDUAL: &str = "quantizer.quantizer.quantizers";

/// A frame's codes, the semantic one first.
pub type Frame = Vec<u32>;

/// The codec's tensors by the names of its own file, weight norms and quantizer projections folded in.
pub struct CodecWeights {
    tensors: HashMap<String, Tensor>,
    device: Device,
}

// `v` scaled to the norm `g` along all but its first dimension
fn normed(g: &Tensor, v: &Tensor) -> Result<Tensor> {
    let norm = v.sqr()?.sum_keepdim((1, 2))?.sqrt()?;
    v.broadcast_mul(g)?.broadcast_div(&norm)
}

pub(super) fn unit_rows(xs: &Tensor) -> Result<Tensor> {
    let norm = xs.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
    xs.broadcast_div(&norm.maximum(UNIT_EPS)?)
}

impl CodecWeights {
    pub fn new(tensors: HashMap<String, Tensor>, device: &Device) -> Self {
        Self {
            tensors,
            device: device.clone(),
        }
    }

    /// The tensors of a `codec.pth` whose names `part` keeps.
    pub fn open(path: &Path, part: fn(&str) -> bool, device: &Device) -> Result<Self> {
        // either the weights alone or a training checkpoint around them
        let nested = PthTensors::new(path, Some(STATE_DICT));
        let file = match nested {
            Ok(file) if !file.tensor_infos().is_empty() => file,
            _ => PthTensors::new(path, None)?,
        };
        let mut raw = HashMap::new();
        for name in file.tensor_infos().keys() {
            if part(name) && !BUFFERS.iter().any(|buffer| name.ends_with(buffer)) {
                let Some(tensor) = file.get(name)? else {
                    continue;
                };
                let tensor = tensor.to_device(device)?.to_dtype(DType::F32)?;
                raw.insert(name.clone(), tensor);
            }
        }
        Ok(Self::new(Self::folded(raw)?, device))
    }

    fn folded(raw: HashMap<String, Tensor>) -> Result<HashMap<String, Tensor>> {
        const FORMS: [(&str, &str); 2] = [
            (
                ".parametrizations.weight.original0",
                ".parametrizations.weight.original1",
            ),
            (".weight_g", ".weight_v"),
        ];
        let mut tensors = HashMap::with_capacity(raw.len());
        for (name, tensor) in &raw {
            if let Some((stem, v)) = FORMS
                .iter()
                .find_map(|(g, v)| Some((name.strip_suffix(g)?, v)))
            {
                let v = raw.get(&format!("{stem}{v}")).ok_or_else(|| {
                    inference_tensor::Error::Msg(format!("`{stem}` has half a weight norm"))
                })?;
                tensors.insert(format!("{stem}.weight"), normed(tensor, v)?);
            } else if !FORMS.iter().any(|(_, v)| name.ends_with(v)) {
                tensors.insert(name.clone(), tensor.clone());
            }
        }
        let quantizers = tensors
            .keys()
            .filter_map(|name| Some(name.strip_suffix(".codebook.weight")?.to_string()))
            .collect::<Vec<_>>();
        for stem in quantizers {
            let mut take = |part: &str| {
                let name = format!("{stem}.{part}");
                tensors.remove(&name).ok_or_else(|| missing(&name))
            };
            let codes = take("codebook.weight")?;
            let out = take("out_proj.weight")?.squeeze(2)?;
            let table = codes
                .matmul(&out.t()?)?
                .broadcast_add(&take("out_proj.bias")?)?;
            let heard = take("in_proj.weight").and_then(|weight| weight.squeeze(2));
            tensors.insert(format!("{stem}.table"), table);
            tensors.insert(format!("{stem}.unit"), unit_rows(&codes)?);
            tensors.insert(format!("{stem}.in_proj.weight"), heard?);
        }
        Ok(tensors)
    }

    fn get(&self, name: &str) -> Result<Tensor> {
        self.tensors.get(name).cloned().ok_or_else(|| missing(name))
    }

    fn vb(&self, prefix: &str) -> ShardedVarBuilder {
        let under = self
            .tensors
            .iter()
            .filter_map(|(name, tensor)| {
                Some((name.strip_prefix(prefix)?.to_string(), tensor.clone()))
            })
            .collect::<HashMap<_, _>>();
        ShardedSafeTensors::wrap(under, DType::F32, self.device.clone())
    }

    fn count(&self, stem: &str, last: &str) -> usize {
        (0..)
            .take_while(|i| self.tensors.contains_key(&format!("{stem}{i}{last}")))
            .count()
    }

    fn conv(&self, name: &str, stride: usize, dilation: usize) -> Result<CausalConv> {
        let config = Conv1dConfig {
            stride,
            dilation,
            ..Default::default()
        };
        let bias = self.get(&format!("{name}.conv.bias"))?;
        let weight = self.get(&format!("{name}.conv.weight"))?;
        CausalConv::of(&Conv1d::new(weight, Some(bias), config))
    }

    // two strides wide
    fn wide_conv(&self, name: &str) -> Result<(CausalConv, usize)> {
        let stride = self.get(&format!("{name}.conv.weight"))?.dim(2)? / 2;
        Ok((self.conv(name, stride, 1)?, stride))
    }

    fn upsample(&self, name: &str, stride: Option<usize>) -> Result<(CausalTransConv, usize)> {
        let weight = self.get(&format!("{name}.conv.weight"))?;
        let stride = stride.unwrap_or(weight.dim(2)? / 2);
        let config = ConvTranspose1dConfig {
            stride,
            ..Default::default()
        };
        let bias = self.get(&format!("{name}.conv.bias"))?;
        let conv = ConvTranspose1d::new(weight, Some(bias), config);
        Ok((CausalTransConv::of(&conv)?, stride))
    }

    fn snake(&self, name: &str) -> Result<Snake1d> {
        let alpha = self.get(&format!("{name}.alpha"))?;
        Snake1d::new(alpha.flatten_all()?.reshape((1, (), 1))?, SNAKE_EPS)
    }

    fn units(&self, prefix: &str, first: usize) -> Result<Vec<Unit>> {
        let units = DILATIONS.iter().zip(first..);
        units
            .map(|(&dilation, at)| {
                let unit = format!("{prefix}{at}.block");
                Ok(Unit {
                    act1: self.snake(&format!("{unit}.0"))?,
                    conv1: self.conv(&format!("{unit}.1"), 1, dilation)?,
                    act2: self.snake(&format!("{unit}.2"))?,
                    conv2: self.conv(&format!("{unit}.3"), 1, 1)?,
                })
            })
            .collect()
    }

    fn convnext(&self, name: &str) -> Result<ConvNeXt> {
        let vb = self.vb(&format!("{name}."));
        ConvNeXt::new(self.get(&format!("{name}.gamma"))?.dim(0)?, &vb)
    }

    fn windowed(&self, prefix: &str, window: usize) -> Result<Windowed> {
        let layers = format!("{prefix}layers.");
        let (hidden, inner) = self
            .get(&format!("{layers}0.attention.wo.weight"))?
            .dims2()?;
        let intermediate = self
            .get(&format!("{layers}0.feed_forward.w1.weight"))?
            .dim(0)?;
        let heads = inner / HEAD_DIM;
        let shape = TransformerShape {
            hidden,
            intermediate,
            layers: self.count(&layers, ".ffn_norm.weight"),
            heads,
            kv_heads: heads,
            head_dim: HEAD_DIM,
            act: Activation::Silu,
            gated: true,
            eps: EPS,
            theta: ROPE_THETA,
            max_positions: POSITIONS,
            window: Some(window),
        };
        let vb = self.vb(prefix);
        Ok(Windowed {
            layers: Transformer::new(&shape, Names::Fish, &vb, &self.device)?,
            norm: RmsNorm::new(hidden, EPS, vb.pp("norm"))?,
        })
    }

    fn quantizers(&self) -> Result<Vec<String>> {
        let residual = self.count(&format!("{RESIDUAL}."), ".table");
        let names = (0..residual).map(|i| format!("{RESIDUAL}.{i}"));
        Ok(std::iter::once(SEMANTIC.to_string()).chain(names).collect())
    }
}

fn missing(name: &str) -> inference_tensor::Error {
    inference_tensor::Error::Msg(format!("Fish Audio's codec has no `{name}`"))
}

// a transformer over `(1, width, steps)`, and its norm
struct Windowed {
    layers: Transformer,
    norm: RmsNorm,
}

impl Windowed {
    fn run(&self, xs: &Tensor, state: Option<&mut TransformerState>) -> Result<Tensor> {
        let xs = self.layers.run(&xs.transpose(1, 2)?.contiguous()?, state)?;
        self.norm.forward(&xs)?.transpose(1, 2)?.contiguous()
    }
}

struct Upsample {
    act: Snake1d,
    conv: CausalTransConv,
    units: Vec<Unit>,
}

/// What the decoder keeps of the frames before the next ones.
#[derive(Default)]
pub struct Decoded {
    transformer: TransformerState,
    pasts: Pasts,
}

/// Codes to samples.
pub struct Decoder {
    // each quantizer's codes as latents
    tables: Vec<Tensor>,
    transformer: Windowed,
    frames: Vec<(CausalTransConv, ConvNeXt)>,
    first: CausalConv,
    blocks: Vec<Upsample>,
    act: Snake1d,
    last: CausalConv,
    device: Device,
    /// Samples in a frame.
    pub hop: usize,
}

impl Decoder {
    /// Whether it is built from the tensor.
    pub fn reads(name: &str) -> bool {
        !Encoder::reads(name) || name.contains("quantizers.")
    }

    pub fn new(weights: &CodecWeights) -> Result<Self> {
        let tables = weights
            .quantizers()?
            .iter()
            .map(|name| weights.get(&format!("{name}.table")))
            .collect::<Result<Vec<_>>>()?;
        let mut hop = 1;
        let frames = (0..weights.count("quantizer.upsample.", ".0.conv.weight"))
            .map(|i| {
                let name = format!("quantizer.upsample.{i}");
                let (conv, stride) = weights.upsample(&format!("{name}.0"), Some(FRAME_STRIDE))?;
                hop *= stride;
                Ok((conv, weights.convnext(&format!("{name}.1"))?))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut blocks = Vec::new();
        while weights
            .tensors
            .contains_key(&format!("decoder.model.{}.block.0.alpha", blocks.len() + 1))
        {
            let block = format!("decoder.model.{}.block.", blocks.len() + 1);
            let (conv, stride) = weights.upsample(&format!("{block}1"), None)?;
            hop *= stride;
            blocks.push(Upsample {
                act: weights.snake(&format!("{block}0"))?,
                conv,
                units: weights.units(&block, 2)?,
            });
        }
        let after = blocks.len() + 1;
        Ok(Self {
            tables,
            transformer: weights.windowed(POST_LAYERS, FRAME_WINDOW)?,
            frames,
            first: weights.conv("decoder.model.0", 1, 1)?,
            blocks,
            act: weights.snake(&format!("decoder.model.{after}"))?,
            last: weights.conv(&format!("decoder.model.{}", after + 1), 1, 1)?,
            device: weights.device.clone(),
            hop,
        })
    }

    pub fn codebooks(&self) -> usize {
        self.tables.len()
    }

    /// The codes a residual quantizer has.
    pub fn residual_codes(&self) -> Result<usize> {
        self.tables[self.tables.len() - 1].dim(0)
    }

    /// The samples of `frames`, which follow those `past` holds.
    pub fn step(&self, frames: &[Frame], past: &mut Decoded) -> Result<Vec<f32>> {
        let mut latents: Option<Tensor> = None;
        for (g, table) in self.tables.iter().enumerate() {
            let codes = frames.iter().map(|frame| frame[g]).collect::<Vec<_>>();
            let codes = Tensor::from_vec(codes, frames.len(), &self.device)?;
            let some = table.index_select(&codes, 0)?;
            latents = Some(match latents {
                Some(latents) => (latents + some)?,
                None => some,
            });
        }
        let Some(latents) = latents else {
            inference_tensor::bail!("the codec has no quantizers")
        };
        let xs = latents.t()?.unsqueeze(0)?;
        let mut xs = self.transformer.run(&xs, Some(&mut past.transformer))?;
        let pasts = &mut past.pasts;
        pasts.rewind();
        for (conv, block) in &self.frames {
            xs = block.step(&conv.forward(&xs)?, pasts.next())?;
        }
        xs = self.first.step(&xs, pasts.next())?;
        for block in &self.blocks {
            xs = block.conv.step(&block.act.forward(&xs)?, pasts.next())?;
            for unit in &block.units {
                xs = unit.step(&xs, pasts)?;
            }
        }
        let xs = self.last.step(&self.act.forward(&xs)?, pasts.next())?;
        xs.tanh()?.flatten_all()?.to_vec1::<f32>()
    }

    pub fn decode(&self, frames: &[Frame]) -> Result<Vec<f32>> {
        let mut past = Decoded::default();
        let mut samples = Vec::with_capacity(frames.len() * self.hop);
        for some in frames.chunks(DECODED) {
            samples.extend(self.step(some, &mut past)?);
        }
        Ok(samples)
    }
}

struct Downsample {
    units: Vec<Unit>,
    act: Snake1d,
    conv: CausalConv,
}

struct Quantizer {
    // (code width, width) and what it adds
    weight: Tensor,
    bias: Tensor,
    unit: Tensor,
    table: Tensor,
}

/// Samples to codes.
pub struct Encoder {
    first: CausalConv,
    blocks: Vec<Downsample>,
    // over what the last block leaves
    transformer: Windowed,
    act: Snake1d,
    last: CausalConv,
    frames: Vec<(CausalConv, ConvNeXt)>,
    latents: Windowed,
    quantizers: Vec<Quantizer>,
    device: Device,
    hop: usize,
}

impl Encoder {
    /// Whether it is built from the tensor.
    pub fn reads(name: &str) -> bool {
        ["encoder.", "quantizer.downsample.", PRE_LAYERS]
            .iter()
            .any(|part| name.starts_with(part))
            || name.contains("quantizers.")
    }

    pub fn new(weights: &CodecWeights) -> Result<Self> {
        let mut hop = 1;
        let mut blocks = Vec::new();
        while weights
            .tensors
            .contains_key(&format!("encoder.block.{}.block.3.alpha", blocks.len() + 1))
        {
            let block = format!("encoder.block.{}.block.", blocks.len() + 1);
            let (conv, stride) = weights.wide_conv(&format!("{block}4"))?;
            hop *= stride;
            blocks.push(Downsample {
                units: weights.units(&block, 0)?,
                act: weights.snake(&format!("{block}3"))?,
                conv,
            });
        }
        let after = blocks.len() + 1;
        let frames = (0..weights.count("quantizer.downsample.", ".0.conv.weight"))
            .map(|i| {
                let name = format!("quantizer.downsample.{i}");
                hop *= FRAME_STRIDE;
                Ok((
                    weights.conv(&format!("{name}.0"), FRAME_STRIDE, 1)?,
                    weights.convnext(&format!("{name}.1"))?,
                ))
            })
            .collect::<Result<_>>()?;
        let quantizers = weights
            .quantizers()?
            .iter()
            .map(|name| {
                let part = |part: &str| weights.get(&format!("{name}.{part}"));
                Ok(Quantizer {
                    weight: part("in_proj.weight")?,
                    bias: part("in_proj.bias")?,
                    unit: part("unit")?,
                    table: part("table")?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            first: weights.conv("encoder.block.0", 1, 1)?,
            blocks,
            transformer: weights.windowed(ENCODER_LAYERS, ENCODER_WINDOW)?,
            act: weights.snake(&format!("encoder.block.{after}"))?,
            last: weights.conv(&format!("encoder.block.{}", after + 1), 1, 1)?,
            frames,
            latents: weights.windowed(PRE_LAYERS, FRAME_WINDOW)?,
            quantizers,
            device: weights.device.clone(),
            hop,
        })
    }

    /// The latents `(frames, width)` of samples, silence filling up the last frame. The convolutions at the samples' rate
    /// read `piece` frames at once, which changes the memory they take and not what they hear.
    pub fn latents(&self, samples: &[f32], piece: usize) -> Result<Tensor> {
        let mut samples = samples.to_vec();
        samples.resize(samples.len().next_multiple_of(self.hop), 0.0);
        let mut pasts = Pasts::default();
        let mut pieces = Vec::new();
        for some in samples.chunks(piece * self.hop) {
            pasts.rewind();
            let xs = Tensor::from_vec(some.to_vec(), (1, 1, some.len()), &self.device)?;
            let mut xs = self.first.step(&xs, pasts.next())?;
            for block in &self.blocks {
                for unit in &block.units {
                    xs = unit.step(&xs, &mut pasts)?;
                }
                xs = block.conv.step(&block.act.forward(&xs)?, pasts.next())?;
            }
            pieces.push(xs);
        }
        let xs = self
            .transformer
            .run(&Tensor::cat(&pieces, D::Minus1)?, None)?;
        let mut xs = self.last.forward(&self.act.forward(&xs)?)?;
        for (conv, block) in &self.frames {
            xs = block.forward(&conv.forward(&xs)?)?;
        }
        self.latents.run(&xs, None)?.squeeze(0)?.t()?.contiguous()
    }

    /// The codes of latents `(frames, width)`: each quantizer takes the nearest by angle to what those before it left.
    pub fn quantize(&self, latents: &Tensor) -> Result<Vec<Frame>> {
        let mut left = latents.clone();
        let mut codes = Vec::with_capacity(self.quantizers.len());
        for quantizer in &self.quantizers {
            let narrow = left
                .matmul(&quantizer.weight.t()?)?
                .broadcast_add(&quantizer.bias)?;
            let nearest = unit_rows(&narrow)?
                .matmul(&quantizer.unit.t()?)?
                .argmax(D::Minus1)?;
            left = (left - quantizer.table.index_select(&nearest, 0)?)?;
            codes.push(nearest);
        }
        Tensor::stack(&codes, 1)?.to_vec2::<u32>()
    }

    pub fn encode(&self, samples: &[f32]) -> Result<Vec<Frame>> {
        self.quantize(&self.latents(samples, ENCODED)?)
    }
}

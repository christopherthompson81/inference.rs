//! ZAC-1's encoder: samples to latents through causal transformers, and to semantic latents through the first layers of
//! Wav2Vec2-BERT, 20 seconds at a time, ten of them heard before.

use inference_audio::kaldi::{FrameWindow, fbank_windowed};
use inference_audio::mel::{resample_hann, resample_hann_to};
use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{LayerNorm, Linear, Module, ops};
use inference_tensor::{D, DType, Device, Result, Tensor};

use super::codec::{ConvNeXt, LOWPASS_WIDTH, Quantizer, Stage, StageShape, layer_norm, pointwise};
use super::config::{TeacherConfig, ZacConfig};
use crate::bidirectional::split_heads;
use crate::dac::DILATIONS;
use crate::mimi::{CausalConv, linear};
use crate::weight_norm::Snake1d;

const KERNEL: usize = 7;
const TEACHER_RATE: u32 = 16_000;
const TEACHER_MELS: usize = 80;
// frames of the teacher's features joined into one
const STACKED: usize = 2;
const FEATURE_EPS: f32 = 1e-7;
const PCM_SCALE: f32 = 32_768.0;
// steps the first stage reads at once, which bounds its attention scores
const ENCODED: usize = 960;

struct ResidualUnit {
    snake1: Snake1d,
    conv1: CausalConv,
    snake2: Snake1d,
    conv2: CausalConv,
}

struct Block {
    units: Vec<ResidualUnit>,
    snake: Snake1d,
    down: CausalConv,
}

fn snake(channels: usize, vb: &ShardedVarBuilder) -> Result<Snake1d> {
    Snake1d::new(vb.get((1, channels, 1), "alpha")?, 0.0)
}

struct AcousticEncoder {
    conv: CausalConv,
    blocks: Vec<Block>,
    stages: Vec<Stage>,
    patches: Vec<usize>,
}

impl AcousticEncoder {
    fn new(cfg: &ZacConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let latent = cfg.latent_size;
        let cfg = &cfg.encoder_config;
        let conv = |from, to, shape, vb: ShardedVarBuilder| {
            CausalConv::with(from, to, shape, true, false, &vb)
        };
        let sub = vb.pp("subsampler");
        let mut width = cfg.subsampling_conv_channels;
        let first = conv(1, width, (KERNEL, 1, 1, 1), sub.pp("conv_in.conv"))?;
        let mut blocks = Vec::with_capacity(cfg.downsampling_ratios.len());
        for (i, &stride) in cfg.downsampling_ratios.iter().enumerate() {
            let vb = sub.pp("blocks").pp(i);
            let unit = |(j, dilation): (usize, usize)| {
                let vb = vb.pp(format!("res_unit{}", j + 1));
                Ok(ResidualUnit {
                    snake1: snake(width, &vb.pp("snake1"))?,
                    conv1: conv(width, width, (KERNEL, 1, dilation, 1), vb.pp("conv1.conv"))?,
                    snake2: snake(width, &vb.pp("snake2"))?,
                    conv2: conv(width, width, (1, 1, 1, 1), vb.pp("conv2"))?,
                })
            };
            blocks.push(Block {
                units: DILATIONS
                    .into_iter()
                    .enumerate()
                    .map(unit)
                    .collect::<Result<_>>()?,
                snake: snake(width, &vb.pp("snake1"))?,
                down: conv(
                    width,
                    2 * width,
                    (2 * stride, stride, 1, 1),
                    vb.pp("conv1.conv"),
                )?,
            });
            width *= 2;
        }
        let mut stages = Vec::with_capacity(cfg.depths.len());
        let mut positions = cfg.chunk_length * cfg.patch_sizes.iter().product::<usize>();
        for (i, (&patch, &depth)) in cfg.patch_sizes.iter().zip(&cfg.depths).enumerate() {
            positions /= patch;
            let to = match cfg.hidden_sizes.get(i + 1) {
                Some(next) => next / cfg.patch_sizes[i + 1],
                None => latent,
            };
            let shape = StageShape {
                from: width * patch,
                width: cfg.hidden_sizes[i],
                to: Some(to),
                depth,
                window: cfg.sliding_windows[i],
                head_dim: cfg.head_dim,
                mlp_ratio: cfg.mlp_ratio,
                eps: cfg.norm_eps,
                theta: cfg.rope_parameters.rope_theta,
                max_positions: positions,
            };
            stages.push(Stage::new(&shape, &vb.pp("stages").pp(i))?);
            width = to;
        }
        Ok(Self {
            conv: first,
            blocks,
            stages,
            patches: cfg.patch_sizes.clone(),
        })
    }

    /// The latents `(1, frames, width)` of a chunk of samples `(1, 1, samples)`.
    fn forward(&self, samples: &Tensor) -> Result<Tensor> {
        let mut xs = self.conv.forward(samples)?;
        for block in &self.blocks {
            for unit in &block.units {
                let ys = unit.conv1.forward(&unit.snake1.forward(&xs)?)?;
                xs = (xs + unit.conv2.forward(&unit.snake2.forward(&ys)?)?)?;
            }
            xs = block.down.forward(&block.snake.forward(&xs)?)?;
        }
        let xs = xs.transpose(1, 2)?.contiguous()?;
        let mut states = self
            .stages
            .iter()
            .map(|_| Default::default())
            .collect::<Vec<_>>();
        let (steps, read) = (xs.dim(1)?, ENCODED * self.patches[0]);
        let mut latents = Vec::new();
        for start in (0..steps).step_by(read) {
            let mut xs = xs.narrow(1, start, read.min(steps - start))?;
            for ((stage, state), patch) in self.stages.iter().zip(&mut states).zip(&self.patches) {
                let (b, steps, width) = xs.dims3()?;
                xs = xs.reshape((b, steps / patch, width * patch))?;
                xs = stage.step(&xs, state)?;
            }
            latents.push(xs);
        }
        Tensor::cat(&latents, 1)
    }
}

struct FeedForward {
    norm: LayerNorm,
    up: Linear,
    down: Linear,
}

impl FeedForward {
    fn new(cfg: &TeacherConfig, name: &str, vb: &ShardedVarBuilder) -> Result<Self> {
        let (width, inner) = (cfg.hidden_size, cfg.intermediate_size);
        Ok(Self {
            norm: layer_norm(
                width,
                cfg.layer_norm_eps,
                &vb.pp(format!("{name}_layer_norm")),
            )?,
            up: linear(width, inner, true, &vb.pp(name).pp("intermediate_dense"))?,
            down: linear(inner, width, true, &vb.pp(name).pp("output_dense"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let ys = self.up.forward(&self.norm.forward(xs)?)?.silu()?;
        xs + (self.down.forward(&ys)? * 0.5)?
    }
}

struct TeacherLayer {
    ffn1: FeedForward,
    attention_norm: LayerNorm,
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
    // (distances, head_dim)
    distances: Tensor,
    conv_norm: LayerNorm,
    gated: Linear,
    depthwise: CausalConv,
    depthwise_norm: LayerNorm,
    pointwise: Linear,
    ffn2: FeedForward,
    norm: LayerNorm,
    heads: usize,
}

impl TeacherLayer {
    fn new(cfg: &TeacherConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let width = cfg.hidden_size;
        let (attention, conv) = (vb.pp("self_attn"), vb.pp("conv_module"));
        let norm = |vb: ShardedVarBuilder| layer_norm(width, cfg.layer_norm_eps, &vb);
        let square = |name: &str| linear(width, width, true, &attention.pp(name));
        let distances = cfg.left_max_position_embeddings + cfg.right_max_position_embeddings + 1;
        let head_dim = width / cfg.num_attention_heads;
        Ok(Self {
            ffn1: FeedForward::new(cfg, "ffn1", vb)?,
            attention_norm: norm(vb.pp("self_attn_layer_norm"))?,
            q: square("linear_q")?,
            k: square("linear_k")?,
            v: square("linear_v")?,
            out: square("linear_out")?,
            distances: attention.get((distances, head_dim), "distance_embedding.weight")?,
            conv_norm: norm(conv.pp("layer_norm"))?,
            gated: pointwise(width, 2 * width, false, &conv.pp("pointwise_conv1"))?,
            depthwise: CausalConv::with(
                width,
                width,
                (cfg.conv_depthwise_kernel_size, 1, 1, width),
                false,
                false,
                &conv.pp("depthwise_conv"),
            )?,
            depthwise_norm: norm(conv.pp("depthwise_layer_norm"))?,
            pointwise: pointwise(width, width, false, &conv.pp("pointwise_conv2"))?,
            ffn2: FeedForward::new(cfg, "ffn2", vb)?,
            norm: norm(vb.pp("final_layer_norm"))?,
            heads: cfg.num_attention_heads,
        })
    }

    /// `offsets` `(steps * steps)` names each pair of steps' distance.
    fn attend(&self, xs: &Tensor, offsets: &Tensor) -> Result<Tensor> {
        let heads = |proj: &Linear| split_heads(&proj.forward(xs)?, self.heads);
        let (q, k, v) = (heads(&self.q)?, heads(&self.k)?, heads(&self.v)?);
        let (b, count, steps, dim) = q.dims4()?;
        let mut scores = q.matmul(&k.transpose(2, 3)?.contiguous()?)?;
        // each step's query against the distances to every other, `(steps, heads, steps)`
        let by_step = q.squeeze(0)?.transpose(0, 1)?.contiguous()?;
        let table = self
            .distances
            .index_select(offsets, 0)?
            .reshape((steps, steps, dim))?;
        let near = by_step.matmul(&table.transpose(1, 2)?.contiguous()?)?;
        scores = (scores + near.transpose(0, 1)?.unsqueeze(0)?)?;
        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0 / (dim as f64).sqrt();
        let weights = ops::softmax_last_dim(&(scores * scale)?)?;
        let ys = weights
            .matmul(&v)?
            .transpose(1, 2)?
            .reshape((b, steps, count * dim))?;
        self.out.forward(&ys)
    }

    fn convolve(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self.gated.forward(&self.conv_norm.forward(xs)?)?;
        let half = xs.dim(D::Minus1)? / 2;
        let gate = ops::sigmoid(&xs.narrow(D::Minus1, half, half)?)?;
        let xs = (xs.narrow(D::Minus1, 0, half)? * gate)?;
        let xs = self
            .depthwise
            .forward(&xs.transpose(1, 2)?.contiguous()?)?
            .transpose(1, 2)?
            .contiguous()?;
        self.pointwise
            .forward(&self.depthwise_norm.forward(&xs)?.silu()?)
    }

    fn forward(&self, xs: &Tensor, offsets: &Tensor) -> Result<Tensor> {
        let xs = self.ffn1.forward(xs)?;
        let xs = (&xs + self.attend(&self.attention_norm.forward(&xs)?, offsets)?)?;
        let xs = (&xs + self.convolve(&xs)?)?;
        self.norm.forward(&self.ffn2.forward(&xs)?)
    }
}

/// The first layers of Wav2Vec2-BERT 2.0.
struct Teacher {
    norm: LayerNorm,
    projection: Linear,
    layers: Vec<TeacherLayer>,
    // the furthest steps back and ahead that are told apart
    reach: (usize, usize),
}

impl Teacher {
    fn new(cfg: &TeacherConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let (from, into) = (
            cfg.feature_projection_input_dim,
            vb.pp("feature_projection"),
        );
        Ok(Self {
            norm: layer_norm(from, cfg.layer_norm_eps, &into.pp("layer_norm"))?,
            projection: linear(from, cfg.hidden_size, true, &into.pp("projection"))?,
            layers: (0..cfg.num_hidden_layers)
                .map(|i| TeacherLayer::new(cfg, &vb.pp("encoder.layers").pp(i)))
                .collect::<Result<_>>()?,
            reach: (
                cfg.left_max_position_embeddings,
                cfg.right_max_position_embeddings,
            ),
        })
    }

    fn forward(&self, features: &Tensor) -> Result<Tensor> {
        let steps = features.dim(1)?;
        let (back, ahead) = self.reach;
        let offsets = (0..steps)
            .flat_map(|from| {
                (0..steps).map(move |to| {
                    let distance = (to + back).saturating_sub(from).min(back + ahead);
                    u32::try_from(distance).unwrap_or(0)
                })
            })
            .collect::<Vec<_>>();
        let offsets = Tensor::new(offsets, features.device())?;
        let mut xs = self.projection.forward(&self.norm.forward(features)?)?;
        for layer in &self.layers {
            xs = layer.forward(&xs, &offsets)?;
        }
        Ok(xs)
    }
}

/// `(frames, steps)`: each frame's mean of the teacher's steps two frames wide around it.
#[allow(clippy::cast_precision_loss)]
fn frame_weights(frames: usize, steps: usize) -> Vec<f32> {
    let ratio = (steps as f64 / frames as f64) as f32;
    (0..frames)
        .flat_map(|frame| {
            let center = (frame as f32 + 0.5) * ratio;
            let left = (center - ratio).max(0.0);
            let right = (center + ratio).min(steps as f32);
            (0..steps).map(move |step| {
                let step = step as f32;
                ((step + 1.0).min(right) - step.max(left)).max(0.0) / (right - left)
            })
        })
        .collect()
}

/// The teacher's features of a chunk at 16 kHz, `(steps, mels * STACKED)` in a row.
#[allow(clippy::cast_precision_loss)]
fn teacher_features(samples: &[f32]) -> Vec<f32> {
    let scaled = samples.iter().map(|x| x * PCM_SCALE).collect::<Vec<_>>();
    let mut rows = fbank_windowed(&scaled, TEACHER_RATE, TEACHER_MELS, FrameWindow::Povey);
    let count = rows.len() as f64;
    for mel in 0..TEACHER_MELS {
        let mean = rows.iter().map(|row| f64::from(row[mel])).sum::<f64>() / count;
        let squares = rows.iter().map(|row| (f64::from(row[mel]) - mean).powi(2));
        let spread = (squares.sum::<f64>() / (count - 1.0) + f64::from(FEATURE_EPS)).sqrt();
        for row in &mut rows {
            #[allow(clippy::cast_possible_truncation)]
            let value = ((f64::from(row[mel]) - mean) / spread) as f32;
            row[mel] = value;
        }
    }
    rows.truncate(rows.len() / STACKED * STACKED);
    rows.concat()
}

pub struct Encoder {
    acoustic: AcousticEncoder,
    teacher: Teacher,
    // (1, frames, steps)
    weights: Tensor,
    into: Linear,
    adapter: ConvNeXt,
    cfg: ZacConfig,
    device: Device,
}

impl Encoder {
    pub fn new(cfg: &ZacConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let (semantic, part) = (cfg.semantic_hidden_size, &cfg.encoder_config);
        let (frames, steps) = (part.chunk_length, part.semantic_chunk_length);
        let adapter = vb.pp("semantic_adapter");
        let teacher = &part.semantic_model_config;
        Ok(Self {
            acoustic: AcousticEncoder::new(cfg, &vb.pp("acoustic_encoder"))?,
            teacher: Teacher::new(teacher, &vb.pp("semantic_model"))?,
            weights: Tensor::from_vec(
                frame_weights(frames, steps),
                (1, frames, steps),
                vb.device(),
            )?,
            into: pointwise(teacher.hidden_size, semantic, true, &adapter.pp("in_proj"))?,
            adapter: ConvNeXt::new(
                semantic,
                part.semantic_adapter_intermediate_size,
                part.semantic_adapter_num_layers,
                &adapter,
            )?,
            cfg: cfg.clone(),
            device: vb.device().clone(),
        })
    }

    /// The latents and semantic latents `(1, frames, width)` of a chunk: its samples at the encoder's rate and at the
    /// codec's own.
    fn chunk(&self, inner: &[f32], samples: &[f32]) -> Result<(Tensor, Tensor)> {
        let inner = Tensor::from_slice(inner, (1, 1, inner.len()), &self.device)?;
        #[allow(clippy::cast_possible_truncation)]
        let heard = resample_hann(samples, self.cfg.sampling_rate as u32, TEACHER_RATE);
        let features = teacher_features(&heard);
        let width = TEACHER_MELS * STACKED;
        let shape = (1, features.len() / width, width);
        let features = Tensor::from_vec(features, shape, &self.device)?;
        let states = self.teacher.forward(&features)?;
        let states = self.weights.matmul(&states.to_dtype(DType::F32)?)?;
        let semantic = self
            .adapter
            .step(&self.into.forward(&states)?, &mut Vec::new())?;
        Ok((self.acoustic.forward(&inner)?, semantic))
    }

    /// The latents and semantic latents of each chunk of a clip at the codec's rate, in turn.
    pub fn latents(&self, clip: &[f32]) -> Result<Vec<(Tensor, Tensor)>> {
        let part = &self.cfg.encoder_config;
        let (hop, length, stride) = (self.cfg.hop(), part.chunk_length, part.chunk_stride);
        let frames = clip.len().div_ceil(hop);
        let chunks = 1 + frames.saturating_sub(length).div_ceil(stride);
        let peak = clip.iter().fold(1f32, |peak, x| peak.max(x.abs()));
        let mut samples = clip.iter().map(|x| x / peak).collect::<Vec<_>>();
        samples.resize(((chunks - 1) * stride + length) * hop, 0.0);
        let steps = part.downsampling_ratios.iter().chain(&part.patch_sizes);
        let inner_hop: usize = steps.product();
        #[allow(clippy::cast_possible_truncation)]
        let (rate, inner_rate) = (
            self.cfg.sampling_rate as u32,
            (self.cfg.frame_rate * inner_hop) as u32,
        );
        let mut inner = resample_hann_to(&samples, rate, inner_rate, LOWPASS_WIDTH).into_owned();
        // what the resampler lets out past the clip's end is not heard
        let kept = (clip.len() * inner_rate as usize).div_ceil(rate as usize);
        inner[kept..].fill(0.0);
        (0..chunks)
            .map(|i| {
                let (start, end) = (i * stride, i * stride + length);
                self.chunk(
                    &inner[start * inner_hop..end * inner_hop],
                    &samples[start * hop..end * hop],
                )
            })
            .collect()
    }

    /// The frames of a clip at the codec's rate, a code for each codebook.
    pub fn encode(&self, clip: &[f32], quantizer: &Quantizer) -> Result<Vec<Vec<u32>>> {
        let part = &self.cfg.encoder_config;
        let mut found = Vec::new();
        for (i, (latents, semantic)) in self.latents(clip)?.iter().enumerate() {
            let codes = quantizer.encode(latents, semantic)?.t()?;
            // a later chunk's first frames are only heard
            let heard = match i {
                0 => 0,
                _ => part.chunk_length - part.chunk_stride,
            };
            found.extend(
                codes
                    .to_dtype(DType::U32)?
                    .to_vec2::<u32>()?
                    .into_iter()
                    .skip(heard),
            );
        }
        found.truncate(clip.len().div_ceil(self.cfg.hop()));
        Ok(found)
    }
}

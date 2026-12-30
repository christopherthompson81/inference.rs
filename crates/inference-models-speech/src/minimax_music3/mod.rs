//! MiniMax-Music3 (`MiniMaxAI/MiniMax-Music3`): a Qwen3 and a small decoder after it that write a song's codes from a
//! description and lyrics, a flow that draws latents after their states a window at a time, and a decoder of the latents
//! to 44.1 kHz stereo.

mod config;
mod flow;
mod prompt;
mod writer;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use inference_quant::{Convolution, ShardedSafeTensors, ShardedVarBuilder};
use inference_tensor::nn::{Conv1d, Module, VarBuilder};
use inference_tensor::{DType, Device, Result, Tensor};
use rand_isaac::Isaac64Rng;

pub use config::{
    ConditionConfig, DEPTH_PARTS, DepthConfig, FLOW_PARTS, FlowConfig, MODEL_TYPE,
    MiniMaxMusic3Sampling, VocoderConfig, WriterConfig, is_config,
};
pub use flow::{ConditionEncoder, FlowDecoder, Overlap, Solve};
pub use prompt::{SongReader, clean_caption, normalize_lyrics, unasked};
pub use writer::{Frame, Pick, Writer, Writing};

use crate::dac::{Decoder, DecoderShape, Layout};
use crate::utils::sample_among;
use crate::weight_norm::conv1d;
use crate::{GeneratedMusic, MusicCapabilities, MusicOptions, Noise, Watch};

pub const FRAMES_PER_SECOND: usize = 25;
const MOST_FRAMES: usize = 9_000;
/// The frames whose latents are drawn at once, and how far each window is from the one before.
pub const WINDOW: usize = 200;
const HOP: usize = 100;
// of the latents two windows share, those that the later is drawn towards
const OVERLAP: usize = 172;
// the latents whose sound is left out where windows meet: the later one's first and the earlier one's last
const LEAVE_FIRST: usize = 86;
const LEAVE_LAST: usize = 2 * OVERLAP - LEAVE_FIRST;
const STEREO: usize = 2;

/// Each part's folder in the published checkpoint, which names its file in audio.cpp's package.
pub const LANGUAGE_MODEL: &str = "language_model";
pub const DEPTH_DECODER: &str = "rvq_depth_decoder";
pub const CONDITION_ENCODER: &str = "condition_encoder";
pub const TRANSFORMER: &str = "transformer";
pub const VOCODER: &str = "vocoder";
pub const PARTS: [&str; 5] = [
    LANGUAGE_MODEL,
    DEPTH_DECODER,
    CONDITION_ENCODER,
    TRANSFORMER,
    VOCODER,
];
pub const CONFIG: &str = "config.json";
pub const TOKENIZER: &str = "tokenizer/tokenizer.json";
const WEIGHTS_EXTENSION: &str = "safetensors";

/// The parts' configs, by [`PARTS`]' names.
pub struct Configs {
    pub writer: WriterConfig,
    pub depth: DepthConfig,
    pub condition: ConditionConfig,
    pub flow: FlowConfig,
    pub vocoder: VocoderConfig,
}

impl Configs {
    /// Reads each part's config where `path` says it is.
    pub fn read(path: impl Fn(&str) -> PathBuf) -> anyhow::Result<Self> {
        let json = |part| std::fs::read_to_string(path(part));
        Ok(Self {
            writer: serde_json::from_str(&json(LANGUAGE_MODEL)?)?,
            depth: serde_json::from_str(&json(DEPTH_DECODER)?)?,
            condition: serde_json::from_str(&json(CONDITION_ENCODER)?)?,
            flow: serde_json::from_str(&json(TRANSFORMER)?)?,
            vocoder: serde_json::from_str(&json(VOCODER)?)?,
        })
    }
}

/// The parts' weights; the two that are small and all convolutions are in f32.
pub struct Weights {
    pub writer: ShardedVarBuilder,
    pub depth: ShardedVarBuilder,
    pub condition: VarBuilder<'static>,
    pub flow: ShardedVarBuilder,
    pub vocoder: VarBuilder<'static>,
}

/// The decoder of latents, which plays each half of their channels as one of the song's.
pub struct Vocoder {
    input: Conv1d,
    decoder: Decoder,
    cfg: VocoderConfig,
}

impl Vocoder {
    pub fn new(cfg: VocoderConfig, vb: VarBuilder) -> Result<Self> {
        let (latent, wide) = (cfg.latent_channels / STEREO, cfg.decoder_input_dim);
        let shape = DecoderShape {
            in_c: wide,
            out_c: 1,
            channels: cfg.decoder_hidden_dim,
            rates: &cfg.upsampling_ratios,
            layout: Layout::Diffusers,
            whole_odd_strides: false,
        };
        Ok(Self {
            input: conv1d(latent, wide, 1, Default::default(), vb.pp("dec_in_proj"))?,
            decoder: Decoder::new(&shape, vb)?,
            cfg,
        })
    }

    /// The samples of one latent.
    pub fn hop(&self) -> usize {
        self.cfg.upsampling_ratios.iter().product()
    }

    /// `(2, samples)` of latents `(1, latents, channels)`.
    pub fn forward(&self, latents: &Tensor) -> Result<Tensor> {
        let (_, len, channels) = latents.dims3()?;
        let streams = latents.to_dtype(DType::F32)?.transpose(1, 2)?.reshape((
            STEREO,
            channels / STEREO,
            len,
        ))?;
        let xs = Convolution.forward_1d(&self.input, &streams)?;
        self.decoder.forward(&xs)?.tanh()?.squeeze(1)
    }
}

/// A song as it was written.
pub struct Written {
    pub codes: Vec<Vec<u32>>,
    /// Each frame's states, mixed `(1, frames, width)`.
    pub frames: Tensor,
    /// Whether it ran to its limit before its end was written.
    pub cut: bool,
}

pub struct MiniMaxMusic3 {
    reader: SongReader,
    writer: Writer,
    condition: ConditionEncoder,
    flow: FlowDecoder,
    vocoder: Vocoder,
    device: Device,
}

fn weights_of(dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
    let files = std::fs::read_dir(dir)?.map(|file| Ok(file?.path()));
    let mut files = files.collect::<std::io::Result<Vec<_>>>()?;
    files.retain(|file| file.extension().is_some_and(|ext| ext == WEIGHTS_EXTENSION));
    anyhow::ensure!(!files.is_empty(), "`{}` has no weights", dir.display());
    files.sort();
    Ok(files)
}

/// Where the windows of so many frames start.
fn windows(frames: usize) -> Vec<usize> {
    if frames <= WINDOW {
        vec![0]
    } else {
        (0..frames - HOP).step_by(HOP).collect()
    }
}

impl MiniMaxMusic3 {
    /// The published checkpoint's directory.
    pub fn load(dir: &Path, dtype: DType, device: &Device) -> anyhow::Result<Self> {
        let sharded = |part: &str| -> anyhow::Result<ShardedVarBuilder> {
            let files = weights_of(&dir.join(part))?;
            // SAFETY: the weights are read-only for the model's life; a file changed underneath it is undefined
            Ok(unsafe {
                ShardedSafeTensors::sharded(&files, dtype, device, None, Arc::new(|_| true))?
            })
        };
        let dense = |part: &str| -> anyhow::Result<VarBuilder<'static>> {
            let files = weights_of(&dir.join(part))?;
            // SAFETY: as above
            Ok(unsafe { VarBuilder::from_mmaped_safetensors(&files, DType::F32, device)? })
        };
        let weights = Weights {
            writer: sharded(LANGUAGE_MODEL)?,
            depth: sharded(DEPTH_DECODER)?,
            condition: dense(CONDITION_ENCODER)?,
            flow: sharded(TRANSFORMER)?,
            vocoder: dense(VOCODER)?,
        };
        let configs = Configs::read(|part| dir.join(part).join(CONFIG))?;
        Self::new(configs, weights, &dir.join(TOKENIZER), device)
    }

    pub fn new(
        configs: Configs,
        weights: Weights,
        tokenizer: &Path,
        device: &Device,
    ) -> anyhow::Result<Self> {
        let condition = ConditionEncoder::new(configs.condition, weights.condition)?;
        let window = condition.latents(WINDOW);
        Ok(Self {
            reader: SongReader::load(tokenizer)?,
            writer: Writer::new(
                configs.writer,
                &weights.writer,
                configs.depth,
                &weights.depth,
                device,
            )?,
            condition,
            flow: FlowDecoder::new(configs.flow, window, &weights.flow, device)?,
            vocoder: Vocoder::new(configs.vocoder, weights.vocoder)?,
            device: device.clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn reader(&self) -> &SongReader {
        &self.reader
    }

    pub fn writer(&self) -> &Writer {
        &self.writer
    }

    pub fn condition(&self) -> &ConditionEncoder {
        &self.condition
    }

    pub fn flow(&self) -> &FlowDecoder {
        &self.flow
    }

    pub fn vocoder(&self) -> &Vocoder {
        &self.vocoder
    }

    /// The most frames after `prompt`, or why what is asked for does not fit after it.
    fn most_frames(&self, prompt: &[u32], asked: Option<usize>) -> anyhow::Result<usize> {
        let room = self.writer.room(prompt.len()).min(MOST_FRAMES);
        let frames = asked.unwrap_or(room);
        #[allow(clippy::cast_precision_loss)]
        let seconds = |frames: usize| frames as f64 / FRAMES_PER_SECOND as f64;
        anyhow::ensure!(
            (1..=room).contains(&frames),
            "the prompt and the lyrics are {} tokens long, which leaves room for a song of {} seconds, not {}",
            prompt.len(),
            seconds(room),
            seconds(frames.max(1))
        );
        Ok(frames)
    }

    /// Writes the codes of a song after `prompt`.
    pub fn write(
        &self,
        prompt: &[u32],
        sampling: &MiniMaxMusic3Sampling,
        rng: &mut Isaac64Rng,
        watch: &Watch,
    ) -> anyhow::Result<Written> {
        let most = self.most_frames(prompt, sampling.max_frames)?;
        watch.go_on()?;
        let mut writing = self.writer.after(prompt)?;
        let (mut codes, mut frames) = (Vec::new(), Vec::new());
        let mut first = true;
        let cut = loop {
            watch.go_on()?;
            let mut pick = |_, logits: &[f32]| sample_among(logits, &sampling.among, rng);
            // the end is before the codes
            let Some(code) = pick(0, &writing.logits()?).checked_sub(1) else {
                break false;
            };
            let frame = writing.frame(code, &mut pick)?;
            // the first only leads into the song
            if !std::mem::take(&mut first) {
                frames.push(self.condition.mix(&frame.states)?);
                codes.push(frame.codes.clone());
                watch.wrote(codes.len(), FRAMES_PER_SECOND);
                if frames.len() == most {
                    break true;
                }
            }
            writing.push(&frame.codes)?;
        };
        anyhow::ensure!(
            !frames.is_empty(),
            "MiniMax-Music3 ended the song before it began"
        );
        Ok(Written {
            codes,
            frames: Tensor::cat(&frames, 1)?,
            cut,
        })
    }

    /// The latents `(1, latents, channels)` of each window of mixed `frames`.
    pub fn latents(
        &self,
        frames: &Tensor,
        noise: Noise,
        how: &Solve,
    ) -> anyhow::Result<Vec<Tensor>> {
        let total = frames.dim(1)?;
        let channels = self.flow.channels();
        let mut before: Option<Overlap> = None;
        let mut drawn = Vec::new();
        for start in windows(total) {
            let window = frames.narrow(1, start, WINDOW.min(total - start))?;
            let mut condition = self.condition.forward(&window)?;
            let len = condition.dim(1)?;
            if let Some(before) = &before {
                condition = flow::with_first(&condition, &before.condition)?;
            }
            let mut draws = vec![0f32; channels * len];
            noise(&mut draws);
            let draws = Tensor::from_vec(draws, (1, channels, len), &self.device)?;
            let draws = draws.transpose(1, 2)?.contiguous()?;
            let latents = self.flow.solve(&condition, draws, before.as_ref(), how)?;
            if start + WINDOW < total {
                let shared = len - 2 * OVERLAP;
                before = Some(Overlap {
                    latents: latents.narrow(1, shared, OVERLAP)?,
                    condition: condition.narrow(1, shared, OVERLAP)?,
                });
            }
            drawn.push(latents);
        }
        Ok(drawn)
    }

    /// The samples of each channel in turn of a song's windows.
    pub fn play(&self, windows: &[Tensor], watch: &Watch) -> anyhow::Result<Vec<f32>> {
        let hop = self.vocoder.hop();
        let mut samples = Vec::new();
        for (i, latents) in windows.iter().enumerate() {
            watch.go_on()?;
            let first = if i == 0 { 0 } else { LEAVE_FIRST };
            let last = if i + 1 == windows.len() {
                0
            } else {
                LEAVE_LAST
            };
            let played = self.vocoder.forward(latents)?;
            let len = (latents.dim(1)? - first - last) * hop;
            let played = played.narrow(1, first * hop, len)?;
            samples.extend(played.transpose(0, 1)?.flatten_all()?.to_vec1::<f32>()?);
            watch.rendered();
        }
        Ok(samples)
    }

    /// How a song of `options` is drawn, `sampling` standing for what they leave out, or why the model refuses them.
    pub fn draws(
        options: &MusicOptions,
        sampling: &MiniMaxMusic3Sampling,
    ) -> anyhow::Result<MiniMaxMusic3Sampling> {
        anyhow::ensure!(
            options
                .lyrics
                .as_ref()
                .is_some_and(|lyrics| !lyrics.trim().is_empty()),
            "MiniMax-Music3 sings: it needs `lyrics`"
        );
        anyhow::ensure!(
            options.score.is_none() && options.score_mode.is_none(),
            "MiniMax-Music3 writes no score: it does not take `score` or `score_mode`"
        );
        Ok(MiniMaxMusic3Sampling {
            max_frames: options
                .most_codes(FRAMES_PER_SECOND, MOST_FRAMES)?
                .or(sampling.max_frames),
            steps: options.steps()?.unwrap_or(sampling.steps),
            guidance_scale: options.guidance()?.unwrap_or(sampling.guidance_scale),
            ..*sampling
        })
    }

    /// What it takes, `sampling` standing for what a request leaves out.
    pub fn capabilities(sampling: &MiniMaxMusic3Sampling) -> MusicCapabilities {
        #[allow(clippy::cast_precision_loss)]
        let max_duration = MOST_FRAMES as f64 / FRAMES_PER_SECOND as f64;
        MusicCapabilities {
            name: "MiniMax-Music3",
            empty_lyrics: false,
            max_duration,
            guidance_scale: sampling.guidance_scale,
            steps: sampling.steps,
            score_modes: &[],
        }
    }

    /// Writes and plays a song by its description.
    pub fn generate(
        &self,
        caption: &str,
        options: &MusicOptions,
        sampling: &MiniMaxMusic3Sampling,
        watch: &Watch,
    ) -> anyhow::Result<GeneratedMusic> {
        let sampling = Self::draws(options, sampling)?;
        let lyrics = options.lyrics.as_deref().unwrap_or_default();
        let prompt = self.reader.asked(caption, lyrics)?;
        watch.wrote(0, FRAMES_PER_SECOND);
        let (mut rng, mut noise) = options.streams();
        let written = self.write(&prompt, &sampling, &mut rng, watch)?;
        let frames = written.codes.len();
        // a window's steps, and then its samples
        let steps = windows(frames).len() * (sampling.steps + 1);
        watch.render(frames, FRAMES_PER_SECOND, steps);
        let how = Solve {
            steps: sampling.steps,
            guidance: sampling.guidance_scale,
            watch,
        };
        let windows = self.latents(&written.frames, &mut noise, &how)?;
        Ok(GeneratedMusic {
            pcm: Arc::new(self.play(&windows, watch)?),
            rate: self.vocoder.cfg.sampling_rate,
            channels: STEREO,
            score: None,
            cut: written.cut,
        })
    }
}

//! VoxCPM2 (`openbmb/VoxCPM2`): a MiniCPM4 over text and patches of codec latents, a second one over what the first one's
//! rounded states leave out, and a flow that draws the next patch from both. A voice is described before the text, or
//! heard from a clip.

mod config;
mod flow;
mod text;
mod vae;

use std::path::Path;
use std::sync::Arc;

use inference_audio::mel::resample;
use inference_nn::decoder::DecoderStack;
use inference_nn::utils::tokenizer::tokenizer_from_file;
use inference_quant::ShardedSafeTensors;
use inference_tensor::nn::{Linear, Module};
use inference_tensor::{D, DType, Device, Result, Tensor};
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use rand_isaac::Isaac64Rng;

pub use config::{ARCHITECTURE, VoxCpm2Config, VoxCpm2Sampling};
use flow::{FlowDecoder, Times};
pub use text::{TextReader, prepared};
pub use vae::AudioVae;
pub(crate) use vae::{Pasts, Unit};

use crate::mimi::linear;
use crate::stack::{self, StackCache};
use crate::{
    OptionUse, SpeechCapabilities, SpeechGenerationOutput, SpeechOptions, SpeechReference,
};

pub const CONFIG: &str = "config.json";
pub const WEIGHTS: &str = "model.safetensors";
pub const TOKENIZER: &str = "tokenizer.json";
pub const CODEC: &str = "audiovae.pth";
/// What a repo must hold beside its config.
pub const FILES: [&str; 3] = [WEIGHTS, TOKENIZER, CODEC];

const AUDIO_START: u32 = 101;
const CLIP_START: u32 = 103;
const CLIP_END: u32 = 104;
// speech this many patches a token or longer has lost its text, and is drawn again, so many times in all
const MOST_PATCHES_PER_TOKEN: usize = 6;
const SPARE_PATCHES: usize = 10;
const ATTEMPTS: usize = 3;
// patches drawn before the end is looked for
const MIN_PATCHES: usize = 4;
// patches of a clip that the codec hears before the speech that goes on from it
const CONTEXT: usize = 3;

/// Fills a patch with standard normal draws, each latent's steps in turn.
pub type Noise<'a> = &'a mut dyn FnMut(&mut [f32]);

/// A part of what the language models read.
#[derive(Clone, Debug)]
pub enum Part {
    Text(Vec<u32>),
    /// Latents `(1, patches, patch, latent)`.
    Speech(Tensor),
}

/// The states `(1, 1, width)` a patch is drawn from.
#[derive(Clone)]
pub struct States {
    pub base: Tensor,
    pub residual: Tensor,
}

/// The two language models' keys and values.
pub struct Caches {
    base: StackCache,
    residual: StackCache,
}

impl Caches {
    pub fn len(&self) -> usize {
        self.base.0[0].current_seq_len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn cut(&mut self, len: usize) -> Result<()> {
        let layers = self.base.0.iter_mut().chain(&mut self.residual.0);
        layers.into_iter().try_for_each(|layer| layer.set_len(len))
    }
}

pub struct VoxCpm2 {
    base: DecoderStack,
    residual: DecoderStack,
    // reads a patch after a token of its own
    patches: DecoderStack,
    patch_token: Tensor,
    patch_input: Linear,
    patch_output: Linear,
    // rounds a state to a grid
    grid: [Linear; 2],
    fusion: Linear,
    states: [Linear; 2],
    stop: [Linear; 2],
    flow: FlowDecoder,
    codec: AudioVae,
    reader: TextReader,
    cfg: VoxCpm2Config,
    dtype: DType,
    device: Device,
}

fn last(xs: &Tensor) -> Result<Tensor> {
    xs.narrow(1, xs.dim(1)? - 1, 1)
}

impl VoxCpm2 {
    /// A checkpoint's directory.
    pub fn load(dir: &Path, dtype: DType, device: &Device) -> anyhow::Result<Self> {
        let cfg = VoxCpm2Config::from_json(&std::fs::read_to_string(dir.join(CONFIG))?)?;
        let reader = TextReader::new(tokenizer_from_file(&dir.join(TOKENIZER))?);
        // SAFETY: the weights are read-only for the model's life; a file changed underneath it is undefined
        let vb = unsafe {
            ShardedSafeTensors::sharded(
                &[dir.join(WEIGHTS)],
                dtype,
                device,
                None,
                Arc::new(|_| true),
            )?
        };
        let width = cfg.lm_config.hidden_size;
        let (local, drawn) = (cfg.encoder_config.hidden_dim, cfg.dit_config.hidden_dim);
        let grid = cfg.scalar_quantization_latent_dim;
        let named =
            |name: &str, from: usize, to: usize, bias: bool| linear(from, to, bias, &vb.pp(name));
        let encoder = vb.pp("feat_encoder");
        Ok(Self {
            base: stack::load(&cfg.base_lm(), vb.pp("base_lm"), device)?,
            residual: stack::load(&cfg.residual_lm(), vb.pp("residual_lm"), device)?,
            patches: stack::load(
                &cfg.local(&cfg.encoder_config, 1 + cfg.patch_size),
                encoder.pp("encoder"),
                device,
            )?,
            patch_token: encoder
                .get((1, 1, 1, local), "special_token")?
                .reshape((1, 1, local))?,
            patch_input: linear(cfg.feat_dim, local, true, &encoder.pp("in_proj"))?,
            patch_output: named("enc_to_lm_proj", local, width, true)?,
            grid: [
                named("fsq_layer.in_proj", width, grid, true)?,
                named("fsq_layer.out_proj", grid, width, true)?,
            ],
            fusion: named("fusion_concat_proj", 2 * width, width, true)?,
            states: [
                named("lm_to_dit_proj", width, drawn, true)?,
                named("res_to_dit_proj", width, drawn, true)?,
            ],
            stop: [
                named("stop_proj", width, width, true)?,
                named("stop_head", width, 2, false)?,
            ],
            flow: FlowDecoder::new(&cfg, &vb.pp("feat_decoder.estimator"), device)?,
            codec: AudioVae::load(&dir.join(CODEC), &cfg.audio_vae_config, device)?,
            reader,
            cfg,
            dtype,
            device: device.clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn codec(&self) -> &AudioVae {
        &self.codec
    }

    pub fn config(&self) -> &VoxCpm2Config {
        &self.cfg
    }

    pub fn reader(&self) -> &TextReader {
        &self.reader
    }

    pub fn caches(&self) -> Caches {
        let cache = |layers| StackCache::new(layers, self.cfg.max_length);
        Caches {
            base: cache(self.cfg.lm_config.num_hidden_layers),
            residual: cache(self.cfg.residual_lm_num_layers),
        }
    }

    /// What a request may ask of it.
    pub fn capabilities() -> SpeechCapabilities {
        SpeechCapabilities {
            voice: OptionUse::Unused,
            voices: Vec::new(),
            default_voice: None,
            blends_voices: false,
            invents_voice: true,
            languages: Vec::new(),
            reference_audio: OptionUse::Optional,
            reference_text: OptionUse::Optional,
            instructions: OptionUse::Optional,
            instruction_tags: Vec::new(),
            speed: false,
            seed: true,
        }
    }

    /// Checks a request's options without generating.
    pub fn validate(options: &SpeechOptions) -> anyhow::Result<()> {
        anyhow::ensure!(
            options.phonemes.is_none(),
            "VoxCPM2 speaks `input` text; it does not take `phonemes`"
        );
        anyhow::ensure!(
            options.language.is_none(),
            "VoxCPM2 tells the language from the text; it does not take `language`"
        );
        anyhow::ensure!(
            options.speed.is_none_or(|speed| speed == 1.0),
            "VoxCPM2 does not take `speed`; ask for a pace in `instructions` (`slowly`)"
        );
        let clip_text = options
            .reference
            .as_ref()
            .and_then(|clip| clip.text.as_ref());
        anyhow::ensure!(
            options.instructions.is_none() || clip_text.is_none(),
            "VoxCPM2 speaks on from a clip whose `reference_text` it is given, and takes no `instructions` then; leave \
             one of the two out"
        );
        Ok(())
    }

    /// The rows `(1, patches, width)` the language models read `(1, patches, patch, latent)` as.
    pub fn read_patches(&self, latents: &Tensor) -> Result<Tensor> {
        let (_, count, patch, latent) = latents.dims4()?;
        let xs = latents
            .reshape((count, patch, latent))?
            .to_dtype(self.dtype)?;
        let token = self.patch_token.repeat((count, 1, 1))?;
        let xs = Tensor::cat(&[token, self.patch_input.forward(&xs)?], 1)?;
        let summary = self.patches.forward_bidirectional(xs)?.narrow(1, 0, 1)?;
        self.patch_output
            .forward(&summary.transpose(0, 1)?.contiguous()?)
    }

    fn rounded(&self, states: &Tensor) -> Result<Tensor> {
        #[allow(clippy::cast_precision_loss)]
        let scale = self.cfg.scalar_quantization_scale as f64;
        let xs = self.grid[0].forward(states)?.to_dtype(DType::F32)?.tanh()?;
        let xs = ((xs * scale)?.round()? / scale)?;
        self.grid[1].forward(&xs.to_dtype(self.dtype)?)
    }

    /// The states after `parts`, which follow what `caches` hold.
    pub fn read(&self, parts: &[Part], caches: &mut Caches) -> Result<States> {
        let rows = parts
            .iter()
            .map(|part| match part {
                Part::Text(ids) => {
                    let ids = Tensor::new(ids.as_slice(), &self.device)?.unsqueeze(0)?;
                    self.base.embed(&ids)
                }
                Part::Speech(latents) => self.read_patches(latents),
            })
            .collect::<Result<Vec<_>>>()?;
        let offset = caches.len();
        let read = Tensor::cat(&rows, 1)?;
        let read = self.base.forward_cached(read, &mut caches.base.0, offset)?;
        let mut at = 0;
        let mut states = Vec::with_capacity(parts.len());
        let mut heard = Vec::with_capacity(parts.len());
        for (part, rows) in parts.iter().zip(rows) {
            let len = rows.dim(1)?;
            let some = read.narrow(1, at, len)?;
            at += len;
            match part {
                Part::Text(_) => {
                    states.push(some);
                    heard.push(rows.zeros_like()?);
                }
                Part::Speech(_) => {
                    states.push(self.rounded(&some)?);
                    heard.push(rows);
                }
            }
        }
        let states = Tensor::cat(&states, 1)?;
        let fused = Tensor::cat(&[&states, &Tensor::cat(&heard, 1)?], D::Minus1)?;
        let fused = self.fusion.forward(&fused)?;
        let residual = self
            .residual
            .forward_cached(fused, &mut caches.residual.0, offset)?;
        Ok(States {
            base: last(&states)?,
            residual: last(&residual)?,
        })
    }

    /// How much likelier it is that the patch drawn from `states` is the last one than not, as logits.
    pub fn stops(&self, states: &States) -> Result<f32> {
        let [hidden, head] = &self.stop;
        let logits = head.forward(&hidden.forward(&states.base)?.silu()?)?;
        let logits = logits
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        Ok(logits[1] - logits[0])
    }

    /// The patch `(1, patch, latent)` that `noise` `(1, latent, patch)` becomes.
    pub fn draw(
        &self,
        states: &States,
        previous: &Tensor,
        noise: &Tensor,
        times: &Times,
        sampling: &VoxCpm2Sampling,
    ) -> Result<Tensor> {
        let [base, residual] = &self.states;
        let states = Tensor::cat(
            &[
                base.forward(&states.base)?,
                residual.forward(&states.residual)?,
            ],
            1,
        )?;
        let noise = noise.transpose(1, 2)?.contiguous()?;
        self.flow.draw(&states, previous, noise, times, sampling)
    }

    pub fn times(&self, steps: usize) -> Result<Times> {
        self.flow.times(steps)
    }

    /// The patches `(1, patches, patch, latent)` of a clip, filled up with silence at the end or else before it.
    pub fn heard(&self, samples: &[f32], silence_after: bool) -> Result<Tensor> {
        let patch = self.cfg.patch_size * self.codec.hop;
        let missing = samples.len().next_multiple_of(patch) - samples.len();
        let silence = vec![0f32; missing];
        let samples = if silence_after {
            [samples, &silence].concat()
        } else {
            [&silence, samples].concat()
        };
        let latents = self.codec.encode(&samples)?;
        latents
            .transpose(1, 2)?
            .reshape((1, (), self.cfg.patch_size, self.cfg.feat_dim))?
            .contiguous()
    }

    /// What the language models read before they speak `text`, already prepared.
    pub fn prompt(
        &self,
        text: &str,
        reference: Option<&SpeechReference>,
    ) -> anyhow::Result<Vec<Part>> {
        let read = |text: &str| -> anyhow::Result<Part> {
            let mut ids = self.reader.ids(text)?;
            ids.push(AUDIO_START);
            Ok(Part::Text(ids))
        };
        let Some(reference) = reference else {
            return Ok(vec![read(text)?]);
        };
        let rate = u32::try_from(self.codec.heard_rate)?;
        let samples = resample(&reference.pcm, reference.sample_rate, rate)?;
        anyhow::ensure!(!samples.is_empty(), "the reference clip is empty");
        let voice = Part::Speech(self.heard(&samples, true)?);
        let (start, end) = (Part::Text(vec![CLIP_START]), Part::Text(vec![CLIP_END]));
        let said = text::on_one_line(reference.text.as_deref().unwrap_or_default());
        Ok(if said.is_empty() {
            vec![start, voice, end, read(text)?]
        } else {
            // the voice alone, then again as the start of what is said
            let begun = Part::Speech(self.heard(&samples, false)?);
            vec![start, voice, end, read(&format!("{said}{text}"))?, begun]
        })
    }

    /// The patches `(1, patches, patch, latent)` spoken after `parts`, at most `most`.
    pub fn spoken(
        &self,
        parts: &[Part],
        most: usize,
        sampling: &VoxCpm2Sampling,
        noise: Noise,
    ) -> anyhow::Result<Tensor> {
        let mut caches = self.caches();
        let prompt = self.read(parts, &mut caches)?;
        let read = caches.len();
        anyhow::ensure!(
            read + MIN_PATCHES <= self.cfg.max_length,
            "the text and the reference clip are too long: {read} of VoxCPM2's {} positions",
            self.cfg.max_length
        );
        let room = most
            .min(sampling.max_patches)
            .min(self.cfg.max_length - read);
        let (patch, latent) = (self.cfg.patch_size, self.cfg.feat_dim);
        let before = match parts.last() {
            Some(Part::Speech(latents)) => last(latents)?.squeeze(1)?,
            _ => Tensor::zeros((1, patch, latent), DType::F32, &self.device)?,
        };
        let times = self.times(sampling.steps)?;
        let mut draws = vec![0f32; patch * latent];
        for attempt in 1.. {
            let (mut states, mut previous) = (prompt.clone(), before.clone());
            let mut patches = Vec::new();
            let mut ended = false;
            while patches.len() < room && !ended {
                noise(&mut draws);
                draws.iter_mut().for_each(|x| *x *= sampling.temperature);
                let start = Tensor::from_slice(&draws, (1, latent, patch), &self.device)?;
                previous = self.draw(&states, &previous, &start, &times, sampling)?;
                patches.push(previous.unsqueeze(1)?);
                ended = patches.len() >= MIN_PATCHES && self.stops(&states)? > 0.0;
                if !ended && patches.len() < room {
                    let drawn = Part::Speech(previous.unsqueeze(1)?);
                    states = self.read(&[drawn], &mut caches)?;
                }
            }
            let lost = patches.len() + SPARE_PATCHES >= most;
            if !lost || attempt == ATTEMPTS || sampling.temperature == 0.0 {
                if !ended {
                    tracing::warn!("VoxCPM2 ran to its length limit without ending the speech");
                }
                return Ok(Tensor::cat(&patches, 1)?);
            }
            tracing::debug!("VoxCPM2 spoke too long for its text; drawing it again");
            caches.cut(read)?;
        }
        unreachable!("the last attempt returns")
    }

    /// The samples of patches `(1, patches, patch, latent)`.
    pub fn samples(&self, patches: &Tensor) -> Result<Vec<f32>> {
        self.codec
            .decode(&patches.flatten(1, 2)?.transpose(1, 2)?.contiguous()?)
    }

    /// Speaks `text`, with `noise` for what each patch starts from.
    pub fn speak(
        &self,
        text: &str,
        options: &SpeechOptions,
        sampling: &VoxCpm2Sampling,
        noise: Noise,
    ) -> anyhow::Result<Vec<f32>> {
        Self::validate(options)?;
        anyhow::ensure!(sampling.steps > 1, "VoxCPM2 needs at least two flow steps");
        anyhow::ensure!(sampling.max_patches > 0, "no patches were asked for");
        let text = prepared(text, options.instructions.as_deref())?;
        let most = self.reader.ids(&text)?.len() * MOST_PATCHES_PER_TOKEN + SPARE_PATCHES;
        let parts = self.prompt(&text, options.reference.as_deref())?;
        let mut patches = self.spoken(&parts, most, sampling, noise)?;
        // the codec goes on from the clip's end, which is then cut off
        let context = match parts.last() {
            Some(Part::Speech(latents)) => latents.dim(1)?.min(CONTEXT),
            _ => 0,
        };
        if let Some(Part::Speech(latents)) = parts.last() {
            let end = latents.narrow(1, latents.dim(1)? - context, context)?;
            patches = Tensor::cat(&[&end, &patches], 1)?;
        }
        let samples = self.samples(&patches)?;
        let hop = samples.len() / patches.dim(1)?;
        Ok(samples[context * hop..].to_vec())
    }

    pub fn generate(
        &self,
        text: &str,
        options: &SpeechOptions,
        sampling: &VoxCpm2Sampling,
        seed: u64,
    ) -> anyhow::Result<SpeechGenerationOutput> {
        let mut rng = Isaac64Rng::seed_from_u64(seed);
        let samples = self.speak(text, options, sampling, &mut |draws| {
            draws.fill_with(|| StandardNormal.sample(&mut rng));
        })?;
        Ok(SpeechGenerationOutput {
            pcm: Arc::new(samples),
            rate: self.codec.spoken_rate,
            channels: 1,
            words: None,
        })
    }
}

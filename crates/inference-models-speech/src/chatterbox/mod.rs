//! Chatterbox (`ResembleAI/chatterbox`): a decoder that says text as speech tokens in the voice of a clip, a flow that
//! turns them into mels and a vocoder that speaks those, watermarked as the authors' code does. Turbo and Nano say them
//! with a GPT-2 and flow in two steps; Flash says them a block at a time.

pub mod audiocpp;
mod campplus;
mod cangjie;
mod flow;
mod kana;
pub mod llama_cpp;
mod loudness;
mod numbers;
mod s3_tokenizer;
mod spelled;
mod t3;
mod text;
mod vocoder;
mod voice_encoder;
mod watermark;

use inference_nn::utils::tokenizer::tokenizer_from_file;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use inference_audio::mel::{VocoderLogMel, resample_hann, resample_poly};
use inference_quant::{ShardedSafeTensors, ShardedVarBuilder};
use inference_tensor::nn::VarBuilder;
use inference_tensor::pickle::PthTensors;
use inference_tensor::{DType, Device, Result, Tensor};
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, StandardNormal};
use rand_isaac::Isaac64Rng;
use tokenizers::Tokenizer;

pub use campplus::CamPlus;
pub use cangjie::{CANGJIE_TABLE, Cangjie};
pub use flow::Flow;
pub use s3_tokenizer::S3Tokenizer;
pub use spelled::spelled;
pub use t3::{STOP_SPEECH, T3};
pub use text::{CHINESE, JAPANESE, LANGUAGES, ids, language, tidied};
pub use vocoder::Vocoder;
pub use voice_encoder::VoiceEncoder;
pub use watermark::Watermark;

use crate::bpe::{self, BpeFiles};
use crate::{
    OptionUse, SpeechCapabilities, SpeechGenerationOutput, SpeechOptions, SpeechReference,
    capabilities::names,
};

pub const SAMPLE_RATE: usize = 24_000;
const RATE_24K: u32 = 24_000;
const RATE_16K: u32 = 16_000;
pub const ENGLISH_T3: &str = "t3_cfg.safetensors";
/// What the multilingual T3s' file names start with, and the one the authors' code loads unasked.
pub const MULTILINGUAL_T3S: &str = "t3_mtl23ls_";
pub const MULTILINGUAL_T3: &str = "t3_mtl23ls_v2.safetensors";
pub const TURBO_T3: &str = "t3_turbo_v1.safetensors";
pub const NANO_T3: &str = "t3_nano_v1.safetensors";
pub const FLASH_T3: &str = "t3_flash.safetensors";
/// Flash's has the flow of [`MEANFLOW_S3GEN`].
pub const S3GEN: &str = "s3gen.safetensors";
/// The S3Gen whose flow Turbo and Nano take in two steps.
pub const MEANFLOW_S3GEN: &str = "s3gen_meanflow.safetensors";
pub const VOICE_ENCODER: &str = "ve.safetensors";
pub const BUILT_IN_VOICE: &str = "conds.pt";
pub const ENGLISH_TOKENIZER: &str = "tokenizer.json";
pub const MULTILINGUAL_TOKENIZER: &str = "grapheme_mtl_merged_expanded_v1.json";
// speech tokens; T3's own come after
const SPEECH_TOKENS: u32 = 6561;
const MEL: VocoderLogMel = VocoderLogMel {
    sample_rate: RATE_24K,
    n_fft: 1920,
    hop: vocoder::FRAME,
    n_mels: 80,
    f_max: 8000.0,
};
// how much of a clip S3Gen continues, and how much of it T3 hears
const FLOW_SECONDS: usize = 10;
// the voice's own clip spills into the first samples: this many are silenced, and as many faded in
const FADE: usize = SAMPLE_RATE / 50;

const STEPS: usize = 10;
const MEANFLOW_STEPS: usize = 2;
// the token of silence, which Turbo's speech is ended with
const SILENCE: u32 = 4299;
const SILENCES: usize = 3;
const DEAF: &str = "this conversion of Chatterbox leaves out what hears a clip; it speaks in its built-in voice alone";

/// The published models, told by their T3's file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edition {
    English,
    Multilingual,
    /// Turbo, and Nano, which only has a smaller T3.
    Turbo,
    Flash,
}

/// How an edition hears a clip.
struct Hearing {
    least_seconds: f32,
    /// How much of it T3 hears, and as how many tokens at most.
    prompt_seconds: usize,
    prompt_tokens: usize,
    /// How loud to make it, in LUFS.
    loudness: Option<f64>,
}

impl Edition {
    pub fn of(t3: &str) -> Option<Self> {
        match t3 {
            ENGLISH_T3 => Some(Self::English),
            TURBO_T3 | NANO_T3 => Some(Self::Turbo),
            FLASH_T3 => Some(Self::Flash),
            _ => (t3.starts_with(MULTILINGUAL_T3S) && t3.ends_with(".safetensors"))
                .then_some(Self::Multilingual),
        }
    }

    pub fn s3gen(self) -> &'static str {
        match self {
            Self::English | Self::Multilingual | Self::Flash => S3GEN,
            Self::Turbo => MEANFLOW_S3GEN,
        }
    }

    /// The files its text is read with.
    pub fn tokenizer(self) -> &'static [&'static str] {
        match self {
            Self::English | Self::Flash => &[ENGLISH_TOKENIZER],
            Self::Multilingual => &[MULTILINGUAL_TOKENIZER],
            Self::Turbo => &bpe::FILES,
        }
    }

    /// The tokenizer in a checkpoint's directory.
    pub fn read_tokenizer(self, dir: &Path) -> anyhow::Result<Tokenizer> {
        match self.tokenizer() {
            [json] => tokenizer_from_file(&dir.join(json)),
            _ => BpeFiles::read(dir)?.tokenizer(),
        }
    }

    fn hearing(self) -> Hearing {
        match self {
            Self::English | Self::Multilingual | Self::Flash => Hearing {
                least_seconds: 1.0,
                prompt_seconds: 6,
                prompt_tokens: 150,
                loudness: None,
            },
            Self::Turbo => Hearing {
                least_seconds: 5.0,
                prompt_seconds: 15,
                prompt_tokens: 375,
                loudness: Some(-27.0),
            },
        }
    }
}

/// Which numbers the model asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Draw {
    /// Standard normal ones.
    Normal,
    /// From 0 to 1.
    Uniform,
}

pub type Noise<'a> = &'a mut dyn FnMut(Draw, &mut [f32]);

/// How speech is drawn; a temperature of 0 takes the likeliest tokens. What is `None` is the model's own default. Turbo
/// has no use for `min_p`, `cfg_weight` and `exaggeration`, and Flash for `min_p`, `top_p`, `top_k` and
/// `repetition_penalty`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChatterboxSampling {
    pub temperature: Option<f32>,
    pub min_p: f32,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub repetition_penalty: f32,
    /// How far to lead away from saying nothing; 0 does not.
    pub cfg_weight: Option<f32>,
    /// How expressive to be, 0.5 being the authors' default.
    pub exaggeration: f32,
    /// The flow's steps.
    pub steps: Option<usize>,
    /// Tokens of 40 ms each.
    pub max_new_tokens: usize,
}

impl Default for ChatterboxSampling {
    fn default() -> Self {
        Self {
            temperature: None,
            min_p: 0.05,
            top_p: None,
            top_k: None,
            repetition_penalty: 1.2,
            cfg_weight: None,
            exaggeration: 0.5,
            steps: None,
            max_new_tokens: 1000,
        }
    }
}

/// A voice as T3 reads it.
#[derive(Clone)]
pub enum Heard {
    /// The speaker embedding `(1, width)` and the speech tokens it hears.
    Clip { speaker: Tensor, prompt: Vec<u32> },
    /// What T3 makes of those, a row each: the speaker, what it heard, and for the Llama its feeling, which is made again
    /// for each request.
    Rows(Tensor),
}

/// A voice as each half of the model reads it.
#[derive(Clone)]
pub struct Voice {
    pub heard: Heard,
    /// The tokens and mels `(frames, mels)` S3Gen continues, and its x-vector `(1, width)`.
    pub tokens: Vec<u32>,
    pub mel: Tensor,
    pub xvector: Tensor,
}

/// Where a checkpoint's parts are.
pub struct ChatterboxFiles {
    /// The directory of everything but T3 and the watermark.
    pub dir: PathBuf,
    pub t3: PathBuf,
    /// Perth's published `perth_net_250000.pth.tar`.
    pub watermark: PathBuf,
}

/// What a Chatterbox is built from, however its files keep it.
pub struct Parts {
    pub edition: Edition,
    pub t3: ShardedVarBuilder,
    /// S3Gen's flow and vocoder.
    pub s3gen: VarBuilder<'static>,
    /// A conversion without these speaks in its own voice alone.
    pub ears: Option<EarWeights>,
    pub tokenizer: Tokenizer,
    pub built_in: Option<Voice>,
    pub cangjie_table: PathBuf,
    pub watermark: PathBuf,
}

/// The weights of what hears a clip.
pub struct EarWeights {
    /// The voice encoder's, on the CPU.
    pub voice_encoder: VarBuilder<'static>,
    pub s3gen: VarBuilder<'static>,
    pub sharded_s3gen: ShardedVarBuilder,
}

struct Ears {
    voice_encoder: VoiceEncoder,
    s3_tokenizer: S3Tokenizer,
    speaker_encoder: CamPlus,
}

impl Ears {
    fn new(weights: &EarWeights) -> Result<Self> {
        Ok(Self {
            voice_encoder: VoiceEncoder::new(&weights.voice_encoder)?,
            s3_tokenizer: S3Tokenizer::new(&weights.s3gen.pp("tokenizer"))?,
            speaker_encoder: CamPlus::new(&weights.sharded_s3gen.pp("speaker_encoder"))?,
        })
    }
}

pub struct Chatterbox {
    t3: T3,
    ears: Option<Ears>,
    flow: Flow,
    vocoder: Vocoder,
    watermark: Watermark,
    tokenizer: Tokenizer,
    edition: Edition,
    cangjie_table: PathBuf,
    // read when Chinese is first asked for
    cangjie: OnceLock<Cangjie>,
    built_in: Option<Voice>,
    device: Device,
}

impl Voice {
    /// The one in a checkpoint's directory, if it has any.
    pub fn beside(dir: &Path, device: &Device) -> anyhow::Result<Option<Self>> {
        let path = dir.join(BUILT_IN_VOICE);
        path.exists().then(|| Self::load(&path, device)).transpose()
    }

    /// The `conds.pt` a checkpoint comes with.
    pub fn load(path: &Path, device: &Device) -> anyhow::Result<Self> {
        let part = |part: &'static str| -> anyhow::Result<_> {
            let file = PthTensors::new(path, Some(part))?;
            Ok(move |name: &str| -> anyhow::Result<Tensor> {
                file.get(name)?
                    .ok_or_else(|| anyhow::anyhow!("`{}` has no `{part}.{name}`", path.display()))
            })
        };
        let ids =
            |xs: Tensor| -> Result<Vec<u32>> { xs.flatten_all()?.to_dtype(DType::U32)?.to_vec1() };
        let floats = |xs: Tensor| xs.to_dtype(DType::F32)?.to_device(device);
        let (t3, flow) = (part("t3")?, part("gen")?);
        Ok(Self {
            heard: Heard::Clip {
                speaker: floats(t3("speaker_emb")?)?,
                prompt: ids(t3("cond_prompt_speech_tokens")?)?,
            },
            tokens: ids(flow("prompt_token")?)?,
            mel: floats(flow("prompt_feat")?)?.squeeze(0)?,
            xvector: floats(flow("embedding")?)?,
        })
    }
}

impl Chatterbox {
    pub fn load(files: &ChatterboxFiles, dtype: DType, device: &Device) -> anyhow::Result<Self> {
        let dir = &files.dir;
        let name = files.t3.file_name().and_then(|name| name.to_str());
        let edition = name.and_then(Edition::of).ok_or_else(|| {
            anyhow::anyhow!("`{}` is no Chatterbox T3's name", files.t3.display())
        })?;
        // SAFETY: the weights are read-only for the model's life; a file changed underneath it is undefined
        let (t3, s3gen, sharded, voice_encoder) = unsafe {
            let sharded = |path: PathBuf, dtype| {
                ShardedSafeTensors::sharded(&[path], dtype, device, None, Arc::new(|_| true))
            };
            let mapped = |name: &str, device: &Device| {
                VarBuilder::from_mmaped_safetensors(&[dir.join(name)], DType::F32, device)
            };
            (
                sharded(files.t3.clone(), dtype)?,
                mapped(edition.s3gen(), device)?,
                sharded(dir.join(edition.s3gen()), DType::F32)?,
                mapped(VOICE_ENCODER, &Device::Cpu)?,
            )
        };
        Self::new(
            Parts {
                edition,
                t3,
                s3gen: s3gen.clone(),
                ears: Some(EarWeights {
                    voice_encoder,
                    s3gen,
                    sharded_s3gen: sharded,
                }),
                tokenizer: edition.read_tokenizer(dir)?,
                built_in: Voice::beside(dir, device)?,
                cangjie_table: dir.join(CANGJIE_TABLE),
                watermark: files.watermark.clone(),
            },
            device,
        )
    }

    pub fn new(parts: Parts, device: &Device) -> anyhow::Result<Self> {
        let t3 = T3::new(&parts.t3, device)?;
        let known = parts.tokenizer.get_vocab_size(true);
        anyhow::ensure!(
            known <= t3.text_vocab(),
            "this T3 reads {} text tokens and its tokenizer has {known}",
            t3.text_vocab()
        );
        Ok(Self {
            t3,
            ears: parts.ears.as_ref().map(Ears::new).transpose()?,
            flow: Flow::new(&parts.s3gen.pp("flow"))?,
            vocoder: Vocoder::new(&parts.s3gen.pp("mel2wav"))?,
            watermark: Watermark::load(&parts.watermark, device)?,
            tokenizer: parts.tokenizer,
            edition: parts.edition,
            cangjie_table: parts.cangjie_table,
            cangjie: OnceLock::new(),
            built_in: parts.built_in,
            device: device.clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn edition(&self) -> Edition {
        self.edition
    }

    /// The flow's steps, unless told otherwise.
    pub fn steps(&self, sampling: &ChatterboxSampling) -> usize {
        sampling.steps.unwrap_or(match self.edition {
            Edition::English | Edition::Multilingual => STEPS,
            Edition::Turbo | Edition::Flash => MEANFLOW_STEPS,
        })
    }

    pub fn t3(&self) -> &T3 {
        &self.t3
    }

    pub fn flow(&self) -> &Flow {
        &self.flow
    }

    pub fn vocoder(&self) -> &Vocoder {
        &self.vocoder
    }

    pub fn watermark(&self) -> &Watermark {
        &self.watermark
    }

    /// What a request may ask of this checkpoint.
    pub fn capabilities(&self) -> SpeechCapabilities {
        SpeechCapabilities {
            // its built-in voice has no name
            voice: OptionUse::Unused,
            voices: Vec::new(),
            default_voice: None,
            blends_voices: false,
            invents_voice: false,
            languages: match self.edition {
                Edition::Multilingual => names(LANGUAGES.map(|(_, name)| name)),
                _ => names(["English"]),
            },
            reference_audio: match self.built_in {
                None => OptionUse::Required,
                Some(_) => OptionUse::optional_if(self.ears.is_some()),
            },
            reference_text: OptionUse::Unused,
            instructions: OptionUse::Unused,
            instruction_tags: Vec::new(),
            speed: false,
            seed: true,
        }
    }

    /// Checks a request's options without generating.
    pub fn validate(&self, options: &SpeechOptions) -> anyhow::Result<()> {
        anyhow::ensure!(
            options.phonemes.is_none(),
            "Chatterbox speaks `input` text; it does not take `phonemes`"
        );
        anyhow::ensure!(
            options.instructions.is_none(),
            "Chatterbox takes no `instructions`; give a clip of the voice to speak in"
        );
        anyhow::ensure!(
            options.speed.is_none_or(|speed| speed == 1.0),
            "Chatterbox speaks at its voice's own speed; it does not take `speed`"
        );
        if let Some(asked) = &options.language {
            let code = language(asked)?;
            anyhow::ensure!(
                self.edition == Edition::Multilingual || code == "en",
                "this Chatterbox speaks English, not `{asked}`; load `{MULTILINGUAL_T3}` for other languages"
            );
            if code == CHINESE {
                self.cangjie()?;
            }
            if code == JAPANESE {
                kana::readings()?;
            }
        }
        anyhow::ensure!(options.reference.is_none() || self.ears.is_some(), DEAF);
        if let Some(clip) = &options.reference {
            let least = self.edition.hearing().least_seconds;
            anyhow::ensure!(
                clip.seconds() >= least,
                "the reference clip is under {least} s long; Chatterbox hears a voice best in 10 s"
            );
        }
        anyhow::ensure!(
            options.reference.is_some() || self.built_in.is_some(),
            "this checkpoint has no `{BUILT_IN_VOICE}`, so it needs a clip of the voice to speak in"
        );
        Ok(())
    }

    /// The ids `text` is read as.
    pub fn text_ids(&self, text: &str, language: Option<&str>) -> anyhow::Result<Vec<u32>> {
        let text = match (self.edition, language) {
            (Edition::Multilingual, Some(CHINESE)) => &numbers::chinese(text)?,
            (Edition::Multilingual, Some(JAPANESE)) => &numbers::japanese(text)?,
            _ => text,
        };
        let text = tidied(text, self.edition);
        let chinese = language == Some(CHINESE);
        let cangjie = chinese.then(|| self.cangjie()).transpose()?;
        ids(&self.tokenizer, &text, self.edition, language, cangjie)
    }

    fn cangjie(&self) -> anyhow::Result<&Cangjie> {
        if let Some(cangjie) = self.cangjie.get() {
            return Ok(cangjie);
        }
        let read = Cangjie::read(&self.cangjie_table)?;
        Ok(self.cangjie.get_or_init(|| read))
    }

    /// The voice of a clip, or the checkpoint's own.
    pub fn voice(&self, reference: Option<&SpeechReference>) -> anyhow::Result<Voice> {
        match reference {
            Some(reference) => self.clip(reference),
            None => self
                .built_in
                .clone()
                .ok_or_else(|| anyhow::anyhow!("no voice to speak in")),
        }
    }

    fn clip(&self, reference: &SpeechReference) -> anyhow::Result<Voice> {
        let ears = self.ears.as_ref().ok_or_else(|| anyhow::anyhow!(DEAF))?;
        let wide = resample_poly(&reference.pcm, reference.sample_rate, RATE_24K);
        let hearing = self.edition.hearing();
        let wide = match hearing.loudness {
            Some(target) => loudness::normalized(&wide, RATE_24K, target).into(),
            None => wide,
        };
        let heard = resample_poly(&wide, RATE_24K, RATE_16K);
        let speaker = ears.voice_encoder.embed(&heard)?;
        anyhow::ensure!(
            speaker.sum_all()?.to_scalar::<f32>()?.is_finite(),
            "the reference clip has no speech in it"
        );
        let prompt = &heard[..heard.len().min(hearing.prompt_seconds * RATE_16K as usize)];
        let continued = &wide[..wide.len().min(FLOW_SECONDS * SAMPLE_RATE)];
        // the authors' code resamples this half of the model's clip another way
        let narrow = resample_hann(continued, RATE_24K, RATE_16K);
        let mels = MEL.frames(continued);
        let mut tokens = ears.s3_tokenizer.encode(&narrow, None)?;
        tokens.truncate(mels.len() / flow::FRAMES_PER_TOKEN);
        let shape = (mels.len(), MEL.n_mels);
        Ok(Voice {
            heard: Heard::Clip {
                speaker: speaker.to_device(&self.device)?,
                prompt: ears
                    .s3_tokenizer
                    .encode(prompt, Some(hearing.prompt_tokens))?,
            },
            tokens,
            mel: Tensor::from_vec(mels.concat(), shape, &self.device)?,
            xvector: ears.speaker_encoder.embed(&narrow)?,
        })
    }

    /// Readies what T3 said for the flow, which knows none of T3's own tokens.
    pub fn end(&self, tokens: &mut Vec<u32>) {
        tokens.retain(|&token| token < SPEECH_TOKENS);
        if self.edition == Edition::Turbo {
            tokens.extend([SILENCE; SILENCES]);
        }
    }

    /// What the vocoder says of mels, without what the voice's own clip leaves at its start; not yet watermarked.
    pub fn samples(&self, mels: &Tensor, noise: Noise) -> Result<Vec<f32>> {
        let mut samples = self.vocoder.samples(mels, noise)?;
        for (i, x) in samples.iter_mut().take(2 * FADE).enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let through = i.saturating_sub(FADE) as f32 / (FADE - 1) as f32;
            *x *= f32::midpoint(1.0, -(std::f32::consts::PI * through).cos());
        }
        // the multilingual model's last token, said as it stops, is noise
        if self.edition == Edition::Multilingual {
            let token = flow::FRAMES_PER_TOKEN * vocoder::FRAME;
            samples.truncate(samples.len().saturating_sub(token).max(token));
        }
        Ok(samples)
    }

    pub fn generate(
        &self,
        text: &str,
        options: &SpeechOptions,
        sampling: &ChatterboxSampling,
        seed: u64,
    ) -> anyhow::Result<SpeechGenerationOutput> {
        self.validate(options)?;
        let steps = self.steps(sampling);
        anyhow::ensure!(steps > 0, "Chatterbox needs at least one flow step");
        let voice = self.voice(options.reference.as_deref())?;
        let code = options.language.as_deref().map(language).transpose()?;
        let prompt = self
            .t3
            .prompt(&self.text_ids(text, code)?, &voice, sampling)?;
        let mut rng = Isaac64Rng::seed_from_u64(seed);
        let (mut tokens, ended) = self.t3.say(prompt, sampling, rng.random())?;
        if !ended {
            tracing::warn!(
                "Chatterbox ran to its limit of {} tokens without ending the text",
                tokens.len()
            );
        }
        self.end(&mut tokens);
        anyhow::ensure!(
            tokens.iter().any(|&token| token != SILENCE),
            "Chatterbox said nothing; try another seed"
        );
        let mut noise = |draw, draws: &mut [f32]| match draw {
            Draw::Normal => draws.fill_with(|| StandardNormal.sample(&mut rng)),
            Draw::Uniform => draws.fill_with(|| rng.random()),
        };
        let mels = self.flow.mels(&tokens, &voice, steps, &mut noise)?;
        let samples = self.samples(&mels, &mut noise)?;
        Ok(SpeechGenerationOutput {
            pcm: Arc::new(self.watermark.apply(&samples, RATE_24K)?),
            rate: SAMPLE_RATE,
            channels: 1,
            words: None,
        })
    }
}

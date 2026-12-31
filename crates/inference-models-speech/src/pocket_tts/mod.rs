//! Pocket TTS (`kyutai/pocket-tts`) and Phonon (`gradium/phonon-31m-en`): a small language model over continuous Mimi
//! latents, each frame drawn by a flow head from the model's state, in a voice whose keys and values come before the text.

mod codec;
mod flow;
mod release;
mod text;

use inference_nn::utils::tokenizer::tokenizer_from_file;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use inference_audio::mel::resample_poly;
use inference_nn::amoe::AnyMoeLoraTarget;
use inference_nn::decoder::{
    DecoderSpec, DecoderStack, EMBEDS_ONLY, MLP, MlpKind, ModuleNames, NormKind, NormNames,
    RopeKind,
};
use inference_nn::model::NormalLoadingMetadata;
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::{ShardedSafeTensors, ShardedVarBuilder};
use inference_tensor::nn::{Linear, Module};
use inference_tensor::safetensors::MmapedSafetensors;
use inference_tensor::{DType, Device, Result, Tensor};
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};
use rand_isaac::Isaac64Rng;
use tokenizers::Tokenizer;

pub use codec::{Codec, HOP, SAMPLE_RATE};
use flow::FlowHead;
pub use release::{Family, PHONON_VOICE, PhononConfig, Release};
pub use text::{Splitter, cleaned, ids, prepare};

use crate::layers::Activation;
use crate::mimi::linear;
use crate::stack::StackCache;
use crate::{
    OptionUse, SpeechCapabilities, SpeechGenerationOutput, SpeechOptions, SpeechReference,
};

pub const WEIGHTS: &str = "model.safetensors";
pub const TOKENIZER: &str = "tokenizer.json";
/// Phonon's tokenizer that cleans text up; its `tokenizer.json` leaves that to the caller.
pub const PHONON_TOKENIZER: &str = "tokenizer.5.0.0.json";
pub const PHONON_CONFIG: &str = "config.json";
pub const PHONON_MODEL_TYPE: &str = "gradium_phonon_tts";
/// The voice in a Phonon repo itself, and the repo of the others.
pub const PHONON_VOICE_FILE: &str = "default-voice.safetensors";
pub const PHONON_VOICES_REPO: &str = "gradium/phonon-voices";
/// The list of a repo's Phonon voices, and their folder beside it.
pub const PHONON_VOICE_LIST: &str = "voices.jsonl";
pub const PHONON_VOICES_DIR: &str = "voices";
/// The folder of a language's voices, each the language model's keys and values after a clip of it.
pub const VOICES_DIR: &str = "embeddings";
/// The folder of a repo's languages, and the one spoken when none is asked for.
pub const LANGUAGES_DIR: &str = "languages";
pub const DEFAULT_LANGUAGE: &str = "english";
// a tensor no other checkpoint has
const MARKER: &str = "flow_lm.bos_emb";

const LAYERS: &str = "transformer.layers";
const FINAL_NORM: &str = "out_norm";
const HEAD_DIM: usize = 64;
const EPS: f64 = 1e-5;
const THETA: f32 = 10_000.0;
const MAX_POSITIONS: usize = 8192;
const PROJECTIONS: &[AnyMoeLoraTarget; 2] = &[
    AnyMoeLoraTarget::up("linear1"),
    AnyMoeLoraTarget::down("linear2"),
];
/// Tokens of text spoken at once.
pub const CHUNK_TOKENS: usize = 50;
const FRAME_RATE: f32 = 12.5;
// speech is cut off after its estimated length, at this many tokens a second and so many seconds over
const TOKENS_PER_SECOND: f32 = 3.0;
const SPARE_SECONDS: f32 = 2.0;
// the fade over the codec's first samples, whose state starts empty
const FADE_IN: usize = SAMPLE_RATE / 200;
// a clip ends on this much silence, faded into, after its last 20 ms within 35 dB of its loudest
const PAUSE: usize = SAMPLE_RATE * 8 / 100;
const FADE_OUT: usize = SAMPLE_RATE / 50;
const LEVEL_WINDOW: usize = SAMPLE_RATE / 50;
const FLOOR_DB: f32 = 35.0;

/// How frames are drawn; a temperature of 0 starts each from zeros.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PocketTtsSampling {
    pub temperature: f32,
    /// The flow's steps for a frame; the one-step checkpoints take no other count.
    pub steps: usize,
    /// Caps the frames of each chunk of text, below the length estimated for it.
    pub max_frames: Option<usize>,
}

impl Default for PocketTtsSampling {
    fn default() -> Self {
        Self {
            temperature: 0.3,
            steps: 1,
            max_frames: None,
        }
    }
}

/// Fills a frame with standard normal draws.
pub type Noise<'a> = &'a mut dyn FnMut(&mut [f32]);

pub struct PocketTts {
    stack: DecoderStack,
    layers: usize,
    heads: usize,
    embed: Tensor,
    input: Linear,
    state_proj: Option<Tensor>,
    end: Linear,
    // added to every audio frame
    condition: Option<Tensor>,
    flow: FlowHead,
    first_frame: Tensor,
    before_voice: Option<Tensor>,
    speaker: Tensor,
    mean: Tensor,
    std: Tensor,
    codec: Codec,
    tokenizer: Tokenizer,
    release: Release,
    voices: BTreeMap<String, PathBuf>,
    device: Device,
}

/// Whether a local folder holds one language of Pocket TTS.
pub fn is_language_dir(dir: &Path) -> bool {
    // SAFETY: the header alone is read
    unsafe { MmapedSafetensors::new(dir.join(WEIGHTS)) }.is_ok_and(|file| file.get(MARKER).is_ok())
}

/// Whether `config.json`'s text is a Phonon model's.
pub fn is_phonon(config: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(config)
        .is_ok_and(|config| config["model_type"] == PHONON_MODEL_TYPE)
}

/// One line of `voices.jsonl`.
#[derive(Clone, Debug, inference_json::FromJson)]
pub struct PhononVoice {
    pub filename: String,
    pub name: String,
    pub voice_id: String,
    pub language: String,
}

pub fn phonon_voices(list: &str) -> anyhow::Result<Vec<PhononVoice>> {
    let lines = list.lines().filter(|line| !line.trim().is_empty());
    Ok(lines
        .map(serde_json::from_str)
        .collect::<serde_json::Result<_>>()?)
}

// the names a request may give each voice's file: Phonon's list names its files, which are called by id
fn voice_names(release: &Release, voices: &[PathBuf]) -> anyhow::Result<BTreeMap<String, PathBuf>> {
    let mut named = BTreeMap::new();
    let mut listed = HashMap::new();
    for path in voices {
        let stem = path.file_stem().unwrap_or_default().to_string_lossy();
        if release.family == Family::PocketTts {
            named.insert(stem.into_owned(), path.clone());
            continue;
        }
        if path
            .file_name()
            .is_some_and(|name| name == PHONON_VOICE_FILE)
        {
            named.insert(PHONON_VOICE.to_string(), path.clone());
            continue;
        }
        let root = path
            .parent()
            .and_then(Path::parent)
            .unwrap_or(Path::new(""));
        if !listed.contains_key(root) {
            let list = root.join(PHONON_VOICE_LIST);
            let list = if list.is_file() {
                phonon_voices(&std::fs::read_to_string(list)?)?
            } else {
                Vec::new()
            };
            listed.insert(root, list);
        }
        let voice = listed[root].iter().find(|voice| voice.voice_id == stem);
        let name = voice.map_or(stem.to_string(), |voice| voice.name.to_lowercase());
        named.insert(name, path.clone());
    }
    Ok(named)
}

// the sum of the conditions Phonon adds to every audio frame: how many speak, and the duration asked for
fn condition(config: &PhononConfig, vb: &ShardedVarBuilder, device: &Device) -> Result<Tensor> {
    let speakers = vb.pp("num_speakers");
    let row = speakers
        .pp("embed")
        .get_unchecked("weight")?
        .narrow(0, config.num_speakers, 1)?;
    let speakers = row.matmul(&speakers.pp("output_proj").get_unchecked("weight")?.t()?)?;
    let proj = vb
        .pp("duration_delta.output_proj")
        .get_unchecked("weight")?;
    let half = proj.dim(1)? / 2;
    let phase = config.duration_delta * config.duration_delta_scale;
    #[allow(clippy::cast_precision_loss)]
    let phases = (0..half).map(|i| {
        phase
            / config
                .duration_delta_max_period
                .powf(i as f32 / (half - 1) as f32)
    });
    let waves = phases.clone().map(f32::cos).chain(phases.map(f32::sin));
    let waves = Tensor::from_vec(waves.collect::<Vec<_>>(), (1, 2 * half), device)?;
    speakers + waves.matmul(&proj.t()?)?
}

// the checkpoint as f32, the language model's feed-forward layers named as the decoder stack reads them
fn weights(dir: &Path, device: &Device) -> Result<HashMap<String, Tensor>> {
    // SAFETY: the tensors are copied out before the file is let go
    let file = unsafe { MmapedSafetensors::new(dir.join(WEIGHTS))? };
    let layers = format!("flow_lm.{LAYERS}.");
    file.tensors()
        .iter()
        .map(|(name, _)| {
            let named = if name.starts_with(&layers) {
                name.replace(".linear", ".mlp.linear")
            } else {
                name.clone()
            };
            Ok((named, file.load(name, device)?.to_dtype(DType::F32)?))
        })
        .collect()
}

/// Ends a clip in a pause: a prompt cut off in speech makes the model go on with it.
fn end_on_pause(mut samples: Vec<f32>) -> Vec<f32> {
    #[allow(clippy::cast_precision_loss)]
    let levels = samples
        .chunks(LEVEL_WINDOW)
        .map(|w| {
            20.0 * ((w.iter().map(|x| x * x).sum::<f32>() / w.len() as f32).sqrt() + 1e-12).log10()
        })
        .collect::<Vec<_>>();
    if samples.len() < LEVEL_WINDOW {
        return samples;
    }
    let loudest = levels.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let last = levels.iter().rposition(|&level| level > loudest - FLOOR_DB);
    samples.truncate((last.unwrap_or(0) + 1) * LEVEL_WINDOW);
    let fade = FADE_OUT.min(samples.len());
    let start = samples.len() - fade;
    for (i, x) in samples[start..].iter_mut().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let gain = 1.0 - i as f32 / (fade - 1).max(1) as f32;
        *x *= gain;
    }
    samples.resize(samples.len() + PAUSE, 0.0);
    samples
}

impl PocketTts {
    /// One model's folder: the weights, the tokenizer and Phonon's config; `voices` are its files of voices.
    pub fn load(dir: &Path, voices: &[PathBuf], device: &Device) -> anyhow::Result<Self> {
        let config = dir.join(PHONON_CONFIG);
        let config = config
            .is_file()
            .then(|| std::fs::read_to_string(config))
            .transpose()?
            .filter(|config| is_phonon(config));
        let phonon = config
            .map(|config| serde_json::from_str::<PhononConfig>(&config))
            .transpose()?;
        let (release, tokenizer, act) = match &phonon {
            Some(config) => (Release::phonon(config), PHONON_TOKENIZER, Activation::Gelu),
            None => {
                let name = dir.file_name().unwrap_or_default().to_string_lossy();
                (
                    Release::named(&name),
                    TOKENIZER,
                    Activation::GeluPytorchTanh,
                )
            }
        };
        let tokenizer = tokenizer_from_file(&dir.join(tokenizer))?;
        let vb = ShardedSafeTensors::wrap(weights(dir, device)?, DType::F32, device.clone());
        let codec = Codec::new(act, &vb.pp("mimi"), device)?;
        let vb = vb.pp("flow_lm");
        let (stack, layers, heads) = Self::stack(act, &vb, device)?;
        let hidden = vb.pp(FINAL_NORM).get_unchecked("weight")?.elem_count();
        let conditioners = vb.pp("condition_provider.conditioners");
        let text = match &phonon {
            Some(_) => conditioners.pp("transcript_in_segment"),
            None => vb.pp("conditioner"),
        };
        let embed = text.pp("embed").get_unchecked("weight")?;
        let embed = if vb.contains_tensor("conditioner.proj.weight") {
            let proj = vb.pp("conditioner.proj").get_unchecked("weight")?;
            embed.matmul(&proj.t()?)?
        } else {
            embed
        };
        let state_proj = vb
            .contains_tensor("z_proj.weight")
            .then(|| vb.pp("z_proj").get_unchecked("weight"))
            .transpose()?;
        let state = state_proj.as_ref().map_or(Ok(hidden), |proj| proj.dim(0))?;
        let first_frame = vb.get_unchecked("bos_emb")?;
        Ok(Self {
            stack,
            layers,
            heads,
            embed,
            input: linear(
                first_frame.elem_count(),
                hidden,
                false,
                &vb.pp("input_linear"),
            )?,
            state_proj,
            end: linear(state, 1, true, &vb.pp("out_eos"))?,
            condition: phonon
                .as_ref()
                .map(|config| condition(config, &conditioners, device))
                .transpose()?,
            flow: FlowHead::new(&release, &vb.pp("flow_net"), device)?,
            first_frame,
            before_voice: vb
                .contains_tensor("bos_before_voice")
                .then(|| vb.get_unchecked("bos_before_voice"))
                .transpose()?,
            speaker: match &phonon {
                Some(_) => conditioners
                    .pp("speaker_wavs.output_proj")
                    .get_unchecked("weight")?,
                None => vb.get_unchecked("speaker_proj_weight")?,
            },
            mean: vb.get_unchecked("emb_mean")?,
            std: vb.get_unchecked("emb_std")?,
            codec,
            tokenizer,
            voices: voice_names(&release, voices)?,
            release,
            device: device.clone(),
        })
    }
    // the stack, its layers and its key/value heads, whose sizes the checkpoint tells and whose head width all share
    fn stack(
        act: Activation,
        vb: &ShardedVarBuilder,
        device: &Device,
    ) -> anyhow::Result<(DecoderStack, usize, usize)> {
        let layers = (0..)
            .take_while(|i| vb.pp(LAYERS).pp(i).contains_tensor("norm1.weight"))
            .count();
        let first = vb.pp(LAYERS).pp(0);
        let (hidden, width) = first
            .pp("self_attn.out_proj")
            .get_unchecked("weight")?
            .dims2()?;
        let fused = first
            .pp("self_attn.in_proj")
            .get_unchecked("weight")?
            .dim(0)?;
        let heads = (fused - width) / 2 / HEAD_DIM;
        let spec = DecoderSpec {
            vocab_size: EMBEDS_ONLY,
            hidden_size: hidden,
            intermediate_size: first
                .pp(MLP)
                .pp("linear1")
                .get_unchecked("weight")?
                .dim(0)?,
            num_heads: width / HEAD_DIM,
            num_kv_heads: heads,
            head_dim: HEAD_DIM,
            hidden_act: act,
            rms_norm_eps: EPS,
            rope: RopeKind::Partial {
                theta: THETA,
                rotary_dim: HEAD_DIM,
                is_gpt_neox: Some(false),
            },
            max_position_embeddings: MAX_POSITIONS,
            layer_windows: vec![None; layers],
            norm: NormKind::Layer,
            norm_names: NormNames {
                input: Some("norm1"),
                pre_ffn: Some("norm2"),
                last: FINAL_NORM,
                ..NormNames::PRE
            },
            module_names: ModuleNames {
                layers: LAYERS,
                qkv_proj: "in_proj",
                ..ModuleNames::HF
            },
            o_proj_name: Some("out_proj"),
            fused_qkv: true,
            mlp: MlpKind::Plain {
                projections: PROJECTIONS,
                bias: false,
            },
            ..Default::default()
        };
        let stack = DecoderStack::new(
            &spec,
            vb.clone(),
            None,
            false,
            NormalLoadingMetadata::single_device(device),
            &AttentionImplementation::Eager,
        )?;
        Ok((stack, layers, heads))
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn codec(&self) -> &Codec {
        &self.codec
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn release(&self) -> &Release {
        &self.release
    }

    fn voice_path(&self, name: Option<&str>) -> anyhow::Result<&PathBuf> {
        let name = name.unwrap_or(self.release.voice);
        let found = match self.release.family {
            Family::PocketTts => self.voices.get(name),
            // by its id too, which its file is called
            Family::Phonon => self.voices.get(&name.to_lowercase()).or_else(|| {
                let called = |path: &&PathBuf| path.file_stem().is_some_and(|stem| stem == name);
                self.voices.values().find(called)
            }),
        };
        found.ok_or_else(|| {
            let names = self.voices.keys().map(String::as_str).collect::<Vec<_>>();
            anyhow::anyhow!(
                "unknown {} voice `{name}`; this checkpoint has {}",
                self.release.family.name(),
                names.join(", ")
            )
        })
    }

    /// What a request may ask of this checkpoint.
    pub fn capabilities(&self) -> SpeechCapabilities {
        let default = self.release.voice;
        let default = self
            .voices
            .contains_key(default)
            .then(|| default.to_string());
        let hears = self.release.family == Family::PocketTts && self.codec.encodes();
        SpeechCapabilities {
            voice: match (&default, self.voices.is_empty()) {
                (Some(_), _) => OptionUse::Optional,
                (None, false) => OptionUse::Required,
                (None, true) => OptionUse::Unused,
            },
            voices: self.voices.keys().cloned().collect(),
            default_voice: default,
            blends_voices: false,
            invents_voice: false,
            languages: self.release.languages.clone(),
            reference_audio: match (hears, self.voices.is_empty()) {
                (true, true) => OptionUse::Required,
                (hears, _) => OptionUse::optional_if(hears),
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
        let family = self.release.family.name();
        anyhow::ensure!(
            options.phonemes.is_none(),
            "{family} speaks `input` text; it does not take `phonemes`"
        );
        anyhow::ensure!(
            options.instructions.is_none(),
            "{family} takes no `instructions`; pick a voice"
        );
        anyhow::ensure!(
            options.speed.is_none_or(|speed| speed == 1.0),
            "{family} speaks at its voice's own speed; it does not take `speed`"
        );
        if let Some(asked) = &options.language {
            anyhow::ensure!(
                self.release
                    .languages
                    .iter()
                    .any(|language| asked.eq_ignore_ascii_case(language)),
                "this {family} checkpoint speaks {}, not `{asked}`; load the language's own",
                self.release.languages.join(", ")
            );
        }
        if options.reference.is_some() {
            anyhow::ensure!(
                self.release.family == Family::PocketTts,
                "Phonon is published without its voice encoder; pick a `voice`"
            );
            anyhow::ensure!(
                self.codec.encodes(),
                "this Pocket TTS checkpoint is published without its voice encoder; `kyutai/pocket-tts` has it"
            );
            return Ok(());
        }
        self.voice_path(options.voice.as_deref()).map(|_| ())
    }

    fn feed(&self, xs: Tensor, cache: &mut StackCache) -> Result<Tensor> {
        let offset = cache.0[0].current_seq_len();
        self.stack.forward_cached(xs, &mut cache.0, offset)
    }

    /// The state after a published voice.
    pub fn voice(&self, name: Option<&str>) -> anyhow::Result<StackCache> {
        let path = self.voice_path(name)?;
        let state = inference_tensor::safetensors::load(path, &self.device)?;
        if self.release.family == Family::Phonon {
            let width = self.speaker.dim(1)?;
            let frames = state
                .get("speaker_wavs")
                .filter(|frames| matches!(frames.dims(), [1, dim, _] if *dim == width))
                .ok_or_else(|| anyhow::anyhow!("`{}` is not a Phonon voice", path.display()))?;
            let frames = frames.squeeze(0)?.t()?.to_dtype(DType::F32)?;
            return self.after_voice(&frames.contiguous()?);
        }
        let mut cache = StackCache::new(self.layers, MAX_POSITIONS);
        for (layer, cache) in cache.0.iter_mut().enumerate() {
            let state = state
                .get(&format!("{LAYERS}.{layer}.self_attn/cache"))
                .filter(|state| {
                    state.dims().len() == 5 && state.dims()[3..] == [self.heads, HEAD_DIM]
                })
                .ok_or_else(|| {
                    anyhow::anyhow!("`{}` is another checkpoint's voice", path.display())
                })?
                .to_dtype(DType::F32)?;
            let half = |i: usize| state.get(i)?.transpose(1, 2)?.contiguous();
            cache.append(&half(0)?, &half(1)?)?;
        }
        Ok(cache)
    }

    /// The codec's latents `(frames, width)` of a clip, ended on a pause.
    pub fn heard(&self, reference: &SpeechReference) -> anyhow::Result<Tensor> {
        let rate = u32::try_from(SAMPLE_RATE)?;
        let samples = resample_poly(&reference.pcm, reference.sample_rate, rate);
        anyhow::ensure!(!samples.is_empty(), "the reference clip is empty");
        let samples = end_on_pause(samples.into_owned());
        Ok(self.codec.encode(&samples, &self.device)?)
    }

    /// The state after a clip of a voice.
    pub fn clip(&self, reference: &SpeechReference) -> anyhow::Result<StackCache> {
        self.after_voice(&self.heard(reference)?)
    }

    // the state after a voice's `latents` `(frames, width)`
    fn after_voice(&self, latents: &Tensor) -> anyhow::Result<StackCache> {
        let mut prompt = latents.matmul(&self.speaker.t()?)?.unsqueeze(0)?;
        if let Some(before) = &self.before_voice {
            prompt = Tensor::cat(&[before, &prompt], 1)?;
        }
        let mut cache = StackCache::new(self.layers, MAX_POSITIONS);
        self.feed(prompt, &mut cache)?;
        Ok(cache)
    }

    /// The language model's state `(1, width)` after `xs`, and its end logit.
    fn state(&self, xs: Tensor, cache: &mut StackCache) -> Result<(Tensor, f32)> {
        let hidden = self.feed(xs, cache)?;
        let mut state = hidden.narrow(1, hidden.dim(1)? - 1, 1)?.squeeze(1)?;
        if let Some(proj) = &self.state_proj {
            state = state.matmul(&proj.t()?)?;
        }
        let end = self.end.forward(&state)?.flatten_all()?.to_vec1::<f32>()?[0];
        Ok((state, end))
    }

    /// The latents `(frames, latent)`, as the codec reads them, of a prepared chunk of text, spoken after what `cache` holds.
    pub fn latents(
        &self,
        text: &str,
        frames_after: usize,
        cache: &mut StackCache,
        sampling: &PocketTtsSampling,
        noise: Noise,
    ) -> anyhow::Result<Tensor> {
        let ids = ids(&self.tokenizer, text)?;
        #[allow(clippy::cast_precision_loss)]
        let seconds = ids.len() as f32 / TOKENS_PER_SECOND + SPARE_SECONDS;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let estimated = (seconds * FRAME_RATE).ceil() as usize;
        let most = sampling
            .max_frames
            .map_or(estimated, |max| max.min(estimated));
        anyhow::ensure!(
            cache.0[0].current_seq_len() + ids.len() + most <= MAX_POSITIONS,
            "the reference clip is too long"
        );
        let rows = self
            .embed
            .index_select(&Tensor::new(ids, &self.device)?, 0)?;
        self.feed(rows.unsqueeze(0)?, cache)?;

        let width = self.first_frame.elem_count();
        let mut last = self.first_frame.unsqueeze(0)?;
        let mut frames = Vec::new();
        let mut end_at = None;
        let mut draws = vec![0f32; width];
        let times = self.flow.times(sampling.steps)?;
        for frame in 0..most {
            let mut xs = self.input.forward(&last)?;
            if let Some(condition) = &self.condition {
                xs = (xs + condition)?;
            }
            let xs = xs.unsqueeze(0)?;
            let (state, end) = self.state(xs, cache)?;
            if end_at.is_none()
                && frame >= self.release.min_frames
                && end > self.release.end_threshold
            {
                end_at = Some(frame + frames_after);
            }
            // the package draws for the frame it stops at too
            noise(&mut draws);
            if end_at.is_some_and(|end| frame >= end) {
                break;
            }
            for x in &mut draws {
                *x *= sampling.temperature.sqrt();
            }
            let start = Tensor::from_slice(&draws, (1, width), &self.device)?;
            last = self.flow.decode(&state, &start, &times)?;
            frames.push(last.clone());
        }
        anyhow::ensure!(!frames.is_empty(), "no frames were asked for");
        if end_at.is_none() && sampling.max_frames.is_none_or(|max| max > estimated) {
            tracing::warn!(
                "{} ran to its length limit without ending a chunk of text",
                self.release.family.name()
            );
        }
        Ok(Tensor::cat(&frames, 0)?
            .broadcast_mul(&self.std)?
            .broadcast_add(&self.mean)?)
    }

    /// The samples of one chunk's latents.
    pub fn samples(&self, latents: &Tensor) -> Result<Vec<f32>> {
        let mut samples = self.codec.decode(latents)?;
        if self.release.family == Family::Phonon {
            return Ok(samples);
        }
        for (i, x) in samples.iter_mut().take(FADE_IN).enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let gain = i as f32 / (FADE_IN - 1) as f32;
            *x *= gain;
        }
        Ok(samples)
    }

    /// The chunks `text` is spoken in, each as the model reads it and with the frames kept after its end.
    pub fn chunks(&self, text: &str) -> anyhow::Result<Vec<(String, usize)>> {
        let prepare = |text: &str| match self.release.family {
            Family::PocketTts => prepare(text, &self.release),
            Family::Phonon => cleaned(&self.tokenizer, text),
        };
        let (prepared, _) = prepare(text)?;
        Splitter::new(&self.tokenizer, CHUNK_TOKENS)
            .split(&prepared)?
            .iter()
            .map(|chunk| prepare(chunk))
            .collect()
    }

    /// Speaks `text` in the voice `cache` holds.
    pub fn speak(
        &self,
        text: &str,
        mut cache: StackCache,
        sampling: &PocketTtsSampling,
        noise: Noise,
    ) -> anyhow::Result<Vec<f32>> {
        let voice = cache.0[0].current_seq_len();
        let mut samples = Vec::new();
        for (chunk, frames_after) in self.chunks(text)? {
            for layer in &mut cache.0 {
                layer.set_len(voice)?;
            }
            let latents = self.latents(&chunk, frames_after, &mut cache, sampling, noise)?;
            samples.extend(self.samples(&latents)?);
        }
        Ok(samples)
    }

    pub fn generate(
        &self,
        text: &str,
        options: &SpeechOptions,
        sampling: &PocketTtsSampling,
        seed: u64,
    ) -> anyhow::Result<SpeechGenerationOutput> {
        self.validate(options)?;
        anyhow::ensure!(
            sampling.steps > 0,
            "{} needs at least one flow step",
            self.release.family.name()
        );
        let cache = match &options.reference {
            Some(reference) => self.clip(reference)?,
            None => self.voice(options.voice.as_deref())?,
        };
        let mut rng = Isaac64Rng::seed_from_u64(seed);
        let samples = self.speak(text, cache, sampling, &mut |draws| {
            draws.fill_with(|| StandardNormal.sample(&mut rng));
        })?;
        Ok(SpeechGenerationOutput {
            pcm: Arc::new(samples),
            rate: SAMPLE_RATE,
            channels: 1,
            words: None,
        })
    }
}

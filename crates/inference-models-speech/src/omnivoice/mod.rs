//! OmniVoice (`k2-fsa/OmniVoice`): a bidirectional Qwen3 fills in an utterance's masked Higgs Audio codes over a fixed number
//! of passes, after the text and optionally a clip of the voice.

mod codec;
mod config;
mod duration;
mod prompt;
mod silence;

use inference_nn::utils::tokenizer::tokenizer_from_file;
use std::path::Path;
use std::sync::Arc;

use inference_audio::mel::resample_hann;
use inference_nn::decoder::DecoderStack;
use inference_nn::model::NormalLoadingMetadata;
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::ShardedSafeTensors;
use inference_tensor::nn::ops::log_softmax;
use inference_tensor::{D, DType, Device, Result, Tensor};
use rand::{Rng, SeedableRng};
use rand_isaac::Isaac64Rng;
use tokenizers::Tokenizer;

pub use codec::HiggsCodec;
pub use config::{MODEL_TYPE, OmniVoiceConfig, OmniVoiceSampling};
pub use prompt::{language, voice_design};

use crate::stack::Qwen3Stack;
use crate::{
    OptionUse, SpeechCapabilities, SpeechGenerationOutput, SpeechOptions, SpeechReference,
    capabilities::names,
};

/// What a repo must hold beside `config.json`.
pub const FILES: [&str; 4] = [
    WEIGHTS,
    TOKENIZER,
    "audio_tokenizer/config.json",
    "audio_tokenizer/model.safetensors",
];
const CONFIG: &str = "config.json";
const WEIGHTS: &str = "model.safetensors";
const TOKENIZER: &str = "tokenizer.json";
const CODEC_DIR: &str = "audio_tokenizer";

// a clip quieter than this is raised to it, and the speech lowered back by as much
const CLIP_LEVEL: f32 = 0.1;
// the peak of speech in no given voice
const PEAK: f32 = 0.5;
const SILENT_PEAK: f32 = 1e-6;
// milliseconds of silence kept inside, before and after a clip, and the speech
const CLIP_SILENCE: [usize; 3] = [200, 100, 200];
const SPEECH_SILENCE: [usize; 3] = [500, 100, 100];
// the fade at each end of the speech and the silence around it, in tenths of a second
const EDGE_TENTHS: usize = 1;
// text estimated to last longer than the first is spoken in pieces of about the second
const LONG_SECONDS: usize = 30;
const PIECE_SECONDS: usize = 15;
const GUMBEL_EPS: f32 = 1e-10;

/// Codes, a row of frames for each codebook.
pub type Codes = Vec<Vec<u32>>;
/// Gives as many uniform draws from `[0, 1)` as asked for.
pub type Noise<'a> = &'a mut dyn FnMut(usize) -> Vec<f32>;

/// A voice to speak in, as the model reads it.
#[derive(Clone, Debug)]
pub struct Clip {
    pub codes: Codes,
    pub text: String,
    /// The clip's root mean square as given.
    pub level: f32,
}

/// One utterance to fill in.
#[derive(Clone, Copy)]
pub struct Utterance<'a> {
    pub text: &'a str,
    pub language: Option<&'a str>,
    pub voice: Option<&'a str>,
    /// The codes and transcript of a clip in the voice to keep.
    pub clip: Option<(&'a Codes, &'a str)>,
    pub speed: f32,
}

pub struct OmniVoice {
    stack: DecoderStack,
    audio_embeddings: Tensor,
    audio_heads: Tensor,
    tokenizer: Tokenizer,
    codec: HiggsCodec,
    cfg: OmniVoiceConfig,
    device: Device,
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let mean = samples.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / samples.len() as f64;
    #[allow(clippy::cast_possible_truncation)]
    let rms = mean.sqrt() as f32;
    rms
}

/// How many codes each pass commits.
fn schedule(total: usize, sampling: &OmniVoiceSampling) -> Vec<usize> {
    let steps = sampling.steps;
    #[allow(clippy::cast_precision_loss)]
    let time = |step: usize| {
        let t = step as f32 / steps as f32;
        f64::from(sampling.t_shift * t / (1.0 + (sampling.t_shift - 1.0) * t))
    };
    let mut left = total;
    (0..steps)
        .map(|step| {
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            #[allow(clippy::cast_sign_loss)]
            let share = (total as f64 * (time(step + 1) - time(step))).ceil() as usize;
            let commit = if step + 1 == steps {
                left
            } else {
                share.min(left)
            };
            left -= commit;
            commit
        })
        .collect()
}

// the model does this with some seeds when a text is only a few words long
const SILENT: &str =
    "OmniVoice spoke only silence; try another seed, or give `instructions` for the voice";

impl OmniVoice {
    /// A checkpoint directory: the config, weights and tokenizer, and `audio_tokenizer/`.
    pub fn load(dir: &Path, dtype: DType, device: &Device) -> anyhow::Result<Self> {
        let cfg = OmniVoiceConfig::from_json(&std::fs::read_to_string(dir.join(CONFIG))?)?;
        let tokenizer = tokenizer_from_file(&dir.join(TOKENIZER))?;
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
        let llm = &cfg.llm_config;
        let spec = Qwen3Stack {
            layers: llm.num_hidden_layers,
            hidden: llm.hidden_size,
            intermediate: llm.intermediate_size,
            heads: llm.num_attention_heads,
            kv_heads: llm.num_key_value_heads,
            head_dim: llm.head_dim,
            act: llm.hidden_act,
            eps: llm.rms_norm_eps,
            theta: llm.rope_parameters.rope_theta,
            max_positions: llm.max_position_embeddings,
            vocab: llm.vocab_size,
        }
        .spec("embed_tokens", None);
        let stack = DecoderStack::new(
            &spec,
            vb.pp("llm"),
            None,
            true,
            NormalLoadingMetadata::single_device(device),
            &AttentionImplementation::Eager,
        )?;
        let table = (
            cfg.num_audio_codebook * cfg.audio_vocab_size,
            llm.hidden_size,
        );
        Ok(Self {
            stack,
            audio_embeddings: vb.pp("audio_embeddings").get(table, "weight")?,
            audio_heads: vb.pp("audio_heads").get(table, "weight")?,
            tokenizer,
            codec: HiggsCodec::load(&dir.join(CODEC_DIR), cfg.num_audio_codebook, device)?,
            cfg,
            device: device.clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn codec(&self) -> &HiggsCodec {
        &self.codec
    }

    /// What a request may ask of it.
    pub fn capabilities() -> SpeechCapabilities {
        SpeechCapabilities {
            voice: OptionUse::Unused,
            voices: Vec::new(),
            default_voice: None,
            blends_voices: false,
            invents_voice: true,
            languages: names(prompt::languages()),
            reference_audio: OptionUse::Optional,
            reference_text: OptionUse::Required,
            instructions: OptionUse::Optional,
            instruction_tags: names(prompt::voice_attributes()),
            speed: true,
            seed: true,
        }
    }

    /// Checks a request's options without generating.
    pub fn validate(options: &SpeechOptions) -> anyhow::Result<()> {
        anyhow::ensure!(
            options.phonemes.is_none(),
            "OmniVoice speaks `input` text; it does not take `phonemes`"
        );
        if let Some(reference) = &options.reference {
            anyhow::ensure!(
                reference
                    .text
                    .as_ref()
                    .is_some_and(|text| !text.trim().is_empty()),
                "OmniVoice clones a voice from a clip and its transcript; give `reference_text` too"
            );
        }
        if let Some(asked) = &options.language {
            language(asked)?;
        }
        if let Some(voice) = &options.instructions {
            voice_design(voice, "")?;
        }
        Ok(())
    }

    /// Cleans up a clip and reads its codes.
    pub fn clip(&self, reference: &SpeechReference) -> anyhow::Result<Clip> {
        let rate = self.codec.sample_rate;
        let mut samples =
            resample_hann(&reference.pcm, reference.sample_rate, u32::try_from(rate)?).into_owned();
        let level = rms(&samples);
        if level > 0.0 && level < CLIP_LEVEL {
            for x in &mut samples {
                *x = *x * CLIP_LEVEL / level;
            }
        }
        let [inside, lead, trail] = CLIP_SILENCE;
        let mut samples = silence::remove_silence(&samples, rate, inside, lead, trail);
        samples.truncate(samples.len() / self.codec.hop * self.codec.hop);
        anyhow::ensure!(
            !samples.is_empty(),
            "the reference clip has no speech in it"
        );
        Ok(Clip {
            codes: self.codec.encode(&samples)?,
            text: prompt::punctuated(reference.text.as_deref().unwrap_or_default()),
            level,
        })
    }

    fn embed_codes(&self, codes: &Codes) -> Result<Tensor> {
        let frames = codes.first().map_or(0, Vec::len);
        let rows = (0..frames)
            .flat_map(|frame| codes.iter().map(move |row| row[frame]).enumerate())
            .map(|(codebook, code)| (codebook * self.cfg.audio_vocab_size) as i64 + i64::from(code))
            .collect::<Vec<_>>();
        self.audio_embeddings
            .index_select(&Tensor::new(rows, &self.device)?, 0)?
            .reshape((1, frames, codes.len(), ()))?
            .sum(2)
    }

    /// The ids the text side of `utterance` is read as.
    pub fn text_ids(&self, utterance: &Utterance) -> anyhow::Result<Vec<u32>> {
        prompt::Script {
            text: utterance.text,
            language: utterance.language,
            voice: utterance.voice,
            clip_text: utterance.clip.map(|(_, text)| text),
        }
        .ids(&self.tokenizer)
    }

    /// The embeddings before the frames to fill in: the text, then the clip.
    pub fn prompt(&self, utterance: &Utterance) -> anyhow::Result<Tensor> {
        let ids = Tensor::new(self.text_ids(utterance)?, &self.device)?.unsqueeze(0)?;
        let text = self.stack.embed(&ids)?;
        Ok(match utterance.clip {
            Some((codes, _)) => Tensor::cat(&[text, self.embed_codes(codes)?], 1)?,
            None => text,
        })
    }

    /// Log-probabilities `(frames, codebooks, codes)` of each of `codes`, after `prompt` or alone.
    pub fn log_probs(&self, prompt: Option<&Tensor>, codes: &Codes) -> Result<Tensor> {
        let target = self.embed_codes(codes)?;
        let frames = target.dim(1)?;
        let xs = match prompt {
            Some(prompt) => Tensor::cat(&[prompt, &target], 1)?,
            None => target,
        };
        let start = xs.dim(1)? - frames;
        let hidden = self
            .stack
            .forward_bidirectional(xs)?
            .narrow(1, start, frames)?
            .squeeze(0)?;
        let logits = hidden
            .matmul(&self.audio_heads.t()?)?
            .to_dtype(DType::F32)?
            .reshape((frames, codes.len(), self.cfg.audio_vocab_size))?;
        log_softmax(&logits, D::Minus1)
    }

    /// The frames `utterance` is given to be spoken in.
    pub fn frames(&self, utterance: &Utterance) -> usize {
        let clip = utterance
            .clip
            .map(|(codes, text)| (text, codes.first().map_or(0, Vec::len)));
        duration::frames(utterance.text, clip, utterance.speed)
    }

    /// Fills in `utterance`'s codes.
    pub fn codes(
        &self,
        utterance: &Utterance,
        sampling: &OmniVoiceSampling,
        noise: Noise,
    ) -> anyhow::Result<Codes> {
        let prompt = self.prompt(utterance)?;
        let frames = self.frames(utterance);
        let codebooks = self.cfg.num_audio_codebook;
        let mask = self.cfg.audio_mask_id;
        let mut codes = vec![vec![mask; frames]; codebooks];
        for commit in schedule(frames * codebooks, sampling) {
            if commit == 0 {
                continue;
            }
            let mut log_probs = self.log_probs(Some(&prompt), &codes)?;
            if sampling.guidance_scale != 0.0 {
                let alone = self.log_probs(None, &codes)?;
                let guided =
                    (&log_probs + ((&log_probs - alone)? * f64::from(sampling.guidance_scale))?)?;
                log_probs = log_softmax(&guided, D::Minus1)?;
            }
            // the mask, the last code, is never spoken
            let log_probs = log_probs.narrow(2, 0, mask as usize)?.permute((1, 0, 2))?;
            let picked = log_probs
                .argmax(D::Minus1)?
                .flatten_all()?
                .to_vec1::<u32>()?;
            let mut scores = log_probs.max(D::Minus1)?.flatten_all()?.to_vec1::<f32>()?;
            #[allow(clippy::cast_precision_loss)]
            for (i, score) in scores.iter_mut().enumerate() {
                *score -= (i / frames) as f32 * sampling.layer_penalty;
            }
            if sampling.position_temperature > 0.0 {
                for (score, u) in scores.iter_mut().zip(noise(frames * codebooks)) {
                    let gumbel = -(-(u + GUMBEL_EPS).ln() + GUMBEL_EPS).ln();
                    *score = *score / sampling.position_temperature + gumbel;
                }
            }
            let mut open = (0..scores.len())
                .filter(|i| codes[i / frames][i % frames] == mask)
                .collect::<Vec<_>>();
            open.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
            for &i in open.iter().take(commit) {
                codes[i / frames][i % frames] = picked[i];
            }
        }
        Ok(codes)
    }

    /// The codes of `whole`, one set for each piece it is spoken in.
    pub fn spoken(
        &self,
        whole: &Utterance,
        sampling: &OmniVoiceSampling,
        noise: Noise,
    ) -> anyhow::Result<Vec<Codes>> {
        let frame_rate = self.codec.sample_rate / self.codec.hop;
        let frames = self.frames(whole);
        if frames <= LONG_SECONDS * frame_rate {
            return Ok(vec![self.codes(whole, sampling, noise)?]);
        }
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        #[allow(clippy::cast_sign_loss)]
        let limit = {
            let frames_per_char = frames as f64 / whole.text.chars().count() as f64;
            ((PIECE_SECONDS * frame_rate) as f64 / frames_per_char) as usize
        };
        let texts = prompt::chunks(whole.text, limit);
        let mut pieces: Vec<Codes> = Vec::with_capacity(texts.len());
        for text in &texts {
            // with no clip, the first piece keeps the voice for the others
            let clip = whole
                .clip
                .or_else(|| pieces.first().map(|codes| (codes, texts[0].as_str())));
            let codes = self.codes(
                &Utterance {
                    text,
                    clip,
                    ..*whole
                },
                sampling,
                noise,
            )?;
            pieces.push(codes);
        }
        Ok(pieces)
    }

    /// The finished speech of `pieces`, at the clip's `level` when there is one.
    pub fn samples(&self, pieces: &[Codes], level: Option<f32>) -> Result<Vec<f32>> {
        let decoded = pieces
            .iter()
            .map(|codes| self.codec.decode(codes))
            .collect::<Result<_>>()?;
        let samples = silence::join(decoded, self.codec.sample_rate);
        Ok(self.finished(&samples, level))
    }

    /// The speech with its long silences cut, at the clip's level or an even one, and faded at the ends.
    pub fn finished(&self, samples: &[f32], level: Option<f32>) -> Vec<f32> {
        let rate = self.codec.sample_rate;
        let [inside, lead, trail] = SPEECH_SILENCE;
        let mut samples = silence::remove_silence(samples, rate, inside, lead, trail);
        let gain = match level {
            Some(level) if level < CLIP_LEVEL => level / CLIP_LEVEL,
            Some(_) => 1.0,
            None => {
                let peak = samples.iter().fold(0f32, |peak, x| peak.max(x.abs()));
                if peak > SILENT_PEAK { PEAK / peak } else { 1.0 }
            }
        };
        for x in &mut samples {
            *x *= gain;
        }
        let edge = EDGE_TENTHS * rate / 10;
        silence::fade_and_pad(samples, edge, edge)
    }

    /// Speaks `text`, with `noise` for what the passes commit first.
    pub fn speak(
        &self,
        text: &str,
        options: &SpeechOptions,
        sampling: &OmniVoiceSampling,
        noise: Noise,
    ) -> anyhow::Result<Vec<f32>> {
        Self::validate(options)?;
        anyhow::ensure!(!text.trim().is_empty(), "there is no text to speak");
        anyhow::ensure!(sampling.steps > 0, "OmniVoice needs at least one step");
        let speed = options.speed.unwrap_or(1.0);
        anyhow::ensure!(speed > 0.0, "speed must be above 0, not {speed}");
        let language = options.language.as_deref().map(language).transpose()?;
        let voice = options.instructions.as_deref();
        let voice = voice.map(|voice| voice_design(voice, text)).transpose()?;
        let clip = options
            .reference
            .as_deref()
            .map(|reference| self.clip(reference))
            .transpose()?;
        let whole = Utterance {
            text,
            language: language.flatten(),
            voice: voice.as_ref().and_then(|voice| voice.as_deref()),
            clip: clip.as_ref().map(|clip| (&clip.codes, clip.text.as_str())),
            speed,
        };
        let pieces = self.spoken(&whole, sampling, noise)?;
        Ok(self.samples(&pieces, clip.map(|clip| clip.level))?)
    }

    pub fn generate(
        &self,
        text: &str,
        options: &SpeechOptions,
        sampling: &OmniVoiceSampling,
        seed: u64,
    ) -> anyhow::Result<SpeechGenerationOutput> {
        let mut rng = Isaac64Rng::seed_from_u64(seed);
        let mut noise = |n: usize| (0..n).map(|_| rng.random::<f32>()).collect();
        let pcm = self.speak(text, options, sampling, &mut noise)?;
        anyhow::ensure!(!pcm.is_empty(), "{SILENT}");
        Ok(SpeechGenerationOutput {
            pcm: Arc::new(pcm),
            rate: self.codec.sample_rate,
            channels: 1,
            words: None,
        })
    }
}

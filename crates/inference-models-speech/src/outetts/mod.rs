//! OuteTTS 0.2 and 0.3 (`OuteAI/OuteTTS-0.3-500M`): a Qwen2 that goes on from a text and a voice's words, each with its
//! WavTokenizer codes, in the published prompt of its version.

mod text;

use inference_nn::utils::tokenizer::tokenizer_from_file;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use inference_nn::decoder::{DecoderSpec, DecoderStack, RopeKind};
use inference_nn::layers::Activation;
use inference_nn::model::NormalLoadingMetadata;
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::ShardedSafeTensors;
use inference_tensor::{DType, Device, Result, Tensor};
use rand::{Rng, SeedableRng};
use rand_isaac::Isaac64Rng;
use tokenizers::Tokenizer;

use crate::stack::StackCache;
use crate::utils::{penalize, sample_token};
use crate::wavtokenizer::{SAMPLE_RATE, WavTokenizer};
use crate::{
    OptionUse, SpeechCapabilities, SpeechGenerationOutput, SpeechOptions, capabilities::names,
};
pub use text::{Word, chunks, punctuated_words, words};

pub const CONFIG: &str = "config.json";
pub const WEIGHTS: &str = "model.safetensors";
pub const TOKENIZER: &str = "tokenizer.json";
/// The tokens a checkpoint adds to Qwen2's, which tell it from any other Qwen2.
pub const ADDED_TOKENS: &str = "added_tokens.json";
/// The files of a checkpoint beside its config.
pub const FILES: [&str; 3] = [WEIGHTS, TOKENIZER, ADDED_TOKENS];
/// A local checkpoint's own voices, a JSON file each as the authors' `create_speaker` writes it.
pub const VOICES_DIR: &str = "voices";
/// The authors' repo of the codec both versions speak through, and its decoder's file there.
pub const CODEC_REPO: &str = "OuteAI/wavtokenizer-large-75token-interface";
pub const CODEC_FILE: &str = "decoder/decoder_model.pt";

const MODEL_TYPE: &str = "qwen2";
// the prompt and what follows it, by the authors' code
const MAX_POSITIONS: usize = 4096;
const FIRST_CODE: &str = "<|0|>";
const AUDIO_START: &str = "<|audio_start|>";
const SPACE: &str = "<|space|>";
const END: &str = "<|im_end|>";
// the voices of each version's authors' package
const VOICES_2: &str = include_str!("voices/0.2.json");
const VOICES_3: &str = include_str!("voices/0.3.json");
const LANGUAGES: [(&str, &str); 3] = [("en", "English"), ("de", "German"), ("fr", "French")];

#[derive(Debug, Clone, inference_json::FromJson)]
struct Config {
    model_type: String,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    rms_norm_eps: f64,
    rope_theta: f64,
    hidden_act: Activation,
}

fn default_voice(language: &str) -> String {
    format!("{language}_male_1")
}

/// Whether a checkpoint's `added_tokens.json` is OuteTTS's.
pub fn is_outetts(added_tokens: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(added_tokens)
        .is_ok_and(|tokens| [FIRST_CODE, AUDIO_START].iter().all(|t| tokens[t].is_u64()))
}

/// How the prompt is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Version {
    /// 0.2: bare words, each one's codes between marks.
    V2,
    /// 0.3: words with their punctuation.
    V3,
}

impl Version {
    pub fn words(self, text: &str) -> Vec<Word> {
        match self {
            Self::V2 => words(text),
            Self::V3 => punctuated_words(text),
        }
    }

    fn languages(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Self::V2 => &LANGUAGES[..1],
            Self::V3 => &LANGUAGES,
        }
    }

    /// The prompt that asks for `text` after `voice`.
    pub fn prompt(self, text: &str, voice: &Voice) -> String {
        let heard = self.words(&voice.text);
        let written = |word: &Word| format!("{}{}", word.word, word.after);
        let asked = self.words(text);
        let all = heard.iter().chain(&asked).map(written);
        let (between, open, close) = match self {
            Self::V2 => ("<|text_sep|>", "<|code_start|>", "<|code_end|>"),
            Self::V3 => (SPACE, "", SPACE),
        };
        let said = heard.iter().zip(&voice.words).map(|(word, said)| {
            let codes = said.codes.iter().map(|code| format!("<|{code}|>"));
            let codes = codes.collect::<String>();
            let time = format!("<|t_{:.2}|>", said.duration);
            format!("{}{time}{open}{codes}{close}", written(word))
        });
        let said = said.collect::<Vec<_>>().join("\n");
        let all = all.collect::<Vec<_>>().join(between);
        // 0.2's authors' code leaves the line after the voice's last word to the model
        let end = if self == Self::V2 { "" } else { "\n" };
        format!("<|im_start|>\n<|text_start|>{all}<|text_end|>\n{AUDIO_START}\n{said}{end}")
    }
}

/// A word of a voice: how many seconds it takes, and its codes.
#[derive(Debug, Clone, inference_json::FromJson)]
pub struct SpokenCodes {
    pub word: String,
    pub duration: f64,
    pub codes: Vec<u32>,
}

/// A clip of a voice, as its transcript and each word's codes.
#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Voice {
    pub text: String,
    pub words: Vec<SpokenCodes>,
}

impl Voice {
    fn check(&self, version: Version, codes: usize) -> anyhow::Result<()> {
        let read = version.words(&self.text);
        anyhow::ensure!(
            read.iter()
                .map(|word| &word.word)
                .eq(self.words.iter().map(|word| &word.word)),
            "its words are not those of its text"
        );
        let known = |code: &u32| (*code as usize) < codes;
        anyhow::ensure!(
            self.words.iter().all(|word| word.codes.iter().all(known)),
            "it has codes the codec does not know"
        );
        Ok(())
    }
}

/// How speech is drawn; a temperature of 0 takes the likeliest tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OuteTtsSampling {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// Divides the likelihood of every token in the prompt or said before.
    pub repetition_penalty: f32,
    /// Caps the tokens of each part of the text, about 80 for a second of speech.
    pub max_tokens: Option<usize>,
}

impl Default for OuteTtsSampling {
    fn default() -> Self {
        Self {
            temperature: 0.1,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.1,
            max_tokens: None,
        }
    }
}

pub struct OuteTts {
    stack: DecoderStack,
    layers: usize,
    embed: Tensor,
    tokenizer: Tokenizer,
    codec: WavTokenizer,
    version: Version,
    first_code: u32,
    end: u32,
    voices: BTreeMap<String, Voice>,
    device: Device,
}

// the sampler sorts what is left, and the vocabulary has 160,000 tokens
fn keep_likeliest(logits: &mut [f32], top_k: usize) {
    if top_k == 0 || top_k >= logits.len() {
        return;
    }
    let mut ranked = logits.to_vec();
    let (_, least, _) = ranked.select_nth_unstable_by(top_k - 1, |a, b| b.total_cmp(a));
    for logit in logits {
        if *logit < *least {
            *logit = f32::NEG_INFINITY;
        }
    }
}

impl OuteTts {
    pub fn load(dir: &Path, codec: &Path, dtype: DType, device: &Device) -> anyhow::Result<Self> {
        let config: Config = serde_json::from_str(&std::fs::read_to_string(dir.join(CONFIG))?)?;
        anyhow::ensure!(
            config.model_type == MODEL_TYPE,
            "OuteTTS runs here over {MODEL_TYPE}, not `{}`",
            config.model_type
        );
        let weights: [PathBuf; 1] = [dir.join(WEIGHTS)];
        // SAFETY: the weights are read-only for the model's life; a file changed underneath it is undefined
        let vb = unsafe {
            ShardedSafeTensors::sharded(&weights, dtype, device, None, Arc::new(|_| true))?
        };
        let vb = vb.pp("model");
        #[allow(clippy::cast_possible_truncation)]
        let theta = config.rope_theta as f32;
        let spec = DecoderSpec {
            vocab_size: config.vocab_size,
            hidden_size: config.hidden_size,
            intermediate_size: config.intermediate_size,
            num_heads: config.num_attention_heads,
            num_kv_heads: config.num_key_value_heads,
            head_dim: config.hidden_size / config.num_attention_heads,
            hidden_act: config.hidden_act,
            rms_norm_eps: config.rms_norm_eps,
            rope: RopeKind::Default { theta },
            max_position_embeddings: MAX_POSITIONS,
            qkv_bias: true,
            layer_windows: vec![None; config.num_hidden_layers],
            ..Default::default()
        };
        let stack = DecoderStack::new(
            &spec,
            vb.clone(),
            None,
            true,
            NormalLoadingMetadata::single_device(device),
            &AttentionImplementation::Eager,
        )?;
        let tokenizer = tokenizer_from_file(&dir.join(TOKENIZER))?;
        let id = |token: &str| {
            tokenizer
                .token_to_id(token)
                .ok_or_else(|| anyhow::anyhow!("the tokenizer has no `{token}`"))
        };
        let version = match id(SPACE) {
            Ok(_) => Version::V3,
            Err(_) => Version::V2,
        };
        let codec = WavTokenizer::load(codec, device)?;
        let first_code = id(FIRST_CODE)?;
        let last = codec.codes() - 1;
        anyhow::ensure!(
            id(&format!("<|{last}|>"))? as usize == first_code as usize + last,
            "the tokenizer's audio codes are not in order"
        );
        let mut voices: BTreeMap<String, Voice> = serde_json::from_str(match version {
            Version::V2 => VOICES_2,
            Version::V3 => VOICES_3,
        })?;
        if let Ok(own) = std::fs::read_dir(dir.join(VOICES_DIR)) {
            for file in own {
                let path = file?.path();
                let voice = std::fs::read_to_string(&path)?;
                let voice = serde_json::from_str::<Voice>(&voice)
                    .map_err(anyhow::Error::from)
                    .and_then(|voice| voice.check(version, codec.codes()).map(|()| voice))
                    .map_err(|err| err.context(format!("the voice `{}`", path.display())))?;
                let name = path.file_stem().unwrap_or_default();
                voices.insert(name.to_string_lossy().to_lowercase(), voice);
            }
        }
        Ok(Self {
            stack,
            layers: config.num_hidden_layers,
            // both sizes tie the head to it
            embed: vb.pp("embed_tokens").get_unchecked("weight")?,
            end: id(END)?,
            tokenizer,
            codec,
            version,
            first_code,
            voices,
            device: device.clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn version(&self) -> Version {
        self.version
    }

    pub fn codec(&self) -> &WavTokenizer {
        &self.codec
    }

    /// What a request may ask of this checkpoint.
    pub fn capabilities(&self) -> SpeechCapabilities {
        let languages = self.version.languages();
        let default = default_voice(languages[0].0);
        SpeechCapabilities {
            voice: OptionUse::Optional,
            voices: self.voices.keys().cloned().collect(),
            default_voice: self.voices.contains_key(&default).then_some(default),
            blends_voices: false,
            invents_voice: false,
            languages: names(languages.iter().map(|(_, name)| *name)),
            reference_audio: OptionUse::Unused,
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
            "OuteTTS speaks `input` text; it does not take `phonemes`"
        );
        anyhow::ensure!(
            options.instructions.is_none(),
            "OuteTTS takes no `instructions`; pick a voice"
        );
        anyhow::ensure!(
            options.speed.is_none_or(|speed| speed == 1.0),
            "OuteTTS speaks at its voice's own speed; it does not take `speed`"
        );
        anyhow::ensure!(
            options.reference.is_none(),
            "OuteTTS needs each word of a clip aligned to its codes, which is not done here; put the voice its authors' \
             `create_speaker` writes in the checkpoint's `{VOICES_DIR}` folder"
        );
        self.voice(options).map(|_| ())
    }

    /// The voice asked for, or the first man's of the language.
    pub fn voice(&self, options: &SpeechOptions) -> anyhow::Result<&Voice> {
        let languages = self.version.languages();
        let asked = options.language.as_deref().unwrap_or(languages[0].0);
        let (code, _) = languages
            .iter()
            .find(|(code, name)| {
                asked.eq_ignore_ascii_case(code) || asked.eq_ignore_ascii_case(name)
            })
            .ok_or_else(|| {
                let names = languages.iter().map(|(_, name)| *name).collect::<Vec<_>>();
                anyhow::anyhow!(
                    "this OuteTTS speaks {} here, not `{asked}`",
                    names.join(", ")
                )
            })?;
        let name = match &options.voice {
            Some(name) => name.trim().to_lowercase(),
            None => default_voice(code),
        };
        self.voices.get(&name).ok_or_else(|| {
            let names = self.voices.keys().cloned().collect::<Vec<_>>().join(", ");
            anyhow::anyhow!("OuteTTS has no voice `{name}`; it has {names}")
        })
    }

    /// The ids of the prompt that asks for `text` after `voice`.
    pub fn prompt(&self, text: &str, voice: &Voice) -> anyhow::Result<Vec<u32>> {
        let prompt = self.version.prompt(text, voice);
        let encoded = self.tokenizer.encode(prompt, false);
        Ok(encoded.map_err(anyhow::Error::msg)?.get_ids().to_vec())
    }

    fn logits(&self, ids: &[u32], cache: &mut StackCache) -> Result<Vec<f32>> {
        let offset = cache.0[0].current_seq_len();
        let ids = Tensor::new(ids, &self.device)?;
        let xs = self.embed.index_select(&ids, 0)?.unsqueeze(0)?;
        let hidden = self.stack.forward_cached(xs, &mut cache.0, offset)?;
        let last = hidden.narrow(1, hidden.dim(1)? - 1, 1)?.squeeze(1)?;
        last.contiguous()?
            .matmul(&self.embed.t()?)?
            .to_dtype(DType::F32)?
            .squeeze(0)?
            .to_vec1()
    }

    /// The logits after `prompt`, and after each of `tokens` that follow it.
    pub fn read(&self, prompt: &[u32], tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let mut cache = StackCache::new(self.layers, MAX_POSITIONS);
        let mut all = vec![self.logits(prompt, &mut cache)?];
        for token in tokens {
            all.push(self.logits(&[*token], &mut cache)?);
        }
        Ok(all)
    }

    /// The tokens that go on from `prompt`, and whether the model ended them itself.
    pub fn say(
        &self,
        prompt: &[u32],
        sampling: &OuteTtsSampling,
        seed: u64,
    ) -> anyhow::Result<(Vec<u32>, bool)> {
        anyhow::ensure!(
            prompt.len() < MAX_POSITIONS,
            "the voice and the text are {} tokens long, and OuteTTS reads and says {MAX_POSITIONS} at most",
            prompt.len()
        );
        let mut rng = Isaac64Rng::seed_from_u64(seed);
        let left = MAX_POSITIONS - prompt.len();
        let most = sampling.max_tokens.map_or(left, |most| most.min(left));
        let mut cache = StackCache::new(self.layers, MAX_POSITIONS);
        let mut seen = prompt.to_vec();
        seen.sort_unstable();
        seen.dedup();
        let mut said = Vec::new();
        for _ in 0..most {
            let last = said.last().map_or(prompt, std::slice::from_ref);
            let mut logits = self.logits(last, &mut cache)?;
            penalize(&mut logits, &seen, sampling.repetition_penalty);
            let (top_k, top_p) = (sampling.top_k, sampling.top_p);
            keep_likeliest(&mut logits, top_k);
            let token = sample_token(&logits, sampling.temperature, top_k, top_p, &mut rng);
            if token == self.end {
                return Ok((said, true));
            }
            if !seen.contains(&token) {
                seen.push(token);
            }
            said.push(token);
        }
        Ok((said, false))
    }

    /// The codec's codes among the tokens said.
    pub fn codes(&self, said: &[u32]) -> Vec<u32> {
        let code = |token: &u32| token.checked_sub(self.first_code);
        let known = |code: &u32| (*code as usize) < self.codec.codes();
        said.iter().filter_map(code).filter(known).collect()
    }

    pub fn generate(
        &self,
        text: &str,
        options: &SpeechOptions,
        sampling: &OuteTtsSampling,
        seed: u64,
    ) -> anyhow::Result<SpeechGenerationOutput> {
        self.validate(options)?;
        text::check(text)?;
        let voice = self.voice(options)?;
        let mut rng = Isaac64Rng::seed_from_u64(seed);
        let mut codes = Vec::new();
        for chunk in chunks(text) {
            if self.version.words(&chunk).is_empty() {
                continue;
            }
            let (said, ended) = self.say(&self.prompt(&chunk, voice)?, sampling, rng.random())?;
            if !ended {
                tracing::warn!("OuteTTS ran to its limit without ending `{chunk}`");
            }
            codes.extend(self.codes(&said));
        }
        anyhow::ensure!(!codes.is_empty(), "OuteTTS said nothing; try another seed");
        Ok(SpeechGenerationOutput {
            pcm: Arc::new(self.codec.decode(&codes)?),
            rate: SAMPLE_RATE,
            channels: 1,
            words: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_voice_says_its_text() -> anyhow::Result<()> {
        for (version, voices) in [(Version::V2, VOICES_2), (Version::V3, VOICES_3)] {
            for (name, voice) in serde_json::from_str::<BTreeMap<String, Voice>>(voices)? {
                let checked = voice.check(version, 4096);
                checked.map_err(|err| err.context(name))?;
            }
        }
        Ok(())
    }
}

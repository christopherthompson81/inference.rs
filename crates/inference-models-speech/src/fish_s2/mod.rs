//! Fish Audio S2 Pro (`fishaudio/s2-pro`): a language model says the first code of each frame, a small one the other nine,
//! and a causal codec speaks them at 44.1 kHz. A voice is cloned from a clip's own codes, read before the text. Written
//! from llama.cpp's implementation.

mod codec;
mod config;
pub mod gguf;
mod model;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use inference_audio::mel::resample;
use inference_nn::prompt_text::{PromptPiece, encode_prompt_pieces};
use inference_nn::utils::tokenizer::tokenizer_from_file;
use inference_quant::{GgufArchive, ShardedSafeTensors};
use inference_tensor::{DType, Device, Result};
use rand::{Rng, SeedableRng};
use rand_isaac::Isaac64Rng;
use tokenizers::Tokenizer;

pub use codec::{CodecWeights, Decoded, Decoder, Encoder, Frame, SAMPLE_RATE};
pub use config::{FishS2Config, FishS2Sampling, Layout, MODEL_TYPE};
pub use model::{Drawn, Part, Speaker, Thought};

use crate::utils::penalize;
use crate::{
    OptionUse, SpeechCapabilities, SpeechGenerationOutput, SpeechOptions, SpeechReference,
};

pub const CONFIG: &str = "config.json";
pub const TOKENIZER: &str = "tokenizer.json";
pub const CODEC: &str = "codec.pth";
pub const INDEX: &str = "model.safetensors.index.json";

const START: &str = "<|im_start|>";
const END: &str = "<|im_end|>";
const VOICE: &str = "<|voice|>";
const TASK: &str = "convert the provided text to speech reference to the following:\n\nText:\n";
const SPEAKER_TAG: &str = "<|speaker:";
const FIRST_SPEAKER: &str = "<|speaker:0|>";
const LONGEST_CLIP_SECONDS: usize = 30;
// frames looked back on for the penalty, and those whose repeats make the draw bolder
const PENALIZED: usize = 16;
const REPEATS: usize = 4;
// UTF-8 bytes a second of the slowest speech, and frames spared for what is written shorter than it is said
const SLOWEST_BYTES: usize = 3;
const SPARE_FRAMES: usize = 215;

/// Draws from 0 to 1.
pub type Uniform<'a> = &'a mut dyn FnMut() -> f64;

type HeardClip = (Arc<SpeechReference>, Vec<Frame>);

enum CodecSource {
    File(PathBuf),
    Gguf(Box<GgufArchive>),
}

pub struct FishS2 {
    speaker: Speaker,
    decoder: Decoder,
    codec: CodecSource,
    // the clip heard last, with its codes: a request often comes again with the same one
    heard: Mutex<Option<HeardClip>>,
    tokenizer: Tokenizer,
    cfg: FishS2Config,
    device: Device,
}

fn tagged(text: &str) -> String {
    if text.starts_with(SPEAKER_TAG) {
        text.to_string()
    } else {
        format!("{FIRST_SPEAKER}{text}")
    }
}

/// The first code of the next frame, or none at the end; `spoken` are those before it.
pub fn next_code(
    logits: &[f32],
    spoken: &[u32],
    sampling: &FishS2Sampling,
    uniform: Uniform,
) -> Option<u32> {
    let mut logits = logits.to_vec();
    let recent = |len: usize| {
        let mut codes = spoken[spoken.len().saturating_sub(len)..].to_vec();
        codes.sort_unstable();
        codes.dedup();
        codes
    };
    let seen = recent(PENALIZED)
        .iter()
        .map(|code| code + 1)
        .collect::<Vec<_>>();
    penalize(&mut logits, &seen, sampling.repetition_penalty);
    let repeats = spoken.len() >= REPEATS && recent(REPEATS).len() < REPEATS;
    let (temperature, top_p) = if repeats {
        (sampling.repeat_temperature, sampling.repeat_top_p)
    } else {
        (sampling.temperature, sampling.top_p)
    };

    let mut ranked = (0u32..).zip(logits).collect::<Vec<_>>();
    let by_likelihood = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1);
    let most = match sampling.top_k {
        _ if sampling.temperature <= 0.0 => 1,
        0 => ranked.len(),
        top_k => top_k.min(ranked.len()),
    };
    if most < ranked.len() {
        ranked.select_nth_unstable_by(most, by_likelihood);
        ranked.truncate(most);
    }
    ranked.sort_unstable_by(by_likelihood);
    let best = ranked[0].1;
    let mass = |temperature: f32| {
        let of = move |&(_, logit): &(u32, f32)| {
            (f64::from(logit - best) / f64::from(temperature)).exp()
        };
        ranked.iter().map(of).collect::<Vec<_>>()
    };
    // the one that crosses `top_p` is left out, before the temperature is applied
    let untempered = mass(1.0);
    let limit = f64::from(top_p) * untempered.iter().sum::<f64>();
    let mut sum = 0.0;
    let within = untempered.iter().take_while(|&&p| {
        sum += p;
        sum <= limit
    });
    let kept = within.count().max(1);
    let picked = if most == 1 {
        0
    } else {
        let tempered = &mass(temperature)[..kept];
        let mut draw = uniform() * tempered.iter().sum::<f64>();
        let at = tempered.iter().position(|p| {
            draw -= p;
            draw <= 0.0
        });
        at.unwrap_or(kept - 1)
    };
    ranked[picked].0.checked_sub(1)
}

impl FishS2 {
    /// A checkpoint's directory and the files of its weights.
    pub fn load(
        dir: &Path,
        weights: &[PathBuf],
        dtype: DType,
        device: &Device,
    ) -> anyhow::Result<Self> {
        let cfg = FishS2Config::from_json(&std::fs::read_to_string(dir.join(CONFIG))?)?;
        // SAFETY: the weights are read-only for the model's life; a file changed underneath it is undefined
        let vb = unsafe {
            ShardedSafeTensors::sharded(weights, dtype, device, None, Arc::new(|_| true))?
        };
        let codec = dir.join(CODEC);
        let decoder = Decoder::new(&CodecWeights::open(&codec, Decoder::reads, device)?)?;
        Self::new(
            cfg,
            Layout::Fish,
            &vb,
            (decoder, CodecSource::File(codec)),
            tokenizer_from_file(&dir.join(TOKENIZER))?,
            device,
        )
    }

    /// llama.cpp's pair.
    pub fn load_gguf(
        text: &Path,
        mmproj: &Path,
        dtype: DType,
        device: &Device,
    ) -> anyhow::Result<Self> {
        let read = gguf::read(text, mmproj, dtype, device)?;
        let decoder = Decoder::new(&gguf::decoder(&read.mmproj, device)?)?;
        Self::new(
            read.config,
            Layout::Llama,
            &read.weights,
            (decoder, CodecSource::Gguf(Box::new(read.mmproj))),
            read.tokenizer,
            device,
        )
    }

    fn new(
        cfg: FishS2Config,
        layout: Layout,
        vb: &inference_quant::ShardedVarBuilder,
        (decoder, codec): (Decoder, CodecSource),
        tokenizer: Tokenizer,
        device: &Device,
    ) -> anyhow::Result<Self> {
        let codebooks = cfg.audio_decoder_config.num_codebooks;
        anyhow::ensure!(
            decoder.codebooks() == codebooks,
            "the codec has {} codebooks and the model speaks {codebooks}",
            decoder.codebooks()
        );
        Ok(Self {
            speaker: Speaker::new(&cfg, layout, decoder.residual_codes()?, vb, device)?,
            decoder,
            codec,
            heard: Mutex::new(None),
            tokenizer,
            cfg,
            device: device.clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn config(&self) -> &FishS2Config {
        &self.cfg
    }

    pub fn speaker(&self) -> &Speaker {
        &self.speaker
    }

    pub fn decoder(&self) -> &Decoder {
        &self.decoder
    }

    /// The codec's other half, four times the size of the decoder and only for clips, so it is loaded when one is heard.
    pub fn encoder(&self) -> Result<Encoder> {
        let weights = match &self.codec {
            CodecSource::File(path) => CodecWeights::open(path, Encoder::reads, &self.device)?,
            CodecSource::Gguf(mmproj) => gguf::encoder(mmproj, &self.device)?,
        };
        Encoder::new(&weights)
    }

    /// What a request may ask of it.
    pub fn capabilities(&self) -> SpeechCapabilities {
        let clones = match &self.codec {
            CodecSource::File(_) => true,
            CodecSource::Gguf(mmproj) => gguf::hears(mmproj),
        };
        SpeechCapabilities {
            voice: OptionUse::Unused,
            voices: Vec::new(),
            default_voice: None,
            blends_voices: false,
            invents_voice: true,
            languages: Vec::new(),
            reference_audio: OptionUse::optional_if(clones),
            reference_text: OptionUse::optional_if(clones),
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
            "Fish Audio S2 speaks `input` text; it does not take `phonemes`"
        );
        anyhow::ensure!(
            options.language.is_none(),
            "Fish Audio S2 tells the language from the text; it does not take `language`"
        );
        anyhow::ensure!(
            options.instructions.is_none(),
            "Fish Audio S2 takes no `instructions`; say how to speak in the text, as in `[whisper] Come closer.`"
        );
        anyhow::ensure!(
            options.speed.is_none_or(|speed| speed == 1.0),
            "Fish Audio S2 does not take `speed`; ask for a pace in the text, as in `[speaking slowly]`"
        );
        if let Some(clip) = &options.reference {
            anyhow::ensure!(!clip.pcm.is_empty(), "the reference clip is empty");
            anyhow::ensure!(
                self.capabilities().reference_audio != OptionUse::Unused,
                "this mmproj was made without the codec's encoder and cannot clone a voice; convert it again"
            );
        }
        Ok(())
    }

    /// The frames of a clip's first half minute.
    pub fn heard(&self, clip: &Arc<SpeechReference>) -> anyhow::Result<Vec<Frame>> {
        let mut heard = self.heard.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((last, codes)) = heard.as_ref()
            && last == clip
        {
            return Ok(codes.clone());
        }
        let rate = u32::try_from(SAMPLE_RATE)?;
        let mut samples = resample(&clip.pcm, clip.sample_rate, rate)?.into_owned();
        if samples.len() > LONGEST_CLIP_SECONDS * SAMPLE_RATE {
            tracing::warn!("Fish Audio S2 hears the first {LONGEST_CLIP_SECONDS} s of the clip");
            samples.truncate(LONGEST_CLIP_SECONDS * SAMPLE_RATE);
        }
        let codes = self.encoder()?.encode(&samples)?;
        *heard = Some((clip.clone(), codes.clone()));
        Ok(codes)
    }

    // each piece alone, as the model was trained to read them
    fn ids(&self, pieces: &[PromptPiece]) -> anyhow::Result<Part> {
        let ids = pieces
            .iter()
            .map(|piece| encode_prompt_pieces(&self.tokenizer, std::slice::from_ref(piece)))
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(Part::Text(ids.concat()))
    }

    /// What the model reads before it speaks `text`: a clip's text and its frames first.
    pub fn prompt(
        &self,
        text: &str,
        clip: Option<(&str, Vec<Frame>)>,
    ) -> anyhow::Result<Vec<Part>> {
        use PromptPiece::{Engine, Text};
        let turn = |role: &str| format!("{START}{role}\n");
        let end = format!("{END}\n");
        let mut parts = Vec::with_capacity(3);
        if let Some((said, frames)) = clip {
            let said = said.trim();
            let said = if said.is_empty() {
                String::new()
            } else {
                tagged(said)
            };
            parts.push(self.ids(&[
                Engine(&turn("system")),
                Engine(TASK),
                Text(&said),
                Engine("\n\nSpeech:\n"),
            ])?);
            parts.push(Part::Speech(frames));
            parts.push(self.ids(&[Engine(&end)])?);
        }
        parts.push(self.ids(&[
            Engine(&turn("user")),
            Text(&tagged(text)),
            Engine(&end),
            Engine(&format!("{}{VOICE}", turn("assistant"))),
        ])?);
        Ok(parts)
    }

    /// The frames spoken after `parts`, at most `most`.
    pub fn spoken(
        &self,
        parts: &[Part],
        most: usize,
        sampling: &FishS2Sampling,
        uniform: Uniform,
    ) -> anyhow::Result<Vec<Frame>> {
        let read: usize = parts
            .iter()
            .map(|part| match part {
                Part::Text(ids) => ids.len(),
                Part::Speech(frames) => frames.len(),
            })
            .sum();
        let positions = self.cfg.text_config.max_seq_len;
        anyhow::ensure!(
            read < positions,
            "the text and the reference clip are too long: {read} of Fish Audio S2's {positions} positions"
        );
        let most = most.min(sampling.max_frames).min(positions - read);
        let mut cache = self.speaker.cache();
        let mut thought = self.speaker.read(parts, &mut cache)?;
        let mut first = Vec::new();
        let mut rest = Vec::new();
        while let Some(code) = next_code(&thought.logits, &first, sampling, &mut *uniform) {
            if first.len() == most {
                tracing::warn!("Fish Audio S2 ran to its length limit without ending the speech");
                break;
            }
            let drawn = self.speaker.draw(&thought.hidden, code)?;
            first.push(code);
            rest.push(drawn.rest);
            if first.len() < most {
                thought = self.speaker.follow(drawn.row, &mut cache)?;
            }
        }
        if first.is_empty() {
            return Ok(Vec::new());
        }
        let rest = inference_tensor::Tensor::stack(&rest, 0)?.to_vec2::<u32>()?;
        let frames = first.into_iter().zip(rest);
        Ok(frames
            .map(|(code, rest)| [vec![code], rest].concat())
            .collect())
    }

    /// Speaks `text`, with `uniform` for each draw.
    pub fn speak(
        &self,
        text: &str,
        options: &SpeechOptions,
        sampling: &FishS2Sampling,
        uniform: Uniform,
    ) -> anyhow::Result<Vec<f32>> {
        self.validate(options)?;
        anyhow::ensure!(sampling.max_frames > 0, "no frames were asked for");
        let text = text.trim();
        anyhow::ensure!(!text.is_empty(), "there is no text to speak");
        let clip = options
            .reference
            .as_ref()
            .map(|clip| anyhow::Ok((clip.text.as_deref().unwrap_or_default(), self.heard(clip)?)))
            .transpose()?;
        let parts = self.prompt(text, clip)?;
        let most = text.len() * SAMPLE_RATE / (self.decoder.hop * SLOWEST_BYTES) + SPARE_FRAMES;
        let frames = self.spoken(&parts, most, sampling, uniform)?;
        Ok(self.decoder.decode(&frames)?)
    }

    pub fn generate(
        &self,
        text: &str,
        options: &SpeechOptions,
        sampling: &FishS2Sampling,
        seed: u64,
    ) -> anyhow::Result<SpeechGenerationOutput> {
        let mut rng = Isaac64Rng::seed_from_u64(seed);
        let samples = self.speak(text, options, sampling, &mut || rng.random())?;
        Ok(SpeechGenerationOutput {
            pcm: Arc::new(samples),
            rate: SAMPLE_RATE,
            channels: 1,
            words: None,
        })
    }
}

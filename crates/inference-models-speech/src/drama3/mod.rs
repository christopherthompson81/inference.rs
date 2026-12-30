//! Fish Audio Drama 3 (`fishaudio/drama-3`): a mixture-of-experts language model says the first code of each frame, a tower
//! of thirteen layers over everything it was thinking the other nine, and Fish Audio S2's codec speaks them. Loaded from
//! llama.cpp's GGUFs, and written from llama.cpp's implementation.

pub mod gguf;
mod model;
mod sampling;

use std::sync::Arc;

use inference_nn::model::BackboneReader;
use inference_nn::prompt_text::{PromptPiece, encode_prompt_pieces};
use inference_tensor::Device;
use rand::{Rng, SeedableRng};
use rand_isaac::Isaac64Rng;
use tokenizers::Tokenizer;

pub use model::{Drama3Config, Part, Speaker, Thought, Told};
pub use sampling::{Drama3Sampling, next_code};

use crate::fish_s2::{Decoder, Ear, Encoder, Frame, SAMPLE_RATE, Uniform};
use crate::{
    OptionUse, SpeechCapabilities, SpeechGenerationOutput, SpeechOptions, SpeechReference,
};

const MODEL_TYPE: &str = "fish_omni";
const START: &str = "<|im_start|>";
const END: &str = "<|im_end|>";
const VOICE: &str = "<|voice|>";
const FIRST_SEMANTIC: &str = "<|semantic:0|>";
const TASK: &str = "convert the provided text to speech";
const REFERRED_TASK: &str = "convert the provided text to speech reference to the following:";
const SPEAKER_TAG: &str = "<|speaker:";
const TAG_END: &str = "|>";
const FIRST_SPEAKER: &str = "<|speaker:0|>";
// UTF-8 bytes a second of the slowest speech, and frames spared for what is written shorter than it is said
const SLOWEST_BYTES: usize = 3;
const SPARE_FRAMES: usize = 215;

/// Draws from 0 to 1.
pub struct Draws<'a> {
    /// For the first code of a frame.
    pub first: Uniform<'a>,
    /// For the others.
    pub rest: Uniform<'a>,
}

pub struct Drama3 {
    speaker: Speaker,
    decoder: Decoder,
    ear: Ear,
    tokenizer: Tokenizer,
    end: u32,
}

// where the first speaker's tag at or after `from` begins and ends
fn speaker_tag(text: &str, from: usize) -> Option<(usize, usize)> {
    text[from..].match_indices(SPEAKER_TAG).find_map(|(at, _)| {
        let number = from + at + SPEAKER_TAG.len();
        let digits = text[number..]
            .bytes()
            .take_while(u8::is_ascii_digit)
            .count();
        let end = number + digits;
        (digits > 0 && text[end..].starts_with(TAG_END)).then(|| (from + at, end + TAG_END.len()))
    })
}

// a text that says who speaks it, `speaker` when it does not itself, and who that is
fn tagged<'a>(text: &'a str, speaker: &'a str) -> (String, &'a str) {
    let text = text.trim_start();
    match speaker_tag(text, 0) {
        Some((0, end)) => (text.to_string(), &text[..end]),
        _ => (format!("{speaker} {text}"), speaker),
    }
}

// a user's words, in which a speaker's tag is the one control token
fn spoken_pieces(text: &str) -> Vec<PromptPiece<'_>> {
    let mut pieces = Vec::new();
    let mut read = 0;
    while let Some((start, end)) = speaker_tag(text, read) {
        pieces.push(PromptPiece::Text(&text[read..start]));
        pieces.push(PromptPiece::Engine(&text[start..end]));
        read = end;
    }
    pieces.push(PromptPiece::Text(&text[read..]));
    pieces
}

impl Drama3 {
    /// `parts` are the mmproj's and `backbone` the language model beside it.
    pub fn new(
        backbone: BackboneReader,
        tokenizer: Tokenizer,
        parts: gguf::Parts,
        device: &Device,
    ) -> anyhow::Result<Self> {
        let id = |token: &str| {
            tokenizer
                .token_to_id(token)
                .ok_or_else(|| anyhow::anyhow!("the tokenizer has no `{token}`"))
        };
        let gguf::Parts {
            tower,
            decoder,
            mmproj,
        } = parts;
        let codebooks = tower.config().codebooks;
        anyhow::ensure!(
            decoder.codebooks() == codebooks,
            "the codec has {} codebooks and the model speaks {codebooks}",
            decoder.codebooks()
        );
        let end = id(END)?;
        Ok(Self {
            speaker: Speaker::new(backbone, tower, id(FIRST_SEMANTIC)?, end)?,
            decoder,
            ear: Ear::of_gguf(mmproj, device),
            tokenizer,
            end,
        })
    }

    pub fn device(&self) -> &Device {
        self.speaker.device()
    }

    pub fn speaker(&self) -> &Speaker {
        &self.speaker
    }

    pub fn decoder(&self) -> &Decoder {
        &self.decoder
    }

    pub fn encoder(&self) -> inference_tensor::Result<Encoder> {
        self.ear.encoder()
    }

    /// The token that ends the speech.
    pub fn end(&self) -> u32 {
        self.end
    }

    /// What a request may ask of it.
    pub fn capabilities(&self) -> SpeechCapabilities {
        let clones = self.ear.hears();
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
            "Drama 3 speaks `input` text; it does not take `phonemes`"
        );
        anyhow::ensure!(
            options.language.is_none(),
            "Drama 3 tells the language from the text; it does not take `language`"
        );
        anyhow::ensure!(
            options.instructions.is_none(),
            "Drama 3 takes no `instructions`; say how to speak in the text, as in `[whisper] Come closer.`"
        );
        anyhow::ensure!(
            options.speed.is_none_or(|speed| speed == 1.0),
            "Drama 3 does not take `speed`; ask for a pace in the text, as in `[speaking slowly]`"
        );
        match &options.reference {
            Some(clip) => self.ear.check(clip),
            None => Ok(()),
        }
    }

    /// The frames of a clip's first half minute.
    pub fn heard(&self, clip: &Arc<SpeechReference>) -> anyhow::Result<Vec<Frame>> {
        self.ear.heard(clip)
    }

    /// What the model reads before it speaks `text`: a clip's text and its frames first.
    pub fn prompt(
        &self,
        text: &str,
        clip: Option<(&str, Vec<Frame>)>,
    ) -> anyhow::Result<Vec<Part>> {
        use PromptPiece::Engine;
        let turn = |role: &str| format!("{START}{role}\n");
        let (system, user) = (turn("system"), turn("user"));
        let answer = format!("{}{VOICE}", turn("assistant"));
        let end = format!("{END}\n");
        // each segment alone, as the model was trained to read them
        let ids = |segments: &[Vec<PromptPiece>]| -> anyhow::Result<Part> {
            let ids = segments
                .iter()
                .map(|segment| encode_prompt_pieces(&self.tokenizer, segment))
                .collect::<anyhow::Result<Vec<_>>>()?;
            Ok(Part::Text(ids.concat()))
        };
        let Some((said, frames)) = clip else {
            let (text, _) = tagged(text, FIRST_SPEAKER);
            return Ok(vec![ids(&[
                vec![Engine(&system)],
                vec![Engine(TASK)],
                vec![Engine(&end)],
                vec![Engine(&user)],
                spoken_pieces(&text),
                vec![Engine(&end)],
                vec![Engine(&answer)],
            ])?]);
        };
        let (said, speaker) = tagged(said, FIRST_SPEAKER);
        let (text, _) = tagged(text, speaker);
        let reference = [
            vec![Engine("\n\n[Reference 1]\nText: ")],
            spoken_pieces(&said),
            vec![Engine("\nSpeech: ")],
        ];
        Ok(vec![
            ids(&[
                vec![Engine(&system)],
                vec![Engine(REFERRED_TASK)],
                reference.concat(),
            ])?,
            Part::Speech(frames),
            ids(&[
                vec![Engine(&end)],
                vec![Engine(&user)],
                spoken_pieces(&text),
                vec![Engine(&end)],
                vec![Engine(&answer)],
            ])?,
        ])
    }

    /// The frames spoken after `parts`, at most `most`.
    pub fn spoken(
        &self,
        parts: &[Part],
        most: usize,
        sampling: &Drama3Sampling,
        draws: &mut Draws,
    ) -> anyhow::Result<Vec<Frame>> {
        let read: usize = parts.iter().map(Part::len).sum();
        let positions = self.speaker.positions();
        anyhow::ensure!(
            read < positions,
            "the text and the reference clip are too long: {read} of Drama 3's {positions} positions"
        );
        let most = most.min(sampling.max_frames).min(positions - read);
        let mut talk = self.speaker.start(parts)?;
        let mut frames: Vec<Frame> = Vec::new();
        let mut first = Vec::new();
        while let Some(code) =
            next_code(&talk.thought().logits, &first, sampling, &mut *draws.first)
        {
            if frames.len() == most {
                tracing::warn!("Drama 3 ran to its length limit without ending the speech");
                break;
            }
            first.push(code);
            let frame = talk.tell(code, &mut |logits| sampling.rest(logits, &mut *draws.rest))?;
            frames.push(frame);
            if frames.len() < most {
                talk.follow()?;
            }
        }
        Ok(frames)
    }

    /// Speaks `text`, with a uniform draw for each code.
    pub fn speak(
        &self,
        text: &str,
        options: &SpeechOptions,
        sampling: &Drama3Sampling,
        draws: &mut Draws,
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
        let frames = self.spoken(&parts, most, sampling, draws)?;
        self.sound(&frames)
    }

    /// The samples of `frames`; the model has more codes than the codec, which takes its last for those past it.
    pub fn sound(&self, frames: &[Frame]) -> anyhow::Result<Vec<f32>> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let last = u32::try_from(self.decoder.residual_codes()?)? - 1;
        let known = |frame: &Frame| {
            let codes = frame.iter().enumerate();
            codes
                .map(|(g, &code)| if g == 0 { code } else { code.min(last) })
                .collect()
        };
        Ok(self
            .decoder
            .decode(&frames.iter().map(known).collect::<Vec<Frame>>())?)
    }

    pub fn generate(
        &self,
        text: &str,
        options: &SpeechOptions,
        sampling: &Drama3Sampling,
        seed: u64,
    ) -> anyhow::Result<SpeechGenerationOutput> {
        let mut first = Isaac64Rng::seed_from_u64(seed);
        let mut rest = Isaac64Rng::from_rng(&mut first);
        let mut draws = Draws {
            first: &mut || first.random(),
            rest: &mut || rest.random(),
        };
        let samples = self.speak(text, options, sampling, &mut draws)?;
        Ok(SpeechGenerationOutput {
            pcm: Arc::new(samples),
            rate: SAMPLE_RATE,
            channels: 1,
            words: None,
        })
    }
}

/// Whether `config` is the published model's, which shares its class with Fish Audio's Realtime.
pub fn is_config(config: &str) -> bool {
    let config = serde_json::from_str::<serde_json::Value>(config).unwrap_or_default();
    config["model_type"] == MODEL_TYPE && config["audio_decoder_config"].is_object()
}

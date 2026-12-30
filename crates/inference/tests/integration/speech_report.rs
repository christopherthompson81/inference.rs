//! What a speech model's card says it takes, held against what the model does: each speech model's engine test calls this
//! on its tiny checkpoint.

use base64::{Engine as _, prelude::BASE64_STANDARD};
use inference::{AudioInput, Model, SpeechCapabilities, SpeechGenerationRequest, SpeechOptionUse};

use crate::audio_clips::wav;

const CLIP: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../examples/assets/sample_speech.wav"
);
// as much as the one that asks for most needs
const CLIP_MILLISECONDS: usize = 6000;
const CLIP_TEXT: &str = "Hello there.";
const INSTRUCTIONS: &str = "slowly";
const NOBODY: &str = "nobody";
const NOWHERE: &str = "Klingon";
const FASTER: f32 = 1.5;
// a list of names is tried this far
const TRIED: usize = 3;

/// The first milliseconds of the clip, as a request has it.
pub fn clip_of(milliseconds: usize) -> anyhow::Result<String> {
    let mut clip = AudioInput::from_bytes(&std::fs::read(CLIP)?)?;
    clip.samples
        .truncate(clip.sample_rate as usize * milliseconds / 1000);
    Ok(BASE64_STANDARD.encode(wav(&clip)))
}

struct Asked<'a> {
    model: &'a Model,
    /// The least the model speaks from.
    least: SpeechGenerationRequest,
    spoken: Vec<u8>,
}

impl Asked<'_> {
    async fn speaks(&self, what: &str, request: SpeechGenerationRequest) -> anyhow::Result<bool> {
        let said = self.model.generate_speech(request).await;
        let said = said.map_err(|err| anyhow::anyhow!("{what}: {err}"))?;
        anyhow::ensure!(!said.bytes.is_empty(), "{what}: no audio");
        Ok(said.bytes != self.spoken)
    }

    async fn refuses(&self, what: &str, request: SpeechGenerationRequest) -> anyhow::Result<()> {
        let said = self.model.generate_speech(request).await;
        anyhow::ensure!(said.is_err(), "{what} was not refused");
        Ok(())
    }

    async fn ignores(&self, what: &str, request: SpeechGenerationRequest) -> anyhow::Result<()> {
        if let Ok(said) = self.model.generate_speech(request).await {
            anyhow::ensure!(said.bytes == self.spoken, "{what} changed the speech");
        }
        Ok(())
    }
}

/// Asks `model` for every option its card reports: one it takes speaks, one it needs is missed, and one it does not take
/// is refused or changes nothing. `plain` gives the text and the seed.
pub async fn keeps_its_word(
    model: &Model,
    plain: SpeechGenerationRequest,
) -> anyhow::Result<SpeechCapabilities> {
    keeps_its_word_after(model, plain, clip_of(CLIP_MILLISECONDS)?).await
}

/// `keeps_its_word` with a `clip` of its own, for a model that needs a short one.
pub async fn keeps_its_word_after(
    model: &Model,
    plain: SpeechGenerationRequest,
    clip: String,
) -> anyhow::Result<SpeechCapabilities> {
    use SpeechOptionUse::{Optional, Required, Unused};
    let cards = model.models()?.data;
    let takes = cards.into_iter().find_map(|card| card.speech);
    let takes = takes.ok_or_else(|| anyhow::anyhow!("no card says what the model takes"))?;
    let words = (takes.reference_text == Required).then(|| CLIP_TEXT.to_string());
    let instructions = takes.instruction_tags.first().cloned();
    let instructions = instructions.unwrap_or_else(|| INSTRUCTIONS.to_string());
    let needs = |taken| taken == Required;
    let least = SpeechGenerationRequest {
        voice: needs(takes.voice).then(|| takes.voices[0].clone()),
        reference_audio: needs(takes.reference_audio).then(|| clip.clone()),
        reference_text: words.clone().filter(|_| needs(takes.reference_audio)),
        instructions: needs(takes.instructions).then(|| instructions.clone()),
        language: None,
        speed: None,
        ..plain
    };
    let spoken = model.generate_speech(least.clone()).await;
    let spoken = spoken.map_err(|err| anyhow::anyhow!("the least: {err}"))?;
    let spoken = spoken.bytes;
    let asked = Asked {
        model,
        least,
        spoken,
    };
    let least = || asked.least.clone();

    let voiced = |voice: &str| SpeechGenerationRequest {
        voice: Some(voice.to_string()),
        ..least()
    };
    assert_eq!(takes.voice == Unused, takes.voices.is_empty());
    if takes.voice == Unused {
        asked.ignores("a voice", voiced(NOBODY)).await?;
    } else {
        for voice in takes.voices.iter().take(TRIED) {
            asked.speaks(voice, voiced(voice)).await?;
        }
        asked.refuses("an unknown voice", voiced(NOBODY)).await?;
    }
    if takes.voice == Required {
        let voiceless = SpeechGenerationRequest {
            voice: None,
            ..least()
        };
        asked.refuses("no voice", voiceless).await?;
    }
    if let Some(voice) = &takes.default_voice {
        let changed = asked.speaks("the default voice", voiced(voice)).await?;
        anyhow::ensure!(!changed, "`{voice}` is not the voice of a request without");
    }
    if let [first, second, ..] = &takes.voices[..] {
        let both = voiced(&format!("{first},{second}"));
        match takes.blends_voices {
            true => anyhow::ensure!(asked.speaks("a blend", both).await?),
            false => asked.refuses("a blend", both).await?,
        }
    }

    let in_language = |language: &str| SpeechGenerationRequest {
        language: Some(language.to_string()),
        ..least()
    };
    for language in takes.languages.iter().take(TRIED) {
        asked.speaks(language, in_language(language)).await?;
    }
    match takes.languages.is_empty() {
        true => asked.ignores("a language", in_language(NOWHERE)).await?,
        false => {
            let asked_for = in_language(NOWHERE);
            asked.refuses("an unknown language", asked_for).await?;
        }
    }

    let cloned = |text: Option<&str>| SpeechGenerationRequest {
        reference_audio: Some(clip.clone()),
        reference_text: text.map(str::to_string),
        ..least()
    };
    match takes.reference_audio {
        Unused => {
            asked.ignores("a clip", cloned(Some(CLIP_TEXT))).await?;
        }
        Optional => {
            let changed = asked.speaks("a clip", cloned(words.as_deref())).await?;
            anyhow::ensure!(changed, "the clip's voice was not heard");
        }
        Required => {
            let voiceless = SpeechGenerationRequest {
                reference_audio: None,
                reference_text: None,
                ..least()
            };
            asked.refuses("no clip", voiceless).await?;
        }
    }
    if takes.reference_audio != Unused {
        // the words count against the clip alone, not against the voice of a request without one
        let wordless = model.generate_speech(cloned(None)).await;
        let worded = model.generate_speech(cloned(Some(CLIP_TEXT))).await;
        match takes.reference_text {
            Unused => {
                let wordless = wordless?;
                let same = worded.is_ok_and(|said| said.bytes == wordless.bytes);
                anyhow::ensure!(same, "the clip's words changed the speech");
            }
            Optional => {
                let read = worded?.bytes != wordless?.bytes;
                anyhow::ensure!(read, "the clip's words were not read");
            }
            Required => {
                worded?;
                anyhow::ensure!(wordless.is_err(), "the clip's words were not missed");
            }
        }
    }

    let instructed = |instructions: Option<&str>| SpeechGenerationRequest {
        instructions: instructions.map(str::to_string),
        ..least()
    };
    match takes.instructions {
        Unused => {
            let asked_for = instructed(Some(INSTRUCTIONS));
            asked.ignores("instructions", asked_for).await?;
        }
        Optional => {
            let asked_for = instructed(Some(&instructions));
            let changed = asked.speaks("instructions", asked_for).await?;
            anyhow::ensure!(changed, "the instructions were not read");
        }
        Required => asked.refuses("no instructions", instructed(None)).await?,
    }
    if !takes.instruction_tags.is_empty() {
        let untagged = instructed(Some(INSTRUCTIONS));
        asked.refuses("an unknown tag", untagged).await?;
    }

    let faster = SpeechGenerationRequest {
        speed: Some(FASTER),
        ..least()
    };
    match takes.speed {
        true => anyhow::ensure!(asked.speaks("a speed", faster).await?),
        false => asked.ignores("a speed", faster).await?,
    }
    let reseeded = SpeechGenerationRequest {
        seed: Some(asked.least.seed.unwrap_or_default() + 1),
        ..least()
    };
    match takes.seed {
        true => _ = asked.speaks("a seed", reseeded).await?,
        false => asked.ignores("a seed", reseeded).await?,
    }
    Ok(takes)
}

//! One part of a chat message's or an embedding item's content, read from its JSON.

use std::collections::HashMap;

use anyhow::{Context, Result};
use either::Either;

use crate::{input_files::InputFileSpec, openai::MessageInnerContent};

// OpenAI requires an `input_audio` part's `format`; one without it is read as WAV
const DEFAULT_INPUT_AUDIO_FORMAT: &str = "wav";

/// A content part, its media still named by URL.
pub(crate) enum ContentPart {
    Text(String),
    Image(String),
    Audio(String),
    Video(String),
    File(InputFileSpec),
}

impl ContentPart {
    pub(crate) fn parse(part: &HashMap<String, MessageInnerContent>) -> Result<Self> {
        let kind = part.get("type").and_then(|kind| kind.as_ref().left());
        match kind.map(String::as_str) {
            Some("text") => {
                let text = part
                    .get("text")
                    .context("Text sub-content must have `text` key.")?;
                let text = text.as_ref().left();
                let text = text.context("Text sub-content `text` key must be a string.")?;
                Ok(Self::Text(text.clone()))
            }
            Some("image_url") => Ok(Self::Image(url(part, "Image", "image_url")?)),
            Some("audio_url") => Ok(Self::Audio(url(part, "Audio", "audio_url")?)),
            Some("video_url") => Ok(Self::Video(url(part, "Video", "video_url")?)),
            // OpenAI's form: base64 data and its format, read as a data URL
            Some("input_audio") => {
                let audio = object(part, "Audio", "input_audio")?;
                let data = field(audio, "Audio", "input_audio", "data")?;
                let format = audio
                    .get("format")
                    .map_or(DEFAULT_INPUT_AUDIO_FORMAT, String::as_str);
                Ok(Self::Audio(format!("data:audio/{format};base64,{data}")))
            }
            Some("file") => {
                let file = object(part, "File", "file")?;
                Ok(Self::File(InputFileSpec {
                    file_id: file.get("file_id").cloned(),
                    file_data: file.get("file_data").cloned(),
                    file_url: file.get("file_url").cloned(),
                    filename: file.get("filename").cloned(),
                }))
            }
            _ => anyhow::bail!(
                "Expected array content sub-content to be one of `text`, `image_url`, `audio_url`, `input_audio`, `video_url`, or `file`."
            ),
        }
    }
}

fn object<'a>(
    part: &'a HashMap<String, MessageInnerContent>,
    kind: &str,
    key: &str,
) -> Result<&'a HashMap<String, String>> {
    let value = part
        .get(key)
        .with_context(|| format!("{kind} sub-content must have `{key}` key."))?;
    match &**value {
        Either::Right(object) => Ok(object),
        Either::Left(_) => anyhow::bail!("{kind} sub-content `{key}` key must be an object."),
    }
}

fn field<'a>(
    object: &'a HashMap<String, String>,
    kind: &str,
    key: &str,
    name: &str,
) -> Result<&'a String> {
    object
        .get(name)
        .with_context(|| format!("{kind} sub-content `{key}` object must have a `{name}` key."))
}

fn url(part: &HashMap<String, MessageInnerContent>, kind: &str, key: &str) -> Result<String> {
    Ok(field(object(part, kind, key)?, kind, key, "url")?.clone())
}

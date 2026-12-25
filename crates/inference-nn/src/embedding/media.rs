//! Items of an embedding request that hold images or audio beside their text.

use anyhow::Result;
use image::DynamicImage;
use inference_audio::AudioInput;
use inference_tensor::Tensor;
use tokenizers::{Encoding, Token, Tokenizer};

/// One part of an item, which its model reads in the order given.
#[derive(Clone, Debug)]
pub enum EmbeddingPart {
    Text(String),
    Image(DynamicImage),
    Audio(AudioInput),
}

/// What a model's tower reads. On the host: a request can be dropped off the engine thread, where a device free fails.
#[derive(Clone, Debug)]
pub enum MediaInput {
    /// `[1, 3, height, width]`
    Image(Tensor),
    /// `[1, frames, mels]`, and `[1, frames]` that is 1 for padding.
    Audio { mel: Tensor, padding: Tensor },
}

/// A tower's input and the tokens its features replace.
#[derive(Clone, Debug)]
pub struct PlacedMedia {
    pub start: usize,
    pub tokens: usize,
    pub input: MediaInput,
}

/// A part as the prompt spells it: `open`, `tokens` times `soft`, `close`.
pub struct PreparedMedia {
    pub open: u32,
    pub soft: u32,
    pub close: u32,
    pub tokens: usize,
    pub input: MediaInput,
}

/// How a model turns images and audio into tokens and tower inputs.
pub trait EmbeddingMediaProcessor: Send + Sync {
    fn reads_images(&self) -> bool;
    fn reads_audio(&self) -> bool;
    fn image(&self, image: &DynamicImage) -> Result<PreparedMedia>;
    fn audio(&self, audio: &AudioInput) -> Result<PreparedMedia>;
}

/// An item's tokens, with the tokenizer's own around them, and its media where their features go.
pub fn encode_parts(
    processor: &dyn EmbeddingMediaProcessor,
    tokenizer: &Tokenizer,
    parts: &[EmbeddingPart],
) -> Result<(Vec<u32>, Vec<PlacedMedia>)> {
    let mut pieces = Vec::new();
    let mut media = Vec::new();
    let mut len = 0;
    let mut text = String::new();
    let mut push = |piece: Encoding| {
        len += piece.len();
        pieces.push(piece);
        len
    };
    let encode = |text: &mut String| {
        tokenizer
            .encode(std::mem::take(text), false)
            .map_err(anyhow::Error::msg)
    };
    for part in parts {
        let prepared = match part {
            // neighbouring texts are one text to the tokenizer
            EmbeddingPart::Text(more) => {
                text.push_str(more);
                continue;
            }
            EmbeddingPart::Image(image) => processor.image(image)?,
            EmbeddingPart::Audio(audio) => processor.audio(audio)?,
        };
        let before = push(encode(&mut text)?);
        let ids = std::iter::once(prepared.open)
            .chain(std::iter::repeat_n(prepared.soft, prepared.tokens))
            .chain(std::iter::once(prepared.close));
        let tokens = ids
            .map(|id| Token::new(id, String::new(), (0, 0)))
            .collect();
        push(Encoding::from_tokens(tokens, 0));
        media.push(PlacedMedia {
            start: before + 1,
            tokens: prepared.tokens,
            input: prepared.input,
        });
    }
    push(encode(&mut text)?);
    let encoding = tokenizer
        .post_process(Encoding::merge(pieces, false), None, true)
        .map_err(anyhow::Error::msg)?;
    let added = encoding
        .get_special_tokens_mask()
        .iter()
        .take_while(|&&special| special == 1)
        .count();
    for placed in &mut media {
        placed.start += added;
    }
    Ok((encoding.get_ids().to_vec(), media))
}

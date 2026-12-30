//! audio.cpp's conversions of Chatterbox. Its Chatterbox keeps the published names; its Turbo has names of its own, the
//! vocoder's weight norms folded, and nothing that hears a clip.

use std::path::Path;

use inference_tensor::nn::VarBuilder;
use inference_tensor::{DType, Result};
use tokenizers::Tokenizer;

use super::{ENGLISH_T3, Heard, MULTILINGUAL_T3, Voice};
use crate::bpe::{self, BpeFiles};

pub const FAMILY: &str = "chatterbox";
pub const TURBO_FAMILY: &str = "chatterbox_turbo";
/// The sources that hold a T3, and the published file each is made from.
pub const T3S: [(&str, &str); 3] = [
    ("t3_english", ENGLISH_T3),
    ("t3_multilingual_v2", MULTILINGUAL_T3),
    ("t3_multilingual_v3", "t3_mtl23ls_v3.safetensors"),
];
pub const S3GEN: &str = "s3gen";
pub const VOICE_ENCODER: &str = "voice_encoder";
pub const TURBO_T3: &str = "t3";
pub const TURBO_VOICE: &str = "conds";
/// What the built-in voice's T3 hears and its S3Gen continues, among the integers of [`TURBO_VOICE`].
pub const TURBO_PROMPT: &str = "conds/t3.speech_prompt_tokens";
pub const TURBO_TOKENS: &str = "conds/gen.prompt_token";
const TURBO_VOCAB: &str = "chatterbox_turbo_vocab.json";
const TURBO_MERGES: &str = "chatterbox_turbo_merges.txt";
const TURBO_TAGS: &str = "chatterbox_turbo_special_tokens.json";
const END_OF_TEXT: &str = "<|endoftext|>";
const LAYER: &str = "blk.";
const LAYER_NAMES: [(&str, &str); 6] = [
    ("attn_norm", "ln_1"),
    ("attn_qkv", "attn.c_attn"),
    ("attn_output", "attn.c_proj"),
    ("ffn_norm", "ln_2"),
    ("ffn_fc", "mlp.c_fc"),
    ("ffn_proj", "mlp.c_proj"),
];
const T3_NAMES: [(&str, &str); 3] = [
    ("output_norm", "tfmr.ln_f"),
    ("wpe", "tfmr.wpe"),
    ("cond.spkr_enc", "cond_enc.spkr_enc"),
];

/// The published name of a tensor of Turbo's T3. Its matrices are stored `[out, in]`, not as a `Conv1D`'s.
pub fn turbo_t3_name(name: &str) -> String {
    let renamed = |names: &[(&str, &str)], name: &str| {
        let (module, kind) = name.rsplit_once('.')?;
        let (_, published) = names.iter().find(|(theirs, _)| *theirs == module)?;
        Some(format!("{published}.{kind}"))
    };
    let layer = name.strip_prefix(LAYER).and_then(|rest| {
        let (i, rest) = rest.split_once('.')?;
        Some(format!("tfmr.h.{i}.{}", renamed(&LAYER_NAMES, rest)?))
    });
    layer
        .or_else(|| renamed(&T3_NAMES, name))
        .unwrap_or_else(|| name.to_string())
}

/// The published name of a tensor of Turbo's S3Gen.
pub fn turbo_s3gen_name(name: &str) -> String {
    match name.strip_prefix("v.") {
        Some(rest) => format!("mel2wav.{rest}"),
        None => name.to_string(),
    }
}

/// Turbo's built-in voice from the tensors of [`TURBO_VOICE`] and its two lists of tokens.
pub fn turbo_voice(vb: &VarBuilder, prompt: Vec<u32>, tokens: Vec<u32>) -> Result<Voice> {
    let floats = |name| vb.get_unchecked_dtype(name, DType::F32);
    Ok(Voice {
        heard: Heard::Clip {
            speaker: floats("t3.speaker_emb")?.unsqueeze(0)?,
            prompt,
        },
        tokens,
        mel: floats("gen.prompt_feat")?,
        xvector: floats("gen.embedding")?.unsqueeze(0)?,
    })
}

#[derive(inference_json::FromJson)]
struct Tag {
    token: String,
    id: u32,
}

/// Turbo's tokenizer from the package's embedded files.
pub fn turbo_tokenizer(dir: &Path) -> anyhow::Result<Tokenizer> {
    let vocab = bpe::read_vocab(&dir.join(TURBO_VOCAB))?;
    let tags: Vec<Tag> = serde_json::from_str(&std::fs::read_to_string(dir.join(TURBO_TAGS))?)?;
    let end = vocab
        .get(END_OF_TEXT)
        .map(|&id| (id, END_OF_TEXT.to_string(), true));
    let tags = tags.into_iter().map(|tag| (tag.id, tag.token, false));
    BpeFiles {
        added: end.into_iter().chain(tags).collect(),
        merges: bpe::read_merges(&dir.join(TURBO_MERGES))?,
        vocab,
    }
    .tokenizer()
}

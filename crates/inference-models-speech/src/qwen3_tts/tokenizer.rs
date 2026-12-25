//! Qwen2's byte-level BPE from `vocab.json` and `merges.txt`, as Qwen3-TTS ships it (no `tokenizer.json`).

use inference_nn::utils::tokenizer::tokenizer_from_file;
use std::path::Path;

use tokenizers::normalizers::unicode::NFC;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{PreTokenizerWrapper, SplitDelimiterBehavior, Tokenizer};

use crate::bpe::BpeFiles;

// Qwen2's pre-tokenizer split, from its tokenizer.json
const QWEN2_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// The tokenizer in `dir`: its `tokenizer.json` when present, else built from the BPE files and the added tokens.
pub fn load(dir: &Path) -> anyhow::Result<Tokenizer> {
    let json = dir.join("tokenizer.json");
    if json.exists() {
        return tokenizer_from_file(&json);
    }
    bpe(BpeFiles::read(dir)?)
}

/// Qwen2's splits and normalizer around `files`.
pub fn bpe(files: BpeFiles) -> anyhow::Result<Tokenizer> {
    let mut tokenizer = files.tokenizer()?;
    tokenizer
        .with_normalizer(Some(NFC))
        .map_err(anyhow::Error::msg)?;
    let split = Split::new(
        SplitPattern::Regex(QWEN2_SPLIT.to_string()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(anyhow::Error::msg)?;
    tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![
        PreTokenizerWrapper::Split(split),
        PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, false, false)),
    ])));
    Ok(tokenizer)
}

//! Mistral's `tekken.json`: byte-level BPE tokens by rank, their ids following those of the special tokens.

use std::path::Path;

use anyhow::{Context, Result};

use crate::hf_convert::vocab::decode_base64;

pub const TEKKEN_FILE: &str = "tekken.json";
// mistral_common's `DEPRECATED_SPECIAL_TOKENS`, for files up to v7 that list none
const UNLISTED_SPECIALS: [&str; 20] = [
    "<unk>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[IMG]",
    "<pad>",
    "[IMG_BREAK]",
    "[IMG_END]",
    "[PREFIX]",
    "[MIDDLE]",
    "[SUFFIX]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[TOOL_CONTENT]",
];

#[derive(inference_json::FromJson)]
struct FileToken {
    rank: usize,
    token_bytes: String,
}

#[derive(inference_json::FromJson)]
struct FileSpecial {
    rank: usize,
    token_str: String,
}

#[derive(inference_json::FromJson)]
struct FileConfig {
    pattern: String,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
    #[serde(default)]
    version: Option<String>,
}

#[derive(inference_json::FromJson)]
struct File {
    config: FileConfig,
    vocab: Vec<FileToken>,
    #[serde(default)]
    special_tokens: Option<Vec<FileSpecial>>,
}

pub struct Tekken {
    pub pattern: String,
    pub version: Option<String>,
    /// By id.
    pub specials: Vec<String>,
    /// Each token's bytes and rank, for the ranks the vocabulary's size leaves room for.
    pub tokens: Vec<(Vec<u8>, usize)>,
}

impl Tekken {
    pub fn read(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let file: File =
            serde_json::from_slice(&raw).with_context(|| format!("parsing {}", path.display()))?;
        let count = file.config.default_num_special_tokens;
        let ranks = file.config.default_vocab_size.checked_sub(count);
        let ranks = ranks.context("a vocabulary smaller than its special tokens")?;
        let mut specials: Vec<_> = (0..count).map(|id| format!("<SPECIAL_{id}>")).collect();
        let listed = match file.special_tokens {
            Some(listed) => listed.into_iter().map(|t| (t.rank, t.token_str)).collect(),
            None => {
                let names = UNLISTED_SPECIALS.map(str::to_string);
                names.into_iter().enumerate().collect::<Vec<_>>()
            }
        };
        for (id, name) in listed {
            if let Some(special) = specials.get_mut(id) {
                *special = name;
            }
        }
        let tokens = file.vocab.into_iter().filter(|token| token.rank < ranks);
        let tokens = tokens
            .map(|token| Ok((decode_base64(&token.token_bytes)?, token.rank)))
            .collect::<Result<_>>()?;
        Ok(Self {
            pattern: file.config.pattern,
            version: file.config.version,
            specials,
            tokens,
        })
    }

    pub fn special(&self, name: &str) -> Option<usize> {
        self.specials.iter().position(|special| special == name)
    }
}

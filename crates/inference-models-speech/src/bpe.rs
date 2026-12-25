//! Byte-level BPE tokenizers from `vocab.json` and `merges.txt`, for checkpoints that ship no `tokenizer.json`.

use std::path::Path;

use tokenizers::models::bpe::{BPE, Merges, Vocab};
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::{AddedToken, Tokenizer};

const VOCAB: &str = "vocab.json";
const MERGES: &str = "merges.txt";
const TOKENIZER_CONFIG: &str = "tokenizer_config.json";
/// What [`BpeFiles::read`] reads.
pub const FILES: [&str; 3] = [VOCAB, MERGES, TOKENIZER_CONFIG];

#[derive(inference_json::FromJson)]
struct AddedTokenEntry {
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(inference_json::FromJson)]
struct TokenizerConfig {
    #[serde(default)]
    added_tokens_decoder: std::collections::BTreeMap<String, AddedTokenEntry>,
}

/// A tokenizer's parts, `added` as (id, text, special).
pub struct BpeFiles {
    pub vocab: Vocab,
    pub merges: Merges,
    pub added: Vec<(u32, String, bool)>,
}

pub(crate) fn read_vocab(path: &Path) -> anyhow::Result<Vocab> {
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}

pub(crate) fn read_merges(path: &Path) -> anyhow::Result<Merges> {
    std::fs::read_to_string(path)?
        .lines()
        .filter(|line| !line.starts_with("#version") && !line.trim().is_empty())
        .map(|line| {
            line.split_once(' ')
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .ok_or_else(|| anyhow::anyhow!("bad merge `{line}`"))
        })
        .collect()
}

impl BpeFiles {
    pub fn read(dir: &Path) -> anyhow::Result<Self> {
        let config: TokenizerConfig =
            serde_json::from_str(&std::fs::read_to_string(dir.join(TOKENIZER_CONFIG))?)?;
        let added = config
            .added_tokens_decoder
            .into_iter()
            .map(|(id, entry)| Ok((id.parse::<u32>()?, entry.content, entry.special)))
            .collect::<anyhow::Result<_>>()?;
        Ok(Self {
            vocab: read_vocab(&dir.join(VOCAB))?,
            merges: read_merges(&dir.join(MERGES))?,
            added,
        })
    }

    /// Without a normalizer, splitting as GPT-2 does.
    pub fn tokenizer(self) -> anyhow::Result<Tokenizer> {
        let bpe = BPE::builder()
            .vocab_and_merges(self.vocab, self.merges)
            .build()
            .map_err(anyhow::Error::msg)?;
        let mut tokenizer = Tokenizer::new(bpe);
        tokenizer.with_pre_tokenizer(Some(ByteLevel::new(false, true, true)));
        tokenizer.with_decoder(Some(ByteLevel::new(false, false, false)));
        let mut added = self.added;
        added.sort_by_key(|(id, _, _)| *id);
        for (id, content, special) in added {
            let token = AddedToken::from(content.clone(), special);
            if special {
                tokenizer.add_special_tokens([token])
            } else {
                tokenizer.add_tokens([token])
            }
            .map_err(anyhow::Error::msg)?;
            anyhow::ensure!(
                tokenizer.token_to_id(&content) == Some(id),
                "added token `{content}` did not land at id {id}"
            );
        }
        Ok(tokenizer)
    }
}

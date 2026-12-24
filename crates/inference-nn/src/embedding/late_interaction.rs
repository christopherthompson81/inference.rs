//! How a late-interaction (ColBERT) model reads a query and a document and scores one by the other, as PyLate does.

use std::{collections::HashSet, path::Path};

use tokenizers::Tokenizer;

pub const LATE_INTERACTION_CONFIG: &str = "config_sentence_transformers.json";
pub const TOKENIZER_CONFIG: &str = "tokenizer_config.json";

// PyLate's defaults for what a checkpoint leaves out
const QUERY_PREFIX: &str = "[Q] ";
const DOCUMENT_PREFIX: &str = "[D] ";
const QUERY_LENGTH: usize = 32;
const DOCUMENT_LENGTH: usize = 180;
const SKIPLIST: &str = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

#[derive(inference_json::FromJson)]
struct Config {
    query_prefix: Option<String>,
    document_prefix: Option<String>,
    query_length: Option<usize>,
    document_length: Option<usize>,
    do_query_expansion: Option<bool>,
    attend_to_expansion_tokens: Option<bool>,
    skiplist_words: Option<Vec<String>>,
}

#[derive(inference_json::FromJson)]
struct TokenizerConfig {
    mask_token: Option<serde_json::Value>,
    eos_token: Option<serde_json::Value>,
}

/// A special token's text, which a tokenizer config writes bare or as an `AddedToken`.
fn token_text(token: Option<&serde_json::Value>) -> Option<&str> {
    let token = token?;
    token.as_str().or_else(|| token.get("content")?.as_str())
}

#[derive(Clone, Debug)]
pub struct LateInteraction {
    query_prefix: Option<u32>,
    document_prefix: Option<u32>,
    query_length: usize,
    pub document_length: usize,
    /// What a query is filled up to its length with.
    expansion: Option<u32>,
    attend_to_expansion: bool,
    skiplist: HashSet<u32>,
    /// A token vector's length.
    pub width: usize,
}

/// A text as the model reads it, and which of its token vectors count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LateInteractionPrompt {
    pub ids: Vec<u32>,
    /// The tokens attention may read, from the first; those after them read but are not read.
    pub attended: usize,
    pub scored: Vec<u32>,
}

impl LateInteraction {
    /// Reads the settings in `dir`, a checkpoint whose token vectors are `width` long.
    pub fn read(dir: &Path, tokenizer: &Tokenizer, width: usize) -> anyhow::Result<Self> {
        let read = |name: &str| {
            std::fs::read_to_string(dir.join(name))
                .map_err(|e| anyhow::anyhow!("a late-interaction model needs its `{name}`: {e}"))
        };
        let config: Config = serde_json::from_str(&read(LATE_INTERACTION_CONFIG)?)?;
        let id = |token: &str| {
            tokenizer
                .token_to_id(token)
                .ok_or_else(|| anyhow::anyhow!("the tokenizer has no `{token}` token"))
        };
        let prefix = |prefix: Option<String>, default: &str| match prefix.as_deref() {
            Some("") => Ok(None),
            prefix => id(prefix.unwrap_or(default)).map(Some),
        };
        let expansion = match config.do_query_expansion {
            Some(false) => None,
            _ => {
                let tokens: TokenizerConfig = serde_json::from_str(&read(TOKENIZER_CONFIG)?)?;
                let token = token_text(tokens.mask_token.as_ref())
                    .or_else(|| token_text(tokens.eos_token.as_ref()))
                    .ok_or_else(|| {
                        anyhow::anyhow!("expanding queries needs a mask or end-of-text token")
                    })?;
                Some(id(token)?)
            }
        };
        let skiplist = match &config.skiplist_words {
            Some(words) => words
                .iter()
                .filter_map(|w| tokenizer.token_to_id(w))
                .collect(),
            None => SKIPLIST
                .chars()
                .filter_map(|c| tokenizer.token_to_id(&c.to_string()))
                .collect(),
        };
        let query_length = config.query_length.unwrap_or(QUERY_LENGTH);
        let document_length = config.document_length.unwrap_or(DOCUMENT_LENGTH);
        // the opening token and the prefix
        anyhow::ensure!(
            query_length >= 2 && document_length >= 2 && width > 0,
            "a late-interaction model needs room for its prefix and vectors with values"
        );
        Ok(Self {
            query_prefix: prefix(config.query_prefix, QUERY_PREFIX)?,
            document_prefix: prefix(config.document_prefix, DOCUMENT_PREFIX)?,
            query_length,
            document_length,
            expansion,
            attend_to_expansion: config.attend_to_expansion_tokens.unwrap_or(false),
            skiplist,
            width,
        })
    }

    /// A query's tokens, cut or filled to the length every query has; all its vectors count.
    pub fn query(&self, ids: Vec<u32>) -> LateInteractionPrompt {
        let mut ids = with_prefix(ids, self.query_prefix);
        ids.truncate(self.query_length);
        let mut attended = ids.len();
        if let Some(token) = self.expansion {
            ids.resize(self.query_length, token);
            if self.attend_to_expansion {
                attended = ids.len();
            }
        }
        LateInteractionPrompt {
            attended,
            scored: (0u32..).zip(&ids).map(|(row, _)| row).collect(),
            ids,
        }
    }

    /// A document's tokens; the skiplist's (punctuation) do not count.
    pub fn document(&self, ids: Vec<u32>) -> LateInteractionPrompt {
        let ids = with_prefix(ids, self.document_prefix);
        LateInteractionPrompt {
            attended: ids.len(),
            scored: (0u32..)
                .zip(&ids)
                .filter(|(_, id)| !self.skiplist.contains(id))
                .map(|(row, _)| row)
                .collect(),
            ids,
        }
    }
}

/// The prefix goes after the opening token.
fn with_prefix(mut ids: Vec<u32>, prefix: Option<u32>) -> Vec<u32> {
    if let Some(prefix) = prefix {
        ids.insert(ids.len().min(1), prefix);
    }
    ids
}

/// The sum over the query's vectors of each one's best match in the document; both hold `width`-long unit vectors.
pub fn max_sim(query: &[f32], document: &[f32], width: usize) -> f32 {
    query
        .chunks_exact(width)
        .map(|q| {
            document
                .chunks_exact(width)
                .map(|d| q.iter().zip(d).map(|(a, b)| a * b).sum::<f32>())
                .fold(f32::NEG_INFINITY, f32::max)
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXPANSION: u32 = 7;
    const COMMA: u32 = 9;

    fn model() -> LateInteraction {
        LateInteraction {
            query_prefix: Some(100),
            document_prefix: Some(101),
            query_length: 5,
            document_length: 8,
            expansion: Some(EXPANSION),
            attend_to_expansion: false,
            skiplist: HashSet::from([COMMA]),
            width: 2,
        }
    }

    #[test]
    fn a_query_is_filled_to_its_length_and_every_vector_counts() {
        let prompt = model().query(vec![1, COMMA]);
        assert_eq!(prompt.ids, [1, 100, COMMA, EXPANSION, EXPANSION]);
        assert_eq!(prompt.attended, 3);
        assert_eq!(prompt.scored, [0, 1, 2, 3, 4]);
        let attending = LateInteraction {
            attend_to_expansion: true,
            ..model()
        };
        assert_eq!(attending.query(vec![1, 2]).attended, 5);
        assert_eq!(model().query(vec![1, 2, 3, 4, 5, 6]).ids, [1, 100, 2, 3, 4]);
    }

    #[test]
    fn a_document_drops_its_punctuation_from_the_score_only() {
        let prompt = model().document(vec![1, 2, COMMA, 3]);
        assert_eq!(prompt.ids, [1, 101, 2, COMMA, 3]);
        assert_eq!(prompt.attended, 5);
        assert_eq!(prompt.scored, [0, 1, 2, 4]);
    }

    #[test]
    fn each_query_vector_scores_by_its_best_match() {
        let query = [1., 0., 0., 1.];
        let document = [0.6, 0.8, -1., 0., 0., 0.5];
        assert!((max_sim(&query, &document, 2) - 1.4).abs() < 1e-6);
    }
}

//! The lengths an embedding model was trained to have its vectors cut to (Matryoshka representation learning).

use std::fmt;
use std::ops::RangeInclusive;
use std::path::Path;

/// The key sentence-transformers' trainer and Jina's configs list the lengths under.
const STATED: &str = "matryoshka_dimensions";
const HUB_CACHE_PREFIX: &str = "models--";
const HUB_CACHE_REVISIONS: &str = "snapshots";

#[derive(Clone, Copy, Debug)]
enum Shorter {
    These(&'static [usize]),
    From(usize),
}

/// A published model whose card gives its lengths, for files that do not state them.
struct Published {
    /// Its repository's name, as [`normalized`] writes it
    name: &'static str,
    width: usize,
    shorter: Shorter,
    /// Its card layer-normalizes a vector before cutting it
    centered: bool,
}

const fn published(name: &'static str, width: usize, shorter: Shorter) -> Published {
    Published {
        name,
        width,
        shorter,
        centered: false,
    }
}

const GEMMA: Shorter = Shorter::These(&[128, 256, 512]);
const QWEN3: Shorter = Shorter::From(32);
const JINA_1024: Shorter = Shorter::These(&[32, 64, 128, 256, 512, 768]);
const JINA_768: Shorter = Shorter::These(&[32, 64, 128, 256, 512]);
const ONLY_256: Shorter = Shorter::These(&[256]);

// from each model's card on Hugging Face, but the first from https://ai.google.dev/gemma/docs/embeddinggemma/model_card
const PUBLISHED: &[Published] = &[
    published("embeddinggemma-300m", 768, GEMMA),
    published("embeddinggemma-2", 768, GEMMA),
    published("qwen3-embedding-0-6b", 1024, QWEN3),
    published("qwen3-embedding-4b", 2560, QWEN3),
    published("qwen3-embedding-8b", 4096, QWEN3),
    published("jina-embeddings-v3", 1024, JINA_1024),
    published("jina-embeddings-v5-text-small", 1024, JINA_1024),
    published("jina-embeddings-v5-text-small-retrieval", 1024, JINA_1024),
    published(
        "jina-embeddings-v5-text-small-text-matching",
        1024,
        JINA_1024,
    ),
    published("jina-embeddings-v5-text-small-clustering", 1024, JINA_1024),
    published(
        "jina-embeddings-v5-text-small-classification",
        1024,
        JINA_1024,
    ),
    published("jina-embeddings-v5-text-nano", 768, JINA_768),
    published("jina-embeddings-v5-text-nano-retrieval", 768, JINA_768),
    published("jina-embeddings-v5-text-nano-text-matching", 768, JINA_768),
    published("jina-embeddings-v5-text-nano-clustering", 768, JINA_768),
    published("jina-embeddings-v5-text-nano-classification", 768, JINA_768),
    Published {
        centered: true,
        ..published(
            "nomic-embed-text-v1-5",
            768,
            Shorter::These(&[64, 128, 256, 512]),
        )
    },
    published("nomic-embed-text-v2-moe", 768, Shorter::From(256)),
    published("modernbert-embed-base", 768, ONLY_256),
    published(
        "granite-embedding-311m-multilingual-r2",
        768,
        Shorter::These(&[128, 256, 384, 512]),
    ),
    published(
        "llama-nemotron-embed-1b-v2",
        2048,
        Shorter::These(&[384, 512, 768, 1024]),
    ),
    published("snowflake-arctic-embed-m-v1-5", 768, ONLY_256),
    published("snowflake-arctic-embed-l-v2-0", 1024, ONLY_256),
    published("mxbai-embed-large-v1", 1024, Shorter::These(&[512])),
];

// what a repository or file name adds for the same weights in another format or type
const PACKAGINGS: &[&str] = &[
    "gguf", "uqff", "exl3", "mlx", "qat", "ud", "bf16", "f16", "f32", "fp16", "nvfp4",
];

fn is_packaging(word: &str) -> bool {
    let quant = word.strip_prefix('i').unwrap_or(word);
    PACKAGINGS.contains(&word)
        || word.ends_with("bit")
        || quant
            .strip_prefix('q')
            .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
}

fn normalized(name: &str) -> String {
    let words = name.split(|c: char| !c.is_ascii_alphanumeric());
    let words: Vec<_> = words.filter(|word| !word.is_empty()).collect();
    words.join("-").to_ascii_lowercase()
}

/// The repository's name in `model_id`: an id, a directory, or a revision in the hub's cache.
fn repository_name(model_id: &str) -> &str {
    let mut parts = model_id.split(['/', '\\']).rev().filter(|p| !p.is_empty());
    let last = parts.next().unwrap_or_default();
    let cached = (parts.next() == Some(HUB_CACHE_REVISIONS))
        .then(|| parts.next()?.strip_prefix(HUB_CACHE_PREFIX))
        .flatten();
    match cached {
        Some(repository) => repository.rsplit("--").next().unwrap_or(repository),
        None => last,
    }
}

impl Published {
    // a fine-tune's name has other words around this one, and may not have been trained for shorter vectors
    fn is_named(&self, name: &str) -> bool {
        normalized(name)
            .strip_prefix(self.name)
            .is_some_and(|rest| {
                rest.is_empty()
                    || rest
                        .strip_prefix('-')
                        .and_then(|rest| rest.split('-').next())
                        .is_some_and(is_packaging)
            })
    }
}

/// What tells which published model a checkpoint is.
pub(crate) struct ModelNames<'a> {
    pub model_id: &'a str,
    /// A GGUF's `general.name`
    pub general_name: Option<&'a str>,
    /// A GGUF's file
    pub file: Option<&'a Path>,
}

impl ModelNames<'_> {
    fn published(&self, width: usize) -> Option<&'static Published> {
        let file = self.file.and_then(Path::file_stem).and_then(|f| f.to_str());
        let names = [
            Some(repository_name(self.model_id)),
            self.general_name,
            file,
        ];
        PUBLISHED.iter().find(|model| {
            let named = names.iter().flatten().any(|name| model.is_named(name));
            model.width == width && named
        })
    }
}

/// The lengths a model trained for shorter vectors gives, its full one included.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmbeddingLengths {
    /// In order, so the full one is last
    List(Vec<usize>),
    /// Any from the least to the full one
    Range(RangeInclusive<usize>),
}

/// The lengths a request may ask a model's vectors in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddingDimensions {
    full: usize,
    /// None when the model is not known to be trained for shorter vectors
    lengths: Option<EmbeddingLengths>,
    centered: bool,
}

impl EmbeddingDimensions {
    /// Of a model whose vectors have `full` values: as its config states, else as its card does if it is a known one.
    pub(crate) fn new(full: usize, config: &str, names: &ModelNames<'_>) -> Self {
        let config: Option<serde_json::Value> = serde_json::from_str(config).ok();
        let stated = config.as_ref().and_then(|config| config[STATED].as_array());
        let mut stated: Vec<_> = stated
            .into_iter()
            .flatten()
            .filter_map(|length| usize::try_from(length.as_u64()?).ok())
            .filter(|length| (1..full).contains(length))
            .collect();
        stated.sort_unstable();
        stated.dedup();
        let known = names.published(full);
        let list = |shorter: &[usize]| EmbeddingLengths::List([shorter, &[full]].concat());
        let lengths = match known.map(|model| model.shorter) {
            _ if !stated.is_empty() => Some(list(&stated)),
            Some(Shorter::These(shorter)) => Some(list(shorter)),
            Some(Shorter::From(least)) => Some(EmbeddingLengths::Range(least..=full)),
            None => None,
        };
        Self {
            full,
            lengths,
            centered: known.is_some_and(|model| model.centered),
        }
    }

    /// What [`Self::takes`] accepts; none for a model not known to be trained for shorter vectors.
    pub fn lengths(&self) -> Option<&EmbeddingLengths> {
        self.lengths.as_ref()
    }

    pub fn takes(&self, length: usize) -> bool {
        match &self.lengths {
            None => false,
            Some(EmbeddingLengths::List(lengths)) => lengths.contains(&length),
            Some(EmbeddingLengths::Range(lengths)) => lengths.contains(&length),
        }
    }

    /// The first `length` values of the model's `vector`, scaled to length 1.
    #[allow(clippy::cast_precision_loss)]
    pub fn shorten(&self, mut vector: Vec<f32>, length: usize) -> anyhow::Result<Vec<f32>> {
        anyhow::ensure!(
            vector.len() == self.full && self.takes(length),
            "a vector of {} values cannot be cut to {length}",
            vector.len()
        );
        if self.centered {
            // the division by the deviation that follows in a layer norm goes away with the scaling below
            let mean = vector.iter().sum::<f32>() / vector.len() as f32;
            vector.iter_mut().for_each(|value| *value -= mean);
        }
        vector.truncate(length);
        let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
        if norm > 0. {
            vector.iter_mut().for_each(|value| *value /= norm);
        }
        Ok(vector)
    }
}

impl fmt::Display for EmbeddingDimensions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.lengths {
            None => write!(f, "{}", self.full),
            Some(EmbeddingLengths::List(lengths)) => {
                let lengths: Vec<_> = lengths.iter().map(usize::to_string).collect();
                f.write_str(&lengths.join(", "))
            }
            Some(EmbeddingLengths::Range(lengths)) => {
                write!(f, "{} to {}", lengths.start(), lengths.end())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REVISION: &str = "0123456789abcdef";

    fn dimensions(model_id: &str, full: usize, config: &str) -> EmbeddingDimensions {
        let names = ModelNames {
            model_id,
            general_name: None,
            file: None,
        };
        EmbeddingDimensions::new(full, config, &names)
    }

    #[test]
    fn a_published_model_is_known_by_its_name() {
        let gemma = "128, 256, 512, 768";
        for (model_id, full, expected) in [
            ("google/embeddinggemma-2", 768, gemma),
            ("unsloth/embeddinggemma-300M-GGUF", 768, gemma),
            (
                "google/embeddinggemma-300m-qat-q8_0-unquantized",
                768,
                gemma,
            ),
            ("/models/embeddinggemma-2-8bit/", 768, gemma),
            ("Qwen/Qwen3-Embedding-0.6B", 1024, "32 to 1024"),
            ("Qwen/Qwen3-Embedding-8B", 4096, "32 to 4096"),
            (
                "nomic-ai/nomic-embed-text-v1.5",
                768,
                "64, 128, 256, 512, 768",
            ),
            ("nomic-ai/nomic-embed-text-v2-moe", 768, "256 to 768"),
            (
                "jinaai/jina-embeddings-v5-text-nano-retrieval",
                768,
                "32, 64, 128, 256, 512, 768",
            ),
        ] {
            let known = dimensions(model_id, full, "{}");
            assert_eq!(known.to_string(), expected, "{model_id}");
            assert!(known.lengths().is_some() && known.takes(full));
        }
        let cached = format!("/hub/models--google--embeddinggemma-2/snapshots/{REVISION}");
        assert_eq!(dimensions(&cached, 768, "{}").to_string(), gemma);
    }

    #[test]
    fn a_gguf_is_known_by_its_file_or_metadata() {
        for (general_name, file, known) in [
            (Some("Qwen3 Embedding 0.6b"), "model.gguf", true),
            (None, "Qwen3-Embedding-0.6B-Q8_0.gguf", true),
            (None, "Qwen3-Embedding-0.6B-f16.gguf", true),
            (Some("Qwen3 Embedding 0.6b Recipes"), "model.gguf", false),
        ] {
            let names = ModelNames {
                model_id: "/models/embedders",
                general_name,
                file: Some(Path::new(file)),
            };
            let found = EmbeddingDimensions::new(1024, "{}", &names);
            assert_eq!(found.lengths().is_some(), known, "{general_name:?} {file}");
        }
    }

    #[test]
    fn another_model_is_not_taken_for_a_published_one() {
        for (model_id, full) in [
            ("someone/embeddinggemma-2-recipes", 768),
            ("someone/recipes-embeddinggemma-2", 768),
            ("google/embeddinggemma-2", 512),
            ("nomic-ai/nomic-embed-text-v1", 768),
            ("ibm-granite/granite-embedding-97m-multilingual-r2", 384),
            ("nvidia/llama-embed-nemotron-8b", 4096),
            ("/models/embeddinggemma-2/recipes", 768),
        ] {
            let unknown = dimensions(model_id, full, "{}");
            assert!(unknown.lengths().is_none(), "{model_id}");
            assert!(!unknown.takes(full) && !unknown.takes(256), "{model_id}");
        }
    }

    #[test]
    fn a_config_goes_before_the_name() {
        let config = r#"{"matryoshka_dimensions": [1024, 256, 64, 256, 0, 2048]}"#;
        let stated = dimensions("jinaai/jina-embeddings-v3", 1024, config);
        assert_eq!(stated.to_string(), "64, 256, 1024");
        assert!(!stated.takes(128));
        let nothing = dimensions("someone/embedder", 64, r#"{"matryoshka_dimensions": null}"#);
        assert!(nothing.lengths().is_none());
    }

    #[test]
    fn a_vector_is_cut_then_scaled() -> anyhow::Result<()> {
        let config = r#"{"matryoshka_dimensions": [2]}"#;
        let plain = dimensions("someone/embedder", 3, config);
        assert_eq!(plain.shorten(vec![3., 4., 12.], 2)?, [0.6, 0.8]);
        assert_eq!(plain.shorten(vec![0.; 3], 2)?, [0., 0.]);
        assert!(plain.shorten(vec![3., 4., 12.], 1).is_err());
        assert!(plain.shorten(vec![3., 4.], 2).is_err());
        let centered = EmbeddingDimensions {
            centered: true,
            ..plain
        };
        // 1, 5 and 9 around their mean are -4, 0 and 4
        assert_eq!(centered.shorten(vec![1., 5., 9.], 2)?, [-1., 0.]);
        Ok(())
    }
}

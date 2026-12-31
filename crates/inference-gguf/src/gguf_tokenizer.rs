// https://github.com/huggingface/transformers/blob/8685b3c5d2dd2550527773d2a02499495a759e31/src/transformers/convert_slow_tokenizer.py

use std::{collections::HashMap, sync::atomic::Ordering};

use crate::metadata::ContentMetadata;
use crate::plamo_tokenizer::{PlamoRuns, PlamoToken, PlamoTokenKind, plamo_tokenizer};
use crate::sentencepiece_tokenizer::read_as_words;
use ahash::AHashMap;
use anyhow::Result;
use inference_nn::utils::debug::DEBUG;
use inference_tensor::quantized::gguf_file::Value;
use tokenizers::pre_tokenizers::{
    PreTokenizerWrapper,
    sequence::Sequence,
    split::{Split, SplitPattern},
};
use tokenizers::tokenizer::normalizer::SplitDelimiterBehavior;
use tokenizers::{
    AddedToken, DecoderWrapper, ModelWrapper, NormalizerWrapper, Tokenizer,
    decoders::{
        self, byte_fallback::ByteFallback, byte_level::ByteLevel, fuse::Fuse, strip::Strip,
    },
    models::{bpe::BpeBuilder, unigram::Unigram},
    normalizers::{self, NFC, Prepend, Replace},
    processors,
};
use tracing::info;

type BpeVocab = AHashMap<String, u32>;
type BpeMerges = Vec<(String, String)>;

const RWKV_TOKENIZER_MODEL: &str = "rwkv";
const PLAMO2_TOKENIZER_MODEL: &str = "plamo2";
const PLAMO3_TOKENIZER_MODEL: &str = "plamo3";
const GPT2_REGEX: &str =
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)";
// Llama 3's split, its long runs of whitespace cut into powers of two
const JAIS2_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s{512}(?!\S)|\s{256}(?!\S)|\s{128}(?!\S)|\s{64}(?!\S)|\s{32}(?!\S)|\s{16}(?!\S)|\s{8}(?!\S)|\s{4}(?!\S)|\s{1,2}(?!\S)|\s{1}";
const LLAMA3_REGEX: &str = "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
// digits apart first, so that a run of spaces before them stays whole
const MINICPM5_REGEXES: &[&str] = &["\\p{N}{1,3}", LLAMA3_REGEX];
/// Kimi K2's split (`tokenization_kimi.py`'s `pat_str`): Han runs apart from other letters, which the intersections
/// leave out of the word runs.
pub const KIMI_K2_REGEX: &str = r"[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN2_REGEX: &str = "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
pub const QWEN35_REGEX: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
// EXAONE 4.5 / K-EXAONE: letter runs may span single spaces between words
const EXAONE_MOE_REGEX: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?(?:\\p{L}\\p{M}*(?: \\p{L}\\p{M}*)*)+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]?|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+";
// Seed-Coder / Seed-OSS: Qwen2's split, but newlines never trail a punctuation run
const SEED_CODER_REGEX: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1}| ?[^\\s\\p{L}\\p{N}\\r\\n]+|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
// LLaDA's
const BAILING_MOE_REGEX: &str = "'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*|\\s*[\\r\\n]|\\s+(?!\\S)|\\s+";
// Bloom's split: words between whitespace and the marks of several scripts
const BLOOM_REGEX: &str = r" ?[^(\s|.,!?\x{2026}\x{3002}\x{ff0c}\x{3001}\x{964}\x{6d4}\x{60c})]+";
// llama.cpp's falcon split: runs of punctuation, GPT-2's split, then digits in threes
const FALCON_REGEXES: &[&str] = &[
    "[\\p{P}\\$\\+<=>\\^~\\|`]+",
    "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)",
    "[0-9][0-9][0-9]",
];
const DEEPSEEK_LLM_REGEXES: &[&str] = &[
    r"[\r\n]",
    r"\s?[A-Za-z\x{b5}\x{c0}-\x{d6}\x{d8}-\x{f6}\x{f8}-\x{1ba}\x{1bc}-\x{1bf}\x{1c4}-\x{293}\x{295}-\x{2af}\x{370}-\x{373}\x{376}\x{377}\x{37b}-\x{37d}\x{37f}\x{386}\x{388}-\x{38a}\x{38c}\x{38e}-\x{3a1}\x{3a3}-\x{3f5}\x{3f7}-\x{481}\x{48a}-\x{52f}\x{531}-\x{556}\x{10a0}-\x{10c5}\x{13a0}-\x{13f5}\x{13f8}-\x{13fd}\x{1c90}-\x{1cba}\x{1cbd}-\x{1cbf}\x{1d00}-\x{1d2b}\x{1d6b}-\x{1d77}\x{1d79}-\x{1d9a}\x{1e00}-\x{1f15}\x{1f18}-\x{1f1d}\x{1f20}-\x{1f45}\x{1f48}-\x{1f4d}\x{1f50}-\x{1f57}\x{1f59}\x{1f5b}\x{1f5d}\x{1f5f}-\x{1f7d}\x{1f80}-\x{1fb4}\x{1fb6}-\x{1fbc}\x{1fbe}\x{1fc2}-\x{1fc4}\x{1fc6}-\x{1fcc}\x{1fd0}-\x{1fd3}\x{1fd6}-\x{1fdb}\x{1fe0}-\x{1fec}\x{1ff2}-\x{1ff4}\x{1ff6}-\x{1ffc}\x{2102}\x{2107}\x{210a}-\x{2113}\x{2115}\x{2119}-\x{211d}\x{2124}\x{2126}\x{2128}\x{212a}-\x{212d}\x{212f}-\x{2134}\x{2139}\x{213c}-\x{213f}\x{2145}-\x{2149}\x{214e}\x{2183}\x{2184}\x{2c00}-\x{2c7b}\x{2c7e}-\x{2ce4}\x{2ceb}-\x{2cee}\x{2cf2}\x{2cf3}\x{a640}-\x{a66d}\x{a680}-\x{a69b}\x{a722}-\x{a76f}\x{a771}-\x{a787}\x{a78b}-\x{a78e}\x{ab70}-\x{abbf}\x{fb00}-\x{fb06}\x{fb13}-\x{fb17}\x{ff21}-\x{ff3a}\x{ff41}-\x{ff5a}\x{10400}-\x{1044f}\x{104b0}-\x{104d3}\x{104d8}-\x{104fb}\x{10c80}-\x{10cb2}\x{10cc0}-\x{10cf2}\x{118a0}-\x{118df}\x{1e900}-\x{1e943}]+",
    r"\s?[!-/:-~\x{ff01}-\x{ff0f}\x{ff1a}-\x{ff5e}\x{2018}-\x{201f}\x{3000}-\x{3002}]+",
    r"\s+$",
    r"[\x{4e00}-\x{9fa5}\x{800}-\x{4e00}\x{ac00}-\x{d7ff}]+",
    r"\p{N}+",
];
const DEEPSEEK_CODER_REGEXES: &[&str] = &[
    r"[\r\n]",
    r"\s?\p{L}+",
    r"\s?\p{P}+",
    r"[\x{4e00}-\x{9fa5}\x{800}-\x{4e00}\x{ac00}-\x{d7ff}]+",
    r"\p{N}",
];
const DEEPSEEK_V3_CJK: &str = "[\\x{4e00}-\\x{9fa5}\\x{3040}-\\x{309f}\\x{30a0}-\\x{30ff}]+";
const DEEPSEEK_V3_WORDS: &str = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\\r\\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const DEEPSEEK_V3_REGEXES: &[&str] = &["\\p{N}{1,3}", DEEPSEEK_V3_CJK, DEEPSEEK_V3_WORDS];
// Trinity's tokenizer.json: digits in threes counted from the right, runs of each Asian script, then DeepSeek V3's words
const AFMOE_REGEXES: &[&str] = &[
    r"\p{N}+",
    r"\p{Nd}{1,3}(?=(?:\p{Nd}{3})*(?!\p{Nd}))",
    r"[\x{4e00}-\x{9fff}\x{3040}-\x{309f}\x{30a0}-\x{30ff}\x{3400}-\x{4dbf}\x{f900}-\x{faff}\x{ff65}-\x{ff9f}\x{2f00}-\x{2fdf}]+|[\x{0e00}-\x{0e7f}]+|[\x{0e80}-\x{0eff}]+|[\x{1780}-\x{17ff}]+|[\x{1000}-\x{109f}\x{aa60}-\x{aa7f}\x{a9e0}-\x{a9ff}]+|[\x{ac00}-\x{d7af}\x{1100}-\x{11ff}]+",
    DEEPSEEK_V3_WORDS,
];
// Laguna's tokenizer.json starts a piece at each run of newlines, then splits as Qwen2
const LAGUNA_REGEXES: &[&str] = &[r"(?:\r?\n)+(?:[^\r\n]|\r(?!\n))*", QWEN2_REGEX];
const K2_HORIZON_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}\x{200c}\x{200d}]+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
// DeepSeek V3's split with GPT-4o's case-split words in place of its own
const FLINT_REGEXES: &[&str] = &[
    "\\p{N}{1,3}",
    DEEPSEEK_V3_CJK,
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];
const SPARK2_5_REGEXES: &[&str] = &[
    r"\p{N}",
    DEEPSEEK_V3_CJK,
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+|[\r\n]|\s+(?!\S)|\s+"##,
];
// Command A Plus and North Mini Code: digits in threes counted from the right, then GPT-4o's split
const COHERE2_MOE_REGEXES: &[&str] = &[r"\d{1,3}(?=(?:\d{3})*\b)", GPT4O_REGEX];
const GPT4O_REGEX: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const YOUTU_REGEXES: &[&str] = &[
    r"\p{Hangul}+|[\x{ff01}\x{2026}\x{201c}\x{201d}\x{2018}\x{2019}\x{2014}\x{ff1a}\x{ff1b}\x{ff0c}\x{3001}-\x{303f}\x{fe30}-\x{fe4f}]+|[\x{3105}-\x{312f}]+|[\x{4e00}-\x{9fa5}\x{3040}-\x{309f}\x{30a0}-\x{30ff}]+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];
// the published tokenizer.json's splits, its `Digits` and `Punctuation` written as patterns
const CHAMELEON_REGEXES: &[&str] = &[
    "<sentinel:[0-9]+>",
    "IMGIMG[A-I]{1,4}Z",
    "[\\t\\n]|    |  ",
    "\\p{N}",
    r"[\p{P}!-/:-@\[-`{-~]",
    GPT2_REGEX,
];
const TEKKEN_REGEX: &str = "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}])([^a-z]))*((?=[\\p{L}])([^A-Z]))+|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}])([^a-z]))+((?=[\\p{L}])([^A-Z]))*|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
// the pattern of `tekken.json` itself, which groups digits by three from the right
const TEKKEN_NUM3_REGEX: &str = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const GGML_TOKEN_TYPE_NORMAL: i32 = 1;
const GGML_TOKEN_TYPE_UNKNOWN: i32 = 2;
const GGML_TOKEN_TYPE_CONTROL: i32 = 3;
const GGML_TOKEN_TYPE_BYTE: i32 = 6;
// Matched whole but decoded as text, as transformers and llama.cpp do (Ernie's digits, Qwen's think and tool tags)
const GGML_TOKEN_TYPE_USER_DEFINED: i32 = 4;
// llama.cpp makes Gemma 4's channel and tool markers user-defined for its chat parser; transformers keeps them special
/// Gemma 4's pipeline, over a vocabulary of its own.
const SARVAM_PRE_TOKENIZER: &str = "sarvam-moe";
const GEMMA4_TOKENIZER_MODEL: &str = "gemma4";
// mmBERT's Gemma-style SentencePiece vocabulary, which llama.cpp's converter writes as `gpt2` BPE
const MMBERT_PRE_TOKENIZER: &str = "mmbert";
const SENTENCEPIECE_UNDERLINE: &str = "\u{2581}";
// SentencePiece numbers `<unk>` 0 when the GGUF names none
const SPM_DEFAULT_UNK: u32 = 0;
// what llama.cpp takes in a T5-style vocabulary that names none, as its converter leaves T5's
const UGM_DEFAULT_UNK: u32 = 2;

pub struct GgufTokenizerConversion {
    pub tokenizer: Tokenizer,
    pub bos: Option<String>,
    pub eos: Option<String>,
    pub unk: Option<String>,
}

struct GgufTokenizerMetadata {
    tokens: Vec<String>,
    bos: Option<u32>,
    eos: Option<u32>,
    unk: Option<u32>,
    add_bos: bool,
}

impl GgufTokenizerMetadata {
    fn from_values(values: &HashMap<String, Value>) -> Result<Self> {
        let metadata = ContentMetadata {
            path_prefix: "tokenizer.ggml",
            metadata: values,
        };
        let tokens: Vec<String> = metadata.get_value("tokens")?;
        anyhow::ensure!(!tokens.is_empty(), "GGUF tokenizer vocabulary is empty");
        anyhow::ensure!(
            u32::try_from(tokens.len()).is_ok(),
            "GGUF tokenizer vocabulary is too large"
        );
        let result = Self {
            tokens,
            bos: metadata.get_option_value("bos_token_id")?,
            eos: metadata.get_option_value("eos_token_id")?,
            unk: metadata.get_option_value("unknown_token_id")?,
            add_bos: metadata.get_option_value("add_bos_token")?.unwrap_or(false),
        };
        for (name, id) in [
            ("bos", result.bos),
            ("eos", result.eos),
            ("unknown", result.unk),
        ] {
            if let Some(id) = id {
                anyhow::ensure!(
                    (id as usize) < result.tokens.len(),
                    "GGUF `{name}` token id {id} is out of bounds for vocab size {}",
                    result.tokens.len()
                );
            }
        }
        Ok(result)
    }
}

// llama.cpp's converter pads a vocabulary out to the embedding's rows with `[PAD<id>]`
fn is_padding(id: u32, token: &str) -> bool {
    token == format!("[PAD{id}]")
}

// the same token, but for llama.cpp's converter writing SentencePiece's space mark (U+2581) as a space
fn same_token(external: &str, gguf: &str) -> bool {
    external == gguf || external.replace(SPIECE_SPACE, " ") == gguf
}

const SPIECE_SPACE: char = '\u{2581}';

/// The external `tokenizer` for a GGUF whose vocabulary is the same: id for id, apart from the padding llama.cpp's
/// converter appends and its spelling of U+2581 as a space. Special tokens are named as the tokenizer spells them.
pub fn validate_external_gguf_tokenizer(
    mut tokenizer: Tokenizer,
    values: &HashMap<String, Value>,
) -> Result<GgufTokenizerConversion> {
    let metadata = GgufTokenizerMetadata::from_values(values)?;
    let size = tokenizer.get_vocab_size(true);
    anyhow::ensure!(
        size <= metadata.tokens.len(),
        "Tokenizer vocabulary has {size} entries, but the GGUF model has {}",
        metadata.tokens.len()
    );
    for (id, expected) in (0u32..).zip(&metadata.tokens) {
        let actual = tokenizer.id_to_token(id);
        let matches = match actual.as_deref() {
            Some(actual) => same_token(actual, expected),
            None => (id as usize) >= size && is_padding(id, expected),
        };
        anyhow::ensure!(
            matches,
            "Tokenizer token ID {id} is {:?}, but the GGUF model expects {expected:?}",
            actual
        );
    }
    // the GGUF's own BOS rule, which a base model's tokenizer.json may leave to its tokenizer class (Gemma 4's)
    if metadata.add_bos
        && let Some(bos) = metadata.bos
        && !adds_bos(&tokenizer, bos)
    {
        let template = leading_bos(bos, &metadata.tokens[bos as usize])?;
        let template = processors::PostProcessorWrapper::Template(template);
        let post = match tokenizer.get_post_processor().cloned() {
            Some(existing) => processors::PostProcessorWrapper::Sequence(
                processors::sequence::Sequence::new(vec![existing, template]),
            ),
            None => template,
        };
        tokenizer.with_post_processor(Some(post));
    }
    let name = |id: Option<u32>| id.and_then(|id| tokenizer.id_to_token(id));
    Ok(GgufTokenizerConversion {
        bos: name(metadata.bos),
        eos: name(metadata.eos),
        unk: name(metadata.unk),
        tokenizer,
    })
}

// text whose encoding with special tokens shows whether the tokenizer adds a BOS of its own
const BOS_PROBE: &str = "a";

fn adds_bos(tokenizer: &Tokenizer, bos: u32) -> bool {
    let ids = |special| {
        tokenizer
            .encode_fast(BOS_PROBE, special)
            .map(|encoding| encoding.get_ids().to_vec())
    };
    match (ids(true), ids(false)) {
        (Ok(with), Ok(without)) => with.len() > without.len() && with.first() == Some(&bos),
        _ => false,
    }
}

struct PropsGGUF {
    model: String,
    pre: Option<String>,
    tokens: Vec<String>,
    added_tokens: Option<Vec<String>>,
    scores: Option<Vec<f32>>,
    merges: Option<Vec<String>>,
    unk: Option<u32>,
    bos: Option<u32>,
    eos: u32,
    add_bos: bool,
    add_space_prefix: Option<bool>,
}

impl TryFrom<ContentMetadata<'_>> for PropsGGUF {
    type Error = anyhow::Error;

    fn try_from(c: ContentMetadata) -> Result<Self, Self::Error> {
        let required = ["model", "tokens", "eos_token_id"];
        c.has_required_keys(&required)?;

        let model: String = c.get_value("model")?;
        // the published PLaMo 2 files predate the key, and every checkpoint of it starts with the token
        let starts_with_bos = model == PLAMO2_TOKENIZER_MODEL;
        let props = Self {
            model,
            pre: c.get_option_value("pre")?,
            tokens: c.get_value("tokens")?,
            added_tokens: c.get_value("added_tokens").ok(),
            scores: c.get_value("scores").ok(),
            merges: c.get_value("merges").ok(),
            unk: c.get_value("unknown_token_id").ok(),
            eos: c.get_value("eos_token_id")?,
            bos: c.get_value("bos_token_id").ok(),
            add_bos: c
                .get_option_value("add_bos_token")?
                .unwrap_or(starts_with_bos),
            add_space_prefix: c.get_option_value("add_space_prefix")?,
        };

        // Special token ids come from untrusted GGUF metadata; reject out-of-range ids
        // so a malformed file errors instead of panicking when indexing `tokens`.
        let vocab_size = props.tokens.len();
        let check = |name: &str, id: u32| -> Result<()> {
            anyhow::ensure!(
                (id as usize) < vocab_size,
                "GGUF `{name}` token id {id} is out of bounds for vocab size {vocab_size}"
            );
            Ok(())
        };
        check("eos", props.eos)?;
        if let Some(bos) = props.bos {
            check("bos", bos)?;
        }
        if let Some(unk) = props.unk {
            check("unk", unk)?;
        }

        Ok(props)
    }
}

pub fn convert_gguf_metadata_to_hf_tokenizer(
    values: &HashMap<String, Value>,
) -> Result<GgufTokenizerConversion> {
    let metadata = ContentMetadata {
        path_prefix: "tokenizer.ggml",
        metadata: values,
    };

    let md_get = |s: &str| match metadata.metadata.get(s) {
        None => inference_tensor::bail!("cannot find {s} in metadata"),
        Some(v) => Ok(v),
    };

    let mut token_types = Vec::<i32>::new();
    if metadata.metadata.contains_key("tokenizer.ggml.token_type") {
        let vtypes: &Vec<Value> = md_get("tokenizer.ggml.token_type")
            .unwrap()
            .to_vec()
            .unwrap();
        let v: Vec<i32> = vtypes.iter().map(|v| v.to_i32().unwrap()).collect();
        token_types.extend(v);
    }

    let mut props = PropsGGUF::try_from(metadata)?;
    let architecture = values
        .get("general.architecture")
        .and_then(|value| value.to_string().ok());
    let is_aion = architecture.is_some_and(|name| name == AION_ARCHITECTURE);
    if props.pre.is_none()
        && architecture.is_some_and(|name| LLAMA3_VOCAB_ARCHITECTURES.contains(&name.as_str()))
    {
        props.pre = Some("llama-bpe".to_string());
    }
    if props.scores.is_none() && architecture.is_some_and(|name| name == "xverse") {
        // the converter drops the merges, whose results the vocabulary holds in order, and the missing space prefix
        #[allow(clippy::cast_precision_loss)]
        let by_id = (0..props.tokens.len()).map(|id| -(id as f32));
        props.scores = Some(by_id.collect());
        props.add_space_prefix.get_or_insert(false);
    }
    if props.pre.as_deref() == Some(SARVAM_PRE_TOKENIZER) {
        restore_escaped_spaces(&mut props.tokens);
    }

    let (mut tokenizer, kind) = match props.model.as_str() {
        "llama" | "gemma" => spm_bpe_tokenizer(&props)?,
        "replit" => unigram_tokenizer(&props)?,
        "gemma4" => gemma4_tokenizer(&props)?,
        "gpt2" if props.pre.as_deref() == Some(SARVAM_PRE_TOKENIZER) => gemma4_tokenizer(&props)?,
        "gpt2" if props.pre.as_deref() == Some(MMBERT_PRE_TOKENIZER) => {
            mmbert_tokenizer(&props, &token_types)?
        }
        "gpt2" => bpe_tokenizer(&props)?,
        WORDPIECE_TOKENIZER_MODEL => wordpiece_tokenizer(&props, &token_types, values)?,
        SPM_UNIGRAM_TOKENIZER_MODEL => spm_unigram_tokenizer(&props, values)?,
        RWKV_TOKENIZER_MODEL => {
            let tokens = props
                .tokens
                .iter()
                .map(|t| crate::rwkv_tokenizer::unescape_gguf_rwkv_token(t))
                .collect::<Vec<_>>();
            (
                crate::rwkv_tokenizer::rwkv_world_tokenizer(&tokens)?,
                TokenizerKind::GreedyTrie,
            )
        }
        PLAMO2_TOKENIZER_MODEL | PLAMO3_TOKENIZER_MODEL => {
            (plamo(&props, &token_types, values)?, TokenizerKind::Unigram)
        }
        other => {
            anyhow::bail!("Tokenizer model `{other}` not supported.");
        }
    };

    // Byte fallback entries are model tokens, not AddedToken specials.
    // Batch them so `AddedVocabulary` refreshes its matchers once.
    let mut special = Vec::new();
    let mut user_defined = Vec::new();
    if token_types.len() == props.tokens.len() {
        for (token, &ty) in props.tokens.iter().zip(&token_types) {
            let strips = is_aion && AION_STRIPPING_TOKENS.contains(&token.as_str());
            match added_token_kind(&props.model, ty) {
                Some(AddedTokenKind::Text) => user_defined.push(
                    AddedToken::from(token.clone(), false)
                        .normalized(false)
                        .rstrip(strips),
                ),
                Some(AddedTokenKind::Special) => {
                    special.push(AddedToken::from(token.clone(), true).rstrip(strips))
                }
                None => {}
            }
        }
    }
    if !user_defined.is_empty() {
        tokenizer
            .add_tokens(user_defined)
            .map_err(anyhow::Error::msg)?;
    }
    let num_special_tokens = special.len();
    if !special.is_empty() {
        tokenizer
            .add_special_tokens(special)
            .map_err(anyhow::Error::msg)?;
    }

    info!(
        "GGUF tokenizer model is `{model}`, kind: `{kind:?}`, num tokens: {}, num special tokens {}, num added tokens: {}, num merges: {}, num scores: {}",
        tokenizer.get_vocab_size(true),
        num_special_tokens,
        props.added_tokens.as_ref().map(|x| x.len()).unwrap_or(0),
        props.merges.as_ref().map(|x| x.len()).unwrap_or(0),
        props.scores.as_ref().map(|x| x.len()).unwrap_or(0),
        model = props.model,
    );
    if DEBUG.load(Ordering::Relaxed) {
        info!("Tokenizer: {tokenizer:?}");
    }

    // RWKV's world vocabulary ends a text with token 0 and holds raw bytes from id 1, which some conversions name as
    // BOS and EOS (`\x00`, `\x01`, from fla's config): its token 0 is all three, as its tokenizer.json has it
    if props.model == RWKV_TOKENIZER_MODEL {
        let end = tokenizer.id_to_token(0);
        return Ok(GgufTokenizerConversion {
            bos: end.clone(),
            eos: end.clone(),
            unk: end,
            tokenizer,
        });
    }
    Ok(GgufTokenizerConversion {
        bos: props.bos.map(|b| props.tokens[b as usize].clone()),
        eos: Some(props.tokens[props.eos as usize].clone()),
        unk: props.unk.map(|u| props.tokens[u as usize].clone()),
        tokenizer,
    })
}

/// llama.cpp's converter writes the added tokens that are runs of `\u{2581}` as spaces, and leaves their merges alone.
fn restore_escaped_spaces(tokens: &mut [String]) {
    for token in tokens {
        if token.contains(' ') {
            *token = token.replace(' ', SENTENCEPIECE_UNDERLINE);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AddedTokenKind {
    Text,
    Special,
}

// How a GGUF token type registers in the tokenizer: model pieces (normal, byte fallback) are not added tokens
fn added_token_kind(model: &str, ty: i32) -> Option<AddedTokenKind> {
    match ty {
        GGML_TOKEN_TYPE_NORMAL | GGML_TOKEN_TYPE_BYTE => None,
        GGML_TOKEN_TYPE_USER_DEFINED if model != GEMMA4_TOKENIZER_MODEL => {
            Some(AddedTokenKind::Text)
        }
        _ => Some(AddedTokenKind::Special),
    }
}

// llama.cpp's name for a BERT WordPiece vocabulary
const WORDPIECE_TOKENIZER_MODEL: &str = "bert";
// llama.cpp marks a word-initial WordPiece token with this prefix and leaves continuations bare
const WORDPIECE_WORD_START: char = '\u{2581}';
const WORDPIECE_CONTINUATION: &str = "##";
const WORDPIECE_MAX_CHARS: usize = 100;
const LOWERCASE_KEY: &str = "tokenizer.ggml.normalizer.lowercase";
const SEPARATOR_KEY: &str = "tokenizer.ggml.seperator_token_id";

/// BERT's WordPiece from llama.cpp's GGUF vocabulary: `\u{2581}word` back to `word`, a bare continuation back to
/// `##piece`, control tokens as they are; BERT's normalizer and pre-tokenizer, and `[CLS] $A [SEP]` around inputs.
fn wordpiece_tokenizer(
    p: &PropsGGUF,
    token_types: &[i32],
    values: &HashMap<String, Value>,
) -> Result<(Tokenizer, TokenizerKind)> {
    use tokenizers::models::wordpiece::WordPiece;
    use tokenizers::normalizers::bert::BertNormalizer;
    use tokenizers::pre_tokenizers::bert::BertPreTokenizer;
    use tokenizers::processors::template::TemplateProcessing;

    let vocab: AHashMap<String, u32> = p
        .tokens
        .iter()
        .enumerate()
        .map(|(id, token)| {
            let piece = if token_types.get(id) == Some(&GGML_TOKEN_TYPE_CONTROL) {
                token.clone()
            } else {
                match token.strip_prefix(WORDPIECE_WORD_START) {
                    Some(word) => word.to_string(),
                    None => format!("{WORDPIECE_CONTINUATION}{token}"),
                }
            };
            (piece, id as u32)
        })
        .collect();
    let unk = p
        .unk
        .map(|id| p.tokens[id as usize].clone())
        .ok_or_else(|| {
            anyhow::anyhow!("a WordPiece GGUF needs `tokenizer.ggml.unknown_token_id`")
        })?;
    let model = WordPiece::builder()
        .vocab(vocab)
        .unk_token(unk)
        .continuing_subword_prefix(WORDPIECE_CONTINUATION.to_string())
        .max_input_chars_per_word(WORDPIECE_MAX_CHARS)
        .build()
        .map_err(anyhow::Error::msg)?;
    // older converters wrote no flag; llama.cpp's WPM tokenizer lowercased regardless
    let lowercase = values
        .get(LOWERCASE_KEY)
        .map(|v| v.to_bool())
        .transpose()?
        .unwrap_or(true);
    let cls = p.bos.ok_or_else(|| {
        anyhow::anyhow!("a WordPiece GGUF needs its [CLS] as `tokenizer.ggml.bos_token_id`")
    })?;
    let sep = values
        .get(SEPARATOR_KEY)
        .map(|v| v.to_u32())
        .transpose()?
        .unwrap_or(p.eos);
    let (cls_token, sep_token) = (
        p.tokens[cls as usize].clone(),
        p.tokens[sep as usize].clone(),
    );
    let post = TemplateProcessing::builder()
        .try_single(format!("{cls_token}:0 $A:0 {sep_token}:0"))
        .map_err(anyhow::Error::msg)?
        .try_pair(format!(
            "{cls_token}:0 $A:0 {sep_token}:0 $B:1 {sep_token}:1"
        ))
        .map_err(anyhow::Error::msg)?
        .special_tokens(vec![(cls_token, cls), (sep_token, sep)])
        .build()
        .map_err(anyhow::Error::msg)?;
    let mut tokenizer = Tokenizer::new(ModelWrapper::WordPiece(model));
    tokenizer
        .with_normalizer(Some(NormalizerWrapper::BertNormalizer(
            BertNormalizer::new(true, true, None, lowercase),
        )))
        .map_err(anyhow::Error::msg)?;
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::BertPreTokenizer(
        BertPreTokenizer,
    )));
    tokenizer.with_post_processor(Some(processors::PostProcessorWrapper::Template(post)));
    tokenizer.with_decoder(Some(DecoderWrapper::WordPiece(
        decoders::wordpiece::WordPiece::default(),
    )));
    Ok((tokenizer, TokenizerKind::WordPiece))
}

// llama.cpp's name for a SentencePiece Unigram vocabulary (T5, XLM-R) with its precompiled normalizer
const SPM_UNIGRAM_TOKENIZER_MODEL: &str = "t5";
// BitNet b1.58 2B's files predate `tokenizer.ggml.pre`; its tokenizer.json is Llama 3's
const LLAMA3_VOCAB_ARCHITECTURES: [&str; 2] = ["bitnet-b1.58", "bitnet-25"];

// Aion's tokenizer.json has these take the whitespace after them, which no GGUF key says: llama.cpp goes by the architecture
const AION_ARCHITECTURE: &str = "aion";
const AION_STRIPPING_TOKENS: [&str; 10] = [
    "<|assistant|>",
    "<|end|>",
    "<|user|>",
    "<|system|>",
    "<|tool|>",
    "<|/tool|>",
    "<|tool_call|>",
    "<|/tool_call|>",
    "<|tool_response|>",
    "<|tag|>",
];
const CHARSMAP_KEY: &str = "tokenizer.ggml.precompiled_charsmap";
const REMOVE_EXTRA_WHITESPACES_KEY: &str = "tokenizer.ggml.remove_extra_whitespaces";
const ADD_EOS_KEY: &str = "tokenizer.ggml.add_eos_token";
const ADD_SEP_KEY: &str = "tokenizer.ggml.add_sep_token";
const METASPACE: char = '\u{2581}';

/// A SentencePiece Unigram vocabulary with its scores, normalized by the model's precompiled charsmap, split on
/// Metaspace, and wrapped as the GGUF's add_bos / add_eos / add_sep flags say: `<s> $A </s>`, with an XLM-R pair
/// `<s> $A </s> </s> $B </s>`.
fn spm_unigram_tokenizer(
    p: &PropsGGUF,
    values: &HashMap<String, Value>,
) -> Result<(Tokenizer, TokenizerKind)> {
    use tokenizers::normalizers::precompiled::Precompiled;
    use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};
    use tokenizers::processors::template::TemplateProcessing;

    let flag = |key: &str, default: bool| -> Result<bool> {
        Ok(values
            .get(key)
            .map(|v| v.to_bool())
            .transpose()?
            .unwrap_or(default))
    };
    let Some(scores) = p.scores.as_ref() else {
        anyhow::bail!("a SentencePiece Unigram GGUF needs `tokenizer.ggml.scores`");
    };
    let vocab = p
        .tokens
        .iter()
        .cloned()
        .zip(scores.iter().map(|&score| score as f64))
        .collect();
    let model = Unigram::from(
        vocab,
        Some(p.unk.unwrap_or(UGM_DEFAULT_UNK) as usize),
        false,
    )
    .map_err(anyhow::Error::msg)?;
    let charsmap = match values.get(CHARSMAP_KEY) {
        Some(charsmap) => charsmap
            .to_vec()?
            .iter()
            .map(|v| v.to_u8())
            .collect::<std::result::Result<Vec<u8>, _>>()?,
        None => Vec::new(),
    };
    let token = |id: u32| p.tokens[id as usize].clone();
    let (bos, eos) = (
        p.bos.filter(|_| p.add_bos).map(token),
        // T5's files leave it unsaid
        flag(ADD_EOS_KEY, true)?.then(|| token(p.eos)),
    );
    let wrap = |input: &str, type_id: u32, lead: bool| {
        let mut parts = Vec::new();
        if lead && let Some(bos) = &bos {
            parts.push(format!("{bos}:{type_id}"));
        }
        parts.push(format!("{input}:{type_id}"));
        if let Some(eos) = &eos {
            parts.push(format!("{eos}:{type_id}"));
        }
        parts.join(" ")
    };
    // XLM-R's pair repeats the separator before the second segment
    let second = match (&eos, flag(ADD_SEP_KEY, false)?) {
        (Some(eos), true) => format!("{eos}:0 {}", wrap("$B", 0, false)),
        _ => wrap("$B", 1, false),
    };
    let mut specials = Vec::new();
    if let (Some(bos), Some(id)) = (&bos, p.bos) {
        specials.push((bos.clone(), id));
    }
    if let Some(eos) = &eos {
        specials.push((eos.clone(), p.eos));
    }
    let post = TemplateProcessing::builder()
        .try_single(wrap("$A", 0, true))
        .map_err(anyhow::Error::msg)?
        .try_pair(format!("{} {second}", wrap("$A", 0, true)))
        .map_err(anyhow::Error::msg)?
        .special_tokens(specials)
        .build()
        .map_err(anyhow::Error::msg)?;
    let mut tokenizer = Tokenizer::new(ModelWrapper::Unigram(model));
    tokenizer.with_post_processor(Some(processors::PostProcessorWrapper::Template(post)));
    // llama.cpp's UGM normalizer prefixes the first word whenever it merges spaces, whatever add_space_prefix says
    if flag(REMOVE_EXTRA_WHITESPACES_KEY, false)? {
        read_as_words(&mut tokenizer, &charsmap)?;
        return Ok((tokenizer, TokenizerKind::Unigram));
    }
    if !charsmap.is_empty() {
        tokenizer
            .with_normalizer(Some(NormalizerWrapper::Precompiled(
                Precompiled::from(&charsmap).map_err(anyhow::Error::msg)?,
            )))
            .map_err(anyhow::Error::msg)?;
    }
    let prepend = if p.add_space_prefix.unwrap_or(true) {
        PrependScheme::Always
    } else {
        PrependScheme::Never
    };
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Metaspace(Metaspace::new(
        METASPACE, prepend, true,
    ))));
    tokenizer.with_decoder(Some(DecoderWrapper::Metaspace(
        decoders::metaspace::Metaspace::new(METASPACE, prepend, true),
    )));
    Ok((tokenizer, TokenizerKind::Unigram))
}

// TODO: Add support for additional tokenizer models: WordLevel
// https://docs.rs/tokenizers/latest/tokenizers/models/enum.ModelWrapper.html
#[derive(Debug)]
enum TokenizerKind {
    Unigram,
    Bpe,
    WordPiece,
    // RWKV's longest match at each position
    GreedyTrie,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BpePreTokenizerKind {
    Llama3,
    Dbrx,
    Qwen2,
    Gpt2,
    Bloom,
    Starcoder,
    Glm4,
    DeepSeekLlm,
    DeepSeekCoder,
    DeepSeekV3,
    Gpt4O,
    Tekken,
    Falcon,
    KimiK2,
    Youtu,
    Chameleon,
    Cohere2Moe,
    Afmoe,
}

#[derive(Debug)]
struct BpePreTokenizerSpec {
    kind: BpePreTokenizerKind,
    regexes: &'static [&'static str],
    ignore_merges: bool,
    normalize_nfc: bool,
}

fn bpe_pre_tokenizer_spec(pre: Option<&str>) -> Result<BpePreTokenizerSpec> {
    let pre = pre.ok_or_else(|| {
        anyhow::anyhow!(
            "GGUF BPE tokenizer is missing required metadata `tokenizer.ggml.pre`; refusing to guess a pre-tokenizer regex"
        )
    })?;
    let spec = match pre {
        // Jina v5 nano's EuroBERT vocabulary and Falcon 3 / Falcon-H1's take Llama 3's split, as llama.cpp reads them
        "llama3" | "llama-v3" | "llama-bpe" | "lfm2" | "pixtral" | "jina-v5-nano" | "falcon3"
        | "falcon-h1" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Llama3,
            regexes: &[LLAMA3_REGEX],
            ignore_merges: true,
            normalize_nfc: false,
        },
        "minicpm5" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Llama3,
            regexes: MINICPM5_REGEXES,
            ignore_merges: true,
            normalize_nfc: false,
        },
        "dbrx" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Dbrx,
            regexes: &[LLAMA3_REGEX],
            ignore_merges: false,
            normalize_nfc: false,
        },
        "kimi-k2" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::KimiK2,
            regexes: &[KIMI_K2_REGEX],
            ignore_merges: false,
            normalize_nfc: false,
        },
        "qwen2" | "deepseek-r1-qwen" | "stablelm2" | "kormo" | "solar-open" => {
            BpePreTokenizerSpec {
                kind: BpePreTokenizerKind::Qwen2,
                regexes: &[QWEN2_REGEX],
                ignore_merges: false,
                normalize_nfc: false,
            }
        }
        // the tokenizer.json ignores the merges of whole words; llama.cpp does not
        "domyn-edge" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Qwen2,
            regexes: &[QWEN2_REGEX],
            ignore_merges: true,
            normalize_nfc: false,
        },
        "qwen35" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Qwen2,
            regexes: &[QWEN35_REGEX],
            ignore_merges: false,
            normalize_nfc: true,
        },
        // Qwen3.5's vocabulary, tiktoken-encoded: whole-word vocabulary hits skip the merges, no NFC
        "qwen4" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Qwen2,
            regexes: &[QWEN35_REGEX],
            ignore_merges: true,
            normalize_nfc: false,
        },
        // the tokenizer.json normalizes NFC; llama.cpp does not
        "exaone-moe" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Qwen2,
            regexes: &[EXAONE_MOE_REGEX],
            ignore_merges: false,
            normalize_nfc: true,
        },
        // the tokenizer.json normalizes NFC; llama.cpp does not
        "seed-coder" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Qwen2,
            regexes: &[SEED_CODER_REGEX],
            ignore_merges: false,
            normalize_nfc: true,
        },
        // LLaDA's vocabulary hashes to Ling's; the tokenizer.json normalizes NFC, llama.cpp does not
        "bailingmoe" | "bailingmoe2" | "llada-moe" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Qwen2,
            regexes: &[BAILING_MOE_REGEX],
            ignore_merges: false,
            normalize_nfc: true,
        },
        // granite-docling, olmo, exaone4 and jais share llama.cpp's GPT-2 case
        "gpt-2" | "mpt" | "phi-2" | "modern-bert" | "mellum" | "granite-docling" | "olmo"
        | "exaone4" | "jais" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Gpt2,
            regexes: &[GPT2_REGEX],
            ignore_merges: false,
            normalize_nfc: false,
        },
        "bloom" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Bloom,
            regexes: &[BLOOM_REGEX],
            ignore_merges: false,
            normalize_nfc: false,
        },
        "jais-2" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Llama3,
            regexes: &[JAIS2_REGEX],
            ignore_merges: false,
            normalize_nfc: false,
        },
        // Granite 3.x / 4.1 convert as refact and EXAONE 3 as exaone: llama.cpp splits both exactly as starcoder
        "starcoder" | "smollm" | "refact" | "codeshell" | "exaone" | "mellum2" => {
            BpePreTokenizerSpec {
                kind: BpePreTokenizerKind::Starcoder,
                regexes: &["\\p{N}", GPT2_REGEX],
                ignore_merges: false,
                normalize_nfc: false,
            }
        }
        // Command R to Command A split as starcoder does, over composed characters
        "command-r" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Starcoder,
            regexes: &["\\p{N}", GPT2_REGEX],
            ignore_merges: false,
            normalize_nfc: true,
        },
        "cohere2moe" | "tiny_aya" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Cohere2Moe,
            regexes: COHERE2_MOE_REGEXES,
            ignore_merges: false,
            normalize_nfc: false,
        },
        "glm4" | "chatglm-bpe" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Glm4,
            regexes: &[LLAMA3_REGEX],
            // tiktoken's, which some tokens of the ChatGLM vocabulary have no other way to
            ignore_merges: pre == "chatglm-bpe",
            normalize_nfc: false,
        },
        "deepseek-llm" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::DeepSeekLlm,
            regexes: DEEPSEEK_LLM_REGEXES,
            ignore_merges: false,
            normalize_nfc: false,
        },
        "deepseek-coder" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::DeepSeekCoder,
            regexes: DEEPSEEK_CODER_REGEXES,
            ignore_merges: false,
            normalize_nfc: false,
        },
        // JoyAI-LLM is what DeepSeek V4's vocabulary hashes to
        "deepseek-v3" | "hunyuan-dense" | "joyai-llm" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::DeepSeekV3,
            regexes: DEEPSEEK_V3_REGEXES,
            ignore_merges: false,
            normalize_nfc: false,
        },
        "hunyuan" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Qwen2,
            regexes: &[QWEN2_REGEX],
            ignore_merges: false,
            normalize_nfc: false,
        },
        // Inkling 2 is GPT-4o's split (llama.cpp's `inkling2` profile differs only in having no BOS)
        "gpt-4o" | "llama4" | "inkling2" | "talkie" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Gpt4O,
            regexes: &[GPT4O_REGEX],
            ignore_merges: false,
            normalize_nfc: false,
        },
        "falcon" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Falcon,
            regexes: FALCON_REGEXES,
            ignore_merges: false,
            normalize_nfc: false,
        },
        "flint" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::DeepSeekV3,
            regexes: FLINT_REGEXES,
            ignore_merges: false,
            normalize_nfc: false,
        },
        "youtu" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Youtu,
            regexes: YOUTU_REGEXES,
            ignore_merges: false,
            normalize_nfc: false,
        },
        "chameleon" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Chameleon,
            regexes: CHAMELEON_REGEXES,
            ignore_merges: false,
            normalize_nfc: false,
        },
        "afmoe" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Afmoe,
            regexes: AFMOE_REGEXES,
            ignore_merges: false,
            normalize_nfc: false,
        },
        "laguna" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Qwen2,
            regexes: LAGUNA_REGEXES,
            ignore_merges: false,
            normalize_nfc: false,
        },
        // the tokenizer.json normalizes NFC; llama.cpp does not
        "k2-horizon" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Qwen2,
            regexes: &[K2_HORIZON_REGEX],
            ignore_merges: false,
            normalize_nfc: true,
        },
        "spark2_5" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::DeepSeekV3,
            regexes: SPARK2_5_REGEXES,
            ignore_merges: false,
            normalize_nfc: false,
        },
        "tekken" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Tekken,
            regexes: &[TEKKEN_REGEX],
            ignore_merges: true,
            normalize_nfc: false,
        },
        "tekken-num3" => BpePreTokenizerSpec {
            kind: BpePreTokenizerKind::Tekken,
            regexes: &[TEKKEN_NUM3_REGEX],
            ignore_merges: true,
            normalize_nfc: false,
        },
        _ => {
            anyhow::bail!(
                "GGUF BPE pre-tokenizer `{pre}` is not supported for standalone conversion; use the original tokenizer.json or add its exact tokenizer.ggml.pre profile"
            )
        }
    };
    Ok(spec)
}

fn plamo(p: &PropsGGUF, token_types: &[i32], values: &HashMap<String, Value>) -> Result<Tokenizer> {
    let scores = p
        .scores
        .as_ref()
        .filter(|scores| scores.len() == p.tokens.len() && token_types.len() == p.tokens.len())
        .ok_or_else(|| anyhow::anyhow!("a PLaMo tokenizer needs a score and a type per token"))?;
    let tokens = p
        .tokens
        .iter()
        .zip(scores)
        .zip(token_types)
        .map(|((text, &score), &ty)| PlamoToken {
            text: text.clone(),
            score: f64::from(score),
            kind: match ty {
                GGML_TOKEN_TYPE_UNKNOWN => PlamoTokenKind::Unknown,
                GGML_TOKEN_TYPE_BYTE => PlamoTokenKind::Byte,
                GGML_TOKEN_TYPE_NORMAL => PlamoTokenKind::Normal,
                _ => PlamoTokenKind::Control,
            },
        })
        .collect::<Vec<_>>();
    let threshold = |key: &str, default| {
        values
            .get(&format!("tokenizer.ggml.break_around_{key}_threshold"))
            .and_then(|value| value.to_u32().ok())
            .map_or(default, |value| value as usize)
    };
    let runs = (p.model == PLAMO3_TOKENIZER_MODEL).then(|| PlamoRuns {
        spaces: threshold("consecutive_spaces", PlamoRuns::PLAMO3.spaces),
        repeated: threshold("repeated_chars", PlamoRuns::PLAMO3.repeated),
    });
    plamo_tokenizer(&tokens, runs, p.bos.filter(|_| p.add_bos))
}

fn unigram_tokenizer(p: &PropsGGUF) -> Result<(Tokenizer, TokenizerKind)> {
    let PropsGGUF { unk, eos, bos, .. } = *p;
    // Unigram (SentencePiece) default UNK is 0
    let unk = unk.unwrap_or(SPM_DEFAULT_UNK);

    // Create the Tokenizer model:
    let model = {
        let vocab: Vec<(String, f64)> = {
            let Some(s) = p.scores.as_ref() else {
                anyhow::bail!(
                    "`replit` unigram tokenizer is missing required metadata `tokenizer.ggml.scores`"
                );
            };
            let scores = s.iter().cloned().map(|f_32| f_32 as f64);

            p.tokens.iter().cloned().zip(scores).collect()
        };

        Unigram::from(vocab, Some(unk as usize), true).map_err(anyhow::Error::msg)?
    };

    // Decoder + Normalizer config reference:
    // https://github.com/EricLBuehler/mistral.rs/pull/389#discussion_r1630620763
    let decoder = Decoder::Sequence(vec![
        Decoder::Replace("▁", " "),
        Decoder::ByteFallback,
        Decoder::Fuse,
        Decoder::Strip(' ', 1, 0),
    ]);

    let normalizer = Normalizer::Sequence(vec![
        Normalizer::Prepend("▁"),
        Normalizer::Replace(" ", "▁"),
    ]);

    let mut tokenizer: Tokenizer = TokenizerX::new(
        ModelWrapper::Unigram(model),
        Some(decoder),
        Some(normalizer),
    )?;

    // Add special tokens (bos, eos, unk):
    for v in [bos, Some(eos), Some(unk)].iter().flatten() {
        let tk = p.tokens[*v as usize].clone();
        tokenizer
            .add_special_tokens([AddedToken::from(tk.to_string(), true)])
            .map_err(anyhow::Error::msg)?;
    }
    Ok((tokenizer, TokenizerKind::Unigram))
}

fn spm_merges(p: &PropsGGUF, vocab: &BpeVocab) -> Result<BpeMerges> {
    let Some(scores) = p.scores.as_ref() else {
        anyhow::bail!(
            "`{}` tokenizer is missing required metadata `tokenizer.ggml.scores`",
            p.model
        );
    };
    anyhow::ensure!(
        scores.len() == p.tokens.len(),
        "`{}` tokenizer has {} scores for {} tokens",
        p.model,
        scores.len(),
        p.tokens.len()
    );
    let pieces = p
        .tokens
        .iter()
        .map(String::as_str)
        .zip(scores.iter().copied());
    Ok(merges_by_score(&pieces.collect::<Vec<_>>(), vocab))
}

/// Spells the ASCII bytes that `vocab` has no piece for as their characters, where a longer piece is made of them:
/// SentencePiece merges characters it knows as bytes alone, and the BPE model only pieces.
pub(crate) fn spell_merged_bytes<'a>(pieces: impl Iterator<Item = &'a str>, vocab: &mut BpeVocab) {
    let mut merged = [false; 128];
    for piece in pieces.filter(|piece| piece.chars().nth(1).is_some() && !is_byte_piece(piece)) {
        for byte in piece.bytes().filter(u8::is_ascii) {
            merged[usize::from(byte)] = true;
        }
    }
    for byte in (0u8..128).filter(|&byte| merged[usize::from(byte)]) {
        let character = char::from(byte).to_string();
        if !vocab.contains_key(&character)
            && let Some(id) = vocab.remove(&format!("<0x{byte:02X}>"))
        {
            vocab.insert(character, id);
        }
    }
}

fn is_byte_piece(piece: &str) -> bool {
    piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>')
}

/// SentencePiece BPE merges from piece scores, as transformers' SentencePieceExtractor recovers them (stable on ties).
pub(crate) fn merges_by_score(pieces: &[(&str, f32)], vocab: &BpeVocab) -> BpeMerges {
    let mut merges = Vec::new();
    for &(piece, score) in pieces {
        let mut local = piece
            .char_indices()
            .skip(1)
            .filter_map(|(at, _)| {
                let (left, right) = piece.split_at(at);
                Some((vocab.get(left)?, vocab.get(right)?, left, right))
            })
            .collect::<Vec<_>>();
        local.sort_by_key(|&(left, right, _, _)| (*left, *right));
        merges.extend(
            local
                .into_iter()
                .map(|(_, _, left, right)| (score, left.to_string(), right.to_string())),
        );
    }
    // + 0.0 folds -0.0 into 0.0, which Python's sort treats as equal
    merges.sort_by(|a, b| (b.0 + 0.0).total_cmp(&(a.0 + 0.0)));
    merges
        .into_iter()
        .map(|(_, left, right)| (left, right))
        .collect()
}

// llama.cpp's SPM tokenizer merges the best-scoring adjacent pair first, which is BPE over the recovered merges
fn spm_bpe_tokenizer(p: &PropsGGUF) -> Result<(Tokenizer, TokenizerKind)> {
    let mut vocab = AHashMap::new();
    for (i, token) in p.tokens.iter().enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        vocab.insert(token.clone(), i as u32);
    }
    spell_merged_bytes(p.tokens.iter().map(String::as_str), &mut vocab);
    let merges = spm_merges(p, &vocab)?;
    let unk = p.unk.unwrap_or(SPM_DEFAULT_UNK);
    let bpe = BpeBuilder::new()
        .vocab_and_merges(vocab, merges)
        .unk_token(p.tokens[unk as usize].clone())
        .fuse_unk(true)
        .byte_fallback(true)
        .build()
        .map_err(anyhow::Error::msg)?;
    // llama.cpp prepends a space unless the GGUF says not to
    let prefix = p.add_space_prefix.unwrap_or(true);
    let mut decoders = vec![
        Decoder::Replace(SENTENCEPIECE_UNDERLINE, " "),
        Decoder::ByteFallback,
        Decoder::Fuse,
    ];
    let normalizer = if prefix {
        decoders.push(Decoder::Strip(' ', 1, 0));
        Normalizer::Sequence(vec![
            Normalizer::Prepend(SENTENCEPIECE_UNDERLINE),
            Normalizer::Replace(" ", SENTENCEPIECE_UNDERLINE),
        ])
    } else {
        Normalizer::Replace(" ", SENTENCEPIECE_UNDERLINE)
    };
    let mut tokenizer = TokenizerX::new(
        ModelWrapper::BPE(bpe),
        Some(Decoder::Sequence(decoders)),
        Some(normalizer),
    )?;
    if let Some(template) = bos_template(p)? {
        tokenizer.with_post_processor(Some(processors::PostProcessorWrapper::Template(template)));
    }
    for id in [p.bos, Some(p.eos), Some(unk)].into_iter().flatten() {
        tokenizer
            .add_special_tokens([AddedToken::from(p.tokens[id as usize].clone(), true)])
            .map_err(anyhow::Error::msg)?;
    }
    Ok((tokenizer, TokenizerKind::Bpe))
}

fn bpe_tokenizer(p: &PropsGGUF) -> Result<(Tokenizer, TokenizerKind)> {
    let pre_tokenizer = bpe_pre_tokenizer_spec(p.pre.as_deref())?;
    tracing::debug!(
        "Using GGUF BPE pre-tokenizer `{}` as {:?}",
        p.pre.as_deref().unwrap(),
        pre_tokenizer.kind
    );

    let (vocab, mut merges) = bpe_vocab_and_merges(p)?;
    // a tiktoken token that no two others make, which the ChatGLM converter writes as more parts; a space is no byte's
    merges.retain(|(_, right)| !right.contains(' '));
    let PropsGGUF { bos, eos, unk, .. } = *p;

    let mut bpe = BpeBuilder::new()
        .vocab_and_merges(vocab, merges)
        .ignore_merges(pre_tokenizer.ignore_merges);
    if let Some(unk) = unk {
        bpe = bpe.unk_token(p.tokens[unk as usize].to_string());
    };

    let bpe = bpe.build().map_err(anyhow::Error::msg)?;

    let mut tokenizer = TokenizerX::new(
        ModelWrapper::BPE(bpe),
        Some(Decoder::ByteLevel(true, true, true)),
        pre_tokenizer.normalize_nfc.then_some(Normalizer::Nfc),
    )?;

    let mut pre_tokenizers = pre_tokenizer
        .regexes
        .iter()
        .map(|regex| {
            Split::new(
                SplitPattern::Regex((*regex).to_string()),
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .map(PreTokenizerWrapper::Split)
            .map_err(|error| {
                anyhow::anyhow!(
                    "Invalid regex for GGUF BPE pre-tokenizer `{}`: {error}",
                    p.pre.as_deref().unwrap()
                )
            })
        })
        .collect::<Result<Vec<_>>>()?;
    pre_tokenizers.push(PreTokenizerWrapper::ByteLevel(ByteLevel::new(
        false, false, false,
    )));
    tokenizer.with_pre_tokenizer(Some(Sequence::new(pre_tokenizers)));

    tokenizer.with_decoder(Some(decoders::byte_level::ByteLevel::new(
        false, false, false,
    )));
    let byte_level = processors::PostProcessorWrapper::ByteLevel(
        processors::byte_level::ByteLevel::new(false, false, false),
    );
    let post_processor = match bos_template(p)? {
        Some(template) => {
            processors::PostProcessorWrapper::Sequence(processors::sequence::Sequence::new(vec![
                byte_level,
                processors::PostProcessorWrapper::Template(template),
            ]))
        }
        None => byte_level,
    };
    tokenizer.with_post_processor(Some(post_processor));

    for v in [bos, Some(eos), unk].iter().flatten() {
        let tk = p.tokens[*v as usize].clone();
        tokenizer
            .add_special_tokens([AddedToken::from(tk.to_string(), true)])
            .map_err(anyhow::Error::msg)?;
    }

    Ok((tokenizer, TokenizerKind::Bpe))
}

const BOS_PIECE: &str = "bos";

/// The post-processor that starts each text with `bos`.
pub(crate) fn leading_bos(
    bos: u32,
    name: &str,
) -> Result<processors::template::TemplateProcessing> {
    // a template splits its pieces at `:` and spaces, which token names hold (PLaMo's, and DeepSeek's in a GGUF)
    let special = processors::template::SpecialToken::new(
        BOS_PIECE.to_string(),
        vec![bos],
        vec![name.to_string()],
    )
    .map_err(anyhow::Error::msg)?;
    processors::template::TemplateProcessing::builder()
        .try_single(format!("{BOS_PIECE}:0 $A:0"))
        .map_err(anyhow::Error::msg)?
        .try_pair(format!("{BOS_PIECE}:0 $A:0 $B:1"))
        .map_err(anyhow::Error::msg)?
        .special_tokens(vec![special])
        .build()
        .map_err(anyhow::Error::msg)
}

// `<bos> $A`, as a Llama tokenizer.json has it, when the GGUF asks for its BOS
fn bos_template(p: &PropsGGUF) -> Result<Option<processors::template::TemplateProcessing>> {
    let Some(bos) = p.bos.filter(|_| p.add_bos) else {
        return Ok(None);
    };
    leading_bos(bos, &p.tokens[bos as usize]).map(Some)
}

fn bpe_vocab_and_merges(p: &PropsGGUF) -> Result<(BpeVocab, BpeMerges)> {
    // BPE merges have each string item as a space-delimited pair:
    // https://github.com/EricLBuehler/mistral.rs/pull/397#discussion_r1631988370
    let merges = p
        .merges
        .as_ref()
        .ok_or(anyhow::Error::msg("BPE tokenizer must include merges"))?
        .iter()
        .map(|merge| {
            let (left, right) = merge.split_once(' ').ok_or_else(|| {
                anyhow::anyhow!(
                    "Invalid GGUF BPE merge `{merge}`; expected two space-delimited tokens"
                )
            })?;
            anyhow::ensure!(
                !left.is_empty() && !right.is_empty(),
                "Invalid GGUF BPE merge `{merge}`; both tokens must be non-empty"
            );
            Ok((left.to_string(), right.to_string()))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut vocab = AHashMap::new();
    for (i, token) in p.tokens.iter().enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        vocab.insert(token.clone(), i as u32);
    }

    Ok((vocab, merges))
}

fn gemma4_tokenizer(p: &PropsGGUF) -> Result<(Tokenizer, TokenizerKind)> {
    let unk = p.unk.ok_or_else(|| {
        anyhow::anyhow!(
            "`gemma4` BPE tokenizer is missing required metadata `tokenizer.ggml.unknown_token_id`"
        )
    })?;
    let (vocab, merges) = bpe_vocab_and_merges(p)?;
    let bpe = BpeBuilder::new()
        .vocab_and_merges(vocab, merges)
        .unk_token(p.tokens[unk as usize].clone())
        .fuse_unk(true)
        .byte_fallback(true)
        .ignore_merges(false)
        .build()
        .map_err(anyhow::Error::msg)?;

    let normalizer = if p.add_space_prefix.unwrap_or(false) {
        Normalizer::Sequence(vec![
            Normalizer::Prepend(SENTENCEPIECE_UNDERLINE),
            Normalizer::Replace(" ", SENTENCEPIECE_UNDERLINE),
        ])
    } else {
        Normalizer::Replace(" ", SENTENCEPIECE_UNDERLINE)
    };

    let mut tokenizer = TokenizerX::new(
        ModelWrapper::BPE(bpe),
        Some(Decoder::Sequence(vec![
            Decoder::Replace(SENTENCEPIECE_UNDERLINE, " "),
            Decoder::ByteFallback,
            Decoder::Fuse,
        ])),
        Some(normalizer),
    )?;

    let pre_tokenizer = Split::new(
        SplitPattern::String(" ".to_string()),
        SplitDelimiterBehavior::MergedWithPrevious,
        false,
    )
    .map_err(anyhow::Error::msg)?;
    tokenizer.with_pre_tokenizer(Some(pre_tokenizer));

    let post_processor = if p.add_bos {
        let bos = p.bos.ok_or_else(|| {
            anyhow::anyhow!(
                "`gemma4` tokenizer enables `tokenizer.ggml.add_bos_token` but has no `tokenizer.ggml.bos_token_id`"
            )
        })?;
        leading_bos(bos, &p.tokens[bos as usize])?
    } else {
        processors::template::TemplateProcessing::builder()
            .try_single("$A:0")
            .map_err(anyhow::Error::msg)?
            .try_pair("$A:0 $B:1")
            .map_err(anyhow::Error::msg)?
            .build()
            .map_err(anyhow::Error::msg)?
    };
    tokenizer.with_post_processor(Some(post_processor));

    for v in [p.bos, Some(p.eos), Some(unk)].iter().flatten() {
        let tk = p.tokens[*v as usize].clone();
        tokenizer
            .add_special_tokens([AddedToken::from(tk.to_string(), true)])
            .map_err(anyhow::Error::msg)?;
    }

    Ok((tokenizer, TokenizerKind::Bpe))
}

/// mmBERT's tokenizer (Julia-1's) as its `tokenizer.json` builds it: byte-fallback BPE over spaces written as `▁`,
/// split before each `▁` with one always prepended; the vocabulary's control tokens stay whole.
fn mmbert_tokenizer(p: &PropsGGUF, token_types: &[i32]) -> Result<(Tokenizer, TokenizerKind)> {
    use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};
    let unk = p.unk.ok_or_else(|| {
        anyhow::anyhow!(
            "`mmbert` BPE tokenizer is missing required metadata `tokenizer.ggml.unknown_token_id`"
        )
    })?;
    let (vocab, merges) = bpe_vocab_and_merges(p)?;
    let bpe = BpeBuilder::new()
        .vocab_and_merges(vocab, merges)
        .unk_token(p.tokens[unk as usize].clone())
        .fuse_unk(true)
        .byte_fallback(true)
        .ignore_merges(false)
        .build()
        .map_err(anyhow::Error::msg)?;
    let mut tokenizer = TokenizerX::new(
        ModelWrapper::BPE(bpe),
        Some(Decoder::Sequence(vec![
            Decoder::Replace(SENTENCEPIECE_UNDERLINE, " "),
            Decoder::ByteFallback,
            Decoder::Fuse,
        ])),
        Some(Normalizer::Replace(" ", SENTENCEPIECE_UNDERLINE)),
    )?;
    tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Metaspace(Metaspace::new(
        METASPACE,
        PrependScheme::Always,
        true,
    ))));
    let specials = token_types
        .iter()
        .enumerate()
        .filter(|(_, kind)| **kind == GGML_TOKEN_TYPE_CONTROL)
        .map(|(id, _)| AddedToken::from(p.tokens[id].clone(), true))
        .collect::<Vec<_>>();
    tokenizer
        .add_special_tokens(specials)
        .map_err(anyhow::Error::msg)?;
    Ok((tokenizer, TokenizerKind::Bpe))
}

// This is a workaround to have a better builder API.
// Upstream `TokenizerBuilder` is difficult to work with:
// https://github.com/huggingface/tokenizers/issues/1549
struct TokenizerX;

impl TokenizerX {
    #[allow(clippy::new_ret_no_self)]
    fn new<'a>(
        model: ModelWrapper,
        decoder: Option<Decoder<'a>>,
        normalizer: Option<Normalizer<'a>>,
    ) -> Result<Tokenizer> {
        let mut tokenizer = Tokenizer::new(model);

        // Handle local enum to remote enum type:
        if let Some(decoder) = decoder {
            let d = DecoderWrapper::try_from(decoder)?;
            tokenizer.with_decoder(Some(d));
        }
        if let Some(normalizer) = normalizer {
            let n: NormalizerWrapper = NormalizerWrapper::try_from(normalizer)?;
            tokenizer
                .with_normalizer(Some(n))
                .map_err(anyhow::Error::msg)?;
        }

        Ok(tokenizer)
    }
}

// Convenient alternative to upstream:
// https://docs.rs/tokenizers/latest/tokenizers/decoders/enum.DecoderWrapper.html
enum Decoder<'a> {
    ByteFallback,
    Fuse,
    Replace(&'a str, &'a str),
    Strip(char, usize, usize),
    Sequence(Vec<Self>),
    ByteLevel(bool, bool, bool),
}

// Convert into upstream type wrapped enum variants:
impl TryFrom<Decoder<'_>> for DecoderWrapper {
    type Error = anyhow::Error;

    fn try_from(variant: Decoder) -> Result<Self, Self::Error> {
        let value: DecoderWrapper = match variant {
            Decoder::ByteFallback => ByteFallback::default().into(),
            Decoder::Fuse => Fuse::default().into(),
            Decoder::Replace(pattern, content) => Replace::new(pattern, content)
                .map_err(anyhow::Error::msg)?
                .into(),
            Decoder::Strip(content, start, stop) => Strip::new(content, start, stop).into(),
            Decoder::Sequence(decoders) => {
                let seq = decoders
                    .into_iter()
                    .map(DecoderWrapper::try_from)
                    .collect::<Result<Vec<DecoderWrapper>>>()?;

                decoders::sequence::Sequence::new(seq).into()
            }
            Decoder::ByteLevel(add_prefix_space, trim_offsets, use_regex) => {
                ByteLevel::new(add_prefix_space, trim_offsets, use_regex).into()
            }
        };

        Ok(value)
    }
}

// Convenient alternative to upstream:
// https://docs.rs/tokenizers/latest/tokenizers/normalizers/enum.NormalizerWrapper.html
enum Normalizer<'a> {
    Nfc,
    Prepend(&'a str),
    Replace(&'a str, &'a str),
    Sequence(Vec<Self>),
}

impl TryFrom<Normalizer<'_>> for NormalizerWrapper {
    type Error = anyhow::Error;

    fn try_from(variant: Normalizer) -> Result<Self, Self::Error> {
        let value: NormalizerWrapper = match variant {
            Normalizer::Nfc => NFC.into(),
            Normalizer::Prepend(prepend) => Prepend::new(prepend.to_owned()).into(),
            Normalizer::Replace(pattern, content) => Replace::new(pattern, content)
                .map_err(anyhow::Error::msg)?
                .into(),
            Normalizer::Sequence(decoders) => {
                let seq = decoders
                    .into_iter()
                    .map(NormalizerWrapper::try_from)
                    .collect::<Result<Vec<NormalizerWrapper>>>()?;

                normalizers::Sequence::new(seq).into()
            }
        };

        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AddedTokenKind, BpePreTokenizerKind, GGML_TOKEN_TYPE_BYTE, GGML_TOKEN_TYPE_CONTROL,
        GGML_TOKEN_TYPE_NORMAL, GGML_TOKEN_TYPE_USER_DEFINED, MMBERT_PRE_TOKENIZER, PropsGGUF,
        SARVAM_PRE_TOKENIZER, SENTENCEPIECE_UNDERLINE, added_token_kind, bpe_pre_tokenizer_spec,
        bpe_tokenizer, convert_gguf_metadata_to_hf_tokenizer, gemma4_tokenizer, mmbert_tokenizer,
        spm_bpe_tokenizer, validate_external_gguf_tokenizer,
    };
    use anyhow::Result;
    use hf_hub::{Repo, RepoType, api::sync::ApiBuilder};
    use inference_nn::utils::tokenizer::tokenizer_from_file;
    use inference_tensor::quantized::gguf_file::Value;
    use std::collections::HashMap;
    use tokenizers::Tokenizer;

    #[derive(Debug)]
    enum TokenizerType {
        /// Mistral v0.1 tokenizer
        Llama,
        Gpt2,
    }

    fn get_gguf_tokenizer(tokenizer: TokenizerType) -> Result<Tokenizer> {
        match tokenizer {
            TokenizerType::Llama => {
                let api = ApiBuilder::new().with_progress(true).build().unwrap();
                let api = api.repo(Repo::with_revision(
                    "EricB/mistralrs_tests".to_string(),
                    RepoType::Model,
                    "main".to_string(),
                ));

                let filename = api.get("llama_gguf_tokenizer.json").unwrap();
                let tokenizer = tokenizer_from_file(filename.as_ref()).expect("Valid tokenizer");
                Ok(tokenizer)
            }
            TokenizerType::Gpt2 => {
                let api = ApiBuilder::new().with_progress(true).build().unwrap();
                let api = api.repo(Repo::with_revision(
                    "EricB/mistralrs_tests".to_string(),
                    RepoType::Model,
                    "main".to_string(),
                ));

                let filename = api.get("gpt2_gguf_tokenizer.json").unwrap();
                let tokenizer = tokenizer_from_file(filename.as_ref()).expect("Valid tokenizer");
                Ok(tokenizer)
            }
        }
    }

    fn get_hf_tokenizer(tokenizer: TokenizerType) -> Result<Tokenizer> {
        match tokenizer {
            TokenizerType::Llama => {
                let api = ApiBuilder::new().with_progress(true).build().unwrap();
                let api = api.repo(Repo::with_revision(
                    "EricB/mistralrs_tests".to_string(),
                    RepoType::Model,
                    "main".to_string(),
                ));

                let tokenizer_filename = api.get("tokenizer.json").unwrap();
                Ok(tokenizer_from_file(tokenizer_filename.as_ref()).unwrap())
            }
            TokenizerType::Gpt2 => {
                let api = ApiBuilder::new().with_progress(true).build().unwrap();
                let api = api.repo(Repo::with_revision(
                    "EricB/mistralrs_tests".to_string(),
                    RepoType::Model,
                    "main".to_string(),
                ));

                let tokenizer_filename = api.get("tokenizer_gpt2.json").unwrap();
                Ok(tokenizer_from_file(tokenizer_filename.as_ref()).unwrap())
            }
        }
    }

    // Content based upon https://github.com/ggerganov/llama.cpp/blob/master/tests/test-tokenizer-random.py#L99-L161
    fn get_test_passage() -> String {
        let passage = "Hello, world! \n🚀 (normal) 😶‍🌫️ (compound emoji, zwj sequence) ✅ (emoji as single token)\n你好世界！\nNǐ hǎo shìjiè!";

        passage.to_owned()
    }

    // The provided passage should encode and decode back into the same passage string:
    fn codec_roundtrip(
        tokenizer: &Tokenizer,
        passage: &str,
        add_special_tokens: bool,
    ) -> Result<String> {
        let tokenized = tokenizer
            .encode_fast(passage, add_special_tokens)
            .map_err(anyhow::Error::msg)?;

        // NOTE: The special tokens bool param meaning differs between encode() / decode():
        decode(tokenizer, tokenized.get_ids(), !add_special_tokens)
    }

    fn decode(
        tokenizer: &Tokenizer,
        token_ids: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String> {
        tokenizer
            .decode(token_ids, skip_special_tokens)
            .map_err(anyhow::Error::msg)
    }

    fn test_bpe_props(pre: Option<&str>) -> PropsGGUF {
        PropsGGUF {
            model: "gpt2".to_string(),
            pre: pre.map(str::to_string),
            tokens: ["<eos>", "a", "b", "ab"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            added_tokens: None,
            scores: None,
            merges: Some(Vec::new()),
            unk: None,
            bos: None,
            eos: 0,
            add_bos: false,
            add_space_prefix: Some(false),
        }
    }

    fn tokenizer_with_tokens(tokens: &[&str]) -> Tokenizer {
        let mut props = test_bpe_props(Some("gpt-2"));
        props.tokens = tokens.iter().map(|token| (*token).to_string()).collect();
        bpe_tokenizer(&props).unwrap().0
    }

    fn tokenizer_metadata(tokens: &[&str]) -> HashMap<String, Value> {
        HashMap::from([
            (
                "tokenizer.ggml.tokens".to_string(),
                Value::Array(
                    tokens
                        .iter()
                        .map(|token| Value::String((*token).to_string()))
                        .collect(),
                ),
            ),
            ("tokenizer.ggml.bos_token_id".to_string(), Value::U32(1)),
            ("tokenizer.ggml.eos_token_id".to_string(), Value::U32(0)),
            ("tokenizer.ggml.unknown_token_id".to_string(), Value::U32(2)),
        ])
    }

    #[test]
    fn a_plamo2_file_without_the_bos_key_still_adds_it() -> Result<()> {
        let pieces = [("<|plamo:unk|>", 2), ("<|plamo:bos|>", 3), ("a", 1)];
        let array = |values: Vec<Value>| Value::Array(values);
        let mut values: HashMap<String, Value> = [
            ("model", Value::String("plamo2".to_string())),
            (
                "tokens",
                array(
                    pieces
                        .map(|(text, _)| Value::String(text.to_string()))
                        .to_vec(),
                ),
            ),
            ("scores", array(vec![Value::F32(-1.0); pieces.len()])),
            (
                "token_type",
                array(pieces.map(|(_, kind)| Value::I32(kind)).to_vec()),
            ),
            ("bos_token_id", Value::U32(1)),
            ("eos_token_id", Value::U32(1)),
        ]
        .into_iter()
        .map(|(key, value)| (format!("tokenizer.ggml.{key}"), value))
        .collect();
        let ids = |values: &HashMap<String, Value>| -> Result<Vec<u32>> {
            let tokenizer = convert_gguf_metadata_to_hf_tokenizer(values)?.tokenizer;
            let encoding = tokenizer.encode("a", true).map_err(anyhow::Error::msg)?;
            Ok(encoding.get_ids().to_vec())
        };
        assert_eq!(ids(&values)?, [1, 2]);
        values.insert(
            "tokenizer.ggml.add_bos_token".to_string(),
            Value::Bool(false),
        );
        assert_eq!(ids(&values)?, [2]);
        Ok(())
    }

    #[test]
    fn accepts_matching_external_tokenizer_and_preserves_special_tokens() {
        let tokens = ["<eos>", "a", "b", "ab"];
        let conversion = validate_external_gguf_tokenizer(
            tokenizer_with_tokens(&tokens),
            &tokenizer_metadata(&tokens),
        )
        .unwrap();

        assert_eq!(conversion.bos.as_deref(), Some("a"));
        assert_eq!(conversion.eos.as_deref(), Some("<eos>"));
        assert_eq!(conversion.unk.as_deref(), Some("b"));
    }

    // a base model's tokenizer.json without its BOS (Gemma 4's leaves it to the tokenizer class) gets the GGUF's
    #[test]
    fn an_external_tokenizer_adds_the_bos_the_gguf_asks_for() {
        let tokens = ["<eos>", "a", "b", "ab"];
        let mut metadata = tokenizer_metadata(&tokens);
        let without = validate_external_gguf_tokenizer(tokenizer_with_tokens(&tokens), &metadata)
            .unwrap()
            .tokenizer;
        let text = without.encode_fast("ab", false).unwrap().get_ids().to_vec();
        let with_bos = [&[1][..], &text].concat();
        assert_eq!(without.encode_fast("ab", true).unwrap().get_ids(), text);
        metadata.insert(
            "tokenizer.ggml.add_bos_token".to_string(),
            Value::Bool(true),
        );
        let with = validate_external_gguf_tokenizer(tokenizer_with_tokens(&tokens), &metadata)
            .unwrap()
            .tokenizer;
        assert_eq!(with.encode_fast("ab", true).unwrap().get_ids(), with_bos);
        assert_eq!(with.encode_fast("ab", false).unwrap().get_ids(), text);
        // a tokenizer that already adds it keeps one
        let again = validate_external_gguf_tokenizer(with, &metadata)
            .unwrap()
            .tokenizer;
        assert_eq!(again.encode_fast("ab", true).unwrap().get_ids(), with_bos);
    }

    #[test]
    fn rejects_external_tokenizer_with_remapped_ids() {
        let metadata = tokenizer_metadata(&["<eos>", "a", "b", "ab"]);
        let error = validate_external_gguf_tokenizer(
            tokenizer_with_tokens(&["<eos>", "b", "a", "ab"]),
            &metadata,
        )
        .err()
        .expect("remapped tokenizer must fail");

        assert!(error.to_string().contains("token ID 1"));
    }

    #[test]
    fn rejects_external_tokenizer_with_different_vocab_size() {
        let metadata = tokenizer_metadata(&["<eos>", "a", "b", "ab"]);
        let larger = validate_external_gguf_tokenizer(
            tokenizer_with_tokens(&["<eos>", "a", "b", "ab", "extra"]),
            &metadata,
        )
        .err()
        .expect("a larger vocabulary must fail");
        assert!(larger.to_string().contains("vocabulary has"));
        // a smaller one passes only when the GGUF's rest is padding
        let smaller = validate_external_gguf_tokenizer(
            tokenizer_with_tokens(&["<eos>", "a", "b"]),
            &metadata,
        )
        .err()
        .expect("a smaller vocabulary short of a real token must fail");
        assert!(smaller.to_string().contains("token ID 3"));
    }

    // llama.cpp pads to the embedding's rows and writes U+2581 as a space in special tokens
    #[test]
    fn accepts_an_external_tokenizer_short_of_the_padding_and_spelling_spaces_as_marks() {
        let ours = ["<eos>", "<\u{2581}begin\u{2581}>", "b", "ab"];
        let metadata = tokenizer_metadata(&["<eos>", "< begin >", "b", "ab", "[PAD4]", "[PAD5]"]);
        let conversion =
            validate_external_gguf_tokenizer(tokenizer_with_tokens(&ours), &metadata).unwrap();
        assert_eq!(conversion.bos.as_deref(), Some("<\u{2581}begin\u{2581}>"));
        assert_eq!(conversion.eos.as_deref(), Some("<eos>"));
        let shuffled = tokenizer_metadata(&["<eos>", "< begin >", "b", "ab", "[PAD5]", "[PAD4]"]);
        assert!(validate_external_gguf_tokenizer(tokenizer_with_tokens(&ours), &shuffled).is_err());
    }

    #[test]
    fn rejects_invalid_gguf_special_token_metadata() {
        let tokens = ["<eos>", "a", "b", "ab"];
        let mut metadata = tokenizer_metadata(&tokens);
        metadata.insert("tokenizer.ggml.eos_token_id".to_string(), Value::U32(4));
        let error = validate_external_gguf_tokenizer(tokenizer_with_tokens(&tokens), &metadata)
            .err()
            .expect("out-of-range special token must fail");

        assert!(error.to_string().contains("out of bounds"));
    }

    fn gemma4_props(add_bos: bool, add_space_prefix: bool) -> PropsGGUF {
        PropsGGUF {
            model: "gemma4".to_string(),
            pre: None,
            tokens: [
                "<pad>",
                "<eos>",
                "<bos>",
                "<unk>",
                "h",
                "e",
                "l",
                "o",
                "\u{2581}",
                "w",
                "r",
                "d",
                "he",
                "hel",
                "hell",
                "hello",
                "\u{2581}w",
                "\u{2581}wo",
                "\u{2581}wor",
                "\u{2581}worl",
                "\u{2581}world",
                "<0xF0>",
                "<0x9F>",
                "<0x9A>",
                "<0x80>",
            ]
            .into_iter()
            .map(str::to_string)
            .collect(),
            added_tokens: None,
            scores: None,
            merges: Some(
                [
                    "h e",
                    "he l",
                    "hel l",
                    "hell o",
                    "\u{2581} w",
                    "\u{2581}w o",
                    "\u{2581}wo r",
                    "\u{2581}wor l",
                    "\u{2581}worl d",
                ]
                .into_iter()
                .map(str::to_string)
                .collect(),
            ),
            unk: Some(3),
            bos: Some(2),
            eos: 1,
            add_bos,
            add_space_prefix: Some(add_space_prefix),
        }
    }

    // mmBERT (Julia-1): an escaped space always leads the text, every word splits at one, and a control token stays whole
    #[test]
    fn mmbert_prepends_and_splits_at_escaped_spaces() -> Result<()> {
        let props = PropsGGUF {
            model: "gpt2".to_string(),
            pre: Some(MMBERT_PRE_TOKENIZER.to_string()),
            ..gemma4_props(false, false)
        };
        let mut token_types = vec![1; props.tokens.len()];
        token_types[..3].fill(GGML_TOKEN_TYPE_CONTROL);
        let (tokenizer, _) = mmbert_tokenizer(&props, &token_types)?;
        for (text, expected_ids) in [
            ("hello", vec![8, 15]),
            ("hello world", vec![8, 15, 20]),
            ("<bos>hello", vec![2, 8, 15]),
        ] {
            let encoding = tokenizer
                .encode_fast(text, false)
                .map_err(anyhow::Error::msg)?;
            assert_eq!(encoding.get_ids(), expected_ids, "{text}");
        }
        Ok(())
    }

    // Sarvam-30B: Gemma 4's pipeline under GPT-2's name, its added runs of escaped spaces written as spaces
    #[test]
    fn sarvam_merges_find_the_runs_of_spaces_the_converter_unescaped() -> Result<()> {
        let mut props = gemma4_props(false, false);
        props.tokens.push("  ".to_string());
        let merges = props.merges.iter().flatten().cloned();
        let merges = merges.chain(["\u{2581} \u{2581}".to_string()]);
        let string = |value: &str| Value::String(value.to_string());
        let mut token_types = vec![1; props.tokens.len()];
        token_types[props.tokens.len() - 1] = GGML_TOKEN_TYPE_USER_DEFINED;
        let values = HashMap::from(
            [
                ("model", string("gpt2")),
                ("pre", string(SARVAM_PRE_TOKENIZER)),
                (
                    "tokens",
                    Value::Array(props.tokens.iter().map(|token| string(token)).collect()),
                ),
                (
                    "merges",
                    Value::Array(merges.map(|merge| string(&merge)).collect()),
                ),
                (
                    "token_type",
                    Value::Array(token_types.into_iter().map(Value::I32).collect()),
                ),
                ("eos_token_id", Value::U32(1)),
                ("unknown_token_id", Value::U32(3)),
            ]
            .map(|(key, value)| (format!("tokenizer.ggml.{key}"), value)),
        );
        let tokenizer = convert_gguf_metadata_to_hf_tokenizer(&values)?.tokenizer;
        let encoding = tokenizer
            .encode_fast("hello  hello", false)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(encoding.get_ids(), [15, 25, 15]);
        Ok(())
    }

    #[test]
    fn gemma4_pipeline_matches_reference_shape_and_roundtrips() -> Result<()> {
        let (tokenizer, _) = gemma4_tokenizer(&gemma4_props(false, false))?;
        let cases = [
            ("hello", vec![15]),
            (" hello", vec![8, 15]),
            ("hello world", vec![15, 20]),
            ("hello  world", vec![15, 8, 20]),
            ("hello \u{1f680}", vec![15, 8, 21, 22, 23, 24]),
        ];

        for (text, expected_ids) in cases {
            let encoding = tokenizer
                .encode_fast(text, false)
                .map_err(anyhow::Error::msg)?;
            assert_eq!(encoding.get_ids(), expected_ids);
            assert_eq!(
                tokenizer
                    .decode(encoding.get_ids(), false)
                    .map_err(anyhow::Error::msg)?,
                text
            );
        }

        let config: serde_json::Value =
            serde_json::from_str(&tokenizer.to_string(false).map_err(anyhow::Error::msg)?)?;
        assert_eq!(config["normalizer"]["type"], "Replace");
        assert_eq!(config["normalizer"]["pattern"]["String"], " ");
        assert_eq!(config["normalizer"]["content"], SENTENCEPIECE_UNDERLINE);
        assert_eq!(config["pre_tokenizer"]["type"], "Split");
        assert_eq!(config["pre_tokenizer"]["behavior"], "MergedWithPrevious");
        assert_eq!(config["model"]["type"], "BPE");
        assert_eq!(config["model"]["unk_token"], "<unk>");
        assert_eq!(config["model"]["fuse_unk"], true);
        assert_eq!(config["model"]["byte_fallback"], true);
        assert_eq!(config["model"]["ignore_merges"], false);
        assert_eq!(config["decoder"]["type"], "Sequence");
        assert_eq!(config["decoder"]["decoders"][0]["type"], "Replace");
        assert_eq!(config["decoder"]["decoders"][1]["type"], "ByteFallback");
        assert_eq!(config["decoder"]["decoders"][2]["type"], "Fuse");
        assert_eq!(config["post_processor"]["type"], "TemplateProcessing");
        assert_eq!(config["post_processor"]["single"][0]["Sequence"]["id"], "A");
        Ok(())
    }

    #[test]
    fn gemma4_honors_bos_and_space_prefix_metadata() -> Result<()> {
        let (without_bos, _) = gemma4_tokenizer(&gemma4_props(false, false))?;
        let encoding = without_bos
            .encode_fast("hello", true)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(encoding.get_ids(), &[15]);

        let (with_bos, _) = gemma4_tokenizer(&gemma4_props(true, false))?;
        let encoding = with_bos
            .encode_fast("hello", false)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(encoding.get_ids(), &[15]);
        let encoding = with_bos
            .encode_fast("hello", true)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(encoding.get_ids(), &[2, 15]);

        let pair = with_bos
            .encode(("hello", "hello"), true)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(pair.get_ids(), &[2, 15, 15]);
        assert_eq!(pair.get_type_ids(), &[0, 0, 1]);

        let (with_prefix, _) = gemma4_tokenizer(&gemma4_props(false, true))?;
        let encoding = with_prefix
            .encode_fast("hello", false)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(encoding.get_ids(), &[8, 15]);
        Ok(())
    }

    // Exact for a GGUF with ranked scores (Gemma 3); constant-score vocabularies (Llama 2 converts) can split ties apart
    #[test]
    #[ignore = "requires local SentencePiece tokenizer.json and GGUF paths"]
    fn sentencepiece_local_gguf_matches_hf_tokenizer() -> Result<()> {
        let hf_path = std::env::var("INFERENCE_RS_SPM_TOKENIZER_JSON")
            .map_err(|_| anyhow::anyhow!("INFERENCE_RS_SPM_TOKENIZER_JSON is not set"))?;
        let gguf_path = std::env::var("INFERENCE_RS_SPM_GGUF")
            .map_err(|_| anyhow::anyhow!("INFERENCE_RS_SPM_GGUF is not set"))?;
        let hf = tokenizer_from_file(hf_path.as_ref())?;
        let archive = inference_quant::GgufArchive::open_file(gguf_path)?;
        let gguf = convert_gguf_metadata_to_hf_tokenizer(archive.metadata())?.tokenizer;
        let readme = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../README.md"),
        )?;
        let passages = [
            "hello world",
            "hello  world",
            " leading and trailing ",
            get_test_passage().as_str(),
            readme.as_str(),
        ]
        .map(str::to_string);
        for passage in passages {
            let expected = hf
                .encode_fast(passage.as_str(), false)
                .map_err(anyhow::Error::msg)?;
            let actual = gguf
                .encode_fast(passage.as_str(), false)
                .map_err(anyhow::Error::msg)?;
            assert_eq!(actual.get_ids(), expected.get_ids(), "{passage:.40?}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires local Gemma 4 tokenizer.json and GGUF paths"]
    fn gemma4_local_gguf_matches_hf_tokenizer() -> Result<()> {
        let hf_path = std::env::var("INFERENCE_RS_GEMMA4_TOKENIZER_JSON")
            .map_err(|_| anyhow::anyhow!("INFERENCE_RS_GEMMA4_TOKENIZER_JSON is not set"))?;
        let gguf_path = std::env::var("INFERENCE_RS_GEMMA4_GGUF")
            .map_err(|_| anyhow::anyhow!("INFERENCE_RS_GEMMA4_GGUF is not set"))?;
        let hf = tokenizer_from_file(hf_path.as_ref())?;
        let archive = inference_quant::GgufArchive::open_file(gguf_path)?;
        let gguf = convert_gguf_metadata_to_hf_tokenizer(archive.metadata())?.tokenizer;
        assert_eq!(
            gguf.get_added_tokens_decoder(),
            hf.get_added_tokens_decoder()
        );

        let passages = [
            "",
            "hello",
            " hello",
            "hello world",
            "hello  world",
            "Hello, world! \n\u{1f680} \u{1f636}\u{200d}\u{1f32b}\u{fe0f} \u{4f60}\u{597d}\u{4e16}\u{754c}\u{ff01}",
            "\u{e9} e\u{301}",
            "<bos>hello<eos>",
        ];
        for passage in passages {
            for add_special_tokens in [false, true] {
                let expected = hf
                    .encode_fast(passage, add_special_tokens)
                    .map_err(anyhow::Error::msg)?;
                let actual = gguf
                    .encode_fast(passage, add_special_tokens)
                    .map_err(anyhow::Error::msg)?;
                assert_eq!(actual.get_ids(), expected.get_ids(), "{passage:?}");
                assert_eq!(
                    actual.get_type_ids(),
                    expected.get_type_ids(),
                    "{passage:?}"
                );
                assert_eq!(
                    gguf.decode(actual.get_ids(), false)
                        .map_err(anyhow::Error::msg)?,
                    hf.decode(expected.get_ids(), false)
                        .map_err(anyhow::Error::msg)?,
                    "{passage:?}"
                );
                assert_eq!(
                    gguf.decode(actual.get_ids(), true)
                        .map_err(anyhow::Error::msg)?,
                    hf.decode(expected.get_ids(), true)
                        .map_err(anyhow::Error::msg)?,
                    "{passage:?}"
                );
            }
        }

        let expected = hf
            .encode(("hello", "world"), true)
            .map_err(anyhow::Error::msg)?;
        let actual = gguf
            .encode(("hello", "world"), true)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(actual.get_ids(), expected.get_ids());
        assert_eq!(actual.get_type_ids(), expected.get_type_ids());
        Ok(())
    }

    #[test]
    fn bpe_pre_tokenizer_profiles_cover_normal_families() -> Result<()> {
        let cases = [
            ("llama3", BpePreTokenizerKind::Llama3, true, false, 1),
            ("llama-bpe", BpePreTokenizerKind::Llama3, true, false, 1),
            ("jina-v5-nano", BpePreTokenizerKind::Llama3, true, false, 1),
            ("falcon-h1", BpePreTokenizerKind::Llama3, true, false, 1),
            ("lfm2", BpePreTokenizerKind::Llama3, true, false, 1),
            ("minicpm5", BpePreTokenizerKind::Llama3, true, false, 2),
            ("dbrx", BpePreTokenizerKind::Dbrx, false, false, 1),
            ("qwen2", BpePreTokenizerKind::Qwen2, false, false, 1),
            ("kormo", BpePreTokenizerKind::Qwen2, false, false, 1),
            ("solar-open", BpePreTokenizerKind::Qwen2, false, false, 1),
            ("domyn-edge", BpePreTokenizerKind::Qwen2, true, false, 1),
            ("qwen35", BpePreTokenizerKind::Qwen2, false, true, 1),
            ("qwen4", BpePreTokenizerKind::Qwen2, true, false, 1),
            ("bailingmoe", BpePreTokenizerKind::Qwen2, false, true, 1),
            ("bailingmoe2", BpePreTokenizerKind::Qwen2, false, true, 1),
            ("llada-moe", BpePreTokenizerKind::Qwen2, false, true, 1),
            ("gpt-2", BpePreTokenizerKind::Gpt2, false, false, 1),
            ("phi-2", BpePreTokenizerKind::Gpt2, false, false, 1),
            ("jais", BpePreTokenizerKind::Gpt2, false, false, 1),
            ("bloom", BpePreTokenizerKind::Bloom, false, false, 1),
            ("jais-2", BpePreTokenizerKind::Llama3, false, false, 1),
            (
                "granite-docling",
                BpePreTokenizerKind::Gpt2,
                false,
                false,
                1,
            ),
            ("starcoder", BpePreTokenizerKind::Starcoder, false, false, 2),
            ("smollm", BpePreTokenizerKind::Starcoder, false, false, 2),
            ("refact", BpePreTokenizerKind::Starcoder, false, false, 2),
            ("codeshell", BpePreTokenizerKind::Starcoder, false, false, 2),
            ("stablelm2", BpePreTokenizerKind::Qwen2, false, false, 1),
            ("command-r", BpePreTokenizerKind::Starcoder, false, true, 2),
            (
                "cohere2moe",
                BpePreTokenizerKind::Cohere2Moe,
                false,
                false,
                2,
            ),
            ("tiny_aya", BpePreTokenizerKind::Cohere2Moe, false, false, 2),
            ("glm4", BpePreTokenizerKind::Glm4, false, false, 1),
            ("chatglm-bpe", BpePreTokenizerKind::Glm4, true, false, 1),
            (
                "deepseek-llm",
                BpePreTokenizerKind::DeepSeekLlm,
                false,
                false,
                6,
            ),
            (
                "deepseek-coder",
                BpePreTokenizerKind::DeepSeekCoder,
                false,
                false,
                5,
            ),
            (
                "deepseek-v3",
                BpePreTokenizerKind::DeepSeekV3,
                false,
                false,
                3,
            ),
            (
                "hunyuan-dense",
                BpePreTokenizerKind::DeepSeekV3,
                false,
                false,
                3,
            ),
            (
                "joyai-llm",
                BpePreTokenizerKind::DeepSeekV3,
                false,
                false,
                3,
            ),
            ("hunyuan", BpePreTokenizerKind::Qwen2, false, false, 1),
            ("falcon", BpePreTokenizerKind::Falcon, false, false, 3),
            ("gpt-4o", BpePreTokenizerKind::Gpt4O, false, false, 1),
            ("inkling2", BpePreTokenizerKind::Gpt4O, false, false, 1),
            ("tekken", BpePreTokenizerKind::Tekken, true, false, 1),
            ("tekken-num3", BpePreTokenizerKind::Tekken, true, false, 1),
            ("afmoe", BpePreTokenizerKind::Afmoe, false, false, 4),
            ("laguna", BpePreTokenizerKind::Qwen2, false, false, 2),
            ("k2-horizon", BpePreTokenizerKind::Qwen2, false, true, 1),
            ("spark2_5", BpePreTokenizerKind::DeepSeekV3, false, false, 3),
            ("youtu", BpePreTokenizerKind::Youtu, false, false, 2),
            ("chameleon", BpePreTokenizerKind::Chameleon, false, false, 6),
        ];

        for (pre, kind, ignore_merges, normalize_nfc, regex_count) in cases {
            let spec = bpe_pre_tokenizer_spec(Some(pre))?;
            assert_eq!(spec.kind, kind, "{pre}");
            assert_eq!(spec.ignore_merges, ignore_merges, "{pre}");
            assert_eq!(spec.normalize_nfc, normalize_nfc, "{pre}");
            assert_eq!(spec.regexes.len(), regex_count, "{pre}");
            bpe_tokenizer(&test_bpe_props(Some(pre)))?;
        }
        Ok(())
    }

    #[test]
    fn chameleon_splits_as_its_tokenizer_json_does() -> Result<()> {
        use tokenizers::{
            OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer, PreTokenizerWrapper,
            SplitDelimiterBehavior,
            pre_tokenizers::{
                byte_level::ByteLevel,
                digits::Digits,
                punctuation::Punctuation,
                sequence::Sequence,
                split::{Split, SplitPattern},
            },
        };
        let split = |pattern: &str| -> Result<PreTokenizerWrapper> {
            Split::new(
                SplitPattern::Regex(pattern.to_string()),
                SplitDelimiterBehavior::Isolated,
                false,
            )
            .map(PreTokenizerWrapper::Split)
            .map_err(anyhow::Error::msg)
        };
        let published = Sequence::new(vec![
            split("<sentinel:[0-9]+>")?,
            split("(IMGIMG)((A|B|C|D|E|F|G|H|I){1,4})Z")?,
            split("([\t\n]|    |  )")?,
            Digits::new(true).into(),
            Punctuation::new(SplitDelimiterBehavior::Isolated).into(),
            ByteLevel::new(false, false, true).into(),
        ]);
        let pieces = |splitter: &dyn Fn(&mut PreTokenizedString) -> tokenizers::Result<()>| {
            let text = "It's <sentinel:12>IMGIMGABZ:\n\n    if x_1 >= 20.5:\t\"\u{bd} \u{e9}t\u{e9}\u{2026}\"   $3 \u{4f60}\u{597d}\u{ff01} ";
            let mut text = PreTokenizedString::from(text);
            splitter(&mut text).map_err(anyhow::Error::msg)?;
            anyhow::Ok(
                text.get_splits(OffsetReferential::Original, OffsetType::Byte)
                    .into_iter()
                    .map(|(piece, ..)| piece.to_string())
                    .collect::<Vec<_>>(),
            )
        };
        let (tokenizer, _) = bpe_tokenizer(&test_bpe_props(Some("chameleon")))?;
        let ours = tokenizer.get_pre_tokenizer().expect("a BPE pre-tokenizer");
        assert_eq!(
            pieces(&|text| ours.pre_tokenize(text))?,
            pieces(&|text| published.pre_tokenize(text))?
        );
        Ok(())
    }

    // the pieces each published tokenizer.json splits the text into
    #[test]
    fn splits_as_the_published_tokenizers_do() -> Result<()> {
        use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer};
        const TEXT: &str = "It's 1234567!\n\n\r a..b \u{e44}\u{e17}\u{e22}ab e\u{301}x";
        const PUBLISHED: [(&str, &str); 5] = [
            (
                "gpt-4o",
                "It's| |123|456|7|!\n\n\r| a|..|b| \u{e44}\u{e17}\u{e22}ab| e\u{301}x",
            ),
            (
                "afmoe",
                "It|'s| |1|234|567|!\n\n\r| a|..|b| |\u{e44}\u{e17}\u{e22}|ab| e\u{301}x",
            ),
            (
                "laguna",
                "It|'s| |1|2|3|4|5|6|7|!|\n\n\r| a|..|b| \u{e44}\u{e17}\u{e22}ab| e|\u{301}x",
            ),
            (
                "k2-horizon",
                "It|'s| |123|456|7|!\n\n\r| a|..|b| \u{e44}\u{e17}\u{e22}ab| e\u{301}x",
            ),
            (
                "spark2_5",
                "It|'s| |1|2|3|4|5|6|7|!|\n|\n|\r| a|..|b| \u{e44}\u{e17}\u{e22}ab| e\u{301}x",
            ),
        ];
        for (pre, published) in PUBLISHED {
            let (tokenizer, _) = bpe_tokenizer(&test_bpe_props(Some(pre)))?;
            let splitter = tokenizer.get_pre_tokenizer().expect("a BPE pre-tokenizer");
            let mut text = PreTokenizedString::from(TEXT);
            splitter
                .pre_tokenize(&mut text)
                .map_err(anyhow::Error::msg)?;
            let pieces: Vec<_> = text
                .get_splits(OffsetReferential::Original, OffsetType::Byte)
                .into_iter()
                .map(|(_, (start, end), _)| &TEXT[start..end])
                .collect();
            assert_eq!(pieces, published.split('|').collect::<Vec<_>>(), "{pre}");
        }
        Ok(())
    }

    #[test]
    fn llama3_and_lfm2_enable_ignore_merges() -> Result<()> {
        for pre in ["llama3", "lfm2"] {
            let (tokenizer, _) = bpe_tokenizer(&test_bpe_props(Some(pre)))?;
            let encoding = tokenizer
                .encode_fast("ab", false)
                .map_err(anyhow::Error::msg)?;
            assert_eq!(encoding.get_ids(), &[3], "{pre}");
        }

        let (tokenizer, _) = bpe_tokenizer(&test_bpe_props(Some("qwen2")))?;
        let encoding = tokenizer
            .encode_fast("ab", false)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(encoding.get_ids(), &[1, 2]);
        Ok(())
    }

    // llama.cpp prepends a BPE GGUF's BOS when `add_bos_token` says so (Llama 3, Nemotron-H); special tokens only
    #[test]
    fn a_bpe_gguf_adds_its_bos_when_it_asks() -> Result<()> {
        let mut props = test_bpe_props(Some("llama3"));
        props.tokens.push("<begin of text>".to_string());
        props.bos = Some(4);
        let ids = |props: &PropsGGUF, add_special| -> Result<Vec<u32>> {
            let (tokenizer, _) = bpe_tokenizer(props)?;
            let encoding = tokenizer
                .encode_fast("ab", add_special)
                .map_err(anyhow::Error::msg)?;
            Ok(encoding.get_ids().to_vec())
        };
        assert_eq!(ids(&props, true)?, [3]);
        props.add_bos = true;
        assert_eq!(ids(&props, true)?, [4, 3]);
        assert_eq!(ids(&props, false)?, [3]);
        Ok(())
    }

    // tiktoken finds a token that no merge makes where it is the whole word, and nowhere else
    #[test]
    fn chatglm_merges_of_three_parts_are_whole_words_only() -> Result<()> {
        let mut props = test_bpe_props(Some("chatglm-bpe"));
        let tokens = ["<eos>", "a", "b", "c", "d", "abc"];
        props.tokens = tokens.map(str::to_string).to_vec();
        props.merges = Some(vec!["a b c".to_string()]);
        let (tokenizer, _) = bpe_tokenizer(&props)?;
        for (text, ids) in [("abc", &[5][..]), ("abcd", &[1, 2, 3, 4])] {
            let encoding = tokenizer.encode_fast(text, false);
            assert_eq!(encoding.map_err(anyhow::Error::msg)?.get_ids(), ids);
        }
        Ok(())
    }

    #[test]
    fn dbrx_profile_keeps_three_digit_chunks() -> Result<()> {
        let mut props = test_bpe_props(Some("dbrx"));
        props.tokens = ["<eos>", "1", "2", "3", "4", "12", "123", "1234"]
            .into_iter()
            .map(str::to_string)
            .collect();
        props.merges = Some(
            ["1 2", "12 3", "123 4"]
                .into_iter()
                .map(str::to_string)
                .collect(),
        );
        let (tokenizer, _) = bpe_tokenizer(&props)?;
        let encoding = tokenizer
            .encode_fast("1234", false)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(encoding.get_ids(), &[6, 4]);
        Ok(())
    }

    #[test]
    fn bitnet_files_without_a_pre_tokenizer_take_llama_3s() -> Result<()> {
        // 0 to 2 are the special tokens
        let tokens = ["<e>", "<b>", "<u>", "1", "2", "3", "4", "12", "123", "1234"];
        let mut values = tokenizer_metadata(&tokens);
        values.insert("tokenizer.ggml.model".into(), Value::String("gpt2".into()));
        let merges = ["1 2", "12 3", "123 4"].map(|m| Value::String(m.into()));
        values.insert("tokenizer.ggml.merges".into(), Value::Array(merges.into()));
        values.remove("tokenizer.ggml.pre");
        let mut convert = |architecture: &str| {
            let name = Value::String(architecture.into());
            values.insert("general.architecture".into(), name);
            convert_gguf_metadata_to_hf_tokenizer(&values)
        };
        assert!(convert("llama").is_err());
        let tokenizer = convert("bitnet-b1.58")?.tokenizer;
        let encoding = tokenizer
            .encode_fast("12341", false)
            .map_err(anyhow::Error::msg)?;
        // digits go in threes, and `ignore_merges` keeps whole vocabulary words
        assert_eq!(encoding.get_ids(), &[8, 6, 3]);
        Ok(())
    }

    #[test]
    fn aions_chat_tokens_take_the_whitespace_after_them() -> Result<()> {
        const CONTROL: i32 = 3;
        let tokens = ["<|end|>", "<b>", "<u>", "<|user|>", "a", "\u{120}"];
        let mut values = tokenizer_metadata(&tokens);
        let types = [CONTROL, CONTROL, CONTROL, CONTROL, 1, 1].map(Value::I32);
        for (key, value) in [
            ("tokenizer.ggml.model", Value::String("gpt2".into())),
            ("tokenizer.ggml.pre", Value::String("gpt-4o".into())),
            ("tokenizer.ggml.merges", Value::Array(Vec::new())),
            ("tokenizer.ggml.token_type", Value::Array(types.into())),
        ] {
            values.insert(key.into(), value);
        }
        // the second is the EOS token, which is registered twice
        for (architecture, ids) in [
            ("aion", vec![3, 4, 0, 4]),
            ("llama", vec![3, 5, 4, 0, 5, 4]),
        ] {
            let name = Value::String(architecture.into());
            values.insert("general.architecture".into(), name);
            let tokenizer = convert_gguf_metadata_to_hf_tokenizer(&values)?.tokenizer;
            let encoding = tokenizer
                .encode_fast("<|user|> a<|end|> a", false)
                .map_err(anyhow::Error::msg)?;
            assert_eq!(encoding.get_ids(), ids, "{architecture}");
        }
        Ok(())
    }

    #[test]
    fn missing_or_unknown_bpe_pre_tokenizer_fails_explicitly() {
        let missing = bpe_tokenizer(&test_bpe_props(None)).unwrap_err();
        assert!(missing.to_string().contains("tokenizer.ggml.pre"));
        assert!(missing.to_string().contains("refusing to guess"));

        let unknown = bpe_tokenizer(&test_bpe_props(Some("future-tokenizer"))).unwrap_err();
        assert!(unknown.to_string().contains("future-tokenizer"));
        assert!(unknown.to_string().contains("original tokenizer.json"));
    }

    // decoding skips specials, so user-defined pieces (digits in Ernie's vocabulary) must stay text
    #[test]
    fn user_defined_pieces_are_text_except_gemma4_markers() {
        const CONTROL: i32 = 3;
        const UNUSED: i32 = 5;
        for model in ["llama", "gpt2"] {
            assert_eq!(
                added_token_kind(model, GGML_TOKEN_TYPE_USER_DEFINED),
                Some(AddedTokenKind::Text)
            );
            assert_eq!(
                added_token_kind(model, CONTROL),
                Some(AddedTokenKind::Special)
            );
            assert_eq!(
                added_token_kind(model, UNUSED),
                Some(AddedTokenKind::Special)
            );
            assert_eq!(added_token_kind(model, GGML_TOKEN_TYPE_NORMAL), None);
            assert_eq!(added_token_kind(model, GGML_TOKEN_TYPE_BYTE), None);
        }
        assert_eq!(
            added_token_kind("gemma4", GGML_TOKEN_TYPE_USER_DEFINED),
            Some(AddedTokenKind::Special)
        );
    }

    // no scores and no merges: "bc" merges before "ab", which llama.cpp takes for being first in the text
    #[test]
    fn xverse_vocabularies_merge_in_their_order() -> Result<()> {
        let tokens = [
            "<sep>", "<s>", "</s>", "\u{2581}", "a", "b", "c", "bc", "ab",
        ];
        let string = |text: &str| Value::String(text.to_string());
        let values = HashMap::from([
            ("general.architecture".to_string(), string("xverse")),
            ("tokenizer.ggml.model".to_string(), string("llama")),
            (
                "tokenizer.ggml.tokens".to_string(),
                Value::Array(tokens.map(string).to_vec()),
            ),
            ("tokenizer.ggml.bos_token_id".to_string(), Value::U32(1)),
            ("tokenizer.ggml.eos_token_id".to_string(), Value::U32(2)),
        ]);
        let tokenizer = convert_gguf_metadata_to_hf_tokenizer(&values)?.tokenizer;
        let encoding = tokenizer.encode("abc", true).map_err(anyhow::Error::msg)?;
        assert_eq!(encoding.get_tokens(), ["a", "bc"]);
        Ok(())
    }

    // llama.cpp merges the best-scoring pair first: "bc" (-5) before "ab" (-6), where Unigram's best path is "ab" "c"
    #[test]
    fn sentencepiece_vocabularies_merge_by_score_with_llama_cpp_space_prefix() -> Result<()> {
        let pieces = [
            ("<unk>", 0.),
            ("<s>", 0.),
            ("</s>", 0.),
            ("\u{2581}", -1.),
            ("a", -20.),
            ("b", -3.),
            ("c", -1.),
            ("ab", -6.),
            ("bc", -5.),
            ("\u{2581}a", -10.),
        ];
        let props = |add_space_prefix| PropsGGUF {
            model: "llama".to_string(),
            pre: None,
            tokens: pieces.iter().map(|(piece, _)| piece.to_string()).collect(),
            added_tokens: None,
            scores: Some(pieces.iter().map(|&(_, score)| score).collect()),
            merges: None,
            unk: Some(0),
            bos: Some(1),
            eos: 2,
            add_bos: false,
            add_space_prefix,
        };
        let pieces_of = |tokenizer: &Tokenizer, text: &str| -> Result<Vec<String>> {
            let encoding = tokenizer.encode(text, false).map_err(anyhow::Error::msg)?;
            Ok(encoding.get_tokens().to_vec())
        };
        let unprefixed = spm_bpe_tokenizer(&props(Some(false)))?.0;
        assert_eq!(pieces_of(&unprefixed, "abc")?, ["a", "bc"]);
        assert_eq!(pieces_of(&unprefixed, "a")?, ["a"]);
        // a GGUF that names no prefix gets llama.cpp's default, a leading space
        let prefixed = spm_bpe_tokenizer(&props(None))?.0;
        assert_eq!(pieces_of(&prefixed, "a")?, ["\u{2581}a"]);
        assert_eq!(
            prefixed.decode(&[9], false).map_err(anyhow::Error::msg)?,
            "a"
        );
        // and its BOS when it asks, as llama.cpp and the model's tokenizer.json add it (Jamba)
        let with_bos = spm_bpe_tokenizer(&PropsGGUF {
            add_bos: true,
            ..props(Some(false))
        })?
        .0;
        let ids = |add_special| -> Result<Vec<u32>> {
            let encoding = with_bos
                .encode_fast("a", add_special)
                .map_err(anyhow::Error::msg)?;
            Ok(encoding.get_ids().to_vec())
        };
        assert_eq!(ids(true)?, [1, 4]);
        assert_eq!(ids(false)?, [4]);
        Ok(())
    }

    #[test]
    fn test_encode_decode_llama() -> Result<()> {
        use rand::rng;
        use rand::seq::SliceRandom;

        let passage = get_test_passage();
        let hf_tokenizer = get_hf_tokenizer(TokenizerType::Llama)?;
        let gguf_tokenizer = get_gguf_tokenizer(TokenizerType::Llama)?;

        // Without adding special tokens
        let hf_decoded = codec_roundtrip(&hf_tokenizer, passage.as_str(), false)?;
        let gguf_decoded = codec_roundtrip(&gguf_tokenizer, passage.as_str(), false)?;
        assert_eq!(hf_decoded, gguf_decoded);
        assert_eq!(passage, gguf_decoded);

        // With special tokens added
        // SKIPPED:
        // - Bugged the GGUF tokenizer does not prepend `<s> `
        /*
        let hf_decoded = codec_roundtrip(&hf_tokenizer, passage.as_str(), true)?;
        let gguf_decoded = codec_roundtrip(&gguf_tokenizer, passage.as_str(), true)?;
        assert_eq!(hf_decoded, gguf_decoded);
        */

        #[allow(clippy::cast_possible_truncation)]
        let mut tokens = (0..hf_tokenizer.get_vocab_size(false) as u32).collect::<Vec<_>>();
        tokens.shuffle(&mut rng());

        // Without skipping special tokens
        let hf_decoded = decode(&hf_tokenizer, &tokens, false)?;
        let gguf_decoded = decode(&gguf_tokenizer, &tokens, false)?;
        assert_eq!(hf_decoded, gguf_decoded);

        // With skipping special tokens
        let hf_decoded = decode(&hf_tokenizer, &tokens, true)?;
        let gguf_decoded = decode(&gguf_tokenizer, &tokens, true)?;
        assert_eq!(hf_decoded, gguf_decoded);

        Ok(())
    }

    #[test]
    fn test_encode_decode_gpt2() -> Result<()> {
        use rand::rng;
        use rand::seq::SliceRandom;

        let passage = get_test_passage();
        let hf_tokenizer = get_hf_tokenizer(TokenizerType::Gpt2)?;
        let gguf_tokenizer = get_gguf_tokenizer(TokenizerType::Gpt2)?;

        // Without adding special tokens
        let hf_decoded = codec_roundtrip(&hf_tokenizer, passage.as_str(), false)?;
        let gguf_decoded = codec_roundtrip(&gguf_tokenizer, passage.as_str(), false)?;
        assert_eq!(hf_decoded, gguf_decoded);
        assert_eq!(passage, gguf_decoded);

        // With special tokens added
        // SKIPPED:
        // - Bugged the GGUF tokenizer does not prepend `<s> `
        /*
        let hf_decoded = codec_roundtrip(&hf_tokenizer, passage.as_str(), true)?;
        let gguf_decoded = codec_roundtrip(&gguf_tokenizer, passage.as_str(), true)?;
        assert_eq!(hf_decoded, gguf_decoded);
        */

        #[allow(clippy::cast_possible_truncation)]
        let mut tokens = (0..hf_tokenizer.get_vocab_size(false) as u32).collect::<Vec<_>>();
        tokens.shuffle(&mut rng());

        // Without skipping special tokens
        let hf_decoded = decode(&hf_tokenizer, &tokens, false)?;
        let gguf_decoded = decode(&gguf_tokenizer, &tokens, false)?;
        assert_eq!(hf_decoded, gguf_decoded);

        // With skipping special tokens
        let hf_decoded = decode(&hf_tokenizer, &tokens, true)?;
        let gguf_decoded = decode(&gguf_tokenizer, &tokens, true)?;
        assert_eq!(hf_decoded, gguf_decoded);

        Ok(())
    }

    fn vocab_metadata(
        model: &str,
        tokens: &[&str],
        types: &[i32],
        extra: Vec<(&str, Value)>,
    ) -> HashMap<String, Value> {
        let mut values = HashMap::from([
            (
                "tokenizer.ggml.model".to_string(),
                Value::String(model.to_string()),
            ),
            (
                "tokenizer.ggml.tokens".to_string(),
                Value::Array(
                    tokens
                        .iter()
                        .map(|t| Value::String(t.to_string()))
                        .collect(),
                ),
            ),
            (
                "tokenizer.ggml.token_type".to_string(),
                Value::Array(types.iter().map(|&t| Value::I32(t)).collect()),
            ),
        ]);
        values.extend(extra.into_iter().map(|(k, v)| (k.to_string(), v)));
        values
    }

    // llama.cpp's BERT vocabulary: U+2581 starts a word, a bare piece continues one, control tokens stay as they are
    #[test]
    fn a_wordpiece_gguf_tokenizes_as_bert_with_cls_and_sep() -> Result<()> {
        const CONTROL: i32 = 3;
        let tokens = [
            "[PAD]",
            "[UNK]",
            "[CLS]",
            "[SEP]",
            "\u{2581}hello",
            "\u{2581}world",
            "ing",
            "\u{2581}test",
        ];
        let types = [CONTROL, CONTROL, CONTROL, CONTROL, 1, 1, 1, 1];
        let values = vocab_metadata(
            "bert",
            &tokens,
            &types,
            vec![
                ("tokenizer.ggml.unknown_token_id", Value::U32(1)),
                ("tokenizer.ggml.bos_token_id", Value::U32(2)),
                ("tokenizer.ggml.eos_token_id", Value::U32(3)),
                ("tokenizer.ggml.seperator_token_id", Value::U32(3)),
                ("tokenizer.ggml.normalizer.lowercase", Value::Bool(true)),
            ],
        );
        let tokenizer = convert_gguf_metadata_to_hf_tokenizer(&values)?.tokenizer;
        let single = tokenizer
            .encode("Hello testing world", true)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(single.get_ids(), [2, 4, 7, 6, 5, 3]);
        let pair = tokenizer
            .encode(("hello", "world"), true)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(pair.get_ids(), [2, 4, 3, 5, 3]);
        assert_eq!(pair.get_type_ids(), [0, 0, 0, 1, 1]);
        Ok(())
    }

    // XLM-R's: Unigram scores, `<s> $A </s>`, and a pair that repeats `</s>` before its second segment
    #[test]
    fn an_xlm_r_unigram_gguf_wraps_inputs_as_roberta() -> Result<()> {
        const CONTROL: i32 = 3;
        const UNKNOWN: i32 = 2;
        let tokens = [
            "<s>",
            "<pad>",
            "</s>",
            "<unk>",
            "\u{2581}hello",
            "\u{2581}world",
            "\u{2581}",
        ];
        let types = [CONTROL, CONTROL, CONTROL, UNKNOWN, 1, 1, 1];
        let scores = [0., 0., 0., 0., -1., -1., -5.];
        let values = vocab_metadata(
            "t5",
            &tokens,
            &types,
            vec![
                (
                    "tokenizer.ggml.scores",
                    Value::Array(scores.iter().map(|&s| Value::F32(s)).collect()),
                ),
                ("tokenizer.ggml.unknown_token_id", Value::U32(3)),
                ("tokenizer.ggml.bos_token_id", Value::U32(0)),
                ("tokenizer.ggml.eos_token_id", Value::U32(2)),
                ("tokenizer.ggml.add_bos_token", Value::Bool(true)),
                ("tokenizer.ggml.add_eos_token", Value::Bool(true)),
                ("tokenizer.ggml.add_sep_token", Value::Bool(true)),
                ("tokenizer.ggml.add_space_prefix", Value::Bool(true)),
                ("tokenizer.ggml.remove_extra_whitespaces", Value::Bool(true)),
            ],
        );
        let tokenizer = convert_gguf_metadata_to_hf_tokenizer(&values)?.tokenizer;
        let single = tokenizer
            .encode("hello  world", true)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(single.get_ids(), [0, 4, 5, 2]);
        // spaces around the text are no pieces, as SentencePiece trims them
        let trimmed = tokenizer
            .encode(" hello world  ", true)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(trimmed.get_ids(), [0, 4, 5, 2]);
        let pair = tokenizer
            .encode(("hello", "world"), true)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(pair.get_ids(), [0, 4, 2, 2, 5, 2]);

        // an older conversion's add_space_prefix false: merging spaces still prefixes the first word, as in llama.cpp
        let mut older = values.clone();
        older.insert(
            "tokenizer.ggml.add_space_prefix".to_string(),
            Value::Bool(false),
        );
        let tokenizer = convert_gguf_metadata_to_hf_tokenizer(&older)?.tokenizer;
        let single = tokenizer
            .encode("hello  world", true)
            .map_err(anyhow::Error::msg)?;
        assert_eq!(single.get_ids(), [0, 4, 5, 2]);
        Ok(())
    }
}

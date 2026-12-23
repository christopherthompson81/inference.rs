//! PLaMo 2 and 3's tokenizers: a unigram model over raw text with byte fallback, from a checkpoint's
//! `tokenizer.jsonl` or a GGUF's `plamo2` and `plamo3` vocabularies.

use anyhow::{Context, Result};
use tokenizers::decoders::{
    byte_fallback::ByteFallback, fuse::Fuse, sequence::Sequence as Decoders,
};
use tokenizers::models::unigram::Unigram;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::processors::template::{SpecialToken, TemplateProcessing};
use tokenizers::tokenizer::normalizer::SplitDelimiterBehavior;
use tokenizers::{AddedToken, DecoderWrapper, ModelWrapper, PreTokenizerWrapper, Tokenizer};

/// The vocabulary a PLaMo 2 or 3 checkpoint ships in place of a tokenizer.json.
pub const PLAMO_VOCAB_FILE: &str = "tokenizer.jsonl";
const UNKNOWN_KIND: &str = "UNKNOWN";
const BYTE_KIND: &str = "BYTE";
const CONTROL_KIND: &str = "CONTROL";
// PLaMo sums scores as integers of this fraction, so that ties are exact
const SCORE_UNITS: f64 = 1e4;
// PLaMo scores a character it has no token for -1000; the unigram model takes 10 off its lowest score
const UNMATCHABLE_SCORE: f64 = -1000.0 * SCORE_UNITS + 10.0;
const BOS_PIECE: &str = "bos";
const SPECIAL_TOKEN_REGEX: &str = r"<\|plamo:[^|\s]{0,64}\|>";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlamoTokenKind {
    Normal,
    Unknown,
    Byte,
    Control,
}

pub struct PlamoToken {
    pub text: String,
    pub score: f64,
    pub kind: PlamoTokenKind,
}

/// The runs PLaMo 3 tokenizes on their own, by their shortest length.
#[derive(Clone, Copy, Debug)]
pub struct PlamoRuns {
    pub spaces: usize,
    pub repeated: usize,
}

impl PlamoRuns {
    pub const PLAMO3: Self = Self {
        spaces: 2,
        repeated: 4,
    };
}

/// The file's tokens by id, each line a `[text, score, kind]`.
pub fn parse_plamo_vocab(text: &str) -> Result<Vec<PlamoToken>> {
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .enumerate()
        .map(|(id, line)| {
            let row: Vec<serde_json::Value> = serde_json::from_str(line)?;
            let [text, score, kind, ..] = row.as_slice() else {
                anyhow::bail!("{PLAMO_VOCAB_FILE} token {id}: not a text, a score and a kind");
            };
            Ok(PlamoToken {
                text: text.as_str().context("a token's text")?.to_string(),
                score: score.as_f64().context("a token's score")?,
                kind: match kind.as_str().context("a token's kind")? {
                    UNKNOWN_KIND => PlamoTokenKind::Unknown,
                    BYTE_KIND => PlamoTokenKind::Byte,
                    CONTROL_KIND => PlamoTokenKind::Control,
                    _ => PlamoTokenKind::Normal,
                },
            })
        })
        .collect()
}

fn isolate(pattern: &str) -> Result<PreTokenizerWrapper> {
    Ok(PreTokenizerWrapper::Split(
        Split::new(
            SplitPattern::Regex(pattern.to_string()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(anyhow::Error::msg)?,
    ))
}

/// The post-processor that starts each text with `bos`.
pub(crate) fn leading_bos(bos: u32, name: &str) -> Result<TemplateProcessing> {
    // a template splits its pieces at `:`, which PLaMo's token names hold
    let special = SpecialToken::new(BOS_PIECE.to_string(), vec![bos], vec![name.to_string()])
        .map_err(anyhow::Error::msg)?;
    TemplateProcessing::builder()
        .try_single(format!("{BOS_PIECE}:0 $A:0"))
        .map_err(anyhow::Error::msg)?
        .try_pair(format!("{BOS_PIECE}:0 $A:0 $B:1"))
        .map_err(anyhow::Error::msg)?
        .special_tokens(vec![special])
        .build()
        .map_err(anyhow::Error::msg)
}

/// The tokenizer over `tokens` (by id), starting each text with `bos` when given.
pub fn plamo_tokenizer(
    tokens: &[PlamoToken],
    runs: Option<PlamoRuns>,
    bos: Option<u32>,
) -> Result<Tokenizer> {
    let unknown = tokens
        .iter()
        .position(|token| token.kind == PlamoTokenKind::Unknown)
        .context("a PLaMo vocabulary has an unknown token")?;
    let vocab = tokens
        .iter()
        .map(|token| {
            let score = match token.kind {
                PlamoTokenKind::Unknown | PlamoTokenKind::Byte => UNMATCHABLE_SCORE,
                PlamoTokenKind::Normal | PlamoTokenKind::Control => {
                    (token.score * SCORE_UNITS).round_ties_even()
                }
            };
            (token.text.clone(), score)
        })
        .collect();
    let model = Unigram::from(vocab, Some(unknown), true).map_err(anyhow::Error::msg)?;
    let mut tokenizer = Tokenizer::new(ModelWrapper::Unigram(model));
    if let Some(PlamoRuns { spaces, repeated }) = runs {
        tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
            isolate(SPECIAL_TOKEN_REGEX)?,
            isolate(&format!(
                r"(.)\1{{{},}}| {{{spaces},}}",
                repeated.saturating_sub(1)
            ))?,
        ]))));
    }
    tokenizer.with_decoder(Some(DecoderWrapper::Sequence(Decoders::new(vec![
        ByteFallback::default().into(),
        Fuse::default().into(),
    ]))));
    if let Some(bos) = bos {
        let name = &tokens
            .get(bos as usize)
            .context("the BOS token is out of the vocabulary")?
            .text;
        tokenizer.with_post_processor(Some(leading_bos(bos, name)?));
    }
    let special = tokens
        .iter()
        .filter(|token| {
            matches!(
                token.kind,
                PlamoTokenKind::Unknown | PlamoTokenKind::Control
            )
        })
        .map(|token| AddedToken::from(token.text.clone(), true))
        .collect::<Vec<_>>();
    tokenizer
        .add_special_tokens(special)
        .map_err(anyhow::Error::msg)?;
    Ok(tokenizer)
}

#[cfg(test)]
mod tests {
    use super::*;

    // `a b`, runs and a character of its own, with the bytes of U+00E9
    const VOCAB: &str = r#"["<|plamo:unk|>", 0.0, "UNKNOWN"]
["<|plamo:bos|>", 0.0, "CONTROL"]
["<0xC3>", 0.0, "BYTE"]
["<0xA9>", 0.0, "BYTE"]
["a", -3.0, "NORMAL"]
["b", -3.0, "NORMAL"]
[" ", -2.0, "NORMAL"]
["  ", -2.5, "NORMAL"]
["  b", -2.6, "NORMAL"]
["a b", -4.0, "NORMAL"]
["aa", -3.5, "NORMAL"]
["aaa", -3.6, "NORMAL"]
["aaaa", -6.0, "NORMAL"]
"#;

    fn ids(text: &str, runs: Option<PlamoRuns>) -> Vec<u32> {
        let tokens = parse_plamo_vocab(VOCAB).unwrap();
        plamo_tokenizer(&tokens, runs, Some(1))
            .unwrap()
            .encode(text, true)
            .unwrap()
            .get_ids()
            .to_vec()
    }

    #[test]
    fn the_cheapest_tokens_win_and_the_rest_falls_back_to_bytes() {
        assert_eq!(ids("a b", None), [1, 9]);
        assert_eq!(ids("aa\u{e9}b", None), [1, 10, 2, 3, 5]);
        assert_eq!(ids("a<|plamo:bos|>b", None), [1, 4, 1, 5]);
        let tokens = parse_plamo_vocab(VOCAB).unwrap();
        let tokenizer = plamo_tokenizer(&tokens, None, None).unwrap();
        assert_eq!(
            tokenizer.decode(&[10, 2, 3, 6, 5], true).unwrap(),
            "aa\u{e9} b"
        );
    }

    #[test]
    fn plamo3_tokenizes_runs_on_their_own() {
        let runs = PlamoRuns::PLAMO3;
        assert_eq!(ids("a  b", None), [1, 4, 8]);
        assert_eq!(ids("a  b", Some(runs)), [1, 4, 7, 5]);
        assert_eq!(ids("baaaa b", None), [1, 5, 11, 9]);
        assert_eq!(ids("baaaa b", Some(runs)), [1, 5, 12, 6, 5]);
    }
}

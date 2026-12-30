//! What MiniMax-Music3 reads before it writes: a description and lyrics, cleaned as it was trained to read them.

use std::path::Path;
use std::sync::LazyLock;

use inference_nn::prompt_text::{PromptPiece, encode_prompt_pieces};
use regex::{Captures, Regex};
use tokenizers::Tokenizer;

const CAPTION_START: &str = "<|im_start|><|caption_start|>";
const LYRICS_START: &str = "<|caption_end|><|lyrics_start|>";
const LYRICS_END: &str = "<|lyrics_end|><|im_end|><|audio_start|>";
// in place of what is asked for, for guidance to lead away from
const NOTHING: u32 = 151_654;
/// The song's end; its codes begin a little after it.
pub const SONG_END: u32 = 151_670;
pub const FIRST_CODE: u32 = 151_675;
pub const CODES: u32 = 16_384;
const MOST_TOKENS: usize = 5_000;

fn regex(pattern: &str) -> Regex {
    Regex::new(pattern).expect("a pattern of this file")
}

static TAG: LazyLock<Regex> = LazyLock::new(|| regex(r"<\|([^|]*)\|>"));
static HEADING: LazyLock<Regex> = LazyLock::new(|| regex(r"^\s{0,3}#{1,6}\s+"));
static BULLET: LazyLock<Regex> = LazyLock::new(|| regex(r"^\s*[*+-]\s+"));
static STAR: LazyLock<Regex> = LazyLock::new(|| regex(r"^\s*\*\s+"));
static BOLD: LazyLock<Regex> = LazyLock::new(|| regex(r"\*\*([^*]+)\*\*"));
static RULE: LazyLock<Regex> = LazyLock::new(|| regex(r"(?m)^\s*[-*_]{3,}\s*$"));
static BLANK_LINES: LazyLock<Regex> = LazyLock::new(|| regex(r"\n{2,}"));
static ITALIC: LazyLock<fancy_regex::Regex> = LazyLock::new(|| {
    fancy_regex::Regex::new(r"(?<!\*)\*([^*\n]+)\*(?!\*)").expect("a pattern of this file")
});
static LEADING_TAGS: LazyLock<Regex> = LazyLock::new(|| regex(r"^[ \t]*((?:\[[^\]]+\][ \t]*)+)"));
static SECTION: LazyLock<Regex> = LazyLock::new(|| regex(r"\[([^\]]+)\]"));

/// Python's `splitlines`.
fn lines(text: &str) -> Vec<&str> {
    let breaks = |c: char| {
        matches!(
            c,
            '\n' | '\r' | '\u{b}' | '\u{c}' | '\u{1c}'
                ..='\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}'
        )
    };
    let mut lines = Vec::new();
    let mut rest = text;
    while let Some(at) = rest.find(breaks) {
        lines.push(&rest[..at]);
        let end = rest[at..].chars().next().map_or(0, char::len_utf8);
        let end = if rest[at..].starts_with("\r\n") {
            2
        } else {
            end
        };
        rest = &rest[at + end..];
    }
    if !rest.is_empty() {
        lines.push(rest);
    }
    lines
}

/// The description without the markdown and the control tokens in it.
pub fn clean_caption(caption: &str) -> String {
    let text = TAG.replace_all(caption, |tag: &Captures| {
        let inner = tag[1].trim();
        match inner.split_once(char::is_whitespace) {
            Some((name, value)) => format!("{name} is {}", value.trim_start()),
            None => inner.to_string(),
        }
    });
    let clean = |line: &&str| {
        let line = HEADING.replace(line, "");
        let line = BULLET.replace(&line, "");
        let mut line = STAR.replace(&line, "").into_owned();
        loop {
            let plain = BOLD.replace_all(&line, "$1").into_owned();
            if plain == line {
                break;
            }
            line = plain;
        }
        ITALIC.replace_all(&line, "$1").trim_end().to_string()
    };
    let text = lines(&text).iter().map(clean).collect::<Vec<_>>();
    let text = text.join("\n");
    let text = RULE.replace_all(&text, "");
    let text = text.replace("\u{2022} ", "").replace("    ", "");
    BLANK_LINES.replace_all(&text, "\n").into_owned()
}

/// The lyrics with each section's tag on a line of its own, where the rest of a line that begins with one is dropped.
pub fn normalize_lyrics(lyrics: &str) -> String {
    let lines = lyrics.split('\n').map(|line| {
        let tags = LEADING_TAGS.captures(line).and_then(|found| found.get(1));
        tags.map_or(line, |tags| tags.as_str().trim())
    });
    let text = lines.collect::<Vec<_>>().join("\n");
    let text = text
        .replace("] ", "]\n")
        .replace(" [", "\n[")
        .replace(" ^ ", "\n");
    let text = SECTION.replace_all(&text, |tag: &Captures| {
        format!("[{}]", tag[1].to_lowercase())
    });
    format!("[start]\n{text}")
}

pub struct SongReader(Tokenizer);

impl SongReader {
    pub fn load(tokenizer: &Path) -> anyhow::Result<Self> {
        let tokenizer = Tokenizer::from_file(tokenizer).map_err(anyhow::Error::msg)?;
        Ok(Self(tokenizer))
    }

    /// What a song's codes are written after.
    pub fn asked(&self, caption: &str, lyrics: &str) -> anyhow::Result<Vec<u32>> {
        let (caption, lyrics) = (clean_caption(caption), normalize_lyrics(lyrics));
        let ids = encode_prompt_pieces(
            &self.0,
            &[
                PromptPiece::Engine(CAPTION_START),
                PromptPiece::Text(&caption),
                PromptPiece::Engine(LYRICS_START),
                PromptPiece::Text(&lyrics),
                PromptPiece::Engine(LYRICS_END),
            ],
        )?;
        anyhow::ensure!(
            ids.len() <= MOST_TOKENS,
            "the prompt and the lyrics are too long: {} tokens, where MiniMax-Music3 reads {MOST_TOKENS}",
            ids.len()
        );
        Ok(ids)
    }
}

/// `asked` with nothing asked for: its first token and its last two are kept.
pub fn unasked(asked: &[u32]) -> Vec<u32> {
    let mut ids = asked.to_vec();
    let end = ids.len() - 2;
    ids[1..end].fill(NOTHING);
    ids
}

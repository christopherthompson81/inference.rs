//! Text as Pocket TTS was trained to read it: cleaned up, ended as a sentence, and cut into chunks at sentence ends.

use std::sync::LazyLock;

use regex::Regex;
use tokenizers::Tokenizer;

use super::release::Release;

const TERMINAL: &str = ".!?\u{2026}";
const WEAK: &str = ",;:-\u{2013}\u{2014}";
const OPENERS: &str = "\"'\u{201c}\u{2018}([\u{ab}";
const CLOSERS: &str = "\"'\u{201d}\u{2019})]\u{bb}";
// what a closer cut between its byte tokens decodes to
const PARTIAL: char = '\u{fffd}';
const TITLES: [&str; 9] = [
    "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Rev.", "vs.", "e.g.", "i.e.",
];
const SENTENCE_ENDS: [&str; 4] = [".", "!", "...", "?"];
const CLAUSE_ENDS: [&str; 3] = [",", ";", ":"];
// text of this many words or fewer is given more frames after its end
const FEW_WORDS: usize = 4;
const SHORT_PADDING: usize = 8;
const FRAMES_AFTER_END: usize = 3;
const FRAMES_AFTER_SHORT_END: usize = 5;
// Phonon's, the frame that ends the speech included
const PHONON_AFTER_END: usize = 2;
const PHONON_AFTER_SHORT_END: usize = 4;
// a title is looked for in this many tokens before a sentence end, and a closer in this many after it
const TITLE_TOKENS: usize = 6;
const CLOSER_TOKENS: usize = 8;

static MARK_THEN_COMMA: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"([.!?\x{2026}])\s*[,;:]").expect("a valid pattern"));
static ENDS_WITH_DECIMAL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\d[.,]\d+\W*$").expect("a valid pattern"));

/// `text` as the model reads it, and how many frames to keep after it says it is done.
pub fn prepare(text: &str, release: &Release) -> anyhow::Result<(String, usize)> {
    let replaced = text
        .trim()
        .chars()
        .filter_map(
            |c| match release.replace.iter().find(|(from, _)| *from == c) {
                Some((_, to)) => *to,
                None => Some(c),
            },
        )
        .collect::<String>();
    let words = replaced.split_whitespace().collect::<Vec<_>>();
    let text = MARK_THEN_COMMA
        .replace_all(&words.join(" "), "$1")
        .into_owned();
    anyhow::ensure!(!text.is_empty(), "there is no text to speak");
    let text = if release.remove_semicolons {
        text.replace(';', ",")
    } else {
        text
    };
    let words = text.split_whitespace().count();
    let after = if words <= FEW_WORDS {
        FRAMES_AFTER_SHORT_END
    } else {
        FRAMES_AFTER_END
    };
    let start = text.len() - text.trim_start_matches(|c| OPENERS.contains(c)).len();
    let mut rest = text[start..].chars();
    let capitalized = rest
        .next()
        .map(|first| first.to_uppercase().chain(rest).collect::<String>());
    let mut text = ended(format!(
        "{}{}",
        &text[..start],
        capitalized.unwrap_or_default()
    ));
    if release.pad_short && text.split_whitespace().count() <= FEW_WORDS {
        text.insert_str(0, &" ".repeat(SHORT_PADDING));
    }
    Ok((text, after))
}

/// `text` as Phonon's own tokenizer cleans it up, and how many frames to keep after it says it is done.
pub fn cleaned(tokenizer: &Tokenizer, text: &str) -> anyhow::Result<(String, usize)> {
    let text = tokenizer
        .decode(&ids(tokenizer, text)?, true)
        .map_err(anyhow::Error::msg)?;
    let text = text.trim();
    anyhow::ensure!(
        text.contains(char::is_alphanumeric),
        "there is no text to speak"
    );
    let after = if text.split_whitespace().count() <= FEW_WORDS {
        PHONON_AFTER_SHORT_END
    } else {
        PHONON_AFTER_END
    };
    Ok((text.to_string(), after))
}

/// `text` ending as a sentence does.
fn ended(text: String) -> String {
    let core = text.trim_end_matches(|c| CLOSERS.contains(c) || c == ' ');
    match core.chars().last() {
        None => text,
        Some(last) if TERMINAL.contains(last) => text,
        Some(last) if WEAK.contains(last) => format!(
            "{}.{}",
            core.trim_end_matches(|c| WEAK.contains(c) || c == ' '),
            text[core.len()..].trim()
        ),
        Some(_) => text + ".",
    }
}

/// Cuts text into chunks of at most `max_tokens` where it can, at sentence ends, then clause ends.
pub struct Splitter<'a> {
    tokenizer: &'a Tokenizer,
    max_tokens: usize,
}

impl<'a> Splitter<'a> {
    pub fn new(tokenizer: &'a Tokenizer, max_tokens: usize) -> Self {
        Self {
            tokenizer,
            max_tokens,
        }
    }

    fn encode(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        ids(self.tokenizer, text)
    }

    fn decode(&self, ids: &[u32]) -> anyhow::Result<String> {
        self.tokenizer.decode(ids, true).map_err(anyhow::Error::msg)
    }

    // the single tokens of `marks`, alone or merged with a closing quote or bracket
    fn marks(&self, marks: &[&str]) -> anyhow::Result<Vec<u32>> {
        let mut tokens = Vec::new();
        for mark in marks {
            let closed = CLOSERS.chars().map(|closer| format!("{mark}{closer}"));
            for piece in std::iter::once((*mark).to_string()).chain(closed) {
                for id in self.encode(&piece)? {
                    if self.decode(&[id])? == piece {
                        tokens.push(id);
                    }
                }
            }
        }
        Ok(tokens)
    }

    // whether the mark before `at` is inside a number or an address, or ends a title
    fn is_inner(&self, ids: &[u32], at: usize) -> anyhow::Result<bool> {
        let around = self.decode(&ids[at - 1..=at])?;
        if around.chars().nth(1).is_some_and(char::is_alphanumeric) {
            return Ok(true);
        }
        let start = at.saturating_sub(TITLE_TOKENS);
        let before = self.decode(&ids[start..at])?;
        let words = before.split_whitespace().collect::<Vec<_>>();
        // the window may have cut its first word
        Ok(words
            .last()
            .is_some_and(|last| TITLES.contains(last) && (words.len() > 1 || start == 0)))
    }

    // `at` moved past the closers of the sentence that ends before it
    fn past_closers(&self, ids: &[u32], at: usize) -> anyhow::Result<usize> {
        let mark = self.decode(&ids[at - 1..at])?.chars().count();
        let mut start = at;
        for end in at + 1..=ids.len().min(at + CLOSER_TOKENS) {
            let window = self.decode(&ids[at - 1..end])?;
            let after = window.chars().skip(mark).collect::<String>();
            if after.is_empty() || after.chars().any(|c| !CLOSERS.contains(c) && c != PARTIAL) {
                break;
            }
            if !after.contains(PARTIAL) {
                start = end;
            }
        }
        Ok(start)
    }

    fn segments(&self, ids: &[u32], marks: &[u32]) -> anyhow::Result<Vec<(usize, String)>> {
        let mut cuts = vec![0];
        for at in 1..ids.len() {
            if !marks.contains(&ids[at - 1])
                || marks.contains(&ids[at])
                || self.is_inner(ids, at)?
            {
                continue;
            }
            let start = self.past_closers(ids, at)?;
            if start < ids.len() {
                cuts.push(start);
            }
        }
        cuts.push(ids.len());
        cuts.windows(2)
            .map(|cut| Ok((cut[1] - cut[0], self.decode(&ids[cut[0]..cut[1]])?)))
            .collect()
    }

    /// The chunks of `prepared` text.
    pub fn split(&self, prepared: &str) -> anyhow::Result<Vec<String>> {
        let ids = self.encode(prepared.trim())?;
        let clause_marks = self.marks(&CLAUSE_ENDS)?;
        let mut segments = Vec::new();
        for (tokens, text) in self.segments(&ids, &self.marks(&SENTENCE_ENDS)?)? {
            if tokens <= self.max_tokens {
                segments.push((tokens, text));
                continue;
            }
            let clauses = self.segments(&self.encode(text.trim())?, &clause_marks)?;
            if clauses.len() > 1 {
                segments.extend(clauses);
            } else {
                segments.push((tokens, text));
            }
        }
        // a chunk ending on "822.95," would read the decimal point as the sentence's end
        let mut glued: Vec<(usize, String)> = Vec::new();
        for (tokens, text) in segments {
            match glued.last_mut() {
                Some((total, last)) if ENDS_WITH_DECIMAL.is_match(last) => {
                    *total += tokens;
                    *last = format!("{} {}", last.trim_end(), text.trim());
                }
                _ => glued.push((tokens, text)),
            }
        }
        let mut chunks: Vec<(usize, String)> = Vec::new();
        for (tokens, text) in glued {
            match chunks.last_mut() {
                Some((total, chunk)) if *total + tokens <= self.max_tokens => {
                    *total += tokens;
                    chunk.push(' ');
                    chunk.push_str(&text);
                }
                _ => chunks.push((tokens, text)),
            }
        }
        Ok(chunks
            .into_iter()
            .map(|(_, chunk)| chunk.trim().to_string())
            .collect())
    }
}

pub fn ids(tokenizer: &Tokenizer, text: &str) -> anyhow::Result<Vec<u32>> {
    Ok(tokenizer
        .encode(text, true)
        .map_err(anyhow::Error::msg)?
        .get_ids()
        .to_vec())
}

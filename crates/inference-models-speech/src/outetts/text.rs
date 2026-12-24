//! Text as OuteTTS's own code reads it: lowercase words of ASCII letters, numbers spelled out in English.

use std::sync::LazyLock;

use regex::{Captures, Regex};
use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;

// the words spoken in one go
const LEAST_WORDS: usize = 10;
const MOST_WORDS: usize = 30;
const PUNCTUATION: [(char, &str); 5] = [
    ('.', "<|period|>"),
    ('!', "<|exclamation_mark|>"),
    ('?', "<|question_mark|>"),
    (',', "<|comma|>"),
    ('"', "<|double_quote|>"),
];
// what the authors' transliteration makes of characters that are more than a letter with a mark
const SPELLED: [(char, &str); 35] = [
    ('\u{c6}', "ae"),
    ('\u{e6}', "ae"),
    ('\u{152}', "oe"),
    ('\u{153}', "oe"),
    ('\u{df}', "ss"),
    ('\u{1e9e}', "ss"),
    ('\u{d8}', "o"),
    ('\u{f8}', "o"),
    ('\u{d0}', "d"),
    ('\u{f0}', "d"),
    ('\u{110}', "d"),
    ('\u{111}', "d"),
    ('\u{de}', "th"),
    ('\u{fe}', "th"),
    ('\u{126}', "h"),
    ('\u{127}', "h"),
    ('\u{131}', "i"),
    ('\u{141}', "l"),
    ('\u{142}', "l"),
    ('\u{14a}', "ng"),
    ('\u{14b}', "ng"),
    ('\u{166}', "t"),
    ('\u{167}', "t"),
    ('\u{20ac}', "eur"),
    ('\u{b0}', "deg"),
    ('\u{a1}', "!"),
    ('\u{bf}', "?"),
    ('\u{201c}', "\""),
    ('\u{201d}', "\""),
    ('\u{201e}', "\""),
    ('\u{201f}', "\""),
    ('\u{2010}', "-"),
    ('\u{2011}', "-"),
    ('\u{2013}', "-"),
    ('\u{2014}', "-"),
];
// other signs that join the word before them; the authors' code turns them into the ones above afterwards
const FOREIGN_SIGNS: [char; 4] = ['\u{201e}', '\u{a1}', '\u{bf}', '\u{2026}'];
const ELLIPSIS: &str = "...";
const RUN_TOGETHER: [char; 5] = ['"', ',', '-', ';', '\u{201e}'];
const APOSTROPHES: [char; 4] = ['\'', '`', '\u{2018}', '\u{2019}'];
const ONES: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];
const THOUSANDS: [&str; 7] = [
    "",
    " thousand",
    " million",
    " billion",
    " trillion",
    " quadrillion",
    " quintillion",
];

static NUMBER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[0-9]+(\.[0-9]+)?").unwrap());
// the authors' code splits text into runs of letters, runs of digits and signs
static PART: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\p{Alphabetic}+|\p{N}+|[^\p{Alphabetic}\p{N}\s]+").unwrap());
static SENTENCE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^.!?]*[.!?]+\s*").unwrap());

/// A word as it is spoken, and the punctuation tokens that follow it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Word {
    pub word: String,
    pub after: String,
}

fn below_thousand(n: usize) -> String {
    let rest = |n: usize| match n {
        0..20 => ONES[n].to_string(),
        _ if n.is_multiple_of(10) => TENS[n / 10].to_string(),
        _ => format!("{}-{}", TENS[n / 10], ONES[n % 10]),
    };
    match (n / 100, n % 100) {
        (0, n) => rest(n),
        (hundreds, 0) => format!("{} hundred", ONES[hundreds]),
        (hundreds, n) => format!("{} hundred and {}", ONES[hundreds], rest(n)),
    }
}

fn digits(number: &str) -> String {
    let digits = number.bytes().map(|d| ONES[usize::from(d - b'0')]);
    digits.collect::<Vec<_>>().join(" ")
}

/// A number of ASCII digits as Python's `inflect` spells it.
fn spell(number: &str) -> String {
    let (whole, fraction) = number.split_once('.').unwrap_or((number, ""));
    let whole = whole.trim_start_matches('0');
    let groups = whole
        .as_bytes()
        .rchunks(3)
        .map(|group| group.iter().fold(0, |n, d| n * 10 + usize::from(d - b'0')))
        .collect::<Vec<_>>();
    let mut said = if groups.is_empty() {
        ONES[0].to_string()
    } else if groups.len() > THOUSANDS.len() {
        digits(whole)
    } else {
        let parts = groups.iter().enumerate().rev().filter(|(_, n)| **n > 0);
        parts.fold(String::new(), |mut said, (place, &n)| {
            if !said.is_empty() {
                said += if place == 0 && n < 100 { " and " } else { ", " };
            }
            said + &below_thousand(n) + THOUSANDS[place]
        })
    };
    if !fraction.is_empty() {
        said = format!("{said} point {}", digits(fraction));
    }
    said
}

fn spelled(text: &str) -> String {
    let spell = |number: &Captures| spell(&number[0]);
    NUMBER.replace_all(text, spell).into_owned()
}

/// Lowercase ASCII, letters without their marks.
fn plain(text: &str) -> String {
    let mut plain = String::with_capacity(text.len());
    for c in text.chars() {
        match SPELLED.iter().find(|(from, _)| *from == c) {
            Some((_, to)) => plain += to,
            None => plain.extend(c.nfkd().filter(|c| !is_combining_mark(*c))),
        }
    }
    plain.make_ascii_lowercase();
    plain
}

/// Fails for a script the models are not given as it is written.
pub fn check(text: &str) -> anyhow::Result<()> {
    let foreign = |c: &char| c.is_alphabetic() && !c.is_ascii();
    if let Some(c) = plain(text).chars().find(foreign) {
        anyhow::bail!(
            "OuteTTS reads text in Latin letters here; `{c}` needs the word dictionaries of its authors' code"
        );
    }
    let said = |c: char| c.is_ascii_alphanumeric();
    anyhow::ensure!(plain(text).contains(said), "the text has no words to speak");
    Ok(())
}

/// The words OuteTTS 0.2 reads, which knows no punctuation.
pub fn words(text: &str) -> Vec<Word> {
    let text = text.replace(APOSTROPHES, "");
    let letters = spelled(&plain(&text))
        .replace(['-', '_', '/', ',', '.', '\\'], " ")
        .replace(|c: char| !c.is_ascii_lowercase() && !c.is_whitespace(), "");
    let word = |word: &str| Word {
        word: word.to_string(),
        after: String::new(),
    };
    letters.split_whitespace().map(word).collect()
}

/// The words OuteTTS 0.3 reads.
pub fn punctuated_words(text: &str) -> Vec<Word> {
    let text = text.replace(APOSTROPHES, "");
    let mut apart = String::with_capacity(text.len());
    for part in PART.find_iter(&text).map(|part| part.as_str()) {
        // a run of signs with one of these in it is one unknown word to their Japanese tokenizer
        let whole = part.starts_with(char::is_alphanumeric)
            || part.chars().count() > 1 && part.contains(RUN_TOGETHER);
        if whole {
            apart.push(' ');
            apart += part;
            continue;
        }
        for c in part.chars() {
            if token(c).is_none() && !FOREIGN_SIGNS.contains(&c) {
                apart.push(' ');
            }
            apart.push(c);
        }
    }
    let kept = spelled(&plain(&apart).replace('-', " "));
    let mut words: Vec<Word> = Vec::new();
    // several signs apart from a word are not read, and neither is one after them or before the first word
    let mut unread = true;
    for part in kept.split_whitespace() {
        let word = part.replace(|c: char| !c.is_ascii_lowercase(), "");
        let signs = part.chars().filter_map(token);
        if !word.is_empty() {
            let after = signs.collect();
            words.push(Word { word, after });
            unread = false;
            continue;
        }
        let signs = signs.collect::<Vec<_>>();
        let one = signs.len() == 1 || part.contains(ELLIPSIS) && signs.len() == ELLIPSIS.len();
        match words.last_mut() {
            _ if signs.is_empty() => {}
            Some(word) if one && !unread => word.after.extend(signs),
            _ => unread = true,
        }
    }
    words
}

fn token(c: char) -> Option<&'static str> {
    let (_, token) = PUNCTUATION.iter().find(|(sign, _)| *sign == c)?;
    Some(token)
}

/// The parts of a text that are spoken in one go, each of at most `MOST_WORDS` words.
pub fn chunks(text: &str) -> Vec<String> {
    let text = text.nfkc().collect::<String>();
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let ended = SENTENCE.find_iter(&text).last().map_or(0, |m| m.end());
    let sentences = SENTENCE.find_iter(&text).map(|m| m.as_str());
    let mut chunks = Vec::new();
    let mut chunk: Vec<&str> = Vec::new();
    for sentence in sentences.chain([&text[ended..]]) {
        let words = sentence.split_whitespace().collect::<Vec<_>>();
        if words.len() > MOST_WORDS {
            if !chunk.is_empty() {
                chunks.push(std::mem::take(&mut chunk).join(" "));
            }
            chunks.extend(words.chunks(MOST_WORDS).map(|part| part.join(" ")));
        } else if chunk.len() + words.len() <= MOST_WORDS {
            chunk.extend(words);
        } else if chunk.len() >= LEAST_WORDS {
            chunks.push(std::mem::replace(&mut chunk, words).join(" "));
        } else {
            let (now, later) = words.split_at(MOST_WORDS - chunk.len());
            chunk.extend(now);
            chunks.push(std::mem::replace(&mut chunk, later.to_vec()).join(" "));
        }
    }
    if !chunk.is_empty() {
        chunks.push(chunk.join(" "));
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_spelled_as_inflect_does() {
        for (number, said) in [
            ("0", "zero"),
            ("007", "seven"),
            ("45", "forty-five"),
            ("101", "one hundred and one"),
            ("1100", "one thousand, one hundred"),
            ("1000001", "one million and one"),
            ("1234", "one thousand, two hundred and thirty-four"),
            ("5.50", "five point five zero"),
        ] {
            assert_eq!(spell(number), said);
        }
    }
}

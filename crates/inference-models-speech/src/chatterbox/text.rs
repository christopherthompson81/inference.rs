//! What Chatterbox reads: the text tidied, the language's tag, and the tokenizer's ids.

use tokenizers::Tokenizer;
use unicode_normalization::UnicodeNormalization;

use super::{Edition, spelled};

const NOTHING_TO_SAY: &str = "You need to add some text for me to talk.";
const SPACE: &str = "[SPACE]";
const REPLACED: [(&str, &str); 12] = [
    ("...", ", "),
    ("\u{2026}", ", "),
    (":", ","),
    (" - ", ", "),
    (";", ", "),
    ("\u{2014}", "-"),
    ("\u{2013}", "-"),
    (" ,", ","),
    ("\u{201c}", "\""),
    ("\u{201d}", "\""),
    ("\u{2018}", "'"),
    ("\u{2019}", "'"),
];
// Turbo reads these as they are
const KEPT_BY_TURBO: [&str; 3] = ["...", " - ", ";"];
const ENDINGS: [char; 5] = ['.', '!', '?', '-', ','];
const WIDE_ENDINGS: [char; 5] = ['\u{3001}', '\u{ff0c}', '\u{3002}', '\u{ff1f}', '\u{ff01}'];

/// The languages the multilingual model was trained to speak, by code.
pub const LANGUAGES: [(&str, &str); 23] = [
    ("ar", "Arabic"),
    ("da", "Danish"),
    ("de", "German"),
    ("el", "Greek"),
    ("en", "English"),
    ("es", "Spanish"),
    ("fi", "Finnish"),
    ("fr", "French"),
    ("he", "Hebrew"),
    ("hi", "Hindi"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("ms", "Malay"),
    ("nl", "Dutch"),
    ("no", "Norwegian"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("ru", "Russian"),
    ("sv", "Swedish"),
    ("sw", "Swahili"),
    ("tr", "Turkish"),
    ("zh", "Chinese"),
];
// read after a segmenter and a dictionary (kanji to kana, words to Cangjie codes) that this crate does not have
const NEED_A_DICTIONARY: [&str; 2] = ["ja", "zh"];

/// The code of a language asked for by name or code.
pub fn language(asked: &str) -> anyhow::Result<&'static str> {
    let (code, name) = LANGUAGES
        .iter()
        .find(|(code, name)| asked.eq_ignore_ascii_case(code) || asked.eq_ignore_ascii_case(name))
        .ok_or_else(|| {
            let names = LANGUAGES.map(|(_, name)| name).join(", ");
            anyhow::anyhow!("Chatterbox does not speak `{asked}`; it speaks {names}")
        })?;
    anyhow::ensure!(
        !NEED_A_DICTIONARY.contains(code),
        "Chatterbox reads {name} through a word dictionary this engine does not have"
    );
    Ok(code)
}

/// `text` with the punctuation the model was trained on, ended by some; for Flash as it is said.
pub fn tidied(text: &str, edition: Edition) -> String {
    if edition == Edition::Flash {
        return spelled(text);
    }
    let mut chars = text.chars();
    let Some(first) = chars.next() else {
        return NOTHING_TO_SAY.to_string();
    };
    let capitalized = if first.is_lowercase() {
        first.to_uppercase().chain(chars).collect()
    } else {
        text.to_string()
    };
    let mut text = capitalized.split_whitespace().collect::<Vec<_>>().join(" ");
    for (from, to) in REPLACED {
        if edition != Edition::Turbo || !KEPT_BY_TURBO.contains(&from) {
            text = text.replace(from, to);
        }
    }
    text.truncate(text.trim_end_matches(' ').len());
    let ended = text.ends_with(ENDINGS)
        || (edition == Edition::Multilingual && text.ends_with(WIDE_ENDINGS));
    if !ended {
        text.push('.');
    }
    text
}

/// The ids of tidied `text`, tagged with its language for the multilingual model.
pub fn ids(
    tokenizer: &Tokenizer,
    text: &str,
    edition: Edition,
    language: Option<&str>,
) -> anyhow::Result<Vec<u32>> {
    let mut text = text.to_string();
    if edition == Edition::Multilingual {
        text = text.to_lowercase().nfkd().collect();
        if let Some(code) = language {
            if code == "ko" {
                text = text.trim().to_string();
            }
            text = format!("[{code}]{text}");
        }
    }
    if edition != Edition::Turbo {
        text = text.replace(' ', SPACE);
    }
    let encoded = tokenizer.encode(text, true).map_err(anyhow::Error::msg)?;
    Ok(encoded.get_ids().to_vec())
}

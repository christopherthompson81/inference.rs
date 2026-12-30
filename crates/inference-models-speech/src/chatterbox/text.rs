//! What Chatterbox reads: the text tidied, the language's tag, and the tokenizer's ids.

use fancy_regex::Regex;
use inference_nn::prompt_text::{control_spellings, encode_prompt, guard_spellings};
use tokenizers::Tokenizer;
use unicode_normalization::UnicodeNormalization;

use super::{Cangjie, Edition, kana, spelled};

const NOTHING_TO_SAY: &str = "You need to add some text for me to talk.";
pub(super) const SPACE: &str = "[SPACE]";
// control tokens that are neither a language, a sound nor a space, without their brackets
const STRUCTURE: [&str; 8] = [
    "STOP",
    "START",
    "PAD",
    "SEP",
    "CLS",
    "MASK",
    "ipa",
    "end_of_label",
];
const PLACEHOLDER: &str = "PLACEHOLDER";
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
pub const CHINESE: &str = "zh";
pub const JAPANESE: &str = "ja";
const IDEOGRAPH: &str = r"\p{Han}";

/// The code of a language asked for by name or code.
pub fn language(asked: &str) -> anyhow::Result<&'static str> {
    LANGUAGES
        .iter()
        .find(|(code, name)| asked.eq_ignore_ascii_case(code) || asked.eq_ignore_ascii_case(name))
        .map(|(code, _)| *code)
        .ok_or_else(|| {
            let names = LANGUAGES.map(|(_, name)| name).join(", ");
            anyhow::anyhow!("Chatterbox does not speak `{asked}`; it speaks {names}")
        })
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

/// The ids of tidied `text`, tagged with its language for the multilingual model; Chinese is read through `cangjie`.
pub fn ids(
    tokenizer: &Tokenizer,
    text: &str,
    edition: Edition,
    language: Option<&str>,
    cangjie: Option<&Cangjie>,
) -> anyhow::Result<Vec<u32>> {
    let mut text = text.to_string();
    if edition == Edition::Multilingual {
        text = text.to_lowercase().nfkd().collect();
        if let Some(code) = language {
            text = match (code, cangjie) {
                ("ko", _) => text.trim().to_string(),
                (CHINESE, Some(cangjie)) => cangjie.encoded(&text)?,
                // the dictionary's words are composed, and so are the marks of their kana
                (JAPANESE, _) => {
                    let composed = text.nfc().collect::<String>();
                    kana::read(&composed)?.nfkd().collect()
                }
                _ => text,
            };
            if [CHINESE, JAPANESE].contains(&code) {
                ensure_read(tokenizer, &text, code)?;
            }
        }
    }
    let mut structure = control_spellings(tokenizer);
    structure.retain(|token| is_structure(token));
    text = guard_spellings(&text, &structure);
    if edition == Edition::Multilingual
        && let Some(code) = language
    {
        text = format!("[{code}]{text}");
    }
    if edition != Edition::Turbo {
        text = text.replace(' ', SPACE);
    }
    encode_prompt(tokenizer, &text, true)
}

/// Whether a control token shapes the text or names its language; the others are sounds and spaces a text may ask for.
fn is_structure(token: &str) -> bool {
    let name = token
        .strip_prefix('[')
        .and_then(|name| name.strip_suffix(']'));
    name.is_none_or(|name| {
        let language = name.len() == 2 && name.bytes().all(|b| b.is_ascii_lowercase());
        language || STRUCTURE.contains(&name) || name.starts_with(PLACEHOLDER)
    })
}

// a rare character neither table reads would be said as a token of no meaning
fn ensure_read(tokenizer: &Tokenizer, text: &str, code: &str) -> anyhow::Result<()> {
    for found in Regex::new(IDEOGRAPH)?.find_iter(text) {
        let character = found?.as_str();
        anyhow::ensure!(
            tokenizer.token_to_id(character).is_some(),
            "Chatterbox has no reading for `{character}` in the language `{code}`"
        );
    }
    Ok(())
}

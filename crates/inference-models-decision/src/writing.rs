//! What numbers and dates have in common on paper: the characters that mean the same, and the locales a text names.

use unicode_normalization::UnicodeNormalization;

// the zero of each script whose digits follow it
const ZEROS: &str = "\u{660}\u{6f0}\u{7c0}\u{966}\u{9e6}\u{a66}\u{ae6}\u{b66}\u{be6}\u{c66}\u{ce6}\u{d66}\u{e50}\u{ed0}\u{f20}\
                     \u{1040}\u{17e0}\u{1810}\u{ff10}";
// fullwidth ASCII, which is this far from its own
const FULLWIDTH: std::ops::RangeInclusive<char> = '\u{ff01}'..='\u{ff5e}';
const FULLWIDTH_SHIFT: u32 = 0xfee0;
const COMBINING: std::ops::RangeInclusive<char> = '\u{300}'..='\u{36f}';
const NUKTA: char = '\u{93c}';

/// `text` with one character for each that means the same: ASCII digits, minus signs, apostrophes and spaces.
pub(crate) fn simplified(text: &str) -> String {
    let same = |c: char| {
        let digit = |zero: char| {
            u32::from(c)
                .checked_sub(u32::from(zero))
                .filter(|d| *d < 10)
        };
        if !c.is_ascii()
            && let Some(digit) = ZEROS.chars().find_map(digit)
        {
            return char::from_digit(digit, 10);
        }
        Some(match c {
            // marks of the writing direction, which show nothing
            '\u{200b}'
            | '\u{200e}'
            | '\u{200f}'
            | '\u{61c}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2066}'..='\u{2069}'
            | '\u{feff}' => return None,
            '\n' | '\r' => '\n',
            c if c.is_whitespace() => ' ',
            '\u{2010}'..='\u{2013}' | '\u{2212}' | '\u{fe63}' => '-',
            '\u{2018}' | '\u{2019}' | '\u{2bc}' | '`' | '\u{b4}' => '\'',
            '\u{ffe5}' => '\u{a5}',
            '\u{ffe1}' => '\u{a3}',
            '\u{ffe6}' => '\u{20a9}',
            c if FULLWIDTH.contains(&c) => {
                char::from_u32(u32::from(c) - FULLWIDTH_SHIFT).unwrap_or(c)
            }
            c => c,
        })
    };
    text.chars().filter_map(same).collect()
}

/// A word without its case and accents, to look up.
pub(crate) fn folded(word: &str) -> String {
    let bare = word.nfd().filter(|c| !COMBINING.contains(c) && *c != NUKTA);
    let bare = bare.map(|c| match c {
        '\u{142}' | '\u{141}' => 'l',
        '\u{111}' | '\u{110}' => 'd',
        c => c,
    });
    bare.collect::<String>().to_lowercase()
}

/// The end of the word `text` starts with, which has only letters and the marks on them.
pub(crate) fn word_end(text: &str) -> usize {
    let is_mark = |c: char| {
        COMBINING.contains(&c)
            // the vowel signs of the scripts of Hindi and Thai are no letters to Rust
            || matches!(c, '\u{900}'..='\u{94f}' | '\u{e30}'..='\u{e4e}' | '\u{64b}'..='\u{65f}')
    };
    text.find(|c: char| !(c.is_alphabetic() || is_mark(c)))
        .unwrap_or(text.len())
}

/// How a locale writes: the decimal separator, and whether the day comes before the month in figures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Locale {
    pub decimal: Option<char>,
    pub day_first: Option<bool>,
}

/// CLDR's conventions for `language`, which `region` may have its own of.
fn locale(language: &str, region: &str) -> Option<Locale> {
    let decimal = match (language, region) {
        // written both ways
        (_, "CH" | "LI" | "ZA") | ("ar", _) | ("es", "") => None,
        ("en" | "zh" | "ja" | "ko" | "th" | "hi" | "he", _) => Some('.'),
        ("es", "MX" | "US" | "PE" | "PR" | "DO" | "GT" | "HN" | "NI" | "PA" | "SV") => Some('.'),
        (
            "de" | "fr" | "it" | "es" | "pt" | "vi" | "id" | "ru" | "pl" | "nl" | "sv" | "nb"
            | "da" | "fi" | "cs" | "sk" | "hu" | "tr" | "uk" | "ro" | "el",
            _,
        ) => Some(','),
        _ => return None,
    };
    let day_first = match (language, region) {
        ("en", "US") | ("es", "PR") => Some(false),
        // these start with the year, or write either way
        ("zh" | "ja" | "ko" | "hu" | "sv", _) | (_, "CA" | "PH" | "ZA") => None,
        ("es", "US") | ("en", "") => None,
        _ => Some(true),
    };
    Some(Locale { decimal, day_first })
}

/// The locales `text` names: by a tag with its region, such as `de-DE` or `en_US`, or by a language after a word that
/// says so, as in `lang: de`.
pub(crate) fn locales(text: &str) -> Vec<Locale> {
    const NAMED_BY: [&str; 3] = ["lang", "language", "locale"];
    let is_part = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '/');
    let mut before = "";
    let tags = text.split(|c| !is_part(c)).filter(|tag| !tag.is_empty());
    let locales = tags.filter_map(|tag| {
        let is_named = NAMED_BY.contains(&folded(before).as_str());
        before = tag;
        let (language, region) = match tag.split_once(['-', '_']) {
            Some((_, region))
                if region.len() != 2 || !region.chars().all(|c| c.is_ascii_uppercase()) =>
            {
                return None;
            }
            Some(tag) => tag,
            None if is_named => (tag, ""),
            None => return None,
        };
        locale(language, region)
    });
    locales.collect()
}

/// What all of `evidence` agrees on; `Err` when some of it contradicts the rest.
pub(crate) fn agreed<T: PartialEq>(evidence: impl IntoIterator<Item = T>) -> Result<Option<T>, ()> {
    let mut evidence = evidence.into_iter();
    let Some(first) = evidence.next() else {
        return Ok(None);
    };
    match evidence.all(|other| other == first) {
        true => Ok(Some(first)),
        false => Err(()),
    }
}

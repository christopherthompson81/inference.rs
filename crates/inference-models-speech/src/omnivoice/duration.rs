//! How many frames a text takes to speak (`RuleDurationEstimator`): each character weighs about as long as it takes to say,
//! against a clip whose text and length are known.

use unicode_categories::UnicodeCategories;

// the text and frames of a voice of ordinary pace, for when there is no clip
const DEFAULT_TEXT: &str = "Nice to meet you.";
const DEFAULT_FRAMES: usize = 25;
// below this many frames the estimate is raised, by the cube root of how far below it is
const SHORT_FRAMES: f64 = 50.0;
const SHORT_BOOST: f64 = 3.0;

const LATIN: f64 = 1.0;
const SPACE: f64 = 0.2;
const PUNCTUATION: f64 = 0.5;
const DIGIT: f64 = 3.5;
const TATWEEL: char = '\u{640}';
/// The last code point of each run of scripts, and what a letter of it weighs beside a Latin one.
const SCRIPTS: [(u32, f64); 34] = [
    (0x058F, 1.0),
    (0x08FF, 1.5),
    (0x0DFF, 1.8),
    (0x0EFF, 1.5),
    (0x109F, 1.8),
    (0x10FF, 1.0),
    (0x11FF, 2.5),
    (0x139F, 3.0),
    (0x177F, 1.0),
    (0x17FF, 1.8),
    (0x18FF, 1.0),
    (0x1C7F, 1.8),
    (0x1CBF, 1.0),
    (0x1CFF, 1.8),
    (0x1EFF, 1.0),
    (0x30FF, 2.2),
    (0x312F, 3.0),
    (0x318F, 2.5),
    (0xA4CF, 3.0),
    (0xA7FF, 1.0),
    (0xA82F, 1.8),
    (0xA87F, 1.0),
    (0xA95F, 1.8),
    (0xA97F, 2.5),
    (0xAAFF, 1.8),
    (0xAB2F, 3.0),
    (0xABBF, 1.0),
    (0xABFF, 1.8),
    (0xD7AF, 2.5),
    (0xFAFF, 3.0),
    (0xFDFF, 1.5),
    (0xFE6F, 1.0),
    (0xFEFF, 1.5),
    (0xFFEF, 1.0),
];
const HISTORIC_CJK: u32 = 0x20000;
const CJK: f64 = 3.0;

fn weight(c: char) -> f64 {
    if c.is_ascii_alphabetic() {
        LATIN
    } else if c == TATWEEL || c.is_mark() {
        0.0
    } else if c.is_punctuation() || c.is_symbol() {
        PUNCTUATION
    } else if c.is_separator() {
        SPACE
    } else if c.is_number() {
        DIGIT
    } else {
        let code = u32::from(c);
        match SCRIPTS.get(SCRIPTS.partition_point(|(last, _)| *last < code)) {
            Some((_, weight)) => *weight,
            None if code > HISTORIC_CJK => CJK,
            None => LATIN,
        }
    }
}

fn total(text: &str) -> f64 {
    text.chars().map(weight).sum()
}

/// The frames `text` takes at `speed`, in the voice of a clip whose text and frames are `reference`.
pub fn frames(text: &str, reference: Option<(&str, usize)>, speed: f32) -> usize {
    let (said, length) = reference
        .filter(|(said, _)| !said.is_empty())
        .unwrap_or((DEFAULT_TEXT, DEFAULT_FRAMES));
    let said = total(said);
    if said == 0.0 || length == 0 {
        return 1;
    }
    #[allow(clippy::cast_precision_loss)]
    let mut frames = total(text) / (said / length as f64);
    if frames < SHORT_FRAMES {
        frames = SHORT_FRAMES * (frames / SHORT_FRAMES).powf(1.0 / SHORT_BOOST);
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let frames = (frames / f64::from(speed)) as usize;
    frames.max(1)
}

//! Japanese as Chatterbox reads it: kanji as the hiragana of their readings, all else as written.

use vernacula_phonemizer::core::js_string::{JsString, js};
use vernacula_phonemizer::languages::japanese::counters::read_counter;
use vernacula_phonemizer::languages::japanese::kanji::{
    Readings, apply_reading_segments, segment_text, try_readings,
};

use crate::kokoro::g2p::{DATA_ENV, DATA_REPO};

// a particle's letters sound otherwise than a word's, so the authors' code sets words with them off by a space
const LIKE_PARTICLES: [char; 2] = ['は', 'へ'];
const REPEATED: [&str; 2] = ["々", "〻"];
const NUMERALS: &str = "0123456789一二三四五六七八九十百千";
// a number after which counters keep their plain readings, and how it is read
const PLAIN: (f64, &str) = (15.0, "じゅうご");

/// The dictionary of readings, loaded from the phonemizer's data the first time.
pub fn readings() -> anyhow::Result<&'static Readings> {
    try_readings().map_err(|why| {
        anyhow::anyhow!(
            "Chatterbox reads Japanese through vernacula-phonemizer's data ({DATA_REPO}, or {DATA_ENV}): {why}"
        )
    })
}

/// `text`, composed, with its kanji read.
pub fn read(text: &str) -> anyhow::Result<String> {
    let dictionary = readings()?;
    let mut read = String::new();
    // this writes particles as they sound, so only where it divides the text is taken from it
    let divided = segment_text(&js(text)).to_string();
    let mut divided = divided.chars();
    let mut phrase = String::new();
    for written in text.chars() {
        if divided.next() == Some(' ') && written != ' ' {
            divided.next();
            read_phrase(&js(&phrase), dictionary, &mut read);
            phrase.clear();
        }
        phrase.push(written);
    }
    read_phrase(&js(&phrase), dictionary, &mut read);
    Ok(read)
}

fn read_phrase(phrase: &JsString, dictionary: &Readings, read: &mut String) {
    let chars = phrase.code_point_strings();
    // of each word one or, where its reading divides, more; one for a run of anything else
    let mut segments = apply_reading_segments(phrase).into_iter();
    let (mut in_run, mut after_kanji) = (false, false);
    let mut at = 0;
    while let Some(first) = chars.get(at) {
        let repeats = after_kanji && REPEATED.iter().any(|mark| *first == *mark);
        let most = dictionary.max_key_length.min(chars.len() - at);
        let word = (1..=most).rev().find_map(|len| {
            let written = JsString::join(&chars[at..at + len], &JsString::new());
            Some((len, dictionary.map.get(&written)?.len()))
        });
        let word = word.filter(|_| !repeats);
        if !repeats && word.is_none() && !dictionary.fallback.contains_key(first) {
            if !in_run {
                segments.next();
            }
            read.push_str(&first.to_string());
            (in_run, after_kanji) = (true, false);
            at += 1;
            continue;
        }
        let mut reading = segments.next().unwrap_or_default();
        let (len, whole) = word.unwrap_or((1, reading.len()));
        while len > 1
            && reading.len() < whole
            && let Some(more) = segments.next()
        {
            reading.push_str(&more);
        }
        let mut reading = reading.to_string();
        let counts = at > 0 && NUMERALS.contains(&chars[at - 1].to_string());
        if len == 1
            && counts
            && let Some(counted) = read_counter(PLAIN.0, first)
            && let Some(counter) = counted.to_string().strip_prefix(PLAIN.1)
        {
            reading = counter.to_string();
        }
        if !repeats && reading.starts_with(LIKE_PARTICLES) {
            read.push(' ');
        }
        read.push_str(&reading);
        (in_run, after_kanji) = (false, len == 1);
        at += len;
    }
}

//! What the text model reads: the language and voice tags, the text (the clip's before the asked one) and how a long text
//! is cut up, as the `omnivoice` package prepares them.

use inference_nn::prompt_text::{
    PromptPiece::{self, Engine, Text},
    encode_prompt_pieces,
};
use tokenizers::Tokenizer;

// `id<tab>name` of each language, and `kind<tab>English<tab>Chinese` of each voice attribute, from the package's tables
const LANGUAGES: &str = include_str!("languages.tsv");
const VOICE_DESIGN: &str = include_str!("voice_design.tsv");
const NO_VALUE: &str = "None";
const ACCENT: &str = "accent";
const DIALECT: &str = "dialect";
const CHINESE_COMMA: char = '\u{FF0C}';
const CHINESE_FULL_STOP: char = '\u{3002}';

const NONVERBAL_TAGS: [&str; 13] = [
    "[laughter]",
    "[sigh]",
    "[confirmation-en]",
    "[question-en]",
    "[question-ah]",
    "[question-oh]",
    "[question-ei]",
    "[question-yi]",
    "[surprise-ah]",
    "[surprise-oh]",
    "[surprise-wa]",
    "[surprise-yo]",
    "[dissatisfaction-hnn]",
];

// ASCII marks, then the Chinese and typographic ones
const SENTENCE_MARKS: &str = ".,;:!?\u{3002}\u{FF0C}\u{FF1B}\u{FF1A}\u{FF01}\u{FF1F}";
const CLOSING_MARKS: &str = "\"'\u{201C}\u{201D}\u{2018}\u{2019}\u{FF09}]\u{300B}>\u{300D}\u{3011}";
const END_MARKS: &str = ";:,.!?)]}\"'\u{2026}\u{201C}\u{201D}\u{2018}\u{2019}\u{FF1B}\u{FF1A}\u{FF0C}\u{3002}\u{FF01}\u{FF1F}\u{3001}\u{FF09}\u{3011}";
const ABBREVIATIONS: &str = "Mr. Mrs. Ms. Dr. Prof. Sr. Jr. Rev. Fr. Hon. Pres. Gov. Capt. Gen. Sen. Rep. Col. Maj. Lt. \
     Cmdr. Sgt. Cpl. Co. Corp. Inc. Ltd. Est. Dept. St. Ave. Blvd. Rd. Mt. Ft. No. Jan. Feb. Mar. Apr. Aug. Sep. Sept. \
     Oct. Nov. Dec. i.e. e.g. vs. Vs. Etc. approx. fig. def.";
// a shorter piece joins its neighbour
const MIN_CHUNK: usize = 3;

fn is_chinese(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

/// The id of a language given by id or by English name.
pub fn language(asked: &str) -> anyhow::Result<Option<&'static str>> {
    if asked.eq_ignore_ascii_case(NO_VALUE) {
        return Ok(None);
    }
    let name = asked.to_lowercase();
    let mut rows = LANGUAGES.lines().filter_map(|line| line.split_once('\t'));
    rows.find(|(id, known)| *id == asked || *known == name)
        .map(|(id, _)| Some(id))
        .ok_or_else(|| {
            anyhow::anyhow!("unknown language `{asked}`; give an ISO 639 code (`en`) or an English name (`English`)")
        })
}

/// The English names `language` takes.
pub fn languages() -> impl Iterator<Item = &'static str> {
    LANGUAGES
        .lines()
        .filter_map(|line| line.split_once('\t'))
        .map(|(_, name)| name)
}

struct Attribute {
    kind: &'static str,
    english: &'static str,
    chinese: &'static str,
}

impl Attribute {
    // a dialect has no English name
    fn name(&self) -> &'static str {
        if self.english.is_empty() {
            self.chinese
        } else {
            self.english
        }
    }
}

/// The words `voice_design` takes, in English where they have it.
pub fn voice_attributes() -> impl Iterator<Item = &'static str> {
    attributes().map(|a| a.name())
}

fn attributes() -> impl Iterator<Item = Attribute> {
    VOICE_DESIGN.lines().filter_map(|line| {
        let mut fields = line.split('\t');
        Some(Attribute {
            kind: fields.next()?,
            english: fields.next()?,
            chinese: fields.next()?,
        })
    })
}

/// A voice's attributes as the model was trained to read them: all in Chinese for a dialect or a Chinese `text`, in English
/// otherwise.
pub fn voice_design(asked: &str, text: &str) -> anyhow::Result<Option<String>> {
    let mut chosen: Vec<Attribute> = Vec::new();
    for item in asked.split([',', CHINESE_COMMA]).map(str::trim) {
        if item.is_empty() {
            continue;
        }
        let name = item.to_lowercase();
        let attribute = attributes()
            .find(|a| a.english == name || a.chinese == name)
            .ok_or_else(|| {
                let known = voice_attributes().collect::<Vec<_>>();
                anyhow::anyhow!(
                    "unknown voice attribute `{item}`; give some of these, separated by commas: {}",
                    known.join(", ")
                )
            })?;
        if let Some(other) = chosen.iter().find(|a| a.kind == attribute.kind) {
            anyhow::bail!(
                "a voice has one {}, not both `{}` and `{item}`",
                attribute.kind,
                other.name()
            );
        }
        chosen.push(attribute);
    }
    let has = |kind: &str| chosen.iter().any(|a| a.kind == kind);
    anyhow::ensure!(
        !(has(ACCENT) && has(DIALECT)),
        "a voice has an English accent or a Chinese dialect, not both"
    );
    let chinese = has(DIALECT) || (!has(ACCENT) && text.chars().any(is_chinese));
    let names = chosen
        .iter()
        .map(|a| if chinese { a.chinese } else { a.english })
        .collect::<Vec<_>>();
    let separator = if chinese { "\u{FF0C}" } else { ", " };
    Ok((!names.is_empty()).then(|| names.join(separator)))
}

/// A clip's transcript, ended with a full stop when it ends in no mark.
pub fn punctuated(text: &str) -> String {
    let mut text = text.trim().to_string();
    if text.chars().last().is_some_and(|c| !END_MARKS.contains(c)) {
        let stop = if text.chars().any(is_chinese) {
            CHINESE_FULL_STOP
        } else {
            '.'
        };
        text.push(stop);
    }
    text
}

fn combined(text: &str, clip_text: Option<&str>) -> String {
    let text = match clip_text.filter(|t| !t.is_empty()) {
        Some(before) => format!("{} {}", before.trim(), text.trim()),
        None => text.trim().to_string(),
    };
    let text = text.replace(['\r', '\n'], "");
    let text = text.replace('\u{FF08}', "(").replace('\u{FF09}', ")");
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if !c.is_whitespace() {
            out.push(c);
            continue;
        }
        let mut run = String::from(c);
        while let Some(c) = chars.next_if(|c| c.is_whitespace()) {
            run.push(c);
        }
        // Chinese is written without spaces
        let beside_chinese = out.chars().last().is_some_and(is_chinese)
            || chars.peek().copied().is_some_and(is_chinese);
        if beside_chinese {
            continue;
        }
        let mut blank = false;
        for c in run.chars() {
            let blanks = matches!(c, ' ' | '\t');
            if !blanks {
                out.push(c);
            } else if !blank {
                out.push(' ');
            }
            blank = blanks;
        }
    }
    out
}

/// One utterance's text side.
pub struct Script<'a> {
    pub text: &'a str,
    pub language: Option<&'a str>,
    pub voice: Option<&'a str>,
    /// The clip's transcript; the clip's own codes follow the text.
    pub clip_text: Option<&'a str>,
}

impl Script<'_> {
    /// The ids before the audio.
    pub fn ids(&self, tokenizer: &Tokenizer) -> anyhow::Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut encode = |pieces: &[PromptPiece]| -> anyhow::Result<()> {
            ids.extend(encode_prompt_pieces(tokenizer, pieces)?);
            Ok(())
        };
        let denoise = match self.clip_text {
            Some(_) => "<|denoise|>",
            None => "",
        };
        encode(&[
            Engine(denoise),
            Engine("<|lang_start|>"),
            Text(self.language.unwrap_or(NO_VALUE)),
            Engine("<|lang_end|><|instruct_start|>"),
            Text(self.voice.unwrap_or(NO_VALUE)),
            Engine("<|instruct_end|>"),
        ])?;
        // each tag is tokenized alone, so its ids do not depend on the words around it
        let text = combined(self.text, self.clip_text);
        let mut before = "<|text_start|>";
        let mut rest = text.as_str();
        while let Some((at, tag)) = NONVERBAL_TAGS
            .iter()
            .filter_map(|tag| rest.find(tag).map(|at| (at, *tag)))
            .min()
        {
            encode(&[Engine(before), Text(&rest[..at])])?;
            encode(&[Engine(tag)])?;
            before = "";
            rest = &rest[at + tag.len()..];
        }
        encode(&[Engine(before), Text(rest), Engine("<|text_end|>")])?;
        Ok(ids)
    }
}

/// `text` cut at its punctuation into pieces of at most `limit` characters where that can be.
pub fn chunks(text: &str, limit: usize) -> Vec<String> {
    let mut sentences: Vec<Vec<char>> = Vec::new();
    let mut sentence: Vec<char> = Vec::new();
    for c in text.chars() {
        let mark = SENTENCE_MARKS.contains(c);
        if sentence.is_empty()
            && (mark || CLOSING_MARKS.contains(c))
            && let Some(before) = sentences.last_mut()
        {
            before.push(c);
            continue;
        }
        sentence.push(c);
        let abbreviated = || {
            let so_far = sentence.iter().collect::<String>();
            let word = so_far.split_whitespace().last().unwrap_or_default();
            ABBREVIATIONS.split_whitespace().any(|known| known == word)
        };
        if mark && !(c == '.' && abbreviated()) {
            sentences.push(std::mem::take(&mut sentence));
        }
    }
    if !sentence.is_empty() {
        sentences.push(sentence);
    }
    let mut merged: Vec<Vec<char>> = Vec::new();
    for sentence in sentences {
        match merged.last_mut() {
            Some(chunk) if chunk.len() + sentence.len() <= limit => chunk.extend(sentence),
            _ => merged.push(sentence),
        }
    }
    let first_is_short = merged.first().is_some_and(|chunk| chunk.len() < MIN_CHUNK);
    let mut chunks: Vec<Vec<char>> = Vec::new();
    for (i, chunk) in merged.into_iter().enumerate() {
        match chunks.last_mut() {
            Some(before) if chunk.len() < MIN_CHUNK || (i == 1 && first_is_short) => {
                before.extend(chunk);
            }
            _ => chunks.push(chunk),
        }
    }
    chunks
        .into_iter()
        .map(|chunk| chunk.into_iter().collect::<String>().trim().to_string())
        .filter(|chunk| !chunk.is_empty())
        .collect()
}

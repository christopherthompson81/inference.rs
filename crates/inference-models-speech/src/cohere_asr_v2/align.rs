//! Word times by forced alignment, as transformers' `CohereAsrV2Processor.align_word_timestamps` computes them: a
//! transcript's CTC labels on one encoder block's frames (80 ms), then each word's start and end on the spectrogram's
//! (10 ms) where the boundary head puts them.

use inference_tensor::{Error, Result};
use tokenizers::{
    Decoder as _, NormalizedString, Normalizer as _, Tokenizer, decoders::DecoderWrapper,
};
use unicode_categories::UnicodeCategories;
use unicode_normalization::UnicodeNormalization;

/// SentencePiece's word-start marker, which is also the alignment vocabulary's blank.
pub(super) const WORD_START: &str = "\u{2581}";
const UNREACHABLE: f64 = -1e18;
// most a frame of the CTC head is split into for speech with more labels than frames
const MAX_SPLIT: usize = 2;
// chunks past a cut that an alignment over several chunks reads before it settles the cut
const CHUNKS_AHEAD: usize = 2;

fn msg(e: impl std::fmt::Display) -> Error {
    Error::Msg(e.to_string())
}

/// How far, at what cost and how close together the boundary head may place words (`processor_config.json`).
#[derive(Debug, Clone, Copy)]
pub struct BoundaryLimits {
    pub window: usize,
    pub penalty: f64,
    pub min_duration: usize,
}

/// A word (a token, in text without spaces) as the main tokenizer's pieces, and its CTC labels: none for punctuation.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pieces: Vec<String>,
    labels: Vec<u32>,
}

impl Word {
    pub fn is_labelled(&self) -> bool {
        !self.labels.is_empty()
    }
}

/// A word and its `(start, end)` in the audio's spectrogram frames, none where it could not be placed.
pub type PlacedWord = (Word, Option<(usize, usize)>);

/// The alignment heads' outputs over one chunk of audio.
pub struct ChunkScores {
    /// Spectrogram frames.
    pub frames: usize,
    /// CTC log-probabilities, a row of the text's classes (the blank last) per encoder frame.
    pub log_probs: Vec<f32>,
    /// Log-sigmoid scores of a word starting and ending at each spectrogram frame.
    pub starts: Vec<f64>,
    pub ends: Vec<f64>,
}

pub struct Aligner {
    text: Tokenizer,
    labels: Tokenizer,
    blank: u32,
    limits: BoundaryLimits,
    // spectrogram frames per encoder frame
    factor: usize,
}

// Python's `str.casefold` of an NFKC character, as far as the model's languages (and Turkish) go
fn casefold(c: char, out: &mut String) {
    match c {
        '\u{df}' | '\u{1e9e}' => out.push_str("ss"),
        '\u{131}' => out.push(c),
        // uppercasing first folds what `to_lowercase` alone keeps apart, such as Greek's final sigma
        _ => out.extend(c.to_uppercase().flat_map(char::to_lowercase)),
    }
}

fn is_chinese_or_japanese(c: char) -> bool {
    matches!(u32::from(c),
        0x4E00..=0x9FFF
        | 0x3400..=0x4DBF
        | 0x20000..=0x2A6DF
        | 0x2A700..=0x2CEAF
        | 0xF900..=0xFAFF
        | 0x2F800..=0x2FA1F
        | 0x3040..=0x30FF
        | 0x31F0..=0x31FF
        | 0xFF66..=0xFF9F)
}

/// Whether most letters of `text` are Chinese characters or kana, which are written without spaces.
pub fn is_unspaced(text: &str) -> bool {
    let (mut letters, mut unspaced) = (0, 0);
    for c in text.chars().filter(|c| c.is_letter()) {
        letters += 1;
        unspaced += usize::from(is_chinese_or_japanese(c));
    }
    2 * unspaced > letters
}

fn repeats(labels: &[u32]) -> usize {
    labels.windows(2).filter(|w| w[0] == w[1]).count()
}

/// The frames `(start, end)` of each of `labels` (class indices) on the likeliest CTC path over `frames` frames,
/// breaking ties as torchaudio's `forced_align`. `score` gives a class' log-probability at a frame. The caller has
/// checked that a frame per label and one between repeated labels fit.
fn forced_align(
    frames: usize,
    labels: &[u32],
    blank: usize,
    score: impl Fn(usize, usize) -> f32,
) -> Vec<(usize, usize)> {
    if labels.is_empty() {
        return Vec::new();
    }
    // states 2i + 1 are the labels and the even ones the blanks around them
    let states = 2 * labels.len() + 1;
    let class = |state: usize| match state % 2 {
        0 => blank,
        _ => labels[state / 2] as usize,
    };
    let mut previous = vec![f32::NEG_INFINITY; states];
    previous[0] = score(0, blank);
    previous[1] = score(0, class(1));
    let mut current = vec![f32::NEG_INFINITY; states];
    let mut back = vec![0u8; frames * states];
    for t in 1..frames {
        // states no path reaches yet, or none could finish from, stay at -inf or lose the final comparison
        let first = states.saturating_sub(2 * (frames - t) + 1);
        let last = (2 * t + 2).min(states);
        current.fill(f32::NEG_INFINITY);
        for state in first..last {
            let stay = previous[state];
            let step = match state {
                0 => f32::NEG_INFINITY,
                _ => previous[state - 1],
            };
            let skips = state % 2 == 1 && state > 1 && class(state) != class(state - 2);
            let skip = match skips {
                true => previous[state - 2],
                false => f32::NEG_INFINITY,
            };
            let (best, from) = if skip > step && skip > stay {
                (skip, 2)
            } else if step > stay && step > skip {
                (step, 1)
            } else {
                (stay, 0)
            };
            current[state] = best + score(t, class(state));
            back[t * states + state] = from;
        }
        std::mem::swap(&mut previous, &mut current);
    }
    let mut state = match previous[states - 1] > previous[states - 2] {
        true => states - 1,
        false => states - 2,
    };
    let mut spans = vec![(0, 0); labels.len()];
    for t in (0..frames).rev() {
        if state % 2 == 1 {
            let span = &mut spans[state / 2];
            span.0 = t;
            span.1 = span.1.max(t + 1);
        }
        state -= back[t * states + state] as usize;
    }
    spans
}

/// Places every word's start and end, `start_1 < end_1 <= start_2 < end_2 <= ...`, each word at least the minimum
/// duration and each boundary within the window of its anchor, for the best sum of scores less the penalty per frame
/// moved. None if nothing satisfies that.
fn place_boundaries(
    starts: &[f64],
    ends: &[f64],
    anchors: &[(usize, usize)],
    limits: &BoundaryLimits,
) -> Option<Vec<(usize, usize)>> {
    struct Row {
        low: usize,
        // for each position, the best index into the previous row
        back: Vec<usize>,
    }
    let mut rows: Vec<Row> = Vec::with_capacity(2 * anchors.len());
    // the running best of the last row up to each position, and the latest position reaching it
    let mut best: Vec<(f64, usize)> = Vec::new();
    let mut values: Vec<f64> = Vec::new();
    for boundary in 0..2 * anchors.len() {
        let (start, end) = anchors[boundary / 2];
        let is_end = boundary % 2 == 1;
        let (anchor, scores) = if is_end { (end, ends) } else { (start, starts) };
        let low = anchor.saturating_sub(limits.window);
        let high = (anchor + limits.window).min(scores.len() - 1);
        if low > high {
            return None;
        }
        let own = |p: usize| scores[p] - limits.penalty * p.abs_diff(anchor) as f64;
        let mut back = Vec::with_capacity(high - low + 1);
        values = (low..=high)
            .map(|p| {
                let Some(previous) = rows.last() else {
                    back.push(0);
                    return own(p);
                };
                let gap = if is_end { limits.min_duration } else { 0 };
                let Some(latest) = p.checked_sub(gap + previous.low) else {
                    back.push(0);
                    return UNREACHABLE;
                };
                let (value, index) = best[latest.min(best.len() - 1)];
                back.push(index);
                match value > UNREACHABLE / 2. {
                    true => own(p) + value,
                    false => UNREACHABLE,
                }
            })
            .collect();
        if values.iter().all(|&v| v < UNREACHABLE / 2.) {
            return None;
        }
        best.clear();
        for (i, &value) in values.iter().enumerate() {
            best.push(match best.last() {
                Some(&last) if value < last.0 => last,
                _ => (value, i),
            });
        }
        rows.push(Row { low, back });
    }
    let mut index = 0;
    for (i, value) in values.iter().enumerate() {
        if *value > values[index] {
            index = i;
        }
    }
    let mut path = vec![0; rows.len()];
    for (at, row) in rows.iter().enumerate().rev() {
        path[at] = row.low + index;
        index = row.back[index];
    }
    Some(
        path.as_chunks()
            .0
            .iter()
            .map(|&[start, end]| (start, end))
            .collect(),
    )
}

impl Aligner {
    /// `text` is the model's tokenizer and `labels` the CTC head's (`alignment_tokenizer/`).
    pub fn new(
        text: Tokenizer,
        labels: Tokenizer,
        limits: BoundaryLimits,
        factor: usize,
    ) -> Result<Self> {
        let blank = labels
            .token_to_id(WORD_START)
            .ok_or_else(|| msg(format!("the alignment tokenizer has no `{WORD_START}`")))?;
        Ok(Self {
            text,
            labels,
            blank,
            limits,
            factor,
        })
    }

    fn pieces(&self, text: &str, unspaced: bool) -> Result<Vec<String>> {
        if unspaced {
            let encoding = self.text.encode(text, false).map_err(msg)?;
            return Ok(encoding.get_tokens().to_vec());
        }
        let mut normalized = NormalizedString::from(text);
        if let Some(normalizer) = self.text.get_normalizer() {
            normalizer.normalize(&mut normalized).map_err(msg)?;
        }
        Ok(normalized
            .get()
            .split(WORD_START)
            .filter(|word| !word.is_empty())
            .map(|word| format!("{WORD_START}{word}"))
            .collect())
    }

    /// The text of `pieces`, less the space before a first word.
    fn decode(&self, pieces: Vec<String>) -> Result<String> {
        let decoder: &DecoderWrapper = self
            .text
            .get_decoder()
            .ok_or_else(|| msg("the tokenizer has no decoder"))?;
        decoder.decode(pieces).map_err(msg)
    }

    /// The words of `text` with their labels; `unspaced` text (Chinese, Japanese) is timed token by token.
    pub fn words(&self, text: &str, unspaced: bool) -> Result<Vec<Word>> {
        self.pieces(text, unspaced)?
            .into_iter()
            .map(|piece| {
                let mut folded = String::new();
                for c in self.decode(vec![piece.clone()])?.nfkc() {
                    casefold(c, &mut folded);
                }
                let encoding = self.labels.encode(folded, false).map_err(msg)?;
                Ok(Word {
                    pieces: vec![piece],
                    labels: encoding
                        .get_ids()
                        .iter()
                        .copied()
                        .filter(|&id| id != self.blank)
                        .collect(),
                })
            })
            .collect()
    }

    /// The CTC classes `words` need scored: their labels in order, then the blank.
    pub fn classes(&self, words: &[Word]) -> Vec<u32> {
        let mut classes: Vec<u32> = words.iter().flat_map(|w| w.labels.clone()).collect();
        classes.sort_unstable();
        classes.dedup();
        classes.push(self.blank);
        classes
    }

    /// Places `words` in the audio of `chunks`, taken as one sequence; `classes` as [`Self::classes`] gives them.
    pub fn place(
        &self,
        words: Vec<Word>,
        classes: &[u32],
        chunks: &[ChunkScores],
    ) -> Vec<PlacedWord> {
        let labels: Vec<u32> = words
            .iter()
            .flat_map(|word| &word.labels)
            .map(|label| {
                let at = classes.partition_point(|c| c < label && *c != self.blank);
                u32::try_from(at).expect("a class index")
            })
            .collect();
        let spans = match chunks {
            [chunk] => self.label_spans(&labels, classes.len(), chunk),
            _ => self.label_spans_across(&labels, classes.len(), chunks),
        };
        // a word is placed when all its labels are
        let mut next = 0;
        let mut anchors = Vec::new();
        for word in words.iter().filter(|w| w.is_labelled()) {
            let end = next + word.labels.len();
            if end > spans.len() {
                break;
            }
            anchors.push((spans[next].0, spans[end - 1].1));
            next = end;
        }
        let labelled = words.iter().filter(|w| w.is_labelled()).count();
        if anchors.len() < labelled {
            tracing::warn!(
                "the last {} of {labelled} words could not be timed",
                labelled - anchors.len()
            );
        }
        let mut placed = self.refine(anchors, chunks).into_iter();
        words
            .into_iter()
            .map(|word| {
                let span = if word.is_labelled() {
                    placed.next()
                } else {
                    None
                };
                (word, span)
            })
            .collect()
    }

    // the CTC head's words where the boundary head puts them
    fn refine(&self, anchors: Vec<(usize, usize)>, chunks: &[ChunkScores]) -> Vec<(usize, usize)> {
        if anchors.is_empty() {
            return anchors;
        }
        let scores = |of: fn(&ChunkScores) -> &[f64]| -> Vec<f64> {
            let mut scores: Vec<f64> = chunks.iter().flat_map(of).copied().collect();
            // one more position, where the last word can end
            scores.extend(scores.last().copied());
            scores
        };
        let (starts, ends) = (scores(|c| &c.starts), scores(|c| &c.ends));
        if let Some(placed) = place_boundaries(&starts, &ends, &anchors, &self.limits) {
            return placed;
        }
        tracing::debug!("no placement keeps every word long enough; the words keep the CTC times");
        let total = chunks.iter().map(|c| c.frames).sum();
        anchors
            .into_iter()
            .map(|(start, end)| (start, end.min(total)))
            .collect()
    }

    // each label's spectrogram frames in one chunk, or none when it is too short for them
    fn label_spans(
        &self,
        labels: &[u32],
        classes: usize,
        chunk: &ChunkScores,
    ) -> Vec<(usize, usize)> {
        let frames = chunk.log_probs.len() / classes;
        let needed = labels.len() + repeats(labels);
        let Some(split) = (1..=MAX_SPLIT).find(|split| frames * split >= needed) else {
            return Vec::new();
        };
        let step = self.factor / split;
        forced_align(frames * split, labels, classes - 1, |t, class| {
            chunk.log_probs[t / split * classes + class]
        })
        .into_iter()
        .map(|(start, end)| (start * step, end * step))
        .collect()
    }

    // The same over several chunks, for as many labels as the audio holds. The labels left are aligned over the chunks
    // not settled yet and the next two; the alignment is kept up to a cut between chunks where it is on a blank on both
    // sides of it.
    fn label_spans_across(
        &self,
        labels: &[u32],
        classes: usize,
        chunks: &[ChunkScores],
    ) -> Vec<(usize, usize)> {
        let blank = classes - 1;
        // each encoder frame's class scores and its spectrogram frames, from its own chunk's start
        let mut rows: Vec<&[f32]> = Vec::new();
        let mut times: Vec<(usize, usize)> = Vec::new();
        let mut cuts = vec![0];
        let mut chunk_start = 0;
        for chunk in chunks {
            for (i, row) in chunk.log_probs.chunks_exact(classes).enumerate() {
                let start = i * self.factor;
                let end = (start + self.factor).min(chunk.frames);
                rows.push(row);
                times.push((chunk_start + start, chunk_start + end));
            }
            chunk_start += chunk.frames;
            cuts.push(rows.len());
        }
        let mut spans = Vec::new();
        let mut first = 0;
        for cut in 1..=chunks.len() {
            if spans.len() == labels.len() {
                break;
            }
            let last = (cut + CHUNKS_AHEAD).min(chunks.len());
            let to_the_end = last == chunks.len();
            let window = &rows[cuts[first]..cuts[last]];
            let left = &labels[spans.len()..];
            // at most a label a frame, or all those left at the end of the audio
            let piece = match to_the_end {
                true => left,
                false => &left[..left.len().min(window.len())],
            };
            let needed = piece.len() + repeats(piece);
            // free frames after the audio, every class at probability 1, let the text end anywhere
            let free = !to_the_end || window.len() < needed;
            let frames = window.len() + if free { needed } else { 0 };
            let aligned = forced_align(frames, piece, blank, |t, class| {
                window.get(t).map_or(0., |row| row[class])
            });
            let end = cuts[cut] - cuts[first];
            let on_label = |t: usize| aligned.iter().any(|s| s.0 <= t && t < s.1);
            if cut < chunks.len() && (on_label(end - 1) || on_label(end)) {
                continue;
            }
            let offset = cuts[first];
            spans.extend(
                aligned
                    .into_iter()
                    .filter(|span| span.0 < end)
                    .map(|(s, e)| (times[offset + s].0, times[offset + e.min(end) - 1].1)),
            );
            first = cut;
        }
        spans
    }

    /// The words that join to the transcript again: punctuation goes with the word before it (the first word, at the
    /// start), and words that were not placed share the time up to the next placed word, or `total` frames.
    pub fn joined(
        &self,
        placed: Vec<PlacedWord>,
        total: usize,
    ) -> Result<Vec<(String, usize, usize)>> {
        let mut words: Vec<PlacedWord> = Vec::new();
        for (word, span) in placed {
            match words.last_mut() {
                Some((last, _)) if !word.is_labelled() => last.pieces.extend(word.pieces),
                Some((last, last_span)) if !last.is_labelled() => {
                    last.pieces.extend(word.pieces);
                    last.labels = word.labels;
                    *last_span = span;
                }
                _ => words.push((word, span)),
            }
        }
        let mut out = Vec::with_capacity(words.len());
        let mut from = 0;
        let mut at = 0;
        while at < words.len() {
            let span = match words[at].1 {
                Some(span) => span,
                None => {
                    let rest = &words[at..];
                    let count = rest.iter().take_while(|w| w.1.is_none()).count();
                    let to = rest.get(count).and_then(|w| w.1).map_or(total, |s| s.0);
                    (from, from + to.saturating_sub(from) / count)
                }
            };
            from = span.1;
            out.push((self.decode(words[at].0.pieces.clone())?, span.0, span.1));
            at += 1;
        }
        Ok(out)
    }
}

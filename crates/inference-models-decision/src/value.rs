//! A value read from the state: which of its tokens the answer runs between, and what the characters there say.

use std::{collections::VecDeque, ops::Range};

use inference_nn::{decision::LabelDecision, prompt_text::TEXT_GUARD};
use inference_protocol::openai::DecisionAnswer;
use serde_json::Value;

use crate::{PythonJson, date, number};

// the most tokens an answer runs over
const MAX_TEXT_TOKENS: usize = 512;
const MAX_FIGURE_TOKENS: usize = 32;
const FOUND: f64 = 0.5;
/// The lines of the answer: where the value starts and where it ends.
pub(crate) const SLOTS: [&str; 2] = ["start", "end"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueKind {
    Text,
    Number,
    Date,
}

/// What is read, and the unit a number is asked for in.
pub struct ValueQuestion {
    pub kind: ValueKind,
    pub unit: Option<String>,
}

impl ValueQuestion {
    fn name(&self) -> &'static str {
        match self.kind {
            ValueKind::Text => "text",
            ValueKind::Number => "number",
            ValueKind::Date => "date",
        }
    }

    /// What the prompt asks for after the question.
    pub(crate) fn ask(&self, guard: impl Fn(&str) -> String) -> String {
        let unit = self.unit.as_deref().map(guard);
        let unit = unit.map_or(String::new(), |unit| format!(" (unit: {unit})"));
        format!(
            "\n\nRead the {}{unit} from the state, or nothing if it is absent.",
            self.name()
        )
    }

    /// The answer from each slot's scores: row 0's, which stands for no answer, then one per place of the state.
    pub fn answer(
        &self,
        profile: &LabelDecision,
        state: Option<&StateText>,
        places: &[Place],
        scores: &[Vec<f64>; SLOTS.len()],
    ) -> DecisionAnswer {
        let [starts, ends] = scores.each_ref().map(|scores| log_softmax(scores));
        let absent = starts.first().map_or(1.0, |p| p.exp());
        let found = profile.calibrated(&format!("found:{}", self.name()), 1.0 - absent);
        let most = match self.kind {
            ValueKind::Text => MAX_TEXT_TOKENS,
            ValueKind::Number | ValueKind::Date => MAX_FIGURE_TOKENS,
        };
        // d1 also gives none where nothing is likelier than an answer before the calibration
        let excerpt = (found >= FOUND && 1.0 - absent >= FOUND)
            .then(|| best_span(places, &starts, &ends, most))
            .flatten()
            .and_then(|(start, end)| state?.excerpt(start..end));
        let Some(excerpt) = excerpt else {
            return self.shaped(None, found, None, (None, None));
        };
        let (number, date) = match self.kind {
            ValueKind::Text => Default::default(),
            ValueKind::Number => (number::read(&excerpt, self.unit.as_deref()), None),
            ValueKind::Date => (Default::default(), date::read(&excerpt)),
        };
        self.shaped(Some(excerpt), found, date, number)
    }

    fn shaped(
        &self,
        excerpt: Option<Excerpt>,
        found: f64,
        date: Option<String>,
        (number, unit): (Option<f64>, Option<String>),
    ) -> DecisionAnswer {
        let (text, span, path) = match excerpt {
            Some(excerpt) => (Some(excerpt.text), Some(excerpt.span), excerpt.path),
            None => (None, None, None),
        };
        match self.kind {
            ValueKind::Text => DecisionAnswer::Text {
                text,
                span,
                found,
                path,
            },
            ValueKind::Number => DecisionAnswer::Number {
                number,
                unit,
                text,
                span,
                found,
                path,
            },
            ValueKind::Date => DecisionAnswer::Date {
                date,
                text,
                span,
                found,
                path,
            },
        }
    }
}

/// A token an answer can start or end at: its row of the prompt, and the bytes of the state it holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Place {
    pub row: usize,
    pub at: Range<usize>,
}

fn log_softmax(scores: &[f64]) -> Vec<f64> {
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total = scores.iter().map(|z| (z - max).exp()).sum::<f64>().ln();
    scores.iter().map(|z| z - max - total).collect()
}

/// The bytes between the likeliest start and end, at most `most` tokens apart. The scores are led by row 0's.
fn best_span(
    places: &[Place],
    starts: &[f64],
    ends: &[f64],
    most: usize,
) -> Option<(usize, usize)> {
    let (starts, ends) = (starts.get(1..)?, ends.get(1..)?);
    // the starts an end can still have, each likelier than those after it
    let mut window = VecDeque::new();
    let mut best: Option<(f64, usize, usize)> = None;
    for end in 0..places.len() {
        while window
            .back()
            .is_some_and(|&s: &usize| starts[s] < starts[end])
        {
            window.pop_back();
        }
        window.push_back(end);
        while window
            .front()
            .is_some_and(|&s| places[end].row - places[s].row >= most)
        {
            window.pop_front();
        }
        let Some(&start) = window.front() else {
            continue;
        };
        let score = starts[start] + ends[end];
        if best.is_none_or(|(top, ..)| score > top) {
            best = Some((score, start, end));
        }
    }
    best.map(|(_, start, end)| (places[start].at.start, places[end].at.end))
}

/// The state as the prompt has it, guards included.
pub struct StateText {
    text: String,
    /// where it starts in the prompt
    start: usize,
    /// the strings among its values, unless it is text itself
    strings: Option<Vec<JsonString>>,
}

/// A string value of the state's JSON: the bytes between its quotes, and its JSON pointer (RFC 6901).
struct JsonString {
    at: Range<usize>,
    pointer: String,
}

/// The part of the state an answer is in.
pub(crate) struct Excerpt {
    pub text: String,
    /// its first character and the one after its last, in the state as written without guards
    pub span: [usize; 2],
    pub path: Option<String>,
    /// what stands before and after it, in the same string if the state is JSON
    pub before: String,
    pub after: String,
    /// the state's other strings
    pub others: Vec<String>,
    /// it is a piece of JSON outside of its strings
    pub is_json: bool,
}

impl StateText {
    /// `state` as `layout` writes it, which starts at `start` in the prompt.
    pub(crate) fn new(state: &Value, layout: &PythonJson<'_>, start: usize) -> Self {
        if let Value::String(text) = state {
            return Self {
                text: text.clone(),
                start,
                strings: None,
            };
        }
        let text = layout.dumps(state);
        let mut strings = Vec::new();
        find_strings(state, String::new(), &text, &mut 0, layout, &mut strings);
        Self {
            text,
            start,
            strings: Some(strings),
        }
    }

    pub(crate) fn text(&self) -> &str {
        &self.text
    }

    /// The tokens that hold some of the state besides blanks, from where each token of the prompt is.
    pub fn places(&self, offsets: &[Range<usize>]) -> Vec<Place> {
        let state = self.start..self.start + self.text.len();
        let places = offsets.iter().enumerate().filter_map(|(row, at)| {
            let (start, end) = (at.start.max(state.start), at.end.min(state.end));
            let at = start.checked_sub(state.start)?..end.checked_sub(state.start)?;
            let held = self.text.get(at.clone())?;
            (!held.chars().all(is_blank)).then_some(Place { row, at })
        });
        places.collect()
    }

    /// The characters at these bytes. An answer that touches one string of the JSON and no other is the part in it.
    pub(crate) fn excerpt(&self, at: Range<usize>) -> Option<Excerpt> {
        let touches = |string: &&JsonString| string.at.start < at.end && at.start < string.at.end;
        let strings = self.strings.as_deref().unwrap_or_default();
        let mut touched = strings.iter().filter(touches);
        let string = match (touched.next(), touched.next()) {
            (Some(string), None) => Some(string),
            _ => None,
        };
        let whole = string.map_or(0..self.text.len(), |string| string.at.clone());
        let units = match string {
            Some(_) => unescaped(&self.text, whole.clone()),
            None => plain(&self.text),
        };
        let inside = |unit: &Unit| unit.at.start < at.end && at.start < unit.at.end;
        let shown = |unit: &Unit| inside(unit) && !is_blank(unit.c);
        let first = units.iter().position(shown)?;
        let last = units.iter().rposition(shown)?;
        let text = |units: &[Unit]| {
            let shown = units.iter().map(|unit| unit.c).filter(|&c| c != TEXT_GUARD);
            shown.collect::<String>()
        };
        let written = |byte: usize| {
            let before = self.text[..byte].chars();
            before.filter(|&c| c != TEXT_GUARD).count()
        };
        let others = strings
            .iter()
            .filter(|other| other.at != whole)
            .map(|other| text(&unescaped(&self.text, other.at.clone())));
        Some(Excerpt {
            text: text(&units[first..=last]),
            span: [written(units[first].at.start), written(units[last].at.end)],
            path: string.map(|string| string.pointer.clone()),
            before: text(&units[..first]),
            after: text(&units[last + 1..]),
            others: others.collect(),
            is_json: self.strings.is_some() && string.is_none(),
        })
    }
}

fn is_blank(c: char) -> bool {
    c.is_whitespace() || c == TEXT_GUARD
}

/// A character of the state, and the bytes that write it.
struct Unit {
    at: Range<usize>,
    c: char,
}

fn plain(text: &str) -> Vec<Unit> {
    let units = text.char_indices().map(|(start, c)| Unit {
        at: start..start + c.len_utf8(),
        c,
    });
    units.collect()
}

/// The characters a JSON string stands for, `at` being what is between its quotes.
fn unescaped(text: &str, at: Range<usize>) -> Vec<Unit> {
    const HEX_DIGITS: usize = 4;
    let mut units = Vec::new();
    let mut from = at.start;
    while let Some(c) = text[from..at.end].chars().next() {
        let mut to = from + c.len_utf8();
        let mut stands_for = c;
        if c == '\\' {
            let escape = text[to..at.end].chars().next().unwrap_or(c);
            to += escape.len_utf8();
            stands_for = match escape {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                'b' => '\u{8}',
                'f' => '\u{c}',
                'u' => {
                    let hex = text.get(to..to + HEX_DIGITS).unwrap_or_default();
                    to += hex.len();
                    let code = u32::from_str_radix(hex, 16).ok();
                    code.and_then(char::from_u32).unwrap_or('\u{fffd}')
                }
                other => other,
            };
        }
        units.push(Unit {
            at: from..to,
            c: stands_for,
        });
        from = to;
    }
    units
}

/// The bytes between the quotes of `string`, the next one in `text` from `from` on, which moves past it.
fn next_string(
    string: &str,
    text: &str,
    from: &mut usize,
    layout: &PythonJson<'_>,
) -> Range<usize> {
    // nothing but a string has quotes
    let start = *from + text[*from..].find('"').unwrap_or_default();
    *from = start + layout.dumps(&Value::from(string)).len();
    start + 1..*from - 1
}

/// Where the strings among `value`'s values are in its JSON `text`, which is read up to `from`.
fn find_strings(
    value: &Value,
    pointer: String,
    text: &str,
    from: &mut usize,
    layout: &PythonJson<'_>,
    found: &mut Vec<JsonString>,
) {
    match value {
        Value::String(string) => found.push(JsonString {
            at: next_string(string, text, from, layout),
            pointer,
        }),
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                find_strings(item, format!("{pointer}/{i}"), text, from, layout, found);
            }
        }
        Value::Object(map) => {
            for (key, item) in map {
                next_string(key, text, from, layout);
                let name = key.replace(TEXT_GUARD, "");
                let name = name.replace('~', "~0").replace('/', "~1");
                find_strings(item, format!("{pointer}/{name}"), text, from, layout, found);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;

    use super::*;

    /// `state` with the answer between brackets of its own, `[[` and `]]`.
    pub(crate) fn marked(state: &str) -> Excerpt {
        let start = state.find("[[").expect("a start");
        let text = state.replacen("[[", "", 1);
        let end = text.find("]]").expect("an end");
        let text = text.replacen("]]", "", 1);
        let state = StateText::new(&Value::from(text), &PythonJson::default_layout(false), 0);
        state.excerpt(start..end).expect("an excerpt")
    }

    /// The state as JSON and the excerpt between the places `from` and `to` are first written at, `to` included.
    fn json_excerpt(state: &Value, from: &str, to: &str) -> Excerpt {
        let layout = PythonJson {
            indent: Some(2),
            item_sep: ",",
            ..PythonJson::default_layout(false)
        };
        let state = StateText::new(state, &layout, 0);
        let start = state.text().find(from).expect("a start");
        let end = start + state.text()[start..].find(to).expect("an end") + to.len();
        state.excerpt(start..end).expect("an excerpt")
    }

    #[test]
    fn an_answer_within_one_string_of_json_is_cut_to_it() {
        let state = serde_json::json!({
            "a/b": ["x", "say \"hi\"\n\u{4f60}"], "note": "say no", "n": 1.5, "last": "x"
        });
        let found = json_excerpt(&state, "\"say \\", "\u{4f60}\"");
        assert_eq!(found.text, "say \"hi\"\n\u{4f60}");
        assert_eq!(found.path.as_deref(), Some("/a~1b/1"));
        assert_eq!(found.others, ["x", "say no", "x"]);
        // the span counts the escapes as they are written
        assert_eq!(found.span[1] - found.span[0], r#"say \"hi\"\n"#.len() + 1);
        assert!(!found.is_json);
        let part = json_excerpt(&state, "hi", "hi");
        assert_eq!(
            (part.before.as_str(), part.after.as_str()),
            ("say \"", "\"\n\u{4f60}")
        );
        let number = json_excerpt(&state, "1.5", "1.5");
        assert_eq!((number.path, number.is_json), (None, true));
        // over two strings it stays as written
        let both = json_excerpt(&state, "note", "\"last\": \"x");
        assert_eq!(both.path, None);
        assert!(
            both.text.starts_with("note\": \"say no\",\n"),
            "{}",
            both.text
        );
    }

    #[test]
    fn guards_and_blanks_are_left_out() {
        let text = format!("a <{TEXT_GUARD}|x|>  b ");
        let state = StateText::new(&Value::from(text), &PythonJson::default_layout(false), 3);
        let found = state.excerpt(1..state.text().len()).expect("an excerpt");
        assert_eq!((found.text.as_str(), found.span), ("<|x|>  b", [2, 10]));
        // the prompt has three bytes before it, and its first token runs into the state
        let places = state.places(&[0..2, 1..4, 4..5, 5..6, 200..201]);
        let want = [Place { row: 1, at: 0..1 }, Place { row: 3, at: 2..3 }];
        assert_eq!(places, want);
    }

    #[test]
    fn the_best_span_is_the_likeliest_within_its_length() {
        let places = [2, 3, 5, 6, 7].map(|row| Place {
            row,
            at: row * 10..row * 10 + 5,
        });
        let starts = [0.0, -1.0, -5.0, -4.0, -3.0, -9.0];
        let ends = [0.0, -9.0, -6.0, -5.0, -9.0, -1.0];
        let best = |most| best_span(&places, &starts, &ends, most);
        assert_eq!(best(6), Some((20, 75)));
        // the first place is six tokens from the last
        assert_eq!(best(5), Some((60, 75)));
        assert_eq!(best(1), Some((50, 55)));
        assert_eq!(best_span(&[], &starts[..1], &ends[..1], 5), None);
        // an end before its start is no answer
        let crossed = best_span(&places[..2], &[0.0, -9.0, -1.0], &[0.0, -1.0, -9.0], 9);
        assert_eq!(crossed, Some((20, 25)));
    }

    #[test]
    fn a_figure_runs_over_fewer_tokens_than_a_text() {
        const TOKENS: usize = 40;
        let profile = crate::boxes::tests::uncalibrated();
        let state = StateText::new(
            &Value::from("5".repeat(TOKENS)),
            &PythonJson::default_layout(false),
            0,
        );
        let places = (0..TOKENS).map(|i| Place {
            row: i + 1,
            at: i..i + 1,
        });
        let places = places.collect::<Vec<_>>();
        // the start is at the first token and the end at the last, or not much less likely at any other
        let mut scores = [vec![0.0; TOKENS + 1], vec![0.0; TOKENS + 1]];
        (scores[0][1], scores[1][TOKENS]) = (9.0, 8.0);
        for (kind, length) in [(ValueKind::Text, TOKENS), (ValueKind::Date, 1)] {
            let question = ValueQuestion { kind, unit: None };
            let answer = question.answer(&profile, Some(&state), &places, &scores);
            let (DecisionAnswer::Text { span, .. } | DecisionAnswer::Date { span, .. }) = answer
            else {
                panic!("a text or a date");
            };
            assert_eq!(span, Some([0, length]));
        }
    }

    #[test]
    fn nothing_is_answered_under_even_odds() {
        let mut profile = crate::boxes::tests::uncalibrated();
        let question = ValueQuestion {
            kind: ValueKind::Number,
            unit: Some("kg".into()),
        };
        let state = StateText::new(&Value::from("5"), &PythonJson::default_layout(false), 0);
        let places = [Place { row: 1, at: 0..1 }];
        let ask = |absent| {
            let scores = [vec![absent, 0.0], vec![0.0, 0.0]];
            question.answer(&profile, Some(&state), &places, &scores)
        };
        let DecisionAnswer::Number {
            number,
            unit,
            found,
            ..
        } = ask(-1.0)
        else {
            panic!("a number");
        };
        assert_eq!((number, unit.as_deref()), (Some(5.0), Some("kg")));
        assert!((found - 1.0 / (1.0 + (-1f64).exp())).abs() < 1e-9);
        let DecisionAnswer::Number {
            number,
            text,
            found,
            ..
        } = ask(1.0)
        else {
            panic!("a number");
        };
        assert_eq!((number, text), (None, None));
        assert!(found < FOUND);
        let raw = found;
        let generous = vec![(0.0, 0.5), (1.0, 1.0)];
        profile.calibration = HashMap::from([("found:number".into(), generous)]);
        let scores = [vec![1.0, 0.0], vec![0.0, 0.0]];
        let answer = question.answer(&profile, Some(&state), &places, &scores);
        let DecisionAnswer::Number { text, found, .. } = answer else {
            panic!("a number");
        };
        assert_eq!((text, found), (None, 0.5 + raw / 2.0));
    }
}

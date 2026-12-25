//! Cohere replies from Command R7B on: a token pair around the reasoning, the answer and the tool calls each.
//!
//! `<|START_ACTION|>[{"tool_call_id": "0", "tool_name": "NAME", "parameters": {...}}, ...]<|END_ACTION|>`. The answer is
//! between `<|START_RESPONSE|>` and `<|END_RESPONSE|>` up to Command A Reasoning, `TEXT` since Command A+.

use serde_json::json;

use super::minimax::arguments_schema;
use crate::{
    Tool,
    tools::{
        grammar::ReplyGrammar,
        reply::{Cursor, Mark, ReadCalls, ReplyCall, ReplyFormat, Section, Unread},
    },
};

pub(crate) const THINK_CLOSE: &str = "<|END_THINKING|>";
pub(crate) const TEXT_OPEN: &str = "<|START_TEXT|>";
pub(crate) const TEXT_CLOSE: &str = "<|END_TEXT|>";
pub(crate) const RESPONSE_CLOSE: &str = "<|END_RESPONSE|>";
pub(crate) const ACTION_OPEN: &str = "<|START_ACTION|>";
pub(crate) const ACTION_CLOSE: &str = "<|END_ACTION|>";

const THINK_OPEN: &str = "<|START_THINKING|>";
const RESPONSE_OPEN: &str = "<|START_RESPONSE|>";

// an answer or a call also ends reasoning that the model left open
const BEFORE_ANSWER: &[Section] = &[Section::Start, Section::Between, Section::Reasoning];

const MARKS: &[Mark] = &[
    Mark {
        from: &[Section::Start, Section::Between],
        text: THINK_OPEN,
        to: Section::Reasoning,
    },
    Mark {
        from: &[Section::Start, Section::Reasoning],
        text: THINK_CLOSE,
        to: Section::Start,
    },
    Mark {
        from: BEFORE_ANSWER,
        text: TEXT_OPEN,
        to: Section::Content,
    },
    Mark {
        from: BEFORE_ANSWER,
        text: RESPONSE_OPEN,
        to: Section::Content,
    },
    Mark {
        from: &[Section::Content],
        text: TEXT_CLOSE,
        to: Section::Between,
    },
    Mark {
        from: &[Section::Content],
        text: RESPONSE_CLOSE,
        to: Section::Between,
    },
    Mark {
        from: &[
            Section::Start,
            Section::Between,
            Section::Reasoning,
            Section::Content,
        ],
        text: ACTION_OPEN,
        to: Section::Calls,
    },
    Mark {
        from: &[Section::Calls, Section::Unreadable],
        text: ACTION_CLOSE,
        to: Section::Between,
    },
];

const fn cohere(answer_open: &'static str, leave: fn(Section) -> &'static str) -> ReplyFormat {
    ReplyFormat {
        marks: MARKS,
        markup: &["<|START_", "<|END_"],
        calls_open: ACTION_OPEN,
        calls_close: ACTION_CLOSE,
        before_calls: "",
        calls_gap: 0,
        framed_reasoning: true,
        reasoning_tags: Some((THINK_OPEN, THINK_CLOSE)),
        cites: true,
        answer_open: Some(answer_open),
        leave,
        read_calls,
        call_rule,
    }
}

pub(crate) const COMMAND_3: ReplyFormat = cohere(RESPONSE_OPEN, |section| match section {
    Section::Reasoning => THINK_CLOSE,
    Section::Content => RESPONSE_CLOSE,
    _ => "",
});

pub(crate) const COMMAND_4: ReplyFormat = cohere(TEXT_OPEN, |section| match section {
    Section::Reasoning => THINK_CLOSE,
    Section::Content => TEXT_CLOSE,
    _ => "",
});

const CITE_OPEN: &str = "<co>";
const CITE_CLOSE: &str = "</co: ";
const CITE_END: char = '>';

/// Leaves out the tags of `<co>text</co: 0:[1,2],1:[0]>`, a grounded reply's way to cite tool results, as Cohere's
/// parser does: the cited text is passed on as it arrives, so an opener counts before its closer is there.
#[derive(Default)]
pub(crate) struct CitationFilter {
    is_open: bool,
    held: String,
}

impl CitationFilter {
    pub(crate) fn read(&mut self, text: &str, out: &mut String) {
        self.held.push_str(text);
        while let Some(at) = self.held.find('<') {
            out.extend(self.held.drain(..at));
            match self.tag_len() {
                Ok(0) => out.extend(self.held.drain(..1)),
                Ok(len) => {
                    self.held.drain(..len);
                    self.is_open = !self.is_open;
                }
                Err(_) => return,
            }
        }
        out.push_str(&std::mem::take(&mut self.held));
    }

    /// The section has ended: a closer cut short is dropped, anything else held is text.
    pub(crate) fn finish(&mut self, out: &mut String) {
        let held = std::mem::take(&mut self.held);
        if !(self.is_open && held.starts_with(CITE_CLOSE.trim_end_matches([':', ' ']))) {
            out.push_str(&held);
        }
        self.is_open = false;
    }

    /// The length of the tag that the held text starts with, zero if it is none.
    fn tag_len(&self) -> Result<usize, Unread> {
        let mut cursor = Cursor::new(&self.held);
        if !self.is_open {
            return Ok(if cursor.take(CITE_OPEN)? {
                cursor.position()
            } else {
                0
            });
        }
        if !cursor.take(CITE_CLOSE)? {
            return Ok(0);
        }
        let sources = &self.held[CITE_CLOSE.len()..];
        let is_source = |c: char| c.is_ascii_digit() || matches!(c, ' ' | ',' | ':' | '[' | ']');
        match sources.find(|c| !is_source(c)) {
            Some(end) if sources[end..].starts_with(CITE_END) => {
                Ok(CITE_CLOSE.len() + end + CITE_END.len_utf8())
            }
            Some(_) => Ok(0),
            None => Err(Unread::Incomplete),
        }
    }
}

/// Reads the array one element at a time, its brackets and commas on the way.
fn read_calls(text: &str, _tools: &[Tool]) -> ReadCalls {
    let mut cursor = Cursor::new(text);
    if cursor.take("[")? || cursor.take(",")? {
        cursor.skip_whitespace();
    }
    if cursor.take("]")? {
        return Ok((Vec::new(), cursor.position()));
    }
    let call = read_call(&mut cursor)?;
    Ok((vec![call], cursor.position()))
}

fn read_call(cursor: &mut Cursor) -> Result<ReplyCall, Unread> {
    let mut name = None;
    let mut arguments = None;
    cursor.expect("{")?;
    loop {
        cursor.skip_whitespace();
        if cursor.take("}")? {
            break;
        }
        if cursor.take(",")? {
            cursor.skip_whitespace();
        }
        let key = cursor.json()?;
        cursor.skip_whitespace();
        cursor.expect(":")?;
        let value = cursor.json()?;
        match key {
            r#""tool_name""# => name = serde_json::from_str(value).ok(),
            r#""parameters""# => arguments = Some(value.to_string()),
            _ => {}
        }
    }
    Ok(ReplyCall {
        name: name.ok_or(Unread::Malformed)?,
        arguments: arguments.unwrap_or_else(|| "{}".to_string()),
    })
}

/// The whole array: its elements have commas between them.
fn call_rule(tools: &[Tool], grammar: &mut ReplyGrammar) -> String {
    let calls = tools
        .iter()
        .map(|tool| {
            json!({
                "type": "object",
                "properties": {
                    "tool_call_id": { "type": "string", "pattern": "^[0-9]+$" },
                    "tool_name": { "const": tool.function.name },
                    "parameters": arguments_schema(tool),
                },
                "required": ["tool_call_id", "tool_name", "parameters"],
                "additionalProperties": false,
            })
        })
        .collect::<Vec<_>>();
    grammar.json(json!({ "type": "array", "items": { "anyOf": calls }, "minItems": 1 }))
}

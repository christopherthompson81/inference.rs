//! Kimi K3 replies: XTML sections for the reasoning, the response and the tool calls.
//!
//! `<|open|>tools<|sep|><|open|>call tool="NAME" index="1"<|sep|><|open|>argument key="KEY" type="string"<|sep|>VALUE`
//! `<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>`. Strings are written raw, other types as JSON.

use serde_json::{Value, json};

use super::atem::{schema_accepts_string, schema_accepts_type, tag_attribute};
use crate::{
    Tool,
    tools::{
        grammar::{JSON_TYPES, ReplyGrammar, lark_string, string_choices},
        reply::{Arguments, Cursor, Mark, ReadCalls, ReplyCall, ReplyFormat, Section, Unread},
    },
};

pub(crate) const OPEN: &str = "<|open|>";
pub(crate) const CLOSE: &str = "<|close|>";
pub(crate) const SEP: &str = "<|sep|>";

const THINK_OPEN: &str = "<|open|>think<|sep|>";
const THINK_CLOSE: &str = "<|close|>think<|sep|>";
const TOOLS_OPEN: &str = "<|open|>tools<|sep|>";
const TOOLS_CLOSE: &str = "<|close|>tools<|sep|>";
const CALL_CLOSE: &str = "<|close|>call<|sep|>";
const ARGUMENT_CLOSE: &str = "<|close|>argument<|sep|>";
const JSON_OPEN: &str = r#"<|open|>json type="object"<|sep|>"#;
const JSON_CLOSE: &str = "<|close|>json<|sep|>";

const TEXT: &[Section] = &[
    Section::Start,
    Section::Between,
    Section::Reasoning,
    Section::Content,
];

pub(crate) const KIMI_K3: ReplyFormat = ReplyFormat {
    marks: &[
        Mark {
            from: &[Section::Start, Section::Between],
            text: THINK_OPEN,
            to: Section::Reasoning,
        },
        Mark {
            from: &[Section::Reasoning],
            text: THINK_CLOSE,
            to: Section::Start,
        },
        // also ends reasoning that the model left open
        Mark {
            from: &[Section::Start, Section::Between, Section::Reasoning],
            text: "<|open|>response<|sep|>",
            to: Section::Content,
        },
        Mark {
            from: &[Section::Start, Section::Content],
            text: "<|close|>response<|sep|>",
            to: Section::Between,
        },
        Mark {
            from: TEXT,
            text: TOOLS_OPEN,
            to: Section::Calls,
        },
        Mark {
            from: &[Section::Calls, Section::Unreadable],
            text: TOOLS_CLOSE,
            to: Section::Between,
        },
        Mark {
            from: &[Section::Start, Section::Between, Section::Content],
            text: "<|close|>message<|sep|>",
            to: Section::Between,
        },
        Mark {
            from: &[
                Section::Start,
                Section::Between,
                Section::Reasoning,
                Section::Content,
                Section::Calls,
                Section::Unreadable,
            ],
            text: "<|end_of_msg|>",
            to: Section::End,
        },
    ],
    markup: &[OPEN, CLOSE],
    calls_open: TOOLS_OPEN,
    calls_close: TOOLS_CLOSE,
    before_calls: "",
    calls_gap: 0,
    framed_reasoning: false,
    reasoning_tags: Some((THINK_OPEN, THINK_CLOSE)),
    cites: false,
    answer_open: None,
    leave: |section| match section {
        Section::Reasoning => {
            "<|close|>think<|sep|><|open|>response<|sep|><|close|>response<|sep|>"
        }
        Section::Start => "<|open|>response<|sep|><|close|>response<|sep|>",
        Section::Content => "<|close|>response<|sep|>",
        _ => "",
    },
    read_calls,
    call_rule,
};

fn unescape(value: &str) -> String {
    value.replace("&quot;", "\"").replace("&amp;", "&")
}

fn escape(value: &str) -> String {
    value.replace('&', "&amp;").replace('"', "&quot;")
}

fn attribute(header: &str, name: &str) -> Option<String> {
    tag_attribute(header, name).map(unescape)
}

fn read_calls(text: &str, _tools: &[Tool]) -> ReadCalls {
    let mut cursor = Cursor::new(text);
    cursor.expect("<|open|>call ")?;
    let name = attribute(cursor.until(SEP)?, "tool").ok_or(Unread::Malformed)?;
    let mut arguments = Arguments::default();
    let mut whole = None;
    loop {
        cursor.skip_whitespace();
        if cursor.take(CALL_CLOSE)? {
            break;
        }
        if cursor.take(JSON_OPEN)? {
            whole = Some(cursor.until(JSON_CLOSE)?.to_string());
            continue;
        }
        cursor.expect("<|open|>argument ")?;
        let header = cursor.until(SEP)?;
        let key = attribute(header, "key").ok_or(Unread::Malformed)?;
        let value = cursor.until(ARGUMENT_CLOSE)?;
        match tag_attribute(header, "type") {
            None | Some("string") => arguments.insert_string(key, value),
            Some(_) => arguments.insert_json(key, value),
        }
    }
    let arguments = whole.unwrap_or_else(|| arguments.into_json());
    Ok((vec![ReplyCall { name, arguments }], cursor.position()))
}

fn call_rule(tools: &[Tool], grammar: &mut ReplyGrammar) -> String {
    let index = grammar.text("[1-9][0-9]*");
    tools
        .iter()
        .map(|tool| {
            let open = lark_string(&format!(
                r#"<|open|>call tool="{}" index=""#,
                escape(&tool.function.name)
            ));
            let sep = lark_string(r#""<|sep|>"#);
            let arguments = grammar.arguments(tool, &argument_rule);
            format!(
                "{open} {index} {sep} {arguments} {}",
                lark_string(CALL_CLOSE)
            )
        })
        .collect::<Vec<_>>()
        .join(" | ")
}

fn argument_rule(grammar: &mut ReplyGrammar, name: Option<&str>, schema: Option<&Value>) -> String {
    let open = match name {
        Some(name) => lark_string(&format!(
            r#"<|open|>argument key="{}" type=""#,
            escape(name)
        )),
        None => format!(
            "{} {} {}",
            lark_string(r#"<|open|>argument key=""#),
            grammar.text(r"[^\x22<>]+"),
            lark_string(r#"" type=""#)
        ),
    };
    let close = lark_string(ARGUMENT_CLOSE);
    let untyped = Value::Bool(true);
    let schema = schema.unwrap_or(&untyped);
    let mut values = Vec::new();
    let accepts_other = JSON_TYPES
        .iter()
        .any(|kind| accepts_json_type(schema, kind));
    let accepts_string = schema_accepts_string(schema) || !accepts_other;
    if accepts_string {
        let tag = lark_string(r#"string"<|sep|>"#);
        values.push(match string_choices(schema) {
            Some(choices) => {
                let choices = choices.into_iter().map(lark_string).collect::<Vec<_>>();
                format!("{tag} ({}) {close}", choices.join(" | "))
            }
            None => format!("{tag} {}", grammar.until(ARGUMENT_CLOSE)),
        });
    }
    for kind in JSON_TYPES {
        if !accepts_json_type(schema, kind) && (accepts_other || schema_accepts_string(schema)) {
            continue;
        }
        let body = if accepts_other {
            grammar.json(json!({ "allOf": [schema, { "type": kind }] }))
        } else {
            grammar.json(json!({ "type": kind }))
        };
        let tag = lark_string(&format!(r#"{kind}"<|sep|>"#));
        values.push(format!("{tag} {body} {close}"));
    }
    format!("{open} ({})", values.join(" | "))
}

fn accepts_json_type(schema: &Value, kind: &str) -> bool {
    schema_accepts_type(schema, kind) || kind == "number" && schema_accepts_type(schema, "integer")
}

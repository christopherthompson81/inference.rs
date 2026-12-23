//! DeepSeek V3.2 and V4 replies: `<think>` reasoning and DSML tool calls, whose wrapper each names its own way.
//!
//! `<｜DSML｜invoke name="NAME">\n<｜DSML｜parameter name="KEY" string="true">VALUE</｜DSML｜parameter>\n</｜DSML｜invoke>`,
//! one a line. Nothing is escaped; `string="false"` marks a value written as JSON.

use serde_json::Value;

use super::atem::{schema_accepts_string, schema_accepts_type};
use crate::{
    Tool,
    tools::{
        grammar::{JSON_TYPES, ReplyGrammar, lark_string, string_choices},
        reply::{
            Arguments, Cursor, Mark, ReadCalls, ReplyCall, ReplyFormat, Section, THINK,
            THINK_CLOSE, THINK_TAGS, Unread,
        },
    },
};

pub(crate) const DSML: &str = "｜DSML｜";

const INVOKE_CLOSE: &str = "</｜DSML｜invoke>";
const PARAMETER_CLOSE: &str = "</｜DSML｜parameter>";

const fn calls_open(text: &'static str) -> Mark {
    Mark {
        from: &[
            Section::Start,
            Section::Between,
            Section::Reasoning,
            Section::Content,
        ],
        text,
        to: Section::Calls,
    }
}

const fn calls_close(text: &'static str) -> Mark {
    Mark {
        from: &[Section::Calls, Section::Unreadable],
        text,
        to: Section::Between,
    }
}

const fn dsml(marks: &'static [Mark; 4]) -> ReplyFormat {
    ReplyFormat {
        marks,
        markup: &["<｜DSML｜", "</｜DSML｜"],
        calls_open: marks[2].text,
        calls_close: marks[3].text,
        before_calls: "\n",
        calls_gap: 2,
        framed_reasoning: false,
        reasoning_tags: Some(THINK_TAGS),
        leave: |section| match section {
            Section::Reasoning => "</think>\n\n",
            Section::Start | Section::Content => "\n\n",
            _ => "",
        },
        read_calls,
        call_rule,
    }
}

pub(crate) const DEEPSEEK_V32: ReplyFormat = dsml(&[
    THINK,
    THINK_CLOSE,
    calls_open("<｜DSML｜function_calls>"),
    calls_close("</｜DSML｜function_calls>"),
]);

pub(crate) const DEEPSEEK_V4: ReplyFormat = dsml(&[
    THINK,
    THINK_CLOSE,
    calls_open("<｜DSML｜tool_calls>"),
    calls_close("</｜DSML｜tool_calls>"),
]);

fn read_calls(text: &str, _tools: &[Tool]) -> ReadCalls {
    let mut cursor = Cursor::new(text);
    cursor.expect(r#"<｜DSML｜invoke name=""#)?;
    let name = cursor.until(r#"">"#)?.to_string();
    let mut arguments = Arguments::default();
    loop {
        cursor.skip_whitespace();
        if cursor.take(INVOKE_CLOSE)? {
            break;
        }
        cursor.expect(r#"<｜DSML｜parameter name=""#)?;
        let header = cursor.until(r#"">"#)?;
        let value = cursor.until(PARAMETER_CLOSE)?;
        match header.split_once(r#"" string=""#) {
            Some((key, "true")) => arguments.insert_string(key.to_string(), value),
            Some((key, "false")) => arguments.insert_json(key.to_string(), value),
            // the model sometimes leaves the attribute out
            None => arguments.insert_json(header.to_string(), value),
            Some(_) => return Err(Unread::Malformed),
        }
    }
    let arguments = arguments.into_json();
    Ok((vec![ReplyCall { name, arguments }], cursor.position()))
}

fn call_rule(tools: &[Tool], grammar: &mut ReplyGrammar) -> String {
    tools
        .iter()
        .map(|tool| {
            let open = lark_string(&format!(
                "<｜DSML｜invoke name=\"{}\">\n",
                tool.function.name
            ));
            let arguments = grammar.arguments(tool, parameter_rule);
            let close = lark_string(&format!("{INVOKE_CLOSE}\n"));
            format!(r#"{open} {arguments} "\n"? {close}"#)
        })
        .collect::<Vec<_>>()
        .join(" | ")
}

fn parameter_rule(
    grammar: &mut ReplyGrammar,
    name: Option<&str>,
    schema: Option<&Value>,
) -> String {
    let open = match name {
        Some(name) => lark_string(&format!(r#"<｜DSML｜parameter name="{name}" string=""#)),
        None => format!(
            "{} {} {}",
            lark_string(r#"<｜DSML｜parameter name=""#),
            grammar.text(r"[^\x22<>]+"),
            lark_string(r#"" string=""#)
        ),
    };
    let accepts_other = schema.is_none_or(|schema| {
        !schema_accepts_string(schema)
            || JSON_TYPES
                .into_iter()
                .chain(["integer"])
                .any(|kind| schema_accepts_type(schema, kind))
    });
    let mut values = Vec::new();
    if schema.is_none_or(schema_accepts_string) {
        let tag = lark_string(r#"true">"#);
        values.push(match schema.and_then(string_choices) {
            Some(choices) => {
                let choices = choices.into_iter().map(lark_string).collect::<Vec<_>>();
                let close = lark_string(PARAMETER_CLOSE);
                format!("{tag} ({}) {close}", choices.join(" | "))
            }
            None => format!("{tag} {}", grammar.until(PARAMETER_CLOSE)),
        });
    }
    if accepts_other {
        let tag = lark_string(r#"false">"#);
        let close = lark_string(PARAMETER_CLOSE);
        let body = grammar.json(schema.cloned().unwrap_or(Value::Bool(true)));
        values.push(format!("{tag} {body} {close}"));
    }
    format!(r#"{open} ({}) "\n""#, values.join(" | "))
}

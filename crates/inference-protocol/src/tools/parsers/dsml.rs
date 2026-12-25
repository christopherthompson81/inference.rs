//! DeepSeek V3.2, V4 and V4.1 replies: `<think>` reasoning and DSML tool calls, whose wrapper each names its own way.
//!
//! `<｜DSML｜invoke name="NAME">\n<｜DSML｜parameter name="KEY" string="true">VALUE</｜DSML｜parameter>\n</｜DSML｜invoke>`,
//! one a line. Nothing is escaped; `string="false"` marks a value written as JSON. V4.1 has a space before each tag name.

use serde_json::Value;

use super::atem::{schema_accepts_string, schema_accepts_type};
use crate::{
    Tool,
    tools::{
        grammar::{JSON_TYPES, ReplyGrammar, lark_string, string_choices},
        reply::{
            Arguments, CallRule, Cursor, Mark, ReadCalls, ReplyCall, ReplyFormat, Section, THINK,
            THINK_CLOSE, THINK_TAGS, Unread, qualified_name,
        },
    },
};

pub(crate) const DSML: &str = "｜DSML｜";

const TAG_OPEN: &str = "<｜DSML｜";
const TAG_CLOSE: &str = "</｜DSML｜";
const TAG_SPACE: &str = " ";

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

const fn dsml(marks: &'static [Mark], call_rule: CallRule) -> ReplyFormat {
    ReplyFormat {
        marks,
        markup: &[TAG_OPEN, TAG_CLOSE],
        calls_open: marks[2].text,
        calls_close: marks[3].text,
        before_calls: "\n",
        calls_gap: 2,
        framed_reasoning: false,
        reasoning_tags: Some(THINK_TAGS),
        cites: false,
        answer_open: None,
        leave: |section| match section {
            Section::Reasoning => "</think>\n\n",
            Section::Start | Section::Content => "\n\n",
            _ => "",
        },
        read_calls,
        call_rule,
    }
}

pub(crate) const DEEPSEEK_V32: ReplyFormat = dsml(
    &[
        THINK,
        THINK_CLOSE,
        calls_open("<｜DSML｜function_calls>"),
        calls_close("</｜DSML｜function_calls>"),
    ],
    |tools, grammar| call_rule("", bare_name, tools, grammar),
);

pub(crate) const DEEPSEEK_V4: ReplyFormat = dsml(
    &[
        THINK,
        THINK_CLOSE,
        calls_open("<｜DSML｜tool_calls>"),
        calls_close("</｜DSML｜tool_calls>"),
    ],
    |tools, grammar| call_rule("", bare_name, tools, grammar),
);

pub(crate) const DEEPSEEK_V41: ReplyFormat = dsml(
    &[
        THINK,
        THINK_CLOSE,
        calls_open("<｜DSML｜ calls>"),
        calls_close("</｜DSML｜ calls>"),
        // V4's name for the wrapper, which the model falls back to at times
        calls_open("<｜DSML｜ tool_calls>"),
        calls_close("</｜DSML｜ tool_calls>"),
        calls_open("<｜DSML｜tool_calls>"),
        calls_close("</｜DSML｜tool_calls>"),
    ],
    |tools, grammar| call_rule(TAG_SPACE, qualified_name, tools, grammar),
);

/// Reads a tag's start and gives the space before its name, which the closing tag repeats.
fn tag_space(cursor: &mut Cursor) -> Result<&'static str, Unread> {
    cursor.expect(TAG_OPEN)?;
    Ok(if cursor.take(TAG_SPACE)? {
        TAG_SPACE
    } else {
        ""
    })
}

fn read_calls(text: &str, _tools: &[Tool]) -> ReadCalls {
    let mut cursor = Cursor::new(text);
    let space = tag_space(&mut cursor)?;
    cursor.expect(r#"invoke name=""#)?;
    let name = cursor.until(r#"">"#)?.to_string();
    let close = format!("{TAG_CLOSE}{space}invoke>");
    let mut arguments = Arguments::default();
    loop {
        cursor.skip_whitespace();
        if cursor.take(&close)? {
            break;
        }
        let space = tag_space(&mut cursor)?;
        cursor.expect(r#"parameter name=""#)?;
        let header = cursor.until(r#"">"#)?;
        let value = cursor.until(&format!("{TAG_CLOSE}{space}parameter>"))?;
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

fn bare_name(tool: &Tool) -> String {
    tool.function.name.clone()
}

/// `space` stands before the tag names, and `name` is what the prompt calls a tool.
fn call_rule(
    space: &str,
    name: fn(&Tool) -> String,
    tools: &[Tool],
    grammar: &mut ReplyGrammar,
) -> String {
    let parameter = |grammar: &mut ReplyGrammar, name: Option<&str>, schema: Option<&Value>| {
        parameter_rule(space, grammar, name, schema)
    };
    tools
        .iter()
        .map(|tool| {
            let open = lark_string(&format!(
                "{TAG_OPEN}{space}invoke name=\"{}\">\n",
                name(tool)
            ));
            let arguments = grammar.arguments(tool, &parameter);
            let close = lark_string(&format!("{TAG_CLOSE}{space}invoke>\n"));
            format!(r#"{open} {arguments} "\n"? {close}"#)
        })
        .collect::<Vec<_>>()
        .join(" | ")
}

fn parameter_rule(
    space: &str,
    grammar: &mut ReplyGrammar,
    name: Option<&str>,
    schema: Option<&Value>,
) -> String {
    let open = format!(r#"{TAG_OPEN}{space}parameter name=""#);
    let close = format!("{TAG_CLOSE}{space}parameter>");
    let open = match name {
        Some(name) => lark_string(&format!(r#"{open}{name}" string=""#)),
        None => format!(
            "{} {} {}",
            lark_string(&open),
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
                let close = lark_string(&close);
                format!("{tag} ({}) {close}", choices.join(" | "))
            }
            None => format!("{tag} {}", grammar.until(&close)),
        });
    }
    if accepts_other {
        let tag = lark_string(r#"false">"#);
        let close = lark_string(&close);
        let body = grammar.json(schema.cloned().unwrap_or(Value::Bool(true)));
        values.push(format!("{tag} {body} {close}"));
    }
    format!(r#"{open} ({}) "\n""#, values.join(" | "))
}

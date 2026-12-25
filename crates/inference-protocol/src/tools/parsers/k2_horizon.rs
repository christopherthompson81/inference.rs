//! K2 Horizon tool call parser.
//!
//! Format: `<ifm|tool_calls>` around one `<ifm|tool_call>` a line, each a name and its arguments in tags, or JSON.

use anyhow::Result;
use llguidance::api::TopLevelGrammar;
use serde_json::Value;

use super::{
    ToolCallFormat, ToolFormatParser,
    tagged_args::{self, ArgTags},
};
use crate::{
    Tool,
    tools::grammar::{build_json_format_grammar, lark_string},
};

pub(super) const CALLS_OPEN: &str = "<ifm|tool_calls>";
pub(super) const CALLS_CLOSE: &str = "</ifm|tool_calls>";
const CALL_OPEN: &str = "<ifm|tool_call>";
const CALL_CLOSE: &str = "</ifm|tool_call>";
const TAGS: ArgTags = ArgTags {
    key: ("<ifm|arg_key>", "</ifm|arg_key>"),
    value: ("<ifm|arg_value>", "</ifm|arg_value>"),
};

pub struct K2HorizonParser;

fn grammar(tools: &[Tool], include_wrapper: bool) -> TopLevelGrammar {
    let open = match include_wrapper {
        true => lark_string(CALLS_OPEN),
        false => String::new(),
    };
    let start = format!(
        r#"start: {open} ("\n"? {} (@json_body | tagged_call) {})+ "\n"? {}
{}"#,
        lark_string(CALL_OPEN),
        lark_string(CALL_CLOSE),
        lark_string(CALLS_CLOSE),
        tagged_args::lark_rules(tools, &TAGS),
    );
    build_json_format_grammar(start, tools, "arguments", false)
}

impl ToolFormatParser for K2HorizonParser {
    fn could_be_tool_call(&self, text: &str) -> bool {
        text.contains(CALLS_OPEN)
    }

    fn format(&self) -> ToolCallFormat {
        ToolCallFormat::K2Horizon
    }

    fn tool_call_grammar(&self, tools: &[Tool], _text: &str) -> TopLevelGrammar {
        grammar(tools, false)
    }

    fn required_tool_call_grammar(&self, tools: &[Tool]) -> TopLevelGrammar {
        grammar(tools, true)
    }

    fn parse(&self, message: &str) -> Result<Option<String>> {
        let Some((_, rest)) = message.split_once(CALLS_OPEN) else {
            return Ok(None);
        };
        let Some((block, _)) = rest.split_once(CALLS_CLOSE) else {
            return Ok(None);
        };
        let mut calls = Vec::new();
        for call in block.split(CALL_OPEN).skip(1) {
            let body = call.split(CALL_CLOSE).next().unwrap_or(call).trim();
            let call = match tagged_args::parse(body, &TAGS) {
                Some(call) => serde_json::to_value(call)?,
                None => match serde_json::from_str::<Value>(body) {
                    Ok(call) => call,
                    Err(_) => return Ok(None),
                },
            };
            calls.push(call);
        }
        match calls.is_empty() {
            true => Ok(None),
            false => Ok(Some(serde_json::to_string(&calls)?)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::K2HorizonParser;
    use crate::tools::parsers::{ToolFormatParser, extract_model_specific_message};
    use serde_json::{Value, json};

    #[test]
    fn reads_every_call_of_a_closed_block() {
        let open = "Let me check.\n<ifm|tool_calls>\n<ifm|tool_call>get_weather\n<ifm|arg_key>city</ifm|arg_key>\n<ifm|arg_value>Paris</ifm|arg_value>\n</ifm|tool_call>\n<ifm|tool_call>{\"name\": \"now\", \"arguments\": {}}</ifm|tool_call>";
        assert_eq!(K2HorizonParser.parse(open).unwrap(), None);
        let closed = format!("{open}\n</ifm|tool_calls>");
        let (calls, text) = extract_model_specific_message(&closed, None)
            .unwrap()
            .unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&calls).unwrap(),
            json!([
                {"name": "get_weather", "arguments": {"city": "Paris"}},
                {"name": "now", "arguments": {}},
            ])
        );
        assert_eq!(text, "Let me check.\n");
    }
}

//! Mistral's later tool calls: `[TOOL_CALLS]NAME[ARGS]{...}`, one after another.

use llguidance::api::TopLevelGrammar;
use serde_json::{Value, json};

use super::ToolFormatParser;
use crate::{
    Tool,
    tools::grammar::{ReplyGrammar, lark_string},
};

pub(super) const CALL: &str = "[TOOL_CALLS]";
pub(super) const ARGS: &str = "[ARGS]";

pub struct MistralArgsParser;

fn grammar(tools: &[Tool], lead: &str) -> TopLevelGrammar {
    let mut grammar = ReplyGrammar::default();
    let calls = tools.iter().map(|tool| {
        let schema = tool.function.strict_parameters_schema();
        let arguments = grammar.json(schema.unwrap_or_else(|| json!({"type": "object"})));
        let name = lark_string(&format!("{}{ARGS}", tool.function.name));
        format!("{name} {arguments}")
    });
    let call = calls.collect::<Vec<_>>().join(" | ");
    grammar.build(&format!(
        "{lead} ({call}) ({} ({call}))*",
        lark_string(CALL)
    ))
}

fn parse_call(call: &str) -> Option<Value> {
    let (name, arguments) = call.split_once(ARGS)?;
    let arguments = serde_json::from_str::<Value>(arguments).ok()?;
    (arguments.is_object() && !name.trim().is_empty())
        .then(|| json!({"name": name.trim(), "arguments": arguments}))
}

/// Whether `text` ends in a call that another may follow.
pub(crate) fn mistral_more_calls_possible(text: &str) -> bool {
    text.rsplit_once(CALL)
        .and_then(|(_, call)| call.split_once(ARGS))
        .is_some_and(|(name, _)| !name.starts_with('['))
}

impl ToolFormatParser for MistralArgsParser {
    fn could_be_tool_call(&self, text: &str) -> bool {
        text.contains(CALL)
    }

    fn format(&self) -> super::ToolCallFormat {
        super::ToolCallFormat::MistralArgs
    }

    fn tool_call_grammar(&self, tools: &[Tool], _text: &str) -> TopLevelGrammar {
        grammar(tools, "")
    }

    fn required_tool_call_grammar(&self, tools: &[Tool]) -> TopLevelGrammar {
        grammar(tools, &lark_string(CALL))
    }

    fn parse(&self, message: &str) -> anyhow::Result<Option<String>> {
        let calls = message.split(CALL).skip(1).map(parse_call);
        Ok(match calls.collect::<Option<Vec<_>>>() {
            Some(calls) if !calls.is_empty() => Some(serde_json::to_string(&calls)?),
            _ => None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::parsers::{ToolCallFormat, build_required_tool_call_grammar};
    use inference_mcp::Function;

    const CALLS: &str =
        r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]search[ARGS]{"q": "a[1]"}"#;

    #[test]
    fn parses_calls_after_text() {
        let parse = |text: &str| MistralArgsParser.parse(text).unwrap();
        let parsed: Value =
            serde_json::from_str(&parse(&format!("Sure.{CALLS}")).unwrap()).unwrap();
        let expected = json!([
            {"name": "get_weather", "arguments": {"city": "Paris"}},
            {"name": "search", "arguments": {"q": "a[1]"}},
        ]);
        assert_eq!(parsed, expected);
        assert_eq!(parse(r#"[TOOL_CALLS]get_weather[ARGS]{"city": "Pa"#), None);
        assert_eq!(
            parse(r#"[TOOL_CALLS][{"name": "search", "arguments": {}}]"#),
            None
        );
        assert_eq!(parse("no call"), None);
    }

    #[test]
    fn the_grammar_accepts_what_the_parser_reads() {
        let tool = |name: &str| {
            Tool::from(Function {
                name: name.to_string(),
                ..Default::default()
            })
        };
        let env = toktrie::ApproximateTokEnv::single_byte_env();
        let factory = llguidance::ParserFactory::new_simple(&env).unwrap();
        let accepts = |tools: &[Tool]| {
            let grammar =
                build_required_tool_call_grammar(Some(ToolCallFormat::MistralArgs), tools);
            let mut matcher = llguidance::Matcher::new(factory.create_parser(grammar));
            let tokens = env.tokenize(CALLS);
            matcher.validate_tokens(&tokens).unwrap() == tokens.len()
        };
        assert!(accepts(&[tool("get_weather"), tool("search")]));
        assert!(!accepts(&[tool("get_weather")]));
    }
}

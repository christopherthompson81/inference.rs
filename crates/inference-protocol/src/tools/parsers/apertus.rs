//! Apertus 1.5 tool call parser.
//!
//! Format: `<|tools_prefix|>[{"function_name": { ... }}]<|tools_suffix|>`

use llguidance::api::{GrammarWithLexer, TopLevelGrammar};
use serde_json::{Map, Value, json};

use super::ToolFormatParser;
use crate::{Tool, tools::CalledFunctionParameters};

pub(crate) const TOOLS_OPEN: &str = "<|tools_prefix|>";
pub(crate) const TOOLS_CLOSE: &str = "<|tools_suffix|>";

pub struct ApertusParser;

fn build_apertus_grammar(prefix: &str, tools: &[Tool]) -> TopLevelGrammar {
    let variants: Vec<Value> = tools
        .iter()
        .map(|tool| {
            let params_schema = tool
                .function
                .parameters
                .as_ref()
                .map(|p| Value::Object(p.iter().map(|(k, v)| (k.clone(), v.clone())).collect()))
                .unwrap_or_else(|| json!({"type": "object"}));
            let mut props = Map::new();
            props.insert(tool.function.name.clone(), params_schema);
            json!({
                "type": "object",
                "properties": Value::Object(props),
                "required": [tool.function.name],
                "additionalProperties": false
            })
        })
        .collect();

    let item_schema = if variants.is_empty() {
        json!({"type": "object"})
    } else if variants.len() == 1 {
        variants.into_iter().next().unwrap()
    } else {
        json!({"anyOf": variants})
    };
    let array_schema = json!({
        "type": "array",
        "items": item_schema,
        "minItems": 1
    });

    let lark = format!(r#"start: {prefix} @json_body "{TOOLS_CLOSE}""#);
    TopLevelGrammar {
        grammars: vec![
            GrammarWithLexer::from_lark(lark),
            GrammarWithLexer {
                name: Some("json_body".to_string()),
                json_schema: Some(array_schema),
                ..Default::default()
            },
        ],
        max_tokens: None,
    }
}

impl ToolFormatParser for ApertusParser {
    fn could_be_tool_call(&self, text: &str) -> bool {
        text.contains(TOOLS_OPEN)
    }

    fn format(&self) -> super::ToolCallFormat {
        super::ToolCallFormat::Apertus
    }

    fn tool_call_grammar(&self, tools: &[Tool], _text: &str) -> TopLevelGrammar {
        build_apertus_grammar("", tools)
    }

    fn required_tool_call_grammar(&self, tools: &[Tool]) -> TopLevelGrammar {
        build_apertus_grammar(&format!(r#""{TOOLS_OPEN}""#), tools)
    }

    fn parse(&self, message: &str) -> anyhow::Result<Option<String>> {
        let Some(start) = message.find(TOOLS_OPEN) else {
            return Ok(None);
        };
        let rest = &message[start + TOOLS_OPEN.len()..];
        let body = match rest.find(TOOLS_CLOSE) {
            Some(end) => rest[..end].trim(),
            None => rest.trim(),
        };
        let Ok(Value::Array(items)) = serde_json::from_str::<Value>(body) else {
            return Ok(None);
        };
        let mut calls = Vec::with_capacity(items.len());
        for item in items {
            let Value::Object(map) = item else {
                return Ok(None);
            };
            if map.len() != 1 {
                return Ok(None);
            }
            let (name, parameters) = map.into_iter().next().unwrap();
            calls.push(CalledFunctionParameters { name, parameters });
        }
        if calls.is_empty() {
            return Ok(None);
        }
        Ok(Some(serde_json::to_string(&calls)?))
    }
}

#[cfg(test)]
mod tests {
    use super::ApertusParser;
    use crate::tools::parsers::{ToolFormatParser, extract_model_specific_message};

    #[test]
    fn parses_parallel_apertus_tool_calls() {
        let message = r#"<|tools_prefix|>[{"search":{"query":"rust"}},{"weather":{"city":"Zurich"}}]<|tools_suffix|>"#;
        let parsed = ApertusParser.parse(message).unwrap().unwrap();
        assert_eq!(
            parsed,
            r#"[{"name":"search","parameters":{"query":"rust"}},{"name":"weather","parameters":{"city":"Zurich"}}]"#
        );
    }

    #[test]
    fn extracts_apertus_calls_preserving_surrounding_text() {
        let message = r#"before<|tools_prefix|>[{"search":{"q":"hi"}}]<|tools_suffix|>after"#;
        let (calls, content) = extract_model_specific_message(message, None)
            .unwrap()
            .unwrap();
        assert_eq!(calls, r#"[{"name":"search","parameters":{"q":"hi"}}]"#);
        assert_eq!(content, "beforeafter");
    }

    #[test]
    fn parses_call_ended_by_eos_without_suffix() {
        let message = r#"<|tools_prefix|>[{"ping":{}}]"#;
        let parsed = ApertusParser.parse(message).unwrap().unwrap();
        assert_eq!(parsed, r#"[{"name":"ping","parameters":{}}]"#);
    }
}

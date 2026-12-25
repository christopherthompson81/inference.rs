//! Calls written as a function's name and then each argument's key and value in tags of their own:
//! `NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>` (GLM, Laguna, Spark 2.5, and K2 Horizon in its own tags).

use serde_json::{Map, Value};

use crate::{Tool, tools::grammar::lark_string};

pub(super) struct ArgTags {
    pub key: (&'static str, &'static str),
    pub value: (&'static str, &'static str),
}

pub(super) const ARG_TAGS: ArgTags = ArgTags {
    key: ("<arg_key>", "</arg_key>"),
    value: ("<arg_value>", "</arg_value>"),
};

#[derive(serde::Serialize)]
pub(super) struct ParsedCall {
    pub name: String,
    pub arguments: Value,
}

/// Splits `text` around the first `open ... close` in it.
fn split_tagged<'a>(
    text: &'a str,
    (open, close): (&str, &str),
) -> Option<(&'a str, &'a str, &'a str)> {
    let (before, rest) = text.split_once(open)?;
    let (inner, after) = rest.split_once(close)?;
    Some((before, inner, after))
}

/// The call in `body`, the text between a call's own tags; values stay text, which the tool's schema types later.
pub(super) fn parse(body: &str, tags: &ArgTags) -> Option<ParsedCall> {
    let name_end = body.find(tags.key.0).unwrap_or(body.len());
    let name = body[..name_end].trim();
    if name.is_empty() || name.contains(|c: char| c.is_whitespace() || "<>{}\"".contains(c)) {
        return None;
    }
    let mut arguments = Map::new();
    let mut rest = &body[name_end..];
    while let Some((_, key, after)) = split_tagged(rest, tags.key) {
        let (_, value, after) = split_tagged(after, tags.value)?;
        arguments.insert(key.trim().to_string(), Value::String(value.to_string()));
        rest = after;
    }
    rest.trim().is_empty().then(|| ParsedCall {
        name: name.to_string(),
        arguments: Value::Object(arguments),
    })
}

/// Lark rules for `tagged_call`, a call to one of `tools` without the tags around it.
pub(super) fn lark_rules(tools: &[Tool], tags: &ArgTags) -> String {
    let argument = |key: &str| {
        format!(
            r#"{} {key} {} "\n"? {} tagged_value "\n"?"#,
            lark_string(tags.key.0),
            lark_string(tags.key.1),
            lark_string(tags.value.0),
        )
    };
    let mut rules = vec![
        format!(
            "tagged_value[suffix={}]: /(?s:.*)/",
            lark_string(tags.value.1)
        ),
        format!("tagged_argument: {}", argument("/[^<>\\n]+/")),
    ];
    let mut calls = Vec::new();
    for (index, tool) in tools.iter().enumerate() {
        let properties = tool
            .function
            .parameters
            .as_ref()
            .and_then(|parameters| parameters.get("properties"))
            .and_then(Value::as_object);
        let arguments = match properties {
            None => "tagged_argument".to_string(),
            Some(properties) => properties
                .keys()
                .map(|key| argument(&lark_string(key)))
                .collect::<Vec<_>>()
                .join(" | "),
        };
        let name = lark_string(&tool.function.name);
        let call = format!("tagged_call_{index}");
        rules.push(match arguments.as_str() {
            "" => format!(r#"{call}: {name} "\n"?"#),
            arguments => format!(r#"{call}: {name} "\n"? ({arguments})*"#),
        });
        calls.push(call);
    }
    if calls.is_empty() {
        rules.push(r#"tagged_call: /[^<>{}"\s]+/ "\n"? tagged_argument*"#.to_string());
    } else {
        rules.push(format!("tagged_call: {}", calls.join(" | ")));
    }
    rules.join("\n")
}

#[cfg(test)]
mod tests {
    use super::{ARG_TAGS, parse};
    use crate::{
        Tool,
        tools::{ToolCallFormat, parsers::build_required_tool_call_grammar},
    };
    use inference_mcp::Function;
    use serde_json::json;

    #[test]
    fn reads_a_name_and_its_tagged_arguments() {
        let call = |body: &str| parse(body, &ARG_TAGS).map(|call| (call.name, call.arguments));
        let glm = "get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>note</arg_key>\n<arg_value>a <b>\n</arg_value>\n";
        assert_eq!(
            call(glm),
            Some((
                "get_weather".to_string(),
                json!({"city": "Paris", "note": "a <b>\n"})
            ))
        );
        let laguna = "get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>";
        assert_eq!(
            call(laguna),
            Some(("get_weather".to_string(), json!({"city": "Paris"})))
        );
        assert_eq!(call("now"), Some(("now".to_string(), json!({}))));
        assert_eq!(call(r#"{"name":"now","arguments":{}}"#), None);
        assert_eq!(call("now<arg_key>zone</arg_key><arg_value>UT"), None);
        assert_eq!(call(""), None);
    }

    // whole calls, `<` and all, which the reader must then take too
    #[test]
    fn grammars_accept_tagged_calls() {
        let parameters = json!({"type": "object", "properties": {"city": {}, "note": {}}});
        let tool = Tool::from(Function {
            name: "get_weather".to_string(),
            parameters: serde_json::from_value(parameters).unwrap(),
            ..Default::default()
        });
        let env = toktrie::ApproximateTokEnv::single_byte_env();
        let factory = llguidance::ParserFactory::new_simple(&env).unwrap();
        let laguna = "<tool_call>get_weather<arg_key>note</arg_key><arg_value>1 < 2</b>\n</arg_value><arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>";
        let k2 = "<ifm|tool_calls>\n<ifm|tool_call>get_weather\n<ifm|arg_key>note</ifm|arg_key>\n<ifm|arg_value>1 < 2</b></ifm|arg_value>\n</ifm|tool_call>\n<ifm|tool_call>get_weather\n</ifm|tool_call>\n</ifm|tool_calls>";
        for (format, reply, calls) in [
            (ToolCallFormat::Qwen, laguna, 1),
            (ToolCallFormat::K2Horizon, k2, 2),
        ] {
            let grammar =
                build_required_tool_call_grammar(Some(format), std::slice::from_ref(&tool));
            let parser = factory.create_parser(grammar).unwrap();
            let mut matcher = llguidance::Matcher::new(Ok(parser));
            for (at, token) in env.tokenize(reply).into_iter().enumerate() {
                assert!(
                    matcher.compute_mask().unwrap().is_allowed(token),
                    "{format:?} rejects {:?}",
                    &reply[at..]
                );
                matcher.consume_token(token).unwrap();
            }
            assert!(matcher.is_accepting().unwrap(), "{format:?}");
            let (json, text) = super::super::extract_model_specific_message(reply, None)
                .unwrap()
                .unwrap();
            let json: serde_json::Value = serde_json::from_str(&json).unwrap();
            assert_eq!(json.as_array().unwrap().len(), calls);
            assert_eq!(text, "");
        }
    }
}

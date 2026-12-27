//! Qwen tool call parser, MiMo's, whose XML values have no newlines around them, Seed-OSS's, which wraps such an XML
//! body in `<seed:tool_call>`, and Aion's, which wraps the JSON one in `<|tool_call|>`.
//!
//! Formats:
//! `<tool_call>{"name":"...", "arguments":{...}}</tool_call>`
//! `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`
//! `<tool_call>NAME<arg_key>KEY</arg_key><arg_value>VALUE</arg_value></tool_call>`

use anyhow::Result;
use llguidance::api::TopLevelGrammar;
use regex::Regex;
use serde_json::{Map, Value};
use std::sync::OnceLock;

use super::{
    ToolCallFormat, ToolFormatParser,
    tagged_args::{self, ARG_TAGS, ParsedCall},
};
use crate::{Tool, tools::grammar::lark_string};

static QWEN_FUNCTION_REGEX: OnceLock<Regex> = OnceLock::new();
static QWEN_PARAMETER_REGEX: OnceLock<Regex> = OnceLock::new();

pub(crate) const SEED_TOOL_CALL_OPEN: &str = "<seed:tool_call>";
pub(crate) const SEED_TOOL_CALL_CLOSE: &str = "</seed:tool_call>";
pub(crate) const AION_TOOL_CALL_OPEN: &str = "<|tool_call|>";
pub(crate) const AION_TOOL_CALL_CLOSE: &str = "<|/tool_call|>";

/// The tags around each call and the format they mark.
#[derive(Clone, Copy)]
pub(crate) struct CallWrapper {
    pub open: &'static str,
    pub close: &'static str,
    format: ToolCallFormat,
    /// Whether the newline after a parameter's tag and the one before its end are the format's, not the value's.
    framed_values: bool,
}

pub(crate) const QWEN_WRAPPER: CallWrapper = CallWrapper {
    open: "<tool_call>",
    close: "</tool_call>",
    format: ToolCallFormat::Qwen,
    framed_values: true,
};

pub(crate) const MIMO_WRAPPER: CallWrapper = CallWrapper {
    format: ToolCallFormat::MiMo,
    framed_values: false,
    ..QWEN_WRAPPER
};

pub(crate) const SEED_WRAPPER: CallWrapper = CallWrapper {
    open: SEED_TOOL_CALL_OPEN,
    close: SEED_TOOL_CALL_CLOSE,
    format: ToolCallFormat::Seed,
    framed_values: true,
};

pub(crate) const AION_WRAPPER: CallWrapper = CallWrapper {
    open: AION_TOOL_CALL_OPEN,
    close: AION_TOOL_CALL_CLOSE,
    format: ToolCallFormat::Aion,
    framed_values: true,
};

/// Whether `template` writes the values of XML calls as they are: Qwen's ends every parameter tag with a newline.
pub(crate) fn has_bare_values(template: &str) -> bool {
    let mut openers = template.split("<parameter=").skip(1).peekable();
    openers.peek().is_some()
        && openers.all(|rest| {
            let value = rest.split_once('>').map_or("", |(_, value)| value);
            !value.starts_with('\n') && !value.starts_with(r"\n")
        })
}

/// Whether `template` has Aion's calls, one JSON object between the tags: other models write a list after the same one.
pub(crate) fn has_aion_calls(template: &str) -> bool {
    template.contains(AION_TOOL_CALL_CLOSE)
        && template
            .split(AION_TOOL_CALL_OPEN)
            .skip(1)
            .any(|body| body.starts_with(r#"{"name""#) || body.starts_with(r#"{\"name\""#))
}

pub struct QwenParser {
    wrapper: CallWrapper,
    call_re: Regex,
}

impl QwenParser {
    pub(crate) fn new(wrapper: CallWrapper) -> Self {
        let pattern = format!(
            "(?s){}(?P<inner>.*?){}",
            regex::escape(wrapper.open),
            regex::escape(wrapper.close)
        );
        Self {
            wrapper,
            call_re: Regex::new(&pattern).expect("escaped wrapper tags form a valid regex"),
        }
    }
}

impl ToolFormatParser for QwenParser {
    fn could_be_tool_call(&self, text: &str) -> bool {
        text.contains(self.wrapper.open)
    }

    fn format(&self) -> ToolCallFormat {
        self.wrapper.format
    }

    fn tool_call_grammar(&self, tools: &[Tool], _text: &str) -> TopLevelGrammar {
        tool_call_grammar(self.wrapper, tools, false)
    }

    fn required_tool_call_grammar(&self, tools: &[Tool]) -> TopLevelGrammar {
        tool_call_grammar(self.wrapper, tools, true)
    }

    fn parse(&self, message: &str) -> Result<Option<String>> {
        if !self.call_re.is_match(message) {
            Ok(None)
        } else {
            self.parse_calls(message)
        }
    }
}

pub(crate) fn tool_call_grammar(
    wrapper: CallWrapper,
    tools: &[Tool],
    include_wrapper: bool,
) -> TopLevelGrammar {
    crate::tools::grammar::build_json_format_grammar(
        tool_call_lark(wrapper, tools, include_wrapper),
        tools,
        "arguments",
        false,
    )
}

// The wrappers are text here; `specialize_tool_call_grammar` makes them token references where the tokenizer has
// them as special tokens (Qwen3.5/3.8 keep them ordinary added tokens)
fn tool_call_lark(wrapper: CallWrapper, tools: &[Tool], include_wrapper: bool) -> String {
    let open = lark_string(wrapper.open);
    let close = lark_string(wrapper.close);
    // Parallel calls arrive as consecutive blocks; Nemotron-H ends the last one with a newline before EOS
    let calls = format!(
        r#"(json_call | xml_call | arg_call) ("\n"? {open} (json_call | xml_call | arg_call))* "\n"?"#
    );
    let start = if include_wrapper {
        format!("start: {open} {calls}")
    } else {
        format!("start: {calls}")
    };

    format!(
        r#"{start}
json_call: "\n"? @json_body "\n"? {close}
xml_call: "\n"? xml_function ("\n"? xml_function)* "\n"? {close}
arg_call: "\n"? tagged_call {close}
{}
{}
xml_param_value: (xml_param_text | xml_param_lt)*
xml_param_text: /[^<]+/
xml_param_lt: {}
{}"#,
        tagged_args::lark_rules(tools, &ARG_TAGS),
        qwen_xml_function_rules(tools),
        xml_param_lt_rule(),
        qwen_xml_generic_rules(tools),
    )
}

// Any `<` that does not open the closing `</parameter>` tag may appear inside a value (HTML, XML, code).
fn xml_param_lt_rule() -> String {
    const CLOSE: &str = "/parameter>";
    let mut alternatives = vec![r#""<" /[^\/]/"#.to_string()];
    for (idx, ch) in CLOSE.chars().enumerate().skip(1) {
        let prefix = &CLOSE[..idx];
        let escaped = if ch == '/' {
            "\\/".to_string()
        } else {
            ch.to_string()
        };
        alternatives.push(format!(r#""<{prefix}" /[^{escaped}]/"#));
    }
    alternatives.join(" | ")
}

impl QwenParser {
    fn parse_calls(&self, message: &str) -> Result<Option<String>> {
        let mut xml_calls = Vec::new();
        let mut json_calls = Vec::new();

        for caps in self.call_re.captures_iter(message) {
            let inner = caps.name("inner").unwrap().as_str().trim();
            if inner.is_empty() {
                continue;
            }

            let parsed_xml = parse_qwen_xml_tool_call(inner, self.wrapper.framed_values)?;
            if !parsed_xml.is_empty() {
                xml_calls.extend(parsed_xml);
                continue;
            }
            if let Some(call) = tagged_args::parse(inner, &ARG_TAGS) {
                xml_calls.push(call);
                continue;
            }

            match serde_json::from_str::<Value>(inner) {
                Ok(value) => json_calls.push(value),
                Err(_) => return Ok(None),
            }
        }

        if !xml_calls.is_empty() {
            return Ok(Some(
                serde_json::to_string(&xml_calls).map_err(anyhow::Error::msg)?,
            ));
        }

        match json_calls.len() {
            0 => Ok(None),
            1 => Ok(Some(
                serde_json::to_string(&json_calls[0]).map_err(anyhow::Error::msg)?,
            )),
            _ => Ok(Some(
                serde_json::to_string(&json_calls).map_err(anyhow::Error::msg)?,
            )),
        }
    }
}

fn parse_qwen_xml_tool_call(inner: &str, framed_values: bool) -> Result<Vec<ParsedCall>> {
    let function_re = QWEN_FUNCTION_REGEX.get_or_init(|| {
        Regex::new(r"(?s)<function=(?P<name>[^>\n]+)>\s*(?P<body>.*?)\s*</function>").unwrap()
    });
    let parameter_re = QWEN_PARAMETER_REGEX.get_or_init(|| {
        Regex::new(r"(?s)<parameter=(?P<key>[^>\n]+)>(?P<value>.*?)</parameter>").unwrap()
    });

    let mut calls = Vec::new();
    for caps in function_re.captures_iter(inner) {
        let name = caps.name("name").unwrap().as_str().trim().to_string();
        let body = caps.name("body").unwrap().as_str();
        let mut arguments = Map::new();
        for param_caps in parameter_re.captures_iter(body) {
            let key = param_caps.name("key").unwrap().as_str().trim().to_string();
            let value = param_caps.name("value").unwrap().as_str();
            let value = if framed_values {
                without_frame(value)
            } else {
                value
            };
            arguments.insert(key, Value::from(value));
        }
        calls.push(ParsedCall {
            name,
            arguments: Value::Object(arguments),
        });
    }
    Ok(calls)
}

// Values are kept verbatim minus the template's single framing newlines; types come from the tool schema later
fn without_frame(raw: &str) -> &str {
    let value = raw.strip_prefix('\n').unwrap_or(raw);
    value.strip_suffix('\n').unwrap_or(value)
}

fn qwen_xml_function_rules(tools: &[Tool]) -> String {
    let mut rules = Vec::new();
    let mut branches = Vec::new();

    for (tool_idx, tool) in tools.iter().enumerate() {
        let branch = format!("qwen_xml_tool_{tool_idx}");
        let args = qwen_xml_args_rule(tool_idx, tool, &mut rules);
        let opener = lark_string(&format!("<function={}>", tool.function.name));
        rules.push(format!(
            "{branch}: {opener} \"\\n\"? {args} \"</function>\""
        ));
        branches.push(branch);
    }

    if branches.is_empty() {
        rules.push("xml_function: qwen_xml_generic_function".to_string());
    } else {
        rules.push(format!("xml_function: {}", branches.join(" | ")));
    }

    rules.join("\n")
}

fn qwen_xml_args_rule(tool_idx: usize, tool: &Tool, rules: &mut Vec<String>) -> String {
    let args_rule = format!("qwen_xml_args_{tool_idx}");
    let Some(parameters) = tool.function.parameters.as_ref() else {
        rules.push(format!("{args_rule}: qwen_xml_generic_params"));
        return args_rule;
    };
    let Some(Value::Object(properties)) = parameters.get("properties") else {
        rules.push(format!("{args_rule}: qwen_xml_generic_params"));
        return args_rule;
    };

    let required = parameters
        .get("required")
        .and_then(|v| v.as_array())
        .map(|values| {
            values
                .iter()
                .filter_map(|v| v.as_str())
                .collect::<std::collections::BTreeSet<_>>()
        })
        .unwrap_or_default();

    let mut required_pairs = Vec::new();
    let mut optional_pairs = Vec::new();
    let mut property_names = properties.keys().cloned().collect::<Vec<_>>();
    property_names.sort();

    for (prop_idx, name) in property_names.iter().enumerate() {
        let pair = format!("qwen_xml_arg_{tool_idx}_{prop_idx}");
        let opener = lark_string(&format!("<parameter={name}>"));
        rules.push(format!(
            "{pair}: {opener} \"\\n\"? xml_param_value \"</parameter>\" \"\\n\"?"
        ));
        if required.contains(name.as_str()) {
            required_pairs.push(pair);
        } else {
            optional_pairs.push(pair);
        }
    }

    // Qwen does not always emit parameters in schema order, so accept any order (llama.cpp permutes too)
    let mut parts = required_pairs;
    parts.extend(optional_pairs);

    if parts.is_empty() {
        rules.push(format!("{args_rule}:"));
    } else {
        rules.push(format!("{args_rule}: ({})*", parts.join(" | ")));
    }

    args_rule
}

fn qwen_xml_generic_rules(tools: &[Tool]) -> &'static str {
    if tools.iter().any(|tool| tool.function.parameters.is_none()) {
        r#"qwen_xml_generic_function: "<function=" /[a-zA-Z_][a-zA-Z0-9_]*/ ">" "\n"? qwen_xml_generic_params "</function>"
qwen_xml_generic_params: (qwen_xml_generic_param "\n"?)*
qwen_xml_generic_param: "<parameter=" /[a-zA-Z_][a-zA-Z0-9_]*/ ">" "\n"? xml_param_value "</parameter>""#
    } else {
        ""
    }
}

#[cfg(test)]
mod tests {
    use super::{AION_WRAPPER, MIMO_WRAPPER, QWEN_WRAPPER, QwenParser, SEED_WRAPPER};
    use crate::Tool;
    use crate::chat_template::{
        ChatTemplateValue, apply_chat_template_to, template_tool_call_format,
    };
    use crate::tools::parsers::{ToolFormatParser, specialize_tool_call_grammar};
    use crate::tools::{ToolCallFormat, ToolCallingMatcher, ToolChoice};
    use either::Either;
    use indexmap::IndexMap;
    use inference_mcp::Function;
    use serde_json::Value;
    use serde_json::json;

    use std::sync::Arc;

    fn qwen() -> QwenParser {
        QwenParser::new(QWEN_WRAPPER)
    }

    struct GreedyTokenizerEnv {
        trie: toktrie::TokTrie,
    }

    impl toktrie::TokenizerEnv for GreedyTokenizerEnv {
        fn tok_trie(&self) -> &toktrie::TokTrie {
            &self.trie
        }

        fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<toktrie::TokenId> {
            self.trie.greedy_tokenize(bytes)
        }

        fn tokenize_is_canonical(&self) -> bool {
            false
        }
    }

    fn wrapper_token_trie() -> toktrie::TokTrie {
        let mut tokens = (0_u8..=127).map(|byte| vec![byte]).collect::<Vec<_>>();
        let eos = u32::try_from(tokens.len()).expect("test vocabulary fits in u32");
        tokens.push(b"\xff<eos>".to_vec());
        tokens.push(b"\xff<tool_call>".to_vec());
        tokens.push(b"\xff</tool_call>".to_vec());
        let vocab_size = u32::try_from(tokens.len()).expect("test vocabulary fits in u32");
        toktrie::TokTrie::from(&toktrie::TokRxInfo::new(vocab_size, eos), &tokens)
    }

    #[test]
    fn parses_qwen_json_tool_call() {
        let parsed = qwen()
            .parse(r#"<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>"#)
            .unwrap()
            .unwrap();
        let value: Value = serde_json::from_str(&parsed).unwrap();
        assert_eq!(value["name"], "get_weather");
        assert_eq!(value["arguments"]["city"], "Paris");
    }

    #[test]
    fn parses_qwen_xml_tool_call() {
        let parsed = qwen()
            .parse_calls(
                r#"<tool_call>
<function=get_weather>
<parameter=locations>
[{"country":"France","city":"Paris"}]
</parameter>
<parameter=temp_units>
celsius
</parameter>
</function>
</tool_call>"#,
            )
            .unwrap()
            .unwrap();

        let value: Value = serde_json::from_str(&parsed).unwrap();
        assert_eq!(value[0]["name"], "get_weather");
        // Raw text: the matcher applies the tool schema types afterwards
        assert_eq!(
            value[0]["arguments"]["locations"],
            r#"[{"country":"France","city":"Paris"}]"#
        );
        assert_eq!(value[0]["arguments"]["temp_units"], "celsius");
    }

    #[test]
    fn aion_wraps_the_json_body_in_its_own_tags() {
        let aion = QwenParser::new(AION_WRAPPER);
        let call =
            r#"<|tool_call|>{"name": "get_weather", "arguments": {"city": "Paris"}}<|/tool_call|>"#;
        assert!(aion.could_be_tool_call(call));
        assert!(!qwen().could_be_tool_call(call));
        let value: Value = serde_json::from_str(&aion.parse(call).unwrap().unwrap()).unwrap();
        assert_eq!(value["name"], "get_weather");
        assert_eq!(value["arguments"]["city"], "Paris");
        let two: Value =
            serde_json::from_str(&aion.parse(&call.repeat(2)).unwrap().unwrap()).unwrap();
        assert_eq!(two.as_array().unwrap().len(), 2);
    }

    #[test]
    fn seed_wraps_the_xml_body_in_its_own_tags() {
        let seed = QwenParser::new(SEED_WRAPPER);
        let message = "Let me check.\n<seed:tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n</seed:tool_call>";
        assert!(seed.could_be_tool_call(message));
        assert!(!qwen().could_be_tool_call(message));
        assert_eq!(qwen().parse(message).unwrap(), None);
        let value: Value = serde_json::from_str(&seed.parse(message).unwrap().unwrap()).unwrap();
        assert_eq!(value[0]["name"], "get_weather");
        assert_eq!(value[0]["arguments"]["city"], "Paris");

        let (_, text) = super::super::extract_model_specific_message(message, None)
            .unwrap()
            .unwrap();
        assert_eq!(text, "Let me check.\n");

        let grammar = seed.required_tool_call_grammar(&[]);
        let lark = grammar.grammars[0].lark_grammar.as_ref().unwrap();
        assert!(
            lark.starts_with(r#"start: "<seed:tool_call>" (json_call | xml_call | arg_call)"#),
            "{lark}"
        );
        assert!(
            lark.contains(r#"json_call: "\n"? @json_body "\n"? "</seed:tool_call>""#),
            "{lark}"
        );
        assert!(!lark.contains(r#""<tool_call>""#), "{lark}");
    }

    // what MiMo's published template writes for a call is read back as the same call, on its own and beside others
    #[test]
    fn mimo_calls_come_back_from_its_own_template_as_they_were() {
        let template = include_str!("../../../testdata/mimo_v26.jinja");
        assert_eq!(
            template_tool_call_format(template),
            Some(ToolCallFormat::MiMo)
        );
        let tools: Vec<Tool> = serde_json::from_value(json!([
            { "type": "function", "function": { "name": "write", "parameters": { "type": "object", "properties": {
                "path": { "type": "string" }, "text": { "type": "string" }, "mode": { "type": "integer" },
                "tags": { "type": "array" }, "force": { "type": "boolean" }
            } } } },
            { "type": "function", "function": { "name": "list", "parameters": {
                "type": "object", "properties": {}
            } } }
        ]))
        .unwrap();
        let calls = [
            json!({ "name": "write", "arguments": {
                "path": "a.txt", "text": "\n  if a < b && c > d:\n\tpass\n\n", "mode": 420, "tags": ["x", {"y": null}],
                "force": true
            } }),
            json!({ "name": "write", "arguments": { "path": "", "text": "\n" } }),
            json!({ "name": "list", "arguments": {} }),
        ];
        let text = |text: &str| Either::Left(text.to_string());
        let written = calls.iter().map(|call| {
            IndexMap::from([
                ("type".to_string(), json!("function")),
                (
                    "function".to_string(),
                    json!({ "name": call["name"], "arguments": call["arguments"].to_string() }),
                ),
            ])
        });
        let messages = vec![
            IndexMap::from([
                ("role".to_string(), text("user")),
                ("content".to_string(), text("Write it.")),
            ]),
            IndexMap::from([
                ("role".to_string(), text("assistant")),
                ("content".to_string(), text("Here.")),
                ("tool_calls".to_string(), Either::Right(written.collect())),
            ]),
        ];
        let prompt = apply_chat_template_to(
            messages,
            false,
            None,
            None,
            &ChatTemplateValue(Either::Left(template.to_string())),
            None,
            None,
            None,
            tools.clone(),
        )
        .unwrap();
        let (_, reply) = prompt.rsplit_once("</think>").unwrap();
        let reply = reply.strip_suffix("<|im_end|>").unwrap();

        let read = |choice, format| {
            let matcher =
                ToolCallingMatcher::new_with_format(choice, Some(&tools), format).unwrap();
            let (content, calls) = matcher.get_call_with_content(reply).unwrap();
            assert_eq!(content.as_deref(), Some("Here."));
            let calls = calls.into_iter().map(|call| {
                let arguments: Value = serde_json::from_str(&call.function.arguments).unwrap();
                json!({ "name": call.function.name, "arguments": arguments })
            });
            calls.collect::<Vec<_>>()
        };
        assert_eq!(read(ToolChoice::Auto, Some(ToolCallFormat::MiMo)), calls);
        // Qwen's own calls frame their values
        let framed = read(ToolChoice::Auto, Some(ToolCallFormat::Qwen));
        assert_eq!(
            framed[0]["arguments"]["text"],
            "  if a < b && c > d:\n\tpass\n"
        );

        let (_, call) = reply.split_once("Here.").unwrap();
        let env: toktrie::TokEnv = Arc::new(GreedyTokenizerEnv {
            trie: plain_wrapper_token_trie(),
        });
        let factory = llguidance::ParserFactory::new_simple(&env).unwrap();
        let grammar = QwenParser::new(MIMO_WRAPPER).required_tool_call_grammar(&tools);
        let mut matcher = llguidance::Matcher::new(factory.create_parser(grammar));
        for token in env.tok_trie().greedy_tokenize(call.as_bytes()) {
            matcher.consume_token(token).unwrap();
        }
        assert!(matcher.is_accepting().unwrap());

        // a reply cut anywhere is an error or fewer calls
        for end in (0..=reply.len()).filter(|end| reply.is_char_boundary(*end)) {
            let format = Some(ToolCallFormat::MiMo);
            let matcher =
                ToolCallingMatcher::new_with_format(ToolChoice::Auto, Some(&tools), format)
                    .unwrap();
            let _ = matcher.prefix_could_be_tool(&reply[..end]);
            if let Ok((_, read)) = matcher.get_call_with_content(&reply[..end]) {
                assert!(read.len() <= calls.len());
            }
        }
    }

    #[test]
    fn qwen_xml_values_keep_inner_whitespace() {
        let parsed = qwen().parse_calls(
            "<tool_call>\n<function=write_file>\n<parameter=content>\n    indented\n\n</parameter>\n</function>\n</tool_call>",
        )
        .unwrap()
        .unwrap();
        let value: Value = serde_json::from_str(&parsed).unwrap();
        assert_eq!(value[0]["arguments"]["content"], "    indented\n");
    }

    #[test]
    fn parses_multiple_qwen_xml_tool_calls() {
        let parsed = qwen()
            .parse_calls(
                r#"<tool_call>
<function=get_weather>
<parameter=city>Tokyo</parameter>
</function>
</tool_call><tool_call>
<function=get_time>
<parameter=timezone>Asia/Tokyo</parameter>
</function>
</tool_call>"#,
            )
            .unwrap()
            .unwrap();

        let value: Value = serde_json::from_str(&parsed).unwrap();
        assert_eq!(value.as_array().unwrap().len(), 2);
        assert_eq!(value[0]["arguments"]["city"], "Tokyo");
        assert_eq!(value[1]["arguments"]["timezone"], "Asia/Tokyo");
    }

    #[test]
    fn parses_qwen_xml_code_with_less_than() {
        let parsed = qwen()
            .parse_calls(
                r#"<tool_call>
<function=inference_execute_python>
<parameter=code>
print(1 < 2)
</parameter>
</function>
</tool_call>"#,
            )
            .unwrap()
            .unwrap();

        let value: Value = serde_json::from_str(&parsed).unwrap();
        assert_eq!(value[0]["name"], "inference_execute_python");
        assert_eq!(value[0]["arguments"]["code"], "print(1 < 2)");
    }

    #[test]
    fn qwen_xml_grammar_requires_code_without_forcing_newline_before_close() {
        let parameters: serde_json::Map<String, Value> = serde_json::from_value(json!({
            "type": "object",
            "properties": {
                "code": { "type": "string" },
                "outputs": { "type": "array" }
            },
            "required": ["code"]
        }))
        .unwrap();
        let tool = crate::Tool::from(Function {
            name: "inference_execute_python".to_string(),
            parameters: Some(parameters),
            strict: Some(true),
            ..Default::default()
        });

        let grammar = qwen().tool_call_grammar(&[tool], "");
        let lark = grammar.grammars[0].lark_grammar.as_ref().unwrap();
        assert!(lark.contains("\"<parameter=code>\" \"\\n\"? xml_param_value \"</parameter>\""));
        assert!(!lark.contains("\"\\n</parameter>\""));
    }

    // Qwen3.5/3.8 keep the wrappers as ordinary added tokens: their bytes, no special marker
    fn plain_wrapper_token_trie() -> toktrie::TokTrie {
        let mut tokens = (0_u8..=127).map(|byte| vec![byte]).collect::<Vec<_>>();
        let eos = u32::try_from(tokens.len()).expect("test vocabulary fits in u32");
        tokens.push(b"\xff<eos>".to_vec());
        tokens.push(b"<tool_call>".to_vec());
        tokens.push(b"</tool_call>".to_vec());
        let vocab_size = u32::try_from(tokens.len()).expect("test vocabulary fits in u32");
        toktrie::TokTrie::from(&toktrie::TokRxInfo::new(vocab_size, eos), &tokens)
    }

    // After the model wrote `<tool_call>`, the continuation grammar builds for either tokenizer and ends on its close
    #[test]
    fn continuation_grammar_fits_plain_and_special_wrappers() {
        let tool = crate::Tool::from(Function {
            name: "get_weather".to_string(),
            ..Default::default()
        });
        for (trie, close_is_special) in [
            (plain_wrapper_token_trie(), false),
            (wrapper_token_trie(), true),
        ] {
            let mut grammar =
                super::super::build_tool_call_grammar("<tool_call>", std::slice::from_ref(&tool))
                    .expect("a Qwen tool call");
            specialize_tool_call_grammar(&mut grammar, &trie);
            let lark = grammar.grammars[0].lark_grammar.clone().unwrap();
            assert_eq!(
                lark.contains(r#"@json_body "\n"? </tool_call>"#),
                close_is_special,
                "{lark}"
            );
            let env: toktrie::TokEnv = Arc::new(GreedyTokenizerEnv { trie });
            let factory = llguidance::ParserFactory::new_simple(&env).unwrap();
            let parser = factory
                .create_parser(grammar)
                .expect("the grammar builds for this tokenizer");
            let mut matcher = llguidance::Matcher::new(Ok(parser));
            let body = br#"{"name":"get_weather","arguments":{}}"#;
            for token in env.tok_trie().greedy_tokenize(body) {
                matcher.consume_token(token).unwrap();
            }
            let close = if close_is_special {
                env.tok_trie().get_special_token("</tool_call>").unwrap()
            } else {
                env.tok_trie().greedy_tokenize(b"</tool_call>")[0]
            };
            assert!(matcher.compute_mask().unwrap().is_allowed(close));
        }
    }

    #[test]
    fn required_grammar_uses_tokenizer_special_wrappers() {
        let tool = crate::Tool::from(Function {
            name: "get_weather".to_string(),
            ..Default::default()
        });
        let mut grammar = qwen().required_tool_call_grammar(&[tool]);
        let trie = wrapper_token_trie();
        let start_token = trie.get_special_token("<tool_call>").unwrap();
        let env: toktrie::TokEnv = Arc::new(GreedyTokenizerEnv { trie });
        let factory = llguidance::ParserFactory::new_simple(&env).unwrap();
        let parser = factory.create_parser(grammar.clone()).unwrap();
        let mut matcher = llguidance::Matcher::new(Ok(parser));

        assert!(!matcher.compute_mask().unwrap().is_allowed(start_token));

        specialize_tool_call_grammar(&mut grammar, factory.tok_env().tok_trie());

        let lark = grammar.grammars[0].lark_grammar.as_ref().unwrap();
        assert!(lark.contains("start: <tool_call> (json_call | xml_call | arg_call)"));
        assert!(lark.contains(r#"json_call: "\n"? @json_body "\n"? </tool_call>"#));

        let parser = factory.create_parser(grammar).unwrap();
        let mut matcher = llguidance::Matcher::new(Ok(parser));
        let mask = matcher.compute_mask().unwrap();

        assert!(mask.is_allowed(start_token));
        matcher.consume_token(start_token).unwrap();
    }

    #[test]
    fn continuation_grammar_allows_eos_or_another_call_after_a_block() {
        let parameters: serde_json::Map<String, Value> = serde_json::from_value(json!({
            "type": "object",
            "properties": { "city": { "type": "string" }, "days": { "type": "integer" } },
            "required": ["city"]
        }))
        .unwrap();
        let tool = crate::Tool::from(Function {
            name: "get_weather".to_string(),
            parameters: Some(parameters),
            ..Default::default()
        });
        let mut grammar = qwen().tool_call_grammar(&[tool], "<tool_call>");
        let trie = wrapper_token_trie();
        specialize_tool_call_grammar(&mut grammar, &trie);
        let start_token = trie.get_special_token("<tool_call>").unwrap();
        let end_token = trie.get_special_token("</tool_call>").unwrap();
        let eos = trie.eos_token();
        let env: toktrie::TokEnv = Arc::new(GreedyTokenizerEnv { trie: trie.clone() });
        let factory = llguidance::ParserFactory::new_simple(&env).unwrap();
        let parser = factory.create_parser(grammar).unwrap();
        let mut matcher = llguidance::Matcher::new(Ok(parser));

        // Parameters in non-schema order, a `</` inside a value
        let body = "\n<function=get_weather>\n<parameter=days>\n3\n</parameter>\n<parameter=city>\nParis </b>\n</parameter>\n</function>\n";
        for token in trie.greedy_tokenize(body.as_bytes()) {
            assert!(
                matcher.compute_mask().unwrap().is_allowed(token),
                "rejected byte {token}"
            );
            matcher.consume_token(token).unwrap();
        }
        assert!(matcher.compute_mask().unwrap().is_allowed(end_token));
        matcher.consume_token(end_token).unwrap();

        let mask = matcher.compute_mask().unwrap();
        assert!(
            mask.is_allowed(eos),
            "EOS must close the turn after a complete call"
        );
        let newline = trie.greedy_tokenize(b"\n")[0];
        assert!(mask.is_allowed(newline));
        matcher.consume_token(newline).unwrap();
        let mask = matcher.compute_mask().unwrap();
        assert!(
            mask.is_allowed(eos),
            "EOS must close the turn after a trailing newline"
        );
        assert!(mask.is_allowed(start_token));
        matcher.consume_token(start_token).unwrap();
    }

    // the newlines are in the templates' own examples; what they shut out, a model does not get to write
    #[test]
    fn a_json_call_may_stand_on_a_line_of_its_own() {
        let tool = crate::Tool::from(Function {
            name: "get_weather".to_string(),
            ..Default::default()
        });
        let grammar = qwen().tool_call_grammar(&[tool], "<tool_call>");
        let env: toktrie::TokEnv = Arc::new(GreedyTokenizerEnv {
            trie: plain_wrapper_token_trie(),
        });
        let factory = llguidance::ParserFactory::new_simple(&env).unwrap();
        let call = r#"{"name": "get_weather", "arguments": {"city": "Paris"}}"#;
        for text in [
            format!("\n{call}\n</tool_call>\n<tool_call>\n{call}\n</tool_call>"),
            format!("{call}</tool_call>"),
        ] {
            let parser = factory.create_parser(grammar.clone()).unwrap();
            let mut matcher = llguidance::Matcher::new(Ok(parser));
            for (index, token) in env
                .tok_trie()
                .greedy_tokenize(text.as_bytes())
                .into_iter()
                .enumerate()
            {
                assert!(
                    matcher.compute_mask().unwrap().is_allowed(token),
                    "{text:?} stops at token {index}"
                );
                matcher.consume_token(token).unwrap();
            }
            assert!(matcher.is_accepting().unwrap());
        }
    }
}

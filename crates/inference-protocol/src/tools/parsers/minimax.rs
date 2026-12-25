//! MiniMax replies, whose call format is another in every generation (each format shows its own at its constant).
//!
//! M2 and M3 write every value as text, whose type the tool's schema tells.

use serde_json::{Map, Value, json};

use super::atem::schema_accepts_type;
use crate::{
    Tool,
    tools::{
        grammar::{ReplyGrammar, lark_string, string_choices},
        reply::{
            Arguments, Cursor, Mark, ReadCalls, ReplyCall, ReplyFormat, Section, THINK,
            THINK_CLOSE, THINK_TAGS, Unread, json_string,
        },
    },
};

pub(crate) const M3_NAMESPACE: &str = "]<]minimax[>[";
pub(crate) const FUNCTION_CALL: &str = "<function_call>";
pub(crate) const M2_CALLS_OPEN: &str = "<minimax:tool_call>";
pub(crate) const M2_CALLS_CLOSE: &str = "</minimax:tool_call>";
pub(crate) const M3_THINK: &str = "<mm:think>";
pub(crate) const M3_THINK_CLOSE: &str = "</mm:think>";

const M1_CALLS_CLOSE: &str = "</tool_calls>";
const M2_INVOKE_CLOSE: &str = "</invoke>";
const M2_PARAMETER_OPEN: &str = "<parameter name=";
const M2_PARAMETER_CLOSE: &str = "</parameter>";
const M3_INVOKE_CLOSE: &str = "]<]minimax[>[</invoke>";
const M3_ITEM: &str = "item";
/// Where an element holds text beside other elements.
const M3_TEXT_KEY: &str = "$text";
const M3_MAX_DEPTH: usize = 128;

const CALLS: &[Section] = &[Section::Calls, Section::Unreadable];
const TEXT: &[Section] = &[Section::Start, Section::Between, Section::Content];
const TEXT_OR_REASONING: &[Section] = &[
    Section::Start,
    Section::Between,
    Section::Reasoning,
    Section::Content,
];

/// `<function_call>` before a TypeScript block of `functions.NAME({...})`.
pub(crate) const MINIMAX_TEXT_01: ReplyFormat = ReplyFormat {
    marks: &[
        Mark {
            from: TEXT,
            text: "<function_call>```typescript",
            to: Section::Calls,
        },
        Mark {
            from: CALLS,
            text: "```",
            to: Section::Between,
        },
    ],
    markup: &[FUNCTION_CALL],
    calls_open: "<function_call>```typescript",
    calls_close: "```",
    before_calls: "\n",
    calls_gap: 0,
    framed_reasoning: false,
    reasoning_tags: None,
    cites: false,
    answer_open: None,
    leave: |_| "",
    read_calls: read_typescript,
    call_rule: typescript_rule,
};

/// `<tool_calls>` around one JSON object a line, where Hunyuan writes one array.
pub(crate) const MINIMAX_M1: ReplyFormat = ReplyFormat {
    marks: &[
        THINK,
        THINK_CLOSE,
        // the tools prompt names the tags, so reasoning may quote them
        Mark {
            from: TEXT,
            text: "<tool_calls>",
            to: Section::Calls,
        },
        Mark {
            from: CALLS,
            text: M1_CALLS_CLOSE,
            to: Section::Between,
        },
    ],
    markup: &["<thin", "</thin", "<tool_c"],
    calls_open: "<tool_calls>",
    calls_close: M1_CALLS_CLOSE,
    before_calls: "\n",
    calls_gap: 1,
    framed_reasoning: true,
    reasoning_tags: Some(THINK_TAGS),
    cites: false,
    answer_open: None,
    leave: |section| match section {
        Section::Reasoning => "\n</think>\n",
        Section::Content => "\n",
        _ => "",
    },
    read_calls: read_json_line,
    call_rule: json_line_rule,
};

/// `<minimax:tool_call>` around `<invoke name="NAME"><parameter name="KEY">VALUE</parameter></invoke>`.
pub(crate) const MINIMAX_M2: ReplyFormat = ReplyFormat {
    marks: &[
        THINK,
        THINK_CLOSE,
        Mark {
            from: TEXT_OR_REASONING,
            text: M2_CALLS_OPEN,
            to: Section::Calls,
        },
        Mark {
            from: CALLS,
            text: M2_CALLS_CLOSE,
            to: Section::Between,
        },
    ],
    markup: &["<thin", "</thin", "<minimax:", "</minimax:"],
    calls_open: M2_CALLS_OPEN,
    calls_close: M2_CALLS_CLOSE,
    before_calls: "\n",
    calls_gap: 1,
    framed_reasoning: true,
    reasoning_tags: Some(THINK_TAGS),
    cites: false,
    answer_open: None,
    leave: |section| match section {
        Section::Reasoning => "\n</think>\n\n\n",
        Section::Start | Section::Content => "\n",
        _ => "",
    },
    read_calls: read_m2_invoke,
    call_rule: m2_invoke_rule,
};

/// `<tool_call>` around `<invoke name="NAME"><KEY>VALUE</KEY></invoke>`, each tag after a namespace token.
pub(crate) const MINIMAX_M3: ReplyFormat = ReplyFormat {
    marks: &[
        Mark {
            from: &[Section::Start, Section::Between, Section::Content],
            text: M3_THINK,
            to: Section::Reasoning,
        },
        Mark {
            from: &[Section::Start, Section::Reasoning],
            text: M3_THINK_CLOSE,
            to: Section::Content,
        },
        Mark {
            from: TEXT_OR_REASONING,
            text: "]<]minimax[>[<tool_call>",
            to: Section::Calls,
        },
        Mark {
            from: CALLS,
            text: "]<]minimax[>[</tool_call>",
            to: Section::Between,
        },
    ],
    markup: &[M3_NAMESPACE, "<mm:", "</mm:"],
    calls_open: "]<]minimax[>[<tool_call>",
    calls_close: "]<]minimax[>[</tool_call>",
    before_calls: "\n",
    calls_gap: 0,
    framed_reasoning: false,
    reasoning_tags: Some((M3_THINK, M3_THINK_CLOSE)),
    cites: false,
    answer_open: None,
    // a reply without reasoning starts with the closing tag
    leave: |section| match section {
        Section::Reasoning | Section::Start => M3_THINK_CLOSE,
        _ => "",
    },
    read_calls: read_m3_invoke,
    call_rule: m3_invoke_rule,
};

fn one_call(name: &str, arguments: String, cursor: &Cursor) -> ReadCalls {
    let name = name.to_string();
    Ok((vec![ReplyCall { name, arguments }], cursor.position()))
}

fn read_typescript(text: &str, _tools: &[Tool]) -> ReadCalls {
    let mut cursor = Cursor::new(text);
    cursor.expect("functions.")?;
    let name = cursor.until("(")?;
    let arguments = if cursor.take(")")? {
        "{}".to_string()
    } else {
        let arguments = cursor.json()?.to_string();
        cursor.expect(")")?;
        arguments
    };
    one_call(name, arguments, &cursor)
}

fn read_json_line(text: &str, _tools: &[Tool]) -> ReadCalls {
    let mut cursor = Cursor::new(text);
    match cursor.json() {
        Ok(json) => Ok((json_calls(json), cursor.position())),
        Err(Unread::Incomplete) => Err(Unread::Incomplete),
        // a line that is no JSON costs that line only
        Err(Unread::Malformed) => {
            let end = [text.find('\n'), text.find(M1_CALLS_CLOSE)];
            let end = end.into_iter().flatten().min();
            end.map(|end| (Vec::new(), end)).ok_or(Unread::Incomplete)
        }
    }
}

fn json_calls(json: &str) -> Vec<ReplyCall> {
    let calls = match serde_json::from_str(json) {
        Ok(Value::Array(calls)) => calls,
        Ok(call) => vec![call],
        Err(_) => Vec::new(),
    };
    calls
        .iter()
        .filter_map(|call| {
            Some(ReplyCall {
                name: call.get("name")?.as_str()?.to_string(),
                arguments: match call.get("arguments") {
                    None => "{}".to_string(),
                    Some(Value::String(json)) => json.clone(),
                    Some(arguments) => arguments.to_string(),
                },
            })
        })
        .collect()
}

fn properties_of<'a>(tools: &'a [Tool], name: &str) -> Option<&'a Map<String, Value>> {
    let tool = tools.iter().find(|tool| tool.function.name == name)?;
    let parameters = tool.function.parameters.as_ref()?;
    parameters.get("properties")?.as_object()
}

/// The value of `header` in `name=value>`, which the model may leave unquoted.
fn unquoted(header: &str) -> &str {
    let header = header.trim();
    ['"', '\'']
        .into_iter()
        .find_map(|quote| header.strip_prefix(quote)?.strip_suffix(quote))
        .unwrap_or(header)
}

fn read_m2_invoke(text: &str, tools: &[Tool]) -> ReadCalls {
    let mut cursor = Cursor::new(text);
    cursor.expect("<invoke name=")?;
    let name = unquoted(cursor.until(">")?);
    let properties = properties_of(tools, name);
    let mut arguments = Arguments::default();
    loop {
        cursor.skip_whitespace();
        if cursor.take(M2_INVOKE_CLOSE)? {
            break;
        }
        cursor.expect(M2_PARAMETER_OPEN)?;
        let key = unquoted(cursor.until(">")?);
        // a string may hold the closing tag; only a real one has more of the call after it
        let value =
            cursor.until_before(M2_PARAMETER_CLOSE, &[M2_PARAMETER_OPEN, M2_INVOKE_CLOSE])?;
        let schema = properties.and_then(|properties| properties.get(key));
        arguments.insert(key.to_string(), typed_json(value, schema));
    }
    one_call(name, arguments.into_json(), &cursor)
}

/// `raw` as the first type of `schema` that it can be, a string at last. Without a type it is a string.
fn typed_json(raw: &str, schema: Option<&Value>) -> String {
    let accepts = |kind: &str| {
        schema.is_some_and(|schema| {
            let choices = schema.get("enum").and_then(Value::as_array);
            schema_accepts_type(schema, kind)
                || choices.is_some_and(|choices| choices.iter().any(|value| kind_of(value) == kind))
        })
    };
    let text = raw.trim();
    let written = serde_json::from_str::<Value>(text).ok();
    let is =
        |kind: &str| written.as_ref().is_some_and(|value| kind_of(value) == kind) && accepts(kind);
    if accepts("null") && text.eq_ignore_ascii_case("null") {
        return "null".to_string();
    }
    let is_whole = written
        .as_ref()
        .is_some_and(|value| kind_of(value) == "integer");
    if is("integer") || is("number") || is_whole && accepts("number") {
        return text.to_string();
    }
    if accepts("boolean") {
        match text.to_ascii_lowercase().as_str() {
            "true" | "1" => return "true".to_string(),
            "false" | "0" => return "false".to_string(),
            _ => {}
        }
    }
    if is("object") || is("array") {
        return text.to_string();
    }
    json_string(raw)
}

fn kind_of(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(number) if number.is_f64() => "number",
        Value::Number(_) => "integer",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

enum Element {
    Text(String),
    Members(Vec<(String, Element)>),
}

fn read_m3_invoke(text: &str, tools: &[Tool]) -> ReadCalls {
    let mut cursor = Cursor::new(text);
    cursor.expect("]<]minimax[>[<invoke name=")?;
    let name = unquoted(cursor.until(">")?);
    let mut members = Vec::new();
    loop {
        cursor.skip_whitespace();
        if cursor.take(M3_INVOKE_CLOSE)? {
            break;
        }
        cursor.expect(M3_NAMESPACE)?;
        cursor.expect("<")?;
        members.push(read_element(&mut cursor, 1)?);
    }
    let properties = properties_of(tools, name);
    let arguments = object_json(&members, |key| properties?.get(key));
    one_call(name, arguments, &cursor)
}

/// Reads on from an element's name.
fn read_element(cursor: &mut Cursor, depth: usize) -> Result<(String, Element), Unread> {
    let name = cursor.until(">")?;
    if name.trim().is_empty() || name.starts_with('/') || depth > M3_MAX_DEPTH {
        return Err(Unread::Malformed);
    }
    let mut text = String::new();
    let mut members = Vec::new();
    loop {
        text.push_str(cursor.until(M3_NAMESPACE)?);
        if cursor.take("</")? {
            cursor.expect(name)?;
            cursor.expect(">")?;
            break;
        }
        cursor.expect("<")?;
        members.push(read_element(cursor, depth + 1)?);
    }
    if members.is_empty() {
        return Ok((name.to_string(), Element::Text(text)));
    }
    if !text.trim().is_empty() {
        members.push((M3_TEXT_KEY.to_string(), Element::Text(text)));
    }
    Ok((name.to_string(), Element::Members(members)))
}

/// The part of `schema` that describes an array or an object, and whether it is an array.
fn container(schema: &Value) -> Option<(bool, &Value)> {
    let is_kind = |kind: &str, keys: [&str; 2]| match schema.get("type") {
        Some(Value::String(own)) => own == kind,
        Some(Value::Array(kinds)) => kinds.iter().any(|own| own == kind),
        _ => keys.iter().any(|key| schema.get(key).is_some()),
    };
    if is_kind("array", ["items", "prefixItems"]) {
        return Some((true, schema));
    }
    if is_kind("object", ["properties", "additionalProperties"]) {
        return Some((false, schema));
    }
    ["anyOf", "oneOf"]
        .into_iter()
        .filter_map(|key| schema.get(key)?.as_array())
        .flatten()
        .find_map(container)
}

fn element_json(element: &Element, schema: Option<&Value>) -> String {
    let container = schema.and_then(container);
    match (element, container) {
        // the template writes an empty array or object as an empty element
        (Element::Text(text), Some((is_array, schema)))
            if text.trim().is_empty() && !schema_accepts_type(schema, "string") =>
        {
            if is_array { "[]" } else { "{}" }.to_string()
        }
        (Element::Text(text), _) => typed_json(text, schema),
        (Element::Members(members), Some((true, schema))) => {
            let items = members
                .iter()
                .map(|(_, item)| element_json(item, schema.get("items")))
                .collect::<Vec<_>>();
            format!("[{}]", items.join(", "))
        }
        (Element::Members(members), described) => {
            let schema = described.map(|(_, schema)| schema);
            object_json(members, |key| {
                let schema = schema?;
                let own = schema
                    .get("properties")
                    .and_then(|properties| properties.get(key));
                own.or_else(|| schema.get("additionalProperties"))
            })
        }
    }
}

/// `members` as an object, in which a repeated name collects its values in an array.
fn object_json<'a>(
    members: &[(String, Element)],
    schema_of: impl Fn(&str) -> Option<&'a Value>,
) -> String {
    let mut values: Vec<(&str, Vec<String>)> = Vec::new();
    for (name, element) in members {
        let value = element_json(element, schema_of(name));
        match values.iter_mut().find(|(known, _)| known == name) {
            Some((_, values)) => values.push(value),
            None => values.push((name, vec![value])),
        }
    }
    let mut arguments = Arguments::default();
    for (name, mut values) in values {
        let value = if values.len() == 1 {
            values.remove(0)
        } else {
            format!("[{}]", values.join(", "))
        };
        arguments.insert(name.to_string(), value);
    }
    arguments.into_json()
}

pub(super) fn arguments_schema(tool: &Tool) -> Value {
    let schema = tool.function.strict_parameters_schema();
    schema.unwrap_or_else(|| json!({ "type": "object" }))
}

fn typescript_rule(tools: &[Tool], grammar: &mut ReplyGrammar) -> String {
    tools
        .iter()
        .map(|tool| {
            let open = lark_string(&format!("functions.{}(", tool.function.name));
            let arguments = grammar.json(arguments_schema(tool));
            format!("{open} {arguments} {}", lark_string(")\n"))
        })
        .collect::<Vec<_>>()
        .join(" | ")
}

fn json_line_rule(tools: &[Tool], grammar: &mut ReplyGrammar) -> String {
    let calls = tools
        .iter()
        .map(|tool| {
            json!({
                "type": "object",
                "properties": { "name": { "const": tool.function.name }, "arguments": arguments_schema(tool) },
                "required": ["name", "arguments"],
                "additionalProperties": false,
            })
        })
        .collect::<Vec<_>>();
    let call = grammar.json(json!({ "anyOf": calls }));
    format!("{call} {}", lark_string("\n"))
}

fn m2_invoke_rule(tools: &[Tool], grammar: &mut ReplyGrammar) -> String {
    tools
        .iter()
        .map(|tool| {
            let open = lark_string(&format!("<invoke name=\"{}\">\n", tool.function.name));
            let arguments = grammar.arguments(tool, &m2_parameter_rule);
            let close = lark_string(&format!("{M2_INVOKE_CLOSE}\n"));
            format!("{open} {arguments} {close}")
        })
        .collect::<Vec<_>>()
        .join(" | ")
}

fn m2_parameter_rule(
    grammar: &mut ReplyGrammar,
    name: Option<&str>,
    schema: Option<&Value>,
) -> String {
    let open = match name {
        Some(name) => lark_string(&format!(r#"<parameter name="{name}">"#)),
        None => format!(
            "{} {} {}",
            lark_string(r#"<parameter name=""#),
            grammar.text(r"[^\x22<>]+"),
            lark_string(r#"">"#)
        ),
    };
    let value = value_rule(grammar, schema, M2_PARAMETER_CLOSE);
    format!(r#"{open} {value} "\n""#)
}

/// A value as `schema` allows it, up to and with `close`.
fn value_rule(grammar: &mut ReplyGrammar, schema: Option<&Value>, close: &str) -> String {
    let Some(schema) = schema else {
        return grammar.until(close);
    };
    if let Some(choices) = string_choices(schema) {
        let choices = choices.into_iter().map(lark_string).collect::<Vec<_>>();
        return format!("({}) {}", choices.join(" | "), lark_string(close));
    }
    let is_json = ["null", "boolean", "integer", "number", "object", "array"]
        .into_iter()
        .any(|kind| schema_accepts_type(schema, kind));
    if schema_accepts_type(schema, "string") || !is_json {
        return grammar.until(close);
    }
    let value = grammar.json(schema.clone());
    format!("{value} {}", lark_string(close))
}

fn m3_invoke_rule(tools: &[Tool], grammar: &mut ReplyGrammar) -> String {
    tools
        .iter()
        .map(|tool| {
            let open = lark_string(&format!(
                r#"{M3_NAMESPACE}<invoke name="{}">"#,
                tool.function.name
            ));
            let arguments = grammar.arguments(tool, &m3_element_rule);
            let close = lark_string(&format!("{M3_INVOKE_CLOSE}\n"));
            format!("{open} {arguments} {close}")
        })
        .collect::<Vec<_>>()
        .join(" | ")
}

fn m3_element_rule(
    grammar: &mut ReplyGrammar,
    name: Option<&str>,
    schema: Option<&Value>,
) -> String {
    let Some(name) = name else {
        let tag = grammar.text("[^<>\\/ ]+");
        let open = lark_string(&format!("{M3_NAMESPACE}<"));
        let value = grammar.until(&format!("{M3_NAMESPACE}</"));
        return format!("{open} {tag} \">\" {value} {tag} \">\"");
    };
    let open = lark_string(&format!("{M3_NAMESPACE}<{name}>"));
    let close = format!("{M3_NAMESPACE}</{name}>");
    let value = match schema.and_then(container) {
        Some((true, schema)) if schema.get("items").is_some() => {
            let item = m3_element_rule(grammar, Some(M3_ITEM), schema.get("items"));
            format!("({item})* {}", lark_string(&close))
        }
        Some((false, schema)) if schema.get("properties").is_some_and(Value::is_object) => {
            let properties = schema["properties"].as_object().expect("checked above");
            let members = grammar.members(properties, schema, &m3_element_rule);
            format!("{members} {}", lark_string(&close))
        }
        Some(_) => grammar.until(&close),
        None => value_rule(grammar, schema, &close),
    };
    format!("{open} {value}")
}

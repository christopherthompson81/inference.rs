//! Chat templates: rendering a conversation into a model's prompt text with its Jinja template.

use std::{borrow::Cow, collections::HashMap, ops::Range};

use anyhow::Result;
use either::Either;
use indexmap::IndexMap;
use minijinja::{
    Environment, Error, ErrorKind, Value, context, filters,
    machinery::WhitespaceConfig,
    value::{Kwargs, Rest},
};
use regex::Regex;
use serde::Serialize;

use crate::{
    Tool,
    python_format::{PythonFormatter, python_formatter, python_string, python_text},
    request::{MessageContent, ReasoningEffort, resolve_reasoning_controls},
    template_source::for_marked_text,
    text_origin::{
        TOKEN_BREAK, collect_strings, is_template_role, marked_message, marked_tool, plain_message,
        plain_tool, read_marked_text, remove_breaks, take_engine_text, text_ranges, unmark,
    },
    tools::{
        ToolCallFormat,
        parsers::{SEED_TOOL_CALL_CLOSE, SEED_TOOL_CALL_OPEN, has_aion_calls, has_bare_values},
    },
};

/// The budget Seed-OSS's template reads as thinking off.
const NO_THINKING_BUDGET: i64 = 0;

#[derive(Debug, inference_json::FromJson, Serialize)]
pub struct AddedTokensDecoder {
    __type: Option<String>,
    pub content: String,
    lstrip: bool,
    normalized: bool,
    rstrip: bool,
    single_word: bool,
    special: Option<bool>,
}

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct ChatTemplateRequestError(pub String);

#[doc(hidden)]
pub fn is_chat_template_request_error(error: &anyhow::Error) -> bool {
    error
        .chain()
        .any(|source| source.is::<ChatTemplateRequestError>())
}

// minijinja's `default` turns an explicit `none` fallback into "" (Jinja2 returns None); Qwen4 checks `is not none`
pub(crate) fn capitalize_filter(value: String) -> String {
    let mut chars = value.chars();
    let Some(first) = chars.next() else {
        return value;
    };
    first
        .to_uppercase()
        .chain(chars.flat_map(char::to_lowercase))
        .collect()
}

fn default_filter(value: Value, args: Rest<Value>) -> Value {
    let lax = args.get(1).is_some_and(Value::is_true);
    if value.is_undefined() || (lax && !value.is_true()) {
        args.first().cloned().unwrap_or_else(|| Value::from(""))
    } else {
        value
    }
}

fn raise_exception(msg: String) -> Result<String, minijinja::Error> {
    Err(
        minijinja::Error::new(ErrorKind::InvalidOperation, msg.clone())
            .with_source(ChatTemplateRequestError(msg)),
    )
}

#[derive(Debug, inference_json::FromJson, Serialize)]
pub struct BeginEndUnkPadTok(
    #[serde(with = "either::serde_untagged")] pub Either<String, AddedTokensDecoder>,
);

#[derive(Debug, inference_json::FromJson, Serialize)]
pub struct ChatTemplateValue(
    #[serde(with = "either::serde_untagged")] pub Either<String, Vec<HashMap<String, String>>>,
);

#[derive(Debug, inference_json::FromJson, Serialize, Default)]
/// Template for chat models including bos/eos/unk as well as the chat template.
pub struct ChatTemplate {
    add_bos_token: Option<bool>,
    add_eos_token: Option<bool>,
    added_tokens_decoder: Option<HashMap<String, AddedTokensDecoder>>,
    additional_special_tokens: Option<Vec<String>>,
    pub bos_token: Option<BeginEndUnkPadTok>,

    /// Jinja format [chat templating] for chat completion.
    ///
    /// [chat templating]: https://huggingface.co/docs/transformers/chat_templating
    pub chat_template: Option<ChatTemplateValue>,
    clean_up_tokenization_spaces: Option<bool>,
    device_map: Option<String>,
    pub eos_token: Option<BeginEndUnkPadTok>,
    legacy: Option<bool>,
    model_max_length: Option<f64>,
    pub pad_token: Option<BeginEndUnkPadTok>,
    sp_model_kwargs: Option<HashMap<String, String>>,
    spaces_between_special_tokens: Option<bool>,
    tokenizer_class: Option<String>,
    truncation_size: Option<String>,
    pub unk_token: Option<BeginEndUnkPadTok>,
    use_default_system_prompt: Option<bool>,
}

impl ChatTemplate {
    pub fn has_chat_template(&self) -> bool {
        self.chat_template.is_some()
    }

    pub fn get_template_contents(&self) -> Vec<String> {
        match self.chat_template.as_ref() {
            Some(t) => match &t.0 {
                Either::Left(s) => vec![s.clone()],
                Either::Right(vec) => vec.iter().flat_map(|m| m.values().cloned()).collect(),
            },
            None => vec![],
        }
    }

    /// Check if this chat template uses OpenAI Harmony format.
    pub fn is_harmony_format(&self) -> bool {
        self.get_template_contents()
            .iter()
            .any(|t| crate::reasoning_parsers::harmony::is_harmony_template(t))
    }

    /// Whether a request's tools reach the prompt. True without a template, whose prompt the model's processor writes.
    pub fn takes_tools(&self) -> bool {
        let templates = self.get_template_contents();
        let names_tools = Regex::new(r"\btools\b").expect("a valid pattern");
        templates.is_empty() || templates.iter().any(|text| names_tools.is_match(text))
    }

    pub fn tool_call_format(&self) -> Option<ToolCallFormat> {
        self.get_template_contents()
            .iter()
            .find_map(|template| template_tool_call_format(template))
    }

    /// Check if this chat template uses `<think>...</think>` tags for reasoning.
    ///
    /// This is mutually exclusive with Harmony format - if the template uses
    /// Harmony format, this returns false even if think tags are present.
    pub fn uses_think_tags(&self) -> bool {
        // Don't enable if Harmony format is detected (mutual exclusivity)
        if self.is_harmony_format() {
            return false;
        }

        self.get_template_contents()
            .iter()
            .any(|t| crate::reasoning_parsers::tag_based::is_think_tag_template(t))
    }

    /// Check if the template uses Gemma 4 channel-based reasoning tags.
    pub fn uses_seed_think_tags(&self) -> bool {
        self.get_template_contents()
            .iter()
            .any(|t| crate::reasoning_parsers::tag_based::is_seed_think_template(t))
    }

    pub fn uses_apertus_inner_tags(&self) -> bool {
        self.get_template_contents()
            .iter()
            .any(|t| crate::reasoning_parsers::tag_based::is_apertus_inner_template(t))
    }

    pub fn uses_mistral_think_tags(&self) -> bool {
        self.get_template_contents()
            .iter()
            .any(|t| crate::reasoning_parsers::tag_based::is_mistral_think_template(t))
    }

    pub fn uses_ifm_think_tags(&self) -> bool {
        self.get_template_contents()
            .iter()
            .any(|t| crate::reasoning_parsers::tag_based::is_ifm_think_template(t))
    }

    pub fn uses_inkling_blocks(&self) -> bool {
        self.get_template_contents()
            .iter()
            .any(|t| crate::reasoning_parsers::tag_based::is_inkling_template(t))
    }

    pub fn uses_channel_tags(&self) -> bool {
        self.get_template_contents()
            .iter()
            .any(|t| crate::reasoning_parsers::tag_based::is_channel_tag_template(t))
    }

    pub fn uses_gemma_turns(&self) -> bool {
        self.get_template_contents()
            .iter()
            .any(|t| crate::reasoning_parsers::tag_based::is_gemma_turn_template(t))
    }

    pub fn uses_kimi_vl_turns(&self) -> bool {
        self.get_template_contents()
            .iter()
            .any(|t| crate::reasoning_parsers::tag_based::is_kimi_vl_template(t))
    }

    pub fn eos_tok(&self) -> Option<String> {
        match self.eos_token.as_ref()?.0 {
            Either::Left(ref lit) => Some(lit.clone()),
            Either::Right(ref added) => Some(added.content.clone()),
        }
    }

    pub fn bos_tok(&self) -> Option<String> {
        match self.bos_token.as_ref()?.0 {
            Either::Left(ref lit) => Some(lit.clone()),
            Either::Right(ref added) => Some(added.content.clone()),
        }
    }

    pub fn unk_tok(&self) -> Option<String> {
        match self.unk_token.as_ref()?.0 {
            Either::Left(ref lit) => Some(lit.clone()),
            Either::Right(ref added) => Some(added.content.clone()),
        }
    }
}

fn sorted_keys(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(object) => {
            let mut entries = object.into_iter().collect::<Vec<_>>();
            entries.sort_by(|a, b| unmark(&a.0).cmp(&unmark(&b.0)));
            entries
                .into_iter()
                .map(|(key, value)| (key, sorted_keys(value)))
                .collect()
        }
        serde_json::Value::Array(items) => items.into_iter().map(sorted_keys).collect(),
        value => value,
    }
}

// Jinja2 takes an undefined value for an empty one
fn items_filter(value: Value) -> Result<Value, Error> {
    if value.is_undefined() {
        return Ok(Value::from(Vec::<Value>::new()));
    }
    filters::items(&value)
}

fn length_filter(value: Value) -> Result<usize, Error> {
    if value.is_undefined() {
        return Ok(0);
    }
    filters::length(&value)
}

pub(crate) fn tojson(value: Value, kwargs: Kwargs) -> Result<Value, Error> {
    let value = if kwargs.get::<Option<bool>>("sort_keys")? == Some(true) {
        let json = serde_json::to_value(&value).map_err(|err| {
            Error::new(ErrorKind::BadSerialization, "cannot serialize to JSON").with_source(err)
        })?;
        Value::from_serialize(sorted_keys(json))
    } else {
        value
    };
    let mut json = Vec::new();
    let formatter = PythonFormatter::from_kwargs(&kwargs)?;
    value
        .serialize(&mut serde_json::Serializer::with_formatter(
            &mut json, formatter,
        ))
        .map_err(|err| {
            Error::new(ErrorKind::BadSerialization, "cannot serialize to JSON").with_source(err)
        })?;
    // HF's tojson does not HTML-escape, so neither can we without changing the prompt
    String::from_utf8(json)
        .map(Value::from_safe_string)
        .map_err(|err| {
            Error::new(ErrorKind::BadSerialization, "cannot serialize to JSON").with_source(err)
        })
}

/// Turns Gemma 4's thinking on at the start of the system prompt, where its users are told to write it.
const GEMMA_THINK: &str = "<|think|>";

/// Where the system prompt that `messages` begin with opens with [`GEMMA_THINK`].
fn typed_gemma_think(messages: &[IndexMap<String, MessageContent>]) -> Option<Range<usize>> {
    let first = messages.first()?;
    let Either::Left(role) = first.get("role")? else {
        return None;
    };
    let text = match first.get("content")? {
        Either::Left(text) => text.as_str(),
        Either::Right(rows) => rows.iter().find_map(|row| row.get("text")?.as_str())?,
    };
    let start = text.len() - text.trim_start().len();
    let opens =
        matches!(role.as_str(), "system" | "developer") && text[start..].starts_with(GEMMA_THINK);
    opens.then(|| start..start + GEMMA_THINK.len())
}

/// Check if a chat template uses Gemma 4 tool call tokens.
fn is_gemma4_tool_template(template: &str) -> bool {
    template.contains("<|tool_call>") && template.contains("<tool_call|>")
}

fn is_liquid_tool_template(template: &str) -> bool {
    template.contains("<|tool_call_start|>") && template.contains("<|tool_call_end|>")
}

fn is_atem_tool_template(template: &str) -> bool {
    template.contains("<atem:function_calls>") && template.contains("<atem:invoke")
}

/// Whether the template walks tool call arguments as key/value pairs.
///
/// OpenAI sends `arguments` as a JSON string while templates are authored against the map that
/// transformers passes, so those templates fail on the string unless it is parsed first.
fn iterates_tool_call_arguments(template: &str) -> bool {
    let compact = template
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>();
    compact.contains("arguments|items") || compact.contains("arguments.items()")
}

/// K2 Horizon's template refuses an assistant message without reasoning, which clients may leave out.
fn add_missing_reasoning(messages: &mut [IndexMap<String, MessageContent>]) {
    for message in messages {
        let answers =
            matches!(message.get("role"), Some(Either::Left(role)) if role == "assistant");
        if answers
            && !IFM_REASONING_FIELDS
                .iter()
                .any(|field| message.contains_key(*field))
        {
            message.insert(
                IFM_REASONING_FIELDS[0].to_string(),
                Either::Left(String::new()),
            );
        }
    }
}

/// The first of [`REASONING_FIELDS`] that `template` reads from a message; a content part's `thinking` is none of them.
fn reasoning_field(template: &str) -> Option<&'static str> {
    let fields = REASONING_FIELDS.join("|");
    let read = Regex::new(&format!(
        r#"\b(?:m|msg|message)(?:\.({fields})\b|(?:\[|\.get\()\s*['"]({fields})['"])"#
    ))
    .unwrap();
    let read = read
        .captures_iter(template)
        .filter_map(|field| field.get(1).or(field.get(2)))
        .map(|field| field.as_str())
        .collect::<Vec<_>>();
    REASONING_FIELDS
        .into_iter()
        .find(|field| read.contains(field))
}

/// Gives earlier turns' reasoning under the name `template` reads, or as a content part where it reads only those.
fn name_reasoning(template: &str, messages: &mut [IndexMap<String, MessageContent>]) {
    let reasons = |message: &IndexMap<String, MessageContent>| matches!(message.get(REASONING_FIELDS[0]), Some(Either::Left(text)) if !text.is_empty());
    if !messages.iter().any(reasons) {
        return;
    }
    let source = Regex::new(r"(?s)\{#.*?#\}")
        .unwrap()
        .replace_all(template, "");
    let field = reasoning_field(&source);
    let as_part = Regex::new(r#"==\s*['"]thinking['"]"#)
        .unwrap()
        .is_match(&source);
    if field == Some(REASONING_FIELDS[0]) || (field.is_none() && !as_part) {
        return;
    }
    let harmony = crate::reasoning_parsers::harmony::is_harmony_template(template);
    for message in messages {
        let Some(Either::Left(reasoning)) = message.get(REASONING_FIELDS[0]) else {
            continue;
        };
        let content = match message.get("content") {
            Some(Either::Left(text)) => text.as_str(),
            _ => "",
        };
        // harmony templates raise on a call with both, and a client may send its reasoning in the content as well
        let refused = harmony && !content.is_empty() && message.contains_key("tool_calls");
        if reasoning.is_empty() || refused || content.contains(THINK_END) {
            continue;
        }
        let reasoning = reasoning.clone();
        if let Some(field) = field {
            if !message.contains_key(field) {
                message.insert(field.to_string(), Either::Left(reasoning));
            }
            continue;
        }
        let part = |kind: &str, text: &str| {
            IndexMap::from([
                ("type".to_string(), serde_json::Value::from(kind)),
                (kind.to_string(), serde_json::Value::from(text)),
            ])
        };
        let mut parts = vec![part("thinking", &reasoning)];
        match message.get("content") {
            Some(Either::Right(rows)) => parts.extend(rows.iter().cloned()),
            Some(Either::Left(text)) if !text.is_empty() => parts.push(part("text", text)),
            _ => {}
        }
        message.insert("content".to_string(), Either::Right(parts));
    }
}

fn normalize_minijinja_compatibility(template: &str) -> String {
    template
        .replace(
            "namespace(name=tcid if tcid else '')",
            "namespace(name=(tcid if tcid else ''))",
        )
        .replace(".content.0", ".content[0]")
}

const INKLING_NO_EFFORT: &str = "none";
const INKLING_TEXT_REPLY: &str = "<|message_model|><|content_text|>";
// Muse Glimmer's least effort (its template has no off and raises on unknown levels)
const ATEM_LEAST_EFFORT: &str = "low";
// K2 Horizon's three efforts (its template has no off either, and raises on other levels)
const IFM_REASONING_FIELDS: [&str; 5] = [
    "reasoning_content",
    "reasoning",
    "think",
    "think_fast",
    "think_faster",
];
// what templates call an earlier turn's reasoning: ours first, then the only name some read
const REASONING_FIELDS: [&str; 6] = [
    "reasoning_content",
    "reasoning",
    "thinking",
    "thoughts",
    "thought",
    "tool_plan",
];
const THINK_END: &str = "</think>";
const IFM_LEAST_EFFORT: &str = "low";
// what templates that name no effort call it
const NO_EFFORT_NAMES: [&str; 3] = ["off", "none", "no_think"];
// what templates call their `thinking_mode` on and off
const THINKING_MODES: [&str; 2] = ["enabled", "thinking"];
const NO_THINKING_MODES: [&str; 2] = ["disabled", "chat"];
const EFFORTS: [ReasoningEffort; 5] = [
    ReasoningEffort::Low,
    ReasoningEffort::Medium,
    ReasoningEffort::High,
    ReasoningEffort::XHigh,
    ReasoningEffort::Max,
];
/// What a Muse Glimmer prompt ends with when the reply must open as the user's message, so it cannot think first.
pub const ATEM_USER_REPLY: &str = " to=user<|message|>";
const ATEM_GENERATION_PROMPT: &str = "<|start|>assistant";
const ATEM_EFFORT_MARKER: &str = "Reasoning strength";

pub(crate) fn template_tool_call_format(template: &str) -> Option<ToolCallFormat> {
    if is_atem_tool_template(template) {
        Some(ToolCallFormat::Atem)
    } else if crate::reasoning_parsers::harmony::is_harmony_template(template) {
        Some(ToolCallFormat::Harmony)
    } else if template.contains("<|open|>") && template.contains("<|sep|>") {
        Some(ToolCallFormat::KimiK3)
    } else if template.contains("DSML") && template.contains("function_calls>") {
        Some(ToolCallFormat::DeepSeekV32)
    } else if template.contains("DSML") && template.contains("tool_calls>") {
        Some(ToolCallFormat::DeepSeekV4)
    } else if template.contains("DSML") && template.contains(" calls>") {
        Some(ToolCallFormat::DeepSeekV41)
    } else if template.contains("]<]minimax[>[") {
        Some(ToolCallFormat::MiniMaxM3)
    } else if template.contains("<minimax:tool_call>") {
        Some(ToolCallFormat::MiniMaxM2)
    } else if template.contains("<beginning_of_sentence>") && template.contains("<tool_calls>") {
        Some(ToolCallFormat::MiniMaxM1)
    } else if template.contains("<|START_TEXT|>") {
        Some(ToolCallFormat::Command4)
    } else if [
        "<|START_RESPONSE|>",
        "<|START_ACTION|>",
        "<|START_THINKING|>",
    ]
    .iter()
    .any(|marker| template.contains(marker))
    {
        Some(ToolCallFormat::Command3)
    } else if template.contains("<ifm|tool_calls>") {
        Some(ToolCallFormat::K2Horizon)
    } else if template.contains("function_setting=functions") {
        Some(ToolCallFormat::MiniMaxText01)
    } else if template.contains("<|content_invoke_tool_json|>") {
        Some(ToolCallFormat::Inkling)
    } else if is_gemma4_tool_template(template) {
        Some(ToolCallFormat::Gemma4)
    } else if is_liquid_tool_template(template) {
        Some(ToolCallFormat::Liquid)
    } else if template.contains("<|python_tag|>") {
        Some(ToolCallFormat::Llama)
    } else if template.contains("[TOOL_CALLS]") && template.contains("[ARGS]") {
        Some(ToolCallFormat::MistralArgs)
    } else if template.contains("[TOOL_CALLS]") {
        Some(ToolCallFormat::MistralNemo)
    } else if template.contains("<tool_calls>") && template.contains("</tool_calls>") {
        Some(ToolCallFormat::Hunyuan)
    } else if template.contains("<|tools_prefix|>") && template.contains("<|tools_suffix|>") {
        Some(ToolCallFormat::Apertus)
    } else if template.contains("<｜tool▁call▁begin｜>") {
        Some(ToolCallFormat::DeepSeek)
    } else if template.contains(SEED_TOOL_CALL_OPEN) && template.contains(SEED_TOOL_CALL_CLOSE) {
        Some(ToolCallFormat::Seed)
    } else if has_aion_calls(template) {
        Some(ToolCallFormat::Aion)
    } else if template.contains("</tool_call>") && has_bare_values(template) {
        Some(ToolCallFormat::MiMo)
    } else if template.contains("<tool_call>") && template.contains("</tool_call>") {
        Some(ToolCallFormat::Qwen)
    } else {
        None
    }
}

fn parse_tool_call_arguments(messages: &mut [IndexMap<String, MessageContent>]) {
    for message in messages.iter_mut() {
        let is_assistant = message
            .get("role")
            .and_then(|v| match v {
                Either::Left(s) => Some(s.as_str()),
                _ => None,
            })
            .is_some_and(|r| r == "assistant");
        if !is_assistant {
            continue;
        }

        let Some(Either::Right(tool_calls)) = message.get_mut("tool_calls") else {
            continue;
        };
        for tc in tool_calls.iter_mut() {
            // tool_calls[i].function.arguments
            let Some(serde_json::Value::Object(func)) = tc.get_mut("function") else {
                continue;
            };
            if let Some(serde_json::Value::String(json_str)) = func.get("arguments")
                && let Ok(parsed) = serde_json::from_str::<serde_json::Value>(json_str)
                && parsed.is_object()
            {
                func.insert("arguments".to_string(), parsed);
            }
        }
    }
}

/// Stands for a user's text when a template is tried on both forms of `content`.
const CONTENT_PROBE: &str = "content-probe";

/// Whether the template loses or fails on a string `content` and renders the same text given as a list of parts, like
/// MiniMax-M1's `message['content'][0]['text']`. A template that renders strings gets them unchanged.
fn reads_only_content_parts(source: &str, template: &minijinja::Template) -> bool {
    if !["['text']", "[\"text\"]", ".text"]
        .iter()
        .any(|read| source.contains(read))
    {
        return false;
    }
    let renders = |content: Value| {
        template
            .render(context! {
                messages => vec![context! { role => "user", content => content }],
                add_generation_prompt => false,
                bos_token => "",
                eos_token => "",
                unk_token => "",
            })
            .is_ok_and(|rendered| rendered.contains(CONTENT_PROBE))
    };
    !renders(Value::from(CONTENT_PROBE))
        && renders(Value::from(vec![
            context! { type => "text", text => CONTENT_PROBE },
        ]))
}

/// Gives each string `content` as one text part; a tool result's part also names its tool, which MiniMax-M1 reads there.
fn string_content_to_parts(messages: &mut [IndexMap<String, MessageContent>]) {
    let mut tools_by_call = std::collections::HashMap::new();
    for message in messages {
        if let Some(Either::Right(calls)) = message.get("tool_calls") {
            for call in calls {
                let id = call.get("id").and_then(serde_json::Value::as_str);
                let name = call
                    .get("function")
                    .and_then(|function| function.get("name"));
                if let (Some(id), Some(name)) = (id, name) {
                    tools_by_call.insert(id.to_string(), name.clone());
                }
            }
        }
        let Some(Either::Left(text)) = message.get("content") else {
            continue;
        };
        let mut part = IndexMap::from([
            ("type".to_string(), serde_json::Value::from("text")),
            ("text".to_string(), serde_json::Value::from(text.as_str())),
        ]);
        let string = |key: &str| message.get(key).and_then(|value| value.as_ref().left());
        if string("role").is_some_and(|role| role == "tool") {
            let name = string("name")
                .map(|name| serde_json::Value::from(name.as_str()))
                .or_else(|| tools_by_call.get(string("tool_call_id")?).cloned());
            part.extend(name.map(|name| ("name".to_string(), name)));
        }
        message.insert("content".to_string(), Either::Right(vec![part]));
    }
}

/// What a template names to get each call's arguments as [`argument_literals`] beside the parsed ones.
const ARGUMENT_LITERALS: &str = "argument_literals";
const JSON_WHITESPACE: [char; 4] = [' ', '\t', '\n', '\r'];

/// The key, JSON type and text of each argument in a call's JSON object: a string's own text, any other value as the
/// client spelled it. Like Kimi K3's encoder this ignores what follows the object and is `None` for any other text.
fn argument_literals(arguments: &str) -> Option<Vec<serde_json::Value>> {
    fn leading_value(text: &str) -> Option<(serde_json::Value, &str, &str)> {
        let mut values = serde_json::Deserializer::from_str(text).into_iter();
        let value = values.next()?.ok()?;
        let (literal, rest) = text.split_at(values.byte_offset());
        Some((value, literal, rest.trim_start_matches(JSON_WHITESPACE)))
    }

    let mut literals = Vec::new();
    if arguments.is_empty() {
        return Some(literals);
    }
    let mut rest = arguments
        .trim_start_matches(JSON_WHITESPACE)
        .strip_prefix('{')?
        .trim_start_matches(JSON_WHITESPACE);
    if rest.starts_with('}') {
        return Some(literals);
    }
    loop {
        let (key, _, after_key) = leading_value(rest)?;
        let value_start = after_key
            .strip_prefix(':')?
            .trim_start_matches(JSON_WHITESPACE);
        let (value, literal, after_value) = leading_value(value_start)?;
        let kind = match &value {
            serde_json::Value::Null => "null",
            serde_json::Value::Bool(_) => "boolean",
            serde_json::Value::Number(_) => "number",
            serde_json::Value::String(_) => "string",
            serde_json::Value::Array(_) => "array",
            serde_json::Value::Object(_) => "object",
        };
        literals.push(serde_json::json!({
            "key": key.as_str()?,
            "type": kind,
            "text": value.as_str().unwrap_or(literal),
        }));
        if after_value.starts_with('}') {
            return Some(literals);
        }
        rest = after_value
            .strip_prefix(',')?
            .trim_start_matches(JSON_WHITESPACE);
    }
}

fn add_argument_literals(messages: &mut [IndexMap<String, MessageContent>]) {
    for message in messages {
        let Some(Either::Right(tool_calls)) = message.get_mut("tool_calls") else {
            continue;
        };
        for call in tool_calls {
            let Some(serde_json::Value::Object(function)) = call.get_mut("function") else {
                continue;
            };
            let literals = function
                .get("arguments")
                .and_then(serde_json::Value::as_str)
                .and_then(argument_literals);
            if let Some(literals) = literals {
                function.insert(ARGUMENT_LITERALS.to_string(), literals.into());
            }
        }
    }
}

fn clear_assistant_tool_call_content(messages: &mut [IndexMap<String, MessageContent>]) {
    for message in messages.iter_mut() {
        let is_assistant = message
            .get("role")
            .and_then(|v| match v {
                Either::Left(s) => Some(s.as_str()),
                _ => None,
            })
            .is_some_and(|r| r == "assistant");
        if is_assistant && message.contains_key("tool_calls") {
            message.insert("content".to_string(), Either::Left(String::new()));
        }
    }
}

/// Pre-process messages for Gemma 4 tool templates.
///
/// The Gemma 4 chat template expects `tool_responses` as a field on a
/// **user** message, but the OpenAI API sends `role: "tool"` as separate
/// messages. This function replaces consecutive `role: "tool"` messages
/// with a single `role: "user"` message carrying the `tool_responses`
/// field, matching the format used by the reference implementations
/// (llama.cpp `convert_tool_responses_gemma4`, HF transformers).
///
/// Additionally, when the preceding assistant message has structured
/// `tool_calls`, its raw-JSON `content` is cleared so the template only
/// renders the `<|tool_call>` tags.
fn preprocess_gemma4_tool_messages(messages: &mut Vec<IndexMap<String, MessageContent>>) {
    let mut result: Vec<IndexMap<String, MessageContent>> = Vec::with_capacity(messages.len());
    let mut i = 0;

    while i < messages.len() {
        let is_tool = messages[i]
            .get("role")
            .and_then(|v| match v {
                Either::Left(s) => Some(s.as_str()),
                _ => None,
            })
            .is_some_and(|r| r == "tool");

        if !is_tool {
            let mut msg = std::mem::take(&mut messages[i]);

            // When an assistant message has structured tool_calls, clear the
            // raw-JSON content so the template only renders <|tool_call> tags.
            let is_assistant = msg
                .get("role")
                .and_then(|v| match v {
                    Either::Left(s) => Some(s.as_str()),
                    _ => None,
                })
                .is_some_and(|r| r == "assistant");
            if is_assistant && (msg.contains_key("tool_calls") || !msg.contains_key("content")) {
                msg.insert("content".to_string(), Either::Left(String::new()));
            }

            result.push(msg);
            i += 1;
            continue;
        }

        // Collect consecutive tool messages into a single tool_responses list.
        let mut tool_responses: Vec<IndexMap<String, serde_json::Value>> = Vec::new();
        let mut media_parts: Vec<IndexMap<String, serde_json::Value>> = Vec::new();
        while i < messages.len() {
            let is_tool = messages[i]
                .get("role")
                .and_then(|v| match v {
                    Either::Left(s) => Some(s.as_str()),
                    _ => None,
                })
                .is_some_and(|r| r == "tool");
            if !is_tool {
                break;
            }

            let tool_msg = &messages[i];

            let name = tool_msg
                .get("name")
                .and_then(|v| match v {
                    Either::Left(s) => Some(s.clone()),
                    _ => None,
                })
                .unwrap_or_else(|| "unknown".to_string());

            let content = match tool_msg.get("content") {
                Some(Either::Left(s)) => s.clone(),
                Some(Either::Right(parts)) => {
                    let mut text = String::new();
                    for part in parts {
                        match part.get("type").and_then(|v| v.as_str()) {
                            Some("text") => {
                                if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                                    text.push_str(t);
                                }
                            }
                            Some("image") | Some("audio") | Some("video") => {
                                media_parts.push(part.clone());
                            }
                            _ => {}
                        }
                    }
                    text
                }
                _ => String::new(),
            };

            let response_value: serde_json::Value =
                serde_json::from_str(&content).unwrap_or(serde_json::Value::String(content));

            let mut entry = IndexMap::new();
            entry.insert("name".to_string(), serde_json::Value::String(name));
            entry.insert("response".to_string(), response_value);
            tool_responses.push(entry);

            i += 1;
        }

        // Create a user message with the collected tool_responses.
        let mut user_msg: IndexMap<String, MessageContent> = IndexMap::new();
        user_msg.insert("role".to_string(), Either::Left("user".to_string()));
        user_msg.insert("tool_responses".to_string(), Either::Right(tool_responses));
        if !media_parts.is_empty() {
            user_msg.insert("content".to_string(), Either::Right(media_parts));
        }
        result.push(user_msg);
    }

    *messages = result;
}

/// pycompat's Python methods, plus `str.index` / `str.rindex`, which it lacks (Granite 4 Vision's template uses
/// `index`), and `dict.get` with a default (Falcon-H1R's). Like its `find`, the indexes are byte offsets.
pub(crate) fn python_method(
    state: &minijinja::State,
    value: &Value,
    method: &str,
    args: &[Value],
) -> std::result::Result<Value, Error> {
    if let (Some(text), "index" | "rindex") = (value.as_str(), method) {
        let (needle,): (&str,) = minijinja::value::from_args(args)?;
        let found = match method {
            "index" => text.find(needle),
            _ => text.rfind(needle),
        };
        return found
            .map(|offset| Value::from(offset as i64))
            .ok_or_else(|| Error::new(ErrorKind::InvalidOperation, "substring not found"));
    }
    if let (Some(map), "get", [key, default]) = (value.as_object(), method, args) {
        return Ok(map.get_value(key).unwrap_or_else(|| default.clone()));
    }
    minijinja_contrib::pycompat::unknown_method_callback(state, value, method, args)
}

// https://github.com/huggingface/transformers/blob/76a33a10923ccc1074917f6b6a1e719e626b7dc9/src/transformers/tokenization_utils_base.py#L1842
const WHITESPACE: WhitespaceConfig = WhitespaceConfig {
    keep_trailing_newline: false,
    lstrip_blocks: true,
    trim_blocks: true,
};

fn template_environment(now: chrono::DateTime<chrono::Local>) -> Environment<'static> {
    let mut env = Environment::new();
    // enable python methods such as .strip()
    env.set_unknown_method_callback(python_method);
    env.set_lstrip_blocks(WHITESPACE.lstrip_blocks);
    env.set_trim_blocks(WHITESPACE.trim_blocks);
    env.add_function("raise_exception", raise_exception);
    env.set_formatter(python_formatter);
    env.add_filter("string", python_string);
    env.add_filter("trim", |value: Value, chars: Option<Cow<'_, str>>| {
        filters::trim(python_text(&value), chars)
    });
    env.add_filter("items", items_filter);
    for name in ["length", "count"] {
        env.add_filter(name, length_filter);
    }
    env.add_filter("tojson", tojson);
    env.add_filter("capitalize", capitalize_filter);
    env.add_filter("default", default_filter);
    env.add_filter("d", default_filter);
    env.add_function("strftime_now", move |fmt: String| {
        now.format(&fmt).to_string()
    });
    env
}

/// Who wrote the characters of a [`RenderedPrompt`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptOrigin {
    /// The byte ranges that came from messages and tools, in order; the template wrote the rest.
    Ranges(Vec<Range<usize>>),
    /// The template does something with its text that hides where it goes: all the texts it was given.
    Texts(Vec<String>),
}

/// A conversation as its chat template writes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedPrompt {
    pub text: String,
    pub origin: PromptOrigin,
    /// Byte positions at which the template asks for the text on both sides to be tokenized apart.
    pub breaks: Vec<usize>,
}

/// The template's inputs that are the same in both renders.
struct TemplateInputs {
    messages: Vec<IndexMap<String, MessageContent>>,
    engine_texts: Vec<Vec<Range<usize>>>,
    tools: Vec<serde_json::Value>,
    shared: Value,
}

impl TemplateInputs {
    fn context(&self, messages: Value, tools: Value) -> Value {
        let shared = self.shared.clone();
        if self.tools.is_empty() {
            context! { messages => messages, ..shared }
        } else {
            // SmolLM3 reads `xml_tools`
            context! { messages => messages, xml_tools => tools, tools => tools, ..shared }
        }
    }

    /// `None` when the marked render is not the plain one with some characters moved.
    fn text_ranges(
        &self,
        source: &str,
        rendered: &str,
        now: chrono::DateTime<chrono::Local>,
    ) -> Result<Option<Vec<Range<usize>>>, Error> {
        let mut env = template_environment(now);
        read_marked_text(&mut env);
        let marked_source = for_marked_text(source, WHITESPACE)?;
        let messages = self
            .messages
            .iter()
            .zip(&self.engine_texts)
            .map(|(message, engine)| {
                marked_message(message, engine, |role| is_template_role(role, source))
            })
            .collect::<Value>();
        let tools = self.tools.iter().map(marked_tool).collect::<Value>();
        let marked = env.render_str(&marked_source, self.context(messages, tools))?;
        Ok(text_ranges(rendered, &marked))
    }

    fn texts(&self) -> Vec<String> {
        let mut found = Vec::new();
        for value in self.messages.iter().flat_map(|message| message.values()) {
            match value {
                Either::Left(text) => found.push(text.clone()),
                Either::Right(rows) => rows
                    .iter()
                    .flat_map(|row| row.values())
                    .for_each(|value| collect_strings(value, &mut found)),
            }
        }
        self.tools
            .iter()
            .for_each(|tool| collect_strings(tool, &mut found));
        found
    }
}

fn quotes(template: &str, name: &str) -> bool {
    ['\'', '"']
        .iter()
        .any(|quote| template.contains(&format!("{quote}{name}{quote}")))
}

fn first_quoted(template: &str, names: &[&'static str]) -> Option<&'static str> {
    names.iter().copied().find(|name| quotes(template, name))
}

/// The names to try `effort` under, best first: its own, then the nearest others, the higher of two as near. Only those
/// `template` quotes count where it quotes several (one alone is a default); a template may still raise on some.
fn effort_names(template: &str, effort: ReasoningEffort) -> Vec<&'static str> {
    let quotes = |name: &str| quotes(template, name);
    if effort.is_off() {
        return vec![first_quoted(template, &NO_EFFORT_NAMES).unwrap_or(effort.as_str())];
    }
    // a template that takes any name says nothing of `max`, and more models are trained on `xhigh`
    let effort = match effort {
        ReasoningEffort::Max if !quotes(effort.as_str()) => ReasoningEffort::XHigh,
        effort => effort,
    };
    let wanted = EFFORTS
        .iter()
        .position(|&other| other == effort)
        .unwrap_or_default();
    let mut efforts = EFFORTS.iter().enumerate().collect::<Vec<_>>();
    if efforts.iter().filter(|(_, e)| quotes(e.as_str())).count() > 1 {
        efforts.retain(|(_, e)| quotes(e.as_str()));
    }
    efforts.sort_by_key(|&(level, _)| (level.abs_diff(wanted), std::cmp::Reverse(level)));
    efforts.into_iter().map(|(_, e)| e.as_str()).collect()
}

/// The prompt text alone, as [`render_chat_template`] gives it.
#[allow(clippy::too_many_arguments)]
pub fn apply_chat_template_to(
    messages: Vec<IndexMap<String, MessageContent>>,
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<ReasoningEffort>,
    template: &ChatTemplateValue,
    bos_tok: Option<String>,
    eos_tok: Option<String>,
    unk_tok: Option<String>,
    tools: Vec<Tool>,
) -> Result<String> {
    render_chat_template(
        messages,
        add_generation_prompt,
        enable_thinking,
        reasoning_effort,
        template,
        bos_tok,
        eos_tok,
        unk_tok,
        tools,
    )
    .map(|prompt| prompt.text)
}

/// Renders a conversation, and says which of the prompt is its text and which the template wrote.
#[allow(clippy::too_many_arguments)]
pub fn render_chat_template(
    mut messages: Vec<IndexMap<String, MessageContent>>,
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<ReasoningEffort>,
    template: &ChatTemplateValue,
    bos_tok: Option<String>,
    eos_tok: Option<String>,
    unk_tok: Option<String>,
    tools: Vec<Tool>,
) -> Result<RenderedPrompt> {
    // Resolve template string early so we can check for Gemma 4 format
    let resolved_template = match &template.0 {
        Either::Left(x) => x.clone(),
        Either::Right(map) => {
            let has_tool_use = map.iter().any(|t| {
                t.get("name").is_some_and(|name| name == "tool_use") || t.contains_key("tool_use")
            });
            let must_use_tool_template = !tools.is_empty();

            if must_use_tool_template && !has_tool_use {
                return Err(ChatTemplateRequestError(
                    "Tools were provided but this chat template does not handle tool usage"
                        .to_string(),
                )
                .into());
            }

            let mut found_template = None;
            for t in map {
                let name = t.get("name");
                if let Some(name) = name {
                    found_template = Some(t["template"].clone());
                    #[allow(clippy::if_same_then_else)]
                    if name == "tool_use" && !tools.is_empty() {
                        break;
                    } else if name == "default" && !must_use_tool_template {
                        break;
                    }
                } else if t.contains_key("tool_use") && !tools.is_empty() {
                    found_template = Some(t["tool_use"].clone());
                    break;
                } else if t.contains_key("default") && !must_use_tool_template {
                    found_template = Some(t["default"].clone());
                    break;
                }
            }

            found_template.ok_or_else(|| anyhow::anyhow!("Chat template does not contain a `tool_use` or `default` key. Please ensure it contains at least a `default` key, although `tool_use` should be specified for using tools."))?
        }
    };

    let is_gemma4_template = is_gemma4_tool_template(&resolved_template);
    let is_liquid_template = is_liquid_tool_template(&resolved_template);

    if resolved_template.contains(ARGUMENT_LITERALS) {
        add_argument_literals(&mut messages);
    }
    if crate::reasoning_parsers::tag_based::is_ifm_think_template(&resolved_template) {
        add_missing_reasoning(&mut messages);
    }
    name_reasoning(&resolved_template, &mut messages);
    // HF templates expect tool_calls[].function.arguments as a mapping, not the OpenAI wire string
    parse_tool_call_arguments(&mut messages);
    if is_gemma4_template {
        preprocess_gemma4_tool_messages(&mut messages);
    } else if is_liquid_template {
        clear_assistant_tool_call_content(&mut messages);
    } else if iterates_tool_call_arguments(&resolved_template) {
        parse_tool_call_arguments(&mut messages);
    }

    // Use the already-resolved template string
    let mut template = normalize_minijinja_compatibility(&resolved_template);
    template = template.replace("[::-1]", "|reverse");
    // Convert Python-style descending ranges `range(..., -1, -1)` to a forward
    // range followed by Jinja's `|reverse` filter so it works even when
    // negative-step ranges aren't supported.
    let re = Regex::new(r"range\((?P<expr>[^,]+),\s*-1,\s*-1\)").unwrap();
    template = re
        .replace_all(&template, |caps: &regex::Captures| {
            format!("range({})|reverse", &caps["expr"])
        })
        .into_owned();

    if template.contains("{{ meta }}") {
        // Fix for GLM4 models
        template = template.replace("{%- set meta = message.get(\"metadata\", \"\") %}", "");
        template = template.replace("{{ meta }}", "");
    }
    // transformers' training tags, as a block that keeps the lines around them as they are
    let generation_re = Regex::new(r"\{%(-?)\s*(end)?generation\s*(-?)%\}").unwrap();
    template = generation_re
        .replace_all(&template, |tag: &regex::Captures| {
            let block = tag.get(2).map_or("if true", |_| "endif");
            format!("{{%{} {block} {}%}}", &tag[1], &tag[3])
        })
        .into_owned();

    let now = chrono::Local::now();
    let mut env = template_environment(now);
    env.add_template("chat_template", &template)?;
    let tmpl = env.get_template("chat_template")?;

    if reads_only_content_parts(&resolved_template, &tmpl) {
        string_content_to_parts(&mut messages);
    }
    let mut engine_texts = messages
        .iter_mut()
        .map(take_engine_text)
        .collect::<Vec<_>>();
    if is_gemma4_template && let Some(think) = typed_gemma_think(&messages) {
        engine_texts[0].push(think);
    }
    // as transformers passes them: what the client wrote, in its order
    let mut tool_values = tools
        .iter()
        .map(serde_json::to_value)
        .collect::<Result<Vec<_>, _>>()?;
    if resolved_template.contains(TOKEN_BREAK_NAME) {
        for value in messages.iter_mut().flat_map(|message| message.values_mut()) {
            match value {
                Either::Left(text) => *text = text.replace(TOKEN_BREAK, "\u{fffd}"),
                Either::Right(rows) => rows
                    .iter_mut()
                    .flat_map(|row| row.values_mut())
                    .for_each(remove_breaks),
            }
        }
        tool_values.iter_mut().for_each(remove_breaks);
    }

    let reasoning_controls = resolve_reasoning_controls(enable_thinking, reasoning_effort)?;
    let thinking_off = reasoning_controls.enable_thinking == Some(false);
    let inkling = crate::reasoning_parsers::tag_based::is_inkling_template(&resolved_template);
    // Inkling reads only an effort, where off is `none`; unset it defaults to thinking
    let atem_effort =
        is_atem_tool_template(&resolved_template) && resolved_template.contains(ATEM_EFFORT_MARKER);
    let ifm = crate::reasoning_parsers::tag_based::is_ifm_think_template(&resolved_template);
    let has_toggle = tmpl.undeclared_variables(false).contains("enable_thinking");
    let efforts = if ifm && thinking_off {
        vec![Value::from(IFM_LEAST_EFFORT)]
    } else if inkling && thinking_off {
        vec![Value::from(INKLING_NO_EFFORT)]
    } else if atem_effort && thinking_off {
        vec![Value::from(ATEM_LEAST_EFFORT)]
    } else if let Some(effort) = reasoning_controls.reasoning_effort {
        let names = effort_names(&resolved_template, effort).into_iter();
        // a template that refuses every name for no effort still has its toggle
        let toggle_alone = (thinking_off && has_toggle).then_some(Value::UNDEFINED);
        names.map(Value::from).chain(toggle_alone).collect()
    } else if thinking_off
        && !has_toggle
        && let Some(name) = first_quoted(&resolved_template, &NO_EFFORT_NAMES)
    {
        vec![Value::from(name)]
    } else {
        vec![Value::UNDEFINED]
    };
    // a mode wins over the toggle where a template reads both
    let thinking_mode = match reasoning_controls.enable_thinking {
        Some(on) if !has_toggle => {
            let names = if on {
                THINKING_MODES
            } else {
                NO_THINKING_MODES
            };
            first_quoted(&resolved_template, &names).map_or(Value::UNDEFINED, Value::from)
        }
        _ => Value::UNDEFINED,
    };
    // Seed-OSS reads thinking off as a zero budget; left undefined, its template thinks without one
    let thinking_budget = if thinking_off {
        Value::from(NO_THINKING_BUDGET)
    } else {
        Value::UNDEFINED
    };

    // Detect builtin tools from the tools list
    // Known builtin tools for GPT-OSS/Harmony format: "browser", "python"
    // Known builtin tools for Llama 3.x: "wolfram_alpha", "web_search", "brave_search", "python", "code_interpreter"
    let builtin_tool_names = [
        "browser",
        "python",
        "code_interpreter",
        "web_search",
        "brave_search",
        "wolfram_alpha",
    ];
    let builtin_tools: Vec<&str> = tools
        .iter()
        .filter_map(|t| {
            let name = t.function.name.as_str();
            if builtin_tool_names.contains(&name) {
                Some(name)
            } else {
                None
            }
        })
        .collect();

    let is_gemma4 = is_gemma4_tool_template(&resolved_template);

    let plain_messages = messages.iter().map(plain_message).collect::<Value>();
    let plain_tools = tool_values.iter().map(plain_tool).collect::<Value>();
    let builtin_tools = if tool_values.is_empty() {
        Value::UNDEFINED
    } else {
        builtin_tools.into_iter().map(Value::from).collect()
    };
    let shared = context! {
        add_generation_prompt => add_generation_prompt,
        bos_token => bos_tok,
        eos_token => eos_tok,
        unk_token => unk_tok,
        builtin_tools => builtin_tools,
        // undefined where nobody asked, so the template's own default holds
        enable_thinking => reasoning_controls.enable_thinking.map_or(Value::UNDEFINED, Value::from),
        thinking => reasoning_controls.enable_thinking.map_or(Value::UNDEFINED, Value::from),
        thinking_mode => thinking_mode,
        thinking_budget => &thinking_budget,
        token_break => TOKEN_BREAK.to_string(),
    };
    let mut inputs = TemplateInputs {
        messages,
        engine_texts,
        tools: tool_values,
        shared: Value::UNDEFINED,
    };
    let mut prompt = None;
    for effort in efforts {
        inputs.shared = context! {
            reasoning_effort => &effort,
            reasoning_strength => &effort,
            ..shared.clone()
        };
        let render = tmpl.render(inputs.context(plain_messages.clone(), plain_tools.clone()));
        if render.is_ok() {
            prompt = Some(render);
            break;
        }
        // where no effort renders, the error is the requested one's
        prompt.get_or_insert(render);
    }
    let mut rendered = prompt.expect("at least one effort is tried")?;
    let ranges = match inputs.text_ranges(&template, &rendered, now) {
        Ok(ranges) => ranges,
        Err(error) => {
            tracing::debug!("cannot follow this chat template's text: {error:#}");
            None
        }
    };

    // Gemma 4 fix: when tool_responses are in a user turn (the correct
    // format), the template's generation-prompt logic skips `<|turn>model\n`
    // because it checks `prev_message_type != 'tool_response'`.  But the
    // training data ALWAYS has `<|turn>model\n` before the model generates.
    // Append it when the template left it out.
    if is_gemma4 && add_generation_prompt && rendered.ends_with("<tool_response|>") {
        rendered.push_str("<|turn>model\n");
    }
    // Inkling opens a thinking block even at effort 0, so a reply without thinking starts in its text block
    if inkling && add_generation_prompt && thinking_off {
        rendered.push_str(INKLING_TEXT_REPLY);
    }
    // with a tool to call only the level drops: forbidding its reasoning message makes Glimmer call tools needlessly
    if atem_effort
        && add_generation_prompt
        && thinking_off
        && inputs.tools.is_empty()
        && rendered.ends_with(ATEM_GENERATION_PROMPT)
    {
        rendered.push_str(ATEM_USER_REPLY);
    }

    let origin = match ranges {
        Some(ranges) => PromptOrigin::Ranges(ranges),
        None => PromptOrigin::Texts(inputs.texts()),
    };
    if !resolved_template.contains(TOKEN_BREAK_NAME) {
        return Ok(RenderedPrompt {
            text: rendered,
            origin,
            breaks: Vec::new(),
        });
    }
    Ok(without_token_breaks(&rendered, origin))
}

/// The name a template has [`TOKEN_BREAK`] under.
const TOKEN_BREAK_NAME: &str = "token_break";

fn without_token_breaks(rendered: &str, origin: PromptOrigin) -> RenderedPrompt {
    let marks = rendered
        .match_indices(TOKEN_BREAK)
        .map(|(at, _)| at)
        .collect::<Vec<_>>();
    let moved = |at: usize| at - marks.partition_point(|&mark| mark < at) * TOKEN_BREAK.len_utf8();
    let mut breaks = marks.iter().map(|&at| moved(at)).collect::<Vec<_>>();
    breaks.dedup();
    let origin = match origin {
        PromptOrigin::Ranges(ranges) => PromptOrigin::Ranges(
            ranges
                .iter()
                .map(|range| moved(range.start)..moved(range.end))
                .collect(),
        ),
        texts => texts,
    };
    RenderedPrompt {
        text: rendered.replace(TOKEN_BREAK, ""),
        origin,
        breaks,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use either::Either;
    use indexmap::IndexMap;
    use serde_json::Value;

    use super::{
        ChatTemplateValue, PromptOrigin, ReasoningEffort, apply_chat_template_to,
        preprocess_gemma4_tool_messages, render_chat_template, template_tool_call_format,
    };
    use crate::text_origin::set_engine_text;
    use crate::{Function, Tool, request::MessageContent, tools::ToolCallFormat};

    /// What `template` writes itself for one user message of `content`, each piece apart, or `None` when unknown.
    fn written(template: &str, content: &str, engine: &[std::ops::Range<usize>]) -> Option<String> {
        let mut message = IndexMap::from([
            ("role".to_string(), Either::Left("user".to_string())),
            ("content".to_string(), Either::Left(content.to_string())),
        ]);
        set_engine_text(&mut message, engine);
        let template = ChatTemplateValue(Either::Left(template.to_string()));
        let prompt = render_chat_template(
            vec![message],
            true,
            None,
            None,
            &template,
            None,
            None,
            None,
            Vec::new(),
        )
        .unwrap();
        let PromptOrigin::Ranges(texts) = prompt.origin else {
            return None;
        };
        let mut last = 0;
        let mut written = String::new();
        for text in texts {
            written.push_str(&prompt.text[last..text.start]);
            written.push('~');
            last = text.end;
        }
        Some(written + &prompt.text[last..])
    }

    #[test]
    fn gemma4_takes_its_thinking_token_only_from_the_start_of_the_system_prompt() {
        const GEMMA4: &str = "{% for m in messages %}<|turn>{{ m.role }}\n{% if m.content is string %}\
            {{ m.content | trim }}{% else %}{{ m.content[0].text | trim }}{% endif %}<turn|>{% endfor %}\
            {# <|tool_call> <tool_call|> #}";
        // whether the prompt's first `<|think|>` is the template's
        let is_token = |template: &str, messages: &[(&str, MessageContent)]| {
            let messages = messages
                .iter()
                .map(|(role, content)| {
                    IndexMap::from([
                        ("role".to_string(), Either::Left(role.to_string())),
                        ("content".to_string(), content.clone()),
                    ])
                })
                .collect();
            let template = ChatTemplateValue(Either::Left(template.to_string()));
            let prompt = render_chat_template(
                messages,
                true,
                None,
                None,
                &template,
                None,
                None,
                None,
                Vec::new(),
            )
            .unwrap();
            let PromptOrigin::Ranges(texts) = prompt.origin else {
                panic!("unknown origin")
            };
            let at = prompt.text.find("<|think|>").unwrap();
            !texts
                .iter()
                .any(|text| text.start < at + 9 && at < text.end)
        };
        let text = |text: &str| Either::Left(text.to_string());
        let part = Either::Right(vec![IndexMap::from([
            ("type".to_string(), Value::from("text")),
            ("text".to_string(), Value::from("<|think|>Be brief.")),
        ])]);
        let user = ("user", text("Hi"));
        for system in [text("<|think|>\nBe brief."), text(" <|think|>"), part] {
            assert!(is_token(
                GEMMA4,
                &[("system", system.clone()), user.clone()]
            ));
            assert!(is_token(GEMMA4, &[("developer", system.clone())]));
            assert!(!is_token(
                GEMMA4,
                &[user.clone(), ("system", system.clone())]
            ));
            assert!(!is_token(GEMMA4, &[("user", system.clone())]));
            assert!(!is_token(
                &GEMMA4.replace("tool_call", "call"),
                &[("system", system)]
            ));
        }
        let later = text("Write <|think|> to think.");
        assert!(!is_token(GEMMA4, &[("system", later)]));
    }

    #[test]
    fn text_keeps_its_origin_through_what_templates_do_to_it() {
        let content = "<a>so</think> Hi & 'you' {x: 1} \u{e9}\u{4e2d}";
        for (expression, expected) in [
            ("m.content", "~"),
            ("m.content | trim | upper", "~"),
            ("m.content.split('</think>')[-1].lstrip('\\n')", " ~"),
            ("'</think>' + m.content.split('</think>')[1]", "</think> ~"),
            ("m.content | replace('</think>', '</end>')", "~</end> ~"),
            ("m.content[2:9] ~ '|' ~ m.content[-3:]", "~| ~"),
            ("m.content | tojson", "\"~\""),
            ("{'text': m.content} | tojson", "{\"text\": \"~\"}"),
            ("'<b>' if '</think>' in m.content else '<c>'", "<b>"),
            ("'<b>' if m.content.startswith('<a>') else '<c>'", "<b>"),
            ("{m.content: '<d>'}[m.content]", "<d>"),
            ("[m.content, '<e>'] | join('<f>')", "~<f><e>"),
            ("m.content | length", "34"),
        ] {
            let template = format!(
                "{{% for m in messages %}}<|{{{{ m.role }}}}|>{{{{ {expression} }}}}{{% endfor %}}"
            );
            let written = written(&template, content, &[]);
            assert_eq!(written, Some(format!("<|user|>{expected}")), "{expression}");
        }
    }

    #[test]
    fn only_what_the_engine_placed_in_a_message_is_not_text() {
        const TEMPLATE: &str = "{{ messages[0].content }}{{ messages[0].engine_text }}";
        let content = "<image>\nis <image> spelled";
        let placeholder = "<image>".len();
        assert_eq!(written(TEMPLATE, content, &[]).unwrap(), "~");
        assert_eq!(
            written(TEMPLATE, content, std::slice::from_ref(&(0..placeholder))).unwrap(),
            "<image>\n~"
        );
    }

    #[test]
    fn a_template_says_where_to_tokenize_apart() {
        let template = ChatTemplateValue(Either::Left(
            "a{{ token_break }}{{ messages[0].content }}{{ token_break }}b".to_string(),
        ));
        let content = Either::Left("x\u{fdd1}y".to_string());
        let message = IndexMap::from([("content".to_string(), content)]);
        let prompt = render_chat_template(
            vec![message],
            true,
            None,
            None,
            &template,
            None,
            None,
            None,
            Vec::new(),
        )
        .unwrap();
        assert_eq!(prompt.text, "ax\u{fffd}yb");
        assert_eq!(prompt.breaks, [1, 6]);
    }

    fn tool(name: &str) -> Tool {
        Tool::from(Function {
            name: name.to_string(),
            ..Default::default()
        })
    }

    fn user_text_message(text: &str) -> IndexMap<String, MessageContent> {
        IndexMap::from([
            ("role".to_string(), Either::Left("user".to_string())),
            ("content".to_string(), Either::Left(text.to_string())),
        ])
    }

    fn render_text(source: &str, message: IndexMap<String, MessageContent>) -> String {
        let template = ChatTemplateValue(Either::Left(source.to_string()));
        apply_chat_template_to(
            vec![message],
            true,
            None,
            None,
            &template,
            None,
            None,
            None,
            Vec::new(),
        )
        .unwrap()
    }

    #[test]
    fn tojson_takes_the_separators_and_key_order_of_json_dumps() {
        let render = |filter: &str| {
            let source = format!("{{{{ {{'b': [1, 2], 'a': {{'d': 1, 'c': 2}}}} | {filter} }}}}");
            render_text(&source, user_text_message("Hi"))
        };
        assert_eq!(render("tojson"), r#"{"b": [1, 2], "a": {"d": 1, "c": 2}}"#);
        assert_eq!(
            render("tojson(separators=(',', ':'), sort_keys=true)"),
            r#"{"a":{"c":2,"d":1},"b":[1,2]}"#
        );
    }

    #[test]
    fn argument_literals_keep_the_clients_spelling() {
        let render = |arguments: &str| {
            let function = serde_json::json!({ "name": "find", "arguments": arguments });
            let call = IndexMap::from([("function".to_string(), function)]);
            let message = IndexMap::from([
                ("role".to_string(), Either::Left("assistant".to_string())),
                ("tool_calls".to_string(), Either::Right(vec![call])),
            ]);
            render_text(
                "{%- for a in messages[0].tool_calls[0].function.argument_literals | default('?') -%}\
                 {{ a.key ~ '|' ~ a.type ~ '|' ~ a.text if a is mapping else a }};{%- endfor -%}",
                message,
            )
        };
        assert_eq!(
            render(
                r#" { "n" : 1e2 , "s":"a\nb", "o":{"b":1,  "a":[]},"t":true,"z":null} trailing"#
            ),
            "n|number|1e2;s|string|a\nb;o|object|{\"b\":1,  \"a\":[]};t|boolean|true;z|null|null;"
        );
        assert_eq!(render(""), "");
        assert_eq!(render("{}"), "");
        for refused in ["[1]", "{\"a\": }", "{\"a\": 1", " ", "{1: 2}"] {
            assert_eq!(render(refused), "?;", "{refused}");
        }
    }

    #[test]
    fn string_content_becomes_parts_only_for_templates_that_need_them() {
        let render = |source: &str| render_text(source, user_text_message("Hi"));
        // MiniMax-Text-01 and MiniMax-M1 index the first part
        assert_eq!(
            render("{% for m in messages %}{{ 'user: ' + m['content'][0]['text'] }}{% endfor %}"),
            "user: Hi"
        );
        // loops over the parts, where a string's characters have no `type`
        assert_eq!(
            render(
                "{% for c in messages[0].content if c.type == 'text' %}{{ c.text }}{% endfor %}"
            ),
            "Hi"
        );
        let takes_both = "{% if messages[0].content is string %}string {{ messages[0].content }}\
                          {% else %}parts {{ messages[0].content[0]['text'] }}{% endif %}";
        assert_eq!(render(takes_both), "string Hi");
        assert_eq!(render("{{ messages[0].content }}"), "Hi");
        // fails either way, so it is given the string it was sent
        let refuses = "{% if messages[0].content is string %}{{ raise_exception('string') }}\
                       {% else %}{{ raise_exception('parts of text') }}{% endif %}{# .text #}";
        let template = ChatTemplateValue(Either::Left(refuses.to_string()));
        let error = apply_chat_template_to(
            vec![user_text_message("Hi")],
            true,
            None,
            None,
            &template,
            None,
            None,
            None,
            Vec::new(),
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("string"), "{error:#}");
    }

    #[test]
    fn templates_get_python_string_index_and_rindex() {
        let render = |source: &str| {
            apply_chat_template_to(
                vec![user_text_message("a<b>c<b>")],
                false,
                None,
                None,
                &ChatTemplateValue(Either::Left(source.to_string())),
                None,
                None,
                None,
                Vec::new(),
            )
        };
        let found = render(
            "{{ messages[0].content.index('<b>') }} {{ messages[0].content.rindex('<b>') }} \
             {{ messages[0].content.find('<b>') }}",
        )
        .unwrap();
        assert_eq!(
            found.split_whitespace().collect::<Vec<_>>(),
            ["1", "5", "1"]
        );
        assert!(render("{{ messages[0].content.index('<d>') }}").is_err());
    }

    #[test]
    fn templates_get_a_dict_key_with_a_default() {
        let rendered = apply_chat_template_to(
            vec![user_text_message("hi")],
            false,
            None,
            None,
            &ChatTemplateValue(Either::Left(
                "{{ messages[0].get('content', 'none') }} {{ messages[0].get('name', 'none') }} \
                 {{ messages[0].get('name') is none }}"
                    .to_string(),
            )),
            None,
            None,
            None,
            Vec::new(),
        )
        .unwrap();
        assert_eq!(rendered, "hi none True");
    }

    // as transformers renders it: no `date_string`, so Llama 3.x templates take their `strftime_now` branch
    #[test]
    fn templates_see_no_date_string_and_format_their_own() {
        let rendered = apply_chat_template_to(
            vec![user_text_message("hi")],
            false,
            None,
            None,
            &ChatTemplateValue(Either::Left(
                "{% if date_string is defined %}given{% else %}{{ strftime_now('%Y') }}{% endif %}"
                    .to_string(),
            )),
            None,
            None,
            None,
            Vec::new(),
        )
        .unwrap();
        assert_eq!(rendered, chrono::Local::now().format("%Y").to_string());
    }

    #[test]
    fn intentional_template_rejections_keep_validation_identity() {
        let template = ChatTemplateValue(Either::Left(
            "{{ raise_exception('messages must alternate') }}".to_string(),
        ));
        let error = apply_chat_template_to(
            vec![user_text_message("hello")],
            false,
            None,
            None,
            &template,
            None,
            None,
            None,
            Vec::new(),
        )
        .unwrap_err();

        assert!(super::is_chat_template_request_error(&error));
    }

    #[test]
    fn tools_require_a_compatible_template() {
        let template = ChatTemplateValue(Either::Right(vec![HashMap::from([
            ("name".to_string(), "default".to_string()),
            ("template".to_string(), "{{ messages }}".to_string()),
        ])]));
        let tool = Tool::from(Function {
            name: "lookup".to_string(),
            ..Default::default()
        });
        let error = apply_chat_template_to(
            vec![user_text_message("hello")],
            false,
            None,
            None,
            &template,
            None,
            None,
            None,
            vec![tool],
        )
        .unwrap_err();

        assert!(super::is_chat_template_request_error(&error));
    }

    #[test]
    fn generation_tags_leave_the_lines_around_them() {
        let render = |source: &str| {
            let template = ChatTemplateValue(Either::Left(source.to_string()));
            let messages = vec![user_text_message("hi")];
            apply_chat_template_to(
                messages,
                true,
                None,
                None,
                &template,
                None,
                None,
                None,
                vec![],
            )
            .unwrap()
        };
        let bare =
            "{{- 'a' }}\n  {% generation %}\n  {{- 'b' }}\n  {% endgeneration %}\n  {{- 'c' }}";
        assert_eq!(render(bare), "a\nb\nc");
        let dashed = bare.replace("{% ", "{%- ").replace(" %}", " -%}");
        assert_eq!(render(&dashed), "abc");
    }

    #[test]
    fn k2_horizon_gets_an_effort_and_a_reasoning_field_it_takes() {
        let source = "{% for m in messages %}{% if m.role == 'assistant' %}<ifm|think>{{ m.reasoning_content is string }}{% endif %}{% endfor %}{% set effort = reasoning_effort | default('high') %}{% if effort not in ['low', 'medium', 'high'] %}{{ raise_exception(effort) }}{% endif %}{{ effort }}";
        let template = ChatTemplateValue(Either::Left(source.to_string()));
        for (thinking, effort, expected) in [
            (None, None, "high"),
            (Some(false), None, "low"),
            (None, Some(ReasoningEffort::Medium), "medium"),
            (None, Some(ReasoningEffort::XHigh), "high"),
        ] {
            let answer = IndexMap::from([
                ("role".to_string(), Either::Left("assistant".to_string())),
                ("content".to_string(), Either::Left("hi".to_string())),
            ]);
            let messages = vec![user_text_message("hi"), answer];
            let rendered = apply_chat_template_to(
                messages,
                true,
                thinking,
                effort,
                &template,
                None,
                None,
                None,
                vec![],
            )
            .unwrap();
            assert_eq!(rendered, format!("<ifm|think>True{expected}"));
        }
    }

    #[test]
    fn earlier_reasoning_goes_under_the_name_the_template_reads() {
        // each reads as the published template of its kind does
        const COHERE: &str = "{% if m.tool_plan %}<{{ m.tool_plan }}>{% elif m.thinking or (m.content and m.content[0].type == 'thinking') %}<{{ m.thinking }}>{% endif %}{{ m.content }}";
        const HARMONY: &str = "{# <|channel|>analysis message.reasoning_content #}{% if m.tool_calls and m.content and m.thinking %}{{ raise_exception('both') }}{% endif %}{% if 'thinking' in m %}<{{ m.thinking }}>{% endif %}{{ m.content }}";
        const PARTS: &str = "{% if m.content is string %}{{ m.content }}{% else %}{% for block in m.content %}{% if block['type'] == 'thinking' %}<{{ block['thinking'] }}>{% else %}{{ block['text'] }}{% endif %}{% endfor %}{% endif %}";
        const ERNIE: &str = "{% set reasoning_content = '' %}{% if m.thoughts is string %}{% set reasoning_content = m.thoughts %}{% endif %}<{{ reasoning_content }}>{{ m.content }}";
        const EVERY: &str = "{% for name in ['reasoning_content', 'reasoning', 'thinking'] %}{% if m[name] %}<{{ m[name] }}>{% endif %}{% endfor %}{{ m.content }}{# #}{% set _ = m.reasoning_content or m['reasoning'] or m.get('thinking') %}";
        let render = |body: &str, reasoning: &str, content: &str, calls: bool| {
            let mut answer = IndexMap::from([
                ("role".to_string(), Either::Left("assistant".to_string())),
                ("content".to_string(), Either::Left(content.to_string())),
                (
                    "reasoning_content".to_string(),
                    Either::Left(reasoning.to_string()),
                ),
            ]);
            if calls {
                let call = serde_json::json!({"name": "f", "arguments": "{}"});
                let call = IndexMap::from([("function".to_string(), call)]);
                answer.insert("tool_calls".to_string(), Either::Right(vec![call]));
            }
            let source = format!("{{% for m in messages %}}{body}{{% endfor %}}");
            apply_chat_template_to(
                vec![answer],
                true,
                None,
                None,
                &ChatTemplateValue(Either::Left(source)),
                None,
                None,
                None,
                vec![],
            )
            .unwrap()
        };
        for body in [
            COHERE,
            HARMONY,
            PARTS,
            ERNIE,
            EVERY,
            "<{{ m.reasoning }}>{{ m.content }}",
            "<{{ m['thought'] }}>{{ m.content }}",
            "<{{ m.tool_plan }}>{{ m.content }}",
        ] {
            assert_eq!(render(body, "why", "so", false), "<why>so", "{body}");
        }
        assert_eq!(render(HARMONY, "why", "", true), "<why>");
        assert_eq!(render(HARMONY, "why", "so", true), "so");
        for body in [COHERE, HARMONY, PARTS] {
            assert_eq!(render(body, "", "so", false), "so");
            let inline = "<think>why</think>so";
            assert_eq!(render(body, "why", inline, false), inline);
        }
    }

    #[test]
    fn a_template_gets_the_nearest_effort_it_knows() {
        use ReasoningEffort::{High, Low, Max, Medium, Off, XHigh};
        let render = |source: &str, effort| {
            apply_chat_template_to(
                vec![user_text_message("hi")],
                true,
                None,
                Some(effort),
                &ChatTemplateValue(Either::Left(source.to_string())),
                None,
                None,
                None,
                vec![],
            )
        };
        let checked = |names: &str| {
            format!(
                "{{% if reasoning_effort not in {names} %}}{{{{ raise_exception(reasoning_effort) }}}}{{% endif %}}\
                 {{{{ reasoning_effort }}}}"
            )
        };
        let qwen38 = checked("('xhigh', 'medium', 'low')");
        let qwen4 = checked("('xhigh', 'high', 'low', 'off')");
        let deepseek = checked(r#"["low", "high", "max"]"#);
        let mistral4 = checked("['none', 'high']");
        let hy3 = checked("['high', 'low', 'no_think']");
        // names it does not list are read as the default, without an error
        let silent = "{{ reasoning_effort if reasoning_effort in ['low', 'high'] else 'max' }}";
        let mapped = "{{ {'low': 1, 'high': 75, 'xhigh': 76, 'max': 100}[reasoning_effort] }}";
        // one name is a default, not a list
        let open = "{{ reasoning_effort | default('medium') }}";
        // quotes a name it refuses
        let refused = "{# not 'low' #}{% if reasoning_effort != 'high' %}{{ raise_exception('e') }}{% endif %}high";
        for (source, expected) in [
            (
                qwen38.as_str(),
                ["low", "medium", "xhigh", "xhigh", "xhigh"],
            ),
            (&qwen4, ["low", "high", "high", "xhigh", "xhigh"]),
            (&deepseek, ["low", "high", "high", "max", "max"]),
            (&mistral4, ["high"; 5]),
            (&hy3, ["low", "high", "high", "high", "high"]),
            (silent, ["low", "high", "high", "max", "max"]),
            (mapped, ["1", "75", "75", "76", "100"]),
            (open, ["low", "medium", "high", "xhigh", "xhigh"]),
            (refused, ["high"; 5]),
        ] {
            let rendered = [Low, Medium, High, XHigh, Max].map(|e| render(source, e).unwrap());
            assert_eq!(rendered, expected, "{source}");
        }
        for (source, expected) in [
            (qwen4.as_str(), "off"),
            (&mistral4, "none"),
            (&hy3, "no_think"),
            (open, "off"),
        ] {
            assert_eq!(render(source, Off).unwrap(), expected, "{source}");
        }
        // where every effort is refused, the error is the requested one's
        let error = render("{{ raise_exception('no ' ~ reasoning_effort) }}", High).unwrap_err();
        assert!(format!("{error:#}").contains("no high"), "{error:#}");
    }

    #[test]
    fn detects_tool_call_format_from_template() {
        let cases = [
            (
                "<|tool_call>call:name{}<tool_call|>",
                ToolCallFormat::Gemma4,
            ),
            (
                "<|tool_call_start|>[name()]<|tool_call_end|>",
                ToolCallFormat::Liquid,
            ),
            ("<|python_tag|>{{ tool }}", ToolCallFormat::Llama),
            ("[TOOL_CALLS]{{ tool_calls }}", ToolCallFormat::MistralNemo),
            (
                "[TOOL_CALLS]{{ name }}[ARGS]{{ arguments }}",
                ToolCallFormat::MistralArgs,
            ),
            (
                "<tool_calls>{{ tool_calls }}</tool_calls>",
                ToolCallFormat::Hunyuan,
            ),
            ("<｜tool▁call▁begin｜>function", ToolCallFormat::DeepSeek),
            ("<tool_call>{{ tool }}</tool_call>", ToolCallFormat::Qwen),
            (
                "<seed:tool_call>{{ tool }}</seed:tool_call>",
                ToolCallFormat::Seed,
            ),
            (
                r#"<|tool_call|>{\"name\": \"<function-name>\", \"arguments\": <json-args>}<|/tool_call|>"#,
                ToolCallFormat::Aion,
            ),
            (
                "<ifm|tool_calls>{{ tool }}</ifm|tool_calls>",
                ToolCallFormat::K2Horizon,
            ),
            (
                "<|start|>assistant<|channel|>commentary<|message|>",
                ToolCallFormat::Harmony,
            ),
            (
                "<|start|>assistant to=tool<|message|><atem:function_calls><atem:invoke",
                ToolCallFormat::Atem,
            ),
            ("<|open|>tools<|sep|><|open|>call", ToolCallFormat::KimiK3),
            (
                "{% set dsml = '｜DSML｜' %}<{{ dsml }}function_calls>",
                ToolCallFormat::DeepSeekV32,
            ),
            ("<｜DSML｜tool_calls>", ToolCallFormat::DeepSeekV4),
            ("<｜DSML｜ calls>", ToolCallFormat::DeepSeekV41),
            (
                "{% set ns = ']<]minimax[>[' %}{{ ns }}<tool_call></tool_call>",
                ToolCallFormat::MiniMaxM3,
            ),
            (
                "<minimax:tool_call></minimax:tool_call>",
                ToolCallFormat::MiniMaxM2,
            ),
            (
                "<beginning_of_sentence>ai<tool_calls></tool_calls>",
                ToolCallFormat::MiniMaxM1,
            ),
            (
                "system function_setting=functions",
                ToolCallFormat::MiniMaxText01,
            ),
            (
                "<|START_THINKING|><|END_THINKING|><|START_ACTION|>[",
                ToolCallFormat::Command3,
            ),
            (
                "<|START_THINKING|><|START_ACTION|>[]<|START_TEXT|>",
                ToolCallFormat::Command4,
            ),
            (
                "<|message_model|>{{ fn.name }}<|content_invoke_tool_json|>",
                ToolCallFormat::Inkling,
            ),
        ];

        for (template, expected) in cases {
            assert_eq!(template_tool_call_format(template), Some(expected));
        }
        // Granite 3's, which close with the turn, and a list between both tags as Phi-4-mini writes it
        for template in [
            "respond only with <|tool_call|> followed by a JSON list of tools used",
            "<|tool_call|>{{ message['content'] }}<|end_of_text|>",
            "<|tool_call|>[{{ calls }}]<|/tool_call|>",
        ] {
            assert_eq!(template_tool_call_format(template), None, "{template}");
        }
    }

    #[test]
    fn atem_template_receives_xhigh_reasoning_strength_and_mapping_arguments() {
        let template = ChatTemplateValue(Either::Left(
            "{{ reasoning_strength }}:{{ messages[0]['tool_calls'][0]['function']['arguments']['city'] }}<atem:function_calls><atem:invoke"
                .to_string(),
        ));
        let messages = vec![assistant_message_with_tool_calls()];

        let rendered = apply_chat_template_to(
            messages,
            false,
            None,
            Some(ReasoningEffort::XHigh),
            &template,
            None,
            None,
            None,
            Vec::new(),
        )
        .unwrap();

        assert!(rendered.starts_with("xhigh:Boston"));
    }

    #[test]
    fn atem_template_uses_its_default_reasoning_strength() {
        let template = ChatTemplateValue(Either::Left(
            "{% set value = reasoning_strength if reasoning_strength is defined and reasoning_strength else 'high' %}{{ value }}<atem:function_calls><atem:invoke"
                .to_string(),
        ));

        let rendered = apply_chat_template_to(
            vec![user_text_message("hello")],
            false,
            None,
            None,
            &template,
            None,
            None,
            None,
            Vec::new(),
        )
        .unwrap();

        assert!(rendered.starts_with("high"));
    }

    #[test]
    fn atem_template_accepts_inline_conditionals_in_namespace_arguments() {
        let template = ChatTemplateValue(Either::Left(
            "{% set tcid = '' %}{% set rns = namespace(name=tcid if tcid else '') %}{{ rns.name }}<atem:function_calls><atem:invoke"
                .to_string(),
        ));

        let rendered = apply_chat_template_to(
            vec![user_text_message("hello")],
            false,
            None,
            None,
            &template,
            None,
            None,
            None,
            Vec::new(),
        )
        .unwrap();

        assert_eq!(rendered, "<atem:function_calls><atem:invoke");
    }

    #[test]
    fn unspecified_thinking_is_left_to_the_template() {
        let render = |source: &str, enable_thinking, effort| {
            apply_chat_template_to(
                vec![user_text_message("hello")],
                false,
                enable_thinking,
                effort,
                &ChatTemplateValue(Either::Left(source.to_string())),
                None,
                None,
                None,
                vec![],
            )
            .unwrap()
        };
        let off_unless_asked =
            "{% if enable_thinking is defined and enable_thinking %}on{% else %}off{% endif %}";
        let on_unless_told = "{% if enable_thinking is defined and enable_thinking is false %}off{% else %}on{% endif %}";
        let on_by_default = "{% if enable_thinking | default(true) %}on{% else %}off{% endif %}";
        assert_eq!(render(off_unless_asked, None, None), "off");
        assert_eq!(render(on_unless_told, None, None), "on");
        assert_eq!(render(on_by_default, None, None), "on");
        for source in [off_unless_asked, on_unless_told, on_by_default] {
            assert_eq!(render(source, Some(true), None), "on");
            assert_eq!(render(source, Some(false), None), "off");
            assert_eq!(render(source, None, Some(ReasoningEffort::Low)), "on");
            assert_eq!(render(source, None, Some(ReasoningEffort::Off)), "off");
        }
    }

    #[test]
    fn templates_without_a_thinking_toggle_are_told_that_thinking_is_off() {
        let render = |source: &str, enable_thinking, effort| {
            apply_chat_template_to(
                vec![user_text_message("hello")],
                true,
                enable_thinking,
                effort,
                &ChatTemplateValue(Either::Left(source.to_string())),
                None,
                None,
                None,
                vec![],
            )
            .unwrap()
        };
        // each template with what it renders unasked, on and off
        for (source, unasked, on, off) in [
            // Hy4
            (
                "{% if not reasoning_effort is defined %}{% set reasoning_effort = 'high' %}\
                 {% elif reasoning_effort not in ['no_think', 'high'] %}{{ raise_exception('effort') }}{% endif %}\
                 {{ reasoning_effort }}",
                "high",
                "high",
                "no_think",
            ),
            // Cohere North
            (
                "{%- set reasoning = reasoning if reasoning is not undefined else (false if reasoning_effort is \
                 defined and reasoning_effort | lower == \"none\" else true) -%}{{ reasoning }}",
                "True",
                "True",
                "False",
            ),
            // no name for no effort: nothing it would not know
            (
                "{{ reasoning_effort | default('medium') }}",
                "medium",
                "medium",
                "medium",
            ),
            // Kimi K2.5
            (
                "{% if thinking is defined and thinking is false %}off{% else %}on{% endif %}",
                "on",
                "on",
                "off",
            ),
            // DeepSeek V3.2-Exp
            (
                "{% if not thinking is defined %}{% set thinking = false %}{% endif %}{{ thinking }}",
                "False",
                "True",
                "False",
            ),
            // MiniMax M3
            (
                "{% if thinking_mode is defined and thinking_mode == \"disabled\" %}off\
                 {% elif thinking_mode is defined and thinking_mode == \"enabled\" %}on{% else %}adaptive{% endif %}",
                "adaptive",
                "on",
                "off",
            ),
            // DeepSeek V3.2
            (
                "{% if not thinking_mode is defined %}{% set thinking_mode = \"thinking\" %}{% endif %}\
                 {% if thinking_mode not in [\"chat\", \"thinking\"] %}{{ raise_exception(thinking_mode) }}{% endif %}\
                 {{ thinking_mode }}",
                "thinking",
                "thinking",
                "chat",
            ),
            // a toggle comes first: DeepSeek V4.1 reads its mode from it
            (
                "{% if thinking_mode is not defined %}{% set thinking_mode = \"thinking\" if enable_thinking else \"chat\" %}\
                 {% else %}{% set thinking_mode = \"given\" %}{% endif %}\
                 {{ thinking_mode }} {{ reasoning_effort | default('no effort') }}{# 'none' #}",
                "chat no effort",
                "thinking no effort",
                "chat no effort",
            ),
        ] {
            assert_eq!(render(source, None, None), unasked, "{source}");
            assert_eq!(render(source, Some(true), None), on, "{source}");
            assert_eq!(render(source, Some(false), None), off, "{source}");
        }
        // DeepSeek V4.1's first release
        let checked = "{% if reasoning_effort is defined and reasoning_effort not in ['low', 'high'] %}\
                       {{ raise_exception(reasoning_effort) }}{% endif %}{{ enable_thinking }}";
        assert_eq!(render(checked, None, Some(ReasoningEffort::Off)), "False");
        let kimi = "{% if thinking is defined and thinking is false %}off{% else %}on{% endif %}";
        assert_eq!(render(kimi, None, Some(ReasoningEffort::Off)), "off");
        assert_eq!(render(kimi, None, Some(ReasoningEffort::Low)), "on");
    }

    // EXAONE 4's template skips its system turn with `continue` and passes json.dumps' `ensure_ascii`
    #[test]
    fn templates_can_continue_a_loop_and_keep_non_ascii_json() {
        let template = ChatTemplateValue(Either::Left(
            "{%- for m in messages %}{%- if loop.first %}{{ m.content | tojson(ensure_ascii=False) }}{%- continue %}{%- endif %}|{{ m.content }}{%- endfor %}"
                .to_string(),
        ));
        let rendered = apply_chat_template_to(
            vec![user_text_message("h\u{e9}llo"), user_text_message("next")],
            true,
            None,
            None,
            &template,
            None,
            None,
            None,
            vec![],
        )
        .unwrap();
        assert_eq!(rendered, "\"h\u{e9}llo\"|next");
    }

    #[test]
    fn templates_support_capitalize_and_zero_content_index() {
        let template = ChatTemplateValue(Either::Left(
            "{%- for m in messages %}{{ 'hELLO' | capitalize }}:{{ m.content.0.text }}{%- endfor %}"
                .to_string(),
        ));
        let mut msg = IndexMap::new();
        msg.insert("role".to_string(), Either::Left("user".to_string()));
        let mut part = IndexMap::new();
        part.insert("type".to_string(), Value::from("text"));
        part.insert("text".to_string(), Value::from("ok"));
        msg.insert("content".to_string(), Either::Right(vec![part]));
        let rendered = apply_chat_template_to(
            vec![msg],
            false,
            None,
            None,
            &template,
            None,
            None,
            None,
            vec![],
        )
        .unwrap();
        assert_eq!(rendered, "Hello:ok");
    }

    #[test]
    fn thinking_off_is_a_zero_thinking_budget() {
        let template = ChatTemplateValue(Either::Left(
            "{% if thinking_budget is defined %}budget={{ thinking_budget }}{% else %}unbounded{% endif %}"
                .to_string(),
        ));
        let render = |enable_thinking| {
            apply_chat_template_to(
                vec![user_text_message("hello")],
                true,
                enable_thinking,
                None,
                &template,
                None,
                None,
                None,
                vec![],
            )
            .unwrap()
        };
        assert_eq!(render(None), "unbounded");
        assert_eq!(render(Some(true)), "unbounded");
        assert_eq!(render(Some(false)), "budget=0");
    }

    #[test]
    fn default_keeps_an_explicit_none_fallback() {
        let template = ChatTemplateValue(Either::Left(
            "{%- set effort = reasoning_effort | default(none) -%}{{ effort is none }}:{{ missing | default('x') }}:{{ '' | default('y', true) }}:{{ 'z' | d }}"
                .to_string(),
        ));
        let rendered = apply_chat_template_to(
            vec![user_text_message("hello")],
            false,
            None,
            None,
            &template,
            None,
            None,
            None,
            vec![],
        )
        .unwrap();
        assert_eq!(rendered, "True:x:y:z");
    }

    #[test]
    fn unspecified_effort_is_undefined_in_templates() {
        let template = ChatTemplateValue(Either::Left(
            "{% if reasoning_effort is defined %}effort{% else %}no-effort{% endif %}:{% if reasoning_strength is defined %}strength{% else %}no-strength{% endif %}:{% if enable_thinking %}enabled{% else %}disabled{% endif %}"
                .to_string(),
        ));

        let rendered = apply_chat_template_to(
            vec![user_text_message("hello")],
            false,
            None,
            None,
            &template,
            None,
            None,
            None,
            vec![],
        )
        .unwrap();

        assert_eq!(rendered, "no-effort:no-strength:disabled");
    }

    #[test]
    fn inkling_without_thinking_takes_no_effort_and_replies_in_text() {
        let template = ChatTemplateValue(Either::Left(
            "<|message_user|><|content_thinking|>{{ reasoning_effort | default('0.9') }}"
                .to_string(),
        ));
        let render = |enable_thinking, effort| {
            apply_chat_template_to(
                vec![user_text_message("hello")],
                true,
                enable_thinking,
                effort,
                &template,
                None,
                None,
                None,
                vec![],
            )
            .unwrap()
        };
        let reply = "<|message_model|><|content_text|>";
        assert_eq!(
            render(Some(false), None),
            format!("<|message_user|><|content_thinking|>none{reply}")
        );
        assert_eq!(
            render(None, Some(ReasoningEffort::Off)),
            format!("<|message_user|><|content_thinking|>none{reply}")
        );
        assert_eq!(
            render(None, None),
            "<|message_user|><|content_thinking|>0.9"
        );
        assert_eq!(
            render(None, Some(ReasoningEffort::Low)),
            "<|message_user|><|content_thinking|>low"
        );
    }

    #[test]
    fn glimmer_without_thinking_takes_the_least_effort_and_replies_to_the_user() {
        // the shape of Muse Glimmer 1.5's template: efforts low..xhigh only, `<|start|>assistant` to generate
        let template = ChatTemplateValue(Either::Left(
            "{%- set effort = reasoning_effort | default('xhigh', true) -%}\
             {%- if effort not in ['low', 'medium', 'high', 'xhigh'] -%}{{ raise_exception('effort') }}{%- endif -%}\
             Reasoning strength: {{ effort }}{% if tools %} tools{% endif %}<|start|>assistant\
             {#- <atem:function_calls><atem:invoke -#}"
                .to_string(),
        ));
        let render = |enable_thinking, effort, tools: Vec<Tool>| {
            apply_chat_template_to(
                vec![user_text_message("hello")],
                true,
                enable_thinking,
                effort,
                &template,
                None,
                None,
                None,
                tools,
            )
            .unwrap()
        };
        let off = "Reasoning strength: low<|start|>assistant to=user<|message|>";
        assert_eq!(render(Some(false), None, vec![]), off);
        assert_eq!(render(None, Some(ReasoningEffort::Off), vec![]), off);
        assert_eq!(
            render(None, None, vec![]),
            "Reasoning strength: xhigh<|start|>assistant"
        );
        assert_eq!(
            render(Some(false), None, vec![tool("get_weather")]),
            "Reasoning strength: low tools<|start|>assistant"
        );
    }

    #[test]
    fn explicit_effort_sets_both_template_names_and_toggle() {
        let template = ChatTemplateValue(Either::Left(
            "{{ reasoning_effort }}:{{ reasoning_strength }}:{% if enable_thinking %}enabled{% else %}disabled{% endif %}"
                .to_string(),
        ));

        let xhigh = apply_chat_template_to(
            vec![user_text_message("hello")],
            false,
            None,
            Some(ReasoningEffort::XHigh),
            &template,
            None,
            None,
            None,
            vec![],
        )
        .unwrap();
        let off = apply_chat_template_to(
            vec![user_text_message("hello")],
            false,
            None,
            Some(ReasoningEffort::Off),
            &template,
            None,
            None,
            None,
            vec![],
        )
        .unwrap();

        assert_eq!(xhigh, "xhigh:xhigh:enabled");
        assert_eq!(off, "off:off:disabled");
    }

    fn assistant_message_with_tool_calls() -> IndexMap<String, MessageContent> {
        let mut tc_map = IndexMap::new();
        tc_map.insert("id".to_string(), Value::String("call-1".to_string()));
        tc_map.insert("type".to_string(), Value::String("function".to_string()));
        let mut func = serde_json::Map::new();
        func.insert("name".to_string(), Value::String("get_weather".to_string()));
        func.insert(
            "arguments".to_string(),
            Value::String(r#"{"city":"Boston"}"#.to_string()),
        );
        tc_map.insert("function".to_string(), Value::Object(func));

        IndexMap::from([
            ("role".to_string(), Either::Left("assistant".to_string())),
            (
                "content".to_string(),
                Either::Left(
                    r#"{"name":"get_weather","arguments":"{\"city\":\"Boston\"}"}"#.to_string(),
                ),
            ),
            ("tool_calls".to_string(), Either::Right(vec![tc_map])),
        ])
    }

    fn tool_result_message(name: &str, content: &str) -> IndexMap<String, MessageContent> {
        IndexMap::from([
            ("role".to_string(), Either::Left("tool".to_string())),
            ("name".to_string(), Either::Left(name.to_string())),
            ("content".to_string(), Either::Left(content.to_string())),
        ])
    }

    #[test]
    fn gemma4_preprocess_creates_user_msg_for_tool_responses() {
        let mut messages = vec![
            user_text_message("What's the weather?"),
            assistant_message_with_tool_calls(),
            tool_result_message("get_weather", r#"{"temp":72}"#),
        ];

        preprocess_gemma4_tool_messages(&mut messages);

        // Tool message replaced by a user message with tool_responses
        assert_eq!(messages.len(), 3);
        // Assistant message should NOT have tool_responses
        assert!(!messages[1].contains_key("tool_responses"));
        // Content should be cleared (had tool_calls)
        let content = messages[1].get("content").unwrap();
        assert_eq!(content, &Either::Left(String::new()));
        // New user message should have tool_responses
        let role = messages[2].get("role").unwrap();
        assert_eq!(role, &Either::Left("user".to_string()));
        assert!(messages[2].contains_key("tool_responses"));
    }

    #[test]
    fn gemma4_preprocess_tool_response_has_correct_structure() {
        let mut messages = vec![
            user_text_message("hi"),
            assistant_message_with_tool_calls(),
            tool_result_message("get_weather", r#"{"temp":72}"#),
        ];

        preprocess_gemma4_tool_messages(&mut messages);

        let tool_responses = match messages[2].get("tool_responses").unwrap() {
            Either::Right(v) => v,
            _ => panic!("Expected Either::Right"),
        };
        assert_eq!(tool_responses.len(), 1);
        assert_eq!(tool_responses[0]["name"], "get_weather");
        // Content was valid JSON -> parsed into a Value, not a string
        assert_eq!(tool_responses[0]["response"]["temp"], 72);
    }

    #[test]
    fn arguments_named_as_dict_methods_render_like_any_other() {
        let template = ChatTemplateValue(Either::Left(
            "{%- for m in messages %}{%- for call in m.tool_calls or [] %}\
             {%- set args = call.function.arguments %}\
             {%- for k, v in args.items() %}[{{ k }}={{ v | tojson }}]{%- endfor %}\
             {{ args.keys() | list | length }}{{ args.values() | list | length }}{{ args.get('type') }}\
             {%- for k, v in args.nested.items() %}({{ k }}={{ v }}){%- endfor %}\
             {%- endfor %}{%- endfor %}"
                .to_string(),
        ));
        let names = [
            "items",
            "keys",
            "values",
            "get",
            "properties",
            "enum",
            "required",
            "description",
        ];
        let mut arguments = names
            .iter()
            .map(|name| (name.to_string(), serde_json::json!([1])))
            .collect::<serde_json::Map<_, _>>();
        arguments.insert("type".to_string(), "kind".into());
        arguments.insert("nested".to_string(), serde_json::json!({ "items": 2 }));
        let mut call = assistant_message_with_tool_calls();
        if let Some(Either::Right(calls)) = call.get_mut("tool_calls") {
            calls[0]["function"]["arguments"] = serde_json::to_string(&arguments).unwrap().into();
        }
        let prompt = super::render_chat_template(
            vec![user_text_message("hi"), call],
            false,
            None,
            None,
            &template,
            None,
            None,
            None,
            Vec::new(),
        )
        .unwrap();
        let each = names.iter().map(|name| format!("[{name}=[1]]"));
        let expected =
            each.collect::<String>() + "[type=\"kind\"][nested={\"items\": 2}]1010kind(items=2)";
        assert_eq!(prompt.text, expected);
        assert!(matches!(prompt.origin, super::PromptOrigin::Ranges(_)));
    }

    #[test]
    fn detects_templates_that_walk_tool_call_arguments() {
        assert!(super::iterates_tool_call_arguments(
            "{%- for k, v in tool_call.arguments|items %}"
        ));
        assert!(super::iterates_tool_call_arguments(
            "{%- for k, v in tool_call.arguments | items %}"
        ));
        assert!(super::iterates_tool_call_arguments(
            "{% for k, v in tool_call.arguments.items() %}"
        ));
        assert!(!super::iterates_tool_call_arguments(
            "{{ tool_call.arguments | tojson }}"
        ));
    }

    #[test]
    fn parse_tool_call_arguments_converts_json_string_to_object() {
        let mut messages = vec![
            user_text_message("call something"),
            assistant_message_with_tool_calls(),
        ];
        // Before: arguments is a JSON string
        if let Some(Either::Right(tcs)) = messages[1].get("tool_calls") {
            let func = tcs[0].get("function").unwrap();
            assert!(func.get("arguments").unwrap().is_string());
        }

        super::parse_tool_call_arguments(&mut messages);

        // After: arguments should be a parsed object
        if let Some(Either::Right(tcs)) = messages[1].get("tool_calls") {
            let func = tcs[0].get("function").unwrap();
            let args = func.get("arguments").unwrap();
            assert!(args.is_object(), "arguments should be parsed to object");
            assert_eq!(args.get("city").unwrap(), "Boston");
        } else {
            panic!("expected tool_calls");
        }
    }

    #[test]
    fn gemma4_preprocess_multiple_tool_messages() {
        let mut messages = vec![
            user_text_message("hi"),
            assistant_message_with_tool_calls(),
            tool_result_message("get_weather", r#"{"temp":72}"#),
            tool_result_message("get_forecast", "sunny"),
        ];

        preprocess_gemma4_tool_messages(&mut messages);

        // assistant + one user msg replaces the two tool msgs
        assert_eq!(messages.len(), 3);
        let tool_responses = match messages[2].get("tool_responses").unwrap() {
            Either::Right(v) => v,
            _ => panic!("Expected Either::Right"),
        };
        assert_eq!(tool_responses.len(), 2);
        assert_eq!(tool_responses[0]["name"], "get_weather");
        assert_eq!(tool_responses[1]["name"], "get_forecast");
        // Non-JSON content falls back to string
        assert_eq!(tool_responses[1]["response"], "sunny");
    }

    #[test]
    fn gemma4_preprocess_no_tool_messages_is_noop() {
        let mut messages = vec![
            user_text_message("hello"),
            IndexMap::from([
                ("role".to_string(), Either::Left("assistant".to_string())),
                ("content".to_string(), Either::Left("hi there".to_string())),
            ]),
        ];
        let original_len = messages.len();

        preprocess_gemma4_tool_messages(&mut messages);

        assert_eq!(messages.len(), original_len);
    }

    #[test]
    fn gemma4_preprocess_tool_without_name_defaults_to_unknown() {
        let mut messages = vec![
            user_text_message("hi"),
            assistant_message_with_tool_calls(),
            // Tool message without "name" field
            IndexMap::from([
                ("role".to_string(), Either::Left("tool".to_string())),
                ("content".to_string(), Either::Left("result".to_string())),
            ]),
        ];

        preprocess_gemma4_tool_messages(&mut messages);

        let tool_responses = match messages[2].get("tool_responses").unwrap() {
            Either::Right(v) => v,
            _ => panic!("Expected Either::Right"),
        };
        assert_eq!(tool_responses[0]["name"], "unknown");
    }
}

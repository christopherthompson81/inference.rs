//! Model-specific tool call format parsers.
//!
//! Each model family emits tool calls in a different format.  Parsers are
//! registered in `PARSERS` and tried in order; the first match wins.

mod apertus;
pub(crate) mod atem;
mod cohere;
mod deepseek;
mod dsml;
mod gemma4;
mod gemma4_strict;
pub(crate) mod harmony;
mod hunyuan;
mod inkling;
mod k2_horizon;
mod kimi_k3;
mod liquid;
mod llama;
mod minimax;
mod mistral_args;
mod mistral_nemo;
mod qwen;
mod tagged_args;

pub(crate) use cohere::CitationFilter;
pub(crate) use mistral_args::mistral_more_calls_possible;
pub(crate) use qwen::{
    AION_TOOL_CALL_CLOSE, AION_TOOL_CALL_OPEN, SEED_TOOL_CALL_CLOSE, SEED_TOOL_CALL_OPEN,
    has_aion_calls, has_bare_values,
};

use anyhow::Result;
use llguidance::api::TopLevelGrammar;

use super::{
    grammar::{ReplyGrammar, lark_string, specialize_strings, specialize_until_rules},
    reply::{ReplyFormat, THINK_TAGS},
};
use crate::Tool;

const REQUIRED_TOOL_CALL_CONTROL_TOKENS: &[&str] = &[
    "<tool_call>",
    "</tool_call>",
    SEED_TOOL_CALL_OPEN,
    SEED_TOOL_CALL_CLOSE,
    AION_TOOL_CALL_OPEN,
    AION_TOOL_CALL_CLOSE,
    "<|python_tag|>",
    mistral_args::CALL,
    mistral_args::ARGS,
    "<tool_calls>",
    "</tool_calls>",
    apertus::TOOLS_OPEN,
    apertus::TOOLS_CLOSE,
    "<|message|>",
    "<|eom|>",
    "<|start|>",
    inkling::MESSAGE_MODEL,
    inkling::INVOKE,
    inkling::END_MESSAGE,
    THINK_TAGS.1,
    dsml::DSML,
    kimi_k3::OPEN,
    kimi_k3::CLOSE,
    kimi_k3::SEP,
    minimax::FUNCTION_CALL,
    minimax::M2_CALLS_OPEN,
    minimax::M2_CALLS_CLOSE,
    minimax::M3_NAMESPACE,
    minimax::M3_THINK_CLOSE,
    cohere::THINK_CLOSE,
    cohere::TEXT_CLOSE,
    cohere::RESPONSE_CLOSE,
    cohere::ACTION_OPEN,
    cohere::ACTION_CLOSE,
];

/// Identifies the detected tool call format so that the correct grammar
/// can be constructed for mid-stream constrained decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolCallFormat {
    /// Muse Glimmer ATEM recipient message with XML-like function markup.
    Atem,
    /// `<tool_call>{"name":"...","arguments":{...}}</tool_call>`, or the call as XML or as a name and tagged arguments
    Qwen,
    /// Qwen's XML calls with every value as it is: `<parameter=KEY>VALUE</parameter>`
    MiMo,
    /// `<seed:tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></seed:tool_call>`
    Seed,
    /// `<|tool_call|>{"name":"...","arguments":{...}}<|/tool_call|>`
    Aion,
    /// `<|python_tag|>{"name":"...","parameters":{...}}`
    Llama,
    /// `<|tool_call_start|>[name(arg="value")]<|tool_call_end|>`
    Liquid,
    /// `[TOOL_CALLS][{"name":"...","arguments":{...}}]`
    MistralNemo,
    /// `[TOOL_CALLS]NAME[ARGS]{...}`, one after another
    MistralArgs,
    /// `<tool_calls>[{"name":"...","arguments":{...}}]</tool_calls>`
    Hunyuan,
    /// `<|tools_prefix|>[{"function_name":{...}}]<|tools_suffix|>` (Apertus 1.5)
    Apertus,
    /// Multi-line with ` ```json` fence and `<｜tool▁call▁end｜>` delimiter
    DeepSeek,
    /// `<|tool_call>call:NAME{key:<|"|>value<|"|>}<tool_call|>` (non-JSON)
    Gemma4,
    /// Harmony commentary channel tool call with `to=...` recipient.
    Harmony,
    /// `<|message_model|>NAME<|content_invoke_tool_json|>{"name":"...","args":{...}}<|end_message|>`
    Inkling,
    /// `<ifm|tool_calls>` around one `<ifm|tool_call>NAME<ifm|arg_key>KEY</ifm|arg_key>...</ifm|tool_call>` a line
    K2Horizon,
    /// `<|open|>tools<|sep|><|open|>call tool="NAME" index="1"<|sep|>...<|close|>tools<|sep|>`
    KimiK3,
    /// `<｜DSML｜function_calls>` around DSML invocations
    DeepSeekV32,
    /// `<｜DSML｜tool_calls>` around DSML invocations
    DeepSeekV4,
    /// `<｜DSML｜ calls>` around DSML invocations whose tag names follow a space
    DeepSeekV41,
    /// `<function_call>` before a TypeScript block of `functions.NAME({...})`
    MiniMaxText01,
    /// `<tool_calls>` around one `{"name":"...","arguments":{...}}` a line
    MiniMaxM1,
    /// `<minimax:tool_call>` around `<invoke name="NAME"><parameter name="KEY">VALUE</parameter></invoke>`
    MiniMaxM2,
    /// `]<]minimax[>[<tool_call>` around invocations whose arguments are nested tags
    MiniMaxM3,
    /// `<|START_ACTION|>[{"tool_call_id":"0","tool_name":"...","parameters":{...}}]<|END_ACTION|>`, answers in
    /// `<|START_RESPONSE|>`
    Command3,
    /// Command3's calls, answers in `<|START_TEXT|>`
    Command4,
}

impl ToolCallFormat {
    /// Whether the format's reader splits the whole reply, so that it runs without tools too.
    pub fn reads_whole_reply(self) -> bool {
        reply_format(self).is_some()
    }

    /// The reasoning markers of a format that splits the whole reply, when `prompt` leaves the reasoning to the model.
    pub fn reasoning_left_open(self, prompt: &str) -> Option<(&'static str, &'static str)> {
        let format = reply_format(self)?;
        super::reply::ReplyReader::new(format, &[])
            .leaves_opening_to_model(prompt)
            .then_some(format.reasoning_tags)?
    }

    /// The marker the model opens its answer with, where a response grammar takes over ahead of it.
    pub fn answer_open(self) -> Option<&'static str> {
        reply_format(self)?.answer_open
    }
}

/// A parser that can detect and extract tool calls from model output.
pub trait ToolFormatParser: Send + Sync {
    /// Returns `true` if `text` contains a token sequence that could be (or
    /// is) a tool call in this format.  Used during streaming to decide
    /// whether to buffer output.
    fn could_be_tool_call(&self, text: &str) -> bool;

    /// Attempt to parse complete tool calls from `message`.
    ///
    /// Returns `Ok(Some(json))` if tool calls were found and parsed (the
    /// JSON is a serialised `Vec<CalledFunctionParameters>` or a single
    /// `CalledFunctionParameters`).
    ///
    /// Returns `Ok(None)` if this parser doesn't match the message format,
    /// OR if the tool call is incomplete (still being generated).
    ///
    /// The caller will fall through to the next parser on `Ok(None)`.
    fn parse(&self, message: &str) -> Result<Option<String>>;

    /// The tool call format this parser handles.
    fn format(&self) -> ToolCallFormat;

    /// Build an llguidance grammar that constrains model output to a valid
    /// tool call in this format.  The grammar covers the **post-prefix**
    /// content (the prefix itself is already generated when grammar
    /// activation occurs).
    ///
    /// `text` is the full generated text up to the point of grammar
    /// activation - parsers like DeepSeek can use it to extract the tool
    /// name from the prefix.
    fn tool_call_grammar(&self, tools: &[Tool], text: &str) -> TopLevelGrammar;

    /// Build an llguidance grammar for a complete tool call in this format.
    fn required_tool_call_grammar(&self, tools: &[Tool]) -> TopLevelGrammar;
}

/// Static registry of all supported tool-call format parsers, tried in order.
///
/// **Order matters**: Gemma 4 must come before Qwen because `<|tool_call>`
/// contains `<tool_call>` as a substring.
static PARSERS: std::sync::LazyLock<Vec<Box<dyn ToolFormatParser>>> =
    std::sync::LazyLock::new(|| {
        vec![
            Box::new(atem::AtemParser),
            Box::new(inkling::InklingParser),
            Box::new(gemma4::Gemma4Parser),
            Box::new(liquid::LiquidParser),
            Box::new(llama::LlamaParser),
            Box::new(qwen::QwenParser::new(qwen::QWEN_WRAPPER)),
            Box::new(qwen::QwenParser::new(qwen::MIMO_WRAPPER)),
            Box::new(qwen::QwenParser::new(qwen::SEED_WRAPPER)),
            Box::new(qwen::QwenParser::new(qwen::AION_WRAPPER)),
            Box::new(k2_horizon::K2HorizonParser),
            Box::new(hunyuan::HunyuanParser),
            Box::new(apertus::ApertusParser),
            Box::new(mistral_nemo::MistralNemoParser),
            Box::new(mistral_args::MistralArgsParser),
            Box::new(deepseek::DeepSeekParser),
        ]
    });

/// Check whether `text` could contain a tool call prefix from any format a model of `format` is read for.
pub fn contains_tool_call_prefix(text: &str, format: Option<ToolCallFormat>) -> bool {
    parsers_for(format).any(|p| p.could_be_tool_call(text))
}

/// Whether `text` ends partway into a marker that opens a call, as models without a token for the marker write it.
pub fn ends_in_tool_call_start(text: &str) -> bool {
    [qwen::QWEN_WRAPPER.open, k2_horizon::CALLS_OPEN]
        .iter()
        .any(|open| (1..open.len()).any(|len| text.ends_with(&open[..len])))
}

/// Build a tool call grammar for the first matching format detected in
/// `text`.  Returns `None` if no format matches or if the format is not
/// yet ready for grammar activation (e.g. DeepSeek before the JSON fence).
pub fn build_tool_call_grammar(text: &str, tools: &[Tool]) -> Option<TopLevelGrammar> {
    continue_tool_call(None, text, tools)
}

/// [`build_tool_call_grammar`] for a model whose own `format` is known: formats may share their first marker.
pub(crate) fn continue_tool_call(
    format: Option<ToolCallFormat>,
    text: &str,
    tools: &[Tool],
) -> Option<TopLevelGrammar> {
    for parser in parsers_for(format) {
        if parser.could_be_tool_call(text) {
            // DeepSeek: wait until the JSON fence is present so we don't
            // activate grammar before the function name is complete.
            if parser.format() == ToolCallFormat::DeepSeek && !text.contains("```json\n") {
                return None;
            }
            return Some(parser.tool_call_grammar(tools, text));
        }
    }
    None
}

pub fn build_required_tool_call_grammar(
    format: Option<ToolCallFormat>,
    tools: &[Tool],
) -> TopLevelGrammar {
    if format == Some(ToolCallFormat::Harmony) {
        return harmony::required_tool_call_grammar(tools, false);
    }

    if let Some(format) = format {
        for parser in PARSERS.iter() {
            if parser.format() == format {
                return parser.required_tool_call_grammar(tools);
            }
        }
    }

    qwen::tool_call_grammar(qwen::QWEN_WRAPPER, tools, true)
}

/// Makes `grammar` start with `end`, the marker of a reasoning block that the reply is still in.
pub fn end_reasoning_first(grammar: &mut TopLevelGrammar, end: &str, tok_trie: &toktrie::TokTrie) {
    let Some(lark) = grammar
        .grammars
        .first_mut()
        .and_then(|grammar| grammar.lark_grammar.as_mut())
    else {
        return;
    };
    let end = match tok_trie.get_special_token(end) {
        Some(id) => format!("<[{id}]>"),
        None => lark_string(end),
    };
    let reply = lark.replacen("start:", "reply_after_reasoning:", 1);
    *lark = format!("start: {end} \"\\n\"* reply_after_reasoning\n{reply}");
}

const ANSWER_GRAMMAR: &str = "answer_after_reasoning";

/// Lets a reply under `grammar` open with a reasoning block of its own, which `grammar` does not shape.
pub fn allow_reasoning_first(grammar: &mut TopLevelGrammar, open: &str, close: &str) {
    let mut reply = ReplyGrammar::default();
    let block = format!("({} {})?", lark_string(open), reply.until(close));
    lead_with(grammar, reply, &block);
}

/// Lets a reply under `grammar` start with one token of each of `groups` in turn, which `grammar` does not shape.
pub fn allow_tokens_first(grammar: &mut TopLevelGrammar, groups: &[&[u32]]) {
    let one_of = |tokens: &&[u32]| {
        let tokens: Vec<_> = tokens.iter().map(|token| format!("<[{token}]>")).collect();
        format!("({})?", tokens.join(" | "))
    };
    let lead = groups.iter().map(one_of).collect::<Vec<_>>().join(" ");
    lead_with(grammar, ReplyGrammar::default(), &lead);
}

fn lead_with(grammar: &mut TopLevelGrammar, reply: ReplyGrammar, lead: &str) {
    let Some(answer) = grammar.grammars.first_mut() else {
        return;
    };
    let name = answer.name.get_or_insert_with(|| ANSWER_GRAMMAR.into());
    let mut reply = reply.build(&format!("{lead} @{name}"));
    // names are unique, and the answer's own rules may refer to its name
    reply.grammars[0].name = None;
    grammar.grammars.splice(0..0, reply.grammars);
}

/// Wrapper tokens the tokenizer has as special tokens become token references in `grammar`; others stay text.
pub fn specialize_tool_call_grammar(grammar: &mut TopLevelGrammar, tok_trie: &toktrie::TokTrie) {
    let Some(lark) = grammar
        .grammars
        .first_mut()
        .and_then(|grammar| grammar.lark_grammar.as_mut())
    else {
        return;
    };

    let tokens = REQUIRED_TOOL_CALL_CONTROL_TOKENS
        .iter()
        .filter_map(|&token| {
            let id = tok_trie.get_special_token(token)?;
            let is_reference = token.starts_with('<') && token.ends_with('>');
            Some((
                token,
                if is_reference {
                    token.to_string()
                } else {
                    format!("<[{id}]>")
                },
            ))
        })
        .collect::<Vec<_>>();
    if !tokens.is_empty() {
        *lark = specialize_strings(&specialize_until_rules(lark, &tokens), &tokens);
    }
}

/// The format of models whose replies are read whole; the others' calls are looked for in the text.
pub(crate) fn reply_format(format: ToolCallFormat) -> Option<&'static ReplyFormat> {
    match format {
        ToolCallFormat::KimiK3 => Some(&kimi_k3::KIMI_K3),
        ToolCallFormat::DeepSeekV32 => Some(&dsml::DEEPSEEK_V32),
        ToolCallFormat::DeepSeekV4 => Some(&dsml::DEEPSEEK_V4),
        ToolCallFormat::DeepSeekV41 => Some(&dsml::DEEPSEEK_V41),
        ToolCallFormat::MiniMaxText01 => Some(&minimax::MINIMAX_TEXT_01),
        ToolCallFormat::MiniMaxM1 => Some(&minimax::MINIMAX_M1),
        ToolCallFormat::MiniMaxM2 => Some(&minimax::MINIMAX_M2),
        ToolCallFormat::MiniMaxM3 => Some(&minimax::MINIMAX_M3),
        ToolCallFormat::Command3 => Some(&cohere::COMMAND_3),
        ToolCallFormat::Command4 => Some(&cohere::COMMAND_4),
        _ => None,
    }
}

/// The parsers in order, after the one of the model's own format: MiMo's calls look like Qwen's. Aion's is for its own
/// models only, since Granite 3 and Phi-4-mini write other calls after the same tag.
fn parsers_for(
    format: Option<ToolCallFormat>,
) -> impl Iterator<Item = &'static dyn ToolFormatParser> {
    let own = PARSERS
        .iter()
        .filter(move |parser| Some(parser.format()) == format);
    let any = PARSERS
        .iter()
        .filter(|parser| parser.format() != ToolCallFormat::Aion);
    own.chain(any).map(AsRef::as_ref)
}

/// Try each parser in order to extract tool calls from `message`.
/// Returns the original message unchanged if no parser matches.
pub fn process_model_specific_message(
    message: &str,
    format: Option<ToolCallFormat>,
) -> Result<String> {
    for parser in parsers_for(format) {
        if let Some(json) = parser.parse(message)? {
            return Ok(json);
        }
    }
    Ok(message.to_string())
}

pub fn extract_model_specific_message(
    message: &str,
    format: Option<ToolCallFormat>,
) -> Result<Option<(String, String)>> {
    for parser in parsers_for(format) {
        if let Some(json) = parser.parse(message)? {
            let text = strip_tool_call_segments(message, parser.format());
            return Ok(Some((json, text)));
        }
    }
    Ok(None)
}

fn strip_tool_call_segments(message: &str, format: ToolCallFormat) -> String {
    match format {
        ToolCallFormat::Qwen | ToolCallFormat::MiMo => {
            strip_delimited_segments(message, "<tool_call>", "</tool_call>")
        }
        ToolCallFormat::Seed => {
            strip_delimited_segments(message, SEED_TOOL_CALL_OPEN, SEED_TOOL_CALL_CLOSE)
        }
        ToolCallFormat::Aion => {
            strip_delimited_segments(message, AION_TOOL_CALL_OPEN, AION_TOOL_CALL_CLOSE)
        }
        ToolCallFormat::Gemma4 => strip_delimited_segments(message, "<|tool_call>", "<tool_call|>"),
        ToolCallFormat::DeepSeek => {
            strip_delimited_segments(message, "<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>")
        }
        ToolCallFormat::MistralNemo | ToolCallFormat::MistralArgs => {
            strip_from_first(message, mistral_args::CALL)
        }
        ToolCallFormat::Hunyuan => {
            strip_delimited_segments(message, "<tool_calls>", "</tool_calls>")
        }
        ToolCallFormat::Apertus => {
            strip_delimited_segments(message, apertus::TOOLS_OPEN, apertus::TOOLS_CLOSE)
        }
        ToolCallFormat::K2Horizon => {
            strip_delimited_segments(message, k2_horizon::CALLS_OPEN, k2_horizon::CALLS_CLOSE)
        }
        ToolCallFormat::Llama => strip_from_first(message, "<|python_tag|>"),
        ToolCallFormat::Liquid => {
            strip_delimited_segments(message, "<|tool_call_start|>", "<|tool_call_end|>")
        }
        ToolCallFormat::Atem => {
            strip_delimited_segments(message, "<atem:function_calls>", "</atem:function_calls>")
        }
        ToolCallFormat::Inkling => inkling::strip_calls(message),
        // read as whole replies
        _ => message.to_string(),
    }
}

fn strip_from_first(message: &str, start: &str) -> String {
    message
        .find(start)
        .map_or_else(|| message.to_string(), |pos| message[..pos].to_string())
}

fn strip_delimited_segments(message: &str, start: &str, end: &str) -> String {
    let mut rest = message;
    let mut out = String::new();
    while let Some(start_pos) = rest.find(start) {
        out.push_str(&rest[..start_pos]);
        let after_start = &rest[start_pos + start.len()..];
        let Some(end_pos) = after_start.find(end) else {
            return out;
        };
        rest = &after_start[end_pos + end.len()..];
    }
    out.push_str(rest);
    out
}

use llguidance::api::TopLevelGrammar;

use crate::{
    Tool,
    reasoning_parsers::{
        HarmonyContext, HarmonyToolCall,
        harmony::{HarmonyChannel, REASONING_TAGS},
    },
    tools::{ToolCallFormat, ToolCallResponse, ToolCallType, parsers},
};
use inference_mcp::CalledFunction;
use std::{borrow::Cow, collections::HashMap};
use uuid::Uuid;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ToolCallBoundary {
    ContinueCurrentMessage,
    StartNewMessage,
}

pub(crate) trait ToolCallStrategy: Send + Sync {
    fn observe_token(&mut self, token: u32, bytes: &[u8]);
    /// Bytes of observed tokens that no stop string can take back any more.
    fn observe_visible(&mut self, _bytes: &[u8]) {}
    /// Whether the strategy finds the calls itself, so that no text is searched for other models' formats.
    fn reads_whole_reply(&self) -> bool {
        false
    }
    /// Starts from what the prompt already opened of the reply.
    fn seed_from_prompt(&mut self, _prompt: &str) {}
    fn continuation_grammar(
        &mut self,
        text: Option<&str>,
        tools: &[Tool],
    ) -> Option<TopLevelGrammar>;
    fn required_grammar(&self, tools: &[Tool], boundary: ToolCallBoundary) -> TopLevelGrammar;
    fn required_boundary(&self) -> ToolCallBoundary {
        ToolCallBoundary::ContinueCurrentMessage
    }
    /// Whether the reply is where a required call has to go.
    fn required_is_due(&self) -> bool {
        false
    }
    fn has_reasoning(&self) -> bool {
        false
    }
    fn reasoning_tags(&self) -> Option<(&'static str, &'static str)> {
        None
    }
    fn is_reasoning(&self) -> bool {
        false
    }
    fn is_answering(&self) -> bool {
        false
    }
    /// Whether the reply still has to get to its answer: a response grammar holds only from there.
    fn has_answer_ahead(&self) -> bool {
        self.is_reasoning()
    }
    fn finalize(&mut self) {}
    fn content_delta(&mut self) -> Option<String> {
        None
    }
    fn reasoning_delta(&mut self) -> Option<String> {
        None
    }
    fn content(&self) -> Option<String> {
        None
    }
    fn reasoning_content(&self) -> Option<String> {
        None
    }
    fn has_tool_calls(&self) -> bool {
        false
    }
    fn stops_after_complete_tool_call(&self) -> bool {
        true
    }
    fn finalize_tool_calls(&mut self) -> Vec<ToolCallResponse> {
        Vec::new()
    }
}

pub(crate) struct TextToolCallStrategy {
    preferred_format: Option<ToolCallFormat>,
}

impl TextToolCallStrategy {
    pub(crate) fn new(preferred_format: Option<ToolCallFormat>) -> Self {
        Self { preferred_format }
    }
}

impl ToolCallStrategy for TextToolCallStrategy {
    fn observe_token(&mut self, _token: u32, _bytes: &[u8]) {}

    fn continuation_grammar(
        &mut self,
        text: Option<&str>,
        tools: &[Tool],
    ) -> Option<TopLevelGrammar> {
        parsers::continue_tool_call(self.preferred_format, text?, tools)
    }

    fn required_grammar(&self, tools: &[Tool], _boundary: ToolCallBoundary) -> TopLevelGrammar {
        parsers::build_required_tool_call_grammar(self.preferred_format, tools)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AtemMessage {
    Reasoning,
    Answer,
    Other,
}

pub(crate) struct AtemToolCallStrategy {
    bytes: Vec<u8>,
    // the message being written, None in its header and after its end
    message: Option<AtemMessage>,
    known_tools: HashMap<String, Tool>,
    emitted_content: String,
    emitted_reasoning: String,
    tool_calls_taken: bool,
}

impl AtemToolCallStrategy {
    pub(crate) fn new(tools: Option<&[Tool]>) -> Self {
        Self {
            bytes: Vec::new(),
            message: None,
            known_tools: tools
                .unwrap_or_default()
                .iter()
                .map(|tool| (tool.function.name.clone(), tool.clone()))
                .collect(),
            emitted_content: String::new(),
            emitted_reasoning: String::new(),
            tool_calls_taken: false,
        }
    }

    fn response(&self) -> parsers::atem::AtemResponse {
        let text = decode_streaming_utf8(&self.bytes);
        parsers::atem::parse_atem_response(&text).unwrap_or_default()
    }

    fn delta(emitted: &mut String, value: &str) -> Option<String> {
        let delta = value
            .strip_prefix(emitted.as_str())
            .unwrap_or(value)
            .to_string();
        *emitted = value.to_string();
        (!delta.is_empty()).then_some(delta)
    }

    fn read_marker(&mut self, token: &[u8]) {
        if parsers::atem::MESSAGE_ENDS.contains(&token) {
            self.message = None;
        } else if token == parsers::atem::MESSAGE_START.as_bytes() {
            let text = decode_streaming_utf8(&self.bytes);
            self.message = Some(match parsers::atem::channel_recipient(&text, text.len()) {
                Some("self") => AtemMessage::Reasoning,
                Some("user") | None => AtemMessage::Answer,
                Some(_) => AtemMessage::Other,
            });
        }
    }

    fn required_prefix(&self) -> &'static str {
        let text = decode_streaming_utf8(&self.bytes);
        if text.ends_with("<|start|>assistant") {
            return "";
        }
        let Some(message_start) = text.rfind("<|message|>") else {
            return "";
        };
        let closed = ["<|eom|>", "<|eot|>"]
            .into_iter()
            .filter_map(|token| text.rfind(token))
            .max()
            .is_some_and(|end| end > message_start);
        if closed {
            "<|start|>assistant"
        } else {
            "<|eom|><|start|>assistant"
        }
    }
}

impl ToolCallStrategy for AtemToolCallStrategy {
    fn observe_token(&mut self, _token: u32, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
        self.read_marker(bytes);
    }

    fn seed_from_prompt(&mut self, prompt: &str) {
        if self.bytes.is_empty() && prompt.ends_with(crate::chat_template::ATEM_USER_REPLY) {
            self.bytes
                .extend_from_slice(crate::chat_template::ATEM_USER_REPLY.as_bytes());
            self.message = Some(AtemMessage::Answer);
        }
    }

    fn continuation_grammar(
        &mut self,
        _text: Option<&str>,
        tools: &[Tool],
    ) -> Option<TopLevelGrammar> {
        let text = decode_streaming_utf8(&self.bytes);
        parsers::build_tool_call_grammar(&text, tools)
    }

    fn required_grammar(&self, tools: &[Tool], _boundary: ToolCallBoundary) -> TopLevelGrammar {
        parsers::atem::required_tool_call_grammar(tools, self.required_prefix())
    }

    fn has_reasoning(&self) -> bool {
        true
    }

    fn reasoning_tags(&self) -> Option<(&'static str, &'static str)> {
        Some(parsers::atem::REASONING_TAGS)
    }

    fn is_reasoning(&self) -> bool {
        self.message == Some(AtemMessage::Reasoning)
    }

    fn is_answering(&self) -> bool {
        self.message == Some(AtemMessage::Answer)
    }

    fn has_answer_ahead(&self) -> bool {
        !self.is_answering()
    }

    fn content_delta(&mut self) -> Option<String> {
        let content = self.response().content;
        Self::delta(&mut self.emitted_content, &content)
    }

    fn reasoning_delta(&mut self) -> Option<String> {
        let reasoning = self.response().reasoning;
        Self::delta(&mut self.emitted_reasoning, &reasoning)
    }

    fn content(&self) -> Option<String> {
        let content = self.response().content;
        (!content.is_empty()).then_some(content)
    }

    fn reasoning_content(&self) -> Option<String> {
        let reasoning = self.response().reasoning;
        (!reasoning.is_empty()).then_some(reasoning)
    }

    fn has_tool_calls(&self) -> bool {
        self.response()
            .tool_calls
            .iter()
            .any(|call| self.known_tools.contains_key(&call.name))
    }

    fn stops_after_complete_tool_call(&self) -> bool {
        false
    }

    fn finalize_tool_calls(&mut self) -> Vec<ToolCallResponse> {
        if self.tool_calls_taken {
            return Vec::new();
        }
        self.tool_calls_taken = true;
        self.response()
            .tool_calls
            .into_iter()
            .filter_map(|mut call| {
                let tool = self.known_tools.get(&call.name)?;
                parsers::atem::normalize_atem_arguments(&mut call, tool);
                Some(call)
            })
            .enumerate()
            .map(|(index, call)| ToolCallResponse {
                index,
                id: format!("call-{}", Uuid::new_v4()),
                tp: ToolCallType::Function,
                function: CalledFunction {
                    name: call.name,
                    arguments: call.arguments.to_string(),
                },
                namespace: None,
            })
            .collect()
    }
}

fn decode_streaming_utf8(bytes: &[u8]) -> Cow<'_, str> {
    let first_error = match std::str::from_utf8(bytes) {
        Ok(text) => return Cow::Borrowed(text),
        Err(error) => error,
    };
    if first_error.error_len().is_none() {
        return Cow::Borrowed(
            std::str::from_utf8(&bytes[..first_error.valid_up_to()])
                .expect("valid_up_to must identify valid UTF-8"),
        );
    }

    let mut decoded = String::with_capacity(bytes.len());
    let mut remaining = bytes;
    loop {
        match std::str::from_utf8(remaining) {
            Ok(text) => {
                decoded.push_str(text);
                break;
            }
            Err(error) => {
                decoded.push_str(
                    std::str::from_utf8(&remaining[..error.valid_up_to()])
                        .expect("valid_up_to must identify valid UTF-8"),
                );
                let Some(error_len) = error.error_len() else {
                    break;
                };
                decoded.push('\u{fffd}');
                remaining = &remaining[error.valid_up_to() + error_len..];
            }
        }
    }
    Cow::Owned(decoded)
}

#[derive(Default)]
pub(crate) struct HarmonyToolCallStrategy {
    context: HarmonyContext,
}

impl ToolCallStrategy for HarmonyToolCallStrategy {
    fn observe_token(&mut self, _token: u32, bytes: &[u8]) {
        self.context.process_token(bytes);
    }

    fn continuation_grammar(
        &mut self,
        _text: Option<&str>,
        tools: &[Tool],
    ) -> Option<TopLevelGrammar> {
        let context = &mut self.context;
        if !context.take_needs_grammar_activation() {
            return None;
        }
        let recipient = context
            .get_current_tool_call()
            .map(|(recipient, _)| recipient.to_string());
        Some(parsers::harmony::tool_call_grammar_for_tool(
            recipient.as_deref(),
            Some(tools),
        ))
    }

    fn required_grammar(&self, tools: &[Tool], boundary: ToolCallBoundary) -> TopLevelGrammar {
        parsers::harmony::required_tool_call_grammar(
            tools,
            matches!(boundary, ToolCallBoundary::StartNewMessage),
        )
    }

    fn required_boundary(&self) -> ToolCallBoundary {
        if self.context.current_channel().is_some() {
            ToolCallBoundary::StartNewMessage
        } else {
            ToolCallBoundary::ContinueCurrentMessage
        }
    }

    fn has_reasoning(&self) -> bool {
        true
    }

    fn reasoning_tags(&self) -> Option<(&'static str, &'static str)> {
        Some(REASONING_TAGS)
    }

    fn is_reasoning(&self) -> bool {
        self.context.open_channel() == Some(HarmonyChannel::Analysis)
    }

    fn is_answering(&self) -> bool {
        self.context.open_channel() == Some(HarmonyChannel::Final)
    }

    fn has_answer_ahead(&self) -> bool {
        !self.is_answering()
    }

    fn finalize(&mut self) {
        self.context.process_eos();
    }

    fn content_delta(&mut self) -> Option<String> {
        self.context.get_final_delta()
    }

    fn reasoning_delta(&mut self) -> Option<String> {
        self.context.get_reasoning_delta()
    }

    fn content(&self) -> Option<String> {
        self.context.final_content()
    }

    fn reasoning_content(&self) -> Option<String> {
        self.context.reasoning_content()
    }

    fn has_tool_calls(&self) -> bool {
        self.context.has_tool_call()
    }

    fn finalize_tool_calls(&mut self) -> Vec<ToolCallResponse> {
        harmony_tool_calls_to_responses(self.context.finalize_tool_calls())
    }
}

fn harmony_tool_calls_to_responses(calls: Vec<HarmonyToolCall>) -> Vec<ToolCallResponse> {
    calls
        .into_iter()
        .enumerate()
        .map(|(index, call)| ToolCallResponse {
            index,
            id: call.id,
            tp: ToolCallType::Function,
            function: CalledFunction {
                name: call.name,
                arguments: call.arguments,
            },
            namespace: None,
        })
        .collect()
}

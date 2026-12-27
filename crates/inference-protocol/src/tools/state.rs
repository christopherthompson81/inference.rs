use anyhow::Result;
use llguidance::api::TopLevelGrammar;

use crate::tools::{
    ToolCallFormat, ToolCallResponse, ToolCallingMatcher, ToolChoice, parsers,
    reply::ReplyToolCallStrategy,
    strategy::{
        AtemToolCallStrategy, HarmonyToolCallStrategy, TextToolCallStrategy, ToolCallStrategy,
    },
};

const REQUIRED_TOOL_CALL_DEADLINE_DIVISOR: usize = 4;
const REQUIRED_TOOL_CALL_DEADLINE_MIN_TOKENS: usize = 1024;
const REQUIRED_TOOL_CALL_DEADLINE_MAX_TOKENS: usize = 4096;

#[derive(Clone, Copy, Debug, Default)]
struct ToolObligation {
    satisfied: bool,
    forced: bool,
}

impl ToolObligation {
    fn unsatisfied(self, requires_tool_call: bool) -> bool {
        requires_tool_call && !self.satisfied
    }

    fn mark_satisfied(&mut self, requires_tool_call: bool) {
        if requires_tool_call {
            self.satisfied = true;
        }
    }

    fn should_force(
        self,
        requires_tool_call: bool,
        max_generation_len: usize,
        remaining: usize,
    ) -> bool {
        if !self.unsatisfied(requires_tool_call) || self.forced {
            return false;
        }
        remaining <= required_tool_call_deadline_tokens(max_generation_len)
    }

    fn mark_forced(&mut self) {
        self.forced = true;
    }

    fn clear_forced(&mut self) {
        self.forced = false;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ToolGrammarState {
    #[default]
    Inactive,
    Active {
        forced: bool,
    },
}

pub struct ToolCallParse {
    pub content: Option<String>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCallResponse>,
    pub tool_use_still_possible: bool,
    pub tool_use_is_done: bool,
}

impl ToolCallParse {
    fn empty(content: Option<String>) -> Self {
        Self {
            content,
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_use_still_possible: false,
            tool_use_is_done: false,
        }
    }
}

pub struct ToolCallState {
    matcher: ToolCallingMatcher,
    strategy: Box<dyn ToolCallStrategy>,
    grammar: ToolGrammarState,
    obligation: ToolObligation,
}

impl ToolCallState {
    /// Starts the parse from what the prompt already opened of the reply.
    pub fn seed_from_prompt(&mut self, prompt: &str) {
        self.strategy.seed_from_prompt(prompt);
    }

    pub fn new(
        tool_choice: ToolChoice,
        tools: Option<&[crate::Tool]>,
        preferred_format: Option<ToolCallFormat>,
    ) -> anyhow::Result<Self> {
        let matcher = ToolCallingMatcher::new_with_format(tool_choice, tools, preferred_format)?;
        let callable = matcher.tools().filter(|_| matcher.allows_tool_call());
        let strategy: Box<dyn ToolCallStrategy> = match preferred_format {
            Some(ToolCallFormat::Harmony) => Box::<HarmonyToolCallStrategy>::default(),
            Some(ToolCallFormat::Atem) => Box::new(AtemToolCallStrategy::new(callable)),
            _ => match preferred_format.and_then(parsers::reply_format) {
                Some(format) => Box::new(ReplyToolCallStrategy::new(
                    format,
                    callable.unwrap_or_default(),
                )),
                None => Box::new(TextToolCallStrategy::new(preferred_format)),
            },
        };
        Ok(Self {
            matcher,
            strategy,
            grammar: ToolGrammarState::Inactive,
            obligation: ToolObligation::default(),
        })
    }

    pub fn observe_token(&mut self, token: u32, bytes: &[u8]) {
        self.strategy.observe_token(token, bytes);
    }

    /// Bytes of observed tokens that no stop string can take back any more.
    pub fn observe_visible(&mut self, bytes: &[u8]) {
        self.strategy.observe_visible(bytes);
        if self.strategy.reads_whole_reply() && self.strategy.has_tool_calls() {
            self.obligation
                .mark_satisfied(self.matcher.requires_tool_call());
        }
    }

    /// Whether this state splits the whole reply itself, reasoning included.
    pub fn reads_whole_reply(&self) -> bool {
        self.strategy.reads_whole_reply()
    }

    /// The markers around the reasoning of a reply this state splits.
    pub fn reasoning_tags(&self) -> Option<(&'static str, &'static str)> {
        self.strategy.reasoning_tags()
    }

    pub fn is_reasoning(&self) -> bool {
        self.strategy.is_reasoning()
    }

    pub fn is_answering(&self) -> bool {
        self.strategy.is_answering()
    }

    /// Whether this state follows the reply to its answer, which is still ahead.
    pub fn has_answer_ahead(&self) -> bool {
        self.strategy.has_answer_ahead()
    }

    pub fn requires_special_tokens(&self) -> bool {
        true
    }

    pub fn has_reasoning(&self) -> bool {
        self.strategy.has_reasoning()
    }

    /// Whether this state shapes the next token: a tool grammar holds, or a required call is still owed (stop tokens
    /// are blocked and a grammar may be forced). Otherwise it only reads the text, and any sampler may run.
    pub fn constrains_sampling(&self) -> bool {
        self.grammar != ToolGrammarState::Inactive || self.required_tool_call_unsatisfied()
    }

    pub fn required_tool_call_unsatisfied(&self) -> bool {
        self.obligation
            .unsatisfied(self.matcher.requires_tool_call())
    }

    pub fn content_delta(&mut self) -> Option<String> {
        self.strategy.content_delta()
    }

    pub fn reasoning_delta(&mut self) -> Option<String> {
        self.strategy.reasoning_delta()
    }

    pub fn content(&self) -> Option<String> {
        self.strategy.content()
    }

    pub fn reasoning_content(&self) -> Option<String> {
        self.strategy.reasoning_content()
    }

    pub fn finalize(&mut self) {
        self.strategy.finalize();
    }

    pub fn maybe_activate_continuation_grammar(
        &mut self,
        text: Option<&str>,
    ) -> Option<TopLevelGrammar> {
        if self.grammar != ToolGrammarState::Inactive || !self.matcher.allows_tool_call() {
            return None;
        }
        let tools = self.matcher.tools()?;
        self.strategy.continuation_grammar(text, tools)
    }

    pub fn maybe_force_required_grammar(
        &mut self,
        remaining: usize,
        max_generation_len: usize,
        force_now: bool,
    ) -> Option<TopLevelGrammar> {
        if self.grammar != ToolGrammarState::Inactive {
            return None;
        }
        let requires_tool_call = self.matcher.requires_tool_call();
        if !self.obligation.unsatisfied(requires_tool_call)
            || (!force_now
                && !self.strategy.required_is_due()
                && !self
                    .obligation
                    .should_force(requires_tool_call, max_generation_len, remaining))
        {
            return None;
        }
        let tools = self.matcher.tools()?;
        let boundary = self.strategy.required_boundary();
        Some(self.strategy.required_grammar(tools, boundary))
    }

    pub fn required_tool_call_deadline_status(
        generated: usize,
        max_generation_len: usize,
    ) -> (usize, usize, usize) {
        let deadline = required_tool_call_deadline_tokens(max_generation_len);
        let remaining = max_generation_len.saturating_sub(generated);
        (generated, remaining, deadline)
    }

    pub fn mark_grammar_active(&mut self, forced: bool) {
        self.grammar = ToolGrammarState::Active { forced };
        if forced {
            self.obligation.mark_forced();
        }
    }

    pub fn clear_active_grammar(&mut self) -> bool {
        let ToolGrammarState::Active { forced } = self.grammar else {
            return false;
        };
        self.grammar = ToolGrammarState::Inactive;
        if forced || self.strategy.has_tool_calls() {
            self.obligation
                .mark_satisfied(self.matcher.requires_tool_call());
        }
        self.obligation.clear_forced();
        true
    }

    pub fn is_stop_token_blocked(
        &self,
        tok: u32,
        eos_tok: Option<&[u32]>,
        stop_tokens: &[u32],
    ) -> bool {
        self.obligation
            .unsatisfied(self.matcher.requires_tool_call())
            && (eos_tok.is_some_and(|tokens| tokens.contains(&tok)) || stop_tokens.contains(&tok))
    }

    pub fn prefix_status(&self, message_prefix: &str) -> Result<(bool, bool)> {
        if self.strategy.reads_whole_reply() {
            return Ok((false, false));
        }
        self.matcher.prefix_could_be_tool(message_prefix)
    }

    pub fn stops_after_complete_tool_call(&self) -> bool {
        self.strategy.stops_after_complete_tool_call()
    }

    pub fn complete_if_tool_call(
        &mut self,
        message: &str,
    ) -> anyhow::Result<Vec<ToolCallResponse>> {
        let calls = self.matcher.get_call(message)?;
        if !calls.is_empty() {
            self.obligation
                .mark_satisfied(self.matcher.requires_tool_call());
        }
        Ok(calls)
    }

    pub fn parse_streaming(
        &mut self,
        content_delta: Option<String>,
        raw_delta: &str,
        parser_text: Option<&str>,
        has_external_reasoning: bool,
        is_done: bool,
    ) -> Result<ToolCallParse> {
        if self.strategy.has_reasoning() {
            if is_done && self.strategy.has_tool_calls() {
                self.obligation
                    .mark_satisfied(self.matcher.requires_tool_call());
                return Ok(ToolCallParse {
                    content: content_delta,
                    reasoning_content: None,
                    tool_calls: self.strategy.finalize_tool_calls(),
                    tool_use_still_possible: false,
                    tool_use_is_done: true,
                });
            }
            return Ok(ToolCallParse::empty(content_delta));
        }

        let visible_text = match content_delta {
            Some(content_delta) => content_delta,
            None if has_external_reasoning => return Ok(ToolCallParse::empty(None)),
            None => raw_delta.to_string(),
        };
        let parse_text = parser_text.unwrap_or(&visible_text);
        let (tool_use_still_possible, tool_use_is_done) =
            self.matcher.prefix_could_be_tool(parse_text)?;
        // text before the call that is still owed
        if !is_done && self.required_tool_call_unsatisfied() && !tool_use_is_done {
            return Ok(ToolCallParse {
                tool_use_still_possible,
                ..ToolCallParse::empty(Some(visible_text))
            });
        }
        let (mut content, tool_calls) = self.matcher.get_call_with_content(parse_text)?;
        if parser_text.is_some() && tool_calls.is_empty() {
            content = self.matcher.get_call_with_content(&visible_text)?.0;
        }
        if !tool_calls.is_empty() {
            self.obligation
                .mark_satisfied(self.matcher.requires_tool_call());
        }
        Ok(ToolCallParse {
            content,
            reasoning_content: None,
            tool_use_still_possible,
            tool_use_is_done: tool_use_is_done || !tool_calls.is_empty(),
            tool_calls,
        })
    }

    pub fn finalize_for_response(
        &mut self,
        raw_text: &str,
        parsed_content: Option<String>,
        reasoning_content: Option<String>,
        parser_text: Option<&str>,
    ) -> Result<ToolCallParse> {
        if self.strategy.has_reasoning() {
            let tool_calls = self.strategy.finalize_tool_calls();
            if !tool_calls.is_empty() {
                self.obligation
                    .mark_satisfied(self.matcher.requires_tool_call());
            }
            return Ok(ToolCallParse {
                content: self.strategy.content(),
                reasoning_content: self.strategy.reasoning_content(),
                tool_use_still_possible: false,
                tool_use_is_done: !tool_calls.is_empty(),
                tool_calls,
            });
        }

        let visible_text = parsed_content.unwrap_or_else(|| raw_text.to_string());
        let parse_text = parser_text.unwrap_or(&visible_text);
        let (mut content, tool_calls) = self.matcher.get_call_with_content(parse_text)?;
        if parser_text.is_some() && tool_calls.is_empty() {
            content = self.matcher.get_call_with_content(&visible_text)?.0;
        }
        if !tool_calls.is_empty() {
            self.obligation
                .mark_satisfied(self.matcher.requires_tool_call());
        }
        Ok(ToolCallParse {
            content,
            reasoning_content,
            tool_use_still_possible: false,
            tool_use_is_done: !tool_calls.is_empty(),
            tool_calls,
        })
    }
}

pub fn required_tool_call_deadline_tokens(max_generation_len: usize) -> usize {
    (max_generation_len / REQUIRED_TOOL_CALL_DEADLINE_DIVISOR).clamp(
        REQUIRED_TOOL_CALL_DEADLINE_MIN_TOKENS,
        REQUIRED_TOOL_CALL_DEADLINE_MAX_TOKENS,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::NamedFunctionToolChoice;
    use crate::{Function, Tool, ToolType};
    use serde_json::json;

    fn tool(name: &str) -> Tool {
        Tool::from(Function {
            name: name.to_string(),
            ..Default::default()
        })
    }

    fn lark(grammar: &TopLevelGrammar) -> &str {
        grammar.grammars[0].lark_grammar.as_ref().unwrap()
    }

    // An optional tool call leaves sampling free until its grammar starts; a required one holds it until satisfied
    #[test]
    fn only_an_active_grammar_or_an_owed_call_constrains_sampling() {
        let tools = vec![tool("get_weather")];
        let mut auto = ToolCallState::new(ToolChoice::Auto, Some(&tools), None).unwrap();
        assert!(!auto.constrains_sampling());
        auto.mark_grammar_active(false);
        assert!(auto.constrains_sampling());
        assert!(auto.clear_active_grammar());
        assert!(!auto.constrains_sampling());

        let required = ToolCallState::new(ToolChoice::Required, Some(&tools), None).unwrap();
        assert!(required.constrains_sampling());
    }

    #[test]
    fn auto_text_prefix_tool_call_activates_continuation_grammar() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(ToolChoice::Auto, Some(&tools), None).unwrap();

        let grammar = state
            .maybe_activate_continuation_grammar(Some("<tool_call>"))
            .unwrap();

        assert!(lark(&grammar).contains("json_call"));
        assert_eq!(grammar.grammars.len(), 2);
    }

    // Granite 3's calls have no closing tag and Phi-4-mini's are a list: neither is Aion's, whose tags they share
    #[test]
    fn granite_and_phi_calls_are_left_as_text() {
        const GRANITE: &str =
            r#"<|tool_call|>[{"name": "get_weather", "arguments": {"city": "Paris"}}]"#;
        let tools = vec![tool("get_weather")];
        for reply in [GRANITE.to_string(), format!("{GRANITE}<|/tool_call|>")] {
            let mut state = ToolCallState::new(ToolChoice::Auto, Some(&tools), None).unwrap();
            for end in 1..=reply.len() {
                let text = &reply[..end];
                assert!(
                    state
                        .maybe_activate_continuation_grammar(Some(text))
                        .is_none(),
                    "{text}"
                );
                let held = text.ends_with('<');
                assert_eq!(state.prefix_status(text).unwrap(), (held, false), "{text}");
            }
            let parsed = state
                .finalize_for_response(&reply, None, None, None)
                .unwrap();
            assert!(parsed.tool_calls.is_empty());
            assert_eq!(parsed.content.as_deref(), Some(reply.as_str()));
        }
    }

    #[test]
    fn aion_calls_are_read_where_the_format_is_known() {
        let tools = vec![tool("get_weather")];
        let format = Some(ToolCallFormat::Aion);
        let mut state = ToolCallState::new(ToolChoice::Auto, Some(&tools), format).unwrap();
        let open = "<|tool_call|>";
        assert_eq!(state.prefix_status(open).unwrap(), (true, false));
        let grammar = state.maybe_activate_continuation_grammar(Some(open));
        assert!(lark(&grammar.unwrap()).contains("<|/tool_call|>"));
        let reply = format!(
            r#"{open}{{"name": "get_weather", "arguments": {{"city": "Paris"}}}}<|/tool_call|>"#
        );
        assert!(state.prefix_status(&reply).unwrap().1);
        let parsed = state
            .finalize_for_response(&reply, None, None, None)
            .unwrap();
        assert_eq!(
            parsed.tool_calls[0].function.arguments,
            r#"{"city":"Paris"}"#
        );
        assert_eq!(parsed.content, None);
    }

    #[test]
    fn tool_call_choice_none_does_not_activate_continuation_grammar() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(ToolChoice::None, Some(&tools), None).unwrap();

        assert!(
            state
                .maybe_activate_continuation_grammar(Some("<tool_call>"))
                .is_none()
        );
    }

    #[test]
    fn atem_tool_call_choice_none_does_not_return_calls() {
        let tools = vec![tool("get_weather")];
        let mut state =
            ToolCallState::new(ToolChoice::None, Some(&tools), Some(ToolCallFormat::Atem)).unwrap();
        state.observe_token(
            0,
            b" to=get_weather<|message|><atem:function_calls><atem:invoke name=\"get_weather\"></atem:invoke></atem:function_calls><|eot|>",
        );

        let parsed = state.parse_streaming(None, "", None, false, true).unwrap();
        assert!(parsed.tool_calls.is_empty());
    }

    #[test]
    fn required_tool_call_deadline_forces_text_grammar() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(
            ToolChoice::Required,
            Some(&tools),
            Some(ToolCallFormat::Gemma4),
        )
        .unwrap();

        let grammar = state
            .maybe_force_required_grammar(2048, 8192, false)
            .unwrap();

        assert!(lark(&grammar).contains("start: <|tool_call> tool_call_body"));
    }

    #[test]
    fn required_harmony_tool_call_deadline_forces_native_grammar() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(
            ToolChoice::Required,
            Some(&tools),
            Some(ToolCallFormat::Harmony),
        )
        .unwrap();

        let grammar = state
            .maybe_force_required_grammar(8192, 8192, true)
            .unwrap();

        assert!(lark(&grammar).contains("<|channel|>"));
        assert!(lark(&grammar).contains("commentary to=functions.get_weather "));
    }

    #[test]
    fn harmony_strategy_separates_reasoning_content_and_tools() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(
            ToolChoice::Auto,
            Some(&tools),
            Some(ToolCallFormat::Harmony),
        )
        .unwrap();
        let tokens: &[&[u8]] = &[
            b"<|channel|>",
            b"analysis",
            b"<|message|>",
            b"checking",
            b"<|end|>",
            b"<|start|>",
            b"assistant",
            b" to=functions.get_weather",
            b"<|channel|>",
            b"commentary",
            b" ",
            b"<|constrain|>",
            b"json",
            b"<|message|>",
            br#"{"city":"Paris"}"#,
            b"<|call|>",
        ];
        for token in tokens {
            state.observe_token(0, token);
        }

        assert_eq!(state.reasoning_delta().as_deref(), Some("checking"));
        let parsed = state.parse_streaming(None, "", None, false, true).unwrap();
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].function.name, "get_weather");
        assert_eq!(
            parsed.tool_calls[0].function.arguments,
            r#"{"city":"Paris"}"#
        );
    }

    #[test]
    fn atem_reply_opened_by_the_prompt_is_content() {
        let mut state =
            ToolCallState::new(ToolChoice::None, None, Some(ToolCallFormat::Atem)).unwrap();
        state.seed_from_prompt("<|start|>assistant to=user<|message|>");
        state.observe_token(0, b"Hello");
        assert_eq!(state.content_delta().as_deref(), Some("Hello"));
        state.observe_token(0, b" there<|eot|>");
        assert_eq!(state.content().as_deref(), Some("Hello there"));
        assert_eq!(state.reasoning_content(), None);
    }

    #[test]
    fn atem_strategy_separates_reasoning_content_and_tools() {
        let tools = vec![tool("get_weather")];
        let mut state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Atem)).unwrap();
        let output = b" to=self<|message|>checking<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls><atem:invoke name=\"get_weather\"><atem:parameter name=\"city\">Paris</atem:parameter></atem:invoke></atem:function_calls><|eot|>";
        state.observe_token(0, output);

        assert_eq!(state.reasoning_delta().as_deref(), Some("checking"));
        let parsed = state.parse_streaming(None, "", None, false, true).unwrap();
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].function.name, "get_weather");
        assert_eq!(
            parsed.tool_calls[0].function.arguments,
            r#"{"city":"Paris"}"#
        );
    }

    #[test]
    fn atem_commentary_before_a_call_is_content() {
        let tools = vec![tool("get_weather")];
        let mut state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Atem)).unwrap();
        state.observe_token(0, b" to=commentary<|message|>Looking it up");
        assert_eq!(state.content_delta().as_deref(), Some("Looking it up"));
        state.observe_token(0, b"<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls><atem:invoke name=\"get_weather\"></atem:invoke></atem:function_calls><|eot|>");
        assert_eq!(state.content().as_deref(), Some("Looking it up"));
        assert_eq!(state.reasoning_content(), None);
        let parsed = state.parse_streaming(None, "", None, false, true).unwrap();
        assert_eq!(parsed.tool_calls.len(), 1);
    }

    #[test]
    fn atem_streaming_buffers_a_split_multibyte_character() {
        let mut state =
            ToolCallState::new(ToolChoice::Auto, None, Some(ToolCallFormat::Atem)).unwrap();
        state.observe_token(0, b" to=user<|message|>abc");
        assert_eq!(state.content_delta().as_deref(), Some("abc"));

        state.observe_token(0, &[0xc3]);
        assert_eq!(state.content_delta(), None);

        state.observe_token(0, &[0xa9]);
        assert_eq!(state.content_delta().as_deref(), Some("\u{e9}"));
        assert_eq!(state.content().as_deref(), Some("abc\u{e9}"));
    }

    #[test]
    fn atem_streaming_replaces_invalid_utf8_without_replacing_an_incomplete_tail() {
        let mut state =
            ToolCallState::new(ToolChoice::Auto, None, Some(ToolCallFormat::Atem)).unwrap();
        state.observe_token(0, b" to=user<|message|>abc\xff\xc3");
        assert_eq!(state.content_delta().as_deref(), Some("abc\u{fffd}"));

        state.observe_token(0, &[0xa9]);
        assert_eq!(state.content_delta().as_deref(), Some("\u{e9}"));
        assert_eq!(state.content().as_deref(), Some("abc\u{fffd}\u{e9}"));
    }

    #[test]
    fn atem_waits_for_turn_end_and_returns_parallel_calls() {
        let tools = vec![tool("get_weather"), tool("search")];
        let mut state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Atem)).unwrap();
        let first = " to=get_weather<|message|><atem:function_calls><atem:invoke name=\"get_weather\"></atem:invoke></atem:function_calls>";
        state.observe_token(0, first.as_bytes());

        assert_eq!(state.prefix_status(first).unwrap(), (false, true));
        assert!(!state.stops_after_complete_tool_call());

        state.observe_token(
            0,
            b"<|eom|><|start|>assistant to=search<|message|><atem:function_calls><atem:invoke name=\"search\"></atem:invoke></atem:function_calls><|eot|>",
        );
        let parsed = state.finalize_for_response("", None, None, None).unwrap();

        assert_eq!(parsed.tool_calls.len(), 2);
        assert_eq!(parsed.tool_calls[0].function.name, "get_weather");
        assert_eq!(parsed.tool_calls[1].function.name, "search");
    }

    #[test]
    fn atem_continuation_grammar_activates_once_per_wrapper() {
        let tools = vec![tool("get_weather"), tool("search")];
        let mut state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Atem)).unwrap();
        state.observe_token(0, b" to=get_weather<|message|><atem:function_calls>");
        assert!(state.maybe_activate_continuation_grammar(None).is_some());
        state.mark_grammar_active(false);
        state.observe_token(
            0,
            b"<atem:invoke name=\"get_weather\"></atem:invoke></atem:function_calls>",
        );
        assert!(state.clear_active_grammar());
        assert!(state.maybe_activate_continuation_grammar(None).is_none());

        state.observe_token(
            0,
            b"<|eom|><|start|>assistant to=search<|message|><atem:function_calls>",
        );
        assert!(state.maybe_activate_continuation_grammar(None).is_some());
    }

    #[test]
    fn atem_named_choice_uses_native_required_grammar() {
        let tools = vec![tool("get_weather"), tool("search")];
        let choice = ToolChoice::NamedFunction(NamedFunctionToolChoice {
            tp: ToolType::Function,
            name: "search".to_string(),
        });
        let mut state =
            ToolCallState::new(choice, Some(&tools), Some(ToolCallFormat::Atem)).unwrap();

        let grammar = state
            .maybe_force_required_grammar(8192, 8192, true)
            .unwrap();
        let lark = grammar.grammars[0].lark_grammar.as_ref().unwrap();
        assert!(lark.contains("to=search"));
        assert!(!lark.contains("to=get_weather"));
    }

    #[test]
    fn completed_atem_grammar_satisfies_required_choice_before_eos() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(
            ToolChoice::Required,
            Some(&tools),
            Some(ToolCallFormat::Atem),
        )
        .unwrap();
        state.mark_grammar_active(true);
        state.observe_token(
            0,
            b" to=get_weather<|message|><atem:function_calls><atem:invoke name=\"get_weather\"></atem:invoke></atem:function_calls",
        );

        assert!(state.clear_active_grammar());
        assert!(!state.required_tool_call_unsatisfied());

        state.observe_token(0, b">");
        assert_eq!(
            state
                .finalize_for_response("", None, None, None)
                .unwrap()
                .tool_calls
                .len(),
            1
        );
    }

    #[test]
    fn forced_atem_call_closes_an_open_reasoning_message() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(
            ToolChoice::Required,
            Some(&tools),
            Some(ToolCallFormat::Atem),
        )
        .unwrap();
        state.observe_token(0, b" to=self<|message|>still thinking");

        let grammar = state.maybe_force_required_grammar(0, 8192, true).unwrap();
        let lark = grammar.grammars[0].lark_grammar.as_ref().unwrap();
        assert!(lark.contains(r#""<|eom|>" "<|start|>" "assistant to=get_weather""#));
    }

    #[test]
    fn forced_atem_call_reuses_an_emitted_assistant_boundary() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(
            ToolChoice::Required,
            Some(&tools),
            Some(ToolCallFormat::Atem),
        )
        .unwrap();
        state.observe_token(0, b" to=self<|message|>done<|eom|><|start|>assistant");

        let grammar = state.maybe_force_required_grammar(0, 8192, true).unwrap();
        let lark = grammar.grammars[0].lark_grammar.as_ref().unwrap();
        assert!(lark.contains(r#"" to=get_weather""#));
        assert!(!lark.contains(r#""<|start|>""#));
    }

    #[test]
    fn stop_token_under_required_tool_call_is_blocked() {
        let tools = vec![tool("get_weather")];
        let state = ToolCallState::new(ToolChoice::Required, Some(&tools), None).unwrap();

        assert!(state.is_stop_token_blocked(2, Some(&[2]), &[]));
        assert!(state.is_stop_token_blocked(9, None, &[9]));
    }

    #[test]
    fn grammar_completion_deactivates_tool_grammar_state() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(ToolChoice::Auto, Some(&tools), None).unwrap();

        state.mark_grammar_active(false);

        assert!(state.clear_active_grammar());
        assert!(!state.clear_active_grammar());
    }

    #[test]
    fn completed_tool_call_satisfies_required_obligation() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(ToolChoice::Required, Some(&tools), None).unwrap();

        let calls = state
            .complete_if_tool_call(r#"{"name":"get_weather","parameters":{"city":"Paris"}}"#)
            .unwrap();

        assert_eq!(calls.len(), 1);
        assert!(!state.required_tool_call_unsatisfied());
    }

    #[test]
    fn named_tool_choice_narrows_allowed_tool_name_and_schema() {
        let tools = vec![tool("get_weather"), tool("search")];
        let choice = ToolChoice::NamedFunction(NamedFunctionToolChoice {
            tp: ToolType::Function,
            name: "search".to_string(),
        });
        let mut state = ToolCallState::new(choice, Some(&tools), None).unwrap();

        let grammar = state
            .maybe_force_required_grammar(8192, 8192, true)
            .unwrap();
        let schema = grammar.grammars[1].json_schema.as_ref().unwrap();
        let names = schema["properties"]["name"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_str().unwrap())
            .collect::<Vec<_>>();

        assert_eq!(names, vec!["search"]);
    }

    #[test]
    fn text_before_an_owed_call_streams_as_content() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(ToolChoice::Required, Some(&tools), None).unwrap();

        let parsed = state
            .parse_streaming(None, "Before ", None, false, false)
            .unwrap();

        assert_eq!(parsed.content, Some("Before ".to_string()));
        assert!(state.required_tool_call_unsatisfied());
    }

    #[test]
    fn freeform_text_before_forced_text_tool_call_is_preserved() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(ToolChoice::Required, Some(&tools), None).unwrap();

        let parsed = state
            .finalize_for_response(
                r#"Before <tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>"#,
                None,
                None,
                None,
            )
            .unwrap();

        assert_eq!(parsed.content, Some("Before ".to_string()));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(
            parsed.tool_calls[0].function.arguments,
            json!({"city":"Paris"}).to_string()
        );
    }

    #[test]
    fn text_tool_strategy_parses_a_hidden_stop_delimiter_without_exposing_it() {
        let tools = vec![tool("get_weather")];
        let visible = r#"<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}"#;
        let parser_text = format!("{visible}</tool_call>");

        let mut final_state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Qwen)).unwrap();
        let parsed = final_state
            .finalize_for_response(visible, None, None, Some(&parser_text))
            .unwrap();
        assert_eq!(parsed.content, None);
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].function.name, "get_weather");

        let mut streaming_state =
            ToolCallState::new(ToolChoice::Auto, Some(&tools), Some(ToolCallFormat::Qwen)).unwrap();
        let parsed = streaming_state
            .parse_streaming(
                Some(visible.to_string()),
                visible,
                Some(&parser_text),
                false,
                true,
            )
            .unwrap();
        assert_eq!(parsed.content, None);
        assert_eq!(parsed.tool_calls.len(), 1);
    }

    #[test]
    fn hidden_parser_text_is_not_returned_when_no_tool_call_matches() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(ToolChoice::Auto, Some(&tools), None).unwrap();

        let parsed = state
            .finalize_for_response(
                "ordinary response",
                None,
                None,
                Some("ordinary response<STOP_BOUNDARY>"),
            )
            .unwrap();

        assert_eq!(parsed.content.as_deref(), Some("ordinary response"));
        assert!(parsed.tool_calls.is_empty());
    }

    #[test]
    fn hunyuan_partial_prefix_activates_before_merged_array_token() {
        let tools = vec![tool("get_weather")];
        let mut state = ToolCallState::new(
            ToolChoice::Auto,
            Some(&tools),
            Some(ToolCallFormat::Hunyuan),
        )
        .unwrap();

        let grammar = state
            .maybe_activate_continuation_grammar(Some("<tool_calls"))
            .expect("Hunyuan grammar must activate before the merged `>[` token");

        assert!(lark(&grammar).contains(r#"start: ">" @json_body "</tool_calls>""#));
    }
}

//! Whole replies against the goldens of `scripts/reply_format_reference.py`: read at once and in every split, cut off
//! anywhere, given back as history, and written under the grammar of a forced call.

use std::sync::Arc;

use either::Either;
use indexmap::IndexMap;
use llguidance::api::TopLevelGrammar;
use serde_json::json;

use super::{ToolCallFormat, ToolCallState, ToolChoice, specialize_tool_call_grammar};
use crate::{
    Tool,
    chat_template::{ChatTemplateValue, apply_chat_template_to, template_tool_call_format},
    request::MessageContent,
};

struct Model {
    golden: &'static str,
    format: ToolCallFormat,
    /// The template that gives a call back to the model, from the workspace's `crates`.
    template: Option<&'static str>,
    /// The markup's own tokens; none of it may show in what a client gets.
    tokens: &'static [&'static str],
}

impl Model {
    /// Whether the grammar takes `reply` as the model writes it.
    fn can_force(&self, reply: &Reply, tools: &[Tool], special: bool) -> bool {
        let is_strict = tools[0].function.strict == Some(true);
        let is_out_of_reach = match (self.format, reply.name.as_str()) {
            // ends a string at the first closing tag, which the reader does not
            (ToolCallFormat::MiniMaxM2, "lookalikes in a string") => true,
            // text up to a special token holds none, and only a strict schema tells of nested tags
            (ToolCallFormat::MiniMaxM3, "nested values") => special && !is_strict,
            _ => false,
        };
        reply.written && !reply.calls.is_empty() && !is_out_of_reach
    }
}

const DSML_TOKENS: &[&str] = &["｜DSML｜"];

const COHERE_TOKENS: &[&str] = &[
    "<|START_THINKING|>",
    "<|END_THINKING|>",
    "<|START_RESPONSE|>",
    "<|END_RESPONSE|>",
    "<|START_TEXT|>",
    "<|END_TEXT|>",
    "<|START_ACTION|>",
    "<|END_ACTION|>",
    "<co>",
    "</co: ",
];

const MODELS: &[Model] = &[
    Model {
        golden: "kimi_k3",
        format: ToolCallFormat::KimiK3,
        template: Some("inference-models-deepseek/src/prompts/kimi_k3.jinja"),
        tokens: &["<|open|>", "<|close|>", "<|sep|>"],
    },
    Model {
        golden: "deepseek_v32",
        format: ToolCallFormat::DeepSeekV32,
        template: Some("inference-models-deepseek/src/prompts/deepseek_v32.jinja"),
        tokens: DSML_TOKENS,
    },
    Model {
        golden: "deepseek_v4",
        format: ToolCallFormat::DeepSeekV4,
        template: Some("inference-models-deepseek/src/prompts/deepseek_v4.jinja"),
        tokens: DSML_TOKENS,
    },
    Model {
        golden: "deepseek_v41",
        format: ToolCallFormat::DeepSeekV41,
        template: Some("inference-protocol/testdata/reply_goldens/deepseek_v41.jinja"),
        tokens: DSML_TOKENS,
    },
    Model {
        golden: "minimax_text_01",
        format: ToolCallFormat::MiniMaxText01,
        template: None,
        tokens: &["<function_call>"],
    },
    Model {
        golden: "minimax_m1",
        format: ToolCallFormat::MiniMaxM1,
        template: None,
        tokens: &["<think>", "</think>", "<tool_calls>", "</tool_calls>"],
    },
    Model {
        golden: "minimax_m2",
        format: ToolCallFormat::MiniMaxM2,
        template: Some("inference-protocol/testdata/reply_goldens/minimax_m2.jinja"),
        tokens: &["<minimax:tool_call>", "</minimax:tool_call>"],
    },
    Model {
        golden: "minimax_m3",
        format: ToolCallFormat::MiniMaxM3,
        template: Some("inference-protocol/testdata/reply_goldens/minimax_m3.jinja"),
        tokens: &["]<]minimax[>[", "<mm:think>", "</mm:think>"],
    },
    Model {
        golden: "command_3",
        format: ToolCallFormat::Command3,
        template: Some("inference-protocol/testdata/reply_goldens/command_3.jinja"),
        tokens: COHERE_TOKENS,
    },
    Model {
        golden: "command_4",
        format: ToolCallFormat::Command4,
        template: Some("inference-protocol/testdata/reply_goldens/command_4.jinja"),
        tokens: COHERE_TOKENS,
    },
];

#[derive(inference_json::FromJson)]
struct Golden {
    tools: Vec<Tool>,
    replies: Vec<Reply>,
}

#[derive(Clone, inference_json::FromJson)]
struct Reply {
    name: String,
    opened: String,
    reply: String,
    reasoning: String,
    content: String,
    calls: Vec<Call>,
    written: bool,
}

#[derive(Clone, Debug, PartialEq, inference_json::FromJson)]
struct Call {
    name: String,
    arguments: String,
}

type Parts = (String, String, Vec<Call>);

impl Reply {
    fn parts(&self) -> Parts {
        (
            self.reasoning.clone(),
            self.content.clone(),
            self.calls.clone(),
        )
    }
}

fn crates_file(path: &str) -> String {
    let path = format!("{}/../{path}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{path}: {error}"))
}

fn golden(model: &Model) -> Golden {
    let text = crates_file(&format!(
        "inference-protocol/testdata/reply_goldens/{}.json",
        model.golden
    ));
    let golden: Golden = serde_json::from_str(&text).unwrap();
    assert!(!golden.replies.is_empty());
    golden
}

fn state(model: &Model, choice: ToolChoice, tools: &[Tool], opened: &str) -> ToolCallState {
    let mut state = ToolCallState::new(choice, Some(tools), Some(model.format)).unwrap();
    state.seed_from_prompt(opened);
    state
}

fn feed(state: &mut ToolCallState, bytes: &[u8]) {
    state.observe_token(0, bytes);
    state.observe_visible(bytes);
}

/// What a streaming client puts together from `chunks`.
fn stream<'a>(mut state: ToolCallState, chunks: impl Iterator<Item = &'a [u8]>) -> Parts {
    let (mut reasoning, mut content) = (String::new(), String::new());
    for chunk in chunks {
        feed(&mut state, chunk);
        reasoning.extend(state.reasoning_delta());
        let delta = state.content_delta();
        let parsed = state
            .parse_streaming(delta, "", None, false, false)
            .unwrap();
        assert!(parsed.tool_calls.is_empty() && !parsed.tool_use_still_possible);
        content.extend(parsed.content);
    }
    state.finalize();
    reasoning.extend(state.reasoning_delta());
    let delta = state.content_delta();
    let parsed = state.parse_streaming(delta, "", None, false, true).unwrap();
    content.extend(parsed.content);
    (reasoning, content, calls(parsed.tool_calls))
}

fn calls(responses: Vec<super::ToolCallResponse>) -> Vec<Call> {
    responses
        .into_iter()
        .map(|call| Call {
            name: call.function.name,
            arguments: call.function.arguments,
        })
        .collect()
}

fn read_whole(mut state: ToolCallState, text: &str) -> Parts {
    feed(&mut state, text.as_bytes());
    state.finalize();
    let parsed = state
        .finalize_for_response(text, Some(String::new()), None, None)
        .unwrap();
    (
        parsed.reasoning_content.unwrap_or_default(),
        parsed.content.unwrap_or_default(),
        calls(parsed.tool_calls),
    )
}

fn each_reply(check: impl Fn(&Model, &[Tool], &Reply)) {
    for model in MODELS {
        let golden = golden(model);
        for reply in &golden.replies {
            check(model, &golden.tools, reply);
        }
    }
}

#[test]
fn replies_read_as_the_reference_reads_them() {
    each_reply(|model, tools, reply| {
        let state = state(model, ToolChoice::Auto, tools, &reply.opened);
        assert_eq!(
            read_whole(state, &reply.reply),
            reply.parts(),
            "{}: {}",
            model.golden,
            reply.name
        );
    });
}

#[test]
fn every_split_streams_the_same_reply() {
    each_reply(|model, tools, reply| {
        let bytes = reply.reply.as_bytes();
        let label = format!("{}: {}", model.golden, reply.name);
        let new_state = || state(model, ToolChoice::Auto, tools, &reply.opened);
        for size in 1..=bytes.len() {
            let streamed = stream(new_state(), bytes.chunks(size));
            assert_eq!(streamed, reply.parts(), "{label}, {size} bytes at a time");
            let (first, second) = bytes.split_at(size);
            let streamed = stream(new_state(), [first, second].into_iter());
            assert_eq!(streamed, reply.parts(), "{label}, split at {size}");
        }
    });
}

#[test]
fn a_reply_cut_off_anywhere_shows_no_markup() {
    each_reply(|model, tools, reply| {
        let marked = |text: &str| {
            let known = format!("{}{}", reply.reasoning, reply.content);
            model
                .tokens
                .iter()
                .any(|token| text.contains(token) && !known.contains(token))
        };
        let boundaries = reply.reply.char_indices().map(|(at, _)| at);
        for end in boundaries {
            let state = state(model, ToolChoice::Auto, tools, &reply.opened);
            let (reasoning, content, calls) = read_whole(state, &reply.reply[..end]);
            let label = format!("{}: {}, cut at {end}", model.golden, reply.name);
            assert!(
                !marked(&reasoning) && !marked(&content),
                "{label}: {content}"
            );
            // the end may still be the start of a marker, which only shows once the rest is there
            let text = &reply.reply[..end];
            let begins_marker = |tail: &str| {
                let tail = tail.trim_start_matches('\n');
                let mut markers = model.tokens.iter().chain(&["<think>", "</think>"]);
                let in_tag = tail.trim_start_matches(['<', '/']);
                markers.any(|marker| marker.starts_with(tail) || marker.starts_with(in_tag))
            };
            let is_start = |part: &str, whole: &str| {
                let mut splits = part.char_indices().map(|(at, _)| part.split_at(at));
                whole.starts_with(part)
                    || splits.any(|(head, tail)| whole.starts_with(head) && begins_marker(tail))
                    || part == text && begins_marker(text)
            };
            assert!(
                is_start(&reasoning, &reply.reasoning),
                "{label}: {reasoning}"
            );
            assert!(is_start(&content, &reply.content), "{label}: {content}");
            assert!(reply.calls.starts_with(&calls), "{label}: {calls:?}");
        }
    });
}

#[test]
fn replies_read_without_tools_or_with_calls_forbidden() {
    each_reply(|model, tools, reply| {
        let expected = (reply.reasoning.clone(), reply.content.clone(), Vec::new());
        let forbidden = state(model, ToolChoice::None, tools, &reply.opened);
        assert_eq!(
            read_whole(forbidden, &reply.reply),
            expected,
            "{}",
            reply.name
        );
        let mut without = ToolCallState::new(ToolChoice::Auto, None, Some(model.format)).unwrap();
        without.seed_from_prompt(&reply.opened);
        assert_eq!(
            read_whole(without, &reply.reply),
            expected,
            "{}",
            reply.name
        );
    });
}

#[test]
fn a_reply_given_back_renders_as_the_model_wrote_it() {
    for model in MODELS {
        let Some(template) = model.template else {
            continue;
        };
        let template = crates_file(template);
        assert_eq!(template_tool_call_format(&template), Some(model.format));
        let template = ChatTemplateValue(Either::Left(template));
        let golden = golden(model);
        let mut rendered_calls = 0;
        for reply in golden.replies.iter().filter(|reply| reply.written) {
            let read = read_whole(
                state(model, ToolChoice::Auto, &golden.tools, &reply.opened),
                &reply.reply,
            );
            rendered_calls += read.2.len();
            let thinking = !read.0.is_empty();
            let prompt = apply_chat_template_to(
                conversation(read),
                false,
                Some(thinking),
                None,
                &template,
                None,
                None,
                None,
                golden.tools.clone(),
            )
            .unwrap();
            let written = format!("{}{}", reply.opened, reply.reply);
            assert!(
                prompt.contains(&written),
                "{}: {}\n{prompt}\n{written}",
                model.golden,
                reply.name
            );
        }
        assert!(rendered_calls > 0);
    }
}

fn conversation((reasoning, content, calls): Parts) -> Vec<IndexMap<String, MessageContent>> {
    let text = |text: &str| Either::Left(text.to_string());
    let mut reply = IndexMap::from([
        ("role".to_string(), text("assistant")),
        ("content".to_string(), text(&content)),
    ]);
    if !reasoning.is_empty() {
        reply.insert("reasoning_content".to_string(), text(&reasoning));
    }
    if !calls.is_empty() {
        let calls = calls
            .into_iter()
            .enumerate()
            .map(|(index, call)| {
                IndexMap::from([
                    ("id".to_string(), json!(format!("call_{index}"))),
                    ("type".to_string(), json!("function")),
                    (
                        "function".to_string(),
                        json!({ "name": call.name, "arguments": call.arguments }),
                    ),
                ])
            })
            .collect();
        reply.insert("tool_calls".to_string(), Either::Right(calls));
    }
    let user = IndexMap::from([
        ("role".to_string(), text("user")),
        ("content".to_string(), text("Go.")),
    ]);
    vec![user, reply]
}

struct ByteTokenizer(toktrie::TokTrie);

impl toktrie::TokenizerEnv for ByteTokenizer {
    fn tok_trie(&self) -> &toktrie::TokTrie {
        &self.0
    }

    fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<toktrie::TokenId> {
        self.0.greedy_tokenize(bytes)
    }

    fn tokenize_is_canonical(&self) -> bool {
        false
    }
}

/// Bytes, an end token, and `tokens`, which tokenizers either mark special or not.
struct Grammar {
    tokens: &'static [&'static str],
    special: bool,
}

const FIRST_TOKEN: u32 = 257;

impl Grammar {
    fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut rest = text;
        while let Some(next) = rest.chars().next() {
            let token = (FIRST_TOKEN..)
                .zip(self.tokens)
                .find(|(_, token)| rest.starts_with(**token));
            let len = token.map_or(next.len_utf8(), |(_, token)| token.len());
            match token {
                Some((id, _)) => ids.push(id),
                None => ids.extend(rest[..len].bytes().map(u32::from)),
            }
            rest = &rest[len..];
        }
        ids
    }

    /// How much of `text` a model may write under `grammar`, and whether it may end there.
    fn accepts(&self, mut grammar: TopLevelGrammar, text: &str) -> (usize, usize, bool) {
        let mut vocabulary = (0..=u8::MAX).map(|byte| vec![byte]).collect::<Vec<_>>();
        vocabulary.push(b"\xff<eos>".to_vec());
        for token in self.tokens {
            let marker = toktrie::TokTrie::SPECIAL_TOKEN_MARKER;
            let mut bytes = if self.special {
                vec![marker]
            } else {
                Vec::new()
            };
            bytes.extend_from_slice(token.as_bytes());
            vocabulary.push(bytes);
        }
        let size = u32::try_from(vocabulary.len()).unwrap();
        let info = toktrie::TokRxInfo::new(size, FIRST_TOKEN - 1);
        let env: toktrie::TokEnv =
            Arc::new(ByteTokenizer(toktrie::TokTrie::from(&info, &vocabulary)));
        let factory = llguidance::ParserFactory::new_simple(&env).unwrap();
        specialize_tool_call_grammar(&mut grammar, factory.tok_env().tok_trie());
        let parser = factory
            .create_parser(grammar.clone())
            .unwrap_or_else(|error| panic!("{error}\n{:?}", grammar.grammars[0].lark_grammar));
        let mut matcher = llguidance::Matcher::new(Ok(parser));
        let ids = self.encode(text);
        let accepted = matcher.try_consume_tokens(&ids).unwrap();
        (accepted, ids.len(), matcher.is_accepting().unwrap())
    }
}

fn strict(tools: &[Tool]) -> Vec<Tool> {
    let mut tools = tools.to_vec();
    for tool in &mut tools {
        tool.function.strict = Some(true);
    }
    tools
}

/// The reply before the model leaves its text to call a tool, and from there to the end of the calls.
fn split_at_calls<'a>(reply: &'a Reply, model: &Model) -> (&'a str, &'a str) {
    let mut before = 0;
    for part in [&reply.reasoning, &reply.content] {
        before += reply.reply[before..].find(part.as_str()).unwrap() + part.len();
    }
    let end = if model.format == ToolCallFormat::KimiK3 {
        reply.reply.find("<|close|>message").unwrap()
    } else {
        reply.reply.len()
    };
    (&reply.reply[..before], &reply.reply[before..end])
}

#[test]
fn a_required_call_is_forced_in_the_models_own_format() {
    for model in MODELS {
        let golden = golden(model);
        for reply in &golden.replies {
            for (tools, special) in [
                (golden.tools.clone(), false),
                (golden.tools.clone(), true),
                (strict(&golden.tools), false),
                (strict(&golden.tools), true),
            ] {
                if !model.can_force(reply, &tools, special) {
                    continue;
                }
                let (before, forced) = split_at_calls(reply, model);
                let grammar = Grammar {
                    tokens: model.tokens,
                    special,
                };
                let mut state = state(model, ToolChoice::Required, &tools, &reply.opened);
                feed(&mut state, before.as_bytes());
                let required = state.maybe_force_required_grammar(9, 9, true).unwrap();
                let label = format!("{}: {}: {forced}", model.golden, reply.name);
                let (accepted, all, done) = grammar.accepts(required.clone(), forced);
                assert_eq!((accepted, done), (all, true), "{label}");
                let (accepted, all, _) = grammar.accepts(required, "<tool_call>\n{\"name\"");
                assert!(accepted < all, "{label}");
            }
        }
    }
}

#[test]
fn an_opened_call_goes_on_in_the_models_own_format() {
    for model in MODELS {
        let golden = golden(model);
        let grammar = Grammar {
            tokens: model.tokens,
            special: false,
        };
        let can_force = |reply: &&Reply| model.can_force(reply, &golden.tools, grammar.special);
        for reply in golden.replies.iter().filter(can_force) {
            let (before, forced) = split_at_calls(reply, model);
            let mut state = state(model, ToolChoice::Required, &golden.tools, &reply.opened);
            feed(&mut state, before.as_bytes());
            let mut boundaries = forced.char_indices().map(|(at, c)| at + c.len_utf8());
            let mut fed = 0;
            let (opened, continued) = loop {
                let end = boundaries.next().expect("no grammar took over");
                feed(&mut state, &forced.as_bytes()[fed..end]);
                fed = end;
                if let Some(grammar) = state.maybe_activate_continuation_grammar(None) {
                    break (end, grammar);
                }
            };
            state.mark_grammar_active(false);
            let (accepted, all, done) = grammar.accepts(continued, &forced[opened..]);
            assert_eq!((accepted, done), (all, true), "{}", reply.name);
            assert!(state.required_tool_call_unsatisfied());
            feed(&mut state, &forced.as_bytes()[fed..]);
            assert!(!state.required_tool_call_unsatisfied(), "{}", reply.name);
        }
    }
}

#[test]
fn a_named_tool_is_the_only_one_that_can_be_called() {
    for model in MODELS {
        let golden = golden(model);
        let choice: ToolChoice =
            serde_json::from_value(json!({ "type": "function", "name": "list_trips" })).unwrap();
        let grammar = Grammar {
            tokens: model.tokens,
            special: false,
        };
        let is_only = |reply: &&Reply, name: &str| {
            reply.written && reply.calls.len() == 1 && reply.calls[0].name == name
        };
        for (name, fits) in [("list_trips", true), ("get_weather", false)] {
            let reply = golden.replies.iter().find(|r| is_only(r, name)).unwrap();
            let (before, forced) = split_at_calls(reply, model);
            let mut state = state(model, choice.clone(), &golden.tools, &reply.opened);
            feed(&mut state, before.as_bytes());
            let required = state.maybe_force_required_grammar(9, 9, true).unwrap();
            let (accepted, all, _) = grammar.accepts(required, forced);
            assert_eq!(accepted == all, fits, "{}: {name}", model.golden);
        }
    }
}

#[test]
fn strict_arguments_follow_the_schema() {
    for model in MODELS {
        let golden = golden(model);
        let reply = golden
            .replies
            .iter()
            .find(|reply| reply.name == "typed values")
            .unwrap();
        let (before, forced) = split_at_calls(reply, model);
        // `days` is an integer
        let wrong = forced.replacen('3', "3.5", 1);
        for (tools, fits) in [(golden.tools.clone(), true), (strict(&golden.tools), false)] {
            let mut state = state(model, ToolChoice::Required, &tools, &reply.opened);
            feed(&mut state, before.as_bytes());
            let required = state.maybe_force_required_grammar(9, 9, true).unwrap();
            let grammar = Grammar {
                tokens: model.tokens,
                special: false,
            };
            let (accepted, all, _) = grammar.accepts(required, &wrong);
            assert_eq!(accepted == all, fits, "{}", model.golden);
        }
    }
}

#[test]
fn deepseek_v41_calls_are_read_in_the_spellings_of_v4_too() {
    let model = MODELS.iter().find(|m| m.golden == "deepseek_v41").unwrap();
    let golden = golden(model);
    let written = golden.replies.iter().find(|r| r.name == "several calls");
    let written = written.unwrap();
    for (from, to) in [
        ("DSML｜ calls>", "DSML｜ tool_calls>"),
        ("DSML｜ ", "DSML｜"),
    ] {
        let reply = written.reply.replace(from, to);
        let reply = reply.replace("DSML｜calls>", "DSML｜tool_calls>");
        for size in [1, reply.len()] {
            let state = state(model, ToolChoice::Auto, &golden.tools, &written.opened);
            let read = stream(state, reply.as_bytes().chunks(size));
            assert_eq!(read, written.parts(), "{to}, {size} bytes at a time");
        }
    }
}

// the published encoder writes such a tool as `ns::name` and splits the called name again
#[test]
fn deepseek_v41_calls_a_tool_by_its_namespace() {
    let model = MODELS.iter().find(|m| m.golden == "deepseek_v41").unwrap();
    let template = ChatTemplateValue(Either::Left(crates_file(model.template.unwrap())));
    let tools: Vec<Tool> = serde_json::from_value(json!([
        {"type": "function", "namespace": "sky", "function": {"name": "look"}},
        {"type": "function", "function": {"name": "find", "namespace": {"name": "maps", "description": "Places"}}},
        {"type": "function", "function": {"name": "plain::spelled"}},
        {"type": "function", "function": {"name": "bare"}},
    ]))
    .unwrap();
    let user = IndexMap::from([
        ("role".to_string(), Either::Left("user".to_string())),
        ("content".to_string(), Either::Left("Hi".to_string())),
    ]);
    let prompt = apply_chat_template_to(
        vec![user],
        true,
        Some(false),
        None,
        &template,
        None,
        None,
        None,
        tools.clone(),
    )
    .unwrap();
    let called = [
        ("sky::look", Some(("look", Some("sky")))),
        ("maps::find", Some(("find", Some("maps")))),
        ("plain::spelled", Some(("plain::spelled", None))),
        ("bare", Some(("bare", None))),
        ("maps::look", None),
        ("sky::bare", None),
    ];
    for (written, expected) in called {
        let block = format!(
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"{written}\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        );
        let mut read = state(model, ToolChoice::Auto, &tools, "</think>");
        feed(&mut read, format!("\n\n{block}").as_bytes());
        read.finalize();
        let parsed = read
            .finalize_for_response("", Some(String::new()), None, None)
            .unwrap();
        let calls = parsed.tool_calls.iter();
        let calls = calls.map(|call| (call.function.name.as_str(), call.namespace.as_deref()));
        assert_eq!(
            calls.collect::<Vec<_>>(),
            Vec::from_iter(expected),
            "{written}"
        );

        assert_eq!(
            prompt.contains(&format!("\"name\": \"{written}\"")),
            expected.is_some()
        );
        let mut required = state(model, ToolChoice::Required, &tools, "</think>");
        feed(&mut required, b"\n\n");
        let required = required.maybe_force_required_grammar(9, 9, true).unwrap();
        let grammar = Grammar {
            tokens: model.tokens,
            special: false,
        };
        let (accepted, all, _) = grammar.accepts(required, &block);
        assert_eq!(accepted == all, expected.is_some(), "{written}");
    }
}

// after its response K3 can only call a tool or end, and it may not end
#[test]
fn a_required_call_is_due_once_the_response_is_closed() {
    let model = &MODELS[0];
    let tools = golden(model).tools;
    let opened = "<|open|>response<|sep|>";
    let mut state = state(model, ToolChoice::Required, &tools, opened);
    feed(&mut state, b"Hi.");
    assert!(
        state
            .maybe_force_required_grammar(9_000, 10_000, false)
            .is_none()
    );
    feed(&mut state, b"<|close|>response<|sep|>");
    assert!(
        state
            .maybe_force_required_grammar(9_000, 10_000, false)
            .is_some()
    );
}

#[test]
fn a_reply_may_reason_ahead_of_its_grammar() {
    let schema = json!({ "type": "object", "properties": { "a": { "type": "integer" } }, "required": ["a"] });
    let answers = [
        TopLevelGrammar::from_json_schema(schema),
        TopLevelGrammar::from_regex(r#"\{"a": ?1\}"#),
        TopLevelGrammar::from_lark("start: \"{\" key \" 1}\"\nkey: \"\\\"a\\\":\"".to_string()),
    ];
    let grammar = Grammar {
        tokens: &[],
        special: false,
    };
    for mut answer in answers {
        super::allow_reasoning_first(&mut answer, "[think]", "[/think]");
        for (reply, fits) in [
            (r#"{"a": 1}"#, true),
            (r#"[think]Hm {"b"} [/t[/think]{"a": 1}"#, true),
            (r#"[think][/think]{"a": 1}"#, true),
            (r#"[think]Hm {"a": 1}"#, false),
            (r#"[think]Hm[/think]{"b": 1}"#, false),
            (r#"Hm[/think]{"a": 1}"#, false),
        ] {
            let (accepted, all, done) = grammar.accepts(answer.clone(), reply);
            assert_eq!(accepted == all && done, fits, "{reply}");
        }
    }
}

#[test]
fn a_strict_call_writes_its_arguments_in_the_schemas_order() {
    let tool: Tool = serde_json::from_str(
        r#"{"type": "function", "function": {"name": "find", "strict": true, "parameters": {"type": "object",
        "properties": {"zone": {"type": "string"}, "area": {"type": "integer"}, "code": {"type": "string"}},
        "required": ["area", "zone"], "additionalProperties": false}}}"#,
    )
    .unwrap();
    let json = |arguments: &str| {
        format!("<tool_call>{{\"name\": \"find\", \"arguments\": {{{arguments}}}}}</tool_call>")
    };
    let atem = |arguments: &str| {
        format!(
            " to=find<|message|><atem:function_calls>\n<atem:invoke name=\"find\">\n{arguments}</atem:invoke>\n\
             </atem:function_calls>"
        )
    };
    let parameter = |name: &str, value: &str| {
        format!("<atem:parameter name=\"{name}\">{value}</atem:parameter>\n")
    };
    let (zone, area) = (parameter("zone", "a"), parameter("area", "1"));
    let cases = [
        (
            ToolCallFormat::Qwen,
            json(r#""zone": "a", "area": 1"#),
            json(r#""area": 1, "zone": "a""#),
        ),
        (
            ToolCallFormat::Atem,
            atem(&format!("{zone}{area}")),
            atem(&format!("{area}{zone}")),
        ),
    ];
    let grammar = Grammar {
        tokens: &[],
        special: false,
    };
    for (format, in_order, reordered) in cases {
        let mut state = ToolCallState::new(
            ToolChoice::Required,
            Some(std::slice::from_ref(&tool)),
            Some(format),
        )
        .unwrap();
        let required = state.maybe_force_required_grammar(9, 9, true).unwrap();
        let (accepted, all, done) = grammar.accepts(required.clone(), &in_order);
        assert_eq!((accepted, done), (all, true), "{format:?}: {in_order}");
        let (accepted, all, _) = grammar.accepts(required, &reordered);
        assert!(accepted < all, "{format:?}: {reordered}");
    }
}

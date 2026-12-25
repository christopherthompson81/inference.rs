//! Calls that `tool_choice` forces out of tiny random models whose replies have a markup of their own: only the
//! model's own grammar and reader can bring one about. The formats themselves are tested in inference-protocol.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use futures::StreamExt;
use inference::{ApiError, ApiErrorKind};
use inference_api::media_source::MediaAttachments;
use serde_json::{Value, json};

use crate::minimax_01_tiny::{M1_ALPHA, PARTIAL_ROTARY_DIM, build_tiny_minimax_01};
use crate::prompt_formats_tiny::{
    DEEPSEEK_MARKERS, DSA_TOPK, KIMI_K3_MARKERS, TEMPLATE_FILE, publish_without_template,
};
use crate::tiny_harness::load_hf_cpu;

const MAX_TOKENS: usize = 384;
const ANSWER: &str = "\"yes\"";
// the tokens of a tab, a newline, a return and a space, which JSON lets a random model repeat without end
const BLANKS: [u32; 4] = [12, 13, 16, 35];
const WINDOW: usize = 4096;
const WINDOW_KEYS: [&str; 2] = ["max_position_embeddings", "model_max_length"];

fn edit_json(file: PathBuf, edit: impl Fn(&mut Value)) -> anyhow::Result<()> {
    let mut json = serde_json::from_str(&std::fs::read_to_string(&file)?)?;
    edit(&mut json);
    Ok(std::fs::write(file, json.to_string())?)
}

/// Loads the checkpoint in `dir` with room for the tool prompts.
async fn load(dir: &Path) -> anyhow::Result<inference::Model> {
    edit_json(dir.join("config.json"), |config| {
        for key in WINDOW_KEYS {
            for at in ["", "/text_config"] {
                if let Some(window) = config.pointer_mut(&format!("{at}/{key}")) {
                    *window = WINDOW.into();
                }
            }
        }
    })?;
    // its spaces turn into a character that no token holds, which grammars do not expect
    edit_json(dir.join("tokenizer.json"), |tokenizer| {
        tokenizer["normalizer"] = Value::Null;
    })?;
    load_hf_cpu(dir, false).await
}

fn request(tool_choice: &Value) -> Value {
    let tool = |name: &str| {
        // strict and closed, or a random model writes arguments without end
        json!({ "type": "function", "function": { "name": name, "parameters": {
            "type": "object", "properties": {}, "additionalProperties": false,
        }, "strict": true } })
    };
    json!({
        "model": "default",
        "messages": [{ "role": "user", "content": "Go." }],
        "tools": [tool("list_trips"), tool("get_time")],
        "tool_choice": tool_choice,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "logit_bias": BLANKS.map(|id| (id.to_string(), -100.0)).into_iter().collect::<HashMap<_, _>>(),
    })
}

/// The reasoning, the content and the calls of a reply.
type Parts = (String, String, Vec<Value>);

fn append(parts: &mut Parts, message: &Value) {
    parts
        .0
        .push_str(message["reasoning_content"].as_str().unwrap_or_default());
    parts
        .1
        .push_str(message["content"].as_str().unwrap_or_default());
    let calls = message["tool_calls"].as_array().into_iter().flatten();
    parts.2.extend(calls.map(|call| call["function"].clone()));
}

async fn reply(model: &inference::Model, request: &Value) -> anyhow::Result<(Parts, Value)> {
    let response = model
        .chat_json(request.to_string().as_bytes(), MediaAttachments::default())
        .await?;
    let response: Value = serde_json::from_str(&response)?;
    let mut parts = Parts::default();
    append(&mut parts, &response["choices"][0]["message"]);
    Ok((parts, response["choices"][0]["finish_reason"].clone()))
}

async fn streamed(model: &inference::Model, request: &Value) -> anyhow::Result<Parts> {
    let mut request = request.clone();
    request["stream"] = true.into();
    let mut stream = model
        .chat_stream_json(request.to_string().as_bytes(), MediaAttachments::default())
        .await?;
    let mut parts = Parts::default();
    while let Some(event) = stream.next().await {
        let event: Value = serde_json::from_str(&event.to_json())?;
        append(&mut parts, &event["data"]["choices"][0]["delta"]);
    }
    Ok(parts)
}

async fn assert_forces_calls(model: &inference::Model, markup: &[&str]) -> anyhow::Result<()> {
    let named = json!({ "type": "function", "function": { "name": "get_time" } });
    for choice in [json!("required"), named] {
        let (parts, finish_reason) = reply(model, &request(&choice)).await?;
        let (reasoning, content, calls) = &parts;
        anyhow::ensure!(!calls.is_empty(), "{choice}: no call in {parts:?}");
        anyhow::ensure!(finish_reason == "tool_calls", "{choice}: {finish_reason}");
        for call in calls {
            let is_fit = choice == "required" || call["name"] == "get_time";
            anyhow::ensure!(is_fit && call["arguments"] == "{}", "{choice}: {call}");
        }
        for marker in markup {
            let is_shown = reasoning.contains(marker) || content.contains(marker);
            anyhow::ensure!(!is_shown, "{choice}: `{marker}` in {parts:?}");
        }
        let streamed = streamed(model, &request(&choice)).await?;
        anyhow::ensure!(
            streamed == parts,
            "{choice}: {parts:?}\nstreamed {streamed:?}"
        );
    }
    Ok(())
}

/// Makes the markers plain added tokens, as the later DeepSeek and all MiniMax tokenizers have them.
fn publish_plain_markers(dir: &Path, markers: &[&str]) -> anyhow::Result<()> {
    edit_json(dir.join("tokenizer.json"), |tokenizer| {
        let tokens = tokenizer["added_tokens"].as_array_mut();
        for token in tokens.into_iter().flatten() {
            if markers.iter().any(|marker| token["content"] == *marker) {
                token["special"] = false.into();
            }
        }
    })
}

#[tokio::test]
async fn kimi_k3_forces_its_own_calls() -> anyhow::Result<()> {
    let dir = crate::kimi_k3_tiny::build_tiny_kimi_k3(2, None)?;
    publish_without_template(dir.path(), &KIMI_K3_MARKERS)?;
    assert_forces_calls(&load(dir.path()).await?, &["tools<|sep|>"]).await
}

// the response section is the model's to open, so the schema must wait for it
#[tokio::test]
async fn kimi_k3_holds_a_response_format_to_the_response() -> anyhow::Result<()> {
    let dir = crate::kimi_k3_tiny::build_tiny_kimi_k3(2, None)?;
    publish_without_template(dir.path(), &KIMI_K3_MARKERS)?;
    let model = load(dir.path()).await?;
    for thinking in [false, true] {
        let request = json!({
            "model": "default",
            "messages": [{ "role": "user", "content": "Go." }],
            "enable_thinking": thinking,
            "max_tokens": MAX_TOKENS,
            "temperature": 0.0,
            "response_format": { "type": "json_schema", "json_schema": {
                "name": "answer", "schema": { "enum": ["yes"] },
            } },
        });
        let response = model
            .chat_json(request.to_string().as_bytes(), MediaAttachments::default())
            .await?;
        let response: Value = serde_json::from_str(&response)?;
        let message = &response["choices"][0]["message"];
        if thinking {
            let reasoning = message["reasoning_content"].as_str().unwrap_or_default();
            let is_free = !reasoning.is_empty() && reasoning != ANSWER;
            anyhow::ensure!(is_free, "the schema held in the reasoning: {response}");
        } else {
            anyhow::ensure!(message["content"] == ANSWER, "{response}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn deepseek_v32_forces_its_own_calls() -> anyhow::Result<()> {
    let dir = crate::deepseek_v32_tiny::build_tiny_v32(DSA_TOPK, false)?;
    publish_without_template(dir.path(), &DEEPSEEK_MARKERS)?;
    assert_forces_calls(&load(dir.path()).await?, &["DSML", "</think>"]).await
}

#[tokio::test]
async fn deepseek_v4_forces_its_own_calls() -> anyhow::Result<()> {
    let dir = crate::deepseek_v4_tiny::build_tiny_deepseek_v4(DSA_TOPK)?;
    publish_without_template(dir.path(), &DEEPSEEK_MARKERS)?;
    publish_plain_markers(dir.path(), &["\u{ff5c}DSML\u{ff5c}", "<think>", "</think>"])?;
    assert_forces_calls(&load(dir.path()).await?, &["DSML", "</think>"]).await
}

// the architecture is V4's: only the template tells the format
#[tokio::test]
async fn deepseek_v41_forces_its_own_calls() -> anyhow::Result<()> {
    let dir = crate::deepseek_v4_tiny::build_tiny_deepseek_v4(DSA_TOPK)?;
    let format = "{# <\u{ff5c}DSML\u{ff5c} calls> #}";
    let model = load_in_format(dir.path(), &DEEPSEEK_MARKERS, format, "<think>").await?;
    assert_forces_calls(&model, &["DSML", "</think>"]).await
}

/// Loads a tiny model whose template says no more than what tells its format, before `opened`.
async fn load_in_format(
    dir: &Path,
    markers: &[&str],
    format: &str,
    opened: &str,
) -> anyhow::Result<inference::Model> {
    publish_without_template(dir, markers)?;
    let template = format!("{{{{ messages[0].content ~ tools | tojson }}}}{format}{opened}");
    std::fs::write(dir.join(TEMPLATE_FILE), template)?;
    load(dir).await
}

#[tokio::test]
async fn minimax_text_01_and_m1_force_their_own_calls() -> anyhow::Result<()> {
    let markers = [
        "<beginning_of_sentence>",
        "<end_of_sentence>",
        "<function_call>",
    ];
    let opened = "<beginning_of_sentence>ai name=assistant\n";
    let formats = ["function_setting=functions", "<tool_calls></tool_calls>"];
    for (format, is_m1) in formats.into_iter().zip([false, true]) {
        let dir = build_tiny_minimax_01(0, is_m1, PARTIAL_ROTARY_DIM, M1_ALPHA)?;
        let model = load_in_format(dir.path(), &markers, format, opened).await?;
        assert_forces_calls(
            &model,
            &["<function_call>", "<tool_calls>", "</tool_calls>"],
        )
        .await?;
    }
    Ok(())
}

#[tokio::test]
async fn minimax_m2_forces_its_own_calls() -> anyhow::Result<()> {
    let dir = crate::minimax_m2_tiny::build_tiny_minimax_m2(0)?;
    let markers = [
        "<minimax:tool_call>",
        "</minimax:tool_call>",
        "<think>",
        "</think>",
    ];
    let format = "<minimax:tool_call></minimax:tool_call>";
    let model = load_in_format(dir.path(), &markers, format, "]~b]ai\n<think>\n").await?;
    assert_forces_calls(&model, &["minimax:tool_call>", "</think>"]).await
}

#[tokio::test]
async fn minimax_m3_forces_its_own_calls() -> anyhow::Result<()> {
    let dir = crate::minimax_m3_tiny::build_tiny_minimax_m3(0)?;
    let markers = ["]<]minimax[>[", "<mm:think>", "</mm:think>"];
    let format = "]<]minimax[>[<tool_call></tool_call>";
    let model = load_in_format(dir.path(), &markers, format, "]~b]ai\n").await?;
    assert_forces_calls(&model, &["<tool_call>", "</mm:think>"]).await
}

// the prompt opens the reasoning, and a model left to itself would write its call in there
#[tokio::test]
async fn a_forced_call_ends_the_reasoning_the_prompt_opened() -> anyhow::Result<()> {
    let think = ["<think>", "</think>", "<tool_call>", "</tool_call>"];
    let ifm = [
        "<ifm|think>",
        "</ifm|think>",
        "<ifm|tool_calls>",
        "</ifm|tool_calls>",
        "<ifm|tool_call>",
        "</ifm|tool_call>",
    ];
    for markers in [&think[..], &ifm[..]] {
        let dir = crate::minimax_m2_tiny::build_tiny_minimax_m2(0)?;
        let opened = format!("{}\n", markers[0]);
        for plain in [false, true] {
            publish_without_template(dir.path(), markers)?;
            if plain {
                publish_plain_markers(dir.path(), markers)?;
            }
            let template = format!(
                "{{{{ messages[0].content ~ tools | tojson }}}}{}{opened}",
                markers[2..].concat()
            );
            std::fs::write(dir.path().join(TEMPLATE_FILE), template)?;
            let model = load(dir.path()).await?;
            assert_forces_calls(&model, &markers[1..]).await?;
        }
    }
    Ok(())
}

// the grammar takes any number of calls, and the end of the turn must not show after the last
#[tokio::test]
async fn a_turn_ends_after_one_forced_call() -> anyhow::Result<()> {
    const TURN_END: &str = "<|im_end|>";
    let dir = crate::minimax_m2_tiny::build_tiny_minimax_m2(0)?;
    let markers = ["<tool_call>", "</tool_call>", TURN_END];
    publish_without_template(dir.path(), &markers)?;
    let template = format!(
        "{{{{ messages[0].content ~ tools | tojson }}}}{}",
        markers.concat()
    );
    std::fs::write(dir.path().join(TEMPLATE_FILE), template)?;
    let tokenizer: Value =
        serde_json::from_slice(&std::fs::read(dir.path().join("tokenizer.json"))?)?;
    let added = tokenizer["added_tokens"].as_array().into_iter().flatten();
    let turn_end = added
        .filter(|token| token["content"] == TURN_END)
        .find_map(|token| token["id"].as_u64())
        .ok_or_else(|| anyhow::anyhow!("no {TURN_END}"))?;
    let model = load(dir.path()).await?;
    let mut request = request(&json!("required"));
    request["logit_bias"] = json!({ turn_end.to_string(): 100.0 });
    let (parts, _) = reply(&model, &request).await?;
    let (_, content, calls) = &parts;
    anyhow::ensure!(content.is_empty() && calls.len() == 1, "{parts:?}");
    let streamed = streamed(&model, &request).await?;
    anyhow::ensure!(streamed == parts, "{parts:?}\nstreamed {streamed:?}");
    Ok(())
}

// the tags are plain text here, a byte a token, and the grammar makes the model write them
#[tokio::test]
async fn kimi_vl_reasoning_leaves_the_content() -> anyhow::Result<()> {
    let dir = crate::kimi_vl_tiny::build_tiny_kimi_vl()?;
    let model = crate::kimi_vl_tiny::build_hf_cpu(dir.path(), false).await?;
    let (whole, cut) = ("\u{25c1}think\u{25b7}Hm.\u{25c1}/think\u{25b7}Yes.", 15);
    for (text, max_tokens, reasoning, content) in [
        (whole, whole.len() + 1, "Hm.", "Yes."),
        (whole, cut, "Hm.", ""),
        ("Yes.", whole.len(), "", "Yes."),
    ] {
        let request = json!({
            "model": "default",
            "messages": [{ "role": "user", "content": "Go." }],
            "max_tokens": max_tokens,
            // else the grammar shapes only what follows the reasoning
            "enable_thinking": false,
            "grammar": { "type": "regex", "value": text.replace('.', "\\.") },
        });
        let expected = (reasoning.to_string(), content.to_string(), Vec::new());
        let (parts, _) = reply(&model, &request).await?;
        anyhow::ensure!(parts == expected, "{text}, {max_tokens} tokens: {parts:?}");
        let parts = streamed(&model, &request).await?;
        anyhow::ensure!(parts == expected, "{text}, streamed: {parts:?}");
    }
    Ok(())
}

// the byte tokens of the tiny tokenizer follow three special ones
const FIRST_BYTE: usize = 3;
// and the markers of a turn follow them
const LAST_BYTE: u32 = 258;
const SCRIPT_BIAS: f32 = 15.0;
const THINK_BUDGET: usize = 6;
// the budget's push grows by 0.5 a token, so it overcomes the script's soon after this many
const MOST_REASONING: usize = 64;

/// Makes a model want to write `text` after the last marker, its last byte over and over.
fn script(text: &'static str) -> std::sync::Arc<dyn inference::CustomLogitsProcessor> {
    inference::in_place(move |logits, context| {
        let written = context.iter().rev().position(|id| *id > LAST_BYTE);
        let written = written.unwrap_or(context.len());
        let bytes = text.as_bytes();
        let next = usize::from(bytes[written.min(bytes.len() - 1)]);
        logits[FIRST_BYTE + next] += SCRIPT_BIAS;
        Ok(())
    })
}

// only the model knows whether it reasons: the prompt is the same for the Thinking and the Instruct model
#[tokio::test]
async fn kimi_vl_keeps_a_budget_and_a_schema_beside_its_reasoning() -> anyhow::Result<()> {
    let dir = crate::kimi_vl_tiny::build_tiny_kimi_vl()?;
    let model = crate::kimi_vl_tiny::build_hf_cpu(dir.path(), false).await?;
    let thinks = "\u{25c1}think\u{25b7}Hm";
    let closes = "\u{25c1}think\u{25b7}Hm.\u{25c1}/think\u{25b7}no";
    for (name, text, off, budget, schema) in [
        ("schema", closes, false, None, true),
        ("schema, no reasoning", "no", false, None, true),
        ("schema, thinking off", thinks, true, None, true),
        ("budget", thinks, false, Some(THINK_BUDGET), false),
        ("budget and schema", thinks, false, Some(THINK_BUDGET), true),
        (
            "budget and schema, no reasoning",
            "no",
            false,
            Some(THINK_BUDGET),
            true,
        ),
    ] {
        let mut request = json!({
            "model": "default",
            "messages": [{ "role": "user", "content": "Go." }],
            "max_tokens": 2 * MOST_REASONING,
            "temperature": 0.0,
            "logits_processors": ["script"],
        });
        if off {
            request["enable_thinking"] = false.into();
        }
        if let Some(budget) = budget {
            request["thinking_budget"] = budget.into();
        }
        if schema {
            request["response_format"] = json!({ "type": "json_schema", "json_schema": {
                "name": "answer", "schema": { "enum": ["yes"] },
            } });
        }
        model.register_logits_processor("script", script(text))?;
        let (parts, _) = reply(&model, &request).await?;
        model.unregister_logits_processor("script")?;
        let (reasoning, content, _) = &parts;
        let is_reasoned = if off || text == "no" {
            reasoning.is_empty()
        } else if budget.is_some() {
            reasoning.starts_with("Hm") && (THINK_BUDGET..MOST_REASONING).contains(&reasoning.len())
        } else {
            reasoning == "Hm."
        };
        let is_answered = if schema {
            content == ANSWER
        } else {
            content.starts_with("mm")
        };
        anyhow::ensure!(is_reasoned && is_answered, "{name}: {parts:?}");
        model.register_logits_processor("script", script(text))?;
        let streamed = streamed(&model, &request).await?;
        model.unregister_logits_processor("script")?;
        anyhow::ensure!(
            streamed == parts,
            "{name}: {parts:?}\nstreamed {streamed:?}"
        );
    }
    Ok(())
}

// K3's markers are sections of three tokens each
#[tokio::test]
async fn a_thinking_budget_ends_kimi_k3s_reasoning() -> anyhow::Result<()> {
    let dir = crate::kimi_k3_tiny::build_tiny_kimi_k3(2, None)?;
    publish_without_template(dir.path(), &KIMI_K3_MARKERS)?;
    let model = load(dir.path()).await?;
    let mut request = json!({
        "model": "default",
        "messages": [{ "role": "user", "content": "Go." }],
        "enable_thinking": true,
        "max_tokens": 4 * MOST_REASONING,
        "temperature": 0.0,
        "logits_processors": ["script"],
    });
    for budget in [None, Some(THINK_BUDGET)] {
        if let Some(budget) = budget {
            request["thinking_budget"] = budget.into();
        }
        model.register_logits_processor("script", script("m"))?;
        let ((reasoning, content, _), _) = reply(&model, &request).await?;
        model.unregister_logits_processor("script")?;
        let is_ended = reasoning.len() < MOST_REASONING && content.starts_with("mm");
        anyhow::ensure!(
            reasoning.starts_with("mm") && is_ended == budget.is_some(),
            "{budget:?}: `{reasoning}`, then `{content}`"
        );
    }
    Ok(())
}

/// A tiny model of a format that has its reasoning, and a reply it wants to write.
struct Reasoner {
    name: &'static str,
    markers: &'static [&'static str],
    // plain added tokens, as Qwen3 and MiMo have their tags; else special ones, as Gemma 4 and gpt-oss have theirs
    plain: bool,
    // what tells the format, in a comment of the template
    format: &'static str,
    opened: &'static str,
    // the reasoning `Hm.`, then an answer that the schema refuses
    reply: &'static str,
}

const COHERE_MARKERS: &[&str] = &[
    "<|START_THINKING|>",
    "<|END_THINKING|>",
    "<|START_RESPONSE|>",
    "<|END_RESPONSE|>",
    "<|START_TEXT|>",
    "<|END_TEXT|>",
    "<|START_ACTION|>",
    "<|END_ACTION|>",
];

const REASONERS: [Reasoner; 12] = [
    Reasoner {
        name: "opens its reasoning, special tags",
        markers: &["<think>", "</think>"],
        plain: false,
        format: "<think></think>",
        opened: "",
        reply: "<think>Hm.</think>no",
    },
    Reasoner {
        name: "opens its reasoning, plain tags",
        markers: &["<think>", "</think>"],
        plain: true,
        format: "<think></think>",
        opened: "",
        reply: "<think>Hm.</think>no",
    },
    Reasoner {
        name: "opens its reasoning, spelled tags",
        markers: &[],
        plain: false,
        format: "<think></think>",
        opened: "",
        reply: "<think>Hm.</think>no",
    },
    Reasoner {
        name: "opened by the prompt",
        markers: &["<think>", "</think>"],
        plain: true,
        format: "<think></think>",
        opened: "<think>\\n",
        reply: "Hm.</think>no",
    },
    Reasoner {
        name: "opened by the prompt, spelled tags",
        markers: &[],
        plain: false,
        format: "<think></think>",
        opened: "<think>\\n",
        reply: "Hm.</think>no",
    },
    Reasoner {
        name: "Gemma 4",
        markers: &["<|channel>", "<channel|>"],
        plain: false,
        format: "<|channel><channel|>",
        opened: "",
        reply: "<|channel>thought\nHm.<channel|>no",
    },
    Reasoner {
        name: "MiniMax-M1",
        markers: &[],
        plain: false,
        format: "<beginning_of_sentence><tool_calls></tool_calls>",
        opened: "",
        reply: "<think>Hm.</think>no",
    },
    Reasoner {
        name: "MiniMax-M3",
        markers: &["]<]minimax[>[", "<mm:think>", "</mm:think>"],
        plain: true,
        format: "]<]minimax[>[<tool_call></tool_call>",
        opened: "",
        reply: "<mm:think>Hm.</mm:think>no",
    },
    Reasoner {
        name: "gpt-oss",
        markers: &["<|start|>", "<|channel|>", "<|message|>", "<|end|>"],
        plain: false,
        format: "<|start|><|channel|><|message|><|end|>",
        opened: "<|start|>assistant",
        reply: "<|channel|>analysis<|message|>Hm.<|end|><|start|>assistant<|channel|>final<|message|>no",
    },
    Reasoner {
        name: "Muse",
        markers: &["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"],
        plain: false,
        format: "<atem:function_calls><atem:invoke",
        opened: "<|start|>assistant",
        reply: " to=self<|message|>Hm.<|eom|><|start|>assistant to=user<|message|>no",
    },
    Reasoner {
        name: "Command A Reasoning",
        markers: COHERE_MARKERS,
        plain: true,
        format: "<|START_THINKING|><|START_RESPONSE|><|START_ACTION|>",
        opened: "<|CHATBOT_TOKEN|>",
        reply: "<|START_THINKING|>Hm.<|END_THINKING|><|START_RESPONSE|>no",
    },
    Reasoner {
        name: "Command A+",
        markers: COHERE_MARKERS,
        plain: true,
        format: "<|START_THINKING|><|START_TEXT|><|START_ACTION|>",
        opened: "<|CHATBOT_TOKEN|><|START_THINKING|>",
        reply: "Hm.<|END_THINKING|><|START_TEXT|>no",
    },
];

impl Reasoner {
    async fn load(&self, closed: &str) -> anyhow::Result<(tempfile::TempDir, inference::Model)> {
        let dir = crate::minimax_m2_tiny::build_tiny_minimax_m2(0)?;
        publish_without_template(dir.path(), self.markers)?;
        if self.plain {
            publish_plain_markers(dir.path(), self.markers)?;
        }
        let template = format!(
            "{{{{ messages[0].content }}}}{{{{ '{}' }}}}{{# {} #}}",
            self.opened.to_string() + closed,
            self.format
        );
        std::fs::write(dir.path().join(TEMPLATE_FILE), template)?;
        let model = load(dir.path()).await?;
        Ok((dir, model))
    }
}

/// Makes a model want to write `text`, its last token over and over, whatever it wrote so far.
async fn recite(model: &inference::Model, text: &str) -> anyhow::Result<()> {
    let tokens = crate::prompt_formats_tiny::tokens_of(model, text).await?;
    let prompt_len = std::sync::OnceLock::new();
    let processor = inference::in_place(move |logits, context| {
        let written = context.len() - prompt_len.get_or_init(|| context.len());
        logits[tokens[written.min(tokens.len() - 1)] as usize] += SCRIPT_BIAS;
        Ok(())
    });
    model.register_logits_processor("script", processor)?;
    Ok(())
}

async fn recited(
    model: &inference::Model,
    text: &str,
    options: Value,
) -> anyhow::Result<(String, String)> {
    let mut request = json!({
        "model": "default",
        "messages": [{ "role": "user", "content": "Go." }],
        "max_tokens": 2 * MOST_REASONING,
        "temperature": 0.0,
        "logits_processors": ["script"],
    });
    let request_options = request.as_object_mut().expect("an object");
    request_options.extend(options.as_object().cloned().unwrap_or_default());
    recite(model, text).await?;
    let (parts, _) = reply(model, &request).await?;
    model.unregister_logits_processor("script")?;
    recite(model, text).await?;
    let streamed = streamed(model, &request).await?;
    model.unregister_logits_processor("script")?;
    anyhow::ensure!(streamed == parts, "{parts:?}\nstreamed {streamed:?}");
    // the tiny model ends its turn with a token that is no marker of gpt-oss and Muse
    let content = parts.1.trim_end_matches("</s>");
    Ok((parts.0, content.to_string()))
}

fn answer_schema() -> Value {
    json!({ "type": "json_schema", "json_schema": { "name": "answer", "schema": { "enum": ["yes"] } } })
}

// the grammar holds from the answer on: a model that starts with its reasoning still reasons
#[tokio::test]
async fn a_schema_leaves_every_format_its_reasoning() -> anyhow::Result<()> {
    let mut failures = Vec::new();
    for reasoner in &REASONERS {
        let (_dir, model) = reasoner.load("").await?;
        for thinking in [None, Some(true)] {
            let mut options = json!({ "response_format": answer_schema() });
            if let Some(thinking) = thinking {
                options["enable_thinking"] = thinking.into();
            }
            let parts = recited(&model, reasoner.reply, options).await?;
            if parts != ("Hm.".to_string(), ANSWER.to_string()) {
                failures.push(format!("{}, {thinking:?}: {parts:?}", reasoner.name));
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[tokio::test]
async fn a_schema_holds_at_once_without_reasoning() -> anyhow::Result<()> {
    let expected = (String::new(), ANSWER.to_string());
    for reasoner in &REASONERS[..3] {
        let (_dir, model) = reasoner.load("").await?;
        for (reply, thinking) in [(reasoner.reply, false), ("\"no", true)] {
            let options =
                json!({ "response_format": answer_schema(), "enable_thinking": thinking });
            let parts = recited(&model, reply, options).await?;
            anyhow::ensure!(
                parts == expected,
                "{}, {thinking}: {parts:?}",
                reasoner.name
            );
        }
        // a prompt that ends its reasoning says by itself that there is none
        let (_dir, model) = reasoner.load("<think></think>").await?;
        let options = json!({ "response_format": answer_schema() });
        let parts = recited(&model, reasoner.reply, options).await?;
        anyhow::ensure!(parts == expected, "{}, closed: {parts:?}", reasoner.name);
    }
    // M3 starts a reply without reasoning with the closing tag
    let m3 = REASONERS
        .iter()
        .find(|reasoner| reasoner.name == "MiniMax-M3");
    let (_dir, model) = m3.expect("M3").load("").await?;
    let options = json!({ "response_format": answer_schema() });
    let parts = recited(&model, "</mm:think>\"no", options).await?;
    anyhow::ensure!(parts == expected, "M3: {parts:?}");
    Ok(())
}

// Granite 3.3's thinking prompt asks for the tags, whose bytes are tokens of their own here
#[tokio::test]
async fn granite_response_tags_leave_the_content() -> anyhow::Result<()> {
    let reasoner = &REASONERS[2];
    let block = "Write your thoughts between <think></think> and your response between <response></response>.";
    let reply = "<think>Hm.</think><response>Yes.</response>";
    for (asked, content) in [(block, "Yes."), ("", "<response>Yes.</response>")] {
        let (_dir, model) = reasoner.load(asked).await?;
        let options = json!({ "max_tokens": reply.len() });
        let parts = recited(&model, reply, options).await?;
        anyhow::ensure!(
            parts == ("Hm.".to_string(), content.to_string()),
            "{asked}: {parts:?}"
        );
    }
    Ok(())
}

fn cohere_reasoners() -> impl Iterator<Item = &'static Reasoner> {
    let is_cohere = |reasoner: &&Reasoner| reasoner.name.starts_with("Command A");
    REASONERS.iter().filter(is_cohere)
}

// Cohere's prompts close an empty block when thinking is off, and the model still opens its answer
#[tokio::test]
async fn a_schema_holds_in_a_cohere_answer_without_reasoning() -> anyhow::Result<()> {
    let expected = (String::new(), ANSWER.to_string());
    for reasoner in cohere_reasoners() {
        let (_, answer) = reasoner
            .reply
            .split_once("<|END_THINKING|>")
            .expect("an answer");
        let block = "<|START_THINKING|><|END_THINKING|>";
        let (_dir, model) = reasoner.load(block).await?;
        for (reply, thinking) in [
            (answer, json!(null)),
            (answer, json!(false)),
            ("\"no", json!(null)),
            ("<|START_THINKING|>Hm.", json!(null)),
        ] {
            let options =
                json!({ "response_format": answer_schema(), "enable_thinking": thinking });
            let parts = recited(&model, reply, options).await?;
            anyhow::ensure!(
                parts == expected,
                "{}, {thinking}, {reply}: {parts:?}",
                reasoner.name
            );
        }
    }
    Ok(())
}

// the schema takes over where the reasoning ends, whether or not the model opens its answer there, and lets it do so
#[tokio::test]
async fn a_schema_holds_from_the_end_of_cohere_reasoning() -> anyhow::Result<()> {
    for reasoner in cohere_reasoners() {
        let (_dir, model) = reasoner.load("").await?;
        let (reasoning, _) = reasoner.reply.rsplit_once("<|").expect("an answer");
        let mut lengths = Vec::new();
        for reply in [reasoner.reply, &format!("{reasoning}\"no")] {
            recite(&model, reply).await?;
            let request = json!({
                "model": "default",
                "messages": [{ "role": "user", "content": "Go." }],
                "max_tokens": 2 * MOST_REASONING,
                "temperature": 0.0,
                "logits_processors": ["script"],
                "response_format": answer_schema(),
            });
            let response = model
                .chat_json(request.to_string().as_bytes(), MediaAttachments::default())
                .await?;
            model.unregister_logits_processor("script")?;
            let response: Value = serde_json::from_str(&response)?;
            let message = &response["choices"][0]["message"];
            anyhow::ensure!(
                message["reasoning_content"] == "Hm." && message["content"] == ANSWER,
                "{}, {reply}: {response}",
                reasoner.name
            );
            lengths.push(response["usage"]["completion_tokens"].as_u64());
        }
        let opened = lengths[1].map(|length| length + 1);
        anyhow::ensure!(lengths[0] == opened, "no opened answer: {lengths:?}");
    }
    Ok(())
}

#[tokio::test]
async fn a_thinking_budget_ends_cohere_reasoning() -> anyhow::Result<()> {
    for reasoner in cohere_reasoners() {
        let (_dir, model) = reasoner.load("").await?;
        let (header, _) = reasoner.reply.split_once("Hm.").expect("reasoning");
        let endless = format!("{header}m");
        for (budget, is_ended) in [(json!(null), false), (json!(THINK_BUDGET), true)] {
            let options = json!({ "thinking_budget": budget });
            let (reasoning, content) = recited(&model, &endless, options).await?;
            let is_fit = reasoning.starts_with("mm")
                && (reasoning.len() < MOST_REASONING) == is_ended
                && content.starts_with("mm") == is_ended;
            anyhow::ensure!(is_fit, "{}: `{reasoning}`, then `{content}`", reasoner.name);
        }
    }
    Ok(())
}

#[tokio::test]
async fn cohere_models_force_their_own_calls() -> anyhow::Result<()> {
    for reasoner in cohere_reasoners() {
        let dir = crate::minimax_m2_tiny::build_tiny_minimax_m2(0)?;
        let format = reasoner.format;
        let model = load_in_format(dir.path(), COHERE_MARKERS, format, reasoner.opened).await?;
        assert_forces_calls(&model, COHERE_MARKERS).await?;
    }
    Ok(())
}

// their reasoning is a message, which a marker ends that ends every other message too
#[tokio::test]
async fn a_thinking_budget_ends_a_reasoning_message() -> anyhow::Result<()> {
    for reasoner in &REASONERS {
        let Some((header, _)) = reasoner.reply.split_once("Hm.<|e") else {
            continue;
        };
        let (_dir, model) = reasoner.load("").await?;
        let endless = format!("{header}m");
        let most = 2 * MOST_REASONING;
        for (budget, lengths) in [
            (json!(null), MOST_REASONING..most),
            (json!(THINK_BUDGET), THINK_BUDGET..MOST_REASONING),
        ] {
            let options = json!({ "thinking_budget": budget });
            let (reasoning, _) = recited(&model, &endless, options).await?;
            anyhow::ensure!(
                reasoning.starts_with("mm") && lengths.contains(&reasoning.len()),
                "{}, {budget}: `{reasoning}`",
                reasoner.name
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_template_without_tools_refuses_a_forced_call() -> anyhow::Result<()> {
    let dir = crate::minimax_m2_tiny::build_tiny_minimax_m2(0)?;
    let markers = ["<tool_call>", "</tool_call>"];
    publish_without_template(dir.path(), &markers)?;
    std::fs::write(
        dir.path().join(TEMPLATE_FILE),
        "{{ messages[0].content }}<tool_call></tool_call>",
    )?;
    let model = load(dir.path()).await?;
    let named = json!({ "type": "function", "function": { "name": "get_time" } });
    for choice in [json!("required"), named] {
        let Err(error) = reply(&model, &request(&choice)).await else {
            anyhow::bail!("{choice}: answered");
        };
        let error = error.downcast::<ApiError>()?;
        assert_eq!(
            error.kind,
            ApiErrorKind::InvalidRequest,
            "{choice}: {error}"
        );
        assert!(error.message.contains("takes no tools"), "{error}");
    }
    reply(&model, &request(&json!("auto"))).await?;
    Ok(())
}

//! Renders the templates in the repository with ordinary conversations and compares with what was pinned.

use std::{collections::BTreeMap, path::Path};

use either::Either;
use indexmap::IndexMap;
use inference_nn::prompt_text::{TextOrigin, encode_prompt, guard_prompt, readable_prompt};
use inference_protocol::chat_template::{
    ChatTemplateValue, PromptOrigin, RenderedPrompt, render_chat_template,
};
use serde_json::{Value, json};

use tokenizers::Tokenizer;

use super::tokenizer::get_tokenizer;
use crate::gguf::convert_gguf_metadata_to_hf_tokenizer;
use crate::{MessageContent, Tool};

/// A directory of further `.jinja` templates to sweep, such as llama.cpp's `models/templates`.
const TEMPLATES_ENV: &str = "INFERENCE_TEST_PROMPT_TEMPLATES";
/// A file to write every rendered prompt to, for a comparison of two builds.
const DUMP_ENV: &str = "INFERENCE_TEST_PROMPT_DUMP";
/// `tokenizer.json`, `tekken.json`, GGUF or other tokenizer files to encode every prompt with, separated by colons.
const TOKENIZERS_ENV: &str = "INFERENCE_TEST_PROMPT_TOKENIZERS";
const PINS: &str = include_str!("prompt_sweep_pins.json");
const UPDATE_ENV: &str = "INFERENCE_UPDATE_PROMPT_PINS";
const BOS: &str = "<s>";
const EOS: &str = "</s>";

type Messages = Vec<IndexMap<String, MessageContent>>;

pub(super) struct Conversation {
    pub name: &'static str,
    pub messages: Messages,
    pub tools: Vec<Tool>,
    pub thinking: Option<bool>,
}

pub(super) fn messages(value: Value) -> Messages {
    let content = |value: Value| match value {
        Value::Array(rows) => Either::Right(
            rows.into_iter()
                .map(|row| {
                    let Value::Object(row) = row else {
                        panic!("a part is an object")
                    };
                    row.into_iter().collect()
                })
                .collect(),
        ),
        Value::String(text) => Either::Left(text),
        other => panic!("not message content: {other}"),
    };
    let Value::Array(messages) = value else {
        panic!("messages are a list")
    };
    messages
        .into_iter()
        .map(|message| {
            let Value::Object(message) = message else {
                panic!("a message is an object")
            };
            message
                .into_iter()
                .map(|(key, value)| (key, content(value)))
                .collect()
        })
        .collect()
}

pub(super) fn weather_tools() -> Vec<Tool> {
    serde_json::from_value(json!([
        {"type": "function", "function": {
            "name": "get_weather",
            "description": "Weather at a place, e.g. \"Oslo\" <now>\nor later",
            "parameters": {
                "type": "object",
                "properties": {
                    "place": {"type": "string", "description": "A city & country"},
                    "days": {"type": "integer", "enum": [1, 2, 3]},
                    "unit": {"type": ["string", "null"], "default": null}
                },
                "required": ["place"]
            }
        }},
        {"type": "function", "function": {"name": "python", "description": "Runs code", "parameters": {
            "type": "object", "properties": {"code": {"type": "string"}}
        }}}
    ]))
    .unwrap()
}

pub(super) fn conversations() -> Vec<Conversation> {
    let plain = |name, value| Conversation {
        name,
        messages: messages(value),
        tools: Vec::new(),
        thinking: None,
    };
    let call = |arguments: &str| {
        json!([{"id": "call00001", "type": "function",
                "function": {"name": "get_weather", "arguments": arguments}}])
    };
    let with_tools = json!([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Weather in Oslo?"},
        {"role": "assistant", "content": "", "tool_calls": call("{\"place\": \"Oslo, Norway\", \"days\": 2}")},
        {"role": "tool", "name": "get_weather", "tool_call_id": "call00001",
         "content": "{\"sky\": \"clear\", \"low\": -3.5, \"hourly\": [1, 2]}"},
        {"role": "assistant", "content": "Clear, down to -3.5."},
        {"role": "user", "content": "And tomorrow?"}
    ]);
    let history = json!([
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "<think>\nadd them\n</think>\n\nIt is 4.", "reasoning_content": "add them"},
        {"role": "user", "content": "Thanks"},
        {"role": "assistant", "content": "Glad to help."},
        {"role": "user", "content": "And 3+3? /no_think"}
    ]);
    let mut all = vec![
        plain("user", json!([{"role": "user", "content": "Hello there"}])),
        plain(
            "system",
            json!([{"role": "system", "content": "You are a poet."}, {"role": "user", "content": "Write."}]),
        ),
        plain("history", history.clone()),
        plain(
            "awkward spaces",
            json!([
                {"role": "system", "content": "  two spaces \n"},
                {"role": "user", "content": "\n\n leading\tand trailing  \n\n\n"},
                {"role": "assistant", "content": " ok \n"},
                {"role": "user", "content": "   "}
            ]),
        ),
        plain(
            "awkward characters",
            json!([
                {"role": "system", "content": "\u{43}\u{61}\u{66}\u{e9} cafe\u{301} \u{4f60}\u{597d}\u{ff5c}\u{2581} \u{1f469}\u{200d}\u{1f4bb}"},
                {"role": "user", "content": "if a < b && b > c { x[0] |= 1 } // \"q\" 'r' \\ \\n\u{a0}<b>bold</b> {{ y }} \u{f0061}"},
                {"role": "assistant", "content": "ISSTRASSE stra\u{df}e \u{130}"},
                {"role": "user", "content": "\u{645}\u{631}\u{62d}\u{628}\u{627} 0123456789"}
            ]),
        ),
        plain(
            "empty",
            json!([
                {"role": "system", "content": ""},
                {"role": "user", "content": ""},
                {"role": "assistant", "content": ""},
                {"role": "user", "content": ""}
            ]),
        ),
        plain(
            "parts",
            json!([{"role": "user", "content": [
                {"type": "text", "text": "First part. "},
                {"type": "text", "text": " Second <part>"}
            ]}]),
        ),
        Conversation {
            name: "tools",
            messages: messages(with_tools),
            tools: weather_tools(),
            thinking: None,
        },
        Conversation {
            name: "tools offered",
            messages: messages(json!([{"role": "user", "content": "Hi"}])),
            tools: weather_tools(),
            thinking: Some(false),
        },
        Conversation {
            name: "awkward tools",
            messages: messages(json!([
                {"role": "user", "content": "Weather"},
                {"role": "assistant", "content": " Looking.\n", "reasoning_content": "\nI should look\n",
                 "tool_calls": call("{\"place\": \" <\\\"\u{d8}sl\u{f8}\\\"> \\n\", \"at\": {\"b\": [true, null], \"a\": \"\"}, \"-x\": 1e2}")},
                {"role": "tool", "name": "get_weather", "tool_call_id": "call00001", "content": "\n no: <error code=\"1\"/> \n"}
            ])),
            tools: weather_tools(),
            thinking: Some(true),
        },
    ];
    for (name, thinking) in [("history thinking", true), ("history no thinking", false)] {
        all.push(Conversation {
            thinking: Some(thinking),
            ..plain(name, history.clone())
        });
    }
    all
}

/// The templates under `dir` by their path from it: `.jinja` files, and `.json` ones that hold a `chat_template`.
fn collect(root: &Path, dir: &Path, found: &mut BTreeMap<String, ChatTemplateValue>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.strip_prefix(root).unwrap().display().to_string();
        let skipped = ["target", "node_modules", "tests"]
            .iter()
            .any(|skipped| path.ends_with(skipped));
        if path.is_dir() {
            if !skipped {
                collect(root, &path, found);
            }
        } else if name.ends_with(".jinja") {
            let source = std::fs::read_to_string(&path).unwrap();
            found.insert(name, ChatTemplateValue(Either::Left(source)));
        } else if name.starts_with("chat_templates/") && name.ends_with(".json") {
            let file: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            if let Some(source) = file["chat_template"].as_str() {
                found.insert(name, ChatTemplateValue(Either::Left(source.to_string())));
            }
        }
    }
}

fn repository_templates() -> BTreeMap<String, ChatTemplateValue> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut found = BTreeMap::new();
    for dir in ["chat_templates", "crates"] {
        collect(&root, &root.join(dir), &mut found);
    }
    found
}

/// Those in the repository and those in the directory the environment names.
pub(super) fn templates() -> BTreeMap<String, ChatTemplateValue> {
    let mut found = repository_templates();
    if let Some(dir) = std::env::var_os(TEMPLATES_ENV) {
        collect(Path::new(&dir), Path::new(&dir), &mut found);
    }
    found
}

pub(super) fn render(
    template: &ChatTemplateValue,
    conversation: &Conversation,
) -> anyhow::Result<RenderedPrompt> {
    render_chat_template(
        conversation.messages.clone(),
        true,
        conversation.thinking,
        None,
        template,
        Some(BOS.to_string()),
        Some(EOS.to_string()),
        Some("<unk>".to_string()),
        conversation.tools.clone(),
    )
}

/// FNV-1a, which stays the same between toolchains.
fn digest(text: &str) -> String {
    let hash = text.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    hash.to_string()
}

#[test]
fn templates_render_what_was_pinned() {
    let mut pins: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    let mut dump: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    let ours = repository_templates();
    for (name, template) in templates() {
        // such a prompt changes with the day
        let dated = template.0.as_ref().left().unwrap().contains("strftime_now");
        for conversation in conversations() {
            let rendered = render(&template, &conversation).map(|prompt| prompt.text);
            let pin = rendered.as_deref().map_or("refused".to_string(), digest);
            if ours.contains_key(&name) && !dated {
                pins.entry(name.clone())
                    .or_default()
                    .insert(conversation.name.to_string(), pin);
            }
            dump.entry(name.clone()).or_default().insert(
                conversation.name.to_string(),
                rendered.unwrap_or_else(|error| format!("refused: {error:#}")),
            );
        }
    }
    if let Some(path) = std::env::var_os(DUMP_ENV) {
        std::fs::write(path, serde_json::to_vec_pretty(&dump).unwrap()).unwrap();
    }
    if std::env::var_os(UPDATE_ENV).is_some() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("src/pipeline/prompt_sweep_pins.json");
        std::fs::write(path, serde_json::to_string_pretty(&pins).unwrap() + "\n").unwrap();
        return;
    }
    let expected: BTreeMap<String, BTreeMap<String, String>> = serde_json::from_str(PINS).unwrap();
    assert_eq!(pins, expected);
}

pub(super) fn guarded(tokenizer: &Tokenizer, prompt: &RenderedPrompt) -> anyhow::Result<String> {
    let origin = match &prompt.origin {
        PromptOrigin::Ranges(ranges) => TextOrigin::Ranges(ranges.clone()),
        PromptOrigin::Texts(texts) => TextOrigin::Texts(texts.clone()),
    };
    guard_prompt(tokenizer, &prompt.text, &origin, &prompt.breaks, &[])
}

/// Every prompt that the templates render, with where it is from.
fn prompts() -> Vec<(String, RenderedPrompt)> {
    let conversations = conversations();
    let mut prompts = Vec::new();
    for (name, template) in templates() {
        for conversation in &conversations {
            if let Ok(prompt) = render(&template, conversation) {
                prompts.push((format!("{name}: {}", conversation.name), prompt));
            }
        }
    }
    prompts
}

#[test]
fn every_template_tells_its_text_from_the_messages() {
    let unknown = prompts()
        .into_iter()
        .filter(|(_, prompt)| matches!(prompt.origin, PromptOrigin::Texts(_)))
        .map(|(name, _)| name)
        .collect::<Vec<_>>();
    assert!(unknown.is_empty(), "{unknown:#?}");
}

/// The tokenizers that the environment names, GGUFs' among them.
pub(super) fn tokenizers_to_try() -> Vec<(String, Tokenizer)> {
    let load = |file: &str| {
        if !file.ends_with(".gguf") {
            return get_tokenizer(file, None);
        }
        let archive = inference_quant::GgufArchive::open_file(file)?;
        Ok(convert_gguf_metadata_to_hf_tokenizer(archive.metadata())?.tokenizer)
    };
    let files = std::env::var(TOKENIZERS_ENV).unwrap_or_default();
    let mut loaded = Vec::new();
    for file in files.split(':').filter(|file| !file.is_empty()) {
        match load(file) {
            Ok(tokenizer) => loaded.push((file.to_string(), tokenizer)),
            // one the engine cannot load either
            Err(error) => println!("skipped {file}: {error:#}"),
        }
    }
    loaded
}

#[test]
fn ordinary_prompts_keep_their_tokens() {
    let prompts = prompts();
    let (mut same, mut guards) = (0, BTreeMap::new());
    for (file, tokenizer) in tokenizers_to_try() {
        for (name, prompt) in &prompts {
            for special in [false, true] {
                let expected = tokenizer
                    .encode_fast(prompt.text.as_str(), special)
                    .unwrap();
                let text =
                    guarded(&tokenizer, prompt).unwrap_or_else(|e| panic!("{file} {name}: {e}"));
                assert_eq!(readable_prompt(&text), prompt.text);
                let ids = encode_prompt(&tokenizer, &text, special).unwrap();
                if text == prompt.text {
                    assert_eq!(ids, expected.get_ids(), "{file} {name}");
                    same += 1;
                } else {
                    *guards.entry(name.clone()).or_insert(0) += 1;
                }
            }
        }
    }
    println!("{same} equal; with spelled tokens: {guards:#?}");
}

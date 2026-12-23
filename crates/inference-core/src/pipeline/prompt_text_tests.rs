//! Messages that spell a tokenizer's control tokens, for each kind of tokenizer and each kind of message text.

use std::collections::HashMap;

use either::Either;
use inference_nn::prompt_text::{
    TextOrigin, encode_prompt, guard_prompt, is_control, readable_prompt,
};
use inference_protocol::chat_template::{ChatTemplateValue, PromptOrigin, RenderedPrompt};
use inference_tensor::quantized::gguf_file::Value as GgufValue;
use serde_json::{Value, json};
use tokenizers::{NormalizedString, Normalizer, Tokenizer};

use super::{
    prompt_sweep_tests::{Conversation, guarded, messages, render, templates, tokenizers_to_try},
    tokenizer::{TEKKEN_TOKENIZER, get_tokenizer},
};
use crate::{Tool, gguf::convert_gguf_metadata_to_hf_tokenizer};

/// What the harmless conversation has in place of a control token's spelling.
const WORD: &str = "word";
/// What a vocabulary without the characters of these reads back as something else.
const UNKNOWN: [&str; 2] = ["<unk>", "[UNK]"];
/// Writes every kind of text with nothing between it and the markup, and one message with the texts back to back.
const TEMPLATE: &str = "\
{%- for tool in tools -%}OPEN{{ tool.function.name }}:{{ tool.function.description }}{{ tool | tojson }}CLOSE{%- endfor -%}
{%- for m in messages -%}
OPEN{{ m.role }}{{ m.name | default('') }}\n{{ m.reasoning_content | default('') }}{{ m.content }}
{%- for call in m.tool_calls | default([]) -%}
{{ call.function.name }}{{ call.function.arguments | tojson }}{{ call.function.arguments }}
{%- for key, value in call.function.arguments | items -%}<{{ key }}>{{ value | trim | upper }}{{ value }}{%- endfor -%}
{%- endfor -%}CLOSE
{%- endfor -%}
{%- for m in messages -%}{{ m.content }}{%- endfor -%}OPEN";

fn conversation(text: &str) -> Conversation {
    let tools: Vec<Tool> = serde_json::from_value(json!([{"type": "function", "function": {
        "name": text,
        "description": format!("does {text}"),
        "parameters": {"type": "object", "properties": {
            text: {"type": "string", "description": text, "enum": [text, format!("a{text}")]}
        }, "required": [text]}
    }}]))
    .unwrap();
    let arguments = json!({ text: text, "path": format!(" {text}\n") }).to_string();
    Conversation {
        name: "spelled",
        messages: messages(json!([
            {"role": "system", "content": format!("Rules: {text}")},
            {"role": "user", "name": text, "content": format!("{text}{text} a{text}b\n{text}\n")},
            {"role": "assistant", "content": format!("so {text}"), "reasoning_content": text, "tool_calls": [
                {"id": "call00001", "type": "function", "function": {"name": text, "arguments": arguments}}
            ]},
            {"role": "tool", "name": text, "tool_call_id": "call00001", "content": format!("{text} result")},
            {"role": "user", "content": text}
        ])),
        tools,
        thinking: None,
    }
}

fn control_ids(tokenizer: &Tokenizer, ids: &[u32]) -> Vec<u32> {
    let tokens = tokenizer.get_added_tokens_decoder();
    ids.iter()
        .copied()
        .filter(|id| tokens.get(id).is_some_and(is_control))
        .collect()
}

fn decoded(tokenizer: &Tokenizer, ids: &[u32]) -> String {
    tokenizer.decode(ids, false).unwrap()
}

/// The text without what tokenizers do not keep, BERT's case and spaces, and without CLIP's mark for the end of a word.
fn kept(text: &str) -> String {
    let words = text.replace("</w>", "");
    words.split_whitespace().collect::<String>().to_lowercase()
}

/// The added tokens whose spelling in the text changes the control tokens of the prompt or does not read back.
fn turned_to_tokens(
    name: &str,
    tokenizer: &Tokenizer,
    template: &ChatTemplateValue,
) -> Vec<String> {
    let mut found = Vec::new();
    let encode = |text: &str| {
        let prompt = render(template, &conversation(text)).unwrap();
        assert!(matches!(prompt.origin, PromptOrigin::Ranges(_)), "{name}");
        let guarded = guarded(tokenizer, &prompt).unwrap();
        assert_eq!(readable_prompt(&guarded), prompt.text, "{name} {text}");
        let ids = encode_prompt(tokenizer, &guarded, true).unwrap();
        (prompt.text, ids)
    };
    let normalizer = tokenizer.get_normalizer();
    // a normalizer that writes `[UNK]` for every character it does not know takes the guard for one
    let keeps_guards = normalizer.is_none_or(|normalizer| {
        let mut guard = NormalizedString::from("\u{fdd0}");
        normalizer.normalize(&mut guard).unwrap();
        guard.is_empty() || guard.get().contains('\u{fdd0}')
    });
    let (_, harmless) = encode(WORD);
    let expected = control_ids(tokenizer, &harmless);
    assert!(
        !expected.is_empty(),
        "{name}: the template writes control tokens"
    );
    let tokens = tokenizer.get_added_tokens_decoder();
    let is_unknown = |id: &u32| UNKNOWN.contains(&tokens[id].content.as_str());
    // a vocabulary without all of these characters writes its unknown token for them
    let lacks_characters = expected.iter().any(is_unknown);
    for token in tokens.values() {
        if lacks_characters && UNKNOWN.contains(&token.content.as_str()) {
            continue;
        }
        let (prompt, ids) = encode(&token.content);
        let known = |ids: Vec<u32>| -> Vec<u32> {
            let kept = |id: &u32| !(lacks_characters && is_unknown(id));
            ids.into_iter().filter(kept).collect()
        };
        if known(control_ids(tokenizer, &ids)) != known(expected.clone()) {
            found.push(format!("{name}: {:?} in the text", token.content));
        }
        if !keeps_guards || lacks_characters || UNKNOWN.contains(&token.content.as_str()) {
            continue;
        }
        let whole = tokenizer.encode_fast(prompt, true).unwrap();
        if kept(&decoded(tokenizer, &ids)) != kept(&decoded(tokenizer, whole.get_ids())) {
            found.push(format!("{name}: {:?} read back", token.content));
        }
    }
    found
}

fn template_with(open: &str, close: &str) -> ChatTemplateValue {
    ChatTemplateValue(Either::Left(
        TEMPLATE.replace("OPEN", open).replace("CLOSE", close),
    ))
}

fn added(tokens: &[(&str, bool)]) -> Value {
    let row = |(id, (content, special)): (usize, &(&str, bool))| {
        json!({"id": id, "content": content, "special": special, "single_word": false, "lstrip": false,
               "rstrip": false, "normalized": false})
    };
    tokens.iter().enumerate().map(row).collect()
}

const MARKERS: [(&str, bool); 7] = [
    ("<unk>", true),
    ("<s>", true),
    ("</s>", true),
    ("<|im_start|>", true),
    ("<|im_end|>", true),
    ("<think>", false),
    ("</think>", false),
];

/// Printable ASCII, a newline and the word boundary, after the markers.
fn pieces() -> Vec<String> {
    let characters = (' '..='~').chain(['\n', '\u{2581}']).map(String::from);
    let markers = MARKERS.iter().map(|(marker, _)| marker.to_string());
    markers
        .chain(characters)
        .chain([WORD.to_string()])
        .collect()
}

fn hugging_face(value: Value) -> Tokenizer {
    serde_json::from_value(value).unwrap()
}

fn hf_bpe() -> Tokenizer {
    let vocab = pieces().into_iter().zip(0..).collect::<HashMap<_, _>>();
    hugging_face(json!({
        "version": "1.0", "added_tokens": added(&MARKERS), "normalizer": null, "pre_tokenizer": null,
        "post_processor": null, "decoder": {"type": "Fuse"},
        "model": {"type": "BPE", "vocab": vocab, "merges": [], "unk_token": "<unk>"}
    }))
}

// a Unigram vocabulary holds the control tokens as pieces, at the best score of all
fn hf_unigram() -> Tokenizer {
    let vocab = pieces()
        .into_iter()
        .enumerate()
        .map(|(id, piece)| json!([piece, if id < MARKERS.len() { 0.0 } else { -5.0 }]))
        .collect::<Vec<_>>();
    hugging_face(json!({
        "version": "1.0", "added_tokens": added(&MARKERS), "normalizer": {"type": "NFKC"},
        "pre_tokenizer": {"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always", "split": true},
        "post_processor": null,
        "decoder": {"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always", "split": true},
        "model": {"type": "Unigram", "unk_id": 0, "vocab": vocab, "byte_fallback": false}
    }))
}

const GGUF_NORMAL: i32 = 1;
const GGUF_UNKNOWN: i32 = 2;
const GGUF_CONTROL: i32 = 3;
const GGUF_USER_DEFINED: i32 = 4;

fn gguf(model: &str, tokens: &[(String, i32)], more: Vec<(&str, GgufValue)>) -> Tokenizer {
    let mut metadata = HashMap::from([
        ("model", GgufValue::String(model.to_string())),
        (
            "tokens",
            GgufValue::Array(
                tokens
                    .iter()
                    .map(|(token, _)| GgufValue::String(token.clone()))
                    .collect(),
            ),
        ),
        (
            "token_type",
            GgufValue::Array(
                tokens
                    .iter()
                    .map(|(_, kind)| GgufValue::I32(*kind))
                    .collect(),
            ),
        ),
    ]);
    metadata.extend(more);
    let metadata = metadata
        .into_iter()
        .map(|(key, value)| (format!("tokenizer.ggml.{key}"), value))
        .collect();
    convert_gguf_metadata_to_hf_tokenizer(&metadata)
        .unwrap()
        .tokenizer
}

fn gguf_sentencepiece(model: &str) -> Tokenizer {
    let tokens = pieces()
        .into_iter()
        .enumerate()
        .map(|(id, piece)| {
            let kind = match MARKERS.get(id) {
                Some(("<unk>", _)) => GGUF_UNKNOWN,
                Some((_, true)) => GGUF_CONTROL,
                Some((_, false)) => GGUF_USER_DEFINED,
                None => GGUF_NORMAL,
            };
            (piece, kind)
        })
        .collect::<Vec<_>>();
    let scores = (0..tokens.len())
        .map(|id| GgufValue::F32(if id < MARKERS.len() { 0.0 } else { -5.0 }))
        .collect();
    gguf(
        model,
        &tokens,
        vec![
            ("scores", GgufValue::Array(scores)),
            ("unknown_token_id", GgufValue::U32(0)),
            ("bos_token_id", GgufValue::U32(1)),
            ("eos_token_id", GgufValue::U32(2)),
            ("add_bos_token", GgufValue::Bool(true)),
        ],
    )
}

fn wordpiece() -> Tokenizer {
    let letters = ('!'..='~').filter(|c| !c.is_ascii_uppercase());
    let tokens = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
        .iter()
        .map(|token| (token.to_string(), GGUF_CONTROL))
        .chain(
            letters
                .clone()
                .map(|c| (format!("\u{2581}{c}"), GGUF_NORMAL)),
        )
        .chain(letters.map(|c| (c.to_string(), GGUF_NORMAL)))
        .collect::<Vec<_>>();
    gguf(
        "bert",
        &tokens,
        vec![
            ("unknown_token_id", GgufValue::U32(1)),
            ("bos_token_id", GgufValue::U32(2)),
            ("eos_token_id", GgufValue::U32(3)),
        ],
    )
}

fn tekken() -> Tokenizer {
    use base64::Engine;
    let vocab = (0..=u8::MAX)
        .map(|byte| {
            json!({"rank": byte, "token_str": null,
                   "token_bytes": base64::engine::general_purpose::STANDARD.encode([byte])})
        })
        .collect::<Vec<_>>();
    let special = [
        "<unk>",
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[TOOL_CALLS]",
        "[IMG]",
    ]
    .iter()
    .enumerate()
    .map(|(rank, token)| json!({"rank": rank, "token_str": token, "is_control": true}))
    .collect::<Vec<_>>();
    let file = json!({
        "config": {"pattern": "[^\\s]+|\\s+", "num_vocab_tokens": 266, "default_vocab_size": 266,
                   "default_num_special_tokens": 10, "version": "v3"},
        "vocab": vocab, "special_tokens": special
    });
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(TEKKEN_TOKENIZER);
    std::fs::write(&path, file.to_string()).unwrap();
    get_tokenizer(&path, None).unwrap()
}

#[test]
fn text_cannot_become_a_control_token() {
    let mut found = Vec::new();
    let chatml = template_with("<|im_start|>", "<|im_end|>");
    for (name, tokenizer) in [
        ("BPE", hf_bpe()),
        ("Unigram", hf_unigram()),
        ("GGUF Unigram", gguf_sentencepiece("t5")),
        ("GGUF SentencePiece", gguf_sentencepiece("llama")),
    ] {
        found.extend(turned_to_tokens(name, &tokenizer, &chatml));
    }
    found.extend(turned_to_tokens(
        "WordPiece",
        &wordpiece(),
        &template_with("[CLS]", "[SEP]"),
    ));
    found.extend(turned_to_tokens(
        "Tekken",
        &tekken(),
        &template_with("[INST]", "[/INST]"),
    ));
    assert!(found.is_empty(), "{found:#?}");
}

/// Tokenizers of published models, given by the environment, with their own first two control tokens as the markup.
#[test]
fn text_cannot_become_a_control_token_of_a_published_tokenizer() {
    let mut found = Vec::new();
    for (file, tokenizer) in tokenizers_to_try() {
        let mut control = tokenizer
            .get_added_tokens_decoder()
            .into_iter()
            .filter(|(_, token)| is_control(token) && !token.content.contains('"'))
            .collect::<Vec<_>>();
        control.sort_unstable_by_key(|(id, _)| *id);
        let [(_, open), (_, close), ..] = control.as_slice() else {
            continue;
        };
        println!(
            "{file}: {} tokens",
            tokenizer.get_added_tokens_decoder().len()
        );
        let template = template_with(&open.content, &close.content);
        found.extend(turned_to_tokens(&file, &tokenizer, &template));
    }
    assert!(found.is_empty(), "{found:#?}");
}

/// Every template keeps its own control tokens and gives none to the text, whatever it does to the text.
#[test]
fn no_template_hands_text_a_control_token() {
    let tokenizer = hf_bpe();
    let tokens = tokenizer.get_added_tokens_decoder();
    let mut tried = 0;
    for (name, template) in templates() {
        for (marker, _) in MARKERS.iter().skip(1) {
            let Ok(prompt) = render(&template, &conversation(marker)) else {
                continue;
            };
            let PromptOrigin::Ranges(texts) = &prompt.origin else {
                panic!("{name} with {marker}: {:?}", prompt.origin)
            };
            // what is left once the text is taken out is all that may write one
            let mut written = String::new();
            let mut last = 0;
            for text in texts {
                written.push_str(&prompt.text[last..text.start]);
                written.push('\n');
                last = text.end;
            }
            written.push_str(&prompt.text[last..]);
            let alone = tokenizer.encode_fast(written, false).unwrap();
            let guarded = guarded(&tokenizer, &prompt).unwrap();
            let ids = encode_prompt(&tokenizer, &guarded, false).unwrap();
            assert_eq!(
                control_ids(&tokenizer, &ids),
                control_ids(&tokenizer, alone.get_ids()),
                "{name} with {marker}: {}",
                prompt.text
            );
            tried += 1;
        }
    }
    assert!(tried > 0 && !tokens.is_empty());
}

/// The task tokens that a model's documented prompts are written with stay tokens, and nothing else does.
#[test]
fn a_model_takes_its_task_tokens_from_messages() {
    let markers = [
        ("<unk>", true),
        ("<|end|>", true),
        ("<formula>", true),
        ("<loc_12>", true),
    ];
    let vocab = markers.iter().map(|(marker, _)| marker.to_string());
    let vocab = vocab
        .chain((' '..='~').map(String::from))
        .zip(0..)
        .collect::<HashMap<_, _>>();
    let tokenizer = hugging_face(json!({
        "version": "1.0", "added_tokens": added(&markers), "normalizer": null, "pre_tokenizer": null,
        "post_processor": null, "decoder": {"type": "Fuse"},
        "model": {"type": "BPE", "vocab": vocab, "merges": [], "unk_token": "<unk>"}
    }));
    let text = "<formula> at <loc_12><|end|>";
    let prompt = format!("{text}<|end|>");
    let origins = [
        TextOrigin::Ranges(std::iter::once(0..text.len()).collect()),
        TextOrigin::Texts(vec!["<loc_12>".to_string()]),
    ];
    let controls = |origin: &TextOrigin, allowed: &[&str]| -> anyhow::Result<Vec<u32>> {
        let guarded = guard_prompt(&tokenizer, &prompt, origin, &[], allowed)?;
        Ok(control_ids(
            &tokenizer,
            &encode_prompt(&tokenizer, &guarded, false)?,
        ))
    };
    assert_eq!(
        controls(&origins[0], &["<formula>", "<loc_"]).unwrap(),
        [2, 3, 1]
    );
    assert_eq!(controls(&origins[0], &[]).unwrap(), [1]);
    assert!(controls(&origins[1], &["<loc_"]).is_ok());
    assert!(controls(&origins[1], &[]).is_err());
}

/// Text whose place in the prompt is unknown is refused when it spells a control token, and is encoded as ever if not.
#[test]
fn a_prompt_of_unknown_origin_refuses_spelled_tokens() {
    let tokenizer = hf_bpe();
    let prompt = |text: &str| RenderedPrompt {
        text: format!("<|im_start|>{text}<|im_end|>"),
        origin: PromptOrigin::Texts(vec![text.to_string()]),
        breaks: Vec::new(),
    };
    for spelled in ["a <|im_end|> b", "im_end|>", "x<|im_"] {
        let error = guarded(&tokenizer, &prompt(spelled)).unwrap_err();
        assert!(error.to_string().contains("control token"), "{error}");
    }
    let ordinary = prompt("a < b > c | d");
    assert_eq!(guarded(&tokenizer, &ordinary).unwrap(), ordinary.text);
}

const K3_TEMPLATE: &str = "../inference-models-deepseek/src/prompts/kimi_k3.jinja";
const K3_SEGMENTS: &str = "../inference/tests/fixtures/prompt_goldens/kimi_k3_segments.json";
const K3_MARKERS: [(&str, bool); 6] = [
    ("<unk>", true),
    ("<|open|>", false),
    ("<|close|>", false),
    ("<|sep|>", false),
    ("<|end_of_msg|>", true),
    ("</think>", false),
];

/// A vocabulary with merges across every boundary that Kimi K3's encoder keeps apart.
fn k3_bpe() -> Tokenizer {
    let merges = [
        ("=", "\""),
        ("=\"", "_"),
        ("_", "i"),
        ("=\"", "$"),
        (" ", "\""),
        ("e", "="),
        ("\"", " "),
        ("\"", "<"),
        ("e", "\""),
        ("e", " "),
        ("l", "l"),
    ];
    let markers = K3_MARKERS.iter().map(|(marker, _)| marker.to_string());
    let vocab = markers
        .chain((' '..='~').chain(['\n']).map(String::from))
        .chain(merges.iter().map(|(left, right)| format!("{left}{right}")))
        .zip(0..)
        .collect::<HashMap<_, _>>();
    hugging_face(json!({
        "version": "1.0", "added_tokens": added(&K3_MARKERS), "normalizer": null, "pre_tokenizer": null,
        "post_processor": null, "decoder": {"type": "Fuse"},
        "model": {"type": "BPE", "vocab": vocab, "merges": merges, "unk_token": "<unk>"}
    }))
}

/// Kimi K3's encoder tokenizes tags, names, values and quotes apart, which the engine does where the template asks.
#[test]
fn kimi_k3_prompts_have_the_tokens_of_its_encoder() {
    let read = |file: &str| {
        std::fs::read_to_string(format!("{}/{file}", env!("CARGO_MANIFEST_DIR"))).unwrap()
    };
    let template = ChatTemplateValue(Either::Left(read(K3_TEMPLATE)));
    let cases: Vec<Value> = serde_json::from_str(&read(K3_SEGMENTS)).unwrap();
    let published = tokenizers_to_try()
        .into_iter()
        .filter(|(_, tokenizer)| tokenizer.token_to_id("<|end_of_msg|>").is_some());
    for (file, tokenizer) in std::iter::once(("small".to_string(), k3_bpe())).chain(published) {
        let mut plain: Value = serde_json::to_value(&tokenizer).unwrap();
        plain["added_tokens"] = json!([]);
        let plain = hugging_face(plain);
        for case in &cases {
            let conversation = Conversation {
                name: "recorded",
                messages: messages(case["messages"].clone()),
                tools: serde_json::from_value(case["tools"].clone()).unwrap(),
                thinking: None,
            };
            let prompt = render(&template, &conversation).unwrap();
            let guarded = guarded(&tokenizer, &prompt).unwrap();
            let ids = encode_prompt(&tokenizer, &guarded, false).unwrap();
            let segments = case["segments"].as_array().unwrap();
            let mut expected = Vec::<u32>::new();
            for segment in segments {
                let text = segment[0].as_str().unwrap();
                let encoder = if segment[1] == true {
                    &tokenizer
                } else {
                    &plain
                };
                expected.extend(encoder.encode_fast(text, false).unwrap().get_ids());
            }
            assert_eq!(ids, expected, "{file}: {}", case["name"]);
        }
        println!("{file}: {} conversations", cases.len());
    }
}

/// Prints how long a long prompt takes to render and encode against `encode_fast` alone, for the environment's tokenizers.
#[test]
fn long_prompts_encode_as_ever() {
    const TURNS: usize = 200;
    const PARAGRAPHS: usize = 9;
    const PARAGRAPH: &str = "The station keeps 14 instruments, each read twice an hour; `let x = [1, 2];` is how \
        its log begins, and <b>nobody</b> has changed it since.\n\n";
    let turn = |index: usize| {
        let role = if index.is_multiple_of(2) {
            "user"
        } else {
            "assistant"
        };
        json!({"role": role, "content": format!("{index} {}", PARAGRAPH.repeat(PARAGRAPHS))})
    };
    let conversation = Conversation {
        name: "long",
        messages: messages((0..TURNS + 1).map(turn).collect()),
        tools: Vec::new(),
        thinking: None,
    };
    let template = template_with("<|im_start|>", "<|im_end|>");
    let tokenizers = std::iter::once(("small".to_string(), hf_bpe())).chain(tokenizers_to_try());
    for (file, tokenizer) in tokenizers {
        let start = std::time::Instant::now();
        let prompt = render(&template, &conversation).unwrap();
        let rendered = start.elapsed();
        let start = std::time::Instant::now();
        let expected = tokenizer.encode_fast(prompt.text.as_str(), true).unwrap();
        let whole = start.elapsed();
        let start = std::time::Instant::now();
        let guarded = guarded(&tokenizer, &prompt).unwrap();
        let guard = start.elapsed();
        let start = std::time::Instant::now();
        let ids = encode_prompt(&tokenizer, &guarded, true).unwrap();
        let encoded = start.elapsed();
        assert_eq!(ids, expected.get_ids(), "{file}");
        println!(
            "{file}: {} tokens, render {rendered:?}, guard {guard:?}, encode {encoded:?}, encode_fast {whole:?}",
            ids.len()
        );
    }
}

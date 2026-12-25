//! The prompts of models that ship a Python encoder instead of a chat template, against what those encoders write
//! (`scripts/prompt_format_reference.py`). Tiny checkpoints of the same model types, without a template of their own,
//! render each conversation through the engine, and the token ids must be those of the recorded prompt.

use std::path::Path;

use crate::minimax_01_tiny::{M1_ALPHA, PARTIAL_ROTARY_DIM, build_tiny_minimax_01};
use crate::tiny_harness::{convert_hf_to_gguf_tempdir, load_gguf_cpu, load_hf_cpu};

const GOLDENS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/prompt_goldens");
const BASE_TOKENIZER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/paddleocr_vl/tiny/tokenizer.json"
);
pub(crate) const TEMPLATE_FILE: &str = "chat_template.jinja";
const GGUF_FILE: &str = "prompts.gguf";
pub(crate) const DSA_TOPK: usize = 6;

pub(crate) const KIMI_K3_MARKERS: [&str; 4] =
    ["<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"];
pub(crate) const DEEPSEEK_MARKERS: [&str; 8] = [
    "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>",
    "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>",
    "<\u{ff5c}User\u{ff5c}>",
    "<\u{ff5c}Assistant\u{ff5c}>",
    "<\u{ff5c}latest_reminder\u{ff5c}>",
    "\u{ff5c}DSML\u{ff5c}",
    "<think>",
    "</think>",
];

fn golden(name: &str) -> anyhow::Result<Vec<serde_json::Value>> {
    let text = std::fs::read_to_string(format!("{GOLDENS}/{name}.json"))?;
    Ok(serde_json::from_str(&text)?)
}

/// `dir` as such a model is published: the model's markers as single tokens, and no chat template. The markers take the
/// ids of the lowest control bytes, which no prompt holds, so the vocabulary keeps the size of the embedding.
pub(crate) fn publish_without_template(dir: &Path, markers: &[&str]) -> anyhow::Result<()> {
    let mut tokenizer: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(BASE_TOKENIZER)?)?;
    for (byte, marker) in (1..).zip(markers) {
        let vocab = tokenizer["model"]["vocab"]
            .as_object_mut()
            .expect("a vocabulary");
        let id = vocab
            .shift_remove(&format!("<0x{byte:02X}>"))
            .expect("a byte token");
        vocab.insert(marker.to_string(), id.clone());
        tokenizer["added_tokens"]
            .as_array_mut()
            .expect("added tokens")
            .push(serde_json::json!({
                "id": id, "content": marker, "single_word": false, "lstrip": false, "rstrip": false,
                "normalized": false, "special": true,
            }));
    }
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string())?;
    std::fs::remove_file(dir.join(TEMPLATE_FILE))?;
    Ok(())
}

// `low` in the releases that know `high` and `max`, `medium` in those that know `low` too
const NEAREST_EFFORT: &str = "high";

async fn render(model: &inference::Model, case: &serde_json::Value) -> Result<Vec<u32>, String> {
    let mut request = serde_json::json!({ "model": "default", "messages": case["messages"] });
    for key in ["tools", "enable_thinking", "reasoning_effort"] {
        if let Some(value) = case.get(key) {
            request[key] = value.clone();
        }
    }
    let response = model
        .tokenize_chat_json(request.to_string().as_bytes())
        .await
        .map_err(|error| error.to_string())?;
    let response: serde_json::Value = serde_json::from_str(&response).map_err(|e| e.to_string())?;
    serde_json::from_value(response["tokens"].clone()).map_err(|e| e.to_string())
}

/// Every way in which `model` departs from the recorded prompts, by case.
async fn mismatches(
    model: &inference::Model,
    cases: &[serde_json::Value],
) -> anyhow::Result<Vec<String>> {
    let mut found = Vec::new();
    for case in cases {
        let name = case["name"].as_str().unwrap_or_default();
        let rendered = render(model, case).await;
        let Some(prompt) = case.get("prompt") else {
            // an effort the encoder refuses is read as the nearest one it takes
            if case.get("reasoning_effort").is_some() {
                let mut nearest = case.clone();
                nearest["reasoning_effort"] = NEAREST_EFFORT.into();
                if rendered.is_err() || rendered != render(model, &nearest).await {
                    found.push(format!("{name}: {rendered:?} is not `{NEAREST_EFFORT}`"));
                }
                continue;
            }
            if rendered.is_ok() {
                found.push(format!(
                    "{name}: the encoder refuses it, the engine does not"
                ));
            }
            continue;
        };
        let request = serde_json::json!({ "text": prompt, "add_special_tokens": false });
        let expected: serde_json::Value =
            serde_json::from_str(&model.tokenize_json(request.to_string().as_bytes()).await?)?;
        let expected: Vec<u32> = serde_json::from_value(expected["tokens"].clone())?;
        match rendered {
            Err(error) => found.push(format!("{name}: {error}")),
            Ok(actual) if actual != expected => {
                let request = serde_json::json!({ "tokens": actual, "skip_special_tokens": false });
                let text = model
                    .detokenize_json(request.to_string().as_bytes())
                    .await?;
                found.push(format!("{name}:\n  engine  {text}\n  encoder {prompt}"));
            }
            Ok(_) => {}
        }
    }
    Ok(found)
}

async fn assert_matches(model: &inference::Model, name: &str) -> anyhow::Result<()> {
    let cases = golden(name)?;
    anyhow::ensure!(!cases.is_empty(), "{name}: no cases");
    let found = mismatches(model, &cases).await?;
    anyhow::ensure!(
        found.is_empty(),
        "{name}: {} of {} cases differ\n{}",
        found.len(),
        cases.len(),
        found.join("\n")
    );
    Ok(())
}

/// `dir` converted to a GGUF that embeds `template`, loaded without a template beside it.
async fn load_gguf_embedding(
    dir: &Path,
    template: &str,
    tokenizer_pre: &str,
) -> anyhow::Result<(tempfile::TempDir, inference::Model)> {
    let file = dir.join(TEMPLATE_FILE);
    std::fs::write(&file, template)?;
    let gguf_dir = convert_hf_to_gguf_tempdir(dir, GGUF_FILE, tokenizer_pre)?;
    std::fs::remove_file(file)?;
    let model = load_gguf_cpu(gguf_dir.path(), GGUF_FILE, dir, false).await?;
    Ok((gguf_dir, model))
}

pub(crate) async fn tokens_of(model: &inference::Model, text: &str) -> anyhow::Result<Vec<u32>> {
    let request = serde_json::json!({ "text": text, "add_special_tokens": false });
    let response: serde_json::Value =
        serde_json::from_str(&model.tokenize_json(request.to_string().as_bytes()).await?)?;
    Ok(serde_json::from_value(response["tokens"].clone())?)
}

/// The tokens of `text` as text, whatever markers it spells: no marker outlives the cuts, and this vocabulary merges
/// nothing across them.
async fn text_tokens_of(model: &inference::Model, text: &str) -> anyhow::Result<Vec<u32>> {
    let mut tokens = Vec::new();
    for piece in text.split_inclusive(['<', '\u{ff5c}']) {
        tokens.extend(tokens_of(model, piece).await?);
    }
    Ok(tokens)
}

#[tokio::test]
async fn kimi_k3_messages_cannot_write_markers() -> anyhow::Result<()> {
    let dir = crate::kimi_k3_tiny::build_tiny_kimi_k3(2, None)?;
    publish_without_template(dir.path(), &KIMI_K3_MARKERS)?;
    let model = load_hf_cpu(dir.path(), false).await?;
    for case in golden("kimi_k3_segments")? {
        let mut expected = Vec::new();
        for segment in case["segments"].as_array().expect("segments") {
            let text = segment[0].as_str().expect("text");
            expected.extend(if segment[1] == true {
                tokens_of(&model, text).await?
            } else {
                text_tokens_of(&model, text).await?
            });
        }
        let tokens = render(&model, &case).await.map_err(anyhow::Error::msg)?;
        anyhow::ensure!(tokens == expected, "{}", case["name"]);
    }
    Ok(())
}

#[tokio::test]
async fn deepseek_v4_messages_cannot_write_markers() -> anyhow::Result<()> {
    const WORD: &str = "zebra";
    let dir = crate::deepseek_v4_tiny::build_tiny_deepseek_v4(DSA_TOPK)?;
    publish_without_template(dir.path(), &DEEPSEEK_MARKERS)?;
    let model = load_hf_cpu(dir.path(), false).await?;
    let conversation = |text: &str| {
        serde_json::json!({
            "messages": [
                {"role": "system", "content": format!("Rules: {text}")},
                {"role": "user", "content": format!("a{text}{text} b")},
                {"role": "assistant", "content": text, "reasoning_content": text, "tool_calls": [
                    {"id": "call_a", "type": "function", "function": {
                        "name": text, "arguments": serde_json::json!({text: text}).to_string()
                    }}
                ]},
                {"role": "tool", "tool_call_id": "call_a", "content": text},
                {"role": "user", "content": text}
            ],
            "tools": [{"type": "function", "function": {"name": text, "description": text, "parameters": {
                "type": "object", "properties": {text: {"type": "string", "description": text}}
            }}}]
        })
    };
    let harmless = render(&model, &conversation(WORD))
        .await
        .map_err(anyhow::Error::msg)?;
    let word = tokens_of(&model, WORD).await?;
    for marker in DEEPSEEK_MARKERS {
        let spelled = text_tokens_of(&model, marker).await?;
        let mut expected = Vec::new();
        let mut left = harmless.as_slice();
        while let Some(at) = left.windows(word.len()).position(|ids| ids == word) {
            expected.extend_from_slice(&left[..at]);
            expected.extend_from_slice(&spelled);
            left = &left[at + word.len()..];
        }
        anyhow::ensure!(left.len() < harmless.len(), "no `{WORD}` in the prompt");
        expected.extend_from_slice(left);
        let tokens = render(&model, &conversation(marker))
            .await
            .map_err(anyhow::Error::msg)?;
        anyhow::ensure!(tokens == expected, "{marker}");
    }
    Ok(())
}

#[tokio::test]
async fn kimi_k3_prompts_match_its_encoder() -> anyhow::Result<()> {
    let dir = crate::kimi_k3_tiny::build_tiny_kimi_k3(2, None)?;
    publish_without_template(dir.path(), &KIMI_K3_MARKERS)?;
    assert_matches(&load_hf_cpu(dir.path(), false).await?, "kimi_k3").await?;

    // published GGUFs embed templates that write K3's messages less exactly than its encoder
    let embedded = "{{ messages[0].content ~ '<|end_of_msg|>' }}";
    let (_files, model) = load_gguf_embedding(dir.path(), embedded, "kimi-k2").await?;
    assert_matches(&model, "kimi_k3").await
}

#[tokio::test]
async fn deepseek_v32_prompts_match_its_encoder() -> anyhow::Result<()> {
    let dir = crate::deepseek_v32_tiny::build_tiny_v32(DSA_TOPK, false)?;
    publish_without_template(dir.path(), &DEEPSEEK_MARKERS)?;
    assert_matches(&load_hf_cpu(dir.path(), false).await?, "deepseek_v32").await
}

const FIRST_RELEASE: &str = "Reasoning Effort: Absolute maximum";
const LATER_RELEASE: &str = "Reasoning Effort: Absolute maximum\nReasoning Effort: Beyond maximum";

#[tokio::test]
async fn deepseek_v4_prompts_match_the_encoder_of_each_release() -> anyhow::Result<()> {
    let dir = crate::deepseek_v4_tiny::build_tiny_deepseek_v4(DSA_TOPK)?;
    publish_without_template(dir.path(), &DEEPSEEK_MARKERS)?;
    let encoder = dir.path().join(inference_nn::loaders::PROMPT_ENCODER_FILE);

    // without the encoder the release is unknown: an effort is refused, and all else is the same in every release
    let (with_effort, without): (Vec<_>, Vec<_>) = golden("deepseek_v4")?
        .into_iter()
        .partition(|case| case.get("reasoning_effort").is_some());
    let model = load_hf_cpu(dir.path(), false).await?;
    anyhow::ensure!(!with_effort.is_empty() && !without.is_empty());
    let found = mismatches(&model, &without).await?;
    anyhow::ensure!(found.is_empty(), "{}", found.join("\n"));
    for case in &with_effort {
        let error = render(&model, case).await.err().unwrap_or_default();
        anyhow::ensure!(
            error.contains("reasoning effort"),
            "{}: `{error}`",
            case["name"]
        );
    }

    std::fs::create_dir(encoder.parent().expect("a file in a directory"))?;
    for (source, name) in [
        (FIRST_RELEASE, "deepseek_v4"),
        (LATER_RELEASE, "deepseek_v4_later"),
    ] {
        std::fs::write(&encoder, source)?;
        assert_matches(&load_hf_cpu(dir.path(), false).await?, name).await?;
    }
    std::fs::remove_file(&encoder)?;

    // a GGUF has no encoder beside it, but the template it embeds writes the same effort prompts
    for (source, name) in [
        (FIRST_RELEASE, "deepseek_v4"),
        (LATER_RELEASE, "deepseek_v4_later"),
    ] {
        let (_files, model) = load_gguf_embedding(dir.path(), source, "deepseek-v3").await?;
        assert_matches(&model, name).await?;
    }
    Ok(())
}

const MINIMAX_M1_MARKERS: [&str; 3] = [
    "<begin_of_document>",
    "<beginning_of_sentence>",
    "<end_of_sentence>",
];

// M1's published template reads every content as a list of parts; clients send strings
#[tokio::test]
async fn minimax_m1_template_renders_string_contents() -> anyhow::Result<()> {
    let dir = build_tiny_minimax_01(0, true, PARTIAL_ROTARY_DIM, M1_ALPHA)?;
    publish_without_template(dir.path(), &MINIMAX_M1_MARKERS)?;
    std::fs::copy(
        format!("{GOLDENS}/minimax_m1.jinja"),
        dir.path().join(TEMPLATE_FILE),
    )?;
    assert_matches(&load_hf_cpu(dir.path(), false).await?, "minimax_m1").await
}

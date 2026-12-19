//! Builds a tiny random-weight Muse Glimmer checkpoint at test time: sliding and full text layers under a one-layer
//! vision tower, over the PaddleOCR-VL fixture tokenizer with Glimmer's media tokens in place of its own.
#![allow(dead_code)]

use inference_models_qwen::muse_glimmer::{Config, MuseGlimmerModel};
use inference_nn::paged_attention::AttentionImplementation;

#[path = "recording.rs"]
mod recording;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
pub const TEXT_LAYERS: usize = 4;
pub const HIDDEN: usize = 64;
// 32-wide heads decode through the gather, which a graph cannot capture
const HEAD_DIM: usize = 64;
// shorter than every chat prompt, so the sliding layers drop keys from prefill on
pub const SLIDING_WINDOW: usize = 16;
const CONTEXT: usize = 4096;
const ROPE_THETA: f64 = 10_000.0;
// the released 0.196 flattens random-weight logits into near ties
const OUTPUT_MULTIPLIER: f64 = 1.0;
const VISION_HIDDEN: usize = 16;
const VISION_MERGE: usize = 2;
const VISION_POS_SIDE: usize = 8;
const PROJECTOR_HIDDEN: usize = 32;
// the fixture's added tokens from 261 on take Glimmer's media tokens, two more appended after them
const RENAMED_FROM: u64 = 261;
const MEDIA_TOKENS: [&str; 7] = [
    "<|patch|>",
    "<|image_start|>",
    "<|image_end|>",
    "<|video|>",
    "<|vid_start|>",
    "<|vid_end|>",
    "<|vid_frame_separator|>",
];
pub const VOCAB: usize = RENAMED_FROM as usize + MEDIA_TOKENS.len();
const IMAGE_TOKEN_ID: u64 = RENAMED_FROM;
const VIDEO_TOKEN_ID: u64 = RENAMED_FROM + 3;
// plain strings and content parts alike, since a multimodal request may carry either
const CHAT_TEMPLATE: &str = "{%- for message in messages -%}{{- message['role'] + ': ' -}}\
{%- if message['content'] is string -%}{{- message['content'] -}}{%- else -%}{%- for part in message['content'] -%}\
{%- if part['type'] == 'image' -%}<|patch|>{%- elif part['type'] == 'video' -%}<|video|>\
{%- elif part['type'] == 'text' -%}{{- part['text'] -}}{%- endif -%}{%- endfor -%}{%- endif -%}{{- '\\n' -}}\
{%- endfor -%}{%- if add_generation_prompt -%}{{- 'assistant: ' -}}{%- endif -%}";

fn config() -> serde_json::Value {
    let layer_types = ["sliding_attention"; TEXT_LAYERS - 1]
        .into_iter()
        .chain(["full_attention"])
        .collect::<Vec<_>>();
    // the full layer has no RoPE, as the released checkpoint's
    let layer_rope_theta = (0..TEXT_LAYERS)
        .map(|layer| {
            if layer + 1 == TEXT_LAYERS {
                0.0
            } else {
                ROPE_THETA
            }
        })
        .collect::<Vec<_>>();
    serde_json::json!({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "image_token_id": IMAGE_TOKEN_ID,
        "video_token_id": VIDEO_TOKEN_ID,
        "out_hidden_size": VISION_HIDDEN * VISION_MERGE * VISION_MERGE,
        "projector_hidden_size": PROJECTOR_HIDDEN,
        "text_config": {
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": 128,
            "num_hidden_layers": TEXT_LAYERS,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": HEAD_DIM,
            "max_position_embeddings": CONTEXT,
            "sliding_window": SLIDING_WINDOW,
            "rope_parameters": {"rope_theta": ROPE_THETA},
            "layer_types": layer_types,
            "layer_rope_theta": layer_rope_theta,
            "output_multiplier": OUTPUT_MULTIPLIER,
            "tie_word_embeddings": false
        },
        "vision_config": {
            "hidden_size": VISION_HIDDEN,
            "intermediate_size": 32,
            "num_attention_heads": 1,
            "num_hidden_layers": 1,
            "merge_size": VISION_MERGE,
            "pos_emb_height": VISION_POS_SIDE,
            "pos_emb_width": VISION_POS_SIDE
        }
    })
}

// The fixture tokenizer with Glimmer's media tokens, each one token as the processor needs
fn tokenizer() -> anyhow::Result<serde_json::Value> {
    let path = format!("{FIXTURES}/paddleocr_vl/tiny/tokenizer.json");
    let mut tokenizer: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    let added = tokenizer["added_tokens"]
        .as_array_mut()
        .ok_or_else(|| anyhow::anyhow!("the fixture tokenizer has no added tokens"))?;
    let template = added
        .last()
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("the fixture tokenizer has no added tokens"))?;
    added.retain(|token| token["id"].as_u64().is_some_and(|id| id < RENAMED_FROM));
    for (id, content) in (RENAMED_FROM..).zip(MEDIA_TOKENS) {
        let mut token = template.clone();
        token["id"] = id.into();
        token["content"] = content.into();
        added.push(token);
    }
    Ok(tokenizer)
}

pub fn tiny_muse_glimmer() -> anyhow::Result<tempfile::TempDir> {
    let config = config();
    let cfg: Config = serde_json::from_value(config.clone())?;
    let staging = tempfile::tempdir()?;
    let written = [
        ("config.json", config.to_string()),
        ("tokenizer.json", tokenizer()?.to_string()),
        ("chat_template.jinja", CHAT_TEMPLATE.to_string()),
    ];
    let mut files = Vec::new();
    for (name, contents) in written {
        let path = staging.path().join(name);
        std::fs::write(&path, contents)?;
        files.push(path);
    }
    files.push(format!("{FIXTURES}/llama_tiny/tokenizer_config.json").into());
    let files = files.iter().map(|path| path.as_path()).collect::<Vec<_>>();
    recording::record_checkpoint_seeded_by_name(&files, TEXT_LAYERS, &[], |vb, metadata| {
        MuseGlimmerModel::new(&cfg, vb, true, metadata, AttentionImplementation::Eager).map(|_| ())
    })
}

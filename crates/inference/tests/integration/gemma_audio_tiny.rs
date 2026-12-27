//! Tiny random-weight Gemma 3n and Gemma 4 with their audio towers: a GPU hears a clip as the CPU does.

use std::path::Path;

use inference::{
    AudioInput, Model, ModelDType, MultimodalMessages, MultimodalModelBuilder, RequestBuilder,
    TextMessageRole,
};
use inference_models_gemma::gemma3n::{Gemma3nModel, config::Gemma3nConfig};
use inference_models_gemma::gemma4::{Gemma4Model, config::Gemma4Config};
use inference_nn::paged_attention::AttentionImplementation;
use inference_tensor::Device;
use serde_json::{Value, json};

#[path = "../support/recording.rs"]
mod recording;
#[path = "../support/traces.rs"]
mod traces;

const TOKENIZER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/paddleocr_vl/tiny/tokenizer.json"
);
const SAMPLE_RATE: u32 = 16_000;
// longer than the attention's context, and not a whole number of its chunks
const SAMPLES: usize = 36_000;
const TONES_HZ: [f32; 2] = [440.0, 1870.0];
const HIDDEN: usize = 64;
const HEAD_DIM: usize = 64;
const LAYERS: usize = 4;
const WINDOW: usize = 8;
const MELS: usize = 32;
const AUDIO_HIDDEN: usize = 64;
// Gemma 3n pads or cuts a clip to this many tokens
const CLIP_TOKENS: usize = 20;
// Gemma 4 has as many as the clip gives, up to this many
const MAX_CLIP_TOKENS: usize = 750;
const MAX_LEN: usize = 6;
const TOLERANCE: f32 = 2e-2;

// the placeholder ids are constants of the input processors, so the vocabulary has to reach them
const GEMMA3N_VOCAB: usize = 262_400;
const GEMMA3N_LAYER_VOCAB: usize = 262_144;
const GEMMA3N_TOKENS: [(&str, usize); 6] = [
    ("<start_of_image>", 266),
    ("<end_of_image>", 267),
    ("<start_of_audio>", 268),
    ("<end_of_audio>", 269),
    ("<image_soft_token>", 262_145),
    ("<audio_soft_token>", 262_273),
];
const GEMMA4_VOCAB: usize = 258_944;
const GEMMA4_TOKENS: [(&str, usize); 7] = [
    ("<|image>", 266),
    ("<image|>", 267),
    ("<|audio>", 268),
    ("<audio|>", 269),
    ("<|image|>", 258_880),
    ("<|audio|>", 258_881),
    ("<|video|>", 258_884),
];

/// Files of a checkpoint directory: the config, the byte-level tokenizer with `tokens`, a template that places a clip
/// as `audio_token`, and a processor config for `MELS` bins.
fn files(
    dir: &Path,
    config: &Value,
    tokens: &[(&str, usize)],
    audio_token: &str,
    clip_tokens: usize,
) -> anyhow::Result<Vec<std::path::PathBuf>> {
    let mut tokenizer: Value = serde_json::from_str(&std::fs::read_to_string(TOKENIZER)?)?;
    for &(token, id) in tokens {
        tokenizer["model"]["vocab"][token] = json!(id);
        let added = tokenizer["added_tokens"].as_array_mut().expect("a list");
        added.push(json!({
            "id": id, "content": token, "single_word": false, "lstrip": false, "rstrip": false,
            "normalized": false, "special": true
        }));
    }
    let template = format!(
        "{{%- for message in messages -%}}{{%- if message.content is string -%}}{{{{ message.content }}}}\
         {{%- else -%}}{{%- for part in message.content -%}}{{%- if part.type == 'audio' -%}}{{{{ '{audio_token}' }}}}\
         {{%- elif part.type == 'text' -%}}{{{{ part.text }}}}{{%- endif -%}}{{%- endfor -%}}{{%- endif -%}}\
         {{%- endfor -%}}"
    );
    let processor = json!({
        "feature_size": MELS, "sampling_rate": SAMPLE_RATE, "audio_seq_length": clip_tokens
    });
    let written = [
        ("config.json", config.to_string()),
        ("tokenizer.json", tokenizer.to_string()),
        ("tokenizer_config.json", json!({}).to_string()),
        ("preprocessor_config.json", processor.to_string()),
        (
            "processor_config.json",
            json!({"audio_seq_length": clip_tokens}).to_string(),
        ),
        ("chat_template.jinja", template),
    ];
    (written.into_iter())
        .map(|(name, text)| {
            let path = dir.join(name);
            std::fs::write(&path, text)?;
            Ok(path)
        })
        .collect()
}

fn layer_types() -> Vec<&'static str> {
    let kind = |layer: usize| match layer % 2 {
        0 => "sliding_attention",
        _ => "full_attention",
    };
    (0..LAYERS).map(kind).collect()
}

fn tiny_gemma3n() -> anyhow::Result<tempfile::TempDir> {
    let config = json!({
        "architectures": ["Gemma3nForConditionalGeneration"],
        "model_type": "gemma3n",
        "audio_soft_tokens_per_image": CLIP_TOKENS,
        "text_config": {
            "hidden_size": HIDDEN, "head_dim": HEAD_DIM, "num_attention_heads": 2, "num_key_value_heads": 1,
            "intermediate_size": 2 * HIDDEN, "num_hidden_layers": LAYERS, "num_kv_shared_layers": 0,
            "layer_types": layer_types(), "vocab_size": GEMMA3N_VOCAB,
            "vocab_size_per_layer_input": GEMMA3N_LAYER_VOCAB, "hidden_size_per_layer_input": 8,
            "sliding_window": WINDOW, "max_position_embeddings": 512, "altup_num_inputs": 2,
            "altup_active_idx": 0, "altup_coef_clip": 120.0, "altup_correct_scale": true, "laurel_rank": 32,
            "activation_sparsity_pattern": vec![0.0; LAYERS], "final_logit_softcapping": 30.0
        },
        "vision_config": {},
        "audio_config": {
            "input_feat_size": MELS, "hidden_size": AUDIO_HIDDEN, "conf_num_attention_heads": 2,
            "conf_num_hidden_layers": 2, "sscp_conv_channel_size": [16, 8]
        }
    });
    let cfg: Gemma3nConfig = serde_json::from_value(config.clone())?;
    let scratch = tempfile::tempdir()?;
    let files = files(
        scratch.path(),
        &config,
        &GEMMA3N_TOKENS,
        "<audio_soft_token>",
        CLIP_TOKENS,
    )?;
    let files = files.iter().map(|path| path.as_path()).collect::<Vec<_>>();
    // the vision tower has one size, the published one
    recording::record_checkpoint_seeded_by_name(
        &files,
        LAYERS,
        &["model.vision_tower.timm_model.conv_stem.conv.weight"],
        |vb, metadata| {
            Gemma3nModel::new(&cfg, vb, true, metadata, AttentionImplementation::Eager).map(|_| ())
        },
    )
}

fn tiny_gemma4() -> anyhow::Result<tempfile::TempDir> {
    let config = json!({
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "tie_word_embeddings": true,
        "text_config": {
            "attention_bias": false, "attention_k_eq_v": false, "enable_moe_block": false,
            "final_logit_softcapping": 30.0, "global_head_dim": HEAD_DIM, "head_dim": HEAD_DIM,
            "hidden_activation": "gelu_pytorch_tanh", "hidden_size": HIDDEN, "hidden_size_per_layer_input": 8,
            "intermediate_size": 2 * HIDDEN, "layer_types": layer_types(), "max_position_embeddings": 512,
            "num_attention_heads": 2, "num_global_key_value_heads": 1, "num_hidden_layers": LAYERS,
            "num_key_value_heads": 1, "num_kv_shared_layers": 0, "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "full_attention": {"rope_theta": 1000000.0, "rope_type": "default"},
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
            },
            "sliding_window": WINDOW, "tie_word_embeddings": true, "use_double_wide_mlp": false,
            "vocab_size": GEMMA4_VOCAB, "vocab_size_per_layer_input": GEMMA4_VOCAB
        },
        "audio_config": {
            "input_feat_size": MELS, "hidden_size": AUDIO_HIDDEN, "output_proj_dims": 48,
            "num_attention_heads": 2, "num_hidden_layers": 2, "subsampling_conv_channels": [16, 8],
            "use_clipped_linears": false
        }
    });
    let cfg: Gemma4Config = serde_json::from_value(config.clone())?;
    let scratch = tempfile::tempdir()?;
    let files = files(
        scratch.path(),
        &config,
        &GEMMA4_TOKENS,
        "<|audio|>",
        MAX_CLIP_TOKENS,
    )?;
    let files = files.iter().map(|path| path.as_path()).collect::<Vec<_>>();
    recording::record_checkpoint_seeded_by_name(&files, LAYERS, &[], |vb, metadata| {
        Gemma4Model::new(&cfg, vb, true, metadata, AttentionImplementation::Eager).map(|_| ())
    })
}

fn request(tone_hz: f32) -> RequestBuilder {
    let wave = |i: usize| {
        let phase = 2.0 * std::f32::consts::PI * tone_hz * i as f32 / SAMPLE_RATE as f32;
        0.3 * phase.sin()
    };
    let clip = AudioInput {
        samples: (0..SAMPLES).map(wave).collect(),
        sample_rate: SAMPLE_RATE,
        channels: 1,
    };
    let messages = MultimodalMessages::new().add_audio_message(
        TextMessageRole::User,
        "what is said",
        vec![clip],
    );
    messages.into()
}

async fn load(dir: &Path, device: &str) -> anyhow::Result<Model> {
    let builder = MultimodalModelBuilder::new(dir.to_string_lossy()).with_dtype(ModelDType::F32);
    Ok(builder.with_device(device).build().await?)
}

async fn hear(model: &Model) -> anyhow::Result<Vec<traces::Trace>> {
    let mut heard = Vec::new();
    for tone in TONES_HZ {
        heard.push(traces::greedy(model, request(tone), MAX_LEN).await?.0);
    }
    Ok(heard)
}

async fn check(dir: tempfile::TempDir, device: &str) -> anyhow::Result<()> {
    let expected = hear(&load(dir.path(), "cpu").await?).await?;
    eprintln!("cpu {expected:?}");
    anyhow::ensure!(
        expected[0] != expected[1],
        "the clip does not reach the output"
    );
    let heard = hear(&load(dir.path(), device).await?).await?;
    eprintln!("{device} {heard:?}");
    for (ours, cpu) in heard.iter().zip(&expected) {
        anyhow::ensure!(
            traces::close(ours, cpu, TOLERANCE),
            "{device} heard {ours:?}, the CPU {cpu:?}"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn gemma3n_hears_a_clip_on_cuda_as_on_the_cpu() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        eprintln!("skipping: no CUDA device");
        return Ok(());
    }
    check(tiny_gemma3n()?, "cuda:0").await
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn gemma4_hears_a_clip_on_cuda_as_on_the_cpu() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        eprintln!("skipping: no CUDA device");
        return Ok(());
    }
    check(tiny_gemma4()?, "cuda:0").await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn gemma3n_hears_a_clip_on_metal_as_on_the_cpu() -> anyhow::Result<()> {
    if Device::new_metal(0).is_err() {
        eprintln!("skipping: no Metal device");
        return Ok(());
    }
    check(tiny_gemma3n()?, "metal:0").await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn gemma4_hears_a_clip_on_metal_as_on_the_cpu() -> anyhow::Result<()> {
    if Device::new_metal(0).is_err() {
        eprintln!("skipping: no Metal device");
        return Ok(());
    }
    check(tiny_gemma4()?, "metal:0").await
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn gemma3n_hears_a_clip_on_vulkan_as_on_the_cpu() -> anyhow::Result<()> {
    if Device::new_vulkan(0).is_err() {
        eprintln!("skipping: no Vulkan device");
        return Ok(());
    }
    check(tiny_gemma3n()?, "vulkan:0").await
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn gemma4_hears_a_clip_on_vulkan_as_on_the_cpu() -> anyhow::Result<()> {
    if Device::new_vulkan(0).is_err() {
        eprintln!("skipping: no Vulkan device");
        return Ok(());
    }
    check(tiny_gemma4()?, "vulkan:0").await
}

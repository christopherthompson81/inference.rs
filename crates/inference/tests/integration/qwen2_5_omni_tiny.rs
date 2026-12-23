//! Tiny random-weight Qwen2.5-Omni thinker: loads `thinker.*` weights (Qwen2.5-VL vision tower, Whisper-style pooled
//! audio encoder, and Qwen2.5-VL text stack), runs text, image, audio, two audio frequencies, and combined image+audio.

use image::{DynamicImage, Rgb, RgbImage};
use inference::{
    AudioInput, MessageMedia, Model, ModelDType, MultimodalMessages, MultimodalModelBuilder,
    RequestBuilder, TextMessageRole,
};
use inference_models_qwen::qwen2_5_omni::{Config as Qwen2_5OmniConfig, Qwen2_5OmniModel};
use inference_nn::paged_attention::AttentionImplementation;

#[path = "../support/recording.rs"]
mod recording;

const QWEN2_5_VL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/qwen_vl/qwen2_5_vl"
);
const TEXT_LAYERS: usize = 2;
const HIDDEN: usize = 128;
const SAMPLE_RATE: u32 = 16_000;
const SAMPLES: usize = 16_000;
const TONE_HZ: f32 = 440.0;
const AUDIO_START_ID: u32 = 265;
const AUDIO_PAD_ID: u32 = 266;
const AUDIO_END_ID: u32 = 267;
const VOCAB_SIZE: usize = 268;
const MAX_LEN: usize = 4;

fn synthetic_image(seed: u32) -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_fn(56, 56, |x, y| {
        Rgb([
            ((x * 37 + y * 13 + seed) % 256) as u8,
            ((x * 19 + y * 53 + 40 + seed) % 256) as u8,
            ((x * 7 + y * 29 + 110 + seed) % 256) as u8,
        ])
    }))
}

fn synthetic_audio(hz: f32) -> AudioInput {
    AudioInput {
        samples: (0..SAMPLES)
            .map(|i| 0.3 * (2.0 * std::f32::consts::PI * hz * i as f32 / SAMPLE_RATE as f32).sin())
            .collect(),
        sample_rate: SAMPLE_RATE,
        channels: 1,
    }
}

fn tiny_qwen2_5_omni() -> anyhow::Result<tempfile::TempDir> {
    let qwen_cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!(
        "{QWEN2_5_VL}/config.json"
    ))?)?;
    let config = serde_json::json!({
        "architectures": ["Qwen2_5OmniForConditionalGeneration"],
        "model_type": "qwen2_5_omni",
        "thinker_config": {
            "audio_token_id": AUDIO_PAD_ID,
            "audio_start_token_id": AUDIO_START_ID,
            "audio_end_token_id": AUDIO_END_ID,
            "image_token_id": qwen_cfg["image_token_id"],
            "video_token_id": qwen_cfg["video_token_id"],
            "vision_start_token_id": qwen_cfg["vision_start_token_id"],
            "vision_end_token_id": qwen_cfg["vision_end_token_id"],
            "seconds_per_chunk": 2.0,
            "position_id_per_seconds": 25.0,
            "tie_word_embeddings": false,
            "audio_config": {
                "d_model": 32,
                "encoder_layers": 2,
                "encoder_attention_heads": 2,
                "encoder_ffn_dim": 64,
                "num_mel_bins": 128,
                "output_dim": HIDDEN,
                "n_window": 100,
                "activation_function": "gelu"
            },
            "vision_config": qwen_cfg["vision_config"],
            "text_config": {
                "vocab_size": VOCAB_SIZE,
                "hidden_size": qwen_cfg["hidden_size"],
                "intermediate_size": qwen_cfg["intermediate_size"],
                "num_hidden_layers": qwen_cfg["num_hidden_layers"],
                "num_attention_heads": qwen_cfg["num_attention_heads"],
                "num_key_value_heads": qwen_cfg["num_key_value_heads"],
                "hidden_act": qwen_cfg["hidden_act"],
                "max_position_embeddings": qwen_cfg["max_position_embeddings"],
                "rms_norm_eps": qwen_cfg["rms_norm_eps"],
                "rope_theta": qwen_cfg["rope_theta"],
                "rope_scaling": qwen_cfg["rope_scaling"],
                "tie_word_embeddings": false
            }
        }
    });
    let cfg: Qwen2_5OmniConfig = serde_json::from_value(config.clone())?;
    let staging = tempfile::tempdir()?;
    let mut files = recording::fixture_files(QWEN2_5_VL)?;
    files.retain(|path| {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        name != "config.json" && name != "tokenizer.json" && name != "chat_template.jinja"
    });

    let config_path = staging.path().join("config.json");
    std::fs::write(&config_path, config.to_string())?;
    files.push(config_path);

    let mut tok: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!(
        "{QWEN2_5_VL}/tokenizer.json"
    ))?)?;
    if let Some(added) = tok["added_tokens"].as_array_mut() {
        for (id, content) in [
            (AUDIO_START_ID, "<|audio_bos|>"),
            (AUDIO_PAD_ID, "<|AUDIO|>"),
            (AUDIO_END_ID, "<|audio_eos|>"),
        ] {
            added.push(serde_json::json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }));
        }
    }
    let tok_path = staging.path().join("tokenizer.json");
    std::fs::write(&tok_path, tok.to_string())?;
    files.push(tok_path);

    let template = std::fs::read_to_string(format!("{QWEN2_5_VL}/chat_template.jinja"))?
        .replace(
            "{%- elif content['type'] == 'text' -%}",
            "{%- elif content['type'] == 'audio' -%}\n                {{- '<|audio_bos|><|AUDIO|><|audio_eos|>' -}}\n            {%- elif content['type'] == 'text' -%}",
        );
    let tpl_path = staging.path().join("chat_template.jinja");
    std::fs::write(&tpl_path, template)?;
    files.push(tpl_path);

    let files = files.iter().map(|path| path.as_path()).collect::<Vec<_>>();
    recording::record_checkpoint(&files, TEXT_LAYERS, &[], |vb, metadata| {
        Qwen2_5OmniModel::new(&cfg, vb, true, metadata, AttentionImplementation::Eager).map(|_| ())
    })
}

async fn build(dir: &std::path::Path) -> anyhow::Result<Model> {
    Ok(MultimodalModelBuilder::new(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?)
}

async fn top_step0_logprobs(model: &Model, req: RequestBuilder) -> anyhow::Result<Vec<(u32, f32)>> {
    let resp = model
        .send_chat_request(
            req.set_sampler_max_len(MAX_LEN)
                .set_sampler_topk(1)
                .return_logprobs(true)
                .set_sampler_topn_logprobs(5),
        )
        .await?;
    let content = resp.choices[0]
        .logprobs
        .as_ref()
        .and_then(|lp| lp.content.as_ref())
        .ok_or_else(|| anyhow::anyhow!("missing logprobs"))?;
    Ok(content[0]
        .top_logprobs
        .iter()
        .map(|t| (t.token_id, t.logprob))
        .collect())
}

#[tokio::test]
async fn qwen2_5_omni_thinker_handles_text_image_and_audio() -> anyhow::Result<()> {
    let checkpoint = tiny_qwen2_5_omni()?;
    let model = build(checkpoint.path()).await?;

    let text_lp = top_step0_logprobs(
        &model,
        RequestBuilder::new().add_message(TextMessageRole::User, "hello"),
    )
    .await?;
    let image_lp = top_step0_logprobs(
        &model,
        RequestBuilder::from(MultimodalMessages::new().add_image_message(
            TextMessageRole::User,
            "describe",
            vec![synthetic_image(0)],
        )),
    )
    .await?;
    let audio_lp = top_step0_logprobs(
        &model,
        RequestBuilder::from(MultimodalMessages::new().add_audio_message(
            TextMessageRole::User,
            "listen",
            vec![synthetic_audio(TONE_HZ)],
        )),
    )
    .await?;
    let audio_other_lp = top_step0_logprobs(
        &model,
        RequestBuilder::from(MultimodalMessages::new().add_audio_message(
            TextMessageRole::User,
            "listen",
            vec![synthetic_audio(TONE_HZ * 2.0)],
        )),
    )
    .await?;
    let image_audio_lp = top_step0_logprobs(
        &model,
        RequestBuilder::from(MultimodalMessages::new().add_multimodal_message(
            TextMessageRole::User,
            "describe and listen",
            MessageMedia {
                images: vec![synthetic_image(0)],
                audios: vec![synthetic_audio(TONE_HZ)],
                ..Default::default()
            },
        )),
    )
    .await?;

    assert_ne!(text_lp, image_lp, "image input must affect output");
    assert_ne!(text_lp, audio_lp, "audio input must affect output");
    assert_ne!(
        audio_lp, audio_other_lp,
        "different audio frequencies must affect output"
    );
    assert_ne!(
        image_lp, image_audio_lp,
        "adding audio to an image message must affect output"
    );
    Ok(())
}

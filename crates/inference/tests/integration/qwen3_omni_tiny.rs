//! Tiny random-weight Qwen3-Omni thinker: loads `thinker.*` weights (including `merger_list` with `ln_q`/`mlp.0`/`mlp.2`
//! and the AuT audio tower), runs text, image, audio, and combined image+audio requests, and verifies each modality
//! changes the generated output.

use image::{DynamicImage, Rgb, RgbImage};
use inference::{
    AudioInput, MessageMedia, Model, ModelDType, MultimodalMessages, MultimodalModelBuilder,
    RequestBuilder, TextMessageRole,
};
use inference_models_qwen::qwen3_omni::{Config as Qwen3OmniConfig, Qwen3OmniMoeModel};
use inference_nn::paged_attention::AttentionImplementation;

#[path = "../support/recording.rs"]
mod recording;

const QWEN3_VL_MOE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/qwen_vl/qwen3_vl_moe"
);
const TEXT_LAYERS: usize = 2;
const MOE_EXPERTS: usize = 4;
const MOE_HIDDEN: usize = 128;
const MOE_INTERMEDIATE: usize = 64;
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

fn tiny_qwen3_omni() -> anyhow::Result<tempfile::TempDir> {
    let qwen_cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!(
        "{QWEN3_VL_MOE}/config.json"
    ))?)?;
    let mut text_cfg = qwen_cfg["text_config"].clone();
    text_cfg["vocab_size"] = VOCAB_SIZE.into();
    let config = serde_json::json!({
        "architectures": ["Qwen3OmniMoeForConditionalGeneration"],
        "model_type": "qwen3_omni_moe",
        "thinker_config": {
            "model_type": "qwen3_omni_moe_thinker",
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
                "downsample_hidden_size": 8,
                "output_dim": MOE_HIDDEN,
                "n_window": 50,
                "n_window_infer": 200,
                "activation_function": "gelu"
            },
            "vision_config": qwen_cfg["vision_config"],
            "text_config": text_cfg,
        }
    });
    let cfg: Qwen3OmniConfig = serde_json::from_value(config.clone())?;
    let staging = tempfile::tempdir()?;
    let mut files = recording::fixture_files(QWEN3_VL_MOE)?;
    files.retain(|path| {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        name != "config.json" && name != "tokenizer.json" && name != "chat_template.jinja"
    });

    let config_path = staging.path().join("config.json");
    std::fs::write(&config_path, config.to_string())?;
    files.push(config_path);

    let mut tok: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!(
        "{QWEN3_VL_MOE}/tokenizer.json"
    ))?)?;
    if let Some(added) = tok["added_tokens"].as_array_mut() {
        for (id, content) in [
            (AUDIO_START_ID, "<|audio_start|>"),
            (AUDIO_PAD_ID, "<|audio_pad|>"),
            (AUDIO_END_ID, "<|audio_end|>"),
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

    let template = std::fs::read_to_string(format!("{QWEN3_VL_MOE}/chat_template.jinja"))?
        .replace(
            "{%- elif content['type'] == 'text' -%}",
            "{%- elif content['type'] == 'audio' -%}\n                {{- '<|audio_start|><|audio_pad|><|audio_end|>' -}}\n            {%- elif content['type'] == 'text' -%}",
        );
    let tpl_path = staging.path().join("chat_template.jinja");
    std::fs::write(&tpl_path, template)?;
    files.push(tpl_path);

    let shapes = (0..TEXT_LAYERS)
        .flat_map(|layer| {
            let p = format!("thinker.model.layers.{layer}.mlp.experts");
            [
                (
                    format!("{p}.gate_up_proj"),
                    vec![MOE_EXPERTS, MOE_HIDDEN, 2 * MOE_INTERMEDIATE],
                ),
                (
                    format!("{p}.down_proj"),
                    vec![MOE_EXPERTS, MOE_INTERMEDIATE, MOE_HIDDEN],
                ),
            ]
        })
        .collect();
    let files = files.iter().map(|path| path.as_path()).collect::<Vec<_>>();
    recording::record_checkpoint_with_shapes(
        &files,
        TEXT_LAYERS,
        &["thinker.visual.deepstack_merger_list.0.norm.weight"],
        shapes,
        |vb, metadata| {
            Qwen3OmniMoeModel::new(&cfg, vb, true, metadata, AttentionImplementation::Eager)
                .map(|_| ())
        },
    )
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
async fn qwen3_omni_thinker_handles_text_image_and_audio() -> anyhow::Result<()> {
    let checkpoint = tiny_qwen3_omni()?;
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

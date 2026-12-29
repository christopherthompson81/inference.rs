//! The tiny Fish Realtime thinker against the release's audio code and transformers' Qwen3.5-MoE
//! (scripts/fish_realtime_reference.py regenerates the fixture), and its audio heard as a stream.

use std::path::Path;
use std::sync::Arc;

use inference::{
    AudioInput, ModelDType, MultimodalMessages, MultimodalModelBuilder, RequestBuilder,
    TextMessageRole,
};
use inference_models_qwen::fish_realtime::{
    FishRealtimeConfig, TOWER,
    inputs_processor::{AudioBlocks, block_tokens, clip_start},
};
use inference_models_qwen::qwen3_asr::{AudioClip, audio::AudioEncoder};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_quant::ShardedSafeTensors;
use inference_tensor::{DType, Device, Tensor};
use serde_json::Value;

#[path = "../support/paddleocr_vl_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod no_audio_support;
#[path = "../support/fish_realtime_tiny.rs"]
mod support;
#[path = "../support/traces.rs"]
mod traces;

const PROMPT: &str = "Hi";
const SAMPLE_RATE: u32 = 16_000;
const LONG_CLIP: usize = 70_001;
// arrivals no hop, block or padding divides
const ARRIVAL: usize = 1237;
const MEL_TOLERANCE: f32 = 1e-3;
// the CPU's f16 key-value cache and CUDA's f16 attention operands
const TOLERANCE: f32 = 3e-3;
// the K/V of earlier blocks come back from an f16 cache
const STREAM_TOLERANCE: f32 = 1e-3;
const UQFF_TOLERANCE: f32 = 1e-3;
const UQFF_STEPS: usize = 4;

// the script's `sweep`
fn sweep(samples: usize) -> Vec<f32> {
    let rate = f64::from(SAMPLE_RATE);
    (0..samples)
        .map(|i| {
            let t = i as f64 / rate;
            (0.3 * (2.0 * std::f64::consts::PI * (200.0 + 300.0 * t) * t).sin()) as f32
        })
        .collect()
}

fn goldens() -> anyhow::Result<serde_json::Map<String, Value>> {
    let goldens = std::fs::read_to_string(Path::new(support::TINY).join("goldens.json"))?;
    Ok(serde_json::from_str(&goldens)?)
}

fn config() -> anyhow::Result<FishRealtimeConfig> {
    FishRealtimeConfig::parse(&std::fs::read_to_string(format!(
        "{}/config.json",
        support::TINY
    ))?)
}

fn tower(cfg: &FishRealtimeConfig, device: &Device) -> anyhow::Result<AudioEncoder> {
    let weights = Path::new(support::TINY).join("model.safetensors");
    let vb = unsafe {
        ShardedSafeTensors::sharded(&[weights], DType::F32, device, None, Arc::new(|_| true))
    }?;
    Ok(AudioEncoder::new(&cfg.audio_config, vb, TOWER, device)?)
}

fn whole_clip(cfg: &FishRealtimeConfig, samples: usize) -> Vec<Vec<f32>> {
    let mut blocks = AudioBlocks::new(&cfg.audio_config);
    let mut frames = blocks.push(&sweep(samples));
    frames.extend(blocks.finish());
    frames
}

fn worst(a: &Tensor, b: &Tensor) -> anyhow::Result<f32> {
    let worst = (a - b)?.abs()?.flatten_all()?.max(0)?;
    Ok(worst.to_scalar::<f32>()?)
}

fn assert_rows(name: &str, ours: &[Vec<f32>], golden: &Value, tolerance: f32) {
    for (row, values) in golden.as_object().unwrap() {
        let theirs: Vec<f32> = serde_json::from_value(values.clone()).unwrap();
        let ours = &ours[row.parse::<usize>().unwrap()];
        assert_eq!(ours.len(), theirs.len(), "{name} row {row}");
        for (a, b) in ours.iter().zip(&theirs) {
            assert!((a - b).abs() < tolerance, "{name} row {row}: {a} vs {b}");
        }
    }
}

#[test]
fn hears_the_releases_log_mel_and_blocks() -> anyhow::Result<()> {
    let cfg = config()?;
    for (name, golden) in goldens()? {
        let samples = golden["samples"].as_u64().unwrap() as usize;
        let frames = whole_clip(&cfg, samples);
        assert_eq!(frames.len() as u64, golden["frames"].as_u64().unwrap());
        assert_rows(&name, &frames, &golden["mel"], MEL_TOLERANCE);
        let blocks: Vec<usize> = serde_json::from_value(golden["blocks"].clone())?;
        assert_eq!(block_tokens(&cfg.audio_config, samples), blocks, "{name}");
    }
    Ok(())
}

fn assert_tower(device: &Device) -> anyhow::Result<()> {
    let cfg = config()?;
    let tower = tower(&cfg, device)?;
    for (name, golden) in goldens()? {
        let samples = golden["samples"].as_u64().unwrap() as usize;
        let clip = clip_start(&whole_clip(&cfg, samples), &cfg.audio_config, device)?;
        let ours = tower
            .forward(&clip.mel, clip.valid_frames)?
            .to_vec2::<f32>()?;
        assert_rows(&name, &ours, &golden["tower"], TOLERANCE);
    }
    Ok(())
}

#[test]
fn encodes_as_the_releases_tower() -> anyhow::Result<()> {
    assert_tower(&Device::Cpu)
}

#[test]
fn encodes_as_the_releases_tower_on_cuda() -> anyhow::Result<()> {
    match Device::new_cuda(0) {
        Ok(device) => assert_tower(&device),
        Err(_) => Ok(()),
    }
}

// each block is encoded as its samples arrive, with nothing of the clip but the state the blocks before it left
fn assert_streams(device: &Device) -> anyhow::Result<()> {
    let cfg = config()?;
    let audio = &cfg.audio_config;
    let tower = tower(&cfg, device)?;
    let clip = clip_start(&whole_clip(&cfg, LONG_CLIP), audio, device)?;
    let whole = tower.forward(&clip.mel, clip.valid_frames)?;

    let mut state = tower.causal_state()?;
    let mut encode = |frames: &[Vec<f32>]| -> anyhow::Result<Tensor> {
        let block = AudioClip::new(frames, audio, device)?;
        Ok(tower.forward_causal(&block.mel, block.valid_frames, &mut state)?)
    };
    let mut blocks = AudioBlocks::new(audio);
    let mut heard = Vec::new();
    for samples in sweep(LONG_CLIP).chunks(ARRIVAL) {
        let ready = blocks.push(samples);
        if !ready.is_empty() {
            heard.push(encode(&ready)?);
        }
    }
    heard.push(encode(&blocks.finish())?);
    let tokens = heard
        .iter()
        .map(|block| block.dim(0))
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(tokens, block_tokens(audio, LONG_CLIP));
    let streamed = Tensor::cat(&heard, 0)?;
    let worst = worst(&streamed, &whole)?;
    assert!(
        worst < STREAM_TOLERANCE,
        "streamed and whole differ by {worst}"
    );
    let golden = &goldens()?["long"]["tower"];
    assert_rows("streamed", &streamed.to_vec2()?, golden, TOLERANCE);
    Ok(())
}

#[test]
fn a_streamed_clip_encodes_as_the_whole_one() -> anyhow::Result<()> {
    assert_streams(&Device::Cpu)
}

#[test]
fn a_streamed_clip_encodes_as_the_whole_one_on_cuda() -> anyhow::Result<()> {
    match Device::new_cuda(0) {
        Ok(device) => assert_streams(&device),
        Err(_) => Ok(()),
    }
}

fn builder(dir: &Path) -> MultimodalModelBuilder {
    MultimodalModelBuilder::new(dir.to_string_lossy()).with_dtype(ModelDType::F32)
}

fn request(samples: usize) -> RequestBuilder {
    let clip = AudioInput {
        samples: sweep(samples),
        sample_rate: SAMPLE_RATE,
        channels: 1,
    };
    MultimodalMessages::new()
        .add_audio_message(TextMessageRole::User, PROMPT, vec![clip])
        .into()
}

async fn assert_answers(builder: MultimodalModelBuilder) -> anyhow::Result<()> {
    let model = builder.build().await?;
    for (name, golden) in goldens()? {
        let steps: traces::Trace = serde_json::from_value(golden["steps"].clone())?;
        let samples = golden["samples"].as_u64().unwrap() as usize;
        let (ours, _) = traces::greedy(&model, request(samples), steps.len()).await?;
        anyhow::ensure!(
            ours.len() == steps.len() && traces::close(&ours, &steps, TOLERANCE),
            "{name}: {ours:?} vs {steps:?}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn answers_as_the_reference() -> anyhow::Result<()> {
    // f16 K/V can move a random router across a tie
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    assert_answers(builder(Path::new(support::TINY)).with_force_cpu()).await
}

#[tokio::test]
async fn answers_as_the_reference_on_cuda() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        return Ok(());
    }
    assert_answers(builder(Path::new(support::TINY))).await
}

#[tokio::test]
async fn an_isq_load_writes_a_uqff_that_reloads_and_decodes_alike() -> anyhow::Result<()> {
    let checkpoint = support::tiny_checkpoint()?;
    let cpu = |dir: &Path| builder(dir).with_force_cpu();
    let (written, read) = traces::isq_and_uqff_reload_traces(
        checkpoint.path(),
        cpu,
        || request(SAMPLE_RATE as usize),
        UQFF_STEPS,
    )
    .await?;
    anyhow::ensure!(
        traces::close(&written, &read, UQFF_TOLERANCE),
        "the UQFF reload moved: {read:?} vs {written:?}"
    );
    Ok(())
}

// Fish's text-to-speech models share the class name
#[test]
fn a_model_that_speaks_is_refused() -> anyhow::Result<()> {
    let config = std::fs::read_to_string(format!("{}/config.json", support::TINY))?;
    let mut config: Value = serde_json::from_str(&config)?;
    config["audio_decoder_config"] = serde_json::json!({});
    let error = FishRealtimeConfig::parse(&config.to_string()).unwrap_err();
    assert!(error.to_string().contains("audio_decoder_config"));
    Ok(())
}

// the placeholder is the requested model's own: here the default model hears nothing, and the model asked is unloaded
#[tokio::test]
async fn a_clip_is_placed_by_the_model_asked() -> anyhow::Result<()> {
    const ASKED: &str = "listener";
    let deaf = no_audio_support::tiny_checkpoint()?;
    let model = inference::MultiModelBuilder::new()
        .add_model_with_alias("reader", builder(deaf.path()).with_force_cpu())
        .add_model_with_alias(ASKED, builder(Path::new(support::TINY)).with_force_cpu())
        .with_default_model("reader")
        .build()
        .await?;
    let clip = || request(LONG_CLIP).with_model(ASKED);
    let (loaded, _) = traces::greedy(&model, clip(), UQFF_STEPS).await?;
    model.unload_model(inference::ModelOperationRequest {
        model_id: ASKED.to_string(),
    })?;
    let (reloaded, _) = traces::greedy(&model, clip(), UQFF_STEPS).await?;
    anyhow::ensure!(loaded == reloaded, "{loaded:?} vs {reloaded:?}");
    Ok(())
}

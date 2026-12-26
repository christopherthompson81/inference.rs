//! The tiny Higgs Audio v3 STT against the release's own code (scripts/higgs_audio_reference.py regenerates the fixture).

use std::path::Path;

use inference::{
    AudioInput, ModelDType, MultimodalMessages, MultimodalModelBuilder, RequestBuilder,
    TextMessageRole,
};
use serde_json::Value;

#[path = "../support/higgs_audio_tiny.rs"]
mod support;
#[path = "../support/traces.rs"]
mod traces;

const PROMPT: &str = "Hi";
const SAMPLE_RATE: u32 = 16_000;
// the CPU's f16 key-value cache and CUDA's f16 attention operands
const TOLERANCE: f32 = 3e-3;
const UQFF_TOLERANCE: f32 = 1e-3;
const UQFF_STEPS: usize = 4;

fn builder(dir: &Path) -> MultimodalModelBuilder {
    MultimodalModelBuilder::new(dir.to_string_lossy()).with_dtype(ModelDType::F32)
}

// the script's `clip`
fn request(samples: usize) -> RequestBuilder {
    let rate = f64::from(SAMPLE_RATE);
    let samples = (0..samples)
        .map(|i| {
            let t = i as f64 / rate;
            (0.3 * (2.0 * std::f64::consts::PI * (200.0 + 300.0 * t) * t).sin()) as f32
        })
        .collect();
    let clip = AudioInput {
        samples,
        sample_rate: SAMPLE_RATE,
        channels: 1,
    };
    MultimodalMessages::new()
        .add_audio_message(TextMessageRole::User, PROMPT, vec![clip])
        .into()
}

async fn assert_matches(builder: MultimodalModelBuilder) -> anyhow::Result<()> {
    let goldens = std::fs::read_to_string(Path::new(support::TINY).join("goldens.json"))?;
    let goldens: Value = serde_json::from_str(&goldens)?;
    let model = builder.build().await?;
    for (name, golden) in goldens.as_object().unwrap() {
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
async fn decodes_as_the_releases_code() -> anyhow::Result<()> {
    assert_matches(builder(Path::new(support::TINY)).with_force_cpu()).await
}

#[tokio::test]
async fn decodes_as_the_releases_code_on_cuda() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    assert_matches(builder(Path::new(support::TINY))).await
}

// the head the config calls tied is one of its own, which a UQFF has to keep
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

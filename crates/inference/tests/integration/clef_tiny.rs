//! Tiny random-weight Clef, Clef 2 and Clef Omni, as published and as llama.cpp's converted pairs: the joint head over
//! all the questions of a prompt gives llama.cpp's probabilities, or for Clef Omni those of its published code
//! (scripts/clef_tiny_reference.py makes the fixtures).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use base64::Engine as _;
use inference::{
    AudioInput, DecisionAnswer, DecisionRequest, GgufModelBuilder, IsqType, Model, ModelDType,
    MultimodalModelBuilder, PagedAttentionMetaBuilder, TextMessageRole, TextMessages,
};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::Device;
use serde_json::{Value, json};

use crate::audio_clips::wav;
use crate::small_vlm_tiny::{copied, picture};
use crate::tiny_harness::gguf_pair;

#[path = "../support/traces.rs"]
mod traces;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/clef_tiny");
// each with what llama.cpp calls its pre-tokenizer, and whether it hears
const MODELS: [(&str, &str, bool); 3] = [
    ("clef", "default", false),
    ("clef2", "qwen4", false),
    ("clef_omni", "qwen2", true),
];
const GGUF: &str = "model.gguf";
const MMPROJ: &str = "mmproj.gguf";
const UQFF: &str = "model.uqff";
const RATE: u32 = 16_000;
const CPU_TOL: f64 = 3e-3;
const GPU_TOL: f64 = 3e-2;
// a picture that no size of the model's fits, each library's own resampling included
const RESIZED_TOL: f64 = 1e-2;
const IMAGE_FACTOR: u32 = 32;
const PUBLISHED_MIN_PIXELS: u32 = 65_536;
const UQFF_TOL: f64 = 1e-3;
// shorter than the prompts
const SHORT_CHUNK: usize = 32;

#[derive(serde::Deserialize)]
struct Golden {
    cases: Vec<Case>,
}

#[derive(serde::Deserialize)]
struct Case {
    state: Value,
    questions: Value,
    media: Vec<Medium>,
    tokens: u32,
    probabilities: BTreeMap<String, Vec<f64>>,
}

#[derive(Debug, serde::Deserialize)]
#[serde(untagged)]
enum Medium {
    Picture((u32, u32)),
    Clip(u32),
}

impl Case {
    fn has_small_picture(&self) -> bool {
        let small = |medium: &Medium| matches!(medium, Medium::Picture((w, h)) if w * h < PUBLISHED_MIN_PIXELS);
        self.media.iter().any(small)
    }

    /// How far an answer to it may lie from the golden one where the others keep within `tol`.
    fn tolerance(&self, tol: f64) -> f64 {
        let fits = |size: u32| size.is_multiple_of(IMAGE_FACTOR);
        let resized =
            |medium: &Medium| matches!(medium, Medium::Picture((w, h)) if !fits(*w) || !fits(*h));
        match self.media.iter().any(resized) {
            true => tol.max(RESIZED_TOL),
            false => tol,
        }
    }
}

fn golden(name: &str) -> anyhow::Result<Golden> {
    let golden = std::fs::read_to_string(fixture(name).join("golden.json"))?;
    Ok(serde_json::from_str(&golden)?)
}

fn fixture(name: &str) -> PathBuf {
    Path::new(FIXTURES).join(name)
}

fn devices() -> Vec<&'static str> {
    let mut devices = vec!["cpu"];
    if cfg!(feature = "cuda") && Device::new_cuda(0).is_ok() {
        devices.push("cuda:0");
    }
    devices
}

fn tolerance(device: &str) -> f64 {
    if device == "cpu" { CPU_TOL } else { GPU_TOL }
}

/// `sound` of the script, without its hiss.
fn clip(samples: u32, pitch: usize) -> AudioInput {
    let sample = |at: u32| {
        let i = f64::from(at);
        let turns = (220.0 + 0.01 * (pitch + 1) as f64 * i) * i / f64::from(RATE);
        (0.3 * (2.0 * std::f64::consts::PI * turns).sin()) as f32
    };
    AudioInput {
        samples: (0..samples).map(sample).collect(),
        sample_rate: RATE,
        channels: 1,
    }
}

fn data_url((at, medium): (usize, &Medium)) -> anyhow::Result<String> {
    let (kind, bytes) = match medium {
        Medium::Picture(size) => {
            let mut png = std::io::Cursor::new(Vec::new());
            picture(*size).write_to(&mut png, image::ImageFormat::Png)?;
            ("image/png", png.into_inner())
        }
        Medium::Clip(samples) => ("audio/wav", wav(&clip(*samples, at))),
    };
    let encoded = base64::engine::general_purpose::STANDARD.encode(bytes);
    Ok(format!("data:{kind};base64,{encoded}"))
}

fn request(case: &Case) -> anyhow::Result<DecisionRequest> {
    let files = case.media.iter().enumerate().map(data_url);
    Ok(serde_json::from_value(json!({
        "state": case.state,
        "questions": case.questions,
        "files": files.collect::<anyhow::Result<Vec<_>>>()?,
    }))?)
}

async fn answers(model: &Model, case: &Case) -> anyhow::Result<BTreeMap<String, Vec<f64>>> {
    let reply = model.decide(request(case)?).await?;
    anyhow::ensure!(
        reply.usage.input_tokens == case.tokens,
        "read {} tokens, not {}",
        reply.usage.input_tokens,
        case.tokens
    );
    let answer = |(name, answer)| {
        let values = match answer {
            DecisionAnswer::Choice { probabilities, .. }
            | DecisionAnswer::Score { probabilities, .. } => probabilities.into_values().collect(),
            DecisionAnswer::Noul { noul } => vec![noul],
            other => anyhow::bail!("{name}: {other:?}"),
        };
        Ok((name, values))
    };
    reply.answers.into_iter().map(answer).collect()
}

fn farthest(left: &BTreeMap<String, Vec<f64>>, right: &BTreeMap<String, Vec<f64>>) -> f64 {
    assert!(left.keys().eq(right.keys()));
    let pairs = left.values().flatten().zip(right.values().flatten());
    pairs.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
}

/// What `model` answers differently from llama.cpp.
async fn failures(model: &Model, name: &str, tol: f64, what: &str) -> anyhow::Result<Vec<String>> {
    let mut failures = Vec::new();
    for (i, case) in golden(name)?.cases.iter().enumerate() {
        let apart = match answers(model, case).await {
            Ok(found) => farthest(&found, &case.probabilities),
            Err(e) => {
                failures.push(format!("{name} {what} case {i}: {e:#}"));
                continue;
            }
        };
        eprintln!("{name} {what} case {i}: off by {apart:.2e}");
        if apart > case.tolerance(tol) {
            failures.push(format!("{name} {what} case {i}: off by {apart}"));
        }
    }
    Ok(failures)
}

fn from_pair(dir: &Path, text: &str, mmproj: &str, tokenizer: &Path) -> GgufModelBuilder {
    GgufModelBuilder::new(dir.to_string_lossy(), vec![text])
        .with_tok_model_id(tokenizer.to_string_lossy())
        .with_mmproj_files(vec![mmproj])
        .with_dtype(ModelDType::F32)
}

fn published(dir: &Path) -> MultimodalModelBuilder {
    MultimodalModelBuilder::new(dir.to_string_lossy()).with_dtype(ModelDType::F32)
}

async fn answers_as_llama_cpp(gguf: bool) -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let mut wrong = Vec::new();
    for (name, _, _) in MODELS {
        let checkpoint = copied(&fixture(name), gguf)?;
        for device in devices() {
            let dir = checkpoint.path();
            let model = if gguf {
                let builder = from_pair(dir, GGUF, MMPROJ, &fixture(name));
                builder.with_device(device).build().await?
            } else {
                published(dir).with_device(device).build().await?
            };
            let what = format!("gguf={gguf} {device}");
            wrong.extend(failures(&model, name, tolerance(device), &what).await?);
        }
    }
    anyhow::ensure!(wrong.is_empty(), "{}", wrong.join("\n"));
    Ok(())
}

#[tokio::test]
async fn a_published_checkpoint_answers_as_llama_cpp() -> anyhow::Result<()> {
    answers_as_llama_cpp(false).await
}

#[tokio::test]
async fn a_converted_pair_answers_as_llama_cpp() -> anyhow::Result<()> {
    answers_as_llama_cpp(true).await
}

// ggml-org's Clef 2 names no base model, so its config and its image processor's come from the files themselves
#[tokio::test]
async fn a_pair_needs_no_base_model() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let mut wrong = Vec::new();
    for (name, _, _) in MODELS {
        let pair = tempfile::tempdir()?;
        for file in [GGUF, MMPROJ] {
            std::fs::copy(fixture(name).join(file), pair.path().join(file))?;
        }
        let builder = GgufModelBuilder::new(pair.path().to_string_lossy(), vec![GGUF])
            .with_mmproj_files(vec![MMPROJ])
            .with_dtype(ModelDType::F32);
        let model = builder.with_force_cpu().build().await?;
        // Clef Omni's projector has its pixel limits; the others get the published ones, and the fixtures' are lower
        let limits_known = name == "clef_omni";
        for case in &golden(name)?.cases {
            if !limits_known && case.has_small_picture() {
                continue;
            }
            let apart = farthest(&answers(&model, case).await?, &case.probabilities);
            if apart > case.tolerance(CPU_TOL) {
                wrong.push(format!("{name}, {:?} alone: off by {apart}", case.media));
            }
        }
    }
    anyhow::ensure!(wrong.is_empty(), "{}", wrong.join("\n"));
    Ok(())
}

// how a server reads a long prompt: its K/V paged, and what the head reads gathered from chunk to chunk
#[tokio::test]
async fn questions_are_answered_in_chunks() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let mut wrong = Vec::new();
    for (name, _, _) in MODELS {
        let checkpoint = copied(&fixture(name), false)?;
        for device in devices() {
            let model = published(checkpoint.path())
                .with_device(device)
                .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
                // a lone prompt's chunk is bounded by the step alone
                .with_max_prefill_chunk_tokens(SHORT_CHUNK)
                .with_max_num_batched_tokens(SHORT_CHUNK)
                .with_logging()
                .build()
                .await?;
            let what = format!("in chunks {device}");
            wrong.extend(failures(&model, name, tolerance(device), &what).await?);
        }
    }
    anyhow::ensure!(wrong.is_empty(), "{}", wrong.join("\n"));
    Ok(())
}

// the reloaded directory has no safetensors, so the head comes from the UQFF
#[tokio::test]
async fn a_uqff_keeps_the_head() -> anyhow::Result<()> {
    let mut wrong = Vec::new();
    for (name, _, _) in MODELS {
        for gguf in [false, true] {
            let checkpoint = copied(&fixture(name), gguf)?;
            let written = tempfile::tempdir()?;
            let file = written.path().join(UQFF);
            let quantized = if gguf {
                let builder = from_pair(checkpoint.path(), GGUF, MMPROJ, &fixture(name));
                builder
                    .with_isq(IsqType::Q8_0)
                    .with_force_cpu()
                    .write_uqff(file)
                    .build()
                    .await?
            } else {
                let builder = published(checkpoint.path()).with_isq(IsqType::Q8_0);
                builder.with_force_cpu().write_uqff(file).build().await?
            };
            let files = traces::published_uqff(&fixture(name), written.path())?;
            for left in std::fs::read_dir(written.path())? {
                let left = left?.path();
                if left.extension().is_some_and(|ext| ext == "gguf") {
                    std::fs::remove_file(left)?;
                }
            }
            let reloaded = published(written.path()).with_force_cpu();
            let reloaded = reloaded.from_uqff(files).build().await?;
            for case in &golden(name)?.cases {
                let before = answers(&quantized, case).await?;
                let apart = farthest(&before, &answers(&reloaded, case).await?);
                if apart > UQFF_TOL {
                    wrong.push(format!("{name} gguf={gguf}: {apart}"));
                }
            }
        }
    }
    anyhow::ensure!(wrong.is_empty(), "{}", wrong.join("\n"));
    Ok(())
}

#[tokio::test]
async fn our_conversion_answers_the_same() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let mut wrong = Vec::new();
    for (name, pre, _) in MODELS {
        let checkpoint = fixture(name);
        let (written, text, mmproj) = gguf_pair(&checkpoint, pre)?;
        let builder = from_pair(written.path(), &text, &mmproj, &checkpoint);
        let model = builder.with_force_cpu().build().await?;
        wrong.extend(failures(&model, name, CPU_TOL, "converted").await?);
    }
    anyhow::ensure!(wrong.is_empty(), "{}", wrong.join("\n"));
    Ok(())
}

#[tokio::test]
async fn a_card_says_what_a_clef_takes() -> anyhow::Result<()> {
    for (name, _, hears) in MODELS {
        let model = published(&fixture(name)).with_force_cpu().build().await?;
        let takes = model.models()?.data.swap_remove(0).decision;
        let takes =
            takes.ok_or_else(|| anyhow::anyhow!("{name} is not listed as a decision model"))?;
        anyhow::ensure!(
            takes.types.len() == 3 && !takes.multiple,
            "{name}: {takes:?}"
        );
        anyhow::ensure!(takes.images && takes.audio == hears, "{name}: {takes:?}");
        // the trunk's class alone would make it a chat model
        let chat = TextMessages::new().add_message(TextMessageRole::User, "Hello");
        anyhow::ensure!(model.send_chat_request(chat).await.is_err(), "{name} chats");
        let cases = golden(name)?.cases;
        anyhow::ensure!(
            farthest(&answers(&model, &cases[1]).await?, &cases[1].probabilities) < GPU_TOL
        );

        let pair = copied(&fixture(name), true)?;
        let text = GgufModelBuilder::new(pair.path().to_string_lossy(), vec![GGUF])
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .build()
            .await;
        if hears {
            // as Qwen3-Omni itself
            let error = text.err();
            anyhow::ensure!(format!("{error:?}").contains("--mmproj"), "{error:?}");
            continue;
        }
        // text alone needs no projector
        let text = text?;
        let takes = text.models()?.data.swap_remove(0).decision;
        anyhow::ensure!(
            takes.is_some_and(|takes| !takes.images && !takes.audio),
            "{name}"
        );
        anyhow::ensure!(
            farthest(&answers(&text, &cases[0]).await?, &cases[0].probabilities) < GPU_TOL
        );
        let error = text.decide(request(&cases[2])?).await.err();
        anyhow::ensure!(format!("{error:?}").contains("mmproj"), "{name}: {error:?}");
    }
    Ok(())
}

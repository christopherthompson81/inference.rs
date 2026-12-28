//! A tiny MiniCPM-OCR-Jev, as safetensors and as llama.cpp's converted pair: its class head at the prompt's last token
//! says whether an OCR text and its render match a page (scripts/ocr_jev_tiny_reference.py regenerates the fixture).

use std::collections::BTreeMap;
use std::path::Path;

use base64::Engine as _;
use inference::{
    DecisionAnswer, DecisionRequest, GgufModelBuilder, IsqType, Model, ModelDType,
    MultimodalModelBuilder, PagedAttentionMetaBuilder, TextMessageRole, TextMessages,
};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::{Device, Tensor};
use serde_json::{Value, json};

use crate::small_vlm_tiny::{copied, picture};
use crate::tiny_harness::gguf_pair;

#[path = "../support/traces.rs"]
mod traces;

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/ocr_jev_tiny");
const GOLDEN: &str = "golden.json";
const GGUF: &str = "model.gguf";
const MMPROJ: &str = "mmproj.gguf";
const UQFF: &str = "model.uqff";
const CPU_TOL: f64 = 5e-3;
const GPU_TOL: f64 = 6e-2;
// what the matrix cores' f16 products leave: 1.6e-2 on a Radeon 780M, 7e-5 without them
const VULKAN_TOL: f64 = 2.5e-2;
// the least a mistake moves the difference of the class logits
const VISIBLE: f64 = 0.2;
const UQFF_TOL: f64 = 1e-3;
// shorter than the prompts
const SHORT_CHUNK: usize = 32;

#[derive(serde::Deserialize)]
struct Golden {
    cases: Vec<Case>,
    wrong: BTreeMap<String, f64>,
}

#[derive(serde::Deserialize)]
struct Case {
    text: String,
    /// width and height: the page's, then the render's
    images: [(u32, u32); 2],
    tokens: u32,
    logits: [f64; 2],
}

fn golden() -> anyhow::Result<Golden> {
    let golden = std::fs::read_to_string(Path::new(FIXTURE).join(GOLDEN))?;
    Ok(serde_json::from_str(&golden)?)
}

fn devices() -> Vec<&'static str> {
    let mut devices = vec!["cpu"];
    if cfg!(feature = "cuda") && Device::new_cuda(0).is_ok() {
        devices.push("cuda:0");
    }
    #[cfg(feature = "vulkan")]
    if Device::new_vulkan(0).is_ok() {
        devices.push("vulkan:0");
    }
    devices
}

fn data_url(size: (u32, u32)) -> anyhow::Result<String> {
    let mut png = std::io::Cursor::new(Vec::new());
    picture(size).write_to(&mut png, image::ImageFormat::Png)?;
    let encoded = base64::engine::general_purpose::STANDARD.encode(png.into_inner());
    Ok(format!("data:image/png;base64,{encoded}"))
}

fn request(case: &Case, question: Value) -> anyhow::Result<DecisionRequest> {
    let images = case.images.map(data_url).into_iter();
    Ok(serde_json::from_value(json!({
        "state": case.text,
        "images": images.collect::<anyhow::Result<Vec<_>>>()?,
        "questions": {"same": question},
    }))?)
}

/// The fixture under the class its quantized repositories name.
fn as_sequence_classifier() -> anyhow::Result<tempfile::TempDir> {
    let checkpoint = copied(Path::new(FIXTURE), false)?;
    let path = checkpoint.path().join("config.json");
    let mut config: Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
    config["architectures"] = json!(["Qwen3_5ForSequenceClassification"]);
    config["problem_type"] = Value::Null;
    std::fs::write(&path, config.to_string())?;
    Ok(checkpoint)
}

/// The difference of the class logits behind the answer to `case`.
async fn margin(model: &Model, case: &Case) -> anyhow::Result<f64> {
    let logit = |p: f64| (p / (1.0 - p)).ln();
    let asked = model
        .decide(request(case, json!({"type": "noul"}))?)
        .await?;
    anyhow::ensure!(asked.usage.input_tokens == case.tokens, "{:?}", asked.usage);
    let DecisionAnswer::Noul { noul } = asked.answers["same"] else {
        anyhow::bail!("a noul answers as one");
    };
    let choice = json!({"type": "choice", "criteria": {"0": null, "1": null}});
    let chosen = model.decide(request(case, choice)?).await?;
    let DecisionAnswer::Choice {
        choice,
        probabilities,
        ..
    } = &chosen.answers["same"]
    else {
        anyhow::bail!("a choice answers as one");
    };
    anyhow::ensure!((probabilities["1"] - noul).abs() < CPU_TOL);
    anyhow::ensure!(choice == if noul > 0.5 { "1" } else { "0" });
    Ok(logit(noul))
}

fn tolerance(device: &str) -> f64 {
    match device {
        "cpu" => CPU_TOL,
        "vulkan:0" => VULKAN_TOL,
        _ => GPU_TOL,
    }
}

async fn load(dir: &Path, gguf: bool, device: &str) -> anyhow::Result<Model> {
    let id = dir.to_string_lossy();
    Ok(match gguf {
        true => {
            GgufModelBuilder::new(id, vec![GGUF])
                .with_tok_model_id(FIXTURE)
                .with_mmproj_files(vec![MMPROJ])
                .with_dtype(ModelDType::F32)
                .with_device(device)
                .build()
                .await?
        }
        false => {
            MultimodalModelBuilder::new(id)
                .with_dtype(ModelDType::F32)
                .with_device(device)
                .build()
                .await?
        }
    })
}

#[tokio::test]
async fn an_ocr_text_is_scored_as_published() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let golden = golden()?;
    for (mistake, by) in &golden.wrong {
        anyhow::ensure!(*by > VISIBLE, "the fixture hides {mistake}: {by}");
    }
    let mut failures = Vec::new();
    for gguf in [false, true] {
        let checkpoint = copied(Path::new(FIXTURE), gguf)?;
        for device in devices() {
            let tol = tolerance(device);
            let model = load(checkpoint.path(), gguf, device).await?;
            for (i, case) in golden.cases.iter().enumerate() {
                let apart = margin(&model, case).await? - (case.logits[1] - case.logits[0]);
                eprintln!("gguf={gguf} {device} case {i}: off by {apart}");
                if apart.abs() > tol {
                    failures.push(format!("gguf={gguf} {device} case {i}: {apart}"));
                }
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

// how a server reads a long prompt: its K/V paged and its recurrent state carried from chunk to chunk
#[tokio::test]
async fn an_ocr_text_is_scored_in_chunks() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let golden = golden()?;
    let checkpoint = copied(Path::new(FIXTURE), false)?;
    for device in devices() {
        let tol = tolerance(device);
        let model = MultimodalModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_device(device)
            .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
            // a lone prompt's chunk is bounded by the step alone
            .with_max_prefill_chunk_tokens(SHORT_CHUNK)
            .with_max_num_batched_tokens(SHORT_CHUNK)
            .build()
            .await?;
        for (i, case) in golden.cases.iter().enumerate() {
            let apart = margin(&model, case).await? - (case.logits[1] - case.logits[0]);
            eprintln!("{device} case {i} in chunks: off by {apart}");
            anyhow::ensure!(apart.abs() < tol, "{device} case {i} in chunks: {apart}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_scorer_answers_its_question_only() -> anyhow::Result<()> {
    let golden = golden()?;
    let case = &golden.cases[0];
    let noul = || json!({"type": "noul"});
    let checkpoint = copied(Path::new(FIXTURE), false)?;
    let model = load(checkpoint.path(), false, "cpu").await?;
    let refused = async |request: DecisionRequest, why: &str| -> anyhow::Result<()> {
        let error = model.decide(request).await.err();
        let error = error.map(|e| format!("{e:?}")).unwrap_or_default();
        anyhow::ensure!(error.contains(why), "`{why}` is not in `{error}`");
        Ok(())
    };
    let mut one = request(case, noul())?;
    one.images.truncate(1);
    refused(one, "exactly 2 images").await?;
    let mut none = request(case, noul())?;
    none.images.clear();
    refused(none, "exactly 2 images").await?;
    let told = json!({"type": "noul", "instructions": "Do they match?"});
    refused(request(case, told)?, "not used by this model").await?;
    let chat = TextMessages::new().add_message(TextMessageRole::User, "Hello");
    anyhow::ensure!(
        model.send_chat_request(chat).await.is_err(),
        "the class head generates no text"
    );
    // and still answers
    margin(&model, case).await?;

    // a GGUF without its projector has nowhere to put the images
    let checkpoint = copied(Path::new(FIXTURE), true)?;
    let model = GgufModelBuilder::new(checkpoint.path().to_string_lossy(), vec![GGUF])
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let error = model.decide(request(case, noul())?).await.err();
    anyhow::ensure!(format!("{error:?}").contains("mmproj"), "{error:?}");
    Ok(())
}

#[tokio::test]
async fn a_scorer_reloads_from_its_uqff() -> anyhow::Result<()> {
    let golden = golden()?;
    let checkpoint = copied(Path::new(FIXTURE), false)?;
    let written = tempfile::tempdir()?;
    let builder = |dir: &Path| {
        MultimodalModelBuilder::new(dir.to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
    };
    let quantized = builder(checkpoint.path())
        .with_isq(IsqType::Q8_0)
        .write_uqff(written.path().join(UQFF))
        .build()
        .await?;
    let files = traces::published_uqff(checkpoint.path(), written.path())?;
    let reloaded = builder(written.path()).from_uqff(files).build().await?;
    for case in &golden.cases {
        let (before, after) = (
            margin(&quantized, case).await?,
            margin(&reloaded, case).await?,
        );
        anyhow::ensure!((before - after).abs() < UQFF_TOL, "{before} vs {after}");
    }
    Ok(())
}

#[tokio::test]
async fn a_scorer_converts_to_the_same_gguf() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let checkpoint = as_sequence_classifier()?;
    let (written, text, mmproj) = gguf_pair(checkpoint.path(), "default")?;
    let model = GgufModelBuilder::new(written.path().to_string_lossy(), vec![text])
        .with_tok_model_id(checkpoint.path().to_string_lossy())
        .with_mmproj_files(vec![mmproj])
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    for case in &golden()?.cases {
        let apart = margin(&model, case).await? - (case.logits[1] - case.logits[0]);
        anyhow::ensure!(apart.abs() < CPU_TOL, "off by {apart}");
    }
    Ok(())
}

#[tokio::test]
async fn a_classifier_is_known_by_its_class_and_head() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let checkpoint = as_sequence_classifier()?;
    let model = load(checkpoint.path(), false, "cpu").await?;
    let golden = golden()?;
    let case = &golden.cases[0];
    let apart = margin(&model, case).await? - (case.logits[1] - case.logits[0]);
    anyhow::ensure!(apart.abs() < CPU_TOL, "off by {apart}");
    drop(model);

    let weights = checkpoint.path().join("model.safetensors");
    let mut tensors = inference_tensor::safetensors::load(&weights, &Device::Cpu)?;
    let head = tensors["score.weight"].clone();
    let wider = Tensor::cat(&[&head, &head.narrow(0, 0, 1)?], 0)?;
    tensors.insert("score.weight".to_string(), wider);
    inference_tensor::safetensors::save(&tensors, &weights)?;
    let error = load(checkpoint.path(), false, "cpu").await.err();
    let error = error.map(|e| format!("{e:?}")).unwrap_or_default();
    anyhow::ensure!(error.contains("3 classes is not supported"), "{error}");
    Ok(())
}

// what the tower computes in on Vulkan is what its activations are sized by
#[cfg(feature = "vulkan")]
#[test]
fn a_scorer_alone_is_sized_for_an_f32_tower_on_vulkan() -> anyhow::Result<()> {
    use inference_nn::loaders::DeviceMappedModelLoader;
    use inference_tensor::DType;
    let Ok(vulkan) = Device::new_vulkan(0) else {
        return Ok(());
    };
    let config = std::fs::read_to_string(Path::new(FIXTURE).join("config.json"))?;
    let mut scorer: Value = serde_json::from_str(&config)?;
    scorer["vision_config"]["full_precision"] = json!(true);
    let sized = |config: &str| {
        inference_models_qwen::loaders::Qwen3_5Loader.non_mapped_act_dtype(
            config,
            DType::F32,
            &vulkan,
        )
    };
    anyhow::ensure!(sized(&config)? == DType::BF16);
    anyhow::ensure!(sized(&scorer.to_string())? == DType::F32);
    Ok(())
}

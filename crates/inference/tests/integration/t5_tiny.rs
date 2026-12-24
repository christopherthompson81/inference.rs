//! Tiny T5 v1.0, FLAN-T5, mT5 and UMT5 checkpoints with the published config fields, tensor names and tokenizer files,
//! and the encoder alone as sentence-transformers publishes it, against transformers. scripts/t5_tiny_reference.py
//! regenerates the fixtures.

use std::path::Path;

use inference::{
    EmbeddingModelBuilder, EmbeddingRequestBuilder, GgufModelBuilder, IsqType, Model, ModelDType,
    TextModelBuilder,
};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use serde_json::{Value, json};

use crate::tiny_harness::{ReferenceLogits, max_abs_diff, reference_decode_diff};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/t5_tiny");
const TOKENIZER_FILES: [&str; 2] = ["spiece.model", "tokenizer_config.json"];
const GGUF: &str = "model.gguf";
const CPU_TOL: f32 = 2e-4;
const CUDA_TOL: f32 = 2e-3;
const Q8_TOL: f32 = 1e-2;
const EMBEDDING_TOL: f32 = 2e-5;
// a wrong config must miss the reference by this much for the fixture to count as able to see it
const VISIBLE: f32 = 0.1;
// requests enough for sequences of different prompts to come to one length and share a batch
const COPIES: usize = 6;

#[derive(serde::Deserialize)]
struct Case {
    prompt: Vec<u32>,
    #[serde(flatten)]
    reference: ReferenceLogits,
}

#[derive(serde::Deserialize)]
struct Golden {
    cases: Vec<Case>,
    /// The second has extra ids, whose names a GGUF leaves out
    texts: Vec<TextCase>,
    /// The cases with Q8_0's rounding of the weights and nothing else
    #[serde(default)]
    q8_0: Vec<Case>,
}

#[derive(serde::Deserialize)]
struct TextCase {
    text: String,
    ids: Vec<u32>,
    tokens: Vec<u32>,
}

fn devices() -> Vec<Option<&'static str>> {
    let mut devices = vec![None];
    if cfg!(feature = "cuda") && inference_tensor::Device::new_cuda(0).is_ok() {
        devices.push(Some("cuda:0"));
    }
    devices
}

fn tolerance(device: Option<&str>) -> f32 {
    if device.is_some() { CUDA_TOL } else { CPU_TOL }
}

fn golden(name: &str) -> anyhow::Result<Golden> {
    let path = format!("{FIXTURES}/{name}/logits.json");
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}

fn copy_dir(from: &Path, to: &Path) -> anyhow::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir(&entry.path(), &target)?;
        } else if entry.file_name() != GGUF {
            std::fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

/// The fixture's checkpoint beside the shared tokenizer, with `edit` merged into its config.
fn checkpoint(name: &str, edit: &Value) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let source = Path::new(FIXTURES);
    copy_dir(&source.join(name), dir.path())?;
    for file in TOKENIZER_FILES {
        std::fs::copy(source.join(file), dir.path().join(file))?;
    }
    let path = dir.path().join("config.json");
    let mut config: Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
    for (key, value) in edit.as_object().into_iter().flatten() {
        config[key] = value.clone();
    }
    std::fs::write(path, config.to_string())?;
    Ok(dir)
}

async fn load(dir: &Path, device: Option<&str>, isq: Option<IsqType>) -> anyhow::Result<Model> {
    let builder = TextModelBuilder::new(dir.to_string_lossy()).with_dtype(ModelDType::F32);
    let builder = match device {
        Some(device) => builder.with_device(device),
        None => builder.with_force_cpu(),
    };
    let builder = match isq {
        Some(isq) => builder.with_isq(isq),
        None => builder,
    };
    Ok(builder.build().await?)
}

async fn load_gguf(name: &str, device: Option<&str>) -> anyhow::Result<Model> {
    let dir = tempfile::tempdir()?;
    std::fs::copy(
        Path::new(FIXTURES).join(name).join(GGUF),
        dir.path().join(GGUF),
    )?;
    let builder = GgufModelBuilder::new(dir.path().to_string_lossy(), vec![GGUF.to_string()])
        .with_dtype(ModelDType::F32);
    let builder = match device {
        Some(device) => builder.with_device(device),
        None => builder.with_force_cpu(),
    };
    Ok(builder.build().await?)
}

/// Every prompt alone, then all at once.
async fn check(label: &str, model: &Model, golden: &Golden, tol: f32) -> anyhow::Result<()> {
    let mut alone = 0f32;
    for case in &golden.cases {
        let label = format!("{label} prompt of {} alone", case.prompt.len());
        alone = alone.max(
            reference_decode_diff(
                &label,
                model,
                &case.prompt,
                &case.reference.tokens,
                &case.reference.logits,
            )
            .await?,
        );
    }
    let label = format!("{label} together");
    let together = futures::future::try_join_all(
        golden
            .cases
            .iter()
            .cycle()
            .take(COPIES * golden.cases.len())
            .map(|case| {
                reference_decode_diff(
                    &label,
                    model,
                    &case.prompt,
                    &case.reference.tokens,
                    &case.reference.logits,
                )
            }),
    )
    .await?
    .into_iter()
    .fold(0f32, f32::max);
    eprintln!("{label}: off by {alone:.2e} alone, {together:.2e} together");
    anyhow::ensure!(
        alone < tol && together < tol,
        "{label}: off by {alone} alone, {together} together"
    );
    Ok(())
}

async fn check_text(label: &str, model: &Model, case: &TextCase) -> anyhow::Result<()> {
    let steps = case.tokens.len();
    let request = json!({
        "model": "default", "prompt": case.text, "max_tokens": steps, "temperature": 0.0, "logprobs": 1,
        "ignore_eos": true,
    });
    let reply: Value = serde_json::from_str(
        &model
            .completion_json(request.to_string().as_bytes())
            .await?,
    )?;
    // the prompt the usage counts ends with the decoder's start token
    assert_eq!(
        reply["usage"]["prompt_tokens"],
        case.ids.len() + 1,
        "{label}"
    );
    let tokens = reply["choices"][0]["logprobs"]["content"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|step| step["top_logprobs"][0]["token_id"].as_u64())
        .collect::<Vec<_>>();
    assert_eq!(
        tokens,
        case.tokens
            .iter()
            .map(|&t| u64::from(t))
            .collect::<Vec<_>>(),
        "{label}"
    );
    Ok(())
}

async fn check_generation(name: &str, gguf: bool, wrong: Vec<Value>) -> anyhow::Result<()> {
    // the default f16 cache rounds by more than CPU_TOL
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let golden = golden(name)?;
    let dir = checkpoint(name, &json!({}))?;
    for device in devices() {
        let place = device.unwrap_or("cpu");
        let label = format!("{name} on {place}");
        let model = load(dir.path(), device, None).await?;
        check(&label, &model, &golden, tolerance(device)).await?;
        for text in &golden.texts {
            check_text(&label, &model, text).await?;
        }
        if gguf {
            let label = format!("{name} GGUF on {place}");
            let model = load_gguf(name, device).await?;
            check(&label, &model, &golden, tolerance(device)).await?;
            check_text(&label, &model, &golden.texts[0]).await?;
        }
    }
    let mut unseen = Vec::new();
    for edit in &wrong {
        let dir = checkpoint(name, edit)?;
        let model = load(dir.path(), None, None).await?;
        let mut furthest = 0f32;
        for case in &golden.cases {
            // its first row, which no wrongly chosen token has moved
            let first = ReferenceLogits {
                tokens: case.reference.tokens[..1].to_vec(),
                logits: case.reference.logits[..1].to_vec(),
            };
            let off =
                reference_decode_diff(name, &model, &case.prompt, &first.tokens, &first.logits)
                    .await;
            furthest = furthest.max(off.unwrap_or(f32::INFINITY));
        }
        eprintln!("{name} with {edit}: off by {furthest:.2e}");
        if furthest < VISIBLE {
            unseen.push(format!("{edit} moves the logits by only {furthest}"));
        }
    }
    anyhow::ensure!(unseen.is_empty(), "{name}: {}", unseen.join("\n"));
    Ok(())
}

#[tokio::test]
async fn t5() -> anyhow::Result<()> {
    let wrong = vec![
        json!({"scale_decoder_outputs": false}),
        json!({"feed_forward_proj": "gelu"}),
        json!({"relative_attention_max_distance": 64}),
        json!({"decoder_start_token_id": 3}),
    ];
    check_generation("t5", true, wrong).await
}

#[tokio::test]
async fn flan_t5() -> anyhow::Result<()> {
    let wrong = vec![
        json!({"scale_decoder_outputs": true}),
        json!({"feed_forward_proj": "gated-relu"}),
        json!({"relative_attention_max_distance": 64}),
    ];
    check_generation("flan", true, wrong).await
}

#[tokio::test]
async fn mt5() -> anyhow::Result<()> {
    check_generation("mt5", false, vec![json!({"scale_decoder_outputs": true})]).await
}

#[tokio::test]
async fn umt5() -> anyhow::Result<()> {
    check_generation("umt5", true, vec![json!({"scale_decoder_outputs": true})]).await
}

// T5's activations have outliers that would round other values away in an int8 block
#[tokio::test]
async fn quantized_weights_meet_unrounded_activations() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let mut golden = golden("flan")?;
    golden.cases = std::mem::take(&mut golden.q8_0);
    let dir = checkpoint("flan", &json!({}))?;
    for device in devices() {
        let model = load(dir.path(), device, Some(IsqType::Q8_0)).await?;
        let label = format!("flan as Q8_0 on {}", device.unwrap_or("cpu"));
        check(&label, &model, &golden, Q8_TOL).await?;
    }
    Ok(())
}

#[tokio::test]
async fn the_encoder_alone_embeds_as_published() -> anyhow::Result<()> {
    #[derive(serde::Deserialize)]
    struct Embedded {
        texts: Vec<String>,
        embeddings: Vec<Vec<f32>>,
    }
    let path = format!("{FIXTURES}/encoder/embeddings.json");
    let golden: Embedded = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    let dir = checkpoint("encoder", &json!({}))?;
    for device in devices() {
        let builder =
            EmbeddingModelBuilder::new(dir.path().to_string_lossy()).with_dtype(ModelDType::F32);
        let model = match device {
            Some(device) => builder.with_device(device),
            None => builder.with_force_cpu(),
        }
        .build()
        .await?;
        let request = golden
            .texts
            .iter()
            .fold(EmbeddingRequestBuilder::new(), |request, text| {
                request.add_prompt(text)
            })
            .build()?;
        let reply = serde_json::to_value(model.generate_embeddings(request).await?)?;
        for (row, expected) in golden.embeddings.iter().enumerate() {
            let got: Vec<f32> = serde_json::from_value(reply["data"][row]["embedding"].clone())?;
            let off = max_abs_diff(&got, expected);
            let device = device.unwrap_or("cpu");
            eprintln!("encoder on {device}, text {row}: off by {off:.2e}");
            anyhow::ensure!(off < EMBEDDING_TOL, "text {row} on {device}: off by {off}");
        }
    }
    Ok(())
}

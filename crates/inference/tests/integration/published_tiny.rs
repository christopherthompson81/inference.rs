//! Tiny checkpoints with the published config fields, tensor names and dtypes, as safetensors and as llama.cpp's
//! converter writes them, against the logits of the model's own Python code (llama.cpp's where none is published) for a
//! prompt and cached decode steps. scripts/published_tiny_reference.py regenerates the fixtures.

use std::path::Path;

use inference::{
    GgufModelBuilder, LogitsOutput, Model, ModelDType, PagedAttentionMetaBuilder, PromptInput,
    PromptLogitsRequest, TextModelBuilder,
};
use inference_nn::{kv_cache::CPU_KV_F32_ENV, loaders::QK_ROPE_LAYOUT_CONFIG_KEY};
use serde_json::{Value, json};

use crate::tiny_harness::{ReferenceLogits, assert_matches_reference_logits, max_abs_diff};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/published_tiny");
const TOKENIZER_FILES: [&str; 2] = ["tokenizer.json", "tokenizer_config.json"];
const GGUF: &str = "model.gguf";
const CPU_TOL: f32 = 2e-4;
// the prompt's attention kernel takes 16-bit operands
const CUDA_TOL: f32 = 2e-2;
// a wrong variant must miss the reference by this much for the fixture to count as able to see it
const VISIBLE: f32 = 5.0 * CUDA_TOL;

#[derive(serde::Deserialize)]
struct Golden {
    prompt: Vec<u32>,
    #[serde(flatten)]
    reference: ReferenceLogits,
}

struct Published {
    name: &'static str,
    paged: bool,
    /// Config edits, each a mistake the fixture has to show.
    wrong: Vec<(&'static str, Value)>,
}

fn adjacent_rope() -> (&'static str, Value) {
    (QK_ROPE_LAYOUT_CONFIG_KEY, json!("adjacent"))
}

fn golden(name: &str) -> anyhow::Result<Golden> {
    let path = format!("{FIXTURES}/{name}/logits.json");
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}

/// The fixture's safetensors checkpoint with `edit` applied to its config.
fn checkpoint(name: &str, edit: Option<&(&str, Value)>) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let source = Path::new(FIXTURES);
    for file in TOKENIZER_FILES {
        std::fs::copy(source.join(file), dir.path().join(file))?;
    }
    let weights = "model.safetensors";
    std::fs::copy(source.join(name).join(weights), dir.path().join(weights))?;
    let config = std::fs::read_to_string(source.join(name).join("config.json"))?;
    let mut config: Value = serde_json::from_str(&config)?;
    if let Some((key, value)) = edit {
        config[*key] = value.clone();
    }
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    Ok(dir)
}

async fn load_safetensors(dir: &Path, device: Option<&str>, paged: bool) -> anyhow::Result<Model> {
    let mut builder = TextModelBuilder::new(dir.to_string_lossy()).with_dtype(ModelDType::F32);
    builder = match device {
        Some(device) => builder.with_device(device),
        None => builder.with_force_cpu(),
    };
    if paged {
        builder = builder.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
    }
    Ok(builder.build().await?)
}

async fn load_gguf(name: &str, device: Option<&str>, paged: bool) -> anyhow::Result<Model> {
    let mut builder = GgufModelBuilder::new(format!("{FIXTURES}/{name}"), vec![GGUF.to_string()])
        .with_dtype(ModelDType::F32);
    builder = match device {
        Some(device) => builder.with_device(device),
        None => builder.with_force_cpu(),
    };
    if paged {
        builder = builder.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
    }
    Ok(builder.build().await?)
}

/// The largest difference of the prompt's last logits from the reference.
async fn prompt_difference(model: &Model, golden: &Golden) -> anyhow::Result<f32> {
    let reference = &golden.reference;
    let rows = reference.logits.len() + 1 - reference.tokens.len();
    let vocab = reference.logits[0].len();
    let scored = model
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: None,
            model: None,
            prompt: PromptInput::Tokens(golden.prompt.clone()),
            output: LogitsOutput::Logits,
            audio: Vec::new(),
        })
        .await?;
    let logits = scored.logits.expect("the request asked for logits");
    Ok(max_abs_diff(
        &logits[(golden.prompt.len() - rows) * vocab..],
        &reference.logits[..rows].concat(),
    ))
}

async fn check_published(case: Published) -> anyhow::Result<()> {
    // the default f16 cache rounds by more than CPU_TOL
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let name = case.name;
    let golden = golden(name)?;
    let dir = checkpoint(name, None)?;
    let mut failures = Vec::new();
    let mut devices = vec![None];
    if cfg!(feature = "cuda") && inference_tensor::Device::new_cuda(0).is_ok() {
        devices.push(Some("cuda:0"));
    }
    for device in devices {
        for paged in [false, true] {
            if paged && !case.paged {
                continue;
            }
            let label = format!("{name} on {} paged={paged}", device.unwrap_or("cpu"));
            let tol = if device.is_some() { CUDA_TOL } else { CPU_TOL };
            for (format, model) in [
                (
                    "safetensors",
                    load_safetensors(dir.path(), device, paged).await,
                ),
                ("gguf", load_gguf(name, device, paged).await),
            ] {
                let label = format!("{label} {format}");
                let checked = match model {
                    Ok(model) => assert_matches_reference_logits(
                        &label,
                        &model,
                        &golden.prompt,
                        &golden.reference,
                        tol,
                    )
                    .await
                    .map(|_| ()),
                    Err(e) => Err(e),
                };
                if let Err(e) = checked {
                    failures.push(format!("{label}: {e:#}"));
                }
            }
        }
    }
    for edit in &case.wrong {
        let dir = checkpoint(name, Some(edit))?;
        let model = load_safetensors(dir.path(), None, false).await?;
        let difference = prompt_difference(&model, &golden).await?;
        eprintln!("{name} with {edit:?}: off by {difference:.3e}");
        if difference < VISIBLE {
            failures.push(format!(
                "{name}: {edit:?} moves the logits by only {difference}"
            ));
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[tokio::test]
async fn maple() -> anyhow::Result<()> {
    check_published(Published {
        name: "maple",
        paged: true,
        wrong: vec![
            adjacent_rope(),
            ("partial_rotary_factor", json!(1.0)),
            ("sliding_window", json!(9)),
            ("layer_types", json!(vec!["sliding_attention"; 4])),
            ("swiglu_limit", json!(1e3)),
        ],
    })
    .await
}

#[tokio::test]
async fn arcee() -> anyhow::Result<()> {
    check_published(Published {
        name: "arcee",
        paged: true,
        wrong: vec![adjacent_rope(), ("rope_scaling", Value::Null)],
    })
    .await
}

#[tokio::test]
async fn jais2() -> anyhow::Result<()> {
    check_published(Published {
        name: "jais2",
        paged: true,
        wrong: vec![adjacent_rope(), ("rope_parameters", Value::Null)],
    })
    .await
}

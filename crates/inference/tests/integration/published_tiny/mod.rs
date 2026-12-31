//! Tiny checkpoints with the published config fields, tensor names and dtypes, as safetensors and as llama.cpp's
//! converter writes them, against the logits of the model's own Python code (llama.cpp's where none is published) for a
//! prompt and cached decode steps. scripts/published_tiny_reference.py regenerates the fixtures.

use std::{collections::HashMap, path::Path};

use inference::{
    DecisionAnswer, GgufModelBuilder, IsqType, LogitsOutput, MemoryGpuConfig, Model, ModelDType,
    MultimodalModelBuilder, PagedAttentionMetaBuilder, PagedCacheType, PromptInput,
    PromptLogitsRequest, TextModelBuilder,
};
use inference_api::operations::TokenizeRequest;
use inference_nn::{kv_cache::CPU_KV_F32_ENV, loaders::QK_ROPE_LAYOUT_CONFIG_KEY};
use inference_quant::requantize::{
    DEFAULT_GPTQ_DAMP, Quantizer, RequantizePlan, requantize_gguf, tensor_rules,
};
use inference_tensor::{
    Device, Tensor,
    quantized::{
        GgmlDType, QTensor,
        gguf_file::{self, Value as GgufValue},
    },
};
use serde_json::{Value, json};

use crate::tiny_harness::{
    ReferenceLogits, assert_matches_reference_logits, greedy_decode, max_abs_diff,
    reference_decode_diff,
};

#[path = "../../support/concurrent_cases.rs"]
mod concurrent_cases;
#[path = "../../support/tiny_drafter.rs"]
mod tiny_drafter;
#[path = "../../support/traces.rs"]
mod traces;

#[cfg(feature = "vulkan")]
use crate::tiny_models::VULKAN;

pub(crate) const FIXTURES: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/published_tiny");
const TOKENIZER_FILES: [&str; 2] = ["tokenizer.json", "tokenizer_config.json"];
pub(crate) const GGUF: &str = "model.gguf";
const MMPROJ: &str = "mmproj.gguf";
const GGUF_ALONE: &str = "gguf";
const UQFF_FILE: &str = "model.uqff";
const CPU_TOL: f32 = 2e-4;
// the prompt's attention kernel takes 16-bit operands
const CUDA_TOL: f32 = 2e-2;
// the references move by up to 0.12 when their linears round to BF16
const BF16_CUDA_TOL: f32 = 1.5e-1;
#[cfg(feature = "vulkan")]
const VULKAN_TOL: f32 = 2e-2;
// a wrong variant must miss the reference by this much for the fixture to count as able to see it
const VISIBLE: f32 = 5.0 * CUDA_TOL;

// the experts' CPU kernels round their input to 8 bits too
const Q8_TOL: f32 = 1e-1;
// a cache of a set size leaves memory for longer prompt chunks
const OFFLOADED_CONTEXT: usize = 256;
const OFFLOADED_TOKENS: usize = 8;
const GIVEN_TOKENS: [usize; 3] = [0, 2, 4];

#[derive(serde::Deserialize)]
struct Golden {
    prompt: Vec<u32>,
    #[serde(flatten)]
    reference: ReferenceLogits,
    #[serde(default)]
    mtp: Option<MtpGolden>,
}

/// A greedy answer the MTP heads were trained to draft.
#[derive(serde::Deserialize)]
struct MtpGolden {
    prompt: Vec<u32>,
    tokens: Vec<u32>,
    drafts: usize,
}

struct Published {
    name: &'static str,
    paged: bool,
    /// Whether llama.cpp's metadata says all the config does.
    gguf_alone: bool,
    /// Fields merged into the config, each set a mistake the fixture has to show.
    wrong: Vec<Value>,
}

fn adjacent_rope() -> Value {
    json!({QK_ROPE_LAYOUT_CONFIG_KEY: "adjacent"})
}

fn half_split_rope() -> Value {
    json!({QK_ROPE_LAYOUT_CONFIG_KEY: "half_split"})
}

fn cuda_only() -> bool {
    std::env::var_os("INFERENCE_TEST_CUDA_ONLY").is_some()
}

/// The CPU, and the GPU where there is one.
fn devices() -> Vec<Option<&'static str>> {
    let mut devices = if cuda_only() { vec![] } else { vec![None] };
    if cfg!(feature = "cuda") && Device::new_cuda(0).is_ok() {
        devices.push(Some("cuda:0"));
    }
    devices
}

fn golden(name: &str) -> anyhow::Result<Golden> {
    let path = format!("{FIXTURES}/{name}/logits.json");
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}

/// The fixture's safetensors checkpoint with `edit` applied to its config.
pub(crate) fn checkpoint(name: &str, edit: Option<&Value>) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let source = Path::new(FIXTURES);
    for file in TOKENIZER_FILES {
        std::fs::copy(source.join(file), dir.path().join(file))?;
    }
    let weights = "model.safetensors";
    std::fs::copy(source.join(name).join(weights), dir.path().join(weights))?;
    let config = std::fs::read_to_string(source.join(name).join("config.json"))?;
    let mut config: Value = serde_json::from_str(&config)?;
    for (key, value) in edit.and_then(Value::as_object).into_iter().flatten() {
        config[key] = value.clone();
    }
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    Ok(dir)
}

// one body for the two builders, which share no trait
macro_rules! load {
    ($builder:expr, $device:expr, $paged:expr, $drafts:expr) => {
        load!($builder, $device, $paged, $drafts, ModelDType::F32)
    };
    ($builder:expr, $device:expr, $paged:expr, $drafts:expr, $dtype:expr) => {{
        let mut builder = $builder.with_dtype($dtype);
        builder = match $device {
            Some(device) => builder.with_device(device),
            None => builder.with_force_cpu(),
        };
        if $paged {
            builder = builder.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
        }
        if let Some(drafts) = $drafts {
            builder = builder.with_builtin_mtp(Some(drafts));
        }
        Ok(builder.build().await?)
    }};
}

async fn load_safetensors(dir: &Path, device: Option<&str>, paged: bool) -> anyhow::Result<Model> {
    load_safetensors_drafting(dir, device, paged, None).await
}

async fn load_gguf(dir: &Path, device: Option<&str>, paged: bool) -> anyhow::Result<Model> {
    load_gguf_drafting(dir, device, paged, None).await
}

async fn load_gguf_pair(dir: &Path, device: Option<&str>, paged: bool) -> anyhow::Result<Model> {
    let builder = GgufModelBuilder::new(dir.to_string_lossy(), vec![GGUF.to_string()])
        .with_mmproj_files(vec![MMPROJ]);
    load!(builder, device, paged, None::<usize>)
}

async fn load_safetensors_drafting(
    dir: &Path,
    device: Option<&str>,
    paged: bool,
    drafts: Option<usize>,
) -> anyhow::Result<Model> {
    let builder = TextModelBuilder::new(dir.to_string_lossy());
    load!(builder, device, paged, drafts)
}

async fn load_gguf_drafting(
    dir: &Path,
    device: Option<&str>,
    paged: bool,
    drafts: Option<usize>,
) -> anyhow::Result<Model> {
    let builder = GgufModelBuilder::new(dir.to_string_lossy(), vec![GGUF.to_string()]);
    load!(builder, device, paged, drafts)
}

/// The model's answer to the MTP golden's prompt, and the drafts it made and took.
async fn drafted_answer(
    model: &Model,
    golden: &MtpGolden,
) -> anyhow::Result<(Vec<u32>, usize, usize)> {
    let request = json!({
        "model": "default",
        "prompt": golden.prompt,
        "max_tokens": golden.tokens.len(),
        "temperature": 0.0,
        "logprobs": 1,
        "ignore_eos": true,
    });
    let response: Value = serde_json::from_str(
        &model
            .completion_json(request.to_string().as_bytes())
            .await?,
    )?;
    let tokens = response["choices"][0]["logprobs"]["content"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|step| Some(step["top_logprobs"][0]["token_id"].as_u64()? as u32))
        .collect();
    let (made, taken) = draft_counts(model)?;
    Ok((tokens, made, taken))
}

// where a build has paged attention, which drafting needs: a CUDA build on the GPU only
fn paged_device() -> Option<Option<&'static str>> {
    match cfg!(feature = "cuda") {
        true => devices().into_iter().find(Option::is_some),
        false => Some(None),
    }
}

fn draft_counts(model: &Model) -> anyhow::Result<(usize, usize)> {
    let stats = model.speculative_stats()?.data;
    Ok((
        stats.iter().map(|stats| stats.draft_tokens_proposed).sum(),
        stats.iter().map(|stats| stats.draft_tokens_accepted).sum(),
    ))
}

fn same_answer(
    label: &str,
    drafted: &[(u32, f32)],
    plain: &[(u32, f32)],
    tol: f32,
) -> anyhow::Result<()> {
    let same = |((token, logprob), (reference, expected)): (&(u32, f32), &(u32, f32))| {
        token == reference && (logprob - expected).abs() < tol
    };
    anyhow::ensure!(
        drafted.len() == plain.len() && std::iter::zip(drafted, plain).all(same),
        "{label}: {drafted:?}, without drafts {plain:?}"
    );
    Ok(())
}

async fn prompt_logits(model: &Model, prompt: &[u32]) -> anyhow::Result<Vec<f32>> {
    let scored = model
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: None,
            model: None,
            prompt: PromptInput::Tokens(prompt.to_vec()),
            output: LogitsOutput::Logits,
            audio: Vec::new(),
        })
        .await?;
    Ok(scored.logits.expect("the request asked for logits"))
}

/// The largest difference of the prompt's last logits from the reference.
async fn prompt_difference(model: &Model, golden: &Golden) -> anyhow::Result<f32> {
    let reference = &golden.reference;
    let rows = reference.logits.len() + 1 - reference.tokens.len();
    let vocab = reference.logits[0].len();
    let logits = prompt_logits(model, &golden.prompt).await?;
    Ok(max_abs_diff(
        &logits[(golden.prompt.len() - rows) * vocab..],
        &reference.logits[..rows].concat(),
    ))
}

async fn check_published(case: Published) -> anyhow::Result<()> {
    // the default f16 cache rounds by more than CPU_TOL
    let name = case.name;
    let golden = golden(name)?;
    let dir = checkpoint(name, None)?;
    let with_config = Path::new(FIXTURES).join(name);
    let alone = tempfile::tempdir()?;
    // an FP8 checkpoint has none of its own, and llama.cpp converts no Sarvam-105B
    let has_gguf = with_config.join(GGUF).exists();
    if has_gguf {
        std::fs::copy(with_config.join(GGUF), alone.path().join(GGUF))?;
    }
    let mut failures = Vec::new();
    for device in devices() {
        for paged in [false, true] {
            if paged && !case.paged {
                continue;
            }
            let label = format!("{name} on {} paged={paged}", device.unwrap_or("cpu"));
            let tol = match device {
                Some(_) => CUDA_TOL,
                None => CPU_TOL,
            };
            let mut loaded = vec![(
                "safetensors",
                load_safetensors(dir.path(), device, paged).await,
            )];
            if has_gguf && case.gguf_alone {
                loaded.push((GGUF_ALONE, load_gguf(alone.path(), device, paged).await));
            }
            if has_gguf {
                loaded.push((
                    "gguf beside config.json",
                    load_gguf(&with_config, device, paged).await,
                ));
            }
            for (format, model) in loaded {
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
    if !cuda_only() {
        for edit in &case.wrong {
            let dir = checkpoint(name, Some(edit))?;
            let model = load_safetensors(dir.path(), None, false).await?;
            let difference = prompt_difference(&model, &golden).await?;
            eprintln!("{name} with {edit}: off by {difference:.3e}");
            if difference < VISIBLE {
                failures.push(format!(
                    "{name}: {edit} moves the logits by only {difference}"
                ));
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// ALiBi runs without paged attention there, asked for or not.
#[cfg(feature = "vulkan")]
#[tokio::test]
async fn alibi_on_vulkan() -> anyhow::Result<()> {
    if Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let mut failures = Vec::new();
    for name in [
        "bloom",
        "mpt",
        "refact",
        "baichuan_13b",
        "falcon_rw",
        "jais",
    ] {
        let golden = golden(name)?;
        let dir = checkpoint(name, None)?;
        for paged in [false, true] {
            let label = format!("{name} on Vulkan paged={paged}");
            let model = load_safetensors(dir.path(), Some(VULKAN), paged).await?;
            let checked = assert_matches_reference_logits(
                &label,
                &model,
                &golden.prompt,
                &golden.reference,
                VULKAN_TOL,
            )
            .await;
            failures.extend(checked.err().map(|e| format!("{label}: {e:#}")));
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// Prompts of different lengths together, each the golden one with some of its answer already given.
#[tokio::test]
async fn answers_the_same_in_a_batch() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let mut failures = Vec::new();
    for name in [
        "lfm3",
        "cohere",
        "cohere2",
        "cohere2_moe",
        "dots1",
        "dots3",
        "afmoe",
        "kolibri",
        "gpt2",
        "rugpt3xl",
        "gpt_neox",
        "gpt_neox_sequential",
        "jais",
        "bloom",
        "mpt",
        "mpt_learned",
        "refact",
        "falcon",
        "falcon_40b",
        "falcon_11b",
        "falcon_rw",
        "starcoder",
        "codeshell",
        "orion",
        "xverse",
        "iquest_coder",
        "kormo",
        "pangu",
        "solar_open",
        "stablelm",
        "stablelm_12b",
        "chatglm",
        "chatglm4",
        "maincoder",
        "grok",
        "baichuan",
        "baichuan_13b",
        "flint",
        "mellum",
        "aion",
        "relic",
        "laguna",
        "k2_horizon_moe",
        "k2_horizon_mova",
        "smallthinker",
        "grove_moe",
        "spark2_5",
        "maion_coder",
        "domyn_edge",
        "quark",
        "limite",
        "metis16",
        "minicpm5_moe",
        "hy3",
        "hy4",
        "hy4_flash",
        "step3p5",
        "mimo_v2_flash",
        "mimo_v2",
        "ling",
        "ling2",
        "sarvam",
        "sarvam_mla",
        "ling3",
        "ling3_flash",
    ] {
        let golden = golden(name)?;
        let dir = checkpoint(name, None)?;
        for device in devices() {
            for paged in [false, true] {
                let label = format!("{name} on {} paged={paged}", device.unwrap_or("cpu"));
                let tol = if device.is_some() { CUDA_TOL } else { CPU_TOL };
                let model = load_safetensors(dir.path(), device, paged).await?;
                failures.extend(batch_failures(&label, &model, &golden, tol).await);
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

async fn batch_failures(label: &str, model: &Model, golden: &Golden, tol: f32) -> Vec<String> {
    let (prompt, reference) = (&golden.prompt, &golden.reference);
    let rows = reference.logits.len() - reference.tokens.len();
    let answers = GIVEN_TOKENS.map(|given| {
        let (known, wanted) = reference.tokens.split_at(given);
        let prompt = [&prompt[..], known].concat();
        let logits = &reference.logits[rows + given..];
        async move { reference_decode_diff(label, model, &prompt, wanted, logits).await }
    });
    let diffs = futures::future::join_all(answers).await;
    let mut failures = Vec::new();
    for (given, diff) in GIVEN_TOKENS.iter().zip(diffs) {
        match diff {
            Ok(diff) if diff < tol => {}
            other => failures.push(format!("{label}, {given} given: {other:?}")),
        }
    }
    failures
}

/// Sinks at head sizes and value widths that Metal's fused kernels are not built for, alone and in a batch.
#[cfg(feature = "metal")]
#[tokio::test]
async fn sinks_on_metal() -> anyhow::Result<()> {
    let mut failures = Vec::new();
    for name in ["flint", "mimo_v2", "mimo_v2_flash", "mimo_v2_fp8"] {
        let golden = golden(name)?;
        let dir = checkpoint(name, None)?;
        for paged in [false, true] {
            let label = format!("{name} on Metal paged={paged}");
            let model = load_safetensors(dir.path(), Some("metal:0"), paged).await?;
            let (prompt, reference) = (&golden.prompt, &golden.reference);
            let alone =
                assert_matches_reference_logits(&label, &model, prompt, reference, CPU_TOL).await;
            failures.extend(alone.err().map(|e| format!("{label}: {e:#}")));
            failures.extend(batch_failures(&label, &model, &golden, CPU_TOL).await);
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// Zero units added to an expert until Q8_0's blocks fit its rows, which changes nothing it computes.
fn padded_units(name: &str, wide: Tensor) -> anyhow::Result<Tensor> {
    let units = match name.contains("ffn_down") {
        true => wide.rank() - 1,
        false => wide.rank() - 2,
    };
    let count = wide.dim(units)?;
    let missing = count.next_multiple_of(GgmlDType::Q8_0.block_size()) - count;
    Ok(wide.pad_with_zeros(units, 0, missing)?)
}

/// A copy of the fixture's GGUF with its experts in Q8_0, as only quantized ones run from host memory.
pub(crate) fn quantized_experts(name: &str, dir: &Path) -> anyhow::Result<()> {
    let mut file = std::fs::File::open(Path::new(FIXTURES).join(name).join(GGUF))?;
    let content = gguf_file::Content::read(&mut file)?;
    let mut tensors = Vec::new();
    for tensor in content.tensor_infos.keys() {
        let mut stored = content.tensor(&mut file, tensor, &Device::Cpu)?;
        let shared = tensor.ends_with("_shexp.weight");
        if (shared || tensor.ends_with("_exps.weight")) && stored.rank() >= 2 {
            let wide = padded_units(tensor, stored.dequantize(&Device::Cpu)?)?;
            let dtype = if shared {
                GgmlDType::F32
            } else {
                GgmlDType::Q8_0
            };
            stored = QTensor::quantize(&wide, dtype)?;
        }
        tensors.push((tensor.as_str(), stored));
    }
    let tensors: Vec<_> = tensors
        .iter()
        .map(|(name, stored)| (*name, stored))
        .collect();
    let mut metadata = content.metadata.clone();
    for (key, value) in &mut metadata {
        if key.ends_with(".expert_feed_forward_length")
            || key.ends_with(".expert_shared_feed_forward_length")
        {
            let units = value
                .to_u32()?
                .next_multiple_of(GgmlDType::Q8_0.block_size() as u32);
            *value = gguf_file::Value::U32(units);
        }
    }
    let metadata: Vec<_> = metadata
        .iter()
        .map(|(key, value)| (key.as_str(), value))
        .collect();
    gguf_file::write(
        &mut std::fs::File::create(dir.join(GGUF))?,
        &metadata,
        &tensors,
    )?;
    Ok(())
}

pub(super) async fn run_cases(cases: Vec<concurrent_cases::Case>) {
    // the default f16 cache rounds by more than CPU_TOL; set once before spawning tasks
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    concurrent_cases::run(cases).await;
}

macro_rules! published_concurrent_cases {
    ([$($case:ident: $mib:expr),+ $(,)?]) => {
        #[tokio::test(flavor = "multi_thread")]
        async fn concurrent_cases() {
            super::run_cases(vec![$(super::concurrent_cases::Case {
                name: stringify!($case),
                vram_mib: $mib,
                run: || Box::pin($case()),
            }),+])
            .await
        }
    };
}

mod classic;
mod deepseek_moe;
mod lfm3;
mod llama_like;
mod recent;
mod sweeps;

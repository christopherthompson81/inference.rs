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

#[path = "../support/tiny_drafter.rs"]
mod tiny_drafter;
#[path = "../support/traces.rs"]
mod traces;

#[cfg(feature = "vulkan")]
use crate::tiny_models::VULKAN;

pub(crate) const FIXTURES: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/published_tiny");
const TOKENIZER_FILES: [&str; 2] = ["tokenizer.json", "tokenizer_config.json"];
pub(crate) const GGUF: &str = "model.gguf";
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

/// Every draft of the trained MTP heads is taken, from both formats.
#[tokio::test]
async fn mtp_heads_draft_as_trained() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let mut failures = Vec::new();
    // llama.cpp's converter leaves Hy4's heads out
    let both = ["safetensors", "gguf"];
    for (name, formats) in [
        ("hy3", &both[..]),
        ("step3p5", &both),
        ("hy4", &both[..1]),
        ("dots3", &both),
        ("mellum", &both),
        ("mimo_v2", &both),
        ("mimo_v2_fp8", &both[..1]),
        ("ling3_flash", &both),
    ] {
        let mtp = golden(name)?.mtp.expect("the fixture has MTP heads");
        let drafts = Some(mtp.drafts);
        let dir = checkpoint(name, None)?;
        let gguf = Path::new(FIXTURES).join(name);
        // drafting needs paged attention, which a CUDA build has on the GPU only
        for device in devices().into_iter().flatten() {
            for format in formats {
                let model = match *format {
                    "gguf" => load_gguf_drafting(&gguf, Some(device), true, drafts).await,
                    _ => load_safetensors_drafting(dir.path(), Some(device), true, drafts).await,
                };
                let label = format!("{name} {format} on {device}");
                let answer = match model {
                    Ok(model) => drafted_answer(&model, &mtp).await,
                    Err(e) => Err(e),
                };
                match answer {
                    Ok((tokens, made, taken)) => {
                        eprintln!("{label}: {taken} of {made} drafts taken");
                        if tokens != mtp.tokens || made == 0 || taken < made {
                            failures.push(format!("{label}: {taken} of {made}, {tokens:?}"));
                        }
                    }
                    Err(e) => failures.push(format!("{label}: {e:#}")),
                }
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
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

/// Ling's KDA layers go back to the last row kept: whatever is refused, a drafted answer is the plain one, alone and in
/// a batch. The prompts are the one its MTP layer knows, one draft more than it learned at a time, and others.
async fn ling3_refused_drafts_on(device: Option<&str>) -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let golden = golden("ling3_flash")?;
    let mtp = golden.mtp.expect("the fixture has MTP heads");
    let steps = mtp.tokens.len();
    let prompts = [
        mtp.prompt.clone(),
        golden.prompt.clone(),
        mtp.prompt[1..].to_vec(),
        [&golden.prompt[..], &mtp.prompt[..]].concat(),
    ];
    let dir = checkpoint("ling3_flash", None)?;
    let gguf = Path::new(FIXTURES).join("ling3_flash");
    let tol = if device == Some("cuda:0") {
        CUDA_TOL
    } else {
        CPU_TOL
    };
    for format in ["safetensors", "gguf"] {
        let load = async |drafts: Option<usize>| match format {
            "gguf" => load_gguf_drafting(&gguf, device, true, drafts).await,
            _ => load_safetensors_drafting(dir.path(), device, true, drafts).await,
        };
        let plain = load(None).await?;
        let mut expected = Vec::new();
        for prompt in &prompts {
            expected.push(greedy_decode(&plain, prompt, steps).await?);
        }
        drop(plain);
        let known: Vec<u32> = expected[0].iter().map(|&(token, _)| token).collect();
        anyhow::ensure!(known == mtp.tokens, "{format}: {known:?}");

        let model = load(Some(mtp.drafts)).await?;
        let (tokens, made, taken) = drafted_answer(&model, &mtp).await?;
        anyhow::ensure!(
            tokens == mtp.tokens && made > 0 && taken == made,
            "{format}: {taken} of {made} drafts taken for {tokens:?}"
        );
        drop(model);

        let model = load(Some(mtp.drafts + 1)).await?;
        let mut refused = [0; 4];
        for (i, prompt) in prompts.iter().enumerate() {
            let before = draft_counts(&model)?;
            let answer = greedy_decode(&model, prompt, steps).await?;
            let after = draft_counts(&model)?;
            let (made, taken) = (after.0 - before.0, after.1 - before.1);
            eprintln!("{format} prompt {i}: {taken} of {made} drafts taken");
            refused[i] = made - taken;
            anyhow::ensure!(i > 0 || taken > 0, "{format}: no draft was taken");
            same_answer(&format!("{format} prompt {i}"), &answer, &expected[i], tol)?;
        }
        // the first prompt's answer is the one the layer learned
        anyhow::ensure!(
            refused[1..].iter().all(|&count| count > 0),
            "{format}: {refused:?}"
        );
        let together = prompts
            .iter()
            .map(|prompt| greedy_decode(&model, prompt, steps));
        let together = futures::future::try_join_all(together).await?;
        for (i, (answer, expected)) in std::iter::zip(&together, &expected).enumerate() {
            same_answer(
                &format!("{format} prompt {i} in a batch"),
                answer,
                expected,
                tol,
            )?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn ling3_answers_the_same_with_refused_drafts() -> anyhow::Result<()> {
    match paged_device() {
        Some(device) => ling3_refused_drafts_on(device).await,
        None => Ok(()),
    }
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn ling3_answers_the_same_with_refused_drafts_on_metal() -> anyhow::Result<()> {
    ling3_refused_drafts_on(Some("metal:0")).await
}

/// Ling 3.2's configs do not name the MTP layer their checkpoints have, and Ling-3.0-tiny-int4's names one it has not.
async fn ling3_mtp_by_the_checkpoint_on(device: Option<&str>) -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let mtp = golden("ling3_flash")?.mtp;
    let mtp = mtp.expect("the fixture has MTP heads");
    let unnamed = json!({"num_nextn_predict_layers": null});
    let dir = checkpoint("ling3_flash", Some(&unnamed))?;
    let model = load_safetensors_drafting(dir.path(), device, true, Some(mtp.drafts)).await?;
    let (tokens, made, taken) = drafted_answer(&model, &mtp).await?;
    anyhow::ensure!(tokens == mtp.tokens && made > 0 && taken == made);

    for (layers, said) in [(1, "eh_proj.weight is missing"), (0, "does not carry")] {
        let dir = checkpoint("ling3", Some(&json!({"num_nextn_predict_layers": layers})))?;
        let refusal = load_safetensors_drafting(dir.path(), device, true, Some(1)).await;
        let refusal = format!("{:#}", refusal.err().expect("there is no MTP layer"));
        anyhow::ensure!(refusal.contains(said), "{layers} layers: {refusal}");
        load_safetensors(dir.path(), device, true).await?;
    }
    Ok(())
}

#[tokio::test]
async fn ling3_mtp_goes_by_the_checkpoint() -> anyhow::Result<()> {
    match paged_device() {
        Some(device) => ling3_mtp_by_the_checkpoint_on(device).await,
        None => Ok(()),
    }
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn ling3_mtp_goes_by_the_checkpoint_on_metal() -> anyhow::Result<()> {
    ling3_mtp_by_the_checkpoint_on(Some("metal:0")).await
}

/// The files an ISQ load writes answer as that load did, their MTP heads, where there are any, drafting the same.
#[tokio::test]
async fn uqff_reloads_with_its_heads() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    for name in [
        "hy3",
        "step3p5",
        "hy4",
        "dots3",
        "mellum",
        "mimo_v2",
        "mimo_v2_fp8",
        "ling3_flash",
        "lfm3",
    ] {
        let golden = golden(name)?;
        let mtp = golden.mtp.as_ref();
        let checkpoint = checkpoint(name, None)?;
        for device in devices() {
            let drafting = device.and(mtp);
            let drafts = drafting.map(|mtp| mtp.drafts);
            let written = tempfile::tempdir()?;
            let builder = TextModelBuilder::new(checkpoint.path().to_string_lossy())
                .with_isq(IsqType::Q8_0)
                .write_uqff(written.path().join(UQFF_FILE));
            let model: anyhow::Result<Model> = load!(builder, device, device.is_some(), drafts);
            let model = model?;
            let scored = prompt_logits(&model, &golden.prompt).await?;
            let answer = match drafting {
                Some(mtp) => Some(drafted_answer(&model, mtp).await?),
                None => None,
            };
            drop(model);

            for entry in std::fs::read_dir(checkpoint.path())? {
                let path = entry?.path();
                if path.extension().is_none_or(|ext| ext != "safetensors") {
                    std::fs::copy(&path, written.path().join(path.file_name().unwrap()))?;
                }
            }
            let files = traces::uqff_files(written.path())?;
            let builder = TextModelBuilder::new(written.path().to_string_lossy())
                .from_uqff(files[..1].to_vec());
            let model: anyhow::Result<Model> = load!(builder, device, device.is_some(), drafts);
            let model = model?;
            let worst = max_abs_diff(&scored, &prompt_logits(&model, &golden.prompt).await?);
            let label = format!("{name} on {}", device.unwrap_or("cpu"));
            anyhow::ensure!(worst < CPU_TOL, "{label}: off by {worst:.3e}");
            if let (Some((answer, ..)), Some(mtp)) = (answer, drafting) {
                let (reloaded, made, taken) = drafted_answer(&model, mtp).await?;
                anyhow::ensure!(answer == reloaded, "{label}: {reloaded:?} for {answer:?}");
                // the heads know this one answer
                let known = answer == mtp.tokens;
                anyhow::ensure!(
                    made > 0 && (taken == made || !known),
                    "{label}: {taken} of {made} drafts taken"
                );
            }
        }
    }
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
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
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

#[tokio::test]
async fn maple() -> anyhow::Result<()> {
    check_published(Published {
        name: "maple",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"partial_rotary_factor": 1.0}),
            json!({"sliding_window": 9}),
            json!({"layer_types": vec!["sliding_attention"; 4]}),
            json!({"swiglu_limit": 1e3}),
        ],
    })
    .await
}

#[tokio::test]
async fn arcee() -> anyhow::Result<()> {
    check_published(Published {
        name: "arcee",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_scaling": null})],
    })
    .await
}

#[tokio::test]
async fn cohere() -> anyhow::Result<()> {
    check_published(Published {
        name: "cohere",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({QK_ROPE_LAYOUT_CONFIG_KEY: "half_split"}),
            json!({"rope_theta": 10_000}),
            json!({"logit_scale": 1.0}),
        ],
    })
    .await
}

// q and k norms with weights for each head
#[tokio::test]
async fn cohere_plus() -> anyhow::Result<()> {
    check_published(Published {
        name: "cohere_plus",
        paged: true,
        gguf_alone: true,
        wrong: vec![json!({"use_qk_norm": false})],
    })
    .await
}

#[tokio::test]
async fn cohere2() -> anyhow::Result<()> {
    check_published(Published {
        name: "cohere2",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"sliding_window": 9}),
            json!({"sliding_window_pattern": 3}),
            json!({"layer_types": vec!["sliding_attention"; 4]}),
        ],
    })
    .await
}

#[tokio::test]
async fn cohere2_moe() -> anyhow::Result<()> {
    check_published(Published {
        name: "cohere2_moe",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"rms_norm_eps": null}),
            json!({"expert_selection_fn": "softmax"}),
            json!({"norm_topk_prob": true}),
            json!({"prefix_dense_sliding_window_pattern": 2}),
            json!({"layer_types": vec!["full_attention"; 5]}),
        ],
    })
    .await
}

#[tokio::test]
async fn dots1() -> anyhow::Result<()> {
    check_published(Published {
        name: "dots1",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"rope_theta": 10000.0}),
            json!({"norm_topk_prob": false}),
            json!({"routed_scaling_factor": 1.0}),
            json!({"num_experts_per_tok": 3}),
        ],
    })
    .await
}

#[tokio::test]
async fn dots3() -> anyhow::Result<()> {
    check_published(Published {
        name: "dots3",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"apply_mla_qkv_lora_rescale": false}),
            json!({"swa_rope_theta": 80_000_000.0}),
            json!({"rope_theta": 50_000.0}),
            json!({"sliding_window_size": 24}),
            json!({"index_topk": 24}),
            json!({"norm_topk_prob": false}),
        ],
    })
    .await
}

#[tokio::test]
async fn lfm3() -> anyhow::Result<()> {
    let rope = |full: Value, sliding: Value| json!({"rope_parameters": {"full_attention": full, "sliding_attention": sliding}});
    let full = json!({"partial_rotary_factor": 0.5, "rope_theta": 100.0});
    let sliding = json!({"rope_theta": 10_000.0});
    let types = |sliding: &str, full: &str| json!({"layer_types": ["conv", sliding, full, "conv", sliding]});
    check_published(Published {
        name: "lfm3",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"sliding_window": 9}),
            json!({"use_sandwich_norm": false}),
            types("full_attention", "full_attention"),
            types("sliding_attention", "sliding_attention"),
            rope(json!({"rope_theta": 100.0}), sliding.clone()),
            rope(full.clone(), full.clone()),
            rope(
                json!({"partial_rotary_factor": 0.5, "rope_theta": 10_000.0}),
                sliding,
            ),
        ],
    })
    .await
}

#[derive(serde::Deserialize)]
struct BothWays {
    rows: Vec<usize>,
    logits: Vec<Vec<f32>>,
}

const D1_YES: usize = 267;
const D1_NO: usize = 268;
const D1_COLON_BREAK: usize = 269;
// the same in the LFM3-VL fixture
const VL_YES: usize = 269;
const VL_NO: usize = 270;
const VL_COLON_BREAK: usize = 271;
const MMPROJ: &str = "mmproj.gguf";

/// `source` written to `path` with its metadata and tensors edited.
fn edited_gguf(
    source: &Path,
    path: &Path,
    edit: impl FnOnce(
        &mut HashMap<String, GgufValue>,
        &mut HashMap<String, QTensor>,
    ) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let mut file = std::fs::File::open(source)?;
    let content = gguf_file::Content::read(&mut file)?;
    let mut metadata: HashMap<_, _> = content.metadata.clone().into_iter().collect();
    let mut tensors = content
        .tensor_infos
        .keys()
        .map(|name| {
            let tensor = content.tensor(&mut file, name, &Device::Cpu)?;
            Ok((name.clone(), tensor))
        })
        .collect::<anyhow::Result<HashMap<_, _>>>()?;
    edit(&mut metadata, &mut tensors)?;
    let metadata: Vec<_> = metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let tensors: Vec<_> = tensors.iter().map(|(name, t)| (name.as_str(), t)).collect();
    gguf_file::write(&mut std::fs::File::create(path)?, &metadata, &tensors)?;
    Ok(())
}

/// The tiny LFM3 GGUF with its metadata edited.
fn lfm3_gguf(
    edit: impl FnOnce(&mut HashMap<String, GgufValue>),
) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let source = Path::new(FIXTURES).join("lfm3").join(GGUF);
    edited_gguf(&source, &dir.path().join(GGUF), |metadata, _| {
        edit(metadata);
        Ok(())
    })?;
    Ok(dir)
}

/// The tiny LFM3 GGUF as a d1 decision model with `calibration`, over a vocabulary with the tokens its answers need.
fn lfm3_d1_gguf(calibration: &[(&str, &[f32])]) -> anyhow::Result<tempfile::TempDir> {
    // ids the fixture's vocabulary leaves for these
    const TOKENS: [(usize, &str); 7] = [
        (3, "<|im_start|>"),
        (4, "<|im_end|>"),
        (266, "ye"),
        (D1_YES, "yes"),
        (D1_NO, "no"),
        (D1_COLON_BREAK, ":\u{10a}"),
        (270, "[PAD270]"),
    ];
    lfm3_gguf(|metadata| as_d1(metadata, calibration, &TOKENS))
}

/// Makes a tiny LFM3's metadata that of a d1 decision model, with `tokens` at their ids.
fn as_d1(
    metadata: &mut HashMap<String, GgufValue>,
    calibration: &[(&str, &[f32])],
    tokens: &[(usize, &str)],
) {
    // an ordinary token's type
    const NORMAL: GgufValue = GgufValue::I32(1);
    let template = "<|im_start|>user\n{% for image in images %}{{ image }}{% endfor %}\
                    {% if state is not none %}{{ state if state is string else state | tojson(indent=2) }}\n{% endif %}\
                    {{ instructions }}\
                    \n\nyes or no?<|im_end|>\n<|im_start|>assistant\n!";
    let text = |s: &str| GgufValue::String(s.into());
    metadata.insert("lfm3.attention.causal".into(), GgufValue::Bool(false));
    metadata.insert("lfm3.decision.type".into(), text("lfm3-d1"));
    metadata.insert("tokenizer.chat_template.systemone".into(), text(template));
    for (name, knots) in calibration {
        metadata.insert(
            format!("lfm3.decision.calibration.{name}"),
            GgufValue::Array(knots.iter().copied().map(GgufValue::F32).collect()),
        );
    }
    let mut set = |key: &str, edit: &dyn Fn(&mut Vec<GgufValue>)| {
        let Some(GgufValue::Array(values)) = metadata.get_mut(key) else {
            panic!("{key} is a list");
        };
        edit(values);
    };
    set("tokenizer.ggml.tokens", &|own| {
        for &(id, token) in tokens {
            own[id] = text(token);
        }
    });
    set("tokenizer.ggml.token_type", &|types| {
        for (id, _) in tokens
            .iter()
            .filter(|(_, token)| !token.starts_with(['<', '[']))
        {
            types[*id] = NORMAL;
        }
    });
    set("tokenizer.ggml.merges", &|merges| {
        *merges = ["y e", "ye s", "n o", ": \u{10a}"].map(text).into();
    });
}

/// A `multiple` choice asks about each option in one prompt, and its probability is read where the option's line of
/// the answer ends, also where the colon and the line break are one token.
#[tokio::test]
async fn lfm3_d1_reads_each_option_of_a_multiple_choice() -> anyhow::Result<()> {
    const TOLERANCE: f64 = 1e-3;
    const OPTIONS: [&str; 3] = ["late", "torn", "wet"];
    const MAP: [f32; 4] = [0.0, 0.2, 1.0, 0.7];
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let gguf = lfm3_d1_gguf(&[("multiple", &MAP)])?;
    let request = json!({"state": "a box", "questions": {"marks": {
        "type": "choice", "multiple": true, "instructions": "which?",
        "criteria": {"late": "came late", "torn": null, "wet": ""},
    }}});
    let prompt = "<|im_start|>user\na box\nwhich?\n\nOptions:\n\"late\": came late\n\"torn\": torn\n\"wet\": wet\
                  \n\nReply with yes or no for each option.<|im_end|>\n<|im_start|>assistant\n!\
                  \"late\":\n\"torn\":\n\"wet\":";
    for device in devices() {
        for paged in [false, true] {
            let model = load_gguf(gguf.path(), device, paged).await?;
            let ids = token_ids(&model, prompt).await?;
            let logits = prompt_logits(&model, &ids).await?;
            let vocab = logits.len() / ids.len();
            let quote = ids[ids.len() - 2];
            let joined = ids
                .iter()
                .filter(|&&id| id as usize == D1_COLON_BREAK)
                .count();
            assert_eq!(joined, 3, "`:` and a line break are one token: {ids:?}");
            // the answer's lines are its last three closing quotes, each with its colon after it
            let mut ends: Vec<_> = (1..ids.len())
                .rev()
                .filter(|&i| {
                    ids[i - 1] == quote && (ids[i] as usize == D1_COLON_BREAK || i + 1 == ids.len())
                })
                .take(OPTIONS.len())
                .collect();
            ends.reverse();
            let want = ends.iter().map(|end| {
                let row = &logits[end * vocab..][..vocab];
                let holds = 1.0 / (1.0 + f64::from(row[D1_NO] - row[D1_YES]).exp());
                f64::from(MAP[1]) + holds * f64::from(MAP[3] - MAP[1])
            });
            let want: Vec<_> = want.collect();
            let response = model
                .decide(serde_json::from_value(request.clone())?)
                .await?;
            assert_eq!(response.usage.input_tokens as usize, ids.len());
            let DecisionAnswer::Choices {
                choices,
                probabilities,
            } = &response.answers["marks"]
            else {
                panic!("{:?}", response.answers["marks"]);
            };
            assert!(probabilities.keys().eq(OPTIONS), "{probabilities:?}");
            for (got, want) in probabilities.values().zip(&want) {
                assert!(
                    (got - want).abs() < TOLERANCE,
                    "{device:?} paged={paged}: {probabilities:?} vs {want:?}"
                );
            }
            let spread = want.iter().any(|p| (p - want[0]).abs() > 10.0 * TOLERANCE);
            assert!(spread, "the options' rows read alike: {want:?}");
            let held = probabilities.iter().filter(|(_, p)| **p >= 0.5);
            assert!(held.map(|(key, _)| key).eq(choices), "{choices:?}");
        }
    }
    Ok(())
}

async fn token_ids(model: &Model, text: &str) -> anyhow::Result<Vec<u32>> {
    let request = TokenizeRequest {
        model: None,
        text: text.into(),
        add_special_tokens: false,
    };
    Ok(model.tokenize(request).await?.tokens)
}

/// A `number` with a `range` is the median over its values' own tokens at the prompt's end, under its calibration.
#[tokio::test]
async fn lfm3_d1_estimates_a_number_in_its_range() -> anyhow::Result<()> {
    // half of the answers are under the model's 0.8 quantile
    const MAP: [f32; 6] = [0.0, 0.0, 0.8, 0.5, 1.0, 1.0];
    const ASKED: [&str; 4] = ["how many?", "how late?", "how old?", "what?"];
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let gguf = lfm3_d1_gguf(&[("estimate", &MAP)])?;
    for device in devices() {
        for paged in [false, true] {
            let model = load_gguf(gguf.path(), device, paged).await?;
            let mut seen = Vec::new();
            for asked in ASKED {
                let prompt = format!(
                    "<|im_start|>user\na box\n{asked}\n\nEstimate from 0 to 9 days, in steps of 1. Reply with the number \
                     only.<|im_end|>\n<|im_start|>assistant\n!"
                );
                let ids = token_ids(&model, &prompt).await?;
                let logits = prompt_logits(&model, &ids).await?;
                let row = &logits[logits.len() / ids.len() * (ids.len() - 1)..];
                let mut mass = Vec::new();
                for value in 0..10 {
                    let token = token_ids(&model, &value.to_string()).await?;
                    mass.push(f64::from(row[token[0] as usize]).exp());
                }
                let total = mass.iter().sum::<f64>();
                // where the map takes 0.1, 0.5 and 0.9 from
                let want = [0.16, 0.8, 0.96].map(|share| {
                    let reached = |n: &usize| mass[..*n].iter().sum::<f64>() / total >= share;
                    ((1..=10).find(reached).unwrap() - 1) as f64
                });
                let response = model
                    .decide(serde_json::from_value(
                        json!({"state": "a box", "questions": {"n": {
                            "type": "number", "instructions": asked, "range": [0, 9], "step": 1, "unit": "days",
                        }}}),
                    )?)
                    .await?;
                assert_eq!(response.usage.input_tokens as usize, ids.len());
                let DecisionAnswer::Estimate {
                    number,
                    interval,
                    unit,
                } = &response.answers["n"]
                else {
                    panic!("{:?}", response.answers["n"]);
                };
                assert_eq!(
                    [interval[0], *number, interval[1]],
                    want,
                    "{device:?} paged={paged}: {asked} {mass:?}"
                );
                assert_eq!(unit.as_deref(), Some("days"));
                seen.push(want);
            }
            let varied = seen.iter().any(|want| *want != seen[0]);
            assert!(varied, "the questions read alike: {seen:?}");
        }
    }
    Ok(())
}

/// The options of a request change what is made of a question's probabilities, which stay as they are.
#[tokio::test]
async fn lfm3_d1_reads_scores_and_choices_as_the_request_asks() -> anyhow::Result<()> {
    const ASKED: [&str; 5] = ["who?", "which?", "by what?", "a or b?", "from where?"];
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let gguf = lfm3_d1_gguf(&[])?;
    let Some(&device) = devices().first() else {
        return Ok(());
    };
    let model = load_gguf(gguf.path(), device, false).await?;
    let read = async |asked: &str, options: Value| {
        let mut request = json!({"state": "a box", "questions": {
            "level": {"type": "score", "instructions": "how late?", "criteria": ["a", "b", "c", "d"]},
            "carrier": {"type": "choice", "instructions": asked, "criteria": {
                "z": "I don't know", "x": null, "y": null,
            }},
        }});
        let options = options.as_object().cloned().unwrap_or_default();
        request.as_object_mut().unwrap().extend(options);
        let answers = model.decide(serde_json::from_value(request)?).await?;
        let DecisionAnswer::Score {
            score,
            probabilities: levels,
            ..
        } = &answers.answers["level"]
        else {
            panic!("{answers:?}");
        };
        let DecisionAnswer::Choice {
            choice,
            confidence,
            probabilities,
        } = &answers.answers["carrier"]
        else {
            panic!("{answers:?}");
        };
        assert_eq!(*confidence, probabilities[choice]);
        let levels = levels.values().copied().collect::<Vec<_>>();
        let known = probabilities["x"].max(probabilities["y"]);
        anyhow::Ok((
            *score,
            levels,
            choice.clone(),
            known / (1.0 - probabilities["z"]),
        ))
    };
    let (median, levels, ..) = read(ASKED[0], json!({})).await?;
    let mean = levels.iter().enumerate().map(|(i, p)| i as f64 * p);
    let mean = mean.sum::<f64>();
    let most = (0..levels.len()).max_by(|&a, &b| levels[a].total_cmp(&levels[b]));
    let half = |level: &usize| levels[..=*level].iter().sum::<f64>() >= 0.5;
    assert_eq!(Some(median), (0..levels.len()).find(half).map(|i| i as f64));
    let (got, same, ..) = read(ASKED[0], json!({"score_readout": "mean"})).await?;
    assert_eq!(same, levels);
    assert!(
        (got - mean).abs() < 1e-9 && (mean - median).abs() > 1e-3,
        "{got} {mean}"
    );
    let (got, ..) = read(ASKED[0], json!({"score_readout": "argmax"})).await?;
    assert_eq!(Some(got), most.map(|i| i as f64));

    let mut chosen = 0;
    for asked in ASKED {
        let (_, _, choice, share) = read(asked, json!({})).await?;
        if choice == "z" {
            continue;
        }
        chosen += 1;
        let (_, _, below, _) = read(asked, json!({"abstain_below": share + 0.01})).await?;
        let (_, _, above, _) = read(asked, json!({"abstain_below": share - 0.01})).await?;
        assert_eq!((below.as_str(), &above), ("z", &choice), "{asked}");
    }
    assert!(chosen > 0, "it never knows, which tests nothing");
    Ok(())
}

/// The questions of a set share one prompt, after one state: each is hidden from the others in full attention, which
/// no longer gives the answers of the same prompt read whole, nor those of each question alone.
#[tokio::test]
async fn lfm3_d1_reads_a_set_of_questions_in_one_prompt() -> anyhow::Result<()> {
    const TOLERANCE: f64 = 2e-3;
    const TEMPLATE: &str = "tokenizer.chat_template.systemone";
    const ASK: &str = "\n\nyes or no?<|im_end|>\n<|im_start|>assistant\n!";
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let plain = lfm3_d1_gguf(&[])?;
    let gguf = tempfile::tempdir()?;
    edited_gguf(
        &plain.path().join(GGUF),
        &gguf.path().join(GGUF),
        |metadata, _| {
            let GgufValue::String(template) = &metadata[TEMPLATE] else {
                panic!("the template is text");
            };
            let template = template.replace("\n{% endif %}", "\nQUESTION:\n{% endif %}");
            metadata.insert(TEMPLATE.into(), GgufValue::String(template));
            Ok(())
        },
    )?;
    let questions = json!({
        "a": {"type": "noul", "instructions": "late?"},
        "b": {"type": "noul", "instructions": "is it torn?"},
        "c": {"type": "text", "instructions": "what?"},
        "d": {"type": "noul", "instructions": "wet?"},
    });
    let mut seen: Vec<Vec<f64>> = Vec::new();
    for device in devices() {
        for paged in [false, true] {
            let model = load_gguf(gguf.path(), device, paged).await?;
            let read = async |questions: &Value, size: Option<usize>| {
                let mut request = json!({"state": "a box", "questions": questions});
                if let Some(size) = size {
                    request["set_size"] = json!(size);
                }
                let response = model.decide(serde_json::from_value(request)?).await?;
                let values = response.answers.values().map(|answer| match answer {
                    DecisionAnswer::Noul { noul } => *noul,
                    DecisionAnswer::Text { found, .. } => *found,
                    other => panic!("{other:?}"),
                });
                anyhow::Ok((
                    values.collect::<Vec<_>>(),
                    response.usage.input_tokens as usize,
                ))
            };
            let far = |a: &[f64], b: &[f64]| {
                let apart = a.iter().zip(b).map(|(a, b)| (a - b).abs());
                apart.fold(0.0, f64::max)
            };
            let asked = format!("{device:?} paged={paged}");
            let (alone, alone_tokens) = read(&questions, None).await?;
            assert_eq!(read(&questions, Some(1)).await?.1, alone_tokens);
            let (set, set_tokens) = read(&questions, Some(4)).await?;
            assert!(set_tokens < alone_tokens, "{asked}");
            assert!(
                far(&alone, &set) > 5.0 * TOLERANCE,
                "{asked}: {alone:?} {set:?}"
            );

            // the second set starts over from the state
            let (pairs, _) = read(&questions, Some(2)).await?;
            let last = json!({"c": questions["c"], "d": questions["d"]});
            let (last, _) = read(&last, Some(2)).await?;
            assert!(
                far(&pairs[2..], &last) < TOLERANCE,
                "{asked}: {pairs:?} {last:?}"
            );

            let nouls = json!({"a": questions["a"], "b": questions["b"]});
            let (two, tokens) = read(&nouls, Some(2)).await?;
            let first = format!("<|im_start|>user\na box\nQUESTION:\nlate?{ASK}");
            let ids = token_ids(&model, &format!("{first}QUESTION:\nis it torn?{ASK}")).await?;
            assert_eq!(tokens, ids.len(), "{asked}");
            let logits = prompt_logits(&model, &ids).await?;
            let vocab = logits.len() / ids.len();
            let whole = [token_ids(&model, &first).await?.len(), ids.len()].map(|end| {
                let row = &logits[(end - 1) * vocab..][..vocab];
                1.0 / (1.0 + f64::from(row[D1_NO] - row[D1_YES]).exp())
            });
            assert!(
                far(&two, &whole) > 5.0 * TOLERANCE,
                "{asked}: {two:?} {whole:?}"
            );
            seen.push(set);
        }
    }
    for set in &seen {
        let same = set.iter().zip(&seen[0]);
        assert!(
            same.clone().all(|(a, b)| (a - b).abs() < 10.0 * TOLERANCE),
            "{seen:?}"
        );
    }
    Ok(())
}

/// A value read from the state runs between the tokens that the hidden rows of `start:` and `end:` score highest, and
/// the first row stands for no answer. The head writes the hidden states out, so the test scores the rows itself.
#[tokio::test]
async fn lfm3_d1_reads_a_value_from_the_state() -> anyhow::Result<()> {
    const TOLERANCE: f64 = 1e-3;
    const MAP: [f32; 4] = [0.0, 0.1, 1.0, 0.9];
    const HEAD: &str = "<|im_start|>user\n";
    const EMBEDDINGS: &str = "token_embd.weight";
    const FOUND: [&str; 3] = ["found:text", "found:number", "found:date"];
    // each kind and the most tokens it runs over
    const KINDS: [(&str, usize); 3] = [("text", 512), ("number", 32), ("date", 32)];
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let tied = lfm3_d1_gguf(&FOUND.map(|name| (name, &MAP[..])))?;
    let gguf = tempfile::tempdir()?;
    edited_gguf(
        &tied.path().join(GGUF),
        &gguf.path().join(GGUF),
        |_, tensors| {
            let (vocab, width) = tensors[EMBEDDINGS].shape().dims2()?;
            let mut head = vec![0f32; vocab * width];
            (0..width).for_each(|i| head[i * width + i] = 1.0);
            let head = Tensor::from_vec(head, (vocab, width), &Device::Cpu)?;
            let head = QTensor::quantize(&head, GgmlDType::F32)?;
            tensors.insert("output.weight".into(), head);
            Ok(())
        },
    )?;
    let width = {
        let mut file = std::fs::File::open(gguf.path().join(GGUF))?;
        let content = gguf_file::Content::read(&mut file)?;
        content.tensor_infos["output.weight"].shape.dims2()?.1
    };
    let states = [
        json!("late by 12 days, paid 120 on 13/04/2026"),
        json!("a  b 7"),
        json!({"size": 4, "tag": "x\\y 5"}),
    ];
    for device in devices() {
        for paged in [false, true] {
            let model = load_gguf(gguf.path(), device, paged).await?;
            let mut lengths = Vec::new();
            for state in &states {
                let written = match state.as_str() {
                    Some(text) => text.to_string(),
                    None => serde_json::to_string_pretty(state)?,
                };
                let first = token_ids(&model, HEAD).await?.len();
                for (kind, most) in KINDS {
                    let prompt = format!(
                        "{HEAD}{written}\nwhere?\n\nRead the {kind} from the state, or nothing if it is absent.\
                         <|im_end|>\n<|im_start|>assistant\n!start:\nend:"
                    );
                    let ids = token_ids(&model, &prompt).await?;
                    let hidden = prompt_logits(&model, &ids).await?;
                    let vocab = hidden.len() / ids.len();
                    let row = |i: usize| &hidden[i * vocab..][..width];
                    // each character is a token of its own
                    let shown = written
                        .char_indices()
                        .filter(|(_, c)| *c != ' ' && *c != '\n');
                    let places = shown.map(|(at, _)| at).collect::<Vec<_>>();
                    let slot = |slot: usize| {
                        let score = |i: usize| {
                            let dot = row(slot).iter().zip(row(i)).map(|(a, b)| f64::from(a * b));
                            dot.sum::<f64>() / (width as f64).sqrt()
                        };
                        let rows = std::iter::once(0).chain(places.iter().map(|at| first + at));
                        let scores = rows.map(score).collect::<Vec<_>>();
                        let total = scores.iter().map(|z| z.exp()).sum::<f64>().ln();
                        scores.iter().map(|z| z - total).collect::<Vec<_>>()
                    };
                    let starts_at = ids.iter().rposition(|&id| id as usize == D1_COLON_BREAK);
                    let (starts, ends) = (slot(starts_at.unwrap()), slot(ids.len() - 1));
                    let want_found =
                        f64::from(MAP[1]) + (1.0 - starts[0].exp()) * f64::from(MAP[3] - MAP[1]);
                    let mut best = (f64::NEG_INFINITY, 0, 0);
                    for (s, start) in places.iter().enumerate() {
                        for (e, end) in places.iter().enumerate().skip(s) {
                            let score = starts[s + 1] + ends[e + 1];
                            if end - start < most && score > best.0 {
                                best = (score, *start, end + 1);
                            }
                        }
                    }
                    let response = model
                        .decide(serde_json::from_value(
                            json!({"state": state, "questions": {
                                "v": {"type": kind, "instructions": "where?"},
                            }}),
                        )?)
                        .await?;
                    assert_eq!(response.usage.input_tokens as usize, ids.len());
                    let (span, text, found) = match &response.answers["v"] {
                        DecisionAnswer::Text {
                            span, text, found, ..
                        }
                        | DecisionAnswer::Number {
                            span, text, found, ..
                        }
                        | DecisionAnswer::Date {
                            span, text, found, ..
                        } => (span, text, found),
                        other => panic!("{other:?}"),
                    };
                    let asked = format!("{device:?} paged={paged}: {kind} of {written:?}");
                    assert!(
                        (found - want_found).abs() < TOLERANCE,
                        "{asked}: {found} vs {want_found}"
                    );
                    assert!(
                        want_found >= 0.5,
                        "{asked}: nothing found, which tests no span"
                    );
                    let span = span.expect("a span");
                    if state.is_string() {
                        assert_eq!(span, [best.1, best.2], "{asked}");
                        assert_eq!(text.as_deref(), Some(&written[best.1..best.2]), "{asked}");
                    }
                    lengths.push(span[1] - span[0]);
                }
            }
            let varied = lengths.iter().any(|length| *length != lengths[0]);
            assert!(varied, "the answers all run alike: {lengths:?}");
        }
    }
    Ok(())
}

/// The tiny LFM3-VL as a d1 decision model whose tokenizer has the numbers to 999, and whose projector turns every patch
/// of a picture into the embedding of `patch`, if given, so a text of that token reads as the picture does.
fn lfm3_vl_d1(
    calibration: &[(&str, &[f32])],
    patch: Option<usize>,
) -> anyhow::Result<tempfile::TempDir> {
    const TOKENS: [(usize, &str); 4] = [
        (268, "ye"),
        (VL_YES, "yes"),
        (VL_NO, "no"),
        (VL_COLON_BREAK, ":\u{10a}"),
    ];
    // spreads the numbers' scores, so the edges are not all about the middle
    const NUMBER_STD: f32 = 0.5;
    const EMBEDDINGS: &str = "token_embd.weight";
    let source = Path::new(crate::small_vlm_tiny::FIXTURES).join("lfm3_vl");
    let dir = tempfile::tempdir()?;
    let text = |s: String| GgufValue::String(s);
    let mut picture = None;
    edited_gguf(
        &source.join(GGUF),
        &dir.path().join(GGUF),
        |metadata, tensors| {
            as_d1(metadata, calibration, &TOKENS);
            metadata.insert("lfm3.context_length".into(), GgufValue::U32(2048));
            let mut extend = |key: &str, more: Vec<GgufValue>| {
                let Some(GgufValue::Array(values)) = metadata.get_mut(key) else {
                    panic!("{key} is a list");
                };
                values.extend(more);
            };
            // 12 is in the fixture
            let numbers = || (10..1000u32).filter(|&n| n != 12);
            extend(
                "tokenizer.ggml.tokens",
                numbers().map(|n| text(n.to_string())).collect(),
            );
            let normal = numbers().map(|_| GgufValue::I32(1)).collect();
            extend("tokenizer.ggml.token_type", normal);
            let merges = (10..1000).flat_map(|n: u32| {
                let (head, tail) = (n / 10, n % 10);
                let first = n / 100;
                let two = (first > 0 && n / 10 % 10 > 0).then(|| format!("{first} {}", n % 100));
                [Some(format!("{head} {tail}")), two]
            });
            extend(
                "tokenizer.ggml.merges",
                merges.flatten().map(text).collect(),
            );
            let embeddings = tensors[EMBEDDINGS].dequantize(&Device::Cpu)?;
            let (_, width) = embeddings.dims2()?;
            picture = patch.map(|patch| embeddings.get(patch)).transpose()?;
            let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(7);
            let rows = crate::tiny_harness::rand_tensor(
                &mut rng,
                &[numbers().count(), width],
                NUMBER_STD,
            )?;
            let embeddings = Tensor::cat(&[&embeddings, &rows], 0)?;
            let embeddings = QTensor::quantize(&embeddings, GgmlDType::F32)?;
            tensors.insert(EMBEDDINGS.into(), embeddings);
            Ok(())
        },
    )?;
    let Some(picture) = picture else {
        std::fs::copy(source.join(MMPROJ), dir.path().join(MMPROJ))?;
        return Ok(dir);
    };
    edited_gguf(
        &source.join(MMPROJ),
        &dir.path().join(MMPROJ),
        |_, tensors| {
            let zeros = tensors["mm.2.weight"]
                .dequantize(&Device::Cpu)?
                .zeros_like()?;
            tensors.insert(
                "mm.2.weight".into(),
                QTensor::quantize(&zeros, GgmlDType::F32)?,
            );
            tensors.insert(
                "mm.2.bias".into(),
                QTensor::quantize(&picture, GgmlDType::F32)?,
            );
            Ok(())
        },
    )?;
    Ok(dir)
}

/// A `box` and `boxes` are read at the colons of their answer: yes or no, then a number for each edge.
#[tokio::test]
async fn lfm3_d1_places_boxes_in_a_picture() -> anyhow::Result<()> {
    const EDGE_TOLERANCE: f64 = 0.02;
    const FOUND_TOLERANCE: f64 = 5e-3;
    const MAP: [f32; 4] = [0.0, 0.6, 1.0, 0.9];
    const PATCH: usize = 127;
    const PATCHES: usize = 64;
    const MOST: usize = 2;
    let ask_box = "Presence is yes or no.";
    let ask_boxes = "Every one of them, 16 at most, in reading order (left edge, then top). Present k is yes when there are \
                     at least k.";
    let scale = "Each edge is a number from 0 to 999, in thousandths of the picture: top and bottom from its top edge, \
                 left and right from its left edge.";
    let reply_box =
        "Reply with yes or no at present, then one number at top, bottom, left and right.";
    let reply_boxes = "Reply with yes or no at each present, then its top, bottom, left and right.";
    let cases = [
        (
            json!({"type": "box", "instructions": "where?"}),
            ask_box,
            reply_box,
            "present:\ntop:\nbottom:\nleft:\nright:",
        ),
        // the last line break is one a third box would follow
        (
            json!({"type": "boxes", "instructions": "where?", "max": MOST}),
            ask_boxes,
            reply_boxes,
            "present 1:\ntop 1:\nbottom 1:\nleft 1:\nright 1:\npresent 2:\ntop 2:\nbottom 2:\nleft 2:\nright 2:\n",
        ),
    ];
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let dir = lfm3_vl_d1(&[("found:box", &MAP), ("found:boxes", &MAP)], Some(PATCH))?;
    let image = data_url((256, 256))?;
    for device in devices() {
        for paged in [false, true] {
            let model = load_gguf_pair(dir.path(), device, paged).await?;
            let case = format!("{device:?} paged={paged}");
            let patch = token_ids(&model, "x").await?;
            assert_eq!(patch, [PATCH as u32]);
            let mut numbers = Vec::new();
            for value in 0..1000 {
                let ids = token_ids(&model, &value.to_string()).await?;
                assert_eq!(ids.len(), 1, "{value} is one token");
                numbers.push(ids[0] as usize);
            }
            let colon = token_ids(&model, ":").await?[0];
            for (question, ask, reply, lines) in &cases {
                let picture = "x".repeat(PATCHES);
                let prompt = format!(
                    "<|im_start|>user\n<|vision_start|>{picture}<|vision_end|>a box\nwhere?\n\n{ask} {scale} {reply}\
                     <|im_end|>\n<|im_start|>assistant\n!{lines}"
                );
                let ids = token_ids(&model, &prompt).await?;
                let logits = prompt_logits(&model, &ids).await?;
                let vocab = logits.len() / ids.len();
                let slots = ids.iter().enumerate().rev();
                let slots =
                    slots.filter(|(_, id)| **id == colon || **id as usize == VL_COLON_BREAK);
                let mut slots: Vec<_> = slots.take(lines.matches(':').count()).collect();
                slots.reverse();
                let mut found = 1.0f64;
                let mut want = Vec::new();
                for block in slots.chunks(5) {
                    let row = |slot: usize| &logits[block[slot].0 * vocab..][..vocab];
                    let present = 1.0 / (1.0 + f64::from(row(0)[VL_NO] - row(0)[VL_YES]).exp());
                    found = found.min(f64::from(MAP[1]) + present * f64::from(MAP[3] - MAP[1]));
                    let median = |slot: usize| {
                        let mass: Vec<_> = numbers
                            .iter()
                            .map(|&n| f64::from(row(slot)[n]).exp())
                            .collect();
                        let half = mass.iter().sum::<f64>() / 2.0;
                        let mut sum = 0.0;
                        let reached = |p: &f64| {
                            sum += p;
                            sum >= half
                        };
                        mass.iter().position(reached).unwrap() as f64 / 1000.0
                    };
                    let side = |low: f64, high: f64| match low < high {
                        true => [low, high],
                        false => [(low + high - 0.001) / 2.0, (low + high + 0.001) / 2.0],
                    };
                    want.push((
                        found,
                        [side(median(1), median(2)), side(median(3), median(4))],
                    ));
                }
                want.sort_by(|(_, [a_top, a]), (_, [b_top, b])| {
                    (a[0], a_top[0]).partial_cmp(&(b[0], b_top[0])).unwrap()
                });
                let response = model
                    .decide(serde_json::from_value(json!({
                        "state": "a box", "files": [image], "questions": {"q": question},
                    }))?)
                    .await?;
                assert_eq!(response.usage.input_tokens as usize, ids.len(), "{case}");
                let got: Vec<_> = match &response.answers["q"] {
                    DecisionAnswer::Box { area, found, .. } => {
                        vec![(*found, area.expect("it is found"))]
                    }
                    DecisionAnswer::Boxes {
                        boxes,
                        count,
                        at_least,
                        presence,
                    } => {
                        assert_eq!((*count, *at_least, presence.len()), (MOST, true, MOST));
                        boxes.iter().map(|one| (one.found, one.area)).collect()
                    }
                    other => panic!("{other:?}"),
                };
                assert_eq!(got.len(), want.len());
                for ((found, area), (want_found, sides)) in got.iter().zip(&want) {
                    assert!(
                        (found - want_found).abs() < FOUND_TOLERANCE,
                        "{case}: {got:?} vs {want:?}"
                    );
                    let edges = [area.top, area.bottom, area.left, area.right];
                    for (edge, want) in edges.iter().zip(sides.as_flattened()) {
                        assert!(
                            (edge - want).abs() < EDGE_TOLERANCE,
                            "{case}: {got:?} vs {want:?}"
                        );
                    }
                }
                let edges = want.iter().flat_map(|(_, sides)| sides.as_flattened());
                let (low, high) = edges.fold((1.0f64, 0.0f64), |(low, high), &e| {
                    (low.min(e), high.max(e))
                });
                assert!(
                    high - low > 5.0 * EDGE_TOLERANCE,
                    "the edges read alike: {want:?}"
                );
            }
            let pictures =
                json!({"state": "a box", "files": [image, image], "questions": {"q": cases[0].0}});
            let error = model
                .decide(serde_json::from_value(pictures)?)
                .await
                .unwrap_err();
            assert!(error.to_string().contains("exactly one picture"), "{error}");
        }
    }
    Ok(())
}

/// The d1 GGUF pair in `gguf` as LiquidAI lays the model out in safetensors, its template left to the engine.
fn d1_directory(
    gguf: &Path,
    calibration: &Value,
    most_pixels: usize,
) -> anyhow::Result<tempfile::TempDir> {
    const WEIGHTS: &str = "model.safetensors";
    let source = Path::new(crate::small_vlm_tiny::FIXTURES).join("lfm3_vl");
    let dir = tempfile::tempdir()?;
    let write =
        |name: &str, value: &Value| std::fs::write(dir.path().join(name), value.to_string());
    let read = |name: &str| -> anyhow::Result<Value> {
        Ok(serde_json::from_str(&std::fs::read_to_string(
            source.join(name),
        )?)?)
    };
    for name in ["tokenizer_config.json", "processor_config.json"] {
        std::fs::copy(source.join(name), dir.path().join(name))?;
    }
    let mut file = std::fs::File::open(gguf.join(GGUF))?;
    let content = gguf_file::Content::read(&mut file)?;
    let embeddings = content.tensor(&mut file, "token_embd.weight", &Device::Cpu)?;
    let embeddings = embeddings.dequantize(&Device::Cpu)?;
    let vocab = embeddings.dim(0)?;
    let mut tensors = inference_tensor::safetensors::load(source.join(WEIGHTS), &Device::Cpu)?;
    tensors.insert(
        "model.language_model.embed_tokens.weight".into(),
        embeddings,
    );
    inference_tensor::safetensors::save(&tensors, dir.path().join(WEIGHTS))?;

    // splits texts as the GGUF's does, which the fixture's own does not
    let metadata = content.metadata.clone().into_iter().collect();
    inference_gguf::convert_gguf_metadata_to_hf_tokenizer(&metadata)?
        .tokenizer
        .save(dir.path().join("tokenizer.json"), false)
        .map_err(anyhow::Error::msg)?;

    let mut config = read("config.json")?;
    for (key, value) in [
        ("architectures", json!(["D1Model"])),
        ("d1_codes", json!(2)),
        ("d1_attention", json!("set")),
        ("d1_numbers", json!(true)),
        ("d1_set_size", json!(16)),
        ("d1_vision_max_pixels", json!(most_pixels)),
    ] {
        config[key] = value;
    }
    config["text_config"]["vocab_size"] = json!(vocab);
    config["text_config"]["max_position_embeddings"] = json!(2048);
    write("config.json", &config)?;
    write("calibration.json", calibration)?;
    Ok(dir)
}

/// A d1's safetensors directory, and the UQFF written from it, answer every type of question as its GGUF pair does.
#[tokio::test]
async fn lfm3_d1_answers_from_safetensors_as_from_its_gguf() -> anyhow::Result<()> {
    const TOLERANCE: f64 = 1e-4;
    const TEMPERATURE: f64 = 1.3;
    const TABLES: [&str; 9] = [
        "found:text",
        "found:number",
        "found:date",
        "found:box",
        "found:boxes",
        "box",
        "boxes",
        "estimate",
        "multiple",
    ];
    // the widest square of cells under it is 9 on a side
    const MOST_PIXELS: usize = 90_000;
    const CELL: u32 = 32;
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    // one table each, so a table read for another shows
    let knots = |i: usize| [[0.0, 0.01 * (i + 1) as f64], [1.0, 0.95 - 0.01 * i as f64]];
    let tables: serde_json::Map<_, _> = TABLES
        .iter()
        .enumerate()
        .map(|(i, name)| (name.to_string(), json!(knots(i))))
        .collect();
    let calibration = json!({"default": TEMPERATURE, "temperatures": {}, "tables": tables});
    let flat: Vec<(&str, Vec<f32>)> = TABLES
        .iter()
        .enumerate()
        .map(|(i, name)| {
            (
                *name,
                knots(i).as_flattened().iter().map(|&x| x as f32).collect(),
            )
        })
        .collect();
    let flat: Vec<_> = flat
        .iter()
        .map(|(name, knots)| (*name, &knots[..]))
        .collect();
    let tied = lfm3_vl_d1(&flat, None)?;
    let gguf = tempfile::tempdir()?;
    edited_gguf(
        &tied.path().join(GGUF),
        &gguf.path().join(GGUF),
        |metadata, _| {
            let template = inference_nn::decision::D1_LFM3_TEMPLATE.to_string();
            metadata.insert(
                "tokenizer.chat_template.systemone".into(),
                GgufValue::String(template),
            );
            for kind in ["noul", "choice", "score"] {
                metadata.insert(
                    format!("lfm3.decision.temperature.{kind}"),
                    GgufValue::F32(TEMPERATURE as f32),
                );
            }
            Ok(())
        },
    )?;
    edited_gguf(
        &tied.path().join(MMPROJ),
        &gguf.path().join(MMPROJ),
        |metadata, _| {
            let most = GgufValue::U32(MOST_PIXELS as u32);
            metadata.insert("clip.vision.image_input_max_pixels".into(), most);
            Ok(())
        },
    )?;
    let directory = d1_directory(gguf.path(), &calibration, MOST_PIXELS)?;

    let (small, large) = (
        data_url((8 * CELL, 8 * CELL))?,
        data_url((16 * CELL, 16 * CELL))?,
    );
    let boxes = json!({"where": {"type": "box", "instructions": "where?"}});
    let requests = [
        json!({"state": {"note": "12 jars, 2024-05-06"}, "questions": {
            "yes": {"type": "noul", "instructions": "ok?", "criteria": {"true": "fine", "false": "bad"}},
            "bare": {"type": "noul", "instructions": "ok?"},
            "which": {"type": "choice", "instructions": "which?", "criteria": {"late_one": null, "torn": "ripped"}},
            "marks": {"type": "choice", "multiple": true, "instructions": "which?", "criteria": {"late": "x", "wet": null}},
            "grade": {"type": "score", "instructions": "how good?", "criteria": ["bad", "fair", "good"]},
            "much": {"type": "number", "instructions": "how many?", "range": [0, 50]},
        }}),
        json!({"state": "12 jars, 2024-05-06", "questions": {
            "name": {"type": "text", "instructions": "what?"},
            "count": {"type": "number", "instructions": "how many?"},
            "day": {"type": "date", "instructions": "when?"},
        }}),
        json!({"state": "a box", "files": [small], "questions": boxes}),
        json!({"state": "a box", "files": [large], "questions": boxes}),
        json!({"state": "a box", "files": [large], "questions": {
            "all": {"type": "boxes", "instructions": "where?", "max": 2},
            "ok": {"type": "noul", "instructions": "ok?"},
        }}),
    ];
    let ask = async |model: &Model| -> anyhow::Result<Vec<Value>> {
        let mut answers = Vec::new();
        for request in &requests {
            let response = model
                .decide(serde_json::from_value(request.clone())?)
                .await?;
            answers.push(json!([response.usage.input_tokens, response.answers]));
        }
        Ok(answers)
    };
    let want = ask(&load_gguf_pair(gguf.path(), None, false).await?).await?;
    let tokens = |answer: &Value| answer[0].as_u64().unwrap();
    assert_eq!(tokens(&want[3]) - tokens(&want[2]), 9 * 9 - 8 * 8);

    let load = async |builder: MultimodalModelBuilder| -> anyhow::Result<Model> {
        load!(builder, None::<&str>, false, None::<usize>)
    };
    let checkpoint = || MultimodalModelBuilder::new(directory.path().to_string_lossy());
    assert_close(&ask(&load(checkpoint()).await?).await?, &want, TOLERANCE);

    let written = tempfile::tempdir()?;
    let builder = checkpoint()
        .with_isq(IsqType::Q8_0)
        .write_uqff(written.path().join(UQFF_FILE));
    let want = ask(&load(builder).await?).await?;
    let files = traces::uqff_files(written.path())?;
    let builder = MultimodalModelBuilder::new(written.path().to_string_lossy())
        .from_uqff(files[..1].to_vec());
    assert_close(&ask(&load(builder).await?).await?, &want, TOLERANCE);
    Ok(())
}

/// Two answers alike but for `tolerance` between their numbers.
fn assert_close(got: &[Value], want: &[Value], tolerance: f64) {
    fn close(got: &Value, want: &Value, tolerance: f64) -> bool {
        match (got, want) {
            (Value::Number(got), Value::Number(want)) => {
                (got.as_f64().unwrap() - want.as_f64().unwrap()).abs() <= tolerance
            }
            (Value::Array(got), Value::Array(want)) => {
                got.len() == want.len()
                    && got
                        .iter()
                        .zip(want)
                        .all(|(got, want)| close(got, want, tolerance))
            }
            (Value::Object(got), Value::Object(want)) => {
                got.keys().eq(want.keys())
                    && got
                        .values()
                        .zip(want.values())
                        .all(|(got, want)| close(got, want, tolerance))
            }
            _ => got == want,
        }
    }
    assert_eq!(got.len(), want.len());
    for (got, want) in got.iter().zip(want) {
        assert!(close(got, want, tolerance), "{got:#}\nfor\n{want:#}");
    }
}

fn data_url((width, height): (u32, u32)) -> anyhow::Result<String> {
    use base64::Engine as _;
    let mut png = std::io::Cursor::new(Vec::new());
    crate::small_vlm_tiny::picture((width, height)).write_to(&mut png, image::ImageFormat::Png)?;
    let encoded = base64::engine::general_purpose::STANDARD.encode(png.into_inner());
    Ok(format!("data:image/png;base64,{encoded}"))
}

/// The d1 decision models' reading: every row of the full attention sees the whole prompt, from either format, and a
/// causal reading is far off (scripts/lfm3_d1_tiny_reference.py).
#[tokio::test]
async fn lfm3_reads_a_prompt_both_ways() -> anyhow::Result<()> {
    const CPU_TOL: f32 = 1e-4;
    const CUDA_TOL: f32 = 5e-3;
    const VISIBLE: f32 = 0.5;
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let prompt = golden("lfm3")?.prompt;
    let expected = std::fs::read_to_string(format!("{FIXTURES}/lfm3/both_ways.json"))?;
    let expected: BothWays = serde_json::from_str(&expected)?;
    let gguf = lfm3_gguf(|metadata| {
        metadata.insert("lfm3.attention.causal".into(), GgufValue::Bool(false));
    })?;
    let off = async |model: Model| -> anyhow::Result<f32> {
        let logits = prompt_logits(&model, &prompt).await?;
        let vocab = expected.logits[0].len();
        let rows = expected.rows.iter().zip(&expected.logits);
        Ok(rows
            .map(|(row, expected)| max_abs_diff(&logits[row * vocab..][..vocab], expected))
            .fold(0.0, f32::max))
    };
    let two_way = checkpoint("lfm3", Some(&json!({"is_causal": false})))?;
    let causal = checkpoint("lfm3", None)?;
    for device in devices() {
        let tol = if device.is_some() { CUDA_TOL } else { CPU_TOL };
        for paged in [false, true] {
            for (format, model) in [
                (
                    "safetensors",
                    load_safetensors(two_way.path(), device, paged).await?,
                ),
                ("gguf", load_gguf(gguf.path(), device, paged).await?),
            ] {
                let off = off(model).await?;
                eprintln!("{format} {device:?} paged={paged}: {off}");
                assert!(off < tol, "{format} {device:?} paged={paged}: {off}");
            }
        }
        let off = off(load_safetensors(causal.path(), device, true).await?).await?;
        assert!(off > VISIBLE, "a causal reading is off by {off}");
    }
    Ok(())
}

#[tokio::test]
async fn lfm3_no_sandwich() -> anyhow::Result<()> {
    check_published(Published {
        name: "lfm3_no_sandwich",
        paged: true,
        gguf_alone: true,
        wrong: vec![json!({"sliding_window": 9})],
    })
    .await
}

#[tokio::test]
async fn plamo2() -> anyhow::Result<()> {
    check_published(Published {
        name: "plamo2",
        paged: true,
        gguf_alone: false,
        wrong: vec![
            adjacent_rope(),
            json!({"attention_window_size": 9}),
            json!({"full_attention_idx": null}),
            json!({"rope_local_theta": 1_000_000}),
            json!({"rope_theta": 10_000}),
        ],
    })
    .await
}

// a GGUF holds one RoPE base and no window, so it stands for the published models: no layer has a base of its own, and
// the ones with this base see 32K tokens
#[tokio::test]
async fn plamo2_gguf_alone_reads_as_the_published_models() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let published = json!({
        "attention_window_size": 32_768,
        "full_attention_idx": [],
        "rope_local_theta": 1_000_000,
    });
    let dir = checkpoint("plamo2", Some(&published))?;
    let alone = tempfile::tempdir()?;
    let gguf = Path::new(FIXTURES).join("plamo2").join(GGUF);
    std::fs::copy(gguf, alone.path().join(GGUF))?;
    let prompt = golden("plamo2")?.prompt;
    let expected =
        prompt_logits(&load_safetensors(dir.path(), None, false).await?, &prompt).await?;
    let read = prompt_logits(&load_gguf(alone.path(), None, false).await?, &prompt).await?;
    let off = max_abs_diff(&expected, &read);
    assert!(off < CPU_TOL, "off by {off:.1e}");
    Ok(())
}

// what goes into PLaMo 2's Mamba `out_proj` takes a block scale past f16, the type quantized activations keep it in
#[tokio::test]
async fn plamo2_quantized_at_load() -> anyhow::Result<()> {
    const STEPS: usize = 6;
    let golden = golden("plamo2")?;
    let dir = checkpoint("plamo2", None)?;
    for device in devices() {
        let mut builder = TextModelBuilder::new(dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_isq(IsqType::Q8_0);
        builder = match device {
            Some(device) => builder.with_device(device),
            None => builder.with_force_cpu(),
        };
        let request = json!({
            "model": "default", "prompt": golden.prompt, "max_tokens": STEPS, "temperature": 0.0, "ignore_eos": true,
        });
        let device = device.unwrap_or("cpu");
        // a step whose logits are not finite is an error
        let reply = builder
            .build()
            .await?
            .completion_json(request.to_string().as_bytes())
            .await
            .map_err(|error| anyhow::anyhow!("plamo2 as Q8_0 on {device}: {error}"))?;
        let reply: Value = serde_json::from_str(&reply)?;
        assert_eq!(
            reply["usage"]["completion_tokens"], STEPS,
            "{device}: {reply}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn plamo3() -> anyhow::Result<()> {
    check_published(Published {
        name: "plamo3",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_scaling_factor": 1.0}),
            json!({"rope_local_theta": 1_000_000}),
            json!({"window_size": 9}),
            json!({"sliding_window_pattern": 4}),
            json!({"scale_embedding": true}),
        ],
    })
    .await
}

#[tokio::test]
async fn apertus() -> anyhow::Result<()> {
    check_published(Published {
        name: "apertus",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_scaling": null}),
            json!({
                "xielu_alpha_p": [0.8, 0.8],
                "xielu_alpha_n": [0.8, 0.8],
                "xielu_beta": [0.5, 0.5],
                "xielu_eps": [-1e-6, -1e-6],
            }),
        ],
    })
    .await
}

#[tokio::test]
async fn nanbeige() -> anyhow::Result<()> {
    check_published(Published {
        name: "nanbeige",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"num_loops": 1}),
            json!({"skip_loop_final_norm": true}),
        ],
    })
    .await
}

#[tokio::test]
async fn jais2() -> anyhow::Result<()> {
    check_published(Published {
        name: "jais2",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_parameters": null})],
    })
    .await
}

#[tokio::test]
async fn jais() -> anyhow::Result<()> {
    check_published(Published {
        name: "jais",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"max_alibi_bias": 4.0}),
            json!({"alibi_scaling": {"type": "linear", "train_seq_len": 16}}),
            json!({"mup_scale_qk_dot_by_d": false}),
            json!({"mup_embeddings_scale": 1.0}),
            json!({"mup_width_scale": 1.0}),
        ],
    })
    .await
}

#[tokio::test]
async fn plamo() -> anyhow::Result<()> {
    check_published(Published {
        name: "plamo",
        paged: true,
        gguf_alone: true,
        // without `n_shared_head` the tiled heads are read as groups
        wrong: vec![
            adjacent_rope(),
            json!({"n_shared_head": null, "num_key_value_heads": 5}),
        ],
    })
    .await
}

#[tokio::test]
async fn beam() -> anyhow::Result<()> {
    check_published(Published {
        name: "beam",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"layer_types": vec!["sliding_attention"; 4]}),
            json!({"sliding_window": 9}),
            json!({"n_group": null}),
            json!({"topk_group": 3}),
            json!({"final_logit_softcapping": null}),
        ],
    })
    .await
}

#[tokio::test]
async fn chameleon() -> anyhow::Result<()> {
    check_published(Published {
        name: "chameleon",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"swin_norm": true}),
            json!({"vocabulary_map": {}}),
        ],
    })
    .await
}

#[tokio::test]
async fn chameleon_swin() -> anyhow::Result<()> {
    check_published(Published {
        name: "chameleon_swin",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"swin_norm": false})],
    })
    .await
}

#[tokio::test]
async fn internlm2() -> anyhow::Result<()> {
    check_published(Published {
        name: "internlm2",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_theta": 10_000})],
    })
    .await
}

#[tokio::test]
async fn internlm3() -> anyhow::Result<()> {
    check_published(Published {
        name: "internlm3",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_theta": 10_000})],
    })
    .await
}

#[tokio::test]
async fn minicpm() -> anyhow::Result<()> {
    check_published(Published {
        name: "minicpm",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_scaling": null}),
            json!({"scale_emb": 1}),
            json!({"scale_depth": 1}),
            json!({"dim_model_base": 1}),
        ],
    })
    .await
}

#[tokio::test]
async fn minicpm3() -> anyhow::Result<()> {
    check_published(Published {
        name: "minicpm3",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_scaling": null}),
            json!({"scale_emb": 1}),
            json!({"scale_depth": 1}),
            json!({"dim_model_base": 1}),
        ],
    })
    .await
}

#[tokio::test]
async fn afmoe() -> anyhow::Result<()> {
    check_published(Published {
        name: "afmoe",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"mup_enabled": false}),
            json!({"route_scale": 1.0}),
            json!({"route_norm": false}),
            json!({"score_func": "softmax"}),
            json!({"sliding_window": 9}),
            json!({"layer_types": vec!["sliding_attention"; 4]}),
            json!({"layer_types": null, "global_attn_every_n_layers": 2}),
        ],
    })
    .await
}

#[tokio::test]
async fn kolibri() -> anyhow::Result<()> {
    check_published(Published {
        name: "kolibri",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_theta": 10_000.0}),
            json!({"norm_topk_prob": true}),
            json!({"sliding_window": 9}),
            json!({"layer_types": vec!["sliding_attention"; 5]}),
        ],
    })
    .await
}

#[tokio::test]
async fn nemotron() -> anyhow::Result<()> {
    check_published(Published {
        name: "nemotron",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"partial_rotary_factor": 1.0}),
            json!({"norm_1p": false}),
            json!({"hidden_act": "silu"}),
        ],
    })
    .await
}

#[tokio::test]
async fn dbrx() -> anyhow::Result<()> {
    check_published(Published {
        name: "dbrx",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"attn_config": {"clip_qkv": 0.5, "kv_n_heads": 2, "rope_theta": 500000.0}}),
            json!({"attn_config": {"clip_qkv": 8.0, "kv_n_heads": 2, "rope_theta": 10000.0}}),
        ],
    })
    .await
}

#[tokio::test]
async fn arctic() -> anyhow::Result<()> {
    check_published(Published {
        name: "arctic",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"parallel_attn_mlp_res": false}),
            json!({"rope_theta": 500000.0}),
        ],
    })
    .await
}

#[tokio::test]
async fn talkie() -> anyhow::Result<()> {
    check_published(Published {
        name: "talkie",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"inverse_rope": false}),
            json!({"rope_theta": 10000.0}),
        ],
    })
    .await
}

#[tokio::test]
async fn openelm() -> anyhow::Result<()> {
    check_published(Published {
        name: "openelm",
        paged: false,
        gguf_alone: true,
        wrong: vec![
            json!({"rope_freq_constant": 1_000.0}),
            json!({"normalize_qk_projections": false}),
        ],
    })
    .await
}

#[tokio::test]
async fn deci() -> anyhow::Result<()> {
    check_published(Published {
        name: "deci",
        paged: false,
        gguf_alone: true,
        wrong: vec![json!({"rope_theta": 1_000.0})],
    })
    .await
}

#[tokio::test]
async fn plm() -> anyhow::Result<()> {
    check_published(Published {
        name: "plm",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"hidden_act": "silu"}),
            json!({"rope_theta": 10_000.0}),
        ],
    })
    .await
}

#[tokio::test]
async fn hrm_text() -> anyhow::Result<()> {
    check_published(Published {
        name: "hrm_text",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"embedding_scale": 1.0})],
    })
    .await
}

#[tokio::test]
async fn gpt2() -> anyhow::Result<()> {
    check_published(Published {
        name: "gpt2",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"scale_attn_weights": false}),
            json!({"activation_function": "relu"}),
            json!({"layer_norm_epsilon": 0.1}),
        ],
    })
    .await
}

/// GPT-2 under Llama's names, with a head of its own.
#[tokio::test]
async fn rugpt3xl() -> anyhow::Result<()> {
    check_published(Published {
        name: "rugpt3xl",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"tie_word_embeddings": true}),
            json!({"hidden_act": "relu"}),
        ],
    })
    .await
}

#[tokio::test]
async fn gpt_neox() -> anyhow::Result<()> {
    check_published(Published {
        name: "gpt_neox",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rotary_pct": 0.5}),
            json!({"rotary_emb_base": 500.0}),
            json!({"use_parallel_residual": false}),
        ],
    })
    .await
}

/// GPT-NeoX whose feed-forward reads what the attention left, as in the RedPajama models.
#[tokio::test]
async fn gpt_neox_sequential() -> anyhow::Result<()> {
    check_published(Published {
        name: "gpt_neox_sequential",
        paged: true,
        gguf_alone: true,
        wrong: vec![json!({"use_parallel_residual": true})],
    })
    .await
}

#[tokio::test]
async fn bloom() -> anyhow::Result<()> {
    check_published(Published {
        name: "bloom",
        paged: true,
        gguf_alone: true,
        wrong: vec![json!({"layer_norm_epsilon": 0.1})],
    })
    .await
}

/// The fixture's `attn_config` with some fields changed.
fn mpt_attention(name: &str, edit: Value) -> anyhow::Result<Value> {
    let config = std::fs::read_to_string(Path::new(FIXTURES).join(name).join("config.json"))?;
    let config: Value = serde_json::from_str(&config)?;
    let mut attention = config["attn_config"].clone();
    for (key, value) in edit.as_object().into_iter().flatten() {
        attention[key] = value.clone();
    }
    Ok(json!({"attn_config": attention}))
}

/// Grouped K/V, a clip and a bias over 16, as in Replit's code model.
#[tokio::test]
async fn mpt() -> anyhow::Result<()> {
    check_published(Published {
        name: "mpt",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            mpt_attention("mpt", json!({"alibi_bias_max": 8}))?,
            mpt_attention("mpt", json!({"clip_qkv": null}))?,
            json!({"logit_scale": 2.0}),
        ],
    })
    .await
}

/// A position table in ALiBi's place, biases, and norms of the queries and keys.
#[tokio::test]
async fn mpt_learned() -> anyhow::Result<()> {
    check_published(Published {
        name: "mpt_learned",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"learned_pos_emb": false}),
            json!({"no_bias": true}),
            mpt_attention("mpt_learned", json!({"qk_ln": false}))?,
        ],
    })
    .await
}

#[tokio::test]
async fn refact() -> anyhow::Result<()> {
    check_published(Published {
        name: "refact",
        paged: true,
        gguf_alone: true,
        wrong: vec![json!({"layer_norm_epsilon": 0.1})],
    })
    .await
}

/// One norm and one K/V head, the 7B's.
#[tokio::test]
async fn falcon() -> anyhow::Result<()> {
    check_published(Published {
        name: "falcon",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_theta": 500.0}),
            json!({"activation": "relu"}),
            json!({"layer_norm_epsilon": 0.1}),
        ],
    })
    .await
}

/// Grouped K/V, and a norm each for the attention and the feed-forward.
#[tokio::test]
async fn falcon_40b() -> anyhow::Result<()> {
    check_published(Published {
        name: "falcon_40b",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_theta": 500.0})],
    })
    .await
}

/// Falcon 2's: grouped K/V with one norm.
#[tokio::test]
async fn falcon_11b() -> anyhow::Result<()> {
    check_published(Published {
        name: "falcon_11b",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_theta": 10_000.0})],
    })
    .await
}

/// Sequential blocks with biases, and ALiBi scaled with the scores.
#[tokio::test]
async fn falcon_rw() -> anyhow::Result<()> {
    check_published(Published {
        name: "falcon_rw",
        paged: true,
        gguf_alone: true,
        wrong: vec![json!({"alibi": false}), json!({"bias": false})],
    })
    .await
}

/// A position table and one K/V head.
#[tokio::test]
async fn starcoder() -> anyhow::Result<()> {
    check_published(Published {
        name: "starcoder",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"scale_attn_weights": false}),
            json!({"activation_function": "relu"}),
        ],
    })
    .await
}

/// RoPE and grouped K/V in StarCoder's blocks.
#[tokio::test]
async fn codeshell() -> anyhow::Result<()> {
    check_published(Published {
        name: "codeshell",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_scaling": {"type": "linear", "factor": 4.0}}),
        ],
    })
    .await
}

/// Llama's decoder with LayerNorms.
#[tokio::test]
async fn orion() -> anyhow::Result<()> {
    check_published(Published {
        name: "orion",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rms_norm_eps": 0.1}),
            json!({"rope_theta": 500.0}),
        ],
    })
    .await
}

#[tokio::test]
async fn xverse() -> anyhow::Result<()> {
    check_published(Published {
        name: "xverse",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_theta": 500.0})],
    })
    .await
}

/// GLM-4.5's decoder with YaRN, a whole head rotated and no dense layer.
#[tokio::test]
async fn solar_open() -> anyhow::Result<()> {
    check_published(Published {
        name: "solar_open",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_scaling": null}),
            json!({"partial_rotary_factor": 0.5}),
            json!({"norm_topk_prob": false}),
            json!({"num_experts_per_tok": 3}),
        ],
    })
    .await
}

/// A query and its gate in one projection, head by head, over DeepSeek V3's routing.
#[tokio::test]
async fn minicpm5_moe() -> anyhow::Result<()> {
    check_published(Published {
        name: "minicpm5_moe",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"norm_topk_prob": false}),
            json!({"routed_scaling_factor": 1.0}),
            json!({"rope_theta": 100.0}),
        ],
    })
    .await
}

/// Sliding layers that rotate, with heads half as wide as the full layers', which do not.
#[tokio::test]
async fn domyn_edge() -> anyhow::Result<()> {
    check_published(Published {
        name: "domyn_edge",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"rope_parameters": {"rope_type": "default", "rope_theta": 100.0}}),
            json!({"sliding_window": 3}),
        ],
    })
    .await
}

/// Two passes over Mamba-2 and attention layers with latent experts, in four streams that read what each other left.
#[tokio::test]
async fn metis16() -> anyhow::Result<()> {
    check_published(Published {
        name: "metis16",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"num_passes": 1}),
            json!({"mhc_sinkhorn_iterations": 1}),
        ],
    })
    .await
}

/// Value embeddings, heads freed of their own values, and layers that read earlier ones; the published rotation turns
/// the other way.
#[tokio::test]
async fn limite() -> anyhow::Result<()> {
    check_published(Published {
        name: "limite",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"xsa": false}),
            json!({"inverse_rope": false}),
            json!({"sliding_window": 3}),
            json!({"softcap_logits": null}),
            json!({"mudd_tap_idx": {}}),
        ],
    })
    .await
}

/// Sliding layers whose attention is mixed with a short convolution, full ones on YaRN, and the first layer's values
/// in every later one.
#[tokio::test]
async fn quark() -> anyhow::Result<()> {
    check_published(Published {
        name: "quark",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"rope_scaling": null}),
            json!({"rope_theta_local": 100.0}),
            json!({"sliding_window": 3}),
        ],
    })
    .await
}

/// Llama with biases on q, k, v and the output projection.
#[tokio::test]
async fn pangu() -> anyhow::Result<()> {
    check_published(Published {
        name: "pangu",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_theta": 500.0})],
    })
    .await
}

/// Qwen2 without its biases, the norms renamed.
#[tokio::test]
async fn kormo() -> anyhow::Result<()> {
    check_published(Published {
        name: "kormo",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_theta": 500.0})],
    })
    .await
}

// Llama's decoder under another class, with a list of stop tokens
#[tokio::test]
async fn iquest_coder() -> anyhow::Result<()> {
    check_published(Published {
        name: "iquest_coder",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_theta": 500.0})],
    })
    .await
}

/// A quarter of each head rotated, and biases on q, k and v.
#[tokio::test]
async fn stablelm() -> anyhow::Result<()> {
    check_published(Published {
        name: "stablelm",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"partial_rotary_factor": 1.0}),
            json!({"use_qkv_bias": false}),
        ],
    })
    .await
}

/// Norms of each head's queries and keys, and a feed-forward beside the attention.
#[tokio::test]
async fn stablelm_12b() -> anyhow::Result<()> {
    check_published(Published {
        name: "stablelm_12b",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"partial_rotary_factor": 1.0}),
            json!({"qk_layernorm": false}),
        ],
    })
    .await
}

/// Half of each head rotated, q, k and v in one projection and the gate in the up projection.
#[tokio::test]
async fn chatglm() -> anyhow::Result<()> {
    check_published(Published {
        name: "chatglm",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            half_split_rope(),
            json!({"rope_ratio": 50.0}),
            json!({"add_qkv_bias": false}),
        ],
    })
    .await
}

/// GLM-4's, whose RoPE has another base.
#[tokio::test]
async fn chatglm4() -> anyhow::Result<()> {
    check_published(Published {
        name: "chatglm4",
        paged: true,
        gguf_alone: true,
        wrong: vec![half_split_rope(), json!({"rope_ratio": 1.0})],
    })
    .await
}

/// Queries and keys normed after the rotation.
#[tokio::test]
async fn maincoder() -> anyhow::Result<()> {
    check_published(Published {
        name: "maincoder",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            half_split_rope(),
            json!({"use_qk_norm": false}),
            json!({"rope_theta": 500.0}),
        ],
    })
    .await
}

/// Two GELU-gated experts a token, capped attention scores and a scale each for them, the embeddings and the logits.
#[tokio::test]
async fn grok() -> anyhow::Result<()> {
    check_published(Published {
        name: "grok",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"attn_output_multiplier": 0.25}),
            json!({"embedding_multiplier_scale": 4.0}),
            json!({"output_multiplier_scale": 1.0}),
            json!({"num_experts_per_tok": 1}),
            json!({"hidden_act": "silu"}),
        ],
    })
    .await
}

#[tokio::test]
async fn baichuan() -> anyhow::Result<()> {
    check_published(Published {
        name: "baichuan",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"max_position_embeddings": null}),
            json!({"norm_head": false}),
        ],
    })
    .await
}

/// Baichuan's larger size, which biases by distance and has no RoPE.
#[tokio::test]
async fn baichuan_13b() -> anyhow::Result<()> {
    check_published(Published {
        name: "baichuan_13b",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"max_position_embeddings": 128}),
            json!({"norm_head": false}),
        ],
    })
    .await
}

#[tokio::test]
async fn flint() -> anyhow::Result<()> {
    check_published(Published {
        name: "flint",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"norm_topk_prob": false}),
            json!({"router_score_function": "softmax"}),
            json!({"sliding_window": 9}),
            json!({"no_rope_layer_indices": [0, 1]}),
            json!({"layer_types": vec!["sliding_attention"; 5]}),
        ],
    })
    .await
}

#[tokio::test]
async fn mellum() -> anyhow::Result<()> {
    let sliding_rope = json!({"rope_theta": 20_000.0, "rope_type": "default"});
    check_published(Published {
        name: "mellum",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"norm_topk_prob": false}),
            json!({"sliding_window": 9}),
            json!({"use_sliding_window": false}),
            json!({"rope_parameters": {"full_attention": sliding_rope, "sliding_attention": sliding_rope}}),
        ],
    })
    .await
}

#[tokio::test]
async fn aion() -> anyhow::Result<()> {
    let plain = json!({"rope_theta": 32_000.0, "rope_type": "default"});
    let yarn = json!({
        "factor": 16.0, "original_max_position_embeddings": 32, "rope_theta": 32_000.0, "rope_type": "yarn",
    });
    check_published(Published {
        name: "aion",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"sliding_window": 5}),
            json!({"sliding_window": 7}),
            json!({"layer_types": vec!["full_attention"; 4]}),
            json!({"layer_types": vec!["sliding_attention"; 4]}),
            json!({"rope_parameters": {"full_attention": plain, "sliding_attention": plain}}),
            json!({"rope_parameters": {"full_attention": yarn, "sliding_attention": yarn}}),
        ],
    })
    .await
}

#[tokio::test]
async fn relic() -> anyhow::Result<()> {
    check_published(Published {
        name: "relic",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"sliding_window": 5}),
            json!({"sliding_window": 7}),
            json!({"layer_types": vec!["full_attention"; 5]}),
            json!({"rope_theta": 10_000.0}),
            json!({"rope_local_base_freq": 1_000_000.0}),
        ],
    })
    .await
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn aion_and_relic_match_on_vulkan() -> anyhow::Result<()> {
    if Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let device = Some("vulkan:0");
    for name in ["aion", "relic"] {
        let golden = golden(name)?;
        let dir = checkpoint(name, None)?;
        let gguf = Path::new(FIXTURES).join(name);
        for paged in [false, true] {
            for (format, model) in [
                (
                    "safetensors",
                    load_safetensors(dir.path(), device, paged).await?,
                ),
                ("gguf", load_gguf(&gguf, device, paged).await?),
            ] {
                let label = format!("{name} {format} on Vulkan, paged={paged}");
                let (prompt, reference) = (&golden.prompt, &golden.reference);
                assert_matches_reference_logits(&label, &model, prompt, reference, VULKAN_TOL)
                    .await?;
            }
        }
    }
    Ok(())
}

/// The FP8 files of Kolibri-1, Laguna and Spark 2.5, which name their scales and the modules left plain each its own way.
#[tokio::test]
async fn blockwise_fp8() -> anyhow::Result<()> {
    for name in ["kolibri_fp8", "laguna_fp8", "spark2_5_fp8"] {
        check_published(Published {
            name,
            paged: true,
            gguf_alone: false,
            wrong: vec![adjacent_rope()],
        })
        .await?;
    }
    Ok(())
}

/// Qwen3-MoE's FP8 files, compressed-tensors' with a scale per output row and ModelOpt's with one per tensor, and their
/// GGUFs, which keep the E4M3 bytes.
#[tokio::test]
async fn fp8_scaled_by_row_or_tensor() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    for name in ["qwen3_moe_fp8", "qwen3_moe_modelopt_fp8"] {
        let golden = golden(name)?;
        let safetensors = checkpoint(name, None)?;
        let dir = tempfile::tempdir()?;
        std::fs::copy(
            Path::new(FIXTURES).join(name).join(GGUF),
            dir.path().join(GGUF),
        )?;
        for device in devices() {
            // the experts' kernel reads 16-bit activations only
            let dtypes: &[(ModelDType, f32)] = match device {
                Some(_) => &[
                    (ModelDType::F32, CUDA_TOL),
                    (ModelDType::BF16, BF16_CUDA_TOL),
                ],
                None => &[(ModelDType::F32, CPU_TOL)],
            };
            for &(dtype, tol) in dtypes {
                for paged in [false, true] {
                    let on = device.unwrap_or("cpu");
                    let path = dir.path().to_string_lossy();
                    let builder = GgufModelBuilder::new(path, vec![GGUF.to_string()]);
                    let gguf: anyhow::Result<Model> = load!(builder, device, paged, None, dtype);
                    let builder = TextModelBuilder::new(safetensors.path().to_string_lossy());
                    let hf: anyhow::Result<Model> = load!(builder, device, paged, None, dtype);
                    for (format, model) in [("gguf", gguf?), ("safetensors", hf?)] {
                        let label = format!("{name} {format} on {on} in {dtype} paged={paged}");
                        let worst = prompt_difference(&model, &golden).await?;
                        eprintln!("{label}: off by {worst:.3e}");
                        anyhow::ensure!(worst < tol, "{label}: off by {worst:.3e}");
                    }
                }
            }
        }
    }
    Ok(())
}

/// The UQFF an ISQ load of an FP8 checkpoint or GGUF writes answers as that load did.
#[tokio::test]
async fn fp8_scaled_by_row_or_tensor_reloads_from_uqff() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    for (name, format) in [
        ("qwen3_moe_modelopt_fp8", "gguf"),
        ("qwen3_moe_modelopt_fp8", "safetensors"),
        ("qwen3_moe_fp8", "safetensors"),
    ] {
        let prompt = golden(name)?.prompt;
        let checkpoint = checkpoint(name, None)?;
        let gguf = Path::new(FIXTURES).join(name);
        for device in devices() {
            let written = tempfile::tempdir()?;
            let load = async |write: bool| -> anyhow::Result<Model> {
                let uqff = written.path().join(UQFF_FILE);
                if format == "gguf" {
                    let path = gguf.to_string_lossy();
                    let mut builder =
                        GgufModelBuilder::new(path, vec![GGUF.to_string()]).with_isq(IsqType::Q8_0);
                    if write {
                        builder = builder.write_uqff(uqff);
                    }
                    return load!(builder, device, true, None);
                }
                let mut builder = TextModelBuilder::new(checkpoint.path().to_string_lossy())
                    .with_isq(IsqType::Q8_0);
                if write {
                    builder = builder.write_uqff(uqff);
                }
                load!(builder, device, true, None)
            };
            let scored = prompt_logits(&load(false).await?, &prompt).await?;
            // on a GPU a GGUF load that writes does not serve
            let writer = load(true).await;
            let serves = device.is_none() || format != "gguf";
            anyhow::ensure!(writer.is_ok() == serves, "{:?}", writer.err());
            drop(writer);
            for file in [&TOKENIZER_FILES[..], &["config.json"]].concat() {
                let copy = written.path().join(file);
                if !copy.exists() {
                    std::fs::copy(checkpoint.path().join(file), copy)?;
                }
            }
            let files = traces::uqff_files(written.path())?;
            let builder = TextModelBuilder::new(written.path().to_string_lossy())
                .from_uqff(files[..1].to_vec());
            let model: anyhow::Result<Model> = load!(builder, device, true, None);
            let worst = max_abs_diff(&scored, &prompt_logits(&model?, &prompt).await?);
            let label = format!("{name} {format} on {}", device.unwrap_or("cpu"));
            eprintln!("{label} from UQFF: off by {worst:.3e}");
            anyhow::ensure!(worst < CPU_TOL, "{label}: off by {worst:.3e}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn laguna() -> anyhow::Result<()> {
    check_published(Published {
        name: "laguna",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"moe_routed_scaling_factor": 1.0}),
            json!({"moe_router_logit_softcapping": 0.5}),
            json!({"sliding_window": 9}),
            json!({"rope_parameters": {
                "full_attention": {"rope_type": "default", "rope_theta": 500_000.0, "partial_rotary_factor": 0.5},
                "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
            }}),
            json!({"rope_parameters": null}),
        ],
    })
    .await
}

#[tokio::test]
async fn laguna_m() -> anyhow::Result<()> {
    check_published(Published {
        name: "laguna_m",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_parameters": null}),
            json!({"moe_routed_scaling_factor": 2.5}),
        ],
    })
    .await
}

#[tokio::test]
async fn k2_horizon() -> anyhow::Result<()> {
    check_published(Published {
        name: "k2_horizon",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"layernorm_num_groups": 1}),
            json!({"rope_parameters": null}),
            json!({"rope_theta": 10_000.0}),
        ],
    })
    .await
}

#[tokio::test]
async fn k2_horizon_moe() -> anyhow::Result<()> {
    check_published(Published {
        name: "k2_horizon_moe",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_head_dim": 16}),
            json!({"router_scaling_factor": null}),
            json!({"router_score_func": "softmax"}),
            json!({"norm_topk_prob": false}),
            json!({"moe_gate_bias": false}),
        ],
    })
    .await
}

#[tokio::test]
async fn k2_horizon_mova() -> anyhow::Result<()> {
    check_published(Published {
        name: "k2_horizon_mova",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"attention_gate_func": "silu"}),
            json!({"attention_gate_func": null}),
            json!({"mova_num_experts_per_tok": 1}),
            json!({"router_scaling_factor": null}),
            json!({"layernorm_num_groups": 1}),
            json!({"moe_gate_bias": false}),
        ],
    })
    .await
}

#[tokio::test]
async fn smallthinker() -> anyhow::Result<()> {
    check_published(Published {
        name: "smallthinker",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"moe_primary_router_apply_softmax": false}),
            json!({"rope_layout": null}),
            json!({"sliding_window_layout": null}),
            json!({"sliding_window_size": 9}),
        ],
    })
    .await
}

#[tokio::test]
async fn smallthinker_4b() -> anyhow::Result<()> {
    check_published(Published {
        name: "smallthinker_4b",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"moe_primary_router_apply_softmax": true}),
            json!({"rope_layout": [0, 1]}),
        ],
    })
    .await
}

#[tokio::test]
async fn grove_moe() -> anyhow::Result<()> {
    check_published(Published {
        name: "grove_moe",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"expert_group_scale": 0.0}),
            json!({"rope_theta": 10_000.0}),
        ],
    })
    .await
}

#[tokio::test]
async fn spark2_5() -> anyhow::Result<()> {
    check_published(Published {
        name: "spark2_5",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"gate_attn_act_mode": "silu"}),
            json!({"headwise_attn_output_gate": false}),
            json!({"hidden_act": "silu"}),
            json!({"sliding_window": 9}),
            json!({"rope_parameters": null}),
        ],
    })
    .await
}

#[tokio::test]
async fn maion_coder() -> anyhow::Result<()> {
    let sliding = "sliding_attention";
    check_published(Published {
        name: "maion_coder",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_theta": 20_000.0}),
            json!({"sliding_window": 9}),
            json!({"layer_types": vec![sliding; 6]}),
            json!({"num_experts_per_tok": 1}),
        ],
    })
    .await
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

/// The fixture's GGUF with its feed-forwards in NVFP4, each divided by `scale`, which goes beside it as `<weight>.scale`.
fn nvfp4_feed_forwards(name: &str, scale: Option<f32>, dir: &Path) -> anyhow::Result<()> {
    let mut file = std::fs::File::open(Path::new(FIXTURES).join(name).join(GGUF))?;
    let content = gguf_file::Content::read(&mut file)?;
    let mut tensors = Vec::new();
    for tensor in content.tensor_infos.keys() {
        let mut stored = content.tensor(&mut file, tensor, &Device::Cpu)?;
        if let (Some(scale), Some(base)) = (scale, tensor.strip_suffix(".weight"))
            && base.contains(".ffn_")
            && stored.shape().rank() == 2
        {
            let weight = (stored.dequantize(&Device::Cpu)? / f64::from(scale))?;
            stored = QTensor::quantize(&weight, GgmlDType::F32)?;
            let scale = Tensor::new(&[scale], &Device::Cpu)?;
            let scale = QTensor::quantize(&scale, GgmlDType::F32)?;
            tensors.push((format!("{base}.scale"), scale));
        }
        tensors.push((tensor.clone(), stored));
    }
    let tensors: Vec<_> = tensors
        .iter()
        .map(|(name, stored)| (name.as_str(), stored))
        .collect();
    let metadata: Vec<_> = content
        .metadata
        .iter()
        .map(|(key, value)| (key.as_str(), value))
        .collect();
    let float = dir.join("float.gguf");
    gguf_file::write(&mut std::fs::File::create(&float)?, &metadata, &tensors)?;
    let plan = RequantizePlan {
        rules: tensor_rules(&["ffn_.*weight=nvfp4".to_string()])?,
        imatrix: None,
        quantizer: Quantizer::LlamaCpp,
        reuse: Vec::new(),
        only: None,
        gpu: None,
        hessians: None,
        hessian_weights_only: false,
        gptq_damp: DEFAULT_GPTQ_DAMP,
        report_hessians: None,
        checkpoint: None,
    };
    requantize_gguf(&float, &dir.join(GGUF), &plan, |_, _, _| {})?;
    std::fs::remove_file(float)?;
    Ok(())
}

/// A power of two moves NVFP4's block exponents alone, so a file with it and one without compute the same.
#[tokio::test]
async fn nvfp4_weights_take_the_scale_beside_them() -> anyhow::Result<()> {
    const NAME: &str = "gpt_neox";
    const TOL: f32 = 1e-4;
    let golden = golden(NAME)?;
    let (whole, scaled) = (tempfile::tempdir()?, tempfile::tempdir()?);
    nvfp4_feed_forwards(NAME, None, whole.path())?;
    nvfp4_feed_forwards(NAME, Some(0.25), scaled.path())?;
    let archive = inference_quant::GgufArchive::open_file(scaled.path().join(GGUF))?;
    let nvfp4 = |info: &inference_quant::GgufTensorInfo| {
        info.dtype().gguf_type() == Some(inference_quant::GgufType::Nvfp4)
    };
    assert!(archive.tensors().values().any(nvfp4));
    let metal = cfg!(feature = "metal").then_some(Some("metal:0"));
    for device in devices().into_iter().chain(metal) {
        let expected = load_gguf(whole.path(), device, true).await?;
        let expected = prompt_logits(&expected, &golden.prompt).await?;
        let actual = load_gguf(scaled.path(), device, true).await?;
        let actual = prompt_logits(&actual, &golden.prompt).await?;
        let off = max_abs_diff(&expected, &actual);
        assert!(off < TOL, "{device:?}: {off}");
    }
    Ok(())
}

/// Offloaded experts let the prompt chunks grow, and the windowed layers' own K/V pool has to hold one.
#[tokio::test]
async fn windowed_layers_hold_the_prompt_chunks_of_offloaded_experts() -> anyhow::Result<()> {
    if !devices().contains(&Some("cuda:0")) {
        return Ok(());
    }
    for name in ["kolibri", "maion_coder"] {
        offloaded_experts_answer_as_resident(name)
            .await
            .map_err(|error| error.context(name))?;
    }
    Ok(())
}

async fn offloaded_experts_answer_as_resident(name: &str) -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    quantized_experts(name, dir.path())?;
    let load = async |device: Option<&str>, cached: Option<usize>| -> anyhow::Result<Model> {
        let mut builder =
            GgufModelBuilder::new(dir.path().to_string_lossy(), vec![GGUF.to_string()])
                .with_dtype(ModelDType::F32);
        builder = match device {
            Some(device) => builder.with_device(device).with_paged_attn(
                PagedAttentionMetaBuilder::default()
                    .with_paged_cache_type(PagedCacheType::Unquantized)
                    .with_gpu_memory(MemoryGpuConfig::ContextSize(OFFLOADED_CONTEXT))
                    .build()?,
            ),
            None => builder.with_force_cpu(),
        };
        if let Some(cached) = cached {
            builder = builder.with_moe_expert_cache(cached);
        }
        Ok(builder.build().await?)
    };
    let prompt = golden(name)?.prompt;
    let resident = greedy_decode(&load(None, None).await?, &prompt, OFFLOADED_TOKENS).await?;
    let offloaded = load(Some("cuda:0"), Some(2)).await?;
    let offloaded = greedy_decode(&offloaded, &prompt, OFFLOADED_TOKENS).await?;
    for ((token, logprob), (reference, expected)) in std::iter::zip(&offloaded, &resident) {
        anyhow::ensure!(
            token == reference && (logprob - expected).abs() < Q8_TOL,
            "offloaded {offloaded:?}, resident {resident:?}"
        );
    }
    Ok(())
}

/// A drafter's sliding layers have nothing for the start of a prompt the target has cached: they draft from what follows
/// it, and the answer is the one without a drafter.
#[tokio::test]
async fn a_windowed_drafter_drafts_behind_a_cached_prefix() -> anyhow::Result<()> {
    const DRAFTS: usize = 3;
    const ANSWER: usize = 24;
    const TARGET: tiny_drafter::DrafterTarget = tiny_drafter::DrafterTarget {
        hidden: 32,
        vocab: 272,
        taps: &[1, 2],
    };
    if !devices().contains(&Some("cuda:0")) {
        return Ok(());
    }
    // 40 tokens in common, a whole block of the cache among them
    let prompts = [100, 150].map(|tail| (10..50).chain(tail..tail + 12).collect::<Vec<u32>>());
    let dir = checkpoint("spark2_5", None)?;
    let load = async |drafter: Option<&Path>| -> anyhow::Result<Model> {
        let mut builder = TextModelBuilder::new(dir.path().to_string_lossy());
        if let Some(drafter) = drafter {
            builder = builder.with_mtp_model(drafter.to_string_lossy(), Some(DRAFTS));
        }
        load!(
            builder,
            Some("cuda:0"),
            true,
            None::<usize>,
            ModelDType::BF16
        )
    };
    let plain = load(None).await?;
    let mut failures = Vec::new();
    for layer_types in [
        vec!["sliding_attention"],
        vec!["sliding_attention", "full_attention"],
    ] {
        let config = json!({
            "architectures": ["DFlashDraftModel"],
            "block_size": DRAFTS + 1,
            "num_hidden_layers": layer_types.len(),
            "layer_types": layer_types,
            "sliding_window": 128,
        });
        let drafter = tiny_drafter::tiny_drafter(&TARGET, config, None)?;
        let model = load(Some(drafter.path())).await?;
        for (request, prompt) in prompts.iter().enumerate() {
            let label = format!("{layer_types:?}, prompt {request}");
            let (before, _) = draft_counts(&model)?;
            let drafted = match greedy_decode(&model, prompt, ANSWER).await {
                Ok(drafted) => drafted,
                Err(error) => {
                    failures.push(format!("{label}: {error}"));
                    continue;
                }
            };
            if draft_counts(&model)?.0 == before {
                failures.push(format!("{label}: no drafts"));
            }
            let expected = greedy_decode(&plain, prompt, ANSWER).await?;
            if let Err(error) = same_answer(&label, &drafted, &expected, BF16_CUDA_TOL) {
                failures.push(error.to_string());
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// The MTP layer's experts are offloaded with the stack's.
#[tokio::test]
async fn ling3_drafts_with_offloaded_experts() -> anyhow::Result<()> {
    if !devices().contains(&Some("cuda:0")) {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    quantized_experts("ling3_flash", dir.path())?;
    let mtp = golden("ling3_flash")?.mtp;
    let mtp = mtp.expect("the fixture has MTP heads");
    let builder = GgufModelBuilder::new(dir.path().to_string_lossy(), vec![GGUF.to_string()])
        .with_moe_expert_cache(2);
    let drafts = Some(mtp.drafts);
    let model: anyhow::Result<Model> = load!(builder, Some("cuda:0"), true, drafts);
    let (tokens, made, taken) = drafted_answer(&model?, &mtp).await?;
    eprintln!("{taken} of {made} drafts taken");
    anyhow::ensure!(tokens == mtp.tokens, "{tokens:?}");
    anyhow::ensure!(
        made > 0 && 2 * taken > made,
        "{taken} of {made} drafts taken"
    );
    Ok(())
}

#[tokio::test]
async fn hy3() -> anyhow::Result<()> {
    check_published(Published {
        name: "hy3",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_parameters": {"rope_theta": 100.0, "rope_type": "default"}}),
            json!({"router_scaling_factor": 1.0}),
            json!({"route_norm": false}),
            json!({"num_shared_experts": 0}),
        ],
    })
    .await
}

#[tokio::test]
async fn hy4() -> anyhow::Result<()> {
    check_published(Published {
        name: "hy4",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"rope_parameters": {"rope_theta": 100.0, "rope_type": "default"}}),
            json!({"routed_scaling_factor": 1.0}),
            json!({"norm_topk_prob": false}),
            json!({"n_shared_experts": 0}),
            json!({"swiglu_limit": 0.0}),
            json!({"hc_magnitude": 1.0}),
            json!({"gated_mla": false}),
            json!({"learnable_sink": false}),
            json!({"index_topk": 64}),
        ],
    })
    .await
}

#[tokio::test]
async fn hy4_flash() -> anyhow::Result<()> {
    check_published(Published {
        name: "hy4_flash",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"sliding_window": 32}),
            json!({"routed_scaling_factor": 1.0}),
            json!({"norm_topk_prob": false}),
            json!({"n_shared_experts": 0}),
            json!({"swiglu_limit": 0.0}),
            json!({"hc_magnitude": 1.0}),
            json!({"gated_mla": false}),
            json!({"learnable_sink": false}),
            json!({"index_topk": 64}),
            json!({"engram_enable": false}),
        ],
    })
    .await
}

#[tokio::test]
async fn step3p5() -> anyhow::Result<()> {
    let both = ["full_attention", "sliding_attention"];
    check_published(Published {
        name: "step3p5",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"sliding_window": 9}),
            json!({"partial_rotary_factors": vec![1.0; 8]}),
            json!({"rope_theta": vec![10000.0; 8]}),
            json!({"rope_scaling": null}),
            json!({"yarn_only_types": both}),
            json!({"zero_centered": false}),
            json!({"use_head_wise_attn_gate": false}),
            json!({"moe_router_scaling_factor": 1.0}),
            json!({"norm_expert_weight": false}),
            json!({"swiglu_limits": null}),
            json!({"swiglu_limits_shared": null}),
        ],
    })
    .await
}

/// MiMo V2 Flash: values narrower than the keys, twice the K/V heads and a sink on each head of the sliding layers.
#[tokio::test]
async fn mimo_v2_flash() -> anyhow::Result<()> {
    check_published(Published {
        name: "mimo_v2_flash",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"sliding_window_size": 9}),
            json!({"partial_rotary_factor": 1.0}),
            json!({"rope_theta": 10_000.0}),
            json!({"attention_value_scale": 1.0}),
            json!({"add_swa_attention_sink_bias": false}),
        ],
    })
    .await
}

/// MiMo V2.5: one projection for q, k and v.
#[tokio::test]
async fn mimo_v2() -> anyhow::Result<()> {
    check_published(Published {
        name: "mimo_v2",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"add_swa_attention_sink_bias": false}),
            json!({"swa_rope_theta": 10.0}),
            json!({"norm_topk_prob": false}),
        ],
    })
    .await
}

/// MiMo V2.6's files: an FP8 projection for q, k and v as four ranks saved it, and MXFP4 experts.
#[tokio::test]
async fn mimo_v2_fp8() -> anyhow::Result<()> {
    unsafe { std::env::set_var(inference_tensor::quantized::CPU_EXACT_ENV, "1") };
    check_published(Published {
        name: "mimo_v2_fp8",
        paged: true,
        gguf_alone: false,
        wrong: vec![json!({"attention_value_scale": 1.0})],
    })
    .await
}

/// Ling 1: softmax routing, and logits from weights whose columns have unit length.
#[tokio::test]
async fn ling() -> anyhow::Result<()> {
    check_published(Published {
        name: "ling",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"norm_head": false}),
            json!({"rope_theta": 1_000.0}),
            json!({"norm_topk_prob": false}),
        ],
    })
    .await
}

/// Ling 2.0: experts chosen in groups, RoPE over half of each head.
#[tokio::test]
async fn ling2() -> anyhow::Result<()> {
    check_published(Published {
        name: "ling2",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"partial_rotary_factor": 1.0}),
            json!({"topk_group": 4}),
            json!({"routed_scaling_factor": 1.0}),
            json!({"norm_topk_prob": false}),
        ],
    })
    .await
}

#[tokio::test]
async fn sarvam() -> anyhow::Result<()> {
    check_published(Published {
        name: "sarvam",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"routed_scaling_factor": 1.0})],
    })
    .await
}

#[tokio::test]
async fn sarvam_mla() -> anyhow::Result<()> {
    check_published(Published {
        name: "sarvam_mla",
        paged: true,
        gguf_alone: false,
        wrong: vec![
            json!({"rope_scaling": null}),
            json!({"routed_scaling_factor": 1.0}),
        ],
    })
    .await
}

/// Ling 3.0 tiny: Kimi Delta Attention between layers of latent attention.
#[tokio::test]
async fn ling3() -> anyhow::Result<()> {
    check_published(Published {
        name: "ling3",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"rope_theta": 1_000.0}),
            json!({"kda_lower_bound": -2}),
            json!({"topk_group": 4}),
            json!({"routed_scaling_factor": 1.0}),
        ],
    })
    .await
}

/// The larger Ling 3: no low rank for the queries, clamped experts, latent attention at the tail, a layer to draft with.
#[tokio::test]
async fn ling3_flash() -> anyhow::Result<()> {
    check_published(Published {
        name: "ling3_flash",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"expert_swiglu_limit_list": null}),
            json!({"share_expert_swiglu_limit_list": null}),
        ],
    })
    .await
}

#[tokio::test]
async fn ling3_fp8() -> anyhow::Result<()> {
    check_published(Published {
        name: "ling3_fp8",
        paged: true,
        gguf_alone: false,
        wrong: vec![json!({"rope_theta": 1_000.0})],
    })
    .await
}

//! Tiny random NemoChonk checkpoints in Mistral's own format and as llama.cpp converts them, against what llama.cpp
//! computes from them: logits, the MTP layer's drafts, and prompts with an image. scripts/nemochonk_tiny_reference.py and
//! scripts/nemochonk_gguf_reference.py regenerate the fixtures.

use std::collections::HashMap;
use std::path::Path;

use inference::{
    GgufModelBuilder, IsqType, LogitsOutput, Model, ModelDType, MultimodalModelBuilder,
    PagedAttentionMetaBuilder, PromptInput, PromptLogitsRequest, TextModelBuilder,
};
use inference_api::operations::TokenizeRequest;
use inference_gguf::hf_convert::ConvertOptions;
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::{DType, Device, Tensor};
#[cfg(feature = "metal")]
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde_json::{Value, json};

use crate::tiny_harness::{
    ReferenceLogits, assert_matches_reference_logits, assert_trace_matches, convert_checkpoint,
    greedy_decode, image_request, log_softmax, max_abs_diff, trace,
};

#[path = "../support/traces.rs"]
mod traces;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/nemochonk_tiny");
const SCORE: &str = "score";
const LOGIT: &str = "logit";
const NATIVE: &str = "native";
const FP8_SCALE: &str = ".qscale_weight";
const FP8_SCALE_COLUMNS: usize = 32;
const PARAMS: &str = "params.json";
const WEIGHTS: &str = "consolidated.safetensors";
const GGUF: &str = "model.gguf";
const MMPROJ: &str = "mmproj.gguf";
const TOKENIZER_FILES: [&str; 2] = ["tokenizer.json", "tokenizer_config.json"];
const TEKKEN: &str = "tekken.json";
const TEMPLATE_FILE: &str = "chat_template.jinja";
const TEMPLATE: &str = "<s>{% for message in messages %}[INST]{% if message.content is string %}\
     {{ message.content }}{% else %}{% for part in message.content %}{% if part.type == 'image' %}[IMG]{% else %}\
     {{ part.text }}{% endif %}{% endfor %}{% endif %}[/INST]{% endfor %}";
const UQFF_FILE: &str = "model.uqff";
const EXACT_TOL: f32 = 1e-4;
// llama.cpp looks the projector's GELU up in an f16 table
const IMAGE_TOL: f32 = 2e-3;
// CUDA's kernels round the activations of MXFP4 experts, which `LOGIT` holds in BF16, to int8
const CUDA_TOL: f32 = 5e-2;
// while no key is left out, CUDA attends through flash attention, over f16 queries and keys
const FLASH_TOL: f32 = 2e-3;
#[cfg(feature = "metal")]
const METAL: &str = "metal:0";
#[cfg(feature = "metal")]
const F16_ROUNDING: Rounding = Rounding {
    logits: 0.02,
    logprob: 0.006,
};
// bf16 rounds 8 times as coarsely, and swaps a key or an expert somewhere in every longer prompt
#[cfg(feature = "metal")]
const BF16_ROUNDING: Rounding = Rounding {
    logits: 0.15,
    logprob: 0.08,
};
#[cfg(feature = "metal")]
const ROUNDED_PROMPTS: usize = 16;
// long enough for the indexer to leave most keys out
#[cfg(feature = "metal")]
const ROUNDED_PROMPT_LEN: usize = 24;
#[cfg(feature = "metal")]
const ROUNDED_STEPS: usize = 8;
#[cfg(feature = "metal")]
const ROUNDED_ANSWER: usize = 12;
#[cfg(feature = "metal")]
const PROMPT_SEED: u64 = 1;
#[cfg(feature = "metal")]
const PLAIN_TOKENS: std::ops::Range<u32> = 8..264;
const RELOAD_TOL: f32 = 1e-4;
// a mistake in the config must move the logits by this much for the fixture to count as able to see it
const VISIBLE: f32 = 5.0 * CUDA_TOL;
const DRAFTED_TOKENS: usize = 36;
#[cfg(feature = "cuda")]
const CACHED_EXPERTS: usize = 4;

#[derive(serde::Deserialize)]
struct Golden {
    prompt: Vec<u32>,
    #[serde(flatten)]
    reference: ReferenceLogits,
    /// From a prompt the indexer has nothing to leave out of, until the answer outgrows it.
    brief: BriefGolden,
    #[serde(default)]
    mtp: Option<Drafts>,
    #[serde(default)]
    images: HashMap<String, ImageGolden>,
}

#[derive(serde::Deserialize)]
struct BriefGolden {
    prompt: Vec<u32>,
    #[serde(flatten)]
    reference: ReferenceLogits,
}

/// The greedy answer of a model that only ever says one of `answers`, and what its MTP layer drafts after each token.
#[derive(serde::Deserialize)]
struct Drafts {
    tokens: Vec<u32>,
    drafts: Vec<Vec<u32>>,
    answers: [usize; 4],
    gain: f64,
}

#[derive(serde::Deserialize)]
struct ImageGolden {
    prompt_tokens: usize,
    #[serde(flatten)]
    reference: ReferenceLogits,
}

fn golden(name: &str) -> anyhow::Result<Golden> {
    let text = std::fs::read_to_string(format!("{FIXTURES}/{name}/golden.json"))?;
    let mut golden: Golden = serde_json::from_str(&text)?;
    // the last rows have no token chosen from them
    golden.reference.logits.pop();
    golden.brief.reference.logits.pop();
    for image in golden.images.values_mut() {
        image.reference.logits.pop();
    }
    Ok(golden)
}

fn params() -> anyhow::Result<Value> {
    let text = std::fs::read_to_string(format!("{FIXTURES}/{SCORE}/{PARAMS}"))?;
    Ok(serde_json::from_str(&text)?)
}

fn weights() -> anyhow::Result<HashMap<String, Tensor>> {
    Ok(inference_tensor::safetensors::load(
        format!("{FIXTURES}/{SCORE}/{WEIGHTS}"),
        &Device::Cpu,
    )?)
}

/// The published format's files, with `weights` in place of the fixture's when given.
fn checkpoint(
    params: &Value,
    weights: Option<&HashMap<String, Tensor>>,
) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let source = Path::new(FIXTURES).join(SCORE);
    for file in TOKENIZER_FILES {
        std::fs::copy(source.join(file), dir.path().join(file))?;
    }
    let path = dir.path().join(WEIGHTS);
    match weights {
        Some(weights) => inference_tensor::safetensors::save(weights, path)?,
        None => {
            std::fs::copy(source.join(WEIGHTS), path)?;
        }
    }
    std::fs::write(dir.path().join(PARAMS), params.to_string())?;
    std::fs::write(dir.path().join(TEMPLATE_FILE), TEMPLATE)?;
    Ok(dir)
}

fn text_params() -> anyhow::Result<Value> {
    let mut params = params()?;
    params
        .as_object_mut()
        .expect("an object")
        .remove("vision_encoder");
    Ok(params)
}

pub(crate) fn text_checkpoint() -> anyhow::Result<tempfile::TempDir> {
    checkpoint(&text_params()?, None)
}

pub(crate) fn vision_checkpoint() -> anyhow::Result<tempfile::TempDir> {
    checkpoint(&params()?, None)
}

fn devices() -> Vec<Option<&'static str>> {
    let mut devices = vec![None];
    if cfg!(feature = "cuda") && Device::new_cuda(0).is_ok() {
        devices.push(Some("cuda:0"));
    }
    #[cfg(feature = "metal")]
    devices.push(Some(METAL));
    devices
}

// where a build has paged attention, which drafting needs: a CUDA or Metal build on the GPU only
fn paged_device() -> Option<Option<&'static str>> {
    match cfg!(any(feature = "cuda", feature = "metal")) {
        true => devices().into_iter().find(Option::is_some),
        false => Some(None),
    }
}

// one body for the builders, which share no trait
macro_rules! load {
    ($builder:expr, $device:expr, $paged:expr) => {
        load!($builder, $device, $paged, ModelDType::F32)
    };
    ($builder:expr, $device:expr, $paged:expr, $dtype:expr) => {{
        let mut builder = $builder.with_dtype($dtype);
        builder = match $device {
            Some(device) => builder.with_device(device),
            None => builder.with_force_cpu(),
        };
        if $paged {
            builder = builder.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
        }
        builder.build().await
    }};
}

fn text(dir: &Path) -> TextModelBuilder {
    TextModelBuilder::new(dir.to_string_lossy())
}

fn gguf(name: &str, files: &[&str]) -> GgufModelBuilder {
    GgufModelBuilder::new(format!("{FIXTURES}/{name}"), files.to_vec())
        .with_tokenizer_json(format!("{FIXTURES}/{SCORE}/{}", TOKENIZER_FILES[0]))
}

fn tolerance(device: Option<&str>, name: &str, exact: f32) -> f32 {
    match device {
        Some(device) if device.starts_with("metal") => exact,
        Some(_) if name == SCORE => CUDA_TOL,
        Some(_) => FLASH_TOL,
        None => exact,
    }
}

async fn prompt_logits(model: &Model, prompt: &[u32]) -> anyhow::Result<Vec<f32>> {
    let request = PromptLogitsRequest {
        reference: None,
        record_from: None,
        decode_from: None,
        model: None,
        prompt: PromptInput::Tokens(prompt.to_vec()),
        output: LogitsOutput::Logits,
        audio: Vec::new(),
    };
    let scored = model.prompt_logits(request).await?;
    Ok(scored.logits.expect("the request asked for logits"))
}

#[tokio::test]
async fn logits_match_llama_cpp() -> anyhow::Result<()> {
    logits_match_on(devices()).await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn logits_match_f32_on_metal_in_f16() -> anyhow::Result<()> {
    rounded_logits_match_f32(ModelDType::F16, F16_ROUNDING).await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn logits_match_f32_on_metal_in_bf16() -> anyhow::Result<()> {
    rounded_logits_match_f32(ModelDType::BF16, BF16_ROUNDING).await
}

/// How far from F32 most prompt rows and decode steps may be; a swapped key or expert can move a few by any amount.
#[cfg(feature = "metal")]
struct Rounding {
    logits: f32,
    logprob: f32,
}

#[cfg(feature = "metal")]
fn ensure_most_within(label: &str, errors: &[f32], limit: f32) -> anyhow::Result<()> {
    let within = errors.iter().filter(|error| **error < limit).count();
    let label = format!("{label}: {within} of {} within {limit}", errors.len());
    eprintln!("{label}");
    anyhow::ensure!(within * 2 > errors.len(), label);
    Ok(())
}

/// Seeded tokens past the special ones.
#[cfg(feature = "metal")]
fn random_prompts(count: usize, len: usize) -> Vec<Vec<u32>> {
    let mut rng = StdRng::seed_from_u64(PROMPT_SEED);
    let mut prompt = || (0..len).map(|_| rng.random_range(PLAIN_TOKENS)).collect();
    (0..count).map(|_| prompt()).collect()
}

/// `logits_match_llama_cpp` holds F32 to llama.cpp; this holds a rounded run to F32 over many prompts.
#[cfg(feature = "metal")]
async fn rounded_logits_match_f32(dtype: ModelDType, rounding: Rounding) -> anyhow::Result<()> {
    let native = text_checkpoint()?;
    let prompts = random_prompts(ROUNDED_PROMPTS, ROUNDED_PROMPT_LEN + ROUNDED_STEPS);
    let vocab = golden(SCORE)?.reference.logits[0].len();
    let mut failures = Vec::new();
    for paged in [false, true] {
        for (name, format) in [(SCORE, "safetensors"), (SCORE, "gguf"), (LOGIT, "gguf")] {
            let load = async |dtype: ModelDType| match format {
                "gguf" => load!(gguf(name, &[GGUF]), Some(METAL), paged, dtype),
                _ => load!(text(native.path()), Some(METAL), paged, dtype),
            };
            let (exact, rounded) = (load(ModelDType::F32).await?, load(dtype).await?);
            let (mut rows, mut steps) = (Vec::new(), Vec::new());
            for tokens in &prompts {
                let prompt = &tokens[..ROUNDED_PROMPT_LEN];
                let expected = prompt_logits(&exact, prompt).await?;
                let scored = prompt_logits(&rounded, prompt).await?;
                rows.extend(
                    std::iter::zip(scored.chunks(vocab), expected.chunks(vocab))
                        .map(|(row, expected)| max_abs_diff(row, expected)),
                );
                let expected = decode_logprobs(&exact, tokens, ROUNDED_PROMPT_LEN).await?;
                let scored = decode_logprobs(&rounded, tokens, ROUNDED_PROMPT_LEN).await?;
                steps.extend(std::iter::zip(scored, expected).map(|(a, b)| (a - b).abs()));
            }
            let label = format!("{name} {format} paged={paged}");
            for (part, errors, limit) in [
                ("prompt", rows, rounding.logits),
                ("decode", steps, rounding.logprob),
            ] {
                if let Err(e) = ensure_most_within(&format!("{label} {part}"), &errors, limit) {
                    failures.push(format!("{e:#}"));
                }
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// The log-probabilities of `tokens` past `from`, each fed in turn to a decode step.
#[cfg(feature = "metal")]
async fn decode_logprobs(model: &Model, tokens: &[u32], from: usize) -> anyhow::Result<Vec<f32>> {
    let request = PromptLogitsRequest {
        reference: None,
        record_from: None,
        decode_from: Some(from),
        model: None,
        prompt: PromptInput::Tokens(tokens.to_vec()),
        output: LogitsOutput::Logprobs,
        audio: Vec::new(),
    };
    let scored = model.prompt_logits(request).await?;
    let steps = scored.token_logprobs[from + 1..].iter().copied();
    steps
        .collect::<Option<_>>()
        .ok_or_else(|| anyhow::anyhow!("a step without a log-probability"))
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn logits_match_llama_cpp_on_vulkan() -> anyhow::Result<()> {
    if crate::tiny_models::vulkan_at_once().is_none() {
        return Ok(());
    }
    logits_match_on(vec![Some("vulkan:0")]).await
}

async fn logits_match_on(devices: Vec<Option<&'static str>>) -> anyhow::Result<()> {
    unsafe { std::env::set_var(inference_tensor::quantized::CPU_EXACT_ENV, "1") };
    // the default f16 cache rounds by more than EXACT_TOL
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let native = text_checkpoint()?;
    let mut failures = Vec::new();
    for device in devices {
        for paged in [false, true] {
            for (name, format) in [(SCORE, "safetensors"), (SCORE, "gguf"), (LOGIT, "gguf")] {
                let model = match format {
                    "gguf" => load!(gguf(name, &[GGUF]), device, paged),
                    _ => load!(text(native.path()), device, paged),
                };
                let label = format!("{name} {format} on {device:?} paged={paged}");
                let golden = golden(name)?;
                let model = match model {
                    Ok(model) => model,
                    Err(e) => {
                        failures.push(format!("{label}: {e:#}"));
                        continue;
                    }
                };
                let brief = (&golden.brief.prompt, &golden.brief.reference);
                for (prompt, reference) in [(&golden.prompt, &golden.reference), brief] {
                    let label = format!("{label}, {} tokens", prompt.len());
                    let tol = tolerance(device, name, EXACT_TOL);
                    let checked =
                        assert_matches_reference_logits(&label, &model, prompt, reference, tol);
                    if let Err(e) = checked.await {
                        failures.push(format!("{e:#}"));
                    }
                }
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// Each part of the config that a plausible mistake would leave out shows in the logits.
#[tokio::test]
async fn a_wrong_config_shows() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let golden = golden(SCORE)?;
    let rows = golden.reference.logits.len() + 1 - golden.reference.tokens.len();
    let vocab = golden.reference.logits[0].len();
    for (path, value) in [
        ("/dsa/topk", json!(64)),
        ("/moe/router_bias_space", json!("logit")),
        ("/moe/num_experts_per_tok", json!(2)),
        ("/gdp/decay/lower_bound", json!(-0.1)),
        ("/residual/wide_residual/retention/max_forget", json!(0.9)),
        ("/squared_relu_tanh_clamp_scale", json!(0.2)),
    ] {
        let mut params = text_params()?;
        *params.pointer_mut(path).expect("a known field") = value;
        let dir = checkpoint(&params, None)?;
        let model = load!(text(dir.path()), None::<&str>, false)?;
        let scored = prompt_logits(&model, &golden.prompt).await?;
        let expected = golden.reference.logits[..rows].concat();
        let at = (golden.prompt.len() - rows) * vocab;
        let moved = max_abs_diff(&scored[at..], &expected);
        eprintln!("{path}: off by {moved:.3e}");
        anyhow::ensure!(moved > VISIBLE, "{path} moves the logits by only {moved}");
    }
    Ok(())
}

// the drafts taken over the first `tokens` of an answer whose every step drafts
fn taken(golden: &Drafts, tokens: usize) -> usize {
    let (mut at, mut taken) = (0, 0);
    while at + 1 < tokens {
        let right = std::iter::zip(&golden.drafts[at], &golden.tokens[at + 1..tokens])
            .take_while(|(draft, token)| draft == token)
            .count();
        taken += right;
        at += right + 1;
    }
    taken
}

/// The MTP layer drafts what llama.cpp's does, and refused drafts leave no trace in the recurrent states.
#[tokio::test]
async fn drafts_match_llama_cpp() -> anyhow::Result<()> {
    unsafe { std::env::set_var(inference_tensor::quantized::CPU_EXACT_ENV, "1") };
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let Some(device) = paged_device() else {
        return Ok(());
    };
    let golden = golden(SCORE)?;
    let mtp = golden.mtp.expect("the fixture has an MTP layer");
    let dir = drafting_checkpoint(&mtp)?;
    // the layer's own count of drafts is the default
    for drafts in [None, Some(1), Some(2)] {
        let builder = text(dir.path()).with_builtin_mtp(drafts);
        let model = load!(builder, device, true)?;
        let answer = greedy_decode(&model, &golden.prompt, DRAFTED_TOKENS).await?;
        let answer = answer.iter().map(|(token, _)| *token).collect::<Vec<_>>();
        anyhow::ensure!(
            answer == mtp.tokens[..DRAFTED_TOKENS],
            "{drafts:?}: {answer:?}"
        );
        let stats = model.speculative_stats()?.data;
        let made: usize = stats.iter().map(|s| s.draft_tokens_proposed).sum();
        let accepted: usize = stats.iter().map(|s| s.draft_tokens_accepted).sum();
        let known = Drafts {
            drafts: mtp
                .drafts
                .iter()
                .map(|row| row[..drafts.unwrap_or(row.len())].to_vec())
                .collect(),
            tokens: mtp.tokens.clone(),
            ..mtp
        };
        let expected = taken(&known, DRAFTED_TOKENS);
        eprintln!("{drafts:?}: {accepted} of {made} drafts taken, llama.cpp's {expected}");
        anyhow::ensure!(
            made > 0 && accepted == expected,
            "{drafts:?}: {accepted} taken, not {expected}"
        );
    }
    Ok(())
}

/// F16's rounding can swap a nearly tied token, key or expert, so it drafts and answers as F32 on most prompts, not all.
#[cfg(feature = "metal")]
#[tokio::test]
async fn drafts_match_f32_on_metal_in_f16() -> anyhow::Result<()> {
    let golden = golden(SCORE)?;
    let mtp = golden.mtp.expect("the fixture has an MTP layer");
    let dir = drafting_checkpoint(&mtp)?;
    let mut prompts = random_prompts(ROUNDED_PROMPTS, ROUNDED_PROMPT_LEN);
    prompts.push(golden.prompt);
    for drafts in [None, Some(1), Some(2)] {
        let load = async |dtype: ModelDType| {
            let builder = text(dir.path()).with_builtin_mtp(drafts);
            load!(builder, Some(METAL), true, dtype)
        };
        let (exact, rounded) = (load(ModelDType::F32).await?, load(ModelDType::F16).await?);
        let mut alike = 0;
        for prompt in &prompts {
            let expected = drafted_answer(&exact, prompt).await?;
            alike += usize::from(drafted_answer(&rounded, prompt).await? == expected);
        }
        eprintln!("{drafts:?}: {alike} of {} prompts alike", prompts.len());
        anyhow::ensure!(
            alike * 2 > prompts.len(),
            "{drafts:?}: only {alike} of {} prompts drafted and answered as in f32",
            prompts.len()
        );
    }
    Ok(())
}

/// A greedy answer, with the drafts it took and how many were made.
#[cfg(feature = "metal")]
async fn drafted_answer(model: &Model, prompt: &[u32]) -> anyhow::Result<(Vec<u32>, usize, usize)> {
    let counts = || -> anyhow::Result<(usize, usize)> {
        let stats = model.speculative_stats()?.data;
        Ok((
            stats.iter().map(|s| s.draft_tokens_accepted).sum(),
            stats.iter().map(|s| s.draft_tokens_proposed).sum(),
        ))
    };
    let before = counts()?;
    let answer = greedy_decode(model, prompt, ROUNDED_ANSWER).await?;
    let (taken, made) = counts()?;
    let tokens = answer.iter().map(|(token, _)| *token).collect();
    Ok((tokens, taken - before.0, made - before.1))
}

/// In bf16 neither the answer nor its drafts are llama.cpp's, but drafting still leaves the answer as it was.
#[cfg(feature = "metal")]
#[tokio::test]
async fn drafts_keep_the_answer_on_metal_in_bf16() -> anyhow::Result<()> {
    let golden = golden(SCORE)?;
    let mtp = golden.mtp.expect("the fixture has an MTP layer");
    let dir = drafting_checkpoint(&mtp)?;
    let alone = load!(text(dir.path()), Some(METAL), true, ModelDType::BF16)?;
    let answer = greedy_decode(&alone, &golden.prompt, DRAFTED_TOKENS).await?;
    let answer = answer.iter().map(|(token, _)| *token).collect::<Vec<_>>();
    for drafts in [None, Some(1), Some(2)] {
        let builder = text(dir.path()).with_builtin_mtp(drafts);
        let model = load!(builder, Some(METAL), true, ModelDType::BF16)?;
        let drafted = greedy_decode(&model, &golden.prompt, DRAFTED_TOKENS).await?;
        let drafted = drafted.iter().map(|(token, _)| *token).collect::<Vec<_>>();
        let stats = model.speculative_stats()?.data;
        let made: usize = stats.iter().map(|s| s.draft_tokens_proposed).sum();
        let accepted: usize = stats.iter().map(|s| s.draft_tokens_accepted).sum();
        eprintln!("{drafts:?}: {accepted} of {made} drafts taken");
        anyhow::ensure!(drafted == answer, "{drafts:?}: {drafted:?}, not {answer:?}");
        anyhow::ensure!(
            accepted > 0 && accepted < made,
            "{drafts:?}: {accepted} of {made} taken"
        );
    }
    Ok(())
}

// a model that only ever says one of `mtp.answers`, so that its MTP layer's drafts are often right
fn drafting_checkpoint(mtp: &Drafts) -> anyhow::Result<tempfile::TempDir> {
    let mut weights = weights()?;
    let output = weights["output.weight"].to_dtype(DType::F32)?;
    let mut rows = output.zeros_like()?.to_vec2::<f32>()?;
    for (i, &token) in mtp.answers.iter().enumerate() {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        rows[token] = (output.get(i / 2)? * sign)?.to_vec1()?;
    }
    let output = Tensor::new(rows, &Device::Cpu)?.to_dtype(DType::BF16)?;
    weights.insert("output.weight".to_string(), output);
    for name in ["attention.wo", "routed_expert_up_proj"] {
        let name = format!("mtp_layers.0.{name}.weight");
        let gained = (weights[&name].to_dtype(DType::F32)? * mtp.gain)?.to_dtype(DType::BF16)?;
        weights.insert(name, gained);
    }
    checkpoint(&text_params()?, Some(&weights))
}

#[tokio::test]
async fn images_match_llama_cpp() -> anyhow::Result<()> {
    unsafe { std::env::set_var(inference_tensor::quantized::CPU_EXACT_ENV, "1") };
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let golden = golden(SCORE)?;
    let native = vision_checkpoint()?;
    let mut failures = Vec::new();
    for device in devices() {
        for format in ["safetensors", "gguf"] {
            let model = match format {
                "gguf" => load!(
                    gguf(SCORE, &[GGUF])
                        .with_mmproj_files(vec![MMPROJ])
                        .with_chat_template(native.path().join(TEMPLATE_FILE).display()),
                    device,
                    true
                ),
                _ => load!(
                    MultimodalModelBuilder::new(native.path().to_string_lossy()),
                    device,
                    true
                ),
            }?;
            for (name, golden) in &golden.images {
                let label = format!("{name} {format} on {device:?}");
                let image = image::open(format!("{FIXTURES}/{SCORE}/{name}.png"))?;
                let steps = golden.reference.tokens.len();
                let response = model
                    .send_chat_request(image_request("hello", vec![image], steps))
                    .await?;
                let counted = response.usage.prompt_tokens;
                if counted != golden.prompt_tokens {
                    failures.push(format!(
                        "{label}: {counted} prompt tokens, not {}",
                        golden.prompt_tokens
                    ));
                }
                let mut worst = 0f32;
                let answer = trace(&response);
                for ((token, logprob), row) in std::iter::zip(&answer, &golden.reference.logits) {
                    worst = worst.max((logprob - log_softmax(row)[*token as usize]).abs());
                }
                let tokens = answer.iter().map(|(token, _)| *token).collect::<Vec<_>>();
                eprintln!("{label}: off by {worst:.3e}");
                if tokens != golden.reference.tokens || worst >= tolerance(device, SCORE, IMAGE_TOL)
                {
                    failures.push(format!("{label}: off by {worst}, {tokens:?}"));
                }
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// The native fixture with its FP8 weights worked out, which no loader reads in Mistral's layout.
fn native_in_floats() -> anyhow::Result<tempfile::TempDir> {
    let source = Path::new(FIXTURES).join(NATIVE);
    let dir = tempfile::tempdir()?;
    std::fs::copy(source.join(TEKKEN), dir.path().join(TEKKEN))?;
    std::fs::copy(source.join(PARAMS), dir.path().join(PARAMS))?;
    let mut held = HashMap::new();
    for entry in std::fs::read_dir(&source)? {
        let path = entry?.path();
        if path.extension().is_some_and(|ext| ext == "safetensors") {
            held.extend(inference_tensor::safetensors::load(&path, &Device::Cpu)?);
        }
    }
    let mut weights = HashMap::new();
    for (name, tensor) in &held {
        let module = name.strip_suffix(".weight").unwrap_or(name);
        let tensor = match held.get(&format!("{module}{FP8_SCALE}")) {
            Some(scales) if tensor.dtype() == DType::F8E4M3 => {
                let (rows, columns) = tensor.dims2()?;
                let blocks = scales.dim(1)?;
                let scales = scales
                    .unsqueeze(2)?
                    .broadcast_as((rows, blocks, FP8_SCALE_COLUMNS))?
                    .reshape((rows, blocks * FP8_SCALE_COLUMNS))?
                    .narrow(1, 0, columns)?;
                let product = (tensor.to_dtype(DType::F32)? * scales)?;
                product.to_dtype(DType::BF16)?
            }
            _ => tensor.clone(),
        };
        if !name.ends_with(FP8_SCALE) {
            weights.insert(name.clone(), tensor);
        }
    }
    inference_tensor::safetensors::save(&weights, dir.path().join(WEIGHTS))?;
    Ok(dir)
}

/// Mistral's own files, FP8 and `tekken.json` with them, become a GGUF that needs nothing beside it.
#[tokio::test]
async fn a_converted_checkpoint_answers_as_itself() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let written = tempfile::tempdir()?;
    let source = Path::new(FIXTURES).join(NATIVE);
    let out = written.path().join(GGUF);
    convert_checkpoint(&source, &out, &ConvertOptions::default())?;
    let floats = native_in_floats()?;
    let vision = MultimodalModelBuilder::new(floats.path().to_string_lossy());
    let checkpoint = load!(vision, None::<&str>, false)?;
    let converted = GgufModelBuilder::new(written.path().to_string_lossy(), vec![GGUF]);
    let converted = load!(converted, None::<&str>, false)?;
    let mut prompts = Vec::new();
    for model in [&checkpoint, &converted] {
        let request = TokenizeRequest {
            model: None,
            text: "[INST]hell he\u{e9}l 1234567[/INST]".to_string(),
            add_special_tokens: false,
        };
        prompts.push(model.tokenize(request).await?.tokens);
    }
    assert_eq!(prompts[0], prompts[1]);
    let ours = prompt_logits(&converted, &prompts[1]).await?;
    let theirs = prompt_logits(&checkpoint, &prompts[0]).await?;
    let worst = max_abs_diff(&ours, &theirs);
    anyhow::ensure!(worst < EXACT_TOL, "off by {worst:.3e}");
    Ok(())
}

/// What an ISQ load writes answers as that load did, its MTP layer and image tower with it.
#[tokio::test]
async fn uqff_reloads_what_was_quantized() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let golden = golden(SCORE)?;
    let native = vision_checkpoint()?;
    let image = image::open(format!("{FIXTURES}/{SCORE}/wide.png"))?;
    for device in devices() {
        let drafts = paged_device() == Some(device);
        let written = tempfile::tempdir()?;
        let answers = async |model: &Model| -> anyhow::Result<_> {
            let scored = prompt_logits(model, &golden.prompt).await?;
            let request = image_request("hello", vec![image.clone()], 8);
            Ok((scored, trace(&model.send_chat_request(request).await?)))
        };
        let builder = |dir: &Path| {
            let builder = MultimodalModelBuilder::new(dir.to_string_lossy());
            if drafts {
                builder.with_builtin_mtp(Some(2))
            } else {
                builder
            }
        };
        let quantized = builder(native.path())
            .with_isq(IsqType::Q8_0)
            .write_uqff(written.path().join(UQFF_FILE));
        let model = load!(quantized, device, drafts)?;
        let (scored, seen) = answers(&model).await?;
        drop(model);
        for entry in std::fs::read_dir(native.path())? {
            let path = entry?.path();
            if path.extension().is_none_or(|ext| ext != "safetensors") {
                std::fs::copy(
                    &path,
                    written.path().join(path.file_name().expect("a file")),
                )?;
            }
        }
        let files = traces::uqff_files(written.path())?;
        let reloaded = builder(written.path()).from_uqff(files[..1].to_vec());
        let model = load!(reloaded, device, drafts)?;
        let (rescored, reseen) = answers(&model).await?;
        let worst = max_abs_diff(&scored, &rescored);
        anyhow::ensure!(worst < RELOAD_TOL, "{device:?}: off by {worst:.3e}");
        assert_trace_matches("image", &seen, &reseen, RELOAD_TOL);
    }
    Ok(())
}

/// Experts kept in host memory, some cached on the GPU, answer as resident ones: as published and from a GGUF.
#[cfg(feature = "cuda")]
#[tokio::test]
async fn offloaded_experts_match_llama_cpp() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        eprintln!("SKIP: no CUDA device");
        return Ok(());
    }
    let native = text_checkpoint()?;
    let golden = golden(SCORE)?;
    let device = Some("cuda:0");
    for format in ["safetensors", "gguf"] {
        let model = match format {
            "gguf" => load!(
                gguf(SCORE, &[GGUF]).with_moe_expert_cache(CACHED_EXPERTS),
                device,
                true
            ),
            _ => load!(
                text(native.path()).with_moe_expert_cache(CACHED_EXPERTS),
                device,
                true
            ),
        }?;
        assert_matches_reference_logits(
            &format!("{format} offloaded"),
            &model,
            &golden.prompt,
            &golden.reference,
            CUDA_TOL,
        )
        .await?;
    }
    Ok(())
}

struct Published {
    params: &'static str,
    // "<sublayer character> <name> | <dtype> | <shape> | <count>" of each tensor in the released files' headers
    tensors: &'static str,
}

const PUBLISHED: [Published; 2] = [
    Published {
        params: include_str!("../fixtures/nemochonk_tiny/published/nano_params.json"),
        tensors: include_str!("../fixtures/nemochonk_tiny/published/nano_tensors.txt"),
    },
    Published {
        params: include_str!("../fixtures/nemochonk_tiny/published/flash_params.json"),
        tensors: include_str!("../fixtures/nemochonk_tiny/published/flash_tensors.txt"),
    },
];
// Flash's MTP layer goes without it
const OPTIONAL: &str = "mtp_layers.0.shortcut_moe_pre_norm.weight";

/// What a tensor's dimensions are for a model of `params`, by its name with the layer cut off.
fn shape(params: &Value, name: &str) -> Vec<usize> {
    let at = |path: &str| {
        let value = params.pointer(path).and_then(Value::as_u64);
        value.unwrap_or_else(|| panic!("{path}")) as usize
    };
    let dim = at("/dim");
    if let Some(name) = name.strip_prefix("vision_encoder.") {
        let (hidden, ffn) = (
            at("/vision_encoder/hidden_size"),
            at("/vision_encoder/intermediate_size"),
        );
        let patch = at("/vision_encoder/patch_size");
        return match name.rsplit_once('.').expect("a tensor of a module").0 {
            "patch_conv" => vec![hidden, 3, patch, patch],
            name if name.contains(".attention.") => vec![hidden, hidden],
            name if name.ends_with("feed_forward.w2") => vec![hidden, ffn],
            name if name.contains(".feed_forward.") => vec![ffn, hidden],
            _ => vec![hidden],
        };
    }
    let vision = || at("/vision_encoder/hidden_size");
    let merged = || vision() * at("/vision_encoder/spatial_merge_size").pow(2);
    let (head_dim, vocab) = (at("/head_dim"), at("/vocab_size"));
    let (indexer, indexer_heads) = (at("/dsa/head_dim"), at("/dsa/n_heads"));
    let (experts, latent) = (at("/moe/num_experts"), at("/moe/expert_latent_dim"));
    let expert = at("/moe/expert_hidden_dim");
    let (heads, updates) = (at("/gdp/n_qk_heads"), at("/gdp/num_householder"));
    let queries = heads * at("/gdp/qk_head_dim");
    let values = heads * at("/gdp/v_head_dim");
    let conv = at("/gdp/conv_kernel_size");
    match name {
        "M attention.wq.weight" => vec![queries, dim],
        "M attention.wk.weight" => vec![updates * queries, dim],
        "M attention.wv.weight" => vec![updates * values, dim],
        "M attention.wo.weight" => vec![dim, values],
        "M attention.wo_gate.weight" => vec![values, dim],
        "M attention.w_beta.weight" => vec![updates * heads, dim],
        "M attention.w_decay.weight" => vec![heads, dim],
        "M attention.q_conv1d.weight" => vec![queries, conv],
        "M attention.k_conv1d.weight" => vec![updates * queries, conv],
        "M attention.v_conv1d.weight" => vec![updates * values, conv],
        "M attention.o_norm.weight" => vec![values],
        "M attention.decay.A_log" | "M attention.decay.dt_bias" => vec![heads],
        "tok_embeddings.weight" | "output.weight" => vec![vocab, dim],
        "mtp_linear.weight" => vec![dim, 2 * dim],
        "pre_mm_projector_norm.weight" => vec![vision()],
        "patch_merger.merging_layer.weight" => vec![vision(), merged()],
        "vision_language_adapter.w_in.weight" => vec![dim, vision()],
        "vision_language_adapter.w_out.weight" => vec![dim, dim],
        _ if name.ends_with("_logit") => vec![at("/residual/wide_residual/num_residuals")],
        _ => {
            let name = name.strip_prefix("mtp_layers.0.").unwrap_or(name);
            match name.trim_start_matches(['*', 'M', '-', ' ']) {
                "attention.wq.weight" => vec![at("/n_heads") * head_dim, dim],
                "attention.wk.weight" | "attention.wv.weight" => {
                    vec![at("/n_kv_heads") * head_dim, dim]
                }
                "attention.wo.weight" => vec![dim, at("/n_heads") * head_dim],
                "attention.indexer.wk.weight" => vec![indexer, dim],
                "attention.indexer.wq_b.weight" => vec![indexer_heads * indexer, dim],
                "attention.indexer.weights_proj.weight" => vec![indexer_heads, dim],
                "attention.indexer.k_norm.weight" | "attention.indexer.k_norm.bias" => {
                    vec![indexer]
                }
                "gate.weight" => vec![experts, dim],
                "router_biases" => vec![experts],
                "routed_expert_down_proj.weight" => vec![latent, dim],
                "routed_expert_up_proj.weight" => vec![dim, latent],
                "routed_expert_norm.weight" => vec![latent],
                "shared_experts.w1.weight" => vec![expert, dim],
                "shared_experts.w2.weight" => vec![dim, expert],
                "ffn.ffn.w1.weight" => vec![at("/hidden_dim"), dim],
                "ffn.ffn.w2.weight" => vec![dim, at("/hidden_dim")],
                // two 4-bit codes to a byte and a scale for every 32
                "experts.N.w1.weight" => vec![expert, latent / 2],
                "experts.N.w1.weight_scale" => vec![expert, latent / 32],
                "experts.N.w2.weight" => vec![latent, expert / 2],
                "experts.N.w2.weight_scale" => vec![latent, expert / 32],
                _ => vec![dim],
            }
        }
    }
}

/// The checkpoint the tests above load has the released files' tensors, and both have the sizes their configs give.
#[test]
fn tensors_are_those_published() -> anyhow::Result<()> {
    let tiny_params = params()?;
    let pattern = tiny_params["hybrid_layer_pattern"]
        .as_str()
        .expect("a pattern")
        .as_bytes();
    let layer = regex::Regex::new(r"^layers\.(\d+)\.")?;
    let nested = regex::Regex::new(r"(experts|transformer\.layers)\.\d+\.")?;
    let mut tiny = std::collections::BTreeSet::new();
    for (name, tensor) in weights()? {
        let name = layer.replace(&name, |found: &regex::Captures| {
            let index = found[1].parse::<usize>().expect("a number");
            format!("{} ", char::from(pattern[index]))
        });
        let name = nested.replace(&name, "$1.N.").into_owned();
        anyhow::ensure!(
            tensor.dims() == shape(&tiny_params, &name),
            "{name}: {tensor:?}"
        );
        tiny.insert(name);
    }
    for published in PUBLISHED {
        let params: Value = serde_json::from_str(published.params)?;
        let mut names = std::collections::BTreeSet::new();
        for line in published.tensors.lines() {
            let fields = line.split(" | ").collect::<Vec<_>>();
            let dims: Vec<usize> = serde_json::from_str(fields[2])?;
            anyhow::ensure!(dims == shape(&params, fields[0]), "{line}");
            names.insert(fields[0].to_string());
        }
        let differ = tiny.symmetric_difference(&names);
        let differ = differ.filter(|name| *name != OPTIONAL).collect::<Vec<_>>();
        anyhow::ensure!(differ.is_empty(), "only in one: {differ:?}");
    }
    Ok(())
}

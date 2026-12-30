//! The op matrix (`inference_tensor::op_matrix`) over whole models: each architecture's tiny random-weight checkpoint
//! loaded on a backend in F32, BF16 and F16, scoring one prompt through a prefill (row 0) and through decode steps from
//! `DECODE_FROM` (row 1), against the CPU's F32 scores. On Vulkan the entries also list the kernels a real model
//! dispatched and the ops it ran on the host, and on Metal the functions that read the GPU back during a forward.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use inference::{
    Model, ModelDType, MultimodalModelBuilder, PagedCacheSpec, PromptInput, PromptLogitsRequest,
    TextModelBuilder,
};
use inference_tensor::op_matrix::{
    Case, Entry, Inputs, LIMITS_UPDATE_ENV, apply_tolerances, check_gaps, cpu_gemm_sums_in_f16,
    sweep_models,
};
use inference_tensor::quantized::cpu_exact;
use inference_tensor::{DType, Device, Tensor};

#[path = "../../support/gemma3_tiny.rs"]
mod gemma3_support;
#[path = "../../support/llama_tiny.rs"]
mod llama_support;

mod diffusion;
mod embeddings;
mod extras;
mod layout;
mod multimodal;
mod recon;
mod speech;

const PROMPT_LEN: u32 = 40;
// the rows from here on score through decode steps in row 1
const DECODE_FROM: usize = 32;
// token ids below every tiny tokenizer's vocabulary
const TOKEN_SPAN: u32 = 60;
const TOKEN_STEP: u32 = 7;
const FIRST_TOKEN: u32 = 3;
// a random tiny model amplifies rounding by its own measure, so each backend is held to a multiple of the CPU's error
// for the same model and dtype; F32 to the CPU's F16 error (Vulkan's F32 multiplies f16 operands on matrix cores)
const BASELINE_FACTOR: f32 = 2.0;
// the pinned F16 limits come from a CPU that sums f16 products in f32; one that sums in f16 measures up to 2.8x them
const F16_SUMS_FACTOR: f32 = 3.0;
// the exact path's F32 paged and GGUF models are within 1.7e-6 of its reference; a cache rounded to f16 leaves 4e-5 up
const EXACT_F32_TOLERANCE: f32 = 1e-5;

// Gemma 3 refuses F16
const GEMMA3_DTYPES: &[DType] = &[DType::F32, DType::BF16];

pub(crate) type Build = fn() -> anyhow::Result<tempfile::TempDir>;

// (name, checkpoint, loads through the multimodal builder)
pub(crate) fn architectures() -> Vec<(&'static str, Build, bool)> {
    vec![
        ("llama", llama_support::tiny_llama_checkpoint, false),
        ("gemma3", gemma3_support::tiny_gemma3, true),
        (
            "qwen3_5",
            || {
                crate::qwen3_5_text_tiny::tiny_qwen3_5_text(
                    crate::qwen3_5_text_tiny::HEAD_DIM,
                    false,
                )
            },
            false,
        ),
        (
            "flash_next",
            || crate::qwen4exp_text_tiny::tiny_flash_next(crate::qwen4exp_text_tiny::DENSE_BUDGET),
            false,
        ),
        ("nemotron_h", crate::nemotron_h_tiny::checkpoint, false),
        (
            "kimi_linear",
            || crate::kimi_linear_tiny::checkpoint(crate::kimi_linear_tiny::KIND),
            false,
        ),
        (
            "falcon_h1",
            || {
                let weights = crate::falcon_h1_tiny::weights(false)?;
                crate::falcon_h1_tiny::checkpoint(
                    crate::falcon_h1_tiny::config(false, false),
                    &weights,
                )
            },
            false,
        ),
        (
            "ernie4_5_moe",
            crate::ernie4_5_tiny::tiny_ernie4_5_moe,
            false,
        ),
        (
            "rwkv7",
            || crate::rwkv_tiny::checkpoint(crate::rwkv_tiny::Kind::Rwkv7),
            false,
        ),
        (
            "rwkv6",
            || crate::rwkv_tiny::checkpoint(crate::rwkv_tiny::Kind::Rwkv6),
            false,
        ),
        (
            "arwkv",
            || crate::rwkv_tiny::checkpoint(crate::rwkv_tiny::Kind::Arwkv),
            false,
        ),
        (
            "qrwkv6",
            || crate::rwkv_tiny::checkpoint(crate::rwkv_tiny::Kind::Qrwkv6),
            false,
        ),
    ]
}

fn prompt() -> Vec<u32> {
    (0..PROMPT_LEN)
        .map(|i| FIRST_TOKEN + i * TOKEN_STEP % TOKEN_SPAN)
        .collect()
}

fn device_name(device: &Device) -> &'static str {
    if device.is_cuda() {
        "cuda:0"
    } else if device.is_vulkan() {
        "vulkan:0"
    } else if device.is_metal() {
        "metal:0"
    } else {
        "cpu"
    }
}

fn model_dtype(dtype: DType) -> ModelDType {
    match dtype {
        DType::BF16 => ModelDType::BF16,
        DType::F16 => ModelDType::F16,
        _ => ModelDType::F32,
    }
}

async fn load(
    dir: &Path,
    multimodal: bool,
    device: &str,
    dtype: ModelDType,
    paged: bool,
) -> anyhow::Result<Model> {
    let path = dir.to_string_lossy().to_string();
    if multimodal {
        let builder = MultimodalModelBuilder::new(path)
            .with_dtype(dtype)
            .with_device(device)
            .with_logging();
        let builder = if paged {
            builder.with_paged_attn(PagedCacheSpec::default())
        } else {
            builder
        };
        return Ok(builder.build().await?);
    }
    let builder = TextModelBuilder::new(path)
        .with_dtype(dtype)
        .with_device(device)
        .with_logging();
    let builder = if paged {
        builder.with_paged_attn(PagedCacheSpec::default())
    } else {
        builder
    };
    Ok(builder.build().await?)
}

// each scored position's log-prob of the next token, less their mean (the vocabulary's -ln(V) every row shares); zero
// for the prompt positions a decode run leaves unscored
async fn scores(model: &Model, decode_from: Option<usize>) -> anyhow::Result<Vec<f32>> {
    let scored = model
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from,
            model: None,
            prompt: PromptInput::Tokens(prompt()),
            output: Default::default(),
            audio: Vec::new(),
        })
        .await?;
    let row = &scored.token_logprobs[1..];
    let known = row.iter().flatten().count();
    anyhow::ensure!(
        known == row.len() - decode_from.unwrap_or(0),
        "scored {known} of {} positions",
        row.len()
    );
    let mean = row.iter().flatten().sum::<f32>() / known as f32;
    Ok(row.iter().map(|l| l.map_or(0.0, |l| l - mean)).collect())
}

fn run(
    rt: &tokio::runtime::Runtime,
    dir: &Path,
    multimodal: bool,
    paged: bool,
    i: &Inputs,
) -> inference_tensor::Result<Tensor> {
    // the reference: the CPU in F32, unpaged
    let (device, dtype, paged) = match i.is_reference() {
        true => ("cpu", ModelDType::F32, false),
        false => (device_name(i.device()), model_dtype(i.dtype()), paged),
    };
    let rows = rt
        .block_on(async {
            let model = load(dir, multimodal, device, dtype, paged).await?;
            anyhow::Ok([
                scores(&model, None).await?,
                scores(&model, Some(DECODE_FROM)).await?,
            ])
        })
        .map_err(|e| inference_tensor::Error::msg(format!("{e:#}")))?;
    let width = rows[0].len();
    if rows[1].len() != width {
        inference_tensor::bail!("decode scored {} rows, prefill {width}", rows[1].len());
    }
    Tensor::from_vec(rows.concat(), (2, width), &Device::Cpu)
}

pub(super) fn runtime() -> Arc<tokio::runtime::Runtime> {
    Arc::new(tokio::runtime::Runtime::new().expect("tokio runtime"))
}

/// Turns on the CPU's reference path, with an F32 cache, for the rest of this test's process.
fn exact_cpu() {
    crate::deepseek_v4_published_tiny::exact_cpu();
    assert!(
        cpu_exact(),
        "the switch was read before this test: run it alone"
    );
}

const LIMITS_HEADER: &str = "# Fixed per-case/dtype RMS error limits; regenerate on CPU with INFERENCE_MATRIX_LIMITS_UPDATE=1.";

// the pinned limits come from the default path, so an exact run never writes them
pub(super) fn updating_limits() -> bool {
    let updating = std::env::var_os(LIMITS_UPDATE_ENV).is_some() && !cpu_exact();
    assert!(
        !updating || !cpu_gemm_sums_in_f16(),
        "this CPU sums f16 products in f16, which widens every backend's F16 limits: write them on x86"
    );
    updating
}

pub(super) fn limits_path(suite: &str) -> String {
    format!(
        "{}/tests/fixtures/model_matrix/{suite}.limits",
        env!("CARGO_MANIFEST_DIR")
    )
}

pub(super) fn write_limits(cases: &[Case], suite: &str) {
    let mut rows: BTreeMap<(String, &'static str), f32> = BTreeMap::new();
    for case in cases {
        for &dtype in case.dtypes {
            rows.insert(
                (case.name.clone(), dtype.as_str()),
                case.tolerance_for(dtype),
            );
        }
    }
    let lines: Vec<String> = rows
        .into_iter()
        .map(|((case, dtype), limit)| format!("{case} {dtype} {limit:.4e}"))
        .collect();
    let path = limits_path(suite);
    let text = format!("{LIMITS_HEADER}\n{}\n", lines.join("\n"));
    std::fs::write(&path, text).unwrap_or_else(|e| panic!("writing {path}: {e}"));
}

fn apply_limits(
    device: &Device,
    cases: Vec<Case>,
    suite: &str,
    key_for: impl Fn(&str) -> String,
) -> Vec<Case> {
    let path = limits_path(suite);
    let raw = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!("reading {path}: {e} (generate with {LIMITS_UPDATE_ENV}=1 on CPU)")
    });
    let mut table: BTreeMap<(String, String), f32> = BTreeMap::new();
    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let (Some(case), Some(dtype), Some(val)) = (parts.next(), parts.next(), parts.next())
        else {
            panic!("malformed limit line in {path}: {line}");
        };
        let limit: f32 = val
            .parse()
            .unwrap_or_else(|e| panic!("bad limit `{val}` in {path}: {e}"));
        table.insert((case.to_string(), dtype.to_string()), limit);
    }
    let f16_factor = if device.is_cpu() && cpu_gemm_sums_in_f16() {
        F16_SUMS_FACTOR
    } else {
        1.0
    };
    cases
        .into_iter()
        .map(|mut case| {
            let key = key_for(&case.name);
            for &dtype in case.dtypes {
                let Some(&limit) = table.get(&(key.clone(), dtype.as_str().to_string())) else {
                    panic!(
                        "missing limit for {} {} in {path} (rerun CPU matrix with {LIMITS_UPDATE_ENV}=1)",
                        key,
                        dtype.as_str()
                    );
                };
                let factor = if dtype == DType::F16 { f16_factor } else { 1.0 };
                case = case.with_dtype_tolerance(dtype, factor * limit);
            }
            case
        })
        .collect()
}

/// The suite's pinned limits. On the exact path, each dtype's own instead, and an F32 run that is not the reference
/// itself (a paged or a quantized one) is held to [`EXACT_F32_TOLERANCE`].
pub(super) fn held_to_limits(
    device: &Device,
    cases: Vec<Case>,
    with_baseline: impl FnOnce(Vec<Case>, &[Entry]) -> Vec<Case>,
    suite: &str,
    key_for: impl Fn(&str) -> String,
) -> Vec<Case> {
    if !cpu_exact() {
        return apply_limits(device, cases, suite, key_for);
    }
    let mut cases = with_baseline(cases, &[]);
    for case in &mut cases {
        case.dtype_tolerances.retain(|(d, _)| *d != DType::F32);
        case.dtype_tolerances
            .push((DType::F32, EXACT_F32_TOLERANCE));
    }
    cases
}

pub(super) fn check_matrix(
    device: &Device,
    cases: Vec<Case>,
    with_baseline: impl FnOnce(Vec<Case>, &[Entry]) -> Vec<Case>,
    suite: &str,
    gap_name: &str,
) {
    let entries = if updating_limits() {
        let baseline = sweep_models(&Device::Cpu, &cases);
        let held = with_baseline(cases, &baseline);
        write_limits(&held, suite);
        if device.is_cpu() {
            apply_tolerances(baseline, &held)
        } else {
            sweep_models(device, &held)
        }
    } else {
        let held = held_to_limits(device, cases, with_baseline, suite, str::to_string);
        sweep_models(device, &held)
    };
    check_gaps(&entries, &gap_list(gap_name));
}

fn case_pairs(rt: &Arc<tokio::runtime::Runtime>) -> (Vec<Case>, Vec<Case>) {
    let mut eager_cases = Vec::new();
    let mut paged_cases = Vec::new();
    for (name, build, multimodal) in architectures() {
        let dir = Arc::new(build().unwrap_or_else(|e| panic!("building the tiny {name}: {e:#}")));
        let (rt_e, dir_e) = (Arc::clone(rt), Arc::clone(&dir));
        let mut eager = Case::new(format!("{name}_eager"), move |i| {
            run(&rt_e, dir_e.path(), multimodal, false, i)
        })
        .fixed_reference();
        let rt_p = Arc::clone(rt);
        let mut paged = Case::new(format!("{name}_paged"), move |i| {
            run(&rt_p, dir.path(), multimodal, true, i)
        })
        .share_reference_from(&eager);
        if name == "gemma3" {
            (eager.dtypes, paged.dtypes) = (GEMMA3_DTYPES, GEMMA3_DTYPES);
        }
        eager_cases.push(eager);
        paged_cases.push(paged);
    }
    (eager_cases, paged_cases)
}

// each case held to BASELINE_FACTOR times the CPU's eager error for its model and dtype
fn with_baseline(cases: Vec<Case>, baseline: &[Entry]) -> Vec<Case> {
    let cpu = |case: &str, dtype: DType| {
        let model = case.rsplit_once('_').map_or(case, |(model, _)| model);
        baseline
            .iter()
            .find(|e| e.case == format!("{model}_eager") && e.dtype == Some(dtype))
            .and_then(|e| e.measured)
    };
    cases
        .into_iter()
        .map(|mut case| {
            for dtype in [DType::F32, DType::BF16, DType::F16] {
                let from = if dtype == DType::F32 {
                    DType::F16
                } else {
                    dtype
                };
                if let Some(err) = cpu(&case.name, from) {
                    case = case.with_dtype_tolerance(dtype, BASELINE_FACTOR * err);
                }
            }
            case
        })
        .collect()
}

fn gap_list(backend: &str) -> String {
    format!(
        "{}/tests/fixtures/model_matrix/{backend}.gaps",
        env!("CARGO_MANIFEST_DIR")
    )
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;
const WEIGHT_SEED: u64 = 0x1304_2026;

fn fnv1a(name: &str) -> u64 {
    name.bytes().fold(FNV_OFFSET, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME)
    })
}

/// Deterministic fan-in scaled weights seeded by tensor name, so CPU, CUDA and Vulkan see identical weights.
#[derive(Clone, Default)]
pub(super) struct SeededWeights {
    pub(super) unchecked: std::collections::HashMap<String, Vec<usize>>,
}

impl SeededWeights {
    pub(super) fn with_unchecked(pairs: impl IntoIterator<Item = (String, Vec<usize>)>) -> Self {
        Self {
            unchecked: pairs.into_iter().collect(),
        }
    }

    pub(super) fn tensor(
        shape: &inference_tensor::Shape,
        name: &str,
        dtype: DType,
        dev: &Device,
    ) -> inference_tensor::Result<Tensor> {
        use rand::{Rng as _, SeedableRng as _, rngs::StdRng};
        use rand_distr::{Distribution as _, Normal};

        let dims = shape.dims();
        let n = shape.elem_count();
        let mut rng = StdRng::seed_from_u64(WEIGHT_SEED ^ fnv1a(name));
        let is_positive_scale = name.ends_with("running_var")
            || (dims.len() == 1
                && (name.ends_with(".weight")
                    || name.ends_with(".gamma")
                    || name.ends_with(".scale")));
        let data: Vec<f32> = if is_positive_scale {
            (0..n).map(|_| rng.random_range(0.8f32..1.2f32)).collect()
        } else if dims.len() >= 2 {
            let fan_in: usize = dims[1..].iter().product::<usize>().max(1);
            let std = 1.0 / (fan_in as f32).sqrt();
            let normal = Normal::new(0.0f32, std).map_err(inference_tensor::Error::wrap)?;
            (0..n).map(|_| normal.sample(&mut rng)).collect()
        } else {
            let normal = Normal::new(0.0f32, 0.05f32).map_err(inference_tensor::Error::wrap)?;
            (0..n).map(|_| normal.sample(&mut rng)).collect()
        };
        Tensor::from_vec(data, shape.clone(), &Device::Cpu)?
            .to_dtype(dtype)?
            .to_device(dev)
    }
}

impl inference_tensor::nn::var_builder::SimpleBackend for SeededWeights {
    fn get(
        &self,
        s: inference_tensor::Shape,
        name: &str,
        _: inference_tensor::nn::Init,
        dtype: DType,
        dev: &Device,
    ) -> inference_tensor::Result<Tensor> {
        Self::tensor(&s, name, dtype, dev)
    }

    fn get_unchecked(
        &self,
        name: &str,
        dtype: DType,
        dev: &Device,
    ) -> inference_tensor::Result<Tensor> {
        let Some(shape) = self.unchecked.get(name) else {
            inference_tensor::bail!("no unchecked shape registered for {name}");
        };
        Self::tensor(&shape.as_slice().into(), name, dtype, dev)
    }

    fn contains_tensor(&self, _: &str) -> bool {
        true
    }
}

impl inference_quant::TensorShapes for SeededWeights {
    fn tensor_shapes(&self) -> std::collections::HashMap<String, Vec<usize>> {
        self.unchecked.clone()
    }
}

pub(super) fn seeded_input(
    shape: &[usize],
    seed: u64,
    dtype: DType,
    dev: &Device,
) -> inference_tensor::Result<Tensor> {
    use rand::{SeedableRng as _, rngs::StdRng};
    use rand_distr::{Distribution as _, Normal};

    let n: usize = shape.iter().product();
    let mut rng = StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0f32, 0.5f32).map_err(inference_tensor::Error::wrap)?;
    let data: Vec<f32> = (0..n).map(|_| normal.sample(&mut rng)).collect();
    Tensor::from_vec(data, shape, &Device::Cpu)?
        .to_dtype(dtype)?
        .to_device(dev)
}

pub(super) fn seeded_unit_input(
    shape: &[usize],
    seed: u64,
    dtype: DType,
    dev: &Device,
) -> inference_tensor::Result<Tensor> {
    use rand::{Rng as _, SeedableRng as _, rngs::StdRng};

    let n: usize = shape.iter().product();
    let mut rng = StdRng::seed_from_u64(seed);
    let data: Vec<f32> = (0..n).map(|_| rng.random_range(0.0f32..1.0f32)).collect();
    Tensor::from_vec(data, shape, &Device::Cpu)?
        .to_dtype(dtype)?
        .to_device(dev)
}

// paged attention on its own list, where the build has a paged backend for the device (a CUDA build has none on the
// CPU, and the loader turns paging off there)
fn check(device: &Device, backend: &str) {
    let rt = runtime();
    let (eager_cases, paged_cases) = case_pairs(&rt);
    let paged_supported = inference_nn::utils::paged_attn_supported_on(device);
    let (eager_entries, paged) = if updating_limits() {
        let baseline = sweep_models(&Device::Cpu, &eager_cases);
        let eager = with_baseline(eager_cases, &baseline);
        write_limits(&eager, "model");
        let paged = paged_supported.then(|| with_baseline(paged_cases, &baseline));
        let eager_entries = if device.is_cpu() {
            apply_tolerances(baseline, &eager)
        } else {
            sweep_models(device, &eager)
        };
        (eager_entries, paged)
    } else {
        let eager = held_to_limits(device, eager_cases, with_baseline, "model", str::to_string);
        let paged = paged_supported.then(|| {
            held_to_limits(device, paged_cases, with_baseline, "model", |name| {
                let model = name.rsplit_once('_').map_or(name, |(model, _)| model);
                format!("{model}_eager")
            })
        });
        (sweep_models(device, &eager), paged)
    };
    check_gaps(&eager_entries, &gap_list(backend));
    if let Some(paged) = paged {
        check_gaps(
            &sweep_models(device, &paged),
            &gap_list(&format!("{backend}-paged")),
        );
    }
}

#[test]
fn cpu_model_matrix_matches_its_gap_list() {
    check(&Device::Cpu, "cpu");
}

#[test]
fn exact_cpu_model_matrix_matches_its_gap_list() {
    exact_cpu();
    check(&Device::Cpu, "cpu-exact");
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_model_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    check(&device, "cuda");
}

#[cfg(feature = "metal")]
#[test]
fn metal_model_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_metal(0) else {
        eprintln!("skipping: no Metal device");
        return;
    };
    check(&device, "metal");
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_model_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_vulkan(0) else {
        eprintln!("skipping: no Vulkan device");
        return;
    };
    let vendor = inference_tensor::op_matrix::vendor(&device);
    check(&device, &format!("vulkan-{vendor}"));
}

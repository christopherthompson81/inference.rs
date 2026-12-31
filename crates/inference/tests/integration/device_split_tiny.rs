//! Every tiny generative checkpoint with its layers divided between the GPU and the CPU, or its experts in host memory,
//! answers as on one device.
#![cfg(feature = "cuda")]

use std::path::Path;

use inference::{GgufModelBuilder, Model, ModelDType, PagedCacheSpec, TextModelBuilder};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::quantized::gguf_file;

use crate::published_tiny::{FIXTURES, GGUF, quantized_experts};
use crate::tiny_models::{
    Fault, Load, Medium, Split, Steps, TinyModel, answer, apart, assert_no_new_faults,
    assert_no_new_faults_shard, layers, load, media_answer, positions_apart, prompt, prompt_scores,
};

const AT_ONCE: usize = 12;
const DEVICE: &str = "cuda:0";
const TOLERANCE: f32 = 2e-3;
const LARGEST_TOLERANCE: f32 = 3e-2;
const PROMPT_TOKENS: usize = 24;
const STEPS: usize = 3;
const MEDIA_STEPS: usize = 2;

// models that load on one device alone, and how they say so
const REFUSED: &[(&str, &str)] = &[
    ("hrm_text", "loops over its layers runs on one device"),
    ("inkling2", "its layers cannot be split"),
    ("inkling2_text", "its layers cannot be split"),
    ("metis16", "loops over its layers runs on one device"),
    ("nanbeige", "loops over its layers runs on one device"),
];
const GAPS: &[(&str, &str)] = &[];
const OFFLOAD_GAPS: &[(&str, &str)] = &[
    (
        "mimo_v2_flash",
        "its experts are 16 wide, no whole block of a GGUF type",
    ),
    (
        "qwen3_moe_fp8",
        "the fixture's writer does not read its FP8 experts",
    ),
    (
        "qwen3_moe_modelopt_fp8",
        "the fixture's writer does not read its FP8 experts",
    ),
];
const CACHED_EXPERTS: usize = 2;
const PAGED_CONTEXT: usize = 256;
const OFFLOADED_TOLERANCE: f32 = 5e-2;

struct Answers {
    prompt: Vec<f32>,
    decoded: Steps,
    media: Steps,
}

impl Answers {
    /// How far the prompt's furthest position, the decode steps and the media answer are from another load's.
    fn apart(&self, other: &Self) -> [f32; 3] {
        let prompt = positions_apart(&self.prompt, &other.prompt, PROMPT_TOKENS);
        [
            prompt.into_iter().fold(0.0, f32::max),
            apart(&self.decoded, &other.decoded),
            apart(&self.media, &other.media),
        ]
    }

    /// As [`Self::apart`], each prompt position and answer from the nearer of two loads.
    fn apart_from_nearer(&self, a: &Self, b: &Self) -> [f32; 3] {
        let of = |other: &Self| positions_apart(&self.prompt, &other.prompt, PROMPT_TOKENS);
        let prompt = std::iter::zip(of(a), of(b)).map(|(a, b)| a.min(b));
        let ([_, decoded_a, media_a], [_, decoded_b, media_b]) = (self.apart(a), self.apart(b));
        [
            prompt.fold(0.0, f32::max),
            decoded_a.min(decoded_b),
            media_a.min(media_b),
        ]
    }
}

async fn answers(model: &Model, medium: Medium) -> anyhow::Result<Answers> {
    Ok(Answers {
        prompt: prompt_scores(model, prompt(0, PROMPT_TOKENS)).await?,
        decoded: answer(model, &prompt(0, PROMPT_TOKENS), STEPS).await?,
        media: match medium.is_read() {
            true => media_answer(model, medium, MEDIA_STEPS).await?,
            false => vec![vec![(0, 0.0)]],
        },
    })
}

/// The larger rounding allowed where the GPU alone and the CPU alone already differ by it.
fn tolerance(alone: f32) -> f32 {
    alone.clamp(TOLERANCE, LARGEST_TOLERANCE)
}

async fn faults(model: TinyModel) -> Vec<Fault> {
    let named = |what: &str| format!("{} {what}", model.name);
    let on = async |dir: &Path, device: Option<&'static str>, split: Option<Split>| {
        let how = Load {
            device,
            paged: split.is_some(),
            split,
            ..Load::default()
        };
        answers(&load(dir, model.medium, how).await?, model.medium).await
    };
    let alone = async {
        let dir = (model.build)()?;
        let layers = layers(dir.path())?;
        anyhow::ensure!(layers > 1, "one layer has no border");
        let gpu = on(dir.path(), Some(DEVICE), None).await?;
        let cpu = on(dir.path(), None, None).await?;
        anyhow::Ok((gpu, cpu, layers, dir))
    };
    let (gpu, cpu, layers, dir) = match alone.await {
        Ok(alone) => alone,
        Err(e) => return vec![(named("alone"), format!("{e:#}"))],
    };
    let allowed = gpu.apart(&cpu).map(tolerance);
    let refusal = REFUSED.iter().find(|(name, _)| *name == model.name);
    let border = layers.div_ceil(2);
    let mut faults = Vec::new();
    for split in [Split::GpuFirst(border), Split::CpuFirst(border)] {
        let what = match (on(dir.path(), Some(DEVICE), Some(split)).await, refusal) {
            (Err(e), Some((_, refusal))) if format!("{e:#}").contains(refusal) => continue,
            (Err(e), _) => format!("{e:#}"),
            (Ok(_), Some(_)) => "splits: take it off the refused".to_string(),
            (Ok(split), None) => {
                // each layer rounds as its device does
                let [prompt, decoded, media] = split.apart_from_nearer(&gpu, &cpu);
                let off = [prompt, decoded, media];
                if std::iter::zip(off, allowed).all(|(off, allowed)| off <= allowed) {
                    continue;
                }
                format!(
                    "the prompt off by {prompt:.1e}, decoding by {decoded:.1e}, media by {media:.1e}"
                )
            }
        };
        faults.push((named(&format!("{split:?}")), what));
    }
    faults
}

async fn device_split_shard(shard: usize) -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        eprintln!("SKIP: no CUDA device");
        return Ok(());
    }
    // the default f16 cache rounds by more
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    assert_no_new_faults_shard(shard, 2, AT_ONCE, GAPS, faults).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_split_across_gpu_and_cpu_answers_as_on_one_0() -> anyhow::Result<()> {
    device_split_shard(0).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_split_across_gpu_and_cpu_answers_as_on_one_1() -> anyhow::Result<()> {
    device_split_shard(1).await
}

/// Whether the model's fixture has a GGUF with experts, the format whose experts host memory holds.
fn expert_gguf(name: &str) -> anyhow::Result<bool> {
    let gguf = Path::new(FIXTURES).join(name).join(GGUF);
    if !gguf.exists() {
        return Ok(false);
    }
    let content = gguf_file::Content::read(&mut std::fs::File::open(gguf)?)?;
    let mut names = content.tensor_infos.keys();
    Ok(names.any(|name| name.ends_with("_exps.weight")))
}

async fn offloaded_apart(name: &str) -> anyhow::Result<f32> {
    let dir = tempfile::tempdir()?;
    quantized_experts(name, dir.path())?;
    let scores = async |device: Option<&str>, cached: Option<usize>| {
        let files = vec![GGUF.to_string()];
        let mut builder = GgufModelBuilder::new(dir.path().to_string_lossy(), files)
            .with_dtype(ModelDType::F32)
            .with_prefix_cache_n(None);
        builder = match device {
            None => builder.with_force_cpu(),
            Some(device) => builder.with_device(device).with_paged_attn(PagedCacheSpec {
                context_len: Some(PAGED_CONTEXT),
                ..PagedCacheSpec::default()
            }),
        };
        if let Some(cached) = cached {
            builder = builder.with_moe_expert_cache(cached);
        }
        prompt_scores(&builder.build().await?, prompt(0, PROMPT_TOKENS)).await
    };
    let offloaded = scores(Some(DEVICE), Some(CACHED_EXPERTS)).await?;
    let mut nearer = vec![f32::INFINITY; PROMPT_TOKENS];
    for device in [Some(DEVICE), None] {
        let resident = scores(device, None).await?;
        let apart = positions_apart(&resident, &offloaded, PROMPT_TOKENS);
        nearer = std::iter::zip(nearer, apart)
            .map(|(a, b)| a.min(b))
            .collect();
    }
    // a near tie of a router moves single positions
    nearer.sort_by(f32::total_cmp);
    Ok(nearer[PROMPT_TOKENS / 2])
}

async fn offload_faults(model: TinyModel) -> Vec<Fault> {
    let name = model.name;
    let what = match expert_gguf(&name) {
        Ok(true) => match offloaded_apart(&name).await {
            Ok(off) if off <= OFFLOADED_TOLERANCE => return Vec::new(),
            Ok(off) => format!("the prompt off by {off:.1e}"),
            Err(e) => format!("{e:#}"),
        },
        Ok(false) => return Vec::new(),
        Err(e) => format!("{e:#}"),
    };
    vec![(name, what)]
}

/// All layers on the GPU, their experts in host memory but for a few.
#[tokio::test(flavor = "multi_thread")]
async fn a_model_with_offloaded_experts_answers_as_with_resident_ones() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        eprintln!("SKIP: no CUDA device");
        return Ok(());
    }
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    assert_no_new_faults(AT_ONCE, OFFLOAD_GAPS, offload_faults).await
}

/// Latent caches and indexer keys have no CPU kernels in a CUDA build, so a drafter is refused beside CPU layers.
#[tokio::test]
async fn drafting_names_the_cpu_layers_it_cannot_serve() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        eprintln!("SKIP: no CUDA device");
        return Ok(());
    }
    for dir in [
        crate::glm_moe_dsa_tiny::build_tiny_glm_dsa_with_mtp(PAGED_CONTEXT, true, true)?,
        crate::glm5_next_tiny::build_tiny_glm5_next(true)?,
    ] {
        let split = TextModelBuilder::new(dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_paged_attn(PagedCacheSpec {
                context_len: Some(PAGED_CONTEXT),
                ..PagedCacheSpec::default()
            })
            .with_device_layers(vec!["0:2".to_string()])
            .with_builtin_mtp(Some(1));
        let Err(refusal) = split.build().await else {
            anyhow::bail!("a drafter attached beside CPU layers");
        };
        let refusal = format!("{refusal:#}");
        anyhow::ensure!(refusal.contains("layers on the CPU"), "{refusal}");
    }
    Ok(())
}

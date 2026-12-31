//! Every tiny generative checkpoint quantized while loading scores on the GPU as on the CPU, and in Q8_0 close to the
//! checkpoint itself. In AFQ8 it scores close to the checkpoint on the CPU and on Metal.
#![cfg_attr(not(feature = "cuda"), allow(dead_code))]

use std::collections::BTreeSet;
use std::path::Path;

use inference::{IsqType, Model};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use regex::Regex;
use serde_json::Value;

use crate::tiny_models::{
    Fault, Load, TinyModel, answer, assert_no_new_faults, layers, load, positions_apart, prompt,
    prompt_scores,
};

const AT_ONCE: usize = 8;
const DEVICE: &str = "cuda:0";
const PROMPT_TOKENS: usize = 24;
const DECODED: usize = 2;
const TYPES: [(&str, IsqType); 2] = [("Q4_K", IsqType::Q4K), ("Q8_0", IsqType::Q8_0)];
// the kernels round activations to 8 bits, each device its own way: 0.02 for the median model
const TOLERANCE: f32 = 0.2;
// 0.12 for the model it moves most, and 0.2 for one in FP8, whose own layers round activations as AFQ's do not
const AFQ_TOLERANCE: f32 = 0.25;
// models that BF16 alone, unquantized, moves by 0.1 to 0.3
const SENSITIVE: &[(&str, f32)] = &[
    ("flash_next", 0.35),
    ("inkling2", 0.45),
    ("inkling2_text", 0.45),
    ("kimi_k3_text", 0.7),
];
// the least any quantized load moves the scores
const QUANTIZED: f32 = 1e-3;
// what a layer multiplies by, but for routers and the small projections beside them
const MATRICES: &str = r"\.(q|k|v|o|out|qkv|gate|up|down|gate_up)_proj(\.weight)?$";
// a speech encoder's layers, named as a decoder's
const ENCODER: &str = "encoder.";

const GAPS: &[(&str, &str)] = &[];

struct Scored {
    layers: usize,
    text: Vec<f32>,
}

impl Scored {
    async fn of(loaded: &Model) -> anyhow::Result<Self> {
        let status: Value = serde_json::from_str(&loaded.calibration_status_json(b"{}").await?)?;
        Ok(Self {
            layers: status["layers"].as_u64().unwrap_or(0) as usize,
            text: prompt_scores(loaded, prompt(0, PROMPT_TOKENS)).await?,
        })
    }

    /// How far the middle one of the positions is from another load's: a near tie of a router moves single ones.
    fn apart(&self, other: &Self) -> f32 {
        let mut positions = positions_apart(&self.text, &other.text, PROMPT_TOKENS);
        positions.sort_by(f32::total_cmp);
        positions[PROMPT_TOKENS / 2]
    }
}

async fn quantized(
    model: &TinyModel,
    dir: &Path,
    isq: Option<IsqType>,
    device: Option<&'static str>,
) -> anyhow::Result<Model> {
    let how = Load {
        device,
        isq,
        ..Load::default()
    };
    load(dir, model.medium, how).await
}

async fn scored(
    model: &TinyModel,
    dir: &Path,
    isq: Option<IsqType>,
    device: Option<&'static str>,
) -> anyhow::Result<Scored> {
    Scored::of(&quantized(model, dir, isq, device).await?).await
}

/// The matrices of the checkpoint's decoder layers, a layer's experts as one.
fn matrices(dir: &Path) -> anyhow::Result<usize> {
    let expert = Regex::new(r"experts\.\d+\.")?;
    let matrix = Regex::new(MATRICES)?;
    // the layers past the last are a draft head's
    let layers = layers(dir)?;
    let mut names = BTreeSet::new();
    for file in std::fs::read_dir(dir)? {
        let path = file?.path();
        if path.extension().is_none_or(|kind| kind != "safetensors") {
            continue;
        }
        // SAFETY: nothing writes the test's own checkpoint while it is read
        let file = unsafe { inference_tensor::safetensors::MmapedSafetensors::new(path)? };
        names.extend(
            file.tensors()
                .into_iter()
                .map(|(name, _)| name)
                .filter(|name| {
                    inference_quant::layer_index_from_prefix(name)
                        .is_some_and(|layer| layer < layers)
                        && matrix.is_match(name)
                        && !name.starts_with(ENCODER)
                }),
        );
    }
    let names = names.iter().map(|name| expert.replace(name, "experts."));
    Ok(names.collect::<BTreeSet<_>>().len())
}

async fn faults(model: TinyModel) -> Vec<Fault> {
    let named = |what: &str| format!("{} {what}", model.name);
    let plain = async {
        let dir = (model.build)()?;
        let matrices = matrices(dir.path())?;
        anyhow::Ok((scored(&model, dir.path(), None, None).await?, matrices, dir))
    };
    let (plain, matrices, dir) = match plain.await {
        Ok(plain) => plain,
        Err(e) => return vec![(named("unquantized"), format!("{e:#}"))],
    };
    let sensitive = SENSITIVE.iter().find(|(name, _)| *name == model.name);
    let tolerance = sensitive.map_or(TOLERANCE, |(_, tolerance)| *tolerance);
    let mut faults = Vec::new();
    for (name, isq) in TYPES {
        let mut fault = |what: String| faults.push((named(name), what));
        let cpu = scored(&model, dir.path(), Some(isq), None).await;
        let gpu = scored(&model, dir.path(), Some(isq), Some(DEVICE)).await;
        let (cpu, gpu) = match (cpu, gpu) {
            (Ok(cpu), Ok(gpu)) => (cpu, gpu),
            (Err(e), _) => {
                fault(format!("on the CPU: {e:#}"));
                continue;
            }
            (_, Err(e)) => {
                fault(format!("on the GPU: {e:#}"));
                continue;
            }
        };
        if cpu.layers != gpu.layers || cpu.layers < matrices {
            let (cpu, gpu) = (cpu.layers, gpu.layers);
            fault(format!(
                "quantizes {cpu} matrices on the CPU and {gpu} on the GPU, of {matrices}"
            ));
        }
        let devices = cpu.apart(&gpu);
        if devices > tolerance {
            fault(format!("the devices {devices:.1e} apart"));
        }
        for (device, load) in [("CPU", &cpu), ("GPU", &gpu)] {
            let moved = plain.apart(load);
            if moved < QUANTIZED {
                fault(format!("scores as the checkpoint on the {device}"));
            } else if isq == IsqType::Q8_0 && moved > tolerance {
                fault(format!("{moved:.1e} from the checkpoint on the {device}"));
            }
        }
    }
    faults
}

async fn afq_moves(model: &TinyModel, device: Option<&'static str>) -> anyhow::Result<f32> {
    let dir = (model.build)()?;
    let plain = scored(model, dir.path(), None, device).await?;
    let afq = quantized(model, dir.path(), Some(IsqType::AFQ8), device).await?;
    let steps = answer(&afq, &prompt(0, PROMPT_TOKENS), DECODED).await?;
    anyhow::ensure!(steps.len() == DECODED, "decodes {} tokens", steps.len());
    Ok(plain.apart(&Scored::of(&afq).await?))
}

async fn afq_faults(model: TinyModel, device: Option<&'static str>) -> Vec<Fault> {
    let what = match afq_moves(&model, device).await {
        Ok(moved) if moved <= AFQ_TOLERANCE => return Vec::new(),
        Ok(moved) => format!("{moved:.1e} from the checkpoint"),
        Err(e) => format!("{e:#}"),
    };
    vec![(format!("{} AFQ8", model.name), what)]
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_in_afq_scores_as_its_checkpoint() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    assert_no_new_faults(AT_ONCE, GAPS, |model| afq_faults(model, None)).await
}

#[cfg(feature = "metal")]
#[tokio::test(flavor = "multi_thread")]
async fn a_model_in_afq_scores_as_its_checkpoint_on_metal() -> anyhow::Result<()> {
    assert_no_new_faults(AT_ONCE, GAPS, |model| {
        afq_faults(model, Some(crate::tiny_models::METAL))
    })
    .await
}

#[cfg(feature = "cuda")]
async fn isq_both_devices_shard(shard: usize) -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        eprintln!("SKIP: no CUDA device");
        return Ok(());
    }
    // the default f16 cache rounds by more
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    crate::tiny_models::assert_no_new_faults_shard(shard, 2, AT_ONCE, GAPS, faults).await
}

#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread")]
async fn a_model_quantized_while_loading_scores_alike_on_both_devices_0() -> anyhow::Result<()> {
    isq_both_devices_shard(0).await
}

#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread")]
async fn a_model_quantized_while_loading_scores_alike_on_both_devices_1() -> anyhow::Result<()> {
    isq_both_devices_shard(1).await
}

//! LiquidAI's bidirectional LFM2 checkpoints, tiny and in their published layouts: the embedder, ColBERT and the
//! masked LM against their repositories' own code (scripts/lfm2_tiny_reference.py regenerates the fixtures).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use inference::{
    EmbeddingModelBuilder, EmbeddingRequestBuilder, IsqType, ModelDType, UqffEmbeddingModelBuilder,
};
use inference_models_ssm::{lfm2::Config, lfm2_bidirectional::Lfm2BidirectionalModel};
use inference_nn::{device_map::DummyDeviceMapper, model::NormalLoadingMetadata};
use inference_quant::ShardedSafeTensors;
use inference_tensor::{D, DType, Device, Tensor, safetensors};

#[path = "../support/traces.rs"]
mod traces;
use traces::uqff_files;

use crate::tiny_harness::max_abs_diff;

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/lfm2_tiny");
const WEIGHTS: &str = "model.safetensors";
// of the largest value, which is 47 for the logits
const CPU_REL_TOL: f32 = 1e-5;
const CUDA_REL_TOL: f32 = 2e-3;
// a mistake the script tried must move its output by this many times the loosest tolerance
const VISIBLE: f32 = 50.0;

#[derive(serde::Deserialize)]
pub struct Golden {
    prompts: Vec<Vec<u32>>,
    /// which of a prompt's output rows `outputs` keeps
    rows: Vec<Vec<u32>>,
    outputs: Vec<Vec<Vec<f32>>>,
    /// how far each mistake moves some value
    wrong: std::collections::BTreeMap<String, f32>,
}

fn fixture(name: &str) -> PathBuf {
    Path::new(FIXTURES).join(name)
}

pub fn golden(checkpoint: &Path) -> anyhow::Result<Golden> {
    let path = checkpoint.join("golden.json");
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}

pub fn devices() -> Vec<Device> {
    let mut devices = vec![Device::Cpu];
    if cfg!(feature = "cuda") {
        devices.extend(Device::new_cuda(0).ok());
    }
    devices
}

pub fn assert_matches(
    name: &str,
    golden: &Golden,
    device: &Device,
    cuda_tol: f32,
    ours: &[Vec<f32>],
) {
    let largest = golden
        .outputs
        .iter()
        .flatten()
        .flatten()
        .fold(0f32, |m, v| m.max(v.abs()));
    let tol = if device.is_cpu() {
        CPU_REL_TOL
    } else {
        cuda_tol
    };
    let worst = golden
        .outputs
        .iter()
        .zip(ours)
        .map(|(reference, ours)| max_abs_diff(&reference.concat(), ours))
        .fold(0f32, f32::max);
    eprintln!("{name} on {device:?}: off by {worst:.3e}, largest value {largest:.3e}");
    assert!(
        worst < tol * largest,
        "{name} on {device:?} is off by {worst}"
    );
    for (mistake, by) in &golden.wrong {
        assert!(
            *by > VISIBLE * CUDA_REL_TOL * largest,
            "{name} hides {mistake}: {by}"
        );
    }
}

/// A checkpoint's encoder and its tensors on `device`.
fn load(
    checkpoint: &Path,
    device: &Device,
) -> anyhow::Result<(
    Lfm2BidirectionalModel,
    std::collections::HashMap<String, Tensor>,
)> {
    let config: Config =
        serde_json::from_str(&std::fs::read_to_string(checkpoint.join("config.json"))?)?;
    let tensors = safetensors::load(checkpoint.join(WEIGHTS), device)?;
    let vb = ShardedSafeTensors::wrap(tensors.clone(), DType::F32, device.clone());
    let metadata = NormalLoadingMetadata {
        paged_kv: None,
        mapper: Box::new(DummyDeviceMapper {
            nm_device: device.clone(),
        }),
        loading_isq: false,
        real_device: device.clone(),
        multi_progress: Arc::new(inference_nn::utils::progress::new_multi_progress()),
        matformer_slicing_config: None,
        rope_pairing: None,
    };
    Ok((Lfm2BidirectionalModel::new(&config, vb, metadata)?, tensors))
}

/// The golden's rows of each prompt's states times `head`, in unit length if asked.
fn read_states(
    golden: &Golden,
    model: &Lfm2BidirectionalModel,
    head: &Tensor,
    unit: bool,
) -> anyhow::Result<Vec<Vec<f32>>> {
    golden
        .prompts
        .iter()
        .zip(&golden.rows)
        .map(|(prompt, rows)| {
            let ids = Tensor::new(prompt.as_slice(), head.device())?.unsqueeze(0)?;
            let states = model.forward(&ids)?.squeeze(0)?;
            let rows = Tensor::new(rows.as_slice(), head.device())?;
            let out = states
                .index_select(&rows, 0)?
                .matmul(&head.to_dtype(DType::F32)?.t()?)?;
            let out = match unit {
                true => out.broadcast_div(&out.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?)?,
                false => out,
            };
            Ok(out.flatten_all()?.to_vec1()?)
        })
        .collect()
}

/// The masked LM's logits at the golden's rows.
pub fn masked_lm_logits(
    checkpoint: &Path,
    golden: &Golden,
    device: &Device,
) -> anyhow::Result<Vec<Vec<f32>>> {
    let (model, tensors) = load(checkpoint, device)?;
    // the head is tied to the token rows
    let head = &tensors["lfm2.embed_tokens.weight"];
    read_states(golden, &model, head, false)
}

/// ColBERT's unit vectors at the golden's rows.
pub fn colbert_vectors(
    checkpoint: &Path,
    golden: &Golden,
    device: &Device,
) -> anyhow::Result<Vec<Vec<f32>>> {
    let (model, _) = load(checkpoint, device)?;
    let dense = safetensors::load(checkpoint.join("1_Dense").join(WEIGHTS), device)?;
    read_states(golden, &model, &dense["linear.weight"], true)
}

#[test]
fn the_masked_lm_matches_its_published_code() -> anyhow::Result<()> {
    let checkpoint = fixture("encoder");
    let golden = golden(&checkpoint)?;
    for device in devices() {
        let logits = masked_lm_logits(&checkpoint, &golden, &device)?;
        assert_matches("encoder", &golden, &device, CUDA_REL_TOL, &logits);
    }
    Ok(())
}

#[test]
fn colbert_token_vectors_match_its_published_code() -> anyhow::Result<()> {
    let checkpoint = fixture("colbert");
    let golden = golden(&checkpoint)?;
    for device in devices() {
        let vectors = colbert_vectors(&checkpoint, &golden, &device)?;
        assert_matches("colbert", &golden, &device, CUDA_REL_TOL, &vectors);
    }
    Ok(())
}

/// The fixture beside the tiny tokenizer.
fn checkpoint(name: &str) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let copy = |from: &Path| -> anyhow::Result<()> {
        for entry in std::fs::read_dir(from)? {
            let path = entry?.path();
            let to = dir.path().join(path.strip_prefix(from)?);
            if path.is_file() {
                std::fs::copy(&path, to)?;
                continue;
            }
            std::fs::create_dir(&to)?;
            for file in std::fs::read_dir(&path)? {
                let file = file?;
                std::fs::copy(file.path(), to.join(file.file_name()))?;
            }
        }
        Ok(())
    };
    copy(&fixture(name))?;
    for file in ["tokenizer.json", "tokenizer_config.json"] {
        std::fs::copy(fixture(file), dir.path().join(file))?;
    }
    Ok(dir)
}

fn builder(dir: &Path, device: &Device) -> EmbeddingModelBuilder {
    let builder = EmbeddingModelBuilder::new(dir.to_string_lossy()).with_dtype(ModelDType::F32);
    match device {
        Device::Cpu => builder.with_force_cpu(),
        _ => builder.with_device("cuda:0"),
    }
}

/// Every prompt in one request, so the engine batches what it can.
async fn embed(model: &inference::Model, prompts: &[Vec<u32>]) -> anyhow::Result<Vec<Vec<f32>>> {
    let request = prompts
        .iter()
        .fold(EmbeddingRequestBuilder::new(), |request, prompt| {
            request.add_tokens(prompt.clone())
        })
        .build()?;
    let response = serde_json::to_value(model.generate_embeddings(request).await?)?;
    response["data"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|row| Ok(serde_json::from_value(row["embedding"].clone())?))
        .collect()
}

#[tokio::test]
async fn embeddings_match_the_published_code() -> anyhow::Result<()> {
    let golden = golden(&fixture("embedding"))?;
    let dir = checkpoint("embedding")?;
    for device in devices() {
        let model = builder(dir.path(), &device).build().await?;
        let alone = embed(&model, &golden.prompts).await?;
        assert_matches("embedding", &golden, &device, CUDA_REL_TOL, &alone);
        let twice = [golden.prompts.as_slice(), &golden.prompts].concat();
        let batched = embed(&model, &twice).await?;
        assert_matches(
            "embedding",
            &golden,
            &device,
            CUDA_REL_TOL,
            &batched[..alone.len()],
        );
        assert_matches(
            "embedding",
            &golden,
            &device,
            CUDA_REL_TOL,
            &batched[alone.len()..],
        );
    }
    Ok(())
}

#[tokio::test]
async fn a_quantized_embedder_and_its_uqff_embed_alike() -> anyhow::Result<()> {
    let prompts = golden(&fixture("embedding"))?.prompts;
    let dir = checkpoint("embedding")?;
    let uqff = tempfile::tempdir()?;
    let quantized = builder(dir.path(), &Device::Cpu)
        .with_isq(IsqType::Q8_0)
        .write_uqff(uqff.path().join(WEIGHTS).with_extension("uqff"))
        .build()
        .await?;
    let expected = embed(&quantized, &prompts).await?;
    drop(quantized);
    let written = uqff_files(uqff.path())?;
    anyhow::ensure!(!written.is_empty(), "no UQFF written");
    let reloaded =
        UqffEmbeddingModelBuilder::new(dir.path().to_string_lossy(), vec![written[0].clone()])
            .into_inner()
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .build()
            .await?;
    assert_eq!(embed(&reloaded, &prompts).await?, expected);
    Ok(())
}

// an embeddings response has room for one vector an input
#[tokio::test]
async fn colbert_is_refused_as_an_embedder() -> anyhow::Result<()> {
    let dir = checkpoint("colbert")?;
    let Err(error) = builder(dir.path(), &Device::Cpu).build().await else {
        anyhow::bail!("ColBERT loaded as an embedder");
    };
    let error = format!("{error:#}");
    assert!(error.contains("a vector per token"), "{error}");
    Ok(())
}

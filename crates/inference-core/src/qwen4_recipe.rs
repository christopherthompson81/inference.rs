//! A Qwen4 GGUF of float weights (ggml-org's BF16) loads as its light recipe: the per-tensor types of our R4 quant by
//! rule, weighed by the repo's imatrix when it has one, written once into the recipe cache. R4 itself also runs GPTQ
//! from Hessians, which takes a calibration pass; the light recipe is R4 without that (qwen4exp investigation Run 110).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use inference_quant::requantize::{Quantizer, RequantizePlan, requantize_gguf, writable_type};
use inference_tensor::Device;
use inference_tensor::quantized::GgmlDType;
use inference_tensor::quantized::gguf_file::{self, Value};
use regex::Regex;

/// R4's rules (the first a tensor's name matches sets its type): routed gate/up IQ4_KS, down Q5_K, the shared experts,
/// GDN projections, head and embedding Q6_K, router and convs F32, PLE projections and indexer BF16, the rest Q8_0.
pub const QWEN4_LIGHT_RECIPE: &[(&str, &str)] = &[
    (r"ffn_(gate|up)_exps\.weight", "iq4_ks"),
    (r"ffn_down_exps\.weight", "q5_k"),
    (r"ffn_(gate|up|down)_shexp\.weight", "q6_k"),
    (r"attn_qkv_gate\.weight", "q6_k"),
    (r"^token_embd\.weight", "q6_k"),
    (r"^output\.weight", "q6_k"),
    (r"ffn_gate_inp.*", "f32"),
    (r"ssm_conv1d.*", "f32"),
    (r"ple_(key|value|conv1d).*", "bf16"),
    (r"indexer\.(q|k)_proj\.weight", "bf16"),
    (r"per_layer_token_embd\.weight", "q8_0"),
    (r"\.weight$", "q8_0"),
];

const ARCHITECTURE: &str = "qwen4exp";
const IMATRIX_PREFIX: &str = "imatrix";
const GGUF_SUFFIX: &str = ".gguf";
// a file name the cache keys on changes with what it holds: bumping this rebuilds every cached recipe
const RECIPE_VERSION: u32 = 1;
const RECIPE_STEM: &str = "qwen4-light";
const PARTIAL_SUFFIX: &str = ".partial";
// the recipe's size against the BF16 source's (40.3 of 103.5 GiB), rounded up
const RECIPE_SHARE_NUMERATOR: u64 = 2;
const RECIPE_SHARE_DENOMINATOR: u64 = 5;
// 64-bit FNV-1a, stable across builds (std's hasher is not)
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv(hash: u64, bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(hash, |h, &b| (h ^ u64::from(b)).wrapping_mul(FNV_PRIME))
}

/// A Qwen4 GGUF whose weights are all float, and the imatrix beside it when there is one.
pub struct Qwen4FloatGguf {
    pub gguf: PathBuf,
    pub imatrix: Option<PathBuf>,
}

/// Whether the GGUF at `path` is a Qwen4 (`qwen4exp`) one whose tensors are all float.
pub fn is_qwen4_float_gguf(path: &Path) -> Result<bool> {
    let mut file = std::fs::File::open(path)?;
    let content = gguf_file::Content::read(&mut file)
        .with_context(|| format!("reading `{}`", path.display()))?;
    let architecture = match content.metadata.get("general.architecture") {
        Some(Value::String(name)) => name.as_str(),
        _ => return Ok(false),
    };
    Ok(architecture == ARCHITECTURE
        && content.tensor_infos.values().all(|info| {
            matches!(
                info.ggml_dtype,
                GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16
            )
        }))
}

/// The float Qwen4 GGUF `filename` names in `model_id` (a directory or a Hugging Face repo, fetched as a GGUF load
/// would) with the repo's imatrix; `None` for anything else, a sharded file among them.
pub fn qwen4_float_gguf(
    model_id: &str,
    filename: &str,
    token_source: &crate::TokenSource,
    revision: Option<&str>,
) -> Result<Option<Qwen4FloatGguf>> {
    if filename.contains(';') || !filename.ends_with(GGUF_SUFFIX) {
        return Ok(None);
    }
    let is_imatrix = |name: &str| {
        Path::new(name)
            .file_name()
            .is_some_and(|f| f.to_string_lossy().starts_with(IMATRIX_PREFIX))
            && name.ends_with(GGUF_SUFFIX)
    };
    let local = Path::new(model_id);
    if local.is_dir() {
        let gguf = local.join(filename);
        if !gguf.is_file() || !is_qwen4_float_gguf(&gguf)? {
            return Ok(None);
        }
        let imatrix = std::fs::read_dir(local)?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .find(|p| {
                p.file_name()
                    .is_some_and(|f| is_imatrix(&f.to_string_lossy()))
            });
        return Ok(Some(Qwen4FloatGguf { gguf, imatrix }));
    }
    let revision = revision.unwrap_or("main");
    let api = crate::pipeline::hf::build_api(token_source, true)
        .map_err(anyhow::Error::msg)?
        .repo(hf_hub::Repo::with_revision(
            model_id.to_string(),
            hf_hub::RepoType::Model,
            revision.to_string(),
        ));
    let id = Path::new(model_id);
    let files = crate::pipeline::hf::list_repo_files(&api, id, true, revision)
        .map_err(anyhow::Error::msg)?;
    if !files.iter().any(|f| f == filename) {
        return Ok(None);
    }
    let gguf =
        crate::pipeline::hf::get_file(&api, id, filename, revision).map_err(anyhow::Error::msg)?;
    if !is_qwen4_float_gguf(&gguf)? {
        return Ok(None);
    }
    let imatrix = files
        .iter()
        .find(|f| is_imatrix(f))
        .map(|f| crate::pipeline::hf::get_file(&api, id, f, revision).map_err(anyhow::Error::msg))
        .transpose()?;
    Ok(Some(Qwen4FloatGguf { gguf, imatrix }))
}

/// Where the light recipe of `source` is cached under `root`: keyed on the source's and imatrix's names and sizes, so
/// another release, imatrix or recipe version builds its own.
pub fn qwen4_recipe_path(source: &Qwen4FloatGguf, root: &Path) -> Result<PathBuf> {
    let mut hash = fnv(FNV_OFFSET, &RECIPE_VERSION.to_le_bytes());
    for path in std::iter::once(&source.gguf).chain(&source.imatrix) {
        hash = fnv(
            hash,
            path.file_name().unwrap_or_default().as_encoded_bytes(),
        );
        hash = fnv(hash, &std::fs::metadata(path)?.len().to_le_bytes());
    }
    Ok(root.join(format!("{RECIPE_STEM}-{hash:016x}{GGUF_SUFFIX}")))
}

/// Room the recipe takes, at most.
pub fn qwen4_recipe_bytes(source: &Qwen4FloatGguf) -> Result<u64> {
    Ok(std::fs::metadata(&source.gguf)?.len() * RECIPE_SHARE_NUMERATOR / RECIPE_SHARE_DENOMINATOR)
}

/// The light recipe's plan, quantizing on `gpu` where its quantizers cover a type.
pub fn qwen4_recipe_plan(source: &Qwen4FloatGguf, gpu: Option<Device>) -> Result<RequantizePlan> {
    let rules = QWEN4_LIGHT_RECIPE
        .iter()
        .map(|&(pattern, ty)| Ok((Regex::new(pattern)?, writable_type(ty)?)))
        .collect::<Result<Vec<_>>>()?;
    let imatrix = source
        .imatrix
        .as_deref()
        .map(inference_quant::requantize::load_imatrix)
        .transpose()?;
    Ok(RequantizePlan {
        rules,
        imatrix,
        quantizer: Quantizer::IkLlama,
        reuse: Vec::new(),
        only: None,
        gpu,
        hessians: None,
        hessian_weights_only: false,
        gptq_damp: 0.0,
        report_hessians: None,
        checkpoint: None,
    })
}

/// Writes the light recipe of `source` to `path` unless it is there; a failed build leaves no file behind.
pub fn ensure_qwen4_recipe(
    source: &Qwen4FloatGguf,
    path: &Path,
    gpu: Option<Device>,
) -> Result<()> {
    if path.is_file() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let partial = path.with_extension(format!("gguf{PARTIAL_SUFFIX}"));
    tracing::info!(
        "Writing the light recipe of `{}` to `{}` (once; later loads read it)",
        source.gguf.display(),
        path.display()
    );
    let start = std::time::Instant::now();
    let plan = qwen4_recipe_plan(source, gpu)?;
    let summary = requantize_gguf(&source.gguf, &partial, &plan, |i, n, name| {
        tracing::debug!("[{}/{n}] {name}", i + 1);
    });
    if let Err(error) = summary {
        let _ = std::fs::remove_file(&partial);
        return Err(error.into());
    }
    std::fs::rename(&partial, path)?;
    tracing::info!(
        "Wrote the light recipe in {:.0} s",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_tensor::quantized::gguf_file::{
        TensorEntry, metadata_bytes, write_header, write_tensor_data,
    };

    // GGUF file type ids and one 32-value row's bytes in each
    const F32: (u32, usize) = (0, 128);
    const BF16: (u32, usize) = (30, 64);
    const Q8_0: (u32, usize) = (8, 34);

    fn gguf(
        dir: &Path,
        architecture: &str,
        (ggml_dtype, size_in_bytes): (u32, usize),
    ) -> Result<PathBuf> {
        let path = dir.join(format!("{architecture}-{ggml_dtype}.gguf"));
        let mut file = std::fs::File::create(&path)?;
        let name = Value::String(architecture.to_string());
        let kv = metadata_bytes(&[("general.architecture", &name)])?;
        let entries = [TensorEntry {
            name: "blk.0.ffn_down_exps.weight",
            dims: &[32],
            ggml_dtype,
            size_in_bytes,
        }];
        write_header(&mut file, 1, &kv, &entries)?;
        write_tensor_data(&mut file, &vec![0u8; size_in_bytes])?;
        Ok(path)
    }

    #[test]
    fn only_a_float_qwen4_gguf_takes_the_light_recipe() -> Result<()> {
        let dir = tempfile::tempdir()?;
        assert!(is_qwen4_float_gguf(&gguf(dir.path(), ARCHITECTURE, BF16)?)?);
        assert!(is_qwen4_float_gguf(&gguf(dir.path(), ARCHITECTURE, F32)?)?);
        assert!(!is_qwen4_float_gguf(&gguf(
            dir.path(),
            ARCHITECTURE,
            Q8_0
        )?)?);
        assert!(!is_qwen4_float_gguf(&gguf(dir.path(), "qwen35moe", BF16)?)?);
        Ok(())
    }

    #[test]
    fn the_light_recipe_rules_parse() -> Result<()> {
        let plan = qwen4_recipe_plan(
            &Qwen4FloatGguf {
                gguf: PathBuf::new(),
                imatrix: None,
            },
            None,
        )?;
        assert_eq!(plan.rules.len(), QWEN4_LIGHT_RECIPE.len());
        Ok(())
    }
}

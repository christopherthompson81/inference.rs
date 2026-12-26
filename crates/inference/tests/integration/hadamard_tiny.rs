//! A GGUF whose weights are stored folded with a signed Hadamard rotation (`prism.hadamard.*`) answers as the same model
//! stored plainly, whichever way a layer reads its weight.

use std::path::Path;

use inference::{GgufModelBuilder, LogitsOutput, ModelDType, PromptInput, PromptLogitsRequest};
use inference_quant::GgufArchive;
use inference_tensor::{
    D, Device, Tensor,
    quantized::{
        GgmlDType, QTensor,
        gguf_file::{self, Value},
    },
};

use crate::hf_convert_tiny::qwen35;
use crate::tiny_harness::convert_hf_to_gguf;

const PLAIN: &str = "plain.gguf";
const FOLDED: &str = "folded.gguf";
const HEAD: &str = "output.weight";
const EMBEDDING: &str = "token_embd.weight";
const BLOCK: usize = 16;
const WIDTHS: [usize; 3] = [32, 48, 64];
// of `qwen35`'s linear attention: two value heads for each key head
const KEY_HEADS: usize = 2;
const VALUE_HEADS_PER_KEY: usize = 2;
const PROMPT_TOKENS: usize = 24;
const DECODE_FROM: usize = 12;
const DENSE_TOLERANCE: f32 = 1e-3;
#[cfg(feature = "metal")]
const METAL: &str = "metal:0";
#[cfg(feature = "metal")]
const METAL_F16_TOLERANCE: f32 = 2e-2;
// the kernels of a quantized weight round its activations to 8 bits, rotated or not
const PACKED_TOLERANCE: f32 = 0.08;

fn sign(at: usize) -> f32 {
    match (at * at / 3 + at) % 3 {
        0 => -1.0,
        _ => 1.0,
    }
}

fn hadamard(row: &mut [f32]) {
    for block in row.as_chunks_mut::<BLOCK>().0 {
        let entry = |i: usize, j: usize| match (i & j).count_ones() % 2 {
            0 => block[j],
            _ => -block[j],
        };
        *block = std::array::from_fn(|i| {
            (0..BLOCK).map(|j| entry(i, j)).sum::<f32>() / (BLOCK as f32).sqrt()
        });
    }
}

// where column `at` of the tiled value heads stands once they are grouped by key head
fn grouped(at: usize, width: usize) -> usize {
    let size = width / (KEY_HEADS * VALUE_HEADS_PER_KEY);
    let (head, inside) = (at / size, at % size);
    let (nth, key) = (head / KEY_HEADS, head % KEY_HEADS);
    (key * VALUE_HEADS_PER_KEY + nth) * size + inside
}

fn mapped_rows(weight: &Tensor, map: impl Fn(&[f32]) -> Vec<f32>) -> anyhow::Result<Tensor> {
    let rows = weight.to_vec2::<f32>()?;
    let mapped = rows.iter().flat_map(|row| map(row)).collect::<Vec<_>>();
    Ok(Tensor::from_vec(mapped, weight.dims(), &Device::Cpu)?)
}

fn fold(name: &str, weight: &Tensor) -> anyhow::Result<Tensor> {
    mapped_rows(weight, |row| {
        let mut folded = row.to_vec();
        if name.contains(".ssm_out.") {
            (0..row.len()).for_each(|at| folded[grouped(at, row.len())] = row[at]);
        }
        (folded.iter_mut().enumerate()).for_each(|(at, value)| *value *= sign(at));
        hadamard(&mut folded);
        folded
    })
}

fn unfold(name: &str, weight: &Tensor) -> anyhow::Result<Tensor> {
    mapped_rows(weight, |row| {
        let mut plain = row.to_vec();
        hadamard(&mut plain);
        (plain.iter_mut().enumerate()).for_each(|(at, value)| *value *= sign(at));
        if name.contains(".ssm_out.") {
            plain = (0..row.len())
                .map(|at| plain[grouped(at, row.len())])
                .collect();
        }
        plain
    })
}

fn is_folded(name: &str) -> bool {
    let matmuls = [".attn_", ".ffn_", ".ssm_out."];
    let norm = name.contains("norm");
    name == HEAD || name == EMBEDDING || (!norm && matmuls.iter().any(|part| name.contains(part)))
}

fn declaration(folded: &[String], tied: bool) -> Vec<(&'static str, Value)> {
    let strings = |names: Vec<&str>| {
        Value::Array(names.iter().map(|n| Value::String(n.to_string())).collect())
    };
    let text = |value: &str| Value::String(value.to_string());
    let (inverse, forward): (Vec<_>, Vec<_>) = folded
        .iter()
        .map(String::as_str)
        .partition(|&name| name == EMBEDDING);
    let signs = WIDTHS.iter().flat_map(|&width| (0..width).map(sign));
    vec![
        ("prism.hadamard.version", Value::U32(1 + u32::from(tied))),
        ("prism.hadamard.tied_output", Value::Bool(tied)),
        ("prism.hadamard.block_size", Value::U32(BLOCK as u32)),
        (
            "prism.hadamard.transform",
            text("normalized-sylvester-walsh-hadamard"),
        ),
        ("prism.hadamard.axis", text("input-last-dimension")),
        ("prism.hadamard.sign_mode", text("explicit")),
        (
            "prism.hadamard.sign_widths",
            Value::Array(WIDTHS.iter().map(|&w| Value::I32(w as i32)).collect()),
        ),
        (
            "prism.hadamard.sign_values",
            Value::Array(signs.map(|s| Value::I32(s as i32)).collect()),
        ),
        ("prism.hadamard.weight_names", strings(forward)),
        ("prism.hadamard.inverse_weight_names", strings(inverse)),
        ("prism.hadamard.gdn_v_grouped", Value::Bool(true)),
    ]
}

/// Writes `converted` twice to `dir`: with its matrices folded and stored as `stored` where their width allows, and as
/// the plain F32 weights those stand for.
fn write_pair(converted: &Path, dir: &Path, stored: GgmlDType, tied: bool) -> anyhow::Result<()> {
    let archive = GgufArchive::open_file(converted)?;
    let mut names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    names.retain(|name| !tied || name != HEAD);
    names.sort();
    let (mut plain, mut folded) = (Vec::new(), Vec::new());
    for name in &names {
        let tensor = archive.load_qtensor(name, &Device::Cpu)?;
        if !is_folded(name) {
            folded.push(archive.load_qtensor(name, &Device::Cpu)?);
            plain.push(tensor);
            continue;
        }
        let rotated = fold(name, &tensor.dequantize(&Device::Cpu)?)?;
        let whole = rotated.dim(D::Minus1)?.is_multiple_of(stored.block_size());
        let ty = if whole { stored } else { GgmlDType::F32 };
        let packed = QTensor::quantize(&rotated, ty)?;
        let meant = unfold(name, &packed.dequantize(&Device::Cpu)?)?;
        plain.push(QTensor::quantize(&meant, GgmlDType::F32)?);
        folded.push(packed);
    }
    let rotated = names.iter().filter(|name| is_folded(name)).cloned();
    let declared = declaration(&rotated.collect::<Vec<_>>(), tied);
    for (file, tensors, extra) in [(PLAIN, plain, &[][..]), (FOLDED, folded, &declared[..])] {
        let metadata = archive.metadata().iter();
        let metadata = metadata
            .map(|(key, value)| (key.as_str(), value))
            .chain(extra.iter().map(|(key, value)| (*key, value)))
            .collect::<Vec<_>>();
        let tensors = names.iter().map(String::as_str).zip(&tensors);
        let mut file = std::fs::File::create(dir.join(file))?;
        gguf_file::write(&mut file, &metadata, &tensors.collect::<Vec<_>>())?;
    }
    Ok(())
}

async fn scores(
    dir: &Path,
    file: &str,
    checkpoint: &Path,
    device: Option<&str>,
    dtype: ModelDType,
) -> anyhow::Result<Vec<f32>> {
    let builder = GgufModelBuilder::new(dir.to_string_lossy(), vec![file])
        .with_tok_model_id(checkpoint.to_string_lossy())
        .with_dtype(dtype);
    let model = match device {
        Some(device) => builder.with_device(device),
        None => builder.with_force_cpu(),
    }
    .build()
    .await?;
    // a prompt's full logits, then the tokens past `DECODE_FROM` scored by decode steps
    let mut values = Vec::new();
    for (output, decode_from) in [
        (LogitsOutput::Logits, None),
        (LogitsOutput::Logprobs, Some(DECODE_FROM)),
    ] {
        let scored = model
            .prompt_logits(PromptLogitsRequest {
                reference: None,
                record_from: None,
                decode_from,
                model: None,
                prompt: PromptInput::Tokens((0..PROMPT_TOKENS).map(|t| t as u32 * 7).collect()),
                output,
                audio: Vec::new(),
            })
            .await?;
        values.extend(scored.logits.unwrap_or_default());
        values.extend(scored.token_logprobs.into_iter().flatten());
    }
    Ok(values)
}

async fn assert_folded_answers_as_plain(
    device: Option<&str>,
    dtype: ModelDType,
    dense_tolerance: f32,
) -> anyhow::Result<()> {
    let checkpoint = qwen35()?;
    let converted = tempfile::tempdir()?;
    let converted = converted.path().join(PLAIN);
    convert_hf_to_gguf(checkpoint.path(), &converted, "default")?;
    for (stored, tied, tolerance) in [
        (GgmlDType::F32, false, dense_tolerance),
        (GgmlDType::Q8_0, false, PACKED_TOLERANCE),
        (GgmlDType::Q8_0, true, PACKED_TOLERANCE),
    ] {
        let dir = tempfile::tempdir()?;
        let config = checkpoint.path().join("config.json");
        let mut values: serde_json::Value = serde_json::from_slice(&std::fs::read(&config)?)?;
        values["tie_word_embeddings"] = tied.into();
        std::fs::write(&config, values.to_string())?;
        write_pair(&converted, dir.path(), stored, tied)?;
        let plain = scores(dir.path(), PLAIN, checkpoint.path(), device, dtype).await?;
        let folded = scores(dir.path(), FOLDED, checkpoint.path(), device, dtype).await?;
        assert_eq!(plain.len(), folded.len());
        assert!(plain.len() > 2 * PROMPT_TOKENS);
        let apart = plain.iter().zip(&folded).map(|(a, b)| (a - b).abs());
        let worst = apart.max_by(f32::total_cmp).unwrap_or(f32::NAN);
        println!("{device:?} {stored:?} tied {tied}: off by {worst:.1e}");
        assert!(
            worst < tolerance,
            "{device:?} {stored:?} tied {tied}: off by {worst:.1e}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn folded_weights_answer_as_plain_ones() -> anyhow::Result<()> {
    assert_folded_answers_as_plain(None, ModelDType::F32, DENSE_TOLERANCE).await
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn folded_weights_answer_as_plain_ones_on_cuda() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        eprintln!("SKIP: no CUDA device");
        return Ok(());
    }
    assert_folded_answers_as_plain(
        Some(crate::tiny_models::CUDA),
        ModelDType::F32,
        DENSE_TOLERANCE,
    )
    .await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn folded_weights_answer_as_plain_ones_on_metal() -> anyhow::Result<()> {
    assert_folded_answers_as_plain(Some(METAL), ModelDType::F32, DENSE_TOLERANCE).await?;
    assert_folded_answers_as_plain(Some(METAL), ModelDType::F16, METAL_F16_TOLERANCE).await
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn folded_weights_answer_as_plain_ones_on_vulkan() -> anyhow::Result<()> {
    if crate::tiny_models::vulkan_at_once().is_none() {
        return Ok(());
    }
    assert_folded_answers_as_plain(
        Some(crate::tiny_models::VULKAN),
        ModelDType::F32,
        DENSE_TOLERANCE,
    )
    .await
}

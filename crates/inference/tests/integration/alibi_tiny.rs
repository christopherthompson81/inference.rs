//! ALiBi over the paged cache: long prompts whole and in chunks, side by side, and from a kept prefix, against the CPU's
//! eager attention. Jais's layers with random weights, six heads as wide as the kernels take.

use std::path::Path;

use inference::{
    MemoryGpuConfig, Model, ModelDType, PagedAttentionMetaBuilder, PagedCacheType, TextModelBuilder,
};
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};
use serde_json::json;

use crate::{
    published_tiny,
    tiny_harness::{near_one, rand_tensor},
    tiny_models::{Steps, answer, apart, differing, prompt},
};

const FIXTURE: &str = "jais";
const HEADS: usize = 6;
const HEAD_DIM: usize = 64;
const HIDDEN: usize = HEADS * HEAD_DIM;
const FEED_FORWARD: usize = 96;
const LAYERS: usize = 2;
const VOCAB: usize = 272;
const POSITIONS: usize = 4096;
const CONTEXT: usize = 8192;
const SEED: u64 = 7;
const CHUNK: usize = 256;
const STEPS: usize = 6;
// past f16's exact integers
const LONG: usize = 2600;
// a scaling by the sequence's length answers by what a chunk has seen, so these prompts run whole
const TRAINED: usize = 300;
const PAST_TRAINED: usize = 700;
const SHORT: usize = 37;
const TURN: usize = 40;
const GPU: Option<&str> = if cfg!(feature = "cuda") {
    Some("cuda:0")
} else if cfg!(feature = "metal") {
    Some("metal:0")
} else {
    None
};
const CPU_TOLERANCE: f32 = 1e-3;
const GPU_TOLERANCE: f32 = 5e-2;
const QUANTIZED_TOLERANCE: f32 = 2e-1;
const KEPT_PREFIXES: usize = 16;

fn checkpoint(scaling: serde_json::Value) -> anyhow::Result<tempfile::TempDir> {
    let edit = json!({
        "n_embd": HIDDEN, "n_head": HEADS, "n_inner": FEED_FORWARD, "n_layer": LAYERS, "n_positions": POSITIONS,
        "alibi_scaling": scaling, "mup_scale_qk_dot_by_d": false, "mup_embeddings_scale": 1.0,
        "mup_output_alpha": 1.0, "mup_width_scale": 1.0,
    });
    let dir = published_tiny::checkpoint(FIXTURE, Some(&edit))?;
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut tensors: Vec<(String, Tensor)> = Vec::new();
    let mut random = |name: String, shape: &[usize], std: f32| -> anyhow::Result<()> {
        let tensor = match name.contains("ln_") && name.ends_with("weight") {
            true => near_one(&mut rng, shape, std)?,
            false => rand_tensor(&mut rng, shape, std)?,
        };
        tensors.push((name, tensor));
        Ok(())
    };
    random("transformer.wte.weight".into(), &[VOCAB, HIDDEN], 1.0)?;
    random("lm_head.weight".into(), &[VOCAB, HIDDEN], 0.1)?;
    random("transformer.ln_f.weight".into(), &[HIDDEN], 0.1)?;
    random("transformer.ln_f.bias".into(), &[HIDDEN], 0.1)?;
    let std = (HIDDEN as f32).sqrt().recip();
    for layer in 0..LAYERS {
        // Conv1D: [in, out]
        for (name, inputs, outputs) in [
            ("attn.c_attn", HIDDEN, 3 * HIDDEN),
            ("attn.c_proj", HIDDEN, HIDDEN),
            ("mlp.c_fc", HIDDEN, FEED_FORWARD),
            ("mlp.c_fc2", HIDDEN, FEED_FORWARD),
            ("mlp.c_proj", FEED_FORWARD, HIDDEN),
        ] {
            let name = format!("transformer.h.{layer}.{name}");
            random(format!("{name}.weight"), &[inputs, outputs], std)?;
            random(format!("{name}.bias"), &[outputs], 0.1)?;
        }
        for name in ["ln_1", "ln_2"] {
            let name = format!("transformer.h.{layer}.{name}");
            random(format!("{name}.weight"), &[HIDDEN], 0.1)?;
            random(format!("{name}.bias"), &[HIDDEN], 0.1)?;
        }
    }
    let tensors = tensors
        .into_iter()
        .collect::<std::collections::HashMap<_, _>>();
    inference_tensor::safetensors::save(&tensors, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

#[derive(Clone, Copy, Debug)]
struct Paged {
    dtype: DType,
    cache: PagedCacheType,
    chunked: bool,
}

async fn eager(dir: &Path) -> anyhow::Result<Model> {
    let builder = TextModelBuilder::new(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_prefix_cache_n(None);
    Ok(builder.build().await?)
}

async fn paged(dir: &Path, how: Paged, kept: Option<usize>) -> anyhow::Result<Model> {
    let cache = PagedAttentionMetaBuilder::default()
        .with_gpu_memory(MemoryGpuConfig::ContextSize(CONTEXT))
        .with_paged_cache_type(how.cache)
        .build()?;
    let mut builder = TextModelBuilder::new(dir.to_string_lossy())
        .with_dtype(match how.dtype {
            DType::F16 => ModelDType::F16,
            DType::BF16 => ModelDType::BF16,
            _ => ModelDType::F32,
        })
        .with_paged_attn(cache)
        .with_prefix_cache_n(kept);
    builder = match GPU {
        Some(gpu) => builder.with_device(gpu),
        None => builder.with_force_cpu(),
    };
    if how.chunked {
        builder = builder
            .with_max_prefill_chunk_tokens(CHUNK)
            .with_max_num_batched_tokens(CHUNK);
    }
    Ok(builder.build().await?)
}

async fn answers(model: &Model, prompts: &[Vec<u32>], at_once: bool) -> Vec<anyhow::Result<Steps>> {
    if at_once {
        let asked = prompts.iter().map(|prompt| answer(model, prompt, STEPS));
        return futures::future::join_all(asked).await;
    }
    let mut answers = Vec::new();
    for prompt in prompts {
        answers.push(answer(model, prompt, STEPS).await);
    }
    answers
}

/// The dtypes and caches of this build's paged attention, each with how far it may stray.
fn ways(chunked: bool) -> Vec<(Paged, f32)> {
    let way = |dtype, cache| Paged {
        dtype,
        cache,
        chunked,
    };
    if GPU.is_none() {
        return vec![(way(DType::F32, PagedCacheType::Auto), CPU_TOLERANCE)];
    }
    let q8 = PagedCacheType::Quant { k: 8, v: 8 };
    vec![
        (way(DType::F32, PagedCacheType::Auto), GPU_TOLERANCE),
        (way(DType::F16, PagedCacheType::Auto), GPU_TOLERANCE),
        (way(DType::F16, q8), QUANTIZED_TOLERANCE),
    ]
}

fn runs_here() -> bool {
    !cfg!(feature = "cuda") || Device::new_cuda(0).is_ok()
}

#[tokio::test]
async fn long_prompts_read_the_paged_cache_as_the_eager_one() -> anyhow::Result<()> {
    if !runs_here() {
        return Ok(());
    }
    // keys and values rounded to f16 on the CPU would hide more than CPU_TOLERANCE
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let mut faults = Vec::new();
    for (scaling, longest, chunks) in [
        (json!(null), LONG, &[false, true][..]),
        (json!({"type": "linear", "factor": 2.0}), LONG, &[true]),
        (
            json!({"type": "linear", "train_seq_len": TRAINED}),
            PAST_TRAINED,
            &[false],
        ),
    ] {
        let dir = checkpoint(scaling.clone())?;
        let prompts = [prompt(0, longest), prompt(5, SHORT), prompt(3, longest / 2)];
        let expected = answers(&eager(dir.path()).await?, &prompts, false).await;
        for &chunked in chunks {
            for (how, tolerance) in ways(chunked) {
                let model = paged(dir.path(), how, None).await?;
                for at_once in [false, true] {
                    let given = answers(&model, &prompts, at_once).await;
                    for (i, (expected, given)) in expected.iter().zip(&given).enumerate() {
                        let label = format!("{scaling} prompt {i} at once={at_once} {how:?}");
                        if let (Ok(expected), Ok(given)) = (expected, given) {
                            eprintln!("{label}: off by {:.1e}", apart(expected, given));
                        }
                        let fault = differing(expected, given, tolerance);
                        faults.extend(fault.map(|fault| format!("{label}: {fault}")));
                    }
                }
            }
        }
    }
    anyhow::ensure!(faults.is_empty(), "{}", faults.join("\n"));
    Ok(())
}

#[tokio::test]
async fn a_kept_prefix_is_read_as_a_whole_prompt() -> anyhow::Result<()> {
    if !runs_here() {
        return Ok(());
    }
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let dir = checkpoint(json!(null))?;
    let text = prompt(0, LONG);
    let prompts = [LONG - 2 * TURN, LONG - TURN, LONG].map(|len| text[..len].to_vec());
    let expected = answers(&eager(dir.path()).await?, &prompts, false).await;
    let mut faults = Vec::new();
    for (how, tolerance) in ways(false) {
        let model = paged(dir.path(), how, Some(KEPT_PREFIXES)).await?;
        for (i, (expected, prompt)) in expected.iter().zip(&prompts).enumerate() {
            let given = answer(&model, prompt, STEPS).await;
            let fault = differing(expected, &given, tolerance);
            faults.extend(fault.map(|fault| format!("turn {i} {how:?}: {fault}")));
        }
        let hits: usize = model
            .cache_stats()?
            .data
            .iter()
            .map(|stats| stats.prefix_cache_hits)
            .sum();
        anyhow::ensure!(
            hits == prompts.len() - 1,
            "{how:?}: {hits} prefixes were read"
        );
    }
    anyhow::ensure!(faults.is_empty(), "{}", faults.join("\n"));
    Ok(())
}

//! Token prompts that go on from, cut and repeat one another, scored with prefixes kept as without.

use std::path::Path;

use inference::{
    MemoryGpuConfig, Model, ModelDType, MultimodalModelBuilder, PagedAttentionMetaBuilder,
    TextModelBuilder,
};
use serde_json::{Value, json};
use tokio::task::JoinSet;

use crate::model_matrix::{Build, architectures};
use crate::tiny_models::logged;
#[cfg(feature = "vulkan")]
use crate::tiny_models::{
    Fault, Load, Medium, TinyModel, Tolerances, VULKAN, assert_no_new_faults, differing,
    media_answer, tolerance, vulkan_at_once,
};
use crate::{local_attention_tiny, published_tiny};

const TOP: usize = 8;
// the keys and values kept on the CPU are f16, as are the operands of CUDA's prompt attention
pub(crate) const TOLERANCE: f64 = if cfg!(feature = "cuda") { 5e-2 } else { 1e-2 };
// past the tiny models' windows and the blocks a prefix is kept in
pub(crate) const PROMPT_LEN: usize = 75;
const TURN: usize = 20;
const TEXT: &str = "Describe what the picture shows from left to right, then from top to bottom. ";
const TEXT_REPEATS: usize = 12;
const CONTEXT: usize = 1024;
const KEPT_PREFIXES: usize = 16;
const AT_ONCE: usize = 4;
// recurrent state alone, which only paged attention keeps, in prompts longer than these
const KEEPS_NOTHING: [&str; 4] = ["rwkv7", "rwkv6", "arwkv", "qrwkv6"];
#[cfg(feature = "vulkan")]
const VULKAN_TOLERANCE: f32 = 1e-3;
// a tail reads the kept keys and values from the f16 cache: these models move as far on the CPU between an f16 and an
// f32 one
#[cfg(feature = "vulkan")]
const VULKAN_TOLERANCES: Tolerances = &[
    (
        5e-3,
        &[
            "deepseek_v32",
            "glm_moe_dsa",
            "glm_moe_dsa_fp8",
            "hy4_flash",
            "small_vlm/hy4_flash_vl",
        ],
    ),
    (1e-1, &["dots3"]),
    // the int8 activations of its MXFP4 experts widen the cache's rounding
    (1e-2, &["nemochonk", "nemochonk_vl"]),
];
// its loader takes no prefix cache
#[cfg(feature = "vulkan")]
const KEEPS_NO_PREFIX: &str = "llama4";
#[cfg(feature = "vulkan")]
const VULKAN_GAPS: &[(&str, &str)] = &[];
#[cfg(feature = "vulkan")]
const MEDIA_STEPS: usize = 3;
// their configs end at 64 tokens
#[cfg(feature = "vulkan")]
const SHORT_CONTEXTS: [&str; 4] = [
    "deepseek_v32",
    "glm5_next",
    "glm_moe_dsa",
    "glm_moe_dsa_fp8",
];
// still past a block of 32
#[cfg(feature = "vulkan")]
const SHORT_PROMPT_LEN: usize = 40;

struct Scored {
    // the most likely tokens' log probabilities, in order
    top: Vec<f64>,
    cached: u64,
}

async fn scored(model: &Model, prompt: &[u32]) -> anyhow::Result<Scored> {
    let body = json!({"prompt": prompt, "max_tokens": 1, "temperature": 0.0, "logprobs": TOP, "ignore_eos": true});
    let reply = model.completion_json(body.to_string().as_bytes()).await?;
    let reply: Value = serde_json::from_str(&reply)?;
    let top = reply["choices"][0]["logprobs"]["content"][0]["top_logprobs"].as_array();
    let top = top.ok_or_else(|| anyhow::anyhow!("no logprobs in {reply}"))?;
    Ok(Scored {
        top: top.iter().filter_map(|t| t["logprob"].as_f64()).collect(),
        cached: reply["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0),
    })
}

async fn text_tokens(model: &Model) -> anyhow::Result<Vec<u32>> {
    let body = json!({"text": TEXT.repeat(TEXT_REPEATS), "add_special_tokens": false});
    let tokens = model.tokenize_json(body.to_string().as_bytes()).await?;
    Ok(serde_json::from_value(
        serde_json::from_str::<Value>(&tokens)?["tokens"].take(),
    )?)
}

/// What of a prompt is kept: all up to its end, whole blocks, or what is not checked.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Keeps {
    Ends,
    #[cfg(feature = "vulkan")]
    Blocks,
    Unchecked,
}

/// What `keeping` scores otherwise than `plain`, which keeps no prefix, or fails to keep of what it `keeps`, in prompts
/// that go on from one of `len` tokens.
pub(crate) async fn faults(
    plain: &Model,
    keeping: &Model,
    keeps: Keeps,
    len: usize,
    tolerance: f64,
) -> anyhow::Result<Vec<String>> {
    let text = text_tokens(plain).await?;
    let (longer, longest) = (len + 1, len + 1 + TURN);
    anyhow::ensure!(text.len() > longest, "a text of {} tokens", text.len());
    let mut other = text[..len - 1].to_vec();
    other.extend(text[..TURN].iter().rev());
    // recurrent state and full windows are kept at a prompt's end alone, which the third one goes on from
    let prompts = [
        ("a first prompt", &text[..len], 0),
        ("one token more", &text[..longer], len),
        ("a turn more", &text[..longest], longer),
        ("the same again", &text[..longest], 0),
        ("another end", &other[..], 0),
    ];
    let mut faults = Vec::new();
    for (what, prompt, shared) in prompts {
        let expected = scored(plain, prompt).await?;
        let reply = match scored(keeping, prompt).await {
            Ok(reply) => reply,
            Err(e) => {
                faults.push(format!("{what}: {e:#}"));
                continue;
            }
        };
        let close = |(a, b): (&f64, &f64)| (a - b).abs() < tolerance;
        if reply.top.len() != expected.top.len() || !reply.top.iter().zip(&expected.top).all(close)
        {
            faults.push(format!(
                "{what}, {} kept: {:?}, without: {:?}",
                reply.cached, reply.top, expected.top
            ));
        }
        let least = match keeps {
            Keeps::Ends => shared,
            #[cfg(feature = "vulkan")]
            Keeps::Blocks => shared.min(1),
            Keeps::Unchecked => 0,
        };
        if reply.cached < least as u64 {
            faults.push(format!("{what}: {} kept", reply.cached));
        }
    }
    Ok(faults)
}

// (name, checkpoint, loads through the multimodal builder)
fn built() -> Vec<(&'static str, Build, bool)> {
    let mut built = architectures();
    built.retain(|(name, ..)| !KEEPS_NOTHING.contains(name));
    built.extend([
        ("gemma4", local_attention_tiny::tiny_gemma4 as Build, true),
        ("gpt_oss", || local_attention_tiny::tiny_gpt_oss(2), false),
        ("inkling2", crate::inkling2_tiny::checkpoint, false),
        ("k_exaone", crate::exaone_tiny::tiny_k_exaone, false),
        ("olmoe", crate::olmo_tiny::tiny_olmoe, false),
        (
            "granite_moe_shared",
            crate::granite_tiny::tiny_granite_moe_shared,
            false,
        ),
        (
            "minimax_m2",
            || crate::minimax_m2_tiny::build_tiny_minimax_m2(1),
            false,
        ),
        (
            "minimax_m3",
            || crate::minimax_m3_tiny::build_tiny_minimax_m3(1),
            false,
        ),
        (
            "deepseek_v4",
            || crate::deepseek_v4_tiny::build_tiny_deepseek_v4(4),
            false,
        ),
    ]);
    built
}

async fn load(
    dir: &Path,
    multimodal: bool,
    kept_prefixes: Option<usize>,
    paged: bool,
) -> anyhow::Result<Model> {
    // one body for the two builders, which share no trait
    macro_rules! load {
        ($builder:ident) => {{
            let builder = $builder::new(dir.to_string_lossy())
                .with_dtype(ModelDType::F32)
                .with_prefix_cache_n(kept_prefixes);
            let builder = if cfg!(feature = "cuda") {
                builder
            } else {
                builder.with_force_cpu()
            };
            let builder = if paged {
                let context = MemoryGpuConfig::ContextSize(CONTEXT);
                let config = PagedAttentionMetaBuilder::default().with_gpu_memory(context);
                builder.with_paged_attn(config.build()?)
            } else {
                builder
            };
            Ok(builder.build().await?)
        }};
    }
    if multimodal {
        load!(MultimodalModelBuilder)
    } else {
        load!(TextModelBuilder)
    }
}

async fn text_faults(
    name: String,
    dir: tempfile::TempDir,
    multimodal: bool,
) -> anyhow::Result<Vec<String>> {
    let mut found = Vec::new();
    // paged attention keeps whole blocks, and no recurrent state for prompts this short
    for (paged, keeps) in [(false, Keeps::Ends), (true, Keeps::Unchecked)] {
        let plain = load(dir.path(), multimodal, None, paged).await?;
        let keeping = load(dir.path(), multimodal, Some(KEPT_PREFIXES), paged).await?;
        let faults = faults(&plain, &keeping, keeps, PROMPT_LEN, TOLERANCE).await?;
        found.extend(
            faults
                .iter()
                .map(|fault| format!("{name} {fault}, paged {paged}")),
        );
    }
    Ok(found)
}

async fn kept_prefix_text_shard(shard: usize, shards: usize) -> anyhow::Result<()> {
    let mut checkpoints = Vec::new();
    for (name, build, multimodal) in built() {
        checkpoints.push((name.to_string(), build()?, multimodal));
    }
    for entry in std::fs::read_dir(published_tiny::FIXTURES)? {
        let entry = entry?;
        if entry.path().join("model.safetensors").exists() {
            let name = entry.file_name().to_string_lossy().to_string();
            let dir = published_tiny::checkpoint(&name, None)?;
            checkpoints.push((name, dir, false));
        }
    }
    checkpoints.sort_by(|a, b| a.0.cmp(&b.0));
    let mut found = Vec::new();
    let mut running = JoinSet::new();
    for (i, (name, dir, multimodal)) in checkpoints.into_iter().enumerate() {
        if i % shards != shard {
            continue;
        }
        if running.len() == AT_ONCE {
            found.extend(running.join_next().await.expect("one runs")??);
        }
        running.spawn(logged(&name.clone(), text_faults(name, dir, multimodal)));
    }
    while let Some(done) = running.join_next().await {
        found.extend(done??);
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn a_kept_prefix_changes_no_text_models_scores_0() -> anyhow::Result<()> {
    kept_prefix_text_shard(0, 2).await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_kept_prefix_changes_no_text_models_scores_1() -> anyhow::Result<()> {
    kept_prefix_text_shard(1, 2).await
}

#[tokio::test(flavor = "multi_thread")]
async fn deepseek_v4_kept_prefix_cpu_many_prompts() -> anyhow::Result<()> {
    use rand::{Rng as _, SeedableRng as _, rngs::StdRng};

    let dir = crate::deepseek_v4_tiny::build_tiny_deepseek_v4(4)?;
    let plain = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_prefix_cache_n(None)
        .build()
        .await?;
    let keeping = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_prefix_cache_n(Some(KEPT_PREFIXES))
        .build()
        .await?;

    let mut rng = StdRng::seed_from_u64(0x1846_d504);
    let mut worst = 0.0f64;
    let mut over = 0usize;
    for i in 0..40 {
        let prefix_len = rng.random_range(16..48);
        let tail_len = rng.random_range(4..24);
        let prefix: Vec<u32> = (0..prefix_len).map(|_| rng.random_range(1..200)).collect();
        let mut full = prefix.clone();
        full.extend((0..tail_len).map(|_| rng.random_range(1..200)));

        // Warm the prefix cache on `keeping`, then score `full` on both models.
        let _ = scored(&keeping, &prefix).await?;
        let expected = scored(&plain, &full).await?;
        let got = scored(&keeping, &full).await?;
        anyhow::ensure!(
            got.cached > 0,
            "prompt {i}: expected kept prefix hit, got cached={}",
            got.cached
        );
        let diff = expected
            .top
            .iter()
            .zip(&got.top)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        worst = worst.max(diff);
        if diff > 2e-3 {
            over += 1;
        }
    }
    eprintln!("deepseek_v4 CPU kept-prefix (40 prompts): worst={worst:.3e}, over_2e-3={over}");
    anyhow::ensure!(
        over == 0,
        "deepseek_v4 kept prefix changed scores on {over}/40 prompts (worst={worst:.3e})"
    );
    Ok(())
}

// a picture or a clip asked about again is kept whole
#[cfg(feature = "vulkan")]
async fn media_faults(
    plain: &Model,
    keeping: &Model,
    medium: Medium,
    tolerance: f32,
) -> Vec<String> {
    if !medium.is_read() {
        return Vec::new();
    }
    let expected = media_answer(plain, medium, MEDIA_STEPS).await;
    let mut faults = Vec::new();
    for what in ["media", "the same media"] {
        let answer = media_answer(keeping, medium, MEDIA_STEPS).await;
        faults.extend(
            differing(&expected, &answer, tolerance).map(|fault| format!("{what}: {fault}")),
        );
    }
    faults
}

#[cfg(feature = "vulkan")]
async fn vulkan_faults(model: TinyModel) -> Vec<Fault> {
    let how = Load::paged(Some(VULKAN));
    let found = async {
        let dir = (model.build)()?;
        let plain = model.load(&dir, how.clone()).await?;
        let keeping = Load {
            kept_prefixes: Some(KEPT_PREFIXES),
            ..how
        };
        let keeping = model.load(&dir, keeping).await?;
        let tolerance = tolerance(VULKAN_TOLERANCES, &model.name, VULKAN_TOLERANCE);
        let keeps = if model.name == KEEPS_NO_PREFIX {
            Keeps::Unchecked
        } else {
            Keeps::Blocks
        };
        let len = if SHORT_CONTEXTS.contains(&model.name.as_str()) {
            SHORT_PROMPT_LEN
        } else {
            PROMPT_LEN
        };
        let mut found = faults(&plain, &keeping, keeps, len, f64::from(tolerance)).await?;
        found.extend(media_faults(&plain, &keeping, model.medium, tolerance).await);
        anyhow::Ok(found)
    };
    let found = found.await.unwrap_or_else(|e| vec![format!("{e:#}")]);
    found
        .into_iter()
        .map(|what| (model.name.clone(), what))
        .collect()
}

#[cfg(feature = "vulkan")]
#[tokio::test(flavor = "multi_thread")]
async fn a_kept_prefix_changes_no_scores_on_vulkan() -> anyhow::Result<()> {
    let Some(at_once) = vulkan_at_once() else {
        return Ok(());
    };
    assert_no_new_faults(at_once, VULKAN_GAPS, vulkan_faults).await
}

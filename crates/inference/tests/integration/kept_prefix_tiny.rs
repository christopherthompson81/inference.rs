//! Token prompts that go on from, cut and repeat one another, scored with prefixes kept as without.

use std::path::Path;

use inference::{
    MemoryGpuConfig, Model, ModelDType, MultimodalModelBuilder, PagedAttentionMetaBuilder,
    TextModelBuilder,
};
use serde_json::{Value, json};
use tokio::task::JoinSet;

use crate::model_matrix::{Build, architectures};
use crate::{local_attention_tiny, published_tiny};

const TOP: usize = 8;
// the keys and values kept on the CPU are f16, as are the operands of CUDA's prompt attention
pub(crate) const TOLERANCE: f64 = if cfg!(feature = "cuda") { 3e-2 } else { 1e-2 };
// the FP8 kernels read and write bf16 on CUDA
const FP8_CUDA_TOLERANCE: f64 = 1.5e-1;
// past the tiny models' windows and the blocks a prefix is kept in
const PROMPT_LEN: usize = 75;
const TURN: usize = 20;
const TEXT: &str = "Describe what the picture shows from left to right, then from top to bottom. ";
const TEXT_REPEATS: usize = 12;
const CONTEXT: usize = 1024;
const KEPT_PREFIXES: usize = 16;
const AT_ONCE: usize = 4;
// recurrent state alone, which only paged attention keeps, in prompts longer than these
const KEEPS_NOTHING: [&str; 4] = ["rwkv7", "rwkv6", "arwkv", "qrwkv6"];
// known faults without paged attention: Flash-Next looks for its token window in a prompt cut to the tail, and CUDA's
// attention gives a tail's values, narrower than the queries here, the queries' shape
const FAILS: &[&str] = if cfg!(feature = "cuda") {
    &["flash_next", "mimo_v2_flash"]
} else {
    &["flash_next"]
};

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

/// What `keeping` scores otherwise than `plain`, which keeps no prefix, or fails to keep.
pub(crate) async fn faults(
    plain: &Model,
    keeping: &Model,
    paged: bool,
    tolerance: f64,
) -> anyhow::Result<Vec<String>> {
    let text = text_tokens(plain).await?;
    let (longer, longest) = (PROMPT_LEN + 1, PROMPT_LEN + 1 + TURN);
    anyhow::ensure!(text.len() > longest, "a text of {} tokens", text.len());
    let mut other = text[..PROMPT_LEN - 1].to_vec();
    other.extend(text[..TURN].iter().rev());
    // recurrent state and full windows are kept at a prompt's end alone, which the third one goes on from
    let prompts = [
        ("a first prompt", &text[..PROMPT_LEN], 0),
        ("one token more", &text[..longer], PROMPT_LEN),
        ("a turn more", &text[..longest], longer),
        ("the same again", &text[..longest], 0),
        ("another end", &other[..], 0),
    ];
    let mut faults = Vec::new();
    for (what, prompt, keeps) in prompts {
        let place = format!("{what}, paged {paged}");
        let expected = scored(plain, prompt).await?;
        let reply = match scored(keeping, prompt).await {
            Ok(reply) => reply,
            Err(e) => {
                faults.push(format!("{place}: {e:#}"));
                continue;
            }
        };
        let close = |(a, b): (&f64, &f64)| (a - b).abs() < tolerance;
        if reply.top.len() != expected.top.len() || !reply.top.iter().zip(&expected.top).all(close)
        {
            faults.push(format!(
                "{place}, {} kept: {:?}, without: {:?}",
                reply.cached, reply.top, expected.top
            ));
        }
        // paged attention keeps whole blocks, and no recurrent state for prompts this short
        if !paged && reply.cached < keeps as u64 {
            faults.push(format!("{place}: {} kept", reply.cached));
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
    let tolerance = if cfg!(feature = "cuda") && name.ends_with("_fp8") {
        FP8_CUDA_TOLERANCE
    } else {
        TOLERANCE
    };
    for paged in [false, true] {
        let plain = load(dir.path(), multimodal, None, paged).await?;
        let keeping = load(dir.path(), multimodal, Some(KEPT_PREFIXES), paged).await?;
        let faults = faults(&plain, &keeping, paged, tolerance).await?;
        found.extend(faults.iter().map(|fault| format!("{name} {fault}")));
    }
    Ok(found)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_kept_prefix_changes_no_text_models_scores() -> anyhow::Result<()> {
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
    checkpoints.retain(|(name, ..)| !FAILS.contains(&name.as_str()));
    let mut found = Vec::new();
    let mut running = JoinSet::new();
    for (name, dir, multimodal) in checkpoints {
        if running.len() == AT_ONCE {
            found.extend(running.join_next().await.expect("one runs")??);
        }
        running.spawn(text_faults(name, dir, multimodal));
    }
    while let Some(done) = running.join_next().await {
        found.extend(done??);
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
    Ok(())
}

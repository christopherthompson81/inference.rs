//! A tiny random-weight Qwen3.8-Flash-Next (qwen4exp) checkpoint: hyper-connections, a sigmoid GDN gate and PLE.

use inference::{
    HessiansConfig, LogitsOutput, LogitsReference, MeasureConfig, Model, ModelDType,
    PagedCacheType, PromptInput, PromptLogitsRequest, TextModelBuilder,
};
use inference_api::engine_logits::KldBaseJob;
use inference_models_qwen::qwen3_5::{Qwen3_5TextModel, TextConfig, config::PleHash};
use inference_nn::paged_attention::AttentionImplementation;

#[macro_use]
#[path = "../support/concurrent_cases.rs"]
mod concurrent_cases;
#[path = "../support/decode_graphs.rs"]
mod decode_graphs;
#[path = "../support/recording.rs"]
mod recording;
#[path = "../support/tiny_drafter.rs"]
mod tiny_drafter;
#[path = "../support/traces.rs"]
mod traces;

const NUM_LAYERS: usize = 4;
const HIDDEN: usize = 64;
const MOE_EXPERTS: usize = 4;
const MOE_INTERMEDIATE: usize = 32;
// the layout detection reads the fused experts' shapes before any tensor
const EXPERTS_PREFIX: &str = "language_model.model.layers";
const VOCAB: usize = 266;
const EOS: u32 = 2;
const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
// an EOS inside the prompt, so the n-grams after it start fresh
const PROMPT: [u32; 18] = [
    11, 57, 203, 4, 98, 140, 33, 77, EOS, 19, 64, 222, 5, 180, 91, 42, 7, 130,
];
const GENERATED: usize = 12;
const MTP_COMPONENT: &str = "mtp";
// enough steps for the depth tuner's warm-up probes, which come every few decisions
const AUTO_DEPTH_GENERATED: usize = 48;
const STEP_LOGPROB_TOLERANCE: f32 = 1e-3;
const PREFIX_CACHE_SEQS: usize = 4;
// a few paged blocks, so the prefix snapshot lands inside the prompt
const LONG_PROMPT_LEN: usize = 100;
const LONG_PROMPT_STRIDE: usize = 7;
// four of the paged cache's blocks
const METAL_CACHED_PROMPT_LEN: usize = 128;
const CACHED_LOGPROB_TOLERANCE: f32 = 1e-3;
// how much more BF16 error a split model may show than the model all on the GPU
const SPLIT_ERROR_RATIO: f32 = 1.25;
// speculative verification against plain decode, both BF16
const SPECULATIVE_LOGPROB_TOLERANCE: f32 = 0.06;
// prefill scoring against step-by-step decode on the GPU, both BF16: with Qwen4's heads a gathered prefill's steps reach
// 0.185 (the median ~0.06)
const GPU_STEP_LOGPROB_TOLERANCE: f32 = 0.25;
// the same on Vulkan in f32 (its caches f16)
const VULKAN_STEP_LOGPROB_TOLERANCE: f32 = 0.02;
// the same on the CPU, with the steps ties may move over CPU_PROMPTS: over 16 prompts on ARM they moved 2 of 192 in
// BF16 and 7 in F16 (by up to 3.8), and the other steps reached 7e-4 in F32, 0.035 in BF16 and 0.24 in F16
const CPU_STEP_LOGPROB_TOLERANCES: [(ModelDType, f32, usize); 3] = [
    (ModelDType::F32, 2e-3, 0),
    (ModelDType::BF16, 0.1, 4),
    (ModelDType::F16, 0.25, 4),
];
// and on the exact CPU: ties moved 2 steps in F16 (and one the step after), and the others reached 0.036 in BF16
const EXACT_CPU_STEP_LOGPROB_TOLERANCES: [(ModelDType, f32, usize); 3] = [
    (ModelDType::F32, 2e-3, 0),
    (ModelDType::BF16, 0.1, 4),
    (ModelDType::F16, 0.1, 4),
];
const CPU_PROMPTS: usize = 4;
// prefill scoring a sparse model's decode: a near tie in a row's kept blocks, broken one way by the prompt's arithmetic
// and the other by decode's, moves that one step (a fault moves most): one such step, and one more each this many
const MAX_TIED_STEPS: usize = 1;
const STEPS_PER_TIE: usize = 50;
// a short prompt (within the dense length) and a long decode, so decode never runs the prompt kernels and a prefill of
// the whole sequence runs them over most of its rows; Vulkan's f16 cache error builds up over the steps
const DECODED_PROMPT_LEN: usize = 4;
const DECODED_STEPS: usize = 100;
const VULKAN_DECODED_LOGPROB_TOLERANCE: f32 = 0.1;
// mean |log-prob| difference of Vulkan's BF16 activations from its F32 ones on this checkpoint, which amplifies BF16
// rounding: 0.609 measured (the same run to run), where CUDA's BF16 scores the same F32 run 0.47 off
const VULKAN_BF16_LOGPROB_ERROR: f32 = 0.66;
// long enough past SPARSE_BUDGET that a prompt chunk gathers its rows' kept cells rather than masking the context
const GATHERED_PREFILL_PROMPT_LEN: usize = 300;
// Metal's F32 against the exact CPU's: 9.4e-5 the most measured, and 0.038 where a rounded K/V breaks a near tie
const METAL_LOGPROB_TOLERANCE: f32 = 1e-3;
const METAL_QUANT_KV_LOGPROB_TOLERANCE: f32 = 0.1;
// how far some token's score moves when the budget keeps every cell (5.1 measured)
const METAL_SELECTION_LOGPROB_CHANGE: f32 = 1.0;
const DFLASH_TAPS: [usize; 2] = [1, 3];
const DFLASH_BLOCK: usize = 4;
// incoai's Flash-Next capture and SGLang's Qwen4 one
const DFLASH_HYPER_TAPS: [&str; 2] = ["stream_mean", "next_layer_read"];
const DFLASH_N_PREDICT: usize = 2;
const MTP_N_PREDICT: usize = 2;
// every drafter layer windowed, which its decode graphs need
const DFLASH_WINDOW: usize = 32;
// above every test's context, so QSA keeps every key
pub(crate) const DENSE_BUDGET: usize = 1024;
// two blocks of 4: QSA selects from the 12th token on
const SPARSE_BUDGET: usize = 8;
// a row keeps more cells than one page of the cache holds
const TWO_PAGE_BUDGET: usize = 36;
// a reference coded from the model's own logits diverges from them by the code's rounding alone
const REFERENCE_ROUNDING_KLD: f32 = 1e-4;
// the scorer's log-probabilities against the returned logits' (both f32 from the same head output)
const SCORER_LOGPROB_TOLERANCE: f32 = 1e-4;
// past several of QSA's 4-token blocks, so decode pools and selects at the sparse budget
const GRAPH_MAX_LEN: usize = 24;
// rows at different positions, one a single token (a one-token prompt is a decode-shaped step that is not one)
const GRAPH_PROMPT_LENS: [usize; 5] = [18, 6, 1, 30, 11];
// rounds of concurrent requests, so the decode batches fill different graph buckets
const GRAPH_BATCHES: [usize; 3] = [1, 3, 5];
// Qwen4's release names and tokenizer layout
const QWEN4_ARCHITECTURE: &str = "Qwen4MoeForCausalLM";
const QWEN4_MODEL_TYPE: &str = "qwen4_moe_text";
const QWEN4_TOKENIZER_DIR: &str = "tokenizer-compat";
const QWEN4_TOKENIZER_FILES: [&str; 2] = ["tokenizer.json", "tokenizer_config.json"];
// the release's root tiktoken file, which shares Kimi's native tokenizer name
const QWEN4_TIKTOKEN: &str = "tiktoken.model";
// a streamed KL-divergence base: chunks of a short text, scored by the resident model
const STREAM_TEXT: &str =
    "the quick brown fox jumps over the lazy dog, then naps beside the warm stove. ";
const STREAM_TEXT_REPEATS: usize = 8;
const STREAM_CTX: usize = 48;
const STREAM_CHUNKS: usize = 3;

pub(crate) fn tiny_flash_next(budget: usize) -> anyhow::Result<tempfile::TempDir> {
    tiny_flash_next_with(budget, false)
}

// With `mtp`, the checkpoint carries a built-in MTP head (one QSA + MoE block with its own mixer).
fn tiny_flash_next_with(budget: usize, mtp: bool) -> anyhow::Result<tempfile::TempDir> {
    tiny_flash_next_shaped(budget, mtp, &TINY_SHAPE)
}

// The attention and indexer heads of a tiny checkpoint; the rest of it is tiny whatever the shape.
struct TinyShape {
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    indexer_heads: usize,
    indexer_head_dim: usize,
    // a quarter of each head rotates, in these M-RoPE sections (pairs of dimensions)
    mrope_section: [usize; 3],
    layer_types: [&'static str; NUM_LAYERS],
    ple_embed_dim: usize,
    hidden: usize,
    moe_intermediate: usize,
}

const TINY_SHAPE: TinyShape = TinyShape {
    heads: 4,
    kv_heads: 2,
    head_dim: 64,
    indexer_heads: 2,
    indexer_head_dim: 16,
    mrope_section: [4, 2, 2],
    layer_types: [LINEAR, LINEAR, LINEAR, FULL],
    ple_embed_dim: 64,
    hidden: HIDDEN,
    moe_intermediate: MOE_INTERMEDIATE,
};

// Qwen4 35B-A3B's heads, so the GPU kernels a tiny model runs are the ones the real one does (16 query heads a pair of
// 256-wide kv heads, the indexer's 4 of 128); a QSA layer before the last, so every prompt row's attention reaches
// the rows a test scores (a last-layer row's reaches only its own logits)
const QWEN4_SHAPE: TinyShape = TinyShape {
    heads: 16,
    kv_heads: 2,
    head_dim: 256,
    indexer_heads: 4,
    indexer_head_dim: 128,
    mrope_section: [11, 11, 10],
    layer_types: [LINEAR, LINEAR, FULL, FULL],
    ple_embed_dim: 64,
    hidden: HIDDEN,
    moe_intermediate: MOE_INTERMEDIATE,
};

const LINEAR: &str = "linear_attention";
const FULL: &str = "full_attention";

// As `tiny_flash_next_with`, its heads shaped as `shape`.
fn tiny_flash_next_shaped(
    budget: usize,
    mtp: bool,
    shape: &TinyShape,
) -> anyhow::Result<tempfile::TempDir> {
    let mut config = serde_json::json!({
        "architectures": ["Qwen4ExpForCausalLM"],
        "model_type": "qwen4_exp_text",
        "vocab_size": VOCAB,
        "hidden_size": shape.hidden,
        "hidden_act": "silu",
        "num_hidden_layers": NUM_LAYERS,
        "layer_types": shape.layer_types,
        "num_attention_heads": shape.heads,
        "num_key_value_heads": shape.kv_heads,
        "head_dim": shape.head_dim,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "num_experts": MOE_EXPERTS,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": shape.moe_intermediate,
        "shared_expert_intermediate_size": 32,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": shape.mrope_section,
            "mrope_interleaved": true
        }
    });
    // apart from the base fields, since one json! this long passes the macro recursion limit
    let flash_next = serde_json::json!({
        "hc_count": 4,
        "hc_lowrank": 8,
        "output_gate_type": "sigmoid",
        "ple_layer_ids": [2],
        "ple_embed_dim": shape.ple_embed_dim,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ngram_vocab_size_base": 1000,
        "make_ngram_vocab_size_divisible_by": 128,
        "split_ngram_parts": 1,
        "indexer_n_heads": shape.indexer_heads,
        "indexer_kv_heads": 1,
        "indexer_head_dim": shape.indexer_head_dim,
        "indexer_budget": budget,
        "indexer_compress_ratio": 4,
        "eos_token_id": EOS,
        "bos_token_id": 1,
        "tie_word_embeddings": false,
        "mtp_num_hidden_layers": usize::from(mtp)
    });
    let serde_json::Value::Object(flash_next) = flash_next else {
        unreachable!("a json! object literal")
    };
    config
        .as_object_mut()
        .expect("a json! object literal")
        .extend(flash_next);
    let scratch = tempfile::tempdir()?;
    let config_path = scratch.path().join("config.json");
    std::fs::write(&config_path, config.to_string())?;
    let files = [
        config_path,
        format!("{FIXTURES}/paddleocr_vl/tiny/tokenizer.json").into(),
        format!("{FIXTURES}/llama_tiny/tokenizer_config.json").into(),
    ];
    let files = files.iter().map(|path| path.as_path()).collect::<Vec<_>>();
    let cfg: TextConfig = serde_json::from_value(config)?;
    let shapes = (0..NUM_LAYERS)
        .map(|layer| format!("{EXPERTS_PREFIX}.{layer}.mlp.experts"))
        .chain(mtp.then(|| "mtp.layers.0.mlp.experts".to_string()))
        .flat_map(|p| {
            [
                (
                    format!("{p}.gate_up_proj"),
                    vec![MOE_EXPERTS, 2 * shape.moe_intermediate, shape.hidden],
                ),
                (
                    format!("{p}.down_proj"),
                    vec![MOE_EXPERTS, shape.hidden, shape.moe_intermediate],
                ),
            ]
        })
        .collect();
    recording::record_checkpoint_seeded_with_shapes(
        &files,
        NUM_LAYERS,
        &["mtp.d2t"],
        shapes,
        |vb, metadata| {
            Qwen3_5TextModel::new(
                &cfg,
                vb,
                false,
                mtp,
                None,
                metadata,
                AttentionImplementation::Eager,
            )
            .map(|_| ())
        },
    )
}

// the CUDA recurrence kernels take f16/bf16
async fn paged_prefix_model(checkpoint: &tempfile::TempDir) -> anyhow::Result<Model> {
    prefix_model(TextModelBuilder::new(checkpoint.path().to_string_lossy())).await
}

// On the CPU but for CUDA: Metal snapshots a prompt's end alone, which `long_prompt`'s partial last block cannot reuse
async fn restoring_prefix_model(checkpoint: &tempfile::TempDir) -> anyhow::Result<Model> {
    let builder = TextModelBuilder::new(checkpoint.path().to_string_lossy());
    prefix_model(if on_cuda() {
        builder
    } else {
        builder.with_force_cpu()
    })
    .await
}

async fn prefix_model(builder: TextModelBuilder) -> anyhow::Result<Model> {
    Ok(builder
        .with_dtype(ModelDType::BF16)
        .with_prefix_cache_n(Some(PREFIX_CACHE_SEQS))
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?)
}

fn on_cuda() -> bool {
    cfg!(feature = "cuda") && inference_tensor::Device::new_cuda(0).is_ok()
}

fn on_metal() -> bool {
    cfg!(feature = "metal") && inference_tensor::Device::new_metal(0).is_ok()
}

fn gathered_prefill_prompt() -> Vec<u32> {
    strided_prompt(0)
}

fn strided_prompt(variant: usize) -> Vec<u32> {
    let stride = LONG_PROMPT_STRIDE + 2 * variant;
    (0..GATHERED_PREFILL_PROMPT_LEN)
        .map(|i| (3 + (i * stride + variant) % (VOCAB - 3)) as u32)
        .collect()
}

fn long_prompt() -> Vec<u32> {
    (0..LONG_PROMPT_LEN)
        .map(|i| (3 + i * LONG_PROMPT_STRIDE % (VOCAB - 3)) as u32)
        .collect()
}

// A greedy completion of `prompt` token ids: each generated token with its logprob, and the cached prompt tokens
async fn complete(
    model: &Model,
    prompt: &[u32],
    max_tokens: usize,
) -> anyhow::Result<(traces::Trace, usize)> {
    let request = serde_json::json!({
        "model": "default", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0,
        "logprobs": 1, "ignore_eos": true,
    });
    let response: serde_json::Value = serde_json::from_str(
        &model
            .completion_json(request.to_string().as_bytes())
            .await?,
    )?;
    let trace = response["choices"][0]["logprobs"]["content"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("no logprobs in {response}"))?
        .iter()
        .map(|step| {
            let top = &step["top_logprobs"][0];
            (
                top["token_id"].as_u64().unwrap_or_default() as u32,
                top["logprob"].as_f64().unwrap_or_default() as f32,
            )
        })
        .collect();
    let cached = response["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or_default() as usize;
    Ok((trace, cached))
}

// Step-by-step decode carries PLE's token history and conv state, so it scores its own tokens as one prefill does.
async fn flash_next_decode_matches_prefill_scoring() -> anyhow::Result<()> {
    let checkpoint = tiny_flash_next(DENSE_BUDGET)?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let (decoded, _) = complete(&model, &PROMPT, GENERATED).await?;
    let mut tokens = PROMPT.to_vec();
    tokens.extend(decoded.iter().map(|(token, _)| *token));
    let scored = model
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: None,
            model: None,
            prompt: PromptInput::Tokens(tokens),
            output: Default::default(),
            audio: Vec::new(),
        })
        .await?;
    let prefilled = scored.token_logprobs[PROMPT.len()..]
        .iter()
        .map(|logprob| logprob.unwrap_or(f32::NAN))
        .collect::<Vec<_>>();
    for (step, ((_, decode), prefill)) in decoded.iter().zip(&prefilled).enumerate() {
        anyhow::ensure!(
            (decode - prefill).abs() < STEP_LOGPROB_TOLERANCE,
            "step {step}: decode logprob {decode}, prefill {prefill}"
        );
    }
    Ok(())
}

// Past many budgets a prompt chunk gathers each row's kept cells, planned on the host, where decode plans its one row on
// the device: both score the generated tokens alike.
async fn flash_next_gathered_prefill_scores_as_decode() -> anyhow::Result<()> {
    let checkpoint = tiny_flash_next_shaped(SPARSE_BUDGET, false, &QWEN4_SHAPE)?;
    if !(on_cuda() || on_metal()) {
        return cpu_gathered_prefill_scores_as_decode(&checkpoint, &CPU_STEP_LOGPROB_TOLERANCES)
            .await;
    }
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let (decoded, prefilled) = decode_and_prefill(&model, &gathered_prefill_prompt()).await?;
    prefill_tracks_decode(
        "gathered",
        &decoded,
        &prefilled,
        GPU_STEP_LOGPROB_TOLERANCE,
        tied_steps(decoded.len()),
    )
}

// The same on the exact CPU, whose float caches keep vLLM's layout where the default's hold whole rows.
#[tokio::test]
async fn flash_next_exact_cpu_gathered_prefill_scores_as_decode() -> anyhow::Result<()> {
    crate::deepseek_v4_published_tiny::exact_cpu();
    for budget in [SPARSE_BUDGET, TWO_PAGE_BUDGET] {
        let checkpoint = tiny_flash_next_shaped(budget, false, &QWEN4_SHAPE)?;
        cpu_gathered_prefill_scores_as_decode(&checkpoint, &EXACT_CPU_STEP_LOGPROB_TOLERANCES)
            .await?;
    }
    Ok(())
}

// Several prompts' steps together, so the few that near ties move stand apart from a fault's many.
async fn cpu_gathered_prefill_scores_as_decode(
    checkpoint: &tempfile::TempDir,
    tolerances: &[(ModelDType, f32, usize)],
) -> anyhow::Result<()> {
    for &(dtype, tolerance, tied) in tolerances {
        let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_force_cpu()
            .with_dtype(dtype)
            .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
            .build()
            .await?;
        let (mut decoded, mut prefilled) = (Vec::new(), Vec::new());
        for variant in 0..CPU_PROMPTS {
            let (steps, scores) = decode_and_prefill(&model, &strided_prompt(variant)).await?;
            decoded.extend(steps);
            prefilled.extend(scores);
        }
        let path = format!("gathered {dtype}");
        prefill_tracks_decode(&path, &decoded, &prefilled, tolerance, tied)?;
    }
    Ok(())
}

// A greedy completion's tokens as decode scored them, and as one prefill of the whole sequence does
async fn decode_and_prefill(
    model: &Model,
    prompt: &[u32],
) -> anyhow::Result<(traces::Trace, Vec<Option<f32>>)> {
    let (decoded, _) = complete(model, prompt, GENERATED).await?;
    let mut tokens = prompt.to_vec();
    tokens.extend(decoded.iter().map(|(token, _)| *token));
    let scored = model
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: None,
            model: None,
            prompt: PromptInput::Tokens(tokens),
            output: Default::default(),
            audio: Vec::new(),
        })
        .await?;
    Ok((decoded, scored.token_logprobs[prompt.len()..].to_vec()))
}

// How many of `steps` near ties may move
fn tied_steps(steps: usize) -> usize {
    MAX_TIED_STEPS + steps / STEPS_PER_TIE
}

// Each generated token's prefill score against its decode one: within `tolerance` but for at most `tied` steps, and
// the median within it too.
fn prefill_tracks_decode(
    path: &str,
    decoded: &[(u32, f32)],
    prefilled: &[Option<f32>],
    tolerance: f32,
    tied: usize,
) -> anyhow::Result<()> {
    let mut gaps: Vec<f32> = decoded
        .iter()
        .zip(prefilled)
        .map(|((_, decode), prefill)| (decode - prefill.unwrap_or(f32::NAN)).abs())
        .collect();
    let report = || {
        decoded
            .iter()
            .zip(prefilled)
            .map(|((_, d), p)| format!("{d:.4}/{:.4}", p.unwrap_or(f32::NAN)))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let apart = gaps
        .iter()
        .filter(|gap| gap.is_nan() || **gap >= tolerance)
        .count();
    gaps.sort_by(f32::total_cmp);
    let median = gaps[gaps.len() / 2];
    anyhow::ensure!(
        apart <= tied && median < tolerance,
        "{path}: {apart} steps past {tolerance}, median gap {median} (decode/prefill: {})",
        report()
    );
    Ok(())
}

// On Vulkan a prompt chunk within 16 budgets attends over its cache through each row's kept cells as bits (masked),
// past them it reads each row's kept cells (on the matrix cores with Qwen4's heads, gathered first with the tiny ones);
// decode gathers its one row: a prefill of each sequence scores the generated tokens as its decode did. The masked
// sequence is a long decode from a short prompt, so its reference never runs the masked kernels.
#[tokio::test]
async fn flash_next_vulkan_masked_and_gathered_prefill_score_as_decode() -> anyhow::Result<()> {
    if !cfg!(feature = "vulkan") || inference_tensor::Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    for shape in [&TINY_SHAPE, &QWEN4_SHAPE] {
        vulkan_prefill_scores_as_decode(shape).await?;
    }
    Ok(())
}

async fn vulkan_prefill_scores_as_decode(shape: &TinyShape) -> anyhow::Result<()> {
    let checkpoint = tiny_flash_next_shaped(SPARSE_BUDGET, false, shape)?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("vulkan:0")
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    for (path, prompt, steps, tolerance) in [
        (
            "masked",
            PROMPT[..DECODED_PROMPT_LEN].to_vec(),
            DECODED_STEPS,
            VULKAN_DECODED_LOGPROB_TOLERANCE,
        ),
        (
            "gathered",
            gathered_prefill_prompt(),
            GENERATED,
            VULKAN_STEP_LOGPROB_TOLERANCE,
        ),
    ] {
        let (decoded, _) = complete(&model, &prompt, steps).await?;
        let mut tokens = prompt.clone();
        tokens.extend(decoded.iter().map(|(token, _)| *token));
        let scored = model
            .prompt_logits(PromptLogitsRequest {
                reference: None,
                record_from: None,
                decode_from: None,
                model: None,
                prompt: PromptInput::Tokens(tokens),
                output: Default::default(),
                audio: Vec::new(),
            })
            .await?;
        prefill_tracks_decode(
            &format!("{} heads of {}, {path}", shape.heads, shape.head_dim),
            &decoded,
            &scored.token_logprobs[prompt.len()..],
            tolerance,
            tied_steps(decoded.len()),
        )?;
    }
    Ok(())
}

// Past the budget Metal scores a prompt and decodes, alone and beside prompts of other lengths, over the cells the CPU
// keeps, and not as the dense budget does. The second shape has two QSA layers and Qwen4's heads.
#[tokio::test]
async fn flash_next_metal_selects_cells_as_the_cpu() -> anyhow::Result<()> {
    if !on_metal() {
        return Ok(());
    }
    crate::deepseek_v4_published_tiny::exact_cpu();
    let q8 = PagedCacheType::Quant { k: 8, v: 8 };
    for (shape, cache, tolerance) in [
        (
            &TINY_SHAPE,
            PagedCacheType::Unquantized,
            METAL_LOGPROB_TOLERANCE,
        ),
        (
            &QWEN4_SHAPE,
            PagedCacheType::Unquantized,
            METAL_LOGPROB_TOLERANCE,
        ),
        (&QWEN4_SHAPE, q8, METAL_QUANT_KV_LOGPROB_TOLERANCE),
        (
            &QWEN4_SHAPE,
            PagedCacheType::Nvfp4,
            METAL_QUANT_KV_LOGPROB_TOLERANCE,
        ),
    ] {
        metal_scores_as_the_cpu(shape, cache, tolerance).await?;
    }
    Ok(())
}

async fn metal_scores_as_the_cpu(
    shape: &TinyShape,
    cache: PagedCacheType,
    tolerance: f32,
) -> anyhow::Result<()> {
    let load = async |checkpoint: &tempfile::TempDir, device: &str| {
        TextModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_device(device)
            .with_paged_attn(
                inference::PagedAttentionMetaBuilder::default()
                    .with_paged_cache_type(cache)
                    .build()?,
            )
            .build()
            .await
    };
    // a NaN on either side counts as the worst
    let worst = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, |worst, gap| if gap <= worst { worst } else { gap })
    };
    let sparse = tiny_flash_next_shaped(SPARSE_BUDGET, false, shape)?;
    let metal = load(&sparse, "metal:0").await?;
    let cpu = load(&sparse, "cpu").await?;
    let mut prompts = graph_prompts();
    prompts.push(gathered_prefill_prompt());
    let decoded = futures::future::try_join_all(
        prompts
            .iter()
            .map(|prompt| complete(&metal, prompt, GENERATED)),
    )
    .await?;
    for (prompt, (on_metal, _)) in prompts.iter().zip(&decoded) {
        let label = format!(
            "{} heads of {}, {cache:?}, {} tokens",
            shape.heads,
            shape.head_dim,
            prompt.len()
        );
        let (on_cpu, _) = complete(&cpu, prompt, GENERATED).await?;
        anyhow::ensure!(
            traces::close(on_metal, &on_cpu, tolerance),
            "{label}: Metal decodes {on_metal:?}, the CPU {on_cpu:?}"
        );
        let mut tokens = prompt.clone();
        tokens.extend(on_metal.iter().map(|(token, _)| *token));
        let gap = worst(&score(&metal, &tokens).await?, &score(&cpu, &tokens).await?);
        anyhow::ensure!(
            gap <= tolerance,
            "{label}: Metal scores a token {gap} off the CPU"
        );
    }

    let prompt = gathered_prefill_prompt();
    let dense = tiny_flash_next_shaped(DENSE_BUDGET, false, shape)?;
    let unselected = score(&load(&dense, "metal:0").await?, &prompt).await?;
    let gap = worst(&score(&metal, &prompt).await?, &unselected);
    anyhow::ensure!(
        gap > METAL_SELECTION_LOGPROB_CHANGE,
        "QSA's selection left Metal's scores as the dense budget's: {gap} apart"
    );
    Ok(())
}

// A Vulkan greedy decode that samples on the device replays each step before the token it reads is back, its PLE rows
// copied in once the host has gathered them: it writes what a decode with logprobs (each step on the host) does.
#[tokio::test]
async fn flash_next_vulkan_lookahead_decode_matches_host_steps() -> anyhow::Result<()> {
    if !cfg!(feature = "vulkan") || inference_tensor::Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let checkpoint = tiny_flash_next_shaped(SPARSE_BUDGET, false, &TINY_SHAPE)?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("vulkan:0")
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let text = |logprobs: bool| {
        let model = &model;
        async move {
            let mut request = serde_json::json!({
                "model": "default", "prompt": PROMPT.to_vec(), "max_tokens": DECODED_STEPS, "temperature": 0.0,
                "ignore_eos": true,
            });
            if logprobs {
                request["logprobs"] = 1.into();
            }
            let response: serde_json::Value = serde_json::from_str(
                &model
                    .completion_json(request.to_string().as_bytes())
                    .await?,
            )?;
            response["choices"][0]["text"]
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| anyhow::anyhow!("no text in {response}"))
        }
    };
    let stepped = text(true).await?;
    let lookahead = text(false).await?;
    assert_eq!(
        lookahead, stepped,
        "device-sampled decode left the host-stepped one"
    );
    Ok(())
}

// Each prompt's trace, per round of concurrent requests (batches of 1, 3, then 5 rows at different positions).
async fn sparse_paged_rounds() -> anyhow::Result<decode_graphs::Rounds> {
    let checkpoint = tiny_flash_next(SPARSE_BUDGET)?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let prompts = graph_prompts();
    let mut rounds = Vec::new();
    for batch in GRAPH_BATCHES {
        let traces = futures::future::try_join_all(
            prompts[..batch]
                .iter()
                .map(|prompt| complete(&model, prompt, GRAPH_MAX_LEN)),
        )
        .await?;
        rounds.push(traces.into_iter().map(|(trace, _)| trace).collect());
    }
    Ok(rounds)
}

// prompts of different lengths, each from a different offset of the long prompt
fn graph_prompts() -> Vec<Vec<u32>> {
    let long = long_prompt();
    GRAPH_PROMPT_LENS
        .iter()
        .enumerate()
        .map(|(i, &len)| long[i * LONG_PROMPT_STRIDE..i * LONG_PROMPT_STRIDE + len].to_vec())
        .collect()
}

// Each GRAPH_PROMPTS entry's greedy (token, logprob) per step, at the sparse budget.
const GRAPH_TRACES: [&[(u32, f32)]; GRAPH_PROMPT_LENS.len()] = [
    &[
        (60, -2.5534904),
        (70, -2.3135185),
        (42, -2.4721172),
        (228, -1.8240471),
        (189, -1.8332641),
        (239, -2.9075077),
        (41, -1.3090783),
        (3, -1.7174006),
        (244, -2.3841913),
        (25, -1.9992934),
        (246, -3.1183913),
        (122, -2.0252943),
        (193, -2.7879453),
        (2, -0.4540634),
        (136, -2.695309),
        (57, -1.7656752),
        (168, -0.66245633),
        (68, -2.108305),
        (128, -2.22468),
        (122, -1.3781013),
        (33, -2.8063502),
        (153, -1.9863819),
        (153, -1.7493929),
        (188, -1.812524),
    ],
    &[
        (40, -2.0535254),
        (81, -2.0802085),
        (264, -1.8805361),
        (147, -2.533749),
        (227, -0.272414),
        (82, -2.3933406),
        (117, -1.9762601),
        (264, -1.7551174),
        (264, -1.8713763),
        (189, -1.7934773),
        (100, -2.1364064),
        (122, -0.8744887),
        (209, -1.6428919),
        (76, -1.6746298),
        (70, -2.6219382),
        (23, -1.6738174),
        (188, -0.5108403),
        (254, -1.1494402),
        (204, -1.9505264),
        (103, -2.1379142),
        (210, -1.9221743),
        (154, -0.82791966),
        (254, -1.7986124),
        (188, -1.1445597),
    ],
    &[
        (142, -1.0860167),
        (130, -2.4738207),
        (128, -2.9085805),
        (9, -2.0025253),
        (186, -1.5429668),
        (103, -2.159467),
        (104, -2.6143),
        (104, -1.9917951),
        (250, -1.2910833),
        (12, -2.780106),
        (96, -2.0226889),
        (215, -1.0329583),
        (122, -2.149296),
        (12, -1.9449666),
        (107, -2.0361485),
        (214, -1.8467127),
        (9, -2.048369),
        (8, -2.4041233),
        (9, -1.7959902),
        (119, -2.3149245),
        (264, -1.1169198),
        (79, -1.9506046),
        (122, -1.5057116),
        (173, -2.4235408),
    ],
    &[
        (9, -2.3677666),
        (135, -0.96073306),
        (54, -2.8854082),
        (173, -1.7692586),
        (167, -0.64461845),
        (188, -1.841511),
        (76, -2.2547326),
        (120, -1.8371007),
        (115, -1.5641576),
        (12, -2.531162),
        (120, -1.3355253),
        (116, -1.7832023),
        (122, -1.8450652),
        (229, -1.9831185),
        (211, -1.4042349),
        (122, -1.1627425),
        (127, -1.5906926),
        (167, -2.3557105),
        (19, -1.8252149),
        (50, -2.500065),
        (12, -0.5008647),
        (64, -1.5714575),
        (70, -2.3207943),
        (67, -2.6226983),
    ],
    &[
        (168, -2.2089527),
        (185, -1.7278543),
        (172, -2.2864778),
        (173, -1.7341173),
        (93, -2.1984992),
        (231, -1.7880979),
        (211, -1.7926258),
        (242, -2.1178164),
        (168, -1.5733213),
        (54, -2.4383707),
        (167, -1.5423478),
        (167, -0.67659986),
        (175, -2.8122938),
        (96, -1.8376199),
        (167, -1.6300827),
        (258, -1.604981),
        (82, -2.4263382),
        (107, -1.4796622),
        (201, -1.1285124),
        (210, -1.1276088),
        (101, -2.2140083),
        (66, -1.2020565),
        (2, -0.69250077),
        (107, -1.6482325),
    ],
];

fn assert_rounds_match_and_anchor(rounds: &decode_graphs::Rounds) {
    let anchor: Vec<&[(u32, f32)]> = rounds.last().unwrap().iter().map(Vec::as_slice).collect();
    decode_graphs::assert_traces_up_to_ties(rounds, &anchor);
    for (i, (got, want)) in anchor.iter().zip(&GRAPH_TRACES).enumerate() {
        assert_eq!(got[0].0, want[0].0, "prompt {i} step 0 token moved");
        assert!(
            (got[0].1 - want[0].1).abs() < 0.10,
            "prompt {i} step 0 logprob moved: {} vs {}",
            got[0].1,
            want[0].1
        );
    }
}

// Decode steps replay captured graphs (PLE's rows gathered by a host function, QSA's plan built on the device), in
// batches of rows at different positions, and decode as the eager steps do.
#[tokio::test]
async fn flash_next_decode_replays_cuda_graphs() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let snapshotter = decode_graphs::recorder();
    let rounds = sparse_paged_rounds().await?;
    decode_graphs::assert_replayed(&decode_graphs::Counters::take(&snapshotter));
    assert_rounds_match_and_anchor(&rounds);
    Ok(())
}

#[tokio::test]
async fn flash_next_decode_without_cuda_graphs_matches() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    decode_graphs::disable_graphs();
    let snapshotter = decode_graphs::recorder();
    let rounds = sparse_paged_rounds().await?;
    decode_graphs::assert_disabled(&decode_graphs::Counters::take(&snapshotter));
    assert_rounds_match_and_anchor(&rounds);
    Ok(())
}

// Each position's logprob of the next token of `tokens`, as one prefill scores them.
const RING_BITS: usize = 2;
// 0.1 as f16, which opens every ring
const RING_SCALE: u16 = 0x2E66;
const RING_SHARDS: usize = 2;
// the widths an EXL3 linear's sides are multiples of, and its tiles
const EXL3_BLOCK: usize = 128;
const EXL3_TILE: usize = 16;

// An EXL3 checkpoint's n-gram table is tens of GB decoded, so its UQFF keeps the rings, bit for bit
async fn an_exl3_ngram_table_reloads_from_uqff_as_its_rings() -> anyhow::Result<()> {
    use inference_quant::exl3::ring::{NGRAM_ROW, ring_words};
    use inference_tensor::{Device, Tensor, safetensors};
    let heads = 16;
    let shape = TinyShape {
        ple_embed_dim: heads * NGRAM_ROW,
        hidden: EXL3_BLOCK,
        moe_intermediate: EXL3_BLOCK,
        ..TINY_SHAPE
    };
    let checkpoint = tiny_flash_next_shaped(DENSE_BUDGET, false, &shape)?;
    let config_path = checkpoint.path().join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&config_path)?)?;
    let cfg: TextConfig = serde_json::from_value(config.clone())?;
    let hash = PleHash::derive(&cfg, &cfg.ple()?.expect("a PLE layer"), 0);
    config["quantization_config"] =
        serde_json::json!({"quant_method": "exl3", "version": "0.0.1", "bits": 2.0});
    std::fs::write(&config_path, config.to_string())?;

    let file = checkpoint.path().join("model.safetensors");
    let mut weights = safetensors::load(&file, &Device::Cpu)?;
    let name = weights
        .keys()
        .find(|name| name.ends_with("ngram_embedding.weight"))
        .expect("an n-gram table")
        .clone();
    let table = name.trim_end_matches(".weight").to_string();
    let rows = weights.remove(&name).unwrap().dim(0)?;
    let words = ring_words(NGRAM_ROW, RING_BITS);
    let mut state = 1u32;
    let mut random = |len: usize| {
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 16) as u16).cast_signed()
            })
            .collect::<Vec<_>>()
    };
    let mut rings = random(rows * words);
    for ring in rings.chunks_mut(words) {
        ring[0] = RING_SCALE.cast_signed();
    }
    // the experts of an EXL3 checkpoint are always packed
    for layer in 0..NUM_LAYERS {
        let experts = format!("{EXPERTS_PREFIX}.{layer}.mlp.experts");
        for fused in ["gate_up_proj", "down_proj"] {
            weights.remove(&format!("{experts}.{fused}"));
        }
        for expert in 0..MOE_EXPERTS {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let tiles = EXL3_BLOCK / EXL3_TILE;
                let tile_words = EXL3_TILE * RING_BITS;
                let trellis = random(tiles * tiles * tile_words);
                let trellis = Tensor::from_vec(trellis, (tiles, tiles, tile_words), &Device::Cpu)?;
                let scale = Tensor::full(0.3f32, EXL3_BLOCK, &Device::Cpu)?;
                let name = format!("{experts}.{expert}.{proj}");
                weights.insert(format!("{name}.trellis"), trellis);
                weights.insert(format!("{name}.suh"), scale.clone());
                weights.insert(format!("{name}.svh"), scale);
            }
        }
    }
    let mut packed = std::collections::HashMap::new();
    let shard_rows = rows.div_ceil(RING_SHARDS);
    for (shard, rings) in rings.chunks(shard_rows * words).enumerate() {
        let rings = Tensor::from_vec(rings.to_vec(), (rings.len() / words, words), &Device::Cpu)?;
        packed.insert(format!("{table}.shard_{shard}.trellis"), rings);
    }
    let bias = (0..heads * NGRAM_ROW)
        .map(|i| (i % 7) as f32 * 0.01)
        .collect::<Vec<_>>();
    let bias = Tensor::from_vec(bias, (heads, NGRAM_ROW), &Device::Cpu)?;
    packed.insert(format!("{table}.head_bias"), bias);
    let offsets = hash
        .head_offsets
        .iter()
        .map(|&o| o as i64)
        .collect::<Vec<_>>();
    packed.insert(
        format!("{table}.head_offsets"),
        Tensor::from_vec(offsets, heads, &Device::Cpu)?,
    );
    weights.extend(packed.clone());
    safetensors::save(&weights, &file)?;

    a_uqff_keeps_the_table(checkpoint.path(), packed).await
}

async fn a_uqff_keeps_the_table(
    checkpoint: &std::path::Path,
    table: std::collections::HashMap<String, inference_tensor::Tensor>,
) -> anyhow::Result<()> {
    let builder = TextModelBuilder::new(checkpoint.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_isq(inference::IsqType::Q8_0);
    let uqff = tempfile::tempdir()?;
    let quantized = builder
        .write_uqff(uqff.path().join("model.uqff"))
        .build()
        .await?;
    a_uqff_alone_scores_as(quantized, uqff.path(), table).await
}

// `written` and the UQFF it wrote, loaded without its source, score alike, and `table`'s tensors are in it bit for bit
async fn a_uqff_alone_scores_as(
    written: Model,
    uqff: &std::path::Path,
    table: std::collections::HashMap<String, inference_tensor::Tensor>,
) -> anyhow::Result<()> {
    use inference_tensor::{Device, Tensor, safetensors};
    let expected = score(&written, &PROMPT).await?;
    drop(written);
    let reloaded =
        inference::UqffTextModelBuilder::new(uqff.to_string_lossy(), traces::uqff_files(uqff)?)
            .into_inner()
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .build()
            .await?;
    let actual = score(&reloaded, &PROMPT).await?;
    anyhow::ensure!(actual == expected, "{expected:?} became {actual:?}");

    let mut kept = safetensors::load(uqff.join("residual.safetensors"), &Device::Cpu)?;
    for file in traces::uqff_files(uqff)? {
        kept.extend(safetensors::load(uqff.join(file), &Device::Cpu)?);
    }
    for (name, tensor) in table {
        // a GGUF's model has another prefix than the checkpoint it came from
        let layer = &name[name.find("layers.").expect("a layer's tensor")..];
        let (_, kept) = kept
            .iter()
            .find(|(name, _)| name.ends_with(layer))
            .ok_or_else(|| anyhow::anyhow!("the UQFF has no {name}"))?;
        let bytes = |t: &Tensor| -> anyhow::Result<Vec<u8>> {
            let mut bytes = Vec::new();
            t.write_bytes(&mut bytes)?;
            Ok(bytes)
        };
        anyhow::ensure!(bytes(kept)? == bytes(&tensor)?, "{name} changed");
    }
    Ok(())
}

// the n-gram table of a tiny checkpoint as its row shards, or as one tensor
fn plain_table(
    checkpoint: &std::path::Path,
    shards: Option<usize>,
) -> anyhow::Result<std::collections::HashMap<String, inference_tensor::Tensor>> {
    use inference_tensor::{DType, Device, safetensors};
    let file = checkpoint.join("model.safetensors");
    let mut weights = safetensors::load(&file, &Device::Cpu)?;
    let name = weights
        .keys()
        .find(|name| name.ends_with("ngram_embedding.weight"))
        .expect("an n-gram table")
        .clone();
    let table = weights.remove(&name).unwrap().to_dtype(DType::F32)?;
    let prefix = name.trim_end_matches(".weight");
    let mut stored = std::collections::HashMap::new();
    match shards {
        Some(shards) => {
            let rows = table.dim(0)?;
            let chunk = rows.div_ceil(shards);
            for part in 0..shards {
                let first = part * chunk;
                let shard = table.narrow(0, first, chunk.min(rows - first))?;
                stored.insert(
                    format!("{prefix}.shard_{part}.weight"),
                    shard.force_contiguous()?,
                );
            }
        }
        None => {
            stored.insert(name, table);
        }
    }
    weights.extend(stored.clone());
    safetensors::save(&weights, &file)?;
    Ok(stored)
}

async fn a_plain_ngram_table_reloads_from_uqff_as_it_is_stored() -> anyhow::Result<()> {
    for shards in [None, Some(3)] {
        let checkpoint = tiny_flash_next(DENSE_BUDGET)?;
        let stored = plain_table(checkpoint.path(), shards)?;
        a_uqff_keeps_the_table(checkpoint.path(), stored)
            .await
            .map_err(|e| e.context(format!("{shards:?} shards")))?;
    }
    Ok(())
}

async fn an_fp8_ngram_table_reloads_from_uqff_as_it_is_stored() -> anyhow::Result<()> {
    let (modelopt, _) = modelopt_checkpoints()?;
    let mut stored = inference_tensor::safetensors::load(
        modelopt.path().join("model.safetensors"),
        &inference_tensor::Device::Cpu,
    )?;
    stored.retain(|name, _| name.contains(".ngram_embedding."));
    anyhow::ensure!(stored.len() == TABLE_SHARDS + 1, "{:?}", stored.keys());
    a_uqff_keeps_the_table(modelopt.path(), stored).await
}

// A GGUF keeps its table as blocks, which its UQFF holds byte for byte
async fn a_gguf_ngram_table_reloads_from_uqff_as_its_blocks() -> anyhow::Result<()> {
    use inference_gguf::hf_convert::{ConvertOptions, FloatType, HfGgufSource};
    use inference_quant::{
        GgufArchive, GgufType,
        requantize::{DEFAULT_GPTQ_DAMP, Quantizer, RequantizePlan, requantize_source},
    };
    use inference_tensor::{DType, Device, Tensor, safetensors};
    const FILE: &str = "model.gguf";
    let shape = TinyShape {
        // a Q8_0 block a row for each of the 16 heads
        ple_embed_dim: 16 * 32,
        ..TINY_SHAPE
    };
    let checkpoint = tiny_flash_next_shaped(DENSE_BUDGET, false, &shape)?;
    let stored = plain_table(checkpoint.path(), Some(1))?;
    let shard = stored.keys().next().expect("a shard");
    let ple = shard.split(".ngram_embedding").next().expect("a prefix");
    let config = std::fs::read_to_string(checkpoint.path().join("config.json"))?;
    let cfg: TextConfig = serde_json::from_str(&config)?;
    let hash = PleHash::derive(&cfg, &cfg.ple()?.expect("a PLE layer"), 0);
    let file = checkpoint.path().join("model.safetensors");
    let mut weights = safetensors::load(&file, &Device::Cpu)?;
    for (name, values) in [
        ("layer_multipliers", &hash.layer_multipliers),
        ("ngram_heads_offsets", &hash.head_offsets),
        ("ngram_heads_vocab_sizes", &hash.head_vocab_sizes),
    ] {
        let values = values.iter().map(|&v| v as i64).collect::<Vec<_>>();
        let values = Tensor::new(values.as_slice(), &Device::Cpu)?;
        weights.insert(format!("{ple}.{name}"), values);
    }
    safetensors::save(&weights, &file)?;

    let source = HfGgufSource::open(
        checkpoint.path(),
        &ConvertOptions {
            outtype: Some(FloatType::F32),
            tokenizer_pre: Some("default".to_string()),
        },
    )?;
    let plan = RequantizePlan {
        rules: vec![(
            regex::Regex::new(r"^per_layer_token_embd\.weight$")?,
            GgufType::Q8_0,
        )],
        imatrix: None,
        quantizer: Quantizer::LlamaCpp,
        reuse: Vec::new(),
        only: None,
        gpu: None,
        hessians: None,
        hessian_weights_only: false,
        gptq_damp: DEFAULT_GPTQ_DAMP,
        report_hessians: None,
        checkpoint: None,
    };
    let gguf = tempfile::tempdir()?;
    requantize_source(&source, &gguf.path().join(FILE), &plan, |_, _, _| {})?;
    let archive = GgufArchive::open([gguf.path().join(FILE)])?;
    let blocks = archive
        .tensor_data("per_layer_token_embd.weight")?
        .into_bytes();
    let rows = blocks.len() / 34;
    let table = format!("{ple}.ngram_embedding");
    let scalar = |value: u32| Tensor::new(value, &Device::Cpu);
    let kept = std::collections::HashMap::from([
        (
            format!("{table}.blocks"),
            Tensor::from_raw_buffer(&blocks, DType::U8, &[rows, 34], &Device::Cpu)?,
        ),
        (format!("{table}.blocks_type"), scalar(GgufType::Q8_0.id())?),
        (format!("{table}.blocks_cols"), scalar(32)?),
    ]);
    let uqff = tempfile::tempdir()?;
    let written =
        inference::GgufModelBuilder::new(gguf.path().to_string_lossy(), vec![FILE.to_string()])
            .with_tok_model_id(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .with_isq(inference::IsqType::Q8_0)
            .write_uqff(uqff.path().join("model.uqff"))
            .build()
            .await?;
    a_uqff_alone_scores_as(written, uqff.path(), kept).await
}

async fn score(model: &Model, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
    let scored = model
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: None,
            model: None,
            prompt: PromptInput::Tokens(tokens.to_vec()),
            output: Default::default(),
            audio: Vec::new(),
        })
        .await?;
    Ok(scored
        .token_logprobs
        .iter()
        .skip(1)
        .map(|logprob| logprob.unwrap_or(f32::NAN))
        .collect())
}

// The same weights in Qwen4's release layout (its class names, the tokenizer under tokenizer-compat/ beside a root
// tiktoken file) load as Qwen3.8-Flash-Next and score alike.
async fn qwen4_release_layout_scores_as_flash_next() -> anyhow::Result<()> {
    let checkpoint = tiny_flash_next(DENSE_BUDGET)?;
    let release = tempfile::tempdir()?;
    for entry in std::fs::read_dir(checkpoint.path())? {
        let path = entry?.path();
        std::fs::copy(
            &path,
            release.path().join(path.file_name().expect("a file")),
        )?;
    }
    let config_path = release.path().join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&config_path)?)?;
    config["architectures"] = serde_json::json!([QWEN4_ARCHITECTURE]);
    config["model_type"] = QWEN4_MODEL_TYPE.into();
    std::fs::write(&config_path, config.to_string())?;
    let compat = release.path().join(QWEN4_TOKENIZER_DIR);
    std::fs::create_dir(&compat)?;
    for file in QWEN4_TOKENIZER_FILES {
        std::fs::rename(release.path().join(file), compat.join(file))?;
    }
    std::fs::write(release.path().join(QWEN4_TIKTOKEN), b"not a tokenizer")?;
    let load = |dir: &std::path::Path| {
        TextModelBuilder::new(dir.to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .build()
    };
    let tokens = long_prompt();
    let flash_next = score(&load(checkpoint.path()).await?, &tokens).await?;
    let qwen4 = score(&load(release.path()).await?, &tokens).await?;
    anyhow::ensure!(
        flash_next == qwen4,
        "Qwen4's layout scores differently: {flash_next:?} vs {qwen4:?}"
    );
    Ok(())
}

// NVIDIA's ModelOpt Qwen4 layout: routed experts NVFP4 one tensor set per expert, the n-gram table FP8 row shards under
// one table scale
const MODELOPT_SEED: u64 = 0x6d6f_7074;
const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];
const NVFP4_BLOCK: usize = 16;
// block scales of 0.25 to 0.47, table values of 1/32 to 1.9 (E4M3 bytes)
const NVFP4_SCALE_BYTES: std::ops::Range<u8> = 0x28..0x30;
const FP8_VALUE_BYTES: std::ops::Range<u8> = 0x10..0x3f;
// each expert projection's second-level scale, 2^-6 to 2^-4, and the table's
const NVFP4_GLOBAL_EXPONENTS: std::ops::RangeInclusive<i32> = -6..=-4;
const FP8_TABLE_SCALE: f32 = 0.0625;
const TABLE_SHARDS: usize = 2;
const MODELOPT_LOGPROB_TOLERANCE: f32 = 1e-3;

fn e4m3(byte: u8) -> f32 {
    let (exponent, mantissa) = (i32::from((byte >> 3) & 0x0f), f32::from(byte & 0x07));
    let magnitude = if exponent == 0 {
        mantissa / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7)
    };
    if byte & 0x80 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

// One expert projection as ModelOpt stores its weights (`weight`, `weight_scale`, `weight_scale_2`) and the
// `[rows, cols]` values it decodes to.
fn nvfp4_projection(
    rng: &mut rand::rngs::StdRng,
    rows: usize,
    cols: usize,
) -> anyhow::Result<(
    Vec<(&'static str, inference_tensor::Tensor)>,
    inference_tensor::Tensor,
)> {
    use inference_tensor::{DType, Device, Tensor};
    use rand::Rng;
    let dev = &Device::Cpu;
    let packed = (0..rows * cols / 2)
        .map(|_| rng.random::<u8>())
        .collect::<Vec<_>>();
    let scales = (0..rows * cols / NVFP4_BLOCK)
        .map(|_| rng.random_range(NVFP4_SCALE_BYTES))
        .collect::<Vec<_>>();
    let global = 2f32.powi(rng.random_range(NVFP4_GLOBAL_EXPONENTS));
    let values = (0..rows * cols)
        .map(|i| {
            let nibble = (packed[i / 2] >> (4 * (i % 2))) & 0x0f;
            E2M1[usize::from(nibble)] * e4m3(scales[i / NVFP4_BLOCK]) * global
        })
        .collect::<Vec<_>>();
    let stored = vec![
        (
            "weight",
            Tensor::from_raw_buffer(&packed, DType::U8, &[rows, cols / 2], dev)?,
        ),
        (
            "weight_scale",
            Tensor::from_raw_buffer(&scales, DType::F8E4M3, &[rows, cols / NVFP4_BLOCK], dev)?,
        ),
        ("weight_scale_2", Tensor::new(global, dev)?),
    ];
    Ok((stored, Tensor::from_vec(values, (rows, cols), dev)?))
}

// The tiny checkpoint in ModelOpt's layout, and its twin holding the values the ModelOpt one decodes to.
fn modelopt_checkpoints() -> anyhow::Result<(tempfile::TempDir, tempfile::TempDir)> {
    use inference_tensor::{DType, Device, Tensor};
    use rand::{Rng, SeedableRng};
    let base = tiny_flash_next(DENSE_BUDGET)?;
    let dev = &Device::Cpu;
    let mut weights =
        inference_tensor::safetensors::load(base.path().join("model.safetensors"), dev)?;
    let rng = &mut rand::rngs::StdRng::seed_from_u64(MODELOPT_SEED);
    let mut modelopt = std::collections::HashMap::new();
    let mut quantized_layers = serde_json::Map::new();
    for layer in 0..NUM_LAYERS {
        let experts = format!("{EXPERTS_PREFIX}.{layer}.mlp.experts");
        let dtype = weights[&format!("{experts}.gate_up_proj")].dtype();
        let (mut gate_up, mut down) = (Vec::new(), Vec::new());
        for expert in 0..MOE_EXPERTS {
            let mut decoded = Vec::new();
            for (name, rows, cols) in [
                ("gate_proj", MOE_INTERMEDIATE, HIDDEN),
                ("up_proj", MOE_INTERMEDIATE, HIDDEN),
                ("down_proj", HIDDEN, MOE_INTERMEDIATE),
            ] {
                let (stored, values) = nvfp4_projection(rng, rows, cols)?;
                for (suffix, tensor) in stored {
                    modelopt.insert(format!("{experts}.{expert}.{name}.{suffix}"), tensor);
                }
                decoded.push(values);
            }
            gate_up.push(Tensor::cat(&decoded[..2], 0)?);
            down.push(decoded[2].clone());
        }
        weights.insert(
            format!("{experts}.gate_up_proj"),
            Tensor::stack(&gate_up, 0)?.to_dtype(dtype)?,
        );
        weights.insert(
            format!("{experts}.down_proj"),
            Tensor::stack(&down, 0)?.to_dtype(dtype)?,
        );
        quantized_layers.insert(
            experts,
            serde_json::json!({"quant_algo": "W4A16_NVFP4", "group_size": NVFP4_BLOCK}),
        );
    }
    let table_name = weights
        .keys()
        .find(|name| name.ends_with("ngram_embedding.weight"))
        .ok_or_else(|| anyhow::anyhow!("the tiny checkpoint has no n-gram table"))?
        .clone();
    let table = weights[&table_name].clone();
    let (rows, cols) = table.dims2()?;
    let bytes = (0..rows * cols)
        .map(|_| rng.random_range(FP8_VALUE_BYTES) | if rng.random() { 0x80 } else { 0 })
        .collect::<Vec<_>>();
    let values = bytes
        .iter()
        .map(|&b| e4m3(b) * FP8_TABLE_SCALE)
        .collect::<Vec<_>>();
    weights.insert(
        table_name.clone(),
        Tensor::from_vec(values, (rows, cols), dev)?.to_dtype(table.dtype())?,
    );
    let table_prefix = table_name.trim_end_matches(".weight").to_string();
    let chunk = rows.div_ceil(TABLE_SHARDS);
    for (part, shard) in bytes.chunks(chunk * cols).enumerate() {
        modelopt.insert(
            format!("{table_prefix}.shard_{part}.weight"),
            Tensor::from_raw_buffer(shard, DType::F8E4M3, &[shard.len() / cols, cols], dev)?,
        );
    }
    modelopt.insert(
        format!("{table_prefix}.weight_scale"),
        Tensor::new(&[FP8_TABLE_SCALE], dev)?,
    );
    quantized_layers.insert(
        table_prefix.clone(),
        serde_json::json!({"quant_algo": "FP8"}),
    );
    for (name, tensor) in &weights {
        let quantized = name.contains(".mlp.experts.") || *name == table_name;
        if !quantized {
            modelopt.insert(name.clone(), tensor.clone());
        }
    }
    let copy_dir = |weights: &std::collections::HashMap<String, Tensor>,
                    quantization: Option<serde_json::Value>|
     -> anyhow::Result<tempfile::TempDir> {
        let dir = tempfile::tempdir()?;
        for entry in std::fs::read_dir(base.path())? {
            let path = entry?.path();
            std::fs::copy(&path, dir.path().join(path.file_name().expect("a file")))?;
        }
        inference_tensor::safetensors::save(weights, dir.path().join("model.safetensors"))?;
        if let Some(quantization) = quantization {
            let config_path = dir.path().join("config.json");
            let mut config: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&config_path)?)?;
            config["quantization_config"] = quantization;
            std::fs::write(&config_path, config.to_string())?;
        }
        Ok(dir)
    };
    // the release's config but weight-only NVFP4 (it also quantizes activations, by static input scales), so the
    // experts decode exactly
    let quantization = serde_json::json!({
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "producer": {"name": "modelopt", "version": "0.0.0"},
        "quantized_layers": quantized_layers,
        "config_groups": {
            "group_0": {
                "weights": {"dynamic": false, "num_bits": 4, "type": "float", "group_size": NVFP4_BLOCK},
                "targets": quantized_layers.keys().filter(|k| k.ends_with(".experts")).collect::<Vec<_>>()
            },
            "group_1": {
                "input_activations": {"dynamic": false, "num_bits": 8, "type": "float"},
                "weights": {"dynamic": false, "num_bits": 8, "type": "float"},
                "targets": [table_prefix]
            }
        },
        "ignore": ["lm_head"]
    });
    let modelopt = copy_dir(&modelopt, Some(quantization))?;
    let twin = copy_dir(&weights, None)?;
    Ok((modelopt, twin))
}

// NVIDIA's ModelOpt Qwen4 layout loads and scores as the values it decodes to.
async fn qwen4_modelopt_checkpoint_scores_as_its_values() -> anyhow::Result<()> {
    let (modelopt, twin) = modelopt_checkpoints()?;
    let load = |dir: &std::path::Path, device: Option<&str>| {
        let builder = TextModelBuilder::new(dir.to_string_lossy()).with_dtype(ModelDType::F32);
        match device {
            Some(device) => builder.with_device(device),
            None => builder.with_force_cpu(),
        }
        .build()
    };
    let tokens = long_prompt();
    let metal = cfg!(feature = "metal").then_some(Some("metal:0"));
    // each on its own device: the CPU's F16 K/V alone moves the scores by more than the tolerance
    for device in std::iter::once(None).chain(metal) {
        let values = score(&load(twin.path(), device).await?, &tokens).await?;
        let stored = score(&load(modelopt.path(), device).await?, &tokens).await?;
        let worst = values
            .iter()
            .zip(&stored)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        anyhow::ensure!(
            worst <= MODELOPT_LOGPROB_TOLERANCE,
            "the ModelOpt checkpoint on {device:?} scores {worst} off its values: {stored:?} vs {values:?}"
        );
    }
    Ok(())
}

// Past the budget a prompt that extends a cached one reads the cached blocks' indexer keys and decodes as a cold run.
// Metal checkpoints the recurrent state where a prompt ends, so the cached one ends on a block.
#[tokio::test]
async fn flash_next_metal_extends_a_cached_prompt_as_a_cold_run() -> anyhow::Result<()> {
    if !on_metal() {
        return Ok(());
    }
    let prompt = gathered_prefill_prompt();
    let checkpoint = tiny_flash_next(SPARSE_BUDGET)?;
    let mut traces = Vec::new();
    for warm in [false, true] {
        let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_prefix_cache_n(Some(PREFIX_CACHE_SEQS))
            .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
            .build()
            .await?;
        if warm {
            complete(&model, &prompt[..METAL_CACHED_PROMPT_LEN], GENERATED).await?;
        }
        let (trace, cached) = complete(&model, &prompt, GENERATED).await?;
        anyhow::ensure!(
            cached == if warm { METAL_CACHED_PROMPT_LEN } else { 0 },
            "{cached} cached prompt tokens"
        );
        traces.push(trace);
    }
    anyhow::ensure!(
        traces::close(&traces[0], &traces[1], CACHED_LOGPROB_TOLERANCE),
        "a prefix hit changed decoding: {:?} vs {:?}",
        traces[0],
        traces[1]
    );
    Ok(())
}

// Layers on the CPU beside the GPU run in F32 and hand BF16 back: a split model scores the F32 reference no worse
// than the model all on the GPU in BF16 does (this random checkpoint amplifies BF16 error at a few positions, so
// the comparison is of the mean).
async fn flash_next_split_across_gpu_and_cpu_scores_as_on_the_gpu() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let checkpoint = tiny_flash_next(DENSE_BUDGET)?;
    let tokens = long_prompt();
    let build = |builder: TextModelBuilder| async move { builder.build().await };
    let path = checkpoint.path().to_string_lossy().to_string();
    let reference = build(
        TextModelBuilder::new(&path)
            .with_dtype(ModelDType::F32)
            .with_force_cpu(),
    )
    .await?;
    let expected = score(&reference, &tokens).await?;
    drop(reference);
    let mean_error = |scored: &[f32]| {
        expected
            .iter()
            .zip(scored)
            .map(|(e, a)| (e - a).abs())
            .sum::<f32>()
            / expected.len() as f32
    };
    let gpu = build(TextModelBuilder::new(&path).with_dtype(ModelDType::BF16)).await?;
    let on_gpu = mean_error(&score(&gpu, &tokens).await?);
    drop(gpu);
    let split = build(
        TextModelBuilder::new(&path)
            .with_dtype(ModelDType::BF16)
            .with_device_layers(vec![format!("0:{}", NUM_LAYERS / 2)]),
    )
    .await?;
    let scored = score(&split, &tokens).await?;
    let split_error = mean_error(&scored);
    anyhow::ensure!(
        scored.len() == expected.len() && split_error <= on_gpu * SPLIT_ERROR_RATIO,
        "the split model scores worse: mean logprob error {split_error} against {on_gpu} on the GPU"
    );
    Ok(())
}

// A DFlash drafter on Flash-Next drafts from the mean of the hyper-connection streams, and greedy output holds up to
// BF16 near ties (verification batches rows unlike plain decode): rejected drafts leave PLE's conv state, QSA's pooled
// keys and the indexer cache to be undone.
#[tokio::test]
async fn flash_next_dflash_drafts_and_keeps_greedy_output() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let snapshotter = decode_graphs::recorder();
    for budget in [DENSE_BUDGET, SPARSE_BUDGET] {
        for tap in DFLASH_HYPER_TAPS {
            dflash_keeps_greedy_output(budget, tap).await?;
        }
    }
    let counters = decode_graphs::Counters::take(&snapshotter);
    decode_graphs::assert_replayed(&counters);
    decode_graphs::assert_only_prompts_skip(&counters);
    Ok(())
}

async fn dflash_keeps_greedy_output(budget: usize, hyper_tap: &str) -> anyhow::Result<()> {
    let checkpoint = tiny_flash_next(budget)?;
    let plain = paged_prefix_model(&checkpoint).await?;
    let (expected, _) = complete(&plain, &PROMPT, GENERATED).await?;
    drop(plain);
    let drafter = tiny_drafter::tiny_drafter(
        &tiny_drafter::DrafterTarget {
            hidden: HIDDEN,
            vocab: VOCAB,
            taps: &DFLASH_TAPS,
        },
        serde_json::json!({
            "architectures": ["DFlashDraftModel"],
            "block_size": DFLASH_BLOCK,
            "layer_types": ["sliding_attention"],
            "sliding_window": DFLASH_WINDOW,
            "dflash_config": {"target_layer_ids": DFLASH_TAPS, "target_hidden": hyper_tap},
        }),
        None,
    )?;
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .with_mtp_model(drafter.path().to_string_lossy(), Some(DFLASH_N_PREDICT))
        .build()
        .await?;
    let (actual, _) = complete(&model, &PROMPT, GENERATED).await?;
    let drafts: usize = model
        .speculative_stats()?
        .data
        .iter()
        .map(|m| m.drafts)
        .sum();
    anyhow::ensure!(drafts > 0, "DFlash never drafted");
    same_up_to_ties(&actual, &expected, &format!("DFlash, budget {budget}"))
}

// A full-attention drafter keeps its context in paged layers after the indexer's, at the cache's q8 where it is q8,
// while the indexer's stay floats.
#[tokio::test]
async fn flash_next_full_attention_dflash_has_paged_layers_of_its_own() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let checkpoint = tiny_flash_next(SPARSE_BUDGET)?;
    let target = tiny_drafter::DrafterTarget {
        hidden: HIDDEN,
        vocab: VOCAB,
        taps: &DFLASH_TAPS,
    };
    let config = serde_json::json!({
        "architectures": ["DFlashDraftModel"],
        "block_size": DFLASH_BLOCK,
        "layer_types": ["full_attention"],
    });
    let drafter = tiny_drafter::tiny_drafter(&target, config, None)?;
    for cache_type in [PagedCacheType::Auto, PagedCacheType::Quant { k: 8, v: 8 }] {
        let builder = || -> anyhow::Result<TextModelBuilder> {
            let paged = inference::PagedAttentionMetaBuilder::default()
                .with_paged_cache_type(cache_type)
                .build()?;
            Ok(TextModelBuilder::new(checkpoint.path().to_string_lossy())
                .with_dtype(ModelDType::BF16)
                .with_paged_attn(paged))
        };
        let plain = builder()?.build().await?;
        let (expected, _) = complete(&plain, &PROMPT, GENERATED).await?;
        drop(plain);
        let model = builder()?
            .with_mtp_model(drafter.path().to_string_lossy(), Some(DFLASH_N_PREDICT))
            .build()
            .await?;
        let (actual, _) = complete(&model, &PROMPT, GENERATED).await?;
        let drafts = crate::tiny_harness::total_drafts(&model)?;
        anyhow::ensure!(drafts > 0, "{cache_type}: DFlash never drafted");
        same_up_to_ties(&actual, &expected, &format!("DFlash over {cache_type} K/V"))?;
    }
    Ok(())
}

// A speculative trace matches plain decode's until both pick different tokens at near-equal logprobs (a BF16 tie
// that verification's batching breaks the other way).
fn same_up_to_ties(
    actual: &traces::Trace,
    expected: &traces::Trace,
    label: &str,
) -> anyhow::Result<()> {
    for (step, (got, want)) in actual.iter().zip(expected).enumerate() {
        anyhow::ensure!(
            (got.1 - want.1).abs() < SPECULATIVE_LOGPROB_TOLERANCE,
            "{label}, step {step}: speculative {actual:?} against plain {expected:?}"
        );
        if got.0 != want.0 {
            return Ok(());
        }
    }
    anyhow::ensure!(
        actual.len() == expected.len(),
        "{label}: decode ended early: {actual:?}"
    );
    Ok(())
}

// Flash-Next's built-in MTP head drafts from the target's pre-mixer streams through its own QSA + MoE block and
// mixer, and greedy output holds up to BF16 near ties; on CUDA verify steps replay graphs as decode steps do.
#[tokio::test]
async fn flash_next_builtin_mtp_drafts_and_keeps_greedy_output() -> anyhow::Result<()> {
    if !on_cuda() && !on_metal() {
        return Ok(());
    }
    let snapshotter = decode_graphs::recorder();
    for budget in [DENSE_BUDGET, SPARSE_BUDGET] {
        let checkpoint = tiny_flash_next_with(budget, true)?;
        let plain = paged_prefix_model(&checkpoint).await?;
        let (expected, _) = complete(&plain, &PROMPT, GENERATED).await?;
        drop(plain);
        let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::BF16)
            .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
            .with_builtin_mtp(Some(MTP_N_PREDICT))
            .build()
            .await?;
        let (actual, _) = complete(&model, &PROMPT, GENERATED).await?;
        let drafts: usize = model
            .speculative_stats()?
            .data
            .iter()
            .map(|m| m.drafts)
            .sum();
        anyhow::ensure!(drafts > 0, "MTP never drafted at budget {budget}");
        same_up_to_ties(&actual, &expected, &format!("MTP, budget {budget}"))?;
    }
    if !on_cuda() {
        return Ok(());
    }
    let counters = decode_graphs::Counters::take(&snapshotter);
    decode_graphs::assert_replayed(&counters);
    decode_graphs::assert_only_prompts_skip(&counters);
    decode_graphs::assert_component_replayed(&counters, MTP_COMPONENT);
    Ok(())
}

// The built-in head loads from a checkpoint directory of its own (an updated MTP module beside an older model):
// drafting from a copy of the head drafts and keeps greedy output, and a copy short of one of its tensors fails to
// load though the model's own checkpoint has it, so the head is the directory's
#[tokio::test]
async fn flash_next_mtp_head_loads_from_a_checkpoint_of_its_own() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let checkpoint = tiny_flash_next_with(SPARSE_BUDGET, true)?;
    let plain = paged_prefix_model(&checkpoint).await?;
    let (expected, _) = complete(&plain, &PROMPT, GENERATED).await?;
    drop(plain);
    let weights = checkpoint.path().join("model.safetensors");
    let head: std::collections::HashMap<String, inference_tensor::Tensor> =
        inference_tensor::safetensors::load(&weights, &inference_tensor::Device::Cpu)?
            .into_iter()
            .filter(|(name, _)| name.starts_with("mtp."))
            .collect();
    anyhow::ensure!(!head.is_empty(), "the tiny checkpoint has no MTP head");
    let copy = tempfile::tempdir()?;
    inference_tensor::safetensors::save(&head, copy.path().join("model.safetensors"))?;
    let mut short = head.clone();
    anyhow::ensure!(
        short.remove("mtp.pre_fc_norm_hidden.weight").is_some(),
        "the tiny head has no pre_fc_norm_hidden"
    );
    let partial = tempfile::tempdir()?;
    inference_tensor::safetensors::save(&short, partial.path().join("model.safetensors"))?;
    let build = |dir: &std::path::Path| {
        TextModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::BF16)
            .with_paged_attn(
                inference::PagedAttentionMetaBuilder::default()
                    .build()
                    .expect("default paged attention"),
            )
            .with_builtin_mtp(Some(MTP_N_PREDICT))
            .with_mtp_checkpoint(dir.to_string_lossy())
            .build()
    };
    let model = build(copy.path()).await?;
    let (actual, _) = complete(&model, &PROMPT, GENERATED).await?;
    let drafts: usize = model
        .speculative_stats()?
        .data
        .iter()
        .map(|m| m.drafts)
        .sum();
    anyhow::ensure!(drafts > 0, "the head from a checkpoint never drafted");
    same_up_to_ties(&actual, &expected, "MTP head from a checkpoint")?;
    drop(model);
    anyhow::ensure!(
        build(partial.path()).await.is_err(),
        "a checkpoint short of the head's tensors loaded"
    );
    Ok(())
}

// With an autotuned depth the built-in MTP head drafts more than one depth over a run (the tuner probes the ones
// it has not timed), and greedy output holds up to BF16 near ties.
async fn flash_next_autotuned_mtp_varies_its_depth_and_keeps_greedy_output() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let checkpoint = tiny_flash_next_with(DENSE_BUDGET, true)?;
    let plain = paged_prefix_model(&checkpoint).await?;
    let (expected, _) = complete(&plain, &PROMPT, AUTO_DEPTH_GENERATED).await?;
    drop(plain);
    let model = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(None)
        .with_mtp_auto_depth()
        .build()
        .await?;
    let (actual, _) = complete(&model, &PROMPT, AUTO_DEPTH_GENERATED).await?;
    let stats = model.speculative_stats()?;
    let drafts: usize = stats.data.iter().map(|m| m.drafts).sum();
    anyhow::ensure!(drafts > 0, "MTP never drafted");
    let widths = stats
        .data
        .iter()
        .map(|m| m.drafts_per_width.clone())
        .collect::<Vec<_>>();
    // the total alone cannot tell: probes either side of the preferred depth can average back to it
    anyhow::ensure!(
        widths
            .iter()
            .flatten()
            .filter(|&&verified| verified > 0)
            .count()
            > 1,
        "every step drafted one depth: verified sequences by draft width {widths:?}"
    );
    same_up_to_ties(&actual, &expected, "autotuned MTP")
}

// A repeated prompt restores PLE's state with the recurrent snapshot and decodes as the cold run did.
async fn flash_next_prefix_hit_restores_the_ple_state() -> anyhow::Result<()> {
    let checkpoint = tiny_flash_next(DENSE_BUDGET)?;
    let model = restoring_prefix_model(&checkpoint).await?;
    let prompt = long_prompt();
    let (first, first_cached) = complete(&model, &prompt, GENERATED).await?;
    let (second, second_cached) = complete(&model, &prompt, GENERATED).await?;
    anyhow::ensure!(
        first_cached == 0 && second_cached > 0,
        "cached prompt tokens: {first_cached} then {second_cached}"
    );
    anyhow::ensure!(
        traces::close(&first, &second, CACHED_LOGPROB_TOLERANCE),
        "a prefix hit changed decoding: {first:?} vs {second:?}"
    );
    Ok(())
}

// Past QSA's budget a prefix hit restores the indexer's pooled keys with their pages and decodes as the cold run did,
// and the selection changes what the dense budget decodes.
async fn flash_next_sparse_prefix_hit_restores_the_indexer_keys() -> anyhow::Result<()> {
    let prompt = long_prompt();
    let mut traces = Vec::new();
    for budget in [SPARSE_BUDGET, DENSE_BUDGET] {
        let checkpoint = tiny_flash_next(budget)?;
        let model = restoring_prefix_model(&checkpoint).await?;
        let (first, first_cached) = complete(&model, &prompt, GENERATED).await?;
        let (second, second_cached) = complete(&model, &prompt, GENERATED).await?;
        anyhow::ensure!(
            first_cached == 0 && second_cached > 0,
            "cached prompt tokens: {first_cached} then {second_cached}"
        );
        anyhow::ensure!(
            traces::close(&first, &second, CACHED_LOGPROB_TOLERANCE),
            "a prefix hit changed decoding at budget {budget}: {first:?} vs {second:?}"
        );
        traces.push(first);
    }
    anyhow::ensure!(
        !traces::close(&traces[0], &traces[1], CACHED_LOGPROB_TOLERANCE),
        "QSA's selection left decoding as the dense budget's"
    );
    Ok(())
}

// A UQFF written from an ISQ load reloads every Flash-Next projection: hyper-connections, PLE, the indexer.
async fn flash_next_isq_load_and_a_reload_of_its_uqff_decode_alike() -> anyhow::Result<()> {
    let checkpoint = tiny_flash_next(DENSE_BUDGET)?;
    let uqff = tempfile::tempdir()?;
    let quantized = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_isq(inference::IsqType::Q8_0)
        .write_uqff(uqff.path().join("model.uqff"))
        .build()
        .await?;
    let (expected, _) = complete(&quantized, &PROMPT, GENERATED).await?;
    drop(quantized);
    let written = traces::uqff_files(uqff.path())?;
    anyhow::ensure!(!written.is_empty(), "no UQFF written");
    let reloaded = inference::UqffTextModelBuilder::new(
        checkpoint.path().to_string_lossy(),
        vec![written[0].clone()],
    )
    .into_inner()
    .with_dtype(ModelDType::F32)
    .with_force_cpu()
    .build()
    .await?;
    let (actual, _) = complete(&reloaded, &PROMPT, GENERATED).await?;
    anyhow::ensure!(
        traces::close(&expected, &actual, STEP_LOGPROB_TOLERANCE),
        "the UQFF reload decodes differently: {expected:?} vs {actual:?}"
    );
    Ok(())
}

// A model loaded on the host streams through the GPU a layer at a time (the hyper-connection streams, PLE reading the
// chunk's token ids, QSA attending densely): the base it writes in BF16 sits no further from the F32 model than the
// resident BF16 model on the GPU does (this random checkpoint amplifies BF16 error).
async fn flash_next_streams_its_layers_as_the_resident_model_scores() -> anyhow::Result<()> {
    use inference_nn::logits_reference::KldBase;
    if !cfg!(feature = "cuda") || inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let checkpoint = tiny_flash_next(DENSE_BUDGET)?;
    let dir = tempfile::tempdir()?;
    let text = dir.path().join("text.txt");
    std::fs::write(&text, STREAM_TEXT.repeat(STREAM_TEXT_REPEATS))?;
    let base_path = dir.path().join("base.kld");
    let job = KldBaseJob {
        text: text.clone(),
        n_ctx: STREAM_CTX,
        chunks: STREAM_CHUNKS,
        output: base_path.clone(),
    };
    let path = checkpoint.path().to_string_lossy().to_string();
    // the streamed GDN kernels run BF16
    TextModelBuilder::new(&path)
        .with_dtype(ModelDType::BF16)
        .with_measurement(MeasureConfig::WriteBase(job))
        .build()
        .await?;
    let mut base = KldBase::open(&base_path)?;
    anyhow::ensure!(
        base.n_chunk == STREAM_CHUNKS,
        "{} chunks written",
        base.n_chunk
    );
    // a Hessian collection over the same text streams alike, PLE's projections and the head (over the mixer's
    // collapsed width) among them
    let hessians = dir.path().join("hessians");
    TextModelBuilder::new(&path)
        .with_dtype(ModelDType::BF16)
        .with_measurement(MeasureConfig::Hessians(HessiansConfig::new(
            text,
            hessians.clone(),
        )))
        .build()
        .await?;
    let head = inference_tensor::safetensors::load(
        hessians.join("lm_head.safetensors"),
        &inference_tensor::Device::Cpu,
    )?;
    let head_dims = head["hin"].dims().to_vec();
    anyhow::ensure!(
        head_dims == [HIDDEN, HIDDEN],
        "the head's Hessian is {head_dims:?}"
    );
    anyhow::ensure!(
        std::fs::read_dir(&hessians)?
            .filter_map(Result::ok)
            .any(|entry| entry.file_name().to_string_lossy().contains(".ple.")),
        "no PLE Hessian written"
    );
    let request =
        |tokens: &[u32], reference: Option<inference::LogitsReference>| PromptLogitsRequest {
            output: if reference.is_some() {
                inference::LogitsOutput::Logprobs
            } else {
                inference::LogitsOutput::Logits
            },
            reference,
            record_from: None,
            decode_from: None,
            model: None,
            prompt: PromptInput::Tokens(tokens.to_vec()),
            audio: Vec::new(),
        };
    let reference = TextModelBuilder::new(&path)
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    // each chunk ran from the BOS where encoding adds one, as llama-perplexity's do
    let bos = reference
        .tokenize(inference_api::operations::TokenizeRequest {
            model: None,
            text: String::new(),
            add_special_tokens: true,
        })
        .await?
        .tokens
        .first()
        .copied();
    let chunks = base
        .tokens
        .chunks(base.n_ctx)
        .map(|chunk| {
            let mut chunk = chunk.to_vec();
            if let Some(bos) = bos {
                chunk[0] = bos;
            }
            chunk
        })
        .collect::<Vec<_>>();
    let mut streamed = Vec::new();
    let mut expected = Vec::new();
    for chunk in &chunks {
        let scored = reference
            .prompt_logits(request(chunk, Some(base.next_chunk()?)))
            .await?;
        streamed.extend(
            scored
                .divergence
                .ok_or_else(|| anyhow::anyhow!("no divergence"))?
                .kld,
        );
        let scored = reference.prompt_logits(request(chunk, None)).await?;
        expected.push((
            scored.vocab_size,
            scored.logits.ok_or_else(|| anyhow::anyhow!("no logits"))?,
        ));
    }
    drop(reference);
    let gpu = TextModelBuilder::new(&path)
        .with_dtype(ModelDType::BF16)
        .build()
        .await?;
    let mut resident = Vec::new();
    for (chunk, (vocab, f32_logits)) in chunks.iter().zip(&expected) {
        let scored = gpu.prompt_logits(request(chunk, None)).await?;
        let logits = scored.logits.ok_or_else(|| anyhow::anyhow!("no logits"))?;
        // the rows a base records, the BF16 model's distribution taken as the reference as the streamed base's is
        for row in STREAM_CTX / 2..STREAM_CTX - 1 {
            let rows =
                [&logits, f32_logits].map(|l| log_softmax(&l[row * vocab..(row + 1) * vocab]));
            resident.push(
                rows[0]
                    .iter()
                    .zip(&rows[1])
                    .map(|(p, q)| p.exp() * (p - q))
                    .sum::<f32>(),
            );
        }
    }
    // the median, since a position whose routes flip in BF16 dominates a mean
    let median = |mut klds: Vec<f32>| {
        klds.sort_by(f32::total_cmp);
        klds[klds.len() / 2]
    };
    let (streamed, resident) = (median(streamed), median(resident));
    anyhow::ensure!(
        streamed <= resident * SPLIT_ERROR_RATIO,
        "the streamed layers score worse: median KLD {streamed} from the F32 model against {resident} resident"
    );
    Ok(())
}

// A prompt scored against a reference on the paged path hands its logits to the scorer a slice at a time where the
// head computes them; that scores as the logits it would have returned: a reference made from those logits diverges
// by its encoding's rounding only, with the same top tokens and log-probabilities.
async fn flash_next_scores_a_reference_where_the_head_computes_it() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let checkpoint = tiny_flash_next(SPARSE_BUDGET)?;
    let model = paged_prefix_model(&checkpoint).await?;
    let prompt = long_prompt();
    let request = |output, reference| PromptLogitsRequest {
        reference,
        record_from: None,
        decode_from: None,
        model: None,
        prompt: PromptInput::Tokens(prompt.clone()),
        output,
        audio: Vec::new(),
    };
    let full = model
        .prompt_logits(request(LogitsOutput::Logits, None))
        .await?;
    let (vocab, logits) = (full.vocab_size, full.logits.clone().expect("full logits"));
    let first = prompt.len() / 2;
    let mut reference = LogitsReference {
        first_row: first,
        width: 0,
        ..Default::default()
    };
    for row in first..prompt.len() - 1 {
        let record = inference::base_record(&logits[row * vocab..][..vocab], vocab)?;
        reference
            .scales
            .push(f32::from_le_bytes(record[..4].try_into()?));
        reference
            .floors
            .push(f32::from_le_bytes(record[4..8].try_into()?));
        reference.width = (record.len() - 8) / 2;
        reference.codes.extend_from_slice(&record[8..]);
    }
    let scored = model
        .prompt_logits(request(LogitsOutput::Logprobs, Some(reference)))
        .await?;
    let divergence = scored
        .divergence
        .expect("a divergence against the reference");
    anyhow::ensure!(
        divergence.kld.len() == prompt.len() - 1 - first,
        "rows {}",
        divergence.kld.len()
    );
    anyhow::ensure!(
        divergence
            .kld
            .iter()
            .all(|kld| kld.abs() < REFERENCE_ROUNDING_KLD),
        "the reference's own logits diverge: {:?}",
        divergence.kld
    );
    anyhow::ensure!(
        divergence.same_top.iter().all(|same| *same),
        "top tokens differ"
    );
    for (row, (got, want)) in scored
        .token_logprobs
        .iter()
        .zip(&full.token_logprobs)
        .enumerate()
    {
        anyhow::ensure!(
            got.zip(*want)
                .is_none_or(|(g, w)| (g - w).abs() < SCORER_LOGPROB_TOLERANCE),
            "row {row}: {got:?} vs {want:?}"
        );
    }
    Ok(())
}

// Attention K/V in pinned host memory decodes exactly as in VRAM: the same kernels, reading over the bus; QSA's
// sparse budget makes decode gather its kept cells from the host cache. Both as the activations and as NVFP4.
async fn flash_next_kv_on_host_decodes_as_in_vram() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let checkpoint = tiny_flash_next_shaped(SPARSE_BUDGET, false, &QWEN4_SHAPE)?;
    // long enough that its prompt chunks gather each row's kept cells, over the host one block at a time
    let prompt = gathered_prefill_prompt();
    let load = |on_host: bool, cache_type: PagedCacheType| {
        let path = checkpoint.path().to_string_lossy().to_string();
        async move {
            TextModelBuilder::new(path)
                .with_dtype(ModelDType::BF16)
                .with_paged_attn(
                    inference::PagedAttentionMetaBuilder::default()
                        .with_kv_on_host(on_host)
                        .with_paged_cache_type(cache_type)
                        .build()?,
                )
                .build()
                .await
        }
    };
    // every prompt row's scores too: the QSA layer is the last, so only scoring sees a prompt row's attention
    let run = |on_host: bool, cache_type: PagedCacheType| {
        let prompt = prompt.clone();
        let load = &load;
        async move {
            let model = load(on_host, cache_type).await?;
            let (decoded, _) = complete(&model, &prompt, GENERATED).await?;
            let scored = model
                .prompt_logits(PromptLogitsRequest {
                    reference: None,
                    record_from: None,
                    decode_from: None,
                    model: None,
                    prompt: PromptInput::Tokens(prompt),
                    output: Default::default(),
                    audio: Vec::new(),
                })
                .await?;
            anyhow::Ok((decoded, scored.token_logprobs))
        }
    };
    for cache_type in [PagedCacheType::Auto, PagedCacheType::Nvfp4] {
        let (in_vram, vram_scores) = run(false, cache_type).await?;
        let (on_host, host_scores) = run(true, cache_type).await?;
        anyhow::ensure!(
            on_host == in_vram,
            "{cache_type}: host K/V decoded {on_host:?}, VRAM K/V {in_vram:?}"
        );
        anyhow::ensure!(
            host_scores == vram_scores,
            "{cache_type}: host K/V scored the prompt differently from VRAM K/V"
        );
    }
    Ok(())
}

// On a discrete Vulkan GPU the attention K/V in host memory decodes and scores exactly as in VRAM: dense and masked
// prompt chunks attend over its pages staged in VRAM, gathered ones and decode read their kept cells over the bus.
#[tokio::test]
async fn flash_next_vulkan_kv_on_host_decodes_as_in_vram() -> anyhow::Result<()> {
    let discrete = inference_tensor::Device::new_vulkan(0)
        .is_ok_and(|device| inference_tensor::vulkan::is_discrete(&device));
    if !cfg!(feature = "vulkan") || !discrete {
        return Ok(());
    }
    let checkpoint = tiny_flash_next_shaped(SPARSE_BUDGET, false, &QWEN4_SHAPE)?;
    let load = |on_host: bool, cache_type: PagedCacheType| {
        let path = checkpoint.path().to_string_lossy().to_string();
        async move {
            TextModelBuilder::new(path)
                .with_dtype(ModelDType::F32)
                .with_device("vulkan:0")
                .with_paged_attn(
                    inference::PagedAttentionMetaBuilder::default()
                        .with_kv_on_host(on_host)
                        .with_paged_cache_type(cache_type)
                        .build()?,
                )
                .build()
                .await
        }
    };
    let prompts = [
        ("dense", long_prompt()[..SPARSE_BUDGET].to_vec()),
        ("masked", long_prompt()),
        ("gathered", gathered_prefill_prompt()),
    ];
    let run = |on_host: bool, cache_type: PagedCacheType| {
        let prompts = prompts.clone();
        let load = &load;
        async move {
            let model = load(on_host, cache_type).await?;
            let mut out = Vec::new();
            for (_, prompt) in prompts {
                let (decoded, _) = complete(&model, &prompt, GENERATED).await?;
                let scored = model
                    .prompt_logits(PromptLogitsRequest {
                        reference: None,
                        record_from: None,
                        decode_from: None,
                        model: None,
                        prompt: PromptInput::Tokens(prompt),
                        output: Default::default(),
                        audio: Vec::new(),
                    })
                    .await?;
                out.push((decoded, scored.token_logprobs));
            }
            anyhow::Ok(out)
        }
    };
    for cache_type in [PagedCacheType::Auto, PagedCacheType::Quant { k: 8, v: 8 }] {
        let in_vram = run(false, cache_type).await?;
        let on_host = run(true, cache_type).await?;
        for (((path, _), vram), host) in prompts.iter().zip(&in_vram).zip(&on_host) {
            anyhow::ensure!(
                host.0 == vram.0,
                "{cache_type} {path}: host K/V decoded {:?}, VRAM K/V {:?}",
                host.0,
                vram.0
            );
            anyhow::ensure!(
                host.1 == vram.1,
                "{cache_type} {path}: host K/V scored the prompt differently from VRAM K/V"
            );
        }
    }
    Ok(())
}

// On a discrete Vulkan GPU BF16 activations run every path F32 does (dense, masked and gathered prompts, decode steps,
// the recurrent pool's one-value-a-slot state) and score the F32 run's log-probabilities within BF16's rounding.
#[tokio::test]
async fn flash_next_vulkan_bf16_scores_as_f32() -> anyhow::Result<()> {
    let discrete = inference_tensor::Device::new_vulkan(0)
        .is_ok_and(|device| inference_tensor::vulkan::is_discrete(&device));
    if !cfg!(feature = "vulkan") || !discrete {
        return Ok(());
    }
    let checkpoint = tiny_flash_next_shaped(SPARSE_BUDGET, false, &QWEN4_SHAPE)?;
    // each prompt with the rows it scores through decode steps from, if any
    let prompts = [
        (long_prompt()[..SPARSE_BUDGET].to_vec(), None),
        (long_prompt(), None),
        (gathered_prefill_prompt(), None),
        (long_prompt(), Some(DECODED_PROMPT_LEN)),
    ];
    let run = |dtype: ModelDType| {
        let path = checkpoint.path().to_string_lossy().to_string();
        let prompts = prompts.clone();
        async move {
            let model = TextModelBuilder::new(path)
                .with_dtype(dtype)
                .with_device("vulkan:0")
                .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
                .build()
                .await?;
            let mut scores = Vec::new();
            for (prompt, decode_from) in prompts {
                let scored = model
                    .prompt_logits(PromptLogitsRequest {
                        reference: None,
                        record_from: None,
                        decode_from,
                        model: None,
                        prompt: PromptInput::Tokens(prompt),
                        output: Default::default(),
                        audio: Vec::new(),
                    })
                    .await?;
                scores.extend(scored.token_logprobs.into_iter().flatten());
            }
            anyhow::Ok(scores)
        }
    };
    let f32 = run(ModelDType::F32).await?;
    let bf16 = run(ModelDType::BF16).await?;
    anyhow::ensure!(
        f32.len() == bf16.len(),
        "{} against {} scores",
        bf16.len(),
        f32.len()
    );
    let mean_error = f32
        .iter()
        .zip(&bf16)
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / f32.len() as f32;
    anyhow::ensure!(
        mean_error <= VULKAN_BF16_LOGPROB_ERROR,
        "BF16 scored the F32 run's log-probabilities {mean_error} off on average"
    );
    Ok(())
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::MIN, f32::max);
    let log_sum = logits.iter().map(|l| (l - max).exp()).sum::<f32>().ln();
    logits.iter().map(|l| l - max - log_sum).collect()
}

concurrent_cases!(
    concurrent_cases,
    [
        flash_next_decode_matches_prefill_scoring: 0,
        qwen4_release_layout_scores_as_flash_next: 0,
        qwen4_modelopt_checkpoint_scores_as_its_values: 0,
        flash_next_split_across_gpu_and_cpu_scores_as_on_the_gpu: 354,
        flash_next_autotuned_mtp_varies_its_depth_and_keeps_greedy_output: 610,
        flash_next_prefix_hit_restores_the_ple_state: 360,
        flash_next_sparse_prefix_hit_restores_the_indexer_keys: 362,
        flash_next_isq_load_and_a_reload_of_its_uqff_decode_alike: 0,
        an_exl3_ngram_table_reloads_from_uqff_as_its_rings: 0,
        a_plain_ngram_table_reloads_from_uqff_as_it_is_stored: 0,
        an_fp8_ngram_table_reloads_from_uqff_as_it_is_stored: 0,
        a_gguf_ngram_table_reloads_from_uqff_as_its_blocks: 0,
        flash_next_streams_its_layers_as_the_resident_model_scores: 100,
        flash_next_scores_a_reference_where_the_head_computes_it: 360,
        flash_next_kv_on_host_decodes_as_in_vram: 495,
        flash_next_gathered_prefill_scores_as_decode: 430,
    ]
);

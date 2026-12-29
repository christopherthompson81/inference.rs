//! Tiny synthetic tests for MiniMax-M3 text backbone (`MiniMaxM3SparseForCausalLM`,
//! `MiniMaxM3VLForCausalLM`): Gemma-style per-head QK RMSNorm, partial RoPE, SwiGLU-OAI,
//! block-sparse lightning indexer attention (prefill mask and decode gather), sigmoid
//! bias-routed Mixtral-named MoE with shared expert, native `minimax-m3` GGUF round-trip
//! without a base config JSON, official `transformers` F32 parity, CUDA paged, and Vulkan paged.

use std::collections::HashMap;
use std::path::Path;

use inference::{
    GgufModelBuilder, MemoryGpuConfig, ModelDType, PagedAttentionMetaBuilder, PagedCacheType,
    PromptInput, PromptLogitsRequest, TextModelBuilder,
};
#[cfg(any(feature = "cuda", feature = "metal", feature = "vulkan"))]
use inference_tensor::Device;
use inference_tensor::Tensor;
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::{
    assert_decode_close, assert_max_diff, assert_trace_matches, convert_hf_to_gguf_tempdir,
    greedy_decode, rand_tensor, run_transformers_reference, trace, transformers_golden,
};

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/llama_tiny");
const TOKENIZER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/paddleocr_vl/tiny/tokenizer.json"
);
const FIXTURE_FILES: [&str; 3] = [
    "chat_template.jinja",
    "generation_config.json",
    "tokenizer_config.json",
];
const CONVERTED_GGUF: &str = "converted.gguf";

const VOCAB: usize = 266;
const HIDDEN: usize = 64;
const DENSE_INTER: usize = 96;
const MOE_INTER: usize = 48;
const SHARED_INTER: usize = 48;
const LAYERS: usize = 4;
const MOE_LAYER_FREQ: [u8; LAYERS] = [0, 1, 1, 1];
const SPARSE_ATTENTION_FREQ: [u8; LAYERS] = [0, 1, 1, 1];
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
pub(crate) const HEAD_DIM: usize = 32;
const ROTARY_DIM: usize = 16;
const INDEX_HEADS: usize = 2;
const INDEX_DIM: usize = 32;
const BLOCK_SIZE: usize = 4;
const TOPK_BLOCKS: usize = 2;
const LOCAL_BLOCKS: usize = 1;
const EXPERTS: usize = 4;
const TOP_K: usize = 2;
const N_SHARED_EXPERTS: usize = 1;
const ROUTED_SCALING: f64 = 2.0;
const SWIGLU_ALPHA: f64 = 1.702;
const SWIGLU_LIMIT: f64 = 7.0;
const MAX_POS: usize = 512;
const RMS_EPS: f64 = 1e-6;
const ROPE_THETA: f64 = 5_000_000.0;

const WEIGHT_STD: f32 = 0.08;
const WEIGHT_SEED: u64 = 0x4d33_2026;
const MAX_LEN: usize = 4;
// 16 tokens span 4 indexer blocks (> TOPK_BLOCKS = 2) so block dropping fires on prefill and decode.
const PROMPT_IDS: [u32; 16] = [
    1, 11, 42, 57, 9, 101, 203, 4, 15, 77, 88, 120, 31, 65, 19, 145,
];
// what a quantized K/V cache takes
const QUANT_HEAD_DIM: usize = 64;
const PUBLISHED_BLOCK_SIZE: usize = 128;
const PUBLISHED_TOPK_BLOCKS: usize = 16;
const LONG_MAX_POS: usize = 4_096;
const LONG_PROMPT: usize = 2_600;
// four prompt lengths under one checkpoint, all past what its two blocks of four tokens keep
const BATCH_PROMPTS: [usize; 4] = [16, 13, 10, 12];
const BATCH_TOKENS: usize = 12;
const PARITY_TOL: f32 = 2e-3;
const QUANT_TOL: f32 = 1e-1;
const LOGPROB_TOL: f32 = 5e-3;
#[cfg(feature = "cuda")]
const CUDA_LOGPROB_TOL: f32 = 1e-2;
#[cfg(feature = "vulkan")]
const VULKAN_LOGPROB_TOL: f32 = 2e-2;

pub(crate) fn minimax_m3_text_config(vocab: usize, head_dim: usize) -> serde_json::Value {
    serde_json::json!({
        "model_type": "minimax_m3_vl_text",
        "vocab_size": vocab,
        "hidden_size": HIDDEN,
        "intermediate_size": MOE_INTER,
        "dense_intermediate_size": DENSE_INTER,
        "shared_intermediate_size": SHARED_INTER,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": head_dim,
        "hidden_act": "swigluoai",
        "swiglu_alpha": SWIGLU_ALPHA,
        "swiglu_limit": SWIGLU_LIMIT,
        "max_position_embeddings": MAX_POS,
        "rms_norm_eps": RMS_EPS,
        "use_gemma_norm": true,
        "rope_theta": ROPE_THETA,
        "rotary_dim": ROTARY_DIM,
        "num_local_experts": EXPERTS,
        "num_experts_per_tok": TOP_K,
        "n_shared_experts": N_SHARED_EXPERTS,
        "routed_scaling_factor": ROUTED_SCALING,
        "moe_layer_freq": MOE_LAYER_FREQ,
        "sparse_attention_config": {
            "use_sparse_attention": true,
            "sparse_num_index_heads": INDEX_HEADS,
            "sparse_index_dim": INDEX_DIM,
            "sparse_block_size": BLOCK_SIZE,
            "sparse_topk_blocks": TOPK_BLOCKS,
            "sparse_local_block": LOCAL_BLOCKS,
            "sparse_init_block": 0,
            "sparse_attention_freq": SPARSE_ATTENTION_FREQ,
        },
        "tie_word_embeddings": false
    })
}

pub(crate) fn insert_minimax_m3_text_weights(
    rng: &mut StdRng,
    weights: &mut HashMap<String, Tensor>,
    [vocab, head_dim]: [usize; 2],
    weight_std: f32,
) -> anyhow::Result<()> {
    let near_zero = |rng: &mut StdRng, shape: &[usize]| rand_tensor(rng, shape, 0.05);
    let q_width = HEADS * head_dim;
    let kv_width = KV_HEADS * head_dim;

    weights.insert(
        "language_model.model.embed_tokens.weight".into(),
        rand_tensor(rng, &[vocab, HIDDEN], weight_std)?,
    );
    weights.insert(
        "language_model.model.norm.weight".into(),
        near_zero(rng, &[HIDDEN])?,
    );
    weights.insert(
        "language_model.lm_head.weight".into(),
        rand_tensor(rng, &[vocab, HIDDEN], weight_std)?,
    );

    for layer in 0..LAYERS {
        let p = format!("language_model.model.layers.{layer}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_zero(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_zero(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_proj.weight"),
            rand_tensor(rng, &[q_width, HIDDEN], weight_std)?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.weight"),
            rand_tensor(rng, &[kv_width, HIDDEN], weight_std)?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.weight"),
            rand_tensor(rng, &[kv_width, HIDDEN], weight_std)?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            rand_tensor(rng, &[HIDDEN, q_width], weight_std)?,
        );
        weights.insert(
            format!("{p}.self_attn.q_norm.weight"),
            near_zero(rng, &[head_dim])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_norm.weight"),
            near_zero(rng, &[head_dim])?,
        );

        if SPARSE_ATTENTION_FREQ[layer] != 0 {
            weights.insert(
                format!("{p}.self_attn.index_q_proj.weight"),
                rand_tensor(rng, &[INDEX_HEADS * INDEX_DIM, HIDDEN], weight_std)?,
            );
            weights.insert(
                format!("{p}.self_attn.index_k_proj.weight"),
                rand_tensor(rng, &[INDEX_DIM, HIDDEN], weight_std)?,
            );
            weights.insert(
                format!("{p}.self_attn.index_q_norm.weight"),
                near_zero(rng, &[INDEX_DIM])?,
            );
            weights.insert(
                format!("{p}.self_attn.index_k_norm.weight"),
                near_zero(rng, &[INDEX_DIM])?,
            );
        }

        if MOE_LAYER_FREQ[layer] == 0 {
            weights.insert(
                format!("{p}.mlp.gate_proj.weight"),
                rand_tensor(rng, &[DENSE_INTER, HIDDEN], weight_std)?,
            );
            weights.insert(
                format!("{p}.mlp.up_proj.weight"),
                rand_tensor(rng, &[DENSE_INTER, HIDDEN], weight_std)?,
            );
            weights.insert(
                format!("{p}.mlp.down_proj.weight"),
                rand_tensor(rng, &[HIDDEN, DENSE_INTER], weight_std)?,
            );
        } else {
            weights.insert(
                format!("{p}.block_sparse_moe.gate.weight"),
                rand_tensor(rng, &[EXPERTS, HIDDEN], weight_std)?,
            );
            weights.insert(
                format!("{p}.block_sparse_moe.e_score_correction_bias"),
                rand_tensor(rng, &[EXPERTS], 0.2)?,
            );
            for e in 0..EXPERTS {
                let ep = format!("{p}.block_sparse_moe.experts.{e}");
                weights.insert(
                    format!("{ep}.w1.weight"),
                    rand_tensor(rng, &[MOE_INTER, HIDDEN], weight_std)?,
                );
                weights.insert(
                    format!("{ep}.w2.weight"),
                    rand_tensor(rng, &[HIDDEN, MOE_INTER], weight_std)?,
                );
                weights.insert(
                    format!("{ep}.w3.weight"),
                    rand_tensor(rng, &[MOE_INTER, HIDDEN], weight_std)?,
                );
            }
            let sp = format!("{p}.block_sparse_moe.shared_experts");
            weights.insert(
                format!("{sp}.gate_proj.weight"),
                rand_tensor(rng, &[SHARED_INTER, HIDDEN], weight_std)?,
            );
            weights.insert(
                format!("{sp}.up_proj.weight"),
                rand_tensor(rng, &[SHARED_INTER, HIDDEN], weight_std)?,
            );
            weights.insert(
                format!("{sp}.down_proj.weight"),
                rand_tensor(rng, &[HIDDEN, SHARED_INTER], weight_std)?,
            );
        }
    }
    Ok(())
}

pub(crate) fn build_tiny_minimax_m3(seed: u64) -> anyhow::Result<tempfile::TempDir> {
    build_tiny(seed, minimax_m3_text_config(VOCAB, HEAD_DIM), HEAD_DIM)
}

/// The published sparsity: 16 blocks of 128 tokens, so that a prompt past 2,048 tokens drops some.
fn build_published_sparsity() -> anyhow::Result<tempfile::TempDir> {
    let mut config = minimax_m3_text_config(VOCAB, QUANT_HEAD_DIM);
    config["max_position_embeddings"] = LONG_MAX_POS.into();
    config["sparse_attention_config"]["sparse_block_size"] = PUBLISHED_BLOCK_SIZE.into();
    config["sparse_attention_config"]["sparse_topk_blocks"] = PUBLISHED_TOPK_BLOCKS.into();
    build_tiny(WEIGHT_SEED + 4, config, QUANT_HEAD_DIM)
}

fn build_tiny(
    seed: u64,
    mut config: serde_json::Value,
    head_dim: usize,
) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;

    config["architectures"] = serde_json::json!(["MiniMaxM3VLForCausalLM"]);
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&config)?,
    )?;

    let mut rng = StdRng::seed_from_u64(seed);
    let mut weights: HashMap<String, Tensor> = HashMap::new();
    insert_minimax_m3_text_weights(&mut rng, &mut weights, [VOCAB, head_dim], WEIGHT_STD)?;
    inference_tensor::safetensors::save(&weights, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

fn export_minimax_m3_gguf(hf_dir: &Path) -> anyhow::Result<tempfile::TempDir> {
    convert_hf_to_gguf_tempdir(hf_dir, CONVERTED_GGUF, "default")
}

fn chat_request(prompt: &str) -> inference::RequestBuilder {
    crate::tiny_harness::chat_request(prompt, MAX_LEN)
}

async fn last_token_logits(
    model: &inference::Model,
    prompt_ids: &[u32],
) -> anyhow::Result<Vec<f32>> {
    crate::tiny_harness::last_token_logits(model, prompt_ids, VOCAB).await
}

#[tokio::test]
async fn minimax_m3_matches_transformers() -> anyhow::Result<()> {
    let dir = build_tiny_minimax_m3(WEIGHT_SEED)?;
    let (py_logits, py_trace): (Vec<f32>, Vec<(u32, f32)>) =
        transformers_golden("minimax_m3", || {
            run_transformers_reference(
                "minimax_m3",
                &serde_json::json!({
                    "ckpt_dir": dir.path().to_string_lossy(),
                    "prompt_ids": PROMPT_IDS,
                    "decode_steps": MAX_LEN,
                }),
            )
        })?;

    let cpu = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let rs_logits = last_token_logits(&cpu, &PROMPT_IDS).await?;
    let diff = assert_max_diff(
        "minimax_m3 transformers prefill parity",
        &rs_logits,
        &py_logits,
        PARITY_TOL,
    )?;

    // Teacher-forced multi-step decode parity past the indexer block-sparse threshold.
    let from = PROMPT_IDS.len();
    let mut full_ids = PROMPT_IDS.to_vec();
    full_ids.extend(py_trace.iter().map(|(tok, _)| *tok));
    let out = cpu
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: Some(from),
            model: None,
            prompt: PromptInput::Tokens(full_ids),
            output: Default::default(),
            audio: Vec::new(),
        })
        .await?;
    for (i, (_, py_lp)) in py_trace.iter().enumerate().skip(1) {
        let rs_lp = out.token_logprobs[from + i].expect("decode step logprob missing");
        anyhow::ensure!(
            (rs_lp - py_lp).abs() < LOGPROB_TOL,
            "minimax_m3 decode step {i}: logprob {rs_lp} vs {py_lp} (diff {})",
            (rs_lp - py_lp).abs()
        );
    }
    eprintln!("minimax_m3 parity ok: prefill max_diff={diff:.3e}");
    Ok(())
}

fn devices() -> Vec<&'static str> {
    #[cfg(feature = "cuda")]
    if Device::new_cuda(0).is_ok() {
        return vec!["cpu", "cuda:0"];
    }
    #[cfg(feature = "metal")]
    if Device::new_metal(0).is_ok() {
        return vec!["cpu", "metal:0"];
    }
    #[cfg(feature = "vulkan")]
    if Device::new_vulkan(0).is_ok() {
        return vec!["cpu", "vulkan:0"];
    }
    vec!["cpu"]
}

async fn load(
    dir: &Path,
    device: &str,
    paged: Option<PagedCacheType>,
) -> anyhow::Result<inference::Model> {
    let mut builder = TextModelBuilder::new(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device(device);
    if let Some(cache) = paged {
        builder = builder.with_paged_attn(
            PagedAttentionMetaBuilder::default()
                .with_paged_cache_type(cache)
                .with_gpu_memory(MemoryGpuConfig::ContextSize(2 * LONG_PROMPT))
                .build()?,
        );
    }
    Ok(builder.build().await?)
}

/// Every sequence keeps its own indexer keys, among others answered at the same time and after an earlier prompt it
/// extends.
#[tokio::test]
async fn minimax_m3_sequences_keep_their_own_index() -> anyhow::Result<()> {
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let dir = build_tiny_minimax_m3(WEIGHT_SEED)?;
    let mut failures = Vec::new();
    for device in devices() {
        for paged in [None, Some(PagedCacheType::Unquantized)] {
            let tol = if device == "cpu" { PARITY_TOL } else { 2e-2 };
            let mut alone = Vec::new();
            for len in BATCH_PROMPTS {
                let model = load(dir.path(), device, paged).await?;
                alone.push(greedy_decode(&model, &PROMPT_IDS[..len], BATCH_TOKENS).await?);
            }
            let model = load(dir.path(), device, paged).await?;
            let together = futures::future::join_all(
                BATCH_PROMPTS.map(|len| greedy_decode(&model, &PROMPT_IDS[..len], BATCH_TOKENS)),
            )
            .await;
            for ((len, alone), together) in BATCH_PROMPTS.iter().zip(&alone).zip(together) {
                let label = format!("minimax_m3 {device} paged={} {len} tokens", paged.is_some());
                let checked = together.and_then(|t| assert_decode_close(&label, alone, &t, tol));
                failures.extend(checked.err().map(|e| e.to_string()));
            }
            let again = greedy_decode(&model, &PROMPT_IDS, BATCH_TOKENS).await;
            let label = format!("minimax_m3 {device} paged={} again", paged.is_some());
            let checked = again.and_then(|t| assert_decode_close(&label, &alone[0], &t, tol));
            failures.extend(checked.err().map(|e| e.to_string()));
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// The published sparsity past its 2,048 tokens, on every cache.
#[tokio::test]
async fn minimax_m3_long_prompts_match_transformers() -> anyhow::Result<()> {
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let dir = build_published_sparsity()?;
    let prompt: Vec<u32> = (0..LONG_PROMPT)
        .map(|i| ((i * 7 + i / 5 * 31 + 3) % (VOCAB - 2) + 2) as u32)
        .collect();
    let (logits, trace): (Vec<f32>, Vec<(u32, f32)>) =
        transformers_golden("minimax_m3_long", || {
            run_transformers_reference(
                "minimax_m3",
                &serde_json::json!({
                    "ckpt_dir": dir.path().to_string_lossy(),
                    "prompt_ids": prompt,
                    "decode_steps": MAX_LEN,
                }),
            )
        })?;
    let mut failures = Vec::new();
    for device in devices() {
        for (cache, tol) in [
            (None, PARITY_TOL),
            (Some(PagedCacheType::Unquantized), PARITY_TOL),
            (Some(PagedCacheType::Quant { k: 8, v: 8 }), QUANT_TOL),
        ] {
            let label = format!("minimax_m3 {LONG_PROMPT} tokens {device} {cache:?}");
            let checked = async {
                let model = load(dir.path(), device, cache).await?;
                let last = last_token_logits(&model, &prompt).await?;
                let diff = assert_max_diff(&label, &last, &logits, tol)?;
                eprintln!("{label}: off by {diff:.3e}");
                let answer = greedy_decode(&model, &prompt, MAX_LEN).await?;
                assert_decode_close(&label, &trace, &answer, tol)
            }
            .await;
            failures.extend(
                checked
                    .err()
                    .map(|e: anyhow::Error| format!("{label}: {e:#}")),
            );
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[tokio::test]
async fn minimax_m3_cpu_eager_paged_and_gguf_roundtrip() -> anyhow::Result<()> {
    let dir = build_tiny_minimax_m3(WEIGHT_SEED + 1)?;
    let eager = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let paged = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;

    let hf_logits = last_token_logits(&eager, &PROMPT_IDS).await?;
    let p_logits = last_token_logits(&paged, &PROMPT_IDS).await?;
    assert_max_diff(
        "minimax_m3 cpu paged vs eager logits",
        &p_logits,
        &hf_logits,
        PARITY_TOL,
    )?;

    let e_trace = trace(
        &eager
            .send_chat_request(chat_request("Hello MiniMax"))
            .await?,
    );
    let p_trace = trace(
        &paged
            .send_chat_request(chat_request("Hello MiniMax"))
            .await?,
    );
    assert_trace_matches("minimax_m3 eager vs paged", &e_trace, &p_trace, LOGPROB_TOL);

    let gguf_dir = export_minimax_m3_gguf(dir.path())?;
    let gguf = GgufModelBuilder::new(
        gguf_dir.path().to_string_lossy(),
        vec![CONVERTED_GGUF.to_string()],
    )
    .with_tokenizer_json(dir.path().join("tokenizer.json").to_string_lossy())
    .with_jinja_explicit(dir.path().join("chat_template.jinja").to_string_lossy())
    .with_dtype(ModelDType::F32)
    .with_force_cpu()
    .build()
    .await?;

    let g_logits = last_token_logits(&gguf, &PROMPT_IDS).await?;
    assert_max_diff(
        "minimax_m3 gguf vs hf logits",
        &g_logits,
        &hf_logits,
        PARITY_TOL,
    )?;
    let g_trace = trace(
        &gguf
            .send_chat_request(chat_request("Hello MiniMax"))
            .await?,
    );
    assert_trace_matches("minimax_m3 gguf vs eager", &g_trace, &e_trace, LOGPROB_TOL);
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn minimax_m3_cuda_paged_matches_cpu() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_minimax_m3(WEIGHT_SEED + 2)?;
    let cpu = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let cuda_eager = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .build()
        .await?;
    let cuda = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;

    let cpu_logits = last_token_logits(&cpu, &PROMPT_IDS).await?;
    let cuda_eager_logits = last_token_logits(&cuda_eager, &PROMPT_IDS).await?;
    let cuda_logits = last_token_logits(&cuda, &PROMPT_IDS).await?;
    let gpu_diff = assert_max_diff(
        "minimax_m3 cuda paged vs eager logits",
        &cuda_logits,
        &cuda_eager_logits,
        1e-4,
    )?;
    let cpu_diff = assert_max_diff(
        "minimax_m3 cuda paged vs cpu logits",
        &cuda_logits,
        &cpu_logits,
        CUDA_LOGPROB_TOL,
    )?;
    eprintln!(
        "minimax_m3 cuda prompt logits: paged_vs_eager={gpu_diff:.3e}, paged_vs_cpu={cpu_diff:.3e}"
    );

    let cpu_trace = trace(&cpu.send_chat_request(chat_request("Hello MiniMax")).await?);
    let cuda_eager_trace = trace(
        &cuda_eager
            .send_chat_request(chat_request("Hello MiniMax"))
            .await?,
    );
    let cuda_trace = trace(
        &cuda
            .send_chat_request(chat_request("Hello MiniMax"))
            .await?,
    );
    assert_trace_matches(
        "minimax_m3 cuda paged vs eager",
        &cuda_trace,
        &cuda_eager_trace,
        1e-3,
    );
    assert_trace_matches(
        "minimax_m3 cuda paged vs cpu",
        &cuda_trace,
        &cpu_trace,
        CUDA_LOGPROB_TOL,
    );
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn minimax_m3_vulkan_paged_matches_cpu() -> anyhow::Result<()> {
    if Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_minimax_m3(WEIGHT_SEED + 3)?;
    let cpu = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let vk = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;

    let cpu_logits = last_token_logits(&cpu, &PROMPT_IDS).await?;
    let vk_logits = last_token_logits(&vk, &PROMPT_IDS).await?;
    assert_max_diff(
        "minimax_m3 vulkan paged vs cpu logits",
        &vk_logits,
        &cpu_logits,
        VULKAN_LOGPROB_TOL,
    )?;

    let cpu_trace = trace(&cpu.send_chat_request(chat_request("Hello MiniMax")).await?);
    let vk_trace = trace(&vk.send_chat_request(chat_request("Hello MiniMax")).await?);
    assert_trace_matches(
        "minimax_m3 vulkan paged vs cpu",
        &vk_trace,
        &cpu_trace,
        VULKAN_LOGPROB_TOL,
    );
    Ok(())
}

// MiniMax M3.1 lists which layers have an indexer via `sparse_attention_freq` / `attention.indexer.types`,
// not every layer after the leading dense block.
#[tokio::test]
async fn minimax_m31_sparse_attention_freq_gguf_round_trip() -> anyhow::Result<()> {
    let dir = build_tiny_minimax_m3(WEIGHT_SEED + 31)?;
    let cfg_path = dir.path().join("config.json");
    let mut cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)?;
    cfg["sparse_attention_config"]["sparse_attention_freq"] = serde_json::json!([0, 1, 0, 1]);
    std::fs::write(&cfg_path, serde_json::to_string_pretty(&cfg)?)?;

    // Drop layer 2's indexer weights to mirror a real M3.1 checkpoint where layer 2 is dense attention.
    let weights_path = dir.path().join("model.safetensors");
    let mut tensors =
        inference_tensor::safetensors::load(&weights_path, &inference_tensor::Device::Cpu)?;
    tensors.retain(|name, _| !name.starts_with("language_model.model.layers.2.self_attn.index_"));
    inference_tensor::safetensors::save(&tensors, &weights_path)?;

    let gguf_dir = convert_hf_to_gguf_tempdir(dir.path(), CONVERTED_GGUF, "default")?;
    let archive = inference_quant::GgufArchive::open([gguf_dir.path().join(CONVERTED_GGUF)])?;
    let types = archive
        .metadata_value("minimax-m3.attention.indexer.types")
        .ok_or_else(|| anyhow::anyhow!("missing minimax-m3.attention.indexer.types"))?
        .to_vec()?;
    let flags: Vec<bool> = types
        .iter()
        .map(|v| v.to_bool())
        .collect::<Result<_, _>>()?;
    assert_eq!(flags, vec![false, true, false, true]);

    let hf = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let gguf = GgufModelBuilder::new(
        gguf_dir.path().to_string_lossy(),
        vec![CONVERTED_GGUF.to_string()],
    )
    .with_tok_model_id(dir.path().to_string_lossy())
    .with_force_cpu()
    .build()
    .await?;

    let hf_logits = last_token_logits(&hf, &PROMPT_IDS).await?;
    let gguf_logits = last_token_logits(&gguf, &PROMPT_IDS).await?;
    assert_max_diff(
        "minimax_m31 gguf vs hf logits",
        &gguf_logits,
        &hf_logits,
        LOGPROB_TOL,
    )?;
    let hf_dec = greedy_decode(&hf, &PROMPT_IDS, MAX_LEN).await?;
    let gguf_dec = greedy_decode(&gguf, &PROMPT_IDS, MAX_LEN).await?;
    assert_decode_close(
        "minimax_m31 gguf vs hf decode",
        &gguf_dec,
        &hf_dec,
        LOGPROB_TOL,
    )?;
    Ok(())
}

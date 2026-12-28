//! Tiny synthetic tests for Ergo (`ErgoForCausalLM` / `ergo`):
//! SWA+RoPE interleaved with full-attention NoPE, per-head Q/K RMSNorm,
//! dense ReLU^2 FFN + sigmoid bias-routed ReLU^2 MoE with per-expert and shared post-RMSNorm,
//! gated residuals, native `ergo` GGUF round-trip without a base config JSON, and CUDA paged parity.

use std::collections::HashMap;
use std::path::Path;

use inference::{GgufModelBuilder, ModelDType, TextModelBuilder};
#[cfg(feature = "cuda")]
use inference::{MemoryGpuConfig, PagedAttentionMetaBuilder, PagedCacheType};
#[cfg(feature = "cuda")]
use inference_tensor::Device;
use inference_tensor::Tensor;
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::{
    assert_max_diff, convert_hf_to_gguf_tempdir, greedy_decode, rand_tensor,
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
const NUM_DENSE_BLOCKS: usize = 1;
const GLOBAL_EVERY_N: usize = 2;
const SLIDING_WINDOW: usize = 6;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 32;
const EXPERTS: usize = 4;
const TOP_K: usize = 2;
const ROUTED_SCALING: f64 = 1.5;
const MAX_POS: usize = 512;
const RMS_EPS: f64 = 1e-6;
const ROPE_THETA: f64 = 10_000.0;

const WEIGHT_STD: f32 = 0.08;
const WEIGHT_SEED: u64 = 0x4572_676f;
const MAX_LEN: usize = 4;
// 12 tokens exceed SLIDING_WINDOW (6) so SWA masking is exercised on both prefill and decode.
const PROMPT_IDS: [u32; 12] = [1, 11, 42, 57, 9, 101, 203, 4, 15, 77, 88, 120];
const PARITY_TOL: f32 = 1e-3;
const LOGPROB_TOL: f32 = 5e-3;
#[cfg(feature = "cuda")]
const CUDA_PARITY_TOL: f32 = 5e-3;
#[cfg(feature = "cuda")]
const CUDA_LOGPROB_TOL: f32 = 1e-2;

fn ones_plus_noise(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    let noise = rand_tensor(rng, shape, 0.05)?;
    Ok((noise + 1.0)?)
}

fn build_tiny_ergo(seed: u64) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;

    let config = serde_json::json!({
        "architectures": ["ErgoForCausalLM"],
        "model_type": "ergo",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "rms_norm_eps": RMS_EPS,
        "max_position_embeddings": MAX_POS,
        "rope_theta": ROPE_THETA,
        "sliding_window": SLIDING_WINDOW,
        "global_attention_every_n_layers": GLOBAL_EVERY_N,
        "num_dense_blocks": NUM_DENSE_BLOCKS,
        "first_dense_intermediate_size": DENSE_INTER,
        "num_local_experts": EXPERTS,
        "num_experts_per_tok": TOP_K,
        "moe_intermediate_size": MOE_INTER,
        "shared_expert_intermediate_size": SHARED_INTER,
        "moe_routed_scaling_factor": ROUTED_SCALING,
        "tie_word_embeddings": false
    });
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&config)?,
    )?;

    let mut rng = StdRng::seed_from_u64(seed);
    let mut weights: HashMap<String, Tensor> = HashMap::new();
    let q_width = HEADS * HEAD_DIM;
    let kv_width = KV_HEADS * HEAD_DIM;

    weights.insert(
        "tok_embeddings.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert("norm.scale".into(), ones_plus_noise(&mut rng, &[HIDDEN])?);
    weights.insert(
        "output.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );

    for layer in 0..LAYERS {
        let p = format!("layers.{layer}");
        weights.insert(
            format!("{p}.attention_norm.scale"),
            ones_plus_noise(&mut rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_norm.scale"),
            ones_plus_noise(&mut rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_residual"),
            rand_tensor(&mut rng, &[HIDDEN], 0.3)?,
        );
        weights.insert(
            format!("{p}.ffn_norm.scale"),
            ones_plus_noise(&mut rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_ffn_norm.scale"),
            ones_plus_noise(&mut rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_ffn_residual"),
            rand_tensor(&mut rng, &[HIDDEN], 0.3)?,
        );

        weights.insert(
            format!("{p}.attention.wqkv.weight"),
            rand_tensor(&mut rng, &[q_width + 2 * kv_width, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.attention.wo.weight"),
            rand_tensor(&mut rng, &[HIDDEN, q_width], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.attention.q_norm.scale"),
            ones_plus_noise(&mut rng, &[HEAD_DIM])?,
        );
        weights.insert(
            format!("{p}.attention.k_norm.scale"),
            ones_plus_noise(&mut rng, &[HEAD_DIM])?,
        );

        if layer < NUM_DENSE_BLOCKS {
            weights.insert(
                format!("{p}.feed_forward.up.weight"),
                rand_tensor(&mut rng, &[DENSE_INTER, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.feed_forward.down.weight"),
                rand_tensor(&mut rng, &[HIDDEN, DENSE_INTER], WEIGHT_STD)?,
            );
        } else {
            // HF Ergo stores gate_kernel, up_proj, down_proj, shared_*_proj as [in, out].
            weights.insert(
                format!("{p}.feed_forward.gate_kernel"),
                rand_tensor(&mut rng, &[HIDDEN, EXPERTS], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.feed_forward.router_bias"),
                rand_tensor(&mut rng, &[EXPERTS], 0.1)?,
            );
            weights.insert(
                format!("{p}.feed_forward.up_proj"),
                rand_tensor(&mut rng, &[EXPERTS, HIDDEN, MOE_INTER], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.feed_forward.down_proj"),
                rand_tensor(&mut rng, &[EXPERTS, MOE_INTER, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.feed_forward.expert_output_norm.scale"),
                ones_plus_noise(&mut rng, &[EXPERTS, HIDDEN])?,
            );
            weights.insert(
                format!("{p}.feed_forward.shared_up_proj"),
                rand_tensor(&mut rng, &[HIDDEN, SHARED_INTER], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.feed_forward.shared_down_proj"),
                rand_tensor(&mut rng, &[SHARED_INTER, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.feed_forward.shared_expert_output_norm.scale"),
                ones_plus_noise(&mut rng, &[HIDDEN])?,
            );
        }
    }

    inference_tensor::safetensors::save(&weights, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

fn export_ergo_gguf(hf_dir: &Path) -> anyhow::Result<tempfile::TempDir> {
    convert_hf_to_gguf_tempdir(hf_dir, CONVERTED_GGUF, "llama-bpe")
}

async fn last_token_logits(
    model: &inference::Model,
    prompt_ids: &[u32],
) -> anyhow::Result<Vec<f32>> {
    crate::tiny_harness::last_token_logits(model, prompt_ids, VOCAB).await
}

fn assert_greedy_close(
    label: &str,
    expected: &[(u32, f32)],
    actual: &[(u32, f32)],
    tol: f32,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        expected.len() == actual.len(),
        "{label}: length mismatch ({} vs {})",
        expected.len(),
        actual.len()
    );
    for (step, (&(et, elp), &(at, alp))) in expected.iter().zip(actual.iter()).enumerate() {
        anyhow::ensure!(
            et == at,
            "{label} step {step}: token mismatch ({et} vs {at})"
        );
        let diff = (elp - alp).abs();
        anyhow::ensure!(
            diff <= tol,
            "{label} step {step}: logprob diff {diff:.4e} > {tol:.4e} ({elp} vs {alp})"
        );
    }
    Ok(())
}

#[tokio::test]
async fn ergo_hf_and_gguf_parity() -> anyhow::Result<()> {
    let hf_dir = build_tiny_ergo(WEIGHT_SEED)?;
    let gguf_dir = export_ergo_gguf(hf_dir.path())?;

    let hf_model = TextModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let gguf_model = GgufModelBuilder::new(
        gguf_dir.path().to_string_lossy(),
        vec![CONVERTED_GGUF.to_string()],
    )
    .with_tok_model_id(hf_dir.path().to_string_lossy())
    .with_force_cpu()
    .build()
    .await?;

    let hf_logits = last_token_logits(&hf_model, &PROMPT_IDS).await?;
    let gguf_logits = last_token_logits(&gguf_model, &PROMPT_IDS).await?;
    let diff = assert_max_diff(
        "ergo HF vs GGUF prefill parity",
        &hf_logits,
        &gguf_logits,
        PARITY_TOL,
    )?;

    let hf_trace = greedy_decode(&hf_model, &PROMPT_IDS, MAX_LEN).await?;
    let gguf_trace = greedy_decode(&gguf_model, &PROMPT_IDS, MAX_LEN).await?;
    assert_greedy_close(
        "ergo HF vs GGUF decode",
        &hf_trace,
        &gguf_trace,
        LOGPROB_TOL,
    )?;
    eprintln!("ergo HF vs GGUF parity ok: max_diff={diff:.3e}");
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn ergo_cuda_paged_parity() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let hf_dir = build_tiny_ergo(WEIGHT_SEED + 1)?;
    let gguf_dir = export_ergo_gguf(hf_dir.path())?;

    let cpu_model = TextModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let cuda_hf = TextModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(
            PagedAttentionMetaBuilder::default()
                .with_gpu_memory(MemoryGpuConfig::ContextSize(256))
                .with_paged_cache_type(PagedCacheType::Auto)
                .build()?,
        )
        .build()
        .await?;
    let cuda_gguf = GgufModelBuilder::new(
        gguf_dir.path().to_string_lossy(),
        vec![CONVERTED_GGUF.to_string()],
    )
    .with_tok_model_id(hf_dir.path().to_string_lossy())
    .with_dtype(ModelDType::F32)
    .with_device("cuda:0")
    .with_paged_attn(
        PagedAttentionMetaBuilder::default()
            .with_gpu_memory(MemoryGpuConfig::ContextSize(256))
            .with_paged_cache_type(PagedCacheType::Auto)
            .build()?,
    )
    .build()
    .await?;

    let cpu_logits = last_token_logits(&cpu_model, &PROMPT_IDS).await?;
    let cuda_hf_logits = last_token_logits(&cuda_hf, &PROMPT_IDS).await?;
    let cuda_gguf_logits = last_token_logits(&cuda_gguf, &PROMPT_IDS).await?;
    assert_max_diff(
        "ergo CPU vs CUDA HF paged prefill",
        &cpu_logits,
        &cuda_hf_logits,
        CUDA_PARITY_TOL,
    )?;
    assert_max_diff(
        "ergo CPU vs CUDA GGUF paged prefill",
        &cpu_logits,
        &cuda_gguf_logits,
        CUDA_PARITY_TOL,
    )?;

    let cpu_trace = greedy_decode(&cpu_model, &PROMPT_IDS, MAX_LEN).await?;
    let cuda_hf_trace = greedy_decode(&cuda_hf, &PROMPT_IDS, MAX_LEN).await?;
    let cuda_gguf_trace = greedy_decode(&cuda_gguf, &PROMPT_IDS, MAX_LEN).await?;
    assert_greedy_close(
        "ergo CPU vs CUDA HF paged decode",
        &cpu_trace,
        &cuda_hf_trace,
        CUDA_LOGPROB_TOL,
    )?;
    assert_greedy_close(
        "ergo CPU vs CUDA GGUF paged decode",
        &cpu_trace,
        &cuda_gguf_trace,
        CUDA_LOGPROB_TOL,
    )?;
    Ok(())
}

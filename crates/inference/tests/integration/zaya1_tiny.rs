//! Tiny synthetic tests for ZAYA1 (`ZayaForCausalLM` / `zaya1`):
//! 2-stage Q/K causal conv1d (depthwise + grouped, kernel 2), Q/K residual mix, L2-normed Q/K
//! with per-KV-head temperature, partial RoPE, delayed V head (`v_cur`, `v_del`), learned
//! input/post-attention/post-MLP residual scales, stateful cross-layer MLP router with skip class,
//! native `zaya1` GGUF round-trip, and CUDA paged parity.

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
const MOE_INTER: usize = 48;
const LAYERS: usize = 3;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 32;
const EXPERTS: usize = 4;
const ROUTER_HIDDEN: usize = 32;
const CCA_TIME0: usize = 2;
const MAX_POS: usize = 512;
const RMS_EPS: f64 = 1e-6;
const ROPE_THETA: f64 = 10_000.0;
const PARTIAL_ROTARY_FACTOR: f64 = 0.5;

const WEIGHT_STD: f32 = 0.08;
const WEIGHT_SEED: u64 = 0x5A61_7961;
const MAX_LEN: usize = 4;
const PROMPT_IDS: [u32; 8] = [1, 11, 42, 57, 9, 101, 203, 4];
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

fn build_tiny_zaya1(seed: u64) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;

    let config = serde_json::json!({
        "architectures": ["ZayaForCausalLM"],
        "model_type": "zaya1",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "moe_intermediate_size": MOE_INTER,
        "num_local_experts": EXPERTS,
        "num_experts_per_tok": 1,
        "router_hidden_size": ROUTER_HIDDEN,
        "cca_time0": CCA_TIME0,
        "rms_norm_eps": RMS_EPS,
        "max_position_embeddings": MAX_POS,
        "rope_parameters": {
            "hybrid": {
                "rope_theta": ROPE_THETA,
                "partial_rotary_factor": PARTIAL_ROTARY_FACTOR
            }
        },
        "tie_word_embeddings": false
    });
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&config)?,
    )?;

    let mut rng = StdRng::seed_from_u64(seed);
    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    let n_group = HEADS + KV_HEADS;
    let n_qk = n_group * HEAD_DIM;

    tensors.insert(
        "model.embed_tokens.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "model.input_hidden_states_scale".into(),
        ones_plus_noise(&mut rng, &[HIDDEN])?,
    );
    tensors.insert(
        "model.input_hidden_states_bias".into(),
        rand_tensor(&mut rng, &[HIDDEN], 0.02)?,
    );
    tensors.insert(
        "model.norm.weight".into(),
        ones_plus_noise(&mut rng, &[HIDDEN])?,
    );
    tensors.insert(
        "lm_head.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    // Optional TiDAR diffusion head tensor that GGUF conversion must ignore.
    tensors.insert(
        "diffusion_output_layer.dummy.weight".into(),
        rand_tensor(&mut rng, &[4], 0.01)?,
    );

    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        tensors.insert(
            format!("{p}.input_layernorm.weight"),
            ones_plus_noise(&mut rng, &[HIDDEN])?,
        );
        tensors.insert(
            format!("{p}.self_attn.qkv_proj.q_proj.weight"),
            rand_tensor(&mut rng, &[HEADS * HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.self_attn.qkv_proj.k_proj.weight"),
            rand_tensor(&mut rng, &[KV_HEADS * HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.self_attn.qkv_proj.v_proj_current.weight"),
            rand_tensor(&mut rng, &[HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.self_attn.qkv_proj.v_proj_delayed.weight"),
            rand_tensor(&mut rng, &[HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.self_attn.qkv_proj.conv_qk_depthwise.weight"),
            rand_tensor(&mut rng, &[n_qk, 1, CCA_TIME0], 0.1)?,
        );
        tensors.insert(
            format!("{p}.self_attn.qkv_proj.conv_qk_depthwise.bias"),
            rand_tensor(&mut rng, &[n_qk], 0.02)?,
        );
        tensors.insert(
            format!("{p}.self_attn.qkv_proj.conv_qk_grouped.weight"),
            rand_tensor(&mut rng, &[n_qk, HEAD_DIM, CCA_TIME0], 0.05)?,
        );
        tensors.insert(
            format!("{p}.self_attn.qkv_proj.conv_qk_grouped.bias"),
            rand_tensor(&mut rng, &[n_qk], 0.02)?,
        );
        tensors.insert(
            format!("{p}.self_attn.qk_norm.temp"),
            ones_plus_noise(&mut rng, &[KV_HEADS])?,
        );
        tensors.insert(
            format!("{p}.self_attn.o_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, HEADS * HEAD_DIM], WEIGHT_STD)?,
        );
        for res_prefix in ["post_attention_residual_scale", "post_mlp_residual_scale"] {
            tensors.insert(
                format!("{p}.{res_prefix}.hidden_states_scale"),
                ones_plus_noise(&mut rng, &[HIDDEN])?,
            );
            tensors.insert(
                format!("{p}.{res_prefix}.hidden_states_bias"),
                rand_tensor(&mut rng, &[HIDDEN], 0.02)?,
            );
            tensors.insert(
                format!("{p}.{res_prefix}.residual_scale"),
                ones_plus_noise(&mut rng, &[HIDDEN])?,
            );
            tensors.insert(
                format!("{p}.{res_prefix}.residual_bias"),
                rand_tensor(&mut rng, &[HIDDEN], 0.02)?,
            );
        }
        tensors.insert(
            format!("{p}.post_attention_layernorm.weight"),
            ones_plus_noise(&mut rng, &[HIDDEN])?,
        );
        tensors.insert(
            format!("{p}.mlp.gate.down_proj.weight"),
            rand_tensor(&mut rng, &[ROUTER_HIDDEN, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.gate.down_proj.bias"),
            rand_tensor(&mut rng, &[ROUTER_HIDDEN], 0.02)?,
        );
        if i > 0 {
            tensors.insert(
                format!("{p}.mlp.gate.router_states_scale"),
                rand_tensor(&mut rng, &[ROUTER_HIDDEN], 0.1)?,
            );
        }
        tensors.insert(
            format!("{p}.mlp.gate.router_mlp.norm.weight"),
            ones_plus_noise(&mut rng, &[ROUTER_HIDDEN])?,
        );
        tensors.insert(
            format!("{p}.mlp.gate.router_mlp.fc1.weight"),
            rand_tensor(&mut rng, &[ROUTER_HIDDEN, ROUTER_HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.gate.router_mlp.fc1.bias"),
            rand_tensor(&mut rng, &[ROUTER_HIDDEN], 0.02)?,
        );
        tensors.insert(
            format!("{p}.mlp.gate.router_mlp.fc2.weight"),
            rand_tensor(&mut rng, &[ROUTER_HIDDEN, ROUTER_HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.gate.router_mlp.fc2.bias"),
            rand_tensor(&mut rng, &[ROUTER_HIDDEN], 0.02)?,
        );
        tensors.insert(
            format!("{p}.mlp.gate.router_mlp.out_proj.weight"),
            rand_tensor(&mut rng, &[EXPERTS + 1, ROUTER_HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.gate.balancing_biases"),
            rand_tensor(&mut rng, &[EXPERTS + 1], 0.05)?,
        );
        tensors.insert(
            format!("{p}.mlp.experts.gate_up_proj"),
            rand_tensor(&mut rng, &[EXPERTS, 2 * MOE_INTER, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.experts.down_proj"),
            rand_tensor(&mut rng, &[EXPERTS, HIDDEN, MOE_INTER], WEIGHT_STD)?,
        );
    }

    inference_tensor::safetensors::save(&tensors, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

fn export_zaya1_gguf(hf_dir: &Path) -> anyhow::Result<tempfile::TempDir> {
    convert_hf_to_gguf_tempdir(hf_dir, CONVERTED_GGUF, "llama-bpe")
}

async fn last_token_logits(model: &inference::Model, prompt: &[u32]) -> anyhow::Result<Vec<f32>> {
    crate::tiny_harness::last_token_logits(model, prompt, VOCAB).await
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
    for (step, ((et, elp), (at, alp))) in expected.iter().zip(actual).enumerate() {
        anyhow::ensure!(
            et == at,
            "{label} step {step}: token mismatch ({et} vs {at}, logprobs {elp} vs {alp})"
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
async fn zaya1_hf_and_gguf_parity() -> anyhow::Result<()> {
    let hf_dir = build_tiny_zaya1(WEIGHT_SEED)?;
    let gguf_dir = export_zaya1_gguf(hf_dir.path())?;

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
        "zaya1 HF vs GGUF prefill parity",
        &hf_logits,
        &gguf_logits,
        PARITY_TOL,
    )?;

    let hf_trace = greedy_decode(&hf_model, &PROMPT_IDS, MAX_LEN).await?;
    let gguf_trace = greedy_decode(&gguf_model, &PROMPT_IDS, MAX_LEN).await?;
    assert_greedy_close(
        "zaya1 HF vs GGUF decode",
        &hf_trace,
        &gguf_trace,
        LOGPROB_TOL,
    )?;
    eprintln!("zaya1 HF vs GGUF parity ok: max_diff={diff:.3e}");
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn zaya1_cuda_paged_parity() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let hf_dir = build_tiny_zaya1(WEIGHT_SEED + 1)?;
    let gguf_dir = export_zaya1_gguf(hf_dir.path())?;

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
        "zaya1 CPU vs CUDA HF paged prefill",
        &cpu_logits,
        &cuda_hf_logits,
        CUDA_PARITY_TOL,
    )?;
    assert_max_diff(
        "zaya1 CPU vs CUDA GGUF paged prefill",
        &cpu_logits,
        &cuda_gguf_logits,
        CUDA_PARITY_TOL,
    )?;

    let cpu_trace = greedy_decode(&cpu_model, &PROMPT_IDS, MAX_LEN).await?;
    let cuda_hf_trace = greedy_decode(&cuda_hf, &PROMPT_IDS, MAX_LEN).await?;
    let cuda_gguf_trace = greedy_decode(&cuda_gguf, &PROMPT_IDS, MAX_LEN).await?;
    assert_greedy_close(
        "zaya1 CPU vs CUDA HF paged decode",
        &cpu_trace,
        &cuda_hf_trace,
        CUDA_LOGPROB_TOL,
    )?;
    assert_greedy_close(
        "zaya1 CPU vs CUDA GGUF paged decode",
        &cpu_trace,
        &cuda_gguf_trace,
        CUDA_LOGPROB_TOL,
    )?;
    Ok(())
}

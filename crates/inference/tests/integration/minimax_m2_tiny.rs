//! Tiny synthetic tests for MiniMax-M2 (`MiniMaxM2ForCausalLM`): partial RoPE, full-width QK
//! RMSNorm, sigmoid bias-routed MoE over Mixtral-named experts, native `minimax-m2` GGUF
//! round-trip without a base config JSON, official `transformers` F32 parity, CUDA paged, and
//! Vulkan paged.

use std::collections::HashMap;
use std::path::Path;

use inference::{GgufModelBuilder, ModelDType, PagedAttentionMetaBuilder, TextModelBuilder};
use inference_tensor::Tensor;
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::{
    assert_max_diff, assert_trace_matches, convert_hf_to_gguf_tempdir, near_one as near_one_std,
    rand_tensor, run_transformers_reference, trace, transformers_golden,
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
const INTERMEDIATE: usize = 48;
const LAYERS: usize = 2;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 32;
const ROTARY_DIM: usize = 16;
const EXPERTS: usize = 4;
const TOP_K: usize = 2;
const MAX_POS: usize = 512;
const RMS_EPS: f64 = 1e-6;
const ROPE_THETA: f64 = 5_000_000.0;

const WEIGHT_STD: f32 = 0.08;
const WEIGHT_SEED: u64 = 0x4d32_2026;
const MAX_LEN: usize = 4;
// Default CPU F16 KV cache rounding stays under 2e-3 (much tighter with INFERENCE_RS_CPU_KV_F32=1).
const PARITY_TOL: f32 = 2e-3;
const LOGPROB_TOL: f32 = 5e-3;
#[cfg(feature = "cuda")]
const CUDA_LOGPROB_TOL: f32 = 1e-2;
#[cfg(feature = "vulkan")]
const VULKAN_LOGPROB_TOL: f32 = 2e-2;

fn near_one(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    near_one_std(rng, shape, 0.05)
}

fn build_tiny_minimax_m2(seed: u64) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;

    let config = serde_json::json!({
        "architectures": ["MiniMaxM2ForCausalLM"],
        "model_type": "minimax_m2",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "hidden_act": "silu",
        "max_position_embeddings": MAX_POS,
        "rms_norm_eps": RMS_EPS,
        "rope_theta": ROPE_THETA,
        "rotary_dim": ROTARY_DIM,
        "num_local_experts": EXPERTS,
        "num_experts_per_tok": TOP_K,
        "scoring_func": "sigmoid",
        "use_qk_norm": true,
        "qk_norm_type": "per_layer",
        "use_routing_bias": true,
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
        "model.embed_tokens.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert("model.norm.weight".into(), near_one(&mut rng, &[HIDDEN])?);
    weights.insert(
        "lm_head.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );

    for layer in 0..LAYERS {
        let p = format!("model.layers.{layer}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(&mut rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(&mut rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.self_attn.q_proj.weight"),
            rand_tensor(&mut rng, &[q_width, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.k_proj.weight"),
            rand_tensor(&mut rng, &[kv_width, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.v_proj.weight"),
            rand_tensor(&mut rng, &[kv_width, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.o_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, q_width], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.self_attn.q_norm.weight"),
            near_one(&mut rng, &[q_width])?,
        );
        weights.insert(
            format!("{p}.self_attn.k_norm.weight"),
            near_one(&mut rng, &[kv_width])?,
        );
        weights.insert(
            format!("{p}.block_sparse_moe.gate.weight"),
            rand_tensor(&mut rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.block_sparse_moe.e_score_correction_bias"),
            rand_tensor(&mut rng, &[EXPERTS], 0.2)?,
        );
        for e in 0..EXPERTS {
            let ep = format!("{p}.block_sparse_moe.experts.{e}");
            weights.insert(
                format!("{ep}.w1.weight"),
                rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{ep}.w2.weight"),
                rand_tensor(&mut rng, &[HIDDEN, INTERMEDIATE], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{ep}.w3.weight"),
                rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
            );
        }
    }
    inference_tensor::safetensors::save(&weights, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

fn export_minimax_m2_gguf(hf_dir: &Path) -> anyhow::Result<tempfile::TempDir> {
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
async fn minimax_m2_matches_transformers() -> anyhow::Result<()> {
    let dir = build_tiny_minimax_m2(WEIGHT_SEED)?;
    let prompt_ids: Vec<u32> = vec![1, 11, 42, 57, 9, 101, 203, 4, 15, 77];
    let py_logits: Vec<f32> = transformers_golden("minimax_m2", || {
        run_transformers_reference(
            "minimax_m2",
            &serde_json::json!({
                "ckpt_dir": dir.path().to_string_lossy(),
                "prompt_ids": prompt_ids,
            }),
        )
    })?;

    let cpu = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let rs_logits = last_token_logits(&cpu, &prompt_ids).await?;
    let diff = assert_max_diff(
        "minimax_m2 transformers parity",
        &rs_logits,
        &py_logits,
        PARITY_TOL,
    )?;
    eprintln!("minimax_m2 parity ok: max_diff={diff:.3e}");
    Ok(())
}

#[tokio::test]
async fn minimax_m2_cpu_eager_paged_and_gguf_roundtrip() -> anyhow::Result<()> {
    let dir = build_tiny_minimax_m2(WEIGHT_SEED + 1)?;
    let prompt_ids: Vec<u32> = vec![1, 19, 31, 44, 65, 88, 120, 145];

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

    let hf_logits = last_token_logits(&eager, &prompt_ids).await?;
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
    assert_trace_matches("minimax_m2 eager vs paged", &e_trace, &p_trace, LOGPROB_TOL);

    let gguf_dir = export_minimax_m2_gguf(dir.path())?;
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

    let g_logits = last_token_logits(&gguf, &prompt_ids).await?;
    assert_max_diff(
        "minimax_m2 gguf vs hf logits",
        &g_logits,
        &hf_logits,
        PARITY_TOL,
    )?;
    let g_trace = trace(
        &gguf
            .send_chat_request(chat_request("Hello MiniMax"))
            .await?,
    );
    assert_trace_matches(
        "minimax_m2 gguf vs hf trace",
        &e_trace,
        &g_trace,
        LOGPROB_TOL,
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn minimax_m2_cuda_paged_matches_cpu() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_minimax_m2(WEIGHT_SEED + 2)?;
    let cpu = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let cuda = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let c_trace = trace(&cpu.send_chat_request(chat_request("Hello MiniMax")).await?);
    let g_trace = trace(
        &cuda
            .send_chat_request(chat_request("Hello MiniMax"))
            .await?,
    );
    assert_trace_matches(
        "minimax_m2 cuda vs cpu",
        &c_trace,
        &g_trace,
        CUDA_LOGPROB_TOL,
    );
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn minimax_m2_vulkan_paged_matches_cpu() -> anyhow::Result<()> {
    if inference_tensor::Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_minimax_m2(WEIGHT_SEED + 3)?;
    let cpu = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let vk = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("vulkan:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let c_trace = trace(&cpu.send_chat_request(chat_request("Hello MiniMax")).await?);
    let v_trace = trace(&vk.send_chat_request(chat_request("Hello MiniMax")).await?);
    assert_trace_matches(
        "minimax_m2 vulkan vs cpu",
        &c_trace,
        &v_trace,
        VULKAN_LOGPROB_TOL,
    );
    Ok(())
}

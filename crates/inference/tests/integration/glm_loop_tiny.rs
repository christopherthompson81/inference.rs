//! Tiny synthetic tests for GLM-5.4 (`GlmLoopForConditionalGeneration` / `glm-loop`):
//! 2-cycle looped middle region (`loop_prelude_layers`, `loop_layers`, `loop_coda_layers`),
//! learned `loop_gate` residual blending, Pass 1 sparse DSA indexer reuse, Pass 2 two-bank
//! (Pass 1 sparse MLA + Pass 2 SWA) unified softmax, native `glm-loop` GGUF round-trip,
//! CPU PagedAttention, and CUDA PagedAttention parity.

use std::collections::HashMap;
use std::path::Path;

use inference::{GgufModelBuilder, ModelDType, PagedAttentionMetaBuilder, TextModelBuilder};
#[cfg(feature = "cuda")]
use inference::{MemoryGpuConfig, PagedCacheType};
#[cfg(feature = "cuda")]
use inference_tensor::Device;
use inference_tensor::Tensor;
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::{
    DsaIndexerDims, MlaDims, PackedMoeDims, assert_decode_close, assert_max_diff,
    convert_hf_to_gguf_tempdir, greedy_decode, insert_dense_swiglu_weights,
    insert_dsa_indexer_weights, insert_mla_weights, insert_packed_moe_weights,
    near_one as near_one_std, rand_tensor,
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
const CONVERTED_GGUF: &str = "glm_loop_tiny.gguf";

const VOCAB: usize = 266;
const HIDDEN: usize = 64;
const INTERMEDIATE: usize = 96;
const MOE_INTERMEDIATE: usize = 48;
const LAYERS: usize = 4;
const LOOP_PRELUDE: usize = 1;
const LOOP_LAYERS: usize = 2;
const LOOP_CODA: usize = 1;
const LOOP_CYCLES: usize = 2;
const LOOP_SWA_WINDOW: usize = 5;
const HEADS: usize = 4;
const Q_LORA: usize = 32;
const KV_LORA: usize = 32;
const QK_NOPE: usize = 16;
const QK_ROPE: usize = 16;
const V_HEAD: usize = 16;
const INDEX_HEADS: usize = 8;
const INDEX_HEAD_DIM: usize = 32;
const SPARSE_TOPK: usize = 6;
const EXPERTS: usize = 4;
const SHARED_EXPERTS: usize = 1;
const TOP_K_EXPERTS: usize = 2;
const MAX_POS: usize = 128;

const WEIGHT_STD: f32 = 0.08;
const WEIGHT_SEED: u64 = 0x6154_1009;
const MAX_LEN: usize = 4;
// 14 tokens exceed both SPARSE_TOPK (6) and LOOP_SWA_WINDOW (5).
const PROMPT_IDS: [u32; 14] = [11, 57, 203, 4, 98, 140, 33, 77, 19, 64, 222, 5, 180, 91];
const PARITY_TOL: f32 = 1e-3;
const LOGPROB_TOL: f32 = 5e-3;
#[cfg(feature = "cuda")]
const CUDA_PARITY_TOL: f32 = 5e-3;
#[cfg(feature = "cuda")]
const CUDA_LOGPROB_TOL: f32 = 1e-2;

fn near_one(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    near_one_std(rng, shape, 0.08)
}

fn build_tiny_glm_loop(seed: u64) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;

    let indexer_types = ["full", "full", "shared", "full"];
    let config = serde_json::json!({
        "architectures": ["GlmLoopForConditionalGeneration"],
        "model_type": "glm_loop",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "moe_intermediate_size": MOE_INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": HEADS,
        "n_shared_experts": SHARED_EXPERTS,
        "n_routed_experts": EXPERTS,
        "routed_scaling_factor": 2.5,
        "num_experts_per_tok": TOP_K_EXPERTS,
        "moe_layer_freq": 1,
        "first_k_dense_replace": 1,
        "norm_topk_prob": true,
        "hidden_act": "silu",
        "max_position_embeddings": MAX_POS,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": false,
        "rope_theta": 1_000_000.0,
        "attention_bias": false,
        "q_lora_rank": Q_LORA,
        "kv_lora_rank": KV_LORA,
        "qk_nope_head_dim": QK_NOPE,
        "qk_rope_head_dim": QK_ROPE,
        "v_head_dim": V_HEAD,
        "n_group": 1,
        "topk_group": 1,
        "index_n_heads": INDEX_HEADS,
        "index_head_dim": INDEX_HEAD_DIM,
        "index_topk": SPARSE_TOPK,
        "indexer_types": indexer_types,
        "loop_prelude_layers": LOOP_PRELUDE,
        "loop_layers": LOOP_LAYERS,
        "loop_coda_layers": LOOP_CODA,
        "loop_cycles": LOOP_CYCLES,
        "loop_swa_window": LOOP_SWA_WINDOW
    });
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&config)?,
    )?;

    let mut rng = StdRng::seed_from_u64(seed);
    let mut weights: HashMap<String, Tensor> = HashMap::new();
    weights.insert(
        "model.embed_tokens.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert("model.norm.weight".into(), near_one(&mut rng, &[HIDDEN])?);
    weights.insert(
        "lm_head.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    for idx in 0..2 {
        weights.insert(
            format!("model.loop_region_gate_1_{idx}.weight"),
            rand_tensor(&mut rng, &[1, HIDDEN], 0.1)?,
        );
        weights.insert(
            format!("model.loop_region_gate_1_{idx}.bias"),
            rand_tensor(&mut rng, &[1], 0.2)?,
        );
    }

    let mla_dims = MlaDims {
        hidden: HIDDEN,
        heads: HEADS,
        q_lora: Q_LORA,
        kv_lora: KV_LORA,
        qk_nope: QK_NOPE,
        qk_rope: QK_ROPE,
        v_head: V_HEAD,
        weight_std: WEIGHT_STD,
        norm_std: 0.08,
    };
    let dsa_dims = DsaIndexerDims {
        hidden: HIDDEN,
        q_lora: Q_LORA,
        index_heads: INDEX_HEADS,
        index_head_dim: INDEX_HEAD_DIM,
        weight_std: WEIGHT_STD,
        norm_std: 0.08,
        bias_std: 0.05,
        kpool: None,
    };
    let moe_dims = PackedMoeDims {
        hidden: HIDDEN,
        moe_intermediate: MOE_INTERMEDIATE,
        shared_experts: SHARED_EXPERTS,
        experts: EXPERTS,
        weight_std: WEIGHT_STD,
    };

    for (layer, &kind) in indexer_types.iter().enumerate() {
        let p = format!("model.layers.{layer}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(&mut rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(&mut rng, &[HIDDEN])?,
        );
        insert_mla_weights(&mut rng, &mut weights, &p, mla_dims)?;
        if kind == "full" {
            insert_dsa_indexer_weights(&mut rng, &mut weights, &p, dsa_dims)?;
        }
        if layer == 0 {
            insert_dense_swiglu_weights(
                &mut rng,
                &mut weights,
                &p,
                HIDDEN,
                INTERMEDIATE,
                WEIGHT_STD,
            )?;
        } else {
            insert_packed_moe_weights(&mut rng, &mut weights, &p, moe_dims)?;
        }
    }

    inference_tensor::safetensors::save(&weights, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

fn export_glm_loop_gguf(hf_dir: &Path) -> anyhow::Result<tempfile::TempDir> {
    convert_hf_to_gguf_tempdir(hf_dir, CONVERTED_GGUF, "default")
}

async fn last_token_logits(
    model: &inference::Model,
    prompt_ids: &[u32],
) -> anyhow::Result<Vec<f32>> {
    crate::tiny_harness::last_token_logits(model, prompt_ids, VOCAB).await
}

#[tokio::test]
async fn glm_loop_hf_gguf_and_cpu_paged_parity() -> anyhow::Result<()> {
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let hf_dir = build_tiny_glm_loop(WEIGHT_SEED)?;
    let gguf_dir = export_glm_loop_gguf(hf_dir.path())?;

    let hf_eager = TextModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let gguf_eager = GgufModelBuilder::new(
        gguf_dir.path().to_string_lossy(),
        vec![CONVERTED_GGUF.to_string()],
    )
    .with_tok_model_id(hf_dir.path().to_string_lossy())
    .with_dtype(ModelDType::F32)
    .with_force_cpu()
    .build()
    .await?;
    let hf_paged = TextModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;

    let eager_logits = last_token_logits(&hf_eager, &PROMPT_IDS).await?;
    let gguf_logits = last_token_logits(&gguf_eager, &PROMPT_IDS).await?;
    let paged_logits = last_token_logits(&hf_paged, &PROMPT_IDS).await?;
    let gguf_diff = assert_max_diff(
        "glm_loop HF vs GGUF prefill",
        &eager_logits,
        &gguf_logits,
        PARITY_TOL,
    )?;
    let paged_diff = assert_max_diff(
        "glm_loop CPU eager vs paged prefill",
        &eager_logits,
        &paged_logits,
        PARITY_TOL,
    )?;

    let eager_trace = greedy_decode(&hf_eager, &PROMPT_IDS, MAX_LEN).await?;
    let gguf_trace = greedy_decode(&gguf_eager, &PROMPT_IDS, MAX_LEN).await?;
    let paged_trace = greedy_decode(&hf_paged, &PROMPT_IDS, MAX_LEN).await?;
    assert_decode_close(
        "glm_loop HF vs GGUF decode",
        &eager_trace,
        &gguf_trace,
        LOGPROB_TOL,
    )?;
    assert_decode_close(
        "glm_loop CPU eager vs paged decode",
        &eager_trace,
        &paged_trace,
        LOGPROB_TOL,
    )?;
    eprintln!("glm_loop CPU parity ok: gguf_diff={gguf_diff:.3e}, paged_diff={paged_diff:.3e}");
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn glm_loop_cuda_paged_parity() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let hf_dir = build_tiny_glm_loop(WEIGHT_SEED + 1)?;
    let gguf_dir = export_glm_loop_gguf(hf_dir.path())?;

    let cpu_eager = TextModelBuilder::new(hf_dir.path().to_string_lossy())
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

    let cpu_logits = last_token_logits(&cpu_eager, &PROMPT_IDS).await?;
    let cuda_hf_logits = last_token_logits(&cuda_hf, &PROMPT_IDS).await?;
    let cuda_gguf_logits = last_token_logits(&cuda_gguf, &PROMPT_IDS).await?;
    assert_max_diff(
        "glm_loop CPU vs CUDA HF paged prefill",
        &cpu_logits,
        &cuda_hf_logits,
        CUDA_PARITY_TOL,
    )?;
    assert_max_diff(
        "glm_loop CPU vs CUDA GGUF paged prefill",
        &cpu_logits,
        &cuda_gguf_logits,
        CUDA_PARITY_TOL,
    )?;

    let cpu_trace = greedy_decode(&cpu_eager, &PROMPT_IDS, MAX_LEN).await?;
    let cuda_hf_trace = greedy_decode(&cuda_hf, &PROMPT_IDS, MAX_LEN).await?;
    let cuda_gguf_trace = greedy_decode(&cuda_gguf, &PROMPT_IDS, MAX_LEN).await?;
    assert_decode_close(
        "glm_loop CPU vs CUDA HF paged decode",
        &cpu_trace,
        &cuda_hf_trace,
        CUDA_LOGPROB_TOL,
    )?;
    assert_decode_close(
        "glm_loop CPU vs CUDA GGUF paged decode",
        &cpu_trace,
        &cuda_gguf_trace,
        CUDA_LOGPROB_TOL,
    )?;
    Ok(())
}

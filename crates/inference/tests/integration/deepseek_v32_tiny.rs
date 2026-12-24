//! Tiny random-weight DeepSeek-V3.2 (DSA lightning indexer + MLA + MoE) end-to-end tests:
//! CPU non-paged vs paged, sparse vs dense, YaRN scaling, native HF-to-GGUF `deepseek32` round-trip,
//! CUDA paged MLA latent cache, and Vulkan paged cache.

use std::collections::HashMap;
use std::path::Path;

use inference::{GgufModelBuilder, ModelDType, PagedAttentionMetaBuilder, TextModelBuilder};
use inference_tensor::DType;
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::{
    DsaIndexerDims, MlaDims, PackedMoeDims, assert_decode_close, assert_logprobs_close,
    convert_hf_to_gguf_tempdir, greedy_decode, insert_dense_swiglu_weights,
    insert_dsa_indexer_weights, insert_mla_weights, insert_packed_moe_weights, near_one,
    prompt_logprobs, rand_tensor,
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
const CONVERTED_GGUF: &str = "deepseek_v32_tiny.gguf";

const VOCAB: usize = 266;
const HIDDEN: usize = 128;
const INTERMEDIATE: usize = 128;
const MOE_INTERMEDIATE: usize = 64;
const LAYERS: usize = 2;
const HEADS: usize = 4;
const Q_LORA: usize = 64;
const KV_LORA: usize = 32;
const QK_NOPE: usize = 16;
const QK_ROPE: usize = 16;
const V_HEAD: usize = 16;
const INDEX_HEADS: usize = 16;
const INDEX_HEAD_DIM: usize = 32;
const SPARSE_TOPK: usize = 6;
const DENSE_TOPK: usize = 64;
const EXPERTS: usize = 4;
const SHARED_EXPERTS: usize = 1;
const TOP_K_EXPERTS: usize = 2;
const N_GROUP: usize = 2;
const TOPK_GROUP: usize = 1;
const MAX_POS: usize = 64;

const WEIGHT_STD: f32 = 0.15;
const WEIGHT_SEED: u64 = 0xD532_0001;
const LOGPROB_TOL: f32 = 1e-4;
// Default CPU non-paged KV caches store F16 unless INFERENCE_RS_CPU_KV_F32=1, so comparing against
// F32 paged caches (CPU paged or CUDA paged MLA) sees ~3e-3 FP16 rounding across decode steps.
const F16_KV_TOL: f32 = 5e-3;
#[cfg(feature = "vulkan")]
const VULKAN_LOGPROB_TOL: f32 = 2e-2;

// Longer than SPARSE_TOPK so DSA top-k sparsity activates during both prefill and decode.
const SPARSE_PROMPT: [u32; 14] = [11, 57, 203, 4, 98, 140, 33, 77, 19, 64, 222, 5, 180, 91];
// Shorter than SPARSE_TOPK so prefill uses the dense fast path and decode crosses SPARSE_TOPK.
const CROSSING_PROMPT: [u32; 4] = [11, 57, 203, 4];

pub(crate) fn build_tiny_v32(index_topk: usize, yarn: bool) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;

    let rope_parameters = if yarn {
        serde_json::json!({
            "rope_type": "yarn",
            "rope_theta": 10000.0,
            "factor": 4.0,
            "original_max_position_embeddings": 16,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0
        })
    } else {
        serde_json::json!({
            "rope_type": "default",
            "rope_theta": 10000.0
        })
    };

    let config = serde_json::json!({
        "architectures": ["DeepseekV32ForCausalLM"],
        "model_type": "deepseek_v32",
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
        "kv_lora_rank": KV_LORA,
        "q_lora_rank": Q_LORA,
        "qk_rope_head_dim": QK_ROPE,
        "v_head_dim": V_HEAD,
        "qk_nope_head_dim": QK_NOPE,
        "n_group": N_GROUP,
        "topk_group": TOPK_GROUP,
        "num_experts_per_tok": TOP_K_EXPERTS,
        "norm_topk_prob": true,
        "hidden_act": "silu",
        "max_position_embeddings": MAX_POS,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "rope_parameters": rope_parameters,
        "attention_bias": false,
        "index_topk": index_topk,
        "index_head_dim": INDEX_HEAD_DIM,
        "index_n_heads": INDEX_HEADS,
        "first_k_dense_replace": 1
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;

    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED);
    let mut weights = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            rand_tensor(rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
        ),
        (
            "model.norm.weight".to_string(),
            near_one(rng, &[HIDDEN], 0.1)?,
        ),
        (
            "lm_head.weight".to_string(),
            rand_tensor(rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
        ),
    ]);

    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN], 0.1)?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN], 0.1)?,
        );
        insert_mla_weights(
            rng,
            &mut weights,
            &p,
            MlaDims {
                hidden: HIDDEN,
                heads: HEADS,
                q_lora: Q_LORA,
                kv_lora: KV_LORA,
                qk_nope: QK_NOPE,
                qk_rope: QK_ROPE,
                v_head: V_HEAD,
                weight_std: WEIGHT_STD,
                norm_std: 0.1,
            },
        )?;
        insert_dsa_indexer_weights(
            rng,
            &mut weights,
            &p,
            DsaIndexerDims {
                hidden: HIDDEN,
                q_lora: Q_LORA,
                index_heads: INDEX_HEADS,
                index_head_dim: INDEX_HEAD_DIM,
                weight_std: WEIGHT_STD,
                norm_std: 0.1,
                bias_std: 0.1,
                kpool: None,
            },
        )?;

        if l == 0 {
            insert_dense_swiglu_weights(rng, &mut weights, &p, HIDDEN, INTERMEDIATE, WEIGHT_STD)?;
        } else {
            insert_packed_moe_weights(
                rng,
                &mut weights,
                &p,
                PackedMoeDims {
                    hidden: HIDDEN,
                    moe_intermediate: MOE_INTERMEDIATE,
                    experts: EXPERTS,
                    shared_experts: SHARED_EXPERTS,
                    weight_std: WEIGHT_STD,
                },
            )?;
        }
    }

    let f32_weights = weights
        .into_iter()
        .map(|(name, tensor)| Ok((name, tensor.to_dtype(DType::F32)?)))
        .collect::<anyhow::Result<HashMap<_, _>>>()?;
    inference_tensor::safetensors::save(&f32_weights, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

async fn convert_to_gguf(dir: &Path) -> anyhow::Result<tempfile::TempDir> {
    convert_hf_to_gguf_tempdir(dir, CONVERTED_GGUF, "default")
}

#[tokio::test]
async fn deepseek_v32_tiny_cpu_non_paged_paged_and_sparse_activity() -> anyhow::Result<()> {
    for yarn in [false, true] {
        let sparse_dir = build_tiny_v32(SPARSE_TOPK, yarn)?;
        let non_paged = TextModelBuilder::new(sparse_dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .build()
            .await?;
        let paged = TextModelBuilder::new(sparse_dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
            .build()
            .await?;

        let np_lp = prompt_logprobs(&non_paged, &SPARSE_PROMPT).await?;
        let pg_lp = prompt_logprobs(&paged, &SPARSE_PROMPT).await?;
        assert_logprobs_close(
            &format!("cpu yarn={yarn} sparse prefill"),
            &np_lp,
            &pg_lp,
            F16_KV_TOL,
        )?;

        let np_dec = greedy_decode(&non_paged, &SPARSE_PROMPT, 4).await?;
        let pg_dec = greedy_decode(&paged, &SPARSE_PROMPT, 4).await?;
        assert_decode_close(
            &format!("cpu yarn={yarn} sparse decode"),
            &np_dec,
            &pg_dec,
            F16_KV_TOL,
        )?;

        let np_cross = greedy_decode(&non_paged, &CROSSING_PROMPT, 6).await?;
        let pg_cross = greedy_decode(&paged, &CROSSING_PROMPT, 6).await?;
        assert_decode_close(
            &format!("cpu yarn={yarn} crossing decode"),
            &np_cross,
            &pg_cross,
            F16_KV_TOL,
        )?;

        // Prefill of the full generated sequence must match the decode step logprobs.
        let mut full = CROSSING_PROMPT.to_vec();
        full.extend(np_cross.iter().map(|&(t, _)| t));
        let full_lp = prompt_logprobs(&non_paged, &full).await?;
        let decode_tail: Vec<f32> = np_cross.iter().map(|&(_, lp)| lp).collect();
        assert_logprobs_close(
            &format!("cpu yarn={yarn} crossing prefill-vs-decode"),
            &full_lp[CROSSING_PROMPT.len() - 1..],
            &decode_tail,
            F16_KV_TOL,
        )?;

        if !yarn {
            // Confirm sparsity actually changes logits past SPARSE_TOPK compared to DENSE_TOPK.
            let dense_dir = build_tiny_v32(DENSE_TOPK, false)?;
            let dense = TextModelBuilder::new(dense_dir.path().to_string_lossy())
                .with_dtype(ModelDType::F32)
                .with_force_cpu()
                .build()
                .await?;
            let dense_lp = prompt_logprobs(&dense, &SPARSE_PROMPT).await?;
            // Early positions <= SPARSE_TOPK match dense; later positions diverge.
            assert_logprobs_close(
                "early dense prefix",
                &np_lp[..SPARSE_TOPK - 1],
                &dense_lp[..SPARSE_TOPK - 1],
                LOGPROB_TOL,
            )?;
            let max_late_diff = np_lp[SPARSE_TOPK..]
                .iter()
                .zip(&dense_lp[SPARSE_TOPK..])
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            anyhow::ensure!(
                max_late_diff > 1e-3,
                "expected DSA sparsity to alter logits past topk={SPARSE_TOPK}, max diff was {max_late_diff}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn deepseek_v32_tiny_hf_to_gguf_roundtrip() -> anyhow::Result<()> {
    let dir = build_tiny_v32(SPARSE_TOPK, false)?;
    let gguf_dir = convert_to_gguf(dir.path()).await?;

    let hf = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let gguf = GgufModelBuilder::new(gguf_dir.path().to_string_lossy(), vec![CONVERTED_GGUF])
        .with_tok_model_id(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;

    let hf_lp = prompt_logprobs(&hf, &SPARSE_PROMPT).await?;
    let gguf_lp = prompt_logprobs(&gguf, &SPARSE_PROMPT).await?;
    assert_logprobs_close("gguf sparse prefill", &hf_lp, &gguf_lp, LOGPROB_TOL)?;

    let hf_dec = greedy_decode(&hf, &SPARSE_PROMPT, 4).await?;
    let gguf_dec = greedy_decode(&gguf, &SPARSE_PROMPT, 4).await?;
    assert_decode_close("gguf sparse decode", &hf_dec, &gguf_dec, LOGPROB_TOL)?;

    let hf_cross = greedy_decode(&hf, &CROSSING_PROMPT, 6).await?;
    let gguf_cross = greedy_decode(&gguf, &CROSSING_PROMPT, 6).await?;
    assert_decode_close("gguf crossing decode", &hf_cross, &gguf_cross, LOGPROB_TOL)?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn deepseek_v32_tiny_cuda_paged_mla_matches_cpu() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_v32(SPARSE_TOPK, false)?;
    let cpu = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let cuda_paged = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;

    let cpu_lp = prompt_logprobs(&cpu, &SPARSE_PROMPT).await?;
    let cuda_lp = prompt_logprobs(&cuda_paged, &SPARSE_PROMPT).await?;
    assert_logprobs_close(
        "cuda paged MLA sparse prefill",
        &cpu_lp,
        &cuda_lp,
        F16_KV_TOL,
    )?;

    let cpu_dec = greedy_decode(&cpu, &SPARSE_PROMPT, 4).await?;
    let cuda_dec = greedy_decode(&cuda_paged, &SPARSE_PROMPT, 4).await?;
    assert_decode_close(
        "cuda paged MLA sparse decode",
        &cpu_dec,
        &cuda_dec,
        F16_KV_TOL,
    )?;

    let cpu_cross = greedy_decode(&cpu, &CROSSING_PROMPT, 6).await?;
    let cuda_cross = greedy_decode(&cuda_paged, &CROSSING_PROMPT, 6).await?;
    assert_decode_close(
        "cuda paged MLA crossing decode",
        &cpu_cross,
        &cuda_cross,
        F16_KV_TOL,
    )?;
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn deepseek_v32_tiny_vulkan_paged_matches_cpu() -> anyhow::Result<()> {
    if inference_tensor::Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_v32(SPARSE_TOPK, false)?;
    let cpu = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let vulkan_paged = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("vulkan:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;

    let cpu_lp = prompt_logprobs(&cpu, &SPARSE_PROMPT).await?;
    let vk_lp = prompt_logprobs(&vulkan_paged, &SPARSE_PROMPT).await?;
    assert_logprobs_close(
        "vulkan paged sparse prefill",
        &cpu_lp,
        &vk_lp,
        VULKAN_LOGPROB_TOL,
    )?;

    let cpu_dec = greedy_decode(&cpu, &SPARSE_PROMPT, 4).await?;
    let vk_dec = greedy_decode(&vulkan_paged, &SPARSE_PROMPT, 4).await?;
    assert_decode_close(
        "vulkan paged sparse decode",
        &cpu_dec,
        &vk_dec,
        VULKAN_LOGPROB_TOL,
    )?;

    let cpu_cross = greedy_decode(&cpu, &CROSSING_PROMPT, 6).await?;
    let vk_cross = greedy_decode(&vulkan_paged, &CROSSING_PROMPT, 6).await?;
    assert_decode_close(
        "vulkan paged crossing decode",
        &cpu_cross,
        &vk_cross,
        VULKAN_LOGPROB_TOL,
    )?;
    Ok(())
}

// Latents (CUDA) or per-head K/V (Vulkan) in host memory score and decode as in VRAM: the same kernels over the bus.
#[cfg(any(feature = "cuda", feature = "vulkan"))]
async fn assert_host_kv_decodes_as_in_vram(device: &str) -> anyhow::Result<()> {
    // dense and sparse decode read the cache through different kernels
    for index_topk in [DENSE_TOPK, SPARSE_TOPK] {
        let dir = build_tiny_v32(index_topk, false)?;
        let mut runs = Vec::new();
        for on_host in [false, true] {
            let model = TextModelBuilder::new(dir.path().to_string_lossy())
                .with_dtype(ModelDType::F32)
                .with_device(device)
                .with_paged_attn(
                    PagedAttentionMetaBuilder::default()
                        .with_kv_on_host(on_host)
                        .build()?,
                )
                .build()
                .await?;
            let scores = prompt_logprobs(&model, &SPARSE_PROMPT).await?;
            runs.push((scores, greedy_decode(&model, &SPARSE_PROMPT, 8).await?));
        }
        anyhow::ensure!(
            runs[0] == runs[1],
            "top-{index_topk}: VRAM {:?}, host {:?}",
            runs[0],
            runs[1]
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn deepseek_v32_tiny_cuda_host_latents_decode_as_in_vram() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    assert_host_kv_decodes_as_in_vram("cuda:0").await
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn deepseek_v32_tiny_vulkan_host_kv_decodes_as_in_vram() -> anyhow::Result<()> {
    if inference_tensor::Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    assert_host_kv_decodes_as_in_vram("vulkan:0").await
}

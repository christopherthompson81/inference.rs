//! Tiny random-weight GLM-5 / GLM-5.2 (`GlmMoeDsaForCausalLM`) end-to-end tests:
//! interleaved DSA indexer RoPE, per-layer `"full"`/`"shared"` indexer reuse, YaRN scaling,
//! native HF-to-GGUF `glm-dsa` round-trip, CUDA paged MLA, and Vulkan paged cache.

use std::collections::HashMap;
use std::path::Path;

use inference::{GgufModelBuilder, ModelDType, PagedAttentionMetaBuilder, TextModelBuilder};
use inference_tensor::{DType, Tensor};
use rand::{SeedableRng, rngs::StdRng};

#[cfg(feature = "cuda")]
use crate::tiny_harness::load_hf_cuda;
use crate::tiny_harness::total_drafts;
use crate::tiny_harness::{
    DsaIndexerDims, MlaDims, PackedMoeDims, ReferenceLogits, assert_decode_close,
    assert_logprobs_close, assert_matches_reference_logits, blockwise_fp8_weights,
    check_mtp_indexer, convert_hf_to_gguf_tempdir, greedy_decode, insert_dense_swiglu_weights,
    insert_dsa_indexer_weights, insert_mla_weights, insert_packed_moe_weights, load_hf_cpu,
    near_one as near_one_std, prompt_logprobs, rand_tensor, run_transformers_reference,
    transformers_golden,
};

#[cfg(feature = "cuda")]
#[path = "../support/tiny_eagle3.rs"]
mod tiny_eagle3;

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
const CONVERTED_GGUF: &str = "glm_moe_dsa_tiny.gguf";

const VOCAB: usize = 266;
const HIDDEN: usize = 128;
const INTERMEDIATE: usize = 128;
const MOE_INTERMEDIATE: usize = 64;
const LAYERS: usize = 4;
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
const MAX_POS: usize = 64;

const WEIGHT_STD: f32 = 0.15;
const WEIGHT_SEED: u64 = 0x6150_D5A1;
const LOGPROB_TOL: f32 = 1e-4;
const F16_KV_TOL: f32 = 5e-3;
#[cfg(feature = "vulkan")]
const VULKAN_LOGPROB_TOL: f32 = 2e-2;

const SPARSE_PROMPT: [u32; 14] = [11, 57, 203, 4, 98, 140, 33, 77, 19, 64, 222, 5, 180, 91];
// SPARSE_PROMPT routes a token by a margin (5e-5) that rounding the cache to f16 can turn; this one's margins are 3e-3 up
const CPU_SPARSE_PROMPT: [u32; 14] = [11, 57, 203, 4, 98, 140, 33, 85, 19, 64, 222, 5, 180, 91];
const CROSSING_PROMPT: [u32; 4] = [11, 57, 203, 4];

#[cfg(feature = "cuda")]
const EAGLE3_HEAD_DIM: usize = 32;
#[cfg(feature = "cuda")]
const EAGLE3_DRAFT_VOCAB: usize = 64;
#[cfg(feature = "cuda")]
const EAGLE3_TAPS: [usize; 3] = [1, 2, 4];
#[cfg(feature = "cuda")]
const EAGLE3_STEPS: usize = 12;
// a verify step's rows run batched where plain decode runs them one by one
#[cfg(feature = "cuda")]
const EAGLE3_TOL: f32 = 5e-2;

// two 128-wide blocks and a last block of 16 rows (`kv_a_proj_with_mqa`), as the published 576 rows end in half a block
const FP8_HIDDEN: usize = 256;
const FP8_INTERMEDIATE: usize = 256;
const FP8_MOE_INTERMEDIATE: usize = 128;
const FP8_Q_LORA: usize = 128;
const FP8_KV_LORA: usize = 128;
const FP8_QK_NOPE: usize = 48;
const FP8_V_HEAD: usize = 64;
const FP8_WEIGHT_STD: f32 = 0.08;
const FP8_PROMPT: [u32; 12] = [11, 57, 203, 4, 98, 140, 33, 77, 19, 64, 222, 5];
// the released schedule: layers 0-2 with an indexer of their own, then every fourth
const FP8_INDEXER_TYPES: [&str; LAYERS] = ["full", "full", "full", "shared"];
const FP8_DECODE_STEPS: usize = 5;
const FP8_TOL: f32 = 1e-4;
// the prompt's attention kernel takes 16-bit operands
#[cfg(feature = "cuda")]
const FP8_CUDA_F32_TOL: f32 = 1e-2;
// the F32 reference moves as far when its linears round to BF16
#[cfg(feature = "cuda")]
const FP8_CUDA_BF16_TOL: f32 = 1.5e-1;
// from here on a BF16 model quantizes its activations too, which the reference does not
#[cfg(feature = "cuda")]
const FP8_ACTIVATIONS_MIN_COMPUTE_CAP: usize = 89;

fn near_one(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    near_one_std(rng, shape, 0.1)
}

pub(crate) fn build_tiny_glm_dsa(
    index_topk: usize,
    shared: bool,
) -> anyhow::Result<tempfile::TempDir> {
    build_tiny_glm_dsa_with_mtp(index_topk, shared, false)
}

pub(crate) fn build_tiny_glm_dsa_with_mtp(
    index_topk: usize,
    shared: bool,
    with_mtp: bool,
) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;

    let indexer_types: [&str; LAYERS] = if shared {
        ["full", "shared", "full", "shared"]
    } else {
        ["full", "full", "full", "full"]
    };
    let rope_parameters = if shared {
        serde_json::json!({
            "rope_type": "yarn",
            "rope_theta": 1000000.0,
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
            "rope_theta": 1000000.0
        })
    };

    let mut config = serde_json::json!({
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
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
        "n_group": 1,
        "topk_group": 1,
        "num_experts_per_tok": TOP_K_EXPERTS,
        "norm_topk_prob": true,
        "hidden_act": "silu",
        "max_position_embeddings": MAX_POS,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": false,
        "rope_parameters": rope_parameters,
        "attention_bias": false,
        "index_topk": index_topk,
        "index_head_dim": INDEX_HEAD_DIM,
        "index_n_heads": INDEX_HEADS,
        "first_k_dense_replace": 1,
        "indexer_types": indexer_types
    });
    if with_mtp {
        config["num_nextn_predict_layers"] = serde_json::json!(1);
    }
    std::fs::write(dir.path().join("config.json"), config.to_string())?;

    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED);
    let mut weights = HashMap::from([
        (
            "model.embed_tokens.weight".to_string(),
            rand_tensor(rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
        ),
        ("model.norm.weight".to_string(), near_one(rng, &[HIDDEN])?),
        (
            "lm_head.weight".to_string(),
            rand_tensor(rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
        ),
    ]);

    for (l, &idx_type) in indexer_types.iter().enumerate() {
        let p = format!("model.layers.{l}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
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
        if idx_type == "full" {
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
        }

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

    if with_mtp {
        let p = format!("model.layers.{LAYERS}");
        weights.insert(format!("{p}.enorm.weight"), near_one(rng, &[HIDDEN])?);
        weights.insert(format!("{p}.hnorm.weight"), near_one(rng, &[HIDDEN])?);
        weights.insert(
            format!("{p}.eh_proj.weight"),
            rand_tensor(rng, &[HIDDEN, 2 * HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.shared_head.norm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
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
async fn glm_moe_dsa_tiny_cpu_full_and_shared_indexers() -> anyhow::Result<()> {
    for shared in [false, true] {
        let dir = build_tiny_glm_dsa(SPARSE_TOPK, shared)?;
        let non_paged = TextModelBuilder::new(dir.path().to_string_lossy())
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

        let np_lp = prompt_logprobs(&non_paged, &CPU_SPARSE_PROMPT).await?;
        let pg_lp = prompt_logprobs(&paged, &CPU_SPARSE_PROMPT).await?;
        assert_logprobs_close(
            &format!("cpu shared={shared} sparse prefill"),
            &np_lp,
            &pg_lp,
            F16_KV_TOL,
        )?;

        let np_dec = greedy_decode(&non_paged, &CPU_SPARSE_PROMPT, 4).await?;
        let pg_dec = greedy_decode(&paged, &CPU_SPARSE_PROMPT, 4).await?;
        assert_decode_close(
            &format!("cpu shared={shared} sparse decode"),
            &np_dec,
            &pg_dec,
            F16_KV_TOL,
        )?;

        let np_cross = greedy_decode(&non_paged, &CROSSING_PROMPT, 6).await?;
        let pg_cross = greedy_decode(&paged, &CROSSING_PROMPT, 6).await?;
        assert_decode_close(
            &format!("cpu shared={shared} crossing decode"),
            &np_cross,
            &pg_cross,
            F16_KV_TOL,
        )?;

        if shared {
            let dense_dir = build_tiny_glm_dsa(DENSE_TOPK, true)?;
            let dense = TextModelBuilder::new(dense_dir.path().to_string_lossy())
                .with_dtype(ModelDType::F32)
                .with_force_cpu()
                .build()
                .await?;
            let dense_lp = prompt_logprobs(&dense, &CPU_SPARSE_PROMPT).await?;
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
                "expected shared DSA sparsity to alter logits past topk={SPARSE_TOPK}, max diff {max_late_diff}"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn glm_moe_dsa_tiny_hf_to_gguf_roundtrip() -> anyhow::Result<()> {
    for shared in [false, true] {
        let dir = build_tiny_glm_dsa(SPARSE_TOPK, shared)?;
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
        assert_logprobs_close(
            &format!("gguf shared={shared} sparse prefill"),
            &hf_lp,
            &gguf_lp,
            LOGPROB_TOL,
        )?;

        let hf_dec = greedy_decode(&hf, &SPARSE_PROMPT, 4).await?;
        let gguf_dec = greedy_decode(&gguf, &SPARSE_PROMPT, 4).await?;
        assert_decode_close(
            &format!("gguf shared={shared} sparse decode"),
            &hf_dec,
            &gguf_dec,
            LOGPROB_TOL,
        )?;

        let hf_cross = greedy_decode(&hf, &CROSSING_PROMPT, 6).await?;
        let gguf_cross = greedy_decode(&gguf, &CROSSING_PROMPT, 6).await?;
        assert_decode_close(
            &format!("gguf shared={shared} crossing decode"),
            &hf_cross,
            &gguf_cross,
            LOGPROB_TOL,
        )?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn glm_moe_dsa_tiny_cuda_paged_mla_matches_cpu() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_glm_dsa(SPARSE_TOPK, true)?;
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

    let cpu_lp = prompt_logprobs(&cpu, &SPARSE_PROMPT).await?;
    let cuda_lp = prompt_logprobs(&cuda, &SPARSE_PROMPT).await?;
    assert_logprobs_close(
        "cuda paged MLA shared DSA sparse prefill",
        &cpu_lp,
        &cuda_lp,
        F16_KV_TOL,
    )?;

    let cpu_dec = greedy_decode(&cpu, &SPARSE_PROMPT, 4).await?;
    let cuda_dec = greedy_decode(&cuda, &SPARSE_PROMPT, 4).await?;
    assert_decode_close(
        "cuda paged MLA shared DSA sparse decode",
        &cpu_dec,
        &cuda_dec,
        F16_KV_TOL,
    )?;

    let cpu_cross = greedy_decode(&cpu, &CROSSING_PROMPT, 6).await?;
    let cuda_cross = greedy_decode(&cuda, &CROSSING_PROMPT, 6).await?;
    assert_decode_close(
        "cuda paged MLA shared DSA crossing decode",
        &cpu_cross,
        &cuda_cross,
        F16_KV_TOL,
    )?;
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn glm_moe_dsa_tiny_vulkan_paged_matches_cpu() -> anyhow::Result<()> {
    if inference_tensor::Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_glm_dsa(SPARSE_TOPK, true)?;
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

    let cpu_lp = prompt_logprobs(&cpu, &SPARSE_PROMPT).await?;
    let vk_lp = prompt_logprobs(&vk, &SPARSE_PROMPT).await?;
    assert_logprobs_close(
        "vulkan paged shared DSA sparse prefill",
        &cpu_lp,
        &vk_lp,
        VULKAN_LOGPROB_TOL,
    )?;

    let cpu_dec = greedy_decode(&cpu, &SPARSE_PROMPT, 4).await?;
    let vk_dec = greedy_decode(&vk, &SPARSE_PROMPT, 4).await?;
    assert_decode_close(
        "vulkan paged shared DSA sparse decode",
        &cpu_dec,
        &vk_dec,
        VULKAN_LOGPROB_TOL,
    )?;

    let cpu_cross = greedy_decode(&cpu, &CROSSING_PROMPT, 6).await?;
    let vk_cross = greedy_decode(&vk, &CROSSING_PROMPT, 6).await?;
    assert_decode_close(
        "vulkan paged shared DSA crossing decode",
        &cpu_cross,
        &vk_cross,
        VULKAN_LOGPROB_TOL,
    )?;
    Ok(())
}

const MTP_N_PREDICT: usize = 2;

#[tokio::test]
async fn glm_moe_dsa_tiny_mtp_selects_keys_through_its_indexer() -> anyhow::Result<()> {
    let device = cfg!(feature = "cuda").then_some("cuda:0");
    if device.is_some() && inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_glm_dsa_with_mtp(SPARSE_TOPK, true, true)?;
    let mtp = format!("model.layers.{LAYERS}");
    check_mtp_indexer(dir.path(), &mtp, device, &SPARSE_PROMPT).await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn glm_moe_dsa_tiny_mtp_selects_keys_through_its_indexer_on_metal() -> anyhow::Result<()> {
    let dir = build_tiny_glm_dsa_with_mtp(SPARSE_TOPK, true, true)?;
    let mtp = format!("model.layers.{LAYERS}");
    check_mtp_indexer(dir.path(), &mtp, Some("metal:0"), &SPARSE_PROMPT).await
}

// CUDA builds have no PagedAttention on the CPU, which MTP requires.
#[cfg(not(all(feature = "cuda", target_family = "unix")))]
async fn mtp_hf_and_gguf_on(device: &str) -> anyhow::Result<()> {
    let dir = build_tiny_glm_dsa_with_mtp(SPARSE_TOPK, true, true)?;
    let gguf_dir = convert_to_gguf(dir.path()).await?;

    let hf_plain = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device(device)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let hf_mtp = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device(device)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(MTP_N_PREDICT))
        .build()
        .await?;
    let plain_dec = greedy_decode(&hf_plain, &CROSSING_PROMPT, 6).await?;
    let mtp_dec = greedy_decode(&hf_mtp, &CROSSING_PROMPT, 6).await?;
    anyhow::ensure!(total_drafts(&hf_mtp)? > 0, "HF MTP head never drafted");
    assert_decode_close("hf mtp vs target", &plain_dec, &mtp_dec, F16_KV_TOL)?;

    let gguf_plain = GgufModelBuilder::new(gguf_dir.path().to_string_lossy(), vec![CONVERTED_GGUF])
        .with_tok_model_id(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device(device)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let gguf_mtp = GgufModelBuilder::new(gguf_dir.path().to_string_lossy(), vec![CONVERTED_GGUF])
        .with_tok_model_id(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device(device)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(MTP_N_PREDICT))
        .build()
        .await?;
    let gguf_plain_dec = greedy_decode(&gguf_plain, &CROSSING_PROMPT, 6).await?;
    let gguf_mtp_dec = greedy_decode(&gguf_mtp, &CROSSING_PROMPT, 6).await?;
    anyhow::ensure!(total_drafts(&gguf_mtp)? > 0, "GGUF MTP head never drafted");
    assert_decode_close(
        "gguf mtp vs target",
        &gguf_plain_dec,
        &gguf_mtp_dec,
        F16_KV_TOL,
    )?;
    assert_decode_close("gguf mtp vs hf", &plain_dec, &gguf_mtp_dec, F16_KV_TOL)?;
    Ok(())
}

#[cfg(not(all(feature = "cuda", target_family = "unix")))]
#[tokio::test]
async fn glm_moe_dsa_tiny_mtp_cpu_hf_and_gguf() -> anyhow::Result<()> {
    mtp_hf_and_gguf_on("cpu").await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn glm_moe_dsa_tiny_mtp_metal_hf_and_gguf() -> anyhow::Result<()> {
    mtp_hf_and_gguf_on("metal:0").await
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn glm_moe_dsa_tiny_mtp_cuda_paged_matches_target() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_glm_dsa_with_mtp(SPARSE_TOPK, true, true)?;
    let gguf_dir = convert_to_gguf(dir.path()).await?;

    let hf_plain = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let hf_mtp = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(MTP_N_PREDICT))
        .build()
        .await?;
    let plain_dec = greedy_decode(&hf_plain, &CROSSING_PROMPT, 6).await?;
    let mtp_dec = greedy_decode(&hf_mtp, &CROSSING_PROMPT, 6).await?;
    anyhow::ensure!(total_drafts(&hf_mtp)? > 0, "CUDA HF MTP head never drafted");
    assert_decode_close("cuda hf mtp vs target", &plain_dec, &mtp_dec, F16_KV_TOL)?;

    let gguf_mtp = GgufModelBuilder::new(gguf_dir.path().to_string_lossy(), vec![CONVERTED_GGUF])
        .with_tok_model_id(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(MTP_N_PREDICT))
        .build()
        .await?;
    let gguf_mtp_dec = greedy_decode(&gguf_mtp, &CROSSING_PROMPT, 6).await?;
    anyhow::ensure!(
        total_drafts(&gguf_mtp)? > 0,
        "CUDA GGUF MTP head never drafted"
    );
    assert_decode_close(
        "cuda gguf mtp vs target",
        &plain_dec,
        &gguf_mtp_dec,
        F16_KV_TOL,
    )?;
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn glm_moe_dsa_tiny_mtp_vulkan_paged_matches_target() -> anyhow::Result<()> {
    if inference_tensor::Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_glm_dsa_with_mtp(SPARSE_TOPK, true, true)?;
    let vk_plain = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("vulkan:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let vk_mtp = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("vulkan:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(MTP_N_PREDICT))
        .build()
        .await?;
    let plain_dec = greedy_decode(&vk_plain, &CROSSING_PROMPT, 6).await?;
    let mtp_dec = greedy_decode(&vk_mtp, &CROSSING_PROMPT, 6).await?;
    anyhow::ensure!(
        total_drafts(&vk_mtp)? > 0,
        "Vulkan HF MTP head never drafted"
    );
    assert_decode_close(
        "vulkan hf mtp vs target",
        &plain_dec,
        &mtp_dec,
        VULKAN_LOGPROB_TOL,
    )?;
    Ok(())
}

// The published GLM-5.2-FP8 and GLM-5.3: the tensor names (the MTP layer's too), dtypes, schedule and exclusions, with
// small sizes
// An EAGLE-3 drafter's paged layer comes after the indexers', so it writes over none of their keys.
#[cfg(feature = "cuda")]
#[tokio::test]
async fn glm_moe_dsa_tiny_eagle3_cuda_matches_target() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_glm_dsa(SPARSE_TOPK, true)?;
    let drafter = tiny_eagle3::tiny_eagle3(&tiny_eagle3::Eagle3Shape {
        hidden: HIDDEN,
        // the indexer's own geometry, so sharing its layer would fail by the answers alone
        heads: INDEX_HEAD_DIM / EAGLE3_HEAD_DIM,
        kv_heads: 1,
        head_dim: EAGLE3_HEAD_DIM,
        intermediate: INTERMEDIATE,
        vocab: VOCAB,
        draft_vocab: EAGLE3_DRAFT_VOCAB,
        tap_layer_ids: EAGLE3_TAPS,
        eagle31: false,
    })?;
    let builder = || -> anyhow::Result<TextModelBuilder> {
        Ok(TextModelBuilder::new(dir.path().to_string_lossy())
            .with_dtype(ModelDType::BF16)
            .with_device("cuda:0")
            .with_paged_attn(PagedAttentionMetaBuilder::default().build()?))
    };
    let plain = builder()?.build().await?;
    let drafting = builder()?
        .with_mtp_model(drafter.path().to_string_lossy(), Some(MTP_N_PREDICT))
        .build()
        .await?;
    let expected = greedy_decode(&plain, &SPARSE_PROMPT, EAGLE3_STEPS).await?;
    let drafted = greedy_decode(&drafting, &SPARSE_PROMPT, EAGLE3_STEPS).await?;
    anyhow::ensure!(total_drafts(&drafting)? > 0, "EAGLE-3 never drafted");
    assert_decode_close("eagle3 vs target", &expected, &drafted, EAGLE3_TOL)
}

pub(crate) fn build_tiny_glm_dsa_fp8() -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;

    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED + 1);
    let mut weights = HashMap::new();
    let mut excluded = vec!["lm_head".to_string()];
    for name in ["model.embed_tokens", "lm_head"] {
        weights.insert(
            format!("{name}.weight"),
            rand_tensor(rng, &[VOCAB, FP8_HIDDEN], FP8_WEIGHT_STD)?,
        );
    }
    weights.insert("model.norm.weight".into(), near_one(rng, &[FP8_HIDDEN])?);
    excluded.extend(["model.embed_tokens".into(), "model.norm".into()]);
    for layer in 0..=LAYERS {
        let p = format!("model.layers.{layer}");
        let is_mtp = layer == LAYERS;
        for name in ["input_layernorm", "post_attention_layernorm"] {
            weights.insert(format!("{p}.{name}.weight"), near_one(rng, &[FP8_HIDDEN])?);
        }
        let mla = MlaDims {
            hidden: FP8_HIDDEN,
            heads: HEADS,
            q_lora: FP8_Q_LORA,
            kv_lora: FP8_KV_LORA,
            qk_nope: FP8_QK_NOPE,
            qk_rope: QK_ROPE,
            v_head: FP8_V_HEAD,
            weight_std: FP8_WEIGHT_STD,
            norm_std: 0.1,
        };
        insert_mla_weights(rng, &mut weights, &p, mla)?;
        excluded.extend(
            [
                "input_layernorm",
                "post_attention_layernorm",
                "self_attn.kv_a_layernorm",
                "self_attn.q_a_layernorm",
            ]
            .map(|name| format!("{p}.{name}")),
        );
        if FP8_INDEXER_TYPES
            .get(layer)
            .is_none_or(|kind| *kind == "full")
        {
            let indexer = DsaIndexerDims {
                hidden: FP8_HIDDEN,
                q_lora: FP8_Q_LORA,
                index_heads: INDEX_HEADS,
                index_head_dim: INDEX_HEAD_DIM,
                weight_std: FP8_WEIGHT_STD,
                norm_std: 0.1,
                bias_std: 0.1,
                kpool: None,
            };
            insert_dsa_indexer_weights(rng, &mut weights, &p, indexer)?;
            excluded.extend(
                ["indexers_proj", "indexer.k_norm", "indexer.k_norm.bias"]
                    .map(|name| format!("{p}.self_attn.{name}")),
            );
        }
        let mut mlps = Vec::new();
        if layer == 0 {
            mlps.push(("mlp".to_string(), FP8_INTERMEDIATE));
        } else {
            mlps.push(("mlp.shared_experts".to_string(), FP8_MOE_INTERMEDIATE));
            mlps.extend((0..EXPERTS).map(|e| (format!("mlp.experts.{e}"), FP8_MOE_INTERMEDIATE)));
            weights.insert(
                format!("{p}.mlp.gate.weight"),
                rand_tensor(rng, &[EXPERTS, FP8_HIDDEN], FP8_WEIGHT_STD)?,
            );
            weights.insert(
                format!("{p}.mlp.gate.e_score_correction_bias"),
                rand_tensor(rng, &[EXPERTS], 0.2)?,
            );
            excluded.extend(
                ["mlp.gate", "mlp.gate.e_score_correction_bias"].map(|name| format!("{p}.{name}")),
            );
        }
        for (mlp, width) in mlps {
            for (name, shape) in [
                ("gate_proj", [width, FP8_HIDDEN]),
                ("up_proj", [width, FP8_HIDDEN]),
                ("down_proj", [FP8_HIDDEN, width]),
            ] {
                weights.insert(
                    format!("{p}.{mlp}.{name}.weight"),
                    rand_tensor(rng, &shape, FP8_WEIGHT_STD)?,
                );
            }
        }
        if is_mtp {
            for name in ["enorm", "hnorm", "shared_head.norm"] {
                weights.insert(format!("{p}.{name}.weight"), near_one(rng, &[FP8_HIDDEN])?);
            }
            weights.insert(
                format!("{p}.eh_proj.weight"),
                rand_tensor(rng, &[FP8_HIDDEN, 2 * FP8_HIDDEN], FP8_WEIGHT_STD)?,
            );
            excluded.extend(
                ["enorm", "hnorm", "shared_head.norm", "eh_proj"].map(|name| format!("{p}.{name}")),
            );
        }
    }
    let plain = |module: &str| {
        module.ends_with(".indexer.weights_proj") || excluded.iter().any(|name| name == module)
    };
    let weights = blockwise_fp8_weights(
        weights,
        |module| !plain(module),
        |name| name.ends_with(".e_score_correction_bias"),
    )?;
    inference_tensor::safetensors::save(&weights, dir.path().join("model.safetensors"))?;

    let mut config = serde_json::json!({
        "architectures": ["GlmMoeDsaForCausalLM"],
        "attention_bias": false,
        "first_k_dense_replace": 1,
        "hidden_act": "silu",
        "hidden_size": FP8_HIDDEN,
        "index_head_dim": INDEX_HEAD_DIM,
        "index_n_heads": INDEX_HEADS,
        "index_skip_topk_offset": 3,
        "index_topk": SPARSE_TOPK,
        "index_topk_freq": 4,
        "indexer_types": FP8_INDEXER_TYPES,
        "intermediate_size": FP8_INTERMEDIATE,
        "kv_lora_rank": FP8_KV_LORA,
        "max_position_embeddings": MAX_POS,
        "model_type": "glm_moe_dsa",
        "moe_intermediate_size": FP8_MOE_INTERMEDIATE,
        "moe_layer_freq": 1,
        "n_group": 1,
        "n_routed_experts": EXPERTS,
        "n_shared_experts": SHARED_EXPERTS,
        "norm_topk_prob": true,
        "num_attention_heads": HEADS,
        "num_experts_per_tok": TOP_K_EXPERTS,
        "num_hidden_layers": LAYERS,
        "num_key_value_heads": HEADS,
        "num_nextn_predict_layers": 1,
        "q_lora_rank": FP8_Q_LORA,
        "qk_nope_head_dim": FP8_QK_NOPE,
        "qk_rope_head_dim": QK_ROPE,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 8000000, "rope_type": "default"},
        "routed_scaling_factor": 2.5,
        "tie_word_embeddings": false,
        "topk_group": 1,
        "v_head_dim": FP8_V_HEAD,
        "vocab_size": VOCAB
    });
    config["quantization_config"] = serde_json::json!({
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "quant_method": "fp8",
        "weight_block_size": [128, 128],
        "modules_to_not_convert": excluded
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    Ok(dir)
}

fn glm_moe_dsa_fp8_reference(dir: &Path) -> anyhow::Result<ReferenceLogits> {
    transformers_golden("glm_moe_dsa_fp8", || {
        run_transformers_reference(
            "blockwise_fp8",
            &serde_json::json!({
                "ckpt_dir": dir.to_string_lossy(),
                "prompt": FP8_PROMPT,
                "decode_steps": FP8_DECODE_STEPS,
            }),
        )
    })
}

#[tokio::test]
async fn glm_moe_dsa_fp8_matches_transformers() -> anyhow::Result<()> {
    // the reference's cache is F32, ours F16 by default
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let dir = build_tiny_glm_dsa_fp8()?;
    let reference = glm_moe_dsa_fp8_reference(dir.path())?;
    for paged in [false, true] {
        let label = format!("glm_moe_dsa fp8 cpu paged={paged}");
        let model = load_hf_cpu(dir.path(), paged).await?;
        assert_matches_reference_logits(&label, &model, &FP8_PROMPT, &reference, FP8_TOL).await?;
    }
    Ok(())
}

#[tokio::test]
async fn glm_moe_dsa_fp8_missing_scale_is_refused() -> anyhow::Result<()> {
    const MODULE: &str = "model.layers.1.self_attn.indexer.wk";
    let dir = build_tiny_glm_dsa_fp8()?;
    let path = dir.path().join("model.safetensors");
    let mut weights = inference_tensor::safetensors::load(&path, &inference_tensor::Device::Cpu)?;
    anyhow::ensure!(
        weights
            .remove(&format!("{MODULE}.weight_scale_inv"))
            .is_some()
    );
    inference_tensor::safetensors::save(&weights, &path)?;
    let Err(error) = load_hf_cpu(dir.path(), false).await else {
        anyhow::bail!("loaded without the scale of `{MODULE}`");
    };
    let error = error.to_string();
    anyhow::ensure!(
        error.contains("missing FP8 weight scale") && error.contains(MODULE),
        "{error}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn glm_moe_dsa_fp8_cuda_matches_transformers() -> anyhow::Result<()> {
    let Ok(device) = inference_tensor::Device::new_cuda(0) else {
        return Ok(());
    };
    let quantizes_activations =
        device.as_cuda_device()?.compute_cap() >= FP8_ACTIVATIONS_MIN_COMPUTE_CAP;
    let dir = build_tiny_glm_dsa_fp8()?;
    let reference = glm_moe_dsa_fp8_reference(dir.path())?;
    for (dtype, paged, tol) in [
        (ModelDType::F32, false, FP8_CUDA_F32_TOL),
        (ModelDType::F32, true, FP8_CUDA_F32_TOL),
        (ModelDType::BF16, true, FP8_CUDA_BF16_TOL),
    ] {
        if matches!(dtype, ModelDType::BF16) && quantizes_activations {
            continue;
        }
        let label = format!("glm_moe_dsa fp8 cuda {dtype:?} paged={paged}");
        let model = load_hf_cuda(dir.path(), dtype, paged).await?;
        assert_matches_reference_logits(&label, &model, &FP8_PROMPT, &reference, tol).await?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn glm_moe_dsa_fp8_mtp_cuda_matches_cpu_scores() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_glm_dsa_fp8()?;
    let mtp = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(MTP_N_PREDICT))
        .build()
        .await?;
    let decoded = greedy_decode(&mtp, &CROSSING_PROMPT, FP8_DECODE_STEPS).await?;
    anyhow::ensure!(total_drafts(&mtp)? > 0, "FP8 MTP head never drafted");

    // scored, not decoded again: the fourth token leads the next by 0.01, less than BF16 linears move it
    let cpu = load_hf_cpu(dir.path(), false).await?;
    let (tokens, logprobs): (Vec<u32>, Vec<f32>) = decoded.into_iter().unzip();
    let scored = prompt_logprobs(&cpu, &[&CROSSING_PROMPT[..], &tokens[..]].concat()).await?;
    assert_logprobs_close(
        "cuda fp8 mtp vs cpu scores",
        &logprobs,
        &scored[CROSSING_PROMPT.len() - 1..],
        FP8_CUDA_F32_TOL,
    )
}

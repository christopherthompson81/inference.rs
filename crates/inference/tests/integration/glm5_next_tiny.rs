//! Tiny random-weight GLM-5.3-Flash (`Glm5Next`) end-to-end tests:
//! hybrid KDA (low-rank gate, `gate_lower_bound = -5.0`) + nope-MLA with k-pool DSA compression,
//! mHC residual streams with unweighted mean head, clamped-SwiGLU MoE, official `transformers`
//! F32 parity, HF-to-`glm5-next` GGUF round-trip, NextN/MTP with KDA replay rollback, CUDA paged,
//! and Vulkan paged.

use std::collections::HashMap;
use std::path::Path;

use inference::PagedAttentionMetaBuilder;
use inference::{GgufModelBuilder, ModelDType, PromptInput, PromptLogitsRequest, TextModelBuilder};
use inference_tensor::Tensor;
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::total_drafts;
use crate::tiny_harness::{
    DsaIndexerDims, MlaDims, PackedMoeDims, assert_decode_close, assert_logprobs_close,
    check_mtp_indexer, convert_hf_to_gguf_tempdir, greedy_decode, insert_dense_swiglu_weights,
    insert_dsa_indexer_weights, insert_mla_weights, insert_packed_moe_weights, near_one,
    prompt_logprobs, rand_tensor, run_transformers_reference, transformers_golden,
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
const CONVERTED_GGUF: &str = "glm5_next_tiny.gguf";

const VOCAB: usize = 266;
const HIDDEN: usize = 64;
const INTERMEDIATE: usize = 64;
const MOE_INTERMEDIATE: usize = 32;
const LAYERS: usize = 4;
const DSA_LAYER: usize = 3;
const HEADS: usize = 2;
const KDA_HEADS: usize = 2;
const KDA_HEAD_DIM: usize = 64;
const KDA_WIDTH: usize = KDA_HEADS * KDA_HEAD_DIM;
const CONV: usize = 4;
const GATE_LOWER_BOUND: f64 = -5.0;
const Q_LORA: usize = 32;
const KV_LORA: usize = 16;
const QK_NOPE: usize = 16;
const QK_ROPE: usize = 0;
const V_HEAD: usize = 16;
const INDEX_HEADS: usize = 2;
const INDEX_HEAD_DIM: usize = 8;
const INDEX_TOPK: usize = 8;
const INDEX_KPOOL: usize = 4;
const HC_MULT: usize = 4;
const HC_SINKHORN_ITERS: usize = 20;
const HC_EPS: f64 = 1e-6;
const EXPERTS: usize = 4;
const SHARED_EXPERTS: usize = 1;
const TOP_K_EXPERTS: usize = 2;
const FIRST_K_DENSE: usize = 1;
const SWIGLU_LIMIT: f64 = 10.0;
const MAX_POS: usize = 64;

const WEIGHT_STD: f32 = 0.08;
const WEIGHT_SEED: u64 = 0x6153_F1A5;
// Default CPU KV cache is f16; INFERENCE_RS_CPU_KV_F32=1 achieves ~3.4e-6.
const PARITY_TOL: f32 = 5e-4;
const LOGPROB_TOL: f32 = 5e-3;
const F16_KV_TOL: f32 = 5e-3;
#[cfg(feature = "vulkan")]
const VULKAN_LOGPROB_TOL: f32 = 2e-2;
const MTP_N_PREDICT: usize = 2;

// 15 tokens crosses sparse_threshold = index_topk + index_kpool - 1 = 11 with a 3-token tail.
const SPARSE_PROMPT: [u32; 15] = [11, 57, 203, 4, 98, 140, 33, 77, 19, 64, 222, 5, 180, 91, 42];
const CROSSING_PROMPT: [u32; 6] = [11, 57, 203, 4, 98, 140];

fn insert_hc(
    rng: &mut StdRng,
    weights: &mut HashMap<String, Tensor>,
    p: &str,
    kind: &str,
    weight_std: f32,
) -> anyhow::Result<()> {
    let mix_dim = (2 + HC_MULT) * HC_MULT;
    weights.insert(
        format!("{p}.hc_{kind}_fn"),
        rand_tensor(rng, &[mix_dim, HC_MULT * HIDDEN], weight_std)?,
    );
    weights.insert(
        format!("{p}.hc_{kind}_base"),
        rand_tensor(rng, &[mix_dim], 0.1)?,
    );
    weights.insert(format!("{p}.hc_{kind}_scale"), rand_tensor(rng, &[3], 0.1)?);
    Ok(())
}

pub(crate) fn glm5_next_text_config(
    vocab: usize,
    max_pos: usize,
    with_mtp: bool,
) -> serde_json::Value {
    let mut text_config = serde_json::json!({
        "model_type": "glm5_next_text",
        "vocab_size": vocab,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "moe_intermediate_size": MOE_INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": HEADS,
        "n_shared_experts": SHARED_EXPERTS,
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": TOP_K_EXPERTS,
        "n_group": 1,
        "topk_group": 1,
        "norm_topk_prob": true,
        "routed_scaling_factor": 2.5,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "first_k_dense_replace": FIRST_K_DENSE,
        "swiglu_limit": SWIGLU_LIMIT,
        "hidden_act": "silu",
        "max_position_embeddings": max_pos,
        "rms_norm_eps": 1e-5,
        "attention_bias": false,
    });
    let text_extra = serde_json::json!({
        "mla_use_nope": true,
        "q_lora_rank": Q_LORA,
        "kv_lora_rank": KV_LORA,
        "qk_nope_head_dim": QK_NOPE,
        "qk_rope_head_dim": QK_ROPE,
        "v_head_dim": V_HEAD,
        "index_n_heads": INDEX_HEADS,
        "index_head_dim": INDEX_HEAD_DIM,
        "index_topk": INDEX_TOPK,
        "index_kpool": INDEX_KPOOL,
        "index_kpool_always_select_tail": true,
        "indexer_types": vec!["full"; LAYERS],
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "deepseek_sparse_attention"
        ],
        "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
        "hc_mult": HC_MULT,
        "hc_sinkhorn_iters": HC_SINKHORN_ITERS,
        "hc_eps": HC_EPS,
        "linear_attn_config": {
            "num_heads": KDA_HEADS,
            "head_dim": KDA_HEAD_DIM,
            "short_conv_kernel_size": CONV,
            "gate_lower_bound": GATE_LOWER_BOUND,
            "full_attn_layers": [DSA_LAYER]
        }
    });
    if let (Some(dst), Some(src)) = (text_config.as_object_mut(), text_extra.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    if with_mtp {
        text_config["num_nextn_predict_layers"] = serde_json::json!(1);
    }
    text_config
}

pub(crate) fn insert_glm5_next_text_weights(
    rng: &mut StdRng,
    weights: &mut HashMap<String, Tensor>,
    vocab: usize,
    weight_std: f32,
    norm_std: f32,
    with_mtp: bool,
) -> anyhow::Result<()> {
    let mla = MlaDims {
        hidden: HIDDEN,
        heads: HEADS,
        q_lora: Q_LORA,
        kv_lora: KV_LORA,
        qk_nope: QK_NOPE,
        qk_rope: QK_ROPE,
        v_head: V_HEAD,
        weight_std,
        norm_std,
    };
    let moe = PackedMoeDims {
        hidden: HIDDEN,
        moe_intermediate: MOE_INTERMEDIATE,
        experts: EXPERTS,
        shared_experts: SHARED_EXPERTS,
        weight_std,
    };
    let indexer = DsaIndexerDims {
        hidden: HIDDEN,
        q_lora: Q_LORA,
        index_heads: INDEX_HEADS,
        index_head_dim: INDEX_HEAD_DIM,
        weight_std,
        norm_std,
        bias_std: 0.05,
        kpool: Some(INDEX_KPOOL),
    };

    weights.insert(
        "model.language_model.embed_tokens.weight".to_string(),
        rand_tensor(rng, &[vocab, HIDDEN], weight_std)?,
    );
    weights.insert(
        "model.language_model.norm.weight".to_string(),
        near_one(rng, &[HIDDEN], norm_std)?,
    );
    weights.insert(
        "lm_head.weight".to_string(),
        rand_tensor(rng, &[vocab, HIDDEN], weight_std)?,
    );

    for l in 0..LAYERS {
        let p = format!("model.language_model.layers.{l}");
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN], norm_std)?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN], norm_std)?,
        );
        insert_hc(rng, weights, &p, "attn", weight_std)?;
        insert_hc(rng, weights, &p, "ffn", weight_std)?;

        if l == DSA_LAYER {
            insert_mla_weights(rng, weights, &p, mla)?;
            insert_dsa_indexer_weights(rng, weights, &p, indexer)?;
        } else {
            let a = format!("{p}.self_attn");
            for name in ["q_proj", "k_proj", "v_proj"] {
                weights.insert(
                    format!("{a}.{name}.weight"),
                    rand_tensor(rng, &[KDA_WIDTH, HIDDEN], weight_std)?,
                );
            }
            for name in ["q_conv1d", "k_conv1d", "v_conv1d"] {
                weights.insert(
                    format!("{a}.{name}.weight"),
                    rand_tensor(rng, &[KDA_WIDTH, 1, CONV], weight_std)?,
                );
            }
            for name in ["f_a_proj", "g_a_proj"] {
                weights.insert(
                    format!("{a}.{name}.weight"),
                    rand_tensor(rng, &[KDA_HEAD_DIM, HIDDEN], weight_std)?,
                );
            }
            for name in ["f_b_proj", "g_b_proj"] {
                weights.insert(
                    format!("{a}.{name}.weight"),
                    rand_tensor(rng, &[KDA_WIDTH, KDA_HEAD_DIM], weight_std)?,
                );
            }
            weights.insert(
                format!("{a}.b_proj.weight"),
                rand_tensor(rng, &[KDA_HEADS, HIDDEN], weight_std)?,
            );
            weights.insert(format!("{a}.dt_bias"), rand_tensor(rng, &[KDA_WIDTH], 0.2)?);
            weights.insert(format!("{a}.A_log"), rand_tensor(rng, &[KDA_HEADS], 0.3)?);
            weights.insert(
                format!("{a}.o_norm.weight"),
                near_one(rng, &[KDA_HEAD_DIM], norm_std)?,
            );
            weights.insert(
                format!("{a}.o_proj.weight"),
                rand_tensor(rng, &[HIDDEN, KDA_WIDTH], weight_std)?,
            );
        }

        if l < FIRST_K_DENSE {
            insert_dense_swiglu_weights(rng, weights, &p, HIDDEN, INTERMEDIATE, weight_std)?;
        } else {
            insert_packed_moe_weights(rng, weights, &p, moe)?;
        }
    }

    if with_mtp {
        let p = format!("model.language_model.layers.{LAYERS}");
        weights.insert(
            format!("{p}.enorm.weight"),
            near_one(rng, &[HIDDEN], norm_std)?,
        );
        weights.insert(
            format!("{p}.hnorm.weight"),
            near_one(rng, &[HIDDEN], norm_std)?,
        );
        weights.insert(
            format!("{p}.eh_proj.weight"),
            rand_tensor(rng, &[HIDDEN, 2 * HIDDEN], weight_std)?,
        );
        weights.insert(
            format!("{p}.shared_head.norm.weight"),
            near_one(rng, &[HIDDEN], norm_std)?,
        );
        weights.insert(
            format!("{p}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN], norm_std)?,
        );
        weights.insert(
            format!("{p}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN], norm_std)?,
        );
        insert_mla_weights(rng, weights, &p, mla)?;
        insert_packed_moe_weights(rng, weights, &p, moe)?;
        insert_dsa_indexer_weights(rng, weights, &p, indexer)?;
    }
    Ok(())
}

pub(crate) fn build_tiny_glm5_next(with_mtp: bool) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;

    let text_config = glm5_next_text_config(VOCAB, MAX_POS, with_mtp);
    let config = serde_json::json!({
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next",
        "tie_word_embeddings": false,
        "text_config": text_config,
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;

    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED);
    let mut weights = HashMap::new();
    insert_glm5_next_text_weights(rng, &mut weights, VOCAB, WEIGHT_STD, 0.1, with_mtp)?;
    inference_tensor::safetensors::save(&weights, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

async fn convert_to_gguf(dir: &Path) -> anyhow::Result<tempfile::TempDir> {
    convert_hf_to_gguf_tempdir(dir, CONVERTED_GGUF, "default")
}

#[tokio::test]
async fn glm5_next_tiny_matches_official_transformers_f32() -> anyhow::Result<()> {
    let dir = build_tiny_glm5_next(false)?;
    let (py_prefill, py_decode): (Vec<Vec<f32>>, Vec<f32>) =
        transformers_golden("glm5_next", || {
            run_transformers_reference(
                "glm5_next",
                &serde_json::json!({
                    "ckpt_dir": dir.path().to_string_lossy(),
                    "prompt": SPARSE_PROMPT,
                }),
            )
        })?;

    let model = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let req = PromptLogitsRequest {
        reference: None,
        record_from: None,
        decode_from: None,
        model: None,
        prompt: PromptInput::Tokens(SPARSE_PROMPT.to_vec()),
        output: inference::LogitsOutput::Logits,
        audio: Vec::new(),
    };
    let res = model.prompt_logits(req).await?;
    let logits = res
        .logits
        .ok_or_else(|| anyhow::anyhow!("missing raw logits in response"))?;
    anyhow::ensure!(
        logits.len() == py_prefill.len() * VOCAB,
        "prefill len mismatch: {} vs {}",
        logits.len(),
        py_prefill.len() * VOCAB
    );
    let mut max_diff = 0.0f32;
    for (pos, py_row) in py_prefill.iter().enumerate() {
        let rs_row = &logits[pos * VOCAB..(pos + 1) * VOCAB];
        for (v, (&r, &p)) in rs_row.iter().zip(py_row).enumerate() {
            let d = (r - p).abs();
            if d > max_diff {
                max_diff = d;
            }
            anyhow::ensure!(
                d < PARITY_TOL,
                "prefill pos={pos} vocab={v}: rust={r} py={p} diff={d} (tol {PARITY_TOL})"
            );
        }
    }

    let next_tok = py_prefill[py_prefill.len() - 1]
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap();
    let mut ext = SPARSE_PROMPT.to_vec();
    ext.push(next_tok);
    let ext_req = PromptLogitsRequest {
        reference: None,
        record_from: None,
        decode_from: None,
        model: None,
        prompt: PromptInput::Tokens(ext),
        output: inference::LogitsOutput::Logits,
        audio: Vec::new(),
    };
    let ext_res = model.prompt_logits(ext_req).await?;
    let ext_logits = ext_res
        .logits
        .ok_or_else(|| anyhow::anyhow!("missing decode raw logits"))?;
    let last_row = &ext_logits[SPARSE_PROMPT.len() * VOCAB..(SPARSE_PROMPT.len() + 1) * VOCAB];
    for (v, (&r, &p)) in last_row.iter().zip(&py_decode).enumerate() {
        let d = (r - p).abs();
        if d > max_diff {
            max_diff = d;
        }
        anyhow::ensure!(
            d < PARITY_TOL,
            "decode vocab={v}: rust={r} py={p} diff={d} (tol {PARITY_TOL})"
        );
    }
    eprintln!("glm5_next_tiny F32 parity max_diff={max_diff:.3e}");
    Ok(())
}

#[tokio::test]
async fn glm5_next_tiny_cpu_sparse_and_gguf_roundtrip() -> anyhow::Result<()> {
    let dir = build_tiny_glm5_next(false)?;
    let gguf_dir = convert_to_gguf(dir.path()).await?;

    let non_paged = TextModelBuilder::new(dir.path().to_string_lossy())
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

    let hf_lp = prompt_logprobs(&non_paged, &SPARSE_PROMPT).await?;
    let gguf_lp = prompt_logprobs(&gguf, &SPARSE_PROMPT).await?;
    assert_logprobs_close("cpu gguf sparse prefill", &hf_lp, &gguf_lp, LOGPROB_TOL)?;

    let hf_dec = greedy_decode(&non_paged, &CROSSING_PROMPT, 8).await?;
    let gguf_dec = greedy_decode(&gguf, &CROSSING_PROMPT, 8).await?;
    assert_decode_close("cpu gguf crossing decode", &hf_dec, &gguf_dec, LOGPROB_TOL)?;
    Ok(())
}

#[tokio::test]
async fn glm5_next_tiny_mtp_selects_keys_through_its_indexer() -> anyhow::Result<()> {
    let device = cfg!(feature = "cuda").then_some("cuda:0");
    if device.is_some() && inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_glm5_next(true)?;
    let mtp = format!("model.language_model.layers.{LAYERS}");
    check_mtp_indexer(dir.path(), &mtp, device, &CROSSING_PROMPT).await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn glm5_next_tiny_mtp_selects_keys_through_its_indexer_on_metal() -> anyhow::Result<()> {
    let dir = build_tiny_glm5_next(true)?;
    let mtp = format!("model.language_model.layers.{LAYERS}");
    check_mtp_indexer(dir.path(), &mtp, Some("metal:0"), &CROSSING_PROMPT).await
}

// CUDA builds have no PagedAttention on the CPU, which MTP requires.
#[cfg(not(all(feature = "cuda", target_family = "unix")))]
async fn mtp_hf_and_gguf_on(device: &str) -> anyhow::Result<()> {
    let dir = build_tiny_glm5_next(true)?;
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
    let plain_dec = greedy_decode(&hf_plain, &CROSSING_PROMPT, 8).await?;
    let mtp_dec = greedy_decode(&hf_mtp, &CROSSING_PROMPT, 8).await?;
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
    let gguf_plain_dec = greedy_decode(&gguf_plain, &CROSSING_PROMPT, 8).await?;
    let gguf_mtp_dec = greedy_decode(&gguf_mtp, &CROSSING_PROMPT, 8).await?;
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
async fn glm5_next_tiny_mtp_cpu_hf_and_gguf() -> anyhow::Result<()> {
    mtp_hf_and_gguf_on("cpu").await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn glm5_next_tiny_mtp_metal_hf_and_gguf() -> anyhow::Result<()> {
    mtp_hf_and_gguf_on("metal:0").await
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn glm5_next_tiny_cuda_paged_and_mtp_matches_cpu() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_glm5_next(true)?;
    let gguf_dir = convert_to_gguf(dir.path()).await?;

    let cpu = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let cuda_plain = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let cuda_mtp = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(MTP_N_PREDICT))
        .build()
        .await?;

    let cpu_lp = prompt_logprobs(&cpu, &SPARSE_PROMPT).await?;
    let cuda_lp = prompt_logprobs(&cuda_plain, &SPARSE_PROMPT).await?;
    assert_logprobs_close("cuda paged sparse prefill", &cpu_lp, &cuda_lp, F16_KV_TOL)?;

    let cpu_dec = greedy_decode(&cpu, &CROSSING_PROMPT, 8).await?;
    let cuda_dec = greedy_decode(&cuda_plain, &CROSSING_PROMPT, 8).await?;
    let cuda_mtp_dec = greedy_decode(&cuda_mtp, &CROSSING_PROMPT, 8).await?;
    anyhow::ensure!(
        total_drafts(&cuda_mtp)? > 0,
        "CUDA HF MTP head never drafted"
    );
    assert_decode_close("cuda paged vs cpu", &cpu_dec, &cuda_dec, F16_KV_TOL)?;
    assert_decode_close("cuda mtp vs target", &cuda_dec, &cuda_mtp_dec, F16_KV_TOL)?;

    let gguf_mtp = GgufModelBuilder::new(gguf_dir.path().to_string_lossy(), vec![CONVERTED_GGUF])
        .with_tok_model_id(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(MTP_N_PREDICT))
        .build()
        .await?;
    let gguf_mtp_dec = greedy_decode(&gguf_mtp, &CROSSING_PROMPT, 8).await?;
    anyhow::ensure!(
        total_drafts(&gguf_mtp)? > 0,
        "CUDA GGUF MTP head never drafted"
    );
    assert_decode_close("cuda gguf mtp vs cpu", &cpu_dec, &gguf_mtp_dec, F16_KV_TOL)?;
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn glm5_next_tiny_vulkan_paged_and_mtp_matches_cpu() -> anyhow::Result<()> {
    if inference_tensor::Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let dir = build_tiny_glm5_next(true)?;
    let cpu = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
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

    let cpu_lp = prompt_logprobs(&cpu, &SPARSE_PROMPT).await?;
    let vk_lp = prompt_logprobs(&vk_plain, &SPARSE_PROMPT).await?;
    assert_logprobs_close(
        "vulkan paged sparse prefill",
        &cpu_lp,
        &vk_lp,
        VULKAN_LOGPROB_TOL,
    )?;

    let cpu_dec = greedy_decode(&cpu, &CROSSING_PROMPT, 8).await?;
    let vk_dec = greedy_decode(&vk_plain, &CROSSING_PROMPT, 8).await?;
    let vk_mtp_dec = greedy_decode(&vk_mtp, &CROSSING_PROMPT, 8).await?;
    anyhow::ensure!(
        total_drafts(&vk_mtp)? > 0,
        "Vulkan HF MTP head never drafted"
    );
    assert_decode_close("vulkan paged vs cpu", &cpu_dec, &vk_dec, VULKAN_LOGPROB_TOL)?;
    assert_decode_close(
        "vulkan mtp vs target",
        &vk_dec,
        &vk_mtp_dec,
        VULKAN_LOGPROB_TOL,
    )?;
    Ok(())
}

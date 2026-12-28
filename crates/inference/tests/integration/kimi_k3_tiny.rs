//! Tiny random-weight Kimi-K3 (`KimiK3ForConditionalGeneration` text model) end-to-end tests:
//! hybrid KDA (`gate_lower_bound = -5.0`, full-rank `g_proj`) + nope-MLA (sigmoid output gate
//! `g_proj`), cross-layer residual attention (`attn_res_block_size = 2`), latent MoE
//! (`routed_expert_hidden_size < hidden_size` with `routed_expert_norm`), `situ` activation,
//! nested `text_config` + `language_model.` prefix (ignoring `vision_tower.*` / `mm_projector.*`),
//! HF-to-`kimi-k3` GGUF round-trip, CUDA paged, and Vulkan paged.

use std::collections::HashMap;
use std::path::Path;

#[cfg(any(feature = "cuda", feature = "vulkan"))]
use inference::{GgufModelBuilder, ModelDType, PagedAttentionMetaBuilder, TextModelBuilder};
use inference_tensor::{Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::{
    assert_decode_close, assert_logprobs_close, convert_hf_to_gguf, greedy_decode, load_hf_cpu,
    max_abs_diff, near_one as near_one_std, prompt_logprobs, rand_tensor,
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
const CONVERTED_GGUF: &str = "kimi_k3_tiny.gguf";

const VOCAB: usize = 266;
const HIDDEN: usize = 128;
const LATENT_HIDDEN: usize = 64;
const FFN: usize = 96;
const LAYERS: usize = 5;
// One-based MLA layer indices (layers 0, 1, 3 are KDA; layers 2, 4 are MLA).
const FULL_ATTN_LAYERS: [usize; 2] = [3, 5];
// Head width 64 exercises the CUDA and Vulkan KDA kernels.
const KDA_HEADS: usize = 2;
const KDA_HEAD_DIM: usize = 64;
const KDA_WIDTH: usize = KDA_HEADS * KDA_HEAD_DIM;
const CONV: usize = 4;
const MLA_HEADS: usize = 2;
const Q_LORA: usize = 64;
// Latent 512 + rope 64 exercises the CUDA MLA paged-latent decode kernel.
const KV_LORA: usize = 512;
const NOPE: usize = 16;
const ROPE: usize = 64;
const V_HEAD: usize = 16;
const EXPERTS: usize = 6;
const TOP_K_EXPERTS: usize = 2;
const MOE_FFN: usize = 32;
const ATTN_RES_BLOCK_SIZE: usize = 2;
const SITU_BETA: f64 = 4.0;
const SITU_LINEAR_BETA: f64 = 25.0;
const GATE_LOWER_BOUND: f64 = -5.0;

const WEIGHT_STD: f32 = 0.1;
const WEIGHT_SEED: u64 = 0x4B33_71A1;
const LOGPROB_TOL: f32 = 5e-3;
#[cfg(feature = "cuda")]
const CUDA_LOGPROB_TOL: f32 = 5e-3;
#[cfg(feature = "vulkan")]
const VULKAN_LOGPROB_TOL: f32 = 2e-2;

fn near_one(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    near_one_std(rng, shape, 0.1)
}

fn make_prompt(len: usize, stride: usize, bias: usize) -> Vec<u32> {
    (0..len)
        .map(|i| (((i * stride + bias) % (VOCAB - 2)) + 2) as u32)
        .collect()
}

pub(crate) fn build_tiny_kimi_k3(
    attn_res_block_size: usize,
    gate_lower_bound: Option<f64>,
) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;

    let mut linear_attn = serde_json::json!({
        "full_attn_layers": FULL_ATTN_LAYERS,
        "head_dim": KDA_HEAD_DIM,
        "num_heads": KDA_HEADS,
        "short_conv_kernel_size": CONV,
    });
    if let Some(lb) = gate_lower_bound {
        linear_attn["gate_lower_bound"] = serde_json::json!(lb);
    }

    let config = serde_json::json!({
        "architectures": ["KimiK3ForConditionalGeneration"],
        "model_type": "kimi_k3",
        "text_config": {
            "model_type": "kimi_linear",
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": FFN,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": MLA_HEADS,
            "num_key_value_heads": MLA_HEADS,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": false,
            "q_lora_rank": Q_LORA,
            "kv_lora_rank": KV_LORA,
            "qk_nope_head_dim": NOPE,
            "qk_rope_head_dim": ROPE,
            "v_head_dim": V_HEAD,
            "mla_use_nope": true,
            "num_experts": EXPERTS,
            "num_experts_per_token": TOP_K_EXPERTS,
            "moe_intermediate_size": MOE_FFN,
            "num_shared_experts": 1,
            "first_k_dense_replace": 1,
            "moe_layer_freq": 1,
            "moe_renormalize": true,
            "moe_router_activation_func": "sigmoid",
            "routed_scaling_factor": 1.5,
            "num_expert_group": 1,
            "topk_group": 1,
            "routed_expert_hidden_size": LATENT_HIDDEN,
            "attn_res_block_size": attn_res_block_size,
            "hidden_act": "situ",
            "activation_situ_beta": SITU_BETA,
            "activation_situ_linear_beta": SITU_LINEAR_BETA,
            "model_max_length": 512,
            "linear_attn_config": linear_attn,
        }
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())?;

    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED);
    let mut weights = HashMap::from([
        (
            "language_model.model.embed_tokens.weight".to_string(),
            rand_tensor(rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
        ),
        (
            "language_model.model.norm.weight".to_string(),
            near_one(rng, &[HIDDEN])?,
        ),
        (
            "language_model.lm_head.weight".to_string(),
            rand_tensor(rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
        ),
        // Dummy vision tensors to verify both the text loader and GGUF converter ignore them.
        (
            "vision_tower.patch_embed.proj.weight".to_string(),
            rand_tensor(rng, &[4, 3, 2, 2], WEIGHT_STD)?,
        ),
        (
            "mm_projector.linear.weight".to_string(),
            rand_tensor(rng, &[HIDDEN, 4], WEIGHT_STD)?,
        ),
    ]);

    if attn_res_block_size > 0 {
        weights.insert(
            "language_model.model.output_attn_res_norm.weight".to_string(),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            "language_model.model.output_attn_res_proj.weight".to_string(),
            rand_tensor(rng, &[1, HIDDEN], 0.25)?,
        );
    }

    for layer in 0..LAYERS {
        let l = format!("language_model.model.layers.{layer}");
        weights.insert(
            format!("{l}.input_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        weights.insert(
            format!("{l}.post_attention_layernorm.weight"),
            near_one(rng, &[HIDDEN])?,
        );
        if attn_res_block_size > 0 {
            for res_prefix in ["self_attention_res", "mlp_res"] {
                weights.insert(
                    format!("{l}.{res_prefix}_norm.weight"),
                    near_one(rng, &[HIDDEN])?,
                );
                weights.insert(
                    format!("{l}.{res_prefix}_proj.weight"),
                    rand_tensor(rng, &[1, HIDDEN], 0.25)?,
                );
            }
        }

        let a = format!("{l}.self_attn");
        if FULL_ATTN_LAYERS.contains(&(layer + 1)) {
            weights.insert(
                format!("{a}.q_a_proj.weight"),
                rand_tensor(rng, &[Q_LORA, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{a}.q_a_layernorm.weight"),
                near_one(rng, &[Q_LORA])?,
            );
            weights.insert(
                format!("{a}.q_b_proj.weight"),
                rand_tensor(rng, &[MLA_HEADS * (NOPE + ROPE), Q_LORA], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{a}.kv_a_proj_with_mqa.weight"),
                rand_tensor(rng, &[KV_LORA + ROPE, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{a}.kv_a_layernorm.weight"),
                near_one(rng, &[KV_LORA])?,
            );
            weights.insert(
                format!("{a}.kv_b_proj.weight"),
                rand_tensor(rng, &[MLA_HEADS * (NOPE + V_HEAD), KV_LORA], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{a}.g_proj.weight"),
                rand_tensor(rng, &[MLA_HEADS * V_HEAD, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{a}.o_proj.weight"),
                rand_tensor(rng, &[HIDDEN, MLA_HEADS * V_HEAD], WEIGHT_STD)?,
            );
        } else {
            for proj in ["q_proj", "k_proj", "v_proj", "g_proj"] {
                weights.insert(
                    format!("{a}.{proj}.weight"),
                    rand_tensor(rng, &[KDA_WIDTH, HIDDEN], WEIGHT_STD)?,
                );
            }
            for conv in ["q_conv1d", "k_conv1d", "v_conv1d"] {
                weights.insert(
                    format!("{a}.{conv}.weight"),
                    rand_tensor(rng, &[KDA_WIDTH, 1, CONV], WEIGHT_STD)?,
                );
            }
            weights.insert(
                format!("{a}.f_a_proj.weight"),
                rand_tensor(rng, &[KDA_HEAD_DIM, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{a}.f_b_proj.weight"),
                rand_tensor(rng, &[KDA_WIDTH, KDA_HEAD_DIM], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{a}.b_proj.weight"),
                rand_tensor(rng, &[KDA_HEADS, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{a}.dt_bias"),
                rand_tensor(rng, &[KDA_WIDTH], WEIGHT_STD)?,
            );
            weights.insert(format!("{a}.A_log"), rand_tensor(rng, &[KDA_HEADS], 0.3)?);
            weights.insert(
                format!("{a}.o_norm.weight"),
                near_one(rng, &[KDA_HEAD_DIM])?,
            );
            weights.insert(
                format!("{a}.o_proj.weight"),
                rand_tensor(rng, &[HIDDEN, KDA_WIDTH], WEIGHT_STD)?,
            );
        }

        if layer == 0 {
            weights.insert(
                format!("{l}.mlp.gate_proj.weight"),
                rand_tensor(rng, &[FFN, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{l}.mlp.up_proj.weight"),
                rand_tensor(rng, &[FFN, HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{l}.mlp.down_proj.weight"),
                rand_tensor(rng, &[HIDDEN, FFN], WEIGHT_STD)?,
            );
            continue;
        }

        let m = format!("{l}.block_sparse_moe");
        weights.insert(
            format!("{m}.gate.weight"),
            rand_tensor(rng, &[EXPERTS, HIDDEN], 0.5)?,
        );
        weights.insert(
            format!("{m}.gate.e_score_correction_bias"),
            rand_tensor(rng, &[EXPERTS], 0.2)?,
        );
        weights.insert(
            format!("{m}.routed_expert_down_proj.weight"),
            rand_tensor(rng, &[LATENT_HIDDEN, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{m}.routed_expert_norm.weight"),
            near_one(rng, &[LATENT_HIDDEN])?,
        );
        weights.insert(
            format!("{m}.routed_expert_up_proj.weight"),
            rand_tensor(rng, &[HIDDEN, LATENT_HIDDEN], WEIGHT_STD)?,
        );
        for e in 0..EXPERTS {
            let ep = format!("{m}.experts.{e}");
            weights.insert(
                format!("{ep}.w1.weight"),
                rand_tensor(rng, &[MOE_FFN, LATENT_HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{ep}.w3.weight"),
                rand_tensor(rng, &[MOE_FFN, LATENT_HIDDEN], WEIGHT_STD)?,
            );
            weights.insert(
                format!("{ep}.w2.weight"),
                rand_tensor(rng, &[LATENT_HIDDEN, MOE_FFN], WEIGHT_STD)?,
            );
        }
        weights.insert(
            format!("{m}.shared_experts.gate_proj.weight"),
            rand_tensor(rng, &[MOE_FFN, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{m}.shared_experts.up_proj.weight"),
            rand_tensor(rng, &[MOE_FFN, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{m}.shared_experts.down_proj.weight"),
            rand_tensor(rng, &[HIDDEN, MOE_FFN], WEIGHT_STD)?,
        );
    }

    inference_tensor::safetensors::save(&weights, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

fn convert_to_gguf(hf_dir: &Path, gguf_dir: &Path) -> anyhow::Result<()> {
    convert_hf_to_gguf(hf_dir, &gguf_dir.join(CONVERTED_GGUF), "kimi-k2")
}

async fn load_gguf_cpu(
    gguf_dir: &Path,
    tok_dir: &Path,
    paged: bool,
) -> anyhow::Result<inference::Model> {
    crate::tiny_harness::load_gguf_cpu(gguf_dir, CONVERTED_GGUF, tok_dir, paged).await
}

#[tokio::test]
async fn kimi_k3_tiny_cpu_and_gguf_roundtrip() -> anyhow::Result<()> {
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let full_dir = build_tiny_kimi_k3(ATTN_RES_BLOCK_SIZE, Some(GATE_LOWER_BOUND))?;
    let no_res_dir = build_tiny_kimi_k3(0, Some(GATE_LOWER_BOUND))?;
    let no_lb_dir = build_tiny_kimi_k3(ATTN_RES_BLOCK_SIZE, None)?;
    let gguf_dir = tempfile::tempdir()?;
    convert_to_gguf(full_dir.path(), gguf_dir.path())?;

    let cpu_non_paged = load_hf_cpu(full_dir.path(), false).await?;
    let cpu_paged = load_hf_cpu(full_dir.path(), true).await?;
    let cpu_no_res = load_hf_cpu(no_res_dir.path(), false).await?;
    let cpu_no_lb = load_hf_cpu(no_lb_dir.path(), false).await?;
    let gguf_non_paged = load_gguf_cpu(gguf_dir.path(), full_dir.path(), false).await?;
    let gguf_paged = load_gguf_cpu(gguf_dir.path(), full_dir.path(), true).await?;

    let prompt = make_prompt(24, 7, 3);
    let np_lp = prompt_logprobs(&cpu_non_paged, &prompt).await?;
    let pg_lp = prompt_logprobs(&cpu_paged, &prompt).await?;
    let no_res_lp = prompt_logprobs(&cpu_no_res, &prompt).await?;
    let no_lb_lp = prompt_logprobs(&cpu_no_lb, &prompt).await?;
    let gn_lp = prompt_logprobs(&gguf_non_paged, &prompt).await?;
    let gp_lp = prompt_logprobs(&gguf_paged, &prompt).await?;

    assert!(
        max_abs_diff(&np_lp, &no_res_lp) > 1e-2,
        "cross-layer residual attention did not affect logprobs"
    );
    assert!(
        max_abs_diff(&np_lp, &no_lb_lp) > 1e-3,
        "KDA gate_lower_bound did not affect logprobs"
    );
    assert_logprobs_close("CPU paged vs non-paged", &np_lp, &pg_lp, LOGPROB_TOL)?;
    assert_logprobs_close("GGUF non-paged vs HF", &np_lp, &gn_lp, LOGPROB_TOL)?;
    assert_logprobs_close("GGUF paged vs HF paged", &pg_lp, &gp_lp, LOGPROB_TOL)?;

    let np_dec = greedy_decode(&cpu_non_paged, &prompt, 6).await?;
    let pg_dec = greedy_decode(&cpu_paged, &prompt, 6).await?;
    let gn_dec = greedy_decode(&gguf_non_paged, &prompt, 6).await?;
    let gp_dec = greedy_decode(&gguf_paged, &prompt, 6).await?;

    assert_decode_close("CPU paged decode", &np_dec, &pg_dec, LOGPROB_TOL)?;
    assert_decode_close("GGUF non-paged decode", &np_dec, &gn_dec, LOGPROB_TOL)?;
    assert_decode_close("GGUF paged decode", &pg_dec, &gp_dec, LOGPROB_TOL)?;

    // Self-consistency: prefill scoring over prompt + decoded tokens must match decode logprobs.
    let mut extended = prompt.clone();
    extended.extend(np_dec.iter().map(|&(tok, _)| tok));
    let full_lp = prompt_logprobs(&cpu_non_paged, &extended).await?;
    let decode_tail = &full_lp[prompt.len() - 1..prompt.len() - 1 + np_dec.len()];
    let dec_only: Vec<f32> = np_dec.iter().map(|&(_, lp)| lp).collect();
    assert_logprobs_close(
        "decode vs prefill self-consistency",
        decode_tail,
        &dec_only,
        1e-3,
    )?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn kimi_k3_tiny_cuda_paged_matches_cpu() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        eprintln!("SKIP kimi_k3_tiny_cuda_paged_matches_cpu: no CUDA device");
        return Ok(());
    }
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let dir = build_tiny_kimi_k3(ATTN_RES_BLOCK_SIZE, Some(GATE_LOWER_BOUND))?;
    let gguf_dir = tempfile::tempdir()?;
    convert_to_gguf(dir.path(), gguf_dir.path())?;

    let cpu = load_hf_cpu(dir.path(), false).await?;
    let cuda_hf = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let cuda_gguf = GgufModelBuilder::new(
        gguf_dir.path().to_string_lossy(),
        vec![CONVERTED_GGUF.to_string()],
    )
    .with_tok_model_id(dir.path().to_string_lossy())
    .with_dtype(ModelDType::F32)
    .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
    .build()
    .await?;

    let prompt = make_prompt(24, 7, 3);
    let c_lp = prompt_logprobs(&cpu, &prompt).await?;
    let c_dec = greedy_decode(&cpu, &prompt, 6).await?;
    for (label, model) in [("CUDA HF", &cuda_hf), ("CUDA GGUF", &cuda_gguf)] {
        let g_lp = prompt_logprobs(model, &prompt).await?;
        let g_dec = greedy_decode(model, &prompt, 6).await?;
        assert_logprobs_close(label, &c_lp, &g_lp, CUDA_LOGPROB_TOL)?;
        assert_decode_close(label, &c_dec, &g_dec, CUDA_LOGPROB_TOL)?;
    }
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn kimi_k3_tiny_vulkan_paged_matches_cpu() -> anyhow::Result<()> {
    if Device::new_vulkan(0).is_err() {
        eprintln!("SKIP kimi_k3_tiny_vulkan_paged_matches_cpu: no Vulkan device");
        return Ok(());
    }
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let dir = build_tiny_kimi_k3(ATTN_RES_BLOCK_SIZE, Some(GATE_LOWER_BOUND))?;
    let gguf_dir = tempfile::tempdir()?;
    convert_to_gguf(dir.path(), gguf_dir.path())?;

    let cpu = load_hf_cpu(dir.path(), false).await?;
    let vk_hf = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let vk_gguf = GgufModelBuilder::new(
        gguf_dir.path().to_string_lossy(),
        vec![CONVERTED_GGUF.to_string()],
    )
    .with_tok_model_id(dir.path().to_string_lossy())
    .with_dtype(ModelDType::F32)
    .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
    .build()
    .await?;

    let prompt = make_prompt(24, 7, 3);
    let c_lp = prompt_logprobs(&cpu, &prompt).await?;
    let c_dec = greedy_decode(&cpu, &prompt, 6).await?;
    for (label, model) in [("Vulkan HF", &vk_hf), ("Vulkan GGUF", &vk_gguf)] {
        let v_lp = prompt_logprobs(model, &prompt).await?;
        let v_dec = greedy_decode(model, &prompt, 6).await?;
        assert_logprobs_close(label, &c_lp, &v_lp, VULKAN_LOGPROB_TOL)?;
        assert_decode_close(label, &c_dec, &v_dec, VULKAN_LOGPROB_TOL)?;
    }
    Ok(())
}

const MXFP4_BLOCK: usize = 32;
const FP4_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];
const MXFP4_LOGPROB_TOL: f32 = 5e-2;

fn random_mxfp4_pair(
    rng: &mut StdRng,
    out_dim: usize,
    in_dim: usize,
) -> anyhow::Result<(Tensor, Tensor, Tensor)> {
    assert_eq!(in_dim % MXFP4_BLOCK, 0);
    let mut packed = Vec::with_capacity(out_dim * in_dim / 2);
    let mut scales = Vec::with_capacity(out_dim * in_dim / MXFP4_BLOCK);
    let mut dequant = Vec::with_capacity(out_dim * in_dim);
    let mut seed = rand::RngCore::next_u64(rng);
    let mut next_u8 = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as u8
    };
    for _row in 0..out_dim {
        for _blk in 0..(in_dim / MXFP4_BLOCK) {
            let scale_byte = 119u8 + (next_u8() % 4);
            let scale = f32::from_bits(u32::from(scale_byte) << 23);
            scales.push(scale_byte);
            for _ in 0..(MXFP4_BLOCK / 2) {
                let lo = next_u8() & 0x0f;
                let hi = next_u8() & 0x0f;
                packed.push(lo | (hi << 4));
                dequant.push(FP4_LUT[lo as usize] * scale);
                dequant.push(FP4_LUT[hi as usize] * scale);
            }
        }
    }
    Ok((
        Tensor::from_vec(packed, (out_dim, in_dim / 2), &Device::Cpu)?,
        Tensor::from_vec(scales, (out_dim, in_dim / MXFP4_BLOCK), &Device::Cpu)?,
        Tensor::from_vec(dequant, (out_dim, in_dim), &Device::Cpu)?,
    ))
}

/// Builds a compressed-tensors `mxfp4-pack-quantized` Kimi-K3 HF checkpoint (matching the real
/// checkpoint's `ignore` list and unquantized `gate`/`routed_expert_*_proj` fallback) plus a
/// paired F32 reference checkpoint with the exact same experts manually dequantized.
fn build_tiny_kimi_k3_mxfp4_pair() -> anyhow::Result<(tempfile::TempDir, tempfile::TempDir)> {
    let base_dir = build_tiny_kimi_k3(ATTN_RES_BLOCK_SIZE, Some(GATE_LOWER_BOUND))?;
    let mxfp4_dir = tempfile::tempdir()?;
    let ref_dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), mxfp4_dir.path().join(file))?;
        std::fs::copy(format!("{FIXTURE}/{file}"), ref_dir.path().join(file))?;
    }
    std::fs::copy(TOKENIZER, mxfp4_dir.path().join("tokenizer.json"))?;
    std::fs::copy(TOKENIZER, ref_dir.path().join("tokenizer.json"))?;

    let mut cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(
        base_dir.path().join("config.json"),
    )?)?;
    std::fs::write(ref_dir.path().join("config.json"), cfg.to_string())?;
    cfg["text_config"]["quantization_config"] = serde_json::json!({
        "quant_method": "compressed-tensors",
        "format": "mxfp4-pack-quantized",
        "config_groups": {
            "group_0": {
                "format": "mxfp4-pack-quantized",
                "targets": ["Linear"],
                "input_activations": null,
                "output_activations": null,
                "weights": {
                    "type": "float",
                    "num_bits": 4,
                    "strategy": "group",
                    "group_size": 32,
                    "symmetric": true,
                    "dynamic": false,
                    "scale_dtype": "torch.uint8",
                    "actorder": null,
                    "zp_dtype": null
                }
            }
        },
        "ignore": [
            "re:.*self_attn.*",
            "re:.*shared_experts.*",
            "re:.*mlp\\.(gate|up|gate_up|down)_proj.*",
            "re:.*lm_head.*",
            "re:.*vision_tower.*",
            "re:.*mm_projector.*"
        ]
    });
    std::fs::write(mxfp4_dir.path().join("config.json"), cfg.to_string())?;

    let base_weights = inference_tensor::safetensors::load(
        base_dir.path().join("model.safetensors"),
        &Device::Cpu,
    )?;
    let mut mxfp4_weights = HashMap::new();
    let mut ref_weights = HashMap::new();
    let rng = &mut StdRng::seed_from_u64(0x4B33_F4F4);

    let mut entries: Vec<_> = base_weights.into_iter().collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, tensor) in entries {
        let is_expert = name.contains(".block_sparse_moe.experts.") && name.ends_with(".weight");
        if !is_expert {
            ref_weights.insert(name.clone(), tensor.clone());
            mxfp4_weights.insert(name, tensor);
            continue;
        }
        let (out_dim, in_dim) = tensor.dims2()?;
        let stem = name.strip_suffix(".weight").expect("checked suffix");
        let (packed, scales, dequant) = random_mxfp4_pair(rng, out_dim, in_dim)?;
        mxfp4_weights.insert(format!("{stem}.weight_packed"), packed);
        mxfp4_weights.insert(format!("{stem}.weight_scale"), scales);
        ref_weights.insert(name, dequant);
    }

    inference_tensor::safetensors::save(
        &mxfp4_weights,
        mxfp4_dir.path().join("model.safetensors"),
    )?;
    inference_tensor::safetensors::save(&ref_weights, ref_dir.path().join("model.safetensors"))?;
    Ok((mxfp4_dir, ref_dir))
}

#[tokio::test]
async fn kimi_k3_tiny_compressed_tensors_mxfp4_cpu() -> anyhow::Result<()> {
    unsafe { std::env::set_var(inference_tensor::quantized::CPU_EXACT_ENV, "1") };
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let (mxfp4_dir, ref_dir) = build_tiny_kimi_k3_mxfp4_pair()?;
    let reference = load_hf_cpu(ref_dir.path(), false).await?;
    let mxfp4 = load_hf_cpu(mxfp4_dir.path(), false).await?;
    let prompt = make_prompt(16, 7, 3);
    let ref_lp = prompt_logprobs(&reference, &prompt).await?;
    let mxfp4_lp = prompt_logprobs(&mxfp4, &prompt).await?;
    eprintln!(
        "kimi_k3 mxfp4 CPU max_abs_diff = {:.3e}",
        max_abs_diff(&ref_lp, &mxfp4_lp)
    );
    assert_logprobs_close(
        "MXFP4 CPU vs dequantized F32",
        &ref_lp,
        &mxfp4_lp,
        MXFP4_LOGPROB_TOL,
    )?;
    let dec = greedy_decode(&mxfp4, &prompt, 4).await?;
    assert_eq!(dec.len(), 4);
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn kimi_k3_tiny_compressed_tensors_mxfp4_cuda_paged() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        eprintln!("SKIP kimi_k3_tiny_compressed_tensors_mxfp4_cuda_paged: no CUDA device");
        return Ok(());
    }
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let (mxfp4_dir, ref_dir) = build_tiny_kimi_k3_mxfp4_pair()?;
    let reference = load_hf_cpu(ref_dir.path(), false).await?;
    let cuda_mxfp4 = TextModelBuilder::new(mxfp4_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let prompt = make_prompt(16, 7, 3);
    let ref_lp = prompt_logprobs(&reference, &prompt).await?;
    let cuda_lp = prompt_logprobs(&cuda_mxfp4, &prompt).await?;
    eprintln!(
        "kimi_k3 mxfp4 CUDA max_abs_diff = {:.3e}",
        max_abs_diff(&ref_lp, &cuda_lp)
    );
    assert_logprobs_close(
        "MXFP4 CUDA paged vs dequantized F32",
        &ref_lp,
        &cuda_lp,
        MXFP4_LOGPROB_TOL,
    )?;
    let dec = greedy_decode(&cuda_mxfp4, &prompt, 4).await?;
    assert_eq!(dec.len(), 4);
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn kimi_k3_tiny_compressed_tensors_mxfp4_vulkan_paged() -> anyhow::Result<()> {
    unsafe { std::env::set_var(inference_tensor::quantized::CPU_EXACT_ENV, "1") };
    if Device::new_vulkan(0).is_err() {
        eprintln!("SKIP kimi_k3_tiny_compressed_tensors_mxfp4_vulkan_paged: no Vulkan device");
        return Ok(());
    }
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let (mxfp4_dir, ref_dir) = build_tiny_kimi_k3_mxfp4_pair()?;
    let reference = load_hf_cpu(ref_dir.path(), false).await?;
    let vk_mxfp4 = TextModelBuilder::new(mxfp4_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let prompt = make_prompt(16, 7, 3);
    let ref_lp = prompt_logprobs(&reference, &prompt).await?;
    let vk_lp = prompt_logprobs(&vk_mxfp4, &prompt).await?;
    eprintln!(
        "kimi_k3 mxfp4 Vulkan max_abs_diff = {:.3e}",
        max_abs_diff(&ref_lp, &vk_lp)
    );
    assert_logprobs_close(
        "MXFP4 Vulkan paged vs dequantized F32",
        &ref_lp,
        &vk_lp,
        MXFP4_LOGPROB_TOL,
    )?;
    let dec = greedy_decode(&vk_mxfp4, &prompt, 4).await?;
    assert_eq!(dec.len(), 4);
    Ok(())
}

// Kimi-K3.1: Kimi-K3 with DSA lightning indexer (no rotary) on the full-attention MLA layers.
fn build_tiny_kimi_k31(seed: u64) -> anyhow::Result<tempfile::TempDir> {
    const IDX_HEADS: usize = 4;
    const IDX_DIM: usize = 32;
    const IDX_TOPK: usize = 6;

    let dir = build_tiny_kimi_k3(ATTN_RES_BLOCK_SIZE, Some(GATE_LOWER_BOUND))?;
    let cfg_path = dir.path().join("config.json");
    let mut cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path)?)?;
    cfg["architectures"] = serde_json::json!(["KimiK31ForConditionalGeneration"]);
    cfg["model_type"] = serde_json::json!("kimi_k31");
    cfg["text_config"]["dsa_config"] = serde_json::json!({
        "dsa_layers": FULL_ATTN_LAYERS,
        "index_num_heads": IDX_HEADS,
        "index_head_dim": IDX_DIM,
        "index_topk": IDX_TOPK,
        "index_norm_eps": 1e-5,
    });
    std::fs::write(&cfg_path, serde_json::to_string_pretty(&cfg)?)?;

    let weights_path = dir.path().join("model.safetensors");
    let mut weights = inference_tensor::safetensors::load(&weights_path, &Device::Cpu)?;
    let rng = &mut StdRng::seed_from_u64(seed);
    for &layer_1 in &FULL_ATTN_LAYERS {
        let layer = layer_1 - 1;
        let idx = format!("language_model.model.layers.{layer}.self_attn.indexer");
        weights.insert(
            format!("{idx}.wq_b.weight"),
            rand_tensor(rng, &[IDX_HEADS * IDX_DIM, Q_LORA], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{idx}.wk.weight"),
            rand_tensor(rng, &[IDX_DIM, HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(format!("{idx}.k_norm.weight"), near_one(rng, &[IDX_DIM])?);
        weights.insert(
            format!("{idx}.k_norm.bias"),
            rand_tensor(rng, &[IDX_DIM], 0.05)?,
        );
        weights.insert(
            format!("{idx}.weights_proj.weight"),
            rand_tensor(rng, &[IDX_HEADS, HIDDEN], WEIGHT_STD)?,
        );
    }
    inference_tensor::safetensors::save(&weights, &weights_path)?;
    Ok(dir)
}

#[tokio::test]
async fn kimi_k31_tiny_dsa_hf_and_gguf_match() -> anyhow::Result<()> {
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let dir = build_tiny_kimi_k31(WEIGHT_SEED + 31)?;
    let gguf_dir = tempfile::tempdir()?;
    let gguf_path = gguf_dir.path().join("kimi_k31_tiny.gguf");
    convert_hf_to_gguf(dir.path(), &gguf_path, "kimi-k2")?;

    let archive = inference_quant::GgufArchive::open([&gguf_path])?;
    assert_eq!(
        archive
            .metadata_value("general.architecture")
            .and_then(|v| v.to_string().ok())
            .map(String::as_str),
        Some("kimi-k31")
    );

    let hf = load_hf_cpu(dir.path(), false).await?;
    let gguf = inference::GgufModelBuilder::new(
        gguf_dir.path().to_string_lossy(),
        vec!["kimi_k31_tiny.gguf".to_string()],
    )
    .with_tok_model_id(dir.path().to_string_lossy())
    .with_force_cpu()
    .build()
    .await?;

    // Prompt length 16 > index_topk (6) so sparse top-k selection fires on prefill and decode.
    let prompt = make_prompt(16, 7, 3);
    let hf_lp = prompt_logprobs(&hf, &prompt).await?;
    let gguf_lp = prompt_logprobs(&gguf, &prompt).await?;
    assert_logprobs_close("kimi_k31 gguf vs hf prompt", &hf_lp, &gguf_lp, LOGPROB_TOL)?;
    let hf_dec = greedy_decode(&hf, &prompt, 4).await?;
    let gguf_dec = greedy_decode(&gguf, &prompt, 4).await?;
    assert_decode_close(
        "kimi_k31 gguf vs hf decode",
        &hf_dec,
        &gguf_dec,
        LOGPROB_TOL,
    )?;

    #[cfg(feature = "cuda")]
    if Device::new_cuda(0).is_ok() {
        let cuda = TextModelBuilder::new(dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
            .build()
            .await?;
        let cuda_lp = prompt_logprobs(&cuda, &prompt).await?;
        assert_logprobs_close(
            "kimi_k31 cuda paged vs hf prompt",
            &hf_lp,
            &cuda_lp,
            CUDA_LOGPROB_TOL,
        )?;
        let cuda_dec = greedy_decode(&cuda, &prompt, 4).await?;
        assert_decode_close(
            "kimi_k31 cuda paged vs hf decode",
            &hf_dec,
            &cuda_dec,
            CUDA_LOGPROB_TOL,
        )?;
    }
    Ok(())
}

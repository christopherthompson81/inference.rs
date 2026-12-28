//! Tiny synthetic tests for Xing 4.0 (`Xing4_0ForCausalLM` / `xing4_0`):
//! DeepSeek-style MLA + MoE (leading dense layer + routed MoE + shared expert),
//! 4-stream manifold-constrained hyper-connections (`attn_hc`, `ffn_hc`, clamped `comb`,
//! un-transposed `comb @ residual`, mean head collapse), YaRN `rope_type: "rope"`,
//! NextN MTP layer, and CUDA paged parity.

use std::collections::HashMap;

#[cfg(feature = "cuda")]
use inference::{MemoryGpuConfig, PagedCacheType};
use inference::{ModelDType, PagedAttentionMetaBuilder, TextModelBuilder};
#[cfg(feature = "cuda")]
use inference_tensor::Device;
use inference_tensor::{DType, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::{assert_max_diff, greedy_decode, rand_tensor};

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

const VOCAB: usize = 266;
const HIDDEN: usize = 64;
const INTER: usize = 96;
const MOE_INTER: usize = 48;
const LAYERS: usize = 2;
const FIRST_K_DENSE: usize = 1;
const HEADS: usize = 4;
const Q_LORA: usize = 32;
const KV_LORA: usize = 32;
const QK_NOPE: usize = 16;
const QK_ROPE: usize = 16;
const V_HEAD: usize = 16;
const EXPERTS: usize = 4;
const EXPERTS_PER_TOK: usize = 2;
const SHARED_EXPERTS: usize = 1;
const HC_MULT: usize = 4;
const HC_SINKHORN_ITERS: usize = 20;
const HC_EPS: f64 = 1e-6;
const MAX_POS: usize = 512;
const RMS_EPS: f64 = 1e-6;
const ROPE_THETA: f64 = 10_000.0;

const WEIGHT_STD: f32 = 0.08;
const WEIGHT_SEED: u64 = 0x5869_6E67;
const MAX_LEN: usize = 4;
const PROMPT_IDS: [u32; 8] = [1, 11, 42, 57, 9, 101, 203, 4];
const F16_LOGIT_TOL: f32 = 2e-2;
const BF16_LOGIT_TOL: f32 = 1e-1;
#[cfg(feature = "cuda")]
const CUDA_PARITY_TOL: f32 = 5e-3;
#[cfg(feature = "cuda")]
const CUDA_LOGPROB_TOL: f32 = 1e-2;

fn ones_plus_noise(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    let noise = rand_tensor(rng, shape, 0.05)?;
    Ok((noise + 1.0)?)
}

fn insert_mla_layer(
    tensors: &mut HashMap<String, Tensor>,
    rng: &mut StdRng,
    p: &str,
) -> anyhow::Result<()> {
    let q_head = QK_NOPE + QK_ROPE;
    tensors.insert(
        format!("{p}.input_layernorm.weight"),
        ones_plus_noise(rng, &[HIDDEN])?,
    );
    tensors.insert(
        format!("{p}.self_attn.q_a_proj.weight"),
        rand_tensor(rng, &[Q_LORA, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{p}.self_attn.q_a_layernorm.weight"),
        ones_plus_noise(rng, &[Q_LORA])?,
    );
    tensors.insert(
        format!("{p}.self_attn.q_b_proj.weight"),
        rand_tensor(rng, &[HEADS * q_head, Q_LORA], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
        rand_tensor(rng, &[KV_LORA + QK_ROPE, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{p}.self_attn.kv_a_layernorm.weight"),
        ones_plus_noise(rng, &[KV_LORA])?,
    );
    tensors.insert(
        format!("{p}.self_attn.kv_b_proj.weight"),
        rand_tensor(rng, &[HEADS * (QK_NOPE + V_HEAD), KV_LORA], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{p}.self_attn.o_proj.weight"),
        rand_tensor(rng, &[HIDDEN, HEADS * V_HEAD], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{p}.post_attention_layernorm.weight"),
        ones_plus_noise(rng, &[HIDDEN])?,
    );
    Ok(())
}

fn insert_moe_mlp(
    tensors: &mut HashMap<String, Tensor>,
    rng: &mut StdRng,
    p: &str,
) -> anyhow::Result<()> {
    tensors.insert(
        format!("{p}.mlp.gate.weight"),
        rand_tensor(rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{p}.mlp.gate.e_score_correction_bias"),
        rand_tensor(rng, &[EXPERTS], 0.02)?,
    );
    for e in 0..EXPERTS {
        tensors.insert(
            format!("{p}.mlp.experts.{e}.gate_proj.weight"),
            rand_tensor(rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.experts.{e}.up_proj.weight"),
            rand_tensor(rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.experts.{e}.down_proj.weight"),
            rand_tensor(rng, &[HIDDEN, MOE_INTER], WEIGHT_STD)?,
        );
    }
    let sh_inter = MOE_INTER * SHARED_EXPERTS;
    tensors.insert(
        format!("{p}.mlp.shared_experts.gate_proj.weight"),
        rand_tensor(rng, &[sh_inter, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{p}.mlp.shared_experts.up_proj.weight"),
        rand_tensor(rng, &[sh_inter, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{p}.mlp.shared_experts.down_proj.weight"),
        rand_tensor(rng, &[HIDDEN, sh_inter], WEIGHT_STD)?,
    );
    Ok(())
}

fn build_tiny_xing4_0(seed: u64, with_mtp: bool) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;

    let config = serde_json::json!({
        "architectures": ["Xing4_0ForCausalLM"],
        "model_type": "xing4_0",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTER,
        "moe_intermediate_size": MOE_INTER,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "n_shared_experts": SHARED_EXPERTS,
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": EXPERTS_PER_TOK,
        "routed_scaling_factor": 2.5,
        "topk_method": "noaux_tc",
        "scoring_func": "sigmoid",
        "norm_topk_prob": true,
        "first_k_dense_replace": FIRST_K_DENSE,
        "moe_layer_freq": 1,
        "hidden_act": "silu",
        "max_position_embeddings": MAX_POS,
        "original_max_position_embeddings": 256,
        "rms_norm_eps": RMS_EPS,
        "tie_word_embeddings": false,
        "rope_theta": ROPE_THETA,
        "rope_scaling": {
            "rope_type": "rope",
            "factor": 2.0,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0
        },
        "attention_bias": false,
        "q_lora_rank": Q_LORA,
        "kv_lora_rank": KV_LORA,
        "qk_nope_head_dim": QK_NOPE,
        "qk_rope_head_dim": QK_ROPE,
        "v_head_dim": V_HEAD,
        "hc_mult": HC_MULT,
        "hc_sinkhorn_iters": HC_SINKHORN_ITERS,
        "hc_eps": HC_EPS,
        "num_nextn_predict_layers": usize::from(with_mtp)
    });
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&config)?,
    )?;

    let mut rng = StdRng::seed_from_u64(seed);
    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    let hc_dim = HC_MULT * HIDDEN;
    let hc_mix_dim = (2 + HC_MULT) * HC_MULT;

    tensors.insert(
        "model.embed_tokens.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "model.norm.weight".into(),
        ones_plus_noise(&mut rng, &[HIDDEN])?,
    );
    tensors.insert(
        "lm_head.weight".into(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );

    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        insert_mla_layer(&mut tensors, &mut rng, &p)?;

        for hc in ["attn_hc", "ffn_hc"] {
            tensors.insert(
                format!("{p}.{hc}.hc_fn"),
                rand_tensor(&mut rng, &[hc_mix_dim, hc_dim], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.{hc}.hc_base"),
                rand_tensor(&mut rng, &[hc_mix_dim], 0.05)?,
            );
            tensors.insert(
                format!("{p}.{hc}.hc_scale"),
                Tensor::full(0.1f32, (3,), &inference_tensor::Device::Cpu)?.to_dtype(DType::F32)?,
            );
        }

        if i < FIRST_K_DENSE {
            tensors.insert(
                format!("{p}.mlp.gate_proj.weight"),
                rand_tensor(&mut rng, &[INTER, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.mlp.up_proj.weight"),
                rand_tensor(&mut rng, &[INTER, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.mlp.down_proj.weight"),
                rand_tensor(&mut rng, &[HIDDEN, INTER], WEIGHT_STD)?,
            );
        } else {
            insert_moe_mlp(&mut tensors, &mut rng, &p)?;
        }
    }

    if with_mtp {
        let p = format!("model.layers.{LAYERS}");
        tensors.insert(
            format!("{p}.enorm.weight"),
            ones_plus_noise(&mut rng, &[HIDDEN])?,
        );
        tensors.insert(
            format!("{p}.hnorm.weight"),
            ones_plus_noise(&mut rng, &[HIDDEN])?,
        );
        tensors.insert(
            format!("{p}.eh_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, 2 * HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.shared_head.norm.weight"),
            ones_plus_noise(&mut rng, &[HIDDEN])?,
        );
        insert_mla_layer(&mut tensors, &mut rng, &p)?;
        insert_moe_mlp(&mut tensors, &mut rng, &p)?;
    }

    inference_tensor::safetensors::save(&tensors, dir.path().join("model.safetensors"))?;
    Ok(dir)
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
async fn xing4_0_hf_prefill_decode_across_dtypes() -> anyhow::Result<()> {
    let dir = build_tiny_xing4_0(WEIGHT_SEED, false)?;

    let f32_model = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let f16_model = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F16)
        .with_force_cpu()
        .build()
        .await?;
    let bf16_model = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_force_cpu()
        .build()
        .await?;

    let f32_logits = last_token_logits(&f32_model, &PROMPT_IDS).await?;
    let f16_logits = last_token_logits(&f16_model, &PROMPT_IDS).await?;
    let bf16_logits = last_token_logits(&bf16_model, &PROMPT_IDS).await?;
    assert_max_diff(
        "xing4_0 CPU F32 vs F16 prefill",
        &f32_logits,
        &f16_logits,
        F16_LOGIT_TOL,
    )?;
    assert_max_diff(
        "xing4_0 CPU F32 vs BF16 prefill",
        &f32_logits,
        &bf16_logits,
        BF16_LOGIT_TOL,
    )?;

    let f32_dec = greedy_decode(&f32_model, &PROMPT_IDS, MAX_LEN).await?;
    let f16_dec = greedy_decode(&f16_model, &PROMPT_IDS, MAX_LEN).await?;
    assert_greedy_close("xing4_0 F32 vs F16 decode", &f32_dec, &f16_dec, 5e-2)?;
    Ok(())
}

#[cfg(not(all(feature = "cuda", target_family = "unix")))]
#[tokio::test]
async fn xing4_0_mtp_matches_target_on_cpu() -> anyhow::Result<()> {
    let dir = build_tiny_xing4_0(WEIGHT_SEED + 1, true)?;

    let plain = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let mtp = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(1))
        .build()
        .await?;

    let plain_dec = greedy_decode(&plain, &PROMPT_IDS, MAX_LEN).await?;
    let mtp_dec = greedy_decode(&mtp, &PROMPT_IDS, MAX_LEN).await?;
    assert_greedy_close("xing4_0 CPU MTP vs target", &plain_dec, &mtp_dec, 5e-3)?;
    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn xing4_0_cuda_paged_and_mtp_parity() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        eprintln!("skipping: no CUDA device");
        return Ok(());
    }
    let dir = build_tiny_xing4_0(WEIGHT_SEED + 2, true)?;

    let cpu_model = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let paged = || -> anyhow::Result<_> {
        Ok(PagedAttentionMetaBuilder::default()
            .with_block_size(32)
            .with_gpu_memory(MemoryGpuConfig::ContextSize(256))
            .with_paged_cache_type(PagedCacheType::Auto)
            .build()?)
    };
    let cuda_plain = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(paged()?)
        .build()
        .await?;
    let cuda_mtp = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(paged()?)
        .with_builtin_mtp(Some(1))
        .build()
        .await?;

    let cpu_logits = last_token_logits(&cpu_model, &PROMPT_IDS).await?;
    let cuda_logits = last_token_logits(&cuda_plain, &PROMPT_IDS).await?;
    assert_max_diff(
        "xing4_0 CPU vs CUDA paged prefill",
        &cpu_logits,
        &cuda_logits,
        CUDA_PARITY_TOL,
    )?;

    let cpu_dec = greedy_decode(&cpu_model, &PROMPT_IDS, MAX_LEN).await?;
    let cuda_dec = greedy_decode(&cuda_plain, &PROMPT_IDS, MAX_LEN).await?;
    let mtp_dec = greedy_decode(&cuda_mtp, &PROMPT_IDS, MAX_LEN).await?;
    assert_greedy_close(
        "xing4_0 CPU vs CUDA paged decode",
        &cpu_dec,
        &cuda_dec,
        CUDA_LOGPROB_TOL,
    )?;
    assert_greedy_close(
        "xing4_0 CUDA MTP vs target",
        &cuda_dec,
        &mtp_dec,
        CUDA_LOGPROB_TOL,
    )?;
    Ok(())
}

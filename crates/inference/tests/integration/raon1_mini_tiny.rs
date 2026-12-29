//! Tiny synthetic tests for Raon-1 mini (`Raon1MiniForCausalLM` / `raon1`):
//! hybrid RDA (KDA with separate write gate `rda_w_proj`) + gated NoPE MLA,
//! 4-stream Helmert-chart hyper-connections (`self_attn_raon_mhc` / `mlp_raon_mhc`),
//! SiTU-GLU dense + MoE feed-forward, MXFP8 expert weights, and CUDA paged parity.

use std::collections::HashMap;

#[cfg(feature = "cuda")]
use inference::{MemoryGpuConfig, PagedAttentionMetaBuilder, PagedCacheType};
use inference::{ModelDType, RequestBuilder, TextMessageRole, TextMessages, TextModelBuilder};
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

#[cfg(feature = "cuda")]
use crate::tiny_harness::assert_max_diff;
use crate::tiny_harness::{last_token_logits, rand_tensor};

#[macro_use]
#[path = "../support/concurrent_cases.rs"]
mod concurrent_cases;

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
const INTER: usize = 64;
const MOE_INTER: usize = 32;
const LAYERS: usize = 2;
const HEADS: usize = 2;
const RDA_HEAD_DIM: usize = 64;
const RDA_DECAY_RANK: usize = 16;
const CONV_KERNEL: usize = 4;
const Q_LORA: usize = 32;
const KV_LORA: usize = 32;
const QK_NOPE: usize = 16;
const QK_ROPE: usize = 16;
const V_HEAD: usize = 16;
const EXPERTS: usize = 4;
const EXPERTS_PER_TOK: usize = 2;
const SHARED_EXPERTS: usize = 1;
const HC_STREAMS: usize = 4;
const WEIGHT_STD: f32 = 0.06;
const WEIGHT_SEED: u64 = 0x5261_6F6E;
const PROMPT_IDS: [u32; 6] = [1, 11, 42, 57, 9, 101];
#[cfg(feature = "cuda")]
const CUDA_PARITY_TOL: f32 = 1e-2;

fn ones_plus_noise(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    Ok((rand_tensor(rng, shape, 0.05)? + 1.0)?)
}

fn insert_raon_mhc(
    tensors: &mut HashMap<String, Tensor>,
    rng: &mut StdRng,
    p: &str,
) -> anyhow::Result<()> {
    let flat = HC_STREAMS * HIDDEN;
    let nm2 = (HC_STREAMS - 1) * (HC_STREAMS - 1);
    tensors.insert(
        format!("{p}.phi_pre"),
        rand_tensor(rng, &[HC_STREAMS, flat], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{p}.phi_post"),
        rand_tensor(rng, &[HC_STREAMS, flat], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{p}.res.phi_z"),
        rand_tensor(rng, &[nm2, flat], WEIGHT_STD)?,
    );
    tensors.insert(format!("{p}.b_pre"), rand_tensor(rng, &[HC_STREAMS], 0.1)?);
    tensors.insert(format!("{p}.b_post"), rand_tensor(rng, &[HC_STREAMS], 0.1)?);
    tensors.insert(format!("{p}.res.b_z"), rand_tensor(rng, &[nm2], 0.1)?);
    tensors.insert(format!("{p}.alpha_pre"), Tensor::new(0.2f32, &Device::Cpu)?);
    tensors.insert(
        format!("{p}.alpha_post"),
        Tensor::new(0.2f32, &Device::Cpu)?,
    );
    tensors.insert(
        format!("{p}.res.alpha_z"),
        Tensor::new(0.2f32, &Device::Cpu)?,
    );
    tensors.insert(format!("{p}.res.eta"), Tensor::new(-1.0f32, &Device::Cpu)?);
    Ok(())
}

fn build_tiny_raon1_mini(seed: u64, mxfp8: bool) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut tensors: HashMap<String, Tensor> = HashMap::new();

    tensors.insert(
        "model.embed_tokens.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "model.norm.weight".to_string(),
        ones_plus_noise(&mut rng, &[HIDDEN])?,
    );
    tensors.insert(
        "lm_head.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );

    let rda_w = HEADS * RDA_HEAD_DIM;
    for il in 0..LAYERS {
        let p = format!("model.layers.{il}");
        tensors.insert(
            format!("{p}.input_layernorm.weight"),
            ones_plus_noise(&mut rng, &[HIDDEN])?,
        );
        tensors.insert(
            format!("{p}.post_attention_layernorm.weight"),
            ones_plus_noise(&mut rng, &[HIDDEN])?,
        );
        insert_raon_mhc(&mut tensors, &mut rng, &format!("{p}.self_attn_raon_mhc"))?;
        insert_raon_mhc(&mut tensors, &mut rng, &format!("{p}.mlp_raon_mhc"))?;

        if il == 0 {
            // RDA layer
            for name in ["q_proj", "k_proj", "v_proj", "g_proj"] {
                tensors.insert(
                    format!("{p}.self_attn.{name}.weight"),
                    rand_tensor(&mut rng, &[rda_w, HIDDEN], WEIGHT_STD)?,
                );
            }
            for name in ["q_conv1d", "k_conv1d", "v_conv1d"] {
                tensors.insert(
                    format!("{p}.self_attn.{name}.weight"),
                    rand_tensor(&mut rng, &[rda_w, 1, CONV_KERNEL], WEIGHT_STD)?,
                );
            }
            tensors.insert(
                format!("{p}.self_attn.f_a_proj.weight"),
                rand_tensor(&mut rng, &[RDA_DECAY_RANK, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.self_attn.f_b_proj.weight"),
                rand_tensor(&mut rng, &[rda_w, RDA_DECAY_RANK], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.self_attn.b_proj.weight"),
                rand_tensor(&mut rng, &[HEADS, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.self_attn.rda_w_proj.weight"),
                rand_tensor(&mut rng, &[HEADS, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.self_attn.A_log"),
                rand_tensor(&mut rng, &[HEADS], 0.1)?,
            );
            tensors.insert(
                format!("{p}.self_attn.dt_bias"),
                rand_tensor(&mut rng, &[rda_w], 0.1)?,
            );
            tensors.insert(
                format!("{p}.self_attn.o_norm.weight"),
                ones_plus_noise(&mut rng, &[RDA_HEAD_DIM])?,
            );
            tensors.insert(
                format!("{p}.self_attn.o_proj.weight"),
                rand_tensor(&mut rng, &[HIDDEN, rda_w], WEIGHT_STD)?,
            );
            // Dense SiTU-GLU MLP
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
            // Gated NoPE MLA layer
            let q_head = QK_NOPE + QK_ROPE;
            tensors.insert(
                format!("{p}.self_attn.q_a_proj.weight"),
                rand_tensor(&mut rng, &[Q_LORA, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.self_attn.q_a_layernorm.weight"),
                ones_plus_noise(&mut rng, &[Q_LORA])?,
            );
            tensors.insert(
                format!("{p}.self_attn.q_b_proj.weight"),
                rand_tensor(&mut rng, &[HEADS * q_head, Q_LORA], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
                rand_tensor(&mut rng, &[KV_LORA + QK_ROPE, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.self_attn.kv_a_layernorm.weight"),
                ones_plus_noise(&mut rng, &[KV_LORA])?,
            );
            tensors.insert(
                format!("{p}.self_attn.kv_b_proj.weight"),
                rand_tensor(&mut rng, &[HEADS * (QK_NOPE + V_HEAD), KV_LORA], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.self_attn.g_proj.weight"),
                rand_tensor(&mut rng, &[HEADS * V_HEAD, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.self_attn.o_proj.weight"),
                rand_tensor(&mut rng, &[HIDDEN, HEADS * V_HEAD], WEIGHT_STD)?,
            );

            // MoE SiTU-GLU
            tensors.insert(
                format!("{p}.moe.gate.weight"),
                rand_tensor(&mut rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.moe.gate.e_score_correction_bias"),
                rand_tensor(&mut rng, &[EXPERTS], 0.05)?,
            );
            tensors.insert(
                format!("{p}.moe.shared_experts.gate_proj.weight"),
                rand_tensor(&mut rng, &[MOE_INTER * SHARED_EXPERTS, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.moe.shared_experts.up_proj.weight"),
                rand_tensor(&mut rng, &[MOE_INTER * SHARED_EXPERTS, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.moe.shared_experts.down_proj.weight"),
                rand_tensor(&mut rng, &[HIDDEN, MOE_INTER * SHARED_EXPERTS], WEIGHT_STD)?,
            );
            for e in 0..EXPERTS {
                for (proj, rows, cols) in [
                    ("gate_proj", MOE_INTER, HIDDEN),
                    ("up_proj", MOE_INTER, HIDDEN),
                    ("down_proj", HIDDEN, MOE_INTER),
                ] {
                    let w = rand_tensor(&mut rng, &[rows, cols], WEIGHT_STD)?;
                    if mxfp8 {
                        let w_fp8 = w.to_dtype(DType::F8E4M3)?;
                        // E8M0 scale = 127 => 2^0 = 1.0
                        let scale = Tensor::full(127u8, (rows, cols / 32), &Device::Cpu)?;
                        tensors.insert(format!("{p}.moe.experts.{e}.{proj}.weight"), w_fp8);
                        tensors.insert(
                            format!("{p}.moe.experts.{e}.{proj}.weight_scale_inv"),
                            scale,
                        );
                    } else {
                        tensors.insert(format!("{p}.moe.experts.{e}.{proj}.weight"), w);
                    }
                }
            }
        }
    }

    let mut config = serde_json::json!({
        "architectures": ["Raon1MiniForCausalLM"],
        "model_type": "raon1_mini",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTER,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "head_dim": RDA_HEAD_DIM,
        "rms_norm_eps": 1e-5,
        "mla_latent_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "max_position_embeddings": 512,
        "hidden_act": "situ",
        "activation_situ_beta": 4.0,
        "activation_situ_linear_beta": 25.0,
        "first_k_dense_replace": 1,
        "moe_layer_freq": 1
    });
    let extra = serde_json::json!({
        "num_experts": EXPERTS,
        "num_experts_per_token": EXPERTS_PER_TOK,
        "moe_intermediate_size": MOE_INTER,
        "num_shared_experts": SHARED_EXPERTS,
        "moe_router_activation_func": "sigmoid",
        "moe_renormalize": true,
        "routed_scaling_factor": 1.0,
        "q_lora_rank": Q_LORA,
        "kv_lora_rank": KV_LORA,
        "qk_nope_head_dim": QK_NOPE,
        "qk_rope_head_dim": QK_ROPE,
        "v_head_dim": V_HEAD,
        "mla_use_nope": true,
        "mla_use_output_gate": true,
        "rda_decay_rank": RDA_DECAY_RANK,
        "raon_mhc_streams": HC_STREAMS,
        "rda_config": {
            "num_heads": HEADS,
            "head_dim": RDA_HEAD_DIM,
            "conv_kernel_size": CONV_KERNEL,
            "full_rank_gate": true,
            "gate_lower_bound": -5.0,
            "mla_layers": [2],
            "rda_layers": [1]
        }
    });
    config
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    if mxfp8 {
        config["quantization_config"] = serde_json::json!({
            "quant_method": "mxfp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [1, 32],
            "ignored_layers": [
                "lm_head",
                "model.layers.*.self_attn*",
                "model.layers.*.mlp*",
                "model.layers.*.moe.gate*",
                "model.layers.*.moe.shared_experts*",
                "model.layers.*.moe.experts$"
            ],
            "dequantize": false
        });
    }
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    inference_tensor::safetensors::save(&tensors, dir.path().join("model.safetensors"))?;
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    Ok(dir)
}

async fn raon1_mini_cpu_forward_and_generate() -> anyhow::Result<()> {
    let dir = build_tiny_raon1_mini(WEIGHT_SEED, false)?;
    let model = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_force_cpu()
        .with_dtype(ModelDType::F32)
        .build()
        .await?;

    let logits = last_token_logits(&model, &PROMPT_IDS, VOCAB).await?;
    assert_eq!(logits.len(), VOCAB);
    assert!(logits.iter().all(|v| v.is_finite()));

    let messages = TextMessages::new().add_message(TextMessageRole::User, "Hello");
    let req = RequestBuilder::from(messages).set_sampler_max_len(4);
    let response = model.send_chat_request(req).await?;
    assert!(!response.choices.is_empty());
    Ok(())
}

async fn raon1_mini_mxfp8_loads_and_runs() -> anyhow::Result<()> {
    let dir = build_tiny_raon1_mini(WEIGHT_SEED + 1, true)?;
    let model = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_force_cpu()
        .with_dtype(ModelDType::F32)
        .build()
        .await?;

    let logits = last_token_logits(&model, &PROMPT_IDS, VOCAB).await?;
    assert_eq!(logits.len(), VOCAB);
    assert!(logits.iter().all(|v| v.is_finite()));
    Ok(())
}

#[cfg(feature = "cuda")]
async fn raon1_mini_cuda_matches_cpu() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        eprintln!("skipping: no CUDA device");
        return Ok(());
    }
    let dir = build_tiny_raon1_mini(WEIGHT_SEED + 2, false)?;
    let cpu_model = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_force_cpu()
        .with_dtype(ModelDType::F32)
        .build()
        .await?;
    let cpu_logits = last_token_logits(&cpu_model, &PROMPT_IDS, VOCAB).await?;

    let paged = PagedAttentionMetaBuilder::default()
        .with_block_size(32)
        .with_gpu_memory(MemoryGpuConfig::ContextSize(256))
        .with_paged_cache_type(PagedCacheType::Auto)
        .build()?;
    let gpu_model = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(paged)
        .build()
        .await?;
    let gpu_logits = last_token_logits(&gpu_model, &PROMPT_IDS, VOCAB).await?;

    assert_max_diff(
        "raon1_mini CPU vs CUDA paged prefill",
        &cpu_logits,
        &gpu_logits,
        CUDA_PARITY_TOL,
    )?;
    Ok(())
}

concurrent_cases!(
    concurrent_cases,
    [
        raon1_mini_cpu_forward_and_generate: 0,
        raon1_mini_mxfp8_loads_and_runs: 0,
    ]
);

#[cfg(feature = "cuda")]
#[tokio::test]
async fn raon1_mini_cuda_parity() -> anyhow::Result<()> {
    raon1_mini_cuda_matches_cpu().await
}

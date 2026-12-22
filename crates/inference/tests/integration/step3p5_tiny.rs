//! Tiny random-weight StepFun Step 3.5 (`Step3p5ForCausalLM`): verifies hybrid full/sliding
//! attention with per-layer head counts, `rope_theta`, and `partial_rotary_factors`; head-wise
//! sigmoid attention gate (`self_attn.g_proj`); zero-centered Q/K RMSNorm; and sigmoid MoE with
//! expert selection bias, shared expert, and per-layer SwiGLU clamps.

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_other::loaders::Step3p5Loader;
use inference_models_other::step3p5::{Step3p5Config, Step3p5Model};
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::loaders::{DeviceMappedModelLoader, NormalLoaderType};
use inference_nn::model::{ModelForwardContext, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::rand_tensor;

const LAYERS: usize = 2; // layer 0: full + dense, layer 1: sliding + MoE
const VOCAB: usize = 128;
const HIDDEN: usize = 32;
const INTERMEDIATE: usize = 64;
const FULL_HEADS: usize = 2;
const SLIDING_HEADS: usize = 4;
const KV_GROUPS: usize = 2;
const HEAD_DIM: usize = 16;
const EXPERTS: usize = 4;
const MOE_INTER: usize = 32;
const WEIGHT_SEED: u64 = 0x57E9_3500;
const WEIGHT_STD: f32 = 0.06;

fn step3p5_config_json() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["Step3p5ForCausalLM"],
        "model_type": "step3p5",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": FULL_HEADS,
        "sliding_num_attention_heads": SLIDING_HEADS,
        "num_attention_groups": KV_GROUPS,
        "head_dim": HEAD_DIM,
        "sliding_window": 2,
        "layer_types": ["full_attention", "sliding_attention"],
        "partial_rotary_factors": [0.5, 1.0],
        "rope_theta": [100000.0, 10000.0],
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5,
        "zero_centered": true,
        "use_head_wise_attn_gate": true,
        "tie_word_embeddings": false,
        "moe_num_experts": EXPERTS,
        "moe_top_k": 2,
        "moe_intermediate_size": MOE_INTER,
        "moe_num_shared_experts": 1,
        "share_expert_dim": MOE_INTER,
        "moe_router_scaling_factor": 3.0,
        "norm_topk_prob": true,
        "first_k_dense_replace": 1,
        "swiglu_limits": 7.0,
        "swiglu_limits_shared": 10.0,
        "num_nextn_predict_layers": 3
    })
}

fn synthetic_vb(device: &Device) -> anyhow::Result<inference_quant::ShardedVarBuilder> {
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED);
    let mut tensors = HashMap::new();
    tensors.insert(
        "model.embed_tokens.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "model.norm.weight".to_string(),
        Tensor::zeros(HIDDEN, DType::F32, device)?,
    );
    tensors.insert(
        "lm_head.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );

    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        let n_heads = if l == 0 { FULL_HEADS } else { SLIDING_HEADS };
        let q_out = n_heads * HEAD_DIM;
        let kv_out = KV_GROUPS * HEAD_DIM;
        tensors.insert(
            format!("{p}.input_layernorm.weight"),
            Tensor::zeros(HIDDEN, DType::F32, device)?,
        );
        tensors.insert(
            format!("{p}.post_attention_layernorm.weight"),
            Tensor::zeros(HIDDEN, DType::F32, device)?,
        );
        let a = format!("{p}.self_attn");
        tensors.insert(
            format!("{a}.q_proj.weight"),
            rand_tensor(&mut rng, &[q_out, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.k_proj.weight"),
            rand_tensor(&mut rng, &[kv_out, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.v_proj.weight"),
            rand_tensor(&mut rng, &[kv_out, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.o_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, q_out], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.g_proj.weight"),
            rand_tensor(&mut rng, &[n_heads, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.q_norm.weight"),
            Tensor::zeros(HEAD_DIM, DType::F32, device)?,
        );
        tensors.insert(
            format!("{a}.k_norm.weight"),
            Tensor::zeros(HEAD_DIM, DType::F32, device)?,
        );

        if l == 0 {
            let m = format!("{p}.mlp");
            tensors.insert(
                format!("{m}.gate_proj.weight"),
                rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{m}.up_proj.weight"),
                rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{m}.down_proj.weight"),
                rand_tensor(&mut rng, &[HIDDEN, INTERMEDIATE], WEIGHT_STD)?,
            );
        } else {
            let m = format!("{p}.moe");
            tensors.insert(
                format!("{m}.gate.weight"),
                rand_tensor(&mut rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{m}.gate.e_score_correction_bias"),
                Tensor::zeros(EXPERTS, DType::F32, device)?,
            );
            for e in 0..EXPERTS {
                tensors.insert(
                    format!("{m}.experts.{e}.gate_proj.weight"),
                    rand_tensor(&mut rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
                );
                tensors.insert(
                    format!("{m}.experts.{e}.up_proj.weight"),
                    rand_tensor(&mut rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
                );
                tensors.insert(
                    format!("{m}.experts.{e}.down_proj.weight"),
                    rand_tensor(&mut rng, &[HIDDEN, MOE_INTER], WEIGHT_STD)?,
                );
            }
            tensors.insert(
                format!("{m}.share_expert.gate_proj.weight"),
                rand_tensor(&mut rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{m}.share_expert.up_proj.weight"),
                rand_tensor(&mut rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{m}.share_expert.down_proj.weight"),
                rand_tensor(&mut rng, &[HIDDEN, MOE_INTER], WEIGHT_STD)?,
            );
        }
    }
    Ok(inference_quant::ShardedSafeTensors::wrap(
        tensors,
        DType::F32,
        device.clone(),
    ))
}

#[test]
fn step3p5_forward_hybrid_heads_partial_rope_gate_and_clamped_moe() -> anyhow::Result<()> {
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("Step3p5ForCausalLM")?,
        NormalLoaderType::Step3p5
    );
    assert_eq!(
        NormalLoaderType::from_model_type("step3p5"),
        Some(NormalLoaderType::Step3p5)
    );

    let cfg_json = step3p5_config_json().to_string();
    let loader = Step3p5Loader;
    assert_eq!(loader.num_layers(&cfg_json)?, LAYERS);
    let layer_sizes = loader.layer_sizes_in_bytes(&cfg_json, DType::F32, 1.into(), None)?;
    assert_eq!(layer_sizes.len(), LAYERS);
    assert!(layer_sizes[1] > layer_sizes[0]);

    let cfg: Step3p5Config = serde_json::from_str(&cfg_json)?;
    assert_eq!(cfg.num_heads_for_layer(0), FULL_HEADS);
    assert_eq!(cfg.num_heads_for_layer(1), SLIDING_HEADS);
    assert!((cfg.partial_rotary_factor_for_layer(0) - 0.5).abs() < f64::EPSILON);
    assert!((cfg.partial_rotary_factor_for_layer(1) - 1.0).abs() < f64::EPSILON);
    assert_eq!(cfg.swiglu_limit_for_layer(1), Some(7.0));
    assert_eq!(cfg.swiglu_limit_shared_for_layer(1), Some(10.0));

    let device = Device::Cpu;
    let vb = synthetic_vb(&device)?;
    let metadata = NormalLoadingMetadata {
        paged_kv: None,
        mapper: Box::new(DummyDeviceMapper {
            nm_device: device.clone(),
        }),
        loading_isq: false,
        real_device: device.clone(),
        multi_progress: Arc::new(inference_nn::utils::progress::new_multi_progress()),
        matformer_slicing_config: None,
        rope_pairing: None,
    };
    let model = Step3p5Model::new(&cfg, vb, metadata, AttentionImplementation::Eager)?;
    let input_ids = Tensor::new(&[1u32, 2u32, 3u32, 4u32], &device)?.unsqueeze(0)?;
    let seqlen_offsets = [0usize];
    let context_lens = [(3usize, 1usize)];
    let position_ids = [0usize];
    let flash_params = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(
        &seqlen_offsets,
        &context_lens,
        &position_ids,
        None,
        &flash_params,
    );
    let logits = model.forward(&input_ids, &mut ctx)?;
    assert_eq!(logits.dims3()?, (1, 1, VOCAB));
    assert!(
        logits
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|v| v.is_finite())
    );
    Ok(())
}

//! Tiny random-weight Xiaomi MiMo V2 (`MiMoV2FlashForCausalLM` / `MiMoV2ForCausalLM`):
//! verifies hybrid full/sliding-window GQA per `hybrid_layer_pattern`, asymmetric head dims
//! (Q/K vs V), partial rotary, `attention_value_scale`, both split Q/K/V and fused `qkv_proj`,
//! learned per-head `attention_sinks` on SWA layers, and sigmoid `noaux_tc` MoE.

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_other::loaders::MimoV2Loader;
use inference_models_other::mimo_v2::{MimoV2Config, MimoV2Model};
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::loaders::{DeviceMappedModelLoader, NormalLoaderType};
use inference_nn::model::{ModelForwardContext, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::rand_tensor;

const LAYERS: usize = 2; // layer 0: full + dense, layer 1: SWA + sinks + MoE
const VOCAB: usize = 128;
const HIDDEN: usize = 32;
const INTERMEDIATE: usize = 64;
const Q_HEADS: usize = 4;
const FULL_KV_HEADS: usize = 2;
const SWA_KV_HEADS: usize = 4;
const QK_DIM: usize = 12;
const V_DIM: usize = 8;
const EXPERTS: usize = 4;
const WEIGHT_SEED: u64 = 0x4D49_4D4F;
const WEIGHT_STD: f32 = 0.06;

fn mimo_v2_config_json() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["MiMoV2ForCausalLM"],
        "model_type": "mimo_v2",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "moe_intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": Q_HEADS,
        "num_key_value_heads": FULL_KV_HEADS,
        "swa_num_attention_heads": Q_HEADS,
        "swa_num_key_value_heads": SWA_KV_HEADS,
        "head_dim": QK_DIM,
        "v_head_dim": V_DIM,
        "sliding_window_size": 2,
        "hybrid_layer_pattern": [0, 1],
        "partial_rotary_factor": 0.5,
        "rope_theta": 100000.0,
        "swa_rope_theta": 10000.0,
        "attention_value_scale": 0.707,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": 1,
        "n_shared_experts": 0,
        "routed_scaling_factor": 1.0,
        "norm_topk_prob": true,
        "num_nextn_predict_layers": 3
    })
}

fn synthetic_vb(
    device: &Device,
    fused_qkv: bool,
) -> anyhow::Result<inference_quant::ShardedVarBuilder> {
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED);
    let mut tensors = HashMap::new();
    tensors.insert(
        "model.embed_tokens.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "model.norm.weight".to_string(),
        Tensor::ones(HIDDEN, DType::F32, device)?,
    );
    tensors.insert(
        "lm_head.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );

    for l in 0..LAYERS {
        let is_swa = l == 1;
        let kv_heads = if is_swa { SWA_KV_HEADS } else { FULL_KV_HEADS };
        let p = format!("model.layers.{l}");
        tensors.insert(
            format!("{p}.input_layernorm.weight"),
            Tensor::ones(HIDDEN, DType::F32, device)?,
        );
        tensors.insert(
            format!("{p}.post_attention_layernorm.weight"),
            Tensor::ones(HIDDEN, DType::F32, device)?,
        );

        let a = format!("{p}.self_attn");
        let q_out = Q_HEADS * QK_DIM;
        let k_out = kv_heads * QK_DIM;
        let v_out = kv_heads * V_DIM;
        if fused_qkv {
            tensors.insert(
                format!("{a}.qkv_proj.weight"),
                rand_tensor(&mut rng, &[q_out + k_out + v_out, HIDDEN], WEIGHT_STD)?,
            );
        } else {
            tensors.insert(
                format!("{a}.q_proj.weight"),
                rand_tensor(&mut rng, &[q_out, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{a}.k_proj.weight"),
                rand_tensor(&mut rng, &[k_out, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{a}.v_proj.weight"),
                rand_tensor(&mut rng, &[v_out, HIDDEN], WEIGHT_STD)?,
            );
        }
        tensors.insert(
            format!("{a}.o_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, Q_HEADS * V_DIM], WEIGHT_STD)?,
        );
        if is_swa {
            tensors.insert(
                format!("{a}.attention_sinks"),
                Tensor::from_vec(vec![0.1f32, -0.2, 0.3, 0.0], Q_HEADS, device)?,
            );
        }

        let m = format!("{p}.mlp");
        if l == 0 {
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
            tensors.insert(
                format!("{m}.gate.weight"),
                rand_tensor(&mut rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{m}.gate.e_score_correction_bias"),
                Tensor::from_vec(vec![0.1f32, -0.05, 0.2, 0.0], EXPERTS, device)?,
            );
            for e in 0..EXPERTS {
                tensors.insert(
                    format!("{m}.experts.{e}.gate_proj.weight"),
                    rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
                );
                tensors.insert(
                    format!("{m}.experts.{e}.up_proj.weight"),
                    rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
                );
                tensors.insert(
                    format!("{m}.experts.{e}.down_proj.weight"),
                    rand_tensor(&mut rng, &[HIDDEN, INTERMEDIATE], WEIGHT_STD)?,
                );
            }
        }
    }

    Ok(inference_quant::ShardedSafeTensors::wrap(
        tensors,
        DType::F32,
        device.clone(),
    ))
}

#[test]
fn mimo_v2_tiny_forward_and_metadata() -> anyhow::Result<()> {
    for arch in ["MiMoV2ForCausalLM", "MiMoV2FlashForCausalLM"] {
        assert_eq!(
            NormalLoaderType::from_causal_lm_name(arch)?,
            NormalLoaderType::MimoV2
        );
    }

    let cfg_json = mimo_v2_config_json().to_string();
    let loader = MimoV2Loader;
    let sizes = loader.layer_sizes_in_bytes(&cfg_json, DType::F32, 1.into(), None)?;
    assert_eq!(sizes.len(), LAYERS);
    assert!(sizes[1] > sizes[0]);

    let cfg: MimoV2Config = serde_json::from_str(&cfg_json)?;
    assert!(!cfg.is_swa_layer(0));
    assert!(cfg.is_swa_layer(1));
    assert_eq!(cfg.num_kv_heads(0), FULL_KV_HEADS);
    assert_eq!(cfg.num_kv_heads(1), SWA_KV_HEADS);
    assert_eq!(cfg.rotary_dim_for_layer(0), 6);
    assert_eq!(cfg.window_for_layer(0), None);
    assert_eq!(cfg.window_for_layer(1), Some(2));
    assert_eq!(cfg.rope_theta_for_layer(0), 100000.0);
    assert_eq!(cfg.rope_theta_for_layer(1), 10000.0);

    let device = Device::Cpu;
    for fused_qkv in [false, true] {
        let vb = synthetic_vb(&device, fused_qkv)?;
        let model = MimoV2Model::new(
            &cfg,
            vb,
            NormalLoadingMetadata {
                paged_kv: None,
                mapper: Box::new(DummyDeviceMapper {
                    nm_device: device.clone(),
                }),
                loading_isq: false,
                real_device: device.clone(),
                multi_progress: Arc::new(inference_nn::utils::progress::new_multi_progress()),
                matformer_slicing_config: None,
                rope_pairing: None,
            },
            AttentionImplementation::Eager,
        )?;

        let input_ids = Tensor::from_slice(&[1u32, 5, 12, 7], (1, 4), &device)?;
        let seq_len = input_ids.dim(1)?;
        let seqlen_offsets = [0usize];
        let context_lens = [(seq_len - 1, 1)];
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
        let flat = logits.flatten_all()?.to_vec1::<f32>()?;
        assert!(flat.iter().all(|v| v.is_finite()));
    }
    Ok(())
}

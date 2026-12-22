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

#[test]
fn mimo_v2_mm_and_mtp_tiny_forward() -> anyhow::Result<()> {
    use inference_models_other::loaders::MimoV2MmLoader;
    use inference_models_other::mimo_v2::multimodal::{MimoV2MmConfig, MimoV2MmModel};
    use inference_nn::loaders::MultimodalLoaderType;

    for arch in [
        "MiMoV2VLForConditionalGeneration",
        "MiMoV2OmniForConditionalGeneration",
    ] {
        assert_eq!(
            MultimodalLoaderType::from_causal_lm_name(arch)?,
            MultimodalLoaderType::MimoV2Mm
        );
    }

    const IMAGE_TOK: u32 = 120;
    const AUDIO_TOK: u32 = 121;
    const V_HIDDEN: usize = 16;
    const V_INTER: usize = 32;
    const V_Q_HEADS: usize = 4;
    const V_KV_HEADS: usize = 2;
    const PATCH: usize = 2;
    const MERGE: usize = 2;
    const IMG_SIZE: usize = 4; // 2x2 patches -> 1x1 merged token
    const N_MELS: usize = 8;
    const A_DIM: usize = 16;
    const A_INTER: usize = 32;
    const A_HEADS: usize = 2;
    const RVQ_Q: usize = 2;
    const RVQ_CB: usize = 8;
    const RVQ_DIM: usize = 8;
    const A_FRAMES: usize = 4; // stride 2 -> 2 audio tokens

    let mut text_cfg = mimo_v2_config_json();
    // Leave undeclared in config to verify weight-based discovery.
    text_cfg["num_nextn_predict_layers"] = serde_json::json!(0);

    let mm_json = serde_json::json!({
        "architectures": ["MiMoV2OmniForConditionalGeneration"],
        "image_token_id": IMAGE_TOK,
        "audio_token_id": AUDIO_TOK,
        "vision_config": {
            "hidden_size": V_HIDDEN,
            "intermediate_size": V_INTER,
            "num_hidden_layers": 2,
            "num_attention_heads": V_Q_HEADS,
            "num_key_value_heads": V_KV_HEADS,
            "num_channels": 3,
            "patch_size": PATCH,
            "spatial_merge_size": MERGE,
            "window_size": 1,
            "window_modes": ["row", "col"],
            "layer_norm_eps": 1e-6
        },
        "audio_config": {
            "n_mels": N_MELS,
            "d_model": A_DIM,
            "intermediate_size": A_INTER,
            "num_hidden_layers": 2,
            "num_attention_heads": A_HEADS,
            "window_size": 1,
            "window_layer_indices": [1],
            "downsample_stride": 2,
            "rvq_num_quantizers": RVQ_Q,
            "rvq_codebook_size": RVQ_CB,
            "rvq_dim": RVQ_DIM,
            "layer_norm_eps": 1e-5
        },
        "text_config": text_cfg
    })
    .to_string();

    let loader = MimoV2MmLoader;
    let sizes = loader.layer_sizes_in_bytes(&mm_json, DType::F32, 1.into(), None)?;
    assert_eq!(sizes.len(), LAYERS);
    assert!(sizes[1] > sizes[0]);

    let cfg: MimoV2MmConfig = serde_json::from_str(&mm_json)?;
    let device = Device::Cpu;
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED ^ 0x55AA);
    let mut tensors = HashMap::new();

    // Language model weights (prefix language_model.)
    tensors.insert(
        "language_model.model.embed_tokens.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "language_model.model.norm.weight".to_string(),
        Tensor::ones(HIDDEN, DType::F32, &device)?,
    );
    tensors.insert(
        "language_model.lm_head.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    for l in 0..LAYERS {
        let is_swa = l == 1;
        let kv_heads = if is_swa { SWA_KV_HEADS } else { FULL_KV_HEADS };
        let p = format!("language_model.model.layers.{l}");
        tensors.insert(
            format!("{p}.input_layernorm.weight"),
            Tensor::ones(HIDDEN, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{p}.post_attention_layernorm.weight"),
            Tensor::ones(HIDDEN, DType::F32, &device)?,
        );
        let a = format!("{p}.self_attn");
        tensors.insert(
            format!("{a}.q_proj.weight"),
            rand_tensor(&mut rng, &[Q_HEADS * QK_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.k_proj.weight"),
            rand_tensor(&mut rng, &[kv_heads * QK_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.v_proj.weight"),
            rand_tensor(&mut rng, &[kv_heads * V_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.o_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, Q_HEADS * V_DIM], WEIGHT_STD)?,
        );
        if is_swa {
            tensors.insert(
                format!("{a}.attention_sinks"),
                Tensor::zeros(Q_HEADS, DType::F32, &device)?,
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

    // One MTP layer under language_model.model.mtp.layers.0 (undeclared in config).
    let mp = "language_model.model.mtp.layers.0";
    tensors.insert(
        format!("{mp}.enorm.weight"),
        Tensor::ones(HIDDEN, DType::F32, &device)?,
    );
    tensors.insert(
        format!("{mp}.hnorm.weight"),
        Tensor::ones(HIDDEN, DType::F32, &device)?,
    );
    tensors.insert(
        format!("{mp}.eh_proj.weight"),
        rand_tensor(&mut rng, &[HIDDEN, HIDDEN * 2], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{mp}.shared_head.norm.weight"),
        Tensor::ones(HIDDEN, DType::F32, &device)?,
    );
    let mb = format!("{mp}.mtp_block");
    tensors.insert(
        format!("{mb}.input_layernorm.weight"),
        Tensor::ones(HIDDEN, DType::F32, &device)?,
    );
    tensors.insert(
        format!("{mb}.post_attention_layernorm.weight"),
        Tensor::ones(HIDDEN, DType::F32, &device)?,
    );
    tensors.insert(
        format!("{mb}.self_attn.q_proj.weight"),
        rand_tensor(&mut rng, &[Q_HEADS * QK_DIM, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{mb}.self_attn.k_proj.weight"),
        rand_tensor(&mut rng, &[FULL_KV_HEADS * QK_DIM, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{mb}.self_attn.v_proj.weight"),
        rand_tensor(&mut rng, &[FULL_KV_HEADS * V_DIM, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{mb}.self_attn.o_proj.weight"),
        rand_tensor(&mut rng, &[HIDDEN, Q_HEADS * V_DIM], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{mb}.mlp.gate.weight"),
        rand_tensor(&mut rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
    );
    for e in 0..EXPERTS {
        tensors.insert(
            format!("{mb}.mlp.experts.{e}.gate_proj.weight"),
            rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{mb}.mlp.experts.{e}.up_proj.weight"),
            rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{mb}.mlp.experts.{e}.down_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, INTERMEDIATE], WEIGHT_STD)?,
        );
    }

    // Vision tower weights (mimovl)
    tensors.insert(
        "vision_tower.patch_embed.weight".to_string(),
        rand_tensor(&mut rng, &[V_HIDDEN, 3, PATCH, PATCH], WEIGHT_STD)?,
    );
    for l in 0..2 {
        let bp = format!("vision_tower.blocks.{l}");
        tensors.insert(
            format!("{bp}.norm1.weight"),
            Tensor::ones(V_HIDDEN, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{bp}.norm1.bias"),
            Tensor::zeros(V_HIDDEN, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{bp}.norm2.weight"),
            Tensor::ones(V_HIDDEN, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{bp}.norm2.bias"),
            Tensor::zeros(V_HIDDEN, DType::F32, &device)?,
        );
        let v_kv = V_KV_HEADS * (V_HIDDEN / V_Q_HEADS);
        for (name, out_d, in_d) in [
            ("q_proj", V_HIDDEN, V_HIDDEN),
            ("k_proj", v_kv, V_HIDDEN),
            ("v_proj", v_kv, V_HIDDEN),
            ("o_proj", V_HIDDEN, V_HIDDEN),
        ] {
            tensors.insert(
                format!("{bp}.attn.{name}.weight"),
                rand_tensor(&mut rng, &[out_d, in_d], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{bp}.attn.{name}.bias"),
                Tensor::zeros(out_d, DType::F32, &device)?,
            );
        }
        tensors.insert(
            format!("{bp}.attn.attention_sinks"),
            Tensor::zeros(V_Q_HEADS, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{bp}.mlp.fc1.weight"),
            rand_tensor(&mut rng, &[V_INTER, V_HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{bp}.mlp.fc1.bias"),
            Tensor::zeros(V_INTER, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{bp}.mlp.fc2.weight"),
            rand_tensor(&mut rng, &[V_HIDDEN, V_INTER], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{bp}.mlp.fc2.bias"),
            Tensor::zeros(V_HIDDEN, DType::F32, &device)?,
        );
    }
    let merge_dim = V_HIDDEN * MERGE * MERGE;
    tensors.insert(
        "vision_tower.merger.norm.weight".to_string(),
        Tensor::ones(V_HIDDEN, DType::F32, &device)?,
    );
    tensors.insert(
        "vision_tower.merger.norm.bias".to_string(),
        Tensor::zeros(V_HIDDEN, DType::F32, &device)?,
    );
    tensors.insert(
        "vision_tower.merger.fc1.weight".to_string(),
        rand_tensor(&mut rng, &[merge_dim, merge_dim], WEIGHT_STD)?,
    );
    tensors.insert(
        "vision_tower.merger.fc1.bias".to_string(),
        Tensor::zeros(merge_dim, DType::F32, &device)?,
    );
    tensors.insert(
        "vision_tower.merger.fc2.weight".to_string(),
        rand_tensor(&mut rng, &[HIDDEN, merge_dim], WEIGHT_STD)?,
    );
    tensors.insert(
        "vision_tower.merger.fc2.bias".to_string(),
        Tensor::zeros(HIDDEN, DType::F32, &device)?,
    );

    // Audio tower weights (mimo_audio + RVQ codebooks)
    tensors.insert(
        "audio_tower.conv1.weight".to_string(),
        rand_tensor(&mut rng, &[A_DIM, N_MELS, 3], WEIGHT_STD)?,
    );
    tensors.insert(
        "audio_tower.conv1.bias".to_string(),
        Tensor::zeros(A_DIM, DType::F32, &device)?,
    );
    tensors.insert(
        "audio_tower.conv2.weight".to_string(),
        rand_tensor(&mut rng, &[A_DIM, A_DIM, 3], WEIGHT_STD)?,
    );
    tensors.insert(
        "audio_tower.conv2.bias".to_string(),
        Tensor::zeros(A_DIM, DType::F32, &device)?,
    );
    for l in 0..2 {
        let ap = format!("audio_tower.layers.{l}");
        tensors.insert(
            format!("{ap}.norm1.weight"),
            Tensor::ones(A_DIM, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{ap}.norm1.bias"),
            Tensor::zeros(A_DIM, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{ap}.norm2.weight"),
            Tensor::ones(A_DIM, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{ap}.norm2.bias"),
            Tensor::zeros(A_DIM, DType::F32, &device)?,
        );
        for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            tensors.insert(
                format!("{ap}.{name}.weight"),
                rand_tensor(&mut rng, &[A_DIM, A_DIM], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{ap}.{name}.bias"),
                Tensor::zeros(A_DIM, DType::F32, &device)?,
            );
        }
        tensors.insert(
            format!("{ap}.fc1.weight"),
            rand_tensor(&mut rng, &[A_INTER, A_DIM], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{ap}.fc1.bias"),
            Tensor::zeros(A_INTER, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{ap}.fc2.weight"),
            rand_tensor(&mut rng, &[A_DIM, A_INTER], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{ap}.fc2.bias"),
            Tensor::zeros(A_DIM, DType::F32, &device)?,
        );
    }
    tensors.insert(
        "audio_tower.downsample.weight".to_string(),
        rand_tensor(&mut rng, &[A_DIM, A_DIM, 3], WEIGHT_STD)?,
    );
    tensors.insert(
        "audio_tower.downsample.bias".to_string(),
        Tensor::zeros(A_DIM, DType::F32, &device)?,
    );
    tensors.insert(
        "audio_tower.rvq_in.weight".to_string(),
        rand_tensor(&mut rng, &[RVQ_DIM, A_DIM], WEIGHT_STD)?,
    );
    tensors.insert(
        "audio_tower.rvq_in.bias".to_string(),
        Tensor::zeros(RVQ_DIM, DType::F32, &device)?,
    );
    for q in 0..RVQ_Q {
        tensors.insert(
            format!("audio_tower.rvq.codebooks.{q}.weight"),
            rand_tensor(&mut rng, &[RVQ_CB, RVQ_DIM], WEIGHT_STD)?,
        );
    }
    tensors.insert(
        "audio_tower.projector.weight".to_string(),
        rand_tensor(&mut rng, &[HIDDEN, RVQ_DIM], WEIGHT_STD)?,
    );
    tensors.insert(
        "audio_tower.projector.bias".to_string(),
        Tensor::zeros(HIDDEN, DType::F32, &device)?,
    );

    let vb = inference_quant::ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = MimoV2MmModel::new(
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
    assert_eq!(model.num_mtp_layers(), 1);

    // 1 image token + 2 audio tokens + 2 text tokens = 5 tokens
    let input_ids =
        Tensor::from_slice(&[1u32, IMAGE_TOK, AUDIO_TOK, AUDIO_TOK, 7], (1, 5), &device)?;
    let pixel_values = rand_tensor(&mut rng, &[1, 3, IMG_SIZE, IMG_SIZE], 0.1)?;
    let audio_mel = rand_tensor(&mut rng, &[1, N_MELS, A_FRAMES], 0.1)?;
    let seqlen_offsets = [0usize];
    let context_lens = [(4usize, 1)];
    let position_ids = [0usize];
    let flash_params = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(
        &seqlen_offsets,
        &context_lens,
        &position_ids,
        None,
        &flash_params,
    );
    let logits = model.forward(&input_ids, Some(pixel_values), Some(audio_mel), &mut ctx)?;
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

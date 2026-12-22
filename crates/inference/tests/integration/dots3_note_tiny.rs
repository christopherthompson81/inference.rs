//! Tiny random-weight rednote dots3-note (`Dots3NoteForCausalLM` / `Dots3NoteTextForCausalLM`):
//! verifies dual-geometry MLA (full vs sliding-window layers with independent `kv_lora_rank`,
//! head count, and `rope_theta`), DSA lightning indexer on full-attention layers only, head-wise
//! sigmoid output gate (`o_gate_proj`), `k_rope_layernorm`, and sigmoid `noaux_tc` MoE.

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_deepseek::dots3_note::{Dots3NoteConfig, Dots3NoteModel};
use inference_models_deepseek::loaders::Dots3NoteLoader;
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::loaders::{DeviceMappedModelLoader, NormalLoaderType};
use inference_nn::model::{ModelForwardContext, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::rand_tensor;

const LAYERS: usize = 2; // layer 0: full + DSA + dense, layer 1: sliding + MoE
const VOCAB: usize = 128;
const HIDDEN: usize = 32;
const INTERMEDIATE: usize = 64;
const FULL_HEADS: usize = 4;
const SLIDING_HEADS: usize = 2;
const Q_LORA: usize = 16;
const FULL_KV_LORA: usize = 16;
const SLIDING_KV_LORA: usize = 8;
const NOPE: usize = 8;
const ROPE: usize = 8;
const V_DIM: usize = 8;
const EXPERTS: usize = 4;
const INDEX_HEADS: usize = 2;
const INDEX_DIM: usize = 8;
const INDEX_TOPK: usize = 2;
const WEIGHT_SEED: u64 = 0xD073_3000;
const WEIGHT_STD: f32 = 0.06;

fn dots3_note_config_json() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["Dots3NoteForCausalLM"],
        "model_type": "dots3_note",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "moe_intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": FULL_HEADS,
        "sliding_num_attention_heads": SLIDING_HEADS,
        "q_lora_rank": Q_LORA,
        "kv_lora_rank": FULL_KV_LORA,
        "sliding_kv_lora_rank": SLIDING_KV_LORA,
        "sliding_window": 2,
        "layer_types": ["full_attention", "sliding_attention"],
        "qk_nope_head_dim": NOPE,
        "qk_rope_head_dim": ROPE,
        "v_head_dim": V_DIM,
        "use_dsa": true,
        "index_n_heads": INDEX_HEADS,
        "index_head_dim": INDEX_DIM,
        "index_topk": INDEX_TOPK,
        "n_routed_experts": EXPERTS,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": 1,
        "routed_scaling_factor": 1.0,
        "norm_topk_prob": true,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "sliding_rope_theta": 5000.0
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
        Tensor::ones(HIDDEN, DType::F32, device)?,
    );
    tensors.insert(
        "lm_head.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );

    for l in 0..LAYERS {
        let is_sliding = l == 1;
        let heads = if is_sliding {
            SLIDING_HEADS
        } else {
            FULL_HEADS
        };
        let kv_lora = if is_sliding {
            SLIDING_KV_LORA
        } else {
            FULL_KV_LORA
        };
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
        tensors.insert(
            format!("{a}.q_a_proj.weight"),
            rand_tensor(&mut rng, &[Q_LORA, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.q_a_layernorm.weight"),
            Tensor::ones(Q_LORA, DType::F32, device)?,
        );
        tensors.insert(
            format!("{a}.q_b_proj.weight"),
            rand_tensor(&mut rng, &[heads * (NOPE + ROPE), Q_LORA], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.kv_a_proj_with_mqa.weight"),
            rand_tensor(&mut rng, &[kv_lora + ROPE, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.kv_a_layernorm.weight"),
            Tensor::ones(kv_lora, DType::F32, device)?,
        );
        tensors.insert(
            format!("{a}.k_rope_layernorm.weight"),
            Tensor::ones(ROPE, DType::F32, device)?,
        );
        tensors.insert(
            format!("{a}.kv_b_proj.weight"),
            rand_tensor(&mut rng, &[heads * (NOPE + V_DIM), kv_lora], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.o_gate_proj.weight"),
            rand_tensor(&mut rng, &[heads, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.o_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, heads * V_DIM], WEIGHT_STD)?,
        );

        if !is_sliding {
            tensors.insert(
                format!("{a}.indexer.wq.weight"),
                rand_tensor(&mut rng, &[INDEX_HEADS * INDEX_DIM, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{a}.indexer.wk.weight"),
                rand_tensor(&mut rng, &[INDEX_DIM, HIDDEN], WEIGHT_STD)?,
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
            tensors.insert(
                format!("{m}.shared_experts.gate_proj.weight"),
                rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{m}.shared_experts.up_proj.weight"),
                rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{m}.shared_experts.down_proj.weight"),
                rand_tensor(&mut rng, &[HIDDEN, INTERMEDIATE], WEIGHT_STD)?,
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
fn dots3_note_tiny_forward_and_metadata() -> anyhow::Result<()> {
    for arch in ["Dots3NoteForCausalLM", "Dots3NoteTextForCausalLM"] {
        assert_eq!(
            NormalLoaderType::from_causal_lm_name(arch)?,
            NormalLoaderType::Dots3Note
        );
    }

    let cfg_json = dots3_note_config_json().to_string();
    let loader = Dots3NoteLoader;
    let sizes = loader.layer_sizes_in_bytes(&cfg_json, DType::F32, 1.into(), None)?;
    assert_eq!(sizes.len(), LAYERS);
    assert!(sizes[0] > 0 && sizes[1] > 0);
    // Layer 1 has MoE experts, so its footprint differs from dense layer 0.
    assert_ne!(sizes[0], sizes[1]);

    let cfg: Dots3NoteConfig = serde_json::from_str(&cfg_json)?;
    assert!(!cfg.is_sliding_layer(0));
    assert!(cfg.is_sliding_layer(1));
    assert_eq!(cfg.heads_for_layer(0), FULL_HEADS);
    assert_eq!(cfg.heads_for_layer(1), SLIDING_HEADS);
    assert_eq!(cfg.kv_lora_rank_for_layer(0), FULL_KV_LORA);
    assert_eq!(cfg.kv_lora_rank_for_layer(1), SLIDING_KV_LORA);
    assert_eq!(cfg.window_for_layer(0), None);
    assert_eq!(cfg.window_for_layer(1), Some(2));
    assert_eq!(cfg.rope_theta_for_layer(0), 10000.0);
    assert_eq!(cfg.rope_theta_for_layer(1), 5000.0);

    let device = Device::Cpu;
    let vb = synthetic_vb(&device)?;
    let model = Dots3NoteModel::new(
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

    // seq_len = 4 > index_topk (2) so sparse top-k masking actively runs on layer 0.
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
    Ok(())
}

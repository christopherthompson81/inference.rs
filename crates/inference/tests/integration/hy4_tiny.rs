//! Tiny random-weight Tencent Hy4 preview (`HYV4ForCausalLM`): verifies gated MLA with
//! learnable attention sinks, DSA (`"full"` vs `"shared"` indexer layers via `DsaSharedState`),
//! independent hyper-connections (without Sinkhorn), and MoE with clamped SwiGLU (`swiglu_limit`).

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_deepseek::hy4::{Hy4Config, Hy4Model};
use inference_models_deepseek::loaders::Hy4Loader;
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::loaders::{DeviceMappedModelLoader, NormalLoaderType};
use inference_nn::model::{ModelForwardContext, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::rand_tensor;

const LAYERS: usize = 2; // layer 0: dense + full DSA, layer 1: MoE + shared DSA
const VOCAB: usize = 128;
const HIDDEN: usize = 32;
const INTERMEDIATE: usize = 64;
const HEADS: usize = 2;
const Q_LORA: usize = 16;
const KV_LORA: usize = 16;
const NOPE: usize = 8;
const ROPE: usize = 8;
const V_DIM: usize = 8;
const EXPERTS: usize = 4;
const HC_MULT: usize = 4;
const INDEX_HEADS: usize = 2;
const INDEX_DIM: usize = 8;
const WEIGHT_SEED: u64 = 0x4859_3400;
const WEIGHT_STD: f32 = 0.06;

fn hy4_config_json() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["HYV4ForCausalLM"],
        "model_type": "hy_v4",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "moe_intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "n_routed_experts": EXPERTS,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "routed_scaling_factor": 1.0,
        "first_k_dense_replace": 1,
        "norm_topk_prob": true,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "q_lora_rank": Q_LORA,
        "kv_lora_rank": KV_LORA,
        "qk_nope_head_dim": NOPE,
        "qk_rope_head_dim": ROPE,
        "v_head_dim": V_DIM,
        "gated_mla": true,
        "use_attention_sinks": true,
        "use_dsa": true,
        "index_n_heads": INDEX_HEADS,
        "index_head_dim": INDEX_DIM,
        "index_topk": 2,
        "dsa_layer_types": ["full", "shared"],
        "enable_ihc": true,
        "hc_mult": HC_MULT,
        "swiglu_limit": 10.0,
        "num_nextn_predict_layers": 1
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
        let p = format!("model.layers.{l}");
        tensors.insert(
            format!("{p}.input_layernorm.weight"),
            Tensor::ones(HIDDEN, DType::F32, device)?,
        );
        tensors.insert(
            format!("{p}.post_attention_layernorm.weight"),
            Tensor::ones(HIDDEN, DType::F32, device)?,
        );
        for ihc in ["ihc_attn", "ihc_mlp"] {
            tensors.insert(
                format!("{p}.{ihc}.pre_gate"),
                Tensor::zeros(HC_MULT, DType::F32, device)?,
            );
            tensors.insert(
                format!("{p}.{ihc}.post_scale"),
                Tensor::ones(HC_MULT, DType::F32, device)?,
            );
        }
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
            rand_tensor(&mut rng, &[HEADS * (NOPE + ROPE), Q_LORA], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.kv_a_proj_with_mqa.weight"),
            rand_tensor(&mut rng, &[KV_LORA + ROPE, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.kv_a_layernorm.weight"),
            Tensor::ones(KV_LORA, DType::F32, device)?,
        );
        tensors.insert(
            format!("{a}.kv_b_proj.weight"),
            rand_tensor(&mut rng, &[HEADS * (NOPE + V_DIM), KV_LORA], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.o_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, HEADS * V_DIM], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.o_gate_proj.weight"),
            rand_tensor(&mut rng, &[HEADS * V_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.sinks"),
            Tensor::zeros(HEADS, DType::F32, device)?,
        );
        if l == 0 {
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
fn hy4_forward_gated_mla_dsa_ihc_and_clamped_moe() -> anyhow::Result<()> {
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("HYV4ForCausalLM")?,
        NormalLoaderType::Hy4
    );
    assert_eq!(
        NormalLoaderType::from_model_type("hy_v4"),
        Some(NormalLoaderType::Hy4)
    );

    let cfg_json = hy4_config_json().to_string();
    let loader = Hy4Loader;
    assert_eq!(loader.num_layers(&cfg_json)?, LAYERS);
    assert_eq!(loader.model_config(&cfg_json)?.num_layers(), LAYERS);
    let layer_sizes = loader.layer_sizes_in_bytes(&cfg_json, DType::F32, 1.into(), None)?;
    assert_eq!(layer_sizes.len(), LAYERS);
    assert!(layer_sizes[1] > layer_sizes[0]);

    let cfg: Hy4Config = serde_json::from_str(&cfg_json)?;
    assert!(cfg.is_dsa_full_layer(0));
    assert!(!cfg.is_dsa_full_layer(1));
    assert_eq!(cfg.effective_hc_mult(), HC_MULT);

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
    let model = Hy4Model::new(&cfg, vb, true, metadata, AttentionImplementation::Eager)?;

    // seq_len = 4 > index_topk = 2 so the "full" DSA indexer produces and shares a sparse mask.
    let input_ids = Tensor::new(&[1u32, 2u32, 3u32, 4u32], &device)?.unsqueeze(0)?;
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
    assert!(
        logits
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|v| v.is_finite())
    );
    Ok(())
}

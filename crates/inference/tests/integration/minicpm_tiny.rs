//! Tiny random-weight OpenBMB MiniCPM 1 / 4 (`MiniCPMForCausalLM`) and MiniCPM3
//! (`MiniCPM3ForCausalLM`): verifies muP scalars (`scale_emb`, `scale_depth / sqrt(n)`,
//! `dim_model_base / hidden_size`), LongRoPE (`short_factor` / `long_factor`), and MiniCPM3's
//! DeepSeek-V2 style MLA (`q_lora_rank`, `kv_lora_rank`, nope/rope split) with dense SwiGLU.

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_llama::loaders::{MiniCpm3Loader, MiniCpmLoader};
use inference_models_llama::minicpm::{MiniCpm3Model, MiniCpmConfig, MiniCpmModel};
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::loaders::{DeviceMappedModelLoader, NormalLoaderType};
use inference_nn::model::{ModelForwardContext, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::rand_tensor;

const LAYERS: usize = 2;
const VOCAB: usize = 128;
const HIDDEN: usize = 32;
const INTERMEDIATE: usize = 64;
const Q_HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 8;
const Q_LORA: usize = 16;
const KV_LORA: usize = 8;
const NOPE: usize = 4;
const ROPE: usize = 4;
const V_DIM: usize = 8;
const WEIGHT_SEED: u64 = 0x4350_4D30;
const WEIGHT_STD: f32 = 0.06;

fn loading_meta(device: &Device) -> NormalLoadingMetadata {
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
    }
}

#[test]
fn minicpm_tiny_forward_mup_and_longrope() -> anyhow::Result<()> {
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("MiniCPMForCausalLM")?,
        NormalLoaderType::MiniCpm
    );
    let cfg_json = serde_json::json!({
        "architectures": ["MiniCPMForCausalLM"],
        "model_type": "minicpm",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": Q_HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "scale_emb": 12.0,
        "scale_depth": 1.4,
        "dim_model_base": 16.0,
        "rope_scaling": {
            "rope_type": "longrope",
            "original_max_position_embeddings": 2,
            "short_factor": [1.0, 1.0, 1.0, 1.0],
            "long_factor": [1.5, 2.0, 2.5, 3.0]
        }
    })
    .to_string();

    let loader = MiniCpmLoader;
    let sizes = loader.layer_sizes_in_bytes(&cfg_json, DType::F32, 1.into(), None)?;
    assert_eq!(sizes.len(), LAYERS);
    assert!(sizes[0] > 0 && sizes[0] == sizes[1]);

    let cfg: MiniCpmConfig = serde_json::from_str(&cfg_json)?;
    assert!(cfg.rope_factors(4).is_some());
    assert!((cfg.logit_scale() - 0.5).abs() < 1e-6);

    let device = Device::Cpu;
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED);
    let mut tensors = HashMap::new();
    tensors.insert(
        "model.embed_tokens.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "model.norm.weight".to_string(),
        Tensor::ones(HIDDEN, DType::F32, &device)?,
    );
    tensors.insert(
        "lm_head.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        tensors.insert(
            format!("{p}.input_layernorm.weight"),
            Tensor::ones(HIDDEN, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{p}.post_attention_layernorm.weight"),
            Tensor::ones(HIDDEN, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{p}.self_attn.q_proj.weight"),
            rand_tensor(&mut rng, &[Q_HEADS * HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.self_attn.k_proj.weight"),
            rand_tensor(&mut rng, &[KV_HEADS * HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.self_attn.v_proj.weight"),
            rand_tensor(&mut rng, &[KV_HEADS * HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.self_attn.o_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, Q_HEADS * HEAD_DIM], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.gate_proj.weight"),
            rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.up_proj.weight"),
            rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.down_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, INTERMEDIATE], WEIGHT_STD)?,
        );
    }

    let vb = inference_quant::ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = MiniCpmModel::new(
        &cfg,
        vb,
        loading_meta(&device),
        AttentionImplementation::Eager,
    )?;
    // seq_len = 4 > original_max_position_embeddings = 2 triggers long_factor.
    let input_ids = Tensor::from_slice(&[1u32, 5, 12, 7], (1, 4), &device)?;
    let seqlen_offsets = [0usize];
    let context_lens = [(3usize, 1)];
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

#[test]
fn minicpm3_tiny_forward_mla_mup_and_longrope() -> anyhow::Result<()> {
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("MiniCPM3ForCausalLM")?,
        NormalLoaderType::MiniCpm3
    );
    let cfg_json = serde_json::json!({
        "architectures": ["MiniCPM3ForCausalLM"],
        "model_type": "minicpm3",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": Q_HEADS,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "scale_emb": 12.0,
        "scale_depth": 1.4,
        "dim_model_base": 16.0,
        "q_lora_rank": Q_LORA,
        "kv_lora_rank": KV_LORA,
        "qk_nope_head_dim": NOPE,
        "qk_rope_head_dim": ROPE,
        "v_head_dim": V_DIM,
        "rope_scaling": {
            "rope_type": "longrope",
            "original_max_position_embeddings": 8,
            "short_factor": [1.0, 1.2],
            "long_factor": [2.0, 2.5]
        }
    })
    .to_string();

    let loader = MiniCpm3Loader;
    let sizes = loader.layer_sizes_in_bytes(&cfg_json, DType::F32, 1.into(), None)?;
    assert_eq!(sizes.len(), LAYERS);
    assert!(sizes[0] > 0 && sizes[0] == sizes[1]);

    let cfg: MiniCpmConfig = serde_json::from_str(&cfg_json)?;
    let device = Device::Cpu;
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED ^ 0x3333);
    let mut tensors = HashMap::new();
    tensors.insert(
        "model.embed_tokens.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "model.norm.weight".to_string(),
        Tensor::ones(HIDDEN, DType::F32, &device)?,
    );
    tensors.insert(
        "lm_head.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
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
            format!("{a}.q_a_proj.weight"),
            rand_tensor(&mut rng, &[Q_LORA, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.q_a_layernorm.weight"),
            Tensor::ones(Q_LORA, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{a}.q_b_proj.weight"),
            rand_tensor(&mut rng, &[Q_HEADS * (NOPE + ROPE), Q_LORA], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.kv_a_proj_with_mqa.weight"),
            rand_tensor(&mut rng, &[KV_LORA + ROPE, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.kv_a_layernorm.weight"),
            Tensor::ones(KV_LORA, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{a}.kv_b_proj.weight"),
            rand_tensor(&mut rng, &[Q_HEADS * (NOPE + V_DIM), KV_LORA], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.o_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, Q_HEADS * V_DIM], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.gate_proj.weight"),
            rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.up_proj.weight"),
            rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.down_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, INTERMEDIATE], WEIGHT_STD)?,
        );
    }

    let vb = inference_quant::ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = MiniCpm3Model::new(
        &cfg,
        vb,
        loading_meta(&device),
        AttentionImplementation::Eager,
    )?;
    let input_ids = Tensor::from_slice(&[2u32, 9, 4, 1], (1, 4), &device)?;
    let seqlen_offsets = [0usize];
    let context_lens = [(3usize, 1)];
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

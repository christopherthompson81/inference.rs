//! Tiny random-weight InternLM 2 / 2.5 (`InternLM2ForCausalLM`) and InternLM 3
//! (`InternLM3ForCausalLM`): verifies per-KV-group fused `wqkv` splitting on InternLM2,
//! explicit `head_dim` + ignored dynamic `rope_scaling` + skipped `vision_model` prefix on
//! InternLM3, loader lookup, and metadata sizing.

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_llama::internlm::{InternLm2Model, InternLm3Model, InternLmConfig};
use inference_models_llama::loaders::{InternLm2Loader, InternLm3Loader};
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
const WEIGHT_SEED: u64 = 0x1A7E_8A10;
const WEIGHT_STD: f32 = 0.06;

fn internlm_config_json(arch: &str, model_type: &str) -> serde_json::Value {
    serde_json::json!({
        "architectures": [arch],
        "model_type": model_type,
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": Q_HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 100000.0,
        "bias": false,
        "rope_scaling": {"type": "dynamic", "factor": 2.0}
    })
}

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
fn internlm2_tiny_forward_and_wqkv_split() -> anyhow::Result<()> {
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("InternLM2ForCausalLM")?,
        NormalLoaderType::InternLm2
    );
    let cfg_json = internlm_config_json("InternLM2ForCausalLM", "internlm2").to_string();
    let loader = InternLm2Loader;
    let sizes = loader.layer_sizes_in_bytes(&cfg_json, DType::F32, 1.into(), None)?;
    assert_eq!(sizes.len(), LAYERS);
    assert!(sizes[0] > 0 && sizes[0] == sizes[1]);

    let cfg: InternLmConfig = serde_json::from_str(&cfg_json)?;
    let device = Device::Cpu;
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED);
    let mut tensors = HashMap::new();
    tensors.insert(
        "model.tok_embeddings.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "model.norm.weight".to_string(),
        Tensor::ones(HIDDEN, DType::F32, &device)?,
    );
    tensors.insert(
        "output.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    let qkv_dim = (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM;
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        tensors.insert(
            format!("{p}.attention_norm.weight"),
            Tensor::ones(HIDDEN, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{p}.ffn_norm.weight"),
            Tensor::ones(HIDDEN, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{p}.attention.wqkv.weight"),
            rand_tensor(&mut rng, &[qkv_dim, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.attention.wo.weight"),
            rand_tensor(&mut rng, &[HIDDEN, Q_HEADS * HEAD_DIM], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.feed_forward.w1.weight"),
            rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.feed_forward.w2.weight"),
            rand_tensor(&mut rng, &[HIDDEN, INTERMEDIATE], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.feed_forward.w3.weight"),
            rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
        );
    }

    let vb = inference_quant::ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = InternLm2Model::new(
        &cfg,
        vb,
        loading_meta(&device),
        AttentionImplementation::Eager,
    )?;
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
fn internlm3_tiny_forward_ignores_rope_scaling_and_extra_prefixes() -> anyhow::Result<()> {
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("InternLM3ForCausalLM")?,
        NormalLoaderType::InternLm3
    );
    let cfg_json = internlm_config_json("InternLM3ForCausalLM", "internlm3").to_string();
    let loader = InternLm3Loader;
    let sizes = loader.layer_sizes_in_bytes(&cfg_json, DType::F32, 1.into(), None)?;
    assert_eq!(sizes.len(), LAYERS);
    assert!(sizes[0] > 0 && sizes[0] == sizes[1]);

    let cfg: InternLmConfig = serde_json::from_str(&cfg_json)?;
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
    // Unused vision_model / mlp prefix present in some InternLM3 checkpoints must be skipped.
    tensors.insert(
        "vision_model.dummy.weight".to_string(),
        Tensor::zeros(4, DType::F32, &device)?,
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
    let model = InternLm3Model::new(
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

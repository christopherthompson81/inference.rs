//! Tiny random-weight Google EmbeddingGemma 2 (`EmbeddingGemma2Model`):
//! verifies bidirectional Gemma 4 layers with Q/K RMSNorms (scale 1.0), per-layer input
//! embeddings (PLE), per-layer `out_scale`, per-layer head shapes (sliding vs full),
//! symmetric sliding-window attention, dual RoPE theta, built-in `embedding_proj`
//! (`hidden_size -> embedding_dim`), and `vision_tower` / `audio_tower` adapters without the
//! `model.` prefix.

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_gemma::embedding_gemma2::{EmbeddingGemma2Config, EmbeddingGemma2Model};
use inference_models_gemma::loaders::EmbeddingGemma2Loader;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::loaders::{DeviceMappedModelLoader, EmbeddingModelLoader};
use inference_nn::model::NormalLoadingMetadata;
use inference_nn::paged_attention::AttentionImplementation;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::rand_tensor;

const LAYERS: usize = 2; // layer 0: sliding (hd=8, kv=2), layer 1: full (hd=16, kv=1)
const VOCAB: usize = 128;
const HIDDEN: usize = 32;
const INTERMEDIATE: usize = 64;
const Q_HEADS: usize = 4;
const SLIDE_KV: usize = 2;
const FULL_KV: usize = 1;
const SLIDE_HD: usize = 8;
const FULL_HD: usize = 16;
const PLE_DIM: usize = 8;
const EMBED_OUT: usize = 48;
const TOWER_IN: usize = 16;
const WEIGHT_SEED: u64 = 0xE6E4_4A02;
const WEIGHT_STD: f32 = 0.06;

#[test]
fn embedding_gemma2_tiny_forward_ple_proj_and_towers() -> anyhow::Result<()> {
    let cfg_json = serde_json::json!({
        "text_config": {
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": INTERMEDIATE,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": Q_HEADS,
            "num_key_value_heads": SLIDE_KV,
            "global_num_key_value_heads": FULL_KV,
            "head_dim": SLIDE_HD,
            "global_head_dim": FULL_HD,
            "hidden_size_per_layer_input": PLE_DIM,
            "sliding_window": 1,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_theta": 10000.0,
            "rope_global_theta": 1000000.0,
            "rms_norm_eps": 1e-6,
            "embedding_dim": EMBED_OUT,
            "max_position_embeddings": 64
        },
        "vision_config": {
            "input_dim": TOWER_IN,
            "hidden_size": HIDDEN,
            "rms_norm_eps": 1e-6
        },
        "audio_config": {
            "input_dim": TOWER_IN,
            "hidden_size": HIDDEN,
            "rms_norm_eps": 1e-6
        }
    })
    .to_string();

    let loader = EmbeddingGemma2Loader;
    assert!(!loader.has_causal_attention(&cfg_json)?);
    let sizes = loader.layer_sizes_in_bytes(&cfg_json, DType::F32, 1.into(), None)?;
    assert_eq!(sizes.len(), LAYERS);
    assert_ne!(sizes[0], sizes[1]);

    let cfg: EmbeddingGemma2Config = serde_json::from_str(&cfg_json)?;
    let device = Device::Cpu;
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED);
    let mut tensors = HashMap::new();

    tensors.insert(
        "embed_tokens.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "embed_tokens_per_layer.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, LAYERS * PLE_DIM], WEIGHT_STD)?,
    );
    tensors.insert(
        "per_layer_model_projection.weight".to_string(),
        rand_tensor(&mut rng, &[LAYERS * PLE_DIM, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "per_layer_projection_norm.weight".to_string(),
        Tensor::ones(PLE_DIM, DType::F32, &device)?,
    );
    tensors.insert(
        "norm.weight".to_string(),
        Tensor::ones(HIDDEN, DType::F32, &device)?,
    );
    tensors.insert(
        "embedding_proj.weight".to_string(),
        rand_tensor(&mut rng, &[EMBED_OUT, HIDDEN], WEIGHT_STD)?,
    );

    for l in 0..LAYERS {
        let is_full = l == 1;
        let kv = if is_full { FULL_KV } else { SLIDE_KV };
        let hd = if is_full { FULL_HD } else { SLIDE_HD };
        let p = format!("layers.{l}");
        for ln in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
            "post_per_layer_input_norm",
        ] {
            tensors.insert(
                format!("{p}.{ln}.weight"),
                Tensor::ones(HIDDEN, DType::F32, &device)?,
            );
        }
        tensors.insert(
            format!("{p}.layer_scalar"),
            Tensor::from_vec(vec![if is_full { 0.8f32 } else { 1.1 }], 1, &device)?,
        );
        tensors.insert(
            format!("{p}.per_layer_input_gate.weight"),
            rand_tensor(&mut rng, &[PLE_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.per_layer_projection.weight"),
            rand_tensor(&mut rng, &[HIDDEN, PLE_DIM], WEIGHT_STD)?,
        );
        let a = format!("{p}.self_attn");
        tensors.insert(
            format!("{a}.q_proj.weight"),
            rand_tensor(&mut rng, &[Q_HEADS * hd, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.k_proj.weight"),
            rand_tensor(&mut rng, &[kv * hd, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.v_proj.weight"),
            rand_tensor(&mut rng, &[kv * hd, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.o_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, Q_HEADS * hd], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.q_norm.weight"),
            Tensor::ones(hd, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{a}.k_norm.weight"),
            Tensor::ones(hd, DType::F32, &device)?,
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

    // Vision & audio tower adapters without `model.` prefix.
    for t in ["vision_tower", "audio_tower"] {
        tensors.insert(
            format!("{t}.proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, TOWER_IN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{t}.norm.weight"),
            Tensor::ones(HIDDEN, DType::F32, &device)?,
        );
    }

    let vb = inference_quant::ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = EmbeddingGemma2Model::new(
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

    // Verify bidirectionality: changing last token changes token 0 embedding.
    let ids_a = Tensor::from_slice(&[1u32, 5, 12, 7], (1, 4), &device)?;
    let ids_b = Tensor::from_slice(&[1u32, 5, 12, 9], (1, 4), &device)?;
    let out_a = model.forward(&ids_a)?;
    let out_b = model.forward(&ids_b)?;
    assert_eq!(out_a.dims3()?, (1, 4, EMBED_OUT));
    let first_a = out_a.narrow(1, 0, 1)?.flatten_all()?.to_vec1::<f32>()?;
    let first_b = out_b.narrow(1, 0, 1)?.flatten_all()?.to_vec1::<f32>()?;
    assert!(first_a.iter().all(|v| v.is_finite()));
    assert_ne!(first_a, first_b);

    // Verify vision & audio tower adapters.
    let tower_in = rand_tensor(&mut rng, &[1, 3, TOWER_IN], 0.1)?;
    assert_eq!(
        model.encode_vision(&tower_in)?.unwrap().dims3()?,
        (1, 3, HIDDEN)
    );
    assert_eq!(
        model.encode_audio(&tower_in)?.unwrap().dims3()?,
        (1, 3, HIDDEN)
    );
    Ok(())
}

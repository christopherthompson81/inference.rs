//! Tiny random-weight LiquidAI bidirectional LFM2 encoders & embedders
//! (`Lfm2BidirectionalModel`, `Lfm2BidirectionalForMaskedLM`):
//! verifies non-causal centered short-conv + non-causal GQA attention (both directions read
//! future tokens), both `model.` and `lfm2.` weight prefixes, and optional `dense_2` projection.

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_ssm::lfm2_bidirectional::{Lfm2BidirectionalConfig, Lfm2BidirectionalModel};
use inference_models_ssm::loaders::Lfm2BidirectionalLoader;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::loaders::{DeviceMappedModelLoader, EmbeddingModelLoader};
use inference_nn::model::NormalLoadingMetadata;
use inference_nn::paged_attention::AttentionImplementation;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::rand_tensor;

const LAYERS: usize = 2; // layer 0: non-causal conv, layer 1: non-causal attention
const VOCAB: usize = 128;
const HIDDEN: usize = 32;
const INTERMEDIATE: usize = 64;
const Q_HEADS: usize = 4;
const KV_HEADS: usize = 2;
const CONV_K: usize = 3;
const DENSE_OUT: usize = 16;
const WEIGHT_SEED: u64 = 0x1F2B_1D18;
const WEIGHT_STD: f32 = 0.06;

fn synthetic_vb(
    device: &Device,
    prefix: &str,
    with_dense2: bool,
) -> anyhow::Result<inference_quant::ShardedVarBuilder> {
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED);
    let mut tensors = HashMap::new();
    tensors.insert(
        format!("{prefix}.embed_tokens.weight"),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{prefix}.embedding_norm.weight"),
        Tensor::ones(HIDDEN, DType::F32, device)?,
    );

    // Layer 0: non-causal centered short-conv
    let l0 = format!("{prefix}.layers.0");
    tensors.insert(
        format!("{l0}.operator_norm.weight"),
        Tensor::ones(HIDDEN, DType::F32, device)?,
    );
    tensors.insert(
        format!("{l0}.ffn_norm.weight"),
        Tensor::ones(HIDDEN, DType::F32, device)?,
    );
    tensors.insert(
        format!("{l0}.conv.in_proj.weight"),
        rand_tensor(&mut rng, &[3 * HIDDEN, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{l0}.conv.conv.weight"),
        rand_tensor(&mut rng, &[HIDDEN, CONV_K], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{l0}.conv.out_proj.weight"),
        rand_tensor(&mut rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
    );
    for (name, out_d, in_d) in [
        ("w1", INTERMEDIATE, HIDDEN),
        ("w2", HIDDEN, INTERMEDIATE),
        ("w3", INTERMEDIATE, HIDDEN),
    ] {
        tensors.insert(
            format!("{l0}.feed_forward.{name}.weight"),
            rand_tensor(&mut rng, &[out_d, in_d], WEIGHT_STD)?,
        );
    }

    // Layer 1: non-causal GQA attention
    let l1 = format!("{prefix}.layers.1");
    let head_dim = HIDDEN / Q_HEADS;
    tensors.insert(
        format!("{l1}.operator_norm.weight"),
        Tensor::ones(HIDDEN, DType::F32, device)?,
    );
    tensors.insert(
        format!("{l1}.ffn_norm.weight"),
        Tensor::ones(HIDDEN, DType::F32, device)?,
    );
    tensors.insert(
        format!("{l1}.self_attn.q_proj.weight"),
        rand_tensor(&mut rng, &[Q_HEADS * head_dim, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{l1}.self_attn.k_proj.weight"),
        rand_tensor(&mut rng, &[KV_HEADS * head_dim, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{l1}.self_attn.v_proj.weight"),
        rand_tensor(&mut rng, &[KV_HEADS * head_dim, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{l1}.self_attn.out_proj.weight"),
        rand_tensor(&mut rng, &[HIDDEN, Q_HEADS * head_dim], WEIGHT_STD)?,
    );
    for (name, out_d, in_d) in [
        ("w1", INTERMEDIATE, HIDDEN),
        ("w2", HIDDEN, INTERMEDIATE),
        ("w3", INTERMEDIATE, HIDDEN),
    ] {
        tensors.insert(
            format!("{l1}.feed_forward.{name}.weight"),
            rand_tensor(&mut rng, &[out_d, in_d], WEIGHT_STD)?,
        );
    }

    if with_dense2 {
        tensors.insert(
            "dense_2.weight".to_string(),
            rand_tensor(&mut rng, &[DENSE_OUT, HIDDEN], WEIGHT_STD)?,
        );
    }

    Ok(inference_quant::ShardedSafeTensors::wrap(
        tensors,
        DType::F32,
        device.clone(),
    ))
}

#[test]
fn lfm2_bidirectional_tiny_prefixes_dense2_and_bidirectionality() -> anyhow::Result<()> {
    let loader = Lfm2BidirectionalLoader;
    let cfg_json = serde_json::json!({
        "architectures": ["Lfm2BidirectionalModel"],
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": Q_HEADS,
        "num_key_value_heads": KV_HEADS,
        "conv_L_cache": CONV_K,
        "layer_types": ["conv", "full_attention"],
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 1000000.0,
        "dense_out_dim": DENSE_OUT
    })
    .to_string();

    assert!(!loader.has_causal_attention(&cfg_json)?);
    let sizes = loader.layer_sizes_in_bytes(&cfg_json, DType::F32, 1.into(), None)?;
    assert_eq!(sizes.len(), LAYERS);
    assert!(sizes[0] > 0 && sizes[1] > 0);

    let cfg: Lfm2BidirectionalConfig = serde_json::from_str(&cfg_json)?;
    let device = Device::Cpu;

    for (prefix, with_dense2, expected_dim) in [("model", true, DENSE_OUT), ("lfm2", false, HIDDEN)]
    {
        let vb = synthetic_vb(&device, prefix, with_dense2)?;
        let model = Lfm2BidirectionalModel::new(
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

        let ids_a = Tensor::from_slice(&[1u32, 5, 12, 7], (1, 4), &device)?;
        let ids_b = Tensor::from_slice(&[1u32, 5, 12, 9], (1, 4), &device)?;
        let out_a = model.forward(&ids_a)?;
        let out_b = model.forward(&ids_b)?;
        assert_eq!(out_a.dims3()?, (1, 4, expected_dim));

        let first_a = out_a.narrow(1, 0, 1)?.flatten_all()?.to_vec1::<f32>()?;
        let first_b = out_b.narrow(1, 0, 1)?.flatten_all()?.to_vec1::<f32>()?;
        assert!(first_a.iter().all(|v| v.is_finite()));
        // Changing the last token must change token 0's representation (non-causal conv + attn).
        assert_ne!(first_a, first_b);
    }
    Ok(())
}

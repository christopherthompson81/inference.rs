//! Tiny random-weight OpenGVLab InternVL 2.5 / 3 / 3.5 (`InternVLChatModel` /
//! `InternVLForConditionalGeneration`): verifies both InternViT variants (300M LayerNorm and
//! 6B RMSNorm + QK norm), CLS token + learned pos embed, fused `attn.qkv`, `ls1`/`ls2` layer
//! scales, pixel shuffle (`downsample_ratio = 0.5`), and `mlp1` projector into `InternLm2Model`.

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_llama::internvl::{InternVlConfig, InternVlModel};
use inference_models_llama::loaders::InternVlLoader;
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::loaders::{DeviceMappedModelLoader, MultimodalLoaderType};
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
const V_HIDDEN: usize = 16;
const V_INTER: usize = 32;
const V_HEADS: usize = 2;
const PATCH: usize = 2;
const IMG_SIZE: usize = 8; // 4x4 patches -> pixel shuffle 0.5 -> 2x2 = 4 tokens
const IMAGE_TOK: u32 = 120;
const WEIGHT_SEED: u64 = 0x1A7E_8710;
const WEIGHT_STD: f32 = 0.06;

fn internvl_config_json(use_rms: bool, qk_norm: bool) -> serde_json::Value {
    serde_json::json!({
        "architectures": ["InternVLChatModel"],
        "image_token_id": IMAGE_TOK,
        "max_dynamic_patch": 12,
        "vision_config": {
            "hidden_size": V_HIDDEN,
            "intermediate_size": V_INTER,
            "num_hidden_layers": 2,
            "num_attention_heads": V_HEADS,
            "num_channels": 3,
            "patch_size": PATCH,
            "image_size": IMG_SIZE,
            "layer_norm_eps": 1e-6,
            "use_rms_norm": use_rms,
            "qk_normalization": qk_norm,
            "downsample_ratio": 0.5
        },
        "llm_config": {
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": INTERMEDIATE,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": Q_HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "rope_theta": 100000.0
        }
    })
}

fn synthetic_vb(
    device: &Device,
    use_rms: bool,
    qk_norm: bool,
) -> anyhow::Result<inference_quant::ShardedVarBuilder> {
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED ^ u64::from(use_rms));
    let mut tensors = HashMap::new();

    // InternViT weights
    tensors.insert(
        "vision_model.embeddings.patch_embedding.weight".to_string(),
        rand_tensor(&mut rng, &[V_HIDDEN, 3, PATCH, PATCH], WEIGHT_STD)?,
    );
    tensors.insert(
        "vision_model.embeddings.patch_embedding.bias".to_string(),
        Tensor::zeros(V_HIDDEN, DType::F32, device)?,
    );
    let side = IMG_SIZE / PATCH;
    tensors.insert(
        "vision_model.embeddings.class_embedding".to_string(),
        rand_tensor(&mut rng, &[1, 1, V_HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "vision_model.embeddings.position_embedding".to_string(),
        rand_tensor(&mut rng, &[1, side * side + 1, V_HIDDEN], WEIGHT_STD)?,
    );
    for l in 0..2 {
        let vp = format!("vision_model.encoder.layers.{l}");
        for ln in ["norm1", "norm2"] {
            tensors.insert(
                format!("{vp}.{ln}.weight"),
                Tensor::ones(V_HIDDEN, DType::F32, device)?,
            );
            if !use_rms {
                tensors.insert(
                    format!("{vp}.{ln}.bias"),
                    Tensor::zeros(V_HIDDEN, DType::F32, device)?,
                );
            }
        }
        tensors.insert(
            format!("{vp}.attn.qkv.weight"),
            rand_tensor(&mut rng, &[V_HIDDEN * 3, V_HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{vp}.attn.qkv.bias"),
            Tensor::zeros(V_HIDDEN * 3, DType::F32, device)?,
        );
        tensors.insert(
            format!("{vp}.attn.proj.weight"),
            rand_tensor(&mut rng, &[V_HIDDEN, V_HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{vp}.attn.proj.bias"),
            Tensor::zeros(V_HIDDEN, DType::F32, device)?,
        );
        if qk_norm {
            tensors.insert(
                format!("{vp}.attn.q_norm.weight"),
                Tensor::ones(V_HIDDEN, DType::F32, device)?,
            );
            tensors.insert(
                format!("{vp}.attn.k_norm.weight"),
                Tensor::ones(V_HIDDEN, DType::F32, device)?,
            );
        }
        tensors.insert(
            format!("{vp}.ls1"),
            Tensor::ones(V_HIDDEN, DType::F32, device)?,
        );
        tensors.insert(
            format!("{vp}.ls2"),
            Tensor::ones(V_HIDDEN, DType::F32, device)?,
        );
        tensors.insert(
            format!("{vp}.mlp.fc1.weight"),
            rand_tensor(&mut rng, &[V_INTER, V_HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{vp}.mlp.fc1.bias"),
            Tensor::zeros(V_INTER, DType::F32, device)?,
        );
        tensors.insert(
            format!("{vp}.mlp.fc2.weight"),
            rand_tensor(&mut rng, &[V_HIDDEN, V_INTER], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{vp}.mlp.fc2.bias"),
            Tensor::zeros(V_HIDDEN, DType::F32, device)?,
        );
    }

    // mlp1 projector: LayerNorm(0) -> Linear(1) -> GELU -> Linear(3)
    let merged = V_HIDDEN * 4;
    tensors.insert(
        "mlp1.0.weight".to_string(),
        Tensor::ones(merged, DType::F32, device)?,
    );
    tensors.insert(
        "mlp1.0.bias".to_string(),
        Tensor::zeros(merged, DType::F32, device)?,
    );
    tensors.insert(
        "mlp1.1.weight".to_string(),
        rand_tensor(&mut rng, &[HIDDEN, merged], WEIGHT_STD)?,
    );
    tensors.insert(
        "mlp1.1.bias".to_string(),
        Tensor::zeros(HIDDEN, DType::F32, device)?,
    );
    tensors.insert(
        "mlp1.3.weight".to_string(),
        rand_tensor(&mut rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "mlp1.3.bias".to_string(),
        Tensor::zeros(HIDDEN, DType::F32, device)?,
    );

    // InternLM2 text decoder under language_model.
    tensors.insert(
        "language_model.model.tok_embeddings.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "language_model.model.norm.weight".to_string(),
        Tensor::ones(HIDDEN, DType::F32, device)?,
    );
    tensors.insert(
        "language_model.output.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    let qkv_dim = (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM;
    for l in 0..LAYERS {
        let lp = format!("language_model.model.layers.{l}");
        tensors.insert(
            format!("{lp}.attention_norm.weight"),
            Tensor::ones(HIDDEN, DType::F32, device)?,
        );
        tensors.insert(
            format!("{lp}.ffn_norm.weight"),
            Tensor::ones(HIDDEN, DType::F32, device)?,
        );
        tensors.insert(
            format!("{lp}.attention.wqkv.weight"),
            rand_tensor(&mut rng, &[qkv_dim, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{lp}.attention.wo.weight"),
            rand_tensor(&mut rng, &[HIDDEN, Q_HEADS * HEAD_DIM], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{lp}.feed_forward.w1.weight"),
            rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{lp}.feed_forward.w2.weight"),
            rand_tensor(&mut rng, &[HIDDEN, INTERMEDIATE], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{lp}.feed_forward.w3.weight"),
            rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
        );
    }

    Ok(inference_quant::ShardedSafeTensors::wrap(
        tensors,
        DType::F32,
        device.clone(),
    ))
}

#[test]
fn internvl_tiny_300m_and_6b_variants() -> anyhow::Result<()> {
    for arch in ["InternVLChatModel", "InternVLForConditionalGeneration"] {
        assert_eq!(
            MultimodalLoaderType::from_causal_lm_name(arch)?,
            MultimodalLoaderType::InternVl
        );
    }

    let device = Device::Cpu;
    let loader = InternVlLoader;
    for (use_rms, qk_norm) in [(false, false), (true, true)] {
        let cfg_json = internvl_config_json(use_rms, qk_norm).to_string();
        let sizes = loader.layer_sizes_in_bytes(&cfg_json, DType::F32, 1.into(), None)?;
        assert_eq!(sizes.len(), LAYERS);
        assert!(sizes[0] > 0 && sizes[0] == sizes[1]);

        let cfg: InternVlConfig = serde_json::from_str(&cfg_json)?;
        let vb = synthetic_vb(&device, use_rms, qk_norm)?;
        let model = InternVlModel::new(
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

        let mut rng = StdRng::seed_from_u64(0xBEEF);
        let pixel_values = rand_tensor(&mut rng, &[1, 3, IMG_SIZE, IMG_SIZE], 0.1)?;
        // 4 merged image tokens + 2 text tokens
        let input_ids = Tensor::from_slice(
            &[1u32, IMAGE_TOK, IMAGE_TOK, IMAGE_TOK, IMAGE_TOK, 7],
            (1, 6),
            &device,
        )?;
        let seqlen_offsets = [0usize];
        let context_lens = [(5usize, 1)];
        let position_ids = [0usize];
        let flash_params = FlashParams::empty(false);
        let mut ctx = ModelForwardContext::new(
            &seqlen_offsets,
            &context_lens,
            &position_ids,
            None,
            &flash_params,
        );
        let logits = model.forward(&input_ids, Some(pixel_values), &mut ctx)?;
        assert_eq!(logits.dims3()?, (1, 1, VOCAB));
        assert!(
            logits
                .flatten_all()?
                .to_vec1::<f32>()?
                .iter()
                .all(|v| v.is_finite())
        );
    }
    Ok(())
}

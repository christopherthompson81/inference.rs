//! Tiny random-weight HunyuanVL (`HunYuanVLForConditionalGeneration`): verifies the
//! native-resolution ViT with bilinearly interpolated 2D learned position embeddings,
//! conv patch merger (2x2 stride-2 conv -> 1x1 conv -> linear) with `image_newline`,
//! `image_begin`, and `image_end` embeddings, and the HunYuan dense text decoder with
//! q/k norm and XD-RoPE NTK alpha scaling.

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_other::hunyuan_vl::{HunYuanVLConfig, HunYuanVLModel};
use inference_models_other::loaders::HunYuanVLLoader;
use inference_nn::attention::FlashParams;
use inference_nn::device_map::{AutoDeviceMapParams, DummyDeviceMapper};
use inference_nn::loaders::{DeviceMappedModelLoader, MultimodalLoaderType, MultimodalModelLoader};
use inference_nn::model::{ModelForwardContext, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::rand_tensor;

const V_HIDDEN: usize = 16;
const V_INTER: usize = 32;
const V_LAYERS: usize = 1;
const V_HEADS: usize = 2;
const V_PATCH: usize = 4;
const V_IMG_SIZE: usize = 8; // base grid = 2x2; after 2x2 merge -> 1x1 + newline + begin + end = 4 tokens
const SPATIAL_MERGE: usize = 2;

const LAYERS: usize = 2;
const VOCAB: usize = 266;
const IMAGE_TOKEN_ID: u32 = 265;
const HIDDEN: usize = 32;
const INTERMEDIATE: usize = 64;
const HEADS: usize = 2;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = HIDDEN / HEADS;
const WEIGHT_SEED: u64 = 0x4859_564c;
const WEIGHT_STD: f32 = 0.06;

fn tiny_config_json() -> serde_json::Value {
    let vision_config = serde_json::json!({
        "hidden_size": V_HIDDEN,
        "intermediate_size": V_INTER,
        "num_hidden_layers": V_LAYERS,
        "num_attention_heads": V_HEADS,
        "num_channels": 3,
        "patch_size": V_PATCH,
        "image_size": V_IMG_SIZE,
        "spatial_merge_size": SPATIAL_MERGE,
        "rms_norm_eps": 1e-5,
        "add_newline": 1
    });
    let text_config = serde_json::json!({
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "hidden_act": "silu",
        "rope_scaling": {
            "type": "xdrope",
            "alpha": 1000.0,
            "xdrope_section": [4, 4, 4, 4]
        },
        "attention_bias": false,
        "mlp_bias": false,
        "tie_word_embeddings": false
    });
    serde_json::json!({
        "architectures": ["HunYuanVLForConditionalGeneration"],
        "model_type": "hunyuan_vl",
        "image_token_id": IMAGE_TOKEN_ID,
        "vision_config": vision_config,
        "text_config": text_config
    })
}

fn synthetic_vb(device: &Device) -> anyhow::Result<inference_quant::ShardedVarBuilder> {
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED);
    let mut tensors = HashMap::new();
    let base_grid = V_IMG_SIZE / V_PATCH;

    // Vision tower (`vision_tower.*`)
    tensors.insert(
        "vision_tower.patch_embedding.weight".to_string(),
        rand_tensor(&mut rng, &[V_HIDDEN, 3, V_PATCH, V_PATCH], WEIGHT_STD)?,
    );
    tensors.insert(
        "vision_tower.patch_embedding.bias".to_string(),
        rand_tensor(&mut rng, &[V_HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "vision_tower.position_embedding".to_string(),
        rand_tensor(&mut rng, &[base_grid * base_grid, V_HIDDEN], WEIGHT_STD)?,
    );
    for l in 0..V_LAYERS {
        let p = format!("vision_tower.layers.{l}");
        for ln in ["layer_norm1", "layer_norm2"] {
            tensors.insert(
                format!("{p}.{ln}.weight"),
                Tensor::ones(V_HIDDEN, DType::F32, device)?,
            );
            tensors.insert(
                format!("{p}.{ln}.bias"),
                Tensor::zeros(V_HIDDEN, DType::F32, device)?,
            );
        }
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            tensors.insert(
                format!("{p}.self_attn.{proj}.weight"),
                rand_tensor(&mut rng, &[V_HIDDEN, V_HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{p}.self_attn.{proj}.bias"),
                rand_tensor(&mut rng, &[V_HIDDEN], WEIGHT_STD)?,
            );
        }
        tensors.insert(
            format!("{p}.mlp.fc1.weight"),
            rand_tensor(&mut rng, &[V_INTER, V_HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.fc1.bias"),
            rand_tensor(&mut rng, &[V_INTER], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.fc2.weight"),
            rand_tensor(&mut rng, &[V_HIDDEN, V_INTER], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{p}.mlp.fc2.bias"),
            rand_tensor(&mut rng, &[V_HIDDEN], WEIGHT_STD)?,
        );
    }
    tensors.insert(
        "vision_tower.post_layernorm.weight".to_string(),
        Tensor::ones(V_HIDDEN, DType::F32, device)?,
    );
    tensors.insert(
        "vision_tower.post_layernorm.bias".to_string(),
        Tensor::zeros(V_HIDDEN, DType::F32, device)?,
    );
    let m = "vision_tower.merger";
    tensors.insert(
        format!("{m}.before_conv.weight"),
        rand_tensor(
            &mut rng,
            &[V_HIDDEN, V_HIDDEN, SPATIAL_MERGE, SPATIAL_MERGE],
            WEIGHT_STD,
        )?,
    );
    tensors.insert(
        format!("{m}.before_conv.bias"),
        rand_tensor(&mut rng, &[V_HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{m}.after_conv.weight"),
        rand_tensor(&mut rng, &[V_HIDDEN, V_HIDDEN, 1, 1], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{m}.after_conv.bias"),
        rand_tensor(&mut rng, &[V_HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{m}.proj.weight"),
        rand_tensor(&mut rng, &[HIDDEN, V_HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{m}.proj.bias"),
        rand_tensor(&mut rng, &[HIDDEN], WEIGHT_STD)?,
    );
    for emb in ["image_newline", "image_begin", "image_end"] {
        tensors.insert(
            format!("{m}.{emb}"),
            rand_tensor(&mut rng, &[HIDDEN], WEIGHT_STD)?,
        );
    }

    // Language model (`language_model.*`)
    tensors.insert(
        "language_model.model.embed_tokens.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "language_model.model.norm.weight".to_string(),
        Tensor::ones(HIDDEN, DType::F32, device)?,
    );
    tensors.insert(
        "language_model.lm_head.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    for l in 0..LAYERS {
        let p = format!("language_model.model.layers.{l}");
        tensors.insert(
            format!("{p}.input_layernorm.weight"),
            Tensor::ones(HIDDEN, DType::F32, device)?,
        );
        tensors.insert(
            format!("{p}.post_attention_layernorm.weight"),
            Tensor::ones(HIDDEN, DType::F32, device)?,
        );
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            tensors.insert(
                format!("{p}.self_attn.{proj}.weight"),
                rand_tensor(&mut rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
            );
        }
        for qk in ["query_layernorm", "key_layernorm"] {
            tensors.insert(
                format!("{p}.self_attn.{qk}.weight"),
                Tensor::ones(HEAD_DIM, DType::F32, device)?,
            );
        }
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

    Ok(inference_quant::ShardedSafeTensors::wrap(
        tensors,
        DType::F32,
        device.clone(),
    ))
}

fn forward_once(
    cfg: &HunYuanVLConfig,
    device: &Device,
    input_ids: &Tensor,
    pixel_values: Option<Tensor>,
) -> anyhow::Result<Vec<f32>> {
    let vb = synthetic_vb(device)?;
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
    let model = HunYuanVLModel::new(cfg, vb, true, metadata, AttentionImplementation::Eager)?;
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
    let logits = model.forward(input_ids, pixel_values, &mut ctx)?;
    let last = logits.narrow(1, logits.dim(1)? - 1, 1)?.flatten_all()?;
    Ok(last.to_vec1::<f32>()?)
}

#[test]
fn hunyuan_vl_loader_metadata_and_image_sensitivity() -> anyhow::Result<()> {
    let config_str = tiny_config_json().to_string();
    let loader = HunYuanVLLoader;
    assert_eq!(loader.num_layers(&config_str)?, LAYERS);
    assert!(loader.supports_paged_attention(&config_str));
    assert!(loader.supports_encoder_cache(&config_str));
    assert_eq!(loader.model_config(&config_str)?.num_layers(), LAYERS);
    let layer_sizes = loader.layer_sizes_in_bytes(&config_str, DType::F32, 1.into(), None)?;
    assert_eq!(layer_sizes.len(), LAYERS);
    assert!(layer_sizes[0] > 0);
    let non_mapped =
        loader.non_mapped_size_in_bytes(&config_str, DType::F32, 1.into(), None, None)?;
    assert!(non_mapped > 0);
    let max_act = loader.mapped_max_act_size_elems(
        &config_str,
        &AutoDeviceMapParams::Multimodal {
            max_seq_len: 16,
            max_batch_size: 1,
            max_image_shape: (V_IMG_SIZE, V_IMG_SIZE),
            max_num_images: 1,
        },
    )?;
    assert!(max_act > 0);
    assert_eq!(
        MultimodalLoaderType::from_causal_lm_name("HunYuanVLForConditionalGeneration")?,
        MultimodalLoaderType::HunYuanVL
    );

    let cfg: HunYuanVLConfig = serde_json::from_str(&config_str)?;
    let device = Device::Cpu;
    // base_grid=2x2 -> after 2x2 merge: 1x1 + newline + begin + end = 4 tokens
    let input_ids = Tensor::new(
        &[
            1u32,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
            2u32,
        ],
        &device,
    )?
    .unsqueeze(0)?;
    let img_a = Tensor::zeros((1, 3, V_IMG_SIZE, V_IMG_SIZE), DType::F32, &device)?;
    let img_b = Tensor::ones((1, 3, V_IMG_SIZE, V_IMG_SIZE), DType::F32, &device)?;

    let logits_text = forward_once(&cfg, &device, &input_ids, None)?;
    let logits_a = forward_once(&cfg, &device, &input_ids, Some(img_a))?;
    let logits_b = forward_once(&cfg, &device, &input_ids, Some(img_b))?;
    assert_eq!(logits_a.len(), VOCAB);
    assert!(logits_a.iter().all(|v| v.is_finite()));
    assert!(logits_b.iter().all(|v| v.is_finite()));
    assert_ne!(
        logits_text, logits_a,
        "image features must replace image token embeddings"
    );
    assert_ne!(
        logits_a, logits_b,
        "different images must produce different output logits"
    );

    // Test interpolated native-resolution position embeddings (16x16 -> 4x4 -> 2x2 merged + 2 newlines + begin + end = 8 tokens)
    let mut ids_hi = vec![1u32];
    ids_hi.extend([IMAGE_TOKEN_ID; 8]);
    ids_hi.push(2u32);
    let input_hi = Tensor::new(ids_hi.as_slice(), &device)?.unsqueeze(0)?;
    let img_hi = Tensor::ones((1, 3, 16, 16), DType::F32, &device)?;
    let logits_hi = forward_once(&cfg, &device, &input_hi, Some(img_hi))?;
    assert_eq!(logits_hi.len(), VOCAB);
    assert!(logits_hi.iter().all(|v| v.is_finite()));
    Ok(())
}

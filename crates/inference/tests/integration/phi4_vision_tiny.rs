//! Tiny random-weight Microsoft Phi-4-reasoning-vision (`Phi4ForCausalLMV`, `phi4-siglip`):
//! verifies SigLIP2 NaFlex vision tower (Linear patch embedding, bilinearly resized 2D position
//! embeddings, stops at `hidden_states[-2]`), `mlp2x_gelu` projector (`mm_projector.0` / `.2`),
//! and plain Phi-3 text decoder (fused `qkv_proj` and `gate_up_proj`).

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_phi::loaders::Phi4VisionLoader;
use inference_models_phi::phi4_vision::{Phi4VisionConfig, Phi4VisionModel};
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
const V_LAYERS: usize = 3; // only first 2 run (hidden_states[-2])
const PATCH: usize = 2;
const BASE_SIDE: usize = 2; // 2x2 learned pos embed resized to 3x2 target grid
const IMAGE_TOK: u32 = 120;
const WEIGHT_SEED: u64 = 0x5048_4934;
const WEIGHT_STD: f32 = 0.06;

fn phi4_vision_config_json() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["Phi4ForCausalLMV"],
        "model_type": "phi4-siglip",
        "image_token_id": IMAGE_TOK,
        "vision_config": {
            "hidden_size": V_HIDDEN,
            "intermediate_size": V_INTER,
            "num_hidden_layers": V_LAYERS,
            "num_attention_heads": V_HEADS,
            "num_channels": 3,
            "patch_size": PATCH,
            "base_grid_side": BASE_SIDE,
            "min_num_patches": 4,
            "max_num_patches": 64,
            "layer_norm_eps": 1e-6
        },
        "text_config": {
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": INTERMEDIATE,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": Q_HEADS,
            "num_key_value_heads": KV_HEADS,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0
        }
    })
}

fn synthetic_vb(device: &Device) -> anyhow::Result<inference_quant::ShardedVarBuilder> {
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED);
    let mut tensors = HashMap::new();

    // Vision tower (only layers 0..V_LAYERS-1 are loaded to match hidden_states[-2])
    let patch_dim = PATCH * PATCH * 3;
    tensors.insert(
        "model.vision_tower.embeddings.patch_embedding.weight".to_string(),
        rand_tensor(&mut rng, &[V_HIDDEN, patch_dim], WEIGHT_STD)?,
    );
    tensors.insert(
        "model.vision_tower.embeddings.patch_embedding.bias".to_string(),
        Tensor::zeros(V_HIDDEN, DType::F32, device)?,
    );
    tensors.insert(
        "model.vision_tower.embeddings.position_embedding.weight".to_string(),
        rand_tensor(&mut rng, &[BASE_SIDE * BASE_SIDE, V_HIDDEN], WEIGHT_STD)?,
    );
    for l in 0..(V_LAYERS - 1) {
        let vp = format!("model.vision_tower.encoder.layers.{l}");
        for ln in ["layer_norm1", "layer_norm2"] {
            tensors.insert(
                format!("{vp}.{ln}.weight"),
                Tensor::ones(V_HIDDEN, DType::F32, device)?,
            );
            tensors.insert(
                format!("{vp}.{ln}.bias"),
                Tensor::zeros(V_HIDDEN, DType::F32, device)?,
            );
        }
        for name in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            tensors.insert(
                format!("{vp}.self_attn.{name}.weight"),
                rand_tensor(&mut rng, &[V_HIDDEN, V_HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{vp}.self_attn.{name}.bias"),
                Tensor::zeros(V_HIDDEN, DType::F32, device)?,
            );
        }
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

    // mlp2x_gelu projector (mm_projector.0 / .2)
    tensors.insert(
        "model.mm_projector.0.weight".to_string(),
        rand_tensor(&mut rng, &[HIDDEN, V_HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "model.mm_projector.0.bias".to_string(),
        Tensor::zeros(HIDDEN, DType::F32, device)?,
    );
    tensors.insert(
        "model.mm_projector.2.weight".to_string(),
        rand_tensor(&mut rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "model.mm_projector.2.bias".to_string(),
        Tensor::zeros(HIDDEN, DType::F32, device)?,
    );

    // Phi-3 layout text decoder (model.layers.* + lm_head)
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
    let qkv_dim = (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM;
    for l in 0..LAYERS {
        let lp = format!("model.layers.{l}");
        tensors.insert(
            format!("{lp}.input_layernorm.weight"),
            Tensor::ones(HIDDEN, DType::F32, device)?,
        );
        tensors.insert(
            format!("{lp}.post_attention_layernorm.weight"),
            Tensor::ones(HIDDEN, DType::F32, device)?,
        );
        tensors.insert(
            format!("{lp}.self_attn.qkv_proj.weight"),
            rand_tensor(&mut rng, &[qkv_dim, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{lp}.self_attn.o_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, Q_HEADS * HEAD_DIM], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{lp}.mlp.gate_up_proj.weight"),
            rand_tensor(&mut rng, &[INTERMEDIATE * 2, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{lp}.mlp.down_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, INTERMEDIATE], WEIGHT_STD)?,
        );
    }

    Ok(inference_quant::ShardedSafeTensors::wrap(
        tensors,
        DType::F32,
        device.clone(),
    ))
}

#[test]
fn phi4_vision_tiny_forward_and_naflex_resize() -> anyhow::Result<()> {
    assert_eq!(
        MultimodalLoaderType::from_causal_lm_name("Phi4ForCausalLMV")?,
        MultimodalLoaderType::Phi4Vision
    );

    let cfg_json = phi4_vision_config_json().to_string();
    let loader = Phi4VisionLoader;
    let sizes = loader.layer_sizes_in_bytes(&cfg_json, DType::F32, 1.into(), None)?;
    assert_eq!(sizes.len(), LAYERS);
    assert!(sizes[0] > 0 && sizes[0] == sizes[1]);

    let cfg: Phi4VisionConfig = serde_json::from_str(&cfg_json)?;
    assert_eq!(cfg.vision_config.active_layers(), V_LAYERS - 1);

    let device = Device::Cpu;
    let vb = synthetic_vb(&device)?;
    let model = Phi4VisionModel::new(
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

    // Target patch grid 3x2 = 6 patches (resized from 2x2 base grid).
    let mut rng = StdRng::seed_from_u64(0xCAFE);
    let patches = rand_tensor(&mut rng, &[1, 6, PATCH * PATCH * 3], 0.1)?;
    let input_ids = Tensor::from_slice(
        &[
            1u32, IMAGE_TOK, IMAGE_TOK, IMAGE_TOK, IMAGE_TOK, IMAGE_TOK, IMAGE_TOK, 7,
        ],
        (1, 8),
        &device,
    )?;
    let seqlen_offsets = [0usize];
    let context_lens = [(7usize, 1)];
    let position_ids = [0usize];
    let flash_params = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(
        &seqlen_offsets,
        &context_lens,
        &position_ids,
        None,
        &flash_params,
    );
    let logits = model.forward(&input_ids, Some(patches), Some((3, 2)), &mut ctx)?;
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

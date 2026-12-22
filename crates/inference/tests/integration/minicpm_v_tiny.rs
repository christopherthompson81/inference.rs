//! Tiny random-weight OpenBMB MiniCPM-V 4.6 / 4.7 / MiniCPM-OCR 1.0:
//! verifies SigLIP body + optional mid-layer 2x2 window ViT merger (`insert_layer_id`, skipped
//! in `"4x"` mode) + final erf-GELU `DownsampleMLP` merger over dense and MoE Qwen3.5-layout
//! text decoders.

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_qwen::loaders::MiniCpmVLoader;
use inference_models_qwen::minicpm_v::{MiniCpmVConfig, MiniCpmVModel};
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
const IMG_SIZE: usize = 8; // 4x4 patches
const IMAGE_TOK: u32 = 120;
const EXPERTS: usize = 4;
const WEIGHT_SEED: u64 = 0x4350_4D56;
const WEIGHT_STD: f32 = 0.06;

fn insert_downsample_weights(
    tensors: &mut HashMap<String, Tensor>,
    rng: &mut StdRng,
    prefix: &str,
    in_h: usize,
    out_d: usize,
    device: &Device,
) -> anyhow::Result<()> {
    let merged = in_h * 4;
    tensors.insert(
        format!("{prefix}.norm.weight"),
        Tensor::ones(merged, DType::F32, device)?,
    );
    tensors.insert(
        format!("{prefix}.norm.bias"),
        Tensor::zeros(merged, DType::F32, device)?,
    );
    tensors.insert(
        format!("{prefix}.fc1.weight"),
        rand_tensor(rng, &[out_d, merged], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{prefix}.fc1.bias"),
        Tensor::zeros(out_d, DType::F32, device)?,
    );
    tensors.insert(
        format!("{prefix}.fc2.weight"),
        rand_tensor(rng, &[out_d, out_d], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{prefix}.fc2.bias"),
        Tensor::zeros(out_d, DType::F32, device)?,
    );
    Ok(())
}

fn synthetic_vb(
    device: &Device,
    four_x_mode: bool,
    moe: bool,
) -> anyhow::Result<inference_quant::ShardedVarBuilder> {
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED ^ u64::from(moe));
    let mut tensors = HashMap::new();

    // Vision tower
    tensors.insert(
        "vision_tower.embeddings.patch_embedding.weight".to_string(),
        rand_tensor(&mut rng, &[V_HIDDEN, 3, PATCH, PATCH], WEIGHT_STD)?,
    );
    tensors.insert(
        "vision_tower.embeddings.patch_embedding.bias".to_string(),
        Tensor::zeros(V_HIDDEN, DType::F32, device)?,
    );
    let side = IMG_SIZE / PATCH;
    tensors.insert(
        "vision_tower.embeddings.position_embedding.weight".to_string(),
        rand_tensor(&mut rng, &[1, side * side, V_HIDDEN], WEIGHT_STD)?,
    );
    for l in 0..2 {
        let vp = format!("vision_tower.encoder.layers.{l}");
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
    if !four_x_mode {
        tensors.insert(
            "vision_tower.mid_merger.norm.weight".to_string(),
            Tensor::ones(V_HIDDEN, DType::F32, device)?,
        );
        tensors.insert(
            "vision_tower.mid_merger.norm.bias".to_string(),
            Tensor::zeros(V_HIDDEN, DType::F32, device)?,
        );
        for name in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            tensors.insert(
                format!("vision_tower.mid_merger.attn.{name}.weight"),
                rand_tensor(&mut rng, &[V_HIDDEN, V_HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("vision_tower.mid_merger.attn.{name}.bias"),
                Tensor::zeros(V_HIDDEN, DType::F32, device)?,
            );
        }
        insert_downsample_weights(
            &mut tensors,
            &mut rng,
            "vision_tower.mid_merger.downsample",
            V_HIDDEN,
            V_HIDDEN,
            device,
        )?;
    }
    insert_downsample_weights(
        &mut tensors,
        &mut rng,
        "vision_tower.final_merger",
        V_HIDDEN,
        HIDDEN,
        device,
    )?;

    // Language model under model.language_model.*
    tensors.insert(
        "model.language_model.embed_tokens.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "model.language_model.norm.weight".to_string(),
        Tensor::ones(HIDDEN, DType::F32, device)?,
    );
    tensors.insert(
        "lm_head.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    for l in 0..LAYERS {
        let lp = format!("model.language_model.layers.{l}");
        tensors.insert(
            format!("{lp}.input_layernorm.weight"),
            Tensor::ones(HIDDEN, DType::F32, device)?,
        );
        tensors.insert(
            format!("{lp}.post_attention_layernorm.weight"),
            Tensor::ones(HIDDEN, DType::F32, device)?,
        );
        tensors.insert(
            format!("{lp}.self_attn.q_proj.weight"),
            rand_tensor(&mut rng, &[Q_HEADS * HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{lp}.self_attn.k_proj.weight"),
            rand_tensor(&mut rng, &[KV_HEADS * HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{lp}.self_attn.v_proj.weight"),
            rand_tensor(&mut rng, &[KV_HEADS * HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{lp}.self_attn.o_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, Q_HEADS * HEAD_DIM], WEIGHT_STD)?,
        );
        if moe {
            tensors.insert(
                format!("{lp}.mlp.gate.weight"),
                rand_tensor(&mut rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
            );
            for e in 0..EXPERTS {
                tensors.insert(
                    format!("{lp}.mlp.experts.{e}.gate_proj.weight"),
                    rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
                );
                tensors.insert(
                    format!("{lp}.mlp.experts.{e}.up_proj.weight"),
                    rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
                );
                tensors.insert(
                    format!("{lp}.mlp.experts.{e}.down_proj.weight"),
                    rand_tensor(&mut rng, &[HIDDEN, INTERMEDIATE], WEIGHT_STD)?,
                );
            }
        } else {
            tensors.insert(
                format!("{lp}.mlp.gate_proj.weight"),
                rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{lp}.mlp.up_proj.weight"),
                rand_tensor(&mut rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{lp}.mlp.down_proj.weight"),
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
fn minicpm_v_tiny_mid_merger_and_4x_moe() -> anyhow::Result<()> {
    for arch in [
        "MiniCPMV4_6ForConditionalGeneration",
        "MiniCPMV4_7ForConditionalGeneration",
        "MiniCPMOcrForConditionalGeneration",
    ] {
        assert_eq!(
            MultimodalLoaderType::from_causal_lm_name(arch)?,
            MultimodalLoaderType::MiniCpmV
        );
    }

    let device = Device::Cpu;
    let loader = MiniCpmVLoader;

    // Case 1: mid-layer merger (4x4 -> 2x2 -> 1x1 = 1 image token) + dense text
    // Case 2: "4x" mode (4x4 -> 2x2 = 4 image tokens) + MoE text (qwen3_5_moe_text)
    for (four_x_mode, moe, expected_img_tokens) in [(false, false, 1usize), (true, true, 4usize)] {
        let cfg_json = serde_json::json!({
            "image_token_id": IMAGE_TOK,
            "rope_zyxt": moe,
            "vision_config": {
                "hidden_size": V_HIDDEN,
                "intermediate_size": V_INTER,
                "num_hidden_layers": 2,
                "num_attention_heads": V_HEADS,
                "num_channels": 3,
                "patch_size": PATCH,
                "image_size": IMG_SIZE,
                "layer_norm_eps": 1e-6,
                "insert_layer_id": 0,
                "four_x_mode": four_x_mode
            },
            "text_config": {
                "model_type": if moe { "qwen3_5_moe_text" } else { "qwen3_5_text" },
                "vocab_size": VOCAB,
                "hidden_size": HIDDEN,
                "intermediate_size": INTERMEDIATE,
                "num_hidden_layers": LAYERS,
                "num_attention_heads": Q_HEADS,
                "num_key_value_heads": KV_HEADS,
                "head_dim": HEAD_DIM,
                "max_position_embeddings": 64,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "n_routed_experts": if moe { EXPERTS } else { 0 },
                "num_experts_per_tok": if moe { 2 } else { 0 },
                "moe_intermediate_size": INTERMEDIATE
            }
        })
        .to_string();

        let sizes = loader.layer_sizes_in_bytes(&cfg_json, DType::F32, 1.into(), None)?;
        assert_eq!(sizes.len(), LAYERS);
        assert!(sizes[0] > 0);

        let cfg: MiniCpmVConfig = serde_json::from_str(&cfg_json)?;
        assert_eq!(cfg.vision_config.has_mid_merger(), !four_x_mode);
        assert_eq!(cfg.text_config.is_moe(), moe);

        let vb = synthetic_vb(&device, four_x_mode, moe)?;
        let model = MiniCpmVModel::new(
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

        let mut rng = StdRng::seed_from_u64(0x1234);
        let pixel_values = rand_tensor(&mut rng, &[1, 3, IMG_SIZE, IMG_SIZE], 0.1)?;
        let mut ids = vec![1u32];
        ids.extend(std::iter::repeat_n(IMAGE_TOK, expected_img_tokens));
        ids.push(7);
        let total = ids.len();
        let input_ids = Tensor::from_vec(ids, (1, total), &device)?;
        let seqlen_offsets = [0usize];
        let context_lens = [(total - 1, 1)];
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

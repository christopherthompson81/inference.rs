//! Tiny random-weight Mistral Small 4 VL (`Mistral3ForConditionalGeneration` with
//! `text_config.model_type == "mistral4"`): verifies shared Pixtral vision tower + projector
//! wired into `Mistral4` MLA MoE stacked experts, multimodal auto-dispatch, and image sensitivity.

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_deepseek::loaders::MistralSmall4Loader;
use inference_models_deepseek::mistral4::{MistralSmall4Config, MistralSmall4Model};
use inference_nn::attention::FlashParams;
use inference_nn::device_map::{AutoDeviceMapParams, DummyDeviceMapper};
use inference_nn::loaders::{DeviceMappedModelLoader, MultimodalLoaderType, MultimodalModelLoader};
use inference_nn::model::{ModelForwardContext, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_nn::vision::mistral3::Mistral3SpecificArgs;
use inference_quant::ShardedVarBuilder;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::rand_tensor;

const V_HIDDEN: usize = 16;
const V_INTER: usize = 32;
const V_LAYERS: usize = 1;
const V_HEADS: usize = 2;
const V_PATCH: usize = 4;
const V_IMG_SIZE: usize = 8;
const SPATIAL_MERGE: usize = 2;

const LAYERS: usize = 2;
const VOCAB: usize = 266;
const IMAGE_TOKEN_ID: usize = 265;
const HIDDEN: usize = 32;
const EXPERTS: usize = 4;
const MOE_INTERMEDIATE: usize = 64;
const WEIGHT_SEED: u64 = 0x5404_0001;
const WEIGHT_STD: f32 = 0.06;

fn tiny_config_json(arch: &str) -> serde_json::Value {
    let vision_config = serde_json::json!({
        "hidden_size": V_HIDDEN,
        "num_channels": 3,
        "image_size": V_IMG_SIZE,
        "patch_size": V_PATCH,
        "rope_theta": 10000.0,
        "intermediate_size": V_INTER,
        "num_hidden_layers": V_LAYERS,
        "num_attention_heads": V_HEADS,
        "head_dim": V_HIDDEN / V_HEADS,
        "hidden_act": "silu"
    });
    let text_config = serde_json::json!({
        "model_type": "mistral4",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": 64,
        "moe_intermediate_size": MOE_INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": 2,
        "n_shared_experts": 1,
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": 2,
        "routed_scaling_factor": 1.0,
        "first_k_dense_replace": 0,
        "moe_layer_freq": 1,
        "norm_topk_prob": true,
        "hidden_act": "silu",
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": false,
        "q_lora_rank": 16,
        "kv_lora_rank": 16,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 16,
        "v_head_dim": 16,
        "attention_bias": false,
        "rope_parameters": {
            "rope_type": "yarn",
            "rope_theta": 1_000_000.0,
            "factor": 128.0,
            "original_max_position_embeddings": 4,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "llama_4_scaling_beta": 0.1
        }
    });
    serde_json::json!({
        "architectures": [arch],
        "model_type": "mistral3",
        "image_token_index": IMAGE_TOKEN_ID,
        "multimodal_projector_bias": false,
        "projector_hidden_act": "gelu",
        "spatial_merge_size": SPATIAL_MERGE,
        "vision_feature_layer": -1,
        "vision_config": vision_config,
        "text_config": text_config
    })
}

fn synthetic_vb(device: &Device) -> anyhow::Result<ShardedVarBuilder> {
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED);
    let mut tensors = HashMap::new();

    // Vision tower (`vision_tower.*`)
    tensors.insert(
        "vision_tower.patch_conv.weight".to_string(),
        rand_tensor(&mut rng, &[V_HIDDEN, 3, V_PATCH, V_PATCH], WEIGHT_STD)?,
    );
    tensors.insert(
        "vision_tower.ln_pre.weight".to_string(),
        Tensor::ones(V_HIDDEN, DType::F32, device)?,
    );
    for l in 0..V_LAYERS {
        let p = format!("vision_tower.transformer.layers.{l}");
        tensors.insert(
            format!("{p}.attention_norm.weight"),
            Tensor::ones(V_HIDDEN, DType::F32, device)?,
        );
        tensors.insert(
            format!("{p}.ffn_norm.weight"),
            Tensor::ones(V_HIDDEN, DType::F32, device)?,
        );
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            tensors.insert(
                format!("{p}.attention.{proj}.weight"),
                rand_tensor(&mut rng, &[V_HIDDEN, V_HIDDEN], WEIGHT_STD)?,
            );
        }
        for proj in ["gate_proj", "up_proj"] {
            tensors.insert(
                format!("{p}.feed_forward.{proj}.weight"),
                rand_tensor(&mut rng, &[V_INTER, V_HIDDEN], WEIGHT_STD)?,
            );
        }
        tensors.insert(
            format!("{p}.feed_forward.down_proj.weight"),
            rand_tensor(&mut rng, &[V_HIDDEN, V_INTER], WEIGHT_STD)?,
        );
    }

    // Multimodal projector (`multi_modal_projector.*`)
    tensors.insert(
        "multi_modal_projector.norm.weight".to_string(),
        Tensor::ones(V_HIDDEN, DType::F32, device)?,
    );
    tensors.insert(
        "multi_modal_projector.patch_merger.merging_layer.weight".to_string(),
        rand_tensor(
            &mut rng,
            &[V_HIDDEN, V_HIDDEN * SPATIAL_MERGE * SPATIAL_MERGE],
            WEIGHT_STD,
        )?,
    );
    tensors.insert(
        "multi_modal_projector.linear_1.weight".to_string(),
        rand_tensor(&mut rng, &[HIDDEN, V_HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        "multi_modal_projector.linear_2.weight".to_string(),
        rand_tensor(&mut rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
    );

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
        let a = format!("{p}.self_attn");
        tensors.insert(
            format!("{a}.q_a_proj.weight"),
            rand_tensor(&mut rng, &[16, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.q_a_layernorm.weight"),
            Tensor::ones(16, DType::F32, device)?,
        );
        tensors.insert(
            format!("{a}.q_b_proj.weight"),
            rand_tensor(&mut rng, &[2 * (16 + 16), 16], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.kv_a_proj_with_mqa.weight"),
            rand_tensor(&mut rng, &[16 + 16, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.kv_a_layernorm.weight"),
            Tensor::ones(16, DType::F32, device)?,
        );
        tensors.insert(
            format!("{a}.kv_b_proj.weight"),
            rand_tensor(&mut rng, &[2 * (16 + 16), 16], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.o_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, 2 * 16], WEIGHT_STD)?,
        );

        let m = format!("{p}.mlp");
        tensors.insert(
            format!("{m}.gate.weight"),
            rand_tensor(&mut rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{m}.experts.gate_up_proj"),
            rand_tensor(
                &mut rng,
                &[EXPERTS, 2 * MOE_INTERMEDIATE, HIDDEN],
                WEIGHT_STD,
            )?,
        );
        tensors.insert(
            format!("{m}.experts.down_proj"),
            rand_tensor(&mut rng, &[EXPERTS, HIDDEN, MOE_INTERMEDIATE], WEIGHT_STD)?,
        );
        for proj in ["gate_proj", "up_proj"] {
            tensors.insert(
                format!("{m}.shared_experts.{proj}.weight"),
                rand_tensor(&mut rng, &[MOE_INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
            );
        }
        tensors.insert(
            format!("{m}.shared_experts.down_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, MOE_INTERMEDIATE], WEIGHT_STD)?,
        );
    }

    Ok(inference_quant::ShardedSafeTensors::wrap(
        tensors,
        DType::F32,
        device.clone(),
    ))
}

fn forward_once(
    cfg: &MistralSmall4Config,
    device: &Device,
    input_ids: &Tensor,
    pixel_values: Option<Tensor>,
    image_sizes: Option<Vec<(u32, u32)>>,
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
    let model = MistralSmall4Model::new(cfg, vb, true, metadata, AttentionImplementation::Eager)?;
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
    let args = Mistral3SpecificArgs {
        image_sizes,
        image_hashes: Vec::new(),
        packed_layout: None,
    };
    let logits = model.forward(input_ids, pixel_values, args, &mut ctx)?;
    let last = logits.narrow(1, logits.dim(1)? - 1, 1)?.flatten_all()?;
    Ok(last.to_vec1::<f32>()?)
}

#[test]
fn mistral4_vl_loader_metadata_and_image_sensitivity() -> anyhow::Result<()> {
    let config_str = tiny_config_json("Mistral3ForConditionalGeneration").to_string();
    let loader = MistralSmall4Loader;
    assert_eq!(loader.num_layers(&config_str)?, LAYERS);
    assert!(loader.supports_paged_attention(&config_str));
    assert!(loader.supports_encoder_cache(&config_str));
    assert!(loader.supports_prefix_cacher(&config_str));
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

    let cfg: MistralSmall4Config = serde_json::from_str(&config_str)?;
    let device = Device::Cpu;

    // V_IMG_SIZE=8, V_PATCH=4 => 2x2 patches; SPATIAL_MERGE=2 => 1 merged image token
    let input_ids = Tensor::new(&[1u32, IMAGE_TOKEN_ID as u32, 2u32], &device)?.unsqueeze(0)?;
    let img_a = Tensor::zeros((1, 3, V_IMG_SIZE, V_IMG_SIZE), DType::F32, &device)?;
    let img_b = Tensor::ones((1, 3, V_IMG_SIZE, V_IMG_SIZE), DType::F32, &device)?;
    let sizes = Some(vec![(V_IMG_SIZE as u32, V_IMG_SIZE as u32)]);

    let logits_text = forward_once(&cfg, &device, &input_ids, None, None)?;
    let logits_a = forward_once(&cfg, &device, &input_ids, Some(img_a), sizes.clone())?;
    let logits_b = forward_once(&cfg, &device, &input_ids, Some(img_b), sizes)?;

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
    assert_eq!(
        MultimodalLoaderType::from_causal_lm_name("MistralSmall4ForConditionalGeneration")?,
        MultimodalLoaderType::MistralSmall4
    );
    Ok(())
}

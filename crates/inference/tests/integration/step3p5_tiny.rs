//! Tiny random-weight StepFun Step 3.5 (`Step3p5ForCausalLM`): verifies hybrid full/sliding
//! attention with per-layer head counts, `rope_theta`, and `partial_rotary_factors`; head-wise
//! sigmoid attention gate (`self_attn.g_proj`); zero-centered Q/K RMSNorm; and sigmoid MoE with
//! expert selection bias, shared expert, and per-layer SwiGLU clamps.

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_other::loaders::Step3p5Loader;
use inference_models_other::step3p5::{Step3p5Config, Step3p5Model};
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::loaders::{DeviceMappedModelLoader, NormalLoaderType};
use inference_nn::model::{ModelForwardContext, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::rand_tensor;

const LAYERS: usize = 2; // layer 0: full + dense, layer 1: sliding + MoE
const VOCAB: usize = 128;
const HIDDEN: usize = 32;
const INTERMEDIATE: usize = 64;
const FULL_HEADS: usize = 2;
const SLIDING_HEADS: usize = 4;
const KV_GROUPS: usize = 2;
const HEAD_DIM: usize = 16;
const EXPERTS: usize = 4;
const MOE_INTER: usize = 32;
const WEIGHT_SEED: u64 = 0x57E9_3500;
const WEIGHT_STD: f32 = 0.06;

fn step3p5_config_json() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["Step3p5ForCausalLM"],
        "model_type": "step3p5",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": FULL_HEADS,
        "sliding_num_attention_heads": SLIDING_HEADS,
        "num_attention_groups": KV_GROUPS,
        "head_dim": HEAD_DIM,
        "sliding_window": 2,
        "layer_types": ["full_attention", "sliding_attention"],
        "partial_rotary_factors": [0.5, 1.0],
        "rope_theta": [100000.0, 10000.0],
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5,
        "zero_centered": true,
        "use_head_wise_attn_gate": true,
        "tie_word_embeddings": false,
        "moe_num_experts": EXPERTS,
        "moe_top_k": 2,
        "moe_intermediate_size": MOE_INTER,
        "moe_num_shared_experts": 1,
        "share_expert_dim": MOE_INTER,
        "moe_router_scaling_factor": 3.0,
        "norm_topk_prob": true,
        "first_k_dense_replace": 1,
        "swiglu_limits": 7.0,
        "swiglu_limits_shared": 10.0,
        "num_nextn_predict_layers": 3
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
        Tensor::zeros(HIDDEN, DType::F32, device)?,
    );
    tensors.insert(
        "lm_head.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );

    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        let n_heads = if l == 0 { FULL_HEADS } else { SLIDING_HEADS };
        let q_out = n_heads * HEAD_DIM;
        let kv_out = KV_GROUPS * HEAD_DIM;
        tensors.insert(
            format!("{p}.input_layernorm.weight"),
            Tensor::zeros(HIDDEN, DType::F32, device)?,
        );
        tensors.insert(
            format!("{p}.post_attention_layernorm.weight"),
            Tensor::zeros(HIDDEN, DType::F32, device)?,
        );
        let a = format!("{p}.self_attn");
        tensors.insert(
            format!("{a}.q_proj.weight"),
            rand_tensor(&mut rng, &[q_out, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.k_proj.weight"),
            rand_tensor(&mut rng, &[kv_out, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.v_proj.weight"),
            rand_tensor(&mut rng, &[kv_out, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.o_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, q_out], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.g_proj.weight"),
            rand_tensor(&mut rng, &[n_heads, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.q_norm.weight"),
            Tensor::zeros(HEAD_DIM, DType::F32, device)?,
        );
        tensors.insert(
            format!("{a}.k_norm.weight"),
            Tensor::zeros(HEAD_DIM, DType::F32, device)?,
        );

        if l == 0 {
            let m = format!("{p}.mlp");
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
            let m = format!("{p}.moe");
            tensors.insert(
                format!("{m}.gate.weight"),
                rand_tensor(&mut rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{m}.gate.e_score_correction_bias"),
                Tensor::zeros(EXPERTS, DType::F32, device)?,
            );
            for e in 0..EXPERTS {
                tensors.insert(
                    format!("{m}.experts.{e}.gate_proj.weight"),
                    rand_tensor(&mut rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
                );
                tensors.insert(
                    format!("{m}.experts.{e}.up_proj.weight"),
                    rand_tensor(&mut rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
                );
                tensors.insert(
                    format!("{m}.experts.{e}.down_proj.weight"),
                    rand_tensor(&mut rng, &[HIDDEN, MOE_INTER], WEIGHT_STD)?,
                );
            }
            tensors.insert(
                format!("{m}.share_expert.gate_proj.weight"),
                rand_tensor(&mut rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{m}.share_expert.up_proj.weight"),
                rand_tensor(&mut rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{m}.share_expert.down_proj.weight"),
                rand_tensor(&mut rng, &[HIDDEN, MOE_INTER], WEIGHT_STD)?,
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
fn step3p5_forward_hybrid_heads_partial_rope_gate_and_clamped_moe() -> anyhow::Result<()> {
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("Step3p5ForCausalLM")?,
        NormalLoaderType::Step3p5
    );
    assert_eq!(
        NormalLoaderType::from_model_type("step3p5"),
        Some(NormalLoaderType::Step3p5)
    );

    let cfg_json = step3p5_config_json().to_string();
    let loader = Step3p5Loader;
    assert_eq!(loader.num_layers(&cfg_json)?, LAYERS);
    let layer_sizes = loader.layer_sizes_in_bytes(&cfg_json, DType::F32, 1.into(), None)?;
    assert_eq!(layer_sizes.len(), LAYERS);
    assert!(layer_sizes[1] > layer_sizes[0]);

    let cfg: Step3p5Config = serde_json::from_str(&cfg_json)?;
    assert_eq!(cfg.num_heads_for_layer(0), FULL_HEADS);
    assert_eq!(cfg.num_heads_for_layer(1), SLIDING_HEADS);
    assert!((cfg.partial_rotary_factor_for_layer(0) - 0.5).abs() < f64::EPSILON);
    assert!((cfg.partial_rotary_factor_for_layer(1) - 1.0).abs() < f64::EPSILON);
    assert_eq!(cfg.swiglu_limit_for_layer(1), Some(7.0));
    assert_eq!(cfg.swiglu_limit_shared_for_layer(1), Some(10.0));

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
    let model = Step3p5Model::new(&cfg, vb, metadata, AttentionImplementation::Eager)?;
    let input_ids = Tensor::new(&[1u32, 2u32, 3u32, 4u32], &device)?.unsqueeze(0)?;
    let seqlen_offsets = [0usize];
    let context_lens = [(3usize, 1usize)];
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
fn step3p7_vl_loader_metadata_and_image_sensitivity() -> anyhow::Result<()> {
    use inference_models_other::loaders::Step3p7Loader;
    use inference_models_other::step3p5::vision::{Step3p7Config, Step3p7Model};
    use inference_nn::device_map::AutoDeviceMapParams;
    use inference_nn::loaders::{MultimodalLoaderType, MultimodalModelLoader};

    let v_hidden = 16usize;
    let v_inter = 32usize;
    let v_heads = 2usize;
    let v_patch = 4usize;
    let v_img_size = 16usize; // 4x4 patches -> two stride-2 3x3 conv downsamplers => 1x1 token
    let image_token_id = 127u32;

    let vision_config = serde_json::json!({
        "hidden_size": v_hidden,
        "intermediate_size": v_inter,
        "num_hidden_layers": 1,
        "num_attention_heads": v_heads,
        "num_channels": 3,
        "patch_size": v_patch,
        "image_size": v_img_size,
        "layer_norm_eps": 1e-5
    });
    let text_config = step3p5_config_json();
    let cfg_json = serde_json::json!({
        "architectures": ["Step3p7ForConditionalGeneration"],
        "model_type": "step3p7",
        "image_token_id": image_token_id,
        "vision_config": vision_config,
        "text_config": text_config
    })
    .to_string();

    assert_eq!(
        MultimodalLoaderType::from_causal_lm_name("Step3p7ForConditionalGeneration")?,
        MultimodalLoaderType::Step3p7
    );
    let loader = Step3p7Loader;
    assert_eq!(loader.num_layers(&cfg_json)?, LAYERS);
    assert!(!loader.supports_paged_attention(&cfg_json));
    assert!(loader.supports_encoder_cache(&cfg_json));
    let non_mapped =
        loader.non_mapped_size_in_bytes(&cfg_json, DType::F32, 1.into(), None, None)?;
    assert!(non_mapped > 0);
    let max_act = loader.mapped_max_act_size_elems(
        &cfg_json,
        &AutoDeviceMapParams::Multimodal {
            max_seq_len: 16,
            max_batch_size: 1,
            max_image_shape: (v_img_size, v_img_size),
            max_num_images: 1,
        },
    )?;
    assert!(max_act > 0);

    let device = Device::Cpu;
    let build_vb = || -> anyhow::Result<inference_quant::ShardedVarBuilder> {
        let mut rng = StdRng::seed_from_u64(WEIGHT_SEED + 37);
        let mut tensors = HashMap::new();
        let grid = (v_img_size / v_patch) * (v_img_size / v_patch);

        // Perception-encoder ViT (`vision_tower.*`)
        tensors.insert(
            "vision_tower.patch_embedding.weight".to_string(),
            rand_tensor(&mut rng, &[v_hidden, 3, v_patch, v_patch], WEIGHT_STD)?,
        );
        tensors.insert(
            "vision_tower.patch_embedding.bias".to_string(),
            rand_tensor(&mut rng, &[v_hidden], WEIGHT_STD)?,
        );
        tensors.insert(
            "vision_tower.position_embedding".to_string(),
            rand_tensor(&mut rng, &[grid, v_hidden], WEIGHT_STD)?,
        );
        let vb = "vision_tower.blocks.0";
        for ln in ["ln1", "ln2"] {
            tensors.insert(
                format!("{vb}.{ln}.weight"),
                Tensor::ones(v_hidden, DType::F32, &device)?,
            );
            tensors.insert(
                format!("{vb}.{ln}.bias"),
                Tensor::zeros(v_hidden, DType::F32, &device)?,
            );
        }
        for ls in ["ls1", "ls2"] {
            tensors.insert(
                format!("{vb}.{ls}"),
                Tensor::ones(v_hidden, DType::F32, &device)?,
            );
        }
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            tensors.insert(
                format!("{vb}.attn.{proj}.weight"),
                rand_tensor(&mut rng, &[v_hidden, v_hidden], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{vb}.attn.{proj}.bias"),
                rand_tensor(&mut rng, &[v_hidden], WEIGHT_STD)?,
            );
        }
        tensors.insert(
            format!("{vb}.mlp.fc1.weight"),
            rand_tensor(&mut rng, &[v_inter, v_hidden], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{vb}.mlp.fc1.bias"),
            rand_tensor(&mut rng, &[v_inter], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{vb}.mlp.fc2.weight"),
            rand_tensor(&mut rng, &[v_hidden, v_inter], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{vb}.mlp.fc2.bias"),
            rand_tensor(&mut rng, &[v_hidden], WEIGHT_STD)?,
        );
        tensors.insert(
            "vision_tower.ln_post.weight".to_string(),
            Tensor::ones(v_hidden, DType::F32, &device)?,
        );
        tensors.insert(
            "vision_tower.ln_post.bias".to_string(),
            Tensor::zeros(v_hidden, DType::F32, &device)?,
        );

        // Two stride-2 3x3 conv downsamplers + linear projector (`multi_modal_projector.*`)
        let pm = "multi_modal_projector";
        tensors.insert(
            format!("{pm}.downsampler_0.weight"),
            rand_tensor(&mut rng, &[v_hidden * 2, v_hidden, 3, 3], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{pm}.downsampler_0.bias"),
            rand_tensor(&mut rng, &[v_hidden * 2], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{pm}.downsampler_1.weight"),
            rand_tensor(&mut rng, &[v_hidden * 4, v_hidden * 2, 3, 3], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{pm}.downsampler_1.bias"),
            rand_tensor(&mut rng, &[v_hidden * 4], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{pm}.projector.weight"),
            rand_tensor(&mut rng, &[HIDDEN, v_hidden * 4], WEIGHT_STD)?,
        );

        // Step 3.5 text model (`language_model.*`)
        tensors.insert(
            "language_model.model.embed_tokens.weight".to_string(),
            rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            "language_model.model.norm.weight".to_string(),
            Tensor::zeros(HIDDEN, DType::F32, &device)?,
        );
        tensors.insert(
            "language_model.lm_head.weight".to_string(),
            rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
        );
        for l in 0..LAYERS {
            let p = format!("language_model.model.layers.{l}");
            let n_heads = if l == 0 { FULL_HEADS } else { SLIDING_HEADS };
            let q_out = n_heads * HEAD_DIM;
            let kv_out = KV_GROUPS * HEAD_DIM;
            tensors.insert(
                format!("{p}.input_layernorm.weight"),
                Tensor::zeros(HIDDEN, DType::F32, &device)?,
            );
            tensors.insert(
                format!("{p}.post_attention_layernorm.weight"),
                Tensor::zeros(HIDDEN, DType::F32, &device)?,
            );
            let a = format!("{p}.self_attn");
            tensors.insert(
                format!("{a}.q_proj.weight"),
                rand_tensor(&mut rng, &[q_out, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{a}.k_proj.weight"),
                rand_tensor(&mut rng, &[kv_out, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{a}.v_proj.weight"),
                rand_tensor(&mut rng, &[kv_out, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{a}.o_proj.weight"),
                rand_tensor(&mut rng, &[HIDDEN, q_out], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{a}.g_proj.weight"),
                rand_tensor(&mut rng, &[n_heads, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{a}.q_norm.weight"),
                Tensor::zeros(HEAD_DIM, DType::F32, &device)?,
            );
            tensors.insert(
                format!("{a}.k_norm.weight"),
                Tensor::zeros(HEAD_DIM, DType::F32, &device)?,
            );
            if l == 0 {
                let m = format!("{p}.mlp");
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
                let m = format!("{p}.moe");
                tensors.insert(
                    format!("{m}.gate.weight"),
                    rand_tensor(&mut rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
                );
                tensors.insert(
                    format!("{m}.gate.e_score_correction_bias"),
                    Tensor::zeros(EXPERTS, DType::F32, &device)?,
                );
                for e in 0..EXPERTS {
                    tensors.insert(
                        format!("{m}.experts.{e}.gate_proj.weight"),
                        rand_tensor(&mut rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
                    );
                    tensors.insert(
                        format!("{m}.experts.{e}.up_proj.weight"),
                        rand_tensor(&mut rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
                    );
                    tensors.insert(
                        format!("{m}.experts.{e}.down_proj.weight"),
                        rand_tensor(&mut rng, &[HIDDEN, MOE_INTER], WEIGHT_STD)?,
                    );
                }
                tensors.insert(
                    format!("{m}.share_expert.gate_proj.weight"),
                    rand_tensor(&mut rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
                );
                tensors.insert(
                    format!("{m}.share_expert.up_proj.weight"),
                    rand_tensor(&mut rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
                );
                tensors.insert(
                    format!("{m}.share_expert.down_proj.weight"),
                    rand_tensor(&mut rng, &[HIDDEN, MOE_INTER], WEIGHT_STD)?,
                );
            }
        }
        Ok(inference_quant::ShardedSafeTensors::wrap(
            tensors,
            DType::F32,
            device.clone(),
        ))
    };

    let cfg: Step3p7Config = serde_json::from_str(&cfg_json)?;
    let input_ids = Tensor::new(&[1u32, image_token_id, 2u32], &device)?.unsqueeze(0)?;
    let run = |pv: Option<Tensor>| -> anyhow::Result<Vec<f32>> {
        let vb = build_vb()?;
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
        let model = Step3p7Model::new(&cfg, vb, metadata, AttentionImplementation::Eager)?;
        let seqlen_offsets = [0usize];
        let context_lens = [(2usize, 1usize)];
        let position_ids = [0usize];
        let flash_params = FlashParams::empty(false);
        let mut ctx = ModelForwardContext::new(
            &seqlen_offsets,
            &context_lens,
            &position_ids,
            None,
            &flash_params,
        );
        let logits = model.forward(&input_ids, pv, &mut ctx)?;
        assert_eq!(logits.dims3()?, (1, 1, VOCAB));
        Ok(logits.flatten_all()?.to_vec1::<f32>()?)
    };

    let img_a = Tensor::zeros((1, 3, v_img_size, v_img_size), DType::F32, &device)?;
    let img_b = Tensor::ones((1, 3, v_img_size, v_img_size), DType::F32, &device)?;
    let out_text = run(None)?;
    let out_a = run(Some(img_a))?;
    let out_b = run(Some(img_b))?;
    assert!(out_a.iter().all(|v| v.is_finite()));
    assert!(out_b.iter().all(|v| v.is_finite()));
    assert_ne!(out_text, out_a, "image features must replace image token");
    assert_ne!(
        out_a, out_b,
        "different images must produce different logits"
    );
    Ok(())
}

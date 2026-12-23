//! Tiny random-weight Cohere Command R / R+ (`CohereForCausalLM`) and Command R7B / Command A
//! (`Cohere2ForCausalLM`): verifies parallel residual block with bias-free LayerNorm, optional
//! per-head q/k LayerNorm (`use_qk_norm`), adjacent-pair GPT-J RoPE, Cohere2 interleaved
//! sliding-window + global NoPE layers, tied embeddings, `logit_scale`, and `model_max_length`.

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_other::cohere::{CohereConfig, CohereModel};
use inference_models_other::loaders::{Cohere2Loader, CohereLoader};
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::loaders::{DeviceMappedModelLoader, NormalLoaderType};
use inference_nn::model::{ModelForwardContext, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::rand_tensor;

const LAYERS: usize = 4; // 3 sliding-window + 1 global NoPE for Cohere2
const VOCAB: usize = 128;
const HIDDEN: usize = 32;
const INTERMEDIATE: usize = 64;
const HEADS: usize = 2;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = HIDDEN / HEADS;
const WEIGHT_SEED: u64 = 0xC04E_0001;
const WEIGHT_STD: f32 = 0.06;

fn cohere_config(is_cohere2: bool, logit_scale: f64) -> serde_json::Value {
    let mut cfg = serde_json::json!({
        "architectures": [if is_cohere2 { "Cohere2ForCausalLM" } else { "CohereForCausalLM" }],
        "model_type": if is_cohere2 { "cohere2" } else { "cohere" },
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "max_position_embeddings": 64,
        "model_max_length": 128,
        "layer_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "use_qk_norm": true,
        "logit_scale": logit_scale,
        "tie_word_embeddings": true
    });
    if is_cohere2 {
        cfg["sliding_window"] = serde_json::json!(2);
        cfg["layer_types"] = serde_json::json!([
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention"
        ]);
    }
    cfg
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
        Tensor::ones(HIDDEN, DType::F32, device)?,
    );
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        tensors.insert(
            format!("{p}.input_layernorm.weight"),
            Tensor::ones(HIDDEN, DType::F32, device)?,
        );
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            tensors.insert(
                format!("{p}.self_attn.{proj}.weight"),
                rand_tensor(&mut rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
            );
        }
        tensors.insert(
            format!("{p}.self_attn.q_norm.weight"),
            Tensor::ones(HEAD_DIM, DType::F32, device)?,
        );
        tensors.insert(
            format!("{p}.self_attn.k_norm.weight"),
            Tensor::ones(HEAD_DIM, DType::F32, device)?,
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
    Ok(inference_quant::ShardedSafeTensors::wrap(
        tensors,
        DType::F32,
        device.clone(),
    ))
}

fn run_once(cfg: &CohereConfig, is_cohere2: bool, device: &Device) -> anyhow::Result<Vec<f32>> {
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
    let model = CohereModel::new(
        cfg,
        vb,
        is_cohere2,
        metadata,
        AttentionImplementation::Eager,
    )?;
    let input_ids = Tensor::new(&[1u32, 2u32, 3u32, 4u32], device)?.unsqueeze(0)?;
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
    let logits = model.forward(&input_ids, &mut ctx)?;
    assert_eq!(logits.dims3()?, (1, 1, VOCAB));
    Ok(logits.flatten_all()?.to_vec1::<f32>()?)
}

#[test]
fn cohere_and_cohere2_forward_and_logit_scale() -> anyhow::Result<()> {
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("CohereForCausalLM")?,
        NormalLoaderType::Cohere
    );
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("Cohere2ForCausalLM")?,
        NormalLoaderType::Cohere2
    );

    let c1_json = cohere_config(false, 1.0).to_string();
    let c1_scaled_json = cohere_config(false, 0.25).to_string();
    let c2_json = cohere_config(true, 0.25).to_string();

    assert_eq!(CohereLoader.num_layers(&c1_json)?, LAYERS);
    assert_eq!(Cohere2Loader.num_layers(&c2_json)?, LAYERS);

    let c1: CohereConfig = serde_json::from_str(&c1_json)?;
    let c1_scaled: CohereConfig = serde_json::from_str(&c1_scaled_json)?;
    let c2: CohereConfig = serde_json::from_str(&c2_json)?;

    // `model_max_length` overrides `max_position_embeddings`
    assert_eq!(c1.max_seq_len(), 128);
    // Cohere1 uses RoPE on every layer; Cohere2 uses SWA+RoPE on 0..3 and global NoPE on 3
    assert!(c1.layer_uses_rope(3, false));
    assert_eq!(c2.layer_sliding_window(0), Some(2));
    assert_eq!(c2.layer_sliding_window(3), None);
    assert!(c2.layer_uses_rope(0, true));
    assert!(!c2.layer_uses_rope(3, true));

    let device = Device::Cpu;
    let out_1 = run_once(&c1, false, &device)?;
    let out_scaled = run_once(&c1_scaled, false, &device)?;
    let out_2 = run_once(&c2, true, &device)?;

    assert!(out_1.iter().all(|v| v.is_finite()));
    assert!(out_2.iter().all(|v| v.is_finite()));
    let max_scale_err = out_1
        .iter()
        .zip(&out_scaled)
        .map(|(a, b)| (a * 0.25 - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_scale_err < 1e-6,
        "logit_scale must scale output logits linearly (max_err={max_scale_err})"
    );
    assert_ne!(
        out_scaled, out_2,
        "Cohere2 SWA + global NoPE layers must differ from Cohere1"
    );
    Ok(())
}

#[test]
fn cohere2_moe_forward_dense_first_and_shared_strategy() -> anyhow::Result<()> {
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("Cohere2MoeForCausalLM")?,
        NormalLoaderType::Cohere2Moe
    );
    assert_eq!(
        NormalLoaderType::from_model_type("cohere2_moe"),
        Some(NormalLoaderType::Cohere2Moe)
    );

    let experts = 4usize;
    let moe_inter = 32usize;
    let prefix_inter = 48usize;
    let make_cfg = |strategy: &str| {
        serde_json::json!({
            "architectures": ["Cohere2MoeForCausalLM"],
            "model_type": "cohere2_moe",
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "intermediate_size": INTERMEDIATE,
            "prefix_dense_intermediate_size": prefix_inter,
            "moe_intermediate_size": moe_inter,
            "num_hidden_layers": 2,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "max_position_embeddings": 64,
            "layer_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "use_qk_norm": true,
            "logit_scale": 1.0,
            "tie_word_embeddings": true,
            "sliding_window": 2,
            "layer_types": ["sliding_attention", "full_attention"],
            "num_experts": experts,
            "top_k": 2,
            "num_shared_experts": 1,
            "expert_selection_fn": "sigmoid",
            "norm_topk_prob": true,
            "shared_expert_combination_strategy": strategy,
            "first_k_dense_replace": 1
        })
    };

    let device = Device::Cpu;
    let build_vb = || -> anyhow::Result<inference_quant::ShardedVarBuilder> {
        let mut rng = StdRng::seed_from_u64(WEIGHT_SEED + 7);
        let mut tensors = HashMap::new();
        tensors.insert(
            "model.embed_tokens.weight".to_string(),
            rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            "model.norm.weight".to_string(),
            Tensor::ones(HIDDEN, DType::F32, &device)?,
        );
        for l in 0..2 {
            let p = format!("model.layers.{l}");
            tensors.insert(
                format!("{p}.input_layernorm.weight"),
                Tensor::ones(HIDDEN, DType::F32, &device)?,
            );
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                tensors.insert(
                    format!("{p}.self_attn.{proj}.weight"),
                    rand_tensor(&mut rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
                );
            }
            tensors.insert(
                format!("{p}.self_attn.q_norm.weight"),
                Tensor::ones(HEAD_DIM, DType::F32, &device)?,
            );
            tensors.insert(
                format!("{p}.self_attn.k_norm.weight"),
                Tensor::ones(HEAD_DIM, DType::F32, &device)?,
            );
            let m = format!("{p}.mlp");
            if l == 0 {
                tensors.insert(
                    format!("{m}.gate_proj.weight"),
                    rand_tensor(&mut rng, &[prefix_inter, HIDDEN], WEIGHT_STD)?,
                );
                tensors.insert(
                    format!("{m}.up_proj.weight"),
                    rand_tensor(&mut rng, &[prefix_inter, HIDDEN], WEIGHT_STD)?,
                );
                tensors.insert(
                    format!("{m}.down_proj.weight"),
                    rand_tensor(&mut rng, &[HIDDEN, prefix_inter], WEIGHT_STD)?,
                );
            } else {
                tensors.insert(
                    format!("{m}.gate.weight"),
                    rand_tensor(&mut rng, &[experts, HIDDEN], WEIGHT_STD)?,
                );
                for e in 0..experts {
                    tensors.insert(
                        format!("{m}.experts.{e}.gate_proj.weight"),
                        rand_tensor(&mut rng, &[moe_inter, HIDDEN], WEIGHT_STD)?,
                    );
                    tensors.insert(
                        format!("{m}.experts.{e}.up_proj.weight"),
                        rand_tensor(&mut rng, &[moe_inter, HIDDEN], WEIGHT_STD)?,
                    );
                    tensors.insert(
                        format!("{m}.experts.{e}.down_proj.weight"),
                        rand_tensor(&mut rng, &[HIDDEN, moe_inter], WEIGHT_STD)?,
                    );
                }
                tensors.insert(
                    format!("{m}.shared_experts.gate_proj.weight"),
                    rand_tensor(&mut rng, &[moe_inter, HIDDEN], WEIGHT_STD)?,
                );
                tensors.insert(
                    format!("{m}.shared_experts.up_proj.weight"),
                    rand_tensor(&mut rng, &[moe_inter, HIDDEN], WEIGHT_STD)?,
                );
                tensors.insert(
                    format!("{m}.shared_experts.down_proj.weight"),
                    rand_tensor(&mut rng, &[HIDDEN, moe_inter], WEIGHT_STD)?,
                );
            }
        }
        Ok(inference_quant::ShardedSafeTensors::wrap(
            tensors,
            DType::F32,
            device.clone(),
        ))
    };

    let run = |strategy: &str| -> anyhow::Result<Vec<f32>> {
        let cfg: CohereConfig = serde_json::from_value(make_cfg(strategy))?;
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
        let model = CohereModel::new(&cfg, vb, true, metadata, AttentionImplementation::Eager)?;
        let input_ids = Tensor::new(&[1u32, 2u32, 3u32], &device)?.unsqueeze(0)?;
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
        let logits = model.forward(&input_ids, &mut ctx)?;
        assert_eq!(logits.dims3()?, (1, 1, VOCAB));
        Ok(logits.flatten_all()?.to_vec1::<f32>()?)
    };

    let out_avg = run("average")?;
    let out_sum = run("sum")?;
    assert!(out_avg.iter().all(|v| v.is_finite()));
    assert!(out_sum.iter().all(|v| v.is_finite()));
    assert_ne!(
        out_avg, out_sum,
        "average vs sum shared_expert_combination_strategy must differ"
    );
    Ok(())
}

#[test]
fn cohere2_vision_loader_metadata_and_image_sensitivity() -> anyhow::Result<()> {
    use inference_models_other::cohere::vision::{Cohere2VisionConfig, Cohere2VisionModel};
    use inference_models_other::loaders::Cohere2VisionLoader;
    use inference_nn::device_map::AutoDeviceMapParams;
    use inference_nn::loaders::{MultimodalLoaderType, MultimodalModelLoader};

    let v_hidden = 16usize;
    let v_inter = 32usize;
    let v_heads = 2usize;
    let v_patch = 4usize;
    let v_img_size = 8usize; // 2x2 patches -> pixel shuffle by 2 => 1 token
    let downsample = 2usize;
    let image_token_id = 127u32;

    let vision_config = serde_json::json!({
        "hidden_size": v_hidden,
        "intermediate_size": v_inter,
        "num_hidden_layers": 1,
        "num_attention_heads": v_heads,
        "num_channels": 3,
        "image_size": v_img_size,
        "patch_size": v_patch,
        "hidden_act": "gelu_pytorch_tanh",
        "layer_norm_eps": 1e-6
    });
    let text_config = cohere_config(true, 0.25);
    let cfg_json = serde_json::json!({
        "architectures": ["Cohere2VisionForConditionalGeneration"],
        "model_type": "cohere2_vision",
        "image_token_id": image_token_id,
        "downsample_factor": downsample,
        "alignment_intermediate_size": 32,
        "vision_config": vision_config,
        "text_config": text_config
    })
    .to_string();

    assert_eq!(
        MultimodalLoaderType::from_causal_lm_name("Cohere2VisionForConditionalGeneration")?,
        MultimodalLoaderType::Cohere2Vision
    );
    let loader = Cohere2VisionLoader;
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
        let mut rng = StdRng::seed_from_u64(WEIGHT_SEED + 19);
        let mut tensors = HashMap::new();
        let grid = (v_img_size / v_patch) * (v_img_size / v_patch);

        // SigLIP vision tower (`vision_tower.*`)
        tensors.insert(
            "vision_tower.embeddings.patch_embedding.weight".to_string(),
            rand_tensor(&mut rng, &[v_hidden, 3, v_patch, v_patch], WEIGHT_STD)?,
        );
        tensors.insert(
            "vision_tower.embeddings.patch_embedding.bias".to_string(),
            rand_tensor(&mut rng, &[v_hidden], WEIGHT_STD)?,
        );
        tensors.insert(
            "vision_tower.embeddings.position_embedding.weight".to_string(),
            rand_tensor(&mut rng, &[grid, v_hidden], WEIGHT_STD)?,
        );
        let vl = "vision_tower.encoder.layers.0";
        for ln in ["layer_norm1", "layer_norm2"] {
            tensors.insert(
                format!("{vl}.{ln}.weight"),
                Tensor::ones(v_hidden, DType::F32, &device)?,
            );
            tensors.insert(
                format!("{vl}.{ln}.bias"),
                Tensor::zeros(v_hidden, DType::F32, &device)?,
            );
        }
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            tensors.insert(
                format!("{vl}.self_attn.{proj}.weight"),
                rand_tensor(&mut rng, &[v_hidden, v_hidden], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{vl}.self_attn.{proj}.bias"),
                rand_tensor(&mut rng, &[v_hidden], WEIGHT_STD)?,
            );
        }
        tensors.insert(
            format!("{vl}.mlp.fc1.weight"),
            rand_tensor(&mut rng, &[v_inter, v_hidden], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{vl}.mlp.fc1.bias"),
            rand_tensor(&mut rng, &[v_inter], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{vl}.mlp.fc2.weight"),
            rand_tensor(&mut rng, &[v_hidden, v_inter], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{vl}.mlp.fc2.bias"),
            rand_tensor(&mut rng, &[v_hidden], WEIGHT_STD)?,
        );
        tensors.insert(
            "vision_tower.post_layernorm.weight".to_string(),
            Tensor::ones(v_hidden, DType::F32, &device)?,
        );
        tensors.insert(
            "vision_tower.post_layernorm.bias".to_string(),
            Tensor::zeros(v_hidden, DType::F32, &device)?,
        );

        // SwiGLU pixel-shuffle projector (`multi_modal_projector.*`)
        let in_dim = v_hidden * downsample * downsample;
        tensors.insert(
            "multi_modal_projector.gate_proj.weight".to_string(),
            rand_tensor(&mut rng, &[32, in_dim], WEIGHT_STD)?,
        );
        tensors.insert(
            "multi_modal_projector.up_proj.weight".to_string(),
            rand_tensor(&mut rng, &[32, in_dim], WEIGHT_STD)?,
        );
        tensors.insert(
            "multi_modal_projector.down_proj.weight".to_string(),
            rand_tensor(&mut rng, &[HIDDEN, 32], WEIGHT_STD)?,
        );

        // Cohere2 text model (`language_model.*`)
        tensors.insert(
            "language_model.model.embed_tokens.weight".to_string(),
            rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            "language_model.model.norm.weight".to_string(),
            Tensor::ones(HIDDEN, DType::F32, &device)?,
        );
        for l in 0..LAYERS {
            let p = format!("language_model.model.layers.{l}");
            tensors.insert(
                format!("{p}.input_layernorm.weight"),
                Tensor::ones(HIDDEN, DType::F32, &device)?,
            );
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                tensors.insert(
                    format!("{p}.self_attn.{proj}.weight"),
                    rand_tensor(&mut rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
                );
            }
            tensors.insert(
                format!("{p}.self_attn.q_norm.weight"),
                Tensor::ones(HEAD_DIM, DType::F32, &device)?,
            );
            tensors.insert(
                format!("{p}.self_attn.k_norm.weight"),
                Tensor::ones(HEAD_DIM, DType::F32, &device)?,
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
        Ok(inference_quant::ShardedSafeTensors::wrap(
            tensors,
            DType::F32,
            device.clone(),
        ))
    };

    let cfg: Cohere2VisionConfig = serde_json::from_str(&cfg_json)?;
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
        let model = Cohere2VisionModel::new(&cfg, vb, metadata, AttentionImplementation::Eager)?;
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

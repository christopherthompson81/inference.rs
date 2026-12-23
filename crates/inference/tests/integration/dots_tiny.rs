//! Tiny random-weight rednote dots.llm1 (`Dots1ForCausalLM`) and dots.ocr (`DotsOCRForCausalLM`):
//! verifies Qwen3-style GQA + Q/K RMSNorm + sigmoid `noaux_tc` MoE with expert bias and shared
//! experts for dots.llm1, and the RMSNorm + SwiGLU ViT + 2x2 patch merger + GELU MLP projector
//! wired into Qwen2 for dots.ocr.

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_qwen::dots::ocr::{DotsOcrConfig, DotsOcrModel};
use inference_models_qwen::dots::{Dots1Config, Dots1Model};
use inference_models_qwen::loaders::{Dots1Loader, DotsOcrLoader};
use inference_nn::attention::FlashParams;
use inference_nn::device_map::{AutoDeviceMapParams, DummyDeviceMapper};
use inference_nn::loaders::{
    DeviceMappedModelLoader, MultimodalLoaderType, MultimodalModelLoader, NormalLoaderType,
};
use inference_nn::model::{ModelForwardContext, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::rand_tensor;

const LAYERS: usize = 2; // layer 0 dense, layer 1 MoE (for dots.llm1)
const VOCAB: usize = 128;
const IMAGE_TOKEN_ID: u32 = 127;
const HIDDEN: usize = 32;
const INTERMEDIATE: usize = 64;
const HEADS: usize = 2;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = HIDDEN / HEADS;
const EXPERTS: usize = 4;
const MOE_INTER: usize = 32;
const WEIGHT_SEED: u64 = 0xD075_0001;
const WEIGHT_STD: f32 = 0.06;

#[test]
fn dots1_text_forward_with_qk_norm_and_noaux_tc_moe() -> anyhow::Result<()> {
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("Dots1ForCausalLM")?,
        NormalLoaderType::Dots1
    );
    assert_eq!(
        NormalLoaderType::from_model_type("dots1"),
        Some(NormalLoaderType::Dots1)
    );

    let cfg_json = serde_json::json!({
        "architectures": ["Dots1ForCausalLM"],
        "model_type": "dots1",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 50000.0,
        "tie_word_embeddings": false,
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "moe_intermediate_size": MOE_INTER,
        "first_k_dense_replace": 1,
        "routed_scaling_factor": 1.5,
        "norm_topk_prob": true
    })
    .to_string();
    let loader = Dots1Loader;
    assert_eq!(loader.num_layers(&cfg_json)?, LAYERS);
    let sizes = loader.layer_sizes_in_bytes(&cfg_json, DType::F32, 1.into(), None)?;
    assert_eq!(sizes.len(), LAYERS);
    assert!(sizes[1] > sizes[0]);

    let cfg: Dots1Config = serde_json::from_str(&cfg_json)?;
    let device = Device::Cpu;
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED);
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
        let a = format!("{p}.self_attn");
        for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            tensors.insert(
                format!("{a}.{proj}.weight"),
                rand_tensor(&mut rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
            );
        }
        tensors.insert(
            format!("{a}.q_norm.weight"),
            Tensor::ones(HEAD_DIM, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{a}.k_norm.weight"),
            Tensor::ones(HEAD_DIM, DType::F32, &device)?,
        );
        let m = format!("{p}.mlp");
        if l == 0 {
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
            tensors.insert(
                format!("{m}.gate.weight"),
                rand_tensor(&mut rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{m}.gate.e_score_correction_bias"),
                Tensor::new(&[0.1f32, -0.1, 0.2, -0.2], &device)?,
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
                format!("{m}.shared_experts.gate_proj.weight"),
                rand_tensor(&mut rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{m}.shared_experts.up_proj.weight"),
                rand_tensor(&mut rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{m}.shared_experts.down_proj.weight"),
                rand_tensor(&mut rng, &[HIDDEN, MOE_INTER], WEIGHT_STD)?,
            );
        }
    }
    let vb = inference_quant::ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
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
    let model = Dots1Model::new(&cfg, vb, metadata, AttentionImplementation::Eager)?;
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
fn dots_ocr_loader_metadata_and_image_sensitivity() -> anyhow::Result<()> {
    let v_hidden = 16usize;
    let v_inter = 32usize;
    let v_heads = 2usize;
    let v_patch = 4usize;
    let v_merge = 2usize;
    let img_size = 8usize; // 2x2 patches -> 2x2 merge => 1 merged token

    let cfg_json = serde_json::json!({
        "architectures": ["DotsOCRForCausalLM"],
        "model_type": "dots_ocr",
        "image_token_id": IMAGE_TOKEN_ID,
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
        "tie_word_embeddings": false,
        "vision_config": {
            "hidden_size": v_hidden,
            "intermediate_size": v_inter,
            "num_hidden_layers": 1,
            "num_attention_heads": v_heads,
            "num_channels": 3,
            "patch_size": v_patch,
            "spatial_merge_size": v_merge,
            "rms_norm_eps": 1e-6
        }
    })
    .to_string();

    assert_eq!(
        MultimodalLoaderType::from_causal_lm_name("DotsOCRForCausalLM")?,
        MultimodalLoaderType::DotsOcr
    );
    let loader = DotsOcrLoader;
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
            max_image_shape: (img_size, img_size),
            max_num_images: 1,
        },
    )?;
    assert!(max_act > 0);

    let device = Device::Cpu;
    let build_vb = || -> anyhow::Result<inference_quant::ShardedVarBuilder> {
        let mut rng = StdRng::seed_from_u64(WEIGHT_SEED + 13);
        let mut tensors = HashMap::new();
        let merged_dim = v_hidden * v_merge * v_merge;

        // Vision tower (`vision_tower.*`)
        tensors.insert(
            "vision_tower.patch_embed.weight".to_string(),
            rand_tensor(&mut rng, &[v_hidden, 3, v_patch, v_patch], WEIGHT_STD)?,
        );
        tensors.insert(
            "vision_tower.patch_embed.bias".to_string(),
            rand_tensor(&mut rng, &[v_hidden], WEIGHT_STD)?,
        );
        let b0 = "vision_tower.blocks.0";
        tensors.insert(
            format!("{b0}.norm1.weight"),
            Tensor::ones(v_hidden, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{b0}.norm2.weight"),
            Tensor::ones(v_hidden, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{b0}.attn.qkv.weight"),
            rand_tensor(&mut rng, &[v_hidden * 3, v_hidden], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{b0}.attn.qkv.bias"),
            rand_tensor(&mut rng, &[v_hidden * 3], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{b0}.attn.proj.weight"),
            rand_tensor(&mut rng, &[v_hidden, v_hidden], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{b0}.attn.proj.bias"),
            rand_tensor(&mut rng, &[v_hidden], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{b0}.mlp.gate_proj.weight"),
            rand_tensor(&mut rng, &[v_inter, v_hidden], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{b0}.mlp.up_proj.weight"),
            rand_tensor(&mut rng, &[v_inter, v_hidden], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{b0}.mlp.down_proj.weight"),
            rand_tensor(&mut rng, &[v_hidden, v_inter], WEIGHT_STD)?,
        );
        let mg = "vision_tower.merger";
        tensors.insert(
            format!("{mg}.ln_q.weight"),
            Tensor::ones(v_hidden, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{mg}.ln_q.bias"),
            Tensor::zeros(v_hidden, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{mg}.mlp.fc1.weight"),
            rand_tensor(&mut rng, &[merged_dim, merged_dim], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{mg}.mlp.fc1.bias"),
            rand_tensor(&mut rng, &[merged_dim], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{mg}.mlp.fc2.weight"),
            rand_tensor(&mut rng, &[HIDDEN, merged_dim], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{mg}.mlp.fc2.bias"),
            rand_tensor(&mut rng, &[HIDDEN], WEIGHT_STD)?,
        );

        // Qwen2 text model (`model.*`, `lm_head.*`)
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
            for proj in ["q_proj", "k_proj", "v_proj"] {
                tensors.insert(
                    format!("{p}.self_attn.{proj}.weight"),
                    rand_tensor(&mut rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
                );
                tensors.insert(
                    format!("{p}.self_attn.{proj}.bias"),
                    rand_tensor(&mut rng, &[HIDDEN], WEIGHT_STD)?,
                );
            }
            tensors.insert(
                format!("{p}.self_attn.o_proj.weight"),
                rand_tensor(&mut rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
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

    let cfg: DotsOcrConfig = serde_json::from_str(&cfg_json)?;
    let input_ids = Tensor::new(&[1u32, IMAGE_TOKEN_ID, 2u32], &device)?.unsqueeze(0)?;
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
        let model = DotsOcrModel::new(&cfg, vb, true, metadata, AttentionImplementation::Eager)?;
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

    let img_a = Tensor::zeros((1, 3, img_size, img_size), DType::F32, &device)?;
    let img_b = Tensor::ones((1, 3, img_size, img_size), DType::F32, &device)?;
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

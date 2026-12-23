//! Tiny random-weight inclusionAI Ling 3.0 (`BailingMoeV3ForCausalLM`) and Ling 3.0 VL
//! (`BailingMoeV3VLForConditionalGeneration`): verifies hybrid KDA + gated MLA full attention,
//! group-limited sigmoid MoE, and the shared Qwen3-VL vision tower with 2-layer projector MLP.

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_deepseek::bailing_moe_v3::{
    BailingMoeV3Config, BailingMoeV3Model, BailingMoeV3VlConfig, BailingMoeV3VlModel,
};
use inference_models_deepseek::loaders::{BailingMoeV3Loader, BailingMoeV3VlLoader};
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

const LAYERS: usize = 2; // layer 0: KDA + dense, layer 1: gated MLA + MoE
const VOCAB: usize = 128;
const IMAGE_TOKEN_ID: u32 = 127;
const HIDDEN: usize = 32;
const INTERMEDIATE: usize = 64;
const HEADS: usize = 2;
const Q_LORA: usize = 16;
const KV_LORA: usize = 16;
const NOPE: usize = 8;
const ROPE: usize = 8;
const V_DIM: usize = 8;
const EXPERTS: usize = 4;
const MOE_INTER: usize = 32;
const WEIGHT_SEED: u64 = 0xBA11_3000;
const WEIGHT_STD: f32 = 0.06;

fn v3_text_config() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["BailingMoeV3ForCausalLM"],
        "model_type": "bailing_moe_v3",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "layer_group_size": 2,
        "q_lora_rank": Q_LORA,
        "kv_lora_rank": KV_LORA,
        "qk_nope_head_dim": NOPE,
        "qk_rope_head_dim": ROPE,
        "v_head_dim": V_DIM,
        "conv_kernel_size": 4,
        "num_experts": EXPERTS,
        "top_k": 2,
        "num_shared_experts": 1,
        "moe_intermediate_size": MOE_INTER,
        "first_k_dense_replace": 1,
        "routed_scaling_factor": 1.0,
        "norm_topk_prob": true,
        "n_group": 2,
        "topk_group": 1,
        "num_nextn_predict_layers": 1
    })
}

fn insert_text_weights(
    tensors: &mut HashMap<String, Tensor>,
    rng: &mut StdRng,
    prefix: &str,
    device: &Device,
) -> anyhow::Result<()> {
    let mp = if prefix.is_empty() {
        "model".to_string()
    } else {
        format!("{prefix}.model")
    };
    let hp = if prefix.is_empty() {
        "lm_head".to_string()
    } else {
        format!("{prefix}.lm_head")
    };
    tensors.insert(
        format!("{mp}.word_embeddings.weight"),
        rand_tensor(rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{mp}.norm.weight"),
        Tensor::ones(HIDDEN, DType::F32, device)?,
    );
    tensors.insert(
        format!("{hp}.weight"),
        rand_tensor(rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );

    for l in 0..LAYERS {
        let p = format!("{mp}.layers.{l}");
        tensors.insert(
            format!("{p}.input_layernorm.weight"),
            Tensor::ones(HIDDEN, DType::F32, device)?,
        );
        tensors.insert(
            format!("{p}.post_attention_layernorm.weight"),
            Tensor::ones(HIDDEN, DType::F32, device)?,
        );
        if l == 0 {
            // KDA linear attention
            let a = format!("{p}.linear_attn");
            let inner = HEADS * V_DIM;
            for proj in ["q_proj", "k_proj", "v_proj"] {
                tensors.insert(
                    format!("{a}.{proj}.weight"),
                    rand_tensor(rng, &[inner, HIDDEN], WEIGHT_STD)?,
                );
            }
            tensors.insert(
                format!("{a}.g_proj.weight"),
                rand_tensor(rng, &[HEADS, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{a}.o_proj.weight"),
                rand_tensor(rng, &[HIDDEN, inner], WEIGHT_STD)?,
            );
            // Dense MLP
            let m = format!("{p}.mlp");
            tensors.insert(
                format!("{m}.gate_proj.weight"),
                rand_tensor(rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{m}.up_proj.weight"),
                rand_tensor(rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{m}.down_proj.weight"),
                rand_tensor(rng, &[HIDDEN, INTERMEDIATE], WEIGHT_STD)?,
            );
        } else {
            // Gated MLA full attention
            let a = format!("{p}.attention");
            tensors.insert(
                format!("{a}.q_a_proj.weight"),
                rand_tensor(rng, &[Q_LORA, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{a}.q_a_layernorm.weight"),
                Tensor::ones(Q_LORA, DType::F32, device)?,
            );
            tensors.insert(
                format!("{a}.q_b_proj.weight"),
                rand_tensor(rng, &[HEADS * (NOPE + ROPE), Q_LORA], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{a}.kv_a_proj_with_mqa.weight"),
                rand_tensor(rng, &[KV_LORA + ROPE, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{a}.kv_a_layernorm.weight"),
                Tensor::ones(KV_LORA, DType::F32, device)?,
            );
            tensors.insert(
                format!("{a}.kv_b_proj.weight"),
                rand_tensor(rng, &[HEADS * (NOPE + V_DIM), KV_LORA], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{a}.o_gate_proj.weight"),
                rand_tensor(rng, &[HEADS, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{a}.o_proj.weight"),
                rand_tensor(rng, &[HIDDEN, HEADS * V_DIM], WEIGHT_STD)?,
            );
            // MoE
            let m = format!("{p}.mlp");
            tensors.insert(
                format!("{m}.gate.weight"),
                rand_tensor(rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
            );
            for e in 0..EXPERTS {
                tensors.insert(
                    format!("{m}.experts.{e}.gate_proj.weight"),
                    rand_tensor(rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
                );
                tensors.insert(
                    format!("{m}.experts.{e}.up_proj.weight"),
                    rand_tensor(rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
                );
                tensors.insert(
                    format!("{m}.experts.{e}.down_proj.weight"),
                    rand_tensor(rng, &[HIDDEN, MOE_INTER], WEIGHT_STD)?,
                );
            }
            tensors.insert(
                format!("{m}.shared_experts.gate_proj.weight"),
                rand_tensor(rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{m}.shared_experts.up_proj.weight"),
                rand_tensor(rng, &[MOE_INTER, HIDDEN], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{m}.shared_experts.down_proj.weight"),
                rand_tensor(rng, &[HIDDEN, MOE_INTER], WEIGHT_STD)?,
            );
        }
    }
    Ok(())
}

#[test]
fn bailing_moe_v3_text_hybrid_kda_mla_and_moe() -> anyhow::Result<()> {
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("BailingMoeV3ForCausalLM")?,
        NormalLoaderType::BailingMoeV3
    );
    let cfg_json = v3_text_config().to_string();
    let loader = BailingMoeV3Loader;
    assert_eq!(loader.num_layers(&cfg_json)?, LAYERS);
    let sizes = loader.layer_sizes_in_bytes(&cfg_json, DType::F32, 1.into(), None)?;
    assert_eq!(sizes.len(), LAYERS);
    assert!(sizes[1] > sizes[0]);

    let cfg: BailingMoeV3Config = serde_json::from_str(&cfg_json)?;
    assert!(!cfg.is_full_attention_layer(0));
    assert!(cfg.is_full_attention_layer(1));

    let device = Device::Cpu;
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED);
    let mut tensors = HashMap::new();
    insert_text_weights(&mut tensors, &mut rng, "", &device)?;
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
    let model = BailingMoeV3Model::new(&cfg, vb, metadata, AttentionImplementation::Eager)?;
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
fn bailing_moe_v3_vl_metadata_and_image_sensitivity() -> anyhow::Result<()> {
    let v_hidden = 16usize;
    let v_inter = 32usize;
    let v_heads = 2usize;
    let v_patch = 2usize;
    let v_temp = 2usize;
    let v_merge = 2usize;
    let v_out = 32usize;
    let num_pos = 4usize; // 2x2 grid

    let vision_config = serde_json::json!({
        "depth": 1,
        "hidden_size": v_hidden,
        "out_hidden_size": v_out,
        "hidden_act": "gelu_pytorch_tanh",
        "intermediate_size": v_inter,
        "num_heads": v_heads,
        "in_chans": 3,
        "patch_size": v_patch,
        "spatial_merge_size": v_merge,
        "temporal_patch_size": v_temp,
        "num_position_embeddings": num_pos,
        "deepstack_visual_indexes": []
    });
    let text_config = v3_text_config();
    let cfg_json = serde_json::json!({
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "model_type": "bailing_moe_v3_vl",
        "image_token_id": IMAGE_TOKEN_ID,
        "vision_config": vision_config,
        "text_config": text_config
    })
    .to_string();

    assert_eq!(
        MultimodalLoaderType::from_causal_lm_name("BailingMoeV3VLForConditionalGeneration")?,
        MultimodalLoaderType::BailingMoeV3Vl
    );
    let loader = BailingMoeV3VlLoader;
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
            max_image_shape: (4, 4),
            max_num_images: 1,
        },
    )?;
    assert!(max_act > 0);

    let device = Device::Cpu;
    let build_vb = || -> anyhow::Result<inference_quant::ShardedVarBuilder> {
        let mut rng = StdRng::seed_from_u64(WEIGHT_SEED + 17);
        let mut tensors = HashMap::new();
        let patch_dim = 3 * v_temp * v_patch * v_patch;
        let merged_dim = v_hidden * v_merge * v_merge;

        // Qwen3-VL vision tower (`vision_tower.*`)
        tensors.insert(
            "vision_tower.patch_embed.proj.weight".to_string(),
            rand_tensor(
                &mut rng,
                &[v_hidden, 3, v_temp, v_patch, v_patch],
                WEIGHT_STD,
            )?,
        );
        tensors.insert(
            "vision_tower.patch_embed.proj.bias".to_string(),
            rand_tensor(&mut rng, &[v_hidden], WEIGHT_STD)?,
        );
        tensors.insert(
            "vision_tower.pos_embed.weight".to_string(),
            rand_tensor(&mut rng, &[num_pos, v_hidden], WEIGHT_STD)?,
        );
        let b0 = "vision_tower.blocks.0";
        for n in ["norm1", "norm2"] {
            tensors.insert(
                format!("{b0}.{n}.weight"),
                Tensor::ones(v_hidden, DType::F32, &device)?,
            );
            tensors.insert(
                format!("{b0}.{n}.bias"),
                Tensor::zeros(v_hidden, DType::F32, &device)?,
            );
        }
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
            format!("{b0}.mlp.linear_fc1.weight"),
            rand_tensor(&mut rng, &[v_inter, v_hidden], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{b0}.mlp.linear_fc1.bias"),
            rand_tensor(&mut rng, &[v_inter], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{b0}.mlp.linear_fc2.weight"),
            rand_tensor(&mut rng, &[v_hidden, v_inter], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{b0}.mlp.linear_fc2.bias"),
            rand_tensor(&mut rng, &[v_hidden], WEIGHT_STD)?,
        );
        let mg = "vision_tower.merger";
        tensors.insert(
            format!("{mg}.norm.weight"),
            Tensor::ones(v_hidden, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{mg}.norm.bias"),
            Tensor::zeros(v_hidden, DType::F32, &device)?,
        );
        tensors.insert(
            format!("{mg}.linear_fc1.weight"),
            rand_tensor(&mut rng, &[merged_dim, merged_dim], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{mg}.linear_fc1.bias"),
            rand_tensor(&mut rng, &[merged_dim], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{mg}.linear_fc2.weight"),
            rand_tensor(&mut rng, &[v_out, merged_dim], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{mg}.linear_fc2.bias"),
            rand_tensor(&mut rng, &[v_out], WEIGHT_STD)?,
        );

        // Top-level 2-layer projector (`multi_modal_projector.*`)
        tensors.insert(
            "multi_modal_projector.linear_fc1.weight".to_string(),
            rand_tensor(&mut rng, &[HIDDEN, v_out], WEIGHT_STD)?,
        );
        tensors.insert(
            "multi_modal_projector.linear_fc2.weight".to_string(),
            rand_tensor(&mut rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
        );

        insert_text_weights(&mut tensors, &mut rng, "language_model", &device)?;
        let _ = patch_dim;
        Ok(inference_quant::ShardedSafeTensors::wrap(
            tensors,
            DType::F32,
            device.clone(),
        ))
    };

    let cfg: BailingMoeV3VlConfig = serde_json::from_str(&cfg_json)?;
    let input_ids = Tensor::new(&[1u32, IMAGE_TOKEN_ID, 2u32], &device)?.unsqueeze(0)?;
    let grid_thw = Tensor::new(&[1u32, 2u32, 2u32], &device)?.unsqueeze(0)?;
    let patch_dim = 3 * v_temp * v_patch * v_patch;
    let img_a = Tensor::zeros((4, patch_dim), DType::F32, &device)?;
    let img_b = Tensor::ones((4, patch_dim), DType::F32, &device)?;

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
        let model = BailingMoeV3VlModel::new(&cfg, vb, metadata, AttentionImplementation::Eager)?;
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
        let logits = model.forward(&input_ids, pv, Some(&grid_thw), &mut ctx)?;
        assert_eq!(logits.dims3()?, (1, 1, VOCAB));
        Ok(logits.flatten_all()?.to_vec1::<f32>()?)
    };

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

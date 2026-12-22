//! Tiny random-weight inclusionAI Ling / Bailing MoE v1 (`BailingMoeForCausalLM`),
//! v2 (`BailingMoeV2ForCausalLM`), and Sarvam MoE (`SarvamMoEForCausalLM`): verifies fused
//! `query_key_value`, optional QK-norm, partial RoPE, L2-normalized `norm_head`, softmax vs
//! group-limited sigmoid routing with expert bias (zero-centered for Sarvam), shared experts,
//! and leading dense layers.

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_other::bailing_moe::{BailingMoeConfig, BailingMoeModel, BailingVariant};
use inference_models_other::loaders::{BailingMoeLoader, BailingMoeV2Loader, SarvamMoeLoader};
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::loaders::{DeviceMappedModelLoader, NormalLoaderType};
use inference_nn::model::{ModelForwardContext, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::rand_tensor;

const LAYERS: usize = 2; // layer 0 dense, layer 1 MoE
const VOCAB: usize = 128;
const HIDDEN: usize = 32;
const INTERMEDIATE: usize = 64;
const HEADS: usize = 2;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = HIDDEN / HEADS;
const EXPERTS: usize = 4;
const MOE_INTER: usize = 32;
const WEIGHT_SEED: u64 = 0xBA11_0001;
const WEIGHT_STD: f32 = 0.06;

fn make_config(variant: BailingVariant) -> serde_json::Value {
    let (arch, model_type, partial, norm_head, use_sigmoid, qk_norm) = match variant {
        BailingVariant::V1 => (
            "BailingMoeForCausalLM",
            "bailing_moe",
            1.0,
            true,
            false,
            false,
        ),
        BailingVariant::V2 => (
            "BailingMoeV2ForCausalLM",
            "bailing_moe_v2",
            0.5,
            false,
            true,
            true,
        ),
        BailingVariant::Sarvam => ("SarvamMoEForCausalLM", "sarvam_moe", 1.0, false, true, true),
    };
    serde_json::json!({
        "architectures": [arch],
        "model_type": model_type,
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "partial_rotary_factor": partial,
        "use_qk_norm": qk_norm,
        "use_qkv_bias": false,
        "norm_head": norm_head,
        "tie_word_embeddings": false,
        "num_experts": EXPERTS,
        "top_k": 2,
        "num_shared_experts": 1,
        "moe_intermediate_size": MOE_INTER,
        "first_k_dense_replace": 1,
        "routed_scaling_factor": 1.5,
        "norm_topk_prob": true,
        "use_sigmoid_router": use_sigmoid,
        "n_group": 2,
        "topk_group": 1,
        "zero_mean_expert_bias": variant == BailingVariant::Sarvam
    })
}

fn synthetic_vb(
    variant: BailingVariant,
    device: &Device,
) -> anyhow::Result<inference_quant::ShardedVarBuilder> {
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED);
    let mut tensors = HashMap::new();
    tensors.insert(
        "model.word_embeddings.weight".to_string(),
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
    let has_qk = matches!(variant, BailingVariant::V2 | BailingVariant::Sarvam);
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        tensors.insert(
            format!("{p}.input_layernorm.weight"),
            Tensor::ones(HIDDEN, DType::F32, device)?,
        );
        tensors.insert(
            format!("{p}.post_attention_layernorm.weight"),
            Tensor::ones(HIDDEN, DType::F32, device)?,
        );
        let a = format!("{p}.attention");
        tensors.insert(
            format!("{a}.query_key_value.weight"),
            rand_tensor(&mut rng, &[HIDDEN * 3, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.dense.weight"),
            rand_tensor(&mut rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
        );
        if has_qk {
            tensors.insert(
                format!("{a}.query_layernorm.weight"),
                Tensor::ones(HEAD_DIM, DType::F32, device)?,
            );
            tensors.insert(
                format!("{a}.key_layernorm.weight"),
                Tensor::ones(HEAD_DIM, DType::F32, device)?,
            );
        }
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
                format!("{m}.gate.expert_bias"),
                Tensor::new(&[0.5f32, -0.5, 1.0, 2.0], device)?,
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
    Ok(inference_quant::ShardedSafeTensors::wrap(
        tensors,
        DType::F32,
        device.clone(),
    ))
}

fn run_variant(variant: BailingVariant, device: &Device) -> anyhow::Result<Vec<f32>> {
    let cfg: BailingMoeConfig = serde_json::from_value(make_config(variant))?;
    let vb = synthetic_vb(variant, device)?;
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
    let model = BailingMoeModel::new(&cfg, vb, variant, metadata, AttentionImplementation::Eager)?;
    let input_ids = Tensor::new(&[1u32, 2u32, 3u32], device)?.unsqueeze(0)?;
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
}

#[test]
fn bailing_moe_v1_v2_and_sarvam_forward() -> anyhow::Result<()> {
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("BailingMoeForCausalLM")?,
        NormalLoaderType::BailingMoe
    );
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("BailingMoeV2ForCausalLM")?,
        NormalLoaderType::BailingMoeV2
    );
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("SarvamMoEForCausalLM")?,
        NormalLoaderType::SarvamMoe
    );

    assert_eq!(
        BailingMoeLoader.num_layers(&make_config(BailingVariant::V1).to_string())?,
        LAYERS
    );
    assert_eq!(
        BailingMoeV2Loader.num_layers(&make_config(BailingVariant::V2).to_string())?,
        LAYERS
    );
    assert_eq!(
        SarvamMoeLoader.num_layers(&make_config(BailingVariant::Sarvam).to_string())?,
        LAYERS
    );

    let device = Device::Cpu;
    let out_v1 = run_variant(BailingVariant::V1, &device)?;
    let out_v2 = run_variant(BailingVariant::V2, &device)?;
    let out_sarvam = run_variant(BailingVariant::Sarvam, &device)?;

    assert!(out_v1.iter().all(|v| v.is_finite()));
    assert!(out_v2.iter().all(|v| v.is_finite()));
    assert!(out_sarvam.iter().all(|v| v.is_finite()));
    assert_ne!(out_v1, out_v2);
    assert_ne!(out_v2, out_sarvam);
    Ok(())
}

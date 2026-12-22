//! Tiny random-weight Meta Muse Spark (`MuseSparkForConditionalGeneration`):
//! verifies SWA-RoPE / global-NoPE attention, synthesized QK-norm with `qk_scale_factor`,
//! weightless per-head attention output RMSNorm + sigmoid gate, norm-preserving residual gates,
//! latent-space sigmoid MoE with fused `gate_up_proj`, scale-then-normalize post-FFN norm,
//! output multiplier + logit softcapping, and causal conv pyramid raw-waveform audio tower.

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_qwen::loaders::MuseSparkLoader;
use inference_models_qwen::muse_spark::{MuseSparkConfig, MuseSparkModel};
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::loaders::{DeviceMappedModelLoader, MultimodalLoaderType};
use inference_nn::model::{ModelForwardContext, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::rand_tensor;

const LAYERS: usize = 2; // layer 0: sliding + RoPE, layer 1: full + NoPE
const VOCAB: usize = 128;
const HIDDEN: usize = 32;
const Q_HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 8;
const EXPERTS: usize = 4;
const MOE_LATENT: usize = 16;
const MOE_INTER: usize = 24;
const AUDIO_TOK: u32 = 120;
const SOFTCAP: f32 = 20.0;
const WEIGHT_SEED: u64 = 0x5350_4152;
const WEIGHT_STD: f32 = 0.06;

fn muse_spark_config_json() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["MuseSparkForConditionalGeneration"],
        "image_token_id": 119,
        "audio_token_id": AUDIO_TOK,
        "audio_config": {
            "patch_sizes": [4, 2],
            "channels": [8, 16],
            "depths": [1, 1],
            "kernel_size": 3,
            "mlp_ratio": 2,
            "rms_norm_eps": 1e-5,
            "input_channels": 1
        },
        "text_config": {
            "vocab_size": VOCAB,
            "hidden_size": HIDDEN,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": Q_HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HEAD_DIM,
            "max_position_embeddings": 64,
            "sliding_window": 2,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_theta": 500000.0,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.2,
            "final_logit_softcapping": SOFTCAP,
            "residual_gate_temperature": 1.0,
            "moe_num_experts": EXPERTS,
            "moe_top_k": 2,
            "moe_hidden_size": MOE_LATENT,
            "moe_intermediate_size": MOE_INTER,
            "routed_scaling_factor": 1.0,
            "norm_topk_prob": true
        }
    })
}

fn synthetic_vb(device: &Device) -> anyhow::Result<inference_quant::ShardedVarBuilder> {
    let mut rng = StdRng::seed_from_u64(WEIGHT_SEED);
    let mut tensors = HashMap::new();

    // Language model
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
        tensors.insert(
            format!("{p}.attn_res_gate"),
            Tensor::from_vec(vec![0.25f32], 1, device)?,
        );
        tensors.insert(
            format!("{p}.ffn_res_gate"),
            Tensor::from_vec(vec![-0.15f32], 1, device)?,
        );
        tensors.insert(
            format!("{p}.post_ffn_scale"),
            Tensor::ones(HIDDEN, DType::F32, device)?,
        );

        let a = format!("{p}.self_attn");
        tensors.insert(
            format!("{a}.q_proj.weight"),
            rand_tensor(&mut rng, &[Q_HEADS * HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.k_proj.weight"),
            rand_tensor(&mut rng, &[KV_HEADS * HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.v_proj.weight"),
            rand_tensor(&mut rng, &[KV_HEADS * HEAD_DIM, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.o_gate_proj.weight"),
            rand_tensor(&mut rng, &[Q_HEADS, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{a}.o_proj.weight"),
            rand_tensor(&mut rng, &[HIDDEN, Q_HEADS * HEAD_DIM], WEIGHT_STD)?,
        );

        let m = format!("{p}.mlp");
        tensors.insert(
            format!("{m}.router.weight"),
            rand_tensor(&mut rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{m}.ffn_latent_down.weight"),
            rand_tensor(&mut rng, &[MOE_LATENT, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{m}.pre_expert_norm.weight"),
            Tensor::ones(MOE_LATENT, DType::F32, device)?,
        );
        for e in 0..EXPERTS {
            tensors.insert(
                format!("{m}.experts.{e}.gate_up_proj.weight"),
                rand_tensor(&mut rng, &[MOE_INTER * 2, MOE_LATENT], WEIGHT_STD)?,
            );
            tensors.insert(
                format!("{m}.experts.{e}.down_proj.weight"),
                rand_tensor(&mut rng, &[MOE_LATENT, MOE_INTER], WEIGHT_STD)?,
            );
        }
        tensors.insert(
            format!("{m}.post_expert_norm.weight"),
            Tensor::ones(MOE_LATENT, DType::F32, device)?,
        );
        tensors.insert(
            format!("{m}.ffn_latent_up.weight"),
            rand_tensor(&mut rng, &[HIDDEN, MOE_LATENT], WEIGHT_STD)?,
        );
    }

    // Audio tower (2-stage causal conv pyramid over raw waveform)
    for (i, (in_c, out_c, patch)) in [(1usize, 8usize, 4usize), (8, 16, 2)]
        .into_iter()
        .enumerate()
    {
        let sp = format!("audio_tower.stages.{i}");
        tensors.insert(
            format!("{sp}.proj.weight"),
            rand_tensor(&mut rng, &[out_c, in_c * patch], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{sp}.proj.bias"),
            Tensor::zeros(out_c, DType::F32, device)?,
        );
        let bp = format!("{sp}.blocks.0");
        tensors.insert(
            format!("{bp}.dw_conv.weight"),
            rand_tensor(&mut rng, &[out_c, 1, 3], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{bp}.dw_conv.bias"),
            Tensor::zeros(out_c, DType::F32, device)?,
        );
        tensors.insert(
            format!("{bp}.norm.weight"),
            Tensor::ones(out_c, DType::F32, device)?,
        );
        tensors.insert(
            format!("{bp}.fc1.weight"),
            rand_tensor(&mut rng, &[out_c * 2, out_c], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{bp}.fc1.bias"),
            Tensor::zeros(out_c * 2, DType::F32, device)?,
        );
        tensors.insert(
            format!("{bp}.fc2.weight"),
            rand_tensor(&mut rng, &[out_c, out_c * 2], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{bp}.fc2.bias"),
            Tensor::zeros(out_c, DType::F32, device)?,
        );
    }
    tensors.insert(
        "audio_tower.final_norm.weight".to_string(),
        Tensor::ones(16, DType::F32, device)?,
    );
    tensors.insert(
        "audio_tower.out_proj.weight".to_string(),
        rand_tensor(&mut rng, &[HIDDEN, 16], WEIGHT_STD)?,
    );
    tensors.insert(
        "audio_tower.out_proj.bias".to_string(),
        Tensor::zeros(HIDDEN, DType::F32, device)?,
    );

    Ok(inference_quant::ShardedSafeTensors::wrap(
        tensors,
        DType::F32,
        device.clone(),
    ))
}

#[test]
fn muse_spark_tiny_forward_and_audio_pyramid() -> anyhow::Result<()> {
    assert_eq!(
        MultimodalLoaderType::from_causal_lm_name("MuseSparkForConditionalGeneration")?,
        MultimodalLoaderType::MuseSpark
    );

    let cfg_json = muse_spark_config_json().to_string();
    let loader = MuseSparkLoader;
    let sizes = loader.layer_sizes_in_bytes(&cfg_json, DType::F32, 1.into(), None)?;
    assert_eq!(sizes.len(), LAYERS);
    assert!(sizes[0] > 0);
    assert_eq!(sizes[0], sizes[1]);

    let cfg: MuseSparkConfig = serde_json::from_str(&cfg_json)?;
    assert!(cfg.text_config.is_sliding_layer(0));
    assert!(!cfg.text_config.is_sliding_layer(1));

    let device = Device::Cpu;
    let vb = synthetic_vb(&device)?;
    let model = MuseSparkModel::new(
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

    // 16 raw samples / (4 * 2) = 2 audio tokens.
    let mut rng = StdRng::seed_from_u64(0xABCD);
    let waveform = rand_tensor(&mut rng, &[1, 1, 16], 0.1)?;
    let input_ids = Tensor::from_slice(&[1u32, AUDIO_TOK, AUDIO_TOK, 7], (1, 4), &device)?;
    let seqlen_offsets = [0usize];
    let context_lens = [(3usize, 1)];
    let position_ids = [0usize];
    let flash_params = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(
        &seqlen_offsets,
        &context_lens,
        &position_ids,
        None,
        &flash_params,
    );
    let logits = model.forward(&input_ids, None, &[], Some(waveform), &mut ctx)?;
    assert_eq!(logits.dims3()?, (1, 1, VOCAB));
    let flat = logits.flatten_all()?.to_vec1::<f32>()?;
    assert!(
        flat.iter()
            .all(|v| v.is_finite() && v.abs() <= SOFTCAP + 1e-4)
    );
    Ok(())
}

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

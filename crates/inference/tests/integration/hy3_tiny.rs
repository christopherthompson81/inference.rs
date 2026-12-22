//! Tiny random-weight Tencent Hy3 (`HYV3ForCausalLM`): verifies dense-first + sigmoid-router
//! MoE with expert bias, `route_norm`, `router_scaling_factor`, `enable_lm_head_fp32`, and the
//! NextN/MTP draft layer (`enorm`, `hnorm`, `eh_proj` + full Hy3 block).

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_other::hunyuan_v1_moe::{Config, Model};
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::loaders::NormalLoaderType;
use inference_nn::model::{ModelForwardContext, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::tiny_harness::rand_tensor;

const LAYERS: usize = 2; // layer 0 dense (`first_k_dense_replace: 1`), layer 1 MoE
const VOCAB: usize = 128;
const HIDDEN: usize = 32;
const INTERMEDIATE: usize = 64;
const HEADS: usize = 2;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = HIDDEN / HEADS;
const EXPERTS: usize = 4;
const WEIGHT_SEED: u64 = 0x4859_3300;
const WEIGHT_STD: f32 = 0.06;

fn hy3_config_json() -> serde_json::Value {
    serde_json::json!({
        "architectures": ["HYV3ForCausalLM"],
        "model_type": "hy_v3",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 11_000_000.0,
        "hidden_act": "silu",
        "num_experts": EXPERTS,
        "num_shared_expert": 1,
        "moe_topk": 2,
        "moe_intermediate_size": INTERMEDIATE,
        "use_mixed_mlp_moe": true,
        "first_k_dense_replace": 1,
        "router_scaling_factor": 2.826,
        "moe_router_enable_expert_bias": true,
        "moe_router_use_sigmoid": true,
        "route_norm": true,
        "use_qk_norm": true,
        "attention_bias": false,
        "mlp_bias": false,
        "tie_word_embeddings": false,
        "enable_lm_head_fp32": true,
        "num_nextn_predict_layers": 1
    })
}

fn insert_attn_weights(
    tensors: &mut HashMap<String, Tensor>,
    rng: &mut StdRng,
    prefix: &str,
    device: &Device,
) -> anyhow::Result<()> {
    tensors.insert(
        format!("{prefix}.input_layernorm.weight"),
        Tensor::ones(HIDDEN, DType::F32, device)?,
    );
    tensors.insert(
        format!("{prefix}.post_attention_layernorm.weight"),
        Tensor::ones(HIDDEN, DType::F32, device)?,
    );
    for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        tensors.insert(
            format!("{prefix}.self_attn.{proj}.weight"),
            rand_tensor(rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
        );
    }
    for qk in ["query_layernorm", "key_layernorm"] {
        tensors.insert(
            format!("{prefix}.self_attn.{qk}.weight"),
            Tensor::ones(HEAD_DIM, DType::F32, device)?,
        );
    }
    Ok(())
}

fn insert_dense_mlp(
    tensors: &mut HashMap<String, Tensor>,
    rng: &mut StdRng,
    prefix: &str,
) -> anyhow::Result<()> {
    tensors.insert(
        format!("{prefix}.mlp.gate_proj.weight"),
        rand_tensor(rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{prefix}.mlp.up_proj.weight"),
        rand_tensor(rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{prefix}.mlp.down_proj.weight"),
        rand_tensor(rng, &[HIDDEN, INTERMEDIATE], WEIGHT_STD)?,
    );
    Ok(())
}

fn insert_moe_mlp(
    tensors: &mut HashMap<String, Tensor>,
    rng: &mut StdRng,
    prefix: &str,
    device: &Device,
) -> anyhow::Result<()> {
    let m = format!("{prefix}.mlp");
    tensors.insert(
        format!("{m}.gate.wg.weight"),
        rand_tensor(rng, &[EXPERTS, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{m}.gate.e_score_correction_bias"),
        Tensor::zeros(EXPERTS, DType::F32, device)?,
    );
    tensors.insert(
        format!("{m}.shared_mlp.gate_proj.weight"),
        rand_tensor(rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{m}.shared_mlp.up_proj.weight"),
        rand_tensor(rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
    );
    tensors.insert(
        format!("{m}.shared_mlp.down_proj.weight"),
        rand_tensor(rng, &[HIDDEN, INTERMEDIATE], WEIGHT_STD)?,
    );
    for e in 0..EXPERTS {
        tensors.insert(
            format!("{m}.experts.{e}.gate_proj.weight"),
            rand_tensor(rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{m}.experts.{e}.up_proj.weight"),
            rand_tensor(rng, &[INTERMEDIATE, HIDDEN], WEIGHT_STD)?,
        );
        tensors.insert(
            format!("{m}.experts.{e}.down_proj.weight"),
            rand_tensor(rng, &[HIDDEN, INTERMEDIATE], WEIGHT_STD)?,
        );
    }
    Ok(())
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
    tensors.insert(
        "lm_head.weight".to_string(),
        rand_tensor(&mut rng, &[VOCAB, HIDDEN], WEIGHT_STD)?,
    );

    // Layer 0: dense (`first_k_dense_replace: 1`)
    let l0 = "model.layers.0";
    insert_attn_weights(&mut tensors, &mut rng, l0, device)?;
    insert_dense_mlp(&mut tensors, &mut rng, l0)?;

    // Layer 1: MoE
    let l1 = "model.layers.1";
    insert_attn_weights(&mut tensors, &mut rng, l1, device)?;
    insert_moe_mlp(&mut tensors, &mut rng, l1, device)?;

    // Layer 2: NextN/MTP layer
    let mtp = "model.layers.2";
    tensors.insert(
        format!("{mtp}.enorm.weight"),
        Tensor::ones(HIDDEN, DType::F32, device)?,
    );
    tensors.insert(
        format!("{mtp}.hnorm.weight"),
        Tensor::ones(HIDDEN, DType::F32, device)?,
    );
    tensors.insert(
        format!("{mtp}.eh_proj.weight"),
        rand_tensor(&mut rng, &[HIDDEN, HIDDEN * 2], WEIGHT_STD)?,
    );
    insert_attn_weights(&mut tensors, &mut rng, mtp, device)?;
    insert_moe_mlp(&mut tensors, &mut rng, mtp, device)?;

    Ok(inference_quant::ShardedSafeTensors::wrap(
        tensors,
        DType::F32,
        device.clone(),
    ))
}

#[test]
fn hy3_forward_dense_first_fp32_head_and_mtp() -> anyhow::Result<()> {
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("HYV3ForCausalLM")?,
        NormalLoaderType::Hy3
    );
    assert_eq!(
        NormalLoaderType::from_model_type("hy_v3"),
        Some(NormalLoaderType::Hy3)
    );

    let cfg: Config = serde_json::from_value(hy3_config_json())?;
    assert!(cfg.enable_lm_head_fp32);
    assert!(!cfg.is_moe_layer(0));
    assert!(cfg.is_moe_layer(1));
    assert_eq!(cfg.num_nextn_predict_layers, 1);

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
    let model = Model::new(&cfg, vb, true, metadata, AttentionImplementation::Eager)?;
    assert!(model.has_mtp());

    let input_ids = Tensor::new(&[1u32, 2u32, 3u32], &device)?.unsqueeze(0)?;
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
    assert!(
        logits
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|v| v.is_finite())
    );

    let hidden = Tensor::ones((1, seq_len, HIDDEN), DType::F32, &device)?;
    let mut mtp_ctx = ModelForwardContext::new(
        &seqlen_offsets,
        &context_lens,
        &position_ids,
        None,
        &flash_params,
    );
    let mtp_logits = model.mtp_forward(&input_ids, &hidden, &mut mtp_ctx)?;
    assert_eq!(mtp_logits.dims3()?, (1, seq_len, VOCAB));
    assert!(
        mtp_logits
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|v| v.is_finite())
    );
    Ok(())
}

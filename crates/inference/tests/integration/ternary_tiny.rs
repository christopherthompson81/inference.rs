use std::collections::HashMap;
use std::sync::Arc;

use inference_models_other::loaders::{BitNetLoader, MapleLoader};
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::loaders::{NormalLoaderType, NormalModelLoader};
use inference_nn::model::{ModelForwardContext, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::ShardedSafeTensors;
use inference_tensor::{DType, Device, Tensor};

fn zeros(shape: &[usize], device: &Device) -> Tensor {
    Tensor::zeros(shape, DType::F32, device).unwrap()
}

fn ones(shape: &[usize], device: &Device) -> Tensor {
    Tensor::ones(shape, DType::F32, device).unwrap()
}

fn loading_meta(device: &Device) -> NormalLoadingMetadata {
    NormalLoadingMetadata {
        paged_kv: None,
        mapper: Box::new(DummyDeviceMapper {
            nm_device: device.clone(),
        }),
        loading_isq: false,
        real_device: device.clone(),
        multi_progress: Arc::new(indicatif::MultiProgress::new()),
        matformer_slicing_config: None,
        rope_pairing: None,
    }
}

fn run_forward(
    model: &dyn inference_nn::model::NormalModel,
    vocab: usize,
    seq_len: usize,
    device: &Device,
) {
    let ids = Tensor::from_vec(
        vec![1u32, 2, 3, 4][..seq_len].to_vec(),
        (1, seq_len),
        device,
    )
    .unwrap();
    let offsets = [0usize];
    let context_lens = [(0usize, seq_len)];
    let position_ids = [seq_len];
    let flash = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let logits = model.forward(&ids, &mut ctx).unwrap();
    assert_eq!(logits.dims3().unwrap(), (1, seq_len, vocab));
}

#[test]
fn maple_tiny_forward() {
    let device = Device::Cpu;
    let (vocab, hidden, heads, inter, experts) = (32, 16, 2, 16, 4);
    let head_dim = hidden / heads;
    let mut tensors = HashMap::new();
    tensors.insert(
        "model.embed_tokens.weight".to_string(),
        zeros(&[vocab, hidden], &device),
    );
    tensors.insert("model.norm.weight".to_string(), ones(&[hidden], &device));
    tensors.insert(
        "lm_head.weight".to_string(),
        zeros(&[vocab, hidden], &device),
    );
    for l in 0..4 {
        let p = format!("model.layers.{l}");
        tensors.insert(
            format!("{p}.input_layernorm.weight"),
            ones(&[hidden], &device),
        );
        tensors.insert(
            format!("{p}.post_attention_layernorm.weight"),
            ones(&[hidden], &device),
        );
        for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            tensors.insert(
                format!("{p}.self_attn.{name}.weight"),
                zeros(&[hidden, hidden], &device),
            );
        }
        tensors.insert(
            format!("{p}.self_attn.q_norm.weight"),
            ones(&[head_dim], &device),
        );
        tensors.insert(
            format!("{p}.self_attn.k_norm.weight"),
            ones(&[head_dim], &device),
        );
        tensors.insert(
            format!("{p}.mlp.gate.weight"),
            zeros(&[experts, hidden], &device),
        );
        for e in 0..experts {
            for name in ["gate_proj", "up_proj"] {
                tensors.insert(
                    format!("{p}.mlp.experts.{e}.{name}.weight"),
                    zeros(&[inter, hidden], &device),
                );
            }
            tensors.insert(
                format!("{p}.mlp.experts.{e}.down_proj.weight"),
                zeros(&[hidden, inter], &device),
            );
        }
    }
    let cfg = format!(
        r#"{{
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": 4,
            "num_attention_heads": {heads},
            "max_position_embeddings": 64,
            "partial_rotary_factor": 0.5,
            "sliding_window": 16,
            "num_experts": {experts},
            "num_experts_per_tok": 2,
            "swiglu_limit": 7.0
        }}"#
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = MapleLoader
        .load(
            &cfg,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .unwrap();
    run_forward(model.as_ref(), vocab, 4, &device);
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("MapleForCausalLM").unwrap(),
        NormalLoaderType::Maple
    );
}

#[test]
fn bitnet_tiny_forward() {
    let device = Device::Cpu;
    let (vocab, hidden, heads, inter) = (32, 16, 2, 24);
    let mut tensors = HashMap::new();
    tensors.insert(
        "model.embed_tokens.weight".to_string(),
        zeros(&[vocab, hidden], &device),
    );
    tensors.insert("model.norm.weight".to_string(), ones(&[hidden], &device));
    tensors.insert(
        "lm_head.weight".to_string(),
        zeros(&[vocab, hidden], &device),
    );
    let p = "model.layers.0";
    tensors.insert(
        format!("{p}.input_layernorm.weight"),
        ones(&[hidden], &device),
    );
    tensors.insert(
        format!("{p}.post_attention_layernorm.weight"),
        ones(&[hidden], &device),
    );
    for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        tensors.insert(
            format!("{p}.self_attn.{name}.weight"),
            zeros(&[hidden, hidden], &device),
        );
        tensors.insert(format!("{p}.self_attn.{name}.scale"), ones(&[1], &device));
    }
    tensors.insert(
        format!("{p}.self_attn.attn_sub_norm.weight"),
        ones(&[hidden], &device),
    );
    for name in ["gate_proj", "up_proj"] {
        tensors.insert(
            format!("{p}.mlp.{name}.weight"),
            zeros(&[inter, hidden], &device),
        );
    }
    tensors.insert(
        format!("{p}.mlp.ffn_sub_norm.weight"),
        ones(&[inter], &device),
    );
    tensors.insert(
        format!("{p}.mlp.down_proj.weight"),
        zeros(&[hidden, inter], &device),
    );
    let cfg = format!(
        r#"{{
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": 1,
            "num_attention_heads": {heads},
            "max_position_embeddings": 64
        }}"#
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = BitNetLoader
        .load(
            &cfg,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .unwrap();
    run_forward(model.as_ref(), vocab, 4, &device);
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("BitnetForCausalLM").unwrap(),
        NormalLoaderType::BitNet
    );
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("BitNetForCausalLM").unwrap(),
        NormalLoaderType::BitNet
    );
}

use crate::tiny_harness::{loading_meta, ones, zeros};
use std::collections::HashMap;

use inference_models_other::loaders::BeamLoader;
use inference_nn::attention::FlashParams;
use inference_nn::loaders::{NormalLoaderType, NormalModelLoader};
use inference_nn::model::ModelForwardContext;
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::ShardedSafeTensors;
use inference_tensor::{DType, Device, Tensor};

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
    let flash = FlashParams::empty(true);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let logits = model.forward(&ids, &mut ctx).unwrap();
    assert_eq!(logits.dims3().unwrap(), (1, seq_len, vocab));
}

#[test]
fn beam_tiny_forward() {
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
    for l in 0..2 {
        let p = format!("model.layers.{l}");
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            tensors.insert(format!("{p}.{norm}.weight"), ones(&[hidden], &device));
        }
        for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            tensors.insert(
                format!("{p}.self_attn.{name}.weight"),
                zeros(&[hidden, hidden], &device),
            );
        }
        tensors.insert(
            format!("{p}.self_attn.gate_proj.weight"),
            zeros(&[heads, hidden], &device),
        );
        tensors.insert(
            format!("{p}.self_attn.q_norm.weight"),
            ones(&[head_dim], &device),
        );
        tensors.insert(
            format!("{p}.self_attn.k_norm.weight"),
            ones(&[head_dim], &device),
        );
        if l == 0 {
            for name in ["gate_proj", "up_proj"] {
                tensors.insert(
                    format!("{p}.mlp.{name}.weight"),
                    zeros(&[inter, hidden], &device),
                );
            }
            tensors.insert(
                format!("{p}.mlp.down_proj.weight"),
                zeros(&[hidden, inter], &device),
            );
        } else {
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
    }
    let cfg = format!(
        r#"{{
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": 2,
            "num_attention_heads": {heads},
            "max_position_embeddings": 64,
            "sliding_window": 16,
            "sliding_window_pattern": 2,
            "attn_temperature_tuning": 0.1,
            "floor_scale": 8.0,
            "num_experts": {experts},
            "num_experts_per_tok": 2,
            "first_k_dense_replace": 1,
            "final_logit_softcapping": 30.0
        }}"#
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = BeamLoader
        .load(
            &cfg,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .unwrap();
    run_forward(model.as_ref(), vocab, 4, &device);
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("BeamForCausalLM").unwrap(),
        NormalLoaderType::Beam
    );
}

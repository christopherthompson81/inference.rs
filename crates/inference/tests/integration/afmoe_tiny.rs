use crate::tiny_harness::{loading_meta, ones, zeros};
use std::collections::HashMap;

use inference_models_other::loaders::AfmoeLoader;
use inference_nn::attention::FlashParams;
use inference_nn::loaders::{NormalLoaderType, NormalModelLoader};
use inference_nn::model::ModelForwardContext;
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::ShardedSafeTensors;
use inference_tensor::{DType, Device, Tensor};

#[test]
fn afmoe_tiny_dense_and_moe_forward() {
    let device = Device::Cpu;
    let (vocab, hidden, heads, head_dim, inter, moe_inter, experts) = (32, 16, 2, 8, 32, 16, 4);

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

    for i in 0..2 {
        let p = format!("model.layers.{i}");
        for norm in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            tensors.insert(format!("{p}.{norm}.weight"), ones(&[hidden], &device));
        }
        for name in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"] {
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
        if i == 0 {
            tensors.insert(
                format!("{p}.mlp.gate_proj.weight"),
                zeros(&[inter, hidden], &device),
            );
            tensors.insert(
                format!("{p}.mlp.up_proj.weight"),
                zeros(&[inter, hidden], &device),
            );
            tensors.insert(
                format!("{p}.mlp.down_proj.weight"),
                zeros(&[hidden, inter], &device),
            );
        } else {
            tensors.insert(
                format!("{p}.mlp.router.gate.weight"),
                zeros(&[experts, hidden], &device),
            );
            tensors.insert(
                format!("{p}.mlp.router.expert_bias"),
                zeros(&[experts], &device),
            );
            for e in 0..experts {
                tensors.insert(
                    format!("{p}.mlp.experts.{e}.gate_proj.weight"),
                    zeros(&[moe_inter, hidden], &device),
                );
                tensors.insert(
                    format!("{p}.mlp.experts.{e}.up_proj.weight"),
                    zeros(&[moe_inter, hidden], &device),
                );
                tensors.insert(
                    format!("{p}.mlp.experts.{e}.down_proj.weight"),
                    zeros(&[hidden, moe_inter], &device),
                );
            }
            tensors.insert(
                format!("{p}.mlp.shared_experts.gate_proj.weight"),
                zeros(&[moe_inter, hidden], &device),
            );
            tensors.insert(
                format!("{p}.mlp.shared_experts.up_proj.weight"),
                zeros(&[moe_inter, hidden], &device),
            );
            tensors.insert(
                format!("{p}.mlp.shared_experts.down_proj.weight"),
                zeros(&[hidden, moe_inter], &device),
            );
        }
    }

    let config = format!(
        r#"{{
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": 2,
            "num_attention_heads": {heads},
            "num_key_value_heads": {heads},
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "hidden_act": "silu",
            "mup_enabled": true,
            "num_dense_layers": 1,
            "num_experts": {experts},
            "num_experts_per_tok": 2,
            "moe_intermediate_size": {moe_inter},
            "n_shared_experts": 1,
            "route_scale": 2.5,
            "sliding_window": 32,
            "layer_types": ["sliding_attention", "full_attention"],
            "gate_kind": "sigmoid",
            "bias_mode": "post_sigmoid"
        }}"#
    );

    assert_eq!(
        NormalLoaderType::from_causal_lm_name("AfmoeForCausalLM").unwrap(),
        NormalLoaderType::Afmoe
    );
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("LagunaForCausalLM").unwrap(),
        NormalLoaderType::Afmoe
    );
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("Kolibri1ForCausalLM").unwrap(),
        NormalLoaderType::Afmoe
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = AfmoeLoader
        .load(
            &config,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .expect("load afmoe");

    let input_ids = Tensor::from_vec(vec![1u32, 2u32, 3u32], (1, 3), &device).unwrap();
    let offsets = [0usize];
    let context_lens = [(0usize, 3usize)];
    let position_ids = [3usize];
    let flash = FlashParams::empty(true);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let logits = model.forward(&input_ids, &mut ctx).expect("afmoe forward");
    assert_eq!(logits.dims3().unwrap(), (1, 3, vocab));
}

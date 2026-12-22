use crate::tiny_harness::{loading_meta, ones, zeros};
use std::collections::HashMap;

use inference_models_llama::loaders::CogVlmLoader;
use inference_nn::attention::FlashParams;
use inference_nn::loaders::{MultimodalLoaderType, MultimodalModelLoader};
use inference_nn::model::ModelForwardContext;
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::ShardedSafeTensors;
use inference_tensor::{DType, Device, Tensor};

#[test]
fn cogvlm_tiny_registers_and_forwards() {
    let device = Device::Cpu;
    let (hidden, heads, layers, inter, vocab) = (16, 2, 1, 32, 32);
    let (v_hidden, v_heads, v_layers, v_inter, patch, img_size) = (16, 2, 1, 32, 4, 8);
    let n_patches = (img_size / patch) * (img_size / patch);

    let mut tensors = HashMap::new();
    let vm = "model.vision.model";
    tensors.insert(
        format!("{vm}.embeddings.patch_embedding.weight"),
        zeros(&[v_hidden, 3, patch, patch], &device),
    );
    tensors.insert(
        format!("{vm}.embeddings.patch_embedding.bias"),
        zeros(&[v_hidden], &device),
    );
    tensors.insert(
        format!("{vm}.embeddings.cls_embedding"),
        zeros(&[1, 1, v_hidden], &device),
    );
    tensors.insert(
        format!("{vm}.embeddings.position_embedding"),
        zeros(&[1, n_patches + 1, v_hidden], &device),
    );
    for i in 0..v_layers {
        let p = format!("{vm}.transformer.layers.{i}");
        tensors.insert(
            format!("{p}.input_layernorm.weight"),
            ones(&[v_hidden], &device),
        );
        tensors.insert(
            format!("{p}.input_layernorm.bias"),
            zeros(&[v_hidden], &device),
        );
        tensors.insert(
            format!("{p}.post_attention_layernorm.weight"),
            ones(&[v_hidden], &device),
        );
        tensors.insert(
            format!("{p}.post_attention_layernorm.bias"),
            zeros(&[v_hidden], &device),
        );
        tensors.insert(
            format!("{p}.self_attn.query_key_value.weight"),
            zeros(&[3 * v_hidden, v_hidden], &device),
        );
        tensors.insert(
            format!("{p}.self_attn.query_key_value.bias"),
            zeros(&[3 * v_hidden], &device),
        );
        tensors.insert(
            format!("{p}.self_attn.dense.weight"),
            zeros(&[v_hidden, v_hidden], &device),
        );
        tensors.insert(
            format!("{p}.self_attn.dense.bias"),
            zeros(&[v_hidden], &device),
        );
        tensors.insert(
            format!("{p}.mlp.fc1.weight"),
            zeros(&[v_inter, v_hidden], &device),
        );
        tensors.insert(format!("{p}.mlp.fc1.bias"), zeros(&[v_inter], &device));
        tensors.insert(
            format!("{p}.mlp.fc2.weight"),
            zeros(&[v_hidden, v_inter], &device),
        );
        tensors.insert(format!("{p}.mlp.fc2.bias"), zeros(&[v_hidden], &device));
    }

    let lp = "model.vision.linear_proj";
    tensors.insert(
        format!("{lp}.linear_proj.weight"),
        zeros(&[hidden, v_hidden], &device),
    );
    tensors.insert(format!("{lp}.linear_proj.bias"), zeros(&[hidden], &device));
    tensors.insert(format!("{lp}.norm1.weight"), ones(&[hidden], &device));
    tensors.insert(format!("{lp}.norm1.bias"), zeros(&[hidden], &device));
    tensors.insert(
        format!("{lp}.dense_h_to_4h.weight"),
        zeros(&[inter, hidden], &device),
    );
    tensors.insert(
        format!("{lp}.gate_proj.weight"),
        zeros(&[inter, hidden], &device),
    );
    tensors.insert(
        format!("{lp}.dense_4h_to_h.weight"),
        zeros(&[hidden, inter], &device),
    );
    tensors.insert(format!("{lp}.boi"), zeros(&[1, 1, hidden], &device));
    tensors.insert(format!("{lp}.eoi"), zeros(&[1, 1, hidden], &device));

    tensors.insert(
        "model.embed_tokens.weight".to_string(),
        zeros(&[vocab, hidden], &device),
    );
    tensors.insert("model.norm.weight".to_string(), ones(&[hidden], &device));
    tensors.insert(
        "lm_head.weight".to_string(),
        zeros(&[vocab, hidden], &device),
    );
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        tensors.insert(
            format!("{p}.input_layernorm.weight"),
            ones(&[hidden], &device),
        );
        tensors.insert(
            format!("{p}.post_attention_layernorm.weight"),
            ones(&[hidden], &device),
        );
        for prefix in ["language_expert", "vision_expert"] {
            tensors.insert(
                format!("{p}.self_attn.{prefix}_query_key_value.weight"),
                zeros(&[3 * hidden, hidden], &device),
            );
            tensors.insert(
                format!("{p}.self_attn.{prefix}_dense.weight"),
                zeros(&[hidden, hidden], &device),
            );
        }
        for mlp in ["language_mlp", "vision_mlp"] {
            tensors.insert(
                format!("{p}.mlp.{mlp}.gate_proj.weight"),
                zeros(&[inter, hidden], &device),
            );
            tensors.insert(
                format!("{p}.mlp.{mlp}.up_proj.weight"),
                zeros(&[inter, hidden], &device),
            );
            tensors.insert(
                format!("{p}.mlp.{mlp}.down_proj.weight"),
                zeros(&[hidden, inter], &device),
            );
        }
    }

    let config = format!(
        r#"{{
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": {layers},
            "num_attention_heads": {heads},
            "num_key_value_heads": {heads},
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "hidden_act": "silu",
            "tie_word_embeddings": false,
            "vision_config": {{
                "hidden_size": {v_hidden},
                "intermediate_size": {v_inter},
                "num_hidden_layers": {v_layers},
                "num_attention_heads": {v_heads},
                "in_channels": 3,
                "patch_size": {patch},
                "image_size": {img_size},
                "layer_norm_eps": 1e-5
            }}
        }}"#
    );

    assert_eq!(
        MultimodalLoaderType::from_causal_lm_name("CogVLMForCausalLM").unwrap(),
        MultimodalLoaderType::CogVlm
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = CogVlmLoader
        .load(
            &config,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .expect("load cogvlm");

    let input_ids = Tensor::from_vec(vec![1u32, 2u32, 3u32], (1, 3), &device).unwrap();
    let offsets = [0usize];
    let context_lens = [(0usize, 3usize)];
    let position_ids = [3usize];
    let flash = FlashParams::empty(true);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let logits = model
        .forward(&input_ids, None, Box::new(()), &mut ctx)
        .expect("cogvlm forward");
    assert_eq!(logits.dims3().unwrap(), (1, 3, vocab));
}

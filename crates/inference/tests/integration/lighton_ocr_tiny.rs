use crate::tiny_harness::{loading_meta, ones, zeros};
use std::collections::HashMap;

use inference_models_qwen::loaders::LightOnOcrLoader;
use inference_nn::attention::FlashParams;
use inference_nn::loaders::{MultimodalLoaderType, MultimodalModelLoader};
use inference_nn::model::ModelForwardContext;
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::ShardedSafeTensors;
use inference_tensor::{DType, Device, Tensor};

#[test]
fn lighton_ocr_tiny_registers_and_forwards_text() {
    let device = Device::Cpu;
    let (hidden, heads, layers, inter, vocab) = (16, 2, 1, 32, 32);
    let head_dim = hidden / heads;
    let (v_hidden, v_heads, v_layers, v_inter, patch) = (16, 2, 1, 32, 4);

    let mut tensors = HashMap::new();
    // Qwen3 text has q_norm/k_norm (no bias) under language_model.model.
    let m = "language_model.model";
    tensors.insert(
        format!("{m}.embed_tokens.weight"),
        zeros(&[vocab, hidden], &device),
    );
    tensors.insert(format!("{m}.norm.weight"), ones(&[hidden], &device));
    tensors.insert(
        "language_model.lm_head.weight".to_string(),
        zeros(&[vocab, hidden], &device),
    );
    for i in 0..layers {
        let p = format!("{m}.layers.{i}");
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
    }

    // Pixtral vision encoder under model.vision_encoder.
    let ve = "model.vision_encoder";
    tensors.insert(
        format!("{ve}.patch_conv.weight"),
        zeros(&[v_hidden, 3, patch, patch], &device),
    );
    tensors.insert(format!("{ve}.ln_pre.weight"), ones(&[v_hidden], &device));
    for i in 0..v_layers {
        let p = format!("{ve}.transformer.layers.{i}");
        tensors.insert(
            format!("{p}.attention_norm.weight"),
            ones(&[v_hidden], &device),
        );
        tensors.insert(format!("{p}.ffn_norm.weight"), ones(&[v_hidden], &device));
        for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            tensors.insert(
                format!("{p}.attention.{name}.weight"),
                zeros(&[v_hidden, v_hidden], &device),
            );
        }
        tensors.insert(
            format!("{p}.feed_forward.gate_proj.weight"),
            zeros(&[v_inter, v_hidden], &device),
        );
        tensors.insert(
            format!("{p}.feed_forward.up_proj.weight"),
            zeros(&[v_inter, v_hidden], &device),
        );
        tensors.insert(
            format!("{p}.feed_forward.down_proj.weight"),
            zeros(&[v_hidden, v_inter], &device),
        );
    }

    // Mistral3 projector under model.vision_projection.
    let vp = "model.vision_projection";
    tensors.insert(format!("{vp}.norm.weight"), ones(&[v_hidden], &device));
    tensors.insert(
        format!("{vp}.patch_merger.merging_layer.weight"),
        zeros(&[v_hidden, v_hidden * 4], &device),
    );
    tensors.insert(
        format!("{vp}.linear_1.weight"),
        zeros(&[hidden, v_hidden], &device),
    );
    tensors.insert(
        format!("{vp}.linear_2.weight"),
        zeros(&[hidden, hidden], &device),
    );

    let config = format!(
        r#"{{
            "text_config": {{
                "vocab_size": {vocab},
                "hidden_size": {hidden},
                "intermediate_size": {inter},
                "num_hidden_layers": {layers},
                "num_attention_heads": {heads},
                "num_key_value_heads": {heads},
                "max_position_embeddings": 64,
                "rope_theta": 1000000.0,
                "rms_norm_eps": 1e-6,
                "hidden_act": "silu",
                "tie_word_embeddings": false,
                "max_window_layers": {layers},
                "use_sliding_window": false
            }},
            "vision_config": {{
                "hidden_size": {v_hidden},
                "intermediate_size": {v_inter},
                "num_hidden_layers": {v_layers},
                "num_attention_heads": {v_heads},
                "num_channels": 3,
                "image_size": 8,
                "patch_size": {patch},
                "hidden_act": "silu",
                "rope_theta": 10000.0
            }},
            "spatial_merge_size": 2,
            "projector_hidden_act": "gelu",
            "multimodal_projector_bias": false,
            "image_token_index": 30
        }}"#
    );

    assert_eq!(
        MultimodalLoaderType::from_causal_lm_name("LightOnOCRForConditionalGeneration").unwrap(),
        MultimodalLoaderType::LightOnOcr
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = LightOnOcrLoader
        .load(
            &config,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .expect("load lighton_ocr");

    let input_ids = Tensor::from_vec(vec![1u32, 2u32, 3u32], (1, 3), &device).unwrap();
    let offsets = [0usize];
    let context_lens = [(0usize, 3usize)];
    let position_ids = [3usize];
    let flash = FlashParams::empty(true);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let logits = model
        .forward(&input_ids, None, Box::new(()), &mut ctx)
        .expect("lighton_ocr forward");
    assert_eq!(logits.dims3().unwrap(), (1, 3, vocab));
}

use crate::tiny_harness::{loading_meta, ones, zeros};
use std::collections::HashMap;

use inference_models_llama::loaders::JanusProLoader;
use inference_nn::attention::FlashParams;
use inference_nn::loaders::{MultimodalLoaderType, MultimodalModelLoader};
use inference_nn::model::ModelForwardContext;
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::ShardedSafeTensors;
use inference_tensor::{DType, Device, Tensor};

#[allow(clippy::too_many_arguments)]
fn insert_llama_text(
    tensors: &mut HashMap<String, Tensor>,
    prefix: &str,
    vocab: usize,
    hidden: usize,
    head_dim: usize,
    inter: usize,
    layers: usize,
    qk_norm: bool,
    device: &Device,
) {
    let m = format!("{prefix}model");
    tensors.insert(
        format!("{m}.embed_tokens.weight"),
        zeros(&[vocab, hidden], device),
    );
    tensors.insert(format!("{m}.norm.weight"), ones(&[hidden], device));
    tensors.insert(
        format!("{prefix}lm_head.weight"),
        zeros(&[vocab, hidden], device),
    );
    for i in 0..layers {
        let p = format!("{m}.layers.{i}");
        tensors.insert(
            format!("{p}.input_layernorm.weight"),
            ones(&[hidden], device),
        );
        tensors.insert(
            format!("{p}.post_attention_layernorm.weight"),
            ones(&[hidden], device),
        );
        for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            tensors.insert(
                format!("{p}.self_attn.{name}.weight"),
                zeros(&[hidden, hidden], device),
            );
        }
        if qk_norm {
            tensors.insert(
                format!("{p}.self_attn.q_norm.weight"),
                ones(&[head_dim], device),
            );
            tensors.insert(
                format!("{p}.self_attn.q_norm.bias"),
                zeros(&[head_dim], device),
            );
            tensors.insert(
                format!("{p}.self_attn.k_norm.weight"),
                ones(&[head_dim], device),
            );
            tensors.insert(
                format!("{p}.self_attn.k_norm.bias"),
                zeros(&[head_dim], device),
            );
        }
        tensors.insert(
            format!("{p}.mlp.gate_proj.weight"),
            zeros(&[inter, hidden], device),
        );
        tensors.insert(
            format!("{p}.mlp.up_proj.weight"),
            zeros(&[inter, hidden], device),
        );
        tensors.insert(
            format!("{p}.mlp.down_proj.weight"),
            zeros(&[hidden, inter], device),
        );
    }
}

#[test]
fn janus_pro_tiny_registers_and_forwards_text() {
    let device = Device::Cpu;
    let (hidden, heads, layers, inter, vocab) = (16, 2, 1, 32, 32);
    let head_dim = hidden / heads;
    let (v_hidden, v_heads, v_layers, v_inter, patch, img_size) = (16, 2, 1, 32, 4, 8);
    let num_patches = (img_size / patch) * (img_size / patch);

    let mut tensors = HashMap::new();
    insert_llama_text(
        &mut tensors,
        "language_model.",
        vocab,
        hidden,
        head_dim,
        inter,
        layers,
        false,
        &device,
    );

    // SigLIP vision tower under vision_model.vision_tower.
    let vt = "vision_model.vision_tower";
    tensors.insert(
        format!("{vt}.embeddings.patch_embedding.weight"),
        zeros(&[v_hidden, 3, patch, patch], &device),
    );
    tensors.insert(
        format!("{vt}.embeddings.patch_embedding.bias"),
        zeros(&[v_hidden], &device),
    );
    tensors.insert(
        format!("{vt}.embeddings.position_embedding.weight"),
        zeros(&[num_patches, v_hidden], &device),
    );
    for i in 0..v_layers {
        let p = format!("{vt}.encoder.layers.{i}");
        tensors.insert(
            format!("{p}.layer_norm1.weight"),
            ones(&[v_hidden], &device),
        );
        tensors.insert(format!("{p}.layer_norm1.bias"), zeros(&[v_hidden], &device));
        tensors.insert(
            format!("{p}.layer_norm2.weight"),
            ones(&[v_hidden], &device),
        );
        tensors.insert(format!("{p}.layer_norm2.bias"), zeros(&[v_hidden], &device));
        for name in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            tensors.insert(
                format!("{p}.self_attn.{name}.weight"),
                zeros(&[v_hidden, v_hidden], &device),
            );
            tensors.insert(
                format!("{p}.self_attn.{name}.bias"),
                zeros(&[v_hidden], &device),
            );
        }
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
    tensors.insert(
        format!("{vt}.post_layernorm.weight"),
        ones(&[v_hidden], &device),
    );
    tensors.insert(
        format!("{vt}.post_layernorm.bias"),
        zeros(&[v_hidden], &device),
    );

    // 2-layer GELU aligner under aligner.layers.{0,2}.
    tensors.insert(
        "aligner.layers.0.weight".to_string(),
        zeros(&[hidden, v_hidden], &device),
    );
    tensors.insert(
        "aligner.layers.0.bias".to_string(),
        zeros(&[hidden], &device),
    );
    tensors.insert(
        "aligner.layers.2.weight".to_string(),
        zeros(&[hidden, hidden], &device),
    );
    tensors.insert(
        "aligner.layers.2.bias".to_string(),
        zeros(&[hidden], &device),
    );

    let config = format!(
        r#"{{
            "language_config": {{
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
                "max_window_layers": {layers},
                "use_sliding_window": false
            }},
            "vision_config": {{
                "hidden_size": {v_hidden},
                "intermediate_size": {v_inter},
                "num_hidden_layers": {v_layers},
                "num_attention_heads": {v_heads},
                "num_channels": 3,
                "image_size": {img_size},
                "patch_size": {patch}
            }},
            "image_token_index": 30
        }}"#
    );

    assert_eq!(
        MultimodalLoaderType::from_causal_lm_name("JanusForConditionalGeneration").unwrap(),
        MultimodalLoaderType::JanusPro
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = JanusProLoader
        .load(
            &config,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .expect("load janus_pro");

    let input_ids = Tensor::from_vec(vec![1u32, 2u32, 3u32], (1, 3), &device).unwrap();
    let offsets = [0usize];
    let context_lens = [(0usize, 3usize)];
    let position_ids = [3usize];
    let flash = FlashParams::empty(true);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let logits = model
        .forward(&input_ids, None, Box::new(()), &mut ctx)
        .expect("janus_pro forward");
    assert_eq!(logits.dims3().unwrap(), (1, 3, vocab));
}

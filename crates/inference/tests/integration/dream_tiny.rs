use inference_models_qwen::loaders::DreamLoader;
use std::collections::HashMap;

use crate::tiny_harness::{loading_meta, ones, zeros};
use inference_nn::attention::FlashParams;
use inference_nn::loaders::{NormalLoaderType, NormalModelLoader};
use inference_nn::model::ModelForwardContext;
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::ShardedSafeTensors;
use inference_tensor::{DType, Device, Tensor};

#[test]
fn dream_tiny_block_diffusion_forward() {
    let device = Device::Cpu;
    let hidden = 16;
    let heads = 2;
    let kv_heads = 2;
    let layers = 2;
    let inter = 32;
    let vocab = 32;
    let mask_id = 31u32;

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
        for name in ["q_proj", "k_proj", "v_proj"] {
            tensors.insert(
                format!("{p}.self_attn.{name}.weight"),
                zeros(&[hidden, hidden], &device),
            );
            tensors.insert(
                format!("{p}.self_attn.{name}.bias"),
                zeros(&[hidden], &device),
            );
        }
        tensors.insert(
            format!("{p}.self_attn.o_proj.weight"),
            zeros(&[hidden, hidden], &device),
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

    let config = format!(
        r#"{{
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": {layers},
            "num_attention_heads": {heads},
            "num_key_value_heads": {kv_heads},
            "max_position_embeddings": 64,
            "rope_theta": 1000000.0,
            "rms_norm_eps": 1e-6,
            "hidden_act": "silu",
            "tie_word_embeddings": false,
            "mask_token_id": {mask_id}
        }}"#
    );

    assert_eq!(
        NormalLoaderType::from_causal_lm_name("DreamModel").unwrap(),
        NormalLoaderType::Dream
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = DreamLoader
        .load(
            &config,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .expect("load dream");

    assert!(model.is_block_diffusion());
    assert!(model.bidirectional_prompt());
    model.configure_block_diffusion(r#"{"steps": 2, "canvas_length": 4, "block_length": 2}"#);

    let input_ids = Tensor::from_vec(vec![1u32, 2u32, 3u32], (1, 3), &device).unwrap();
    let offsets = [0usize];
    let context_lens = [(0usize, 3usize)];
    let position_ids = [3usize];
    let flash = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let out = model.forward(&input_ids, &mut ctx).expect("dream forward");
    assert_eq!(out.dtype(), DType::U32);
    assert_eq!(out.dims2().unwrap(), (1, 4));
    assert!(model.take_block_denoise_time().is_some());
}

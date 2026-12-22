use inference_models_llama::loaders::LladaLoader;
use std::collections::HashMap;

use crate::tiny_harness::{loading_meta, ones, zeros};
use inference_nn::attention::FlashParams;
use inference_nn::loaders::{NormalLoaderType, NormalModelLoader};
use inference_nn::model::ModelForwardContext;
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::ShardedSafeTensors;
use inference_tensor::{DType, Device, Tensor};

#[test]
fn llada_tiny_block_diffusion_forward() {
    let device = Device::Cpu;
    let d_model = 16;
    let n_heads = 2;
    let n_layers = 2;
    let mlp_hidden = 32;
    let vocab = 32;
    let mask_id = 31u32;

    let mut tensors = HashMap::new();
    tensors.insert(
        "model.transformer.wte.weight".to_string(),
        zeros(&[vocab, d_model], &device),
    );
    tensors.insert(
        "model.transformer.ln_f.weight".to_string(),
        ones(&[d_model], &device),
    );
    tensors.insert(
        "model.transformer.ff_out.weight".to_string(),
        zeros(&[vocab, d_model], &device),
    );
    for i in 0..n_layers {
        let p = format!("model.transformer.blocks.{i}");
        tensors.insert(format!("{p}.attn_norm.weight"), ones(&[d_model], &device));
        tensors.insert(
            format!("{p}.q_proj.weight"),
            zeros(&[d_model, d_model], &device),
        );
        tensors.insert(
            format!("{p}.k_proj.weight"),
            zeros(&[d_model, d_model], &device),
        );
        tensors.insert(
            format!("{p}.v_proj.weight"),
            zeros(&[d_model, d_model], &device),
        );
        tensors.insert(
            format!("{p}.attn_out.weight"),
            zeros(&[d_model, d_model], &device),
        );
        tensors.insert(format!("{p}.ff_norm.weight"), ones(&[d_model], &device));
        tensors.insert(
            format!("{p}.ff_proj.weight"),
            zeros(&[mlp_hidden, d_model], &device),
        );
        tensors.insert(
            format!("{p}.up_proj.weight"),
            zeros(&[mlp_hidden, d_model], &device),
        );
        tensors.insert(
            format!("{p}.ff_out.weight"),
            zeros(&[d_model, mlp_hidden], &device),
        );
    }

    let config = format!(
        r#"{{
            "d_model": {d_model},
            "n_heads": {n_heads},
            "n_layers": {n_layers},
            "mlp_hidden_size": {mlp_hidden},
            "vocab_size": {vocab},
            "max_sequence_length": 64,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "mask_token_id": {mask_id},
            "weight_tying": false
        }}"#
    );

    assert_eq!(
        NormalLoaderType::from_causal_lm_name("LLaDAModelLM").unwrap(),
        NormalLoaderType::Llada
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = LladaLoader
        .load(
            &config,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .expect("load llada");

    assert!(model.is_block_diffusion());
    assert!(model.bidirectional_prompt());
    model.configure_block_diffusion(r#"{"steps": 2, "canvas_length": 4, "block_length": 2}"#);

    let input_ids = Tensor::from_vec(vec![1u32, 2u32, 3u32], (1, 3), &device).unwrap();
    let offsets = [0usize];
    let context_lens = [(0usize, 3usize)];
    let position_ids = [3usize];
    let flash = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let out = model.forward(&input_ids, &mut ctx).expect("llada forward");
    assert_eq!(out.dtype(), DType::U32);
    assert_eq!(out.dims2().unwrap(), (1, 4));
    assert!(model.take_block_denoise_time().is_some());
}

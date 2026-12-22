use crate::tiny_harness::{loading_meta, ones, zeros};
use std::collections::HashMap;

use inference_models_llama::loaders::ChameleonLoader;
use inference_nn::attention::FlashParams;
use inference_nn::loaders::{NormalLoaderType, NormalModelLoader};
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
fn chameleon_tiny_text_forward() {
    let device = Device::Cpu;
    let (hidden, heads, layers, inter, vocab) = (16, 2, 2, 32, 32);
    let head_dim = hidden / heads;

    let mut tensors = HashMap::new();
    insert_llama_text(
        &mut tensors,
        "",
        vocab,
        hidden,
        head_dim,
        inter,
        layers,
        true,
        &device,
    );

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
            "qk_norm": true,
            "swin_norm": true,
            "tie_word_embeddings": false
        }}"#
    );

    assert_eq!(
        NormalLoaderType::from_causal_lm_name("ChameleonForConditionalGeneration").unwrap(),
        NormalLoaderType::Chameleon
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = ChameleonLoader
        .load(
            &config,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .expect("load chameleon");

    let input_ids = Tensor::from_vec(vec![1u32, 2u32, 3u32], (1, 3), &device).unwrap();
    let offsets = [0usize];
    let context_lens = [(0usize, 3usize)];
    let position_ids = [3usize];
    let flash = FlashParams::empty(true);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let logits = model
        .forward(&input_ids, &mut ctx)
        .expect("chameleon forward");
    assert_eq!(logits.dims3().unwrap(), (1, 3, vocab));
}

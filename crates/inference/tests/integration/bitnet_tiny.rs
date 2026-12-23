use inference_models_other::loaders::BitNetLoader;
use std::collections::HashMap;

use crate::tiny_harness::{loading_meta, ones, zeros};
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
    // the layers append to their own cache, so a paged scheduler would feed them stale prompts
    assert!(!BitNetLoader.supports_paged_attention(&cfg).unwrap());
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("BitnetForCausalLM").unwrap(),
        NormalLoaderType::BitNet
    );
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("BitNetForCausalLM").unwrap(),
        NormalLoaderType::BitNet
    );
}

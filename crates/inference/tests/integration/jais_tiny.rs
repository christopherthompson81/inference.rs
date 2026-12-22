use crate::tiny_harness::{loading_meta, ones, zeros};
use std::collections::HashMap;

use inference_models_other::loaders::JaisLoader;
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
fn jais_tiny_forward() {
    let device = Device::Cpu;
    let (vocab, hidden, heads, inter) = (32, 16, 2, 24);
    let mut tensors = HashMap::new();
    tensors.insert(
        "transformer.wte.weight".to_string(),
        zeros(&[vocab, hidden], &device),
    );
    tensors.insert(
        "transformer.ln_f.weight".to_string(),
        ones(&[hidden], &device),
    );
    tensors.insert(
        "transformer.ln_f.bias".to_string(),
        zeros(&[hidden], &device),
    );
    tensors.insert(
        "lm_head.weight".to_string(),
        zeros(&[vocab, hidden], &device),
    );
    let p = "transformer.h.0";
    for norm in ["ln_1", "ln_2"] {
        tensors.insert(format!("{p}.{norm}.weight"), ones(&[hidden], &device));
        tensors.insert(format!("{p}.{norm}.bias"), zeros(&[hidden], &device));
    }
    tensors.insert(
        format!("{p}.attn.c_attn.weight"),
        zeros(&[hidden * 3, hidden], &device),
    );
    tensors.insert(
        format!("{p}.attn.c_attn.bias"),
        zeros(&[hidden * 3], &device),
    );
    tensors.insert(
        format!("{p}.attn.c_proj.weight"),
        zeros(&[hidden, hidden], &device),
    );
    tensors.insert(format!("{p}.attn.c_proj.bias"), zeros(&[hidden], &device));
    for name in ["c_fc", "c_fc2"] {
        tensors.insert(
            format!("{p}.mlp.{name}.weight"),
            zeros(&[inter, hidden], &device),
        );
        tensors.insert(format!("{p}.mlp.{name}.bias"), zeros(&[inter], &device));
    }
    tensors.insert(
        format!("{p}.mlp.c_proj.weight"),
        zeros(&[hidden, inter], &device),
    );
    tensors.insert(format!("{p}.mlp.c_proj.bias"), zeros(&[hidden], &device));
    let cfg = format!(
        r#"{{
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": 1,
            "num_attention_heads": {heads},
            "max_position_embeddings": 64,
            "mup_embeddings_scale": 1.5,
            "mup_output_alpha": 0.5,
            "mup_width_scale": 2.0
        }}"#
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = JaisLoader
        .load(
            &cfg,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .unwrap();
    run_forward(model.as_ref(), vocab, 4, &device);
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("JAISLMHeadModel").unwrap(),
        NormalLoaderType::Jais
    );
}

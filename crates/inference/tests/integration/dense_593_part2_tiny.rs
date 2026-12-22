use std::collections::HashMap;
use std::sync::Arc;

use inference_models_other::loaders::{
    BeamLoader, JaisLoader, Plamo2Loader, Plamo3Loader, PlamoLoader,
};
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::loaders::{NormalLoaderType, NormalModelLoader};
use inference_nn::model::{ModelForwardContext, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::ShardedSafeTensors;
use inference_tensor::{DType, Device, Tensor};

fn zeros(shape: &[usize], device: &Device) -> Tensor {
    Tensor::zeros(shape, DType::F32, device).unwrap()
}

fn ones(shape: &[usize], device: &Device) -> Tensor {
    Tensor::ones(shape, DType::F32, device).unwrap()
}

fn loading_meta(device: &Device) -> NormalLoadingMetadata {
    NormalLoadingMetadata {
        paged_kv: None,
        mapper: Box::new(DummyDeviceMapper {
            nm_device: device.clone(),
        }),
        loading_isq: false,
        real_device: device.clone(),
        multi_progress: Arc::new(indicatif::MultiProgress::new()),
        matformer_slicing_config: None,
        rope_pairing: None,
    }
}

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
    let flash = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let logits = model.forward(&ids, &mut ctx).unwrap();
    assert_eq!(logits.dims3().unwrap(), (1, seq_len, vocab));
}

#[test]
fn plamo_tiny_forward() {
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
    tensors.insert(format!("{p}.norm.weight"), ones(&[hidden], &device));
    for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        tensors.insert(
            format!("{p}.self_attn.{name}.weight"),
            zeros(&[hidden, hidden], &device),
        );
    }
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
    let model = PlamoLoader
        .load(
            &cfg,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .unwrap();
    run_forward(model.as_ref(), vocab, 4, &device);
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("PlamoForCausalLM").unwrap(),
        NormalLoaderType::Plamo
    );
}

#[test]
fn plamo2_tiny_forward() {
    let device = Device::Cpu;
    let (vocab, hidden, heads, inter, d_state, d_conv) = (32, 16, 2, 24, 4, 3);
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
        tensors.insert(
            format!("{p}.input_layernorm.weight"),
            ones(&[hidden], &device),
        );
        tensors.insert(
            format!("{p}.post_attention_layernorm.weight"),
            ones(&[hidden], &device),
        );
        if l == 0 {
            tensors.insert(
                format!("{p}.mamba.in_proj.weight"),
                zeros(&[hidden * 2, hidden], &device),
            );
            tensors.insert(
                format!("{p}.mamba.conv1d.weight"),
                zeros(&[hidden, d_conv], &device),
            );
            tensors.insert(format!("{p}.mamba.conv1d.bias"), zeros(&[hidden], &device));
            tensors.insert(
                format!("{p}.mamba.dt_proj.weight"),
                zeros(&[hidden, hidden], &device),
            );
            tensors.insert(
                format!("{p}.mamba.A_log"),
                zeros(&[hidden, d_state], &device),
            );
            tensors.insert(format!("{p}.mamba.D"), ones(&[hidden], &device));
            tensors.insert(
                format!("{p}.mamba.out_proj.weight"),
                zeros(&[hidden, hidden], &device),
            );
        } else {
            for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                tensors.insert(
                    format!("{p}.self_attn.{name}.weight"),
                    zeros(&[hidden, hidden], &device),
                );
            }
        }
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
    }
    let cfg = format!(
        r#"{{
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": 2,
            "num_attention_heads": {heads},
            "max_position_embeddings": 64,
            "mamba_d_state": {d_state},
            "mamba_d_conv": {d_conv},
            "attn_layer_idxs": [1]
        }}"#
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = Plamo2Loader
        .load(
            &cfg,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .unwrap();
    run_forward(model.as_ref(), vocab, 4, &device);
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("Plamo2ForCausalLM").unwrap(),
        NormalLoaderType::Plamo2
    );
}

#[test]
fn plamo3_tiny_forward() {
    let device = Device::Cpu;
    let (vocab, hidden, heads, inter) = (32, 16, 2, 24);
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
        tensors.insert(
            format!("{p}.self_attn.qkv_proj.weight"),
            zeros(&[hidden * 3, hidden], &device),
        );
        tensors.insert(
            format!("{p}.self_attn.q_norm.weight"),
            ones(&[head_dim], &device),
        );
        tensors.insert(
            format!("{p}.self_attn.k_norm.weight"),
            ones(&[head_dim], &device),
        );
        tensors.insert(
            format!("{p}.self_attn.o_proj.weight"),
            zeros(&[hidden, hidden], &device),
        );
        tensors.insert(
            format!("{p}.mlp.gate_up_proj.weight"),
            zeros(&[inter * 2, hidden], &device),
        );
        tensors.insert(
            format!("{p}.mlp.down_proj.weight"),
            zeros(&[hidden, inter], &device),
        );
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
            "sliding_window_pattern": 2
        }}"#
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = Plamo3Loader
        .load(
            &cfg,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .unwrap();
    run_forward(model.as_ref(), vocab, 4, &device);
    assert_eq!(
        NormalLoaderType::from_causal_lm_name("Plamo3ForCausalLM").unwrap(),
        NormalLoaderType::Plamo3
    );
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

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_llama::loaders::{ApertusLoader, ArceeLoader, NanbeigeLoader};
use inference_models_other::loaders::Jais2Loader;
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

#[test]
fn arcee_tiny_forward() {
    let device = Device::Cpu;
    let (vocab, hidden, heads, inter) = (32, 16, 2, 32);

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
    }
    tensors.insert(
        format!("{p}.mlp.up_proj.weight"),
        zeros(&[inter, hidden], &device),
    );
    tensors.insert(
        format!("{p}.mlp.down_proj.weight"),
        zeros(&[hidden, inter], &device),
    );

    let config = format!(
        r#"{{
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": 1,
            "num_attention_heads": {heads},
            "num_key_value_heads": {heads},
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "hidden_act": "relu2"
        }}"#
    );

    assert_eq!(
        NormalLoaderType::from_causal_lm_name("ArceeForCausalLM").unwrap(),
        NormalLoaderType::Arcee
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = ArceeLoader
        .load(
            &config,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .expect("load arcee");

    let input_ids = Tensor::from_vec(vec![1u32, 2u32, 3u32], (1, 3), &device).unwrap();
    let offsets = [0usize];
    let context_lens = [(0usize, 3usize)];
    let position_ids = [3usize];
    let flash = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let logits = model.forward(&input_ids, &mut ctx).expect("arcee forward");
    assert_eq!(logits.dims3().unwrap(), (1, 3, vocab));
}

#[test]
fn apertus_tiny_forward() {
    let device = Device::Cpu;
    let (vocab, hidden, heads, head_dim, inter) = (32, 16, 2, 8, 32);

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
        format!("{p}.attention_layernorm.weight"),
        ones(&[hidden], &device),
    );
    tensors.insert(
        format!("{p}.feedforward_layernorm.weight"),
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
        format!("{p}.mlp.up_proj.weight"),
        zeros(&[inter, hidden], &device),
    );
    tensors.insert(
        format!("{p}.mlp.down_proj.weight"),
        zeros(&[hidden, inter], &device),
    );

    let config = format!(
        r#"{{
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": 1,
            "num_attention_heads": {heads},
            "num_key_value_heads": {heads},
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-5,
            "rope_theta": 12000000.0
        }}"#
    );

    assert_eq!(
        NormalLoaderType::from_causal_lm_name("ApertusForCausalLM").unwrap(),
        NormalLoaderType::Apertus
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = ApertusLoader
        .load(
            &config,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .expect("load apertus");

    let input_ids = Tensor::from_vec(vec![1u32, 2u32, 3u32], (1, 3), &device).unwrap();
    let offsets = [0usize];
    let context_lens = [(0usize, 3usize)];
    let position_ids = [3usize];
    let flash = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let logits = model
        .forward(&input_ids, &mut ctx)
        .expect("apertus forward");
    assert_eq!(logits.dims3().unwrap(), (1, 3, vocab));
}

#[test]
fn nanbeige_tiny_looped_forward() {
    let device = Device::Cpu;
    let (vocab, hidden, heads, inter) = (32, 16, 2, 32);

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

    let config = format!(
        r#"{{
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": 1,
            "num_attention_heads": {heads},
            "num_key_value_heads": {heads},
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "num_loops": 2,
            "skip_loop_final_norm": false
        }}"#
    );

    assert_eq!(
        NormalLoaderType::from_causal_lm_name("NanbeigeForCausalLM").unwrap(),
        NormalLoaderType::Nanbeige
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = NanbeigeLoader
        .load(
            &config,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .expect("load nanbeige");

    assert_eq!(model.config().num_layers, 2);
    let input_ids = Tensor::from_vec(vec![1u32, 2u32, 3u32], (1, 3), &device).unwrap();
    let offsets = [0usize];
    let context_lens = [(0usize, 3usize)];
    let position_ids = [3usize];
    let flash = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let logits = model
        .forward(&input_ids, &mut ctx)
        .expect("nanbeige forward");
    assert_eq!(logits.dims3().unwrap(), (1, 3, vocab));
}

#[test]
fn jais2_tiny_forward() {
    let device = Device::Cpu;
    let (vocab, hidden, heads, inter) = (32, 16, 2, 32);

    let mut tensors = HashMap::new();
    tensors.insert(
        "model.embed_tokens.weight".to_string(),
        zeros(&[vocab, hidden], &device),
    );
    tensors.insert("model.norm.weight".to_string(), ones(&[hidden], &device));
    tensors.insert("model.norm.bias".to_string(), zeros(&[hidden], &device));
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
        format!("{p}.input_layernorm.bias"),
        zeros(&[hidden], &device),
    );
    tensors.insert(
        format!("{p}.post_attention_layernorm.weight"),
        ones(&[hidden], &device),
    );
    tensors.insert(
        format!("{p}.post_attention_layernorm.bias"),
        zeros(&[hidden], &device),
    );
    for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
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
        format!("{p}.mlp.up_proj.weight"),
        zeros(&[inter, hidden], &device),
    );
    tensors.insert(format!("{p}.mlp.up_proj.bias"), zeros(&[inter], &device));
    tensors.insert(
        format!("{p}.mlp.down_proj.weight"),
        zeros(&[hidden, inter], &device),
    );
    tensors.insert(format!("{p}.mlp.down_proj.bias"), zeros(&[hidden], &device));

    let config = format!(
        r#"{{
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": {inter},
            "num_hidden_layers": 1,
            "num_attention_heads": {heads},
            "num_key_value_heads": {heads},
            "max_position_embeddings": 64,
            "layer_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "hidden_act": "relu2",
            "attention_bias": true,
            "mlp_bias": true
        }}"#
    );

    assert_eq!(
        NormalLoaderType::from_causal_lm_name("Jais2ForCausalLM").unwrap(),
        NormalLoaderType::Jais2
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = Jais2Loader
        .load(
            &config,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .expect("load jais2");

    let input_ids = Tensor::from_vec(vec![1u32, 2u32, 3u32], (1, 3), &device).unwrap();
    let offsets = [0usize];
    let context_lens = [(0usize, 3usize)];
    let position_ids = [3usize];
    let flash = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let logits = model.forward(&input_ids, &mut ctx).expect("jais2 forward");
    assert_eq!(logits.dims3().unwrap(), (1, 3, vocab));
}

use std::collections::HashMap;
use std::sync::Arc;

use inference_models_other::loaders::{K2HorizonLoader, SmallThinkerLoader};
use inference_models_qwen::loaders::GroveMoeLoader;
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
fn smallthinker_tiny_forward() {
    let device = Device::Cpu;
    let (vocab, hidden, heads, inter, experts) = (32, 16, 2, 16, 4);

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
        format!("{p}.mlp.router.weight"),
        zeros(&[experts, hidden], &device),
    );
    for e in 0..experts {
        for proj in ["gate_proj", "up_proj"] {
            tensors.insert(
                format!("{p}.mlp.experts.{e}.{proj}.weight"),
                zeros(&[inter, hidden], &device),
            );
        }
        tensors.insert(
            format!("{p}.mlp.experts.{e}.down_proj.weight"),
            zeros(&[hidden, inter], &device),
        );
    }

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
            "sliding_window": 32,
            "sliding_window_layout": [1],
            "rope_layout": [1],
            "num_experts": {experts},
            "num_experts_per_tok": 2,
            "moe_intermediate_size": {inter},
            "moe_primary_router_apply_softmax": true
        }}"#
    );

    assert_eq!(
        NormalLoaderType::from_causal_lm_name("SmallThinkerForCausalLM").unwrap(),
        NormalLoaderType::SmallThinker
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = SmallThinkerLoader
        .load(
            &config,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .expect("load smallthinker");

    let input_ids = Tensor::from_vec(vec![1u32, 2u32, 3u32], (1, 3), &device).unwrap();
    let offsets = [0usize];
    let context_lens = [(0usize, 3usize)];
    let position_ids = [3usize];
    let flash = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let logits = model
        .forward(&input_ids, &mut ctx)
        .expect("smallthinker forward");
    assert_eq!(logits.dims3().unwrap(), (1, 3, vocab));
}

#[test]
fn grovemoe_tiny_forward() {
    let device = Device::Cpu;
    let (vocab, hidden, heads, head_dim, inter, experts, per_group) = (32, 16, 2, 8, 16, 4, 2);
    let n_groups = experts / per_group;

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
        format!("{p}.self_attn.q_norm.weight"),
        ones(&[head_dim], &device),
    );
    tensors.insert(
        format!("{p}.self_attn.k_norm.weight"),
        ones(&[head_dim], &device),
    );
    tensors.insert(
        format!("{p}.mlp.gate.weight"),
        zeros(&[experts, hidden], &device),
    );
    for e in 0..experts {
        for proj in ["gate_proj", "up_proj"] {
            tensors.insert(
                format!("{p}.mlp.experts.{e}.{proj}.weight"),
                zeros(&[inter, hidden], &device),
            );
        }
        tensors.insert(
            format!("{p}.mlp.experts.{e}.down_proj.weight"),
            zeros(&[hidden, inter], &device),
        );
    }
    for g in 0..n_groups {
        for proj in ["gate_proj", "up_proj"] {
            tensors.insert(
                format!("{p}.mlp.group_experts.{g}.{proj}.weight"),
                zeros(&[inter, hidden], &device),
            );
        }
        tensors.insert(
            format!("{p}.mlp.group_experts.{g}.down_proj.weight"),
            zeros(&[hidden, inter], &device),
        );
    }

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
            "rope_theta": 1000000.0,
            "moe_intermediate_size": {inter},
            "group_expert_intermediate_size": {inter},
            "num_experts": {experts},
            "num_experts_per_tok": 2,
            "experts_per_group": {per_group},
            "expert_group_scale": 0.5,
            "norm_topk_prob": true
        }}"#
    );

    assert_eq!(
        NormalLoaderType::from_causal_lm_name("GroveMoeForCausalLM").unwrap(),
        NormalLoaderType::GroveMoe
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = GroveMoeLoader
        .load(
            &config,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .expect("load grovemoe");

    let input_ids = Tensor::from_vec(vec![1u32, 2u32, 3u32], (1, 3), &device).unwrap();
    let offsets = [0usize];
    let context_lens = [(0usize, 3usize)];
    let position_ids = [3usize];
    let flash = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let logits = model
        .forward(&input_ids, &mut ctx)
        .expect("grovemoe forward");
    assert_eq!(logits.dims3().unwrap(), (1, 3, vocab));
}

#[test]
fn k2_horizon_tiny_forward() {
    let device = Device::Cpu;
    let (vocab, hidden, heads, head_dim, inter, experts) = (32, 16, 2, 8, 16, 4);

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
    for name in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"] {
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
        format!("{p}.mlp.gate.weight"),
        zeros(&[experts, hidden], &device),
    );
    for e in 0..experts {
        for proj in ["gate_proj", "up_proj"] {
            tensors.insert(
                format!("{p}.mlp.experts.{e}.{proj}.weight"),
                zeros(&[inter, hidden], &device),
            );
        }
        tensors.insert(
            format!("{p}.mlp.experts.{e}.down_proj.weight"),
            zeros(&[hidden, inter], &device),
        );
    }
    for proj in ["gate_proj", "up_proj"] {
        tensors.insert(
            format!("{p}.mlp.shared_experts.{proj}.weight"),
            zeros(&[inter, hidden], &device),
        );
    }
    tensors.insert(
        format!("{p}.mlp.shared_experts.down_proj.weight"),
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
            "n_norm_groups": 2,
            "use_attn_gate": true,
            "num_experts": {experts},
            "num_experts_per_tok": 2,
            "moe_intermediate_size": {inter},
            "n_shared_experts": 1,
            "moe_every_n_layers": 1
        }}"#
    );

    assert_eq!(
        NormalLoaderType::from_causal_lm_name("K2HorizonForCausalLM").unwrap(),
        NormalLoaderType::K2Horizon
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = K2HorizonLoader
        .load(
            &config,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .expect("load k2_horizon");

    let input_ids = Tensor::from_vec(vec![1u32, 2u32, 3u32], (1, 3), &device).unwrap();
    let offsets = [0usize];
    let context_lens = [(0usize, 3usize)];
    let position_ids = [3usize];
    let flash = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let logits = model
        .forward(&input_ids, &mut ctx)
        .expect("k2_horizon forward");
    assert_eq!(logits.dims3().unwrap(), (1, 3, vocab));
}

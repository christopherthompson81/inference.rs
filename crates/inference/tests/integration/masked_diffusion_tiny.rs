use std::collections::HashMap;
use std::sync::Arc;

use inference_models_llama::loaders::LladaLoader;
use inference_models_qwen::loaders::{DreamLoader, LladaMoeLoader, Rnd1Loader};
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

fn moe_diffusion_tensors(
    layers: usize,
    hidden: usize,
    head_dim: usize,
    num_experts: usize,
    moe_inter: usize,
    vocab: usize,
    device: &Device,
) -> HashMap<String, Tensor> {
    let mut tensors = HashMap::new();
    tensors.insert(
        "model.embed_tokens.weight".to_string(),
        zeros(&[vocab, hidden], device),
    );
    tensors.insert("model.norm.weight".to_string(), ones(&[hidden], device));
    tensors.insert(
        "lm_head.weight".to_string(),
        zeros(&[vocab, hidden], device),
    );
    for i in 0..layers {
        let p = format!("model.layers.{i}");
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
        tensors.insert(
            format!("{p}.self_attn.q_norm.weight"),
            ones(&[head_dim], device),
        );
        tensors.insert(
            format!("{p}.self_attn.k_norm.weight"),
            ones(&[head_dim], device),
        );
        tensors.insert(
            format!("{p}.mlp.gate.weight"),
            zeros(&[num_experts, hidden], device),
        );
        for e in 0..num_experts {
            tensors.insert(
                format!("{p}.mlp.experts.{e}.gate_proj.weight"),
                zeros(&[moe_inter, hidden], device),
            );
            tensors.insert(
                format!("{p}.mlp.experts.{e}.up_proj.weight"),
                zeros(&[moe_inter, hidden], device),
            );
            tensors.insert(
                format!("{p}.mlp.experts.{e}.down_proj.weight"),
                zeros(&[hidden, moe_inter], device),
            );
        }
    }
    tensors
}

#[test]
fn llada_moe_tiny_block_diffusion_forward() {
    let device = Device::Cpu;
    let hidden = 16;
    let heads = 2;
    let head_dim = hidden / heads;
    let layers = 2;
    let num_experts = 4;
    let moe_inter = 16;
    let vocab = 32;
    let mask_id = 31u32;

    let tensors = moe_diffusion_tensors(
        layers,
        hidden,
        head_dim,
        num_experts,
        moe_inter,
        vocab,
        &device,
    );
    let config = format!(
        r#"{{
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "num_hidden_layers": {layers},
            "num_attention_heads": {heads},
            "num_key_value_heads": {heads},
            "hidden_act": "silu",
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "rope_theta": 50000.0,
            "moe_intermediate_size": {moe_inter},
            "num_experts": {num_experts},
            "num_experts_per_tok": 2,
            "norm_topk_prob": true,
            "mask_token_id": {mask_id}
        }}"#
    );

    assert_eq!(
        NormalLoaderType::from_causal_lm_name("LLaDAMoEModel").unwrap(),
        NormalLoaderType::LladaMoe
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = LladaMoeLoader
        .load(
            &config,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .expect("load llada_moe");

    assert!(model.is_block_diffusion());
    assert!(model.bidirectional_prompt());
    model.configure_block_diffusion(r#"{"steps": 2, "canvas_length": 4, "block_length": 2}"#);

    let input_ids = Tensor::from_vec(vec![1u32, 2u32, 3u32], (1, 3), &device).unwrap();
    let offsets = [0usize];
    let context_lens = [(0usize, 3usize)];
    let position_ids = [3usize];
    let flash = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let out = model
        .forward(&input_ids, &mut ctx)
        .expect("llada_moe forward");
    assert_eq!(out.dtype(), DType::U32);
    assert_eq!(out.dims2().unwrap(), (1, 4));
    assert!(model.take_block_denoise_time().is_some());
}

#[test]
fn rnd1_tiny_block_diffusion_forward() {
    let device = Device::Cpu;
    let hidden = 16;
    let heads = 2;
    let head_dim = hidden / heads;
    let layers = 2;
    let num_experts = 4;
    let moe_inter = 16;
    let vocab = 32;
    let mask_id = 31u32;

    let tensors = moe_diffusion_tensors(
        layers,
        hidden,
        head_dim,
        num_experts,
        moe_inter,
        vocab,
        &device,
    );
    let config = format!(
        r#"{{
            "vocab_size": {vocab},
            "hidden_size": {hidden},
            "intermediate_size": 32,
            "num_hidden_layers": {layers},
            "num_attention_heads": {heads},
            "num_key_value_heads": {heads},
            "hidden_act": "silu",
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "sliding_window": null,
            "max_window_layers": {layers},
            "use_sliding_window": false,
            "moe_intermediate_size": {moe_inter},
            "num_experts": {num_experts},
            "mlp_only_layers": [],
            "decoder_sparse_step": 1,
            "norm_topk_prob": true,
            "num_experts_per_tok": 2,
            "mask_token_id": {mask_id}
        }}"#
    );

    assert_eq!(
        NormalLoaderType::from_causal_lm_name("RND1").unwrap(),
        NormalLoaderType::Rnd1
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = Rnd1Loader
        .load(
            &config,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .expect("load rnd1");

    assert!(model.is_block_diffusion());
    assert!(model.bidirectional_prompt());
    model.configure_block_diffusion(r#"{"steps": 2, "canvas_length": 4, "block_length": 2}"#);

    let input_ids = Tensor::from_vec(vec![1u32, 2u32, 3u32], (1, 3), &device).unwrap();
    let offsets = [0usize];
    let context_lens = [(0usize, 3usize)];
    let position_ids = [3usize];
    let flash = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let out = model.forward(&input_ids, &mut ctx).expect("rnd1 forward");
    assert_eq!(out.dtype(), DType::U32);
    assert_eq!(out.dims2().unwrap(), (1, 4));
    assert!(model.take_block_denoise_time().is_some());
}

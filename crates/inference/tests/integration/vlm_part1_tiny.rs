use std::collections::HashMap;
use std::sync::Arc;

use inference_models_llama::loaders::{ChameleonLoader, JanusProLoader};
use inference_models_qwen::loaders::LightOnOcrLoader;
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::loaders::{
    MultimodalLoaderType, MultimodalModelLoader, NormalLoaderType, NormalModelLoader,
};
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
    let flash = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let logits = model
        .forward(&input_ids, &mut ctx)
        .expect("chameleon forward");
    assert_eq!(logits.dims3().unwrap(), (1, 3, vocab));
}

#[test]
fn lighton_ocr_tiny_registers_and_forwards_text() {
    let device = Device::Cpu;
    let (hidden, heads, layers, inter, vocab) = (16, 2, 1, 32, 32);
    let head_dim = hidden / heads;
    let (v_hidden, v_heads, v_layers, v_inter, patch) = (16, 2, 1, 32, 4);

    let mut tensors = HashMap::new();
    // Qwen3 text has q_norm/k_norm (no bias) under language_model.model.
    let m = "language_model.model";
    tensors.insert(
        format!("{m}.embed_tokens.weight"),
        zeros(&[vocab, hidden], &device),
    );
    tensors.insert(format!("{m}.norm.weight"), ones(&[hidden], &device));
    tensors.insert(
        "language_model.lm_head.weight".to_string(),
        zeros(&[vocab, hidden], &device),
    );
    for i in 0..layers {
        let p = format!("{m}.layers.{i}");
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

    // Pixtral vision encoder under model.vision_encoder.
    let ve = "model.vision_encoder";
    tensors.insert(
        format!("{ve}.patch_conv.weight"),
        zeros(&[v_hidden, 3, patch, patch], &device),
    );
    tensors.insert(format!("{ve}.ln_pre.weight"), ones(&[v_hidden], &device));
    for i in 0..v_layers {
        let p = format!("{ve}.transformer.layers.{i}");
        tensors.insert(
            format!("{p}.attention_norm.weight"),
            ones(&[v_hidden], &device),
        );
        tensors.insert(format!("{p}.ffn_norm.weight"), ones(&[v_hidden], &device));
        for name in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            tensors.insert(
                format!("{p}.attention.{name}.weight"),
                zeros(&[v_hidden, v_hidden], &device),
            );
        }
        tensors.insert(
            format!("{p}.feed_forward.gate_proj.weight"),
            zeros(&[v_inter, v_hidden], &device),
        );
        tensors.insert(
            format!("{p}.feed_forward.up_proj.weight"),
            zeros(&[v_inter, v_hidden], &device),
        );
        tensors.insert(
            format!("{p}.feed_forward.down_proj.weight"),
            zeros(&[v_hidden, v_inter], &device),
        );
    }

    // Mistral3 projector under model.vision_projection.
    let vp = "model.vision_projection";
    tensors.insert(format!("{vp}.norm.weight"), ones(&[v_hidden], &device));
    tensors.insert(
        format!("{vp}.patch_merger.merging_layer.weight"),
        zeros(&[v_hidden, v_hidden * 4], &device),
    );
    tensors.insert(
        format!("{vp}.linear_1.weight"),
        zeros(&[hidden, v_hidden], &device),
    );
    tensors.insert(
        format!("{vp}.linear_2.weight"),
        zeros(&[hidden, hidden], &device),
    );

    let config = format!(
        r#"{{
            "text_config": {{
                "vocab_size": {vocab},
                "hidden_size": {hidden},
                "intermediate_size": {inter},
                "num_hidden_layers": {layers},
                "num_attention_heads": {heads},
                "num_key_value_heads": {heads},
                "max_position_embeddings": 64,
                "rope_theta": 1000000.0,
                "rms_norm_eps": 1e-6,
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
                "image_size": 8,
                "patch_size": {patch},
                "hidden_act": "silu",
                "rope_theta": 10000.0
            }},
            "spatial_merge_size": 2,
            "projector_hidden_act": "gelu",
            "multimodal_projector_bias": false,
            "image_token_index": 30
        }}"#
    );

    assert_eq!(
        MultimodalLoaderType::from_causal_lm_name("LightOnOCRForConditionalGeneration").unwrap(),
        MultimodalLoaderType::LightOnOcr
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = LightOnOcrLoader
        .load(
            &config,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .expect("load lighton_ocr");

    let input_ids = Tensor::from_vec(vec![1u32, 2u32, 3u32], (1, 3), &device).unwrap();
    let offsets = [0usize];
    let context_lens = [(0usize, 3usize)];
    let position_ids = [3usize];
    let flash = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let logits = model
        .forward(&input_ids, None, Box::new(()), &mut ctx)
        .expect("lighton_ocr forward");
    assert_eq!(logits.dims3().unwrap(), (1, 3, vocab));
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
    let flash = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let logits = model
        .forward(&input_ids, None, Box::new(()), &mut ctx)
        .expect("janus_pro forward");
    assert_eq!(logits.dims3().unwrap(), (1, 3, vocab));
}

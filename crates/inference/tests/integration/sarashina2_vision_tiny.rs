use crate::tiny_harness::{loading_meta, ones, zeros};
use std::collections::HashMap;

use inference_models_llama::loaders::Sarashina2VisionLoader;
use inference_nn::attention::FlashParams;
use inference_nn::loaders::{MultimodalLoaderType, MultimodalModelLoader};
use inference_nn::model::ModelForwardContext;
use inference_nn::paged_attention::AttentionImplementation;
use inference_quant::ShardedSafeTensors;
use inference_tensor::{DType, Device, Tensor};

#[test]
fn sarashina2_vision_tiny_registers_and_forwards_text() {
    let device = Device::Cpu;
    let (hidden, heads, layers, inter, vocab) = (16, 2, 1, 32, 32);
    let (v_embed, v_heads, v_depth, v_hidden, merge) = (16, 2, 1, hidden, 2);
    let patch = 4usize;
    let temporal = 2usize;

    let mut tensors = HashMap::new();
    let m = "llm.model";
    tensors.insert(
        format!("{m}.embed_tokens.weight"),
        zeros(&[vocab, hidden], &device),
    );
    tensors.insert(format!("{m}.norm.weight"), ones(&[hidden], &device));
    tensors.insert(
        "llm.lm_head.weight".to_string(),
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

    // Qwen2-VL vision tower under visual.
    let v = "visual";
    tensors.insert(
        format!("{v}.patch_embed.proj.weight"),
        zeros(&[v_embed, 3, temporal, patch, patch], &device),
    );
    let v_mlp = v_embed * 4;
    for i in 0..v_depth {
        let p = format!("{v}.blocks.{i}");
        tensors.insert(format!("{p}.norm1.weight"), ones(&[v_embed], &device));
        tensors.insert(format!("{p}.norm1.bias"), zeros(&[v_embed], &device));
        tensors.insert(format!("{p}.norm2.weight"), ones(&[v_embed], &device));
        tensors.insert(format!("{p}.norm2.bias"), zeros(&[v_embed], &device));
        tensors.insert(
            format!("{p}.attn.qkv.weight"),
            zeros(&[v_embed * 3, v_embed], &device),
        );
        tensors.insert(format!("{p}.attn.qkv.bias"), zeros(&[v_embed * 3], &device));
        tensors.insert(
            format!("{p}.attn.proj.weight"),
            zeros(&[v_embed, v_embed], &device),
        );
        tensors.insert(format!("{p}.attn.proj.bias"), zeros(&[v_embed], &device));
        tensors.insert(
            format!("{p}.mlp.fc1.weight"),
            zeros(&[v_mlp, v_embed], &device),
        );
        tensors.insert(format!("{p}.mlp.fc1.bias"), zeros(&[v_mlp], &device));
        tensors.insert(
            format!("{p}.mlp.fc2.weight"),
            zeros(&[v_embed, v_mlp], &device),
        );
        tensors.insert(format!("{p}.mlp.fc2.bias"), zeros(&[v_embed], &device));
    }
    let merged_dim = v_embed * merge * merge;
    tensors.insert(format!("{v}.merger.ln_q.weight"), ones(&[v_embed], &device));
    tensors.insert(format!("{v}.merger.ln_q.bias"), zeros(&[v_embed], &device));
    tensors.insert(
        format!("{v}.merger.mlp.0.weight"),
        zeros(&[merged_dim, merged_dim], &device),
    );
    tensors.insert(
        format!("{v}.merger.mlp.0.bias"),
        zeros(&[merged_dim], &device),
    );
    tensors.insert(
        format!("{v}.merger.mlp.2.weight"),
        zeros(&[v_hidden, merged_dim], &device),
    );
    tensors.insert(
        format!("{v}.merger.mlp.2.bias"),
        zeros(&[v_hidden], &device),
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
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "hidden_act": "silu",
                "tie_word_embeddings": false
            }},
            "vision_config": {{
                "depth": {v_depth},
                "embed_dim": {v_embed},
                "hidden_size": {v_hidden},
                "num_heads": {v_heads},
                "mlp_ratio": 4.0,
                "in_channels": 3,
                "patch_size": {patch},
                "temporal_patch_size": {temporal},
                "spatial_merge_size": {merge}
            }}
        }}"#
    );

    assert_eq!(
        MultimodalLoaderType::from_causal_lm_name("Sarashina2VisionForCausalLM").unwrap(),
        MultimodalLoaderType::Sarashina2Vision
    );
    let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
    let model = Sarashina2VisionLoader
        .load(
            &config,
            vb,
            loading_meta(&device),
            AttentionImplementation::Eager,
        )
        .expect("load sarashina2_vision");

    let input_ids = Tensor::from_vec(vec![1u32, 2u32, 3u32], (1, 3), &device).unwrap();
    let offsets = [0usize];
    let context_lens = [(0usize, 3usize)];
    let position_ids = [3usize];
    let flash = FlashParams::empty(true);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    let logits = model
        .forward(&input_ids, None, Box::new(()), &mut ctx)
        .expect("sarashina2_vision forward");
    assert_eq!(logits.dims3().unwrap(), (1, 3, vocab));
}

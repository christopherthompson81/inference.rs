//! CogVLM from llama.cpp's GGUF pair, both of whose attention stores q, k and v as one tensor or as three, by the age
//! of the conversion. llama.cpp converts the first generation alone.

use anyhow::Result;
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};
use serde_json::json;

use super::{
    multimodal_binding_utils::{
        TensorInventory, bind_required, bind_required_linear, bind_required_linears, map_usize,
        validate_architecture, validate_projector,
    },
    nemotron_omni_bindings::map_f64,
    whisper_audio_bindings::token_id,
};

pub const PROJECTOR: &str = "cogvlm";
pub const TEXT_ARCHITECTURE: &str = "cogvlm";
const FAMILY: &str = "CogVLM";
const IMAGE_TOKEN: &str = "<unk>";
const TOWER: &str = "model.vision";
const EMBEDDING: &str = "token_embd.weight";
const OUTPUT: &str = "output.weight";

/// `{source}_qkv`, or its three parts in order.
fn bind_qkv(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
    native: &str,
    source: &str,
    kind: &str,
) -> Result<()> {
    let native = format!("{native}.{kind}");
    let fused = format!("{source}_qkv.{kind}");
    if inventory.contains(&fused) {
        return bind_required(inventory, bindings, native, fused);
    }
    let mut parts = Vec::with_capacity(3);
    for part in ["q", "k", "v"] {
        let part = format!("{source}_{part}.{kind}");
        inventory.shape(&part)?;
        parts.push(GgufTensorBinding::tensor(part));
    }
    bindings.insert(native, GgufTensorBinding::concat(parts, 0));
    Ok(())
}

pub fn build_cogvlm_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let inventory = TensorInventory::from_archive(archive);
    let mut bindings = GgufBindingMap::new();
    for (native, source) in [
        ("model.embed_tokens.weight", EMBEDDING),
        ("model.norm.weight", "output_norm.weight"),
        ("model.vision.boi", "v.boi"),
        ("model.vision.eoi", "v.eoi"),
        ("model.vision.patch_embedding.cls_embedding", "v.class_embd"),
    ] {
        bind_required(&inventory, &mut bindings, native, source)?;
    }
    if inventory.contains(OUTPUT) {
        bind_required(&inventory, &mut bindings, "lm_head.weight", OUTPUT)?;
    }
    for layer in inventory.require_layers("blk.", FAMILY)? {
        let (native, source) = (format!("model.layers.{layer}"), format!("blk.{layer}"));
        for (expert, attention) in [("language", "attn"), ("vision", "vis_attn")] {
            let native = format!("{native}.self_attn.{expert}_expert_query_key_value");
            let source = format!("{source}.{attention}");
            bind_qkv(&inventory, &mut bindings, &native, &source, "weight")?;
        }
        bind_required_linears(
            &inventory,
            &mut bindings,
            &native,
            &source,
            &[
                ("self_attn.language_expert_dense", "attn_output"),
                ("self_attn.vision_expert_dense", "vis_attn_output"),
                ("mlp.language_mlp.gate_proj", "ffn_gate"),
                ("mlp.language_mlp.up_proj", "ffn_up"),
                ("mlp.language_mlp.down_proj", "ffn_down"),
                ("mlp.vision_mlp.gate_proj", "vis_gate"),
                ("mlp.vision_mlp.up_proj", "vis_up"),
                ("mlp.vision_mlp.down_proj", "vis_down"),
                ("input_layernorm", "attn_norm"),
                ("post_attention_layernorm", "ffn_norm"),
            ],
        )?;
    }
    for layer in inventory.require_layers("v.blk.", FAMILY)? {
        let native = format!("{TOWER}.transformer.layers.{layer}");
        let source = format!("v.blk.{layer}");
        let attention = format!("{native}.attention.query_key_value");
        for kind in ["weight", "bias"] {
            let source = format!("{source}.attn");
            bind_qkv(&inventory, &mut bindings, &attention, &source, kind)?;
        }
        bind_required_linears(
            &inventory,
            &mut bindings,
            &native,
            &source,
            &[
                ("attention.dense", "attn_out"),
                ("mlp.fc1", "ffn_up"),
                ("mlp.fc2", "ffn_down"),
                ("input_layernorm", "ln1"),
                ("post_attention_layernorm", "ln2"),
            ],
        )?;
    }
    for (native, source) in [
        ("patch_embedding.proj", "v.patch_embd"),
        ("patch_embedding.position_embedding", "v.position_embd"),
        ("linear_proj.linear_proj", "mm.model.fc"),
        ("linear_proj.norm1", "mm.post_fc_norm"),
        ("linear_proj.dense_h_to_4h", "mm.up"),
        ("linear_proj.gate_proj", "mm.gate"),
        ("linear_proj.dense_4h_to_h", "mm.down"),
    ] {
        let native = format!("{TOWER}.{native}");
        bind_required_linear(&inventory, &mut bindings, &native, source)?;
    }
    Ok(bindings)
}

/// The published config, from the merged text and projector GGUFs.
pub fn synthesize_cogvlm_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    let inventory = TensorInventory::from_archive(archive);
    let text = |key: &str| map_usize(metadata, &format!("{TEXT_ARCHITECTURE}.{key}"));
    let vision = |key: &str| map_usize(metadata, &format!("clip.vision.{key}"));
    let config = json!({
        "architectures": ["CogVLMForCausalLM"],
        "vocab_size": inventory.shape(EMBEDDING)?[0],
        "hidden_size": text("embedding_length")?,
        "intermediate_size": text("feed_forward_length")?,
        "num_hidden_layers": text("block_count")?,
        "num_attention_heads": text("attention.head_count")?,
        "max_position_embeddings": text("context_length")?,
        "rms_norm_eps": map_f64(metadata, &format!("{TEXT_ARCHITECTURE}.attention.layer_norm_rms_epsilon"))?,
        "hidden_act": "silu",
        "tie_word_embeddings": !inventory.contains(OUTPUT),
        "pad_token_id": token_id(metadata, IMAGE_TOKEN, FAMILY)?,
        "vision_config": {
            "in_channels": 3,
            "hidden_size": vision("embedding_length")?,
            "intermediate_size": vision("feed_forward_length")?,
            "num_hidden_layers": vision("block_count")?,
            "num_heads": vision("attention.head_count")?,
            "num_positions": inventory.shape("v.position_embd.weight")?[0],
            "image_size": vision("image_size")?,
            "patch_size": vision("patch_size")?,
            "layer_norm_eps": map_f64(metadata, "clip.vision.attention.layer_norm_epsilon")?,
            "hidden_act": "gelu",
        },
    });
    Ok(config.to_string())
}

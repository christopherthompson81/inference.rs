//! Hy4-flash multimodal from llama.cpp's GGUF pair: a `hy_v4_flash` text GGUF beside a `hy_v4_flash` mmproj.

use anyhow::{Context, Result};
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap};
use serde_json::json;

use super::{
    multimodal_binding_utils::{
        TensorInventory, bind_required, bind_required_linear, bind_required_linears, map_usize,
        validate_architecture, validate_projector,
    },
    nemotron_omni_bindings::map_f64,
    normal_bindings::build_normal_bindings,
    normal_config::synthesize_normal_config,
    normal_registry::CanonicalGgufArchitecture,
    whisper_audio_bindings::token_id,
};

pub const PROJECTOR: &str = "hy_v4_flash";
pub const TEXT_ARCHITECTURE: &str = "hy_v4_flash";
const FAMILY: &str = "Hy4-flash";
const IMAGE_TOKENS: [&str; 2] = [
    "<\u{ff5c}hy_image\u{2581}pad:opensource\u{ff5c}>",
    "<\u{ff5c}hy_image pad:opensource\u{ff5c}>",
];
const IMAGE_START_TOKENS: [&str; 2] = [
    "<\u{ff5c}hy_image\u{2581}start:opensource\u{ff5c}>",
    "<\u{ff5c}hy_image start:opensource\u{ff5c}>",
];
const IMAGE_END_TOKENS: [&str; 2] = [
    "<\u{ff5c}hy_image\u{2581}end:opensource\u{ff5c}>",
    "<\u{ff5c}hy_image end:opensource\u{ff5c}>",
];
const TOWER: &str = "vit";
const PATCHES: &str = "vit.embeddings.patch_embedding";
const POSITIONS: &str = "v.position_embd.weight";
const PROJECTOR_NATIVE: &str = "vit.perceive";

pub fn build_hy4_flash_vl_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let mut bindings = build_normal_bindings(
        archive,
        &NormalLoaderType::Hy4Flash,
        CanonicalGgufArchitecture::HyV4Flash,
    )?;
    let inventory = TensorInventory::from_archive(archive);
    for (native, source) in [
        ("vit.embeddings.position_embedding.weight", POSITIONS),
        ("vit.perceive.norm.weight", "mm.pre_norm.weight"),
        ("vit.perceive.image_newline", "v.image_newline"),
    ] {
        bind_required(&inventory, &mut bindings, native, source)?;
    }
    for layer in inventory.require_layers("v.blk.", FAMILY)? {
        bind_required_linears(
            &inventory,
            &mut bindings,
            &format!("{TOWER}.layers.{layer}"),
            &format!("v.blk.{layer}"),
            &[
                ("self_attn.q_proj", "attn_q"),
                ("self_attn.k_proj", "attn_k"),
                ("self_attn.v_proj", "attn_v"),
                ("self_attn.o_proj", "attn_out"),
                ("mlp.dense_h_to_4h", "ffn_up"),
                ("mlp.dense_4h_to_h", "ffn_down"),
                ("input_layernorm", "ln1"),
                ("post_attention_layernorm", "ln2"),
            ],
        )?;
    }
    bind_required_linear(&inventory, &mut bindings, PATCHES, "v.patch_embd")?;
    for (native, source) in [("proj.0", "mm.0"), ("proj.2", "mm.2")] {
        let native = format!("{PROJECTOR_NATIVE}.{native}");
        bind_required_linear(&inventory, &mut bindings, &native, source)?;
    }
    Ok(bindings)
}

/// Synthesizes a `HYV4FlashForConditionalGeneration` config from merged text + mmproj GGUFs.
pub fn synthesize_hy4_flash_vl_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    let vision = |key: &str| map_usize(metadata, &format!("clip.vision.{key}"));
    let tensor_names: Vec<String> = archive.tensors().keys().cloned().collect();
    let text_json = synthesize_normal_config(&NormalLoaderType::Hy4Flash, metadata, &tensor_names)?;
    let text_config: serde_json::Value =
        serde_json::from_str(&text_json).context("parse synthesized Hy4-flash text config")?;

    let image_token = IMAGE_TOKENS
        .iter()
        .find_map(|name| token_id(metadata, name, FAMILY).ok())
        .unwrap_or(120_120);
    let image_start_token = IMAGE_START_TOKENS
        .iter()
        .find_map(|name| token_id(metadata, name, FAMILY).ok());
    let image_end_token = IMAGE_END_TOKENS
        .iter()
        .find_map(|name| token_id(metadata, name, FAMILY).ok());

    let mut root = json!({
        "architectures": ["HYV4FlashForConditionalGeneration"],
        "model_type": "hy_v4_flash",
        "image_token_id": image_token,
        "text_config": text_config,
        "vision_config": {
            "hidden_size": vision("embedding_length")?,
            "intermediate_size": vision("feed_forward_length")?,
            "num_hidden_layers": vision("block_count")?,
            "num_attention_heads": vision("attention.head_count")?,
            "hidden_act": "gelu",
            "patch_size": vision("patch_size")?,
            "spatial_merge_size": vision("spatial_merge_size").unwrap_or(2),
            "max_image_size": vision("image_size")?,
            "rms_norm_eps": map_f64(metadata, "clip.vision.attention.layer_norm_epsilon")?,
            "class_position": false,
            "min_pixels": vision("image_min_pixels").ok(),
            "max_pixels": vision("image_max_pixels").ok(),
        },
    });
    if let Some(id) = image_start_token {
        root["image_start_token_id"] = json!(id);
    }
    if let Some(id) = image_end_token {
        root["image_end_token_id"] = json!(id);
    }
    Ok(root.to_string())
}

//! Ling 3.0 VL from llama.cpp's GGUF pair: a `bailingmoe3` text GGUF beside a `ling3vl` projector.

use anyhow::{Context, Result};
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap};
use serde_json::json;

use super::{
    metadata::ContentMetadata,
    multimodal_binding_utils::{
        TensorInventory, bind_required_linear, map_usize, validate_architecture, validate_projector,
    },
    normal_bindings::build_normal_bindings,
    normal_config::synthesize_normal_config_value,
    normal_registry::CanonicalGgufArchitecture,
    qwen_multimodal_bindings::bind_qwen3_vl_tower,
    whisper_audio_bindings::token_id,
};

pub const PROJECTOR: &str = "ling3vl";
pub const TEXT_ARCHITECTURE: &str = "bailingmoe3";
const FAMILY: &str = "Ling 3.0 VL";
const IMAGE_TOKEN: &str = "<|image_pad|>";
const VIDEO_TOKEN: &str = "<|video_pad|>";
const TOWER: &str = "model.visual";
const ROPE_SECTIONS: usize = 3;

pub fn build_ling3_vl_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let mut bindings = build_normal_bindings(
        archive,
        &NormalLoaderType::BailingMoeV3,
        CanonicalGgufArchitecture::BailingMoe3,
    )?;
    bind_qwen3_vl_tower(archive, TOWER, &mut bindings)?;
    let inventory = TensorInventory::from_archive(archive);
    let norm = format!("{TOWER}.merger.norm");
    bind_required_linear(&inventory, &mut bindings, &norm, "mm.input_norm")?;
    for module in [0, 2] {
        let native = format!("linear_proj.{module}");
        bind_required_linear(&inventory, &mut bindings, &native, &format!("mm.{module}"))?;
    }
    Ok(bindings)
}

/// The published config from the merged text and projector GGUFs.
pub fn synthesize_ling3_vl_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    let tensor_names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let mut text =
        synthesize_normal_config_value(&NormalLoaderType::BailingMoeV3, metadata, &tensor_names)?;
    let sections: Vec<i32> = ContentMetadata {
        path_prefix: TEXT_ARCHITECTURE,
        metadata,
    }
    .get_value("rope.dimension_sections")?;
    text["mrope_section"] = json!(
        sections
            .get(..ROPE_SECTIONS)
            .context("Ling 3.0 VL's GGUF has fewer than three rope sections")?
    );
    let vision = |key: &str| map_usize(metadata, &format!("clip.vision.{key}"));
    let patch_size = vision("patch_size")?;
    let hidden_size = vision("embedding_length")?;
    let merge = vision("spatial_merge_size")?;
    Ok(json!({
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "image_token_id": token_id(metadata, IMAGE_TOKEN, FAMILY)?,
        "video_token_id": token_id(metadata, VIDEO_TOKEN, FAMILY)?,
        "text_config": text,
        "vision_config": {
            "depth": vision("block_count")?,
            "hidden_size": hidden_size,
            "out_hidden_size": hidden_size * merge * merge,
            "intermediate_size": vision("feed_forward_length")?,
            "num_heads": vision("attention.head_count")?,
            "patch_size": patch_size,
            "spatial_merge_size": merge,
            "num_position_embeddings": (vision("image_size")? / patch_size).pow(2),
            "deepstack_visual_indexes": [],
        },
    })
    .to_string())
}

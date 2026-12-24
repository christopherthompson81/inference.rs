//! LightOnOCR from llama.cpp's GGUF pair: a `qwen3` text GGUF beside a `lightonocr` projector, Pixtral's tensors.

use anyhow::Result;
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap};
use serde_json::json;

use super::{
    mistral3_bindings::{PixtralNames, VISION_HEAD_COUNT, bind_pixtral},
    multimodal_binding_utils::{
        TensorInventory, map_usize, metadata_usize, under_language_model, validate_architecture,
        validate_projector,
    },
    normal_bindings::build_normal_bindings,
    normal_config::synthesize_normal_config_value,
    normal_registry::CanonicalGgufArchitecture,
    whisper_audio_bindings::token_id,
};

pub const PROJECTOR: &str = "lightonocr";
pub const TEXT_ARCHITECTURE: &str = "qwen3";
const FAMILY: &str = "LightOnOCR";
const IMAGE_TOKEN: &str = "<|image_pad|>";
const NAMES: PixtralNames = PixtralNames {
    family: FAMILY,
    tower: "model.vision_encoder",
    projector: "model.vision_projection",
};

pub fn build_lighton_ocr_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let text = build_normal_bindings(
        archive,
        &NormalLoaderType::Qwen3,
        CanonicalGgufArchitecture::Qwen3,
    )?;
    let mut bindings = under_language_model(&text);
    bind_pixtral(
        &TensorInventory::from_archive(archive),
        &mut bindings,
        &NAMES,
        metadata_usize(archive, VISION_HEAD_COUNT)?,
    )?;
    Ok(bindings)
}

/// The published config's sections, from the merged text and projector GGUFs.
pub fn synthesize_lighton_ocr_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    let tensor_names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let text = synthesize_normal_config_value(&NormalLoaderType::Qwen3, metadata, &tensor_names)?;
    let vision = |key: &str| map_usize(metadata, &format!("clip.vision.{key}"));
    let config = json!({
        "architectures": ["LightOnOCRForConditionalGeneration"],
        "image_token_id": token_id(metadata, IMAGE_TOKEN, FAMILY)?,
        "spatial_merge_size": vision("spatial_merge_size")?,
        "text_config": text,
        "vision_config": {
            "hidden_size": vision("embedding_length")?,
            "image_size": vision("image_size")?,
            "patch_size": vision("patch_size")?,
            "intermediate_size": vision("feed_forward_length")?,
            "num_hidden_layers": vision("block_count")?,
            "num_attention_heads": vision("attention.head_count")?,
            "hidden_act": "silu",
        },
    });
    Ok(config.to_string())
}

//! Mistral Small 4 from llama.cpp's GGUF pair: a `mistral4` text GGUF beside Mistral 3's `pixtral` projector.

use anyhow::Result;
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap};
use serde_json::json;

use super::{
    mistral3_bindings::{
        NAMES, PROJECTOR, VISION_HEAD_COUNT, bind_pixtral, pixtral_config, spatial_merge_size,
    },
    multimodal_binding_utils::{
        TensorInventory, metadata_usize, under_prefix, validate_architecture, validate_projector,
    },
    normal_bindings::build_normal_bindings,
    normal_config::synthesize_normal_config_value,
    normal_registry::CanonicalGgufArchitecture,
    whisper_audio_bindings::token_id,
};

pub const TEXT_ARCHITECTURE: &str = "mistral4";
const FAMILY: &str = "Mistral Small 4";
const IMAGE_TOKEN: &str = "[IMG]";
const TEXT: &str = "language_model";

pub fn build_mistral_small4_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let text = build_normal_bindings(
        archive,
        &NormalLoaderType::Mistral4,
        CanonicalGgufArchitecture::Mistral4,
    )?;
    let mut bindings = under_prefix(&text, TEXT);
    bind_pixtral(
        &TensorInventory::from_archive(archive),
        &mut bindings,
        &NAMES,
        metadata_usize(archive, VISION_HEAD_COUNT)?,
    )?;
    Ok(bindings)
}

/// The published config's sections, from the merged text and projector GGUFs.
pub fn synthesize_mistral_small4_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    let tensor_names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let mut text =
        synthesize_normal_config_value(&NormalLoaderType::Mistral4, metadata, &tensor_names)?;
    text["model_type"] = json!(TEXT_ARCHITECTURE);
    let config = json!({
        "architectures": ["Mistral3ForConditionalGeneration"],
        "image_token_index": token_id(metadata, IMAGE_TOKEN, FAMILY)?,
        "multimodal_projector_bias": false,
        "projector_hidden_act": "gelu",
        "spatial_merge_size": spatial_merge_size(metadata)?,
        "vision_feature_layer": -1,
        "text_config": text,
        "vision_config": pixtral_config(metadata)?,
    });
    Ok(config.to_string())
}

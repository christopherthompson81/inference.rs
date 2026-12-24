//! Sarashina2-Vision from llama.cpp's GGUF pair: a `llama` text GGUF beside a `qwen2vl_merger` projector.

use anyhow::Result;
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap};
use serde_json::json;

use super::{
    multimodal_binding_utils::{
        TensorInventory, map_usize, validate_architecture, validate_projector,
    },
    nemotron_omni_bindings::map_f32_list,
    normal_bindings::build_normal_bindings,
    normal_config::synthesize_normal_config_value,
    normal_registry::CanonicalGgufArchitecture,
    qwen_multimodal_bindings::bind_qwen2_vl_tower,
    whisper_audio_bindings::token_id,
};

pub const PROJECTOR: &str = "qwen2vl_merger";
pub const TEXT_ARCHITECTURE: &str = "llama";
const FAMILY: &str = "Sarashina2-Vision";
const IMAGE_TOKEN: &str = "<|file|>";
const TOWER: &str = "visual";
const TEXT: &str = "llm";
// the converter records the text model's feed-forward width as the tower's
const FEED_FORWARD: &str = "v.blk.0.ffn_up.weight";

/// The converter leaves out the layer norm after the merger; the loader then does too, as llama.cpp does.
pub fn build_sarashina2_vision_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let text = build_normal_bindings(
        archive,
        &NormalLoaderType::Llama,
        CanonicalGgufArchitecture::Llama,
    )?;
    let mut bindings = text
        .iter()
        .map(|(native, binding)| (format!("{TEXT}.{native}"), binding.clone()))
        .collect::<GgufBindingMap>();
    bind_qwen2_vl_tower(archive, TOWER, &mut bindings)?;
    Ok(bindings)
}

/// The published config's sections, from the merged text and projector GGUFs.
#[allow(clippy::cast_precision_loss)]
pub fn synthesize_sarashina2_vision_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    let tensor_names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let text = synthesize_normal_config_value(&NormalLoaderType::Llama, metadata, &tensor_names)?;
    let vision = |key: &str| map_usize(metadata, &format!("clip.vision.{key}"));
    let embed_dim = vision("embedding_length")?;
    let feed_forward = TensorInventory::from_archive(archive).shape(FEED_FORWARD)?[0];
    let config = json!({
        "architectures": ["Sarashina2VisionForCausalLM"],
        "image_token_index": token_id(metadata, IMAGE_TOKEN, FAMILY)?,
        "image_mean": map_f32_list(metadata, "clip.vision.image_mean")?,
        "image_std": map_f32_list(metadata, "clip.vision.image_std")?,
        "vision_config": {
            "depth": vision("block_count")?,
            "embed_dim": embed_dim,
            "hidden_size": text["hidden_size"],
            "mlp_ratio": feed_forward as f64 / embed_dim as f64,
            "num_heads": vision("attention.head_count")?,
            "patch_size": vision("patch_size")?,
        },
        "text_config": text,
    });
    Ok(config.to_string())
}

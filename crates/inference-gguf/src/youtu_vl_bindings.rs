//! Youtu-VL from llama.cpp's GGUF pair: a dense `deepseek2` text GGUF beside a `youtuvl` projector.

use anyhow::Result;
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap};
use serde_json::json;

use super::{
    multimodal_binding_utils::{
        TensorInventory, bind_required, bind_required_linear, bind_siglip_layers, map_usize,
        validate_architecture, validate_projector,
    },
    normal_bindings::build_normal_bindings,
    normal_config::synthesize_normal_config_value,
    normal_registry::CanonicalGgufArchitecture,
    whisper_audio_bindings::token_id,
};

pub const PROJECTOR: &str = "youtuvl";
pub const TEXT_ARCHITECTURE: &str = "deepseek2";
const FAMILY: &str = "Youtu-VL";
const IMAGE_TOKEN: &str = "<|image_pad|>";
const TOWER: &str = "siglip2.vision_model";
const MERGER: &str = "merger";

pub fn build_youtu_vl_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let mut bindings = build_normal_bindings(
        archive,
        &NormalLoaderType::DeepSeekV2,
        CanonicalGgufArchitecture::DeepSeek2,
    )?;
    let inventory = TensorInventory::from_archive(archive);
    let patches = format!("{TOWER}.embeddings.patch_embedding");
    bind_required_linear(&inventory, &mut bindings, &patches, "v.patch_embd")?;
    bind_siglip_layers(&inventory, &mut bindings, TOWER, FAMILY)?;
    let norm = format!("{MERGER}.ln_q.weight");
    bind_required(&inventory, &mut bindings, norm, "mm.input_norm.weight")?;
    for module in [0, 2] {
        let native = format!("{MERGER}.mlp.{module}");
        bind_required_linear(&inventory, &mut bindings, &native, &format!("mm.{module}"))?;
    }
    Ok(bindings)
}

/// The published config, whose text fields are at its top level, from the merged text and projector GGUFs.
pub fn synthesize_youtu_vl_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    let tensor_names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let mut config =
        synthesize_normal_config_value(&NormalLoaderType::DeepSeekV2, metadata, &tensor_names)?;
    let vision = |key: &str| map_usize(metadata, &format!("clip.vision.{key}"));
    config["architectures"] = json!(["YoutuVLForConditionalGeneration"]);
    config["image_token_id"] = json!(token_id(metadata, IMAGE_TOKEN, FAMILY)?);
    config["vision_config"] = json!({
        "hidden_size": vision("embedding_length")?,
        "intermediate_size": vision("feed_forward_length")?,
        "num_hidden_layers": vision("block_count")?,
        "num_attention_heads": vision("attention.head_count")?,
        "patch_size": vision("patch_size")?,
    });
    Ok(config.to_string())
}

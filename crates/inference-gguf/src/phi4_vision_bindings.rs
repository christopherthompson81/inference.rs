//! Phi-4-reasoning-vision from llama.cpp's GGUF pair: Phi-3's text GGUF beside a `phi4` projector.

use anyhow::Result;
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap};
use serde_json::json;

use super::{
    multimodal_binding_utils::{
        TensorInventory, bind_flattened_patch_embedding, bind_required, bind_required_linears,
        bind_siglip_blocks, map_usize, validate_architecture, validate_projector,
    },
    nemotron_omni_bindings::map_f64,
    normal_bindings::build_normal_bindings,
    normal_config::synthesize_normal_config_value,
    normal_registry::CanonicalGgufArchitecture,
};

pub const TEXT_ARCHITECTURE: &str = "phi3";
pub const PROJECTOR: &str = "phi4";
const FAMILY: &str = "Phi-4-reasoning-vision";
const TOWER: &str = "model.vision_tower.vision_tower.vision_model";
const PROJECTION: &str = "model.mm_projector";

pub fn build_phi4_vision_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let mut bindings = build_normal_bindings(
        archive,
        &NormalLoaderType::Phi3,
        CanonicalGgufArchitecture::Phi3,
    )?;
    let inventory = TensorInventory::from_archive(archive);
    bind_flattened_patch_embedding(&inventory, &mut bindings, TOWER)?;
    bind_required(
        &inventory,
        &mut bindings,
        format!("{TOWER}.embeddings.position_embedding.weight"),
        "v.position_embd.weight",
    )?;
    bind_siglip_blocks(&inventory, &mut bindings, TOWER, FAMILY)?;
    let projections = [("0", "0"), ("2", "2")];
    bind_required_linears(&inventory, &mut bindings, PROJECTION, "mm", &projections)?;
    Ok(bindings)
}

/// The published config's fields, from the merged text and projector GGUFs.
pub fn synthesize_phi4_vision_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    let tensor_names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let mut config =
        synthesize_normal_config_value(&NormalLoaderType::Phi3, metadata, &tensor_names)?;
    let vision = |key: &str| map_usize(metadata, &format!("clip.vision.{key}"));
    let patch_size = vision("patch_size")?;
    config["architectures"] = json!(["Phi4ForCausalLMV"]);
    config["min_num_patches"] = json!(vision("image_min_pixels")? / patch_size.pow(2));
    config["max_num_patches"] = json!(vision("image_max_pixels")? / patch_size.pow(2));
    config["vision_config"] = json!({
        "hidden_size": vision("embedding_length")?,
        "intermediate_size": vision("feed_forward_length")?,
        // the converter leaves out the last layer, which the model does not read
        "num_hidden_layers": vision("block_count")? + 1,
        "num_attention_heads": vision("attention.head_count")?,
        "patch_size": patch_size,
        "positions_per_side": vision("image_size")? / patch_size,
        "layer_norm_eps": map_f64(metadata, "clip.vision.attention.layer_norm_epsilon")?,
    });
    Ok(config.to_string())
}

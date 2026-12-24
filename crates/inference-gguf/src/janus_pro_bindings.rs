//! Janus Pro from llama.cpp's GGUF pair: a `llama` text GGUF beside a `janus_pro` projector, SigLIP's tensors.

use anyhow::Result;
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap};
use serde_json::json;

use super::{
    multimodal_binding_utils::{
        TensorInventory, bind_required_linear, bind_siglip_vision, map_usize, under_language_model,
        validate_architecture, validate_projector,
    },
    normal_bindings::build_normal_bindings,
    normal_config::synthesize_normal_config_value,
    normal_registry::CanonicalGgufArchitecture,
    whisper_audio_bindings::token_id,
};

pub const PROJECTOR: &str = "janus_pro";
pub const TEXT_ARCHITECTURE: &str = "llama";
const FAMILY: &str = "Janus Pro";
const IMAGE_TOKEN: &str = "<image_placeholder>";
const TOWER: &str = "model.vision_model";
const ALIGNER: &str = "model.aligner";

pub fn build_janus_pro_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let text = build_normal_bindings(
        archive,
        &NormalLoaderType::Llama,
        CanonicalGgufArchitecture::Llama,
    )?;
    let mut bindings = under_language_model(&text);
    let inventory = TensorInventory::from_archive(archive);
    let mut tower = GgufBindingMap::new();
    bind_siglip_vision(&inventory, &mut tower, TOWER, FAMILY)?;
    for (native, binding) in tower.iter() {
        let native = native.replace(".self_attn.out_proj.", ".self_attn.projection_layer.");
        bindings.insert(native, binding.clone());
    }
    for (native, source) in [("fc1", "mm.0"), ("hidden_layers.0", "mm.1")] {
        let native = format!("{ALIGNER}.{native}");
        bind_required_linear(&inventory, &mut bindings, &native, source)?;
    }
    Ok(bindings)
}

/// The published config's sections, from the merged text and projector GGUFs.
#[allow(clippy::cast_precision_loss)]
pub fn synthesize_janus_pro_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    let tensor_names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let text = synthesize_normal_config_value(&NormalLoaderType::Llama, metadata, &tensor_names)?;
    let vision = |key: &str| map_usize(metadata, &format!("clip.vision.{key}"));
    let hidden_size = vision("embedding_length")?;
    let config = json!({
        "architectures": ["JanusForConditionalGeneration"],
        "image_token_id": token_id(metadata, IMAGE_TOKEN, FAMILY)?,
        "vision_config": {
            "hidden_size": hidden_size,
            "mlp_ratio": vision("feed_forward_length")? as f64 / hidden_size as f64,
            "num_hidden_layers": vision("block_count")?,
            "num_attention_heads": vision("attention.head_count")?,
            "image_size": vision("image_size")?,
            "patch_size": vision("patch_size")?,
            "projection_dim": text["hidden_size"],
        },
        "text_config": text,
    });
    Ok(config.to_string())
}

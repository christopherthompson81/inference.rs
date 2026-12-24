//! Command A Vision and Command A Plus from llama.cpp's GGUF pair: a `cohere2` or `cohere2moe` text GGUF beside a
//! `cohere2v` projector, SigLIP's tensors.

use anyhow::Result;
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap};
use serde_json::json;

use super::{
    multimodal_binding_utils::{
        TensorInventory, bind_required_linear, bind_siglip_vision, map_usize, metadata_string,
        under_language_model, validate_projector,
    },
    normal_bindings::build_normal_bindings,
    normal_config::synthesize_normal_config_value,
    normal_registry::CanonicalGgufArchitecture,
    whisper_audio_bindings::token_id,
};

pub const PROJECTOR: &str = "cohere2v";
pub const TEXT_ARCHITECTURE: &str = "cohere2";
pub const MOE_TEXT_ARCHITECTURE: &str = "cohere2moe";
const FAMILY: &str = "Command A Vision";
const IMAGE_TOKEN: &str = "<|IMG_PATCH|>";
const TOWER: &str = "model.vision_tower.vision_model";
const PROJECTOR_LINEARS: [(&str, &str); 2] = [
    ("model.multi_modal_projector.linear_1", "mm.1"),
    ("model.multi_modal_projector.linear_2", "mm.2"),
];

fn text(archive: &GgufArchive) -> Result<(NormalLoaderType, CanonicalGgufArchitecture)> {
    match metadata_string(archive, "general.architecture")? {
        Some(TEXT_ARCHITECTURE) => Ok((
            NormalLoaderType::Cohere2,
            CanonicalGgufArchitecture::Cohere2,
        )),
        Some(MOE_TEXT_ARCHITECTURE) => Ok((
            NormalLoaderType::Cohere2Moe,
            CanonicalGgufArchitecture::Cohere2Moe,
        )),
        other => anyhow::bail!("{FAMILY} has no text model of architecture {other:?}"),
    }
}

pub fn build_cohere2_vision_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_projector(archive, PROJECTOR)?;
    let (loader, architecture) = text(archive)?;
    let text = build_normal_bindings(archive, &loader, architecture)?;
    let mut bindings = under_language_model(&text);
    let inventory = TensorInventory::from_archive(archive);
    bind_siglip_vision(&inventory, &mut bindings, TOWER, FAMILY)?;
    for (native, source) in PROJECTOR_LINEARS {
        bind_required_linear(&inventory, &mut bindings, native, source)?;
    }
    Ok(bindings)
}

/// The published config's sections, from the merged text and projector GGUFs.
pub fn synthesize_cohere2_vision_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    let tensor_names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let (loader, _) = text(archive)?;
    let vision = |key: &str| map_usize(metadata, &format!("clip.vision.{key}"));
    let alignment = archive.tensor_info("mm.1.bias")?.shape();
    let config = json!({
        "architectures": ["Cohere2VisionForConditionalGeneration"],
        "image_token_id": token_id(metadata, IMAGE_TOKEN, FAMILY)?,
        "alignment_intermediate_size": alignment[0],
        "downsample_factor": vision("projector.scale_factor")?,
        "max_splits_per_img": vision("preproc_max_tiles")?,
        "text_config": synthesize_normal_config_value(&loader, metadata, &tensor_names)?,
        "vision_config": {
            "hidden_size": vision("embedding_length")?,
            "intermediate_size": vision("feed_forward_length")?,
            "num_hidden_layers": vision("block_count")?,
            "num_attention_heads": vision("attention.head_count")?,
            "image_size": vision("image_size")?,
            "patch_size": vision("patch_size")?,
        },
    });
    Ok(config.to_string())
}

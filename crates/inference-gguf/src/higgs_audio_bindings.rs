//! Higgs Audio v3 STT from llama.cpp's GGUF pair: a `qwen3` text GGUF beside a `higgs_audio` projector holding the
//! Whisper encoder and the projector's convolution and two linears.

use std::collections::HashMap;

use anyhow::Result;
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap};
use inference_tensor::quantized::gguf_file::Value;
use serde_json::json;

use super::{
    multimodal_binding_utils::{
        TensorInventory, bind_required_linear, validate_architecture, validate_projector,
    },
    normal_bindings::build_normal_bindings,
    normal_config::synthesize_normal_config_value,
    normal_registry::CanonicalGgufArchitecture,
    whisper_audio_bindings::{WHISPER_LAYOUT, bind_whisper_tower, token_id, whisper_tower_config},
};

pub const PROJECTOR: &str = "higgs_audio";
pub const TEXT_ARCHITECTURE: &str = "qwen3";
const FAMILY: &str = "Higgs Audio";
const AUDIO_TOKEN: &str = "<|AUDIO|>";
// the release's chunk length, which llama.cpp's projector fixes rather than stores
const CHUNK_SECONDS: f64 = 4.0;
const PROJECTOR_LAYERS: [(&str, &str); 3] = [
    ("temporal", "a.downsample.conv"),
    ("linear1", "mm.a.mlp.1"),
    ("linear2", "mm.a.mlp.2"),
];

pub fn build_higgs_audio_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let text = build_normal_bindings(
        archive,
        &NormalLoaderType::Qwen3,
        CanonicalGgufArchitecture::Qwen3,
    )?;
    let mut bindings = at_the_root(&text);
    bind_audio(&TensorInventory::from_archive(archive), &mut bindings)?;
    Ok(bindings)
}

// the release keeps its decoder at the checkpoint's root and the head among the audio decoder's
fn at_the_root(text: &GgufBindingMap) -> GgufBindingMap {
    text.iter()
        .map(|(native, binding)| {
            let native = match native.strip_prefix("model.") {
                Some(native) => native.to_string(),
                None => format!("audio_decoder_proj.text_{native}"),
            };
            (native, binding.clone())
        })
        .collect()
}

fn bind_audio(inventory: &TensorInventory<'_>, bindings: &mut GgufBindingMap) -> Result<()> {
    bind_whisper_tower(inventory, bindings, FAMILY, &WHISPER_LAYOUT)?;
    for (native, source) in PROJECTOR_LAYERS {
        bind_required_linear(
            inventory,
            bindings,
            &format!("audio_encoder_proj.{native}"),
            source,
        )?;
    }
    Ok(())
}

/// The release's config, from the merged text and projector GGUFs.
pub fn synthesize_higgs_audio_config(archive: &GgufArchive) -> Result<String> {
    let shapes = archive
        .tensors()
        .iter()
        .map(|(name, info)| (name.clone(), info.shape().to_vec()))
        .collect();
    higgs_audio_config(archive.metadata(), &shapes)
}

fn higgs_audio_config(
    metadata: &HashMap<String, Value>,
    shapes: &HashMap<String, Vec<usize>>,
) -> Result<String> {
    let tensor_names = shapes.keys().cloned().collect::<Vec<_>>();
    let config = json!({
        "architectures": ["HiggsAudio3Model"],
        "model_type": "higgs_audio_3",
        "audio_in_token_idx": token_id(metadata, AUDIO_TOKEN, FAMILY)?,
        "audio_encoder_config": whisper_tower_config(metadata, shapes, FAMILY)?,
        "text_config":
            synthesize_normal_config_value(&NormalLoaderType::Qwen3, metadata, &tensor_names)?,
        "chunk_size_seconds": CHUNK_SECONDS,
        "projector_type": "mlp",
        "projector_temporal_downsample": 2,
    });
    Ok(config.to_string())
}

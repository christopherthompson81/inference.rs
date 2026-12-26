//! Fish Audio Realtime's thinker from llama.cpp's GGUF pair: Qwen3.5-MoE's text GGUF beside a `fish_rt_a` projector
//! holding Qwen3-ASR's audio tower without its position table.

use anyhow::Result;
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap};
use serde_json::json;

use super::{
    multimodal_binding_utils::{
        TensorInventory, map_usize, validate_architecture, validate_projector,
    },
    normal_config::synthesize_normal_config_value,
    qwen_multimodal_bindings::{bind_qwen3_audio_tower, build_qwen35_text_bindings},
    whisper_audio_bindings::token_id,
};

pub const PROJECTOR: &str = "fish_rt_a";
pub const TEXT_ARCHITECTURE: &str = "qwen35moe";
pub const CLASS: &str = "FishOmniModel";
/// The tokens one attends to, itself included.
pub const WINDOW_KEY: &str = "clip.audio.window_size";
const FAMILY: &str = "Fish Realtime";
const TOWER: &str = "audio_encoder";
const AUDIO_TOKEN: &str = "<|audio_pad|>";
const FIRST_CONV: &str = "a.conv2d.1.weight";
// constants of the published tower that llama.cpp fixes rather than stores
const N_WINDOW: usize = 50;
const N_WINDOW_INFER: usize = 800;
const ROPE_BASE: usize = 10_000;

pub fn build_fish_realtime_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let mut bindings = build_qwen35_text_bindings(archive)?;
    bind_qwen3_audio_tower(archive, &mut bindings, TOWER)?;
    Ok(bindings)
}

/// The release's config, from the merged text and projector GGUFs.
pub fn synthesize_fish_realtime_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    let tensor_names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let audio = |key: &str| map_usize(metadata, &format!("clip.audio.{key}"));
    let window = map_usize(metadata, WINDOW_KEY)?;
    anyhow::ensure!(
        window > 1,
        "{FAMILY} projector's `{WINDOW_KEY}` is {window}"
    );
    let channels = TensorInventory::from_archive(archive).shape(FIRST_CONV)?[0];
    let config = json!({
        "architectures": [CLASS],
        "model_type": "fish_omni",
        "audio_pad_token_id": token_id(metadata, AUDIO_TOKEN, FAMILY)?,
        "text_config":
            synthesize_normal_config_value(&NormalLoaderType::Qwen3_5Moe, metadata, &tensor_names)?,
        "audio_encoder_config": {
            "model_type": "fish_qwen3_audio_encoder",
            "activation_function": "gelu",
            "d_model": audio("embedding_length")?,
            "encoder_attention_heads": audio("attention.head_count")?,
            "encoder_ffn_dim": audio("feed_forward_length")?,
            "encoder_layers": audio("block_count")?,
            "num_mel_bins": audio("num_mel_bins")?,
            "output_dim": audio("projection_dim")?,
            "downsample_hidden_size": channels,
            "n_window": N_WINDOW,
            "n_window_infer": N_WINDOW_INFER,
            "pe_mode": "rope",
            "rope_base": ROPE_BASE,
            "attention_segment_mode": "sample",
            "attention_window_size": [window - 1, 0],
        },
    });
    Ok(config.to_string())
}

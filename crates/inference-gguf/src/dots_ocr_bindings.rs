//! dots.ocr from llama.cpp's GGUF pair: a `qwen2` text GGUF beside a `dots_ocr` projector.

use anyhow::Result;
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap};
use serde_json::json;

use super::{
    multimodal_binding_utils::{
        TensorInventory, bind_required, bind_required_linear, map_usize, validate_architecture,
        validate_projector,
    },
    nemotron_omni_bindings::map_f64,
    normal_bindings::build_normal_bindings,
    normal_config::synthesize_normal_config_value,
    normal_registry::CanonicalGgufArchitecture,
    whisper_audio_bindings::token_id,
};

pub const PROJECTOR: &str = "dots_ocr";
pub const TEXT_ARCHITECTURE: &str = "qwen2";
const FAMILY: &str = "dots.ocr";
const IMAGE_TOKEN: &str = "<|imgpad|>";
const TOWER: &str = "vision_tower";
const BLOCKS: &str = "v.blk.";
const PATCH_NORM: &str = "v.pre_ln.weight";
const POST_NORM: &str = "mm.post_norm.weight";

pub fn build_dots_ocr_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let mut bindings = build_normal_bindings(
        archive,
        &NormalLoaderType::Qwen2,
        CanonicalGgufArchitecture::Qwen2,
    )?;
    let inventory = TensorInventory::from_archive(archive);
    let patchifier = format!("{TOWER}.patch_embed.patchifier");
    for (native, source) in [
        (format!("{patchifier}.proj"), "v.patch_embd"),
        (format!("{TOWER}.merger.ln_q"), "mm.input_norm"),
        (format!("{TOWER}.merger.mlp.0"), "mm.0"),
        (format!("{TOWER}.merger.mlp.2"), "mm.2"),
    ] {
        bind_required_linear(&inventory, &mut bindings, &native, source)?;
    }
    for (native, source) in [
        (format!("{patchifier}.norm.weight"), PATCH_NORM),
        (format!("{TOWER}.post_trunk_norm.weight"), POST_NORM),
    ] {
        bind_required(&inventory, &mut bindings, native, source)?;
    }
    for layer in inventory.require_layers(BLOCKS, FAMILY)? {
        for (native, source) in [
            ("norm1", "ln1"),
            ("norm2", "ln2"),
            ("attn.qkv", "attn_qkv"),
            ("attn.proj", "attn_out"),
            ("mlp.fc1", "ffn_gate"),
            ("mlp.fc2", "ffn_down"),
            ("mlp.fc3", "ffn_up"),
        ] {
            bind_required(
                &inventory,
                &mut bindings,
                format!("{TOWER}.blocks.{layer}.{native}.weight"),
                format!("{BLOCKS}{layer}.{source}.weight"),
            )?;
        }
    }
    Ok(bindings)
}

/// The published config, from the merged text and projector GGUFs.
pub fn synthesize_dots_ocr_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    let tensor_names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let mut config =
        synthesize_normal_config_value(&NormalLoaderType::Qwen2, metadata, &tensor_names)?;
    let vision = |key: &str| map_usize(metadata, &format!("clip.vision.{key}"));
    // the converter records the merger's output width as the tower's
    let width = TensorInventory::from_archive(archive)
        .shape(PATCH_NORM)?
        .iter()
        .product::<usize>();
    config["architectures"] = json!(["DotsOCRForCausalLM"]);
    config["model_type"] = json!("dots_ocr");
    config["image_token_id"] = json!(token_id(metadata, IMAGE_TOKEN, FAMILY)?);
    config["min_pixels"] = json!(vision("image_min_pixels")?);
    config["max_pixels"] = json!(vision("image_max_pixels")?);
    config["vision_config"] = json!({
        "embed_dim": width,
        "hidden_size": config["hidden_size"],
        "intermediate_size": vision("feed_forward_length")?,
        "num_hidden_layers": vision("block_count")?,
        "num_attention_heads": vision("attention.head_count")?,
        "patch_size": vision("patch_size")?,
        "spatial_merge_size": vision("projector.scale_factor")?,
        "rms_norm_eps": map_f64(metadata, "clip.vision.attention.layer_norm_epsilon")?,
    });
    Ok(config.to_string())
}

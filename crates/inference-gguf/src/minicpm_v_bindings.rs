//! MiniCPM-V 4.6 and 4.7 and MiniCPM-OCR 1.0 from llama.cpp's GGUF pairs: Qwen3.5's text GGUF beside a SigLIP projector.

use anyhow::{Result, bail};
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap};
use inference_tensor::quantized::gguf_file::Value;
use serde_json::json;

use super::{
    multimodal_binding_utils::{
        TensorInventory, bind_required, bind_required_linear, bind_required_linears,
        bind_siglip_blocks, map_usize, projector_type, required_metadata_string,
    },
    nemotron_omni_bindings::map_f64,
    normal_config::synthesize_normal_config_value,
    qwen_multimodal_bindings::build_qwen35_text_bindings,
    whisper_audio_bindings::token_id,
};

pub const PROJECTOR_4_6: &str = "minicpmv4_6";
pub const PROJECTOR_4_7: &str = "minicpmv4_7";
pub const PROJECTOR_OCR: &str = "minicpm_ocr_1_0";
pub const TEXT_ARCHITECTURE: &str = "qwen35";
pub const MOE_TEXT_ARCHITECTURE: &str = "qwen35moe";
const FAMILY: &str = "MiniCPM-V";
const ARCHITECTURE_KEY: &str = "general.architecture";
// the converter borrows this key for the layer the tower's own merger follows
const INSERT_LAYER_KEY: &str = "clip.vision.wa_layer_indexes";
const IMAGE_TOKEN: &str = "<|image_pad|>";
const VIDEO_TOKEN: &str = "<|video_pad|>";
const NEWLINE_TOKEN: &str = "\u{10a}";
const TOWER: &str = "model.vision_tower";
const TOWER_MERGER: &str = "model.vision_tower.vit_merger";
const MERGER: &str = "model.merger.mlp.0";
const POSITION_TABLE: &str = "v.position_embd.weight";
const FIRST_MERGER_NORM: &str = "v.vit_merger.ln1.weight";

/// Whether the merged GGUFs hold one of this family's projectors.
pub fn is_minicpm_v(archive: &GgufArchive) -> Result<bool> {
    Ok(matches!(
        projector_type(archive)?,
        Some(PROJECTOR_4_6 | PROJECTOR_4_7 | PROJECTOR_OCR)
    ))
}

pub fn build_minicpm_v_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    let mut bindings = build_qwen35_text_bindings(archive)?;
    let inventory = TensorInventory::from_archive(archive);
    let embeddings = format!("{TOWER}.embeddings");
    bind_required(
        &inventory,
        &mut bindings,
        format!("{embeddings}.position_embedding.weight"),
        POSITION_TABLE,
    )?;
    for (native, source) in [
        (format!("{embeddings}.patch_embedding"), "v.patch_embd"),
        (format!("{TOWER}.post_layernorm"), "v.post_ln"),
        (format!("{MERGER}.pre_norm"), "mm.input_norm"),
        (format!("{MERGER}.linear_1"), "mm.up"),
        (format!("{MERGER}.linear_2"), "mm.down"),
    ] {
        bind_required_linear(&inventory, &mut bindings, &native, source)?;
    }
    bind_siglip_blocks(&inventory, &mut bindings, TOWER, FAMILY)?;
    if inventory.contains(FIRST_MERGER_NORM) {
        let linears = [
            ("layer_norm1", "ln1"),
            ("self_attn.q_proj", "attn_q"),
            ("self_attn.k_proj", "attn_k"),
            ("self_attn.v_proj", "attn_v"),
            ("self_attn.out_proj", "attn_out"),
            ("pre_norm", "ds_ln"),
            ("linear_1", "ds_ffn_up"),
            ("linear_2", "ds_ffn_down"),
        ];
        bind_required_linears(
            &inventory,
            &mut bindings,
            TOWER_MERGER,
            "v.vit_merger",
            &linears,
        )?;
    }
    Ok(bindings)
}

/// The published config's sections, from the merged text and projector GGUFs.
pub fn synthesize_minicpm_v_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    let tensor_names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let loader = match required_metadata_string(archive, ARCHITECTURE_KEY)? {
        TEXT_ARCHITECTURE => NormalLoaderType::Qwen3_5,
        MOE_TEXT_ARCHITECTURE => NormalLoaderType::Qwen3_5Moe,
        other => bail!("{FAMILY} with a {other} text GGUF is not supported"),
    };
    let text = synthesize_normal_config_value(&loader, metadata, &tensor_names)?;
    let vision = |key: &str| map_usize(metadata, &format!("clip.vision.{key}"));
    let (hidden_size, patch_size) = (vision("embedding_length")?, vision("patch_size")?);
    // the projector's own `image_size` is a slice's
    let table = TensorInventory::from_archive(archive)
        .shape(POSITION_TABLE)?
        .iter()
        .product::<usize>();
    let positions_per_side = (table / hidden_size).isqrt();
    let architecture = match projector_type(archive)? {
        Some(PROJECTOR_4_7) => "MiniCPMV4_7ForConditionalGeneration",
        Some(PROJECTOR_OCR) => "MiniCPMOcrForConditionalGeneration",
        _ => "MiniCPMV4_6ForConditionalGeneration",
    };
    let downsample = match vision("projector.scale_factor")? {
        2 => "4x",
        4 => "16x",
        other => bail!("{FAMILY} projector merges {other} patches a side"),
    };
    let insert_layer = match metadata.get(INSERT_LAYER_KEY) {
        Some(Value::Array(layers)) => match layers.as_slice() {
            [Value::I32(layer)] => *layer,
            other => bail!("{FAMILY} projector's `{INSERT_LAYER_KEY}` is {other:?}, not one layer"),
        },
        _ => bail!("{FAMILY} projector has no `{INSERT_LAYER_KEY}` list"),
    };
    let mut config = json!({
        "architectures": [architecture],
        "tie_word_embeddings": text["tie_word_embeddings"],
        "image_token_id": token_id(metadata, IMAGE_TOKEN, FAMILY)?,
        "video_token_id": token_id(metadata, VIDEO_TOKEN, FAMILY)?,
        "newline_id": token_id(metadata, NEWLINE_TOKEN, FAMILY)?,
        "insert_layer_id": insert_layer,
        "downsample_mode": downsample,
        "scale_resolution": vision("image_size")?,
        "text_config": text,
        "vision_config": {
            "hidden_size": hidden_size,
            "intermediate_size": vision("feed_forward_length")?,
            "num_hidden_layers": vision("block_count")?,
            "num_attention_heads": vision("attention.head_count")?,
            "patch_size": patch_size,
            "image_size": positions_per_side * patch_size,
            "layer_norm_eps": map_f64(metadata, "clip.vision.attention.layer_norm_epsilon")?,
        },
    });
    if architecture.starts_with("MiniCPMV4_7") {
        config["mrope_mode"] = json!("canvas");
    }
    if metadata.contains_key("clip.vision.max_slice_nums") {
        config["max_slice_nums"] = json!(vision("max_slice_nums")?);
    }
    Ok(config.to_string())
}

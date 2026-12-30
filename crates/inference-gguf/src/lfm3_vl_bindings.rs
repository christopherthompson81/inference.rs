//! LFM3-VL, LFM3-Audio and LFM3-Omni from llama.cpp's GGUF pair: an `lfm3` text GGUF beside a projector that sees
//! (`lfm3vl`), hears (`lfm3a`) or does both.

use anyhow::{Result, bail};
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};
use serde_json::{Value as Json, json};

use super::{
    lfm3_audio_bindings::{self, bind_lfm3_audio, lfm3_audio_config},
    multimodal_binding_utils::{
        TensorInventory, bind_required, bind_required_linear, bind_required_linears, map_usize,
        projector_type, under_language_model, validate_architecture,
    },
    nemotron_omni_bindings::map_f64,
    normal_bindings::build_normal_bindings,
    normal_config::synthesize_normal_config_value,
    normal_registry::CanonicalGgufArchitecture,
    whisper_audio_bindings::token_id,
};

pub const PROJECTOR: &str = "lfm3vl";
pub const TEXT_ARCHITECTURE: &str = "lfm3";
const FAMILY: &str = "LFM3-VL";
const IMAGE_TOKEN: &str = "<|image|>";
const VIDEO_TOKEN: &str = "<|video|>";
const TOWER: &str = "model.vision_tower";
const MERGER: &str = "model.multi_modal_projector";
const PATCH_SLICES: [&str; 2] = ["v.patch_embd.weight", "v.patch_embd.weight.1"];
const MERGER_IN: &str = "mm.0";
const CONV_IN: &str = "conv2d_in_proj";
// llama.cpp has them in its graph, not in the file
const CHANNELS: usize = 3;
const CONV_KERNEL: usize = 3;
const ROPE_THETA: f64 = 1e6;
const MERGER_EPS: f64 = 1e-6;

pub fn build_lfm3_vl_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    let sees = sees(archive)?;
    let text = build_normal_bindings(
        archive,
        &NormalLoaderType::Lfm3,
        CanonicalGgufArchitecture::Lfm3,
    )?;
    let mut bindings = under_language_model(&text);
    if sees {
        bind_lfm3_vl_vision(archive, &mut bindings)?;
    }
    bind_lfm3_audio(archive, &mut bindings)?;
    Ok(bindings)
}

fn sees(archive: &GgufArchive) -> Result<bool> {
    match projector_type(archive)? {
        Some(PROJECTOR) => Ok(true),
        Some(lfm3_audio_bindings::PROJECTOR) => Ok(false),
        found => bail!("LFM3 has no {found:?} projector"),
    }
}

/// The projector GGUF's vision tower and merger, added to `bindings`.
pub(super) fn bind_lfm3_vl_vision(
    archive: &GgufArchive,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    let inventory = TensorInventory::from_archive(archive);
    let shape = inventory.shape(PATCH_SLICES[0])?;
    if shape != inventory.shape(PATCH_SLICES[1])? {
        bail!("{FAMILY}'s patches of the two frames have different shapes");
    }
    let inputs = PATCH_SLICES.len() * shape[1..].iter().product::<usize>();
    let slices = PATCH_SLICES.map(GgufTensorBinding::tensor);
    bindings.insert(
        format!("{TOWER}.patchifier.weight"),
        GgufTensorBinding::stack(slices.to_vec(), 2).reshape(vec![shape[0], inputs]),
    );
    bind_required(
        &inventory,
        bindings,
        format!("{TOWER}.embedding_norm.weight"),
        "v.embedding_norm.weight",
    )?;
    for layer in inventory.require_layers("v.blk.", FAMILY)? {
        let (native, source) = (format!("{TOWER}.layers.{layer}"), format!("v.blk.{layer}"));
        let operator: &[(&str, &str)] = match is_conv(&inventory, layer) {
            true => &[
                ("conv.in_proj", CONV_IN),
                ("conv.spatial_conv", "conv2d_spatial"),
                ("conv.out_proj", "conv2d_out_proj"),
            ],
            false => &[
                ("self_attn.q_proj", "attn_q"),
                ("self_attn.k_proj", "attn_k"),
                ("self_attn.v_proj", "attn_v"),
                ("self_attn.out_proj", "attn_out"),
                ("self_attn.q_layernorm", "attn_q_norm"),
                ("self_attn.k_layernorm", "attn_k_norm"),
            ],
        };
        let shared = [
            ("operator_norm", "ln1"),
            ("ffn_norm", "ln2"),
            ("feed_forward.w1", "ffn_gate"),
            ("feed_forward.w2", "ffn_down"),
            ("feed_forward.w3", "ffn_up"),
        ];
        bind_required_linears(&inventory, bindings, &native, &source, operator)?;
        bind_required_linears(&inventory, bindings, &native, &source, &shared)?;
    }
    for (native, source) in [
        ("layer_norm", "mm.input_norm"),
        ("linear_1", MERGER_IN),
        ("linear_2", "mm.2"),
    ] {
        let native = format!("{MERGER}.{native}");
        bind_required_linear(&inventory, bindings, &native, source)?;
    }
    Ok(())
}

fn is_conv(inventory: &TensorInventory<'_>, layer: usize) -> bool {
    inventory.contains(&format!("v.blk.{layer}.{CONV_IN}.weight"))
}

/// The published config from the merged text and projector GGUFs.
pub fn synthesize_lfm3_vl_config(archive: &GgufArchive) -> Result<String> {
    Ok(lfm3_vl_config(archive)?.to_string())
}

pub(super) fn lfm3_vl_config(archive: &GgufArchive) -> Result<Json> {
    let metadata = archive.metadata();
    let tensor_names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let text = synthesize_normal_config_value(&NormalLoaderType::Lfm3, metadata, &tensor_names)?;
    let audio = lfm3_audio_config(archive)?;
    if !sees(archive)? {
        let mut config = json!({
            "architectures": ["Lfm3AudioForConditionalGeneration"],
            "model_type": "lfm3_audio",
            "tie_word_embeddings": text["tie_word_embeddings"],
            "text_config": text,
        });
        config.as_object_mut().expect("an object").extend(audio);
        return Ok(config);
    }
    let inventory = TensorInventory::from_archive(archive);
    let vision = |key: &str| map_usize(metadata, &format!("clip.vision.{key}"));
    let merge = vision("spatial_merge_size")?;
    let layers = vision("block_count")?;
    let layer_types = (0..layers).map(|layer| match is_conv(&inventory, layer) {
        true => "conv",
        false => "full_attention",
    });
    let (class, model_type) = match audio.is_empty() {
        true => ("Lfm3VlForConditionalGeneration", "lfm3_vl"),
        false => ("Lfm3OmniForConditionalGeneration", "lfm3_omni"),
    };
    let mut config = json!({
        "architectures": [class],
        "model_type": model_type,
        "image_token_id": token_id(metadata, IMAGE_TOKEN, FAMILY)?,
        "video_token_id": token_id(metadata, VIDEO_TOKEN, FAMILY)?,
        "tie_word_embeddings": text["tie_word_embeddings"],
        "text_config": text,
        "downsample_factor": merge,
        "projector_bias": inventory.contains(&format!("{MERGER_IN}.bias")),
        "projector_hidden_act": "gelu",
        "projector_hidden_size": inventory.shape(&format!("{MERGER_IN}.weight"))?[0],
        "projector_layer_norm_eps": MERGER_EPS,
        "min_pixels": vision("image_min_pixels")?,
        "max_pixels": vision("image_max_pixels")?,
        "input_max_pixels": vision("image_input_max_pixels").ok(),
        "vision_config": {
            "hidden_size": vision("embedding_length")?,
            "intermediate_size": vision("feed_forward_length")?,
            "num_hidden_layers": layers,
            "num_attention_heads": vision("attention.head_count")?,
            "num_key_value_heads": vision("attention.head_count_kv")?,
            "layer_types": layer_types.collect::<Vec<_>>(),
            "conv_kernel_size": CONV_KERNEL,
            "in_channels": CHANNELS,
            "patch_size": vision("patch_size")?,
            "spatial_merge_size": merge,
            "temporal_patch_size": PATCH_SLICES.len(),
            "norm_eps": map_f64(metadata, "clip.vision.attention.layer_norm_epsilon")?,
            "rope_parameters": { "rope_theta": ROPE_THETA, "rope_type": "axial" },
        },
    });
    config.as_object_mut().expect("an object").extend(audio);
    Ok(config)
}

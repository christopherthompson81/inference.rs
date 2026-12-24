//! StepFun's vision models from llama.cpp's GGUF pair: a `qwen3` (Step3-VL) or `step35` (Step-3.7) text GGUF beside a
//! `step3vl` projector.

use anyhow::Result;
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap};
use serde_json::json;

use super::{
    multimodal_binding_utils::{
        TensorInventory, bind_required, bind_required_linear, bind_required_linears, map_usize,
        required_metadata_string, validate_projector,
    },
    nemotron_omni_bindings::map_f64,
    normal_bindings::build_normal_bindings,
    normal_config::synthesize_normal_config_value,
    normal_registry::CanonicalGgufArchitecture,
    whisper_audio_bindings::token_id,
};

pub const PROJECTOR: &str = "step3vl";
pub const QWEN_TEXT_ARCHITECTURE: &str = "qwen3";
pub const STEP_TEXT_ARCHITECTURE: &str = "step35";
const FAMILY: &str = "Step3-VL";
const IMAGE_TOKEN: &str = "<im_patch>";
const TOWER: &str = "vision_model";
const LAYERS: &str = "v.blk.";

fn text_model(archive: &GgufArchive) -> Result<(NormalLoaderType, CanonicalGgufArchitecture)> {
    let architecture = required_metadata_string(archive, "general.architecture")?;
    Ok(match architecture == STEP_TEXT_ARCHITECTURE {
        true => (NormalLoaderType::Step3p5, CanonicalGgufArchitecture::Step35),
        false => (NormalLoaderType::Qwen3, CanonicalGgufArchitecture::Qwen3),
    })
}

pub fn build_step3_vl_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_projector(archive, PROJECTOR)?;
    let (loader, architecture) = text_model(archive)?;
    let mut bindings = build_normal_bindings(archive, &loader, architecture)?;
    let inventory = TensorInventory::from_archive(archive);
    for (native, source) in [
        (format!("{TOWER}.conv1.weight"), "v.patch_embd.weight"),
        (
            format!("{TOWER}.positional_embedding"),
            "v.position_embd.weight",
        ),
        (
            "vit_large_projector.weight".to_string(),
            "mm.model.fc.weight",
        ),
    ] {
        bind_required(&inventory, &mut bindings, native, source)?;
    }
    for (native, source) in [
        ("ln_pre", "v.pre_ln"),
        ("vit_downsampler1", "mm.0"),
        ("vit_downsampler2", "mm.1"),
    ] {
        bind_required_linear(
            &inventory,
            &mut bindings,
            &format!("{TOWER}.{native}"),
            source,
        )?;
    }
    for layer in inventory.require_layers(LAYERS, FAMILY)? {
        let native = format!("{TOWER}.transformer.resblocks.{layer}");
        let source = format!("{LAYERS}{layer}");
        for (native_name, source_name) in [
            ("attn.in_proj_weight", "attn_qkv.weight"),
            ("attn.in_proj_bias", "attn_qkv.bias"),
            ("ls_1.gamma", "ls1.weight"),
            ("ls_2.gamma", "ls2.weight"),
        ] {
            bind_required(
                &inventory,
                &mut bindings,
                format!("{native}.{native_name}"),
                format!("{source}.{source_name}"),
            )?;
        }
        bind_required_linears(
            &inventory,
            &mut bindings,
            &native,
            &source,
            &[
                ("attn.out_proj", "attn_out"),
                ("ln_1", "ln1"),
                ("ln_2", "ln2"),
                ("mlp.c_fc", "ffn_up"),
                ("mlp.c_proj", "ffn_down"),
            ],
        )?;
    }
    Ok(bindings)
}

/// The published config, from the merged text and projector GGUFs.
#[allow(clippy::cast_precision_loss)]
pub fn synthesize_step3_vl_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    let tensor_names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let (loader, _) = text_model(archive)?;
    let text = synthesize_normal_config_value(&loader, metadata, &tensor_names)?;
    let vision = |key: &str| map_usize(metadata, &format!("clip.vision.{key}"));
    let width = vision("embedding_length")?;
    let (architecture, model_type) = match loader {
        NormalLoaderType::Step3p5 => ("Step3p7ForConditionalGeneration", "step3p7"),
        _ => ("StepVLForConditionalGeneration", "step_robotics"),
    };
    Ok(json!({
        "architectures": [architecture],
        "model_type": model_type,
        "image_token_id": token_id(metadata, IMAGE_TOKEN, FAMILY)?,
        "text_config": text,
        "vision_config": {
            "width": width,
            "layers": vision("block_count")?,
            "heads": vision("attention.head_count")?,
            "image_size": vision("image_size")?,
            "patch_size": vision("patch_size")?,
            "mlp_ratio": vision("feed_forward_length")? as f64 / width as f64,
            "hidden_act": "quick_gelu",
            "layer_norm_eps": map_f64(metadata, "clip.vision.attention.layer_norm_epsilon")?,
        },
    })
    .to_string())
}

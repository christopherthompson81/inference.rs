//! InternVL from llama.cpp's GGUF pair: a Qwen or InternLM text GGUF beside an `internvl` projector, as the layout
//! Transformers gives the tower.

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

pub const PROJECTOR: &str = "internvl";
const FAMILY: &str = "InternVL";
const ARCHITECTURE_KEY: &str = "general.architecture";
const IMAGE_TOKEN: &str = "<IMG_CONTEXT>";
const TEXT: &str = "language_model";
const TOWER: &str = "vision_tower";
const PROJECTION: &str = "multi_modal_projector";
const FIRST_NORM_BIAS: &str = "v.blk.0.ln1.bias";
const FIRST_QUERY_BIAS: &str = "v.blk.0.attn_q.bias";
const FIRST_QUERY_NORM: &str = "v.blk.0.attn_q_norm.weight";

/// The text model of an architecture: its loader, and the `model_type` whose layout the loader's bindings have.
fn text_model(
    archive: &GgufArchive,
) -> Result<(CanonicalGgufArchitecture, NormalLoaderType, &'static str)> {
    use CanonicalGgufArchitecture::{InternLm2, Llama, Qwen2, Qwen3, Qwen3Moe};
    let architecture = required_metadata_string(archive, ARCHITECTURE_KEY)?
        .parse::<CanonicalGgufArchitecture>()?;
    let (loader, model_type) = match architecture {
        Qwen2 => (NormalLoaderType::Qwen2, "qwen2"),
        Qwen3 => (NormalLoaderType::Qwen3, "qwen3"),
        Qwen3Moe => (NormalLoaderType::Qwen3Moe, "qwen3_moe"),
        // both converters write Llama's layout, which is InternLM 3's
        InternLm2 | Llama => (NormalLoaderType::Llama, "internlm3"),
        other => anyhow::bail!(
            "{FAMILY} with a {} text GGUF is not supported",
            other.as_str()
        ),
    };
    Ok((architecture, loader, model_type))
}

pub fn build_internvl_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_projector(archive, PROJECTOR)?;
    let (architecture, loader, _) = text_model(archive)?;
    let mut bindings = build_normal_bindings(archive, &loader, architecture)?
        .iter()
        .map(|(native, binding)| (format!("{TEXT}.{native}"), binding.clone()))
        .collect::<GgufBindingMap>();
    let inventory = TensorInventory::from_archive(archive);
    let embeddings = format!("{TOWER}.embeddings");
    for (native, source) in [
        ("cls_token", "v.class_embd"),
        ("position_embeddings", "v.position_embd.weight"),
    ] {
        bind_required(
            &inventory,
            &mut bindings,
            format!("{embeddings}.{native}"),
            source,
        )?;
    }
    for layer in inventory.require_layers("v.blk.", FAMILY)? {
        let native = format!("{TOWER}.encoder.layer.{layer}");
        let source = format!("v.blk.{layer}");
        let scales = [("lambda_1", "ls1.weight"), ("lambda_2", "ls2.weight")];
        for (native_scale, source_scale) in scales {
            bind_required(
                &inventory,
                &mut bindings,
                format!("{native}.{native_scale}"),
                format!("{source}.{source_scale}"),
            )?;
        }
        let mut linears = vec![
            ("attention.q_proj", "attn_q"),
            ("attention.k_proj", "attn_k"),
            ("attention.v_proj", "attn_v"),
            ("attention.projection_layer", "attn_out"),
            ("layernorm_before", "ln1"),
            ("layernorm_after", "ln2"),
            ("mlp.fc1", "ffn_up"),
            ("mlp.fc2", "ffn_down"),
        ];
        if inventory.contains(FIRST_QUERY_NORM) {
            linears.extend([
                ("attention.q_norm", "attn_q_norm"),
                ("attention.k_norm", "attn_k_norm"),
            ]);
        }
        bind_required_linears(&inventory, &mut bindings, &native, &source, &linears)?;
    }
    for (native, source) in [
        (
            format!("{embeddings}.patch_embeddings.projection"),
            "v.patch_embd",
        ),
        (format!("{PROJECTION}.layer_norm"), "mm.model.mlp.0"),
        (format!("{PROJECTION}.linear_1"), "mm.model.mlp.1"),
        (format!("{PROJECTION}.linear_2"), "mm.model.mlp.3"),
    ] {
        bind_required_linear(&inventory, &mut bindings, &native, source)?;
    }
    Ok(bindings)
}

/// The Transformers layout's config sections, from the merged text and projector GGUFs.
#[allow(clippy::cast_precision_loss)]
pub fn synthesize_internvl_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    let inventory = TensorInventory::from_archive(archive);
    let tensor_names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let (_, loader, model_type) = text_model(archive)?;
    let mut text = synthesize_normal_config_value(&loader, metadata, &tensor_names)?;
    text["model_type"] = json!(model_type);
    let vision = |key: &str| map_usize(metadata, &format!("clip.vision.{key}"));
    // the 6B tower's norms have no bias
    let norm_type = match inventory.contains(FIRST_NORM_BIAS) {
        true => "layer_norm",
        false => "rms_norm",
    };
    let mut config = json!({
        "architectures": ["InternVLForConditionalGeneration"],
        "image_token_id": token_id(metadata, IMAGE_TOKEN, FAMILY)?,
        "downsample_ratio": 1. / vision("projector.scale_factor")? as f64,
        "text_config": text,
        "vision_config": {
            "hidden_size": vision("embedding_length")?,
            "intermediate_size": vision("feed_forward_length")?,
            "num_hidden_layers": vision("block_count")?,
            "num_attention_heads": vision("attention.head_count")?,
            "image_size": vision("image_size")?,
            "patch_size": vision("patch_size")?,
            "layer_norm_eps": map_f64(metadata, "clip.vision.attention.layer_norm_epsilon")?,
            "norm_type": norm_type,
            "use_qk_norm": inventory.contains(FIRST_QUERY_NORM),
            "attention_bias": inventory.contains(FIRST_QUERY_BIAS),
        },
    });
    // conversions of the Transformers layout leave these out
    for (key, source) in [
        ("min_dynamic_patch", "preproc_min_tiles"),
        ("max_dynamic_patch", "preproc_max_tiles"),
    ] {
        if metadata.contains_key(&format!("clip.vision.{source}")) {
            config[key] = json!(vision(source)?);
        }
    }
    Ok(config.to_string())
}

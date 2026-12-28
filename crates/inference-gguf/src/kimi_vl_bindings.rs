//! Native GGUF bindings and config synthesis for Kimi-VL (`deepseek2` + `kimivl` mmproj),
//! Kimi-K2.5 (`deepseek2` + `kimik25` mmproj) and Kimi-K3 (`kimi-k3` + `kimik3` mmproj).

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use inference_nn::loaders::{MultimodalLoaderType, NormalLoaderType};
use inference_quant::{GgufArchive, GgufBindingMap};
use inference_tensor::quantized::gguf_file::Value;
use serde_json::json;

use super::multimodal_binding_utils::{
    TensorInventory, bind_required, bind_required_linear, bind_required_linears, map_usize,
    metadata_string, projector_type, validate_architecture, validate_projector,
};
use super::normal_bindings::build_normal_bindings;
use super::normal_config::synthesize_normal_config_value;
use super::normal_registry::CanonicalGgufArchitecture;
use super::whisper_audio_bindings::token_id;

const FAMILY: &str = "Kimi-VL";
const MEDIA_PAD_TOKEN: &str = "<|media_pad|>";
const DEFAULT_MEDIA_PAD_ID: u32 = 163_605;
const DEFAULT_LAYER_NORM_EPS: f64 = 1e-5;
const DEFAULT_MERGE_SCALE: usize = 2;
const DEFAULT_POS_EMB_TIME: usize = 4;

const GLM5V_FAMILY: &str = "GLM-5V";
const GLM5V_IMAGE_TOKEN: &str = "<|image|>";
const DEFAULT_GLM5V_IMAGE_ID: u32 = 154_854;
const DEFAULT_GLM5V_VIDEO_PLACEHOLDER: &str = "<|glm5v_video_placeholder|>";

pub const TEXT_ARCHITECTURE: &str = "deepseek2";
pub const GLM5V_TEXT_ARCHITECTURE: &str = "glm-dsa";
pub const KIMI_VL_PROJECTOR: &str = "kimivl";
pub const KIMI_K25_PROJECTOR: &str = "kimik25";
pub const KIMI_K3_TEXT_ARCHITECTURE: &str = "kimi-k3";
pub const KIMI_K31_TEXT_ARCHITECTURE: &str = "kimi-k31";
pub const KIMI_K3_PROJECTOR: &str = "kimik3";
pub const KIMI_K31_PROJECTOR: &str = "kimik31";

pub fn build_kimi_vl_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, KIMI_VL_PROJECTOR)?;
    build_bindings(archive, false)
}

pub fn build_kimi_k25_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, KIMI_K25_PROJECTOR)?;
    build_bindings(archive, true)
}

pub fn build_glm5v_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, GLM5V_TEXT_ARCHITECTURE)?;
    validate_projector(archive, KIMI_K25_PROJECTOR)?;
    let mut bindings = build_normal_bindings(
        archive,
        &NormalLoaderType::GlmMoeDsa,
        CanonicalGgufArchitecture::GlmDsa,
    )?;
    let inventory = TensorInventory::from_archive(archive);
    bind_moonvit_vision(&inventory, &mut bindings, "vision_tower", true)?;
    bind_patch_merger_projector(&inventory, &mut bindings, "mm_projector", false)?;
    Ok(bindings)
}

pub fn build_kimi_k3_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    let arch = match metadata_string(archive, "general.architecture")? {
        Some(KIMI_K3_TEXT_ARCHITECTURE) => CanonicalGgufArchitecture::KimiK3,
        Some(KIMI_K31_TEXT_ARCHITECTURE) => CanonicalGgufArchitecture::KimiK31,
        other => bail!(
            "Kimi-K3/K3.1 GGUF expected architecture `{KIMI_K3_TEXT_ARCHITECTURE}` or `{KIMI_K31_TEXT_ARCHITECTURE}`, got {other:?}"
        ),
    };
    let proj = projector_type(archive)?;
    if !matches!(proj, Some(KIMI_K3_PROJECTOR | KIMI_K31_PROJECTOR)) {
        bail!(
            "Kimi-K3/K3.1 GGUF expected projector `{KIMI_K3_PROJECTOR}` or `{KIMI_K31_PROJECTOR}`, got {proj:?}"
        );
    }
    let mut bindings = language_model_bindings(archive, &NormalLoaderType::KimiK3, arch)?;
    let inventory = TensorInventory::from_archive(archive);
    bind_moonvit_vision(&inventory, &mut bindings, "vision_tower", true)?;
    bind_required_linears(
        &inventory,
        &mut bindings,
        "mm_projector",
        "mm",
        &[("proj.0", "1"), ("proj.2", "2"), ("post_norm", "post_norm")],
    )?;
    Ok(bindings)
}

fn language_model_bindings(
    archive: &GgufArchive,
    loader: &NormalLoaderType,
    architecture: CanonicalGgufArchitecture,
) -> Result<GgufBindingMap> {
    let mut bindings = GgufBindingMap::new();
    for (name, binding) in build_normal_bindings(archive, loader, architecture)?.iter() {
        bindings.insert(format!("language_model.{name}"), binding.clone());
    }
    Ok(bindings)
}

fn build_bindings(archive: &GgufArchive, is_k25: bool) -> Result<GgufBindingMap> {
    let mut bindings = language_model_bindings(
        archive,
        &NormalLoaderType::DeepSeekV3,
        CanonicalGgufArchitecture::DeepSeek2,
    )?;
    let inventory = TensorInventory::from_archive(archive);
    bind_moonvit_vision(&inventory, &mut bindings, "vision_tower", is_k25)?;
    let projector_root = if is_k25 {
        "mm_projector"
    } else {
        "multi_modal_projector"
    };
    bind_patch_merger_projector(&inventory, &mut bindings, projector_root, is_k25)?;
    Ok(bindings)
}

/// Binds llama.cpp's MoonViT (`kimivl`) or MoonViT3d (`kimik25`) vision tensors under `root`.
pub(super) fn bind_moonvit_vision(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
    root: &str,
    _is_k25: bool,
) -> Result<()> {
    bind_required_linear(
        inventory,
        bindings,
        &format!("{root}.patch_embed.proj"),
        "v.patch_embd",
    )?;
    bind_required(
        inventory,
        bindings,
        format!("{root}.patch_embed.pos_emb.weight"),
        "v.position_embd.weight",
    )?;
    bind_required_linear(
        inventory,
        bindings,
        &format!("{root}.encoder.final_layernorm"),
        "v.post_ln",
    )?;
    for layer in inventory.require_layers("v.blk.", FAMILY)? {
        let native = format!("{root}.encoder.blocks.{layer}");
        let source = format!("v.blk.{layer}");
        bind_required_linears(
            inventory,
            bindings,
            &native,
            &source,
            &[
                ("norm0", "ln1"),
                ("norm1", "ln2"),
                ("wo", "attn_out"),
                ("mlp.fc0", "ffn_up"),
                ("mlp.fc1", "ffn_down"),
            ],
        )?;
        if inventory.contains(&format!("{source}.attn_qkv.weight")) {
            bind_required_linear(
                inventory,
                bindings,
                &format!("{native}.wqkv"),
                &format!("{source}.attn_qkv"),
            )?;
        } else {
            bind_required_linears(
                inventory,
                bindings,
                &native,
                &source,
                &[("wq", "attn_q"), ("wk", "attn_k"), ("wv", "attn_v")],
            )?;
        }
    }
    Ok(())
}

fn bind_patch_merger_projector(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
    root: &str,
    is_k25: bool,
) -> Result<()> {
    let pairs: &[(&str, &str)] = if is_k25 {
        &[
            ("pre_norm", "mm.input_norm"),
            ("proj.0", "mm.1"),
            ("proj.2", "mm.2"),
        ]
    } else {
        &[
            ("pre_norm", "mm.input_norm"),
            ("linear_1", "mm.1"),
            ("linear_2", "mm.2"),
        ]
    };
    for (target, source) in pairs {
        bind_required_linear(inventory, bindings, &format!("{root}.{target}"), source)?;
    }
    Ok(())
}

fn optional_usize(metadata: &HashMap<String, Value>, key: &str) -> Result<Option<usize>> {
    if !metadata.contains_key(key) {
        return Ok(None);
    }
    map_usize(metadata, key).map(Some)
}

fn optional_f64(metadata: &HashMap<String, Value>, key: &str) -> Result<Option<f64>> {
    let Some(value) = metadata.get(key) else {
        return Ok(None);
    };
    match value {
        Value::F32(v) => Ok(Some(f64::from(*v))),
        Value::F64(v) => Ok(Some(*v)),
        _ => bail!("GGUF metadata `{key}` must be a float"),
    }
}

fn infer_pos_grid(archive: &GgufArchive) -> Result<(usize, usize)> {
    let meta = archive.metadata();
    if let (Some(h), Some(w)) = (
        optional_usize(meta, "vision.pos_emb_height")?,
        optional_usize(meta, "vision.pos_emb_width")?,
    ) {
        return Ok((h, w));
    }
    let pos_info = archive
        .tensors()
        .get("v.position_embd.weight")
        .context("cannot find GGUF tensor `v.position_embd.weight`")?;
    let shape = pos_info.shape();
    match shape {
        [h, w, _c] => Ok((*h, *w)),
        [hw, _c] => {
            let side = (*hw as f64).sqrt().round() as usize;
            if side * side != *hw {
                bail!("non-square flattened `v.position_embd.weight` shape {shape:?}");
            }
            Ok((side, side))
        }
        _ => bail!("unexpected `v.position_embd.weight` shape {shape:?}"),
    }
}

pub fn synthesize_kimi_vl_config(archive: &GgufArchive) -> Result<String> {
    synthesize_config(archive, false)
}

pub fn synthesize_kimi_k25_config(archive: &GgufArchive) -> Result<String> {
    synthesize_config(archive, true)
}

pub fn synthesize_glm5v_config(archive: &GgufArchive) -> Result<String> {
    let meta = archive.metadata();
    let tensor_names: Vec<String> = archive.tensors().keys().cloned().collect();
    let text_config =
        synthesize_normal_config_value(&NormalLoaderType::GlmMoeDsa, meta, &tensor_names)?;
    let vision = synthesize_moonvit_vision_config(archive, true)?;
    let media_pad_id = token_id(meta, GLM5V_IMAGE_TOKEN, GLM5V_FAMILY)
        .ok()
        .and_then(|id| u32::try_from(id).ok())
        .unwrap_or(DEFAULT_GLM5V_IMAGE_ID);
    let config = json!({
        "architectures": ["Glm5vForConditionalGeneration"],
        "model_type": "glm5v",
        "media_placeholder_token_id": media_pad_id,
        "video_placeholder": DEFAULT_GLM5V_VIDEO_PLACEHOLDER,
        "vision_config": vision,
        "text_config": text_config,
    });
    Ok(serde_json::to_string(&config)?)
}

pub fn synthesize_kimi_k3_config(archive: &GgufArchive) -> Result<String> {
    let meta = archive.metadata();
    let tensor_names: Vec<String> = archive.tensors().keys().cloned().collect();
    let text_config =
        synthesize_normal_config_value(&NormalLoaderType::KimiK3, meta, &tensor_names)?;
    let mut vision = synthesize_moonvit_vision_config(archive, true)?;
    // the metadata's epsilon is the projector's; the tower's own norms keep PyTorch's default
    vision.remove("layer_norm_eps");
    let heads = map_usize(meta, "clip.vision.attention.head_count")?;
    let head_dim = map_usize(meta, "clip.vision.attention.head_dim")?;
    vision.insert("qkv_hidden_size".into(), json!(heads * head_dim));
    let is_k31 =
        metadata_string(archive, "general.architecture")? == Some(KIMI_K31_TEXT_ARCHITECTURE);
    let config = json!({
        "architectures": [if is_k31 {
            "KimiK31ForConditionalGeneration"
        } else {
            "KimiK3ForConditionalGeneration"
        }],
        "model_type": if is_k31 { "kimi_k31" } else { "kimi_k3" },
        "media_placeholder_token_id": media_pad_id(meta),
        "vision_config": vision,
        "text_config": text_config,
    });
    Ok(serde_json::to_string(&config)?)
}

fn media_pad_id(meta: &HashMap<String, Value>) -> u32 {
    token_id(meta, MEDIA_PAD_TOKEN, FAMILY)
        .ok()
        .and_then(|id| u32::try_from(id).ok())
        .unwrap_or(DEFAULT_MEDIA_PAD_ID)
}

fn synthesize_moonvit_vision_config(
    archive: &GgufArchive,
    is_k25: bool,
) -> Result<serde_json::Map<String, serde_json::Value>> {
    let meta = archive.metadata();
    let hidden_size = map_usize(meta, "clip.vision.embedding_length")?;
    let intermediate_size = map_usize(meta, "clip.vision.feed_forward_length")?;
    let num_hidden_layers = map_usize(meta, "clip.vision.block_count")?;
    let num_attention_heads = map_usize(meta, "clip.vision.attention.head_count")?;
    let patch_size = map_usize(meta, "clip.vision.patch_size")?;
    let merge =
        optional_usize(meta, "clip.vision.projector.scale_factor")?.unwrap_or(DEFAULT_MERGE_SCALE);
    let ln_eps = optional_f64(meta, "clip.vision.attention.layer_norm_epsilon")?
        .unwrap_or(DEFAULT_LAYER_NORM_EPS);
    let (pos_h, pos_w) = infer_pos_grid(archive)?;

    let mut vision = serde_json::Map::new();
    vision.insert("patch_size".into(), json!(patch_size));
    vision.insert("hidden_size".into(), json!(hidden_size));
    vision.insert("intermediate_size".into(), json!(intermediate_size));
    vision.insert("num_hidden_layers".into(), json!(num_hidden_layers));
    vision.insert("num_attention_heads".into(), json!(num_attention_heads));
    vision.insert("init_pos_emb_height".into(), json!(pos_h));
    vision.insert("init_pos_emb_width".into(), json!(pos_w));
    vision.insert("merge_kernel_size".into(), json!([merge, merge]));
    vision.insert("layer_norm_eps".into(), json!(ln_eps));

    if is_k25 {
        let pos_t = optional_usize(meta, "vision.pos_emb_time")?.unwrap_or(DEFAULT_POS_EMB_TIME);
        vision.insert("init_pos_emb_time".into(), json!(pos_t));
        vision.insert("projector_ln_eps".into(), json!(ln_eps));
        // llama.cpp's KimiK25 converter permutes Q/K in `attn_qkv` to split-axis adjacent RoPE.
        vision.insert("vision_rope_layout".into(), json!("split_axis_adjacent"));
    }
    Ok(vision)
}

fn synthesize_config(archive: &GgufArchive, is_k25: bool) -> Result<String> {
    let meta = archive.metadata();
    let tensor_names: Vec<String> = archive.tensors().keys().cloned().collect();
    let text_config =
        synthesize_normal_config_value(&NormalLoaderType::DeepSeekV3, meta, &tensor_names)?;
    let vision = synthesize_moonvit_vision_config(archive, is_k25)?;
    let (arch, model_type) = if is_k25 {
        ("KimiK25ForConditionalGeneration", "kimi_k25")
    } else {
        ("KimiVLForConditionalGeneration", "kimi_vl")
    };
    let config = json!({
        "architectures": [arch],
        "model_type": model_type,
        "media_placeholder_token_id": media_pad_id(meta),
        "vision_config": vision,
        "text_config": text_config,
    });
    Ok(serde_json::to_string(&config)?)
}

/// Stamps `vision_config.vision_rope_layout = "split_axis_adjacent"` when loading a `kimik25` or `kimik3`
/// mmproj GGUF alongside an external HF `config.json`, since llama.cpp permutes Q/K in `attn_qkv`.
pub fn normalize_moonvit3d_config(
    loader_type: &MultimodalLoaderType,
    config: &str,
) -> Result<String> {
    if !matches!(
        loader_type,
        MultimodalLoaderType::KimiK25
            | MultimodalLoaderType::KimiK3Vl
            | MultimodalLoaderType::Glm5v
    ) {
        return Ok(config.to_string());
    }
    let mut value: serde_json::Value = serde_json::from_str(config)?;
    if let Some(vision) = value
        .get_mut("vision_config")
        .and_then(serde_json::Value::as_object_mut)
    {
        vision.insert("vision_rope_layout".into(), json!("split_axis_adjacent"));
    }
    Ok(serde_json::to_string(&value)?)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use inference_quant::GgufTensorBinding;

    use super::*;
    use crate::multimodal_binding_utils::binding_sources;

    #[test]
    fn binds_kimivl_split_qkv_and_kimik25_fused_qkv_inventories() {
        let mut vl_tensors = vec![
            ("v.patch_embd.weight", vec![16, 3, 2, 2]),
            ("v.patch_embd.bias", vec![16]),
            ("v.position_embd.weight", vec![16, 16]),
            ("v.post_ln.weight", vec![16]),
            ("v.post_ln.bias", vec![16]),
            ("v.blk.0.ln1.weight", vec![16]),
            ("v.blk.0.ln1.bias", vec![16]),
            ("v.blk.0.ln2.weight", vec![16]),
            ("v.blk.0.ln2.bias", vec![16]),
            ("v.blk.0.attn_q.weight", vec![16, 16]),
            ("v.blk.0.attn_q.bias", vec![16]),
            ("v.blk.0.attn_k.weight", vec![16, 16]),
            ("v.blk.0.attn_k.bias", vec![16]),
            ("v.blk.0.attn_v.weight", vec![16, 16]),
            ("v.blk.0.attn_v.bias", vec![16]),
            ("v.blk.0.attn_out.weight", vec![16, 16]),
            ("v.blk.0.attn_out.bias", vec![16]),
            ("v.blk.0.ffn_up.weight", vec![32, 16]),
            ("v.blk.0.ffn_up.bias", vec![32]),
            ("v.blk.0.ffn_down.weight", vec![16, 32]),
            ("v.blk.0.ffn_down.bias", vec![16]),
            ("mm.input_norm.weight", vec![16]),
            ("mm.input_norm.bias", vec![16]),
            ("mm.1.weight", vec![64, 64]),
            ("mm.1.bias", vec![64]),
            ("mm.2.weight", vec![32, 64]),
            ("mm.2.bias", vec![32]),
        ];
        let inv = TensorInventory::new(vl_tensors.iter().map(|(n, s)| (*n, s.as_slice())));
        let mut bindings = GgufBindingMap::new();
        bind_moonvit_vision(&inv, &mut bindings, "vision_tower", false).unwrap();
        bind_patch_merger_projector(&inv, &mut bindings, "multi_modal_projector", false).unwrap();
        let expected: BTreeSet<String> = vl_tensors.iter().map(|(n, _)| (*n).to_string()).collect();
        assert_eq!(binding_sources(&bindings), expected);
        assert_eq!(
            bindings.get("multi_modal_projector.linear_1.weight"),
            Some(&GgufTensorBinding::tensor("mm.1.weight"))
        );

        // Kimi-K2.5 fused attn_qkv + mm_projector.proj.{0,2}
        vl_tensors.retain(|(n, _)| {
            !n.contains(".attn_q.") && !n.contains(".attn_k.") && !n.contains(".attn_v.")
        });
        vl_tensors.push(("v.blk.0.attn_qkv.weight", vec![48, 16]));
        vl_tensors.push(("v.blk.0.attn_qkv.bias", vec![48]));
        let inv_k25 = TensorInventory::new(vl_tensors.iter().map(|(n, s)| (*n, s.as_slice())));
        let mut bindings_k25 = GgufBindingMap::new();
        bind_moonvit_vision(&inv_k25, &mut bindings_k25, "vision_tower", true).unwrap();
        bind_patch_merger_projector(&inv_k25, &mut bindings_k25, "mm_projector", true).unwrap();
        let expected_k25: BTreeSet<String> =
            vl_tensors.iter().map(|(n, _)| (*n).to_string()).collect();
        assert_eq!(binding_sources(&bindings_k25), expected_k25);
        assert_eq!(
            bindings_k25.get("vision_tower.encoder.blocks.0.wqkv.weight"),
            Some(&GgufTensorBinding::tensor("v.blk.0.attn_qkv.weight"))
        );
        assert_eq!(
            bindings_k25.get("mm_projector.proj.0.weight"),
            Some(&GgufTensorBinding::tensor("mm.1.weight"))
        );
    }
}

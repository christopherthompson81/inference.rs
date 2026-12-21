//! Native GGUF bindings and config synthesis for GLM-5.3-Flash (`glm5-next` + `glm5v` mmproj)
//! and shared GLM-4V/5V vision tower bindings (`glm4v` / `glm5v`).

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};
use inference_tensor::quantized::gguf_file::Value;
use serde_json::json;

use super::multimodal_binding_utils::{
    TensorInventory, bind, bind_required, bind_required_linear, map_usize, validate_architecture,
    validate_projector,
};
use super::normal_bindings::build_normal_bindings;
use super::normal_config::synthesize_normal_config_value;
use super::normal_registry::CanonicalGgufArchitecture;
use super::whisper_audio_bindings::token_id;

const FAMILY: &str = "GLM-5.3-Flash";
const DEFAULT_MERGE_SIZE: usize = 2;
const DEFAULT_RMS_NORM_EPS: f64 = 1e-5;
const DEFAULT_IMAGE_TOKEN_ID: u32 = 154_854;
const DEFAULT_IMAGE_START_ID: u32 = 154_830;
const DEFAULT_IMAGE_END_ID: u32 = 154_831;
const DEFAULT_VIDEO_START_ID: u32 = 154_832;
const DEFAULT_VIDEO_END_ID: u32 = 154_833;

pub const GLM5_NEXT_TEXT_ARCHITECTURE: &str = "glm5-next";
pub const GLM4_TEXT_ARCHITECTURE: &str = "glm4";
pub const GLM4_MOE_TEXT_ARCHITECTURE: &str = "glm4moe";
pub const GLM5V_PROJECTOR: &str = "glm5v";
pub const GLM4V_PROJECTOR: &str = "glm4v";

pub fn build_glm5_next_vl_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, GLM5_NEXT_TEXT_ARCHITECTURE)?;
    validate_projector(archive, GLM5V_PROJECTOR)?;
    let mut bindings = build_normal_bindings(
        archive,
        &NormalLoaderType::Glm5Next,
        CanonicalGgufArchitecture::Glm5Next,
    )?;
    let inventory = TensorInventory::from_archive(archive);
    bind_glm4v_vision(&inventory, &mut bindings, "model.visual")?;
    Ok(bindings)
}

pub fn build_glm4v_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, GLM4_TEXT_ARCHITECTURE)?;
    validate_projector(archive, GLM4V_PROJECTOR)?;
    let mut bindings = build_normal_bindings(
        archive,
        &NormalLoaderType::GLM4,
        CanonicalGgufArchitecture::Glm4,
    )?;
    let inventory = TensorInventory::from_archive(archive);
    bind_glm4v_vision(&inventory, &mut bindings, "model.visual")?;
    Ok(bindings)
}

pub fn build_glm4v_moe_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, GLM4_MOE_TEXT_ARCHITECTURE)?;
    validate_projector(archive, GLM4V_PROJECTOR)?;
    let mut bindings = build_normal_bindings(
        archive,
        &NormalLoaderType::GLM4Moe,
        CanonicalGgufArchitecture::Glm4Moe,
    )?;
    let inventory = TensorInventory::from_archive(archive);
    bind_glm4v_vision(&inventory, &mut bindings, "model.visual")?;
    Ok(bindings)
}

/// Binds llama.cpp's `glm4v` / `glm5v` mmproj tensors onto `Glm4vVisionModel` names under `root`.
pub(super) fn bind_glm4v_vision(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
    root: &str,
) -> Result<()> {
    let first = "v.patch_embd.weight";
    let second = "v.patch_embd.weight.1";
    let shape = inventory.shape(first)?;
    let patch_binding = if inventory.contains(second) {
        if inventory.shape(second)? != shape {
            bail!("{FAMILY} vision temporal patch tensors have different shapes");
        }
        GgufTensorBinding::stack(
            vec![
                GgufTensorBinding::tensor(first),
                GgufTensorBinding::tensor(second),
            ],
            2,
        )
    } else if shape.len() == 5 {
        GgufTensorBinding::tensor(first)
    } else {
        bail!("{FAMILY} vision patch tensor `{second}` is missing for 4D `{first}`");
    };
    bindings.insert(format!("{root}.patch_embed.proj.weight"), patch_binding);
    bind_required(
        inventory,
        bindings,
        format!("{root}.patch_embed.proj.bias"),
        "v.patch_embd.bias",
    )?;

    bind(
        inventory,
        bindings,
        format!("{root}.post_conv_layernorm.weight"),
        "v.norm_embd.weight",
    );
    bind(
        inventory,
        bindings,
        format!("{root}.embeddings.position_embedding.weight"),
        "v.position_embd.weight",
    );

    for layer in inventory.require_layers("v.blk.", FAMILY)? {
        let native = format!("{root}.blocks.{layer}");
        let source = format!("v.blk.{layer}");
        bind_required(
            inventory,
            bindings,
            format!("{native}.norm1.weight"),
            format!("{source}.ln1.weight"),
        )?;
        bind_required(
            inventory,
            bindings,
            format!("{native}.norm2.weight"),
            format!("{source}.ln2.weight"),
        )?;
        bind_qkv(inventory, bindings, &native, &source)?;
        bind(
            inventory,
            bindings,
            format!("{native}.attn.q_norm.weight"),
            format!("{source}.attn_q_norm.weight"),
        );
        bind(
            inventory,
            bindings,
            format!("{native}.attn.k_norm.weight"),
            format!("{source}.attn_k_norm.weight"),
        );
        bind_required_linear(
            inventory,
            bindings,
            &format!("{native}.attn.proj"),
            &format!("{source}.attn_out"),
        )?;
        for (target, role) in [
            ("mlp.gate_proj", "ffn_gate"),
            ("mlp.up_proj", "ffn_up"),
            ("mlp.down_proj", "ffn_down"),
        ] {
            bind_required_linear(
                inventory,
                bindings,
                &format!("{native}.{target}"),
                &format!("{source}.{role}"),
            )?;
        }
    }

    bind_required(
        inventory,
        bindings,
        format!("{root}.post_layernorm.weight"),
        "v.post_ln.weight",
    )?;
    bind_required_linear(
        inventory,
        bindings,
        &format!("{root}.downsample"),
        "mm.patch_merger",
    )?;
    bind_required_linear(
        inventory,
        bindings,
        &format!("{root}.merger.proj"),
        "mm.model.fc",
    )?;
    bind_required_linear(
        inventory,
        bindings,
        &format!("{root}.merger.post_projection_norm"),
        "mm.post_norm",
    )?;
    for (target, role) in [
        ("merger.gate_proj", "mm.gate"),
        ("merger.up_proj", "mm.up"),
        ("merger.down_proj", "mm.down"),
    ] {
        bind_required_linear(inventory, bindings, &format!("{root}.{target}"), role)?;
    }
    Ok(())
}

fn bind_qkv(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
    native: &str,
    source: &str,
) -> Result<()> {
    let fused_w = format!("{source}.attn_qkv.weight");
    if inventory.contains(&fused_w) {
        bind_required_linear(
            inventory,
            bindings,
            &format!("{native}.attn.qkv"),
            &format!("{source}.attn_qkv"),
        )?;
        return Ok(());
    }
    let w_parts = ["q", "k", "v"]
        .into_iter()
        .map(|p| format!("{source}.attn_{p}.weight"))
        .collect::<Vec<_>>();
    if !w_parts.iter().all(|name| inventory.contains(name)) {
        bail!("{FAMILY} vision block `{source}` is missing fused or split QKV weights");
    }
    bindings.insert(
        format!("{native}.attn.qkv.weight"),
        GgufTensorBinding::concat(
            w_parts.into_iter().map(GgufTensorBinding::tensor).collect(),
            0,
        ),
    );
    let b_parts = ["q", "k", "v"]
        .into_iter()
        .map(|p| format!("{source}.attn_{p}.bias"))
        .collect::<Vec<_>>();
    if b_parts.iter().all(|name| inventory.contains(name)) {
        bindings.insert(
            format!("{native}.attn.qkv.bias"),
            GgufTensorBinding::concat(
                b_parts.into_iter().map(GgufTensorBinding::tensor).collect(),
                0,
            ),
        );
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

fn resolve_token(meta: &HashMap<String, Value>, token: &str, default: u32) -> u32 {
    token_id(meta, token, FAMILY)
        .ok()
        .and_then(|id| u32::try_from(id).ok())
        .unwrap_or(default)
}

fn synthesize_glm4v_vision_json(
    archive: &GgufArchive,
) -> Result<(serde_json::Map<String, serde_json::Value>, bool)> {
    let meta = archive.metadata();
    let hidden_size = map_usize(meta, "clip.vision.embedding_length")?;
    let intermediate_size = map_usize(meta, "clip.vision.feed_forward_length")?;
    let depth = map_usize(meta, "clip.vision.block_count")?;
    let num_heads = map_usize(meta, "clip.vision.attention.head_count")?;
    let patch_size = map_usize(meta, "clip.vision.patch_size")?;
    let merge = optional_usize(meta, "clip.vision.spatial_merge_size")?
        .or(optional_usize(meta, "clip.vision.projector.scale_factor")?)
        .unwrap_or(DEFAULT_MERGE_SIZE);
    let rms_norm_eps = optional_f64(meta, "clip.vision.attention.layer_norm_epsilon")?
        .unwrap_or(DEFAULT_RMS_NORM_EPS);
    let swiglu_limit = optional_f64(meta, "clip.vision.swiglu_clamp")?;

    let patch_shape = archive
        .tensors()
        .get("v.patch_embd.weight")
        .context("cannot find GGUF tensor `v.patch_embd.weight`")?
        .shape();
    let (in_channels, temporal_patch_size) = match patch_shape {
        [_, c, t, _, _] => (*c, *t),
        [_, c, _, _] => (
            *c,
            if archive.tensors().contains_key("v.patch_embd.weight.1") {
                2
            } else {
                1
            },
        ),
        _ => bail!("unexpected `v.patch_embd.weight` shape {patch_shape:?}"),
    };

    let gate_shape = archive
        .tensors()
        .get("mm.gate.weight")
        .context("cannot find GGUF tensor `mm.gate.weight`")?
        .shape();
    let (projection_intermediate_size, out_hidden_size) = match gate_shape {
        [inter, out] => (*inter, *out),
        _ => bail!("unexpected `mm.gate.weight` shape {gate_shape:?}"),
    };
    let mlp_intermediate_size = archive
        .tensors()
        .get("v.blk.0.ffn_gate.weight")
        .and_then(|t| t.shape().first().copied())
        .unwrap_or(intermediate_size);
    let attention_bias = archive.tensors().contains_key("v.blk.0.attn_qkv.bias")
        || archive.tensors().contains_key("v.blk.0.attn_q.bias");
    let attn_proj_bias = archive.tensors().contains_key("v.blk.0.attn_out.bias");
    let mlp_bias = archive.tensors().contains_key("v.blk.0.ffn_gate.bias");
    let pos_emb = archive.tensors().get("v.position_embd.weight");
    let has_pos_emb = pos_emb.is_some();
    let is_glm_ocr = !has_pos_emb && archive.tensors().contains_key("v.blk.0.attn_q_norm.weight");

    let mut vision = serde_json::Map::new();
    vision.insert("depth".into(), json!(depth));
    vision.insert("hidden_size".into(), json!(hidden_size));
    vision.insert("intermediate_size".into(), json!(intermediate_size));
    vision.insert("mlp_intermediate_size".into(), json!(mlp_intermediate_size));
    vision.insert("num_heads".into(), json!(num_heads));
    vision.insert("in_channels".into(), json!(in_channels));
    vision.insert("patch_size".into(), json!(patch_size));
    vision.insert("temporal_patch_size".into(), json!(temporal_patch_size));
    vision.insert("spatial_merge_size".into(), json!(merge));
    vision.insert("out_hidden_size".into(), json!(out_hidden_size));
    vision.insert(
        "projection_intermediate_size".into(),
        json!(projection_intermediate_size),
    );
    vision.insert("rms_norm_eps".into(), json!(rms_norm_eps));
    vision.insert("attention_bias".into(), json!(attention_bias));
    vision.insert("attn_proj_bias".into(), json!(attn_proj_bias));
    vision.insert("mlp_bias".into(), json!(mlp_bias));
    vision.insert("has_position_embedding".into(), json!(has_pos_emb));
    vision.insert("hidden_act".into(), json!("silu"));
    if let Some(pos) = pos_emb {
        let rows = *pos
            .shape()
            .first()
            .context("`v.position_embd.weight` has scalar shape")?;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_precision_loss,
            clippy::cast_sign_loss
        )]
        let side = (rows as f64).sqrt().round() as usize;
        vision.insert("image_size".into(), json!(side * patch_size));
    }
    if let Some(limit) = swiglu_limit {
        vision.insert("swiglu_limit".into(), json!(limit));
    }
    Ok((vision, is_glm_ocr))
}

pub fn synthesize_glm5_next_vl_config(archive: &GgufArchive) -> Result<String> {
    let meta = archive.metadata();
    let tensor_names: Vec<String> = archive.tensors().keys().cloned().collect();
    let text_config =
        synthesize_normal_config_value(&NormalLoaderType::Glm5Next, meta, &tensor_names)?;
    let (mut vision, _) = synthesize_glm4v_vision_json(archive)?;
    // GLM-5.3-Flash keeps vision MLP width in `intermediate_size`.
    vision.remove("mlp_intermediate_size");
    vision.remove("attn_proj_bias");
    vision.remove("mlp_bias");
    vision.remove("has_position_embedding");
    vision.remove("image_size");

    let config = json!({
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next",
        "image_token_id": resolve_token(meta, "<|image|>", DEFAULT_IMAGE_TOKEN_ID),
        "image_start_token_id": resolve_token(meta, "<|begin_of_image|>", DEFAULT_IMAGE_START_ID),
        "image_end_token_id": resolve_token(meta, "<|end_of_image|>", DEFAULT_IMAGE_END_ID),
        "video_start_token_id": resolve_token(meta, "<|begin_of_video|>", DEFAULT_VIDEO_START_ID),
        "video_end_token_id": resolve_token(meta, "<|end_of_video|>", DEFAULT_VIDEO_END_ID),
        "vision_config": vision,
        "text_config": text_config,
    });
    Ok(serde_json::to_string(&config)?)
}

fn glm4v_special_tokens(
    meta: &HashMap<String, Value>,
    is_glm_ocr: bool,
) -> (u32, u32, u32, u32, u32, u32) {
    let (d_img, d_vid, d_is, d_ie, d_vs, d_ve) = if is_glm_ocr {
        (59_280, 59_281, 59_256, 59_257, 59_258, 59_259)
    } else {
        (151_343, 151_344, 151_339, 151_340, 151_341, 151_342)
    };
    (
        resolve_token(meta, "<|image|>", d_img),
        resolve_token(meta, "<|video|>", d_vid),
        resolve_token(meta, "<|begin_of_image|>", d_is),
        resolve_token(meta, "<|end_of_image|>", d_ie),
        resolve_token(meta, "<|begin_of_video|>", d_vs),
        resolve_token(meta, "<|end_of_video|>", d_ve),
    )
}

pub fn synthesize_glm4v_config(archive: &GgufArchive) -> Result<String> {
    let meta = archive.metadata();
    let tensor_names: Vec<String> = archive.tensors().keys().cloned().collect();
    let text_config = synthesize_normal_config_value(&NormalLoaderType::GLM4, meta, &tensor_names)?;
    let (vision, is_glm_ocr) = synthesize_glm4v_vision_json(archive)?;
    let (arch, model_type) = if is_glm_ocr {
        ("GlmOcrForConditionalGeneration", "glm_ocr")
    } else {
        ("Glm4vForConditionalGeneration", "glm4v")
    };
    let (img, vid, is, ie, vs, ve) = glm4v_special_tokens(meta, is_glm_ocr);
    let config = json!({
        "architectures": [arch],
        "model_type": model_type,
        "image_token_id": img,
        "video_token_id": vid,
        "image_start_token_id": is,
        "image_end_token_id": ie,
        "video_start_token_id": vs,
        "video_end_token_id": ve,
        "vision_config": vision,
        "text_config": text_config,
    });
    Ok(serde_json::to_string(&config)?)
}

pub fn synthesize_glm4v_moe_config(archive: &GgufArchive) -> Result<String> {
    let meta = archive.metadata();
    let tensor_names: Vec<String> = archive.tensors().keys().cloned().collect();
    let text_config =
        synthesize_normal_config_value(&NormalLoaderType::GLM4Moe, meta, &tensor_names)?;
    let (vision, _) = synthesize_glm4v_vision_json(archive)?;
    let (img, vid, is, ie, vs, ve) = glm4v_special_tokens(meta, false);
    let config = json!({
        "architectures": ["Glm4vMoeForConditionalGeneration"],
        "model_type": "glm4v_moe",
        "image_token_id": img,
        "video_token_id": vid,
        "image_start_token_id": is,
        "image_end_token_id": ie,
        "video_start_token_id": vs,
        "video_end_token_id": ve,
        "vision_config": vision,
        "text_config": text_config,
    });
    Ok(serde_json::to_string(&config)?)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::multimodal_binding_utils::binding_sources;

    #[test]
    fn binds_glm5v_and_glm4v_vision_inventories_exhaustively() {
        let mut glm5v = vec![
            ("v.patch_embd.weight", vec![16, 3, 2, 2]),
            ("v.patch_embd.weight.1", vec![16, 3, 2, 2]),
            ("v.patch_embd.bias", vec![16]),
            ("v.blk.0.ln1.weight", vec![16]),
            ("v.blk.0.ln2.weight", vec![16]),
            ("v.blk.0.attn_qkv.weight", vec![48, 16]),
            ("v.blk.0.attn_qkv.bias", vec![48]),
            ("v.blk.0.attn_q_norm.weight", vec![8]),
            ("v.blk.0.attn_k_norm.weight", vec![8]),
            ("v.blk.0.attn_out.weight", vec![16, 16]),
            ("v.blk.0.attn_out.bias", vec![16]),
            ("v.blk.0.ffn_gate.weight", vec![32, 16]),
            ("v.blk.0.ffn_gate.bias", vec![32]),
            ("v.blk.0.ffn_up.weight", vec![32, 16]),
            ("v.blk.0.ffn_up.bias", vec![32]),
            ("v.blk.0.ffn_down.weight", vec![16, 32]),
            ("v.blk.0.ffn_down.bias", vec![16]),
            ("v.post_ln.weight", vec![16]),
            ("mm.patch_merger.weight", vec![24, 16, 2, 2]),
            ("mm.patch_merger.bias", vec![24]),
            ("mm.model.fc.weight", vec![24, 24]),
            ("mm.post_norm.weight", vec![24]),
            ("mm.post_norm.bias", vec![24]),
            ("mm.gate.weight", vec![32, 24]),
            ("mm.up.weight", vec![32, 24]),
            ("mm.down.weight", vec![24, 32]),
        ];
        let inv5 = TensorInventory::new(glm5v.iter().map(|(n, s)| (*n, s.as_slice())));
        let mut b5 = GgufBindingMap::new();
        bind_glm4v_vision(&inv5, &mut b5, "model.visual").unwrap();
        let expected5: BTreeSet<String> = glm5v.iter().map(|(n, _)| (*n).to_string()).collect();
        assert_eq!(binding_sources(&b5), expected5);

        glm5v.retain(|(n, _)| !n.contains("attn_q_norm") && !n.contains("attn_k_norm"));
        glm5v.push(("v.norm_embd.weight", vec![16]));
        glm5v.push(("v.position_embd.weight", vec![16, 16]));
        let inv4 = TensorInventory::new(glm5v.iter().map(|(n, s)| (*n, s.as_slice())));
        let mut b4 = GgufBindingMap::new();
        bind_glm4v_vision(&inv4, &mut b4, "visual").unwrap();
        let expected4: BTreeSet<String> = glm5v.iter().map(|(n, _)| (*n).to_string()).collect();
        assert_eq!(binding_sources(&b4), expected4);
        assert!(b4.get("visual.post_conv_layernorm.weight").is_some());
        assert!(
            b4.get("visual.embeddings.position_embedding.weight")
                .is_some()
        );
    }

    fn write_test_archive(
        meta: Vec<(String, Value)>,
        tensors: Vec<(&str, Vec<usize>)>,
    ) -> Result<(tempfile::TempDir, GgufArchive)> {
        use inference_tensor::quantized::{GgmlDType, QTensor, gguf_file};
        use inference_tensor::{Device, Tensor};

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.gguf");
        let qtensors: Vec<(String, QTensor)> = tensors
            .into_iter()
            .map(|(name, shape)| {
                let t = Tensor::zeros(shape, inference_tensor::DType::F32, &Device::Cpu).unwrap();
                (
                    name.to_string(),
                    QTensor::quantize(&t, GgmlDType::F32).unwrap(),
                )
            })
            .collect();
        let meta_refs: Vec<(&str, &Value)> = meta.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let t_refs: Vec<(&str, &QTensor)> = qtensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
        let mut f = std::fs::File::create(&path)?;
        gguf_file::write(&mut f, &meta_refs, &t_refs)?;
        let archive = GgufArchive::open([path])?;
        Ok((dir, archive))
    }

    #[test]
    fn synthesizes_glm4v_glm_ocr_and_glm4v_moe_configs() -> Result<()> {
        let base_meta = |arch: &str, extra: Vec<(&str, Value)>| -> Vec<(String, Value)> {
            let mut m = vec![
                (
                    "general.architecture".to_string(),
                    Value::String(arch.into()),
                ),
                (
                    "clip.projector_type".to_string(),
                    Value::String("glm4v".into()),
                ),
                ("clip.vision.embedding_length".to_string(), Value::U32(16)),
                (
                    "clip.vision.feed_forward_length".to_string(),
                    Value::U32(64),
                ),
                ("clip.vision.block_count".to_string(), Value::U32(1)),
                (
                    "clip.vision.attention.head_count".to_string(),
                    Value::U32(2),
                ),
                ("clip.vision.patch_size".to_string(), Value::U32(4)),
                (format!("{arch}.block_count"), Value::U32(1)),
                (format!("{arch}.context_length"), Value::U32(64)),
                (format!("{arch}.embedding_length"), Value::U32(32)),
                (format!("{arch}.vocab_size"), Value::U32(32)),
                (format!("{arch}.feed_forward_length"), Value::U32(48)),
                (format!("{arch}.attention.head_count"), Value::U32(2)),
                (format!("{arch}.attention.head_count_kv"), Value::U32(1)),
                (
                    format!("{arch}.attention.layer_norm_rms_epsilon"),
                    Value::F32(1e-5),
                ),
                (format!("{arch}.rope.freq_base"), Value::F32(10_000.0)),
                (format!("{arch}.rope.dimension_count"), Value::U32(8)),
                (
                    format!("{arch}.rope.dimension_sections"),
                    Value::Array(vec![
                        Value::I32(1),
                        Value::I32(1),
                        Value::I32(2),
                        Value::I32(0),
                    ]),
                ),
            ];
            m.extend(extra.into_iter().map(|(k, v)| (k.to_string(), v)));
            m
        };
        let common_vis = vec![
            ("token_embd.weight", vec![32, 32]),
            ("output.weight", vec![32, 32]),
            ("v.patch_embd.weight", vec![16, 3, 4, 4]),
            ("v.patch_embd.weight.1", vec![16, 3, 4, 4]),
            ("v.patch_embd.bias", vec![16]),
            ("v.blk.0.ffn_gate.weight", vec![32, 16]),
            ("mm.gate.weight", vec![64, 32]),
        ];

        // GLM-4V
        let mut t4 = common_vis.clone();
        t4.push(("v.position_embd.weight", vec![16, 16]));
        t4.push(("blk.0.attn_q.bias", vec![32]));
        let (_d4, a4) = write_test_archive(base_meta("glm4", vec![]), t4)?;
        let c4: serde_json::Value = serde_json::from_str(&synthesize_glm4v_config(&a4)?)?;
        assert_eq!(c4["architectures"][0], "Glm4vForConditionalGeneration");
        assert_eq!(c4["vision_config"]["mlp_intermediate_size"], 32);
        assert_eq!(c4["vision_config"]["projection_intermediate_size"], 64);
        assert_eq!(c4["vision_config"]["has_position_embedding"], true);
        assert_eq!(c4["vision_config"]["image_size"], 16);
        assert_eq!(
            c4["text_config"]["rope_parameters"]["mrope_section"],
            json!([1, 1, 2])
        );
        assert_eq!(c4["text_config"]["attention_bias"], true);

        // GLM-OCR (no pos emb, QK-norm, biases, nextn=1)
        let mut t_ocr = common_vis.clone();
        t_ocr.push(("v.blk.0.attn_q_norm.weight", vec![8]));
        t_ocr.push(("v.blk.0.attn_qkv.bias", vec![48]));
        t_ocr.push(("v.blk.0.attn_out.bias", vec![16]));
        t_ocr.push(("v.blk.0.ffn_gate.bias", vec![32]));
        let mut m_ocr = base_meta("glm4", vec![("glm4.nextn_predict_layers", Value::U32(1))]);
        for (k, v) in &mut m_ocr {
            if *k == "glm4.block_count" {
                *v = Value::U32(2);
            }
        }
        let (_do, ao) = write_test_archive(m_ocr, t_ocr)?;
        let co: serde_json::Value = serde_json::from_str(&synthesize_glm4v_config(&ao)?)?;
        assert_eq!(co["architectures"][0], "GlmOcrForConditionalGeneration");
        assert_eq!(co["model_type"], "glm_ocr");
        assert_eq!(co["vision_config"]["has_position_embedding"], false);
        assert_eq!(co["vision_config"]["attention_bias"], true);
        assert_eq!(co["vision_config"]["attn_proj_bias"], true);
        assert_eq!(co["vision_config"]["mlp_bias"], true);
        assert_eq!(co["text_config"]["num_hidden_layers"], 1);
        assert_eq!(co["text_config"]["num_nextn_predict_layers"], 1);

        // GLM-4.5V MoE
        let mut t_moe = common_vis;
        t_moe.push(("v.position_embd.weight", vec![16, 16]));
        t_moe.push(("blk.0.attn_q.bias", vec![32]));
        t_moe.push(("blk.0.ffn_gate_inp.weight", vec![4, 32]));
        t_moe.push(("blk.0.ffn_gate_exps.weight", vec![4, 16, 32]));
        t_moe.push(("blk.0.ffn_up_exps.weight", vec![4, 16, 32]));
        t_moe.push(("blk.0.ffn_down_exps.weight", vec![4, 32, 16]));
        let m_moe = base_meta(
            "glm4moe",
            vec![
                ("glm4moe.expert_count", Value::U32(4)),
                ("glm4moe.expert_used_count", Value::U32(2)),
                ("glm4moe.expert_feed_forward_length", Value::U32(16)),
                ("glm4moe.expert_shared_count", Value::U32(1)),
                ("glm4moe.leading_dense_block_count", Value::U32(1)),
            ],
        );
        let (_dm, am) = write_test_archive(m_moe, t_moe)?;
        let cm: serde_json::Value = serde_json::from_str(&synthesize_glm4v_moe_config(&am)?)?;
        assert_eq!(cm["architectures"][0], "Glm4vMoeForConditionalGeneration");
        assert_eq!(cm["model_type"], "glm4v_moe");
        assert_eq!(
            cm["text_config"]["rope_parameters"]["mrope_section"],
            json!([1, 1, 2])
        );
        Ok(())
    }
}

//! GLM-4.xV, GLM-OCR and GLM-5.x-Flash mmproj specs, one tower under two projector names.

use anyhow::{Context, Result};
use inference_tensor::quantized::gguf_file::Value;

use super::{
    Checkpoint, MmprojSpec, MmprojTensor, Role, Source, VisionHeader, opt_f64, opt_usize,
    preproc_f32_array, push_linears, push_vision_header, qwen::push_conv3d_patch_split, req_usize,
    require_all_written, text_hidden_size,
};

const FAMILY: &str = "GLM-4V";
const TOWER: &str = "model.visual";
// what llama.cpp takes for a tower with no position table
const DEFAULT_IMAGE_SIZE: usize = 336;
const DEFAULT_NORM_EPS: f64 = 1e-5;
const DEFAULT_MERGE: usize = 2;
const DEFAULT_PATCH: usize = 14;

pub fn glm4v_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    tower_spec(checkpoint, "glm4v")
}

/// The same tower with its merge size, its clamp and the processor's token budget as pixels.
pub fn glm5_next_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let mut spec = tower_spec(checkpoint, "glm5v")?;
    let vision = &checkpoint.config["vision_config"];
    let merge = opt_usize(vision, &["spatial_merge_size"]).unwrap_or(DEFAULT_MERGE);
    spec.metadata.push((
        "clip.vision.spatial_merge_size".into(),
        Value::U32(merge as u32),
    ));
    if let Some(limit) = opt_f64(vision, &["swiglu_limit"]) {
        spec.metadata
            .push(("clip.vision.swiglu_clamp".into(), Value::F32(limit as f32)));
    }
    if let Some(processor) = &checkpoint.preprocessor {
        let patch = opt_usize(processor, &["patch_size"]).unwrap_or(DEFAULT_PATCH);
        let merge = opt_usize(processor, &["merge_size"]).unwrap_or(DEFAULT_MERGE);
        for (key, tokens) in [
            ("clip.vision.image_min_pixels", "min_image_tokens"),
            ("clip.vision.image_max_pixels", "max_image_tokens"),
        ] {
            if let Some(tokens) = opt_usize(processor, &[tokens]) {
                let pixels = tokens * (patch * merge).pow(2);
                spec.metadata.push((key.into(), Value::U32(pixels as u32)));
            }
        }
    }
    Ok(spec)
}

fn tower_spec(checkpoint: &Checkpoint, projector: &str) -> Result<MmprojSpec> {
    let vision = checkpoint
        .config
        .get("vision_config")
        .context("GLM-4V config has no `vision_config`")?;
    let patch = req_usize(vision, &["patch_size"], FAMILY)?;
    let layers = req_usize(vision, &["depth"], FAMILY)?;
    let mut spec = MmprojSpec::default();
    push_vision_header(
        &mut spec.metadata,
        &VisionHeader {
            projection_dim: text_hidden_size(&checkpoint.config, FAMILY)?,
            image_size: opt_usize(vision, &["image_size"]).unwrap_or(DEFAULT_IMAGE_SIZE),
            patch_size: patch,
            embedding_length: req_usize(vision, &["hidden_size"], FAMILY)?,
            feed_forward_length: req_usize(vision, &["intermediate_size"], FAMILY)?,
            block_count: layers,
            head_count: req_usize(vision, &["num_heads"], FAMILY)?,
            image_mean: preproc_f32_array(checkpoint, "image_mean", FAMILY)?,
            image_std: preproc_f32_array(checkpoint, "image_std", FAMILY)?,
        },
    );
    spec.metadata.push((
        "clip.projector_type".into(),
        Value::String(projector.into()),
    ));
    match vision["hidden_act"].as_str() {
        Some("gelu") => spec
            .metadata
            .push(("clip.use_gelu".into(), Value::Bool(true))),
        Some("silu") => spec
            .metadata
            .push(("clip.use_silu".into(), Value::Bool(true))),
        _ => {}
    }
    let eps = opt_f64(vision, &["rms_norm_eps"]).unwrap_or(DEFAULT_NORM_EPS);
    spec.metadata.push((
        "clip.vision.attention.layer_norm_epsilon".into(),
        Value::F32(eps as f32),
    ));

    push_conv3d_patch_split(
        checkpoint,
        &mut spec.tensors,
        &format!("{TOWER}.patch_embed.proj.weight"),
        Some(&format!("{TOWER}.patch_embed.proj.bias")),
        FAMILY,
    )?;
    for (name, source) in [
        ("v.norm_embd.weight", "post_conv_layernorm.weight"),
        (
            "v.position_embd.weight",
            "embeddings.position_embedding.weight",
        ),
    ] {
        let source = format!("{TOWER}.{source}");
        if checkpoint.contains(&source) {
            spec.tensors
                .push(MmprojTensor::new(name, Source::tensor(source), Role::Float));
        }
    }
    for layer in 0..layers {
        let theirs = format!("v.blk.{layer}");
        let ours = format!("{TOWER}.blocks.{layer}");
        let mut names = vec![
            ("ln1", "norm1", Role::Float),
            ("ln2", "norm2", Role::Float),
            ("attn_qkv", "attn.qkv", Role::Matrix),
            ("attn_out", "attn.proj", Role::Matrix),
            ("ffn_gate", "mlp.gate_proj", Role::Matrix),
            ("ffn_up", "mlp.up_proj", Role::Matrix),
            ("ffn_down", "mlp.down_proj", Role::Matrix),
        ];
        if checkpoint.contains(&format!("{ours}.attn.q_norm.weight")) {
            names.extend([
                ("attn_q_norm", "attn.q_norm", Role::Float),
                ("attn_k_norm", "attn.k_norm", Role::Float),
            ]);
        }
        push_linears(checkpoint, &mut spec.tensors, (&theirs, &ours), &names);
    }
    push_linears(
        checkpoint,
        &mut spec.tensors,
        ("v", TOWER),
        &[("post_ln", "post_layernorm", Role::Float)],
    );
    push_linears(
        checkpoint,
        &mut spec.tensors,
        ("mm", TOWER),
        &[
            ("patch_merger", "downsample", Role::PatchConv),
            ("model.fc", "merger.proj", Role::Matrix),
            ("post_norm", "merger.post_projection_norm", Role::Float),
            ("gate", "merger.gate_proj", Role::Matrix),
            ("up", "merger.up_proj", Role::Matrix),
            ("down", "merger.down_proj", Role::Matrix),
        ],
    );
    require_all_written(checkpoint, &spec, &[TOWER])?;
    Ok(spec)
}

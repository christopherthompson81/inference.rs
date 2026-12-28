//! MoonViT mmproj specs: Kimi-VL, and MoonViT3d in Kimi K2.5, GLM-5V and Kimi K3.

use anyhow::{Context, Result, bail};
use inference_tensor::quantized::gguf_file::Value;
use serde_json::Value as Json;

use super::{
    Checkpoint, MmprojSpec, MmprojTensor, Role, Source, VisionHeader, opt_f64, opt_usize,
    preproc_f32_array, push_linear, push_linears, push_vision_header, req_usize,
    require_all_written, text_hidden_size,
};

const FAMILY: &str = "MoonViT";
const TOWER: &str = "vision_tower";
const POSITIONS: &str = "vision_tower.patch_embed.pos_emb.weight";
const DEFAULT_POSITIONS_PER_SIDE: usize = 64;
const DEFAULT_POSITION_FRAMES: usize = 4;
const DEFAULT_PATCH: usize = 14;
const DEFAULT_MERGE: usize = 2;
const DEFAULT_NORM_EPS: f64 = 1e-5;
const DEFAULT_PATCH_LIMIT: usize = 16_384;
const MIN_PATCHES: usize = 8;

fn vision_config(checkpoint: &Checkpoint) -> Result<&Json> {
    checkpoint
        .config
        .get("vision_config")
        .context("MoonViT config has no `vision_config`")
}

/// The header and the tensors every MoonViT has but its qkv; the number of layers.
fn push_tower(
    checkpoint: &Checkpoint,
    spec: &mut MmprojSpec,
    positions_per_side: usize,
) -> Result<usize> {
    let vision = vision_config(checkpoint)?;
    let patch = opt_usize(vision, &["patch_size"]).unwrap_or(DEFAULT_PATCH);
    let layers = req_usize(
        vision,
        &["num_hidden_layers", "vt_num_hidden_layers"],
        FAMILY,
    )?;
    push_vision_header(
        &mut spec.metadata,
        &VisionHeader {
            projection_dim: text_hidden_size(&checkpoint.config, FAMILY)?,
            image_size: positions_per_side * patch,
            patch_size: patch,
            embedding_length: req_usize(vision, &["hidden_size", "vt_hidden_size"], FAMILY)?,
            feed_forward_length: req_usize(
                vision,
                &["intermediate_size", "vt_intermediate_size"],
                FAMILY,
            )?,
            block_count: layers,
            head_count: heads(vision)?,
            image_mean: preproc_f32_array(checkpoint, "image_mean", FAMILY)?,
            image_std: preproc_f32_array(checkpoint, "image_std", FAMILY)?,
        },
    );
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "v.patch_embd",
        &format!("{TOWER}.patch_embed.proj"),
        Role::PatchConv,
    );
    for layer in 0..layers {
        push_linears(
            checkpoint,
            &mut spec.tensors,
            (
                &format!("v.blk.{layer}"),
                &format!("{TOWER}.encoder.blocks.{layer}"),
            ),
            &[
                ("ln1", "norm0", Role::Float),
                ("ln2", "norm1", Role::Float),
                ("attn_out", "wo", Role::Matrix),
                ("ffn_up", "mlp.fc0", Role::Matrix),
                ("ffn_down", "mlp.fc1", Role::Matrix),
            ],
        );
    }
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "v.post_ln",
        &format!("{TOWER}.encoder.final_layernorm"),
        Role::Float,
    );
    Ok(layers)
}

fn heads(vision: &Json) -> Result<usize> {
    req_usize(
        vision,
        &["num_attention_heads", "vt_num_attention_heads"],
        FAMILY,
    )
}

pub fn kimi_vl_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let mut spec = MmprojSpec::default();
    let layers = push_tower(checkpoint, &mut spec, DEFAULT_POSITIONS_PER_SIDE)?;
    let eps = opt_f64(vision_config(checkpoint)?, &["layer_norm_eps"]).unwrap_or(DEFAULT_NORM_EPS);
    spec.metadata.extend([
        ("clip.projector_type".into(), Value::String("kimivl".into())),
        ("clip.use_gelu".into(), Value::Bool(true)),
        (
            "clip.vision.projector.scale_factor".into(),
            Value::U32(DEFAULT_MERGE as u32),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            Value::F32(eps as f32),
        ),
    ]);
    let &[rows, columns, width] = checkpoint.shape(POSITIONS)?.as_slice() else {
        bail!("{FAMILY}: `{POSITIONS}` is not a grid");
    };
    spec.tensors.push(MmprojTensor::new(
        "v.position_embd.weight",
        Source::tensor(POSITIONS).reshape(vec![rows * columns, width]),
        Role::Float,
    ));
    for layer in 0..layers {
        for (suffix, role) in [("weight", Role::Matrix), ("bias", Role::Float)] {
            let fused = format!("{TOWER}.encoder.blocks.{layer}.wqkv.{suffix}");
            if !checkpoint.contains(&fused) {
                continue;
            }
            let part = checkpoint.shape(&fused)?[0] / 3;
            for (index, name) in ["attn_q", "attn_k", "attn_v"].iter().enumerate() {
                spec.tensors.push(MmprojTensor::new(
                    format!("v.blk.{layer}.{name}.{suffix}"),
                    Source::tensor(&fused).rows(index * part, part),
                    role,
                ));
            }
        }
    }
    push_linears(
        checkpoint,
        &mut spec.tensors,
        ("mm", "multi_modal_projector"),
        &[
            ("input_norm", "pre_norm", Role::Float),
            ("1", "linear_1", Role::Matrix),
            ("2", "linear_2", Role::Matrix),
        ],
    );
    require_all_written(checkpoint, &spec, &[TOWER, "multi_modal_projector"])?;
    Ok(spec)
}

/// Kimi K2.5's projector, which GLM-5V shares with its linears named otherwise.
pub fn kimi_k25_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let mut spec = moonvit3d_spec(checkpoint, "kimik25")?;
    let vision = vision_config(checkpoint)?;
    for (key, name, default) in [
        ("height", "init_pos_emb_height", DEFAULT_POSITIONS_PER_SIDE),
        ("width", "init_pos_emb_width", DEFAULT_POSITIONS_PER_SIDE),
        ("time", "init_pos_emb_time", DEFAULT_POSITION_FRAMES),
    ] {
        // llama.cpp writes these with no `clip.` prefix
        spec.metadata.push((
            format!("vision.pos_emb_{key}"),
            Value::U32(opt_usize(vision, &[name]).unwrap_or(default) as u32),
        ));
    }
    push_linears(
        checkpoint,
        &mut spec.tensors,
        ("mm", "mm_projector"),
        &[("input_norm", "pre_norm", Role::Float)],
    );
    require_all_written(checkpoint, &spec, &[TOWER, "mm_projector"])?;
    Ok(spec)
}

/// Kimi K3's, whose heads are wider than the tower and whose norm follows the projection.
pub fn kimi_k3_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    kimi_k3_family_mmproj_spec(checkpoint, "kimik3")
}

/// Kimi K3.1's: same RMSNorm MoonViT3d + patchmergerv2 tower under the `kimik31` projector tag.
pub fn kimi_k31_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    kimi_k3_family_mmproj_spec(checkpoint, "kimik31")
}

fn kimi_k3_family_mmproj_spec(checkpoint: &Checkpoint, projector: &str) -> Result<MmprojSpec> {
    let mut spec = moonvit3d_spec(checkpoint, projector)?;
    let vision = vision_config(checkpoint)?;
    let head_dim = req_usize(vision, &["qkv_hidden_size"], FAMILY)? / heads(vision)?;
    spec.metadata.push((
        "clip.vision.attention.head_dim".into(),
        Value::U32(head_dim as u32),
    ));
    push_linears(
        checkpoint,
        &mut spec.tensors,
        ("mm", "mm_projector"),
        &[("post_norm", "post_norm", Role::Float)],
    );
    require_all_written(checkpoint, &spec, &[TOWER, "mm_projector"])?;
    Ok(spec)
}

fn moonvit3d_spec(checkpoint: &Checkpoint, projector: &str) -> Result<MmprojSpec> {
    let vision = vision_config(checkpoint)?;
    let mut spec = MmprojSpec::default();
    let side = opt_usize(vision, &["init_pos_emb_height"]).unwrap_or(DEFAULT_POSITIONS_PER_SIDE);
    let layers = push_tower(checkpoint, &mut spec, side)?;
    let patch = opt_usize(vision, &["patch_size"]).unwrap_or(DEFAULT_PATCH);
    let merge = vision["merge_kernel_size"][0]
        .as_u64()
        .map_or(DEFAULT_MERGE, |merge| merge as usize);
    let gelu = vision["projector_hidden_act"]
        .as_str()
        .is_none_or(|activation| activation == "gelu");
    let eps = opt_f64(vision, &["projector_ln_eps"]).unwrap_or(DEFAULT_NORM_EPS);
    let patch_limit = checkpoint
        .preprocessor
        .as_ref()
        .and_then(|processor| opt_usize(processor, &["in_patch_limit"]))
        .unwrap_or(DEFAULT_PATCH_LIMIT);
    let pixels = |patches: usize| Value::U32((patches * patch * patch) as u32);
    spec.metadata.extend([
        (
            "clip.projector_type".into(),
            Value::String(projector.into()),
        ),
        ("clip.use_gelu".into(), Value::Bool(gelu)),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            Value::F32(eps as f32),
        ),
        (
            "clip.vision.projector.scale_factor".into(),
            Value::U32(merge as u32),
        ),
        ("clip.vision.image_min_pixels".into(), pixels(MIN_PATCHES)),
        ("clip.vision.image_max_pixels".into(), pixels(patch_limit)),
    ]);
    spec.tensors.push(MmprojTensor::new(
        "v.position_embd.weight",
        Source::tensor(POSITIONS),
        Role::Float,
    ));
    let heads = heads(vision)?;
    for layer in 0..layers {
        for (suffix, role) in [("weight", Role::Matrix), ("bias", Role::Float)] {
            let fused = format!("{TOWER}.encoder.blocks.{layer}.wqkv.{suffix}");
            if checkpoint.contains(&fused) {
                spec.tensors.push(MmprojTensor::new(
                    format!("v.blk.{layer}.attn_qkv.{suffix}"),
                    Source::tensor(&fused).moonvit_qkv(heads),
                    role,
                ));
            }
        }
    }
    for (index, names) in [["proj.0", "linear_1"], ["proj.2", "linear_2"]]
        .iter()
        .enumerate()
    {
        let names = names.map(|name| format!("mm_projector.{name}"));
        let stored = |name: &&String| checkpoint.contains(&format!("{name}.weight"));
        let source = names
            .iter()
            .find(stored)
            .with_context(|| format!("{FAMILY}: the checkpoint has none of {names:?}"))?;
        let name = format!("mm.{}", index + 1);
        push_linear(checkpoint, &mut spec.tensors, &name, source, Role::Matrix);
    }
    Ok(spec)
}

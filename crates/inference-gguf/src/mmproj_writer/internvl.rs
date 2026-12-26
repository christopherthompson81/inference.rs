//! InternVL mmproj spec from the layout Transformers gives the checkpoint (`InternVLForConditionalGeneration`), in the
//! file llama.cpp writes for the original one.

use anyhow::{Context, Result, bail};
use inference_tensor::quantized::gguf_file::Value;
use serde_json::Value as Json;

use super::{
    Checkpoint, MmprojSpec, MmprojTensor, Role, Source, VisionHeader, opt_f64, opt_usize,
    preproc_f32_array, push_linear, push_linears, push_vision_header, req_usize,
    require_all_written, text_hidden_size,
};

const FAMILY: &str = "InternVL";
const ROOTS: [&str; 2] = ["", "model."];
const TOWER: &str = "vision_tower";
const PROJECTION: &str = "multi_modal_projector";

// a side, or both of them
fn side(vision: &Json, key: &str) -> Result<usize> {
    let sides = vision.get(key).context("InternVL config has no size")?;
    let side = sides.as_u64().or_else(|| sides[0].as_u64());
    Ok(side.with_context(|| format!("{FAMILY}: `{key}` is no size"))? as usize)
}

pub fn internvl_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let config = &checkpoint.config;
    let vision = &config["vision_config"];
    let layers = req_usize(vision, &["num_hidden_layers"], FAMILY)?;
    let mut spec = MmprojSpec::default();
    push_vision_header(
        &mut spec.metadata,
        &VisionHeader {
            projection_dim: text_hidden_size(config, FAMILY)?,
            image_size: side(vision, "image_size")?,
            patch_size: side(vision, "patch_size")?,
            embedding_length: req_usize(vision, &["hidden_size"], FAMILY)?,
            feed_forward_length: req_usize(vision, &["intermediate_size"], FAMILY)?,
            block_count: layers,
            head_count: req_usize(vision, &["num_attention_heads"], FAMILY)?,
            image_mean: preproc_f32_array(checkpoint, "image_mean", FAMILY)?,
            image_std: preproc_f32_array(checkpoint, "image_std", FAMILY)?,
        },
    );
    let activation = match vision["hidden_act"].as_str() {
        Some("gelu") => "clip.use_gelu",
        Some("silu") => "clip.use_silu",
        other => bail!("{FAMILY}: a tower with activation {other:?}"),
    };
    let eps = opt_f64(vision, &["layer_norm_eps"]).context("InternVL has no `layer_norm_eps`")?;
    let ratio =
        opt_f64(config, &["downsample_ratio"]).context("InternVL has no `downsample_ratio`")?;
    spec.metadata.extend([
        (
            "clip.projector_type".into(),
            Value::String("internvl".into()),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            Value::F32(eps as f32),
        ),
        (activation.into(), Value::Bool(true)),
        (
            "clip.vision.projector.scale_factor".into(),
            Value::U32((1. / ratio) as u32),
        ),
    ]);
    for (key, name) in [
        ("clip.vision.preproc_min_tiles", "min_patches"),
        ("clip.vision.preproc_max_tiles", "max_patches"),
    ] {
        let tiles = checkpoint.preprocessor.as_ref();
        if let Some(tiles) = tiles.and_then(|processor| opt_usize(processor, &[name])) {
            spec.metadata.push((key.into(), Value::U32(tiles as u32)));
        }
    }

    let root = ROOTS
        .iter()
        .find(|root| checkpoint.contains(&format!("{root}{TOWER}.embeddings.cls_token")))
        .context("InternVL checkpoint has no vision embeddings")?;
    let tower = format!("{root}{TOWER}");
    let projection = format!("{root}{PROJECTION}");
    let tensors = &mut spec.tensors;
    for (name, source) in [
        ("v.class_embd", "cls_token"),
        ("v.position_embd.weight", "position_embeddings"),
    ] {
        tensors.push(MmprojTensor::new(
            name,
            Source::tensor(format!("{tower}.embeddings.{source}")),
            Role::Float,
        ));
    }
    push_linear(
        checkpoint,
        tensors,
        "v.patch_embd",
        &format!("{tower}.embeddings.patch_embeddings.projection"),
        Role::PatchConv,
    );
    for layer in 0..layers {
        let theirs = format!("v.blk.{layer}");
        let ours = format!("{tower}.encoder.layer.{layer}");
        let mut names = vec![
            ("attn_q", "attention.q_proj", Role::Matrix),
            ("attn_k", "attention.k_proj", Role::Matrix),
            ("attn_v", "attention.v_proj", Role::Matrix),
            ("attn_out", "attention.projection_layer", Role::Matrix),
            ("ln1", "layernorm_before", Role::Float),
            ("ln2", "layernorm_after", Role::Float),
            ("ffn_up", "mlp.fc1", Role::Matrix),
            ("ffn_down", "mlp.fc2", Role::Matrix),
        ];
        if checkpoint.contains(&format!("{ours}.attention.q_norm.weight")) {
            names.extend([
                ("attn_q_norm", "attention.q_norm", Role::Float),
                ("attn_k_norm", "attention.k_norm", Role::Float),
            ]);
        }
        push_linears(checkpoint, tensors, (&theirs, &ours), &names);
        for scale in 1..=2 {
            tensors.push(MmprojTensor::new(
                format!("{theirs}.ls{scale}.weight"),
                Source::tensor(format!("{ours}.lambda_{scale}")),
                Role::Float,
            ));
        }
    }
    push_linears(
        checkpoint,
        tensors,
        ("mm.model.mlp", &projection),
        &[
            ("0", "layer_norm", Role::Float),
            ("1", "linear_1", Role::Matrix),
            ("3", "linear_2", Role::Matrix),
        ],
    );
    require_all_written(checkpoint, &spec, &[&tower, &projection])?;
    Ok(spec)
}

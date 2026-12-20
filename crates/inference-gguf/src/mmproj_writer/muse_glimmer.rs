//! Muse-Glimmer / Muse-Glimmer-1.5 mmproj spec (`MuseGlimmerForConditionalGeneration`).

use anyhow::{Context, Result, bail};
use inference_tensor::quantized::gguf_file::Value;

use super::{
    Checkpoint, MmprojSpec, MmprojTensor, Role, Source, VisionHeader, opt_f64, opt_usize,
    preproc_f32_array, push_linear, push_vision_header, req_usize, text_hidden_size,
};

const FAMILY: &str = "Muse-Glimmer";
const CHANNELS: usize = 3;

pub fn muse_glimmer_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let vision = checkpoint
        .config
        .get("vision_config")
        .context("Muse-Glimmer config has no `vision_config`")?;
    let pos_emb_height = req_usize(vision, &["pos_emb_height"], FAMILY)?;
    let patch_size = req_usize(vision, &["patch_size"], FAMILY)?;
    let merge_size = req_usize(vision, &["merge_size"], FAMILY)?;
    let patch_temporal = req_usize(vision, &["patch_temporal"], FAMILY)?;
    let layers = req_usize(vision, &["num_hidden_layers", "n_layers"], FAMILY)?;
    let heads = req_usize(vision, &["num_attention_heads"], FAMILY)?;
    let eps = opt_f64(vision, &["layer_norm_eps"])
        .context("Muse-Glimmer `vision_config` has no `layer_norm_eps`")?;

    let is_1_5 = vision
        .get("use_ij_pos_encoding")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let expected_ratio = if is_1_5 { 4 } else { 1 };
    let actual_ratio = opt_usize(vision, &["video_compression_ratio"]).unwrap_or(expected_ratio);
    if actual_ratio != expected_ratio {
        bail!("{FAMILY}: expected video_compression_ratio={expected_ratio}, got {actual_ratio}");
    }
    let projector = if is_1_5 {
        "muse-glimmer-1.5"
    } else {
        "muse-glimmer"
    };

    let mut spec = MmprojSpec::default();
    push_vision_header(
        &mut spec.metadata,
        &VisionHeader {
            projection_dim: text_hidden_size(&checkpoint.config, FAMILY)?,
            image_size: pos_emb_height * patch_size * merge_size,
            patch_size,
            embedding_length: req_usize(vision, &["hidden_size"], FAMILY)?,
            feed_forward_length: req_usize(vision, &["intermediate_size"], FAMILY)?,
            block_count: layers,
            head_count: heads,
            image_mean: preproc_f32_array(checkpoint, "image_mean", FAMILY)?,
            image_std: preproc_f32_array(checkpoint, "image_std", FAMILY)?,
        },
    );
    spec.metadata.extend([
        (
            "clip.vision.projector_type".into(),
            Value::String(projector.into()),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            Value::F32(eps as f32),
        ),
        (
            "clip.vision.spatial_merge_size".into(),
            Value::U32(merge_size as u32),
        ),
    ]);

    let root = "model.vision_tower";
    let patch_name = format!("{root}.patch_embedder.patch_embedding.weight");
    let patch_shape = checkpoint.shape(&patch_name)?;
    let n_embd = *patch_shape
        .first()
        .context("Muse-Glimmer patch embedding is scalar")?;
    let slabs = Source::tensor(patch_name).reshape(vec![
        n_embd,
        patch_temporal,
        CHANNELS,
        patch_size,
        patch_size,
    ]);
    if patch_temporal == 2 {
        spec.tensors.push(MmprojTensor::new(
            "v.patch_embd.weight",
            slabs.clone().select(1, 0),
            Role::PatchConv,
        ));
        spec.tensors.push(MmprojTensor::new(
            "v.patch_embd.weight.1",
            slabs.select(1, 1),
            Role::PatchConv,
        ));
    } else {
        spec.tensors.push(MmprojTensor::new(
            "v.patch_embd.weight",
            slabs.sum_dim(1),
            Role::PatchConv,
        ));
    }

    spec.tensors.push(MmprojTensor::new(
        "v.position_embd.weight",
        Source::tensor(format!(
            "{root}.patch_embedder.position_embedding_table.weight"
        )),
        Role::Float,
    ));
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "v.pre_ln",
        &format!("{root}.ln_pre"),
        Role::Float,
    );
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "v.post_ln",
        &format!("{root}.ln_post"),
        Role::Float,
    );

    for layer in 0..layers {
        let src = format!("{root}.layers.{layer}");
        let dst = format!("v.blk.{layer}");
        for (gguf, hf) in [("attn_q", "attn.q_proj"), ("attn_k", "attn.k_proj")] {
            spec.tensors.push(MmprojTensor::new(
                format!("{dst}.{gguf}.weight"),
                Source::tensor(format!("{src}.{hf}.weight")).rotary_permute(heads),
                Role::Matrix,
            ));
            let bias = format!("{src}.{hf}.bias");
            if checkpoint.contains(&bias) {
                spec.tensors.push(MmprojTensor::new(
                    format!("{dst}.{gguf}.bias"),
                    Source::tensor(bias).rotary_permute(heads),
                    Role::Float,
                ));
            }
        }
        for (gguf, hf, role) in [
            ("attn_v", "attn.v_proj", Role::Matrix),
            ("attn_out", "attn.proj", Role::Matrix),
            ("ffn_up", "mlp.fc1", Role::Matrix),
            ("ffn_down", "mlp.fc2", Role::Matrix),
            ("ln1", "norm1", Role::Float),
            ("ln2", "norm2", Role::Float),
        ] {
            push_linear(
                checkpoint,
                &mut spec.tensors,
                &format!("{dst}.{gguf}"),
                &format!("{src}.{hf}"),
                role,
            );
        }
    }

    for (gguf, hf) in [
        ("mm.0", "model.vision_adapter.fc1"),
        ("mm.1", "model.vision_adapter.fc2"),
        ("mm.2", "model.vision_projection"),
    ] {
        push_linear(checkpoint, &mut spec.tensors, gguf, hf, Role::Matrix);
    }

    Ok(spec)
}

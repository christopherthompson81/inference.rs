//! MiniMax-M3 mmproj spec (`MiniMaxM3SparseForConditionalGeneration`).

use anyhow::{Context, Result, bail};
use inference_tensor::quantized::gguf_file::Value;

use super::{
    Checkpoint, MmprojSpec, MmprojTensor, Role, Source, VisionHeader, opt_f64, opt_usize,
    preproc_f32_array, push_linear, push_vision_header, req_usize, text_hidden_size,
};

const FAMILY: &str = "MiniMax-M3";
const DEFAULT_IMAGE_SIZE: usize = 2016;
const DEFAULT_MERGE_SIZE: usize = 2;
const DEFAULT_LAYER_NORM_EPS: f64 = 1e-5;
const DEFAULT_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const DEFAULT_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

fn push_qk_permuted(
    checkpoint: &Checkpoint,
    tensors: &mut Vec<MmprojTensor>,
    gguf_base: &str,
    src_base: &str,
    heads: usize,
) {
    tensors.push(MmprojTensor::new(
        format!("{gguf_base}.weight"),
        Source::tensor(format!("{src_base}.weight")).vit_axial_rope_permute(heads),
        Role::Matrix,
    ));
    let bias = format!("{src_base}.bias");
    if checkpoint.contains(&bias) {
        tensors.push(MmprojTensor::new(
            format!("{gguf_base}.bias"),
            Source::tensor(bias).vit_axial_rope_permute(heads),
            Role::Float,
        ));
    }
}

pub fn minimax_m3_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let vision = checkpoint
        .config
        .get("vision_config")
        .context("MiniMax-M3 config has no `vision_config`")?;
    let hidden = req_usize(vision, &["hidden_size"], FAMILY)?;
    let inter = req_usize(vision, &["intermediate_size"], FAMILY)?;
    let layers = req_usize(vision, &["num_hidden_layers"], FAMILY)?;
    let heads = req_usize(vision, &["num_attention_heads"], FAMILY)?;
    let patch_size = req_usize(vision, &["patch_size"], FAMILY)?;
    let image_size = opt_usize(vision, &["image_size"]).unwrap_or(DEFAULT_IMAGE_SIZE);
    let projection_dim = opt_usize(&checkpoint.config, &["projector_hidden_size"])
        .or_else(|| opt_usize(vision, &["projection_dim"]))
        .unwrap_or(text_hidden_size(&checkpoint.config, FAMILY)?);
    let eps = opt_f64(vision, &["layer_norm_eps"]).unwrap_or(DEFAULT_LAYER_NORM_EPS);
    let merge_size = vision
        .get("img_token_compression_config")
        .and_then(|c| opt_usize(c, &["spatial_merge_size"]))
        .or_else(|| opt_usize(vision, &["spatial_merge_size"]))
        .or_else(|| {
            checkpoint
                .config
                .get("img_token_compression_config")
                .and_then(|c| opt_usize(c, &["spatial_merge_size"]))
        })
        .unwrap_or(DEFAULT_MERGE_SIZE);
    let image_mean =
        preproc_f32_array(checkpoint, "image_mean", FAMILY).unwrap_or_else(|_| DEFAULT_MEAN.into());
    let image_std =
        preproc_f32_array(checkpoint, "image_std", FAMILY).unwrap_or_else(|_| DEFAULT_STD.into());

    let mut spec = MmprojSpec::default();
    push_vision_header(
        &mut spec.metadata,
        &VisionHeader {
            projection_dim,
            image_size,
            patch_size,
            embedding_length: hidden,
            feed_forward_length: inter,
            block_count: layers,
            head_count: heads,
            image_mean,
            image_std,
        },
    );
    spec.metadata.extend([
        (
            "clip.projector_type".into(),
            Value::String("minimax_m3".into()),
        ),
        ("clip.use_gelu".into(), Value::Bool(true)),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            Value::F32(eps as f32),
        ),
        (
            "clip.vision.spatial_merge_size".into(),
            Value::U32(merge_size as u32),
        ),
    ]);

    let tower = "vision_tower.vision_model";
    let patch_key = format!("{tower}.embeddings.patch_embedding.weight");
    let patch_shape = checkpoint.shape(&patch_key)?;
    if patch_shape.len() != 5 {
        bail!("{FAMILY} expected 5D `{patch_key}`, got {patch_shape:?}");
    }
    for t in 0..patch_shape[2] {
        let name = if t == 0 {
            "v.patch_embd.weight".to_string()
        } else {
            format!("v.patch_embd.weight.{t}")
        };
        spec.tensors.push(MmprojTensor::new(
            name,
            Source::tensor(&patch_key).select(2, t),
            Role::Float,
        ));
    }
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "v.pre_ln",
        &format!("{tower}.pre_layrnorm"),
        Role::Float,
    );
    for layer in 0..layers {
        let src = format!("{tower}.encoder.layers.{layer}");
        let dst = format!("v.blk.{layer}");
        push_linear(
            checkpoint,
            &mut spec.tensors,
            &format!("{dst}.ln1"),
            &format!("{src}.layer_norm1"),
            Role::Float,
        );
        push_linear(
            checkpoint,
            &mut spec.tensors,
            &format!("{dst}.ln2"),
            &format!("{src}.layer_norm2"),
            Role::Float,
        );
        push_qk_permuted(
            checkpoint,
            &mut spec.tensors,
            &format!("{dst}.attn_q"),
            &format!("{src}.self_attn.q_proj"),
            heads,
        );
        push_qk_permuted(
            checkpoint,
            &mut spec.tensors,
            &format!("{dst}.attn_k"),
            &format!("{src}.self_attn.k_proj"),
            heads,
        );
        push_linear(
            checkpoint,
            &mut spec.tensors,
            &format!("{dst}.attn_v"),
            &format!("{src}.self_attn.v_proj"),
            Role::Matrix,
        );
        push_linear(
            checkpoint,
            &mut spec.tensors,
            &format!("{dst}.attn_out"),
            &format!("{src}.self_attn.out_proj"),
            Role::Matrix,
        );
        push_linear(
            checkpoint,
            &mut spec.tensors,
            &format!("{dst}.ffn_up"),
            &format!("{src}.mlp.fc1"),
            Role::Matrix,
        );
        push_linear(
            checkpoint,
            &mut spec.tensors,
            &format!("{dst}.ffn_down"),
            &format!("{src}.mlp.fc2"),
            Role::Matrix,
        );
    }
    for (dst, src) in [
        ("mm.1", "multi_modal_projector.linear_1"),
        ("mm.2", "multi_modal_projector.linear_2"),
        ("mm.merger.fc1", "patch_merge_mlp.linear_1"),
        ("mm.merger.fc2", "patch_merge_mlp.linear_2"),
    ] {
        push_linear(checkpoint, &mut spec.tensors, dst, src, Role::Matrix);
    }
    Ok(spec)
}

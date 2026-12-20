//! Idefics3 / SmolVLM mmproj spec (`Idefics3ForConditionalGeneration`, `SmolVLMForConditionalGeneration`).

use anyhow::{Context, Result};
use inference_tensor::quantized::gguf_file::Value;

use super::{
    Checkpoint, MmprojSpec, Role, VisionHeader, opt_f64, opt_usize, preproc_f32_array, push_linear,
    push_siglip_encoder, push_vision_header, req_usize, text_hidden_size,
};

const FAMILY: &str = "Idefics3/SmolVLM";
const DEFAULT_EPS: f64 = 1e-5;
const DEFAULT_SCALE_FACTOR: usize = 2;
const DEFAULT_SMOLVLM_HIDDEN: usize = 1152;
const DEFAULT_SMOLVLM_HEADS: usize = 16;
const DEFAULT_SMOLVLM_INTERMEDIATE: usize = 3072;

pub fn idefics3_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let vision = checkpoint
        .config
        .get("vision_config")
        .context("Idefics3/SmolVLM config has no `vision_config`")?;
    let is_smolvlm_vision = vision["model_type"].as_str() == Some("smolvlm_vision");

    let image_size = req_usize(vision, &["image_size"], FAMILY)?;
    let patch_size = req_usize(vision, &["patch_size"], FAMILY)?;
    let layers = req_usize(vision, &["num_hidden_layers", "n_layers"], FAMILY)?;
    let hidden = if is_smolvlm_vision {
        opt_usize(vision, &["hidden_size"]).unwrap_or(DEFAULT_SMOLVLM_HIDDEN)
    } else {
        req_usize(vision, &["hidden_size"], FAMILY)?
    };
    let ffn = if is_smolvlm_vision {
        opt_usize(vision, &["intermediate_size"]).unwrap_or(DEFAULT_SMOLVLM_INTERMEDIATE)
    } else {
        req_usize(vision, &["intermediate_size"], FAMILY)?
    };
    let heads = if is_smolvlm_vision {
        opt_usize(vision, &["num_attention_heads"]).unwrap_or(DEFAULT_SMOLVLM_HEADS)
    } else {
        req_usize(vision, &["num_attention_heads"], FAMILY)?
    };

    let preproc_image_size = checkpoint
        .preprocessor
        .as_ref()
        .and_then(|p| p.get("size"))
        .and_then(|s| opt_usize(s, &["longest_edge"]))
        .unwrap_or(image_size);

    let mut spec = MmprojSpec::default();
    push_vision_header(
        &mut spec.metadata,
        &VisionHeader {
            projection_dim: text_hidden_size(&checkpoint.config, FAMILY)?,
            image_size,
            patch_size,
            embedding_length: hidden,
            feed_forward_length: ffn,
            block_count: layers,
            head_count: heads,
            image_mean: preproc_f32_array(checkpoint, "image_mean", FAMILY)?,
            image_std: preproc_f32_array(checkpoint, "image_std", FAMILY)?,
        },
    );
    spec.metadata.extend([
        (
            "clip.projector_type".into(),
            Value::String("idefics3".into()),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            Value::F32(opt_f64(vision, &["layer_norm_eps"]).unwrap_or(DEFAULT_EPS) as f32),
        ),
        (
            "clip.vision.projector.scale_factor".into(),
            Value::U32(
                opt_usize(&checkpoint.config, &["scale_factor"]).unwrap_or(DEFAULT_SCALE_FACTOR)
                    as u32,
            ),
        ),
        ("clip.use_gelu".into(), Value::Bool(true)),
        (
            "clip.vision.preproc_image_size".into(),
            Value::U32(preproc_image_size as u32),
        ),
    ]);

    let vision_root = ["model.vision_model", "vision_tower.vision_model"]
        .into_iter()
        .find(|root| checkpoint.contains(&format!("{root}.embeddings.patch_embedding.weight")))
        .context("Idefics3/SmolVLM checkpoint has no vision patch embedding")?;

    push_linear(
        checkpoint,
        &mut spec.tensors,
        "v.patch_embd",
        &format!("{vision_root}.embeddings.patch_embedding"),
        Role::Float,
    );
    push_siglip_encoder(checkpoint, &mut spec.tensors, vision_root, layers);

    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.model.fc",
        "model.connector.modality_projection.proj",
        Role::Matrix,
    );

    Ok(spec)
}

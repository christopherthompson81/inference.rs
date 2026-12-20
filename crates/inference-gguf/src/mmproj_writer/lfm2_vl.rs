//! LFM2-VL mmproj spec (`Lfm2VlForConditionalGeneration`).

use anyhow::{Context, Result, bail};
use inference_tensor::quantized::gguf_file::Value;

use super::{
    Checkpoint, MmprojSpec, MmprojTensor, Role, Source, VisionHeader, opt_f64, opt_usize,
    preproc_f32_array, push_linear, push_siglip_encoder, push_vision_header, req_usize,
    text_hidden_size,
};

const FAMILY: &str = "LFM2-VL";
const COMPAT_IMAGE_SIZE: usize = 256;
const CHANNELS: usize = 3;
const DEFAULT_DOWNSAMPLE_FACTOR: usize = 2;
const DEFAULT_VISION_FEATURE_LAYER: i64 = -1;
const DEFAULT_MIN_TILES: usize = 2;
const DEFAULT_MAX_TILES: usize = 10;
const DEFAULT_TILE_SIZE: usize = 512;
const DEFAULT_MAX_PIXELS_TOLERANCE: f64 = 2.0;

pub fn lfm2_vl_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let vision = checkpoint
        .config
        .get("vision_config")
        .context("LFM2-VL config has no `vision_config`")?;
    let patch_size = req_usize(vision, &["patch_size"], FAMILY)?;
    let total_layers = req_usize(vision, &["num_hidden_layers", "n_layers"], FAMILY)?;
    let feature_layer = checkpoint
        .config
        .get("vision_feature_layer")
        .and_then(|v| v.as_i64())
        .unwrap_or(DEFAULT_VISION_FEATURE_LAYER);
    let drop_layers = (-(feature_layer + 1)).max(0) as usize;
    let effective_layers = total_layers
        .checked_sub(drop_layers)
        .context("LFM2-VL `vision_feature_layer` drops more layers than the vision encoder has")?;
    let eps = opt_f64(vision, &["layer_norm_eps"])
        .context("LFM2-VL `vision_config` has no `layer_norm_eps`")?;

    let mut spec = MmprojSpec::default();
    push_vision_header(
        &mut spec.metadata,
        &VisionHeader {
            projection_dim: text_hidden_size(&checkpoint.config, FAMILY)?,
            image_size: COMPAT_IMAGE_SIZE,
            patch_size,
            embedding_length: req_usize(vision, &["hidden_size"], FAMILY)?,
            feed_forward_length: req_usize(vision, &["intermediate_size"], FAMILY)?,
            block_count: effective_layers,
            head_count: req_usize(vision, &["num_attention_heads"], FAMILY)?,
            image_mean: preproc_f32_array(checkpoint, "image_mean", FAMILY)?,
            image_std: preproc_f32_array(checkpoint, "image_std", FAMILY)?,
        },
    );
    spec.metadata.extend([
        ("clip.projector_type".into(), Value::String("lfm2".into())),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            Value::F32(eps as f32),
        ),
        (
            "clip.vision.projector.scale_factor".into(),
            Value::U32(
                opt_usize(&checkpoint.config, &["downsample_factor"])
                    .unwrap_or(DEFAULT_DOWNSAMPLE_FACTOR) as u32,
            ),
        ),
        ("clip.use_gelu".into(), Value::Bool(true)),
    ]);

    let pre = checkpoint.preprocessor.as_ref();
    if let Some(resample) = pre.and_then(|p| opt_usize(p, &["resample"])) {
        let algo = match resample {
            1 => "lanczos",
            2 => "bilinear",
            3 => "bicubic",
            other => bail!("{FAMILY}: unsupported PIL resample enum {other}"),
        };
        spec.metadata.push((
            "clip.vision.image_resize_algo".into(),
            Value::String(algo.into()),
        ));
    }
    let do_splitting = pre
        .and_then(|p| p.get("do_image_splitting"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let (min_tiles, max_tiles) = if do_splitting {
        (
            pre.and_then(|p| opt_usize(p, &["min_tiles"]))
                .unwrap_or(DEFAULT_MIN_TILES),
            pre.and_then(|p| opt_usize(p, &["max_tiles"]))
                .unwrap_or(DEFAULT_MAX_TILES),
        )
    } else {
        (1, 1)
    };
    let tile_size = pre
        .and_then(|p| opt_usize(p, &["tile_size"]))
        .unwrap_or(DEFAULT_TILE_SIZE);
    let max_pixels_tolerance = pre
        .and_then(|p| opt_f64(p, &["max_pixels_tolerance"]))
        .unwrap_or(DEFAULT_MAX_PIXELS_TOLERANCE);
    spec.metadata.extend([
        (
            "clip.vision.preproc_min_tiles".into(),
            Value::U32(min_tiles as u32),
        ),
        (
            "clip.vision.preproc_max_tiles".into(),
            Value::U32(max_tiles as u32),
        ),
        (
            "clip.vision.preproc_tile_size".into(),
            Value::U32(tile_size as u32),
        ),
        (
            "clip.vision.preproc_max_pixels_tolerance".into(),
            Value::F32(max_pixels_tolerance as f32),
        ),
    ]);

    let vision_root = [
        "model.vision_tower.vision_model",
        "vision_tower.vision_model",
    ]
    .into_iter()
    .find(|root| checkpoint.contains(&format!("{root}.embeddings.patch_embedding.weight")))
    .context("LFM2-VL checkpoint has no vision patch embedding")?;

    let patch_weight = format!("{vision_root}.embeddings.patch_embedding.weight");
    let patch_shape = checkpoint.shape(&patch_weight)?;
    let out = *patch_shape
        .first()
        .context("LFM2-VL patch embedding is scalar")?;
    spec.tensors.push(MmprojTensor::new(
        "v.patch_embd.weight",
        Source::tensor(patch_weight)
            .reshape(vec![out, patch_size, patch_size, CHANNELS])
            .permute(vec![0, 3, 1, 2]),
        Role::PatchConv,
    ));
    let patch_bias = format!("{vision_root}.embeddings.patch_embedding.bias");
    if checkpoint.contains(&patch_bias) {
        spec.tensors.push(MmprojTensor::new(
            "v.patch_embd.bias",
            Source::tensor(patch_bias),
            Role::Float,
        ));
    }
    push_siglip_encoder(checkpoint, &mut spec.tensors, vision_root, total_layers);

    let proj_root = ["model.multi_modal_projector", "multi_modal_projector"]
        .into_iter()
        .find(|root| checkpoint.contains(&format!("{root}.linear_1.weight")))
        .context("LFM2-VL checkpoint has no `multi_modal_projector`")?;

    let norm = format!("{proj_root}.layer_norm");
    if checkpoint.contains(&format!("{norm}.weight")) {
        push_linear(
            checkpoint,
            &mut spec.tensors,
            "mm.input_norm",
            &norm,
            Role::Float,
        );
    }
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.1",
        &format!("{proj_root}.linear_1"),
        Role::Matrix,
    );
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.2",
        &format!("{proj_root}.linear_2"),
        Role::Matrix,
    );

    Ok(spec)
}

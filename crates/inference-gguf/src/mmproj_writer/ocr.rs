//! PaddleOCR-VL (`paddleocr`) and DeepSeek-OCR / OCR-2 (`deepseekocr`, `deepseekocr2`) mmproj specs.

use anyhow::{Context, Result};
use inference_tensor::quantized::gguf_file::Value;

use super::{
    Checkpoint, MmprojSpec, MmprojTensor, Role, Source, VisionHeader, opt_f64, opt_usize,
    preproc_f32_array, push_linear, push_siglip_encoder, push_vision_header, req_usize,
    text_hidden_size,
};

const PADDLE_FAMILY: &str = "PaddleOCR-VL";
const DEEPSEEK_FAMILY: &str = "DeepSeek-OCR";
const DEFAULT_EPS: f64 = 1e-6;
const DEFAULT_IMAGE_SEQ_LENGTH: usize = 256;
const DEFAULT_SCALE_FACTOR: usize = 4;
const DEFAULT_WINDOW_SIZE: usize = 14;
const DEEPSEEK_MIN_TILES: usize = 2;
const DEEPSEEK_OCR_MAX_TILES: usize = 9;
const DEEPSEEK_OCR2_MAX_TILES: usize = 6;
const UNLIMITED_OCR_MAX_TILES: usize = 32;
const OCR2_DEFAULT_PATCH_SIZE: usize = 16;
const OCR2_DEFAULT_INTERMEDIATE: usize = 4864;
const OCR2_DEFAULT_HEADS: usize = 14;
const OCR2_DEFAULT_KV_HEADS: usize = 2;
const OCR2_DEFAULT_LAYERS: usize = 24;

pub fn paddleocr_vl_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let vision = checkpoint
        .config
        .get("vision_config")
        .context("PaddleOCR-VL config has no `vision_config`")?;
    let pre = checkpoint
        .preprocessor
        .as_ref()
        .context("PaddleOCR-VL requires preprocessor_config.json")?;
    let min_pixels = req_usize(pre, &["min_pixels"], PADDLE_FAMILY)?;
    let max_pixels = req_usize(pre, &["max_pixels"], PADDLE_FAMILY)?;
    let image_size = (max_pixels as f64).sqrt() as usize;
    let layers = req_usize(vision, &["num_hidden_layers", "n_layers"], PADDLE_FAMILY)?;

    let mut spec = MmprojSpec::default();
    push_vision_header(
        &mut spec.metadata,
        &VisionHeader {
            projection_dim: text_hidden_size(&checkpoint.config, PADDLE_FAMILY)?,
            image_size,
            patch_size: req_usize(vision, &["patch_size"], PADDLE_FAMILY)?,
            embedding_length: req_usize(vision, &["hidden_size"], PADDLE_FAMILY)?,
            feed_forward_length: req_usize(vision, &["intermediate_size"], PADDLE_FAMILY)?,
            block_count: layers,
            head_count: req_usize(vision, &["num_attention_heads"], PADDLE_FAMILY)?,
            image_mean: preproc_f32_array(checkpoint, "image_mean", PADDLE_FAMILY)?,
            image_std: preproc_f32_array(checkpoint, "image_std", PADDLE_FAMILY)?,
        },
    );
    spec.metadata.extend([
        (
            "clip.projector_type".into(),
            Value::String("paddleocr".into()),
        ),
        (
            "clip.vision.image_max_pixels".into(),
            Value::U32(max_pixels as u32),
        ),
        (
            "clip.vision.image_min_pixels".into(),
            Value::U32(min_pixels as u32),
        ),
        ("clip.use_gelu".into(), Value::Bool(true)),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            Value::F32(opt_f64(vision, &["rms_norm_eps"]).unwrap_or(DEFAULT_EPS) as f32),
        ),
    ]);

    let vision_root = ["visual.vision_model", "model.vision_model"]
        .into_iter()
        .find(|root| checkpoint.contains(&format!("{root}.embeddings.patch_embedding.weight")))
        .context("PaddleOCR-VL checkpoint has no vision patch embedding")?;

    push_linear(
        checkpoint,
        &mut spec.tensors,
        "v.patch_embd",
        &format!("{vision_root}.embeddings.patch_embedding"),
        Role::PatchConv,
    );
    push_siglip_encoder(checkpoint, &mut spec.tensors, vision_root, layers);

    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.input_norm",
        "mlp_AR.pre_norm",
        Role::Float,
    );
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.1",
        "mlp_AR.linear_1",
        Role::Matrix,
    );
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.2",
        "mlp_AR.linear_2",
        Role::Matrix,
    );

    Ok(spec)
}

pub fn deepseek_ocr_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    deepseek_ocr_spec_inner(checkpoint, "deepseekocr", DEEPSEEK_OCR_MAX_TILES, false)
}

pub fn unlimited_ocr_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    deepseek_ocr_spec_inner(checkpoint, "deepseekocr", UNLIMITED_OCR_MAX_TILES, false)
}

pub fn deepseek_ocr2_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    deepseek_ocr_spec_inner(checkpoint, "deepseekocr2", DEEPSEEK_OCR2_MAX_TILES, true)
}

fn deepseek_ocr_spec_inner(
    checkpoint: &Checkpoint,
    projector: &str,
    max_tiles: usize,
    is_ocr2: bool,
) -> Result<MmprojSpec> {
    let vision = checkpoint
        .config
        .get("vision_config")
        .context("DeepSeek-OCR config has no `vision_config`")?;
    let width_map = vision
        .get("width")
        .context("DeepSeek-OCR `vision_config` has no `width`")?;
    let sam = width_map
        .get("sam_vit_b")
        .context("DeepSeek-OCR `vision_config.width` has no `sam_vit_b`")?;
    let clip = width_map.get("clip-l-14-224").filter(|v| v.is_object());

    let image_size = clip
        .and_then(|c| opt_usize(c, &["image_size"]))
        .or_else(|| opt_usize(vision, &["image_size"]))
        .context("DeepSeek-OCR missing `image_size`")?;
    let patch_size = clip
        .and_then(|c| opt_usize(c, &["patch_size"]))
        .or_else(|| opt_usize(vision, &["patch_size"]))
        .or(is_ocr2.then_some(OCR2_DEFAULT_PATCH_SIZE))
        .context("DeepSeek-OCR missing `patch_size`")?;

    let (hidden_size, ffn_size, layers, heads) = if is_ocr2 {
        let qwen = width_map
            .get("qwen2-0-5b")
            .context("DeepSeek-OCR-2 `vision_config.width` has no `qwen2-0-5b`")?;
        let hidden = req_usize(qwen, &["dim"], DEEPSEEK_FAMILY)?;
        let ffn = opt_usize(vision, &["intermediate_size"]).unwrap_or(OCR2_DEFAULT_INTERMEDIATE);
        let n_layers =
            opt_usize(vision, &["layers", "num_hidden_layers"]).unwrap_or(OCR2_DEFAULT_LAYERS);
        let n_heads =
            opt_usize(vision, &["num_attention_heads", "heads"]).unwrap_or(OCR2_DEFAULT_HEADS);
        (hidden, ffn, n_layers, n_heads)
    } else {
        let c = clip.context("DeepSeek-OCR `vision_config.width` has no `clip-l-14-224`")?;
        let hidden = req_usize(c, &["width", "hidden_size"], DEEPSEEK_FAMILY)?;
        let n_heads = req_usize(c, &["heads", "num_attention_heads"], DEEPSEEK_FAMILY)?;
        let ffn = opt_usize(c, &["intermediate_size"]).unwrap_or(n_heads * 4);
        let n_layers = req_usize(c, &["layers", "num_hidden_layers"], DEEPSEEK_FAMILY)?;
        (hidden, ffn, n_layers, n_heads)
    };

    let sam_layers = req_usize(sam, &["layers"], DEEPSEEK_FAMILY)?;
    let sam_width = req_usize(sam, &["width"], DEEPSEEK_FAMILY)?;
    let sam_heads = req_usize(sam, &["heads"], DEEPSEEK_FAMILY)?;

    let mut spec = MmprojSpec::default();
    push_vision_header(
        &mut spec.metadata,
        &VisionHeader {
            projection_dim: text_hidden_size(&checkpoint.config, DEEPSEEK_FAMILY)?,
            image_size,
            patch_size,
            embedding_length: hidden_size,
            feed_forward_length: ffn_size,
            block_count: layers,
            head_count: heads,
            image_mean: preproc_f32_array(checkpoint, "image_mean", DEEPSEEK_FAMILY)?,
            image_std: preproc_f32_array(checkpoint, "image_std", DEEPSEEK_FAMILY)?,
        },
    );
    spec.metadata.extend([
        (
            "clip.projector_type".into(),
            Value::String(projector.into()),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            Value::F32(opt_f64(vision, &["layer_norm_eps"]).unwrap_or(DEFAULT_EPS) as f32),
        ),
        ("clip.use_gelu".into(), Value::Bool(true)),
    ]);

    let image_seq_length = checkpoint
        .preprocessor
        .as_ref()
        .and_then(|p| opt_usize(p, &["image_seq_length"]))
        .unwrap_or(DEFAULT_IMAGE_SEQ_LENGTH);
    let n_per_side = (image_seq_length as f64).sqrt() as usize;
    if let Some(scale) = (image_size / patch_size).checked_div(n_per_side)
        && scale > 0
        && scale != DEFAULT_SCALE_FACTOR
    {
        spec.metadata.push((
            "clip.vision.projector.scale_factor".into(),
            Value::U32(scale as u32),
        ));
    }

    let window_size = opt_usize(vision, &["window_size"]).unwrap_or(DEFAULT_WINDOW_SIZE);
    spec.metadata.extend([
        (
            "clip.vision.window_size".into(),
            Value::U32(window_size as u32),
        ),
        (
            "clip.vision.preproc_min_tiles".into(),
            Value::U32(DEEPSEEK_MIN_TILES as u32),
        ),
        (
            "clip.vision.preproc_max_tiles".into(),
            Value::U32(max_tiles as u32),
        ),
        (
            "clip.vision.sam.block_count".into(),
            Value::U32(sam_layers as u32),
        ),
        (
            "clip.vision.sam.embedding_length".into(),
            Value::U32(sam_width as u32),
        ),
        (
            "clip.vision.sam.head_count".into(),
            Value::U32(sam_heads as u32),
        ),
    ]);
    if is_ocr2 {
        spec.metadata.push((
            "clip.vision.attention.head_count_kv".into(),
            Value::U32(OCR2_DEFAULT_KV_HEADS as u32),
        ));
    }

    // SAM encoder
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "v.sam.patch_embd",
        "model.sam_model.patch_embed.proj",
        Role::PatchConv,
    );
    spec.tensors.push(MmprojTensor::new(
        "v.sam.pos_embd.weight",
        Source::tensor("model.sam_model.pos_embed"),
        Role::Float,
    ));
    for layer in 0..sam_layers {
        let src = format!("model.sam_model.blocks.{layer}");
        let dst = format!("v.sam.blk.{layer}");
        for (gguf, hf, role) in [
            ("pre_ln", "norm1", Role::Float),
            ("post_ln", "norm2", Role::Float),
            ("attn.qkv", "attn.qkv", Role::Matrix),
            ("attn.out", "attn.proj", Role::Matrix),
            ("mlp.lin1", "mlp.lin1", Role::Matrix),
            ("mlp.lin2", "mlp.lin2", Role::Matrix),
        ] {
            push_linear(
                checkpoint,
                &mut spec.tensors,
                &format!("{dst}.{gguf}"),
                &format!("{src}.{hf}"),
                role,
            );
        }
        for (hf, gguf) in [("rel_pos_h", "pos_h"), ("rel_pos_w", "pos_w")] {
            let name = format!("{src}.attn.{hf}");
            if checkpoint.contains(&name) {
                spec.tensors.push(MmprojTensor::new(
                    format!("{dst}.attn.{gguf}.weight"),
                    Source::tensor(name),
                    Role::Float,
                ));
            }
        }
    }
    for idx in 0..4 {
        push_linear(
            checkpoint,
            &mut spec.tensors,
            &format!("v.sam.neck.{idx}"),
            &format!("model.sam_model.neck.{idx}"),
            Role::Float,
        );
    }
    for net in ["net_2", "net_3"] {
        spec.tensors.push(MmprojTensor::new(
            format!("v.sam.{net}.weight"),
            Source::tensor(format!("model.sam_model.{net}.weight")),
            Role::Float,
        ));
    }

    if is_ocr2 {
        let root = "model.qwen2_model";
        for layer in 0..layers {
            let src = format!("{root}.model.model.layers.{layer}");
            let dst = format!("v.blk.{layer}");
            for (gguf, hf, role) in [
                ("ln1", "input_layernorm", Role::Float),
                ("ln2", "post_attention_layernorm", Role::Float),
                ("attn_q", "self_attn.q_proj", Role::Matrix),
                ("attn_k", "self_attn.k_proj", Role::Matrix),
                ("attn_v", "self_attn.v_proj", Role::Matrix),
                ("attn_out", "self_attn.o_proj", Role::Matrix),
                ("ffn_gate", "mlp.gate_proj", Role::Matrix),
                ("ffn_up", "mlp.up_proj", Role::Matrix),
                ("ffn_down", "mlp.down_proj", Role::Matrix),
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
        push_linear(
            checkpoint,
            &mut spec.tensors,
            "v.post_ln",
            &format!("{root}.model.model.norm"),
            Role::Float,
        );
        for side in ["768", "1024"] {
            push_linear(
                checkpoint,
                &mut spec.tensors,
                &format!("v.resample_query_{side}"),
                &format!("{root}.query_{side}"),
                Role::Matrix,
            );
        }
    } else {
        let root = "model.vision_model";
        spec.tensors.push(MmprojTensor::new(
            "v.class_embd",
            Source::tensor(format!("{root}.embeddings.class_embedding")),
            Role::Float,
        ));
        spec.tensors.push(MmprojTensor::new(
            "v.position_embd.weight",
            Source::tensor(format!("{root}.embeddings.position_embedding.weight")),
            Role::Float,
        ));
        let patch_w = format!("{root}.embeddings.patch_embedding.weight");
        if checkpoint.contains(&patch_w) {
            spec.tensors.push(MmprojTensor::new(
                "v.patch_embd.weight",
                Source::tensor(patch_w),
                Role::Float,
            ));
        }
        push_linear(
            checkpoint,
            &mut spec.tensors,
            "v.pre_ln",
            &format!("{root}.pre_layrnorm"),
            Role::Float,
        );
        for layer in 0..layers {
            let src = format!("{root}.transformer.layers.{layer}");
            let dst = format!("v.blk.{layer}");
            for (gguf, hf, role) in [
                ("ln1", "layer_norm1", Role::Float),
                ("ln2", "layer_norm2", Role::Float),
                ("attn_qkv", "self_attn.qkv_proj", Role::Matrix),
                ("attn_out", "self_attn.out_proj", Role::Matrix),
                ("ffn_up", "mlp.fc1", Role::Matrix),
                ("ffn_down", "mlp.fc2", Role::Matrix),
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
        if checkpoint.contains("model.image_newline") {
            spec.tensors.push(MmprojTensor::new(
                "v.image_newline",
                Source::tensor("model.image_newline"),
                Role::Float,
            ));
        }
    }

    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.model.fc",
        "model.projector.layers",
        Role::Matrix,
    );
    let sep_shape = checkpoint.shape("model.view_seperator")?;
    let mut unsqueezed = vec![1];
    unsqueezed.extend_from_slice(&sep_shape);
    spec.tensors.push(MmprojTensor::new(
        "v.view_seperator",
        Source::tensor("model.view_seperator").reshape(unsqueezed),
        Role::Float,
    ));

    Ok(spec)
}

//! Gemma 3 (SigLIP) and Gemma 3n (MobileNetV5 + Conformer) mmproj specs.

use anyhow::{Context, Result, bail};
use inference_tensor::quantized::gguf_file::Value;

use super::{
    AudioHeader, Checkpoint, MmprojSpec, MmprojTensor, Role, Source, VisionHeader, opt_f64,
    opt_usize, preproc_f32_array, push_audio_header, push_linear, push_siglip_encoder,
    push_vision_header, req_usize, text_hidden_size,
};

const GEMMA3_FAMILY: &str = "Gemma 3";
const GEMMA3N_FAMILY: &str = "Gemma 3n";
const DEFAULT_EPS: f64 = 1e-6;
const DEFAULT_AUDIO_EPS: f32 = 1e-5;
const DEFAULT_IMAGE_SEQ_LENGTH: usize = 256;
const DEFAULT_GEMMA3_SCALE_FACTOR: usize = 4;
const DEFAULT_GEMMA3N_IMAGE_SIZE: usize = 768;
const DEFAULT_GEMMA3N_VISION_INTERMEDIATE: usize = 2048;
const DEFAULT_GEMMA3N_VISION_HEADS: usize = 8;
const GEMMA3N_VISION_BLOCK_COUNT: usize = 128;
const DEFAULT_GEMMA3N_AUDIO_INTERMEDIATE: usize = 6144;

const MOBILENET_BLOCK_PREFIX: &str = "model.vision_tower.timm_model.blocks.";
const MOBILENET_BLOCK_SUFFIXES: &[(&str, Role)] = &[
    ("conv_exp.weight", Role::Matrix),
    ("bn1.weight", Role::Float),
    ("conv_pwl.weight", Role::Matrix),
    ("bn2.weight", Role::Float),
    ("dw_start.conv.weight", Role::Matrix),
    ("dw_start.bn.weight", Role::Float),
    ("dw_mid.conv.weight", Role::Matrix),
    ("dw_mid.bn.weight", Role::Float),
    ("pw_exp.conv.weight", Role::Matrix),
    ("pw_exp.bn.weight", Role::Float),
    ("pw_proj.conv.weight", Role::Matrix),
    ("pw_proj.bn.weight", Role::Float),
    ("layer_scale.gamma", Role::Float),
    ("attn.query.proj.weight", Role::Matrix),
    ("attn.key.proj.weight", Role::Matrix),
    ("attn.value.proj.weight", Role::Matrix),
    ("attn.output.proj.weight", Role::Matrix),
    ("attn.key.down_conv.weight", Role::Matrix),
    ("attn.key.norm.weight", Role::Float),
    ("attn.value.down_conv.weight", Role::Matrix),
    ("attn.value.norm.weight", Role::Float),
    ("norm.weight", Role::Float),
];

const GEMMA3N_AUDIO_BLOCK_ROLES: &[(&str, &str, Role)] = &[
    ("norm.weight", "layer_pre_norm.weight", Role::Float),
    ("attention.pre_attn_norm.weight", "ln1.weight", Role::Float),
    (
        "attention.attn.q_proj.weight",
        "attn_q.weight",
        Role::Matrix,
    ),
    (
        "attention.attn.k_proj.weight",
        "attn_k.weight",
        Role::Matrix,
    ),
    (
        "attention.attn.v_proj.weight",
        "attn_v.weight",
        Role::Matrix,
    ),
    ("attention.attn.per_dim_scale", "per_dim_scale", Role::Float),
    (
        "attention.attn.relative_position_embedding.pos_proj.weight",
        "linear_pos.weight",
        Role::Matrix,
    ),
    ("attention.post.weight", "attn_out.weight", Role::Matrix),
    ("attention.post_norm.weight", "ln2.weight", Role::Float),
    (
        "ffw_layer_start.pre_layer_norm.weight",
        "ffn_norm.weight",
        Role::Float,
    ),
    (
        "ffw_layer_start.ffw_layer_1.weight",
        "ffn_up.weight",
        Role::Matrix,
    ),
    (
        "ffw_layer_start.ffw_layer_2.weight",
        "ffn_down.weight",
        Role::Matrix,
    ),
    (
        "ffw_layer_start.post_layer_norm.weight",
        "ffn_post_norm.weight",
        Role::Float,
    ),
    (
        "lconv1d.pre_layer_norm.weight",
        "conv_norm.weight",
        Role::Float,
    ),
    (
        "lconv1d.linear_start.weight",
        "conv_pw1.weight",
        Role::Matrix,
    ),
    (
        "lconv1d.depthwise_conv1d.weight",
        "conv_dw.weight",
        Role::Float,
    ),
    ("lconv1d.conv_norm.weight", "norm_conv.weight", Role::Float),
    ("lconv1d.linear_end.weight", "conv_pw2.weight", Role::Matrix),
    (
        "ffw_layer_end.pre_layer_norm.weight",
        "ffn_norm_1.weight",
        Role::Float,
    ),
    (
        "ffw_layer_end.ffw_layer_1.weight",
        "ffn_up_1.weight",
        Role::Matrix,
    ),
    (
        "ffw_layer_end.ffw_layer_2.weight",
        "ffn_down_1.weight",
        Role::Matrix,
    ),
    (
        "ffw_layer_end.post_layer_norm.weight",
        "ffn_post_norm_1.weight",
        Role::Float,
    ),
];

pub fn gemma3_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let vision = checkpoint
        .config
        .get("vision_config")
        .context("Gemma 3 config has no `vision_config`")?;
    let image_size = req_usize(vision, &["image_size"], GEMMA3_FAMILY)?;
    let patch_size = req_usize(vision, &["patch_size"], GEMMA3_FAMILY)?;
    let layers = req_usize(
        vision,
        &["num_hidden_layers", "n_layers", "num_layers"],
        GEMMA3_FAMILY,
    )?;

    let mut spec = MmprojSpec::default();
    push_vision_header(
        &mut spec.metadata,
        &VisionHeader {
            projection_dim: text_hidden_size(&checkpoint.config, GEMMA3_FAMILY)?,
            image_size,
            patch_size,
            embedding_length: req_usize(vision, &["hidden_size"], GEMMA3_FAMILY)?,
            feed_forward_length: req_usize(vision, &["intermediate_size"], GEMMA3_FAMILY)?,
            block_count: layers,
            head_count: req_usize(vision, &["num_attention_heads"], GEMMA3_FAMILY)?,
            image_mean: preproc_f32_array(checkpoint, "image_mean", GEMMA3_FAMILY)?,
            image_std: preproc_f32_array(checkpoint, "image_std", GEMMA3_FAMILY)?,
        },
    );
    spec.metadata.extend([
        ("clip.projector_type".into(), Value::String("gemma3".into())),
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
        && scale != DEFAULT_GEMMA3_SCALE_FACTOR
    {
        spec.metadata.push((
            "clip.vision.projector.scale_factor".into(),
            Value::U32(scale as u32),
        ));
    }

    let vision_root = [
        "vision_tower.vision_model",
        "model.vision_tower.vision_model",
        "vision_model",
    ]
    .into_iter()
    .find(|root| checkpoint.contains(&format!("{root}.embeddings.patch_embedding.weight")))
    .context("Gemma 3 checkpoint has no vision patch embedding")?;

    push_linear(
        checkpoint,
        &mut spec.tensors,
        "v.patch_embd",
        &format!("{vision_root}.embeddings.patch_embedding"),
        Role::Float,
    );
    push_siglip_encoder(checkpoint, &mut spec.tensors, vision_root, layers);

    let proj_root = [
        "multi_modal_projector",
        "model.multi_modal_projector",
        "multimodal_projector",
    ]
    .into_iter()
    .find(|root| {
        checkpoint.contains(&format!("{root}.mm_input_projection_weight"))
            || checkpoint.contains(&format!("{root}.mm_input_projection.weight"))
    })
    .context("Gemma 3 checkpoint has no `multi_modal_projector`")?;

    let inp_proj = if checkpoint.contains(&format!("{proj_root}.mm_input_projection_weight")) {
        format!("{proj_root}.mm_input_projection_weight")
    } else {
        format!("{proj_root}.mm_input_projection.weight")
    };
    spec.tensors.push(MmprojTensor::new(
        "mm.input_projection.weight",
        Source::tensor(inp_proj),
        Role::Float16,
    ));
    spec.tensors.push(MmprojTensor::new(
        "mm.soft_emb_norm.weight",
        Source::tensor(format!("{proj_root}.mm_soft_emb_norm.weight")).add_scalar(1.0),
        Role::Float,
    ));

    Ok(spec)
}

pub fn gemma3n_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let vision = checkpoint
        .config
        .get("vision_config")
        .context("Gemma 3n config has no `vision_config`")?;
    let audio = checkpoint
        .config
        .get("audio_config")
        .context("Gemma 3n config has no `audio_config`")?;
    let text_hidden = text_hidden_size(&checkpoint.config, GEMMA3N_FAMILY)?;

    let image_size = checkpoint
        .preprocessor
        .as_ref()
        .and_then(|p| p.get("size"))
        .and_then(|s| opt_usize(s, &["height"]))
        .unwrap_or(DEFAULT_GEMMA3N_IMAGE_SIZE);
    let image_seq_length = checkpoint
        .preprocessor
        .as_ref()
        .and_then(|p| opt_usize(p, &["image_seq_length"]))
        .unwrap_or(DEFAULT_IMAGE_SEQ_LENGTH);
    if image_seq_length == 0 {
        bail!("Gemma 3n `image_seq_length` must be non-zero");
    }
    let patch_size = image_size / image_seq_length;
    let vision_hidden = req_usize(vision, &["hidden_size"], GEMMA3N_FAMILY)?;
    let vision_ffn = opt_usize(vision, &["intermediate_size"])
        .unwrap_or(DEFAULT_GEMMA3N_VISION_INTERMEDIATE)
        * 4;
    let vision_heads =
        opt_usize(vision, &["num_attention_heads"]).unwrap_or(DEFAULT_GEMMA3N_VISION_HEADS);

    let audio_hidden = req_usize(audio, &["hidden_size"], GEMMA3N_FAMILY)?;
    let audio_ffn =
        opt_usize(audio, &["intermediate_size"]).unwrap_or(DEFAULT_GEMMA3N_AUDIO_INTERMEDIATE);
    let audio_blocks = req_usize(audio, &["conf_num_hidden_layers"], GEMMA3N_FAMILY)?;
    let audio_heads = req_usize(audio, &["conf_num_attention_heads"], GEMMA3N_FAMILY)?;
    let mel_bins = req_usize(audio, &["input_feat_size"], GEMMA3N_FAMILY)?;

    let mut spec = MmprojSpec::default();
    push_vision_header(
        &mut spec.metadata,
        &VisionHeader {
            projection_dim: text_hidden,
            image_size,
            patch_size,
            embedding_length: vision_hidden,
            feed_forward_length: vision_ffn,
            block_count: GEMMA3N_VISION_BLOCK_COUNT,
            head_count: vision_heads,
            image_mean: vec![0.0, 0.0, 0.0],
            image_std: vec![1.0, 1.0, 1.0],
        },
    );
    push_audio_header(
        &mut spec.metadata,
        &AudioHeader {
            projection_dim: text_hidden,
            embedding_length: audio_hidden,
            feed_forward_length: audio_ffn,
            block_count: audio_blocks,
            head_count: audio_heads,
        },
    );
    spec.metadata.extend([
        (
            "clip.vision.projector_type".into(),
            Value::String("gemma3nv".into()),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            Value::F32(opt_f64(vision, &["layer_norm_eps"]).unwrap_or(DEFAULT_EPS) as f32),
        ),
        (
            "clip.audio.projector_type".into(),
            Value::String("gemma3na".into()),
        ),
        (
            "clip.audio.num_mel_bins".into(),
            Value::U32(mel_bins as u32),
        ),
        (
            "clip.audio.attention.layer_norm_epsilon".into(),
            Value::F32(DEFAULT_AUDIO_EPS),
        ),
    ]);

    for (dst, src, role) in [
        (
            "mm.embedding.weight",
            "model.embed_vision.embedding.weight",
            Role::Matrix,
        ),
        (
            "mm.hard_emb_norm.weight",
            "model.embed_vision.hard_embedding_norm.weight",
            Role::Float,
        ),
        (
            "mm.soft_emb_norm.weight",
            "model.embed_vision.soft_embedding_norm.weight",
            Role::Float,
        ),
        (
            "mm.input_projection.weight",
            "model.embed_vision.embedding_projection.weight",
            Role::Matrix,
        ),
        (
            "mm.a.embedding.weight",
            "model.embed_audio.embedding.weight",
            Role::Matrix,
        ),
        (
            "mm.a.hard_emb_norm.weight",
            "model.embed_audio.hard_embedding_norm.weight",
            Role::Float,
        ),
        (
            "mm.a.soft_emb_norm.weight",
            "model.embed_audio.soft_embedding_norm.weight",
            Role::Float,
        ),
        (
            "mm.a.input_projection.weight",
            "model.embed_audio.embedding_projection.weight",
            Role::Matrix,
        ),
    ] {
        spec.tensors
            .push(MmprojTensor::new(dst, Source::tensor(src), role));
    }

    let timm = "model.vision_tower.timm_model";
    spec.tensors.push(MmprojTensor::new(
        "v.conv_stem.conv.weight",
        Source::tensor(format!("{timm}.conv_stem.conv.weight")),
        Role::Float,
    ));
    let stem_bias = format!("{timm}.conv_stem.conv.bias");
    if checkpoint.contains(&stem_bias) {
        let shape = checkpoint.shape(&stem_bias)?;
        let c = shape.first().copied().context("empty conv_stem bias")?;
        spec.tensors.push(MmprojTensor::new(
            "v.conv_stem.conv.bias",
            Source::tensor(stem_bias).reshape(vec![1, c, 1, 1]),
            Role::Float,
        ));
    }
    spec.tensors.push(MmprojTensor::new(
        "v.conv_stem.bn.weight",
        Source::tensor(format!("{timm}.conv_stem.bn.weight")),
        Role::Float,
    ));
    for (suffix, role) in [
        ("msfa.ffn.pw_exp.conv.weight", Role::Matrix),
        ("msfa.ffn.pw_exp.bn.weight", Role::Float),
        ("msfa.ffn.pw_proj.conv.weight", Role::Matrix),
        ("msfa.ffn.pw_proj.bn.weight", Role::Float),
        ("msfa.norm.weight", Role::Float),
    ] {
        spec.tensors.push(MmprojTensor::new(
            format!("v.{suffix}"),
            Source::tensor(format!("{timm}.{suffix}")),
            role,
        ));
    }

    for name in checkpoint.tensor_names() {
        let Some(rest) = name.strip_prefix(MOBILENET_BLOCK_PREFIX) else {
            continue;
        };
        let mut parts = rest.splitn(3, '.');
        let (Some(stage), Some(block), Some(suffix)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let Some(&(_, role)) = MOBILENET_BLOCK_SUFFIXES
            .iter()
            .find(|&&(candidate, _)| candidate == suffix)
        else {
            bail!("Gemma 3n: unrecognized MobileNetV5 block tensor `{name}`");
        };
        spec.tensors.push(MmprojTensor::new(
            format!("v.blk.{stage}.{block}.{suffix}"),
            Source::tensor(name.as_str()),
            role,
        ));
    }

    let subsample = "model.audio_tower.subsample_conv_projection";
    for idx in 0..2 {
        spec.tensors.push(MmprojTensor::new(
            format!("a.conv1d.{idx}.weight"),
            Source::tensor(format!("{subsample}.conv_{idx}.conv.weight")),
            Role::Float,
        ));
        let norm = format!("{subsample}.conv_{idx}.norm.weight");
        if checkpoint.contains(&norm) {
            spec.tensors.push(MmprojTensor::new(
                format!("a.conv1d.{idx}.norm.weight"),
                Source::tensor(norm),
                Role::Float,
            ));
        }
    }
    spec.tensors.push(MmprojTensor::new(
        "a.pre_encode.out.weight",
        Source::tensor(format!("{subsample}.input_proj_linear.weight")),
        Role::Float16,
    ));

    for layer in 0..audio_blocks {
        let src_prefix = format!("model.audio_tower.conformer.{layer}");
        let dst_prefix = format!("a.blk.{layer}");
        for &(src_suffix, dst_suffix, role) in GEMMA3N_AUDIO_BLOCK_ROLES {
            spec.tensors.push(MmprojTensor::new(
                format!("{dst_prefix}.{dst_suffix}"),
                Source::tensor(format!("{src_prefix}.{src_suffix}")),
                role,
            ));
        }
        for (src_suffix, dst_suffix) in [
            ("ffw_layer_start.post_layer_scale", "ffn_scale"),
            ("ffw_layer_end.post_layer_scale", "ffn_scale_1"),
        ] {
            let src = format!("{src_prefix}.{src_suffix}");
            if checkpoint.contains(&src) {
                spec.tensors.push(MmprojTensor::new(
                    format!("{dst_prefix}.{dst_suffix}"),
                    Source::tensor(src),
                    Role::Float,
                ));
            }
        }
    }

    Ok(spec)
}

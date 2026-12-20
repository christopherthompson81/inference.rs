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

const GEMMA4_FAMILY: &str = "Gemma 4";
const GEMMA4_COMPAT_IMAGE_SIZE: usize = 224;
const GEMMA4_DEFAULT_MEL_BINS: usize = 128;
const CLIP_BOUNDS: [&str; 4] = ["input_min", "input_max", "output_min", "output_max"];

fn push_clippable_linear(
    checkpoint: &Checkpoint,
    tensors: &mut Vec<MmprojTensor>,
    gguf_base: &str,
    src_base: &str,
) {
    let linear_w = format!("{src_base}.linear.weight");
    let plain_w = format!("{src_base}.weight");
    if checkpoint.contains(&linear_w) {
        tensors.push(MmprojTensor::new(
            format!("{gguf_base}.weight"),
            Source::tensor(linear_w),
            Role::Matrix,
        ));
    } else if checkpoint.contains(&plain_w) {
        tensors.push(MmprojTensor::new(
            format!("{gguf_base}.weight"),
            Source::tensor(plain_w),
            Role::Matrix,
        ));
    }
    for suffix in CLIP_BOUNDS {
        let name = format!("{src_base}.{suffix}");
        if checkpoint.contains(&name) {
            tensors.push(MmprojTensor::new(
                format!("{gguf_base}.{suffix}"),
                Source::tensor(name).unsqueeze_scalar(),
                Role::Float,
            ));
        }
    }
}

pub fn gemma4_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let vision = checkpoint
        .config
        .get("vision_config")
        .context("Gemma 4 config has no `vision_config`")?;
    let audio = checkpoint
        .config
        .get("audio_config")
        .filter(|v| v.is_object());
    let text_hidden = text_hidden_size(&checkpoint.config, GEMMA4_FAMILY)?;

    let v_layers = req_usize(vision, &["num_hidden_layers", "n_layers"], GEMMA4_FAMILY)?;
    let hidden_act = vision
        .get("hidden_activation")
        .and_then(|v| v.as_str())
        .unwrap_or("gelu_pytorch_tanh");
    if hidden_act != "gelu_pytorch_tanh" {
        bail!(
            "{GEMMA4_FAMILY}: expected hidden_activation=gelu_pytorch_tanh, found `{hidden_act}`"
        );
    }

    let mut spec = MmprojSpec::default();
    push_vision_header(
        &mut spec.metadata,
        &VisionHeader {
            projection_dim: text_hidden,
            image_size: GEMMA4_COMPAT_IMAGE_SIZE,
            patch_size: req_usize(vision, &["patch_size"], GEMMA4_FAMILY)?,
            embedding_length: req_usize(vision, &["hidden_size"], GEMMA4_FAMILY)?,
            feed_forward_length: req_usize(vision, &["intermediate_size"], GEMMA4_FAMILY)?,
            block_count: v_layers,
            head_count: req_usize(vision, &["num_attention_heads"], GEMMA4_FAMILY)?,
            image_mean: preproc_f32_array(checkpoint, "image_mean", GEMMA4_FAMILY)?,
            image_std: preproc_f32_array(checkpoint, "image_std", GEMMA4_FAMILY)?,
        },
    );

    let audio_layers = if let Some(a) = audio {
        let a_hidden = req_usize(a, &["hidden_size"], GEMMA4_FAMILY)?;
        let a_layers = req_usize(a, &["num_hidden_layers", "n_layers"], GEMMA4_FAMILY)?;
        let a_heads = req_usize(a, &["num_attention_heads"], GEMMA4_FAMILY)?;
        push_audio_header(
            &mut spec.metadata,
            &AudioHeader {
                projection_dim: text_hidden,
                embedding_length: a_hidden,
                feed_forward_length: a_hidden * 4,
                block_count: a_layers,
                head_count: a_heads,
            },
        );
        Some(a_layers)
    } else {
        None
    };

    spec.metadata.extend([
        (
            "clip.vision.projector_type".into(),
            Value::String("gemma4v".into()),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            Value::F32(opt_f64(vision, &["layer_norm_eps"]).unwrap_or(DEFAULT_EPS) as f32),
        ),
        ("clip.use_gelu".into(), Value::Bool(true)),
    ]);
    if let Some(a) = audio {
        let mel = opt_usize(a, &["input_feat_size"]).unwrap_or(GEMMA4_DEFAULT_MEL_BINS);
        spec.metadata.extend([
            (
                "clip.audio.projector_type".into(),
                Value::String("gemma4a".into()),
            ),
            ("clip.audio.num_mel_bins".into(), Value::U32(mel as u32)),
            (
                "clip.audio.attention.layer_norm_epsilon".into(),
                Value::F32(opt_f64(a, &["layer_norm_eps"]).unwrap_or(DEFAULT_EPS) as f32),
            ),
        ]);
    }

    // Vision tensors
    spec.tensors.push(MmprojTensor::new(
        "mm.input_projection.weight",
        Source::tensor("model.embed_vision.embedding_projection.weight"),
        Role::Matrix,
    ));
    let patch_src = "model.vision_tower.patch_embedder.input_proj.weight";
    let patch_shape = checkpoint.shape(patch_src)?;
    if patch_shape.len() != 2 || !patch_shape[1].is_multiple_of(3) {
        bail!("{GEMMA4_FAMILY}: unexpected patch embedding shape {patch_shape:?}");
    }
    let ps = (patch_shape[1] / 3).isqrt();
    spec.tensors.push(MmprojTensor::new(
        "v.patch_embd.weight",
        Source::tensor(patch_src)
            .reshape(vec![patch_shape[0], ps, ps, 3])
            .permute(vec![0, 3, 1, 2]),
        Role::PatchConv,
    ));
    spec.tensors.push(MmprojTensor::new(
        "v.position_embd.weight",
        Source::tensor("model.vision_tower.patch_embedder.position_embedding_table"),
        Role::Float,
    ));
    for (src, dst) in [
        ("model.vision_tower.std_bias", "v.std_bias"),
        ("model.vision_tower.std_scale", "v.std_scale"),
    ] {
        if checkpoint.contains(src) {
            spec.tensors
                .push(MmprojTensor::new(dst, Source::tensor(src), Role::Float));
        }
    }

    for layer in 0..v_layers {
        let src = format!("model.vision_tower.encoder.layers.{layer}");
        let dst = format!("v.blk.{layer}");
        for (hf, gguf) in [
            ("self_attn.q_proj", "attn_q"),
            ("self_attn.k_proj", "attn_k"),
            ("self_attn.v_proj", "attn_v"),
            ("self_attn.o_proj", "attn_out"),
            ("mlp.gate_proj", "ffn_gate"),
            ("mlp.up_proj", "ffn_up"),
            ("mlp.down_proj", "ffn_down"),
        ] {
            push_clippable_linear(
                checkpoint,
                &mut spec.tensors,
                &format!("{dst}.{gguf}"),
                &format!("{src}.{hf}"),
            );
        }
        for (hf, gguf) in [
            ("self_attn.q_norm.weight", "attn_q_norm.weight"),
            ("self_attn.k_norm.weight", "attn_k_norm.weight"),
            ("input_layernorm.weight", "ln1.weight"),
            ("post_attention_layernorm.weight", "attn_post_norm.weight"),
            ("pre_feedforward_layernorm.weight", "ln2.weight"),
            ("post_feedforward_layernorm.weight", "ffn_post_norm.weight"),
            ("layer_scalar", "out_scale.weight"),
        ] {
            let full = format!("{src}.{hf}");
            if checkpoint.contains(&full) {
                spec.tensors.push(MmprojTensor::new(
                    format!("{dst}.{gguf}"),
                    Source::tensor(full).unsqueeze_scalar(),
                    Role::Float,
                ));
            }
        }
    }

    // Audio tensors (optional)
    if let Some(a_layers) = audio_layers {
        spec.tensors.push(MmprojTensor::new(
            "mm.a.input_projection.weight",
            Source::tensor("model.embed_audio.embedding_projection.weight"),
            Role::Matrix,
        ));
        let sub = "model.audio_tower.subsample_conv_projection";
        for idx in 0..2 {
            spec.tensors.push(MmprojTensor::new(
                format!("a.conv1d.{idx}.weight"),
                Source::tensor(format!("{sub}.layer{idx}.conv.weight")),
                Role::Float,
            ));
            spec.tensors.push(MmprojTensor::new(
                format!("a.conv1d.{idx}.norm.weight"),
                Source::tensor(format!("{sub}.layer{idx}.norm.weight")),
                Role::Float,
            ));
        }
        spec.tensors.push(MmprojTensor::new(
            "a.input_projection.weight",
            Source::tensor(format!("{sub}.input_proj_linear.weight")),
            Role::Float,
        ));
        push_linear(
            checkpoint,
            &mut spec.tensors,
            "a.pre_encode.out",
            "model.audio_tower.output_proj",
            Role::Matrix,
        );

        for layer in 0..a_layers {
            let src = format!("model.audio_tower.layers.{layer}");
            let dst = format!("a.blk.{layer}");
            for (hf, gguf) in [
                ("self_attn.q_proj", "attn_q"),
                ("self_attn.k_proj", "attn_k"),
                ("self_attn.v_proj", "attn_v"),
                ("self_attn.post", "attn_out"),
                ("feed_forward1.ffw_layer_1", "ffn_up"),
                ("feed_forward1.ffw_layer_2", "ffn_down"),
                ("feed_forward2.ffw_layer_1", "ffn_up_1"),
                ("feed_forward2.ffw_layer_2", "ffn_down_1"),
                ("lconv1d.linear_start", "conv_pw1"),
                ("lconv1d.linear_end", "conv_pw2"),
            ] {
                push_clippable_linear(
                    checkpoint,
                    &mut spec.tensors,
                    &format!("{dst}.{gguf}"),
                    &format!("{src}.{hf}"),
                );
            }
            spec.tensors.push(MmprojTensor::new(
                format!("{dst}.attn_k_rel.weight"),
                Source::tensor(format!("{src}.self_attn.relative_k_proj.weight")),
                Role::Matrix,
            ));
            for (hf, gguf) in [
                ("norm_pre_attn.weight", "attn_pre_norm.weight"),
                ("norm_post_attn.weight", "attn_post_norm.weight"),
                ("norm_out.weight", "ln2.weight"),
                ("feed_forward1.pre_layer_norm.weight", "ffn_norm.weight"),
                (
                    "feed_forward1.post_layer_norm.weight",
                    "ffn_post_norm.weight",
                ),
                ("feed_forward2.pre_layer_norm.weight", "ffn_norm_1.weight"),
                (
                    "feed_forward2.post_layer_norm.weight",
                    "ffn_post_norm_1.weight",
                ),
                ("lconv1d.pre_layer_norm.weight", "conv_norm.weight"),
                ("lconv1d.conv_norm.weight", "norm_conv.weight"),
            ] {
                spec.tensors.push(MmprojTensor::new(
                    format!("{dst}.{gguf}"),
                    Source::tensor(format!("{src}.{hf}")),
                    Role::Float,
                ));
            }
            for (hf, gguf) in [
                ("self_attn.per_dim_scale", "per_dim_scale.weight"),
                ("self_attn.per_dim_key_scale", "per_dim_k_scale.weight"),
            ] {
                let full = format!("{src}.{hf}");
                if checkpoint.contains(&full) {
                    spec.tensors.push(MmprojTensor::new(
                        format!("{dst}.{gguf}"),
                        Source::tensor(full).softplus(),
                        Role::Float,
                    ));
                }
            }
            let dw = format!("{src}.lconv1d.depthwise_conv1d.weight");
            let dw_shape = checkpoint.shape(&dw)?;
            let dw_src = if dw_shape.len() >= 3 && dw_shape[1] == 1 {
                Source::tensor(dw).reshape(vec![dw_shape[0], dw_shape[2]])
            } else {
                Source::tensor(dw)
            };
            spec.tensors.push(MmprojTensor::new(
                format!("{dst}.conv_dw.weight"),
                dw_src,
                Role::Float,
            ));
        }
    }

    Ok(spec)
}

pub fn gemma4_unified_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let vision = checkpoint
        .config
        .get("vision_config")
        .context("Gemma 4 Unified config has no `vision_config`")?;
    let audio = checkpoint
        .config
        .get("audio_config")
        .context("Gemma 4 Unified config has no `audio_config`")?;
    let text_hidden = text_hidden_size(&checkpoint.config, GEMMA4_FAMILY)?;
    let patch_size = req_usize(vision, &["patch_size"], GEMMA4_FAMILY)?;
    let model_patch_size = opt_usize(vision, &["model_patch_size"])
        .unwrap_or_else(|| patch_size * opt_usize(vision, &["pooling_kernel_size"]).unwrap_or(1));
    let mel = opt_usize(audio, &["input_feat_size"]).unwrap_or(GEMMA4_DEFAULT_MEL_BINS);

    let mut spec = MmprojSpec::default();
    push_vision_header(
        &mut spec.metadata,
        &VisionHeader {
            projection_dim: text_hidden,
            image_size: GEMMA4_COMPAT_IMAGE_SIZE,
            patch_size,
            embedding_length: req_usize(vision, &["mm_embed_dim"], GEMMA4_FAMILY)?,
            feed_forward_length: 0,
            block_count: opt_usize(vision, &["num_hidden_layers"]).unwrap_or(0),
            head_count: 0,
            image_mean: preproc_f32_array(checkpoint, "image_mean", GEMMA4_FAMILY)?,
            image_std: preproc_f32_array(checkpoint, "image_std", GEMMA4_FAMILY)?,
        },
    );
    push_audio_header(
        &mut spec.metadata,
        &AudioHeader {
            projection_dim: text_hidden,
            embedding_length: req_usize(audio, &["audio_embed_dim"], GEMMA4_FAMILY)?,
            feed_forward_length: 0,
            block_count: opt_usize(audio, &["num_hidden_layers"]).unwrap_or(0),
            head_count: 0,
        },
    );
    spec.metadata.extend([
        (
            "clip.vision.projector_type".into(),
            Value::String("gemma4uv".into()),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            Value::F32(opt_f64(vision, &["layer_norm_eps"]).unwrap_or(DEFAULT_EPS) as f32),
        ),
        ("clip.use_gelu".into(), Value::Bool(true)),
        (
            "clip.audio.projector_type".into(),
            Value::String("gemma4ua".into()),
        ),
        ("clip.audio.num_mel_bins".into(), Value::U32(mel as u32)),
        (
            "clip.audio.attention.layer_norm_epsilon".into(),
            Value::F32(opt_f64(audio, &["layer_norm_eps"]).unwrap_or(DEFAULT_EPS) as f32),
        ),
    ]);

    spec.tensors.push(MmprojTensor::new(
        "mm.input_projection.weight",
        Source::tensor("model.embed_vision.embedding_projection.weight"),
        Role::Matrix,
    ));
    spec.tensors.push(MmprojTensor::new(
        "mm.a.input_projection.weight",
        Source::tensor("model.embed_audio.embedding_projection.weight"),
        Role::Matrix,
    ));

    let p = model_patch_size;
    let patch_w = "model.vision_embedder.patch_dense.weight";
    let pw_shape = checkpoint.shape(patch_w)?;
    spec.tensors.push(MmprojTensor::new(
        "v.patch_embd.weight",
        Source::tensor(patch_w)
            .reshape(vec![pw_shape[0], p, p, 3])
            .permute(vec![0, 3, 1, 2])
            .reshape(pw_shape),
        Role::PatchConv,
    ));
    let patch_b = "model.vision_embedder.patch_dense.bias";
    if checkpoint.contains(patch_b) {
        spec.tensors.push(MmprojTensor::new(
            "v.patch_embd.bias",
            Source::tensor(patch_b),
            Role::Float,
        ));
    }
    for suffix in ["weight", "bias"] {
        let ln1 = format!("model.vision_embedder.patch_ln1.{suffix}");
        if checkpoint.contains(&ln1) {
            let s = checkpoint.shape(&ln1)?;
            spec.tensors.push(MmprojTensor::new(
                format!("v.patch_norm.1.{suffix}"),
                Source::tensor(ln1)
                    .reshape(vec![p, p, 3])
                    .permute(vec![2, 0, 1])
                    .reshape(s),
                Role::Float,
            ));
        }
    }
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "v.patch_norm.2",
        "model.vision_embedder.patch_ln2",
        Role::Float,
    );
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "v.patch_norm.3",
        "model.vision_embedder.pos_norm",
        Role::Float,
    );
    spec.tensors.push(MmprojTensor::new(
        "v.position_embd.weight",
        Source::tensor("model.vision_embedder.pos_embedding").permute(vec![1, 0, 2]),
        Role::Float,
    ));

    Ok(spec)
}

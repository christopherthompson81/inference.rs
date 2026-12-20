//! Granite 4 Vision (`granite4_vision`) and Granite Speech / Speech Plus (`granite_speech`) mmproj specs.

use anyhow::{Context, Result, bail};
use inference_tensor::quantized::gguf_file::Value;

use super::{
    AudioHeader, Checkpoint, MmprojSpec, MmprojTensor, Role, Source, VisionHeader, i32_array,
    opt_f64, opt_usize, preproc_f32_array, push_audio_header, push_linear, push_siglip_encoder,
    push_vision_header, req_usize, text_hidden_size,
};

const VISION_FAMILY: &str = "Granite 4 Vision";
const SPEECH_FAMILY: &str = "Granite Speech";
const DEFAULT_VISION_EPS: f64 = 1e-6;
const DEFAULT_VISION_PREPROC_SIZE: usize = 384;
const SPEECH_EPS: f32 = 1e-5;
const BATCH_NORM_EPS: f64 = 1e-5;

const QFORMER_ROLES: &[(&str, &str, Role)] = &[
    ("attention.attention.query", "self_attn_q", Role::Matrix),
    ("attention.attention.key", "self_attn_k", Role::Matrix),
    ("attention.attention.value", "self_attn_v", Role::Matrix),
    ("attention.output.dense", "self_attn_out", Role::Matrix),
    ("attention.output.LayerNorm", "self_attn_norm", Role::Float),
    (
        "crossattention.attention.query",
        "cross_attn_q",
        Role::Matrix,
    ),
    ("crossattention.attention.key", "cross_attn_k", Role::Matrix),
    (
        "crossattention.attention.value",
        "cross_attn_v",
        Role::Matrix,
    ),
    (
        "crossattention.output.dense",
        "cross_attn_out",
        Role::Matrix,
    ),
    (
        "crossattention.output.LayerNorm",
        "cross_attn_norm",
        Role::Float,
    ),
    ("intermediate_query.dense", "ffn_up", Role::Matrix),
    ("output_query.dense", "ffn_down", Role::Matrix),
    ("output_query.LayerNorm", "ffn_norm", Role::Float),
];

fn push_qformer_layer(
    checkpoint: &Checkpoint,
    tensors: &mut Vec<MmprojTensor>,
    src_root: &str,
    dst_root: &str,
) {
    for &(hf, gguf, role) in QFORMER_ROLES {
        push_linear(
            checkpoint,
            tensors,
            &format!("{dst_root}.{gguf}"),
            &format!("{src_root}.{hf}"),
            role,
        );
    }
}

fn normalized_projector_map(
    config: &serde_json::Value,
    n_vision_layers: usize,
) -> Result<Vec<(i32, i32, &'static str, usize)>> {
    let n_text_layers = req_usize(
        &config["text_config"],
        &["num_hidden_layers"],
        VISION_FAMILY,
    )? as i32;
    let n_vis = n_vision_layers as i32;
    let mut entries: Vec<(i32, i32, &'static str, usize)> = Vec::new();

    if let Some(arr) = config.get("deepstack_layer_map").and_then(|v| v.as_array()) {
        let mut pairs = arr
            .iter()
            .map(|pair| -> Result<(i32, i32)> {
                let p = pair
                    .as_array()
                    .context("Granite 4 Vision `deepstack_layer_map` entry must be a pair")?;
                if p.len() != 2 {
                    bail!("Granite 4 Vision `deepstack_layer_map` entry must have 2 elements");
                }
                Ok((
                    p[0].as_i64().context("non-int vision layer")? as i32,
                    p[1].as_i64().context("non-int llm layer")? as i32,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        pairs.sort();
        for (idx, (mut vis, mut llm)) in pairs.into_iter().enumerate() {
            if vis < 0 {
                vis += n_vis;
            }
            if llm < 0 {
                llm += n_text_layers;
            }
            entries.push((vis, llm, "layerwise", idx));
        }
    }

    if let Some(arr) = config
        .get("spatial_target_layers")
        .and_then(|v| v.as_array())
    {
        let mut spatial_vis = config
            .get("spatial_vision_layer")
            .and_then(|v| v.as_i64())
            .unwrap_or(-1) as i32;
        if spatial_vis < 0 {
            spatial_vis += n_vis;
        }
        for (idx, v) in arr.iter().enumerate() {
            let llm = v.as_i64().context("non-int spatial target layer")? as i32;
            entries.push((spatial_vis, llm, "spatial", idx));
        }
    }

    entries.sort_by_key(|&(_, llm, _, _)| llm);
    Ok(entries)
}

pub fn granite4_vision_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let vision = checkpoint
        .config
        .get("vision_config")
        .context("Granite 4 Vision config has no `vision_config`")?;
    let image_size = req_usize(vision, &["image_size"], VISION_FAMILY)?;
    let layers = req_usize(vision, &["num_hidden_layers", "n_layers"], VISION_FAMILY)?;
    let proj_map = normalized_projector_map(&checkpoint.config, layers)?;

    let ds_rate = checkpoint.config["downsample_rate"]
        .as_str()
        .context("Granite 4 Vision config has no `downsample_rate`")?;
    let (q_str, w_str) = ds_rate
        .split_once('/')
        .with_context(|| format!("invalid Granite 4 Vision `downsample_rate`: {ds_rate}"))?;
    let query_side: usize = q_str.parse()?;
    let window_side: usize = w_str.parse()?;

    let feature_layers: Vec<i32> = proj_map.iter().map(|&(v, _, _, _)| v).collect();
    let spatial_offsets: Vec<i32> = proj_map
        .iter()
        .map(|&(_, _, kind, idx)| if kind == "spatial" { idx as i32 } else { -1 })
        .collect();

    let mut spec = MmprojSpec::default();
    push_vision_header(
        &mut spec.metadata,
        &VisionHeader {
            projection_dim: text_hidden_size(&checkpoint.config, VISION_FAMILY)?,
            image_size,
            patch_size: req_usize(vision, &["patch_size"], VISION_FAMILY)?,
            embedding_length: req_usize(vision, &["hidden_size"], VISION_FAMILY)?,
            feed_forward_length: req_usize(vision, &["intermediate_size"], VISION_FAMILY)?,
            block_count: layers,
            head_count: req_usize(vision, &["num_attention_heads"], VISION_FAMILY)?,
            image_mean: preproc_f32_array(checkpoint, "image_mean", VISION_FAMILY)?,
            image_std: preproc_f32_array(checkpoint, "image_std", VISION_FAMILY)?,
        },
    );
    spec.metadata.extend([
        (
            "clip.projector_type".into(),
            Value::String("granite4_vision".into()),
        ),
        (
            "clip.vision.attention.layer_norm_epsilon".into(),
            Value::F32(opt_f64(vision, &["layer_norm_eps"]).unwrap_or(DEFAULT_VISION_EPS) as f32),
        ),
        ("clip.use_gelu".into(), Value::Bool(true)),
        (
            "clip.vision.preproc_image_size".into(),
            Value::U32(
                opt_usize(vision, &["image_size"]).unwrap_or(DEFAULT_VISION_PREPROC_SIZE) as u32,
            ),
        ),
        (
            "clip.vision.projector.query_side".into(),
            Value::U32(query_side as u32),
        ),
        (
            "clip.vision.projector.window_side".into(),
            Value::U32(window_side as u32),
        ),
    ]);
    if !feature_layers.is_empty() {
        spec.metadata.push((
            "clip.vision.feature_layer".into(),
            i32_array(&feature_layers),
        ));
    }
    if !spatial_offsets.is_empty() {
        spec.metadata.push((
            "clip.vision.projector.spatial_offsets".into(),
            i32_array(&spatial_offsets),
        ));
    }
    if let Some(pinpoints) = checkpoint
        .config
        .get("image_grid_pinpoints")
        .and_then(|v| v.as_array())
        && !pinpoints.is_empty()
    {
        let mut flat = Vec::with_capacity(pinpoints.len() * 2);
        for pair in pinpoints {
            let p = pair
                .as_array()
                .context("Granite 4 Vision `image_grid_pinpoints` entry must be [h, w]")?;
            if p.len() != 2 {
                bail!("Granite 4 Vision `image_grid_pinpoints` entry must have 2 elements");
            }
            let h = p[0].as_i64().context("non-int pinpoint height")? as i32;
            let w = p[1].as_i64().context("non-int pinpoint width")? as i32;
            flat.push(w);
            flat.push(h);
        }
        spec.metadata
            .push(("clip.vision.image_grid_pinpoints".into(), i32_array(&flat)));
    }

    let vision_root = "model.vision_tower.vision_model";
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "v.patch_embd",
        &format!("{vision_root}.embeddings.patch_embedding"),
        Role::PatchConv,
    );
    push_siglip_encoder(checkpoint, &mut spec.tensors, vision_root, layers);

    if checkpoint.contains("model.image_newline") {
        spec.tensors.push(MmprojTensor::new(
            "v.image_newline",
            Source::tensor("model.image_newline"),
            Role::Float,
        ));
    }

    for (proj_idx, &(_, _, kind, type_idx)) in proj_map.iter().enumerate() {
        let src = format!("model.{kind}_projectors.{type_idx}");
        let dst = format!("v.proj_blk.{proj_idx}");
        push_linear(
            checkpoint,
            &mut spec.tensors,
            &format!("{dst}.norm"),
            &format!("{src}.norm"),
            Role::Float,
        );
        push_linear(
            checkpoint,
            &mut spec.tensors,
            &format!("{dst}.linear"),
            &format!("{src}.out_linear"),
            Role::Matrix,
        );
        push_linear(
            checkpoint,
            &mut spec.tensors,
            &format!("{dst}.post_norm"),
            &format!("{src}.qformer.layernorm"),
            Role::Float,
        );
        spec.tensors.push(MmprojTensor::new(
            format!("{dst}.query"),
            Source::tensor(format!("{src}.query")),
            Role::Float,
        ));
        spec.tensors.push(MmprojTensor::new(
            format!("{dst}.img_pos"),
            Source::tensor(format!("{src}.image_positions")),
            Role::Float,
        ));
        push_qformer_layer(
            checkpoint,
            &mut spec.tensors,
            &format!("{src}.qformer.encoder.layer.0"),
            &dst,
        );
    }

    Ok(spec)
}

pub fn granite_speech_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    granite_speech_spec_inner(checkpoint, false)
}

pub fn granite_speech_plus_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    granite_speech_spec_inner(checkpoint, true)
}

fn granite_speech_spec_inner(checkpoint: &Checkpoint, is_plus: bool) -> Result<MmprojSpec> {
    let enc = checkpoint
        .config
        .get("encoder_config")
        .context("Granite Speech config has no `encoder_config`")?;
    let proj = checkpoint
        .config
        .get("projector_config")
        .context("Granite Speech config has no `projector_config`")?;

    let hidden_dim = req_usize(enc, &["hidden_dim"], SPEECH_FAMILY)?;
    let ff_mult = req_usize(enc, &["feedforward_mult"], SPEECH_FAMILY)?;
    let layers = req_usize(enc, &["num_layers"], SPEECH_FAMILY)?;
    let heads = req_usize(enc, &["num_heads"], SPEECH_FAMILY)?;

    let mut spec = MmprojSpec::default();
    push_audio_header(
        &mut spec.metadata,
        &AudioHeader {
            projection_dim: text_hidden_size(&checkpoint.config, SPEECH_FAMILY)?,
            embedding_length: hidden_dim,
            feed_forward_length: hidden_dim * ff_mult,
            block_count: layers,
            head_count: heads,
        },
    );
    spec.metadata.extend([
        (
            "clip.projector_type".into(),
            Value::String("granite_speech".into()),
        ),
        (
            "clip.audio.num_mel_bins".into(),
            Value::U32(req_usize(enc, &["input_dim"], SPEECH_FAMILY)? as u32),
        ),
        (
            "clip.audio.attention.layer_norm_epsilon".into(),
            Value::F32(SPEECH_EPS),
        ),
        (
            "clip.audio.chunk_size".into(),
            Value::U32(req_usize(enc, &["context_size"], SPEECH_FAMILY)? as u32),
        ),
        (
            "clip.audio.conv_kernel_size".into(),
            Value::U32(req_usize(enc, &["conv_kernel_size"], SPEECH_FAMILY)? as u32),
        ),
        (
            "clip.audio.max_pos_emb".into(),
            Value::U32(req_usize(enc, &["max_pos_emb"], SPEECH_FAMILY)? as u32),
        ),
        (
            "clip.audio.projector.window_size".into(),
            Value::U32(req_usize(&checkpoint.config, &["window_size"], SPEECH_FAMILY)? as u32),
        ),
        (
            "clip.audio.projector.downsample_rate".into(),
            Value::U32(req_usize(&checkpoint.config, &["downsample_rate"], SPEECH_FAMILY)? as u32),
        ),
        (
            "clip.audio.projector.head_count".into(),
            Value::U32(req_usize(proj, &["num_attention_heads"], SPEECH_FAMILY)? as u32),
        ),
    ]);

    if is_plus
        && let Some(arr) = enc.get("cat_hidden_layers").and_then(|v| v.as_array())
        && !arr.is_empty()
    {
        let feature_layers = arr
            .iter()
            .map(|v| {
                v.as_i64()
                    .map(|x| x as i32)
                    .context("non-int cat_hidden_layers")
            })
            .collect::<Result<Vec<_>>>()?;
        let expected_dim = hidden_dim * (feature_layers.len() + 1);
        let proj_dim = req_usize(proj, &["encoder_hidden_size"], SPEECH_FAMILY)?;
        if proj_dim != expected_dim {
            bail!(
                "{SPEECH_FAMILY}: projector encoder_hidden_size ({proj_dim}) != expected concatenated dimension ({expected_dim})"
            );
        }
        spec.metadata.push((
            "clip.audio.feature_layer".into(),
            i32_array(&feature_layers),
        ));
    }

    push_linear(
        checkpoint,
        &mut spec.tensors,
        "a.input_projection",
        "encoder.input_linear",
        Role::Matrix,
    );
    for (gguf, hf) in [
        ("a.enc_ctc_out", "encoder.out"),
        ("a.enc_ctc_out_mid", "encoder.out_mid"),
    ] {
        if checkpoint.contains(&format!("{hf}.weight")) {
            push_linear(checkpoint, &mut spec.tensors, gguf, hf, Role::Matrix);
        }
    }

    for layer in 0..layers {
        let src = format!("encoder.layers.{layer}");
        let dst = format!("a.blk.{layer}");
        for (gguf, hf, role) in [
            ("ln1", "attn.pre_norm", Role::Float),
            ("attn_q", "attn.to_q", Role::Matrix),
            ("attn_out", "attn.to_out", Role::Matrix),
            ("ffn_norm", "ff1.pre_norm", Role::Float),
            ("ffn_up", "ff1.up_proj", Role::Matrix),
            ("ffn_down", "ff1.down_proj", Role::Matrix),
            ("ffn_norm_1", "ff2.pre_norm", Role::Float),
            ("ffn_up_1", "ff2.up_proj", Role::Matrix),
            ("ffn_down_1", "ff2.down_proj", Role::Matrix),
            ("norm_conv", "conv.norm", Role::Float),
            ("ln2", "post_norm", Role::Float),
        ] {
            push_linear(
                checkpoint,
                &mut spec.tensors,
                &format!("{dst}.{gguf}"),
                &format!("{src}.{hf}"),
                role,
            );
        }

        let kv = format!("{src}.attn.to_kv.weight");
        let kv_shape = checkpoint.shape(&kv)?;
        if kv_shape.is_empty() || !kv_shape[0].is_multiple_of(2) {
            bail!("{SPEECH_FAMILY}: `{kv}` has non-even first dim {kv_shape:?}");
        }
        let half = kv_shape[0] / 2;
        spec.tensors.push(MmprojTensor::new(
            format!("{dst}.attn_k.weight"),
            Source::tensor(kv.as_str()).rows(0, half),
            Role::Matrix,
        ));
        spec.tensors.push(MmprojTensor::new(
            format!("{dst}.attn_v.weight"),
            Source::tensor(kv).rows(half, half),
            Role::Matrix,
        ));

        spec.tensors.push(MmprojTensor::new(
            format!("{dst}.attn_rel_pos_emb"),
            Source::tensor(format!("{src}.attn.rel_pos_emb.weight")),
            Role::Float,
        ));

        let bn = format!("{src}.conv.batch_norm");
        spec.tensors.push(MmprojTensor::new(
            format!("{dst}.conv_norm.weight"),
            Source::BatchNormScale {
                weight: format!("{bn}.weight"),
                running_var: format!("{bn}.running_var"),
                eps: BATCH_NORM_EPS,
            },
            Role::Float,
        ));
        spec.tensors.push(MmprojTensor::new(
            format!("{dst}.conv_norm.bias"),
            Source::BatchNormBias {
                weight: format!("{bn}.weight"),
                bias: format!("{bn}.bias"),
                running_mean: format!("{bn}.running_mean"),
                running_var: format!("{bn}.running_var"),
                eps: BATCH_NORM_EPS,
            },
            Role::Float,
        ));

        for (hf, gguf) in [("up_conv", "conv_pw1"), ("down_conv", "conv_pw2")] {
            let w = format!("{src}.conv.{hf}.weight");
            let shape = checkpoint.shape(&w)?;
            let source = if shape.len() == 3 && shape[2] == 1 {
                Source::tensor(w).reshape(vec![shape[0], shape[1]])
            } else {
                Source::tensor(w)
            };
            spec.tensors.push(MmprojTensor::new(
                format!("{dst}.{gguf}.weight"),
                source,
                Role::Float,
            ));
            let b = format!("{src}.conv.{hf}.bias");
            if checkpoint.contains(&b) {
                spec.tensors.push(MmprojTensor::new(
                    format!("{dst}.{gguf}.bias"),
                    Source::tensor(b),
                    Role::Float,
                ));
            }
        }

        let dw = format!("{src}.conv.depth_conv.conv.weight");
        let dw_shape = checkpoint.shape(&dw)?;
        let dw_src = if dw_shape.len() == 3 && dw_shape[1] == 1 {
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

    push_linear(
        checkpoint,
        &mut spec.tensors,
        "a.proj_linear",
        "projector.linear",
        Role::Matrix,
    );
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "a.proj_norm",
        "projector.qformer.layernorm",
        Role::Float,
    );
    spec.tensors.push(MmprojTensor::new(
        "a.proj_query",
        Source::tensor("projector.query"),
        Role::Float,
    ));
    let qformer_layers = req_usize(proj, &["num_hidden_layers"], SPEECH_FAMILY)?;
    for layer in 0..qformer_layers {
        push_qformer_layer(
            checkpoint,
            &mut spec.tensors,
            &format!("projector.qformer.encoder.layer.{layer}"),
            &format!("a.proj_blk.{layer}"),
        );
    }

    Ok(spec)
}

//! Qwen2-VL, Qwen2.5-VL, Qwen2.5-Omni, Qwen3-VL / Qwen3.5 / Qwen4Exp, Qwen3-Omni, Qwen3-ASR, Fish Realtime, and
//! EXAONE 4.5 mmproj specs.

use anyhow::{Context, Result, bail};
use inference_tensor::quantized::gguf_file::Value;
use serde_json::Value as Json;

use super::whisper::push_whisper_encoder;
use super::{
    AudioHeader, Checkpoint, MmprojSpec, MmprojTensor, Role, Source, VisionHeader, bool_array,
    opt_f64, opt_usize, preproc_f32_array, push_audio_header, push_linear, push_linears,
    push_vision_header, req_usize, require_all_written, text_hidden_size,
};
use crate::fish_realtime_bindings;
use crate::hf_convert::clef::HEAD_CONFIG;

const QWEN2_FAMILY: &str = "Qwen2-VL";
const QWEN3_FAMILY: &str = "Qwen3-VL";
const LING3_FAMILY: &str = "Ling 3.0 VL";
const LING3_TOWER: &str = "model.visual";
const LING3_MERGER: &str = "model.visual.merger.";
const EXAONE45_FAMILY: &str = "EXAONE 4.5";
const DEFAULT_QWEN2_IMAGE_SIZE: usize = 560;
const DEFAULT_QWEN3_NUM_POS: usize = 2304;
const DEFAULT_QWEN3_PATCH_SIZE: usize = 16;
const DEFAULT_RMS_EPS: f64 = 1e-6;
const DEFAULT_AUDIO_EPS: f64 = 1e-5;
// the least and most of an image in Clef Omni's modeling code, which its processor config does not tell
const CLEF_OMNI_IMAGE_PIXELS: [u32; 2] = [65_536, 1_048_576];
const SINUSOID_LEN: usize = 1500;
const SINUSOID_MAX_TIMESCALE: f64 = 10_000.0;

fn validated_wa_pattern(vision: &Json, family: &str) -> Result<Option<usize>> {
    let Some(arr) = vision
        .get("fullatt_block_indexes")
        .and_then(|v| v.as_array())
    else {
        return Ok(None);
    };
    if arr.is_empty() {
        return Ok(None);
    }
    let indexes = arr
        .iter()
        .map(|v| {
            v.as_u64()
                .map(|x| x as usize)
                .context("non-int fullatt index")
        })
        .collect::<Result<Vec<_>>>()?;
    let pattern = indexes[0] + 1;
    for pair in indexes.windows(2) {
        if pair[1].checked_sub(pair[0]) != Some(pattern) {
            bail!("{family}: invalid fullatt_block_indexes {indexes:?}");
        }
    }
    Ok(Some(pattern))
}

pub(super) fn push_conv3d_patch_split(
    checkpoint: &Checkpoint,
    tensors: &mut Vec<MmprojTensor>,
    src_weight: &str,
    src_bias: Option<&str>,
    family: &str,
) -> Result<()> {
    let shape = checkpoint.shape(src_weight)?;
    if shape.len() != 5 || shape[2] != 2 {
        bail!("{family}: expected 5D temporal_patch_size=2 conv `{src_weight}`, found {shape:?}");
    }
    tensors.push(MmprojTensor::new(
        "v.patch_embd.weight",
        Source::tensor(src_weight).select(2, 0),
        Role::PatchConv,
    ));
    tensors.push(MmprojTensor::new(
        "v.patch_embd.weight.1",
        Source::tensor(src_weight).select(2, 1),
        Role::PatchConv,
    ));
    if let Some(bias) = src_bias
        && checkpoint.contains(bias)
    {
        tensors.push(MmprojTensor::new(
            "v.patch_embd.bias",
            Source::tensor(bias),
            Role::Float,
        ));
    }
    Ok(())
}

fn push_split_qkv(
    checkpoint: &Checkpoint,
    tensors: &mut Vec<MmprojTensor>,
    src_base: &str,
    dst_prefix: &str,
    family: &str,
) -> Result<()> {
    let weight = format!("{src_base}.weight");
    let w_shape = checkpoint.shape(&weight)?;
    if w_shape.is_empty() || !w_shape[0].is_multiple_of(3) {
        bail!("{family}: `{weight}` first dim must be divisible by 3, got {w_shape:?}");
    }
    let c = w_shape[0] / 3;
    for (idx, role) in [(0, "attn_q"), (1, "attn_k"), (2, "attn_v")] {
        tensors.push(MmprojTensor::new(
            format!("{dst_prefix}.{role}.weight"),
            Source::tensor(weight.as_str()).rows(idx * c, c),
            Role::Matrix,
        ));
    }
    let bias = format!("{src_base}.bias");
    if checkpoint.contains(&bias) {
        let b_shape = checkpoint.shape(&bias)?;
        if b_shape.is_empty() || !b_shape[0].is_multiple_of(3) {
            bail!("{family}: `{bias}` first dim must be divisible by 3, got {b_shape:?}");
        }
        let bc = b_shape[0] / 3;
        for (idx, role) in [(0, "attn_q"), (1, "attn_k"), (2, "attn_v")] {
            tensors.push(MmprojTensor::new(
                format!("{dst_prefix}.{role}.bias"),
                Source::tensor(bias.as_str()).rows(idx * bc, bc),
                Role::Float,
            ));
        }
    }
    Ok(())
}

fn qwen2_vision_header(
    checkpoint: &Checkpoint,
    vision: &Json,
    text_hidden: usize,
    family: &str,
) -> Result<(VisionHeader, usize)> {
    let depth = req_usize(vision, &["depth", "num_hidden_layers"], family)?;
    let (hidden, ffn) = if let Some(embed_dim) = opt_usize(vision, &["embed_dim"]) {
        (embed_dim, req_usize(vision, &["hidden_size"], family)?)
    } else {
        (
            req_usize(vision, &["hidden_size"], family)?,
            req_usize(vision, &["intermediate_size"], family)?,
        )
    };
    let header = VisionHeader {
        projection_dim: text_hidden,
        image_size: opt_usize(vision, &["image_size"]).unwrap_or(DEFAULT_QWEN2_IMAGE_SIZE),
        patch_size: req_usize(vision, &["patch_size"], family)?,
        embedding_length: hidden,
        feed_forward_length: ffn,
        block_count: depth,
        head_count: req_usize(vision, &["num_heads", "num_attention_heads"], family)?,
        image_mean: preproc_f32_array(checkpoint, "image_mean", family)?,
        image_std: preproc_f32_array(checkpoint, "image_std", family)?,
    };
    Ok((header, depth))
}

fn push_qwen2_vision_tensors(
    checkpoint: &Checkpoint,
    tensors: &mut Vec<MmprojTensor>,
    root: &str,
    depth: usize,
    split_qkv: bool,
    family: &str,
) -> Result<()> {
    push_conv3d_patch_split(
        checkpoint,
        tensors,
        &format!("{root}.patch_embed.proj.weight"),
        None,
        family,
    )?;
    push_linear(
        checkpoint,
        tensors,
        "v.post_ln",
        &format!("{root}.merger.ln_q"),
        Role::Float,
    );
    push_linear(
        checkpoint,
        tensors,
        "mm.0",
        &format!("{root}.merger.mlp.0"),
        Role::Matrix,
    );
    push_linear(
        checkpoint,
        tensors,
        "mm.2",
        &format!("{root}.merger.mlp.2"),
        Role::Matrix,
    );

    for layer in 0..depth {
        let src = format!("{root}.blocks.{layer}");
        let dst = format!("v.blk.{layer}");
        push_linear(
            checkpoint,
            tensors,
            &format!("{dst}.ln1"),
            &format!("{src}.norm1"),
            Role::Float,
        );
        push_linear(
            checkpoint,
            tensors,
            &format!("{dst}.ln2"),
            &format!("{src}.norm2"),
            Role::Float,
        );
        if split_qkv {
            push_split_qkv(
                checkpoint,
                tensors,
                &format!("{src}.attn.qkv"),
                &dst,
                family,
            )?;
        } else {
            push_linear(
                checkpoint,
                tensors,
                &format!("{dst}.attn_qkv"),
                &format!("{src}.attn.qkv"),
                Role::Matrix,
            );
        }
        push_linear(
            checkpoint,
            tensors,
            &format!("{dst}.attn_out"),
            &format!("{src}.attn.proj"),
            Role::Matrix,
        );
        if checkpoint.contains(&format!("{src}.mlp.gate_proj.weight")) {
            push_linear(
                checkpoint,
                tensors,
                &format!("{dst}.ffn_gate"),
                &format!("{src}.mlp.gate_proj"),
                Role::Matrix,
            );
            push_linear(
                checkpoint,
                tensors,
                &format!("{dst}.ffn_up"),
                &format!("{src}.mlp.up_proj"),
                Role::Matrix,
            );
            push_linear(
                checkpoint,
                tensors,
                &format!("{dst}.ffn_down"),
                &format!("{src}.mlp.down_proj"),
                Role::Matrix,
            );
        } else {
            push_linear(
                checkpoint,
                tensors,
                &format!("{dst}.ffn_up"),
                &format!("{src}.mlp.fc1"),
                Role::Matrix,
            );
            push_linear(
                checkpoint,
                tensors,
                &format!("{dst}.ffn_down"),
                &format!("{src}.mlp.fc2"),
                Role::Matrix,
            );
        }
    }
    Ok(())
}

pub fn qwen2_vl_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let vision = checkpoint
        .config
        .get("vision_config")
        .context("Qwen2-VL config has no `vision_config`")?;
    let text_hidden = text_hidden_size(&checkpoint.config, QWEN2_FAMILY)?;
    let (header, depth) = qwen2_vision_header(checkpoint, vision, text_hidden, QWEN2_FAMILY)?;
    let model_type = checkpoint.config["model_type"].as_str().unwrap_or_default();

    let mut spec = MmprojSpec::default();
    push_vision_header(&mut spec.metadata, &header);
    match model_type {
        "qwen2_vl" => {
            spec.metadata.push((
                "clip.projector_type".into(),
                Value::String("qwen2vl_merger".into()),
            ));
        }
        "qwen2_5_vl" => {
            spec.metadata.extend([
                (
                    "clip.projector_type".into(),
                    Value::String("qwen2.5vl_merger".into()),
                ),
                ("clip.use_silu".into(), Value::Bool(true)),
            ]);
            let pattern = validated_wa_pattern(vision, QWEN2_FAMILY)?
                .context("Qwen2.5-VL requires `fullatt_block_indexes`")?;
            spec.metadata.push((
                "clip.vision.n_wa_pattern".into(),
                Value::U32(pattern as u32),
            ));
        }
        other => bail!("unsupported Qwen2-VL model_type `{other}`"),
    }
    spec.metadata.push((
        "clip.vision.attention.layer_norm_epsilon".into(),
        Value::F32(
            opt_f64(&checkpoint.config, &["rms_norm_eps"]).unwrap_or(DEFAULT_RMS_EPS) as f32,
        ),
    ));

    push_qwen2_vision_tensors(
        checkpoint,
        &mut spec.tensors,
        "visual",
        depth,
        true,
        QWEN2_FAMILY,
    )?;
    Ok(spec)
}

pub fn exaone45_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let vision = checkpoint
        .config
        .get("vision_config")
        .context("EXAONE 4.5 config has no `vision_config`")?;
    let pre = checkpoint
        .preprocessor
        .as_ref()
        .context("EXAONE 4.5 requires preprocessor_config.json")?;
    let text_hidden = text_hidden_size(&checkpoint.config, EXAONE45_FAMILY)?;
    let (header, depth) = qwen2_vision_header(checkpoint, vision, text_hidden, EXAONE45_FAMILY)?;

    let mut spec = MmprojSpec::default();
    push_vision_header(&mut spec.metadata, &header);
    spec.metadata.extend([
        (
            "clip.projector_type".into(),
            Value::String("exaone4_5".into()),
        ),
        ("clip.use_silu".into(), Value::Bool(true)),
        (
            "clip.vision.image_min_pixels".into(),
            Value::U32(req_usize(pre, &["min_pixels"], EXAONE45_FAMILY)? as u32),
        ),
        (
            "clip.vision.image_max_pixels".into(),
            Value::U32(req_usize(pre, &["max_pixels"], EXAONE45_FAMILY)? as u32),
        ),
    ]);
    if let Some(kv_heads) = opt_usize(vision, &["num_key_value_heads"]) {
        spec.metadata.push((
            "clip.vision.attention.head_count_kv".into(),
            Value::U32(kv_heads as u32),
        ));
    }
    let eps = opt_f64(vision, &["rms_norm_eps"])
        .or_else(|| opt_f64(&checkpoint.config, &["rms_norm_eps"]))
        .unwrap_or(DEFAULT_RMS_EPS);
    spec.metadata.push((
        "clip.vision.attention.layer_norm_epsilon".into(),
        Value::F32(eps as f32),
    ));
    if let Some(window) = opt_usize(vision, &["window_size"]) {
        spec.metadata
            .push(("clip.vision.window_size".into(), Value::U32(window as u32)));
    }
    if let Some(pattern) = validated_wa_pattern(vision, EXAONE45_FAMILY)? {
        spec.metadata.push((
            "clip.vision.n_wa_pattern".into(),
            Value::U32(pattern as u32),
        ));
    }

    let root = if checkpoint.contains("model.visual.patch_embed.proj.weight") {
        "model.visual"
    } else {
        "visual"
    };
    push_qwen2_vision_tensors(
        checkpoint,
        &mut spec.tensors,
        root,
        depth,
        false,
        EXAONE45_FAMILY,
    )?;
    Ok(spec)
}

fn push_qwen3_vision_metadata(
    checkpoint: &Checkpoint,
    vision: &Json,
    text_hidden: usize,
    has_audio: bool,
    spec: &mut MmprojSpec,
) -> Result<(usize, Vec<usize>)> {
    let patch_size = opt_usize(vision, &["patch_size"]).unwrap_or(DEFAULT_QWEN3_PATCH_SIZE);
    let image_size = opt_usize(vision, &["image_size"]).unwrap_or_else(|| {
        let num_pos =
            opt_usize(vision, &["num_position_embeddings"]).unwrap_or(DEFAULT_QWEN3_NUM_POS);
        ((num_pos as f64).sqrt() * patch_size as f64) as usize
    });
    let depth = req_usize(vision, &["depth", "num_hidden_layers"], QWEN3_FAMILY)?;

    push_vision_header(
        &mut spec.metadata,
        &VisionHeader {
            projection_dim: text_hidden,
            image_size,
            patch_size,
            embedding_length: req_usize(vision, &["hidden_size"], QWEN3_FAMILY)?,
            feed_forward_length: req_usize(vision, &["intermediate_size"], QWEN3_FAMILY)?,
            block_count: depth,
            head_count: req_usize(vision, &["num_heads", "num_attention_heads"], QWEN3_FAMILY)?,
            image_mean: preproc_f32_array(checkpoint, "image_mean", QWEN3_FAMILY)?,
            image_std: preproc_f32_array(checkpoint, "image_std", QWEN3_FAMILY)?,
        },
    );

    let deepstack_indexes: Vec<usize> = vision
        .get("deepstack_visual_indexes")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_u64().map(|x| x as usize))
                .collect()
        })
        .unwrap_or_default();

    if !has_audio {
        spec.metadata.push((
            "clip.projector_type".into(),
            Value::String("qwen3vl_merger".into()),
        ));
    }
    spec.metadata
        .push(("clip.use_gelu".into(), Value::Bool(true)));
    if let Some(merge) = opt_usize(vision, &["spatial_merge_size"]) {
        spec.metadata.push((
            "clip.vision.spatial_merge_size".into(),
            Value::U32(merge as u32),
        ));
    }
    let eps = checkpoint
        .config
        .get("text_config")
        .and_then(|t| opt_f64(t, &["rms_norm_eps"]))
        .unwrap_or(DEFAULT_RMS_EPS);
    spec.metadata.push((
        "clip.vision.attention.layer_norm_epsilon".into(),
        Value::F32(eps as f32),
    ));
    if depth > 0 {
        let mut flags = vec![false; depth];
        for &idx in &deepstack_indexes {
            if idx < depth {
                flags[idx] = true;
            }
        }
        spec.metadata
            .push(("clip.vision.is_deepstack_layers".into(), bool_array(&flags)));
    }
    Ok((depth, deepstack_indexes))
}

fn push_qwen3_vision_tensors(
    checkpoint: &Checkpoint,
    tensors: &mut Vec<MmprojTensor>,
    root: &str,
    depth: usize,
    deepstack_indexes: &[usize],
) -> Result<()> {
    push_conv3d_patch_split(
        checkpoint,
        tensors,
        &format!("{root}.patch_embed.proj.weight"),
        Some(&format!("{root}.patch_embed.proj.bias")),
        QWEN3_FAMILY,
    )?;
    let pos = format!("{root}.pos_embed.weight");
    if checkpoint.contains(&pos) {
        tensors.push(MmprojTensor::new(
            "v.position_embd.weight",
            Source::tensor(pos),
            Role::Float,
        ));
    }

    // Main merger: Qwen3-VL uses `norm`/`linear_fc1`/`linear_fc2`; Qwen3-Omni uses `ln_q`/`mlp.0`/`mlp.2`.
    let merger = format!("{root}.merger");
    if checkpoint.contains(&format!("{merger}.norm.weight")) {
        push_linear(
            checkpoint,
            tensors,
            "v.post_ln",
            &format!("{merger}.norm"),
            Role::Float,
        );
        push_linear(
            checkpoint,
            tensors,
            "mm.0",
            &format!("{merger}.linear_fc1"),
            Role::Matrix,
        );
        push_linear(
            checkpoint,
            tensors,
            "mm.2",
            &format!("{merger}.linear_fc2"),
            Role::Matrix,
        );
    } else {
        push_linear(
            checkpoint,
            tensors,
            "v.post_ln",
            &format!("{merger}.ln_q"),
            Role::Float,
        );
        push_linear(
            checkpoint,
            tensors,
            "mm.0",
            &format!("{merger}.mlp.0"),
            Role::Matrix,
        );
        push_linear(
            checkpoint,
            tensors,
            "mm.2",
            &format!("{merger}.mlp.2"),
            Role::Matrix,
        );
    }

    // Deepstack mergers
    for (slot, &abs_idx) in deepstack_indexes.iter().enumerate() {
        let ds = format!("{root}.deepstack_merger_list.{slot}");
        let omni_ds = format!("{root}.merger_list.{slot}");
        let (base, norm_k, fc1_k, fc2_k) = if checkpoint.contains(&format!("{ds}.norm.weight")) {
            (ds, "norm", "linear_fc1", "linear_fc2")
        } else {
            (omni_ds, "ln_q", "mlp.0", "mlp.2")
        };
        let dst = format!("v.deepstack.{abs_idx}");
        push_linear(
            checkpoint,
            tensors,
            &format!("{dst}.norm"),
            &format!("{base}.{norm_k}"),
            Role::Float,
        );
        push_linear(
            checkpoint,
            tensors,
            &format!("{dst}.fc1"),
            &format!("{base}.{fc1_k}"),
            Role::Matrix,
        );
        push_linear(
            checkpoint,
            tensors,
            &format!("{dst}.fc2"),
            &format!("{base}.{fc2_k}"),
            Role::Matrix,
        );
    }

    for layer in 0..depth {
        let src = format!("{root}.blocks.{layer}");
        let dst = format!("v.blk.{layer}");
        for (gguf, hf, role) in [
            ("ln1", "norm1", Role::Float),
            ("ln2", "norm2", Role::Float),
            ("attn_qkv", "attn.qkv", Role::Matrix),
            ("attn_out", "attn.proj", Role::Matrix),
            ("ffn_up", "mlp.linear_fc1", Role::Matrix),
            ("ffn_down", "mlp.linear_fc2", Role::Matrix),
        ] {
            push_linear(
                checkpoint,
                tensors,
                &format!("{dst}.{gguf}"),
                &format!("{src}.{hf}"),
                role,
            );
        }
    }
    Ok(())
}

pub fn qwen3_vl_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let vision = checkpoint
        .config
        .get("vision_config")
        .context("Qwen3-VL config has no `vision_config`")?;
    let text_hidden = text_hidden_size(&checkpoint.config, QWEN3_FAMILY)?;
    let mut spec = MmprojSpec::default();
    let (depth, deepstack) =
        push_qwen3_vision_metadata(checkpoint, vision, text_hidden, false, &mut spec)?;
    let root = if checkpoint.contains("model.visual.patch_embed.proj.weight") {
        "model.visual"
    } else {
        "visual"
    };
    push_qwen3_vision_tensors(checkpoint, &mut spec.tensors, root, depth, &deepstack)?;
    Ok(spec)
}

/// Ling 3.0 VL: Qwen3-VL's tower with a norm for a merger, and the projection beside the text model.
pub fn ling3_vl_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let vision = &checkpoint.config["vision_config"];
    if vision["disable_merger_proj"].as_bool() != Some(true) {
        bail!("{LING3_FAMILY}: only a tower with `disable_merger_proj` has a projector layout");
    }
    let text_hidden = text_hidden_size(&checkpoint.config, LING3_FAMILY)?;
    let mut spec = MmprojSpec::default();
    let (depth, deepstack) =
        push_qwen3_vision_metadata(checkpoint, vision, text_hidden, true, &mut spec)?;
    if !deepstack.is_empty() {
        bail!("{LING3_FAMILY}: its projector layout has no deepstack mergers");
    }
    spec.metadata
        .retain(|(key, _)| key != "clip.vision.is_deepstack_layers");
    spec.metadata.push((
        "clip.projector_type".into(),
        Value::String("ling3vl".into()),
    ));
    push_qwen3_vision_tensors(checkpoint, &mut spec.tensors, LING3_TOWER, depth, &[])?;
    let merger = format!("{LING3_TOWER}.merger.norm");
    spec.tensors.retain(|tensor| {
        !(tensor.source.root_tensors().iter()).any(|root| root.starts_with(LING3_MERGER))
    });
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.input_norm",
        &merger,
        Role::Float,
    );
    push_linears(
        checkpoint,
        &mut spec.tensors,
        ("mm", "linear_proj"),
        &[("0", "0", Role::Matrix), ("2", "2", Role::Matrix)],
    );
    require_all_written(checkpoint, &spec, &[LING3_TOWER, "linear_proj."])?;
    Ok(spec)
}

fn thinker_text_hidden(config: &Json, family: &str) -> Result<usize> {
    if let Some(v) = config
        .get("thinker_config")
        .and_then(|t| t.get("text_config"))
        .and_then(|tc| opt_usize(tc, &["hidden_size"]))
    {
        return Ok(v);
    }
    text_hidden_size(config, family)
}

fn push_qwen25_audio_header(
    spec: &mut MmprojSpec,
    audio: &Json,
    text_hidden: usize,
    family: &str,
) -> Result<(usize, usize)> {
    let hidden = req_usize(audio, &["d_model", "hidden_size"], family)?;
    let ffn = req_usize(audio, &["encoder_ffn_dim", "intermediate_size"], family)?;
    let layers = req_usize(audio, &["encoder_layers", "num_hidden_layers"], family)?;
    let heads = req_usize(
        audio,
        &["encoder_attention_heads", "num_attention_heads"],
        family,
    )?;
    push_audio_header(
        &mut spec.metadata,
        &AudioHeader {
            projection_dim: text_hidden,
            embedding_length: hidden,
            feed_forward_length: ffn,
            block_count: layers,
            head_count: heads,
        },
    );
    Ok((layers, hidden))
}

fn push_qwen25_audio_params(spec: &mut MmprojSpec, audio: &Json, family: &str) -> Result<()> {
    let mel = req_usize(audio, &["num_mel_bins"], family)?;
    let eps = opt_f64(audio, &["layer_norm_eps"]).unwrap_or(DEFAULT_AUDIO_EPS) as f32;
    spec.metadata.extend([
        ("clip.audio.num_mel_bins".into(), Value::U32(mel as u32)),
        (
            "clip.audio.attention.layer_norm_epsilon".into(),
            Value::F32(eps),
        ),
    ]);
    Ok(())
}

fn push_qwen3_audio_tensors(
    checkpoint: &Checkpoint,
    tensors: &mut Vec<MmprojTensor>,
    root: &str,
    layers: usize,
) -> Result<()> {
    for idx in [1, 2, 3] {
        tensors.push(MmprojTensor::new(
            format!("a.conv2d.{idx}.weight"),
            Source::tensor(format!("{root}.conv2d{idx}.weight")),
            Role::Float16,
        ));
        let bias = format!("{root}.conv2d{idx}.bias");
        if checkpoint.contains(&bias) {
            let c = *checkpoint
                .shape(&bias)?
                .first()
                .context("empty conv2d bias")?;
            tensors.push(MmprojTensor::new(
                format!("a.conv2d.{idx}.bias"),
                Source::tensor(bias).reshape(vec![c, 1, 1]),
                Role::Float,
            ));
        }
    }
    push_linear(
        checkpoint,
        tensors,
        "a.conv_out",
        &format!("{root}.conv_out"),
        Role::Float16,
    );
    push_linear(
        checkpoint,
        tensors,
        "a.post_ln",
        &format!("{root}.ln_post"),
        Role::Float,
    );
    push_linear(
        checkpoint,
        tensors,
        "mm.a.mlp.1",
        &format!("{root}.proj1"),
        Role::Matrix,
    );
    push_linear(
        checkpoint,
        tensors,
        "mm.a.mlp.2",
        &format!("{root}.proj2"),
        Role::Matrix,
    );
    for layer in 0..layers {
        let src = format!("{root}.layers.{layer}");
        let dst = format!("a.blk.{layer}");
        for (gguf, hf, role) in [
            ("ln1", "self_attn_layer_norm", Role::Float),
            ("ln2", "final_layer_norm", Role::Float),
            ("attn_q", "self_attn.q_proj", Role::Matrix),
            ("attn_k", "self_attn.k_proj", Role::Matrix),
            ("attn_v", "self_attn.v_proj", Role::Matrix),
            ("attn_out", "self_attn.out_proj", Role::Matrix),
            ("ffn_up", "fc1", Role::Matrix),
            ("ffn_down", "fc2", Role::Matrix),
        ] {
            push_linear(
                checkpoint,
                tensors,
                &format!("{dst}.{gguf}"),
                &format!("{src}.{hf}"),
                role,
            );
        }
    }
    Ok(())
}

fn push_qwen3_audio_positions(tensors: &mut Vec<MmprojTensor>, hidden: usize) {
    tensors.push(MmprojTensor::new(
        "a.position_embd.weight",
        Source::SinusoidPositions {
            length: SINUSOID_LEN,
            channels: hidden,
            max_timescale: SINUSOID_MAX_TIMESCALE,
        },
        Role::Float,
    ));
}

pub fn qwen2_5_omni_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let thinker = checkpoint
        .config
        .get("thinker_config")
        .context("Qwen2.5-Omni config has no `thinker_config`")?;
    let vision = thinker
        .get("vision_config")
        .context("Qwen2.5-Omni `thinker_config` has no `vision_config`")?;
    let audio = thinker
        .get("audio_config")
        .context("Qwen2.5-Omni `thinker_config` has no `audio_config`")?;
    let text_hidden = thinker_text_hidden(&checkpoint.config, "Qwen2.5-Omni")?;
    let (v_header, depth) = qwen2_vision_header(checkpoint, vision, text_hidden, "Qwen2.5-Omni")?;

    let mut spec = MmprojSpec::default();
    // Order matches Qwen25OmniModel(Qwen2VLVisionModel, Qwen25AudioModel) MRO:
    // MmprojModel (vision + audio headers) -> Qwen25AudioModel params -> Qwen2VLVisionModel params
    push_vision_header(&mut spec.metadata, &v_header);
    let (a_layers, a_hidden) =
        push_qwen25_audio_header(&mut spec, audio, text_hidden, "Qwen2.5-Omni")?;
    push_qwen25_audio_params(&mut spec, audio, "Qwen2.5-Omni")?;
    spec.metadata.extend([
        (
            "clip.projector_type".into(),
            Value::String("qwen2.5o".into()),
        ),
        ("clip.use_silu".into(), Value::Bool(true)),
    ]);
    let pattern = validated_wa_pattern(vision, "Qwen2.5-Omni")?
        .context("Qwen2.5-Omni requires `fullatt_block_indexes`")?;
    spec.metadata.push((
        "clip.vision.n_wa_pattern".into(),
        Value::U32(pattern as u32),
    ));
    spec.metadata.push((
        "clip.vision.attention.layer_norm_epsilon".into(),
        Value::F32(
            opt_f64(&checkpoint.config, &["rms_norm_eps"]).unwrap_or(DEFAULT_RMS_EPS) as f32,
        ),
    ));

    let v_root = if checkpoint.contains("thinker.visual.patch_embed.proj.weight") {
        "thinker.visual"
    } else {
        "visual"
    };
    push_qwen2_vision_tensors(
        checkpoint,
        &mut spec.tensors,
        v_root,
        depth,
        true,
        "Qwen2.5-Omni",
    )?;

    let a_root = if checkpoint.contains("thinker.audio_tower.conv1.weight") {
        "thinker.audio_tower"
    } else {
        "audio_tower"
    };
    push_whisper_encoder(
        checkpoint,
        &mut spec.tensors,
        a_root,
        a_layers,
        Role::Float16,
    )?;
    push_linear(
        checkpoint,
        &mut spec.tensors,
        "mm.a.fc",
        &format!("{a_root}.proj"),
        Role::Matrix,
    );
    spec.tensors.push(MmprojTensor::new(
        "a.position_embd.weight",
        Source::SinusoidPositions {
            length: SINUSOID_LEN,
            channels: a_hidden,
            max_timescale: SINUSOID_MAX_TIMESCALE,
        },
        Role::Float,
    ));
    Ok(spec)
}

pub fn qwen3_asr_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let audio = checkpoint
        .config
        .get("thinker_config")
        .and_then(|t| t.get("audio_config"))
        .or_else(|| checkpoint.config.get("audio_config"))
        .context("Qwen3-ASR config has no `audio_config`")?;
    let text_hidden = thinker_text_hidden(&checkpoint.config, "Qwen3-ASR")?;
    let mut spec = MmprojSpec::default();
    let (a_layers, a_hidden) =
        push_qwen25_audio_header(&mut spec, audio, text_hidden, "Qwen3-ASR")?;
    push_qwen25_audio_params(&mut spec, audio, "Qwen3-ASR")?;
    spec.metadata.push((
        "clip.audio.projector_type".into(),
        Value::String("qwen3a".into()),
    ));

    let a_root = if checkpoint.contains("thinker.audio_tower.conv2d1.weight") {
        "thinker.audio_tower"
    } else {
        "audio_tower"
    };
    push_qwen3_audio_tensors(checkpoint, &mut spec.tensors, a_root, a_layers)?;
    push_qwen3_audio_positions(&mut spec.tensors, a_hidden);
    Ok(spec)
}

pub fn fish_realtime_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    const FAMILY: &str = "Fish Realtime";
    let config = &checkpoint.config;
    let audio = config
        .get("audio_encoder_config")
        .context("Fish Realtime config has no `audio_encoder_config`")?;
    let text_hidden = thinker_text_hidden(config, FAMILY)?;
    let mut spec = MmprojSpec::default();
    let (layers, _) = push_qwen25_audio_header(&mut spec, audio, text_hidden, FAMILY)?;
    push_qwen25_audio_params(&mut spec, audio, FAMILY)?;
    let before = audio
        .get("attention_window_size")
        .and_then(|window| window.get(0))
        .and_then(Json::as_u64)
        .context("Fish Realtime config has no `attention_window_size`")?;
    spec.metadata.extend([
        (
            "clip.audio.projector_type".into(),
            Value::String(fish_realtime_bindings::PROJECTOR.into()),
        ),
        (
            fish_realtime_bindings::WINDOW_KEY.into(),
            Value::U32(u32::try_from(before)? + 1),
        ),
    ]);
    push_qwen3_audio_tensors(checkpoint, &mut spec.tensors, "audio_encoder", layers)?;
    Ok(spec)
}

pub fn qwen3_omni_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let thinker = checkpoint
        .config
        .get("thinker_config")
        .context("Qwen3-Omni config has no `thinker_config`")?;
    let vision = thinker
        .get("vision_config")
        .context("Qwen3-Omni `thinker_config` has no `vision_config`")?;
    let audio = thinker
        .get("audio_config")
        .context("Qwen3-Omni `thinker_config` has no `audio_config`")?;
    let text_hidden = thinker_text_hidden(&checkpoint.config, "Qwen3-Omni")?;

    let mut spec = MmprojSpec::default();
    // Order matches Qwen3OmniMmprojModel.set_gguf_parameters():
    // Qwen3VLVisionModel (vision+audio headers, audio params, vision params) -> clip.vision.projector_type ->
    // Qwen25AudioModel (overwrites existing keys in place) -> clip.audio.projector_type
    let patch_size = opt_usize(vision, &["patch_size"]).unwrap_or(DEFAULT_QWEN3_PATCH_SIZE);
    let image_size = opt_usize(vision, &["image_size"]).unwrap_or_else(|| {
        let num_pos =
            opt_usize(vision, &["num_position_embeddings"]).unwrap_or(DEFAULT_QWEN3_NUM_POS);
        ((num_pos as f64).sqrt() * patch_size as f64) as usize
    });
    let depth = req_usize(vision, &["depth", "num_hidden_layers"], "Qwen3-Omni")?;
    push_vision_header(
        &mut spec.metadata,
        &VisionHeader {
            projection_dim: text_hidden,
            image_size,
            patch_size,
            embedding_length: req_usize(vision, &["hidden_size"], "Qwen3-Omni")?,
            feed_forward_length: req_usize(vision, &["intermediate_size"], "Qwen3-Omni")?,
            block_count: depth,
            head_count: req_usize(vision, &["num_heads", "num_attention_heads"], "Qwen3-Omni")?,
            image_mean: preproc_f32_array(checkpoint, "image_mean", "Qwen3-Omni")?,
            image_std: preproc_f32_array(checkpoint, "image_std", "Qwen3-Omni")?,
        },
    );
    let (a_layers, a_hidden) =
        push_qwen25_audio_header(&mut spec, audio, text_hidden, "Qwen3-Omni")?;
    push_qwen25_audio_params(&mut spec, audio, "Qwen3-Omni")?;

    let deepstack: Vec<usize> = vision
        .get("deepstack_visual_indexes")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_u64().map(|x| x as usize))
                .collect()
        })
        .unwrap_or_default();
    spec.metadata
        .push(("clip.use_gelu".into(), Value::Bool(true)));
    if let Some(merge) = opt_usize(vision, &["spatial_merge_size"]) {
        spec.metadata.push((
            "clip.vision.spatial_merge_size".into(),
            Value::U32(merge as u32),
        ));
    }
    let eps = checkpoint
        .config
        .get("text_config")
        .and_then(|t| opt_f64(t, &["rms_norm_eps"]))
        .unwrap_or(DEFAULT_RMS_EPS);
    spec.metadata.push((
        "clip.vision.attention.layer_norm_epsilon".into(),
        Value::F32(eps as f32),
    ));
    if depth > 0 {
        let mut flags = vec![false; depth];
        for &idx in &deepstack {
            if idx < depth {
                flags[idx] = true;
            }
        }
        spec.metadata
            .push(("clip.vision.is_deepstack_layers".into(), bool_array(&flags)));
    }
    spec.metadata.extend([
        (
            "clip.vision.projector_type".into(),
            Value::String("qwen3vl_merger".into()),
        ),
        (
            "clip.audio.projector_type".into(),
            Value::String("qwen3a".into()),
        ),
    ]);
    if checkpoint.dir.join(HEAD_CONFIG).is_file() {
        let [fewest, most] = CLEF_OMNI_IMAGE_PIXELS;
        spec.metadata.extend([
            ("clip.vision.image_min_pixels".into(), Value::U32(fewest)),
            ("clip.vision.image_max_pixels".into(), Value::U32(most)),
        ]);
    }

    let v_root = if checkpoint.contains("thinker.visual.patch_embed.proj.weight") {
        "thinker.visual"
    } else if checkpoint.contains("model.visual.patch_embed.proj.weight") {
        "model.visual"
    } else {
        "visual"
    };
    push_qwen3_vision_tensors(checkpoint, &mut spec.tensors, v_root, depth, &deepstack)?;

    let a_root = if checkpoint.contains("thinker.audio_tower.conv2d1.weight") {
        "thinker.audio_tower"
    } else {
        "audio_tower"
    };
    push_qwen3_audio_tensors(checkpoint, &mut spec.tensors, a_root, a_layers)?;
    push_qwen3_audio_positions(&mut spec.tensors, a_hidden);
    Ok(spec)
}

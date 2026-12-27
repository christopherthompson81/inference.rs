//! LFM3-VL mmproj spec (`Lfm3VlForConditionalGeneration`).

use anyhow::{Context, Result, bail};
use inference_tensor::quantized::gguf_file::Value;
use serde_json::{Value as Json, json};

use super::{
    Checkpoint, MmprojSpec, MmprojTensor, Role, Source, VisionHeader, opt_f64, preproc_f32_array,
    push_linear, push_linears, push_vision_header, req_usize, require_all_written,
    text_hidden_size,
};
use crate::lfm3_vl_bindings::PROJECTOR;

const FAMILY: &str = "LFM3-VL";
const COMPAT_IMAGE_SIZE: usize = 512;
const TOWER: &str = "model.vision_tower";
const MERGER: &str = "model.multi_modal_projector";
const CHANNELS: usize = 3;
const FRAMES: usize = 2;
const VIDEO_FRAMES: usize = 768;

/// Fails for a setting the layout has no key for, unless it is the one llama.cpp builds in.
fn require_built_in(config: &Json, pointer: &str, built_in: &Json) -> Result<()> {
    let found = config.pointer(pointer).unwrap_or(&Json::Null);
    let same = match (found.as_f64(), built_in.as_f64()) {
        (Some(found), Some(built_in)) => found == built_in,
        _ => found == built_in,
    };
    if !same {
        bail!("{FAMILY}: the projector layout has `{pointer}` = {built_in}, not {found}");
    }
    Ok(())
}

pub fn lfm3_vl_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    spec(checkpoint, VIDEO_FRAMES)
}

/// The projector's half that sees, for a model that takes `video_frames` of a video at most.
pub(super) fn spec(checkpoint: &Checkpoint, video_frames: usize) -> Result<MmprojSpec> {
    let mut spec = MmprojSpec::default();
    push_lfm3_vl_metadata(checkpoint, &mut spec, video_frames)?;
    push_lfm3_vl_tensors(checkpoint, &mut spec)?;
    require_all_written(checkpoint, &spec, &[TOWER, MERGER])?;
    Ok(spec)
}

fn push_lfm3_vl_metadata(
    checkpoint: &Checkpoint,
    spec: &mut MmprojSpec,
    video_frames: usize,
) -> Result<()> {
    let config = &checkpoint.config;
    for (pointer, built_in) in [
        ("/projector_hidden_act", json!("gelu")),
        ("/projector_bias", json!(true)),
        ("/projector_layer_norm_eps", json!(1e-6)),
        ("/vision_config/rope_parameters/rope_theta", json!(1e6)),
        ("/vision_config/in_channels", json!(CHANNELS)),
        ("/vision_config/conv_kernel_size", json!(3)),
        ("/vision_config/temporal_patch_size", json!(FRAMES)),
    ] {
        require_built_in(config, pointer, &built_in)?;
    }
    let pre = checkpoint.preprocessor.as_ref();
    let pre = pre.with_context(|| format!("{FAMILY}: no processor config"))?;
    if pre["video_processor"].is_object() {
        for (pointer, built_in) in [
            ("/video_processor/fps", json!(2.0)),
            ("/video_processor/min_frames", json!(4)),
            ("/video_processor/max_frames", json!(video_frames)),
            ("/video_processor/temporal_patch_size", json!(FRAMES)),
            ("/video_processor/size/shortest_edge", json!(4096)),
            ("/video_processor/size/longest_edge", json!(25_165_824)),
        ] {
            require_built_in(pre, pointer, &built_in)?;
        }
    }
    let vision = &config["vision_config"];
    let count = |key: &str| req_usize(vision, &[key], FAMILY);
    push_vision_header(
        &mut spec.metadata,
        &VisionHeader {
            projection_dim: text_hidden_size(config, FAMILY)?,
            image_size: COMPAT_IMAGE_SIZE,
            patch_size: count("patch_size")?,
            embedding_length: count("hidden_size")?,
            feed_forward_length: count("intermediate_size")?,
            block_count: count("num_hidden_layers")?,
            head_count: count("num_attention_heads")?,
            image_mean: preproc_f32_array(checkpoint, "image_mean", FAMILY)?,
            image_std: preproc_f32_array(checkpoint, "image_std", FAMILY)?,
        },
    );
    let eps = opt_f64(vision, &["norm_eps"]).with_context(|| format!("{FAMILY}: no `norm_eps`"))?;
    let resize = match pre["resample"].as_u64() {
        Some(2) => "bilinear",
        Some(3) => "bicubic",
        _ => bail!("{FAMILY}: unsupported resample {}", pre["resample"]),
    };
    let number = |value: usize| u32::try_from(value).map(Value::U32);
    let merge = number(req_usize(config, &["downsample_factor"], FAMILY)?)?;
    let kv_heads = number(count("num_key_value_heads")?)?;
    let pixels = |edge: &str| anyhow::Ok(number(req_usize(&pre["size"], &[edge], FAMILY)?)?);
    let entries = [
        (
            "clip.vision.projector_type",
            Value::String(PROJECTOR.into()),
        ),
        ("clip.vision.attention.head_count_kv", kv_heads),
        ("clip.vision.spatial_merge_size", merge),
        (
            "clip.vision.attention.layer_norm_epsilon",
            Value::F32(eps as f32),
        ),
        ("clip.use_silu", Value::Bool(true)),
        ("clip.vision.image_min_pixels", pixels("shortest_edge")?),
        ("clip.vision.image_max_pixels", pixels("longest_edge")?),
        (
            "clip.vision.image_resize_algo",
            Value::String(resize.into()),
        ),
    ];
    spec.metadata
        .extend(entries.map(|(key, value)| (key.to_string(), value)));
    Ok(())
}

fn push_lfm3_vl_tensors(checkpoint: &Checkpoint, spec: &mut MmprojSpec) -> Result<()> {
    let vision = &checkpoint.config["vision_config"];
    let count = |key: &str| req_usize(vision, &[key], FAMILY);
    let (hidden, patch) = (count("hidden_size")?, count("patch_size")?);
    for (frame, name) in ["v.patch_embd.weight", "v.patch_embd.weight.1"]
        .into_iter()
        .enumerate()
    {
        let source = Source::tensor(format!("{TOWER}.patchifier.weight"))
            .reshape(vec![hidden, CHANNELS, FRAMES, patch, patch])
            .select(2, frame);
        spec.tensors
            .push(MmprojTensor::new(name, source, Role::Float16));
    }
    let tensors = &mut spec.tensors;
    let norm = format!("{TOWER}.embedding_norm");
    push_linear(checkpoint, tensors, "v.embedding_norm", &norm, Role::Float);
    for layer in 0..count("num_hidden_layers")? {
        let (dst, src) = (format!("v.blk.{layer}"), format!("{TOWER}.layers.{layer}"));
        let conv = checkpoint.contains(&format!("{src}.conv.in_proj.weight"));
        let operator: &[(&str, &str, Role)] = match conv {
            true => &[
                ("conv2d_in_proj", "conv.in_proj", Role::Matrix),
                ("conv2d_spatial", "conv.spatial_conv", Role::Float),
                ("conv2d_out_proj", "conv.out_proj", Role::Matrix),
            ],
            false => &[
                ("attn_q", "self_attn.q_proj", Role::Matrix),
                ("attn_k", "self_attn.k_proj", Role::Matrix),
                ("attn_v", "self_attn.v_proj", Role::Matrix),
                ("attn_out", "self_attn.out_proj", Role::Matrix),
                ("attn_q_norm", "self_attn.q_layernorm", Role::Float),
                ("attn_k_norm", "self_attn.k_layernorm", Role::Float),
            ],
        };
        let shared = [
            ("ln1", "operator_norm", Role::Float),
            ("ln2", "ffn_norm", Role::Float),
            ("ffn_gate", "feed_forward.w1", Role::Matrix),
            ("ffn_down", "feed_forward.w2", Role::Matrix),
            ("ffn_up", "feed_forward.w3", Role::Matrix),
        ];
        push_linears(checkpoint, tensors, (&dst, &src), operator);
        push_linears(checkpoint, tensors, (&dst, &src), &shared);
    }
    let merger = [
        ("input_norm", "layer_norm", Role::Float),
        ("0", "linear_1", Role::Matrix),
        ("2", "linear_2", Role::Matrix),
    ];
    push_linears(checkpoint, tensors, ("mm", MERGER), &merger);
    Ok(())
}

//! DeepSeek-V4 Vision mmproj spec (`DeepseekV4ForCausalLM` with a vision tower).

use anyhow::{Result, bail};
use inference_tensor::quantized::gguf_file::Value;

use super::{
    Checkpoint, MmprojSpec, MmprojTensor, Role, Source, VisionHeader, preproc_f32_array,
    push_linear, push_linears, push_vision_header, req_usize, require_all_written,
    text_hidden_size,
};

const FAMILY: &str = "DeepSeek-V4 Vision";
const PATCHES: &str = "vision.patch_embed.proj.weight";
const CHANNELS: usize = 3;
const MIDPOINT: f32 = 0.5;
// torch's RMSNorm default, not the text model's
const NORM_EPS: f32 = 1e-6;
const WARMUP_TOKENS_PER_SIDE: usize = 16;
// the token limit and aspect ratio readers assume when the file states none
const DEFAULT_MAX_TOKENS: usize = 384;
const MAX_ASPECT: usize = 8;
const TOWERS: [&str; 3] = ["vision.", "aligner.", "image_"];
const MARKERS: [(&str, &str); 4] = [
    ("v.token_embd.img_start", "image_start"),
    ("v.token_embd.img_end", "image_end"),
    ("v.image_newline", "image_newline"),
    ("v.token_embd.img_pad", "image_pad"),
];

pub fn deepseek_v4_mmproj_spec(checkpoint: &Checkpoint) -> Result<MmprojSpec> {
    let config = &checkpoint.config;
    let count = |key: &str| req_usize(config, &[key], FAMILY);
    let layers = count("vision_n_layers")?;
    let patch = count("vision_patch_size")?;
    let ratio = count("vision_downsample_ratio")?;
    if count("vision_max_wh_ratio")? != MAX_ASPECT {
        bail!("{FAMILY}: a projector has no key for an aspect limit other than {MAX_ASPECT}");
    }
    let normalization = |key: &str| {
        preproc_f32_array(checkpoint, key, FAMILY).unwrap_or_else(|_| vec![MIDPOINT; CHANNELS])
    };
    let mut spec = MmprojSpec::default();
    push_vision_header(
        &mut spec.metadata,
        &VisionHeader {
            projection_dim: text_hidden_size(config, FAMILY)?,
            image_size: patch * ratio * WARMUP_TOKENS_PER_SIDE,
            patch_size: patch,
            embedding_length: count("vision_dim")?,
            feed_forward_length: count("vision_inter_dim")?,
            block_count: layers,
            head_count: count("vision_n_heads")?,
            image_mean: normalization("image_mean"),
            image_std: normalization("image_std"),
        },
    );
    let mut set = |key: &str, value| spec.metadata.push((key.to_string(), value));
    set("clip.projector_type", Value::String("deepseek4v".into()));
    set(
        "clip.vision.attention.layer_norm_epsilon",
        Value::F32(NORM_EPS),
    );
    set("clip.use_silu", Value::Bool(true));
    set(
        "clip.vision.projector.scale_factor",
        Value::U32(ratio as u32),
    );
    set(
        "clip.vision.image_min_pixels",
        Value::U32(count("vision_min_pixels")? as u32),
    );
    let max_tokens = count("vision_max_n_token")?;
    if max_tokens != DEFAULT_MAX_TOKENS {
        let max_pixels = max_tokens * (patch * ratio).pow(2);
        set(
            "clip.vision.image_max_pixels",
            Value::U32(max_pixels as u32),
        );
    }

    let tensors = &mut spec.tensors;
    let width = checkpoint.shape(PATCHES)?[0];
    tensors.push(MmprojTensor::new(
        "v.patch_embd.weight",
        Source::tensor(PATCHES).reshape(vec![width, CHANNELS, patch, patch]),
        Role::PatchConv,
    ));
    tensors.push(MmprojTensor::new(
        "v.patch_embd.bias",
        Source::tensor("vision.patch_embed.proj.bias"),
        Role::Float,
    ));
    for layer in 0..layers {
        let (theirs, ours) = (format!("v.blk.{layer}"), format!("vision.blocks.{layer}"));
        push_linears(
            checkpoint,
            tensors,
            (&theirs, &ours),
            &[
                ("ln1", "norm1", Role::Float),
                ("ln2", "norm2", Role::Float),
                ("attn_qkv", "attn.wqkv", Role::Matrix),
                ("attn_out", "attn.wo", Role::Matrix),
                ("ffn_down", "mlp.w2", Role::Matrix),
            ],
        );
        // the gate's rows, then the up projection's
        let fused = format!("{ours}.mlp.w1.weight");
        let half = checkpoint.shape(&fused)?[0] / 2;
        for (part, name) in ["ffn_gate", "ffn_up"].iter().enumerate() {
            tensors.push(MmprojTensor::new(
                format!("{theirs}.{name}.weight"),
                Source::tensor(&fused).rows(part * half, half),
                Role::Matrix,
            ));
        }
    }
    push_linear(checkpoint, tensors, "v.post_ln", "vision.norm", Role::Float);
    push_linears(
        checkpoint,
        tensors,
        ("mm", "aligner"),
        &[("1", "w1", Role::Matrix), ("2", "w2", Role::Matrix)],
    );
    for (name, source) in MARKERS {
        tensors.push(MmprojTensor::new(name, Source::tensor(source), Role::Float));
    }
    require_all_written(checkpoint, &spec, &TOWERS)?;
    Ok(spec)
}

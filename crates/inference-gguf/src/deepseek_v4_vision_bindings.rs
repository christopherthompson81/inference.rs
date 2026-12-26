//! DeepSeek-V4 vision bindings and config synthesis from a `deepseek4` text GGUF
//! paired with a `deepseek4v` projector GGUF.

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};
use inference_tensor::quantized::gguf_file::Value;
use serde_json::json;

use super::multimodal_binding_utils::{
    TensorInventory, bind_required, bind_required_linear, bind_required_with, map_usize,
    metadata_string, validate_projector,
};
use super::normal_config::synthesize_normal_config_value;
use super::normal_registry::CanonicalGgufArchitecture;

pub const PROJECTOR: &str = "deepseek4v";
pub const TEXT_ARCHITECTURE: &str = "deepseek4";
pub const PROJECTOR_41: &str = "deepseek41v";
pub const TEXT_ARCHITECTURE_41: &str = "deepseek41";
// llama.cpp has these two of V4.1 in its code, not in the file
const MAX_N_TOKEN_41: usize = 1024;
const NO_MAX_WH_RATIO: usize = 0;
const FAMILY: &str = "DeepSeek-V4 Vision";
const DEFAULT_ROPE_THETA: f64 = 10_000.0;
const DEFAULT_DOWNSAMPLE_RATIO: usize = 3;
const DEFAULT_MAX_N_TOKEN: usize = 384;
const DEFAULT_MIN_PIXELS: usize = 147_456;
const DEFAULT_MAX_WH_RATIO: usize = 8;
const DEFAULT_RMS_NORM_EPS: f64 = 1e-6;
const CHANNELS: usize = 3;
const IMAGE_PAD: &str = "v.token_embd.img_pad";

fn optional_usize(metadata: &HashMap<String, Value>, key: &str) -> Result<Option<usize>> {
    if !metadata.contains_key(key) {
        return Ok(None);
    }
    map_usize(metadata, key).map(Some)
}

fn optional_f64(metadata: &HashMap<String, Value>, key: &str) -> Result<Option<f64>> {
    let Some(value) = metadata.get(key) else {
        return Ok(None);
    };
    match value {
        Value::F32(v) => Ok(Some(f64::from(*v))),
        Value::F64(v) => Ok(Some(*v)),
        _ => bail!("GGUF metadata `{key}` must be a float"),
    }
}

fn is_v41(archive: &GgufArchive) -> Result<bool> {
    Ok(metadata_string(archive, "general.architecture")? == Some(TEXT_ARCHITECTURE_41))
}

pub fn build_deepseek_v4_vision_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    let (projector, architecture) = match is_v41(archive)? {
        true => (PROJECTOR_41, CanonicalGgufArchitecture::DeepSeek41),
        false => (PROJECTOR, CanonicalGgufArchitecture::DeepSeek4),
    };
    validate_projector(archive, projector)?;
    let mut bindings = super::normal_bindings::build_normal_bindings(
        archive,
        &NormalLoaderType::DeepSeekV4,
        architecture,
    )?;
    let inventory = TensorInventory::from_archive(archive);
    bind_deepseek_v4_vision(&inventory, &mut bindings)?;
    Ok(bindings)
}

fn bind_deepseek_v4_vision(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    // `conversion/deepseek.py` reshapes `(dim, 3*p*p)` directly to `(dim, 3, p, p)` without permuting.
    bind_required_with(
        inventory,
        bindings,
        "vision.patch_embed.proj.weight",
        "v.patch_embd.weight",
        |source, shape| {
            let &[out, c, py, px] = shape else {
                bail!("{FAMILY} patch embedding is {shape:?}, expected 4D conv");
            };
            anyhow::ensure!(c == CHANNELS, "{FAMILY} patch embedding has {c} channels");
            Ok(GgufTensorBinding::tensor(source).reshape(vec![out, c * py * px]))
        },
    )?;
    if inventory.contains("v.patch_embd.bias") {
        bind_required(
            inventory,
            bindings,
            "vision.patch_embed.proj.bias",
            "v.patch_embd.bias",
        )?;
    }

    for layer in inventory.require_layers("v.blk.", FAMILY)? {
        let src = format!("v.blk.{layer}");
        let dst = format!("vision.blocks.{layer}");
        bind_required(
            inventory,
            bindings,
            format!("{dst}.norm1.weight"),
            format!("{src}.ln1.weight"),
        )?;
        bind_required(
            inventory,
            bindings,
            format!("{dst}.norm2.weight"),
            format!("{src}.ln2.weight"),
        )?;
        bind_required_linear(
            inventory,
            bindings,
            &format!("{dst}.attn.wqkv"),
            &format!("{src}.attn_qkv"),
        )?;
        bind_required_linear(
            inventory,
            bindings,
            &format!("{dst}.attn.wo"),
            &format!("{src}.attn_out"),
        )?;
        bind_required(
            inventory,
            bindings,
            format!("{dst}.mlp.w1_gate.weight"),
            format!("{src}.ffn_gate.weight"),
        )?;
        bind_required(
            inventory,
            bindings,
            format!("{dst}.mlp.w1_up.weight"),
            format!("{src}.ffn_up.weight"),
        )?;
        bind_required(
            inventory,
            bindings,
            format!("{dst}.mlp.w2.weight"),
            format!("{src}.ffn_down.weight"),
        )?;
    }

    bind_required(
        inventory,
        bindings,
        "vision.norm.weight",
        "v.post_ln.weight",
    )?;
    bind_required_linear(inventory, bindings, "aligner.w1", "mm.1")?;
    bind_required_linear(inventory, bindings, "aligner.w2", "mm.2")?;

    for (dst, src) in [
        ("image_start", "v.token_embd.img_start"),
        ("image_end", "v.token_embd.img_end"),
        ("image_newline", "v.image_newline"),
    ] {
        bind_required(inventory, bindings, dst, src)?;
    }
    // V4.1 pads no image
    if inventory.contains(IMAGE_PAD) {
        bind_required(inventory, bindings, "image_pad", IMAGE_PAD)?;
    }
    Ok(())
}

pub fn synthesize_deepseek_v4_vision_config(archive: &GgufArchive) -> Result<String> {
    let v41 = is_v41(archive)?;
    let meta = archive.metadata();
    let tensor_names: Vec<String> = archive.tensors().keys().cloned().collect();
    let mut cfg =
        synthesize_normal_config_value(&NormalLoaderType::DeepSeekV4, meta, &tensor_names)?;

    let vision_n_layers = map_usize(meta, "clip.vision.block_count")?;
    let vision_dim = map_usize(meta, "clip.vision.embedding_length")?;
    let vision_n_heads = map_usize(meta, "clip.vision.attention.head_count")?;
    let vision_inter_dim = map_usize(meta, "clip.vision.feed_forward_length")?;
    let vision_patch_size = map_usize(meta, "clip.vision.patch_size")?;
    let vision_downsample_ratio = optional_usize(meta, "clip.vision.projector.scale_factor")?
        .unwrap_or(DEFAULT_DOWNSAMPLE_RATIO);
    let vision_min_pixels =
        optional_usize(meta, "clip.vision.image_min_pixels")?.unwrap_or(DEFAULT_MIN_PIXELS);
    let vision_rms_norm_eps = optional_f64(meta, "clip.vision.attention.layer_norm_epsilon")?
        .unwrap_or(DEFAULT_RMS_NORM_EPS);
    let vision_rope_theta =
        optional_f64(meta, "clip.vision.rope.freq_base")?.unwrap_or(DEFAULT_ROPE_THETA);
    let patch_area =
        vision_patch_size * vision_patch_size * vision_downsample_ratio * vision_downsample_ratio;
    let vision_max_n_token = match optional_usize(meta, "clip.vision.image_max_pixels")? {
        Some(max_px) if patch_area > 0 => (max_px / patch_area).max(16),
        _ if v41 => MAX_N_TOKEN_41,
        _ => DEFAULT_MAX_N_TOKEN,
    };
    let max_wh_ratio = if v41 {
        NO_MAX_WH_RATIO
    } else {
        DEFAULT_MAX_WH_RATIO
    };

    let obj = cfg
        .as_object_mut()
        .context("DeepSeek-V4 config synthesis must produce an object")?;
    obj.insert("architectures".into(), json!(["DeepseekV4ForCausalLM"]));
    obj.insert("vision_n_layers".into(), json!(vision_n_layers));
    obj.insert("vision_dim".into(), json!(vision_dim));
    obj.insert("vision_n_heads".into(), json!(vision_n_heads));
    obj.insert("vision_inter_dim".into(), json!(vision_inter_dim));
    obj.insert("vision_patch_size".into(), json!(vision_patch_size));
    obj.insert("vision_rope_theta".into(), json!(vision_rope_theta));
    obj.insert(
        "vision_downsample_ratio".into(),
        json!(vision_downsample_ratio),
    );
    obj.insert("vision_min_pixels".into(), json!(vision_min_pixels));
    obj.insert("vision_max_n_token".into(), json!(vision_max_n_token));
    obj.insert("vision_max_wh_ratio".into(), json!(max_wh_ratio));
    obj.insert("vision_rms_norm_eps".into(), json!(vision_rms_norm_eps));

    Ok(serde_json::to_string(&cfg)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deepseek_v4_vision_bindings_reshape_patch_without_permute() {
        let tensors = [
            ("v.patch_embd.weight", vec![16usize, 3, 4, 4]),
            ("v.patch_embd.bias", vec![16]),
            ("v.blk.0.ln1.weight", vec![16]),
            ("v.blk.0.ln2.weight", vec![16]),
            ("v.blk.0.attn_qkv.weight", vec![48, 16]),
            ("v.blk.0.attn_qkv.bias", vec![48]),
            ("v.blk.0.attn_out.weight", vec![16, 16]),
            ("v.blk.0.attn_out.bias", vec![16]),
            ("v.blk.0.ffn_gate.weight", vec![32, 16]),
            ("v.blk.0.ffn_up.weight", vec![32, 16]),
            ("v.blk.0.ffn_down.weight", vec![16, 32]),
            ("v.post_ln.weight", vec![16]),
            ("mm.1.weight", vec![32, 144]),
            ("mm.1.bias", vec![32]),
            ("mm.2.weight", vec![32, 32]),
            ("mm.2.bias", vec![32]),
            ("v.token_embd.img_start", vec![32]),
            ("v.token_embd.img_end", vec![32]),
            ("v.image_newline", vec![32]),
            ("v.token_embd.img_pad", vec![32]),
        ];
        let inv = TensorInventory::new(tensors.iter().map(|(n, s)| (*n, s.as_slice())));
        let mut bindings = GgufBindingMap::new();
        bind_deepseek_v4_vision(&inv, &mut bindings).unwrap();
        assert_eq!(bindings.iter().count(), tensors.len());
        assert_eq!(
            bindings.get("vision.patch_embed.proj.weight"),
            Some(&GgufTensorBinding::tensor("v.patch_embd.weight").reshape(vec![16, 48]))
        );
        assert_eq!(
            bindings.get("vision.blocks.0.mlp.w1_gate.weight"),
            Some(&GgufTensorBinding::tensor("v.blk.0.ffn_gate.weight"))
        );
        assert_eq!(
            bindings.get("vision.blocks.0.mlp.w1_up.weight"),
            Some(&GgufTensorBinding::tensor("v.blk.0.ffn_up.weight"))
        );
        assert_eq!(
            bindings.get("image_start"),
            Some(&GgufTensorBinding::tensor("v.token_embd.img_start"))
        );
    }
}

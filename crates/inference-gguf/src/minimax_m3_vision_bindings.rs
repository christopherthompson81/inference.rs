//! Native GGUF bindings and config synthesis for MiniMax-M3 multimodal
//! (`minimax-m3` text + `minimax_m3` mmproj).

use anyhow::{Result, bail};
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};
use inference_tensor::quantized::gguf_file::Value;
use serde_json::json;

use super::multimodal_binding_utils::{
    TensorInventory, bind_required, bind_required_linear, map_usize, validate_architecture,
    validate_projector,
};
use super::normal_bindings::build_normal_bindings;
use super::normal_config::synthesize_normal_config_value;
use super::normal_registry::CanonicalGgufArchitecture;
use super::whisper_audio_bindings::token_id;

const FAMILY: &str = "MiniMax-M3";
const DEFAULT_MERGE_SIZE: usize = 2;
const DEFAULT_LAYER_NORM_EPS: f64 = 1e-5;
const DEFAULT_IMAGE_TOKEN_ID: u32 = 200_025;
const DEFAULT_VIDEO_TOKEN_ID: u32 = 200_026;
const DEFAULT_ROPE_THETA: f64 = 10_000.0;

pub const MINIMAX_M3_TEXT_ARCHITECTURE: &str = "minimax-m3";
pub const MINIMAX_M3_PROJECTOR: &str = "minimax_m3";

/// Reverses llama.cpp's `[Ta Tb | Ha Hb | Wa Wb | pad]` permutation back to HF `[Ta Ha Wa | Tb Hb Wb | pad]`.
fn unpermute_vit_qk(
    binding: GgufTensorBinding,
    shape: &[usize],
    num_heads: usize,
) -> Result<GgufTensorBinding> {
    let out_dim = shape[0];
    if num_heads == 0 || !out_dim.is_multiple_of(num_heads) {
        bail!("{FAMILY} vision q/k shape {shape:?} is incompatible with {num_heads} heads");
    }
    let d_head = out_dim / num_heads;
    let ah = (d_head / 3) / 2;
    let rot = 6 * ah;
    let pad = d_head - rot;
    let mut by_head = vec![num_heads, d_head];
    by_head.extend_from_slice(&shape[1..]);
    let mut rot_shape = vec![num_heads, 3, 2, ah];
    rot_shape.extend_from_slice(&shape[1..]);
    let mut rot_flat = vec![num_heads, rot];
    rot_flat.extend_from_slice(&shape[1..]);
    let b = binding.reshape(by_head);
    let rot_part = b
        .clone()
        .slice(1, 0, rot)
        .reshape(rot_shape)
        .transpose(1, 2)
        .reshape(rot_flat);
    let out = if pad > 0 {
        GgufTensorBinding::concat(vec![rot_part, b.slice(1, rot, pad)], 1)
    } else {
        rot_part
    };
    Ok(out.reshape(shape.to_vec()))
}

fn bind_qk_linear(
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
    target_base: &str,
    source_base: &str,
    num_heads: usize,
) -> Result<()> {
    let w_src = format!("{source_base}.weight");
    let w_shape = inventory.shape(&w_src)?;
    bindings.insert(
        format!("{target_base}.weight"),
        unpermute_vit_qk(GgufTensorBinding::tensor(&w_src), w_shape, num_heads)?,
    );
    let b_src = format!("{source_base}.bias");
    if inventory.contains(&b_src) {
        let b_shape = inventory.shape(&b_src)?;
        bindings.insert(
            format!("{target_base}.bias"),
            unpermute_vit_qk(GgufTensorBinding::tensor(&b_src), b_shape, num_heads)?,
        );
    }
    Ok(())
}

pub fn build_minimax_m3_vl_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, MINIMAX_M3_TEXT_ARCHITECTURE)?;
    validate_projector(archive, MINIMAX_M3_PROJECTOR)?;
    let mut bindings = build_normal_bindings(
        archive,
        &NormalLoaderType::MinimaxM3,
        CanonicalGgufArchitecture::MinimaxM3,
    )?;
    let inventory = TensorInventory::from_archive(archive);
    let num_heads = map_usize(archive.metadata(), "clip.vision.attention.head_count")?;

    let first = "v.patch_embd.weight";
    let second = "v.patch_embd.weight.1";
    let shape = inventory.shape(first)?;
    let patch_binding = if inventory.contains(second) {
        if inventory.shape(second)? != shape {
            bail!("{FAMILY} vision temporal patch tensors have different shapes");
        }
        GgufTensorBinding::stack(
            vec![
                GgufTensorBinding::tensor(first),
                GgufTensorBinding::tensor(second),
            ],
            2,
        )
    } else if shape.len() == 5 {
        GgufTensorBinding::tensor(first)
    } else {
        GgufTensorBinding::stack(vec![GgufTensorBinding::tensor(first)], 2)
    };
    let tower = "vision_tower.vision_model";
    bindings.insert(
        format!("{tower}.embeddings.patch_embedding.weight"),
        patch_binding,
    );
    bind_required(
        &inventory,
        &mut bindings,
        format!("{tower}.pre_layrnorm.weight"),
        "v.pre_ln.weight",
    )?;
    bind_required(
        &inventory,
        &mut bindings,
        format!("{tower}.pre_layrnorm.bias"),
        "v.pre_ln.bias",
    )?;

    for layer in inventory.require_layers("v.blk.", FAMILY)? {
        let dst = format!("{tower}.encoder.layers.{layer}");
        let src = format!("v.blk.{layer}");
        bind_required_linear(
            &inventory,
            &mut bindings,
            &format!("{dst}.layer_norm1"),
            &format!("{src}.ln1"),
        )?;
        bind_required_linear(
            &inventory,
            &mut bindings,
            &format!("{dst}.layer_norm2"),
            &format!("{src}.ln2"),
        )?;
        bind_qk_linear(
            &inventory,
            &mut bindings,
            &format!("{dst}.self_attn.q_proj"),
            &format!("{src}.attn_q"),
            num_heads,
        )?;
        bind_qk_linear(
            &inventory,
            &mut bindings,
            &format!("{dst}.self_attn.k_proj"),
            &format!("{src}.attn_k"),
            num_heads,
        )?;
        bind_required_linear(
            &inventory,
            &mut bindings,
            &format!("{dst}.self_attn.v_proj"),
            &format!("{src}.attn_v"),
        )?;
        bind_required_linear(
            &inventory,
            &mut bindings,
            &format!("{dst}.self_attn.out_proj"),
            &format!("{src}.attn_out"),
        )?;
        bind_required_linear(
            &inventory,
            &mut bindings,
            &format!("{dst}.mlp.fc1"),
            &format!("{src}.ffn_up"),
        )?;
        bind_required_linear(
            &inventory,
            &mut bindings,
            &format!("{dst}.mlp.fc2"),
            &format!("{src}.ffn_down"),
        )?;
    }

    for (dst, src) in [
        ("multi_modal_projector.linear_1", "mm.1"),
        ("multi_modal_projector.linear_2", "mm.2"),
        ("patch_merge_mlp.linear_1", "mm.merger.fc1"),
        ("patch_merge_mlp.linear_2", "mm.merger.fc2"),
    ] {
        bind_required_linear(&inventory, &mut bindings, dst, src)?;
    }
    Ok(bindings)
}

fn map_f64(meta: &std::collections::HashMap<String, Value>, key: &str) -> Option<f64> {
    match meta.get(key)? {
        Value::F32(v) => Some(f64::from(*v)),
        Value::F64(v) => Some(*v),
        _ => None,
    }
}

pub fn synthesize_minimax_m3_vl_config(archive: &GgufArchive) -> Result<String> {
    let meta = archive.metadata();
    let tensor_names: Vec<String> = archive.tensors().keys().cloned().collect();
    let text_config =
        synthesize_normal_config_value(&NormalLoaderType::MinimaxM3, meta, &tensor_names)?;
    let hidden_size = map_usize(meta, "clip.vision.embedding_length")?;
    let intermediate_size = map_usize(meta, "clip.vision.feed_forward_length")?;
    let num_hidden_layers = map_usize(meta, "clip.vision.block_count")?;
    let num_attention_heads = map_usize(meta, "clip.vision.attention.head_count")?;
    let patch_size = map_usize(meta, "clip.vision.patch_size")?;
    let image_size = map_usize(meta, "clip.vision.image_size").unwrap_or(2016);
    let projection_dim = map_usize(meta, "clip.vision.projection_dim").ok();
    let merge_size =
        map_usize(meta, "clip.vision.spatial_merge_size").unwrap_or(DEFAULT_MERGE_SIZE);
    let eps =
        map_f64(meta, "clip.vision.attention.layer_norm_epsilon").unwrap_or(DEFAULT_LAYER_NORM_EPS);
    let temporal_patch_size = if archive.tensors().contains_key("v.patch_embd.weight.1") {
        2
    } else {
        1
    };
    let projector_hidden_size = archive
        .tensors()
        .get("mm.1.weight")
        .map(|t| t.shape()[0])
        .or(projection_dim)
        .unwrap_or(hidden_size);
    let image_token_index =
        token_id(meta, "]<]image[>[", FAMILY).unwrap_or(DEFAULT_IMAGE_TOKEN_ID as usize) as u32;
    let video_token_index =
        token_id(meta, "]<]video[>[", FAMILY).unwrap_or(DEFAULT_VIDEO_TOKEN_ID as usize) as u32;

    let config = json!({
        "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
        "model_type": "minimax_m3_vl",
        "image_token_index": image_token_index,
        "video_token_index": video_token_index,
        "projector_hidden_size": projector_hidden_size,
        "vision_config": {
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_hidden_layers": num_hidden_layers,
            "num_attention_heads": num_attention_heads,
            "num_channels": 3,
            "image_size": image_size,
            "patch_size": patch_size,
            "temporal_patch_size": temporal_patch_size,
            "spatial_merge_size": merge_size,
            "projection_dim": projection_dim,
            "layer_norm_eps": eps,
            "rope_theta": DEFAULT_ROPE_THETA,
            "hidden_act": "gelu",
        },
        "text_config": text_config,
    });
    Ok(serde_json::to_string(&config)?)
}

//! dots3-note from llama.cpp's GGUF pair: a `dots3note` text GGUF beside a `dots3note_v` projector.

use anyhow::Result;
use inference_nn::loaders::NormalLoaderType;
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};
use serde_json::json;

use super::{
    mimo_v2_mm_bindings::integers,
    multimodal_binding_utils::{
        TensorInventory, bind_required, bind_required_linear, map_usize, validate_architecture,
        validate_projector,
    },
    nemotron_omni_bindings::map_f64,
    normal_bindings::build_normal_bindings,
    normal_config::synthesize_normal_config_value,
    normal_registry::CanonicalGgufArchitecture,
    whisper_audio_bindings::token_id,
};

pub const PROJECTOR: &str = "dots3note_v";
pub const TEXT_ARCHITECTURE: &str = "dots3note";
const FAMILY: &str = "dots3-note";
const TOWER: &str = "vision_encoder";
const BLOCKS: &str = "v.blk.";
const MLP: [(&str, &str); 3] = [("fc1", "ffn_gate"), ("fc2", "ffn_down"), ("fc3", "ffn_up")];

pub fn build_dots3_note_mm_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let mut bindings = build_normal_bindings(
        archive,
        &NormalLoaderType::Dots3Note,
        CanonicalGgufArchitecture::Dots3Note,
    )?;
    bind_eyes(&TensorInventory::from_archive(archive), &mut bindings)?;
    Ok(bindings)
}

fn bind_eyes(inventory: &TensorInventory<'_>, bindings: &mut GgufBindingMap) -> Result<()> {
    for (native, source) in [
        ("patch_embed.proj", "v.patch_embd"),
        ("adapter.ln_q", "mm.input_norm"),
        ("adapter.mlp.0", "mm.0"),
        ("adapter.mlp.2", "mm.2"),
    ] {
        bind_required_linear(inventory, bindings, &format!("{TOWER}.{native}"), source)?;
    }
    for (native, source) in [
        ("patch_embed.norm", "v.pre_ln"),
        ("post_trunk_norm", "mm.post_norm"),
    ] {
        let (native, source) = (
            format!("{TOWER}.{native}.weight"),
            format!("{source}.weight"),
        );
        bind_required(inventory, bindings, native, source)?;
    }
    for layer in inventory.require_layers(BLOCKS, FAMILY)? {
        let (native, source) = (
            format!("{TOWER}.blocks.{layer}"),
            format!("{BLOCKS}{layer}"),
        );
        let mut bind = |to: &str, from: &str| {
            let (to, from) = (format!("{native}.{to}"), format!("{source}.{from}.weight"));
            bind_required(inventory, bindings, to, from)
        };
        for (to, from) in [
            ("norm_1.weight", "ln1"),
            ("norm_2.weight", "ln2"),
            ("attn.qkv.weight", "attn_qkv"),
            ("attn.proj.weight", "attn_out"),
            ("attn.q_norm.weight", "attn_q_norm"),
            ("attn.k_norm.weight", "attn_k_norm"),
        ] {
            bind(to, from)?;
        }
        if !inventory.contains(&format!("{source}.ffn_gate_inp.weight")) {
            for (to, from) in MLP {
                bind(&format!("mlp.{to}.weight"), from)?;
            }
            continue;
        }
        bind("mlp.gate_weight", "ffn_gate_inp")?;
        bind("mlp.router_bias", "exp_probs_b")?;
        for (to, from) in MLP {
            let stack = format!("{source}.{from}_exps.weight");
            let [experts, rows, columns] = *inventory.shape(&stack)? else {
                anyhow::bail!("{FAMILY}'s `{stack}` has a matrix an expert");
            };
            for expert in 0..experts {
                bindings.insert(
                    format!("{native}.mlp.experts.{expert}.{to}.weight"),
                    GgufTensorBinding::tensor(stack.as_str())
                        .slice(0, expert, 1)
                        .reshape(vec![rows, columns]),
                );
            }
        }
    }
    Ok(())
}

/// The published config from the merged text and projector GGUFs.
pub fn synthesize_dots3_note_mm_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    let tensor_names = archive.tensors().keys().cloned().collect::<Vec<_>>();
    let mut config =
        synthesize_normal_config_value(&NormalLoaderType::Dots3Note, metadata, &tensor_names)?;
    let inventory = TensorInventory::from_archive(archive);
    let vision = |key: &str| map_usize(metadata, &format!("clip.vision.{key}"));
    let token = |token: &str| token_id(metadata, token, FAMILY);
    let experts = integers(archive, "clip.vision.expert_count_per_layer")?;
    let routed = experts.iter().position(|&count| count > 0);
    let expert_width = match routed {
        Some(layer) => inventory.shape(&format!("{BLOCKS}{layer}.ffn_gate_exps.weight"))?[1],
        None => 0,
    };
    config["architectures"] = json!(["Dots3NoteForCausalLM"]);
    config["image_token_id"] = json!(token("<|imgpad|>")?);
    config["video_token_id"] = json!(token("<|video_pad|>")?);
    config["audio_token_id"] = json!(token("<|audio_comp_pad|>")?);
    config["min_pixels"] = json!(vision("image_min_pixels")?);
    config["max_pixels"] = json!(vision("image_max_pixels")?);
    config["vision_config"] = json!({
        "embed_dim": vision("embedding_length")?,
        "hidden_size": config["hidden_size"],
        "intermediate_size": vision("feed_forward_length")?,
        "moe_intermediate_size": expert_width,
        "num_hidden_layers": vision("block_count")?,
        "num_attention_heads": vision("attention.head_count")?,
        "patch_size": vision("patch_size")?,
        "spatial_merge_size": vision("spatial_merge_size")?,
        "rms_norm_eps": map_f64(metadata, "clip.vision.attention.layer_norm_epsilon")?,
        "pyramid_num_routed": experts,
        "capacity_factor": vision("expert_used_count")?,
    });
    Ok(config.to_string())
}

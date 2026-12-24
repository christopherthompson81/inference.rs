//! SenseNova U1 from llama.cpp's GGUF pair, whose query and key norms hold both halves of a head in one tensor.

use anyhow::Result;
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};
use serde_json::json;

use super::{
    multimodal_binding_utils::{
        TensorInventory, bind_llama_text, bind_required_linear, bind_required_with, map_usize,
        validate_architecture, validate_projector,
    },
    nemotron_omni_bindings::map_f64,
    whisper_audio_bindings::token_id,
};

pub const PROJECTOR: &str = "sensenova_u1";
pub const TEXT_ARCHITECTURE: &str = "sensenova_u1";
const FAMILY: &str = "SenseNova U1";
const IMAGE_TOKEN: &str = "<IMG_CONTEXT>";
const TEXT: &str = "language_model.model";
const LM_HEAD: &str = "language_model.lm_head";
const TOWER: &str = "vision_model.embeddings";
const OUTPUT: &str = "output.weight";
const EMBEDDING: &str = "token_embd.weight";
// neither the converter nor llama.cpp knows another
const VISION_ROPE_THETA: f64 = 10_000.;

pub fn build_sensenova_u1_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let inventory = TensorInventory::from_archive(archive);
    let mut bindings = GgufBindingMap::new();
    bind_llama_text(&inventory, &mut bindings, TEXT, LM_HEAD, FAMILY)?;
    for layer in inventory.require_layers("blk.", FAMILY)? {
        for side in ["q", "k"] {
            for (half, name) in ["norm", "norm_hw"].into_iter().enumerate() {
                let native = format!("{TEXT}.layers.{layer}.self_attn.{side}_{name}.weight");
                let source = format!("blk.{layer}.attn_{side}_norm.weight");
                bind_required_with(
                    &inventory,
                    &mut bindings,
                    native,
                    source,
                    |source, shape| {
                        let len = shape[0] / 2;
                        Ok(GgufTensorBinding::tensor(source).slice(0, half * len, len))
                    },
                )?;
            }
        }
    }
    for (native, source) in [
        ("patch_embedding", "v.patch_embd"),
        ("dense_embedding", "mm.0"),
    ] {
        let native = format!("{TOWER}.{native}");
        bind_required_linear(&inventory, &mut bindings, &native, source)?;
    }
    Ok(bindings)
}

/// The published config's sections, from the merged text and projector GGUFs.
pub fn synthesize_sensenova_u1_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    let inventory = TensorInventory::from_archive(archive);
    let text = |key: &str| map_usize(metadata, &format!("{TEXT_ARCHITECTURE}.{key}"));
    let text_f64 = |key: &str| map_f64(metadata, &format!("{TEXT_ARCHITECTURE}.{key}"));
    let vision = |key: &str| map_usize(metadata, &format!("clip.vision.{key}"));
    let config = json!({
        "architectures": ["NEOChatModel"],
        "image_token_id": token_id(metadata, IMAGE_TOKEN, FAMILY)?,
        "tie_word_embeddings": !inventory.contains(OUTPUT),
        "vision_config": {
            "hidden_size": vision("embedding_length")?,
            "patch_size": vision("patch_size")?,
            "rope_theta_vision": VISION_ROPE_THETA,
        },
        "llm_config": {
            "vocab_size": inventory.shape(EMBEDDING)?[0],
            "hidden_size": text("embedding_length")?,
            "intermediate_size": text("feed_forward_length")?,
            "num_hidden_layers": text("block_count")?,
            "num_attention_heads": text("attention.head_count")?,
            "num_key_value_heads": text("attention.head_count_kv")?,
            "head_dim": text("attention.key_length")?,
            "hidden_act": "silu",
            "max_position_embeddings": text("context_length")?,
            "rms_norm_eps": text_f64("attention.layer_norm_rms_epsilon")?,
            "rope_theta": text_f64("rope.freq_base")?,
            "rope_theta_hw": text_f64("rope.freq_base_spatial")?,
        },
    });
    Ok(config.to_string())
}

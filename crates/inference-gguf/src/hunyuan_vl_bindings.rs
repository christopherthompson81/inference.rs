//! HunyuanVL and HunyuanOCR from llama.cpp's GGUF pair, a `hunyuan_vl` text GGUF beside a `hunyuanvl` projector.

use anyhow::{Context, Result};
use inference_quant::{GgufArchive, GgufBindingMap};
use serde_json::json;

use super::{
    multimodal_binding_utils::{
        TensorInventory, bind_required, bind_required_linear, bind_required_linears, map_usize,
        validate_architecture, validate_projector,
    },
    nemotron_omni_bindings::map_f64,
    whisper_audio_bindings::token_id,
};

pub const PROJECTOR: &str = "hunyuanvl";
pub const TEXT_ARCHITECTURE: &str = "hunyuan_vl";
const FAMILY: &str = "HunyuanVL";
// llama.cpp's converter spells U+2581 as a space
const IMAGE_TOKENS: [&str; 2] = [
    "<\u{ff5c}hy_place holder no 102\u{ff5c}>",
    "<\u{ff5c}hy_place\u{2581}holder\u{2581}no\u{2581}102\u{ff5c}>",
];
const EMBEDDING: &str = "token_embd.weight";
const OUTPUT: &str = "output.weight";
const TOWER: &str = "vit";
const PATCHES: &str = "vit.embeddings.patch_embedding";
const POSITIONS: &str = "v.position_embd.weight";
const PROJECTOR_NATIVE: &str = "vit.perceive";

pub fn build_hunyuan_vl_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let inventory = TensorInventory::from_archive(archive);
    let mut bindings = GgufBindingMap::new();
    for (native, source) in [
        ("model.embed_tokens.weight", EMBEDDING),
        ("model.norm.weight", "output_norm.weight"),
        ("vit.embeddings.position_embedding.weight", POSITIONS),
        ("vit.perceive.before_rms.weight", "mm.pre_norm.weight"),
        ("vit.perceive.after_rms.weight", "mm.post_norm.weight"),
        ("vit.perceive.image_newline", "v.image_newline"),
        ("vit.perceive.image_begin", "mm.image_begin"),
        ("vit.perceive.image_end", "mm.image_end"),
        ("vit.perceive.image_sep", "v.view_seperator"),
    ] {
        bind_required(&inventory, &mut bindings, native, source)?;
    }
    if inventory.contains(OUTPUT) {
        bind_required(&inventory, &mut bindings, "lm_head.weight", OUTPUT)?;
    }
    for layer in inventory.require_layers("blk.", FAMILY)? {
        bind_required_linears(
            &inventory,
            &mut bindings,
            &format!("model.layers.{layer}"),
            &format!("blk.{layer}"),
            &[
                ("self_attn.q_proj", "attn_q"),
                ("self_attn.k_proj", "attn_k"),
                ("self_attn.v_proj", "attn_v"),
                ("self_attn.o_proj", "attn_output"),
                ("self_attn.query_layernorm", "attn_q_norm"),
                ("self_attn.key_layernorm", "attn_k_norm"),
                ("mlp.gate_proj", "ffn_gate"),
                ("mlp.up_proj", "ffn_up"),
                ("mlp.down_proj", "ffn_down"),
                ("input_layernorm", "attn_norm"),
                ("post_attention_layernorm", "ffn_norm"),
            ],
        )?;
    }
    for layer in inventory.require_layers("v.blk.", FAMILY)? {
        bind_required_linears(
            &inventory,
            &mut bindings,
            &format!("{TOWER}.layers.{layer}"),
            &format!("v.blk.{layer}"),
            &[
                ("self_attn.q_proj", "attn_q"),
                ("self_attn.k_proj", "attn_k"),
                ("self_attn.v_proj", "attn_v"),
                ("self_attn.o_proj", "attn_out"),
                ("mlp.dense_h_to_4h", "ffn_up"),
                ("mlp.dense_4h_to_h", "ffn_down"),
                ("input_layernorm", "ln1"),
                ("post_attention_layernorm", "ln2"),
            ],
        )?;
    }
    bind_required_linear(&inventory, &mut bindings, PATCHES, "v.patch_embd")?;
    for (native, source) in [
        ("proj.0", "mm.0"),
        ("proj.2", "mm.2"),
        ("mlp", "mm.model.fc"),
    ] {
        let native = format!("{PROJECTOR_NATIVE}.{native}");
        bind_required_linear(&inventory, &mut bindings, &native, source)?;
    }
    Ok(bindings)
}

/// The published config, from the merged text and projector GGUFs.
pub fn synthesize_hunyuan_vl_config(archive: &GgufArchive) -> Result<String> {
    let metadata = archive.metadata();
    let inventory = TensorInventory::from_archive(archive);
    let text_key = |key: &str| format!("{TEXT_ARCHITECTURE}.{key}");
    let text = |key: &str| map_usize(metadata, &text_key(key));
    let vision = |key: &str| map_usize(metadata, &format!("clip.vision.{key}"));
    let image_token = IMAGE_TOKENS
        .iter()
        .find_map(|name| token_id(metadata, name, FAMILY).ok())
        .context("the HunyuanVL GGUF has no image token")?;
    let sections = metadata
        .get(&text_key("rope.dimension_sections"))
        .context("the HunyuanVL GGUF has no `rope.dimension_sections`")?
        .to_vec()?
        .iter()
        .map(|section| Ok(u64::try_from(section.to_i32()?)?))
        .collect::<Result<Vec<_>>>()?;
    Ok(json!({
        "architectures": ["HunYuanVLForConditionalGeneration"],
        "model_type": "hunyuan_vl",
        "image_token_id": image_token,
        "text_config": {
            "vocab_size": inventory.shape(EMBEDDING)?[0],
            "hidden_size": text("embedding_length")?,
            "intermediate_size": text("feed_forward_length")?,
            "num_hidden_layers": text("block_count")?,
            "num_attention_heads": text("attention.head_count")?,
            "num_key_value_heads": text("attention.head_count_kv")?,
            "head_dim": text("attention.key_length")?,
            "max_position_embeddings": text("context_length")?,
            "rms_norm_eps": map_f64(metadata, &text_key("attention.layer_norm_rms_epsilon"))?,
            "hidden_act": "silu",
            "tie_word_embeddings": !inventory.contains(OUTPUT),
            "rope_theta": map_f64(metadata, &text_key("rope.freq_base"))?,
            "rope_scaling": {
                "type": "xdrope",
                "alpha": map_f64(metadata, &text_key("rope.scaling.alpha"))?,
                "xdrope_section": sections,
            },
        },
        "vision_config": {
            "hidden_size": vision("embedding_length")?,
            "intermediate_size": vision("feed_forward_length")?,
            "num_hidden_layers": vision("block_count")?,
            "num_attention_heads": vision("attention.head_count")?,
            "hidden_act": "gelu",
            "patch_size": vision("patch_size")?,
            "spatial_merge_size": vision("spatial_merge_size")?,
            "max_image_size": vision("image_size")?,
            "rms_norm_eps": map_f64(metadata, "clip.vision.attention.layer_norm_epsilon")?,
            "class_position": false,
            "min_pixels": vision("image_min_pixels")?,
            "max_pixels": vision("image_max_pixels")?,
        },
    })
    .to_string())
}

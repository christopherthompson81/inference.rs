//! Muse Spark from llama.cpp's GGUF pair: a `muse-spark` text GGUF beside a projector that holds Muse Glimmer's vision
//! tower and the audio tower. The config takes from the published one what llama.cpp writes no metadata for.

use anyhow::{Context, Result};
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};
use serde_json::{Value as Json, json};

use super::{
    metadata::ContentMetadata,
    multimodal_binding_utils::{
        TensorInventory, bind_required, bind_required_linear, bind_required_linears,
        bind_required_with, map_usize, validate_architecture, validate_projector,
    },
    muse_glimmer_bindings::{
        COLLAPSED_TEMPORAL_CONFIG_KEY, PROJECTOR, TEMPORAL_PATCH_EMBED_SECOND, bind_projector,
        bind_shifted_norm, bind_vision,
    },
    whisper_audio_bindings::token_id,
};

pub const TEXT_ARCHITECTURE: &str = "muse-spark";
const FAMILY: &str = "Muse Spark";
const TEXT: &str = "model.language_model";
const AUDIO_TOWER: &str = "model.audio_tower";
const FIRST_AUDIO_STAGE: &str = "a.patch.0.weight";

const LAYER: &[(&str, &str)] = &[
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.o_proj", "attn_output"),
    ("self_attn.gate_proj", "attn_gate"),
    // which hold the scale of the queries
    ("self_attn.q_norm", "attn_q_norm"),
    ("self_attn.k_norm", "attn_k_norm"),
    ("mlp.pre_expert_proj", "ffn_latent_down"),
    ("mlp.post_expert_proj", "ffn_latent_up"),
    ("mlp.experts.gate_proj", "ffn_gate_exps"),
    ("mlp.experts.up_proj", "ffn_up_exps"),
    ("mlp.experts.down_proj", "ffn_down_exps"),
];
const SHIFTED_NORMS: &[(&str, &str)] = &[
    ("input_layernorm", "attn_norm"),
    ("pre_feedforward_layernorm", "ffn_norm"),
    ("post_feedforward_layernorm", "post_ffw_norm"),
    ("mlp.pre_expert_norm", "ffn_pre_exp_norm"),
    ("mlp.experts.post_expert_norm", "ffn_post_exp_norm"),
];
const RESIDUAL_SHARES: &[(&str, &str)] = &[
    ("post_attention_residual_gate.alpha", "attn_resid_alpha"),
    ("post_attention_residual_gate.beta", "attn_resid_beta"),
    ("post_feedforward_residual_gate.alpha", "ffn_resid_alpha"),
    ("post_feedforward_residual_gate.beta", "ffn_resid_beta"),
];

fn metadata<'a>(archive: &'a GgufArchive, prefix: &'a str) -> ContentMetadata<'a> {
    ContentMetadata {
        path_prefix: prefix,
        metadata: archive.metadata(),
    }
}

pub fn build_muse_spark_bindings(archive: &GgufArchive) -> Result<GgufBindingMap> {
    validate_architecture(archive, TEXT_ARCHITECTURE)?;
    validate_projector(archive, PROJECTOR)?;
    let inventory = TensorInventory::from_archive(archive);
    let mut bindings = GgufBindingMap::new();
    let logit_scale: f32 = metadata(archive, TEXT_ARCHITECTURE).get_value("logit_scale")?;
    bind_text(&inventory, f64::from(logit_scale), &mut bindings)?;
    bind_vision(&inventory, &mut bindings)?;
    bind_projector(&inventory, &mut bindings)?;
    if inventory.contains(FIRST_AUDIO_STAGE) {
        bind_audio(archive, &inventory, &mut bindings)?;
    }
    Ok(bindings)
}

fn bind_text(
    inventory: &TensorInventory<'_>,
    logit_scale: f64,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    for (native, source) in [
        (format!("{TEXT}.embed_tokens"), "token_embd"),
        (format!("{TEXT}.norm"), "output_norm"),
        ("lm_head".to_string(), "output"),
    ] {
        bind_required_linear(inventory, bindings, &native, source)?;
    }
    for layer in inventory.require_layers("blk.", FAMILY)? {
        let (native, source) = (format!("{TEXT}.layers.{layer}"), format!("blk.{layer}"));
        bind_required_linears(inventory, bindings, &native, &source, LAYER)?;
        for (norm, role) in SHIFTED_NORMS {
            let (norm, role) = (
                format!("{native}.{norm}.weight"),
                format!("{source}.{role}.weight"),
            );
            bind_shifted_norm(inventory, bindings, norm, role)?;
        }
        for (share, role) in RESIDUAL_SHARES {
            let role = format!("{source}.{role}.weight");
            bind_required(inventory, bindings, format!("{native}.{share}"), role)?;
        }
        // llama.cpp folds the scale of the router's logits into its weight
        bind_required_with(
            inventory,
            bindings,
            format!("{native}.mlp.gate.weight"),
            format!("{source}.ffn_gate_inp.weight"),
            |source, _| Ok(GgufTensorBinding::tensor(source).affine(logit_scale.recip(), 0.0)),
        )?;
        bind_required(
            inventory,
            bindings,
            format!("{native}.mlp.gate.e_score_correction_bias"),
            format!("{source}.exp_probs_b.bias"),
        )?;
    }
    Ok(())
}

fn audio_integers(archive: &GgufArchive, key: &str) -> Result<Vec<i32>> {
    metadata(archive, "clip.audio").get_value(key)
}

fn bind_audio(
    archive: &GgufArchive,
    inventory: &TensorInventory<'_>,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    // llama.cpp numbers the blocks through the stages
    let mut flat = 0;
    for (stage, depth) in audio_integers(archive, "depths")?.into_iter().enumerate() {
        let (native, source) = (
            format!("{AUDIO_TOWER}.layers.{stage}"),
            format!("a.patch.{stage}"),
        );
        let embedder = format!("{native}.patch_embedder");
        bind_required_linear(inventory, bindings, &format!("{embedder}.proj"), &source)?;
        let norm = format!("{embedder}.norm");
        bind_required_linear(inventory, bindings, &norm, &format!("{source}.norm"))?;
        for block in 0..depth {
            let native = format!("{native}.conv_blocks.{block}");
            for (part, source) in [
                ("conv", format!("a.conv1d.{flat}")),
                ("norm", format!("a.conv1d.{flat}.norm")),
                ("mlp.fc1", format!("a.blk.{flat}.ffn_up")),
                ("mlp.fc2", format!("a.blk.{flat}.ffn_down")),
            ] {
                bind_required_linear(inventory, bindings, &format!("{native}.{part}"), &source)?;
            }
            flat += 1;
        }
    }
    for (native, source) in [
        ("norm", "a.pre_ln"),
        ("proj", "mm.a.fc"),
        ("post_proj_norm", "a.post_ln"),
    ] {
        bind_required_linear(
            inventory,
            bindings,
            &format!("{AUDIO_TOWER}.{native}"),
            source,
        )?;
    }
    Ok(())
}

/// The published config from the merged text and projector GGUFs.
pub fn synthesize_muse_spark_config(archive: &GgufArchive) -> Result<String> {
    let inventory = TensorInventory::from_archive(archive);
    let token = |token: &str| token_id(archive.metadata(), token, FAMILY);
    let text = text_config(archive, &inventory)?;
    let vision = |key: &str| map_usize(archive.metadata(), &format!("clip.vision.{key}"));
    let (width, patch, merge) = (
        vision("embedding_length")?,
        vision("patch_size")?,
        vision("spatial_merge_size")?,
    );
    let eps: f32 = metadata(archive, "clip.vision").get_value("attention.layer_norm_epsilon")?;
    let side = vision("image_size")? / (patch * merge);
    let mut config = json!({
        "architectures": ["MuseSparkForConditionalGeneration"],
        "image_token_id": token("<|patch|>")?,
        "video_token_id": token("<|video|>")?,
        "audio_token_id": token("<|audio|>")?,
        "out_hidden_size": width * merge * merge,
        "projector_hidden_size": inventory.shape("mm.0.weight")?[0],
        "projector_hidden_act": "gelu",
        "vision_config": {
            "hidden_act": "gelu",
            "hidden_size": width,
            "intermediate_size": vision("feed_forward_length")?,
            "layer_norm_eps": eps,
            "max_position_embeddings": side * side,
            "merge_size": merge,
            "num_attention_heads": vision("attention.head_count")?,
            "num_hidden_layers": vision("block_count")?,
            "patch_size": patch,
            "patch_temporal": 2,
            "pos_emb_height": side,
            "pos_emb_width": side,
        },
    });
    if inventory.contains(FIRST_AUDIO_STAGE) {
        config["audio_config"] = audio_config(archive, &inventory, text["hidden_size"].clone())?;
    }
    config["text_config"] = text;
    config[COLLAPSED_TEMPORAL_CONFIG_KEY] = json!(!inventory.contains(TEMPORAL_PATCH_EMBED_SECOND));
    Ok(config.to_string())
}

fn text_config(archive: &GgufArchive, inventory: &TensorInventory<'_>) -> Result<Json> {
    let size = |key: &str| map_usize(archive.metadata(), &format!("{TEXT_ARCHITECTURE}.{key}"));
    let metadata = metadata(archive, TEXT_ARCHITECTURE);
    let real = |key: &str| metadata.get_value::<f32>(key);
    let slides: Vec<bool> = metadata.get_value("attention.sliding_window_pattern")?;
    let theta = real("rope.freq_base_swa")?;
    let kinds = slides.iter().map(|slides| match slides {
        true => ("sliding_attention", theta),
        false => ("full_attention", 0.0),
    });
    let (layer_types, thetas): (Vec<_>, Vec<_>) = kinds.unzip();
    Ok(json!({
        "vocab_size": inventory.shape("token_embd.weight")?[0],
        "hidden_size": size("embedding_length")?,
        "intermediate_size": size("feed_forward_length")?,
        "num_hidden_layers": size("block_count")?,
        "num_attention_heads": size("attention.head_count")?,
        "num_key_value_heads": size("attention.head_count_kv")?,
        "head_dim": size("attention.key_length")?,
        "hidden_act": "silu",
        "max_position_embeddings": size("context_length")?,
        "rms_norm_eps": real("attention.layer_norm_rms_epsilon")?,
        "post_norm_eps": real("post_norm_epsilon")?,
        "sliding_window": size("attention.sliding_window")?,
        "layer_types": layer_types,
        "layer_rope_theta": thetas,
        "rope_parameters": {"rope_theta": theta, "rope_type": "default"},
        "final_logit_softcapping": real("final_logit_softcapping")?,
        "output_multiplier": real("logit_scale")?,
        "num_local_experts": size("expert_count")?,
        "num_experts_per_tok": size("expert_used_count")?,
        "moe_hidden_size": size("moe_latent_size")?,
        "moe_intermediate_size": size("expert_feed_forward_length")?,
        "routed_scaling_factor": real("expert_weights_scale")?,
        "num_shared_experts": 0,
    }))
}

fn audio_config(archive: &GgufArchive, inventory: &TensorInventory<'_>, out: Json) -> Result<Json> {
    let eps: f32 = metadata(archive, "clip.audio").get_value("attention.layer_norm_epsilon")?;
    let widths = audio_integers(archive, "hidden_sizes")?;
    let first = widths
        .first()
        .context("Muse Spark's audio tower has stages")?;
    let inner = inventory.shape("a.blk.0.ffn_up.weight")?[0];
    Ok(json!({
        "patch_sizes": audio_integers(archive, "patch_sizes")?,
        "depths": audio_integers(archive, "depths")?,
        "mlp_ratio": inner as f64 / f64::from(*first),
        "hidden_sizes": widths,
        "conv_kernel_size": map_usize(archive.metadata(), "clip.audio.conv_kernel_size")?,
        "hidden_act": "gelu",
        "rms_norm_eps": eps,
        "out_hidden_size": out,
    }))
}

//! Inkling 2 and Inkling 2 Loop HF-to-GGUF converters matching llama.cpp's `conversion/inkling2.py`.
//! Also provides the shared `inkling2_loop` GGUF metadata builder used by `inkling2_checkpoint_metadata`.

use std::path::Path;

use anyhow::{Context, Result};
use inference_tensor::quantized::gguf_file::Value;
use serde_json::Value as Json;

use super::metadata::{DefaultValue, Hparams, MetadataWriter, count};
use super::text::{flatten_text_config, should_skip_tensor, write_text_metadata};
use super::{
    Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, PartOp, ValueOp, vocab,
};

const QUANTIZATION_VERSION: usize = 2;
const NO_DEFAULTS: &[(&str, DefaultValue)] = &[];

const ROOT_TENSORS: [(&str, &str); 10] = [
    ("model.embed_tokens.weight", "token_embd.weight"),
    ("model.embed.weight", "token_embd.weight"),
    (
        "model.embed_tokens.embed_norm.weight",
        "token_embd_norm.weight",
    ),
    ("model.embed_norm.weight", "token_embd_norm.weight"),
    ("model.norm.weight", "output_norm.weight"),
    ("model.final_norm.weight", "output_norm.weight"),
    ("model.unembed.weight", "output.weight"),
    ("lm_head.weight", "output.weight"),
    ("model.final_input.query", "output_res_query.weight"),
    ("model.attn_res.output_query", "output_res_query.weight"),
];

const BLOCK_TENSORS: [(&str, &str); 64] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    ("mlp_norm.weight", "ffn_norm.weight"),
    ("q_input_layernorm.weight", "attn_q_inp_norm.weight"),
    ("q_input_norm.weight", "attn_q_inp_norm.weight"),
    ("k_input_layernorm.weight", "attn_k_inp_norm.weight"),
    ("k_input_norm.weight", "attn_k_inp_norm.weight"),
    ("v_input_layernorm.weight", "attn_v_inp_norm.weight"),
    ("v_input_norm.weight", "attn_v_inp_norm.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.gate_proj.weight", "attn_gate.weight"),
    ("self_attn.r_proj.weight", "attn_rel.weight"),
    ("self_attn.rel_logits_proj.proj", "attn_rel_bias.weight"),
    ("self_attn.q_l2_clip.scale", "attn_q_clip.weight"),
    ("self_attn.rel_l2_clip.scale", "attn_rel_clip.weight"),
    ("self_attn.sink_proj.weight", "attn_sink_proj.weight"),
    ("self_attn.k_sconv.conv1d.weight", "attn_k_conv.weight"),
    ("self_attn.v_sconv.conv1d.weight", "attn_v_conv.weight"),
    (
        "self_attn.k_sconv.weight_proj.weight",
        "attn_k_conv_proj.weight",
    ),
    (
        "self_attn.v_sconv.weight_proj.weight",
        "attn_v_conv_proj.weight",
    ),
    (
        "post_attention_convolution.conv1d.weight",
        "attn_post_conv.weight",
    ),
    ("post_mlp_convolution.conv1d.weight", "ffn_post_conv.weight"),
    ("attention.wq.weight", "attn_q.weight"),
    ("attention.wk.weight", "attn_k.weight"),
    ("attention.wv.weight", "attn_v.weight"),
    ("attention.o_proj.weight", "attn_output.weight"),
    ("attn.wr_du.weight", "attn_rel.weight"),
    ("attn.rel_logits_proj.proj", "attn_rel_bias.weight"),
    ("attn.q_l2_clip.scale", "attn_q_clip.weight"),
    ("attn.rel_l2_clip.scale", "attn_rel_clip.weight"),
    ("attn.attn_sink_proj.weight", "attn_sink_proj.weight"),
    ("attn.k_sconv.weight", "attn_k_conv.weight"),
    ("attn.v_sconv.weight", "attn_v_conv.weight"),
    ("attn.k_sconv.weight_proj.weight", "attn_k_conv_proj.weight"),
    ("attn.v_sconv.weight_proj.weight", "attn_v_conv_proj.weight"),
    ("attn_sconv.weight", "attn_post_conv.weight"),
    ("mlp_sconv.weight", "ffn_post_conv.weight"),
    ("attention_input.query", "attn_res_query.weight"),
    ("mlp_input.query", "ffn_res_query.weight"),
    ("mlp.gate.weight", "ffn_gate_inp.weight"),
    ("mlp.gate.e_score_correction_bias", "exp_probs_b.bias"),
    ("mlp.experts.gate_up_proj", "ffn_gate_up_exps.weight"),
    ("mlp.experts.gate_up_proj.weight", "ffn_gate_up_exps.weight"),
    ("mlp.experts.down_proj", "ffn_down_exps.weight"),
    ("mlp.experts.down_proj.weight", "ffn_down_exps.weight"),
    ("mlp.experts.gate_proj.weight", "ffn_gate_exps.weight"),
    ("mlp.experts.up_proj.weight", "ffn_up_exps.weight"),
    ("q_controller.down_proj.weight", "loop_q_ctrl_down.weight"),
    ("q_controller.gain_proj.weight", "loop_q_ctrl_gain.weight"),
    (
        "q_controller.forget_proj.weight",
        "loop_q_ctrl_forget.weight",
    ),
    ("k_controller.down_proj.weight", "loop_k_ctrl_down.weight"),
    ("k_controller.gain_proj.weight", "loop_k_ctrl_gain.weight"),
    (
        "k_controller.forget_proj.weight",
        "loop_k_ctrl_forget.weight",
    ),
    ("v_controller.down_proj.weight", "loop_v_ctrl_down.weight"),
    ("v_controller.gain_proj.weight", "loop_v_ctrl_gain.weight"),
    (
        "v_controller.forget_proj.weight",
        "loop_v_ctrl_forget.weight",
    ),
    (
        "mlp_controller.down_proj.weight",
        "loop_ffn_ctrl_down.weight",
    ),
    (
        "mlp_controller.gain_proj.weight",
        "loop_ffn_ctrl_gain.weight",
    ),
    (
        "mlp_controller.forget_proj.weight",
        "loop_ffn_ctrl_forget.weight",
    ),
    ("controllers.attn.down_weight", "loop_q_ctrl_down.weight"),
    ("controllers.attn.gain_weight", "loop_q_ctrl_gain.weight"),
];

const EXTRA_CTRL_TENSORS: [(&str, &str); 10] = [
    (
        "controllers.attn.forget_weight",
        "loop_q_ctrl_forget.weight",
    ),
    ("controllers.k.down_weight", "loop_k_ctrl_down.weight"),
    ("controllers.k.gain_weight", "loop_k_ctrl_gain.weight"),
    ("controllers.k.forget_weight", "loop_k_ctrl_forget.weight"),
    ("controllers.v.down_weight", "loop_v_ctrl_down.weight"),
    ("controllers.v.gain_weight", "loop_v_ctrl_gain.weight"),
    ("controllers.v.forget_weight", "loop_v_ctrl_forget.weight"),
    ("controllers.mlp.down_weight", "loop_ffn_ctrl_down.weight"),
    ("controllers.mlp.gain_weight", "loop_ffn_ctrl_gain.weight"),
    (
        "controllers.mlp.forget_weight",
        "loop_ffn_ctrl_forget.weight",
    ),
];

fn is_inkling2_f32_tensor(name: &str) -> bool {
    name.ends_with("_conv.weight")
        || name.ends_with("_clip.weight")
        || name.ends_with("_res_query.weight")
        || name.ends_with("attn_rel_bias.weight")
        || name.ends_with("loop_msg_query.weight")
        || name.ends_with("_ctrl_down.weight")
        || name.ends_with("_ctrl_gain.weight")
        || name.ends_with("_ctrl_forget.weight")
        || name.ends_with("ffn_gate_inp.weight")
}

fn is_skip_inkling2(name: &str) -> bool {
    name.contains("visual.")
        || name.contains("vision_tower.")
        || name.contains("mtp.")
        || name.contains("markov_head")
        || name.contains("nextn_predict")
}

fn build_metadata(
    dir: &Path,
    raw_config: &Json,
    looped: bool,
    outtype: Option<FloatType>,
    pre_override: Option<&str>,
) -> Result<(Vec<(String, Value)>, Hparams)> {
    let mut config = flatten_text_config(raw_config);
    let block_count = config
        .get("num_hidden_layers")
        .and_then(count)
        .context("Inkling 2 config has no num_hidden_layers")?;

    let is_swa: Vec<bool> = if let Some(types) = config.get("layer_types").and_then(Json::as_array)
    {
        types
            .iter()
            .map(|t| t.as_str() == Some("hybrid_sliding"))
            .collect()
    } else if let Some(local) = config.get("local_layer_ids").and_then(Json::as_array) {
        let local_ids: Vec<usize> = local.iter().filter_map(count).collect();
        (0..block_count).map(|i| local_ids.contains(&i)).collect()
    } else {
        vec![false; block_count]
    };

    if let Json::Object(map) = &mut config {
        let heads = map
            .get("num_attention_heads")
            .and_then(count)
            .context("Inkling 2 config has no num_attention_heads")?;
        let swa_heads = map
            .get("swa_num_attention_heads")
            .and_then(count)
            .unwrap_or(heads);
        let kv_heads = map
            .get("num_key_value_heads")
            .and_then(count)
            .context("Inkling 2 config has no num_key_value_heads")?;
        let swa_kv_heads = map
            .get("swa_num_key_value_heads")
            .and_then(count)
            .unwrap_or(kv_heads);
        map.insert(
            "num_attention_heads".to_string(),
            Json::Array(
                is_swa
                    .iter()
                    .map(|&s| Json::from(if s { swa_heads } else { heads }))
                    .collect(),
            ),
        );
        map.insert(
            "num_key_value_heads".to_string(),
            Json::Array(
                is_swa
                    .iter()
                    .map(|&s| Json::from(if s { swa_kv_heads } else { kv_heads }))
                    .collect(),
            ),
        );
        if !map.contains_key("max_position_embeddings")
            && let Some(mml) = map.get("model_max_length").cloned()
        {
            map.insert("max_position_embeddings".to_string(), mml);
        }
    }

    let hp = Hparams::new(config, NO_DEFAULTS);
    let arch = if looped { "inkling2_loop" } else { "inkling2" };
    let key = |name: &str| format!("{arch}.{name}");

    let mut w = MetadataWriter::default();
    write_text_metadata(
        arch,
        dir,
        &hp,
        block_count,
        outtype.unwrap_or(FloatType::F32),
        &mut w,
    )?;
    if outtype.is_none() {
        // `inkling2_checkpoint_metadata` leaves `general.file_type` to the requantizer.
        let mut entries = w.into_entries();
        entries.retain(|(k, _)| k != "general.file_type");
        w = MetadataWriter::default();
        for (k, v) in entries {
            w.set(k, v);
        }
    }

    let head_dim = hp.count("head_dim")?;
    let swa_head_dim = hp.find_count(&["swa_head_dim"])?.unwrap_or(head_dim);
    let moe_ff = hp
        .find_count(&["moe_intermediate_size", "intermediate_size"])?
        .context("Inkling 2 config has no intermediate_size")?;
    let conv_k = hp
        .find_count(&["conv_kernel_size", "sconv_kernel_size"])?
        .context("Inkling 2 config has no conv_kernel_size / sconv_kernel_size")?;

    w.u32(key("vocab_size"), hp.count("vocab_size")?)?;
    let unpadded_vocab = hp.count("unpadded_vocab_size")?;
    w.u32(key("vocab_size_unpadded"), unpadded_vocab)?;
    w.u32(key("expert_feed_forward_length"), moe_ff)?;
    w.u32(key("attention.key_length_swa"), swa_head_dim)?;
    w.u32(key("attention.value_length_swa"), swa_head_dim)?;
    w.u32(key("rope.dimension_count"), 0)?;
    w.u32(
        key("attention.sliding_window"),
        hp.count("sliding_window_size")?,
    )?;
    w.bool_array(key("attention.sliding_window_pattern"), &is_swa);
    w.u32(key("shortconv.l_cache"), conv_k)?;
    if let Some(v) = hp.float(&["route_scale"]) {
        w.f32(key("expert_weights_scale"), v);
    }
    if let Some(v) = hp.float(&["mlp_gate_softcap"]) {
        w.f32(key("activation.situ_beta"), v);
    }
    if let Some(v) = hp.float(&["mlp_up_softcap"]) {
        w.f32(key("activation.situ_linear_beta"), v);
    }
    w.u32(
        key("attn_res.block_size"),
        hp.count("n_layers_per_attn_res_block")?,
    )?;
    if let Some(v) = hp.float(&["final_logit_softcapping"]) {
        w.f32(key("final_logit_softcapping"), v);
    }
    w.u32(key("attention.relative_length"), hp.count("d_rel")?)?;
    w.u32(key("attention.relative_extent"), hp.count("rel_extent")?)?;
    if let Some(v) = hp.float(&["qk_l2_clip_threshold"]) {
        w.f32(key("attention.qk_clip"), v);
    }
    if let Some(v) = hp.float(&["rel_l2_clip_threshold"]) {
        w.f32(key("attention.relative_clip"), v);
    }
    w.u32(
        key("attention.log_scale_floor"),
        hp.count("log_scaling_n_floor")?,
    )?;
    if let Some(v) = hp.float(&["log_scaling_alpha"]) {
        w.f32(key("attention.log_scale_alpha"), v);
    }
    if looped {
        let lc = hp
            .get("loop_config")
            .context("Inkling 2 Loop config has no loop_config")?;
        let lc_count = |k: &str| {
            lc.get(k)
                .and_then(count)
                .with_context(|| format!("Inkling 2 loop_config has no `{k}`"))
        };
        w.u32(key("loop.start"), lc_count("core_start")?)?;
        w.u32(key("loop.end"), lc_count("core_end")?)?;
        w.u32(key("loop.count"), lc_count("num_passes")?)?;
        w.u32(key("loop.gate_rank"), lc_count("gate_rank")?)?;
        w.bool(
            key("loop.varying"),
            lc.get("is_varloop")
                .and_then(Json::as_bool)
                .unwrap_or(false),
        );
    }

    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;

    let generation_eos = std::fs::read_to_string(dir.join("generation_config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Json>(&t).ok())
        .and_then(|g| g.get("eos_token_id").and_then(count));
    let eos = hp
        .find_count(&["eos_token_id"])?
        .or_else(|| raw_config.get("eos_token_id").and_then(count))
        .or(generation_eos)
        .context("Inkling 2 config has no eos_token_id")?;
    vocab::write_inkling2_vocab(
        dir,
        unpadded_vocab,
        u32::try_from(eos)?,
        pre_override,
        &mut w,
    )?;
    Ok((w.into_entries(), hp))
}

/// Shared `inkling2_loop` GGUF metadata builder for `Inkling2CheckpointSource` (recipe C).
pub fn metadata(dir: &Path) -> Result<Vec<(String, Value)>> {
    let raw: Json = serde_json::from_str(
        &std::fs::read_to_string(dir.join("config.json")).context("reading config.json")?,
    )?;
    let (entries, _) = build_metadata(dir, &raw, true, None, Some("inkling2"))?;
    Ok(entries)
}

#[allow(clippy::too_many_lines)]
pub(super) fn convert(
    checkpoint: &Checkpoint,
    looped: bool,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let (metadata, hp) = build_metadata(
        &checkpoint.dir,
        &checkpoint.config,
        looped,
        Some(outtype),
        options.tokenizer_pre.as_deref(),
    )?;
    let mut out = Vec::new();
    let mut cross_q: Option<String> = None;
    let mut cross_kv: Option<String> = None;

    for source in &checkpoint.order {
        if should_skip_tensor(source) || is_skip_inkling2(source) {
            continue;
        }
        let mut name = source
            .replace("model.language_model.", "model.")
            .replace("model.llm.", "model.")
            .replace(".linear.", ".")
            .replace("mlp.gate.bias", "mlp.gate.e_score_correction_bias");

        // Shift `model.attn_res.attn_queries.{i}` -> `model.layers.{i+1}.attention_input.query`.
        if let Some(idx_str) = name.strip_prefix("model.attn_res.attn_queries.") {
            let idx: usize = idx_str.parse()?;
            name = format!("model.layers.{}.attention_input.query", idx + 1);
        } else if let Some(idx_str) = name.strip_prefix("model.attn_res.mlp_queries.") {
            let idx: usize = idx_str.parse()?;
            name = format!("model.layers.{idx}.mlp_input.query");
        }

        // Cross-pass loop message queries: hold both tensors then emit per core layer.
        if looped {
            if matches!(
                name.as_str(),
                "model.middle_cycle_cross_pass_queries" | "model.cross_pass_messages.queries"
            ) {
                cross_q = Some(source.clone());
                if let (Some(q_src), Some(kv_src)) = (&cross_q, &cross_kv) {
                    emit_loop_queries(checkpoint, &hp, q_src, kv_src, &mut out)?;
                }
                continue;
            }
            if matches!(
                name.as_str(),
                "model.middle_cycle_cross_pass_kv_queries" | "model.cross_pass_messages.kv_queries"
            ) {
                cross_kv = Some(source.clone());
                if let (Some(q_src), Some(kv_src)) = (&cross_q, &cross_kv) {
                    emit_loop_queries(checkpoint, &hp, q_src, kv_src, &mut out)?;
                }
                continue;
            }
        }

        if let Some(rest) = name.strip_prefix("model.layers.") {
            let (layer_str, suffix_raw) = rest
                .split_once('.')
                .context("an Inkling 2 block tensor with no name")?;
            let bid = layer_str.parse::<usize>()?;
            let mut suffix = suffix_raw.to_string();

            if suffix.ends_with(".o_proj.gate_proj.weight") {
                out.push(Emitted {
                    name: format!("blk.{bid}.attn_gate.weight"),
                    parts: vec![Part::plain(source)],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: checkpoint.shape(source)?.to_vec(),
                    role_f32: false,
                });
                continue;
            }

            let mut part_op = PartOp::None;
            let mut shape = checkpoint.shape(source)?.to_vec();

            if suffix.ends_with(".w13_weight") {
                part_op = PartOp::DeinterleaveAxis1;
                suffix = suffix.replace(".w13_weight", ".gate_up_proj");
            } else if suffix.ends_with(".w2_weight") {
                suffix = suffix.replace(".w2_weight", ".down_proj");
            }
            if let Some(stem) = suffix.strip_suffix(".static_weight") {
                anyhow::ensure!(shape.len() == 2, "{source}: expected 2D static_weight");
                shape.swap(0, 1);
                part_op = PartOp::FlipAxis0AndTranspose;
                suffix = format!("{stem}.conv1d.weight");
            } else if let Some(stem) = suffix.strip_suffix(".static_w") {
                anyhow::ensure!(shape.len() == 2, "{source}: expected 2D static_w");
                shape.swap(0, 1);
                part_op = PartOp::FlipAxis0AndTranspose;
                suffix = format!("{stem}.weight");
            } else if (suffix.ends_with(".conv1d.weight") || suffix.ends_with("sconv.weight"))
                && shape.len() == 3
                && shape[1] == 1
            {
                shape = vec![shape[0], shape[2]];
            } else if suffix.ends_with(".rel_logits_proj.proj") {
                anyhow::ensure!(shape.len() == 2, "{source}: expected 2D rel_logits_proj");
                shape.swap(0, 1);
                part_op = PartOp::TransposeLast2;
            }

            let gguf = BLOCK_TENSORS
                .iter()
                .chain(EXTRA_CTRL_TENSORS.iter())
                .find(|(from, _)| *from == suffix)
                .map(|(_, to)| *to)
                .with_context(|| {
                    format!("can not map Inkling 2 tensor `{source}` (suffix `{suffix}`)")
                })?;

            let full_name = format!("blk.{bid}.{gguf}");
            let role_f32 = is_inkling2_f32_tensor(&full_name);
            out.push(Emitted {
                name: full_name,
                parts: vec![Part::with_op(source, part_op)],
                concat_axis1: false,
                op: ValueOp::None,
                shape,
                role_f32,
            });
            continue;
        }

        let gguf = ROOT_TENSORS
            .iter()
            .find(|(from, _)| *from == name)
            .map(|(_, to)| *to)
            .with_context(|| format!("can not map Inkling 2 root tensor `{source}`"))?;
        let role_f32 = is_inkling2_f32_tensor(gguf);
        out.push(Emitted {
            name: gguf.to_string(),
            parts: vec![Part::plain(source)],
            concat_axis1: false,
            op: ValueOp::None,
            shape: checkpoint.shape(source)?.to_vec(),
            role_f32,
        });
    }

    Ok(Converted {
        metadata,
        tensors: out,
    })
}

fn emit_loop_queries(
    checkpoint: &Checkpoint,
    hp: &Hparams,
    q_src: &str,
    kv_src: &str,
    out: &mut Vec<Emitted>,
) -> Result<()> {
    let lc = hp
        .get("loop_config")
        .context("Inkling 2 Loop has no loop_config")?;
    let start = lc
        .get("core_start")
        .and_then(count)
        .context("loop_config has no core_start")?;
    let q_shape = checkpoint.shape(q_src)?;
    let kv_shape = checkpoint.shape(kv_src)?;
    anyhow::ensure!(
        q_shape == kv_shape && q_shape.len() >= 2 && q_shape[0].is_multiple_of(2),
        "Inkling 2 cross-pass queries shape mismatch: {q_shape:?} vs {kv_shape:?}"
    );
    let mut layer_shape = vec![4];
    layer_shape.extend_from_slice(&q_shape[1..]);
    for i in 0..q_shape[0] / 2 {
        out.push(Emitted {
            name: format!("blk.{}.loop_msg_query.weight", start + i),
            parts: vec![
                Part::with_op(
                    q_src,
                    PartOp::SliceAxis0 {
                        start: 2 * i,
                        len: 1,
                    },
                ),
                Part::with_op(
                    kv_src,
                    PartOp::SliceAxis0 {
                        start: 2 * i,
                        len: 2,
                    },
                ),
                Part::with_op(
                    q_src,
                    PartOp::SliceAxis0 {
                        start: 2 * i + 1,
                        len: 1,
                    },
                ),
            ],
            concat_axis1: false,
            op: ValueOp::None,
            shape: layer_shape.clone(),
            role_f32: true,
        });
    }
    Ok(())
}

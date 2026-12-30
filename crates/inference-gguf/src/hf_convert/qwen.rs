//! Qwen v1 (`QWenLMHeadModel`) and linear-attention / hybrid Qwen architectures (`Qwen3Next`, `Qwen35`,
//! `Qwen35Moe`, `Qwen4Exp`), matching llama.cpp's `conversion/qwen.py` and `conversion/qwen4exp.py`.

use std::collections::HashMap;

use anyhow::{Context, Result};
use inference_nn::decision::{MINICPM_OCR_JEV, MINICPM_OCR_JEV_CLASSES, MINICPM_OCR_JEV_TEMPLATE};
use serde_json::Value as Json;

use super::clef::HEAD_CONFIG;
use super::metadata::{DefaultValue, Hparams, MetadataWriter, POOLING_LAST, count};
use super::text::{
    flatten_text_config, full_rope_params, hf_class, is_multimodal_tensor,
    normalize_rope_parameters, should_skip_tensor, write_text_metadata,
};
use super::{
    Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, PartOp, ValueOp, vocab,
};

const QUANTIZATION_VERSION: usize = 2;
const DEFAULT_FULL_ATTENTION_INTERVAL: usize = 4;
const DEFAULT_PARTIAL_ROTARY_FACTOR: f64 = 0.25;
const DEFAULT_QWEN35_MROPE_SECTION: [usize; 4] = [11, 11, 10, 0];
const CLASS_HEAD_WEIGHT: &str = "score.weight";
// as llama.cpp's converter names the classes, which the checkpoint does not
const MINICPM_OCR_JEV_LABELS: [&str; MINICPM_OCR_JEV_CLASSES] = ["inconsistent", "consistent"];
const F32_ROLES: [&str; 3] = ["ffn_gate_inp", "ffn_gate_inp_shexp", "ssm_conv1d"];

const NO_DEFAULTS: &[(&str, DefaultValue)] = &[];
const LINEAR_HYBRID_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("linear_conv_kernel_dim", DefaultValue::Count(4)),
    ("linear_key_head_dim", DefaultValue::Count(128)),
    ("linear_value_head_dim", DefaultValue::Count(128)),
    ("linear_num_key_heads", DefaultValue::Count(16)),
    ("linear_num_value_heads", DefaultValue::Count(32)),
];

const QWEN_EXPERTS: [(&str, &str); 3] = [
    ("down_proj", "ffn_down_exps"),
    ("gate_proj", "ffn_gate_exps"),
    ("up_proj", "ffn_up_exps"),
];

const QWEN1_ROOT_TENSORS: [(&str, &str); 3] = [
    ("transformer.wte.weight", "token_embd.weight"),
    ("transformer.ln_f.weight", "output_norm.weight"),
    ("lm_head.weight", "output.weight"),
];

const QWEN1_BLOCK_TENSORS: [(&str, &str); 9] = [
    ("ln_1.weight", "attn_norm.weight"),
    ("ln_2.weight", "ffn_norm.weight"),
    ("attn.c_attn.weight", "attn_qkv.weight"),
    ("attn.c_attn.bias", "attn_qkv.bias"),
    ("attn.c_proj.weight", "attn_output.weight"),
    ("mlp.w2.weight", "ffn_gate.weight"),
    ("mlp.w1.weight", "ffn_up.weight"),
    ("mlp.c_proj.weight", "ffn_down.weight"),
    ("attn.rotary_emb.inv_freq", "attn_rot_embd.weight"),
];

const HYBRID_ROOT_TENSORS: [(&str, &str); 7] = [
    ("model.embed_tokens.weight", "token_embd.weight"),
    ("model.norm.weight", "output_norm.weight"),
    ("lm_head.weight", "output.weight"),
    (CLASS_HEAD_WEIGHT, "cls.output.weight"),
    (
        "model.hyper_connection_mixer.hc_norm.weight",
        "output_hc_norm.weight",
    ),
    (
        "model.hyper_connection_mixer.input_mix_weight_down.weight",
        "output_hc_down.weight",
    ),
    (
        "model.hyper_connection_mixer.input_mix_weight_up.weight",
        "output_hc_up.weight",
    ),
];

const HYBRID_BLOCK_TENSORS: [(&str, &str); 54] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    (
        "post_attention_layernorm.weight",
        "post_attention_norm.weight",
    ),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.q_proj.bias", "attn_q.bias"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.k_proj.bias", "attn_k.bias"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.v_proj.bias", "attn_v.bias"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.o_proj.bias", "attn_output.bias"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight"),
    (
        "self_attn.indexer.q_layernorm.weight",
        "indexer.q_norm.weight",
    ),
    (
        "self_attn.indexer.k_layernorm.weight",
        "indexer.k_norm.weight",
    ),
    ("linear_attn.A_log", "ssm_a"),
    ("linear_attn.conv1d.weight", "ssm_conv1d.weight"),
    ("linear_attn.dt_bias", "ssm_dt.bias"),
    ("linear_attn.in_proj_qkv.weight", "attn_qkv.weight"),
    ("linear_attn.in_proj_z.weight", "attn_gate.weight"),
    ("linear_attn.in_proj_a.weight", "ssm_alpha.weight"),
    ("linear_attn.in_proj_b.weight", "ssm_beta.weight"),
    ("linear_attn.in_proj_ba.weight", "ssm_ba.weight"),
    ("linear_attn.norm.weight", "ssm_norm.weight"),
    ("linear_attn.out_proj.weight", "ssm_out.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
    ("mlp.gate.weight", "ffn_gate_inp.weight"),
    ("mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight"),
    (
        "mlp.shared_expert.gate_proj.weight",
        "ffn_gate_shexp.weight",
    ),
    ("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight"),
    (
        "mlp.shared_expert.down_proj.weight",
        "ffn_down_shexp.weight",
    ),
    ("mlp.experts.down_proj.weight", "ffn_down_exps.weight"),
    ("eh_proj.weight", "nextn.eh_proj.weight"),
    ("enorm.weight", "nextn.enorm.weight"),
    ("hnorm.weight", "nextn.hnorm.weight"),
    ("shared_head.head.weight", "nextn.shared_head_head.weight"),
    ("shared_head.norm.weight", "nextn.shared_head_norm.weight"),
    (
        "attn_hyper_connection.hc_norm.weight",
        "hc_attn_norm.weight",
    ),
    (
        "attn_hyper_connection.input_mix_weight_down.weight",
        "hc_attn_down.weight",
    ),
    (
        "attn_hyper_connection.input_mix_weight_up.weight",
        "hc_attn_up.weight",
    ),
    (
        "attn_hyper_connection.block_inject_weight.weight",
        "hc_attn_inject.weight",
    ),
    ("mlp_hyper_connection.hc_norm.weight", "hc_ffn_norm.weight"),
    (
        "mlp_hyper_connection.input_mix_weight_down.weight",
        "hc_ffn_down.weight",
    ),
    (
        "mlp_hyper_connection.input_mix_weight_up.weight",
        "hc_ffn_up.weight",
    ),
    (
        "mlp_hyper_connection.block_inject_weight.weight",
        "hc_ffn_inject.weight",
    ),
    ("nextn_hc_head.hc_norm.weight", "nextn.hc_head_norm.weight"),
    (
        "nextn_hc_head.input_mix_weight_down.weight",
        "nextn.hc_head_down.weight",
    ),
    (
        "nextn_hc_head.input_mix_weight_up.weight",
        "nextn.hc_head_up.weight",
    ),
    ("ple.key_proj.weight", "ple_key.weight"),
    ("ple.value_proj.weight", "ple_value.weight"),
    ("ple.norm_key.weight", "ple_norm_key.weight"),
    ("ple.norm_query.weight", "ple_norm_query.weight"),
    ("ple.norm_conv.weight", "ple_norm_conv.weight"),
];

#[derive(Clone, Copy)]
pub(super) enum QwenFamily {
    Qwen,
    Qwen3Next,
    Qwen35,
    Qwen35Moe,
    Qwen4Exp,
}

impl QwenFamily {
    fn gguf_arch(self) -> &'static str {
        match self {
            Self::Qwen => "qwen",
            Self::Qwen3Next => "qwen3next",
            Self::Qwen35 => "qwen35",
            Self::Qwen35Moe => "qwen35moe",
            Self::Qwen4Exp => "qwen4exp",
        }
    }

    fn is_linear_hybrid(self) -> bool {
        !matches!(self, Self::Qwen)
    }

    fn is_moe(self) -> bool {
        matches!(self, Self::Qwen3Next | Self::Qwen35Moe | Self::Qwen4Exp)
    }

    fn reorders_v_heads(self) -> bool {
        matches!(self, Self::Qwen35 | Self::Qwen35Moe | Self::Qwen4Exp)
    }

    fn has_mrope_default(self) -> bool {
        matches!(self, Self::Qwen35 | Self::Qwen35Moe | Self::Qwen4Exp)
    }

    fn supports_mtp(self, class: &str) -> bool {
        self.is_linear_hybrid() && class != "Qwen3_5TextModel"
    }
}

fn scan_mtp_layer_count(checkpoint: &Checkpoint) -> usize {
    let mut max_layers = 0usize;
    for source in &checkpoint.order {
        let name = source.strip_prefix("model.").unwrap_or(source);
        if let Some(rest) = name.strip_prefix("mtp.layers.")
            && let Some((idx_str, _)) = rest.split_once('.')
            && let Ok(idx) = idx_str.parse::<usize>()
        {
            max_layers = max_layers.max(idx + 1);
        }
    }
    max_layers
}

fn normalize_name(source: &str, family: QwenFamily, orig_blocks: usize, mtp: bool) -> String {
    let mut name = source
        .replace("model.language_model.", "model.")
        .replace("language_model.model.", "model.")
        .replace("text_model.", "");
    if let Some(rest) = name.strip_prefix("language_model.") {
        name = if rest.starts_with("lm_head.") {
            rest.to_string()
        } else {
            format!("model.{rest}")
        };
    }
    if !mtp {
        return name;
    }
    if let Some(rest) = name.strip_prefix("model.mtp.") {
        name = format!("mtp.{rest}");
    }
    let Some(rest) = name.strip_prefix("mtp.") else {
        return name;
    };
    if let Some(layer_rest) = rest.strip_prefix("layers.")
        && let Some((idx_str, tail)) = layer_rest.split_once('.')
        && let Ok(idx) = idx_str.parse::<usize>()
    {
        return format!("model.layers.{}.{tail}", orig_blocks + idx);
    }
    if let Some((part, tail)) = rest.split_once('.') {
        let mapped = match part {
            "fc" => Some("eh_proj"),
            "pre_fc_norm_embedding" => Some("enorm"),
            "pre_fc_norm_hidden" => Some("hnorm"),
            "norm" => Some("shared_head.norm"),
            "fc_embedding" if matches!(family, QwenFamily::Qwen4Exp) => Some("nextn_fc_embedding"),
            "fc_hidden" if matches!(family, QwenFamily::Qwen4Exp) => Some("nextn_fc_hidden"),
            "hyper_connection_mixer" if matches!(family, QwenFamily::Qwen4Exp) => {
                Some("nextn_hc_head")
            }
            _ => None,
        };
        if let Some(mapped) = mapped {
            return format!("model.layers.{orig_blocks}.{mapped}.{tail}");
        }
    }
    name
}

fn read_ple_u64_constants(checkpoint: &Checkpoint, suffix: &str) -> Result<Vec<u64>> {
    let name = checkpoint
        .order
        .iter()
        .find(|n| n.ends_with(suffix))
        .with_context(|| format!("PLE constant `{suffix}` missing from checkpoint"))?;
    let vals = checkpoint.read_i64(name)?;
    vals.into_iter()
        .map(|v| u64::try_from(v).with_context(|| format!("negative PLE constant {v} in `{name}`")))
        .collect()
}

fn ple_row_dim(checkpoint: &Checkpoint) -> Result<Option<usize>> {
    for source in &checkpoint.order {
        if source.contains(".ngram_embedding.shard_") {
            let shape = checkpoint.shape(source)?;
            return Ok(shape.last().copied());
        }
    }
    Ok(None)
}

fn eos_token_id_for_ple(hp: &Hparams) -> Result<usize> {
    let val = hp
        .get("eos_token_id")
        .context("eos_token_id is required for Qwen4Exp PLE metadata")?;
    if let Some(arr) = val.as_array() {
        let last = arr.last().context("empty eos_token_id array")?;
        count(last).context("eos_token_id is not a count")
    } else {
        count(&val).context("eos_token_id is not a count")
    }
}

fn is_linear_layer(hp: &Hparams, orig_blocks: usize, bid: usize) -> bool {
    if let Some(layer_types) = hp.get("layer_types").and_then(|v| v.as_array().cloned()) {
        return layer_types
            .get(bid)
            .and_then(Json::as_str)
            .is_some_and(|t| t == "linear_attention");
    }
    let interval = hp
        .find_count(&["full_attention_interval"])
        .ok()
        .flatten()
        .unwrap_or(DEFAULT_FULL_ATTENTION_INTERVAL);
    bid < orig_blocks && !(bid + 1).is_multiple_of(interval)
}

fn squeeze_shape(shape: &[usize]) -> Vec<usize> {
    let squeezed: Vec<usize> = shape.iter().copied().filter(|&d| d != 1).collect();
    if squeezed.is_empty() {
        vec![1]
    } else {
        squeezed
    }
}

#[allow(clippy::too_many_lines)]
pub(super) fn convert(
    checkpoint: &Checkpoint,
    family: QwenFamily,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let config = flatten_text_config(&checkpoint.config);
    let class = hf_class(&config).unwrap_or_default().to_string();
    let defaults = if family.is_linear_hybrid() {
        LINEAR_HYBRID_DEFAULTS
    } else {
        NO_DEFAULTS
    };
    let hp = Hparams::new(config, defaults);
    let arch = family.gguf_arch();

    let orig_blocks = hp
        .find_count(&["n_layers", "num_hidden_layers", "n_layer", "num_layers"])?
        .context("config has no layer count")?;
    let mtp = family.supports_mtp(&class);
    let n_mtp = if mtp {
        let configured = hp.find_count(&["mtp_num_hidden_layers"])?.unwrap_or(0);
        if configured > 0 {
            configured
        } else {
            scan_mtp_layer_count(checkpoint)
        }
    } else {
        0
    };
    let block_count = orig_blocks + n_mtp;

    let mut w = MetadataWriter::default();
    write_text_metadata(arch, &checkpoint.dir, &hp, block_count, outtype, &mut w)?;

    let key = |name: &str| format!("{arch}.{name}");
    if family.is_moe() {
        if let Some(moe_ff) = hp.find_count(&["moe_intermediate_size"])? {
            w.u32(key("expert_feed_forward_length"), moe_ff)?;
        }
        if let Some(shared_ff) = hp.find_count(&["shared_expert_intermediate_size"])? {
            w.u32(key("expert_shared_feed_forward_length"), shared_ff)?;
        }
    }
    if n_mtp > 0 {
        w.u32(key("nextn_predict_layers"), n_mtp)?;
    }
    if let Ok(head) = checkpoint.shape(CLASS_HEAD_WEIGHT) {
        anyhow::ensure!(
            matches!(family, QwenFamily::Qwen35) && head.first() == Some(&MINICPM_OCR_JEV_CLASSES),
            "only MiniCPM-OCR-Jev's {MINICPM_OCR_JEV_CLASSES}-class head converts, not one of shape {head:?}"
        );
        w.u32(key("pooling_type"), POOLING_LAST)?;
        w.u32(key("embedding_length_out"), MINICPM_OCR_JEV_CLASSES)?;
        w.string_array(
            key("classifier.output_labels"),
            &MINICPM_OCR_JEV_LABELS.map(String::from),
        );
        w.string(key("decision.type"), MINICPM_OCR_JEV);
        w.string(
            "tokenizer.chat_template.systemone",
            MINICPM_OCR_JEV_TEMPLATE,
        );
        w.string_array("tokenizer.chat_templates", &["systemone".to_string()]);
    }
    if family.is_linear_hybrid() {
        let conv_kernel = hp.count("linear_conv_kernel_dim")?;
        let key_head_dim = hp.count("linear_key_head_dim")?;
        let num_k_heads = hp.count("linear_num_key_heads")?;
        let num_v_heads = hp.count("linear_num_value_heads")?;
        let val_head_dim = hp.count("linear_value_head_dim")?;
        w.u32(key("ssm.conv_kernel"), conv_kernel)?;
        w.u32(key("ssm.state_size"), key_head_dim)?;
        w.u32(key("ssm.group_count"), num_k_heads)?;
        w.u32(key("ssm.time_step_rank"), num_v_heads)?;
        w.u32(key("ssm.inner_size"), val_head_dim * num_v_heads)?;
        if let Some(layer_types) = hp.get("layer_types").and_then(|v| v.as_array().cloned()) {
            anyhow::ensure!(
                layer_types.len() == orig_blocks,
                "layer_types has {} entries, expected {orig_blocks}",
                layer_types.len()
            );
            let mut recurrent: Vec<bool> = layer_types
                .iter()
                .map(|t| t.as_str() == Some("linear_attention"))
                .collect();
            recurrent.resize(block_count, false);
            w.bool_array(key("attention.recurrent_layers"), &recurrent);
        }
        let interval = hp
            .find_count(&["full_attention_interval"])?
            .unwrap_or(DEFAULT_FULL_ATTENTION_INTERVAL);
        w.u32(key("full_attention_interval"), interval)?;
        let head_dim = match hp.find_count(&["head_dim"])? {
            Some(d) => d,
            None => hp.count("hidden_size")? / hp.count("num_attention_heads")?,
        };
        let rope = normalize_rope_parameters(&hp);
        let partial = full_rope_params(&rope)
            .get("partial_rotary_factor")
            .and_then(Json::as_f64)
            .unwrap_or(DEFAULT_PARTIAL_ROTARY_FACTOR);
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let rope_dim = (head_dim as f64 * partial) as usize;
        w.u32(key("rope.dimension_count"), rope_dim)?;
        if family.has_mrope_default() && !rope.contains_key("mrope_section") {
            w.i32_array(
                key("rope.dimension_sections"),
                &DEFAULT_QWEN35_MROPE_SECTION,
            )?;
        }
    }

    if matches!(family, QwenFamily::Qwen4Exp) {
        w.u32(key("hyper_connection.count"), hp.count("hc_count")?)?;
        w.u32(key("hyper_connection.low_rank"), hp.count("hc_lowrank")?)?;
        w.u32(
            key("attention.indexer.head_count"),
            hp.count("indexer_n_heads")?,
        )?;
        w.u32(
            key("attention.indexer.key_length"),
            hp.count("indexer_head_dim")?,
        )?;
        w.u32(key("attention.indexer.top_k"), hp.count("indexer_budget")?)?;
        let ratio = hp.count("indexer_compress_ratio")?;
        let layer_types = hp
            .get("layer_types")
            .and_then(|v| v.as_array().cloned())
            .context("Qwen4Exp config requires `layer_types`")?;
        let mut ratios: Vec<usize> = layer_types
            .iter()
            .map(|t| {
                if t.as_str() == Some("linear_attention") {
                    0
                } else {
                    ratio
                }
            })
            .collect();
        ratios.resize(block_count, ratio);
        w.i32_array(key("attention.compress_ratios"), &ratios)?;

        let ple_layers: Vec<usize> = hp
            .get("ple_layer_ids")
            .and_then(|v| v.as_array().cloned())
            .unwrap_or_default()
            .iter()
            .filter_map(count)
            .map(|id| {
                id.checked_sub(1)
                    .context("ple_layer_ids entries must be >= 1")
            })
            .collect::<Result<_>>()?;
        if !ple_layers.is_empty() {
            w.i32_array(key("ple.layers"), &ple_layers)?;
            w.u32(key("ple.ngram_size"), hp.count("ngram_size")?)?;
            w.u32(key("ple.heads_per_ngram"), hp.count("heads_per_ngram")?)?;
            w.u32(key("ple.conv_kernel"), hp.count("ple_conv_kernel_size")?)?;
            w.u32(key("ple.eos_token_id"), eos_token_id_for_ple(&hp)?)?;
            if let Some(img) = hp.find_count(&["image_token_id"])? {
                w.u32(key("ple.image_token_id"), img)?;
            }
            if let Some(row_dim) = ple_row_dim(checkpoint)? {
                w.u32(key("embedding_length_per_layer_input"), row_dim)?;
            }
            w.u64_array(
                key("ple.layer_multipliers"),
                &read_ple_u64_constants(checkpoint, "ple_embedding.layer_multipliers")?,
            );
            w.u64_array(
                key("ple.head_offsets"),
                &read_ple_u64_constants(checkpoint, "ple_embedding.ngram_heads_offsets")?,
            );
            w.u64_array(
                key("ple.head_vocab_sizes"),
                &read_ple_u64_constants(checkpoint, "ple_embedding.ngram_heads_vocab_sizes")?,
            );
        }
    }

    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;

    let vocab_size = hp.find_count(&["vocab_size"])?;
    match family {
        QwenFamily::Qwen => {
            vocab::write_qwen1_vocab(
                &checkpoint.dir,
                vocab_size,
                options.tokenizer_pre.as_deref(),
                &mut w,
            )?;
        }
        QwenFamily::Qwen4Exp => {
            vocab::write_qwen4_vocab(
                &checkpoint.dir,
                vocab_size,
                options.tokenizer_pre.as_deref(),
                &mut w,
            )?;
        }
        _ => {
            vocab::write_auto_vocab(
                &checkpoint.dir,
                vocab_size,
                options.tokenizer_pre.as_deref(),
                &mut w,
            )?;
        }
    }

    let tensors = match family {
        QwenFamily::Qwen => qwen1_tensors(checkpoint)?,
        _ => hybrid_tensors(checkpoint, &hp, family, orig_blocks, mtp)?,
    };
    Ok(Converted {
        metadata: w.into_entries(),
        tensors,
    })
}

fn qwen1_tensors(checkpoint: &Checkpoint) -> Result<Vec<Emitted>> {
    let mut out = Vec::new();
    for source in &checkpoint.order {
        if should_skip_tensor(source) || is_multimodal_tensor(source) {
            continue;
        }
        if let Some((_, gguf)) = QWEN1_ROOT_TENSORS.iter().find(|(from, _)| *from == source) {
            out.push(Emitted {
                name: (*gguf).to_string(),
                parts: vec![Part::plain(source)],
                concat_axis1: false,
                op: ValueOp::None,
                shape: checkpoint.shape(source)?.to_vec(),
                role_f32: false,
            });
            continue;
        }
        let rest = source
            .strip_prefix("transformer.h.")
            .with_context(|| format!("can not map Qwen tensor `{source}`"))?;
        let (layer_str, suffix) = rest
            .split_once('.')
            .context("a Qwen block tensor with no name")?;
        let bid = layer_str.parse::<usize>()?;
        let gguf = QWEN1_BLOCK_TENSORS
            .iter()
            .find(|(from, _)| *from == suffix)
            .map(|(_, to)| *to)
            .with_context(|| format!("can not map Qwen tensor `{source}`"))?;
        out.push(Emitted {
            name: format!("blk.{bid}.{gguf}"),
            parts: vec![Part::plain(source)],
            concat_axis1: false,
            op: ValueOp::None,
            shape: checkpoint.shape(source)?.to_vec(),
            role_f32: false,
        });
    }
    Ok(out)
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum MergeKind {
    QkvGate,
    BetaAlpha,
    HcAttnDownInject,
    HcFfnDownInject,
}

impl MergeKind {
    fn gguf_suffix(self) -> &'static str {
        match self {
            Self::QkvGate => "attn_qkv_gate.weight",
            Self::BetaAlpha => "ssm_beta_alpha.weight",
            Self::HcAttnDownInject => "hc_attn_down_inject.weight",
            Self::HcFfnDownInject => "hc_ffn_down_inject.weight",
        }
    }
}

fn merge_slot(
    family: QwenFamily,
    is_linear: bool,
    gguf_suffix: &str,
) -> Option<(MergeKind, usize)> {
    match (family, is_linear, gguf_suffix) {
        (
            QwenFamily::Qwen35 | QwenFamily::Qwen35Moe | QwenFamily::Qwen4Exp,
            true,
            "attn_qkv.weight",
        ) => Some((MergeKind::QkvGate, 0)),
        (
            QwenFamily::Qwen35 | QwenFamily::Qwen35Moe | QwenFamily::Qwen4Exp,
            true,
            "attn_gate.weight",
        ) => Some((MergeKind::QkvGate, 1)),
        (
            QwenFamily::Qwen35 | QwenFamily::Qwen35Moe | QwenFamily::Qwen4Exp,
            true,
            "ssm_beta.weight",
        ) => Some((MergeKind::BetaAlpha, 0)),
        (
            QwenFamily::Qwen35 | QwenFamily::Qwen35Moe | QwenFamily::Qwen4Exp,
            true,
            "ssm_alpha.weight",
        ) => Some((MergeKind::BetaAlpha, 1)),
        (QwenFamily::Qwen4Exp, _, "hc_attn_down.weight") => Some((MergeKind::HcAttnDownInject, 0)),
        (QwenFamily::Qwen4Exp, _, "hc_attn_inject.weight") => {
            Some((MergeKind::HcAttnDownInject, 1))
        }
        (QwenFamily::Qwen4Exp, _, "hc_ffn_down.weight") => Some((MergeKind::HcFfnDownInject, 0)),
        (QwenFamily::Qwen4Exp, _, "hc_ffn_inject.weight") => Some((MergeKind::HcFfnDownInject, 1)),
        _ => None,
    }
}

#[allow(clippy::too_many_lines)]
fn hybrid_tensors(
    checkpoint: &Checkpoint,
    hp: &Hparams,
    family: QwenFamily,
    orig_blocks: usize,
    mtp: bool,
) -> Result<Vec<Emitted>> {
    let n_experts = hp.find_count(&["num_local_experts", "num_experts"])?;
    let head_k_dim = hp.count("linear_key_head_dim")?;
    let head_v_dim = hp.count("linear_value_head_dim")?;
    let num_k_heads = hp.count("linear_num_key_heads")?;
    let num_v_heads = hp.count("linear_num_value_heads")?;
    let need_v_reorder = family.reorders_v_heads()
        && num_k_heads > 0
        && num_v_heads > 0
        && num_k_heads != num_v_heads;
    let num_v_per_k = num_v_heads.checked_div(num_k_heads).unwrap_or(1);
    // Clef's architecture lists no merged tensors, Clef 2's does
    let is_clef =
        matches!(family, QwenFamily::Qwen35) && checkpoint.dir.join(HEAD_CONFIG).is_file();
    let enable_merges = hp.get("quantization_config").is_none() && !is_clef;

    type MergeHalves = [Option<(Part, Vec<usize>)>; 2];
    let mut out = Vec::new();
    let mut pending_experts: HashMap<usize, Vec<String>> = HashMap::new();
    let mut pending_merges: HashMap<(usize, MergeKind), MergeHalves> = HashMap::new();
    let mut pending_ple_shards: Vec<(usize, String)> = Vec::new();
    let mut pending_mtp_fc: HashMap<(usize, &'static str), String> = HashMap::new();

    for source in &checkpoint.order {
        if should_skip_tensor(source) || is_multimodal_tensor(source) {
            continue;
        }
        if matches!(family, QwenFamily::Qwen4Exp)
            && (source.ends_with("ple_embedding.layer_multipliers")
                || source.ends_with("ple_embedding.ngram_heads_offsets")
                || source.ends_with("ple_embedding.ngram_heads_vocab_sizes"))
        {
            continue;
        }
        if matches!(family, QwenFamily::Qwen4Exp) && source.contains(".ngram_embedding.shard_") {
            let idx_str = source
                .rsplit_once(".shard_")
                .and_then(|(_, rest)| rest.split('.').next())
                .with_context(|| format!("unexpected PLE shard name `{source}`"))?;
            let idx: usize = idx_str.parse()?;
            let n_parts = hp.count("split_ngram_parts")?;
            pending_ple_shards.push((idx, source.clone()));
            if pending_ple_shards.len() == n_parts {
                pending_ple_shards.sort_by_key(|(i, _)| *i);
                let mut total_rows = 0usize;
                let mut row_dim = 0usize;
                let mut parts = Vec::with_capacity(n_parts);
                for (_, shard) in pending_ple_shards.drain(..) {
                    let shape = checkpoint.shape(&shard)?;
                    anyhow::ensure!(
                        shape.len() == 2,
                        "expected 2D PLE shard `{shard}`, got {shape:?}"
                    );
                    if row_dim == 0 {
                        row_dim = shape[1];
                    } else {
                        anyhow::ensure!(
                            shape[1] == row_dim,
                            "PLE shard `{shard}` row dim {} != {row_dim}",
                            shape[1]
                        );
                    }
                    total_rows += shape[0];
                    parts.push(Part::plain(shard));
                }
                out.push(Emitted {
                    name: "per_layer_token_embd.weight".to_string(),
                    parts,
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: vec![total_rows, row_dim],
                    role_f32: false,
                });
            }
            continue;
        }

        let name = normalize_name(source, family, orig_blocks, mtp);
        let Some(rest) = name.strip_prefix("model.layers.") else {
            let gguf = HYBRID_ROOT_TENSORS
                .iter()
                .find(|(from, _)| *from == name)
                .map(|(_, to)| *to)
                .with_context(|| format!("can not map tensor `{source}` (normalized `{name}`)"))?;
            let op = if name.ends_with("norm.weight") {
                ValueOp::AddOne
            } else {
                ValueOp::None
            };
            out.push(Emitted {
                name: gguf.to_string(),
                parts: vec![Part::plain(source)],
                concat_axis1: false,
                op,
                shape: checkpoint.shape(source)?.to_vec(),
                role_f32: false,
            });
            continue;
        };

        let (layer_str, suffix) = rest
            .split_once('.')
            .context("a block tensor with no name")?;
        let bid = layer_str.parse::<usize>()?;

        // Qwen4Exp MTP: concatenate [fc_embedding, fc_hidden] along axis 1 -> nextn.eh_proj.weight.
        if matches!(family, QwenFamily::Qwen4Exp)
            && matches!(
                suffix,
                "nextn_fc_embedding.weight" | "nextn_fc_hidden.weight"
            )
        {
            let tag = if suffix.starts_with("nextn_fc_embedding") {
                "emb"
            } else {
                "hid"
            };
            pending_mtp_fc.insert((bid, tag), source.clone());
            if let (Some(emb), Some(hid)) = (
                pending_mtp_fc.get(&(bid, "emb")).cloned(),
                pending_mtp_fc.get(&(bid, "hid")).cloned(),
            ) {
                pending_mtp_fc.remove(&(bid, "emb"));
                pending_mtp_fc.remove(&(bid, "hid"));
                let emb_shape = checkpoint.shape(&emb)?;
                let hid_shape = checkpoint.shape(&hid)?;
                anyhow::ensure!(
                    emb_shape.len() == 2 && hid_shape.len() == 2 && emb_shape[0] == hid_shape[0],
                    "incompatible MTP fc shapes: {emb_shape:?} and {hid_shape:?}"
                );
                out.push(Emitted {
                    name: format!("blk.{bid}.nextn.eh_proj.weight"),
                    parts: vec![Part::plain(emb), Part::plain(hid)],
                    concat_axis1: true,
                    op: ValueOp::None,
                    shape: vec![emb_shape[0], emb_shape[1] + hid_shape[1]],
                    role_f32: false,
                });
            }
            continue;
        }

        // Qwen4Exp QSA indexer: split fused index_qk_proj into q_proj and k_proj along axis 0.
        if matches!(family, QwenFamily::Qwen4Exp)
            && suffix == "self_attn.indexer.index_qk_proj.weight"
        {
            let shape = checkpoint.shape(source)?;
            anyhow::ensure!(shape.len() == 2, "expected 2D index_qk_proj, got {shape:?}");
            let n_q = hp.count("indexer_n_heads")? * hp.count("indexer_head_dim")?;
            let n_k = shape[0]
                .checked_sub(n_q)
                .context("index_qk_proj smaller than indexer_n_heads * indexer_head_dim")?;
            out.push(Emitted {
                name: format!("blk.{bid}.indexer.q_proj.weight"),
                parts: vec![Part::with_op(
                    source,
                    PartOp::SliceAxis0 { start: 0, len: n_q },
                )],
                concat_axis1: false,
                op: ValueOp::None,
                shape: vec![n_q, shape[1]],
                role_f32: false,
            });
            out.push(Emitted {
                name: format!("blk.{bid}.indexer.k_proj.weight"),
                parts: vec![Part::with_op(
                    source,
                    PartOp::SliceAxis0 {
                        start: n_q,
                        len: n_k,
                    },
                )],
                concat_axis1: false,
                op: ValueOp::None,
                shape: vec![n_k, shape[1]],
                role_f32: false,
            });
            continue;
        }

        // Qwen3Next fused linear_attn.in_proj_qkvz.weight -> attn_qkv.weight + attn_gate.weight.
        if matches!(family, QwenFamily::Qwen3Next) && suffix == "linear_attn.in_proj_qkvz.weight" {
            let shape = checkpoint.shape(source)?;
            anyhow::ensure!(shape.len() == 2, "expected 2D in_proj_qkvz, got {shape:?}");
            let v_dim = num_v_per_k * head_v_dim;
            let qkv_rows = num_k_heads * (head_k_dim + head_k_dim + v_dim);
            let z_rows = num_k_heads * v_dim;
            out.push(Emitted {
                name: format!("blk.{bid}.attn_qkv.weight"),
                parts: vec![Part::with_op(
                    source,
                    PartOp::SplitQkvz {
                        num_k_heads,
                        q_dim: head_k_dim,
                        k_dim: head_k_dim,
                        v_dim,
                        z_dim: v_dim,
                        take_z: false,
                    },
                )],
                concat_axis1: false,
                op: ValueOp::None,
                shape: vec![qkv_rows, shape[1]],
                role_f32: false,
            });
            out.push(Emitted {
                name: format!("blk.{bid}.attn_gate.weight"),
                parts: vec![Part::with_op(
                    source,
                    PartOp::SplitQkvz {
                        num_k_heads,
                        q_dim: head_k_dim,
                        k_dim: head_k_dim,
                        v_dim,
                        z_dim: v_dim,
                        take_z: true,
                    },
                )],
                concat_axis1: false,
                op: ValueOp::None,
                shape: vec![z_rows, shape[1]],
                role_f32: false,
            });
            continue;
        }

        // Fused 3D expert tensors (Qwen3Next / Qwen35Moe / Qwen4Exp).
        if family.is_moe()
            && matches!(
                suffix,
                "mlp.experts.gate_up_proj" | "mlp.experts.gate_up_proj.weight"
            )
        {
            let shape = checkpoint.shape(source)?;
            anyhow::ensure!(
                shape.len() == 3 && shape[1].is_multiple_of(2),
                "unexpected gate_up_proj shape for `{source}`: {shape:?}"
            );
            let half_shape = vec![shape[0], shape[1] / 2, shape[2]];
            out.push(Emitted {
                name: format!("blk.{bid}.ffn_gate_exps.weight"),
                parts: vec![Part::with_op(source, PartOp::SplitHalf { second: false })],
                concat_axis1: false,
                op: ValueOp::None,
                shape: half_shape.clone(),
                role_f32: false,
            });
            out.push(Emitted {
                name: format!("blk.{bid}.ffn_up_exps.weight"),
                parts: vec![Part::with_op(source, PartOp::SplitHalf { second: true })],
                concat_axis1: false,
                op: ValueOp::None,
                shape: half_shape,
                role_f32: false,
            });
            continue;
        }
        if family.is_moe() && suffix == "mlp.experts.down_proj" {
            out.push(Emitted {
                name: format!("blk.{bid}.ffn_down_exps.weight"),
                parts: vec![Part::plain(source)],
                concat_axis1: false,
                op: ValueOp::None,
                shape: checkpoint.shape(source)?.to_vec(),
                role_f32: false,
            });
            continue;
        }

        // Per-expert weights stacked once all 3 * n_experts projections for the block arrive.
        if family.is_moe()
            && suffix.starts_with("mlp.experts.")
            && suffix != "mlp.experts.down_proj.weight"
        {
            let experts = n_experts.context("MoE expert tensor without expert count in config")?;
            let held = pending_experts.entry(bid).or_default();
            held.push(source.clone());
            if held.len() < experts * 3 {
                continue;
            }
            let held = pending_experts.remove(&bid).unwrap_or_default();
            for (proj, gguf) in QWEN_EXPERTS {
                let parts = (0..experts)
                    .map(|e| {
                        let wanted = format!(".mlp.experts.{e}.{proj}.weight");
                        held.iter()
                            .find(|n| n.ends_with(&wanted))
                            .cloned()
                            .with_context(|| format!("block {bid} has no expert {e} {proj}"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut shape = vec![experts];
                shape.extend_from_slice(checkpoint.shape(&parts[0])?);
                out.push(Emitted {
                    name: format!("blk.{bid}.{gguf}.weight"),
                    parts: parts.into_iter().map(Part::plain).collect(),
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape,
                    role_f32: false,
                });
            }
            continue;
        }

        let gguf = if suffix == "ple.conv1d.weight" {
            "ple_conv1d.weight"
        } else {
            HYBRID_BLOCK_TENSORS
                .iter()
                .find(|(from, _)| *from == suffix)
                .map(|(_, to)| *to)
                .with_context(|| format!("can not map tensor `{source}` (suffix `{suffix}`)"))?
        };

        let mut shape = checkpoint.shape(source)?.to_vec();
        if suffix.contains("conv1d") {
            shape = squeeze_shape(&shape);
        }

        let part_op = if need_v_reorder && suffix.starts_with("linear_attn.") {
            match suffix {
                "linear_attn.in_proj_qkv.weight" | "linear_attn.conv1d.weight" => {
                    PartOp::ReorderVHeads {
                        dim: 0,
                        start_offset: 2 * head_k_dim * num_k_heads,
                        num_k_heads,
                        num_v_per_k,
                        head_dim: head_v_dim,
                    }
                }
                "linear_attn.in_proj_z.weight" => PartOp::ReorderVHeads {
                    dim: 0,
                    start_offset: 0,
                    num_k_heads,
                    num_v_per_k,
                    head_dim: head_v_dim,
                },
                "linear_attn.in_proj_a.weight"
                | "linear_attn.in_proj_b.weight"
                | "linear_attn.A_log"
                | "linear_attn.dt_bias" => PartOp::ReorderVHeads {
                    dim: 0,
                    start_offset: 0,
                    num_k_heads,
                    num_v_per_k,
                    head_dim: 1,
                },
                "linear_attn.out_proj.weight" => PartOp::ReorderVHeads {
                    dim: 1,
                    start_offset: 0,
                    num_k_heads,
                    num_v_per_k,
                    head_dim: head_v_dim,
                },
                _ => PartOp::None,
            }
        } else {
            PartOp::None
        };

        let value_op = if suffix == "linear_attn.A_log" {
            ValueOp::NegExp
        } else if (suffix.ends_with("norm.weight") && suffix != "linear_attn.norm.weight")
            || matches!(
                suffix,
                "ple.norm_key.weight"
                    | "ple.norm_query.weight"
                    | "ple.norm_conv.weight"
                    | "self_attn.indexer.q_layernorm.weight"
                    | "self_attn.indexer.k_layernorm.weight"
            )
        {
            ValueOp::AddOne
        } else {
            ValueOp::None
        };

        let part = Part::with_op(source, part_op);
        if enable_merges
            && let Some((kind, idx)) =
                merge_slot(family, is_linear_layer(hp, orig_blocks, bid), gguf)
        {
            let entry = pending_merges.entry((bid, kind)).or_insert([None, None]);
            entry[idx] = Some((part, shape));
            if entry[0].is_some() && entry[1].is_some() {
                let [a, b] = pending_merges.remove(&(bid, kind)).expect("present");
                let (part_a, shape_a) = a.expect("half 0");
                let (part_b, shape_b) = b.expect("half 1");
                anyhow::ensure!(
                    shape_a.len() == 2 && shape_b.len() == 2 && shape_a[1] == shape_b[1],
                    "incompatible merged weight shapes for block {bid}: {shape_a:?} and {shape_b:?}"
                );
                out.push(Emitted {
                    name: format!("blk.{bid}.{}", kind.gguf_suffix()),
                    parts: vec![part_a, part_b],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: vec![shape_a[0] + shape_b[0], shape_a[1]],
                    role_f32: false,
                });
            }
            continue;
        }

        let role = gguf.split('.').next().unwrap_or_default();
        let role_f32 = F32_ROLES.contains(&role) && gguf.ends_with(".weight");
        out.push(Emitted {
            name: format!("blk.{bid}.{gguf}"),
            parts: vec![part],
            concat_axis1: false,
            op: value_op,
            shape,
            role_f32,
        });
    }

    if let Some((bid, held)) = pending_experts.into_iter().next() {
        anyhow::bail!(
            "block {bid} holds {} unprocessed expert tensors",
            held.len()
        );
    }
    if !pending_merges.is_empty() {
        anyhow::bail!(
            "merged Qwen weights missing a half ({} pending)",
            pending_merges.len()
        );
    }
    if !pending_ple_shards.is_empty() {
        anyhow::bail!(
            "got {} incomplete PLE embedding shards",
            pending_ple_shards.len()
        );
    }
    if !pending_mtp_fc.is_empty() {
        anyhow::bail!("MTP fc projection missing its other half");
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use inference_quant::requantize::RequantizeSource;
    use inference_tensor::quantized::gguf_file::Value;

    use super::*;
    use crate::hf_convert::HfGgufSource;

    fn save_mixed_safetensors(
        dir: &std::path::Path,
        f32s: &[(&str, Vec<usize>, Vec<f32>)],
        i64s: &[(&str, Vec<usize>, Vec<i64>)],
    ) {
        let mut header = serde_json::Map::new();
        let mut body = Vec::new();
        for (name, shape, data) in f32s {
            let start = body.len();
            for v in data {
                body.extend_from_slice(&v.to_le_bytes());
            }
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, body.len()],
                }),
            );
        }
        for (name, shape, data) in i64s {
            let start = body.len();
            for v in data {
                body.extend_from_slice(&v.to_le_bytes());
            }
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "I64",
                    "shape": shape,
                    "data_offsets": [start, body.len()],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut file = Vec::with_capacity(8 + header_bytes.len() + body.len());
        file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file.extend_from_slice(&header_bytes);
        file.extend_from_slice(&body);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
    }

    #[test]
    fn qwen4exp_converts_hc_qsa_ple_and_mtp_tensors() {
        let dir = tempfile::tempdir().unwrap();
        let mut vocab_map = serde_json::Map::new();
        for i in 0..8 {
            vocab_map.insert(format!("t{i}"), Json::from(i));
        }
        std::fs::write(
            dir.path().join("tokenizer.json"),
            serde_json::json!({
                "model": { "type": "BPE", "vocab": vocab_map, "merges": [] },
                "added_tokens": [],
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({
                "architectures": ["Qwen4ExpForCausalLM"],
                "vocab_size": 8,
                "hidden_size": 4,
                "intermediate_size": 8,
                "num_hidden_layers": 1,
                "layer_types": ["full_attention"],
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 2,
                "linear_num_key_heads": 1,
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 2,
                "linear_value_head_dim": 2,
                "linear_conv_kernel_dim": 4,
                "hc_count": 2,
                "hc_lowrank": 2,
                "indexer_n_heads": 2,
                "indexer_head_dim": 2,
                "indexer_budget": 4,
                "indexer_compress_ratio": 4,
                "ple_layer_ids": [1],
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "ple_conv_kernel_size": 2,
                "split_ngram_parts": 2,
                "eos_token_id": 2,
                "mtp_num_hidden_layers": 1,
                "max_position_embeddings": 64,
                "rms_norm_eps": 1e-6,
            })
            .to_string(),
        )
        .unwrap();
        // index_qk_proj [6, 4]: first 4 rows = q_proj (values 0..16), last 2 rows = k_proj (values 16..24)
        let qk: Vec<f32> = (0..24).map(|i| i as f32).collect();
        // fc_embedding [4, 2] = all 1.0, fc_hidden [4, 2] = all 2.0 -> eh_proj [4, 4] = [1, 1, 2, 2] per row
        save_mixed_safetensors(
            dir.path(),
            &[
                ("model.embed_tokens.weight", vec![8, 4], vec![0.0; 32]),
                (
                    "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
                    vec![2, 8],
                    vec![1.0; 16],
                ),
                (
                    "model.layers.0.attn_hyper_connection.block_inject_weight.weight",
                    vec![2, 8],
                    vec![2.0; 16],
                ),
                (
                    "model.layers.0.self_attn.indexer.index_qk_proj.weight",
                    vec![6, 4],
                    qk,
                ),
                (
                    "model.layers.0.self_attn.indexer.q_layernorm.weight",
                    vec![2],
                    vec![0.25, -0.25],
                ),
                (
                    "model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight",
                    vec![3, 2],
                    vec![1.0; 6],
                ),
                (
                    "model.layers.0.ple.ple_embedding.ngram_embedding.shard_1.weight",
                    vec![3, 2],
                    vec![2.0; 6],
                ),
                ("mtp.fc_embedding.weight", vec![4, 2], vec![1.0; 8]),
                ("mtp.fc_hidden.weight", vec![4, 2], vec![2.0; 8]),
            ],
            &[
                (
                    "model.layers.0.ple.ple_embedding.layer_multipliers",
                    vec![2],
                    vec![1_000_000_000_003, 2_000_000_000_007],
                ),
                (
                    "model.layers.0.ple.ple_embedding.ngram_heads_offsets",
                    vec![2],
                    vec![0, 3],
                ),
                (
                    "model.layers.0.ple.ple_embedding.ngram_heads_vocab_sizes",
                    vec![2],
                    vec![3, 3],
                ),
            ],
        );
        let source = HfGgufSource::open(
            dir.path(),
            &ConvertOptions {
                outtype: Some(FloatType::F32),
                tokenizer_pre: Some("default".to_string()),
            },
        )
        .unwrap();
        let meta = &source.header().metadata;
        assert!(matches!(
            meta.get("qwen4exp.block_count"),
            Some(Value::U32(2))
        ));
        assert!(matches!(
            meta.get("qwen4exp.nextn_predict_layers"),
            Some(Value::U32(1))
        ));
        assert!(matches!(
            meta.get("qwen4exp.embedding_length_per_layer_input"),
            Some(Value::U32(2))
        ));
        let Some(Value::Array(mults)) = meta.get("qwen4exp.ple.layer_multipliers") else {
            panic!("missing ple.layer_multipliers");
        };
        assert!(matches!(mults[0], Value::U64(1_000_000_000_003)));
        assert_eq!(
            source.header().tensor_infos["blk.0.hc_attn_down_inject.weight"].shape,
            vec![4, 8].into()
        );
        assert_eq!(
            source.header().tensor_infos["per_layer_token_embd.weight"].shape,
            vec![6, 2].into()
        );
        let mut eh = vec![0u8; 4 * 4 * 4];
        source
            .read("blk.1.nextn.eh_proj.weight", 0, &mut eh)
            .unwrap();
        let eh_vals: Vec<f32> = eh
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(&eh_vals[..4], &[1.0, 1.0, 2.0, 2.0]);
        let mut qn = vec![0u8; 8];
        source
            .read("blk.0.indexer.q_norm.weight", 0, &mut qn)
            .unwrap();
        let qn_vals: Vec<f32> = qn
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(qn_vals, vec![1.25, 0.75]);
    }
}

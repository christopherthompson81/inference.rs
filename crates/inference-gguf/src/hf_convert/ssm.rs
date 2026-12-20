//! Mamba, Mamba2, Falcon-H1, and Jamba HF-to-GGUF converters matching llama.cpp's
//! `conversion/{mamba,falcon_h1,jamba}.py`.

use std::collections::HashMap;

use anyhow::{Context, Result};
use serde_json::Value as Json;

use super::metadata::{DefaultValue, Hparams, MetadataWriter, write_sampling_metadata};
use super::text::{
    flatten_text_config, full_rope_params, is_multimodal_tensor, normalize_rope_parameters,
    should_skip_tensor,
};
use super::{Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, ValueOp, vocab};

const QUANTIZATION_VERSION: usize = 2;
const MAMBA_DEFAULT_CTX: usize = 1 << 20;
const F32_ROLES: [&str; 2] = ["ffn_gate_inp", "ssm_conv1d"];

const NO_DEFAULTS: &[(&str, DefaultValue)] = &[];

const ROOT_TENSORS: [(&str, &str); 10] = [
    ("backbone.embeddings.weight", "token_embd.weight"),
    ("backbone.embedding.weight", "token_embd.weight"),
    ("model.embed_tokens.weight", "token_embd.weight"),
    ("backbone.norm_f.weight", "output_norm.weight"),
    ("model.norm.weight", "output_norm.weight"),
    ("model.final_layernorm.weight", "output_norm.weight"),
    ("lm_head.weight", "output.weight"),
    ("model.lm_head.weight", "output.weight"),
    ("embeddings.word_embeddings.weight", "token_embd.weight"),
    ("backbone.final_layer_norm.weight", "output_norm.weight"),
];

const BLOCK_TENSORS: [(&str, &str); 47] = [
    ("norm.weight", "attn_norm.weight"),
    ("input_layernorm.weight", "attn_norm.weight"),
    ("pre_ff_layernorm.weight", "ffn_norm.weight"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("mixer.in_proj.weight", "ssm_in.weight"),
    ("mixer.in_proj.bias", "ssm_in.bias"),
    ("mixer.conv1d.weight", "ssm_conv1d.weight"),
    ("mixer.conv1d.bias", "ssm_conv1d.bias"),
    ("mixer.x_proj.weight", "ssm_x.weight"),
    ("mixer.dt_proj.weight", "ssm_dt.weight"),
    ("mixer.dt_proj.bias", "ssm_dt.bias"),
    ("mixer.A_log", "ssm_a"),
    ("mixer.D", "ssm_d"),
    ("mixer.norm.weight", "ssm_norm.weight"),
    ("mixer.out_proj.weight", "ssm_out.weight"),
    ("mixer.out_proj.bias", "ssm_out.bias"),
    ("mamba.in_proj.weight", "ssm_in.weight"),
    ("mamba.in_proj.bias", "ssm_in.bias"),
    ("mamba.conv1d.weight", "ssm_conv1d.weight"),
    ("mamba.conv1d.bias", "ssm_conv1d.bias"),
    ("mamba.x_proj.weight", "ssm_x.weight"),
    ("mamba.dt_proj.weight", "ssm_dt.weight"),
    ("mamba.dt_proj.bias", "ssm_dt.bias"),
    ("mamba.dt_layernorm.weight", "ssm_dt_norm.weight"),
    ("mamba.b_layernorm.weight", "ssm_b_norm.weight"),
    ("mamba.B_layernorm.weight", "ssm_b_norm.weight"),
    ("mamba.c_layernorm.weight", "ssm_c_norm.weight"),
    ("mamba.C_layernorm.weight", "ssm_c_norm.weight"),
    ("mamba.A_log", "ssm_a"),
    ("mamba.D", "ssm_d"),
    ("mamba.norm.weight", "ssm_norm.weight"),
    ("mamba.out_proj.weight", "ssm_out.weight"),
    ("mamba.out_proj.bias", "ssm_out.bias"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
    ("feed_forward.gate_proj.weight", "ffn_gate.weight"),
    ("feed_forward.up_proj.weight", "ffn_up.weight"),
    ("feed_forward.down_proj.weight", "ffn_down.weight"),
    ("feed_forward.router.weight", "ffn_gate_inp.weight"),
    ("feed_forward.gate.weight", "ffn_gate_inp.weight"),
    ("mlp.router.weight", "ffn_gate_inp.weight"),
    ("mlp.gate.weight", "ffn_gate_inp.weight"),
];

const JAMBA_EXPERTS: [(&str, &str); 3] = [
    ("down_proj", "ffn_down_exps"),
    ("gate_proj", "ffn_gate_exps"),
    ("up_proj", "ffn_up_exps"),
];

#[derive(Clone, Copy)]
pub(super) enum SsmFamily {
    Mamba,
    Mamba2,
    FalconH1,
    Jamba,
}

impl SsmFamily {
    fn gguf_arch(self) -> &'static str {
        match self {
            Self::Mamba => "mamba",
            Self::Mamba2 => "mamba2",
            Self::FalconH1 => "falcon-h1",
            Self::Jamba => "jamba",
        }
    }
}

fn squeeze_all_ones(shape: &[usize]) -> Vec<usize> {
    let squeezed: Vec<usize> = shape.iter().copied().filter(|&d| d != 1).collect();
    if squeezed.is_empty() {
        vec![1]
    } else {
        squeezed
    }
}

fn float_vec(hp: &Hparams, key: &str, default: &[f64]) -> Vec<f64> {
    hp.get(key)
        .and_then(|v| {
            v.as_array()
                .map(|arr| arr.iter().filter_map(Json::as_f64).collect::<Vec<_>>())
        })
        .filter(|v| v.len() == default.len())
        .unwrap_or_else(|| default.to_vec())
}

#[allow(clippy::too_many_lines)]
pub(super) fn convert(
    checkpoint: &Checkpoint,
    family: SsmFamily,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let mut config = flatten_text_config(&checkpoint.config);
    if matches!(family, SsmFamily::Mamba2)
        && let Json::Object(map) = &mut config
        && let Some(llm) = map.get("llm_config").cloned()
        && let Json::Object(llm_map) = llm
    {
        for (k, v) in llm_map {
            map.insert(k, v);
        }
    }
    let hp = Hparams::new(config, NO_DEFAULTS);
    let block_count = hp
        .find_count(&["n_layers", "num_hidden_layers", "n_layer", "num_layers"])?
        .context("SSM config has no layer count")?;
    let arch = family.gguf_arch();
    let key = |name: &str| format!("{arch}.{name}");

    let mut w = MetadataWriter::default();
    w.string("general.architecture", arch);
    w.string("general.type", "model");
    write_sampling_metadata(&checkpoint.dir, &mut w);

    let (mamba2_d_inner, mamba2_n_group) = match family {
        SsmFamily::Mamba => {
            let d_model = hp
                .find_count(&["hidden_size", "d_model"])?
                .context("Mamba config has no hidden_size / d_model")?;
            let d_conv = hp.find_count(&["conv_kernel", "d_conv"])?.unwrap_or(4);
            let d_inner = hp
                .find_count(&["intermediate_size", "d_inner"])?
                .unwrap_or(2 * d_model);
            let d_state = hp.find_count(&["state_size", "d_state"])?.unwrap_or(16);
            let dt_rank = hp
                .find_count(&["time_step_rank", "dt_rank"])?
                .unwrap_or_else(|| d_model.div_ceil(16));
            let rms_eps = hp
                .float(&["layer_norm_epsilon", "rms_norm_eps"])
                .unwrap_or(1e-5);
            let use_dt_b_c_rms = hp
                .get("model_type")
                .and_then(|v| v.as_str().map(str::to_string))
                .as_deref()
                == Some("falcon_mamba");

            w.u32(key("context_length"), MAMBA_DEFAULT_CTX)?;
            w.u32(key("embedding_length"), d_model)?;
            w.u32(key("feed_forward_length"), 0)?;
            w.u32(key("attention.head_count"), 0)?;
            w.u32(key("block_count"), block_count)?;
            w.u32(key("ssm.conv_kernel"), d_conv)?;
            w.u32(key("ssm.inner_size"), d_inner)?;
            w.u32(key("ssm.state_size"), d_state)?;
            w.u32(key("ssm.time_step_rank"), dt_rank)?;
            w.f32(key("attention.layer_norm_rms_epsilon"), rms_eps);
            w.bool(key("ssm.dt_b_c_rms"), use_dt_b_c_rms);
            w.u32("general.file_type", outtype.file_type() as usize)?;
            (d_inner, 1)
        }
        SsmFamily::Mamba2 | SsmFamily::FalconH1 => {
            let d_model = hp
                .find_count(&["hidden_size", "d_model", "dim"])?
                .context("Mamba2 config has no hidden_size / d_model")?;
            let expand = hp.find_count(&["mamba_expand", "expand"])?.unwrap_or(2);
            let d_inner = hp
                .find_count(&["mamba_d_ssm", "intermediate_size", "d_inner"])?
                .unwrap_or(expand * d_model);
            let n_group = hp.find_count(&["n_groups", "mamba_n_groups"])?.unwrap_or(1);
            let d_conv = hp
                .find_count(&["conv_kernel", "d_conv", "mamba_d_conv"])?
                .unwrap_or(4);
            let d_state = hp
                .find_count(&["state_size", "d_state", "mamba_d_state"])?
                .unwrap_or(128);
            let head_dim = hp.find_count(&["mamba_d_head", "head_dim"])?.unwrap_or(64);
            let rms_eps = hp
                .float(&["layer_norm_epsilon", "rms_norm_eps"])
                .unwrap_or(1e-5);

            w.u32(key("context_length"), MAMBA_DEFAULT_CTX)?;
            w.u32(key("embedding_length"), d_model)?;
            w.u32(key("feed_forward_length"), 0)?;
            w.u32(key("attention.head_count"), 0)?;
            w.u32(key("block_count"), block_count)?;
            w.u32(key("ssm.conv_kernel"), d_conv)?;
            w.u32(key("ssm.inner_size"), d_inner)?;
            w.u32(key("ssm.state_size"), d_state)?;
            w.u32(key("ssm.time_step_rank"), d_inner / head_dim)?;
            w.u32(key("ssm.group_count"), n_group)?;
            w.f32(key("attention.layer_norm_rms_epsilon"), rms_eps);
            w.u32("general.file_type", outtype.file_type() as usize)?;

            if matches!(family, SsmFamily::FalconH1) {
                w.u32(key("vocab_size"), hp.count("vocab_size")?)?;
                w.u32(key("block_count"), block_count)?;
                w.u32(
                    key("context_length"),
                    hp.find_count(&["max_position_embeddings"])?.unwrap_or(0),
                )?;
                w.u32(key("feed_forward_length"), hp.count("intermediate_size")?)?;
                w.u32(
                    key("attention.head_count"),
                    hp.count("num_attention_heads")?,
                )?;
                w.u32(
                    key("attention.head_count_kv"),
                    hp.count("num_key_value_heads")?,
                )?;
                let attn_hd = hp.count("head_dim")?;
                w.u32(key("attention.key_length"), attn_hd)?;
                w.u32(key("attention.value_length"), attn_hd)?;
                let rope = normalize_rope_parameters(&hp);
                let theta = full_rope_params(&rope)
                    .get("rope_theta")
                    .and_then(Json::as_f64)
                    .or_else(|| hp.float(&["rope_theta"]))
                    .unwrap_or(10_000.0);
                w.f32(key("rope.freq_base"), theta);
            }
            (d_inner, n_group)
        }
        SsmFamily::Jamba => {
            let d_model = hp
                .find_count(&["hidden_size", "mamba_d_model"])?
                .context("Jamba config has no hidden_size / mamba_d_model")?;
            let d_conv = hp.find_count(&["mamba_d_conv"])?.unwrap_or(4);
            let expand = hp.count("mamba_expand")?;
            let d_inner = expand * d_model;
            let d_state = hp.find_count(&["mamba_d_state"])?.unwrap_or(16);
            let dt_rank = hp
                .find_count(&["mamba_dt_rank"])?
                .unwrap_or_else(|| d_model.div_ceil(16));
            let rms_eps = hp
                .float(&["layer_norm_epsilon", "rms_norm_eps"])
                .unwrap_or(1e-6);
            let n_kv = hp.count("num_key_value_heads")?;
            let attn_offset = hp.count("attn_layer_offset")?;
            let attn_period = hp.count("attn_layer_period")?;
            let kv_vec: Vec<usize> = (0..block_count)
                .map(|i| {
                    if i >= attn_offset && (i - attn_offset).is_multiple_of(attn_period) {
                        n_kv
                    } else {
                        0
                    }
                })
                .collect();

            w.u32(key("block_count"), block_count)?;
            w.u32(
                key("context_length"),
                hp.find_count(&["max_position_embeddings", "n_ctx"])?
                    .context("Jamba config has no max_position_embeddings")?,
            )?;
            w.u32(key("embedding_length"), d_model)?;
            w.u32(key("feed_forward_length"), hp.count("intermediate_size")?)?;
            w.u32(
                key("attention.head_count"),
                hp.count("num_attention_heads")?,
            )?;
            w.i32_array(key("attention.head_count_kv"), &kv_vec)?;
            w.u32(key("ssm.conv_kernel"), d_conv)?;
            w.u32(key("ssm.inner_size"), d_inner)?;
            w.u32(key("ssm.state_size"), d_state)?;
            w.u32(key("ssm.time_step_rank"), dt_rank)?;
            w.f32(key("attention.layer_norm_rms_epsilon"), rms_eps);
            w.u32(
                key("expert_count"),
                hp.find_count(&["num_local_experts", "num_experts"])?
                    .context("Jamba config has no num_experts")?,
            )?;
            w.u32(
                key("expert_used_count"),
                hp.find_count(&["num_experts_per_tok", "num_experts_per_token"])?
                    .context("Jamba config has no num_experts_per_tok")?,
            )?;
            w.u32("general.file_type", outtype.file_type() as usize)?;
            (d_inner, 1)
        }
    };

    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;

    let vocab_size = hp.find_count(&["vocab_size"])?;
    match family {
        SsmFamily::Mamba => {
            let pad = hp.find_count(&["pad_vocab_size_multiple"])?.unwrap_or(8);
            vocab::write_mamba_vocab(
                &checkpoint.dir,
                vocab_size,
                pad,
                options.tokenizer_pre.as_deref(),
                &mut w,
            )?;
        }
        SsmFamily::Mamba2 => {
            let pad = hp.find_count(&["pad_vocab_size_multiple"])?.unwrap_or(16);
            vocab::write_auto_vocab_padded(
                &checkpoint.dir,
                vocab_size,
                pad,
                options.tokenizer_pre.as_deref(),
                &mut w,
            )?;
        }
        SsmFamily::FalconH1 => {
            vocab::write_bpe_vocab(
                &checkpoint.dir,
                hp.count("vocab_size")?,
                1,
                options.tokenizer_pre.as_deref(),
                &mut w,
            )?;
        }
        SsmFamily::Jamba => {
            vocab::write_jamba_vocab(
                &checkpoint.dir,
                vocab_size,
                options.tokenizer_pre.as_deref(),
                &mut w,
            )?;
        }
    }

    let tensors = tensors(checkpoint, &hp, family, mamba2_d_inner, mamba2_n_group)?;
    Ok(Converted {
        metadata: w.into_entries(),
        tensors,
    })
}

fn falcon_h1_op(
    hp: &Hparams,
    name: &str,
    shape: &[usize],
    d_inner: usize,
    n_group: usize,
) -> ValueOp {
    let attn_in = hp.float(&["attention_in_multiplier"]).unwrap_or(1.0);
    let attn_out = hp.float(&["attention_out_multiplier"]).unwrap_or(1.0);
    let key_mult = hp.float(&["key_multiplier"]).unwrap_or(1.0);
    let ssm_in = hp.float(&["ssm_in_multiplier"]).unwrap_or(1.0);
    let ssm_out = hp.float(&["ssm_out_multiplier"]).unwrap_or(1.0);
    let mlp_mults = float_vec(hp, "mlp_multipliers", &[1.0, 1.0]);
    let ssm_mults = float_vec(hp, "ssm_multipliers", &[1.0, 1.0, 1.0, 1.0, 1.0]);
    let lm_mult = hp.float(&["lm_head_multiplier"]).unwrap_or(1.0);
    let emb_mult = hp.float(&["embedding_multiplier"]).unwrap_or(1.0);

    #[allow(clippy::cast_possible_truncation)]
    let scale_or_none = |s: f64| {
        if (s - 1.0).abs() < f64::EPSILON {
            ValueOp::None
        } else {
            ValueOp::Scale(s as f32)
        }
    };

    if name.contains("down_proj") {
        scale_or_none(mlp_mults[1])
    } else if name.contains("gate_proj") {
        scale_or_none(mlp_mults[0])
    } else if name.contains("k_proj") {
        scale_or_none(key_mult * attn_in)
    } else if name.contains("q_proj") || name.contains("v_proj") {
        scale_or_none(attn_in)
    } else if name.contains("o_proj") {
        scale_or_none(attn_out)
    } else if name.contains("out_proj") {
        scale_or_none(ssm_out)
    } else if name.contains("in_proj") {
        let d_state = hp
            .find_count(&["mamba_d_state", "state_size", "d_state"])
            .ok()
            .flatten()
            .unwrap_or(256);
        let group_state = n_group * d_state;
        let total_rows = shape.first().copied().unwrap_or(0);
        let prefix = 2 * d_inner + 2 * group_state;
        let dt_rows = total_rows.saturating_sub(prefix);
        #[allow(clippy::cast_possible_truncation)]
        let bands = vec![
            (d_inner, (ssm_in * ssm_mults[0]) as f32),
            (d_inner, (ssm_in * ssm_mults[1]) as f32),
            (group_state, (ssm_in * ssm_mults[2]) as f32),
            (group_state, (ssm_in * ssm_mults[3]) as f32),
            (dt_rows, (ssm_in * ssm_mults[4]) as f32),
        ];
        if bands.iter().all(|&(_, s)| (s - 1.0).abs() < f32::EPSILON) {
            ValueOp::None
        } else {
            ValueOp::ScaleRows(bands)
        }
    } else if name.contains("lm_head") {
        scale_or_none(lm_mult)
    } else if name.contains("embed_tokens") {
        scale_or_none(emb_mult)
    } else {
        ValueOp::None
    }
}

#[allow(clippy::too_many_lines)]
fn tensors(
    checkpoint: &Checkpoint,
    hp: &Hparams,
    family: SsmFamily,
    d_inner: usize,
    n_group: usize,
) -> Result<Vec<Emitted>> {
    let mut out = Vec::new();
    let mut pending: HashMap<usize, Vec<String>> = HashMap::new();
    let mut tok_embd_source: Option<String> = None;
    let jamba_experts = if matches!(family, SsmFamily::Jamba) {
        hp.find_count(&["num_local_experts", "num_experts"])?
    } else {
        None
    };
    let jamba_moe_offset = hp.find_count(&["expert_layer_offset"])?.unwrap_or(0);
    let jamba_moe_period = hp.find_count(&["expert_layer_period"])?.unwrap_or(1);

    for source in &checkpoint.order {
        if should_skip_tensor(source) || is_multimodal_tensor(source) {
            continue;
        }
        let mut name = source.clone();
        if matches!(family, SsmFamily::Mamba2 | SsmFamily::FalconH1) {
            if name.starts_with("model.backbone") || name.starts_with("model.lm_head") {
                name = name.strip_prefix("model.").unwrap_or(&name).to_string();
            }
            if let Some(stem) = name.strip_suffix(".dt_bias") {
                name = format!("{stem}.dt_proj.bias");
            }
        }
        if matches!(family, SsmFamily::Jamba) {
            name = name.replace(".moe.", ".feed_forward.");
        }

        let block_rest = name
            .strip_prefix("backbone.layers.")
            .or_else(|| name.strip_prefix("model.layers."));
        if let Some(rest) = block_rest {
            let (layer_str, suffix_raw) = rest
                .split_once('.')
                .context("an SSM block tensor with no name")?;
            let bid = layer_str.parse::<usize>()?;
            let mut suffix = suffix_raw.to_string();

            if matches!(family, SsmFamily::Jamba) {
                let is_moe = bid >= jamba_moe_offset
                    && (bid - jamba_moe_offset).is_multiple_of(jamba_moe_period);
                if !is_moe {
                    suffix = suffix.replace(".experts.0.", ".");
                }
                if suffix.starts_with("feed_forward.experts.") {
                    let experts = jamba_experts.context("Jamba expert without num_experts")?;
                    let held = pending.entry(bid).or_default();
                    held.push(source.clone());
                    if held.len() < experts * 3 {
                        continue;
                    }
                    let held = pending.remove(&bid).unwrap_or_default();
                    for (proj, gguf) in JAMBA_EXPERTS {
                        let parts = (0..experts)
                            .map(|e| {
                                let wanted_ff = format!(".feed_forward.experts.{e}.{proj}.weight");
                                let wanted_moe = format!(".moe.experts.{e}.{proj}.weight");
                                held.iter()
                                    .find(|n| n.ends_with(&wanted_ff) || n.ends_with(&wanted_moe))
                                    .cloned()
                                    .with_context(|| {
                                        format!("Jamba block {bid} has no expert {e} {proj}")
                                    })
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
            }

            let gguf =
                if matches!(family, SsmFamily::FalconH1) && suffix == "pre_ff_layernorm.weight" {
                    // llama.cpp's FFN_PRE_NORM pattern includes `.weight`, so Falcon-H1 GGUFs store `ffn_norm` bare.
                    "ffn_norm"
                } else {
                    BLOCK_TENSORS
                        .iter()
                        .find(|(from, _)| *from == suffix)
                        .map(|(_, to)| *to)
                        .with_context(|| {
                            format!("can not map SSM tensor `{source}` (suffix `{suffix}`)")
                        })?
                };

            let mut shape = checkpoint.shape(source)?.to_vec();
            if gguf.starts_with("ssm_conv1d.") {
                shape = squeeze_all_ones(&shape);
            } else if matches!(family, SsmFamily::Mamba2 | SsmFamily::FalconH1)
                && matches!(gguf, "ssm_a" | "ssm_d")
            {
                shape.push(1);
            } else if matches!(family, SsmFamily::Mamba2 | SsmFamily::FalconH1)
                && gguf == "ssm_norm.weight"
            {
                shape = vec![n_group, d_inner / n_group];
            }

            let op = if source.ends_with(".A_log") {
                ValueOp::NegExp
            } else if matches!(family, SsmFamily::FalconH1) {
                falcon_h1_op(hp, &name, &shape, d_inner, n_group)
            } else {
                ValueOp::None
            };
            let role = gguf.strip_suffix(".weight").unwrap_or_default();
            let role_f32 = F32_ROLES.contains(&role);
            out.push(Emitted {
                name: format!("blk.{bid}.{gguf}"),
                parts: vec![Part::plain(source)],
                concat_axis1: false,
                op,
                shape,
                role_f32,
            });
            continue;
        }

        let gguf = ROOT_TENSORS
            .iter()
            .find(|(from, _)| *from == name)
            .map(|(_, to)| *to)
            .with_context(|| {
                format!("can not map SSM root tensor `{source}` (normalized `{name}`)")
            })?;

        // Mamba omits output.weight when its bytes match token_embd.weight.
        if matches!(family, SsmFamily::Mamba) {
            if gguf == "token_embd.weight" {
                tok_embd_source = Some(source.clone());
            } else if gguf == "output.weight"
                && let Some(emb) = &tok_embd_source
                && checkpoint.shape(emb)? == checkpoint.shape(source)?
                && checkpoint.raw(emb)? == checkpoint.raw(source)?
            {
                continue;
            }
        }

        let shape = checkpoint.shape(source)?.to_vec();
        let op = if matches!(family, SsmFamily::FalconH1) {
            falcon_h1_op(hp, &name, &shape, d_inner, n_group)
        } else {
            ValueOp::None
        };
        out.push(Emitted {
            name: gguf.to_string(),
            parts: vec![Part::plain(source)],
            concat_axis1: false,
            op,
            shape,
            role_f32: false,
        });
    }

    if let Some((bid, held)) = pending.into_iter().next() {
        anyhow::bail!(
            "Jamba block {bid} holds {} unprocessed expert tensors",
            held.len()
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squeeze_all_ones_drops_unit_axes() {
        assert_eq!(squeeze_all_ones(&[64, 1, 4]), vec![64, 4]);
        assert_eq!(squeeze_all_ones(&[1, 1]), vec![1]);
    }

    #[test]
    fn falcon_h1_op_scales_attention_mlp_and_five_in_proj_bands() {
        let hp = Hparams::new(
            serde_json::json!({
                "attention_in_multiplier": 0.5,
                "key_multiplier": 2.0,
                "ssm_in_multiplier": 0.5,
                "ssm_multipliers": [2.0, 4.0, 6.0, 8.0, 10.0],
                "mlp_multipliers": [0.75, 1.25],
                "mamba_d_state": 4,
            }),
            NO_DEFAULTS,
        );
        // k_proj gets key_multiplier * attention_in_multiplier = 1.0 -> ValueOp::None
        assert_eq!(
            falcon_h1_op(&hp, "model.layers.0.self_attn.k_proj.weight", &[8, 8], 8, 2),
            ValueOp::None
        );
        assert_eq!(
            falcon_h1_op(&hp, "model.layers.0.self_attn.q_proj.weight", &[8, 8], 8, 2),
            ValueOp::Scale(0.5)
        );
        assert_eq!(
            falcon_h1_op(
                &hp,
                "model.layers.0.feed_forward.down_proj.weight",
                &[8, 8],
                8,
                2
            ),
            ValueOp::Scale(1.25)
        );
        // in_proj: d_inner=8, n_group*d_state=8, total_rows=36 -> dt_rows=4
        assert_eq!(
            falcon_h1_op(&hp, "model.layers.0.mamba.in_proj.weight", &[36, 8], 8, 2),
            ValueOp::ScaleRows(vec![(8, 1.0), (8, 2.0), (8, 3.0), (8, 4.0), (4, 5.0),])
        );
    }
}

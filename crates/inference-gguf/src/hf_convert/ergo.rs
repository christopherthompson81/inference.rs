//! HF-to-GGUF conversion for Ergo (`ErgoForCausalLM` -> `ergo`).

use std::collections::HashMap;

use anyhow::{Context, Result};

use super::metadata::{DefaultValue, Hparams, MetadataWriter};
use super::text::write_text_metadata;
use super::vocab;
use super::{Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, PartOp, ValueOp};

const ERGO_DEFAULTS: &[(&str, DefaultValue)] = &[];
const EXPERT_GATING_SIGMOID: usize = 2;

fn normalized_name(raw: &str) -> String {
    if let Some(stem) = raw.strip_suffix(".scale") {
        format!("{stem}.weight")
    } else if raw.ends_with(".weight") || raw.ends_with(".bias") {
        raw.to_string()
    } else if raw.ends_with("_bias") {
        format!("{raw}.bias")
    } else {
        format!("{raw}.weight")
    }
}

fn softplus_f32(w: f32) -> f32 {
    w.max(0.0) + (-w.abs()).exp().ln_1p()
}

pub(super) fn convert(
    checkpoint: &Checkpoint,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let mut config = checkpoint.config.clone();
    if let Some(obj) = config.as_object_mut() {
        if let Some(swa_rope) = obj
            .get("rope_parameters")
            .and_then(|v| v.get("sliding_attention"))
            .cloned()
        {
            obj.insert("rope_parameters".to_string(), swa_rope);
        }
        if let Some(dense) = obj.get("first_dense_intermediate_size").cloned() {
            obj.insert("intermediate_size".to_string(), dense);
        }
    }

    let hp = Hparams::new(config, ERGO_DEFAULTS);
    let block_count = hp.count("num_hidden_layers")?;
    let arch = "ergo";
    let key = |name: &str| format!("{arch}.{name}");

    let mut w = MetadataWriter::default();
    write_text_metadata(arch, &checkpoint.dir, &hp, block_count, outtype, &mut w)?;

    w.u32(
        key("feed_forward_length"),
        hp.find_count(&["first_dense_intermediate_size", "intermediate_size"])?
            .context("Ergo config requires first_dense_intermediate_size")?,
    )?;
    w.u32(
        key("leading_dense_block_count"),
        hp.find_count(&["num_dense_blocks", "leading_dense_block_count"])?
            .unwrap_or(0),
    )?;
    w.u32(
        key("expert_feed_forward_length"),
        hp.count("moe_intermediate_size")?,
    )?;
    w.u32(
        key("expert_shared_feed_forward_length"),
        hp.find_count(&[
            "shared_expert_intermediate_size",
            "shared_intermediate_size",
        ])?
        .context("Ergo config requires shared_expert_intermediate_size")?,
    )?;
    w.u32(key("expert_shared_count"), 1)?;
    w.u32(key("expert_gating_func"), EXPERT_GATING_SIGMOID)?;
    w.bool(key("expert_weights_norm"), true);
    w.f32(
        key("expert_weights_scale"),
        hp.float(&["moe_routed_scaling_factor"]).unwrap_or(1.0),
    );

    let every_n = hp
        .find_count(&["global_attention_every_n_layers"])?
        .unwrap_or(4)
        .max(1);
    if let Some(window) = hp.find_count(&["sliding_window", "local_attention_window"])? {
        w.u32(key("attention.sliding_window"), window)?;
    }
    let pattern: Vec<bool> = (0..block_count)
        .map(|il| !(il + 1usize).is_multiple_of(every_n))
        .collect();
    w.bool_array(key("attention.sliding_window_pattern"), &pattern);

    let vocab_size = hp.count("vocab_size")?;
    vocab::write_auto_vocab(
        &checkpoint.dir,
        Some(vocab_size),
        options.tokenizer_pre.as_deref(),
        &mut w,
    )?;

    let mut out = Vec::new();
    type GateParts = HashMap<(usize, &'static str), (Option<String>, Option<String>)>;
    let mut gate_parts: GateParts = HashMap::new();

    for source in &checkpoint.order {
        let norm = normalized_name(source);
        let root_mapped = match norm.as_str() {
            "tok_embeddings.weight" | "embed_tokens.weight" | "model.embed_tokens.weight" => {
                Some(("token_embd.weight", false))
            }
            "norm.weight" | "model.norm.weight" => Some(("output_norm.weight", true)),
            "output.weight" | "lm_head.weight" => Some(("output.weight", false)),
            _ => None,
        };
        if let Some((gguf_name, role_f32)) = root_mapped {
            out.push(Emitted {
                name: gguf_name.to_string(),
                parts: vec![Part::plain(source)],
                concat_axis1: false,
                op: ValueOp::None,
                shape: checkpoint.shape(source)?.to_vec(),
                role_f32,
            });
            continue;
        }

        let rest = norm
            .strip_prefix("model.layers.")
            .or_else(|| norm.strip_prefix("layers."))
            .with_context(|| format!("Ergo: unexpected tensor `{source}`"))?;
        let (bid_str, suffix) = rest
            .split_once('.')
            .with_context(|| format!("Ergo: malformed layer tensor `{source}`"))?;
        let bid: usize = bid_str.parse()?;

        if let Some((branch, is_resid)) = match suffix {
            "post_attention_norm.weight" => Some(("attention", false)),
            "post_attention_residual.weight" => Some(("attention", true)),
            "post_ffn_norm.weight" => Some(("ffn", false)),
            "post_ffn_residual.weight" => Some(("ffn", true)),
            _ => None,
        } {
            let entry = gate_parts.entry((bid, branch)).or_insert((None, None));
            if is_resid {
                entry.1 = Some(source.clone());
            } else {
                entry.0 = Some(source.clone());
            }
            if let (Some(norm_src), Some(resid_src)) = (entry.0.clone(), entry.1.clone()) {
                gate_parts.remove(&(bid, branch));
                let norm_vals = checkpoint.read_f32(&norm_src)?;
                let resid_vals = checkpoint.read_f32(&resid_src)?;
                let mut merged_norm = Vec::with_capacity(norm_vals.len());
                let mut resid_scale = Vec::with_capacity(resid_vals.len());
                for (&n, &w_val) in norm_vals.iter().zip(&resid_vals) {
                    let s = 1.0 / (1.0 + (-w_val).exp());
                    let r = (1.0 + s).sqrt() * (-0.5 * softplus_f32(w_val)).exp();
                    merged_norm.push(n * s);
                    resid_scale.push(r);
                }
                let shape = vec![norm_vals.len()];
                let (norm_name, resid_name) = if branch == "attention" {
                    (
                        format!("blk.{bid}.post_attention_norm.weight"),
                        format!("blk.{bid}.attn_resid_scale.weight"),
                    )
                } else {
                    (
                        format!("blk.{bid}.post_ffw_norm.weight"),
                        format!("blk.{bid}.ffn_resid_scale.weight"),
                    )
                };
                out.push(Emitted {
                    name: norm_name,
                    parts: Vec::new(),
                    concat_axis1: false,
                    op: ValueOp::Generated(merged_norm),
                    shape: shape.clone(),
                    role_f32: true,
                });
                out.push(Emitted {
                    name: resid_name,
                    parts: Vec::new(),
                    concat_axis1: false,
                    op: ValueOp::Generated(resid_scale),
                    shape,
                    role_f32: true,
                });
            }
            continue;
        }

        let (gguf_suffix, transpose) = match suffix {
            "attention_norm.weight" => ("attn_norm.weight", false),
            "attention.wqkv.weight" => ("attn_qkv.weight", false),
            "attention.wo.weight" => ("attn_output.weight", false),
            "attention.q_norm.weight" => ("attn_q_norm.weight", false),
            "attention.k_norm.weight" => ("attn_k_norm.weight", false),
            "ffn_norm.weight" => ("ffn_norm.weight", false),
            "feed_forward.up.weight" | "feed_forward.w_up.weight" => ("ffn_up.weight", false),
            "feed_forward.down.weight" | "feed_forward.w_down.weight" => ("ffn_down.weight", false),
            "feed_forward.gate_kernel.weight" => ("ffn_gate_inp.weight", true),
            "feed_forward.router_bias.bias" => ("exp_probs_b.bias", false),
            "feed_forward.up_proj.weight" => ("ffn_up_exps.weight", true),
            "feed_forward.down_proj.weight" => ("ffn_down_exps.weight", true),
            "feed_forward.expert_output_norm.weight" => ("ffn_post_exp_norm.weight", false),
            "feed_forward.shared_up_proj.weight" => ("ffn_up_shexp.weight", true),
            "feed_forward.shared_down_proj.weight" => ("ffn_down_shexp.weight", true),
            "feed_forward.shared_expert_output_norm.weight" => {
                ("ffn_post_shexp_norm.weight", false)
            }
            other => {
                anyhow::bail!("Ergo: unmapped tensor `{source}` (normalized suffix `{other}`)")
            }
        };

        let mut shape = checkpoint.shape(source)?.to_vec();
        let part = if transpose {
            let n = shape.len();
            if n >= 2 {
                shape.swap(n - 2, n - 1);
            }
            Part::with_op(source, PartOp::TransposeLast2)
        } else {
            Part::plain(source)
        };
        let role_f32 = matches!(
            gguf_suffix,
            "attn_norm.weight"
                | "attn_q_norm.weight"
                | "attn_k_norm.weight"
                | "ffn_norm.weight"
                | "exp_probs_b.bias"
                | "ffn_post_exp_norm.weight"
                | "ffn_post_shexp_norm.weight"
        );
        out.push(Emitted {
            name: format!("blk.{bid}.{gguf_suffix}"),
            parts: vec![part],
            concat_axis1: false,
            op: ValueOp::None,
            shape,
            role_f32,
        });
    }

    if !gate_parts.is_empty() {
        anyhow::bail!("Ergo: unpaired residual gate tensors: {gate_parts:?}");
    }

    Ok(Converted {
        metadata: w.into_entries(),
        tensors: out,
    })
}

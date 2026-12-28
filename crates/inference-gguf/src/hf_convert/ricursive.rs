//! HF-to-GGUF conversion for Ripple (`RicursiveForCausalLM` -> `ricursive`).

use anyhow::{Context, Result, bail};

use super::metadata::{DefaultValue, Hparams, MetadataWriter};
use super::text::write_text_metadata;
use super::vocab;
use super::{Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, ValueOp};

const RICURSIVE_DEFAULTS: &[(&str, DefaultValue)] = &[];
const QUANTIZATION_VERSION: usize = 2;

pub(super) fn convert(
    checkpoint: &Checkpoint,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let hp = Hparams::new(checkpoint.config.clone(), RICURSIVE_DEFAULTS);
    let block_count = hp.count("num_hidden_layers")?;
    let head_dim = hp
        .find_count(&["head_dim"])?
        .unwrap_or(hp.count("hidden_size")? / hp.count("num_attention_heads")?);
    let sliding_window = hp
        .find_count(&["sliding_window"])?
        .filter(|&w| w > 0)
        .context("Ricursive config requires sliding_window > 0")?;
    let is_swa: Vec<bool> = match hp.get("layer_types") {
        Some(serde_json::Value::Array(arr)) => {
            if arr.len() != block_count {
                bail!(
                    "Ricursive: layer_types has {} entries, expected {block_count}",
                    arr.len()
                );
            }
            arr.iter()
                .map(|v| match v.as_str() {
                    Some("sliding_attention") => Ok(true),
                    Some("full_attention") => Ok(false),
                    other => bail!("Ricursive: unsupported layer_type {other:?}"),
                })
                .collect::<Result<Vec<_>>>()?
        }
        None | Some(serde_json::Value::Null) => (0..block_count).map(|i| i % 5 != 4).collect(),
        Some(other) => bail!("Ricursive: invalid layer_types {other}"),
    };
    if !is_swa.iter().any(|&s| s) {
        bail!("Ricursive: no sliding_attention layer");
    }

    let use_valres = hp
        .get("use_valres")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let use_gate = hp
        .get("use_gated_attention")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let arch = "ricursive";
    let key = |name: &str| format!("{arch}.{name}");

    let mut w = MetadataWriter::default();
    write_text_metadata(arch, &checkpoint.dir, &hp, block_count, outtype, &mut w)?;
    w.u32(key("vocab_size"), hp.count("vocab_size")?)?;
    w.u32(key("rope.dimension_count"), head_dim)?;
    w.u32(key("attention.sliding_window"), sliding_window)?;
    w.bool_array(key("attention.sliding_window_pattern"), &is_swa);
    w.bool_array(key("attention.rope_pattern"), &is_swa);
    if let Some(scale) = hp.float(&["embed_scale"]) {
        if scale == 0.0 {
            bail!("Ricursive: unsupported embed_scale 0");
        }
        w.f32(key("embedding_scale"), scale);
    }
    if let Some(clamp) = hp.float(&["ffn_clamp_threshold"]) {
        if clamp < 0.0 || !clamp.is_finite() {
            bail!("Ricursive: unsupported ffn_clamp_threshold {clamp}");
        }
        #[allow(clippy::cast_possible_truncation)]
        w.f32_array(key("swiglu_clamp"), &vec![clamp as f32; block_count]);
    }
    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;
    vocab::write_auto_vocab(
        &checkpoint.dir,
        Some(hp.count("vocab_size")?),
        options.tokenizer_pre.as_deref(),
        &mut w,
    )?;

    let mut tensors = Vec::new();
    for source in &checkpoint.order {
        let shape = checkpoint.shape(source)?.to_vec();
        let (target, role_f32) = match source.as_str() {
            "model.embed_tokens.weight" => ("token_embd.weight".to_string(), false),
            "model.norm.weight" => ("output_norm.weight".to_string(), true),
            "lm_head.weight" => ("output.weight".to_string(), false),
            _ => {
                let Some(rest) = source.strip_prefix("model.layers.") else {
                    bail!("Ricursive: unexpected tensor {source}");
                };
                let (bid_str, suffix) = rest
                    .split_once('.')
                    .with_context(|| format!("Ricursive: malformed layer tensor {source}"))?;
                let bid: usize = bid_str.parse()?;
                if suffix == "self_attn.value_res_lambda" {
                    if !use_valres {
                        continue;
                    }
                    (format!("blk.{bid}.attn_vres_lambda.weight"), true)
                } else if suffix == "self_attn.g_proj.weight" {
                    if !use_gate {
                        continue;
                    }
                    (format!("blk.{bid}.attn_gate.weight"), false)
                } else {
                    let (role, is_f32) = match suffix {
                        "input_layernorm.weight" => ("attn_norm.weight", true),
                        "post_attention_layernorm.weight" => ("post_attention_norm.weight", true),
                        "pre_feedforward_layernorm.weight" => ("ffn_norm.weight", true),
                        "post_feedforward_layernorm.weight" => ("post_ffw_norm.weight", true),
                        "self_attn.q_proj.weight" => ("attn_q.weight", false),
                        "self_attn.k_proj.weight" => ("attn_k.weight", false),
                        "self_attn.v_proj.weight" => ("attn_v.weight", false),
                        "self_attn.o_proj.weight" => ("attn_output.weight", false),
                        "self_attn.q_norm.weight" => ("attn_q_norm.weight", true),
                        "self_attn.k_norm.weight" => ("attn_k_norm.weight", true),
                        "mlp.gate_proj.weight" => ("ffn_gate.weight", false),
                        "mlp.up_proj.weight" => ("ffn_up.weight", false),
                        "mlp.down_proj.weight" => ("ffn_down.weight", false),
                        other => bail!("Ricursive: unexpected layer tensor {other}"),
                    };
                    (format!("blk.{bid}.{role}"), is_f32)
                }
            }
        };
        let shape = if target.ends_with(".attn_vres_lambda.weight") && shape.is_empty() {
            vec![1]
        } else {
            shape
        };
        tensors.push(Emitted {
            name: target,
            parts: vec![Part::plain(source.clone())],
            concat_axis1: false,
            op: ValueOp::None,
            shape,
            role_f32,
        });
    }

    Ok(Converted {
        tensors,
        metadata: w.into_entries(),
    })
}

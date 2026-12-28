//! HF-to-GGUF conversion for ZAYA1 (`ZayaForCausalLM` -> `zaya1`).

use std::collections::HashMap;

use anyhow::{Context, Result, bail};

use super::metadata::{DefaultValue, Hparams, MetadataWriter};
use super::text::write_text_metadata;
use super::vocab;
use super::{Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, PartOp, ValueOp};

const ZAYA1_DEFAULTS: &[(&str, DefaultValue)] = &[];
const QUANTIZATION_VERSION: usize = 2;

const V_PARTS: [&str; 2] = [
    "self_attn.qkv_proj.v_proj_current.weight",
    "self_attn.qkv_proj.v_proj_delayed.weight",
];

const RES_PARTS: [&str; 4] = [
    "hidden_states_scale",
    "hidden_states_bias",
    "residual_scale",
    "residual_bias",
];

pub(super) fn convert(
    checkpoint: &Checkpoint,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let mut config = checkpoint.config.clone();
    if let Some(obj) = config.as_object_mut()
        && let Some(hybrid_rope) = obj
            .get("rope_parameters")
            .and_then(|v| v.get("hybrid"))
            .cloned()
    {
        obj.insert("rope_parameters".to_string(), hybrid_rope);
    }

    let hp = Hparams::new(config, ZAYA1_DEFAULTS);
    let block_count = hp.count("num_hidden_layers")?;
    let num_heads = hp.count("num_attention_heads")?;
    let num_kv_heads = hp.count("num_key_value_heads")?;
    let head_dim = hp
        .find_count(&["head_dim"])?
        .unwrap_or(hp.count("hidden_size")? / num_heads);
    let partial_rotary_factor = hp
        .get("rope_parameters")
        .and_then(|v| v.get("partial_rotary_factor").and_then(|f| f.as_f64()))
        .or_else(|| hp.float(&["partial_rotary_factor"]))
        .unwrap_or(1.0);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    let rot_dim = (head_dim as f64 * partial_rotary_factor).round() as usize;
    let cca_time0 = hp.find_count(&["cca_time0"])?.unwrap_or(2);
    let router_hidden_size = hp
        .find_count(&["router_hidden_size"])?
        .context("ZAYA1 config requires router_hidden_size")?;
    let moe_inter = hp
        .find_count(&["moe_intermediate_size", "intermediate_size"])?
        .context("ZAYA1 config requires moe_intermediate_size")?;

    let arch = "zaya1";
    let key = |name: &str| format!("{arch}.{name}");

    let mut w = MetadataWriter::default();
    write_text_metadata(arch, &checkpoint.dir, &hp, block_count, outtype, &mut w)?;
    w.u32(key("rope.dimension_count"), rot_dim)?;
    w.u32(key("expert_feed_forward_length"), moe_inter)?;
    w.u32(key("ssm.conv_kernel"), cca_time0)?;
    w.u32(key("router_hidden_size"), router_hidden_size)?;
    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;
    vocab::write_auto_vocab(
        &checkpoint.dir,
        Some(hp.count("vocab_size")?),
        options.tokenizer_pre.as_deref(),
        &mut w,
    )?;

    let n_group = num_heads + num_kv_heads;
    let mut pending_v: HashMap<usize, [Option<String>; 2]> = HashMap::new();
    let mut pending_res: HashMap<(usize, &'static str), [Option<String>; 4]> = HashMap::new();
    let mut tensors = Vec::new();

    for source in &checkpoint.order {
        if source.starts_with("diffusion_output_layer.")
            || source.starts_with("diffusion_markov_head.")
        {
            continue;
        }
        let shape = checkpoint.shape(source)?.to_vec();
        match source.as_str() {
            "model.embed_tokens.weight" => {
                tensors.push(Emitted {
                    name: "token_embd.weight".to_string(),
                    parts: vec![Part::plain(source.clone())],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape,
                    role_f32: false,
                });
                continue;
            }
            "model.input_hidden_states_scale" => {
                tensors.push(Emitted {
                    name: "res_scale_in.weight".to_string(),
                    parts: vec![Part::plain(source.clone())],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape,
                    role_f32: true,
                });
                continue;
            }
            "model.input_hidden_states_bias" => {
                tensors.push(Emitted {
                    name: "res_scale_in.bias".to_string(),
                    parts: vec![Part::plain(source.clone())],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape,
                    role_f32: true,
                });
                continue;
            }
            "model.norm.weight" => {
                tensors.push(Emitted {
                    name: "output_norm.weight".to_string(),
                    parts: vec![Part::plain(source.clone())],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape,
                    role_f32: true,
                });
                continue;
            }
            "lm_head.weight" => {
                tensors.push(Emitted {
                    name: "output.weight".to_string(),
                    parts: vec![Part::plain(source.clone())],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape,
                    role_f32: false,
                });
                continue;
            }
            _ => {}
        }

        let Some(rest) = source.strip_prefix("model.layers.") else {
            bail!("ZAYA1: unexpected tensor {source}");
        };
        let (bid_str, suffix) = rest
            .split_once('.')
            .with_context(|| format!("ZAYA1: malformed layer tensor {source}"))?;
        let bid: usize = bid_str.parse()?;

        if let Some(v_idx) = V_PARTS.iter().position(|&p| p == suffix) {
            let entry = pending_v.entry(bid).or_insert([None, None]);
            entry[v_idx] = Some(source.clone());
            if entry.iter().all(Option::is_some) {
                let [v_cur, v_del] = pending_v.remove(&bid).unwrap();
                let v_cur = v_cur.unwrap();
                let v_del = v_del.unwrap();
                let s0 = checkpoint.shape(&v_cur)?;
                let mut combined_shape = s0.to_vec();
                combined_shape[0] *= 2;
                tensors.push(Emitted {
                    name: format!("blk.{bid}.attn_v.weight"),
                    parts: vec![Part::plain(v_cur), Part::plain(v_del)],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: combined_shape,
                    role_f32: false,
                });
            }
            continue;
        }

        let mut handled_res = false;
        for (prefix, hs_role, res_role) in [
            (
                "post_attention_residual_scale.",
                "attn_res_scale_hs",
                "attn_resid_scale",
            ),
            (
                "post_mlp_residual_scale.",
                "ffn_res_scale_hs",
                "ffn_resid_scale",
            ),
        ] {
            if let Some(part_name) = suffix.strip_prefix(prefix)
                && let Some(p_idx) = RES_PARTS.iter().position(|&p| p == part_name)
            {
                let entry = pending_res
                    .entry((bid, prefix))
                    .or_insert([None, None, None, None]);
                entry[p_idx] = Some(source.clone());
                if entry.iter().all(Option::is_some) {
                    let [s_hs_n, b_hs_n, s_res_n, b_res_n] =
                        pending_res.remove(&(bid, prefix)).unwrap();
                    let s_hs_n = s_hs_n.unwrap();
                    let b_hs_n = b_hs_n.unwrap();
                    let s_res_n = s_res_n.unwrap();
                    let b_res_n = b_res_n.unwrap();
                    let s_hs = checkpoint.read_f32(&s_hs_n)?;
                    let b_hs = checkpoint.read_f32(&b_hs_n)?;
                    let s_res = checkpoint.read_f32(&s_res_n)?;
                    let b_res = checkpoint.read_f32(&b_res_n)?;
                    let folded_b: Vec<f32> = s_hs
                        .iter()
                        .zip(&b_hs)
                        .zip(s_res.iter().zip(&b_res))
                        .map(|((sh, bh), (sr, br))| bh * sh + br * sr)
                        .collect();
                    let dim = s_hs.len();
                    tensors.push(Emitted {
                        name: format!("blk.{bid}.{hs_role}.weight"),
                        parts: vec![Part::plain(s_hs_n)],
                        concat_axis1: false,
                        op: ValueOp::None,
                        shape: vec![dim],
                        role_f32: true,
                    });
                    tensors.push(Emitted {
                        name: format!("blk.{bid}.{res_role}.weight"),
                        parts: vec![Part::plain(s_res_n)],
                        concat_axis1: false,
                        op: ValueOp::None,
                        shape: vec![dim],
                        role_f32: true,
                    });
                    tensors.push(Emitted {
                        name: format!("blk.{bid}.{res_role}.bias"),
                        parts: Vec::new(),
                        concat_axis1: false,
                        op: ValueOp::Generated(folded_b),
                        shape: vec![dim],
                        role_f32: true,
                    });
                }
                handled_res = true;
                break;
            }
        }
        if handled_res {
            continue;
        }

        if suffix == "self_attn.qkv_proj.conv_qk_depthwise.weight" {
            let new_shape = if shape.len() == 3 {
                vec![shape[0], shape[2]]
            } else {
                shape
            };
            tensors.push(Emitted {
                name: format!("blk.{bid}.ssm_conv1d.weight"),
                parts: vec![Part::plain(source.clone())],
                concat_axis1: false,
                op: ValueOp::None,
                shape: new_shape,
                role_f32: true,
            });
            continue;
        }

        if suffix == "self_attn.qkv_proj.conv_qk_grouped.weight" {
            // HF: `[n_group * head_dim, head_dim, 2]` -> GGUF: `[2, n_group, head_dim, head_dim]`
            let vals = checkpoint.read_f32(source)?;
            let mut permuted = vec![0.0f32; vals.len()];
            for g in 0..n_group {
                for o in 0..head_dim {
                    for i in 0..head_dim {
                        for k in 0..cca_time0 {
                            let src_idx = (((g * head_dim + o) * head_dim) + i) * cca_time0 + k;
                            let dst_idx = (((k * n_group + g) * head_dim) + o) * head_dim + i;
                            permuted[dst_idx] = vals[src_idx];
                        }
                    }
                }
            }
            tensors.push(Emitted {
                name: format!("blk.{bid}.cca_conv_grp.weight"),
                parts: Vec::new(),
                concat_axis1: false,
                op: ValueOp::Generated(permuted),
                shape: vec![cca_time0, n_group, head_dim, head_dim],
                role_f32: true,
            });
            continue;
        }

        let (role, is_f32) = match suffix {
            "input_layernorm.weight" => ("attn_norm.weight", true),
            "self_attn.qkv_proj.q_proj.weight" => ("attn_q.weight", false),
            "self_attn.qkv_proj.k_proj.weight" => ("attn_k.weight", false),
            "self_attn.qkv_proj.conv_qk_depthwise.bias" => ("ssm_conv1d.bias", true),
            "self_attn.qkv_proj.conv_qk_grouped.bias" => ("cca_conv_grp.bias", true),
            "self_attn.qk_norm.temp" => ("cca_temp.weight", true),
            "self_attn.o_proj.weight" => ("attn_output.weight", false),
            "post_attention_layernorm.weight" => ("ffn_norm.weight", true),
            "mlp.gate.down_proj.weight" => ("ffn_gate_inp.weight", true),
            "mlp.gate.down_proj.bias" => ("ffn_gate_inp.bias", true),
            "mlp.gate.router_states_scale" => ("ffn_router_eda.weight", true),
            "mlp.gate.router_mlp.norm.weight" => ("ffn_router_norm.weight", true),
            "mlp.gate.router_mlp.fc1.weight" => ("ffn_router_fc1.weight", true),
            "mlp.gate.router_mlp.fc1.bias" => ("ffn_router_fc1.bias", true),
            "mlp.gate.router_mlp.fc2.weight" => ("ffn_router_fc2.weight", true),
            "mlp.gate.router_mlp.fc2.bias" => ("ffn_router_fc2.bias", true),
            "mlp.gate.router_mlp.out_proj.weight" => ("ffn_router_out.weight", true),
            "mlp.gate.balancing_biases" => ("ffn_exp_probs_b.bias", true),
            "mlp.experts.gate_up_proj" => ("ffn_gate_up_exps.weight", false),
            "mlp.experts.down_proj" => ("ffn_down_exps.weight", false),
            other => bail!("ZAYA1: unexpected layer tensor {other}"),
        };
        let _ = PartOp::None;
        tensors.push(Emitted {
            name: format!("blk.{bid}.{role}"),
            parts: vec![Part::plain(source.clone())],
            concat_axis1: false,
            op: ValueOp::None,
            shape,
            role_f32: is_f32,
        });
    }

    Ok(Converted {
        tensors,
        metadata: w.into_entries(),
    })
}

//! HF-to-GGUF conversion for Mistral Large 4 (`MistralLarge4ForConditionalGeneration` -> `mistral-large4`).

use std::collections::HashMap;

use anyhow::{Context, Result};
use serde_json::Value as Json;

use super::metadata::{DefaultValue, Hparams, MetadataWriter, count};
use super::text::{flatten_text_config, is_multimodal_tensor, write_text_metadata};
use super::{Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, ValueOp, vocab};

const MISTRAL_LARGE4_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("rms_norm_eps", DefaultValue::Float(1e-5)),
    ("first_k_dense_replace", DefaultValue::Count(0)),
    ("n_shared_experts", DefaultValue::Count(1)),
    ("routed_scaling_factor", DefaultValue::Float(1.0)),
];

const EXPERT_GATING_SOFTMAX: usize = 1;

fn expand_pattern(pattern: &str, n_layers: usize) -> Vec<String> {
    let parts: Vec<&str> = pattern.split(',').map(str::trim).collect();
    (0..n_layers)
        .map(|i| parts[i % parts.len()].to_string())
        .collect()
}

pub(super) fn convert(
    checkpoint: &Checkpoint,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let mut config = flatten_text_config(&checkpoint.config);
    if let Json::Object(map) = &mut config {
        map.insert("num_key_value_heads".to_string(), Json::from(1));
        map.entry("norm_topk_prob".to_string())
            .or_insert_with(|| Json::from(true));
    }
    let hp = Hparams::new(config, MISTRAL_LARGE4_DEFAULTS);
    let block_count = hp.count("num_hidden_layers")?;
    let n_head = hp.count("num_attention_heads")?;
    let kv_lora = hp.count("kv_lora_rank")?;
    let qk_nope = hp.count("qk_nope_head_dim")?;
    let qk_rope = hp.count("qk_rope_head_dim")?;
    let v_head = hp.count("v_head_dim")?;
    let arch = "mistral-large4";
    let key = |name: &str| format!("{arch}.{name}");

    let dsa = hp
        .get("dsa")
        .context("Mistral Large 4 config requires `dsa`")?;
    let dsa_heads = dsa
        .get("n_heads")
        .and_then(count)
        .context("dsa.n_heads missing")?;
    let dsa_head_dim = dsa
        .get("head_dim")
        .and_then(count)
        .context("dsa.head_dim missing")?;
    let dsa_topk = dsa
        .get("topk")
        .and_then(count)
        .context("dsa.topk missing")?;
    let dsa_norm_eps = dsa.get("norm_eps").and_then(Json::as_f64).unwrap_or(1e-6);

    let rope_pattern: Vec<bool> = match hp.get("rope_pattern").and_then(|v| v.as_array().cloned()) {
        Some(arr) if arr.len() == block_count => {
            arr.iter().map(|v| v.as_bool().unwrap_or(true)).collect()
        }
        _ => {
            let pat = hp
                .get("nope")
                .and_then(|v| v.as_str().map(str::to_string))
                .unwrap_or_else(|| "rope".to_string());
            expand_pattern(&pat, block_count)
                .into_iter()
                .map(|v| v == "rope")
                .collect()
        }
    };
    let indexer_full: Vec<bool> = match hp.get("indexer_types").and_then(|v| v.as_array().cloned())
    {
        Some(arr) if arr.len() == block_count => {
            arr.iter().map(|v| v.as_bool().unwrap_or(true)).collect()
        }
        _ => {
            let pat = dsa.get("sharing").and_then(Json::as_str).unwrap_or("full");
            expand_pattern(pat, block_count)
                .into_iter()
                .map(|v| v == "full")
                .collect()
        }
    };
    let kv_source_map: Vec<usize> =
        match hp.get("kv_source_map").and_then(|v| v.as_array().cloned()) {
            Some(arr) if arr.len() == block_count => arr
                .iter()
                .map(|v| v.as_u64().unwrap_or(0) as usize)
                .collect(),
            _ => match hp.get("kv_sharing").and_then(|k| {
                k.get("source_layers_str")
                    .and_then(Json::as_str)
                    .map(str::to_string)
            }) {
                Some(s) => s
                    .split(',')
                    .filter_map(|v| v.trim().parse::<usize>().ok())
                    .collect(),
                None => (0..block_count).collect(),
            },
        };
    anyhow::ensure!(
        kv_source_map.len() == block_count,
        "kv_source_map length mismatch"
    );

    let mut w = MetadataWriter::default();
    write_text_metadata(arch, &checkpoint.dir, &hp, block_count, outtype, &mut w)?;

    w.u32(key("feed_forward_length"), hp.count("intermediate_size")?)?;
    w.u32(
        key("leading_dense_block_count"),
        hp.find_count(&["first_k_dense_replace"])?.unwrap_or(0),
    )?;
    w.u32(
        key("expert_feed_forward_length"),
        hp.count("moe_intermediate_size")?,
    )?;
    if let Some(n_exp) = hp.find_count(&["n_routed_experts", "num_local_experts"])? {
        w.u32(key("expert_count"), n_exp)?;
    }
    if let Some(k) = hp.find_count(&["num_experts_per_tok"])? {
        w.u32(key("expert_used_count"), k)?;
    }
    w.u32(
        key("expert_shared_count"),
        hp.find_count(&["n_shared_experts"])?.unwrap_or(1),
    )?;
    w.u32(key("expert_gating_func"), EXPERT_GATING_SOFTMAX)?;
    w.bool(
        key("expert_weights_norm"),
        hp.get("norm_topk_prob")
            .and_then(|v| v.as_bool())
            .unwrap_or(true),
    );
    w.f32(
        key("expert_weights_scale"),
        hp.float(&["routed_scaling_factor"]).unwrap_or(1.0),
    );

    w.u32(key("attention.kv_lora_rank"), kv_lora)?;
    w.u32(key("attention.key_length_mla"), qk_nope + qk_rope)?;
    w.u32(key("attention.value_length_mla"), v_head)?;
    w.u32(key("attention.key_length"), kv_lora + qk_rope)?;
    w.u32(key("attention.value_length"), kv_lora)?;
    w.u32(key("rope.dimension_count"), qk_rope)?;
    w.f32(key("attention.layer_norm_epsilon"), dsa_norm_eps);

    w.u32(key("attention.indexer.head_count"), dsa_heads)?;
    w.u32(key("attention.indexer.key_length"), dsa_head_dim)?;
    w.u32(key("attention.indexer.top_k"), dsa_topk)?;
    w.bool_array(key("attention.indexer.types"), &indexer_full);
    w.bool_array(key("attention.rope_pattern"), &rope_pattern);
    w.i32_array(key("attention.kv_source_map"), &kv_source_map)?;

    if let Some(cap) = hp.float(&["softmax_tanh_gating", "final_logit_softcapping"]) {
        w.f32(key("final_logit_softcapping"), cap);
    }

    let vocab_size = hp.count("vocab_size")?;
    vocab::write_auto_vocab(
        &checkpoint.dir,
        Some(vocab_size),
        options.tokenizer_pre.as_deref(),
        &mut w,
    )?;

    let n_experts = hp
        .find_count(&["n_routed_experts", "num_local_experts"])?
        .unwrap_or(0);
    let mut out = Vec::new();
    let mut pending_experts: HashMap<(usize, &'static str), Vec<Option<String>>> = HashMap::new();

    for source in &checkpoint.order {
        if is_multimodal_tensor(source) || source.starts_with("mtp_") {
            continue;
        }
        let mut name = source
            .replace("model.language_model.", "model.")
            .replace("language_model.model.", "model.");
        if let Some(rest) = name.strip_prefix("language_model.") {
            name = if rest.starts_with("lm_head.") {
                rest.to_string()
            } else {
                format!("model.{rest}")
            };
        }

        if name == "lerope.alpha" || name == "model.lerope.alpha" {
            let alpha = checkpoint.read_f32(source)?;
            let freqs: Vec<f32> = alpha.into_iter().map(|a| (-a).exp()).collect();
            let len = freqs.len();
            out.push(Emitted {
                name: "rope_freqs.weight".to_string(),
                parts: Vec::new(),
                concat_axis1: false,
                op: ValueOp::Generated(freqs),
                shape: vec![len],
                role_f32: true,
            });
            continue;
        }

        let root_mapped = match name.as_str() {
            "tok_embeddings.weight" | "model.embed_tokens.weight" => {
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

        let rest = name
            .strip_prefix("model.layers.")
            .or_else(|| name.strip_prefix("layers."))
            .with_context(|| format!("MistralLarge4: unexpected tensor `{source}`"))?;
        let (bid_str, suffix) = rest
            .split_once('.')
            .with_context(|| format!("MistralLarge4: malformed layer tensor `{source}`"))?;
        let bid: usize = bid_str.parse()?;

        // Per-layer NoPE-aware split of wkv_b.weight / kv_b_proj.weight into attn_k_b + attn_v_b.
        if matches!(
            suffix,
            "attention.wkv_b.weight" | "self_attn.kv_b_proj.weight"
        ) {
            let qk_nope_l = if rope_pattern[bid] {
                qk_nope
            } else {
                qk_nope + qk_rope
            };
            let vals = checkpoint.read_f32(source)?;
            let expected = n_head * (qk_nope_l + v_head) * kv_lora;
            anyhow::ensure!(
                vals.len() == expected,
                "MistralLarge4 blk.{bid} wkv_b len {} != {expected}",
                vals.len()
            );
            let mut k_b = Vec::with_capacity(n_head * kv_lora * qk_nope_l);
            let mut v_b = Vec::with_capacity(n_head * v_head * kv_lora);
            let head_stride = (qk_nope_l + v_head) * kv_lora;
            for h in 0..n_head {
                let base = h * head_stride;
                // Transpose [qk_nope_l, kv_lora] -> [kv_lora, qk_nope_l]
                for c in 0..kv_lora {
                    for r in 0..qk_nope_l {
                        k_b.push(vals[base + r * kv_lora + c]);
                    }
                }
                let v_base = base + qk_nope_l * kv_lora;
                v_b.extend_from_slice(&vals[v_base..v_base + v_head * kv_lora]);
            }
            out.push(Emitted {
                name: format!("blk.{bid}.attn_k_b.weight"),
                parts: Vec::new(),
                concat_axis1: false,
                op: ValueOp::Generated(k_b),
                shape: vec![n_head, kv_lora, qk_nope_l],
                role_f32: false,
            });
            out.push(Emitted {
                name: format!("blk.{bid}.attn_v_b.weight"),
                parts: Vec::new(),
                concat_axis1: false,
                op: ValueOp::Generated(v_b),
                shape: vec![n_head, v_head, kv_lora],
                role_f32: false,
            });
            continue;
        }

        // Per-expert stacking (HF `feed_forward.experts.{e}.w{1,2,3}.weight` or `mlp.experts.{e}.{gate,down,up}_proj.weight`).
        if let Some(exp_rest) = suffix
            .strip_prefix("feed_forward.experts.")
            .or_else(|| suffix.strip_prefix("mlp.experts."))
            && let Some((eid_str, proj)) = exp_rest.split_once('.')
            && let Ok(eid) = eid_str.parse::<usize>()
        {
            let target: &'static str = match proj {
                "w1.weight" | "gate_proj.weight" => "ffn_gate_exps.weight",
                "w2.weight" | "down_proj.weight" => "ffn_down_exps.weight",
                "w3.weight" | "up_proj.weight" => "ffn_up_exps.weight",
                other => anyhow::bail!("MistralLarge4: unmapped expert tensor `{other}`"),
            };
            let entry = pending_experts
                .entry((bid, target))
                .or_insert_with(|| vec![None; n_experts]);
            entry[eid] = Some(source.clone());
            if entry.iter().all(Option::is_some) {
                let sources = pending_experts.remove(&(bid, target)).unwrap();
                let mut shape = vec![n_experts];
                shape.extend_from_slice(checkpoint.shape(source)?);
                let parts = sources
                    .into_iter()
                    .map(|s| Part::plain(s.unwrap()))
                    .collect();
                out.push(Emitted {
                    name: format!("blk.{bid}.{target}"),
                    parts,
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape,
                    role_f32: false,
                });
            }
            continue;
        }

        let (gguf_suffix, role_f32) = match suffix {
            "attention_norm.weight" | "input_layernorm.weight" => ("attn_norm.weight", true),
            "ffn_norm.weight" | "post_attention_layernorm.weight" => ("ffn_norm.weight", true),
            "attention.wq.weight" | "self_attn.q_proj.weight" => ("attn_q.weight", false),
            "attention.wkv_a_with_mqa.weight" | "self_attn.kv_a_proj_with_mqa.weight" => {
                ("attn_kv_a_mqa.weight", false)
            }
            "attention.kv_a_layernorm.weight" | "self_attn.kv_a_layernorm.weight" => {
                ("attn_kv_a_norm.weight", true)
            }
            "attention.wo.weight" | "self_attn.o_proj.weight" => ("attn_output.weight", false),
            "attention.ssmax_scaling.s" | "self_attn.ssmax.weight" => ("attn_ssmax.weight", true),
            "attention.ssmax_scaling.b" | "self_attn.ssmax.bias" => ("attn_ssmax.bias", true),
            "attention.indexer.q_input_norm.weight" | "self_attn.indexer.q_norm.weight" => {
                ("indexer.q_norm.weight", true)
            }
            "attention.indexer.q_input_norm.bias" | "self_attn.indexer.q_norm.bias" => {
                ("indexer.q_norm.bias", true)
            }
            "attention.indexer.wq_b.weight" | "self_attn.indexer.wq_b.weight" => {
                ("indexer.attn_q_b.weight", false)
            }
            "attention.indexer.wk.weight" | "self_attn.indexer.wk.weight" => {
                ("indexer.attn_k.weight", false)
            }
            "attention.indexer.k_norm.weight" | "self_attn.indexer.k_norm.weight" => {
                ("indexer.k_norm.weight", true)
            }
            "attention.indexer.k_norm.bias" | "self_attn.indexer.k_norm.bias" => {
                ("indexer.k_norm.bias", true)
            }
            "attention.indexer.weights_proj.weight" | "self_attn.indexer.weights_proj.weight" => {
                ("indexer.proj.weight", true)
            }
            "attention.indexer.ssmax_scaling.s" | "self_attn.indexer.ssmax.weight" => {
                ("indexer.ssmax.weight", true)
            }
            "attention.indexer.ssmax_scaling.b" | "self_attn.indexer.ssmax.bias" => {
                ("indexer.ssmax.bias", true)
            }
            "feed_forward.w1.weight" | "mlp.gate_proj.weight" => ("ffn_gate.weight", false),
            "feed_forward.w2.weight" | "mlp.down_proj.weight" => ("ffn_down.weight", false),
            "feed_forward.w3.weight" | "mlp.up_proj.weight" => ("ffn_up.weight", false),
            "feed_forward.gate.weight" | "mlp.gate.weight" => ("ffn_gate_inp.weight", true),
            "feed_forward.shared_experts.w1.weight" | "mlp.shared_experts.gate_proj.weight" => {
                ("ffn_gate_shexp.weight", false)
            }
            "feed_forward.shared_experts.w2.weight" | "mlp.shared_experts.down_proj.weight" => {
                ("ffn_down_shexp.weight", false)
            }
            "feed_forward.shared_experts.w3.weight" | "mlp.shared_experts.up_proj.weight" => {
                ("ffn_up_shexp.weight", false)
            }
            other => anyhow::bail!("MistralLarge4: unmapped tensor `{source}` (suffix `{other}`)"),
        };

        out.push(Emitted {
            name: format!("blk.{bid}.{gguf_suffix}"),
            parts: vec![Part::plain(source)],
            concat_axis1: false,
            op: ValueOp::None,
            shape: checkpoint.shape(source)?.to_vec(),
            role_f32,
        });
    }

    if !pending_experts.is_empty() {
        anyhow::bail!(
            "MistralLarge4: incomplete expert sets: {:?}",
            pending_experts.keys().collect::<Vec<_>>()
        );
    }

    Ok(Converted {
        metadata: w.into_entries(),
        tensors: out,
    })
}

//! Phi-2, Phi-3 / Phi-4, and PhiMoE HF-to-GGUF converters matching llama.cpp's `conversion/phi.py`.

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
const F32_ROLES: [&str; 1] = ["ffn_gate_inp"];

const PHI2_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(51_200)),
    ("hidden_size", DefaultValue::Count(2048)),
    ("num_hidden_layers", DefaultValue::Count(24)),
    ("num_attention_heads", DefaultValue::Count(32)),
    ("max_position_embeddings", DefaultValue::Count(2048)),
    ("layer_norm_eps", DefaultValue::Float(1e-5)),
    ("partial_rotary_factor", DefaultValue::Float(0.5)),
];

const PHI3_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(32_064)),
    ("hidden_size", DefaultValue::Count(3072)),
    ("intermediate_size", DefaultValue::Count(8192)),
    ("num_hidden_layers", DefaultValue::Count(32)),
    ("num_attention_heads", DefaultValue::Count(32)),
    ("max_position_embeddings", DefaultValue::Count(4096)),
    (
        "original_max_position_embeddings",
        DefaultValue::Count(4096),
    ),
    ("rms_norm_eps", DefaultValue::Float(1e-5)),
    ("rope_theta", DefaultValue::Float(10_000.0)),
];

const ROOT_TENSORS: [(&str, &str); 6] = [
    ("model.embed_tokens.weight", "token_embd.weight"),
    ("model.norm.weight", "output_norm.weight"),
    ("model.norm.bias", "output_norm.bias"),
    ("model.final_layernorm.weight", "output_norm.weight"),
    ("model.final_layernorm.bias", "output_norm.bias"),
    ("lm_head.weight", "output.weight"),
];

const BLOCK_TENSORS: [(&str, &str); 28] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    ("input_layernorm.bias", "attn_norm.bias"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    ("post_attention_layernorm.bias", "ffn_norm.bias"),
    ("self_attn.qkv_proj.weight", "attn_qkv.weight"),
    ("self_attn.qkv_proj.bias", "attn_qkv.bias"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.q_proj.bias", "attn_q.bias"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.k_proj.bias", "attn_k.bias"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.v_proj.bias", "attn_v.bias"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.o_proj.bias", "attn_output.bias"),
    ("self_attn.dense.weight", "attn_output.weight"),
    ("self_attn.dense.bias", "attn_output.bias"),
    ("mlp.fc1.weight", "ffn_up.weight"),
    ("mlp.fc1.bias", "ffn_up.bias"),
    ("mlp.fc2.weight", "ffn_down.weight"),
    ("mlp.fc2.bias", "ffn_down.bias"),
    ("mlp.gate_up_proj.weight", "ffn_up.weight"),
    ("mlp.gate_up_proj.bias", "ffn_up.bias"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
    ("mlp.down_proj.bias", "ffn_down.bias"),
    ("block_sparse_moe.gate.weight", "ffn_gate_inp.weight"),
    ("block_sparse_moe.gate.bias", "ffn_gate_inp.bias"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.up_proj.bias", "ffn_up.bias"),
];

const PHIMOE_EXPERTS: [(&str, &str); 3] = [
    ("w1", "ffn_gate_exps"),
    ("w2", "ffn_down_exps"),
    ("w3", "ffn_up_exps"),
];

#[derive(Clone, Copy)]
pub(super) enum PhiFamily {
    Phi2,
    Phi3,
    PhiMoe,
}

impl PhiFamily {
    fn gguf_arch(self) -> &'static str {
        match self {
            Self::Phi2 => "phi2",
            Self::Phi3 => "phi3",
            Self::PhiMoe => "phimoe",
        }
    }
}

struct LongRope {
    attn_factor: f64,
    long_factors: Vec<f32>,
    short_factors: Vec<f32>,
}

fn phi3_longrope(hp: &Hparams, rope_dims: usize) -> Result<Option<LongRope>> {
    let rope = normalize_rope_parameters(hp);
    let Some(long_arr) = rope.get("long_factor").and_then(Json::as_array) else {
        return Ok(None);
    };
    if long_arr.is_empty() {
        return Ok(None);
    }
    let short_arr = rope
        .get("short_factor")
        .and_then(Json::as_array)
        .context("Phi3 rope_scaling has long_factor without short_factor")?;
    let max_pos = hp
        .find_count(&["n_positions", "max_position_embeddings"])?
        .context("Phi3 config has no max_position_embeddings")?;
    let orig_pos = rope
        .get("original_max_position_embeddings")
        .and_then(super::metadata::count)
        .context("Phi3 rope_scaling requires original_max_position_embeddings")?;
    #[allow(clippy::cast_precision_loss)]
    let scale = max_pos as f64 / orig_pos as f64;
    let rope_type = rope
        .get("rope_type")
        .and_then(Json::as_str)
        .unwrap_or_default()
        .to_ascii_lowercase();
    let attn_factor = match rope_type.as_str() {
        "su" | "longrope" => {
            if scale > 1.0 {
                #[allow(clippy::cast_precision_loss)]
                (1.0 + scale.ln() / (orig_pos as f64).ln()).sqrt()
            } else {
                1.0
            }
        }
        "yarn" => {
            if scale > 1.0 {
                0.1 * scale.ln() + 1.0
            } else {
                1.0
            }
        }
        other => anyhow::bail!("unsupported Phi3 rope_scaling type `{other}`"),
    };
    anyhow::ensure!(
        long_arr.len() == short_arr.len() && long_arr.len() * 2 == rope_dims,
        "Phi3 long/short rope factors len {} / {} must equal {}",
        long_arr.len(),
        short_arr.len(),
        rope_dims / 2
    );
    #[allow(clippy::cast_possible_truncation)]
    let parse = |arr: &[Json]| -> Result<Vec<f32>> {
        arr.iter()
            .map(|v| Ok(v.as_f64().context("non-numeric rope factor")? as f32))
            .collect()
    };
    Ok(Some(LongRope {
        attn_factor,
        long_factors: parse(long_arr)?,
        short_factors: parse(short_arr)?,
    }))
}

#[allow(clippy::too_many_lines)]
pub(super) fn convert(
    checkpoint: &Checkpoint,
    family: PhiFamily,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let config = flatten_text_config(&checkpoint.config);
    let defaults = match family {
        PhiFamily::Phi2 => PHI2_DEFAULTS,
        PhiFamily::Phi3 | PhiFamily::PhiMoe => PHI3_DEFAULTS,
    };
    let mut hp = Hparams::new(config, defaults);
    if hp
        .find_count(&["num_key_value_heads", "n_head_kv"])?
        .is_none()
        && let Some(heads) = hp.find_count(&["num_attention_heads", "n_head"])?
    {
        hp.set_if_missing("num_key_value_heads", Json::from(heads));
    }
    let arch = family.gguf_arch();
    let key = |name: &str| format!("{arch}.{name}");
    let block_count = hp
        .find_count(&["n_layers", "num_hidden_layers", "n_layer", "num_layers"])?
        .context("config has no layer count")?;
    let n_embd = hp
        .find_count(&["hidden_size", "n_embd"])?
        .context("Phi config has no hidden_size")?;
    let n_head = hp
        .find_count(&["num_attention_heads", "n_head"])?
        .context("Phi config has no num_attention_heads")?;
    let rope = normalize_rope_parameters(&hp);
    let rot_pct = rope
        .get("partial_rotary_factor")
        .and_then(Json::as_f64)
        .unwrap_or(1.0);
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let rope_dims = ((rot_pct * n_embd as f64) as usize) / n_head;

    let mut w = MetadataWriter::default();
    w.string("general.architecture", arch);

    // In llama.cpp, prepare_tensors() runs before prepare_metadata(), so Phi3's generate_extra_tensors()
    // writes rope.scaling.attn_factor right after general.architecture.
    let mut extra_tensors = Vec::new();
    if matches!(family, PhiFamily::Phi3 | PhiFamily::PhiMoe)
        && let Some(LongRope {
            attn_factor,
            long_factors,
            short_factors,
        }) = phi3_longrope(&hp, rope_dims)?
    {
        w.f32(key("rope.scaling.attn_factor"), attn_factor);
        let len = long_factors.len();
        extra_tensors.push(Emitted {
            name: "rope_factors_long.weight".to_string(),
            parts: Vec::new(),
            concat_axis1: false,
            op: ValueOp::Generated(long_factors),
            shape: vec![len],
            role_f32: true,
        });
        extra_tensors.push(Emitted {
            name: "rope_factors_short.weight".to_string(),
            parts: Vec::new(),
            concat_axis1: false,
            op: ValueOp::Generated(short_factors),
            shape: vec![len],
            role_f32: true,
        });
    }

    w.string("general.type", "model");
    write_sampling_metadata(&checkpoint.dir, &mut w);

    match family {
        PhiFamily::Phi2 => {
            let ctx = hp
                .find_count(&["n_positions", "max_position_embeddings"])?
                .context("Phi2 config has no max_position_embeddings")?;
            let eps = hp
                .float(&["layer_norm_epsilon", "layer_norm_eps"])
                .context("Phi2 config has no layer_norm_eps")?;
            w.u32(key("context_length"), ctx)?;
            w.u32(key("embedding_length"), n_embd)?;
            w.u32(key("feed_forward_length"), 4 * n_embd)?;
            w.u32(key("block_count"), block_count)?;
            w.u32(key("attention.head_count"), n_head)?;
            w.u32(key("attention.head_count_kv"), n_head)?;
            w.f32(key("attention.layer_norm_epsilon"), eps);
            w.u32(key("rope.dimension_count"), rope_dims)?;
            w.u32("general.file_type", outtype.file_type() as usize)?;
            w.bool("tokenizer.ggml.add_bos_token", false);
        }
        PhiFamily::Phi3 | PhiFamily::PhiMoe => {
            let ctx = hp
                .find_count(&["n_positions", "max_position_embeddings"])?
                .context("Phi3 config has no max_position_embeddings")?;
            let orig_ctx = rope
                .get("original_max_position_embeddings")
                .and_then(super::metadata::count)
                .unwrap_or(ctx);
            let n_head_kv = hp
                .find_count(&["num_key_value_heads", "n_head_kv"])?
                .unwrap_or(n_head);
            let eps = hp
                .float(&["rms_norm_eps"])
                .context("Phi3 config has no rms_norm_eps")?;
            let theta = full_rope_params(&rope)
                .get("rope_theta")
                .and_then(Json::as_f64)
                .unwrap_or(10_000.0);
            w.u32(key("context_length"), ctx)?;
            w.u32(key("rope.scaling.original_context_length"), orig_ctx)?;
            w.u32(key("embedding_length"), n_embd)?;
            w.u32(key("feed_forward_length"), hp.count("intermediate_size")?)?;
            w.u32(key("block_count"), block_count)?;
            w.u32(key("attention.head_count"), n_head)?;
            w.u32(key("attention.head_count_kv"), n_head_kv)?;
            w.f32(key("attention.layer_norm_rms_epsilon"), eps);
            w.u32(key("rope.dimension_count"), rope_dims)?;
            w.f32(key("rope.freq_base"), theta);
            w.u32("general.file_type", outtype.file_type() as usize)?;
            let sw = hp.find_count(&["sliding_window"])?.unwrap_or(0);
            w.u32(key("attention.sliding_window"), sw)?;
            if matches!(family, PhiFamily::PhiMoe) {
                let used = hp
                    .find_count(&["num_experts_per_tok", "num_experts_per_token"])?
                    .context("PhiMoe config has no num_experts_per_tok")?;
                let experts = hp
                    .find_count(&["num_local_experts", "num_experts"])?
                    .context("PhiMoe config has no num_local_experts")?;
                w.u32(key("expert_used_count"), used)?;
                w.u32(key("expert_count"), experts)?;
            }
        }
    }

    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;

    let vocab_size = hp.find_count(&["vocab_size"])?;
    match family {
        PhiFamily::Phi2 => {
            vocab::write_auto_vocab(
                &checkpoint.dir,
                vocab_size,
                options.tokenizer_pre.as_deref(),
                &mut w,
            )?;
        }
        PhiFamily::Phi3 | PhiFamily::PhiMoe => {
            vocab::write_phi3_vocab(
                &checkpoint.dir,
                vocab_size,
                options.tokenizer_pre.as_deref(),
                &mut w,
            )?;
        }
    }

    let tensors = tensors(checkpoint, &hp, family, extra_tensors)?;
    Ok(Converted {
        metadata: w.into_entries(),
        tensors,
    })
}

fn tensors(
    checkpoint: &Checkpoint,
    hp: &Hparams,
    family: PhiFamily,
    mut out: Vec<Emitted>,
) -> Result<Vec<Emitted>> {
    let n_experts = hp.find_count(&["num_local_experts", "num_experts"])?;
    let mut pending: HashMap<usize, Vec<String>> = HashMap::new();

    for source in &checkpoint.order {
        if should_skip_tensor(source) || is_multimodal_tensor(source) {
            continue;
        }
        let name = source
            .replace("model.language_model.", "model.")
            .replace("language_model.model.", "model.")
            .replace("text_model.", "");
        let Some(rest) = name.strip_prefix("model.layers.") else {
            let gguf = if name == "lm_head.bias" {
                "output.bias"
            } else {
                ROOT_TENSORS
                    .iter()
                    .find(|(from, _)| *from == name)
                    .map(|(_, to)| *to)
                    .with_context(|| format!("can not map Phi tensor `{source}`"))?
            };
            out.push(Emitted {
                name: gguf.to_string(),
                parts: vec![Part::plain(source)],
                concat_axis1: false,
                op: ValueOp::None,
                shape: checkpoint.shape(source)?.to_vec(),
                role_f32: false,
            });
            continue;
        };
        let (layer_str, suffix) = rest
            .split_once('.')
            .context("a Phi block tensor with no name")?;
        let bid = layer_str.parse::<usize>()?;

        if matches!(family, PhiFamily::PhiMoe) && suffix.starts_with("block_sparse_moe.experts.") {
            let experts = n_experts.context("PhiMoe expert tensor without expert count")?;
            let held = pending.entry(bid).or_default();
            held.push(source.clone());
            if held.len() < experts * 3 {
                continue;
            }
            let held = pending.remove(&bid).unwrap_or_default();
            for (proj, gguf) in PHIMOE_EXPERTS {
                let parts = (0..experts)
                    .map(|e| {
                        let wanted = format!(".block_sparse_moe.experts.{e}.{proj}.weight");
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

        let gguf = BLOCK_TENSORS
            .iter()
            .find(|(from, _)| *from == suffix)
            .map(|(_, to)| *to)
            .with_context(|| format!("can not map Phi tensor `{source}`"))?;
        let role = gguf.split('.').next().unwrap_or_default();
        let role_f32 = F32_ROLES.contains(&role) && gguf.ends_with(".weight");
        out.push(Emitted {
            name: format!("blk.{bid}.{gguf}"),
            parts: vec![Part::plain(source)],
            concat_axis1: false,
            op: ValueOp::None,
            shape: checkpoint.shape(source)?.to_vec(),
            role_f32,
        });
    }
    if let Some((bid, held)) = pending.into_iter().next() {
        anyhow::bail!(
            "block {bid} holds {} unprocessed PhiMoe expert tensors",
            held.len()
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use inference_quant::requantize::RequantizeSource;
    use inference_tensor::quantized::gguf_file::Value;

    use super::*;
    use crate::hf_convert::HfGgufSource;

    fn save_f32_safetensors(dir: &std::path::Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
        let mut header = serde_json::Map::new();
        let mut body = Vec::new();
        for (name, shape, data) in tensors {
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
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut file = Vec::with_capacity(8 + header_bytes.len() + body.len());
        file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file.extend_from_slice(&header_bytes);
        file.extend_from_slice(&body);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
    }

    #[test]
    fn phi3_longrope_emits_attn_factor_and_rope_factor_tensors() {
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
            dir.path().join("tokenizer_config.json"),
            serde_json::json!({ "tokenizer_class": "GPT2Tokenizer" }).to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({
                "architectures": ["Phi3ForCausalLM"],
                "vocab_size": 8,
                "hidden_size": 8,
                "intermediate_size": 12,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "max_position_embeddings": 8192,
                "original_max_position_embeddings": 4096,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10_000.0,
                "rope_scaling": {
                    "type": "longrope",
                    "long_factor": [1.0, 2.0],
                    "short_factor": [1.0, 1.0],
                },
            })
            .to_string(),
        )
        .unwrap();
        save_f32_safetensors(
            dir.path(),
            &[
                ("model.embed_tokens.weight", vec![8, 8], vec![0.0; 64]),
                ("model.norm.weight", vec![8], vec![1.0; 8]),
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
        assert!(
            source
                .header()
                .metadata
                .contains_key("phi3.rope.scaling.attn_factor")
        );
        assert!(matches!(
            source
                .header()
                .metadata
                .get("phi3.attention.sliding_window"),
            Some(Value::U32(0))
        ));
        assert!(
            source
                .header()
                .tensor_infos
                .contains_key("rope_factors_long.weight")
        );
        assert!(
            source
                .header()
                .tensor_infos
                .contains_key("rope_factors_short.weight")
        );
    }
}

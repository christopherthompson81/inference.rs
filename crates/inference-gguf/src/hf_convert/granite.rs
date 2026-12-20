//! IBM Granite, GraniteMoE, GraniteSWA, and GraniteHybrid / Bamba HF-to-GGUF converters
//! matching llama.cpp's `conversion/granite.py`.

use anyhow::{Context, Result};
use serde_json::Value as Json;

use super::metadata::{DefaultValue, Hparams, MetadataWriter, count};
use super::text::{
    flatten_text_config, hf_class, is_multimodal_tensor, should_skip_tensor, write_text_metadata,
};
use super::{
    Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, PartOp, ValueOp, vocab,
};

const QUANTIZATION_VERSION: usize = 2;
const DEFAULT_SWA_WINDOW: usize = 128;
const NO_ROPE_CONTEXT_LENGTH: usize = 1 << 20;
const F32_ROLES: [&str; 2] = ["ffn_gate_inp", "ssm_conv1d"];

const NO_DEFAULTS: &[(&str, DefaultValue)] = &[];

const ROOT_TENSORS: [(&str, &str); 3] = [
    ("model.embed_tokens.weight", "token_embd.weight"),
    ("model.norm.weight", "output_norm.weight"),
    ("lm_head.weight", "output.weight"),
];

const BLOCK_TENSORS: [(&str, &str); 28] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.q_proj.bias", "attn_q.bias"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.k_proj.bias", "attn_k.bias"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.v_proj.bias", "attn_v.bias"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.o_proj.bias", "attn_output.bias"),
    ("self_attn.sinks", "attn_sinks.weight"),
    ("self_attn.sinks.weight", "attn_sinks.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
    (
        "block_sparse_moe.router.layer.weight",
        "ffn_gate_inp.weight",
    ),
    ("block_sparse_moe.router.weight", "ffn_gate_inp.weight"),
    ("block_sparse_moe.gate.weight", "ffn_gate_inp.weight"),
    (
        "block_sparse_moe.output_linear.weight",
        "ffn_down_exps.weight",
    ),
    ("block_sparse_moe.experts.down_proj", "ffn_down_exps.weight"),
    ("shared_mlp.output_linear.weight", "ffn_down_shexp.weight"),
    ("mamba.in_proj.weight", "ssm_in.weight"),
    ("mamba.conv1d.weight", "ssm_conv1d.weight"),
    ("mamba.conv1d.bias", "ssm_conv1d.bias"),
    ("mamba.dt_bias", "ssm_dt.bias"),
    ("mamba.A_log", "ssm_a"),
    ("mamba.D", "ssm_d"),
    ("mamba.norm.weight", "ssm_norm.weight"),
];

#[derive(Clone, Copy)]
pub(super) enum GraniteFamily {
    Granite,
    GraniteMoe,
    GraniteHybrid,
    GraniteSwa,
    GraniteMoeSwa,
}

fn find_mamba_count(hp: &Hparams, keys: &[&str]) -> Result<Option<usize>> {
    let mut expanded: Vec<String> = keys.iter().map(|k| (*k).to_string()).collect();
    for k in keys {
        expanded.push(format!("mamba_{k}"));
    }
    let refs: Vec<&str> = expanded.iter().map(String::as_str).collect();
    hp.find_count(&refs)
}

fn hybrid_attn_layers(hp: &Hparams, block_count: usize) -> Result<Vec<usize>> {
    if let Some(types) = hp.get("layer_types").and_then(|v| v.as_array().cloned()) {
        return Ok(types
            .iter()
            .enumerate()
            .filter_map(|(i, t)| (t.as_str() == Some("attention")).then_some(i))
            .collect());
    }
    if let Some(indices) = hp
        .get("attn_layer_indices")
        .and_then(|v| v.as_array().cloned())
        .filter(|a| !a.is_empty())
    {
        return indices
            .iter()
            .map(|v| count(v).context("non-integer attn_layer_indices entry"))
            .collect();
    }
    let period = hp.find_count(&["attn_layer_period"])?.context(
        "GraniteHybrid config needs layer_types, attn_layer_indices, or attn_layer_period",
    )?;
    let offset = hp
        .find_count(&["attn_layer_offset"])?
        .context("GraniteHybrid config with attn_layer_period needs attn_layer_offset")?;
    Ok((0..block_count).filter(|&i| i % period == offset).collect())
}

fn is_granite_multimodal(source: &str) -> bool {
    is_multimodal_tensor(source)
        || source.starts_with("encoder.")
        || source.contains("image_")
        || source.contains("layerwise_projectors")
        || source.contains("spatial_projectors")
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
    family: GraniteFamily,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let mut config = flatten_text_config(&checkpoint.config);
    let class = hf_class(&config).unwrap_or_default().to_string();
    // GraniteModel explicitly drops head_dim so attention.key_length/value_length are not written.
    if let Json::Object(map) = &mut config {
        map.remove("head_dim");
    }
    let mut hp = Hparams::new(config, NO_DEFAULTS);
    if hp
        .find_count(&["num_key_value_heads", "n_kv_heads"])?
        .is_none()
        && let Some(heads) = hp.find_count(&["num_attention_heads", "n_head", "n_heads"])?
    {
        hp.set_if_missing("num_key_value_heads", Json::from(heads));
    }

    let block_count = hp
        .find_count(&["n_layers", "num_hidden_layers", "n_layer", "num_layers"])?
        .context("config has no layer count")?;

    let (attn_layers, has_ssm) = if matches!(family, GraniteFamily::GraniteHybrid) {
        let attn = hybrid_attn_layers(&hp, block_count)?;
        let ssm = attn.len() < block_count;
        (attn, ssm)
    } else {
        ((0..block_count).collect(), false)
    };

    let arch = match family {
        GraniteFamily::Granite => "granite",
        GraniteFamily::GraniteMoe => "granitemoe",
        GraniteFamily::GraniteSwa | GraniteFamily::GraniteMoeSwa => "granite_swa",
        GraniteFamily::GraniteHybrid => {
            if has_ssm {
                "granitehybrid"
            } else if hp
                .find_count(&["num_experts_per_tok", "num_experts_per_token"])?
                .is_some_and(|n| n > 0)
            {
                "granitemoe"
            } else {
                "granite"
            }
        }
    };
    let key = |name: &str| format!("{arch}.{name}");

    let mut w = MetadataWriter::default();
    write_text_metadata(arch, &checkpoint.dir, &hp, block_count, outtype, &mut w)?;

    // LlamaModel.set_gguf_parameters additions: vocab_size + rope.dimension_count.
    let vocab_size = hp.count("vocab_size")?;
    w.u32(key("vocab_size"), vocab_size)?;
    let rope_dim = hp.count("hidden_size")? / hp.count("num_attention_heads")?;
    w.u32(key("rope.dimension_count"), rope_dim)?;

    // GraniteModel multipliers (non-zero truthy check matches Python `if x := hparams.get(...)`).
    if let Some(v) = hp.float(&["attention_multiplier"]).filter(|&v| v != 0.0) {
        w.f32(key("attention.scale"), v);
    }
    if let Some(v) = hp.float(&["embedding_multiplier"]).filter(|&v| v != 0.0) {
        w.f32(key("embedding_scale"), v);
    }
    if let Some(v) = hp.float(&["residual_multiplier"]).filter(|&v| v != 0.0) {
        w.f32(key("residual_scale"), v);
    }
    if let Some(v) = hp.float(&["logits_scaling"]).filter(|&v| v != 0.0) {
        w.f32(key("logit_scale"), v);
    }

    if matches!(
        family,
        GraniteFamily::GraniteMoe | GraniteFamily::GraniteHybrid
    ) && let Some(shared_ff) = hp
        .find_count(&["shared_intermediate_size"])?
        .filter(|&v| v > 0)
    {
        w.u32(key("expert_shared_feed_forward_length"), shared_ff)?;
    }

    if matches!(
        family,
        GraniteFamily::GraniteSwa | GraniteFamily::GraniteMoeSwa
    ) {
        let sw = hp
            .find_count(&["sliding_window"])?
            .unwrap_or(DEFAULT_SWA_WINDOW);
        w.u32(key("attention.sliding_window"), sw)?;
        let pattern: Vec<bool> =
            if let Some(types) = hp.get("layer_types").and_then(|v| v.as_array().cloned()) {
                types
                    .iter()
                    .map(|t| t.as_str() == Some("sliding_attention"))
                    .collect()
            } else {
                (0..block_count).map(|i| !i.is_multiple_of(4)).collect()
            };
        w.bool_array(key("attention.sliding_window_pattern"), &pattern);
        if matches!(family, GraniteFamily::GraniteMoeSwa)
            && let Some(shared_ff) = hp
                .find_count(&["shared_intermediate_size"])?
                .filter(|&v| v > 0)
        {
            w.u32(key("expert_shared_feed_forward_length"), shared_ff)?;
        }
    }

    let mut hybrid_mamba_shape = None;
    if matches!(family, GraniteFamily::GraniteHybrid) {
        let d_model = find_mamba_count(&hp, &["head_dim", "hidden_size", "d_model"])?
            .context("GraniteHybrid config missing mamba_head_dim / hidden_size")?;
        let n_group = find_mamba_count(&hp, &["n_groups", "num_groups"])?
            .context("GraniteHybrid config missing mamba_n_groups")?;
        let expand_or_heads = find_mamba_count(&hp, &["expand", "num_heads"])?
            .context("GraniteHybrid config missing mamba_expand / mamba_num_heads")?;
        let d_inner = expand_or_heads * d_model;
        let conv_kernel = find_mamba_count(&hp, &["conv_kernel", "d_conv"])?
            .context("GraniteHybrid config missing mamba_d_conv")?;
        let state_size = find_mamba_count(
            &hp,
            &["state_size", "d_state", "state_dim", "ssm_state_size"],
        )?
        .context("GraniteHybrid config missing mamba_d_state")?;
        let n_heads = find_mamba_count(&hp, &["n_heads", "num_heads"])?
            .context("GraniteHybrid config missing mamba_n_heads")?;

        w.u32(key("ssm.conv_kernel"), conv_kernel)?;
        w.u32(key("ssm.state_size"), state_size)?;
        w.u32(key("ssm.group_count"), n_group)?;
        w.u32(key("ssm.inner_size"), d_inner)?;
        w.u32(key("ssm.time_step_rank"), n_heads)?;

        let head_count_kv = hp
            .find_count(&["num_key_value_heads", "n_head_kv"])?
            .context("GraniteHybrid config missing num_key_value_heads")?;
        let kv_vec: Vec<usize> = (0..block_count)
            .map(|i| {
                if attn_layers.contains(&i) {
                    head_count_kv
                } else {
                    0
                }
            })
            .collect();
        if let Some(rot) = hp.find_count(&["attn_rotary_emb"])?.filter(|&v| v > 0) {
            w.u32(key("rope.dimension_count"), rot)?;
        }
        w.i32_array(key("attention.head_count_kv"), &kv_vec)?;

        let use_rope = class == "BambaForCausalLM" || !has_ssm;
        w.bool(key("rope.scaling.finetuned"), use_rope);
        if !use_rope && hp.raw().get("max_position_embeddings").is_none() {
            w.u32(key("context_length"), NO_ROPE_CONTEXT_LENGTH)?;
        }
        hybrid_mamba_shape = Some((n_group, d_inner));
    }

    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;

    if matches!(family, GraniteFamily::GraniteHybrid) {
        let pad_multiple = if has_ssm { 8 } else { 1 };
        vocab::write_auto_vocab_padded(
            &checkpoint.dir,
            Some(vocab_size),
            pad_multiple,
            options.tokenizer_pre.as_deref(),
            &mut w,
        )?;
    } else {
        vocab::write_add_prefix_space(&checkpoint.dir, &mut w)?;
        vocab::write_auto_vocab(
            &checkpoint.dir,
            Some(vocab_size),
            options.tokenizer_pre.as_deref(),
            &mut w,
        )?;
        if vocab_size == 49_152 {
            w.bool("tokenizer.ggml.add_bos_token", false);
        }
    }

    let tensors = tensors(checkpoint, &hp, family, &attn_layers, hybrid_mamba_shape)?;
    Ok(Converted {
        metadata: w.into_entries(),
        tensors,
    })
}

#[allow(clippy::too_many_lines)]
fn tensors(
    checkpoint: &Checkpoint,
    hp: &Hparams,
    family: GraniteFamily,
    attn_layers: &[usize],
    hybrid_mamba_shape: Option<(usize, usize)>,
) -> Result<Vec<Emitted>> {
    let heads = hp.count("num_attention_heads")?;
    let kv_heads = hp
        .find_count(&["num_key_value_heads", "n_kv_heads"])?
        .unwrap_or(heads);
    let has_experts = hp
        .find_count(&["num_local_experts"])?
        .is_some_and(|n| n > 0);
    let mut out = Vec::new();

    for source in &checkpoint.order {
        if should_skip_tensor(source) || is_granite_multimodal(source) {
            continue;
        }
        let mut name = source
            .replace("model.language_model.", "model.")
            .replace("language_model.model.", "model.")
            .replace("text_model.", "");
        if let Some(rest) = name.strip_prefix("language_model.") {
            name = rest.to_string();
        }
        let Some(rest) = name.strip_prefix("model.layers.") else {
            let gguf = ROOT_TENSORS
                .iter()
                .find(|(from, _)| *from == name)
                .map(|(_, to)| *to)
                .with_context(|| format!("can not map Granite tensor `{source}`"))?;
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
            .context("a Granite block tensor with no name")?;
        let bid = layer_str.parse::<usize>()?;
        let is_attn = attn_layers.contains(&bid);

        // GraniteMoeSWA keeps fused gate+up tensors unsplit (`ffn_gate_up_exps` / `ffn_up_shexp`).
        if matches!(family, GraniteFamily::GraniteMoeSwa) {
            if matches!(
                suffix,
                "block_sparse_moe.experts.gate_up_proj" | "block_sparse_moe.input_linear.weight"
            ) {
                out.push(Emitted {
                    name: format!("blk.{bid}.ffn_gate_up_exps.weight"),
                    parts: vec![Part::plain(source)],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: checkpoint.shape(source)?.to_vec(),
                    role_f32: false,
                });
                continue;
            }
            if suffix == "shared_mlp.input_linear.weight" {
                out.push(Emitted {
                    name: format!("blk.{bid}.ffn_up_shexp.weight"),
                    parts: vec![Part::plain(source)],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: checkpoint.shape(source)?.to_vec(),
                    role_f32: false,
                });
                continue;
            }
        }

        // GraniteMoe / GraniteHybrid split JetMoe's merged [n_exp, 2*ff, h] and [2*sff, h] input_linear weights.
        if matches!(
            family,
            GraniteFamily::GraniteMoe | GraniteFamily::GraniteHybrid
        ) {
            if suffix == "block_sparse_moe.input_linear.weight" {
                let shape = checkpoint.shape(source)?;
                anyhow::ensure!(
                    shape.len() == 3 && shape[1].is_multiple_of(2),
                    "unexpected GraniteMoe input_linear shape: {shape:?}"
                );
                let half = vec![shape[0], shape[1] / 2, shape[2]];
                out.push(Emitted {
                    name: format!("blk.{bid}.ffn_gate_exps.weight"),
                    parts: vec![Part::with_op(source, PartOp::SplitHalf { second: false })],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: half.clone(),
                    role_f32: false,
                });
                out.push(Emitted {
                    name: format!("blk.{bid}.ffn_up_exps.weight"),
                    parts: vec![Part::with_op(source, PartOp::SplitHalf { second: true })],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: half,
                    role_f32: false,
                });
                continue;
            }
            if suffix == "shared_mlp.input_linear.weight" {
                let shape = checkpoint.shape(source)?;
                anyhow::ensure!(
                    shape.len() == 2 && shape[0].is_multiple_of(2),
                    "unexpected GraniteMoe shared_mlp.input_linear shape: {shape:?}"
                );
                let half_rows = shape[0] / 2;
                let (gate_name, up_name) = if has_experts {
                    ("ffn_gate_shexp.weight", "ffn_up_shexp.weight")
                } else {
                    ("ffn_gate.weight", "ffn_up.weight")
                };
                out.push(Emitted {
                    name: format!("blk.{bid}.{gate_name}"),
                    parts: vec![Part::with_op(
                        source,
                        PartOp::SliceAxis0 {
                            start: 0,
                            len: half_rows,
                        },
                    )],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: vec![half_rows, shape[1]],
                    role_f32: false,
                });
                out.push(Emitted {
                    name: format!("blk.{bid}.{up_name}"),
                    parts: vec![Part::with_op(
                        source,
                        PartOp::SliceAxis0 {
                            start: half_rows,
                            len: half_rows,
                        },
                    )],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: vec![half_rows, shape[1]],
                    role_f32: false,
                });
                continue;
            }
            if !has_experts && suffix == "shared_mlp.output_linear.weight" {
                out.push(Emitted {
                    name: format!("blk.{bid}.ffn_down.weight"),
                    parts: vec![Part::plain(source)],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: checkpoint.shape(source)?.to_vec(),
                    role_f32: false,
                });
                continue;
            }
        }

        let gguf = if suffix == "mamba.out_proj.weight" {
            "ssm_out.weight"
        } else {
            BLOCK_TENSORS
                .iter()
                .find(|(from, _)| *from == suffix)
                .map(|(_, to)| *to)
                .with_context(|| format!("can not map Granite tensor `{source}`"))?
        };

        let mut shape = checkpoint.shape(source)?.to_vec();
        let mut op = ValueOp::None;
        let mut part_op = PartOp::None;

        if !is_attn && suffix.starts_with("mamba.") {
            match suffix {
                "mamba.conv1d.weight" => shape = squeeze_shape(&shape),
                "mamba.A_log" => {
                    op = ValueOp::NegExp;
                    shape.push(1);
                }
                "mamba.D" => shape.push(1),
                "mamba.norm.weight" => {
                    if let Some((n_group, d_inner)) = hybrid_mamba_shape {
                        shape = vec![n_group, d_inner / n_group];
                    }
                }
                _ => {}
            }
        } else if is_attn {
            if matches!(suffix, "self_attn.q_proj.weight" | "self_attn.q_proj.bias") {
                part_op = PartOp::RotaryPermute { heads };
            } else if matches!(suffix, "self_attn.k_proj.weight" | "self_attn.k_proj.bias") {
                part_op = PartOp::RotaryPermute { heads: kv_heads };
            }
        }

        let role = gguf.split('.').next().unwrap_or_default();
        let role_f32 = F32_ROLES.contains(&role) && gguf.ends_with(".weight");
        out.push(Emitted {
            name: format!("blk.{bid}.{gguf}"),
            parts: vec![Part::with_op(source, part_op)],
            concat_axis1: false,
            op,
            shape,
            role_f32,
        });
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
    fn granite_hybrid_emits_ssm_metadata_and_splits_jetmoe_weights() {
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
                "architectures": ["GraniteMoeHybridForCausalLM"],
                "vocab_size": 8,
                "hidden_size": 8,
                "intermediate_size": 4,
                "shared_intermediate_size": 6,
                "num_hidden_layers": 2,
                "layer_types": ["mamba", "attention"],
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "num_local_experts": 2,
                "num_experts_per_tok": 1,
                "mamba_n_groups": 2,
                "mamba_n_heads": 2,
                "mamba_d_head": 8,
                "mamba_d_state": 4,
                "mamba_d_conv": 4,
                "mamba_expand": 2,
                "max_position_embeddings": 64,
                "rms_norm_eps": 1e-5,
                "attention_multiplier": 0.25,
                "embedding_multiplier": 12.0,
            })
            .to_string(),
        )
        .unwrap();
        save_f32_safetensors(
            dir.path(),
            &[
                ("model.embed_tokens.weight", vec![8, 8], vec![0.0; 64]),
                ("model.norm.weight", vec![8], vec![1.0; 8]),
                ("model.layers.0.mamba.A_log", vec![2], vec![0.0, 0.0]),
                (
                    "model.layers.0.mamba.conv1d.weight",
                    vec![32, 1, 4],
                    vec![0.0; 128],
                ),
                ("model.layers.0.mamba.norm.weight", vec![16], vec![1.0; 16]),
                (
                    "model.layers.0.block_sparse_moe.input_linear.weight",
                    vec![2, 8, 8],
                    vec![1.0; 128],
                ),
                (
                    "model.layers.0.shared_mlp.input_linear.weight",
                    vec![12, 8],
                    vec![1.0; 96],
                ),
            ],
        );
        let source = HfGgufSource::open(
            dir.path(),
            &ConvertOptions {
                outtype: Some(FloatType::F16),
                tokenizer_pre: Some("default".to_string()),
            },
        )
        .unwrap();
        let meta = &source.header().metadata;
        assert!(matches!(
            meta.get("general.architecture"),
            Some(Value::String(s)) if s == "granitehybrid"
        ));
        assert!(!meta.contains_key("granitehybrid.attention.key_length"));
        assert_eq!(
            source.header().tensor_infos["blk.0.ssm_conv1d.weight"].ggml_dtype,
            0
        );
        assert_eq!(
            source.header().tensor_infos["blk.0.ssm_norm.weight"].shape,
            vec![2, 8].into()
        );
        assert_eq!(
            source.header().tensor_infos["blk.0.ffn_gate_exps.weight"].shape,
            vec![2, 4, 8].into()
        );
        assert_eq!(
            source.header().tensor_infos["blk.0.ffn_up_shexp.weight"].shape,
            vec![6, 8].into()
        );
    }
}

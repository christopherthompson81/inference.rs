//! RWKV6, RWKV6-Qwen2, RWKV7, and ARWKV7 HF-to-GGUF converters matching llama.cpp's
//! `conversion/rwkv.py`.

use std::collections::HashMap;

use anyhow::{Context, Result};

use super::metadata::{DefaultValue, Hparams, MetadataWriter, write_sampling_metadata};
use super::text::{flatten_text_config, is_multimodal_tensor, should_skip_tensor};
use super::{
    Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, PartOp, ValueOp, vocab,
};

const QUANTIZATION_VERSION: usize = 2;
const RWKV_CONTEXT_LENGTH: usize = 1_048_576;
const RWKV6_LERP_ORDER: [&str; 5] = ["w", "k", "v", "r", "g"];
const RWKV7_LERP_GATED: [&str; 6] = ["r", "w", "k", "v", "a", "g"];
const RWKV7_LERP_UNGATED: [&str; 5] = ["r", "w", "k", "v", "a"];

const F32_ROLES: [&str; 6] = [
    "time_mix_first",
    "time_mix_w1",
    "time_mix_w2",
    "time_mix_decay_w1",
    "time_mix_decay_w2",
    "time_mix_lerp_fused",
];

const NO_DEFAULTS: &[(&str, DefaultValue)] = &[];

const ROOT_TENSORS: [(&str, &str); 19] = [
    ("rwkv.embeddings.weight", "token_embd.weight"),
    ("model.embeddings.weight", "token_embd.weight"),
    ("model.embed_tokens.weight", "token_embd.weight"),
    ("rwkv.blocks.0.pre_ln.weight", "token_embd_norm.weight"),
    ("rwkv.blocks.0.pre_ln.bias", "token_embd_norm.bias"),
    ("model.layers.0.pre_ln.weight", "token_embd_norm.weight"),
    ("model.layers.0.pre_ln.bias", "token_embd_norm.bias"),
    ("model.layers.0.pre_norm.weight", "token_embd_norm.weight"),
    ("model.layers.0.pre_norm.bias", "token_embd_norm.bias"),
    ("model.pre_ln.weight", "token_embd_norm.weight"),
    ("model.pre_ln.bias", "token_embd_norm.bias"),
    ("rwkv.ln_out.weight", "output_norm.weight"),
    ("rwkv.ln_out.bias", "output_norm.bias"),
    ("model.ln_out.weight", "output_norm.weight"),
    ("model.ln_out.bias", "output_norm.bias"),
    ("model.norm.weight", "output_norm.weight"),
    ("model.norm.bias", "output_norm.bias"),
    ("head.weight", "output.weight"),
    ("lm_head.weight", "output.weight"),
];

const RWKV6_BLOCK_TENSORS: [(&str, &str); 47] = [
    ("ln1.weight", "attn_norm.weight"),
    ("ln1.bias", "attn_norm.bias"),
    ("ln2.weight", "attn_norm_2.weight"),
    ("ln2.bias", "attn_norm_2.bias"),
    ("input_layernorm.weight", "attn_norm.weight"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    ("attention.time_maa_w1", "time_mix_w1.weight"),
    ("attention.time_maa_w2", "time_mix_w2.weight"),
    ("attention.time_maa_x", "time_mix_lerp_x.weight"),
    ("attention.time_maa_k", "time_mix_lerp_k.weight"),
    ("attention.time_maa_v", "time_mix_lerp_v.weight"),
    ("attention.time_maa_r", "time_mix_lerp_r.weight"),
    ("attention.time_maa_g", "time_mix_lerp_g.weight"),
    ("attention.time_maa_w", "time_mix_lerp_w.weight"),
    ("attention.time_faaaa", "time_mix_first.weight"),
    ("attention.time_decay", "time_mix_decay.weight"),
    ("attention.time_decay_w1", "time_mix_decay_w1.weight"),
    ("attention.time_decay_w2", "time_mix_decay_w2.weight"),
    ("attention.key.weight", "time_mix_key.weight"),
    ("attention.value.weight", "time_mix_value.weight"),
    ("attention.receptance.weight", "time_mix_receptance.weight"),
    ("attention.gate.weight", "time_mix_gate.weight"),
    ("attention.ln_x.weight", "time_mix_ln.weight"),
    ("attention.ln_x.bias", "time_mix_ln.bias"),
    ("attention.output.weight", "time_mix_output.weight"),
    ("self_attn.time_maa_w1", "time_mix_w1.weight"),
    ("self_attn.time_maa_w2", "time_mix_w2.weight"),
    ("self_attn.time_maa_x", "time_mix_lerp_x.weight"),
    ("self_attn.time_maa_k", "time_mix_lerp_k.weight"),
    ("self_attn.time_maa_v", "time_mix_lerp_v.weight"),
    ("self_attn.time_maa_r", "time_mix_lerp_r.weight"),
    ("self_attn.time_maa_g", "time_mix_lerp_g.weight"),
    ("self_attn.time_maa_w", "time_mix_lerp_w.weight"),
    ("self_attn.time_decay", "time_mix_decay.weight"),
    ("self_attn.time_decay_w1", "time_mix_decay_w1.weight"),
    ("self_attn.time_decay_w2", "time_mix_decay_w2.weight"),
    ("self_attn.k_proj.weight", "time_mix_key.weight"),
    ("self_attn.v_proj.weight", "time_mix_value.weight"),
    ("self_attn.q_proj.weight", "time_mix_receptance.weight"),
    ("self_attn.gate.weight", "time_mix_gate.weight"),
    ("self_attn.o_proj.weight", "time_mix_output.weight"),
    ("feed_forward.time_maa_k", "channel_mix_lerp_k.weight"),
    ("feed_forward.time_maa_r", "channel_mix_lerp_r.weight"),
    ("feed_forward.key.weight", "channel_mix_key.weight"),
    (
        "feed_forward.receptance.weight",
        "channel_mix_receptance.weight",
    ),
    ("feed_forward.value.weight", "channel_mix_value.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
];

const RWKV6_QWEN2_EXTRA: [(&str, &str); 6] = [
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("self_attn.k_proj.bias", "time_mix_key.bias"),
    ("self_attn.v_proj.bias", "time_mix_value.bias"),
    ("self_attn.q_proj.bias", "time_mix_receptance.bias"),
    ("self_attn.ln_x.weight", "time_mix_ln.weight"),
];

const RWKV7_BLOCK_TENSORS: [(&str, &str); 49] = [
    ("ln1.weight", "attn_norm.weight"),
    ("ln1.bias", "attn_norm.bias"),
    ("attention_norm.weight", "attn_norm.weight"),
    ("attention_norm.bias", "attn_norm.bias"),
    ("ln2.weight", "attn_norm_2.weight"),
    ("ln2.bias", "attn_norm_2.bias"),
    ("input_layernorm.weight", "attn_norm.weight"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    ("attention.w0", "time_mix_w0.weight"),
    ("attention.w0.weight", "time_mix_w0.weight"),
    ("attention.w1", "time_mix_w1.weight"),
    ("attention.w1.weight", "time_mix_w1.weight"),
    ("attention.w2", "time_mix_w2.weight"),
    ("attention.w2.weight", "time_mix_w2.weight"),
    ("attention.a0", "time_mix_a0.weight"),
    ("attention.a0.weight", "time_mix_a0.weight"),
    ("attention.a1", "time_mix_a1.weight"),
    ("attention.a1.weight", "time_mix_a1.weight"),
    ("attention.a2", "time_mix_a2.weight"),
    ("attention.a2.weight", "time_mix_a2.weight"),
    ("attention.v0", "time_mix_v0.weight"),
    ("attention.v0.weight", "time_mix_v0.weight"),
    ("attention.v1", "time_mix_v1.weight"),
    ("attention.v1.weight", "time_mix_v1.weight"),
    ("attention.v2", "time_mix_v2.weight"),
    ("attention.v2.weight", "time_mix_v2.weight"),
    ("attention.g1", "time_mix_g1.weight"),
    ("attention.g1.weight", "time_mix_g1.weight"),
    ("attention.g2", "time_mix_g2.weight"),
    ("attention.g2.weight", "time_mix_g2.weight"),
    ("attention.k_k", "time_mix_k_k.weight"),
    ("attention.k_a", "time_mix_k_a.weight"),
    ("attention.r_k", "time_mix_r_k.weight"),
    ("attention.key.weight", "time_mix_key.weight"),
    ("attention.k_proj.weight", "time_mix_key.weight"),
    ("attention.value.weight", "time_mix_value.weight"),
    ("attention.v_proj.weight", "time_mix_value.weight"),
    ("attention.receptance.weight", "time_mix_receptance.weight"),
    ("attention.r_proj.weight", "time_mix_receptance.weight"),
    ("attention.q_proj.weight", "time_mix_receptance.weight"),
    ("attention.ln_x.weight", "time_mix_ln.weight"),
    ("attention.ln_x.bias", "time_mix_ln.bias"),
    ("attention.output.weight", "time_mix_output.weight"),
    ("attention.o_proj.weight", "time_mix_output.weight"),
    ("feed_forward.x_k", "channel_mix_lerp_k.weight"),
    ("feed_forward.key.weight", "channel_mix_key.weight"),
    ("feed_forward.value.weight", "channel_mix_value.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
];

const ARWKV7_EXTRA: [(&str, &str); 5] = [
    ("mlp.down_proj.weight", "ffn_down.weight"),
    ("attention.k_proj.bias", "time_mix_key.bias"),
    ("attention.v_proj.bias", "time_mix_value.bias"),
    ("attention.q_proj.bias", "time_mix_receptance.bias"),
    ("attention.o_proj.bias", "time_mix_output.bias"),
];

#[derive(Clone, Copy)]
pub(super) enum RwkvFamily {
    Rwkv6,
    Rwkv6Qwen2,
    Rwkv7,
    Arwkv7,
}

impl RwkvFamily {
    fn gguf_arch(self) -> &'static str {
        match self {
            Self::Rwkv6 => "rwkv6",
            Self::Rwkv6Qwen2 => "rwkv6qwen2",
            Self::Rwkv7 => "rwkv7",
            Self::Arwkv7 => "arwkv7",
        }
    }
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn calc_lora_rank(hidden_size: usize, exponent: f64, multiplier: f64) -> usize {
    let raw = (hidden_size as f64).powf(exponent) * multiplier / 32.0;
    // Python round() uses round-half-to-even.
    let rounded = raw.round_ties_even() as isize;
    rounded.max(1) as usize * 32
}

fn squeeze_all_ones(shape: &[usize]) -> Vec<usize> {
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
    family: RwkvFamily,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let config = flatten_text_config(&checkpoint.config);
    let hp = Hparams::new(config, NO_DEFAULTS);
    let block_count = hp
        .find_count(&["n_layers", "num_hidden_layers", "n_layer", "num_layers"])?
        .context("RWKV config has no layer count")?;
    let hidden_size = hp.count("hidden_size")?;
    let arch = family.gguf_arch();
    let key = |name: &str| format!("{arch}.{name}");

    let mut w = MetadataWriter::default();
    w.string("general.architecture", arch);
    w.string("general.type", "model");
    write_sampling_metadata(&checkpoint.dir, &mut w);

    match family {
        RwkvFamily::Rwkv6 => {
            let head_size = hp.count("head_size")?;
            let eps = hp
                .float(&["layer_norm_epsilon"])
                .context("RWKV6 config has no layer_norm_epsilon")?;
            let rescale = hp.count("rescale_every")?;
            let intermediate = match hp.find_count(&["intermediate_size"])? {
                Some(n) => n,
                None => ((hidden_size * 7) / 2) / 32 * 32,
            };
            let time_mix_extra = if hidden_size == 4096 { 64 } else { 32 };
            let time_decay_extra = if hidden_size == 4096 { 128 } else { 64 };

            w.u32(key("context_length"), RWKV_CONTEXT_LENGTH)?;
            w.u32(key("embedding_length"), hidden_size)?;
            w.u32(key("block_count"), block_count)?;
            w.f32(key("attention.layer_norm_epsilon"), eps);
            w.u32(key("rescale_every_n_layers"), rescale)?;
            w.u32(key("wkv.head_size"), head_size)?;
            w.u32(key("time_mix_extra_dim"), time_mix_extra)?;
            w.u32(key("time_decay_extra_dim"), time_decay_extra)?;
            w.u32(key("feed_forward_length"), intermediate)?;
            w.u32("general.file_type", outtype.file_type() as usize)?;
            w.u32(key("attention.head_count"), 0)?;
        }
        RwkvFamily::Rwkv6Qwen2 => {
            let num_heads = hp.count("num_attention_heads")?;
            let num_kv_heads = hp.count("num_key_value_heads")?;
            let head_size = hidden_size / num_heads;
            let eps = hp
                .float(&["rms_norm_eps"])
                .context("RWKV6Qwen2 config has no rms_norm_eps")?;
            let intermediate = hp.count("intermediate_size")?;
            let time_mix_extra = hp
                .find_count(&["lora_rank_tokenshift"])?
                .unwrap_or(if hidden_size >= 4096 { 64 } else { 32 });
            let time_decay_extra = hp
                .find_count(&["lora_rank_decay"])?
                .unwrap_or(if hidden_size >= 4096 { 128 } else { 64 });

            w.u32(key("context_length"), RWKV_CONTEXT_LENGTH)?;
            w.u32(key("embedding_length"), hidden_size)?;
            w.u32(key("block_count"), block_count)?;
            w.u32(key("wkv.head_size"), head_size)?;
            w.u32(key("time_mix_extra_dim"), time_mix_extra)?;
            w.u32(key("time_decay_extra_dim"), time_decay_extra)?;
            w.u32(key("feed_forward_length"), intermediate)?;
            w.u32("general.file_type", outtype.file_type() as usize)?;
            w.f32(key("attention.layer_norm_rms_epsilon"), eps);
            w.u32(key("token_shift_count"), 1)?;
            w.u32(key("attention.head_count_kv"), num_kv_heads)?;
            w.u32(key("attention.head_count"), 0)?;
        }
        RwkvFamily::Rwkv7 => {
            let head_size = hp
                .find_count(&["head_size", "head_dim"])?
                .context("RWKV7 config has no head_size / head_dim")?;
            let eps = hp
                .float(&["layer_norm_epsilon", "norm_eps"])
                .context("RWKV7 config has no layer_norm_epsilon / norm_eps")?;
            let intermediate = hp
                .find_count(&["intermediate_size"])?
                .unwrap_or(hidden_size * 4);
            let lora_decay = hp
                .find_count(&["lora_rank_decay", "decay_low_rank_dim"])?
                .unwrap_or_else(|| calc_lora_rank(hidden_size, 0.5, 1.8));
            let lora_iclr = hp
                .find_count(&["lora_rank_iclr", "a_low_rank_dim"])?
                .unwrap_or_else(|| calc_lora_rank(hidden_size, 0.5, 1.8));
            let lora_v = hp
                .find_count(&["lora_rank_value_residual_mix", "v_low_rank_dim"])?
                .unwrap_or_else(|| calc_lora_rank(hidden_size, 0.5, 1.3));
            let lora_gate = hp
                .find_count(&["lora_rank_gate", "gate_low_rank_dim"])?
                .unwrap_or_else(|| calc_lora_rank(hidden_size, 0.8, 0.6));

            w.u32(key("context_length"), RWKV_CONTEXT_LENGTH)?;
            w.u32(key("embedding_length"), hidden_size)?;
            w.u32(key("block_count"), block_count)?;
            w.f32(key("attention.layer_norm_epsilon"), eps);
            w.u32(key("wkv.head_size"), head_size)?;
            w.u32(key("attention.decay_lora_rank"), lora_decay)?;
            w.u32(key("attention.iclr_lora_rank"), lora_iclr)?;
            w.u32(key("attention.value_residual_mix_lora_rank"), lora_v)?;
            w.u32(key("attention.gate_lora_rank"), lora_gate)?;
            w.u32(key("feed_forward_length"), intermediate)?;
            w.u32("general.file_type", outtype.file_type() as usize)?;
            w.u32(key("attention.head_count"), 0)?;
        }
        RwkvFamily::Arwkv7 => {
            let head_size = hp.count("head_size")?;
            let eps = hp
                .float(&["rms_norm_eps"])
                .context("ARWKV7 config has no rms_norm_eps")?;
            let intermediate = hp.count("intermediate_size")?;
            let wkv_has_gate = hp
                .get("wkv_has_gate")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let lora_gate = if wkv_has_gate { 128 } else { 0 };

            w.u32(key("context_length"), RWKV_CONTEXT_LENGTH)?;
            w.u32(key("embedding_length"), hidden_size)?;
            w.u32(key("block_count"), block_count)?;
            w.f32(key("attention.layer_norm_rms_epsilon"), eps);
            w.u32(key("wkv.head_size"), head_size)?;
            w.u32(key("attention.decay_lora_rank"), 64)?;
            w.u32(key("attention.iclr_lora_rank"), 64)?;
            w.u32(key("attention.value_residual_mix_lora_rank"), 32)?;
            w.u32(key("attention.gate_lora_rank"), lora_gate)?;
            w.u32(key("feed_forward_length"), intermediate)?;
            w.u32("general.file_type", outtype.file_type() as usize)?;
            w.u32(key("token_shift_count"), 1)?;
            w.u32(key("attention.head_count"), 0)?;
        }
    }

    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;

    let vocab_size = hp.find_count(&["vocab_size"])?;
    match family {
        RwkvFamily::Rwkv6 | RwkvFamily::Rwkv7 => {
            vocab::write_rwkv_vocab(&checkpoint.dir, vocab_size, &mut w)?;
        }
        RwkvFamily::Rwkv6Qwen2 | RwkvFamily::Arwkv7 => {
            vocab::write_auto_vocab(
                &checkpoint.dir,
                vocab_size,
                options.tokenizer_pre.as_deref(),
                &mut w,
            )?;
        }
    }

    let tensors = match family {
        RwkvFamily::Rwkv6 | RwkvFamily::Rwkv6Qwen2 => {
            rwkv6_tensors(checkpoint, &hp, family, hidden_size)?
        }
        RwkvFamily::Rwkv7 | RwkvFamily::Arwkv7 => {
            rwkv7_tensors(checkpoint, &hp, family, hidden_size)?
        }
    };
    Ok(Converted {
        metadata: w.into_entries(),
        tensors,
    })
}

#[allow(clippy::too_many_lines)]
fn rwkv6_tensors(
    checkpoint: &Checkpoint,
    hp: &Hparams,
    family: RwkvFamily,
    hidden_size: usize,
) -> Result<Vec<Emitted>> {
    let rescale = hp.find_count(&["rescale_every"])?.unwrap_or(0);
    let mut out = Vec::new();
    let mut lerps: HashMap<usize, HashMap<String, String>> = HashMap::new();

    for source in &checkpoint.order {
        if should_skip_tensor(source) || is_multimodal_tensor(source) {
            continue;
        }
        if let Some((_, root)) = ROOT_TENSORS.iter().find(|(from, _)| from == source) {
            out.push(Emitted {
                name: (*root).to_string(),
                parts: vec![Part::plain(source)],
                concat_axis1: false,
                op: ValueOp::None,
                shape: checkpoint.shape(source)?.to_vec(),
                role_f32: false,
            });
            continue;
        }

        let rest = source
            .strip_prefix("rwkv.blocks.")
            .or_else(|| source.strip_prefix("model.layers."))
            .with_context(|| format!("can not map RWKV6 tensor `{source}`"))?;
        let (layer_str, suffix) = rest
            .split_once('.')
            .context("an RWKV6 block tensor with no name")?;
        let bid = layer_str.parse::<usize>()?;

        let gguf = RWKV6_BLOCK_TENSORS
            .iter()
            .chain(RWKV6_QWEN2_EXTRA.iter())
            .find(|(from, _)| *from == suffix)
            .map(|(_, to)| *to)
            .with_context(|| format!("can not map RWKV6 tensor `{source}` (suffix `{suffix}`)"))?;

        // Hold time_mix_lerp_{w,k,v,r,g} until all 5 arrive, then emit fused [5, 1, 1, hidden_size].
        if gguf.starts_with("time_mix_lerp_") && gguf != "time_mix_lerp_x.weight" {
            let tag = gguf
                .strip_prefix("time_mix_lerp_")
                .and_then(|s| s.strip_suffix(".weight"))
                .context("unexpected RWKV6 lerp name")?;
            let entry = lerps.entry(bid).or_default();
            entry.insert(tag.to_string(), source.clone());
            if RWKV6_LERP_ORDER.iter().all(|k| entry.contains_key(*k)) {
                let held = lerps.remove(&bid).unwrap_or_default();
                let parts = RWKV6_LERP_ORDER
                    .iter()
                    .map(|k| Part::plain(held[*k].clone()))
                    .collect();
                out.push(Emitted {
                    name: format!("blk.{bid}.time_mix_lerp_fused.weight"),
                    parts,
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: vec![5, 1, 1, hidden_size],
                    role_f32: true,
                });
            }
            continue;
        }

        let mut shape = checkpoint.shape(source)?.to_vec();
        let mut part_op = PartOp::None;
        let is_w12 = matches!(gguf, "time_mix_w1.weight" | "time_mix_w2.weight");
        let is_decay_w12 = matches!(
            gguf,
            "time_mix_decay_w1.weight" | "time_mix_decay_w2.weight"
        );
        if is_w12 || is_decay_w12 {
            let n = shape.len();
            anyhow::ensure!(n >= 2, "{source}: expected >=2D tensor, got {shape:?}");
            shape.swap(n - 2, n - 1);
            part_op = if matches!(family, RwkvFamily::Rwkv6Qwen2) && is_w12 {
                PartOp::Rwkv6Qwen2PermuteW
            } else {
                PartOp::TransposeLast2
            };
        } else if gguf == "time_mix_decay.weight" || gguf.contains("lerp") {
            shape = squeeze_all_ones(&shape);
        }

        let op = if rescale > 0
            && matches!(gguf, "time_mix_output.weight" | "channel_mix_value.weight")
        {
            let shift = i32::try_from(bid / rescale)?;
            if shift > 0 {
                ValueOp::Scale(2.0f32.powi(-shift))
            } else {
                ValueOp::None
            }
        } else {
            ValueOp::None
        };

        let role = gguf.strip_suffix(".weight").unwrap_or_default();
        let role_f32 = F32_ROLES.contains(&role);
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

#[allow(clippy::too_many_lines)]
fn rwkv7_tensors(
    checkpoint: &Checkpoint,
    hp: &Hparams,
    family: RwkvFamily,
    hidden_size: usize,
) -> Result<Vec<Emitted>> {
    let wkv_has_gate = hp
        .get("wkv_has_gate")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let lerp_list: &[&str] = if wkv_has_gate {
        &RWKV7_LERP_GATED
    } else {
        &RWKV7_LERP_UNGATED
    };
    let lora_needs_transpose = !checkpoint.order.iter().any(|n| n.contains("_lora.lora"));

    let mut out = Vec::new();
    let mut lerps: HashMap<usize, HashMap<String, String>> = HashMap::new();

    for source in &checkpoint.order {
        if should_skip_tensor(source) || is_multimodal_tensor(source) {
            continue;
        }
        if let Some((_, root)) = ROOT_TENSORS.iter().find(|(from, _)| from == source) {
            out.push(Emitted {
                name: (*root).to_string(),
                parts: vec![Part::plain(source)],
                concat_axis1: false,
                op: ValueOp::None,
                shape: squeeze_all_ones(checkpoint.shape(source)?),
                role_f32: false,
            });
            continue;
        }

        // Normalize per Rwkv7Model.filter_tensors + modify_tensors.
        let mut name = source
            .replace("blocks", "layers")
            .replace("ffn", "feed_forward")
            .replace("self_attn", "attention")
            .replace("attn", "attention")
            .replace("time_mixer.", "")
            .replace("feed_forward_norm", "ln2")
            .replace("g_norm", "ln_x")
            .replace("_lora.lora.0.weight", "1.weight")
            .replace("_lora.lora.2.weight", "2.weight")
            .replace("_lora.lora.2.bias", "0.weight");
        if let Some(rest) = name.strip_prefix("rwkv.layers.") {
            name = format!("model.layers.{rest}");
        }

        let rest = name.strip_prefix("model.layers.").with_context(|| {
            format!("can not map RWKV7 tensor `{source}` (normalized `{name}`)")
        })?;
        let (layer_str, suffix) = rest
            .split_once('.')
            .context("an RWKV7 block tensor with no name")?;
        let bid = layer_str.parse::<usize>()?;

        // Skip dummy v0/v1/v2 on layer 0 (later mirrored from a0/a1/a2).
        if bid == 0
            && matches!(
                suffix,
                "attention.v0"
                    | "attention.v0.weight"
                    | "attention.v1"
                    | "attention.v1.weight"
                    | "attention.v2"
                    | "attention.v2.weight"
            )
        {
            continue;
        }

        // Handle attention.x_x (already concatenated) and attention.x_{r,w,k,v,a[,g]}.
        if let Some(tag) = suffix.strip_prefix("attention.x_") {
            if tag == "x" {
                out.push(Emitted {
                    name: format!("blk.{bid}.time_mix_lerp_fused.weight"),
                    parts: vec![Part::plain(source)],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: vec![lerp_list.len(), 1, 1, hidden_size],
                    role_f32: true,
                });
            } else {
                let entry = lerps.entry(bid).or_default();
                entry.insert(tag.to_string(), source.clone());
                if lerp_list.iter().all(|k| entry.contains_key(*k)) {
                    let held = lerps.remove(&bid).unwrap_or_default();
                    let parts = lerp_list
                        .iter()
                        .map(|k| Part::plain(held[*k].clone()))
                        .collect();
                    out.push(Emitted {
                        name: format!("blk.{bid}.time_mix_lerp_fused.weight"),
                        parts,
                        concat_axis1: false,
                        op: ValueOp::None,
                        shape: vec![lerp_list.len(), 1, 1, hidden_size],
                        role_f32: true,
                    });
                }
            }
            continue;
        }

        let gguf = if matches!(family, RwkvFamily::Arwkv7) && suffix == "ln2.weight" {
            "ffn_norm.weight"
        } else {
            RWKV7_BLOCK_TENSORS
                .iter()
                .chain(ARWKV7_EXTRA.iter())
                .find(|(from, _)| *from == suffix)
                .map(|(_, to)| *to)
                .with_context(|| {
                    format!("can not map RWKV7 tensor `{source}` (normalized `{name}`)")
                })?
        };

        let mut shape = squeeze_all_ones(checkpoint.shape(source)?);
        let mut part_op = PartOp::None;
        let is_lora_w = matches!(
            gguf,
            "time_mix_w1.weight"
                | "time_mix_w2.weight"
                | "time_mix_a1.weight"
                | "time_mix_a2.weight"
                | "time_mix_v1.weight"
                | "time_mix_v2.weight"
                | "time_mix_g1.weight"
                | "time_mix_g2.weight"
        );
        if lora_needs_transpose && is_lora_w {
            anyhow::ensure!(
                shape.len() == 2,
                "{source}: expected 2D LoRA tensor after squeeze, got {shape:?}"
            );
            shape.swap(0, 1);
            part_op = PartOp::TransposeLast2;
        }
        if gguf.contains("r_k") {
            let total: usize = shape.iter().product();
            shape = vec![total];
        }

        let role = gguf.strip_suffix(".weight").unwrap_or_default();
        let role_f32 = F32_ROLES.contains(&role);
        if bid == 0 && gguf.starts_with("time_mix_a") {
            let v_gguf = gguf.replace("time_mix_a", "time_mix_v");
            let v_role = v_gguf.strip_suffix(".weight").unwrap_or_default();
            out.push(Emitted {
                name: format!("blk.{bid}.{v_gguf}"),
                parts: vec![Part::with_op(source, part_op.clone())],
                concat_axis1: false,
                op: ValueOp::None,
                shape: shape.clone(),
                role_f32: F32_ROLES.contains(&v_role),
            });
        }
        out.push(Emitted {
            name: format!("blk.{bid}.{gguf}"),
            parts: vec![Part::with_op(source, part_op)],
            concat_axis1: false,
            op: ValueOp::None,
            shape,
            role_f32,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calc_lora_rank_rounds_to_multiples_of_32() {
        assert_eq!(calc_lora_rank(2048, 0.5, 1.8), 96);
        assert_eq!(calc_lora_rank(2048, 0.5, 1.3), 64);
        assert_eq!(calc_lora_rank(2048, 0.8, 0.6), 256);
        assert_eq!(calc_lora_rank(32, 0.5, 1.8), 32);
    }
}

//! Gemma 3 (`gemma3`), Gemma 3n (`gemma3n`), and Gemma 4 (`gemma4`) text HF-to-GGUF converters.

use std::collections::BTreeMap;

use anyhow::{Context, Result, bail};
use serde_json::Value as Json;

use super::metadata::{DefaultValue, Hparams, MetadataWriter, count, write_pooling_metadata};
use super::text::{full_rope_params, normalize_rope_parameters, write_text_metadata};
use super::vocab::{
    gemma3_real_vocab_size, write_bpe_vocab_opt, write_gemma4_vocab, write_sentencepiece_vocab,
};
use super::{Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, PartOp, ValueOp};

const QUANTIZATION_VERSION: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GemmaFamily {
    Gemma3,
    Gemma3n,
    Gemma4,
    Gemma4Unified,
}

impl GemmaFamily {
    fn arch_name(self) -> &'static str {
        match self {
            Self::Gemma3 => "gemma3",
            Self::Gemma3n => "gemma3n",
            Self::Gemma4 | Self::Gemma4Unified => "gemma4",
        }
    }

    fn norm_shift_one(self) -> bool {
        matches!(self, Self::Gemma3)
    }
}

const GEMMA3_SLIDING_PERIOD: u64 = 6;

const GEMMA3_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("max_position_embeddings", DefaultValue::Count(131_072)),
    ("num_attention_heads", DefaultValue::Count(8)),
    ("num_key_value_heads", DefaultValue::Count(4)),
    ("head_dim", DefaultValue::Count(256)),
    ("rms_norm_eps", DefaultValue::Float(1e-6)),
    (
        "sliding_window_pattern",
        DefaultValue::Count(GEMMA3_SLIDING_PERIOD),
    ),
    ("sliding_window", DefaultValue::Count(4096)),
    ("rope_theta", DefaultValue::Float(1_000_000.0)),
    ("rope_local_base_freq", DefaultValue::Float(10_000.0)),
];

const GEMMA3N_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(262_400)),
    ("max_position_embeddings", DefaultValue::Count(32_768)),
    ("num_attention_heads", DefaultValue::Count(8)),
    ("num_key_value_heads", DefaultValue::Count(2)),
    ("head_dim", DefaultValue::Count(256)),
    ("rms_norm_eps", DefaultValue::Float(1e-6)),
    ("sliding_window", DefaultValue::Count(512)),
    ("final_logit_softcapping", DefaultValue::Float(30.0)),
    ("altup_active_idx", DefaultValue::Count(0)),
    ("altup_num_inputs", DefaultValue::Count(4)),
    ("hidden_size_per_layer_input", DefaultValue::Count(256)),
    ("num_kv_shared_layers", DefaultValue::Count(0)),
];

const GEMMA4_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("max_position_embeddings", DefaultValue::Count(131_072)),
    ("num_attention_heads", DefaultValue::Count(8)),
    ("num_key_value_heads", DefaultValue::Count(4)),
    ("head_dim", DefaultValue::Count(256)),
    ("rms_norm_eps", DefaultValue::Float(1e-6)),
    ("sliding_window", DefaultValue::Count(512)),
    ("hidden_size_per_layer_input", DefaultValue::Count(256)),
    ("num_kv_shared_layers", DefaultValue::Count(0)),
];

fn merged_text_config(config: &Json) -> Json {
    let mut map = config.as_object().cloned().unwrap_or_default();
    if let Some(text) = config.get("text_config").and_then(Json::as_object) {
        for (k, v) in text {
            map.insert(k.clone(), v.clone());
        }
    }
    Json::Object(map)
}

fn find_gemma4_full_param(hp: &Hparams, top_key: &str, per_layer_key: &str) -> Option<usize> {
    if let Some(v) = hp.get(top_key).and_then(|v| count(&v)) {
        return Some(v);
    }
    let layer_types = hp.get("layer_types")?;
    let types = layer_types.as_array()?;
    let per_layer = hp.get("per_layer_config")?;
    let plc = per_layer.as_object()?;
    for (idx_str, cfg) in plc {
        if let Ok(idx) = idx_str.parse::<usize>()
            && types.get(idx).and_then(Json::as_str) == Some("full_attention")
            && let Some(val) = cfg.get(per_layer_key).and_then(count)
        {
            return Some(val);
        }
    }
    None
}

// Normal(0, 1).icdf(s) matching PyTorch's f32 `erfinv(2*s - 1) * sqrt(2)`.
fn normal_icdf_f32(s: f64) -> f32 {
    let s32 = s as f32;
    if s32 <= 0.0 {
        return f32::NEG_INFINITY;
    }
    if s32 >= 1.0 {
        return f32::INFINITY;
    }
    if s32 == 0.5 {
        return 0.0;
    }
    // Evaluate at the exact f32 argument `2*s32 - 1` in f64 (via Acklam + 1 Halley refinement), then round to f32.
    let x = f64::from(2.0f32 * s32 - 1.0f32);
    let p = 0.5 * (x + 1.0);
    let z = acklam_norm_inv(p);
    let z = refine_norm_inv(z, p);
    // PyTorch computes `erfinv(2*s - 1)` in f32 and multiplies by `sqrt(2)` in f32.
    let erfinv_f32 = (z * std::f64::consts::FRAC_1_SQRT_2) as f32;
    erfinv_f32 * std::f32::consts::SQRT_2
}

fn acklam_norm_inv(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

fn refine_norm_inv(z: f64, p: f64) -> f64 {
    // 1 Newton step using erfc approximation via standard normal CDF.
    let cdf = 0.5 * erfc_f64(-z * std::f64::consts::FRAC_1_SQRT_2);
    let pdf = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
    z - (cdf - p) / pdf
}

fn erfc_f64(x: f64) -> f64 {
    // Chebyshev / Abramowitz-Stegun high-precision erfc via libm-equivalent series (accurate to ~1e-15).
    unsafe extern "C" {
        fn erfc(x: f64) -> f64;
    }
    // SAFETY: `erfc` is a pure C99 libm math function with no side effects.
    unsafe { erfc(x) }
}

pub(super) fn convert(
    checkpoint: &Checkpoint,
    family: GemmaFamily,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let arch = family.arch_name();
    let defaults = match family {
        GemmaFamily::Gemma3 => GEMMA3_DEFAULTS,
        GemmaFamily::Gemma3n => GEMMA3N_DEFAULTS,
        GemmaFamily::Gemma4 | GemmaFamily::Gemma4Unified => GEMMA4_DEFAULTS,
    };
    let hp = Hparams::new(merged_text_config(&checkpoint.config), defaults);
    let block_count = hp.count("num_hidden_layers")?;

    let mut w = MetadataWriter::default();
    write_text_metadata(arch, &checkpoint.dir, &hp, block_count, outtype, &mut w)?;

    let key = |suffix: &str| format!("{arch}.{suffix}");
    let head_dim = hp.find_count(&["head_dim"])?.unwrap_or(256);
    let rope = normalize_rope_parameters(&hp);
    let rope_full = full_rope_params(&rope);
    let rope_theta = rope_full
        .get("rope_theta")
        .and_then(Json::as_f64)
        .unwrap_or(1_000_000.0);

    // Gemma3Model.set_gguf_parameters overrides/appends
    w.u32(
        key("context_length"),
        hp.find_count(&["max_position_embeddings"])?
            .unwrap_or(131_072),
    )?;
    w.u32(
        key("attention.head_count"),
        hp.find_count(&["num_attention_heads"])?.unwrap_or(8),
    )?;
    w.f32(
        key("attention.layer_norm_rms_epsilon"),
        hp.float(&["rms_norm_eps"]).unwrap_or(1e-6),
    );
    w.u32(key("attention.key_length"), head_dim)?;
    w.u32(key("attention.value_length"), head_dim)?;
    w.f32(key("rope.freq_base"), rope_theta);
    if let Some(cap) = hp.float(&["final_logit_softcapping"])
        && cap != 0.0
    {
        w.f32(key("final_logit_softcapping"), cap);
    }
    if hp.find_count(&["sliding_window_pattern"])? != Some(1)
        && let Some(sw) = hp.find_count(&["sliding_window"])?
    {
        w.u32(key("attention.sliding_window"), sw)?;
    }
    w.u32(
        key("attention.head_count_kv"),
        hp.find_count(&["num_key_value_heads"])?.unwrap_or(4),
    )?;

    match family {
        GemmaFamily::Gemma3 => {
            if let Some(period) = hp.find_count(&["sliding_window_pattern"])?
                && ![1, GEMMA3_SLIDING_PERIOD].contains(&(period as u64))
            {
                w.u32(key("attention.sliding_window_pattern"), period)?;
            }
            write_pooling_metadata(&checkpoint.dir, arch, &hp, &mut w)?;
        }
        GemmaFamily::Gemma3n => {
            // `Gemma3nTextConfig` expands scalar `intermediate_size` into a per-layer list.
            if let Some(ff_val) = hp.get("intermediate_size") {
                let ff_arr: Vec<usize> = if let Some(arr) = ff_val.as_array() {
                    arr.iter()
                        .map(|v| count(v).context("non-count entry in `intermediate_size`"))
                        .collect::<Result<_>>()?
                } else if let Some(scalar) = count(&ff_val) {
                    vec![scalar; block_count]
                } else {
                    bail!("unexpected `intermediate_size` value in Gemma 3n config");
                };
                w.i32_array(key("feed_forward_length"), &ff_arr)?;
            }
            w.u32(key("altup.active_idx"), hp.count("altup_active_idx")?)?;
            w.u32(key("altup.num_inputs"), hp.count("altup_num_inputs")?)?;
            w.u32(
                key("embedding_length_per_layer_input"),
                hp.count("hidden_size_per_layer_input")?,
            )?;
            w.u32(
                key("attention.shared_kv_layers"),
                hp.count("num_kv_shared_layers")?,
            )?;
            let sparsity: Vec<f32> = hp
                .get("activation_sparsity_pattern")
                .and_then(|v| v.as_array().cloned())
                .context("Gemma 3n config missing `activation_sparsity_pattern`")?
                .iter()
                .map(|v| {
                    v.as_f64()
                        .map(normal_icdf_f32)
                        .context("non-float entry in `activation_sparsity_pattern`")
                })
                .collect::<Result<Vec<_>>>()?;
            w.f32_array(key("activation_sparsity_scale"), &sparsity);
            let swa_pattern: Vec<bool> = hp
                .get("layer_types")
                .and_then(|v| v.as_array().cloned())
                .context("Gemma 3n config missing `layer_types`")?
                .iter()
                .map(|v| v.as_str() == Some("sliding_attention"))
                .collect();
            w.bool_array(key("attention.sliding_window_pattern"), &swa_pattern);
        }
        GemmaFamily::Gemma4 | GemmaFamily::Gemma4Unified => {
            let shared_kv = hp.count("num_kv_shared_layers")?;
            w.u32(key("attention.shared_kv_layers"), shared_kv)?;
            let ple_dim = hp
                .find_count(&["hidden_size_per_layer_input"])?
                .unwrap_or(0);
            w.u32(key("embedding_length_per_layer_input"), ple_dim)?;
            let swa_pattern: Vec<bool> = hp
                .get("layer_types")
                .and_then(|v| v.as_array().cloned())
                .context("Gemma 4 config missing `layer_types`")?
                .iter()
                .map(|v| v.as_str() == Some("sliding_attention"))
                .collect();
            w.bool_array(key("attention.sliding_window_pattern"), &swa_pattern);

            let head_dim_full = find_gemma4_full_param(&hp, "global_head_dim", "head_dim")
                .context("Gemma 4 config missing `global_head_dim`")?;
            let head_dim_swa = hp.count("head_dim")?;
            w.u32(key("attention.key_length"), head_dim_full)?;
            w.u32(key("attention.value_length"), head_dim_full)?;
            w.u32(key("attention.key_length_swa"), head_dim_swa)?;
            w.u32(key("attention.value_length_swa"), head_dim_swa)?;

            if let Some(exp_ffn) =
                hp.find_count(&["expert_intermediate_size", "moe_intermediate_size"])?
            {
                w.u32(key("expert_feed_forward_length"), exp_ffn)?;
            }

            if hp
                .get("use_double_wide_mlp")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            {
                let n_ff = hp.count("intermediate_size")?;
                let first_shared = block_count.saturating_sub(shared_kv);
                let arr: Vec<usize> = (0..block_count)
                    .map(|il| if il < first_shared { n_ff } else { n_ff * 2 })
                    .collect();
                w.i32_array(key("feed_forward_length"), &arr)?;
            }

            let kv_full_from_global = hp
                .get("attention_k_eq_v")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
                .then(|| hp.get("num_global_key_value_heads").and_then(|v| count(&v)))
                .flatten();
            let kv_full = kv_full_from_global
                .or_else(|| find_gemma4_full_param(&hp, "__none__", "num_key_value_heads"));
            if let Some(kv_full) = kv_full
                && let Some(kv_swa) = hp.find_count(&["num_key_value_heads"])?
            {
                let arr: Vec<usize> = swa_pattern
                    .iter()
                    .map(|&is_swa| if is_swa { kv_swa } else { kv_full })
                    .collect();
                w.i32_array(key("attention.head_count_kv"), &arr)?;
            }

            let partial_swa = rope
                .get("partial_rotary_factor")
                .and_then(Json::as_f64)
                .unwrap_or(1.0);
            let n_rot_swa = (head_dim_swa as f64 * partial_swa) as usize;
            w.u32(key("rope.dimension_count"), head_dim_full)?;
            w.u32(key("rope.dimension_count_swa"), n_rot_swa)?;
            if matches!(family, GemmaFamily::Gemma4Unified) {
                let gen_path = checkpoint.dir.join("generation_config.json");
                if gen_path.is_file()
                    && let Ok(text) = std::fs::read_to_string(&gen_path)
                    && let Ok(gen_cfg) = serde_json::from_str::<Json>(&text)
                    && let Some(arr) = gen_cfg.get("suppress_tokens").and_then(Json::as_array)
                {
                    let ids: Vec<usize> = arr.iter().filter_map(count).collect();
                    if !ids.is_empty() {
                        w.i32_array("tokenizer.ggml.suppress_tokens", &ids)?;
                    }
                }
            }
        }
    }

    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;

    // Vocabulary
    match family {
        GemmaFamily::Gemma3 => {
            if checkpoint.dir.join("tokenizer.model").is_file() {
                write_sentencepiece_vocab(
                    &checkpoint.dir,
                    hp.find_count(&["vocab_size"])?,
                    &mut w,
                )?;
                w.bool("tokenizer.ggml.add_space_prefix", false);
            } else {
                write_bpe_vocab_opt(
                    &checkpoint.dir,
                    hp.find_count(&["vocab_size"])?,
                    1,
                    options.tokenizer_pre.as_deref(),
                    &mut w,
                )?;
            }
        }
        GemmaFamily::Gemma3n => {
            let vocab_size = hp.find_count(&["vocab_size"])?;
            if checkpoint.dir.join("tokenizer.model").is_file() {
                write_sentencepiece_vocab(&checkpoint.dir, vocab_size, &mut w)?;
                w.bool("tokenizer.ggml.add_space_prefix", false);
            } else {
                write_bpe_vocab_opt(
                    &checkpoint.dir,
                    vocab_size,
                    1,
                    options.tokenizer_pre.as_deref(),
                    &mut w,
                )?;
            }
        }
        GemmaFamily::Gemma4 | GemmaFamily::Gemma4Unified => {
            write_gemma4_vocab(&checkpoint.dir, &mut w)?;
        }
    }

    let tensors = collect_tensors(checkpoint, family, &hp)?;
    Ok(Converted {
        metadata: w.into_entries(),
        tensors,
    })
}

fn collect_tensors(
    checkpoint: &Checkpoint,
    family: GemmaFamily,
    hp: &Hparams,
) -> Result<Vec<Emitted>> {
    let mut emitted = Vec::new();

    // Gemma 4 proportional RoPE frequency factors for full-attention layers (generated first).
    if matches!(family, GemmaFamily::Gemma4 | GemmaFamily::Gemma4Unified) {
        let rope_full = hp
            .get("rope_parameters")
            .and_then(|r| r.get("full_attention").cloned())
            .context("Gemma 4 config missing `rope_parameters.full_attention`")?;
        if rope_full.get("rope_type").and_then(Json::as_str) != Some("proportional") {
            bail!("Gemma 4 expects `rope_parameters.full_attention.rope_type = \"proportional\"`");
        }
        let head_dim_full = find_gemma4_full_param(hp, "global_head_dim", "head_dim")
            .context("Gemma 4 missing `global_head_dim`")?;
        let partial = rope_full
            .get("partial_rotary_factor")
            .and_then(Json::as_f64)
            .context("Gemma 4 missing `partial_rotary_factor`")?;
        let n_rot = (head_dim_full as f64 * partial / 2.0) as usize;
        let n_unrot = head_dim_full / 2 - n_rot;
        let mut freqs = vec![1.0f32; n_rot];
        freqs.extend(std::iter::repeat_n(1e30f32, n_unrot));
        emitted.push(Emitted {
            name: "rope_freqs.weight".to_string(),
            parts: Vec::new(),
            concat_axis1: false,
            op: ValueOp::Generated(freqs),
            shape: vec![head_dim_full / 2],
            role_f32: true,
        });
    }

    let real_vocab = if matches!(
        family,
        GemmaFamily::Gemma3 | GemmaFamily::Gemma4 | GemmaFamily::Gemma4Unified
    ) {
        Some(gemma3_real_vocab_size(&checkpoint.dir)?)
    } else {
        None
    };
    let gemma3n_vocab = if matches!(family, GemmaFamily::Gemma3n) {
        Some(hp.find_count(&["vocab_size"])?.unwrap_or(262_400))
    } else {
        None
    };

    let mut altup_proj: BTreeMap<usize, String> = BTreeMap::new();
    let mut altup_unembd: BTreeMap<usize, String> = BTreeMap::new();

    for raw_name in &checkpoint.order {
        if is_non_text_tensor(raw_name) {
            continue;
        }
        let norm_name = strip_text_prefix(raw_name);
        let shape = checkpoint.shape(raw_name)?.to_vec();

        // Gemma 3n stacked AltUp projections (emitted when all 3 arrive).
        if matches!(family, GemmaFamily::Gemma3n) {
            if let Some(rest) = norm_name.strip_prefix("model.altup_projections.")
                && let Some((idx_s, "weight")) = rest.split_once('.')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                altup_proj.insert(idx, raw_name.clone());
                if altup_proj.len() == 3 {
                    let parts: Vec<Part> = (0..3)
                        .map(|i| Part::plain(altup_proj[&i].clone()))
                        .collect();
                    let mut out_shape = vec![3];
                    out_shape.extend_from_slice(&shape);
                    emitted.push(Emitted {
                        name: "altup_proj.weight".to_string(),
                        parts,
                        concat_axis1: false,
                        op: ValueOp::None,
                        shape: out_shape,
                        role_f32: false,
                    });
                }
                continue;
            }
            if let Some(rest) = norm_name.strip_prefix("model.altup_unembed_projections.")
                && let Some((idx_s, "weight")) = rest.split_once('.')
                && let Ok(idx) = idx_s.parse::<usize>()
            {
                altup_unembd.insert(idx, raw_name.clone());
                if altup_unembd.len() == 3 {
                    let parts: Vec<Part> = (0..3)
                        .map(|i| Part::plain(altup_unembd[&i].clone()))
                        .collect();
                    let mut out_shape = vec![3];
                    out_shape.extend_from_slice(&shape);
                    emitted.push(Emitted {
                        name: "altup_unembd_proj.weight".to_string(),
                        parts,
                        concat_axis1: false,
                        op: ValueOp::None,
                        shape: out_shape,
                        role_f32: false,
                    });
                }
                continue;
            }
        }

        let Some((gguf_name, role_f32)) = map_tensor_name(&norm_name, family) else {
            bail!("Gemma converter: unrecognized tensor `{raw_name}` (normalized `{norm_name}`)");
        };

        // Embedding OOV trimming (Gemma 3 / 4) or zero-padding (Gemma 3n)
        let (part, out_shape) = if norm_name == "model.embed_tokens.weight" {
            if let Some(target_vocab) = gemma3n_vocab {
                if shape[0] < target_vocab {
                    let mut padded = shape.clone();
                    padded[0] = target_vocab;
                    (
                        Part::with_op(raw_name.clone(), PartOp::PadAxis0 { rows: target_vocab }),
                        padded,
                    )
                } else {
                    (Part::plain(raw_name.clone()), shape)
                }
            } else if let Some(n_real) = real_vocab
                && shape[0] > n_real
            {
                let mut trimmed = shape.clone();
                trimmed[0] = n_real;
                (
                    Part::with_op(
                        raw_name.clone(),
                        PartOp::SliceAxis0 {
                            start: 0,
                            len: n_real,
                        },
                    ),
                    trimmed,
                )
            } else {
                (Part::plain(raw_name.clone()), shape)
            }
        } else if matches!(family, GemmaFamily::Gemma3n)
            && norm_name == "model.embed_tokens_per_layer.weight"
            && let Some(target_vocab) = gemma3n_vocab
            && shape[0] < target_vocab
        {
            let mut padded = shape.clone();
            padded[0] = target_vocab;
            (
                Part::with_op(raw_name.clone(), PartOp::PadAxis0 { rows: target_vocab }),
                padded,
            )
        } else {
            (Part::plain(raw_name.clone()), shape)
        };

        let op = if family.norm_shift_one() && norm_name.ends_with("norm.weight") {
            ValueOp::AddOne
        } else {
            ValueOp::None
        };

        emitted.push(Emitted {
            name: gguf_name,
            parts: vec![part],
            concat_axis1: false,
            op,
            shape: out_shape,
            role_f32,
        });
    }

    Ok(emitted)
}

fn is_non_text_tensor(name: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "vision_tower.",
        "model.vision_tower.",
        "vision_embedder.",
        "model.vision_embedder.",
        "multi_modal_projector.",
        "model.multi_modal_projector.",
        "embed_vision.",
        "model.embed_vision.",
        "audio_tower.",
        "model.audio_tower.",
        "embed_audio.",
        "model.embed_audio.",
    ];
    PREFIXES.iter().any(|p| name.starts_with(p))
}

fn strip_text_prefix(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("model.language_model.") {
        format!("model.{rest}")
    } else if let Some(rest) = name.strip_prefix("language_model.") {
        rest.to_string()
    } else {
        name.to_string()
    }
}

fn map_tensor_name(name: &str, family: GemmaFamily) -> Option<(String, bool)> {
    match name {
        "model.embed_tokens.weight" => return Some(("token_embd.weight".into(), false)),
        "model.norm.weight" => return Some(("output_norm.weight".into(), true)),
        "lm_head.weight" => return Some(("output.weight".into(), false)),
        "model.embed_tokens_per_layer.weight" => {
            return Some(("per_layer_token_embd.weight".into(), false));
        }
        "model.per_layer_model_projection.weight" => {
            return Some(("per_layer_model_proj.weight".into(), false));
        }
        "model.per_layer_projection_norm.weight" => {
            return Some(("per_layer_proj_norm.weight".into(), true));
        }
        _ => {}
    }

    let rest = name.strip_prefix("model.layers.")?;
    let (bid, tail) = rest.split_once('.')?;
    let (mapped, role_f32): (&str, bool) = match tail {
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
        // PLE (Gemma 3n & Gemma 4)
        "per_layer_input_gate.weight" => ("inp_gate.weight", false),
        "per_layer_projection.weight" => ("proj.weight", false),
        "post_per_layer_input_norm.weight" => ("post_norm.weight", true),
        // AltUp & LAUREL (Gemma 3n)
        "altup.correct_output_scale" | "altup.correct_output_scale.weight" => {
            ("altup_correct_scale.weight", true)
        }
        "altup.correction_coefs.weight" => ("altup_correct_coef.weight", true),
        "altup.prediction_coefs.weight" => ("altup_predict_coef.weight", true),
        "altup.modality_router.weight" => ("altup_router.weight", false),
        "altup.router_norm.weight" => ("altup_router_norm.weight", true),
        "laurel.linear_left.weight" => ("laurel_l.weight", false),
        "laurel.linear_right.weight" => ("laurel_r.weight", false),
        "laurel.post_laurel_norm.weight" => ("laurel_post_norm.weight", true),
        // Gemma 4 extras (dense + MoE)
        "layer_scalar" | "layer_scalar.weight" => ("layer_output_scale.weight", true),
        "pre_feedforward_layernorm_2.weight" => ("pre_ffw_norm_2.weight", true),
        "post_feedforward_layernorm_1.weight" => ("post_ffw_norm_1.weight", true),
        "post_feedforward_layernorm_2.weight" => ("post_ffw_norm_2.weight", true),
        "router.proj.weight" => ("ffn_gate_inp.weight", true),
        "router.scale" => ("ffn_gate_inp.scale", true),
        "router.per_expert_scale" => ("ffn_down_exps.scale", true),
        "experts.gate_up_proj" | "experts.gate_up_proj.weight" => {
            ("ffn_gate_up_exps.weight", false)
        }
        "experts.down_proj" | "experts.down_proj.weight" => ("ffn_down_exps.weight", false),
        _ => {
            let _ = family;
            return None;
        }
    };
    Some((format!("blk.{bid}.{mapped}"), role_f32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf_convert::HfGgufSource;
    use inference_quant::requantize::RequantizeSource;
    use inference_tensor::quantized::gguf_file::Value;
    use inference_tensor::{Device, Tensor};
    use serde_json::json;
    use std::collections::HashMap;

    fn write_safetensors(dir: &std::path::Path, entries: &[(&str, Vec<usize>, Vec<f32>)]) {
        let map: HashMap<String, Tensor> = entries
            .iter()
            .map(|(name, shape, data)| {
                let t = Tensor::from_vec(data.clone(), shape.as_slice(), &Device::Cpu).unwrap();
                ((*name).to_string(), t)
            })
            .collect();
        inference_tensor::safetensors::save(&map, dir.join("model.safetensors")).unwrap();
    }

    fn write_minimal_gemma4_tokenizer(dir: &std::path::Path) {
        let vocab = json!({
            "<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3,
            "<0x00>": 4, "<0x0A>": 5, "a": 6, "b": 7, "ab": 8,
            "<|channel>": 9, "<channel|>": 10, "<|turn>": 11
        });
        let mk_added = |id: u64, content: &str| {
            json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        };
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_string(&json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "normalizer": null,
                "pre_tokenizer": null,
                "post_processor": null,
                "added_tokens": [
                    mk_added(0, "<pad>"),
                    mk_added(1, "<eos>"),
                    mk_added(2, "<bos>"),
                    mk_added(3, "<unk>"),
                    mk_added(9, "<|channel>"),
                    mk_added(10, "<channel|>"),
                    mk_added(11, "<|turn>")
                ],
                "decoder": {"type": "Sequence", "decoders": []},
                "model": {
                    "type": "BPE",
                    "dropout": null,
                    "unk_token": "<unk>",
                    "continuing_subword_prefix": "",
                    "end_of_word_suffix": "",
                    "fuse_unk": false,
                    "byte_fallback": true,
                    "ignore_merges": false,
                    "vocab": vocab,
                    "merges": [["a", "b"]]
                }
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::to_string(&json!({
                "tokenizer_class": "TokenizersBackend",
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "unk_token": "<unk>",
                "pad_token": "<pad>",
                "extra_special_tokens": ["<|turn>"]
            }))
            .unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn normal_icdf_f32_matches_pytorch_bits() {
        assert_eq!(normal_icdf_f32(0.0).to_bits(), 0xff80_0000);
        assert_eq!(normal_icdf_f32(0.5).to_bits(), 0x0000_0000);
        assert_eq!(normal_icdf_f32(0.9).to_bits(), 0x3fa4_09e1);
        assert_eq!(normal_icdf_f32(0.95).to_bits(), 0x3fd2_8a90);
        assert_eq!(normal_icdf_f32(0.99).to_bits(), 0x4014_e2e4);
        assert_eq!(normal_icdf_f32(1.0).to_bits(), 0x7f80_0000);
    }

    #[test]
    fn gemma3_trims_oov_embeddings_and_shifts_norms() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_gemma4_tokenizer(dir.path());
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_string(&json!({
                "architectures": ["Gemma3ForCausalLM"],
                "vocab_size": 12,
                "hidden_size": 4,
                "intermediate_size": 8,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 2,
                "max_position_embeddings": 128,
                "sliding_window": 32,
                "sliding_window_pattern": 2,
                "final_logit_softcapping": 30.0
            }))
            .unwrap(),
        )
        .unwrap();
        write_safetensors(
            dir.path(),
            &[
                ("model.embed_tokens.weight", vec![22, 4], vec![0.1; 88]),
                ("model.norm.weight", vec![4], vec![0.25, -0.5, 0.0, 1.0]),
                (
                    "model.layers.0.input_layernorm.weight",
                    vec![4],
                    vec![0.0; 4],
                ),
                (
                    "model.layers.0.post_attention_layernorm.weight",
                    vec![4],
                    vec![0.0; 4],
                ),
                (
                    "model.layers.0.pre_feedforward_layernorm.weight",
                    vec![4],
                    vec![0.0; 4],
                ),
                (
                    "model.layers.0.post_feedforward_layernorm.weight",
                    vec![4],
                    vec![0.0; 4],
                ),
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    vec![4, 4],
                    vec![0.1; 16],
                ),
                (
                    "model.layers.0.self_attn.k_proj.weight",
                    vec![2, 4],
                    vec![0.1; 8],
                ),
                (
                    "model.layers.0.self_attn.v_proj.weight",
                    vec![2, 4],
                    vec![0.1; 8],
                ),
                (
                    "model.layers.0.self_attn.o_proj.weight",
                    vec![4, 4],
                    vec![0.1; 16],
                ),
                (
                    "model.layers.0.self_attn.q_norm.weight",
                    vec![2],
                    vec![0.5, 0.5],
                ),
                (
                    "model.layers.0.self_attn.k_norm.weight",
                    vec![2],
                    vec![0.5, 0.5],
                ),
                (
                    "model.layers.0.mlp.gate_proj.weight",
                    vec![8, 4],
                    vec![0.1; 32],
                ),
                (
                    "model.layers.0.mlp.up_proj.weight",
                    vec![8, 4],
                    vec![0.1; 32],
                ),
                (
                    "model.layers.0.mlp.down_proj.weight",
                    vec![4, 8],
                    vec![0.1; 32],
                ),
            ],
        );
        let source = HfGgufSource::open(
            dir.path(),
            &ConvertOptions {
                outtype: Some(FloatType::F32),
                tokenizer_pre: Some("default".into()),
            },
        )
        .unwrap();
        let period = source
            .header()
            .metadata
            .get("gemma3.attention.sliding_window_pattern");
        assert_eq!(period.unwrap().to_u32().unwrap(), 2);
        // `len(vocab) + len(added_tokens) = 12 + 7 = 19`, so 22 rows trim to 19.
        assert_eq!(
            source.header().tensor_infos["token_embd.weight"]
                .shape
                .dims(),
            &[19, 4]
        );
        let mut buf = vec![0u8; 16];
        source.read("output_norm.weight", 0, &mut buf).unwrap();
        let vals: Vec<f32> = buf
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(vals, vec![1.25, 0.5, 1.0, 2.0]);
    }

    #[test]
    fn gemma3n_pads_embeddings_and_stacks_altup() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_gemma4_tokenizer(dir.path());
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_string(&json!({
                "architectures": ["Gemma3nForConditionalGeneration"],
                "text_config": {
                    "vocab_size": 16,
                    "hidden_size": 4,
                    "hidden_size_per_layer_input": 2,
                    "intermediate_size": 8,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 2,
                    "altup_active_idx": 0,
                    "altup_num_inputs": 4,
                    "num_kv_shared_layers": 0,
                    "activation_sparsity_pattern": [0.95],
                    "layer_types": ["sliding_attention"]
                }
            }))
            .unwrap(),
        )
        .unwrap();
        write_safetensors(
            dir.path(),
            &[
                (
                    "model.language_model.embed_tokens.weight",
                    vec![12, 4],
                    vec![1.0; 48],
                ),
                (
                    "model.language_model.embed_tokens_per_layer.weight",
                    vec![12, 2],
                    vec![1.0; 24],
                ),
                (
                    "model.language_model.altup_projections.0.weight",
                    vec![4, 4],
                    vec![0.1; 16],
                ),
                (
                    "model.language_model.altup_projections.1.weight",
                    vec![4, 4],
                    vec![0.2; 16],
                ),
                (
                    "model.language_model.altup_projections.2.weight",
                    vec![4, 4],
                    vec![0.3; 16],
                ),
                ("model.language_model.norm.weight", vec![4], vec![1.0; 4]),
            ],
        );
        let source = HfGgufSource::open(
            dir.path(),
            &ConvertOptions {
                outtype: Some(FloatType::F32),
                tokenizer_pre: Some("default".into()),
            },
        )
        .unwrap();
        assert_eq!(
            source.header().tensor_infos["token_embd.weight"]
                .shape
                .dims(),
            &[16, 4]
        );
        assert_eq!(
            source.header().tensor_infos["per_layer_token_embd.weight"]
                .shape
                .dims(),
            &[16, 2]
        );
        assert_eq!(
            source.header().tensor_infos["altup_proj.weight"]
                .shape
                .dims(),
            &[3, 4, 4]
        );
        assert!(matches!(
            source.header().metadata.get("gemma3n.feed_forward_length"),
            Some(Value::Array(_))
        ));
    }

    #[test]
    fn gemma4_writes_gemma4_vocab_rope_freqs_and_double_wide_mlp() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_gemma4_tokenizer(dir.path());
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_string(&json!({
                "architectures": ["Gemma4ForConditionalGeneration"],
                "text_config": {
                    "vocab_size": 12,
                    "hidden_size": 4,
                    "hidden_size_per_layer_input": 2,
                    "intermediate_size": 8,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "num_global_key_value_heads": 1,
                    "attention_k_eq_v": true,
                    "head_dim": 4,
                    "global_head_dim": 8,
                    "num_kv_shared_layers": 1,
                    "use_double_wide_mlp": true,
                    "layer_types": ["sliding_attention", "full_attention"],
                    "rope_parameters": {
                        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                        "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.5}
                    }
                }
            }))
            .unwrap(),
        )
        .unwrap();
        write_safetensors(
            dir.path(),
            &[
                (
                    "model.language_model.embed_tokens.weight",
                    vec![12, 4],
                    vec![0.1; 48],
                ),
                ("model.language_model.norm.weight", vec![4], vec![1.0; 4]),
            ],
        );
        let source = HfGgufSource::open(
            dir.path(),
            &ConvertOptions {
                outtype: Some(FloatType::F32),
                tokenizer_pre: None,
            },
        )
        .unwrap();
        assert!(matches!(
            source.header().metadata.get("tokenizer.ggml.model"),
            Some(Value::String(s)) if s == "gemma4"
        ));
        let i32s = |key: &str| -> Vec<i32> {
            let Some(Value::Array(arr)) = source.header().metadata.get(key) else {
                panic!("missing {key}");
            };
            arr.iter()
                .map(|v| match v {
                    Value::I32(x) => *x,
                    _ => panic!("expected i32 in {key}"),
                })
                .collect()
        };
        assert_eq!(i32s("gemma4.feed_forward_length"), vec![8, 16]);
        assert_eq!(i32s("gemma4.attention.head_count_kv"), vec![2, 1]);
        // Verify visible chat token `<|channel>` (id 9) is USER_DEFINED (4), `<|turn>` (id 11) is CONTROL (3),
        // and `<0x00>` (id 4) is BYTE (6).
        let types = i32s("tokenizer.ggml.token_type");
        assert_eq!(types[4], 6);
        assert_eq!(types[9], 4);
        assert_eq!(types[11], 3);
        // Verify proportional rope_freqs.weight = [1.0, 1.0, 1e30, 1e30].
        let mut buf = vec![0u8; 16];
        source.read("rope_freqs.weight", 0, &mut buf).unwrap();
        let freqs: Vec<f32> = buf
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(freqs, vec![1.0, 1.0, 1e30, 1e30]);
    }
}

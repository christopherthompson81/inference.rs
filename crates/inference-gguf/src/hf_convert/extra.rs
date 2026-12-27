//! HF-to-GGUF converters for Nemotron, DBRX, Arctic, Talkie, OpenELM, DeciLM, PLM and HRM-Text.

use anyhow::{Context, Result};
use serde_json::Value as Json;

use super::metadata::{Hparams, MetadataWriter};
use super::{
    Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, PartOp, ValueOp, vocab,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExtraFamily {
    Nemotron,
    Dbrx,
    Arctic,
    Talkie,
    OpenElm,
    Deci,
    Plm,
    HrmText,
}

fn float(hp: &Hparams, key: &str, default: f64) -> f64 {
    hp.get(key).and_then(|v| v.as_f64()).unwrap_or(default)
}

fn emitted(checkpoint: &Checkpoint, source: &str, name: String) -> Result<Emitted> {
    Ok(Emitted {
        parts: vec![Part::plain(source)],
        concat_axis1: false,
        op: ValueOp::None,
        shape: checkpoint.shape(source)?.to_vec(),
        role_f32: false,
        name,
    })
}

fn emitted_f32(checkpoint: &Checkpoint, source: &str, name: String) -> Result<Emitted> {
    let mut e = emitted(checkpoint, source, name)?;
    e.role_f32 = true;
    Ok(e)
}

fn bool_or(hp: &Hparams, key: &str, default: bool) -> bool {
    hp.get(key).and_then(|v| v.as_bool()).unwrap_or(default)
}

fn add_vocab(
    checkpoint: &Checkpoint,
    hp: &Hparams,
    options: &ConvertOptions,
    w: &mut MetadataWriter,
) -> Result<()> {
    let vocab_size = hp.find_count(&["vocab_size"])?;
    vocab::write_auto_vocab(
        &checkpoint.dir,
        vocab_size,
        options.tokenizer_pre.as_deref(),
        w,
    )
}

pub(crate) fn convert(
    checkpoint: &Checkpoint,
    family: ExtraFamily,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let hp = Hparams::new(checkpoint.config.clone(), &[]);
    let mut w = MetadataWriter::default();
    let tensors = match family {
        ExtraFamily::Nemotron => convert_nemotron(checkpoint, &hp, outtype, &mut w)?,
        ExtraFamily::Dbrx => convert_dbrx(checkpoint, &hp, outtype, &mut w)?,
        ExtraFamily::Arctic => convert_arctic(checkpoint, &hp, outtype, &mut w)?,
        ExtraFamily::Talkie => convert_talkie(checkpoint, &hp, outtype, &mut w)?,
        ExtraFamily::OpenElm => convert_openelm(checkpoint, &hp, outtype, &mut w)?,
        ExtraFamily::Deci => convert_deci(checkpoint, &hp, outtype, &mut w)?,
        ExtraFamily::Plm => convert_plm(checkpoint, &hp, outtype, &mut w)?,
        ExtraFamily::HrmText => convert_hrm_text(checkpoint, &hp, outtype, &mut w)?,
    };
    w.u32("general.quantization_version", 2)?;
    add_vocab(checkpoint, &hp, options, &mut w)?;
    Ok(Converted {
        metadata: w.into_entries(),
        tensors,
    })
}

fn convert_nemotron(
    checkpoint: &Checkpoint,
    hp: &Hparams,
    outtype: FloatType,
    w: &mut MetadataWriter,
) -> Result<Vec<Emitted>> {
    let hidden = hp.count("hidden_size")?;
    let heads = hp.count("num_attention_heads")?;
    let kv = hp.find_count(&["num_key_value_heads"])?.unwrap_or(heads);
    let head_dim = hp.find_count(&["head_dim"])?.unwrap_or(hidden / heads);
    let partial = float(hp, "partial_rotary_factor", 1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    let rot_dim = (head_dim as f64 * partial).round() as usize;
    let eps = float(hp, "norm_eps", 1e-5);

    w.string("general.architecture", "nemotron");
    w.string("general.type", "model");
    w.u32("nemotron.block_count", hp.count("num_hidden_layers")?)?;
    w.u32(
        "nemotron.context_length",
        hp.count("max_position_embeddings")?,
    )?;
    w.u32("nemotron.embedding_length", hidden)?;
    w.u32(
        "nemotron.feed_forward_length",
        hp.count("intermediate_size")?,
    )?;
    w.u32("nemotron.attention.head_count", heads)?;
    w.u32("nemotron.attention.head_count_kv", kv)?;
    w.f32("nemotron.rope.freq_base", float(hp, "rope_theta", 10_000.0));
    w.f32("nemotron.attention.layer_norm_rms_epsilon", eps);
    w.u32("nemotron.attention.key_length", head_dim)?;
    w.u32("nemotron.attention.value_length", head_dim)?;
    w.u32("general.file_type", outtype.file_type() as usize)?;
    w.u32("nemotron.vocab_size", hp.count("vocab_size")?)?;
    w.f32("nemotron.attention.layer_norm_epsilon", eps);
    w.u32("nemotron.rope.dimension_count", rot_dim)?;
    w.string("nemotron.rope.scaling.type", "none");

    let tied = bool_or(hp, "tie_word_embeddings", false);
    let mut out = Vec::new();
    for source in &checkpoint.order {
        if tied && source == "lm_head.weight" {
            continue;
        }
        let gguf = match source.as_str() {
            "model.embed_tokens.weight" => "token_embd.weight".to_string(),
            "lm_head.weight" => "output.weight".to_string(),
            "model.norm.weight" => "output_norm.weight".to_string(),
            "model.norm.bias" => "output_norm.bias".to_string(),
            other => {
                let rest = other
                    .strip_prefix("model.layers.")
                    .with_context(|| format!("unexpected nemotron tensor `{other}`"))?;
                let (layer, tail) = rest.split_once('.').context("missing layer")?;
                let mapped = match tail {
                    "input_layernorm.weight" => "attn_norm.weight",
                    "input_layernorm.bias" => "attn_norm.bias",
                    "post_attention_layernorm.weight" => "ffn_norm.weight",
                    "post_attention_layernorm.bias" => "ffn_norm.bias",
                    "self_attn.q_proj.weight" => "attn_q.weight",
                    "self_attn.k_proj.weight" => "attn_k.weight",
                    "self_attn.v_proj.weight" => "attn_v.weight",
                    "self_attn.o_proj.weight" => "attn_output.weight",
                    "mlp.up_proj.weight" => "ffn_up.weight",
                    "mlp.down_proj.weight" => "ffn_down.weight",
                    _ => anyhow::bail!("unexpected nemotron tensor `{other}`"),
                };
                format!("blk.{layer}.{mapped}")
            }
        };
        let mut e = emitted(checkpoint, source, gguf)?;
        if e.name.ends_with("norm.weight") {
            e.op = ValueOp::AddOne;
        }
        out.push(e);
    }
    Ok(out)
}

fn convert_dbrx(
    checkpoint: &Checkpoint,
    hp: &Hparams,
    outtype: FloatType,
    w: &mut MetadataWriter,
) -> Result<Vec<Emitted>> {
    let attn = hp.get("attn_config").context("missing attn_config")?;
    let ffn = hp.get("ffn_config").context("missing ffn_config")?;
    let hidden = hp.count("d_model")?;
    let heads = hp.count("n_heads")?;
    let kv = attn
        .get("kv_n_heads")
        .and_then(super::metadata::count)
        .unwrap_or(heads);
    let ff = ffn
        .get("ffn_hidden_size")
        .and_then(super::metadata::count)
        .context("missing ffn_hidden_size")?;
    let experts = ffn
        .get("moe_num_experts")
        .and_then(super::metadata::count)
        .context("missing moe_num_experts")?;
    let top_k = ffn
        .get("moe_top_k")
        .and_then(super::metadata::count)
        .context("missing moe_top_k")?;

    w.string("general.architecture", "dbrx");
    w.string("general.type", "model");
    w.u32("dbrx.block_count", hp.count("n_layers")?)?;
    w.u32("dbrx.context_length", hp.count("max_seq_len")?)?;
    w.u32("dbrx.embedding_length", hidden)?;
    w.u32("dbrx.feed_forward_length", ff)?;
    w.u32("dbrx.attention.head_count", heads)?;
    w.u32("dbrx.attention.head_count_kv", kv)?;
    if let Some(theta) = attn.get("rope_theta").and_then(Json::as_f64) {
        w.f32("dbrx.rope.freq_base", theta);
    }
    if let Some(clip) = attn.get("clip_qkv").and_then(Json::as_f64) {
        w.f32("dbrx.attention.clamp_kqv", clip);
    }
    w.u32("dbrx.expert_count", experts)?;
    w.u32("dbrx.expert_used_count", top_k)?;
    w.f32("dbrx.attention.layer_norm_epsilon", 1e-5);
    w.u32("general.file_type", outtype.file_type() as usize)?;

    let mut out = Vec::new();
    for source in &checkpoint.order {
        match source.as_str() {
            "transformer.wte.weight" => {
                out.push(emitted(checkpoint, source, "token_embd.weight".into())?)
            }
            "transformer.norm_f.weight" => {
                out.push(emitted(checkpoint, source, "output_norm.weight".into())?)
            }
            "lm_head.weight" => out.push(emitted(checkpoint, source, "output.weight".into())?),
            other => {
                let rest = other
                    .strip_prefix("transformer.blocks.")
                    .with_context(|| format!("unexpected dbrx tensor `{other}`"))?;
                let (layer, tail) = rest.split_once('.').context("missing layer")?;
                match tail {
                    "norm_attn_norm.norm_1.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.attn_norm.weight"),
                    )?),
                    "norm_attn_norm.norm_2.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.attn_output_norm.weight"),
                    )?),
                    "norm_attn_norm.attn.Wqkv.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.attn_qkv.weight"),
                    )?),
                    "norm_attn_norm.attn.out_proj.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.attn_output.weight"),
                    )?),
                    "ffn.router.layer.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.ffn_gate_inp.weight"),
                    )?),
                    "ffn.experts.mlp.w1" => out.push(Emitted {
                        name: format!("blk.{layer}.ffn_gate_exps.weight"),
                        parts: vec![Part::plain(source)],
                        concat_axis1: false,
                        op: ValueOp::None,
                        shape: vec![experts, ff, hidden],
                        role_f32: false,
                    }),
                    "ffn.experts.mlp.v1" => out.push(Emitted {
                        name: format!("blk.{layer}.ffn_up_exps.weight"),
                        parts: vec![Part::plain(source)],
                        concat_axis1: false,
                        op: ValueOp::None,
                        shape: vec![experts, ff, hidden],
                        role_f32: false,
                    }),
                    "ffn.experts.mlp.w2" => out.push(Emitted {
                        name: format!("blk.{layer}.ffn_down_exps.weight"),
                        parts: vec![Part::with_op(
                            source,
                            PartOp::ReshapeAndTransposeLast2 {
                                shape: [experts, ff, hidden],
                            },
                        )],
                        concat_axis1: false,
                        op: ValueOp::None,
                        shape: vec![experts, hidden, ff],
                        role_f32: false,
                    }),
                    _ => anyhow::bail!("unexpected dbrx tensor `{other}`"),
                }
            }
        }
    }
    Ok(out)
}

fn convert_arctic(
    checkpoint: &Checkpoint,
    hp: &Hparams,
    outtype: FloatType,
    w: &mut MetadataWriter,
) -> Result<Vec<Emitted>> {
    let hidden = hp.count("hidden_size")?;
    let heads = hp.count("num_attention_heads")?;
    let kv = hp.find_count(&["num_key_value_heads"])?.unwrap_or(heads);
    let head_dim = hidden / heads;
    let experts = hp.count("num_local_experts")?;

    w.string("general.architecture", "arctic");
    w.string("general.type", "model");
    w.u32("arctic.block_count", hp.count("num_hidden_layers")?)?;
    w.u32(
        "arctic.context_length",
        hp.count("max_position_embeddings")?,
    )?;
    w.u32("arctic.embedding_length", hidden)?;
    w.u32("arctic.feed_forward_length", hp.count("intermediate_size")?)?;
    w.u32("arctic.attention.head_count", heads)?;
    w.u32("arctic.attention.head_count_kv", kv)?;
    w.f32("arctic.rope.freq_base", float(hp, "rope_theta", 10_000.0));
    w.f32(
        "arctic.attention.layer_norm_rms_epsilon",
        float(hp, "rms_norm_eps", 1e-5),
    );
    w.u32("arctic.expert_count", experts)?;
    w.u32("arctic.expert_used_count", hp.count("num_experts_per_tok")?)?;
    w.u32("general.file_type", outtype.file_type() as usize)?;
    w.u32("arctic.vocab_size", hp.count("vocab_size")?)?;
    w.u32("arctic.rope.dimension_count", head_dim)?;

    let mut out = Vec::new();
    for source in &checkpoint.order {
        match source.as_str() {
            "model.embed_tokens.weight" => {
                out.push(emitted(checkpoint, source, "token_embd.weight".into())?)
            }
            "model.norm.weight" => {
                out.push(emitted(checkpoint, source, "output_norm.weight".into())?)
            }
            "lm_head.weight" => out.push(emitted(checkpoint, source, "output.weight".into())?),
            other => {
                let rest = other
                    .strip_prefix("model.layers.")
                    .with_context(|| format!("unexpected arctic tensor `{other}`"))?;
                let (layer, tail) = rest.split_once('.').context("missing layer")?;
                if let Some(exp_rest) = tail.strip_prefix("block_sparse_moe.experts.") {
                    let (exp_idx, proj) = exp_rest.split_once('.').context("missing expert")?;
                    if exp_idx != "0" {
                        continue;
                    }
                    let gguf_proj = match proj {
                        "w1.weight" => "ffn_gate_exps.weight",
                        "w2.weight" => "ffn_down_exps.weight",
                        "w3.weight" => "ffn_up_exps.weight",
                        _ => anyhow::bail!("unexpected arctic expert tensor `{other}`"),
                    };
                    let mut shape = vec![experts];
                    shape.extend_from_slice(checkpoint.shape(source)?);
                    let parts = (0..experts)
                        .map(|e| {
                            Part::plain(format!(
                                "model.layers.{layer}.block_sparse_moe.experts.{e}.{proj}"
                            ))
                        })
                        .collect();
                    out.push(Emitted {
                        name: format!("blk.{layer}.{gguf_proj}"),
                        parts,
                        concat_axis1: false,
                        op: ValueOp::None,
                        shape,
                        role_f32: false,
                    });
                    continue;
                }
                match tail {
                    "input_layernorm.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.attn_norm.weight"),
                    )?),
                    "post_attention_layernorm.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.ffn_norm_exps.weight"),
                    )?),
                    "residual_layernorm.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.ffn_norm.weight"),
                    )?),
                    "self_attn.q_proj.weight" => {
                        let mut e =
                            emitted(checkpoint, source, format!("blk.{layer}.attn_q.weight"))?;
                        e.parts = vec![Part::with_op(source, PartOp::RotaryPermute { heads })];
                        out.push(e);
                    }
                    "self_attn.k_proj.weight" => {
                        let mut e =
                            emitted(checkpoint, source, format!("blk.{layer}.attn_k.weight"))?;
                        e.parts = vec![Part::with_op(source, PartOp::RotaryPermute { heads: kv })];
                        out.push(e);
                    }
                    "self_attn.v_proj.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.attn_v.weight"),
                    )?),
                    "self_attn.o_proj.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.attn_output.weight"),
                    )?),
                    "residual_mlp.w1.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.ffn_gate.weight"),
                    )?),
                    "residual_mlp.w2.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.ffn_down.weight"),
                    )?),
                    "residual_mlp.w3.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.ffn_up.weight"),
                    )?),
                    "block_sparse_moe.gate.weight" => out.push(emitted_f32(
                        checkpoint,
                        source,
                        format!("blk.{layer}.ffn_gate_inp.weight"),
                    )?),
                    _ => anyhow::bail!("unexpected arctic tensor `{other}`"),
                }
            }
        }
    }
    Ok(out)
}

fn convert_talkie(
    checkpoint: &Checkpoint,
    hp: &Hparams,
    outtype: FloatType,
    w: &mut MetadataWriter,
) -> Result<Vec<Emitted>> {
    let hidden = hp.count("hidden_size")?;
    let heads = hp.count("num_attention_heads")?;
    let kv = hp.find_count(&["num_key_value_heads"])?.unwrap_or(heads);
    let head_dim = hp.find_count(&["head_dim"])?.unwrap_or(hidden / heads);

    w.string("general.architecture", "talkie");
    if let Ok(vals) = checkpoint.read_f32("lm_head_gain.w_g")
        && let Some(&scale) = vals.first()
    {
        w.f32("talkie.logit_scale", f64::from(scale));
    }
    w.string("general.type", "model");
    w.u32("talkie.block_count", hp.count("num_hidden_layers")?)?;
    w.u32(
        "talkie.context_length",
        hp.count("max_position_embeddings")?,
    )?;
    w.u32("talkie.embedding_length", hidden)?;
    w.u32("talkie.feed_forward_length", hp.count("intermediate_size")?)?;
    w.u32("talkie.attention.head_count", heads)?;
    w.f32(
        "talkie.rope.freq_base",
        float(hp, "rope_theta", 1_000_000.0),
    );
    w.u32("talkie.attention.key_length", head_dim)?;
    w.u32("talkie.attention.value_length", head_dim)?;
    w.u32("general.file_type", outtype.file_type() as usize)?;
    w.f32(
        "talkie.attention.layer_norm_rms_epsilon",
        f64::from(f32::EPSILON),
    );

    let mut out = Vec::new();
    for source in &checkpoint.order {
        match source.as_str() {
            "lm_head_gain.w_g" => continue,
            "model.embed.weight" => {
                out.push(emitted(checkpoint, source, "token_embd.weight".into())?)
            }
            "lm_head" | "lm_head.weight" => {
                out.push(emitted(checkpoint, source, "output.weight".into())?)
            }
            other => {
                let rest = other
                    .strip_prefix("model.blocks.")
                    .with_context(|| format!("unexpected talkie tensor `{other}`"))?;
                let (layer, tail) = rest.split_once('.').context("missing layer")?;
                match tail {
                    "attn.attn_query.weight" => {
                        let mut e =
                            emitted(checkpoint, source, format!("blk.{layer}.attn_q.weight"))?;
                        e.op = ValueOp::NegateSecondHalf { heads };
                        out.push(e);
                    }
                    "attn.attn_key.weight" => {
                        let mut e =
                            emitted(checkpoint, source, format!("blk.{layer}.attn_k.weight"))?;
                        e.op = ValueOp::NegateSecondHalf { heads: kv };
                        out.push(e);
                    }
                    "attn.attn_value.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.attn_v.weight"),
                    )?),
                    "attn.attn_resid.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.attn_output.weight"),
                    )?),
                    "attn.head_gain.head_g" => {
                        let mut e = emitted_f32(
                            checkpoint,
                            source,
                            format!("blk.{layer}.attn_q_norm.weight"),
                        )?;
                        e.shape = vec![heads, 1];
                        out.push(e);
                    }
                    "attn_gain.a_g" => out.push(emitted_f32(
                        checkpoint,
                        source,
                        format!("blk.{layer}.attn_output.scale"),
                    )?),
                    "mlp_gain.a_g" => out.push(emitted_f32(
                        checkpoint,
                        source,
                        format!("blk.{layer}.ffn_down.scale"),
                    )?),
                    "embed_skip.a_g" => out.push(emitted_f32(
                        checkpoint,
                        source,
                        format!("blk.{layer}.layer_output_scale.weight"),
                    )?),
                    "mlp.mlp_gate.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.ffn_gate.weight"),
                    )?),
                    "mlp.mlp_linear.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.ffn_up.weight"),
                    )?),
                    "mlp.mlp_resid.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.ffn_down.weight"),
                    )?),
                    _ => anyhow::bail!("unexpected talkie tensor `{other}`"),
                }
            }
        }
    }
    Ok(out)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn openelm_make_divisible(mult: f64, model_dim: usize, divisor: usize) -> usize {
    let v = mult * model_dim as f64;
    let d = divisor as f64;
    let new_v = ((((v + d / 2.0) / d).floor() as usize) * divisor).max(divisor);
    if (new_v as f64) < 0.9 * v {
        new_v + divisor
    } else {
        new_v
    }
}

fn convert_openelm(
    checkpoint: &Checkpoint,
    hp: &Hparams,
    outtype: FloatType,
    w: &mut MetadataWriter,
) -> Result<Vec<Emitted>> {
    let model_dim = hp.count("model_dim")?;
    let head_dim = hp.count("head_dim")?;
    let num_layers = hp.count("num_transformer_layers")?;
    let divisor = hp.find_count(&["ffn_dim_divisor"])?.unwrap_or(256);
    let usize_list = |key: &str| -> Result<Vec<usize>> {
        let val = hp.get(key).with_context(|| format!("missing `{key}`"))?;
        let arr = val
            .as_array()
            .with_context(|| format!("expected array for `{key}`"))?;
        arr.iter()
            .map(|v| super::metadata::count(v).context("expected non-negative int"))
            .collect()
    };
    let q_heads = usize_list("num_query_heads")?;
    let kv_heads = usize_list("num_kv_heads")?;
    let mults_val = hp
        .get("ffn_multipliers")
        .context("missing ffn_multipliers")?;
    let mults = mults_val
        .as_array()
        .context("expected array for ffn_multipliers")?;
    let ff_lens: Vec<usize> = mults
        .iter()
        .map(|v| {
            Ok(openelm_make_divisible(
                v.as_f64().context("expected float")?,
                model_dim,
                divisor,
            ))
        })
        .collect::<Result<_>>()?;

    w.string("general.architecture", "openelm");
    w.string("general.type", "model");
    w.u32("openelm.block_count", num_layers)?;
    w.u32("openelm.context_length", hp.count("max_context_length")?)?;
    w.u32("openelm.embedding_length", model_dim)?;
    w.i32_array("openelm.feed_forward_length", &ff_lens)?;
    w.i32_array("openelm.attention.head_count", &q_heads)?;
    w.i32_array("openelm.attention.head_count_kv", &kv_heads)?;
    w.f32(
        "openelm.rope.freq_base",
        float(hp, "rope_freq_constant", 10_000.0),
    );
    w.f32(
        "openelm.attention.layer_norm_rms_epsilon",
        float(hp, "rms_norm_eps", 1e-6),
    );
    w.u32("openelm.rope.dimension_count", head_dim)?;
    w.u32("openelm.attention.key_length", head_dim)?;
    w.u32("openelm.attention.value_length", head_dim)?;
    w.u32("general.file_type", outtype.file_type() as usize)?;

    let mut out = Vec::new();
    for source in &checkpoint.order {
        match source.as_str() {
            "transformer.token_embeddings.weight" => {
                out.push(emitted(checkpoint, source, "token_embd.weight".into())?)
            }
            "transformer.norm.weight" => {
                out.push(emitted(checkpoint, source, "output_norm.weight".into())?)
            }
            other => {
                let rest = other
                    .strip_prefix("transformer.layers.")
                    .with_context(|| format!("unexpected openelm tensor `{other}`"))?;
                let (layer, tail) = rest.split_once('.').context("missing layer")?;
                match tail {
                    "attn_norm.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.attn_norm.weight"),
                    )?),
                    "ffn_norm.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.ffn_norm.weight"),
                    )?),
                    "attn.qkv_proj.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.attn_qkv.weight"),
                    )?),
                    "attn.q_norm.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.attn_q_norm.weight"),
                    )?),
                    "attn.k_norm.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.attn_k_norm.weight"),
                    )?),
                    "attn.out_proj.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.attn_output.weight"),
                    )?),
                    "ffn.proj_1.weight" => {
                        let shape = checkpoint.shape(source)?.to_vec();
                        let half = shape[0] / 2;
                        for (idx, role) in [(0, "ffn_gate.weight"), (1, "ffn_up.weight")] {
                            let mut s = shape.clone();
                            s[0] = half;
                            out.push(Emitted {
                                name: format!("blk.{layer}.{role}"),
                                parts: vec![Part::with_op(
                                    source,
                                    PartOp::SliceAxis0 {
                                        start: idx * half,
                                        len: half,
                                    },
                                )],
                                concat_axis1: false,
                                op: ValueOp::None,
                                shape: s,
                                role_f32: false,
                            });
                        }
                    }
                    "ffn.proj_2.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer}.ffn_down.weight"),
                    )?),
                    _ => anyhow::bail!("unexpected openelm tensor `{other}`"),
                }
            }
        }
    }
    Ok(out)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn deci_ffn_dim(mult: f64, hidden: usize) -> usize {
    let n = (2.0 * mult * hidden as f64 / 3.0) as usize;
    if n.is_multiple_of(256) {
        n
    } else {
        n + 256 - (n % 256)
    }
}

fn convert_deci(
    checkpoint: &Checkpoint,
    hp: &Hparams,
    outtype: FloatType,
    w: &mut MetadataWriter,
) -> Result<Vec<Emitted>> {
    let hidden = hp.count("hidden_size")?;
    let heads = hp.count("num_attention_heads")?;
    let num_layers = hp.count("num_hidden_layers")?;
    let head_dim = hp.find_count(&["head_dim"])?.unwrap_or(hidden / heads);

    let blocks_val = hp.get("block_configs");
    let kvs_val = hp.get("num_key_value_heads_per_layer");
    let (layer_heads, layer_kv, layer_ff): (Vec<usize>, Vec<usize>, Vec<usize>) =
        if let Some(blocks) = blocks_val.as_ref().and_then(Json::as_array) {
            let mut lh = Vec::with_capacity(num_layers);
            let mut lkv = Vec::with_capacity(num_layers);
            let mut lff = Vec::with_capacity(num_layers);
            for b in blocks {
                let attn = &b["attention"];
                let ffn = &b["ffn"];
                let attn_noop = attn.get("no_op").and_then(Json::as_bool).unwrap_or(false);
                let attn_lin = attn
                    .get("replace_with_linear")
                    .and_then(Json::as_bool)
                    .unwrap_or(false);
                let h = if attn_noop { 0 } else { heads };
                let kv = if attn_noop || attn_lin {
                    0
                } else {
                    let g = attn
                        .get("n_heads_in_group")
                        .and_then(super::metadata::count)
                        .unwrap_or(1);
                    heads / g
                };
                let ffn_noop = ffn.get("no_op").and_then(Json::as_bool).unwrap_or(false);
                let ff = if ffn_noop {
                    0
                } else if let Some(m) = ffn.get("ffn_mult").and_then(Json::as_f64) {
                    deci_ffn_dim(m, hidden)
                } else {
                    hp.find_count(&["intermediate_size"])?.unwrap_or(0)
                };
                lh.push(h);
                lkv.push(kv);
                lff.push(ff);
            }
            (lh, lkv, lff)
        } else if let Some(kvs) = kvs_val.as_ref().and_then(Json::as_array) {
            let inter = hp.count("intermediate_size")?;
            let lkv: Vec<usize> = kvs
                .iter()
                .map(|v| super::metadata::count(v).unwrap_or(heads))
                .collect();
            (vec![heads; num_layers], lkv, vec![inter; num_layers])
        } else {
            let kv = hp.find_count(&["num_key_value_heads"])?.unwrap_or(heads);
            let inter = hp.count("intermediate_size")?;
            (
                vec![heads; num_layers],
                vec![kv; num_layers],
                vec![inter; num_layers],
            )
        };

    w.string("general.architecture", "deci");
    w.string("general.type", "model");
    w.f32("deci.rope.freq_base", float(hp, "rope_theta", 10_000.0));
    w.i32_array("deci.attention.head_count_kv", &layer_kv)?;
    w.i32_array("deci.attention.head_count", &layer_heads)?;
    w.i32_array("deci.feed_forward_length", &layer_ff)?;
    w.u32("deci.block_count", num_layers)?;
    w.u32("deci.context_length", hp.count("max_position_embeddings")?)?;
    w.u32("deci.embedding_length", hidden)?;
    w.f32(
        "deci.attention.layer_norm_rms_epsilon",
        float(hp, "rms_norm_eps", 1e-5),
    );
    w.u32("deci.attention.key_length", head_dim)?;
    w.u32("deci.attention.value_length", head_dim)?;
    w.u32("general.file_type", outtype.file_type() as usize)?;
    w.u32("deci.vocab_size", hp.count("vocab_size")?)?;
    w.u32("deci.rope.dimension_count", head_dim)?;

    let tied = bool_or(hp, "tie_word_embeddings", false);
    let mut out = Vec::new();
    for source in &checkpoint.order {
        if tied && source == "lm_head.weight" {
            continue;
        }
        match source.as_str() {
            "model.embed_tokens.weight" => {
                out.push(emitted(checkpoint, source, "token_embd.weight".into())?)
            }
            "model.norm.weight" => {
                out.push(emitted(checkpoint, source, "output_norm.weight".into())?)
            }
            "lm_head.weight" => out.push(emitted(checkpoint, source, "output.weight".into())?),
            other => {
                let rest = other
                    .strip_prefix("model.layers.")
                    .with_context(|| format!("unexpected deci tensor `{other}`"))?;
                let (layer_s, tail) = rest.split_once('.').context("missing layer")?;
                let layer_idx: usize = layer_s.parse()?;
                match tail {
                    "input_layernorm.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer_s}.attn_norm.weight"),
                    )?),
                    "post_attention_layernorm.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer_s}.ffn_norm.weight"),
                    )?),
                    "self_attn.q_proj.weight" => {
                        let mut e =
                            emitted(checkpoint, source, format!("blk.{layer_s}.attn_q.weight"))?;
                        e.parts = vec![Part::with_op(
                            source,
                            PartOp::RotaryPermute {
                                heads: layer_heads[layer_idx],
                            },
                        )];
                        out.push(e);
                    }
                    "self_attn.k_proj.weight" => {
                        let mut e =
                            emitted(checkpoint, source, format!("blk.{layer_s}.attn_k.weight"))?;
                        e.parts = vec![Part::with_op(
                            source,
                            PartOp::RotaryPermute {
                                heads: layer_kv[layer_idx],
                            },
                        )];
                        out.push(e);
                    }
                    "self_attn.v_proj.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer_s}.attn_v.weight"),
                    )?),
                    "self_attn.o_proj.weight" | "self_attn.linear_attn.weight" => {
                        out.push(emitted(
                            checkpoint,
                            source,
                            format!("blk.{layer_s}.attn_output.weight"),
                        )?)
                    }
                    "mlp.gate_proj.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer_s}.ffn_gate.weight"),
                    )?),
                    "mlp.up_proj.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer_s}.ffn_up.weight"),
                    )?),
                    "mlp.down_proj.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{layer_s}.ffn_down.weight"),
                    )?),
                    _ => anyhow::bail!("unexpected deci tensor `{other}`"),
                }
            }
        }
    }
    Ok(out)
}

fn convert_plm(
    checkpoint: &Checkpoint,
    hp: &Hparams,
    outtype: FloatType,
    w: &mut MetadataWriter,
) -> Result<Vec<Emitted>> {
    let heads = hp.count("num_attention_heads")?;
    let kv = hp.find_count(&["num_key_value_heads"])?.unwrap_or(heads);
    let nope = hp.count("qk_nope_head_dim")?;
    let rope = hp.count("qk_rope_head_dim")?;
    let vdim = hp.count("v_head_dim")?;

    w.string("general.architecture", "plm");
    w.string("general.type", "model");
    w.u32("plm.block_count", hp.count("num_hidden_layers")?)?;
    w.u32("plm.context_length", hp.count("max_position_embeddings")?)?;
    w.u32("plm.embedding_length", hp.count("hidden_size")?)?;
    w.u32("plm.feed_forward_length", hp.count("intermediate_size")?)?;
    w.u32("plm.attention.head_count", heads)?;
    w.u32("plm.attention.head_count_kv", kv)?;
    w.f32("plm.rope.freq_base", float(hp, "rope_theta", 100_000.0));
    w.f32(
        "plm.attention.layer_norm_rms_epsilon",
        float(hp, "rms_norm_eps", 1e-6),
    );
    w.u32("general.file_type", outtype.file_type() as usize)?;
    w.u32("plm.vocab_size", hp.count("vocab_size")?)?;
    w.u32("plm.attention.kv_lora_rank", hp.count("kv_lora_rank")?)?;
    w.u32("plm.attention.key_length", nope + rope)?;
    w.u32("plm.attention.value_length", vdim)?;
    w.u32("plm.rope.dimension_count", rope)?;

    let tied = bool_or(hp, "tie_word_embeddings", true);
    let mut out = Vec::new();
    for source in &checkpoint.order {
        if tied && source == "lm_head.weight" {
            continue;
        }
        let gguf = match source.as_str() {
            "model.embed_tokens.weight" => "token_embd.weight".to_string(),
            "model.norm.weight" => "output_norm.weight".to_string(),
            "lm_head.weight" => "output.weight".to_string(),
            other => {
                let rest = other
                    .strip_prefix("model.layers.")
                    .with_context(|| format!("unexpected plm tensor `{other}`"))?;
                let (layer, tail) = rest.split_once('.').context("missing layer")?;
                let mapped = match tail {
                    "input_layernorm.weight" => "attn_norm.weight",
                    "post_attention_layernorm.weight" => "ffn_norm.weight",
                    "self_attn.q_proj.weight" => "attn_q.weight",
                    "self_attn.kv_a_proj_with_mqa.weight" => "attn_kv_a_mqa.weight",
                    "self_attn.kv_a_layernorm.weight" => "attn_kv_a_norm.weight",
                    "self_attn.kv_b_proj.weight" => "attn_kv_b.weight",
                    "self_attn.o_proj.weight" => "attn_output.weight",
                    "mlp.up_proj.weight" => "ffn_up.weight",
                    "mlp.down_proj.weight" => "ffn_down.weight",
                    _ => anyhow::bail!("unexpected plm tensor `{other}`"),
                };
                format!("blk.{layer}.{mapped}")
            }
        };
        out.push(emitted(checkpoint, source, gguf)?);
    }
    Ok(out)
}

fn convert_hrm_text(
    checkpoint: &Checkpoint,
    hp: &Hparams,
    outtype: FloatType,
    w: &mut MetadataWriter,
) -> Result<Vec<Emitted>> {
    let hidden = hp.count("hidden_size")?;
    let heads = hp.count("num_attention_heads")?;
    let head_dim = hp.find_count(&["head_dim"])?.unwrap_or(hidden / heads);
    let lps = hp
        .find_count(&["num_layers_per_stack"])?
        .unwrap_or(hp.count("num_hidden_layers")?);
    let h_cycles = hp.count("H_cycles")?;
    let l_cycles = hp.count("L_cycles")?;
    let block_count = lps * h_cycles * (l_cycles + 1);
    let rope_theta = hp
        .get("rope_parameters")
        .and_then(|p| p.get("rope_theta").and_then(Json::as_f64))
        .unwrap_or_else(|| float(hp, "rope_theta", 10_000.0));
    #[allow(clippy::cast_precision_loss)]
    let embed_scale = float(hp, "embedding_scale", (hidden as f64).sqrt());
    let prefix_lm = bool_or(hp, "prefix_lm", false);

    w.string("general.architecture", "hrm_text");
    w.string("general.type", "model");
    w.u32("hrm_text.block_count", block_count)?;
    w.u32(
        "hrm_text.context_length",
        hp.count("max_position_embeddings")?,
    )?;
    w.u32("hrm_text.embedding_length", hidden)?;
    w.u32(
        "hrm_text.feed_forward_length",
        hp.count("intermediate_size")?,
    )?;
    w.u32("hrm_text.attention.head_count", heads)?;
    w.f32("hrm_text.rope.freq_base", rope_theta);
    w.f32(
        "hrm_text.attention.layer_norm_rms_epsilon",
        float(hp, "rms_norm_eps", 1e-6),
    );
    w.u32("hrm_text.attention.key_length", head_dim)?;
    w.u32("hrm_text.attention.value_length", head_dim)?;
    w.u32("general.file_type", outtype.file_type() as usize)?;
    w.u32("hrm_text.rope.dimension_count", head_dim)?;
    w.f32("hrm_text.embedding_scale", embed_scale);
    w.u32("hrm_text.hrm.layers_per_stack", lps)?;
    w.u32("hrm_text.hrm.h_cycles", h_cycles)?;
    w.u32("hrm_text.hrm.l_cycles", l_cycles)?;
    w.bool("hrm_text.hrm.prefix_lm", prefix_lm);

    let mut out = Vec::new();
    for source in &checkpoint.order {
        match source.as_str() {
            "model.embed_tokens.weight" => {
                out.push(emitted(checkpoint, source, "token_embd.weight".into())?)
            }
            "lm_head.weight" => out.push(emitted(checkpoint, source, "output.weight".into())?),
            "model.z_L_init" => out.push(emitted_f32(checkpoint, source, "hrm.z_l_init".into())?),
            other => {
                let (stack_offset, rest) =
                    if let Some(r) = other.strip_prefix("model.L_module.layers.") {
                        (0, r)
                    } else if let Some(r) = other.strip_prefix("model.H_module.layers.") {
                        (lps, r)
                    } else {
                        anyhow::bail!("unexpected hrm_text tensor `{other}`");
                    };
                let (layer_s, tail) = rest.split_once('.').context("missing layer")?;
                let bid = stack_offset + layer_s.parse::<usize>()?;
                match tail {
                    "attn.gqkv_proj.weight" => {
                        let shape = checkpoint.shape(source)?.to_vec();
                        let part_len = shape[0] / 4;
                        for (idx, role) in [
                            (0, "attn_gate.weight"),
                            (1, "attn_q.weight"),
                            (2, "attn_k.weight"),
                            (3, "attn_v.weight"),
                        ] {
                            let mut s = shape.clone();
                            s[0] = part_len;
                            out.push(Emitted {
                                name: format!("blk.{bid}.{role}"),
                                parts: vec![Part::with_op(
                                    source,
                                    PartOp::SliceAxis0 {
                                        start: idx * part_len,
                                        len: part_len,
                                    },
                                )],
                                concat_axis1: false,
                                op: ValueOp::None,
                                shape: s,
                                role_f32: false,
                            });
                        }
                    }
                    "attn.o_proj.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{bid}.attn_output.weight"),
                    )?),
                    "mlp.gate_up_proj.weight" => {
                        let shape = checkpoint.shape(source)?.to_vec();
                        let half = shape[0] / 2;
                        for (idx, role) in [(0, "ffn_gate.weight"), (1, "ffn_up.weight")] {
                            let mut s = shape.clone();
                            s[0] = half;
                            out.push(Emitted {
                                name: format!("blk.{bid}.{role}"),
                                parts: vec![Part::with_op(
                                    source,
                                    PartOp::SliceAxis0 {
                                        start: idx * half,
                                        len: half,
                                    },
                                )],
                                concat_axis1: false,
                                op: ValueOp::None,
                                shape: s,
                                role_f32: false,
                            });
                        }
                    }
                    "mlp.down_proj.weight" => out.push(emitted(
                        checkpoint,
                        source,
                        format!("blk.{bid}.ffn_down.weight"),
                    )?),
                    _ => anyhow::bail!("unexpected hrm_text tensor `{other}`"),
                }
            }
        }
    }
    Ok(out)
}

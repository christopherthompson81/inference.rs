//! Hugging Face `DeepseekV4ForCausalLM` -> GGUF `deepseek4` converter matching `llama.cpp`'s
//! `DeepseekV4Model` (`conversion/deepseek.py`).

use anyhow::{Context, Result};
use serde_json::Value as Json;

use super::{
    Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, PartOp, SourceDType, ValueOp,
    metadata::{Hparams, MetadataWriter},
    vocab,
};

const ARCH: &str = "deepseek4";
const EXPERT_GATING_SOFTMAX: u32 = 1;
const EXPERT_GATING_SIGMOID: u32 = 2;
const EXPERT_GATING_SQRTSOFTPLUS: u32 = 4;
const QUANTIZATION_VERSION: u32 = 2;
const CODES_PER_BYTE: usize = 2;

fn key(suffix: &str) -> String {
    format!("{ARCH}.{suffix}")
}

// the scales of `<module>.weight`, which its codes mean nothing without
fn scale_name(checkpoint: &Checkpoint, weight: &str) -> Result<String> {
    let scale = format!("{}.scale", weight.trim_end_matches(".weight"));
    checkpoint
        .tensor(&scale)
        .with_context(|| format!("`{weight}` holds codes"))?;
    Ok(scale)
}

// a tensor as floats: the published files keep most weights in FP8 beside a scale for each block
fn float_part(checkpoint: &Checkpoint, src: &str) -> Result<Part> {
    if checkpoint.tensor(src)?.dtype != SourceDType::F8E4M3 {
        return Ok(Part::plain(src));
    }
    let block = checkpoint
        .config
        .get("quantization_config")
        .and_then(|config| config.get("weight_block_size"))
        .with_context(|| format!("`{src}` is FP8, but config.json has no `weight_block_size`"))?;
    let block = serde_json::from_value(block.clone()).context("weight_block_size")?;
    let scale = scale_name(checkpoint, src)?;
    Ok(Part::with_op(src, PartOp::ScaleFp8 { scale, block }))
}

fn plain(
    tensors: &mut Vec<Emitted>,
    checkpoint: &Checkpoint,
    src: &str,
    dst: impl Into<String>,
    role_f32: bool,
) -> Result<()> {
    let shape = checkpoint.shape(src)?.to_vec();
    tensors.push(Emitted {
        name: dst.into(),
        parts: vec![float_part(checkpoint, src)?],
        concat_axis1: false,
        op: ValueOp::None,
        shape,
        role_f32,
    });
    Ok(())
}

pub(super) fn convert(
    checkpoint: &Checkpoint,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let hp = Hparams::new(checkpoint.config.clone(), &[]);
    let mut w = MetadataWriter::default();
    w.string("general.architecture", ARCH);
    w.string("general.type", "model");
    w.u32("general.file_type", outtype.file_type() as usize)?;
    w.u32(
        "general.quantization_version",
        QUANTIZATION_VERSION as usize,
    )?;

    let vocab_size = hp.count("vocab_size")?;
    let hidden_size = hp.count("hidden_size")?;
    let num_layers = hp.count("num_hidden_layers")?;
    let num_heads = hp.count("num_attention_heads")?;
    let num_kv_heads = hp.find_count(&["num_key_value_heads"])?.unwrap_or(1);
    let head_dim = hp.find_count(&["head_dim"])?.unwrap_or(512);
    let max_pos = hp.count("max_position_embeddings")?;
    let q_lora_rank = hp.find_count(&["q_lora_rank"])?.unwrap_or(1024);
    let sliding_window = hp.find_count(&["sliding_window"])?.unwrap_or(128);
    let o_groups = hp.find_count(&["o_groups"])?.unwrap_or(8);
    let o_lora_rank = hp.find_count(&["o_lora_rank"])?.unwrap_or(1024);
    let hc_mult = hp.find_count(&["hc_mult"])?.unwrap_or(4);
    let hc_sinkhorn_iters = hp.find_count(&["hc_sinkhorn_iters"])?.unwrap_or(20);
    let hc_eps = hp.float(&["hc_eps"]).unwrap_or(1e-6);
    let rms_norm_eps = hp.float(&["rms_norm_eps"]).unwrap_or(1e-6);
    let swiglu_limit = hp.float(&["swiglu_limit"]).unwrap_or(10.0);

    let n_routed_experts = hp
        .find_count(&["n_routed_experts", "num_local_experts"])?
        .unwrap_or(256);
    let num_experts_per_tok = hp.find_count(&["num_experts_per_tok"])?.unwrap_or(6);
    let n_shared_experts = hp.find_count(&["n_shared_experts"])?.unwrap_or(1);
    let moe_intermediate = hp
        .find_count(&["moe_intermediate_size", "intermediate_size"])?
        .unwrap_or(2048);
    let routed_scaling_factor = hp.float(&["routed_scaling_factor"]).unwrap_or(1.5);
    let norm_topk_prob = hp
        .get("norm_topk_prob")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let index_n_heads = hp.find_count(&["index_n_heads"])?.unwrap_or(64);
    let index_head_dim = hp.find_count(&["index_head_dim"])?.unwrap_or(128);
    let index_topk = hp.find_count(&["index_topk"])?.unwrap_or(512);

    let qk_rope_head_dim = if let Some(d) = hp.find_count(&["qk_rope_head_dim"])? {
        d
    } else if let Some(f) = hp.float(&["partial_rotary_factor"]) {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            (head_dim as f64 * f).round() as usize
        }
    } else {
        head_dim / 8
    };

    let csa_rate = hp
        .find_count(&["compress_rate_csa"])?
        .or_else(|| {
            checkpoint
                .config
                .get("compress_rates")
                .and_then(|v| v.get("compressed_sparse_attention"))
                .and_then(Json::as_u64)
                .map(|n| n as usize)
        })
        .unwrap_or(4);
    let hca_rate = hp
        .find_count(&["compress_rate_hca"])?
        .or_else(|| {
            checkpoint
                .config
                .get("compress_rates")
                .and_then(|v| v.get("heavily_compressed_attention"))
                .and_then(Json::as_u64)
                .map(|n| n as usize)
        })
        .unwrap_or(128);

    let compress_ratios: Vec<usize> = if let Some(arr) = checkpoint
        .config
        .get("compress_ratios")
        .and_then(Json::as_array)
    {
        arr.iter()
            .take(num_layers)
            .map(|v| Ok(v.as_u64().context("compress_ratios element")? as usize))
            .collect::<Result<_>>()?
    } else if let Some(arr) = checkpoint
        .config
        .get("layer_types")
        .and_then(Json::as_array)
    {
        arr.iter()
            .take(num_layers)
            .map(|v| match v.as_str() {
                Some("sliding_attention") => Ok(0usize),
                Some("compressed_sparse_attention") => Ok(csa_rate),
                Some("heavily_compressed_attention") => Ok(hca_rate),
                other => anyhow::bail!("unsupported DeepSeek-V4 layer_type: {other:?}"),
            })
            .collect::<Result<_>>()?
    } else {
        (0..num_layers)
            .map(|i| {
                if i < 2 || (i - 2) % 2 == 0 {
                    hca_rate
                } else {
                    csa_rate
                }
            })
            .collect()
    };

    let num_hash_layers = if let Some(arr) = checkpoint
        .config
        .get("mlp_layer_types")
        .and_then(Json::as_array)
    {
        arr.iter()
            .take(num_layers)
            .filter(|v| v.as_str() == Some("hash_moe"))
            .count()
    } else {
        hp.find_count(&["num_hash_layers"])?
            .unwrap_or(3)
            .min(num_layers)
    };

    let rope_theta = checkpoint
        .config
        .get("rope_parameters")
        .and_then(|v| v.get("main"))
        .and_then(|v| v.get("rope_theta"))
        .and_then(Json::as_f64)
        .or_else(|| hp.float(&["rope_theta"]))
        .unwrap_or(10_000.0);
    let compress_rp = checkpoint
        .config
        .get("rope_parameters")
        .and_then(|v| v.get("compress"))
        .or_else(|| checkpoint.config.get("rope_scaling"));
    let compress_rope_theta = compress_rp
        .and_then(|v| v.get("rope_theta"))
        .and_then(Json::as_f64)
        .or_else(|| hp.float(&["compress_rope_theta"]))
        .unwrap_or(160_000.0);

    let gating_func = match checkpoint
        .config
        .get("scoring_func")
        .and_then(Json::as_str)
        .unwrap_or("sqrtsoftplus")
    {
        "softmax" => EXPERT_GATING_SOFTMAX,
        "sigmoid" => EXPERT_GATING_SIGMOID,
        _ => EXPERT_GATING_SQRTSOFTPLUS,
    };

    let has_mtp = !checkpoint.tensors.contains_key("mtp.0.main_proj.weight")
        && (checkpoint.tensors.contains_key("mtp.0.e_proj.weight")
            || checkpoint.tensors.contains_key("mtp.0.eh_proj.weight"));
    let total_blocks = num_layers + usize::from(has_mtp);
    let mut all_compress_ratios = compress_ratios.clone();
    if has_mtp {
        all_compress_ratios.push(0);
    }

    w.u32(key("vocab_size"), vocab_size)?;
    w.u32(key("context_length"), max_pos)?;
    w.u32(key("embedding_length"), hidden_size)?;
    w.u32(key("embedding_length_out"), hidden_size * hc_mult)?;
    w.u32(key("block_count"), total_blocks)?;
    if has_mtp {
        w.u32(key("nextn_predict_layers"), 1)?;
    }
    w.u32(key("feed_forward_length"), moe_intermediate)?;
    w.u32(key("attention.head_count"), num_heads)?;
    w.u32(key("attention.head_count_kv"), num_kv_heads)?;
    w.u32(key("attention.key_length"), head_dim)?;
    w.u32(key("attention.value_length"), head_dim)?;
    w.f32(key("attention.layer_norm_rms_epsilon"), rms_norm_eps);
    w.u32(key("attention.q_lora_rank"), q_lora_rank)?;
    w.u32(key("attention.sliding_window"), sliding_window)?;
    w.u32(key("attention.output_group_count"), o_groups)?;
    w.u32(key("attention.output_lora_rank"), o_lora_rank)?;
    w.i32_array(key("attention.compress_ratios"), &all_compress_ratios)?;
    w.f32(
        key("attention.compress_rope_freq_base"),
        compress_rope_theta,
    );
    w.u32(key("rope.dimension_count"), qk_rope_head_dim)?;
    w.f32(key("rope.freq_base"), rope_theta);

    if let Some(rp) = compress_rp
        && rp
            .get("rope_type")
            .or_else(|| rp.get("type"))
            .and_then(Json::as_str)
            == Some("yarn")
    {
        w.string(key("rope.scaling.type"), "yarn");
        if let Some(factor) = rp.get("factor").and_then(Json::as_f64) {
            w.f32(key("rope.scaling.factor"), factor);
        }
        if let Some(orig) = rp
            .get("original_max_position_embeddings")
            .and_then(Json::as_u64)
        {
            w.u32(key("rope.scaling.original_context_length"), orig as usize)?;
        }
        if let Some(bf) = rp.get("beta_fast").and_then(Json::as_f64) {
            w.f32(key("rope.scaling.yarn_beta_fast"), bf);
        }
        if let Some(bs) = rp.get("beta_slow").and_then(Json::as_f64) {
            w.f32(key("rope.scaling.yarn_beta_slow"), bs);
        }
    }

    w.u32(key("hyper_connection.count"), hc_mult)?;
    w.u32(
        key("hyper_connection.sinkhorn_iterations"),
        hc_sinkhorn_iters,
    )?;
    w.f32(key("hyper_connection.epsilon"), hc_eps);
    w.u32(key("hash_layer_count"), num_hash_layers)?;

    w.u32(key("expert_count"), n_routed_experts)?;
    w.u32(key("expert_used_count"), num_experts_per_tok)?;
    w.u32(key("expert_shared_count"), n_shared_experts)?;
    w.u32(key("expert_feed_forward_length"), moe_intermediate)?;
    w.f32(key("expert_weights_scale"), routed_scaling_factor);
    w.bool(key("expert_weights_norm"), norm_topk_prob);
    w.u32(key("expert_gating_func"), gating_func as usize)?;
    #[allow(clippy::cast_possible_truncation)]
    let clamp_arr = vec![swiglu_limit as f32; total_blocks];
    w.f32_array(key("swiglu_clamp_exp"), &clamp_arr);
    w.f32_array(key("swiglu_clamp_shexp"), &clamp_arr);

    w.u32(key("attention.indexer.head_count"), index_n_heads)?;
    w.u32(key("attention.indexer.key_length"), index_head_dim)?;
    w.u32(key("attention.indexer.top_k"), index_topk)?;

    vocab::write_tiktoken_or_bpe_vocab(
        &checkpoint.dir,
        Some(vocab_size),
        &["tiktoken.model"],
        "kimi-k2",
        None,
        options.tokenizer_pre.as_deref(),
        &mut w,
    )?;

    let upstream = checkpoint.tensors.contains_key("embed.weight")
        && !checkpoint.tensors.contains_key("model.embed_tokens.weight");
    let mut tensors = Vec::new();

    if upstream {
        plain(
            &mut tensors,
            checkpoint,
            "embed.weight",
            "token_embd.weight",
            false,
        )?;
        plain(
            &mut tensors,
            checkpoint,
            "norm.weight",
            "output_norm.weight",
            true,
        )?;
        plain(
            &mut tensors,
            checkpoint,
            "head.weight",
            "output.weight",
            false,
        )?;
        plain(
            &mut tensors,
            checkpoint,
            "hc_head_fn",
            "output_hc_fn.weight",
            true,
        )?;
        plain(
            &mut tensors,
            checkpoint,
            "hc_head_base",
            "output_hc_base.weight",
            true,
        )?;
        plain(
            &mut tensors,
            checkpoint,
            "hc_head_scale",
            "output_hc_scale.weight",
            true,
        )?;
    } else {
        plain(
            &mut tensors,
            checkpoint,
            "model.embed_tokens.weight",
            "token_embd.weight",
            false,
        )?;
        plain(
            &mut tensors,
            checkpoint,
            "model.norm.weight",
            "output_norm.weight",
            true,
        )?;
        if checkpoint.tensors.contains_key("lm_head.weight") {
            plain(
                &mut tensors,
                checkpoint,
                "lm_head.weight",
                "output.weight",
                false,
            )?;
        }
        plain(
            &mut tensors,
            checkpoint,
            "model.hc_head.hc_fn",
            "output_hc_fn.weight",
            true,
        )?;
        plain(
            &mut tensors,
            checkpoint,
            "model.hc_head.hc_base",
            "output_hc_base.weight",
            true,
        )?;
        plain(
            &mut tensors,
            checkpoint,
            "model.hc_head.hc_scale",
            "output_hc_scale.weight",
            true,
        )?;
    }

    for (i, &ratio) in compress_ratios.iter().enumerate() {
        let lp = if upstream {
            format!("layers.{i}")
        } else {
            format!("model.layers.{i}")
        };
        let gp = format!("blk.{i}");
        emit_layer(
            &mut tensors,
            checkpoint,
            &lp,
            &gp,
            ratio,
            i < num_hash_layers,
            upstream,
            csa_rate,
            n_routed_experts,
            n_shared_experts,
        )?;
    }

    if has_mtp {
        let lp = "mtp.0";
        let gp = format!("blk.{num_layers}");
        let mtp_upstream = checkpoint.tensors.contains_key("mtp.0.attn.wq_a.weight")
            || checkpoint.tensors.contains_key("mtp.0.hc_attn_fn");
        emit_layer(
            &mut tensors,
            checkpoint,
            lp,
            &gp,
            0,
            false,
            mtp_upstream,
            csa_rate,
            n_routed_experts,
            n_shared_experts,
        )?;
        plain(
            &mut tensors,
            checkpoint,
            &format!("{lp}.enorm.weight"),
            format!("{gp}.nextn.enorm.weight"),
            true,
        )?;
        plain(
            &mut tensors,
            checkpoint,
            &format!("{lp}.hnorm.weight"),
            format!("{gp}.nextn.hnorm.weight"),
            true,
        )?;
        let eh_src = format!("{lp}.eh_proj.weight");
        if checkpoint.tensors.contains_key(&eh_src) {
            plain(
                &mut tensors,
                checkpoint,
                &eh_src,
                format!("{gp}.nextn.eh_proj.weight"),
                false,
            )?;
        } else {
            let e_src = format!("{lp}.e_proj.weight");
            let h_src = format!("{lp}.h_proj.weight");
            let e_shape = checkpoint.shape(&e_src)?;
            let h_shape = checkpoint.shape(&h_src)?;
            tensors.push(Emitted {
                name: format!("{gp}.nextn.eh_proj.weight"),
                parts: vec![
                    float_part(checkpoint, &e_src)?,
                    float_part(checkpoint, &h_src)?,
                ],
                concat_axis1: true,
                op: ValueOp::None,
                shape: vec![e_shape[0], e_shape[1] + h_shape[1]],
                role_f32: false,
            });
        }
        for (src, dst) in [
            ("norm.weight", "nextn.shared_head_norm.weight"),
            ("shared_head.norm.weight", "nextn.shared_head_norm.weight"),
            ("shared_head.head.weight", "nextn.shared_head_head.weight"),
            ("embed_tokens.weight", "nextn.embed_tokens.weight"),
            ("hc_head_fn", "hc_head_fn.weight"),
            ("hc_head_base", "hc_head_base.weight"),
            ("hc_head_scale", "hc_head_scale.weight"),
            ("hc_head.hc_fn", "hc_head_fn.weight"),
            ("hc_head.hc_base", "hc_head_base.weight"),
            ("hc_head.hc_scale", "hc_head_scale.weight"),
        ] {
            let full_src = format!("{lp}.{src}");
            if checkpoint.tensors.contains_key(&full_src) {
                let role_f32 = src.contains("norm") || src.contains("hc_head");
                plain(
                    &mut tensors,
                    checkpoint,
                    &full_src,
                    format!("{gp}.{dst}"),
                    role_f32,
                )?;
            }
        }
    }

    Ok(Converted {
        metadata: w.into_entries(),
        tensors,
    })
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn emit_layer(
    tensors: &mut Vec<Emitted>,
    checkpoint: &Checkpoint,
    lp: &str,
    gp: &str,
    ratio: usize,
    is_hash: bool,
    upstream: bool,
    csa_rate: usize,
    n_routed_experts: usize,
    n_shared_experts: usize,
) -> Result<()> {
    {
        if upstream {
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.attn_norm.weight"),
                format!("{gp}.attn_norm.weight"),
                true,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.ffn_norm.weight"),
                format!("{gp}.ffn_norm.weight"),
                true,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.hc_attn_fn"),
                format!("{gp}.hc_attn_fn.weight"),
                true,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.hc_attn_base"),
                format!("{gp}.hc_attn_base.weight"),
                true,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.hc_attn_scale"),
                format!("{gp}.hc_attn_scale.weight"),
                true,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.hc_ffn_fn"),
                format!("{gp}.hc_ffn_fn.weight"),
                true,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.hc_ffn_base"),
                format!("{gp}.hc_ffn_base.weight"),
                true,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.hc_ffn_scale"),
                format!("{gp}.hc_ffn_scale.weight"),
                true,
            )?;

            plain(
                tensors,
                checkpoint,
                &format!("{lp}.attn.attn_sink"),
                format!("{gp}.attn_sinks.weight"),
                true,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.attn.wq_a.weight"),
                format!("{gp}.attn_q_a.weight"),
                false,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.attn.q_norm.weight"),
                format!("{gp}.attn_q_a_norm.weight"),
                true,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.attn.wq_b.weight"),
                format!("{gp}.attn_q_b.weight"),
                false,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.attn.wkv.weight"),
                format!("{gp}.attn_kv.weight"),
                false,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.attn.kv_norm.weight"),
                format!("{gp}.attn_kv_a_norm.weight"),
                true,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.attn.wo_a.weight"),
                format!("{gp}.attn_output_a.weight"),
                false,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.attn.wo_b.weight"),
                format!("{gp}.attn_output_b.weight"),
                false,
            )?;

            if ratio != 0 {
                plain(
                    tensors,
                    checkpoint,
                    &format!("{lp}.attn.compressor.wkv.weight"),
                    format!("{gp}.attn_compressor_kv.weight"),
                    false,
                )?;
                plain(
                    tensors,
                    checkpoint,
                    &format!("{lp}.attn.compressor.wgate.weight"),
                    format!("{gp}.attn_compressor_gate.weight"),
                    false,
                )?;
                plain(
                    tensors,
                    checkpoint,
                    &format!("{lp}.attn.compressor.ape"),
                    format!("{gp}.attn_compressor_ape.weight"),
                    true,
                )?;
                plain(
                    tensors,
                    checkpoint,
                    &format!("{lp}.attn.compressor.norm.weight"),
                    format!("{gp}.attn_compressor_norm.weight"),
                    true,
                )?;
                if ratio == csa_rate {
                    plain(
                        tensors,
                        checkpoint,
                        &format!("{lp}.attn.indexer.wq_b.weight"),
                        format!("{gp}.indexer.attn_q_b.weight"),
                        false,
                    )?;
                    plain(
                        tensors,
                        checkpoint,
                        &format!("{lp}.attn.indexer.weights_proj.weight"),
                        format!("{gp}.indexer.proj.weight"),
                        false,
                    )?;
                    plain(
                        tensors,
                        checkpoint,
                        &format!("{lp}.attn.indexer.compressor.wkv.weight"),
                        format!("{gp}.indexer_compressor_kv.weight"),
                        false,
                    )?;
                    plain(
                        tensors,
                        checkpoint,
                        &format!("{lp}.attn.indexer.compressor.wgate.weight"),
                        format!("{gp}.indexer_compressor_gate.weight"),
                        false,
                    )?;
                    plain(
                        tensors,
                        checkpoint,
                        &format!("{lp}.attn.indexer.compressor.ape"),
                        format!("{gp}.indexer_compressor_ape.weight"),
                        true,
                    )?;
                    plain(
                        tensors,
                        checkpoint,
                        &format!("{lp}.attn.indexer.compressor.norm.weight"),
                        format!("{gp}.indexer_compressor_norm.weight"),
                        true,
                    )?;
                }
            }
        } else {
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.input_layernorm.weight"),
                format!("{gp}.attn_norm.weight"),
                true,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.post_attention_layernorm.weight"),
                format!("{gp}.ffn_norm.weight"),
                true,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.attn_hc.fn"),
                format!("{gp}.hc_attn_fn.weight"),
                true,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.attn_hc.base"),
                format!("{gp}.hc_attn_base.weight"),
                true,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.attn_hc.scale"),
                format!("{gp}.hc_attn_scale.weight"),
                true,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.ffn_hc.fn"),
                format!("{gp}.hc_ffn_fn.weight"),
                true,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.ffn_hc.base"),
                format!("{gp}.hc_ffn_base.weight"),
                true,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.ffn_hc.scale"),
                format!("{gp}.hc_ffn_scale.weight"),
                true,
            )?;

            plain(
                tensors,
                checkpoint,
                &format!("{lp}.self_attn.sinks"),
                format!("{gp}.attn_sinks.weight"),
                true,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.self_attn.q_a_proj.weight"),
                format!("{gp}.attn_q_a.weight"),
                false,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.self_attn.q_a_norm.weight"),
                format!("{gp}.attn_q_a_norm.weight"),
                true,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.self_attn.q_b_proj.weight"),
                format!("{gp}.attn_q_b.weight"),
                false,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.self_attn.kv_proj.weight"),
                format!("{gp}.attn_kv.weight"),
                false,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.self_attn.kv_norm.weight"),
                format!("{gp}.attn_kv_a_norm.weight"),
                true,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.self_attn.o_a_proj.weight"),
                format!("{gp}.attn_output_a.weight"),
                false,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{lp}.self_attn.o_b_proj.weight"),
                format!("{gp}.attn_output_b.weight"),
                false,
            )?;

            if ratio != 0 {
                plain(
                    tensors,
                    checkpoint,
                    &format!("{lp}.self_attn.compressor.kv_proj.weight"),
                    format!("{gp}.attn_compressor_kv.weight"),
                    false,
                )?;
                plain(
                    tensors,
                    checkpoint,
                    &format!("{lp}.self_attn.compressor.gate_proj.weight"),
                    format!("{gp}.attn_compressor_gate.weight"),
                    false,
                )?;
                plain(
                    tensors,
                    checkpoint,
                    &format!("{lp}.self_attn.compressor.position_bias"),
                    format!("{gp}.attn_compressor_ape.weight"),
                    true,
                )?;
                plain(
                    tensors,
                    checkpoint,
                    &format!("{lp}.self_attn.compressor.kv_norm.weight"),
                    format!("{gp}.attn_compressor_norm.weight"),
                    true,
                )?;
                if ratio == csa_rate {
                    plain(
                        tensors,
                        checkpoint,
                        &format!("{lp}.self_attn.compressor.indexer.q_b_proj.weight"),
                        format!("{gp}.indexer.attn_q_b.weight"),
                        false,
                    )?;
                    plain(
                        tensors,
                        checkpoint,
                        &format!("{lp}.self_attn.compressor.indexer.scorer.weights_proj.weight"),
                        format!("{gp}.indexer.proj.weight"),
                        false,
                    )?;
                    plain(
                        tensors,
                        checkpoint,
                        &format!("{lp}.self_attn.compressor.indexer.kv_proj.weight"),
                        format!("{gp}.indexer_compressor_kv.weight"),
                        false,
                    )?;
                    plain(
                        tensors,
                        checkpoint,
                        &format!("{lp}.self_attn.compressor.indexer.gate_proj.weight"),
                        format!("{gp}.indexer_compressor_gate.weight"),
                        false,
                    )?;
                    plain(
                        tensors,
                        checkpoint,
                        &format!("{lp}.self_attn.compressor.indexer.position_bias"),
                        format!("{gp}.indexer_compressor_ape.weight"),
                        true,
                    )?;
                    plain(
                        tensors,
                        checkpoint,
                        &format!("{lp}.self_attn.compressor.indexer.kv_norm.weight"),
                        format!("{gp}.indexer_compressor_norm.weight"),
                        true,
                    )?;
                }
            }
        }

        let mp = if upstream {
            format!("{lp}.ffn")
        } else {
            format!("{lp}.mlp")
        };
        plain(
            tensors,
            checkpoint,
            &format!("{mp}.gate.weight"),
            format!("{gp}.ffn_gate_inp.weight"),
            true,
        )?;

        if is_hash {
            let tid_src = format!("{mp}.gate.tid2eid");
            let tid_shape = checkpoint.shape(&tid_src)?.to_vec();
            let tid_vals = checkpoint.read_i32_or_i64(&tid_src)?;
            tensors.push(Emitted {
                name: format!("{gp}.ffn_gate_tid2eid.weight"),
                parts: Vec::new(),
                concat_axis1: false,
                op: ValueOp::GeneratedI32(tid_vals),
                shape: tid_shape,
                role_f32: false,
            });
        } else {
            let bias_src = if upstream {
                format!("{mp}.gate.bias")
            } else {
                format!("{mp}.gate.e_score_correction_bias")
            };
            plain(
                tensors,
                checkpoint,
                &bias_src,
                format!("{gp}.exp_probs_b.bias"),
                true,
            )?;
        }
        let bias_vl_src = format!("{mp}.gate.bias_vl");
        if checkpoint.tensors.contains_key(&bias_vl_src) {
            plain(
                tensors,
                checkpoint,
                &bias_vl_src,
                format!("{gp}.exp_probs_b_vl.bias"),
                true,
            )?;
        }

        // Routed experts: 3D fused `gate_up_proj` + `down_proj` (transformers) OR per-expert weights.
        let fused_gu = format!("{mp}.experts.gate_up_proj");
        let fused_down = format!("{mp}.experts.down_proj");
        if checkpoint.tensors.contains_key(&fused_gu) {
            let gu_shape = checkpoint.shape(&fused_gu)?;
            let down_shape = checkpoint.shape(&fused_down)?.to_vec();
            let half_shape = vec![gu_shape[0], gu_shape[1] / 2, gu_shape[2]];
            tensors.push(Emitted {
                name: format!("{gp}.ffn_gate_exps.weight"),
                parts: vec![Part::with_op(
                    fused_gu.clone(),
                    PartOp::SplitHalf { second: false },
                )],
                concat_axis1: false,
                op: ValueOp::None,
                shape: half_shape.clone(),
                role_f32: false,
            });
            tensors.push(Emitted {
                name: format!("{gp}.ffn_up_exps.weight"),
                parts: vec![Part::with_op(fused_gu, PartOp::SplitHalf { second: true })],
                concat_axis1: false,
                op: ValueOp::None,
                shape: half_shape,
                role_f32: false,
            });
            tensors.push(Emitted {
                name: format!("{gp}.ffn_down_exps.weight"),
                parts: vec![Part::plain(fused_down)],
                concat_axis1: false,
                op: ValueOp::None,
                shape: down_shape,
                role_f32: false,
            });
        } else {
            let (g_name, u_name, d_name) = if upstream {
                ("w1", "w3", "w2")
            } else {
                ("gate_proj", "up_proj", "down_proj")
            };
            for (proj, dst_suffix) in [
                (g_name, "ffn_gate_exps.weight"),
                (u_name, "ffn_up_exps.weight"),
                (d_name, "ffn_down_exps.weight"),
            ] {
                let first = format!("{mp}.experts.0.{proj}.weight");
                let e_shape = checkpoint.shape(&first)?;
                let packed = checkpoint.tensor(&first)?.dtype == SourceDType::I8;
                let cols = e_shape[1] * if packed { CODES_PER_BYTE } else { 1 };
                let stacked_shape = vec![n_routed_experts, e_shape[0], cols];
                let parts = (0..n_routed_experts)
                    .map(|e| {
                        let weight = format!("{mp}.experts.{e}.{proj}.weight");
                        if !packed {
                            return float_part(checkpoint, &weight);
                        }
                        let scale = scale_name(checkpoint, &weight)?;
                        Ok(Part::with_op(weight, PartOp::Mxfp4Blocks { scale }))
                    })
                    .collect::<Result<_>>()?;
                tensors.push(Emitted {
                    name: format!("{gp}.{dst_suffix}"),
                    parts,
                    concat_axis1: false,
                    op: if packed {
                        ValueOp::Mxfp4
                    } else {
                        ValueOp::None
                    },
                    shape: stacked_shape,
                    role_f32: false,
                });
            }
        }

        if n_shared_experts > 0 {
            let (sg, su, sd) = if upstream {
                ("w1", "w3", "w2")
            } else {
                ("gate_proj", "up_proj", "down_proj")
            };
            plain(
                tensors,
                checkpoint,
                &format!("{mp}.shared_experts.{sg}.weight"),
                format!("{gp}.ffn_gate_shexp.weight"),
                false,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{mp}.shared_experts.{su}.weight"),
                format!("{gp}.ffn_up_shexp.weight"),
                false,
            )?;
            plain(
                tensors,
                checkpoint,
                &format!("{mp}.shared_experts.{sd}.weight"),
                format!("{gp}.ffn_down_shexp.weight"),
                false,
            )?;
        }
    }

    Ok(())
}

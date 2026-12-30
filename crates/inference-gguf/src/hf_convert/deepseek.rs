//! DeepSeek2 / DeepSeek-V3 / GLM-4-MoE-Lite, Kimi-Linear, and HunYuan Dense / MoE HF-to-GGUF
//! converters matching llama.cpp's `conversion/{deepseek,glm,kimi_linear,hunyuan}.py`.

use std::collections::HashMap;

use anyhow::{Context, Result};
use serde_json::Value as Json;

use super::metadata::{DefaultValue, Hparams, MetadataWriter, count};
use super::text::{
    flatten_text_config, full_rope_params, is_multimodal_tensor, normalize_rope_parameters,
    should_skip_tensor, write_text_metadata,
};
use super::{
    Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, PartOp, ValueOp, vocab,
};

const QUANTIZATION_VERSION: usize = 2;
const HUNYUAN_DYNAMIC_CTX: usize = 256 * 1024;
const HUNYUAN_MOE_BOS_ID: usize = 127_959;
const F32_ROLES: [&str; 7] = [
    "ffn_gate_inp",
    "ffn_gate_inp_shexp",
    "indexer.proj",
    "ssm_conv1d",
    "ssm_conv1d_q",
    "ssm_conv1d_k",
    "ssm_conv1d_v",
];

const NO_DEFAULTS: &[(&str, DefaultValue)] = &[];

const DEEPSEEK_V2_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("routed_scaling_factor", DefaultValue::Float(1.0)),
    ("first_k_dense_replace", DefaultValue::Count(0)),
    ("n_shared_experts", DefaultValue::Count(2)),
    ("kv_lora_rank", DefaultValue::Count(512)),
    ("qk_nope_head_dim", DefaultValue::Count(128)),
    ("qk_rope_head_dim", DefaultValue::Count(64)),
    ("v_head_dim", DefaultValue::Count(128)),
    ("head_dim", DefaultValue::Count(64)),
];

const DEEPSEEK_V3_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("n_group", DefaultValue::Count(8)),
    ("topk_group", DefaultValue::Count(4)),
    ("num_experts_per_tok", DefaultValue::Count(8)),
    ("routed_scaling_factor", DefaultValue::Float(2.5)),
    ("first_k_dense_replace", DefaultValue::Count(3)),
    ("n_shared_experts", DefaultValue::Count(1)),
    ("kv_lora_rank", DefaultValue::Count(512)),
    ("qk_nope_head_dim", DefaultValue::Count(128)),
    ("qk_rope_head_dim", DefaultValue::Count(64)),
    ("v_head_dim", DefaultValue::Count(128)),
    ("head_dim", DefaultValue::Count(64)),
];

const DEEPSEEK_V32_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("n_group", DefaultValue::Count(8)),
    ("topk_group", DefaultValue::Count(4)),
    ("num_experts_per_tok", DefaultValue::Count(8)),
    ("routed_scaling_factor", DefaultValue::Float(2.5)),
    ("first_k_dense_replace", DefaultValue::Count(3)),
    ("n_shared_experts", DefaultValue::Count(1)),
    ("kv_lora_rank", DefaultValue::Count(512)),
    ("qk_nope_head_dim", DefaultValue::Count(128)),
    ("qk_rope_head_dim", DefaultValue::Count(64)),
    ("v_head_dim", DefaultValue::Count(128)),
    ("head_dim", DefaultValue::Count(64)),
    ("index_n_heads", DefaultValue::Count(64)),
    ("index_head_dim", DefaultValue::Count(128)),
    ("index_topk", DefaultValue::Count(2048)),
];

const GLM4_MOE_LITE_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("n_group", DefaultValue::Count(1)),
    ("topk_group", DefaultValue::Count(1)),
    ("num_experts_per_tok", DefaultValue::Count(4)),
    ("routed_scaling_factor", DefaultValue::Float(1.8)),
    ("n_shared_experts", DefaultValue::Count(1)),
    ("kv_lora_rank", DefaultValue::Count(512)),
    ("qk_nope_head_dim", DefaultValue::Count(192)),
    ("qk_rope_head_dim", DefaultValue::Count(64)),
    ("v_head_dim", DefaultValue::Count(256)),
];

const GLM_DSA_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("n_group", DefaultValue::Count(1)),
    ("topk_group", DefaultValue::Count(1)),
    ("num_experts_per_tok", DefaultValue::Count(8)),
    ("routed_scaling_factor", DefaultValue::Float(2.5)),
    ("first_k_dense_replace", DefaultValue::Count(3)),
    ("n_shared_experts", DefaultValue::Count(1)),
    ("kv_lora_rank", DefaultValue::Count(512)),
    ("qk_nope_head_dim", DefaultValue::Count(192)),
    ("qk_rope_head_dim", DefaultValue::Count(64)),
    ("v_head_dim", DefaultValue::Count(256)),
    ("head_dim", DefaultValue::Count(64)),
    ("index_n_heads", DefaultValue::Count(32)),
    ("index_head_dim", DefaultValue::Count(128)),
    ("index_topk", DefaultValue::Count(2048)),
];

const KIMI_LINEAR_DEFAULTS: &[(&str, DefaultValue)] = &[("topk_group", DefaultValue::Count(1))];

const HUNYUAN_MOE_DEFAULTS: &[(&str, DefaultValue)] =
    &[("num_experts_per_tok", DefaultValue::Count(1))];

const ROOT_TENSORS: [(&str, &str); 11] = [
    ("model.embed_tokens.weight", "token_embd.weight"),
    ("model.norm.weight", "output_norm.weight"),
    ("lm_head.weight", "output.weight"),
    ("model.loop_region_gate_1_0.weight", "loop_gate_0.weight"),
    ("model.loop_region_gate_1_0.bias", "loop_gate_0.bias"),
    ("model.loop_region_gate_1_1.weight", "loop_gate_1.weight"),
    ("model.loop_region_gate_1_1.bias", "loop_gate_1.bias"),
    ("loop_region_gate_1_0.weight", "loop_gate_0.weight"),
    ("loop_region_gate_1_0.bias", "loop_gate_0.bias"),
    ("loop_region_gate_1_1.weight", "loop_gate_1.weight"),
    ("loop_region_gate_1_1.bias", "loop_gate_1.bias"),
];

const BLOCK_TENSORS: &[(&str, &str)] = &[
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
    ("self_attn.q_a_proj.weight", "attn_q_a.weight"),
    ("self_attn.q_b_proj.weight", "attn_q_b.weight"),
    ("self_attn.q_a_layernorm.weight", "attn_q_a_norm.weight"),
    (
        "self_attn.kv_a_proj_with_mqa.weight",
        "attn_kv_a_mqa.weight",
    ),
    ("self_attn.kv_a_layernorm.weight", "attn_kv_a_norm.weight"),
    ("self_attn.indexer.wq_b.weight", "indexer.attn_q_b.weight"),
    ("self_attn.indexer.wk.weight", "indexer.attn_k.weight"),
    ("self_attn.indexer.k_norm.weight", "indexer.k_norm.weight"),
    ("self_attn.indexer.k_norm.bias", "indexer.k_norm.bias"),
    (
        "self_attn.indexer.weights_proj.weight",
        "indexer.proj.weight",
    ),
    ("self_attn.q_norm.weight", "attn_q_norm.weight"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight"),
    ("self_attn.query_layernorm.weight", "attn_q_norm.weight"),
    ("self_attn.key_layernorm.weight", "attn_k_norm.weight"),
    ("self_attn.q_conv1d.weight", "ssm_conv1d_q.weight"),
    ("self_attn.k_conv1d.weight", "ssm_conv1d_k.weight"),
    ("self_attn.v_conv1d.weight", "ssm_conv1d_v.weight"),
    ("self_attn.A_log", "ssm_a"),
    ("self_attn.dt_proj.bias", "ssm_dt.bias"),
    ("self_attn.o_norm.weight", "ssm_norm.weight"),
    ("self_attn.b_proj.weight", "ssm_beta.weight"),
    ("self_attn.f_a_proj.weight", "ssm_f_a.weight"),
    ("self_attn.f_b_proj.weight", "ssm_f_b.weight"),
    ("self_attn.g_a_proj.weight", "ssm_g_a.weight"),
    ("self_attn.g_b_proj.weight", "ssm_g_b.weight"),
    ("attention.q_proj.weight", "attn_q.weight"),
    ("attention.k_proj.weight", "attn_k.weight"),
    ("attention.v_proj.weight", "attn_v.weight"),
    ("attention.o_proj.weight", "attn_output.weight"),
    ("attention.q_a_proj.weight", "attn_q_a.weight"),
    ("attention.q_b_proj.weight", "attn_q_b.weight"),
    ("attention.q_a_layernorm.weight", "attn_q_a_norm.weight"),
    (
        "attention.kv_a_proj_with_mqa.weight",
        "attn_kv_a_mqa.weight",
    ),
    ("attention.kv_a_layernorm.weight", "attn_kv_a_norm.weight"),
    ("attention.q_conv1d.weight", "ssm_conv1d_q.weight"),
    ("attention.k_conv1d.weight", "ssm_conv1d_k.weight"),
    ("attention.v_conv1d.weight", "ssm_conv1d_v.weight"),
    ("attention.A_log", "ssm_a"),
    ("attention.dt_proj.bias", "ssm_dt.bias"),
    ("attention.o_norm.weight", "ssm_norm.weight"),
    ("attention.b_proj.weight", "ssm_beta.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
    ("mlp.gate.weight", "ffn_gate_inp.weight"),
    ("mlp.gate.wg.weight", "ffn_gate_inp.weight"),
    ("mlp.gate.e_score_correction_bias", "exp_probs_b.bias"),
    (
        "mlp.shared_experts.gate_proj.weight",
        "ffn_gate_shexp.weight",
    ),
    ("mlp.shared_experts.up_proj.weight", "ffn_up_shexp.weight"),
    (
        "mlp.shared_experts.down_proj.weight",
        "ffn_down_shexp.weight",
    ),
    ("mlp.shared_mlp.gate_proj.weight", "ffn_gate_shexp.weight"),
    ("mlp.shared_mlp.up_proj.weight", "ffn_up_shexp.weight"),
    ("mlp.shared_mlp.down_proj.weight", "ffn_down_shexp.weight"),
    ("block_sparse_moe.gate.weight", "ffn_gate_inp.weight"),
    (
        "block_sparse_moe.gate.e_score_correction_bias",
        "exp_probs_b.bias",
    ),
    (
        "block_sparse_moe.routed_expert_down_proj.weight",
        "ffn_routed_down.weight",
    ),
    (
        "block_sparse_moe.routed_expert_up_proj.weight",
        "ffn_routed_up.weight",
    ),
    (
        "block_sparse_moe.routed_expert_norm.weight",
        "ffn_routed_norm.weight",
    ),
    (
        "block_sparse_moe.shared_experts.gate_proj.weight",
        "ffn_gate_shexp.weight",
    ),
    (
        "block_sparse_moe.shared_experts.up_proj.weight",
        "ffn_up_shexp.weight",
    ),
    (
        "block_sparse_moe.shared_experts.down_proj.weight",
        "ffn_down_shexp.weight",
    ),
    ("eh_proj.weight", "nextn.eh_proj.weight"),
    ("embed_tokens.weight", "nextn.embed_tokens.weight"),
];

const NEXTN_TENSORS: [(&str, &str); 4] = [
    ("enorm.weight", "nextn.enorm.weight"),
    ("hnorm.weight", "nextn.hnorm.weight"),
    ("shared_head.head.weight", "nextn.shared_head_head.weight"),
    ("shared_head.norm.weight", "nextn.shared_head_norm.weight"),
];

const DEEPSEEK_EXPERTS: [(&str, &str); 3] = [
    ("down_proj", "ffn_down_exps"),
    ("gate_proj", "ffn_gate_exps"),
    ("up_proj", "ffn_up_exps"),
];

const KIMI_EXPERTS: [(&str, &str); 3] = [
    ("w1", "ffn_gate_exps"),
    ("w2", "ffn_down_exps"),
    ("w3", "ffn_up_exps"),
];

#[derive(Clone, Copy)]
pub(super) enum DeepseekFamily {
    DeepSeek2,
    DeepSeek32,
    DeepSeek2Ocr,
    Glm4MoeLite,
    GlmDsa,
    GlmLoop,
    Glm5Next,
    Mistral4,
    KimiLinear,
    KimiK3,
    KimiK31,
    HunYuanDense,
    HunYuanMoe,
}

impl DeepseekFamily {
    fn gguf_arch(self) -> &'static str {
        match self {
            Self::DeepSeek2 | Self::Glm4MoeLite => "deepseek2",
            Self::DeepSeek32 => "deepseek32",
            Self::DeepSeek2Ocr => "deepseek2-ocr",
            Self::GlmDsa => "glm-dsa",
            Self::GlmLoop => "glm-loop",
            Self::Glm5Next => "glm5-next",
            Self::Mistral4 => "mistral4",
            Self::KimiLinear => "kimi-linear",
            Self::KimiK3 => "kimi-k3",
            Self::KimiK31 => "kimi-k31",
            Self::HunYuanDense => "hunyuan-dense",
            Self::HunYuanMoe => "hunyuan-moe",
        }
    }
}

fn scalar_or_first_count(val: &Json) -> Option<usize> {
    if let Some(arr) = val.as_array() {
        arr.first().and_then(count)
    } else {
        count(val)
    }
}

#[allow(clippy::too_many_lines)]
pub(super) fn convert(
    checkpoint: &Checkpoint,
    family: DeepseekFamily,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let mut config = flatten_text_config(&checkpoint.config);
    let model_type = config
        .get("model_type")
        .and_then(Json::as_str)
        .unwrap_or_default()
        .to_string();

    // Save the original num_key_value_heads before MLA overwrites it to 1 for GGUF metadata.
    let orig_kv_heads = config
        .get("num_key_value_heads")
        .and_then(count)
        .or_else(|| config.get("num_attention_heads").and_then(count));

    if matches!(
        family,
        DeepseekFamily::DeepSeek2
            | DeepseekFamily::DeepSeek32
            | DeepseekFamily::Mistral4
            | DeepseekFamily::Glm4MoeLite
            | DeepseekFamily::GlmDsa
            | DeepseekFamily::GlmLoop
            | DeepseekFamily::Glm5Next
    ) && let Json::Object(map) = &mut config
    {
        map.insert("num_key_value_heads".to_string(), Json::from(1));
        let default_eps = if matches!(
            family,
            DeepseekFamily::GlmDsa | DeepseekFamily::GlmLoop | DeepseekFamily::Glm5Next
        ) {
            1e-5
        } else {
            1e-6
        };
        map.entry("rms_norm_eps".to_string())
            .or_insert_with(|| Json::from(default_eps));
        if matches!(
            family,
            DeepseekFamily::DeepSeek32
                | DeepseekFamily::Glm4MoeLite
                | DeepseekFamily::GlmDsa
                | DeepseekFamily::GlmLoop
                | DeepseekFamily::Glm5Next
        ) || model_type == "deepseek_v3"
        {
            map.entry("norm_topk_prob".to_string())
                .or_insert_with(|| Json::from(true));
        }
        if matches!(
            family,
            DeepseekFamily::DeepSeek32
                | DeepseekFamily::GlmDsa
                | DeepseekFamily::GlmLoop
                | DeepseekFamily::Glm5Next
        ) {
            map.entry("scoring_func".to_string())
                .or_insert_with(|| Json::from("sigmoid"));
        }
    }
    if matches!(family, DeepseekFamily::DeepSeek2Ocr)
        && let Json::Object(map) = &mut config
    {
        map.entry("rope_theta".to_string())
            .or_insert_with(|| Json::from(10_000.0));
        map.entry("rms_norm_eps".to_string())
            .or_insert_with(|| Json::from(1e-6));
    }

    if matches!(family, DeepseekFamily::KimiLinear | DeepseekFamily::KimiK3)
        && let Json::Object(map) = &mut config
    {
        map.insert("num_key_value_heads".to_string(), Json::from(1));
        // KimiLinearConfig sets head_dim = qk_rope_head_dim when omitted.
        if !map.contains_key("head_dim")
            && let Some(qk_rope) = map.get("qk_rope_head_dim").cloned()
        {
            map.insert("head_dim".to_string(), qk_rope);
        }
    }

    // Some HunYuanVL / HunYuanDense configs set num_experts=1; suppress expert_count in TextModel.
    if matches!(family, DeepseekFamily::HunYuanDense)
        && let Json::Object(map) = &mut config
        && map.get("num_experts").and_then(count) == Some(1)
    {
        map.remove("num_experts");
    }

    let defaults = match family {
        DeepseekFamily::Glm4MoeLite => GLM4_MOE_LITE_DEFAULTS,
        DeepseekFamily::GlmDsa | DeepseekFamily::GlmLoop => GLM_DSA_DEFAULTS,
        DeepseekFamily::Glm5Next => NO_DEFAULTS,
        DeepseekFamily::DeepSeek32 => DEEPSEEK_V32_DEFAULTS,
        DeepseekFamily::DeepSeek2 => match model_type.as_str() {
            "deepseek_v3" => DEEPSEEK_V3_DEFAULTS,
            "deepseek_v2" => DEEPSEEK_V2_DEFAULTS,
            _ => NO_DEFAULTS,
        },
        DeepseekFamily::DeepSeek2Ocr | DeepseekFamily::Mistral4 => NO_DEFAULTS,
        DeepseekFamily::HunYuanMoe => HUNYUAN_MOE_DEFAULTS,
        DeepseekFamily::KimiLinear | DeepseekFamily::KimiK3 | DeepseekFamily::KimiK31 => {
            KIMI_LINEAR_DEFAULTS
        }
        DeepseekFamily::HunYuanDense => NO_DEFAULTS,
    };
    let mut hp = Hparams::new(config, defaults);
    if !matches!(
        family,
        DeepseekFamily::DeepSeek2
            | DeepseekFamily::DeepSeek32
            | DeepseekFamily::DeepSeek2Ocr
            | DeepseekFamily::Mistral4
            | DeepseekFamily::Glm4MoeLite
            | DeepseekFamily::GlmDsa
            | DeepseekFamily::GlmLoop
            | DeepseekFamily::Glm5Next
            | DeepseekFamily::KimiLinear
    ) && hp
        .find_count(&["num_key_value_heads", "n_kv_heads"])?
        .is_none()
        && let Some(heads) = hp.find_count(&["num_attention_heads", "n_head", "n_heads"])?
    {
        hp.set_if_missing("num_key_value_heads", Json::from(heads));
    }

    let orig_blocks = hp
        .find_count(&["n_layers", "num_hidden_layers", "n_layer", "num_layers"])?
        .context("config has no layer count")?;
    let n_nextn = match family {
        DeepseekFamily::Glm4MoeLite
        | DeepseekFamily::GlmDsa
        | DeepseekFamily::GlmLoop
        | DeepseekFamily::Glm5Next => hp.find_count(&["num_nextn_predict_layers"])?.unwrap_or(0),
        _ => 0,
    };
    let block_count = orig_blocks + n_nextn;
    let arch = family.gguf_arch();
    let key = |name: &str| format!("{arch}.{name}");

    let mut w = MetadataWriter::default();
    if matches!(family, DeepseekFamily::DeepSeek2Ocr) {
        w.string("general.architecture", arch);
        w.string(
            "tokenizer.chat_template",
            "{% for m in messages %}{{m['content']}}{% endfor %}",
        );
    }
    write_text_metadata(arch, &checkpoint.dir, &hp, block_count, outtype, &mut w)?;

    match family {
        DeepseekFamily::DeepSeek2
        | DeepseekFamily::DeepSeek32
        | DeepseekFamily::DeepSeek2Ocr
        | DeepseekFamily::Mistral4
        | DeepseekFamily::Glm4MoeLite
        | DeepseekFamily::GlmDsa
        | DeepseekFamily::GlmLoop => {
            let has_moe = hp.get("n_routed_experts").is_some_and(|v| !v.is_null());
            let first_k = match hp.find_count(&["first_k_dense_replace"])? {
                Some(n) => n,
                None if has_moe => 0,
                None => orig_blocks,
            };
            w.u32(key("leading_dense_block_count"), first_k)?;
            let kv_lora_rank = hp.find_count(&["kv_lora_rank"])?.unwrap_or(512);
            w.u32(key("vocab_size"), hp.count("vocab_size")?)?;
            if let Some(q_lora) = hp.find_count(&["q_lora_rank"])? {
                w.u32(key("attention.q_lora_rank"), q_lora)?;
            }
            let qk_rope = hp.count("qk_rope_head_dim")?;
            if !matches!(family, DeepseekFamily::DeepSeek2Ocr) {
                let qk_nope = hp.count("qk_nope_head_dim")?;
                let v_head = hp.count("v_head_dim")?;
                w.u32(key("attention.kv_lora_rank"), kv_lora_rank)?;
                w.u32(key("attention.key_length"), kv_lora_rank + qk_rope)?;
                w.u32(key("attention.value_length"), kv_lora_rank)?;
                w.u32(key("attention.key_length_mla"), qk_nope + qk_rope)?;
                w.u32(key("attention.value_length_mla"), v_head)?;
            }

            let moe_ff = hp
                .find_count(&["moe_intermediate_size", "intermediate_size"])?
                .context("DeepSeek2 config has no moe_intermediate_size / intermediate_size")?;
            w.u32(key("expert_feed_forward_length"), moe_ff)?;
            if let Some(n_routed) = hp.find_count(&["n_routed_experts"])? {
                w.u32(key("expert_count"), n_routed)?;
            }
            let n_shared = hp.find_count(&["n_shared_experts"])?.unwrap_or(0);
            w.u32(key("expert_shared_count"), n_shared)?;
            if let Some(scale) = hp.float(&["routed_scaling_factor"]) {
                w.f32(key("expert_weights_scale"), scale);
            }
            if hp
                .get("norm_topk_prob")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            {
                w.bool(key("expert_weights_norm"), true);
            }
            w.u32(key("rope.dimension_count"), qk_rope)?;
            if matches!(family, DeepseekFamily::DeepSeek2Ocr)
                && let Some(sw) = hp
                    .find_count(&["sliding_window_size", "sliding_window"])?
                    .filter(|&v| v > 0)
            {
                w.u32(key("attention.sliding_window"), sw)?;
            }

            let rope = normalize_rope_parameters(&hp);
            if let Some(mscale) = full_rope_params(&rope)
                .get("mscale_all_dim")
                .and_then(Json::as_f64)
            {
                w.f32(key("rope.scaling.yarn_log_multiplier"), 0.1 * mscale);
            }
            if matches!(
                family,
                DeepseekFamily::DeepSeek32 | DeepseekFamily::GlmDsa | DeepseekFamily::GlmLoop
            ) {
                w.u32(
                    key("attention.indexer.head_count"),
                    hp.count("index_n_heads")?,
                )?;
                w.u32(
                    key("attention.indexer.key_length"),
                    hp.count("index_head_dim")?,
                )?;
                w.u32(key("attention.indexer.top_k"), hp.count("index_topk")?)?;
            }
            if matches!(family, DeepseekFamily::GlmDsa | DeepseekFamily::GlmLoop)
                && let Some(types) = hp.get("indexer_types").and_then(|v| v.as_array().cloned())
            {
                let full_flags: Vec<bool> =
                    types.iter().map(|t| t.as_str() == Some("full")).collect();
                w.bool_array(key("attention.indexer.types"), &full_flags);
            }
            if matches!(family, DeepseekFamily::GlmLoop) {
                let start = hp.count("loop_prelude_layers")?;
                let width = hp.count("loop_layers")?;
                let coda = hp.count("loop_coda_layers")?;
                anyhow::ensure!(
                    start + width + coda == orig_blocks,
                    "Inconsistent GLM loop layer counts"
                );
                w.u32(key("loop.start"), start)?;
                w.u32(key("loop.end"), start + width)?;
                w.u32(key("loop.count"), hp.count("loop_cycles")?)?;
                w.u32(
                    key("attention.sliding_window"),
                    hp.count("loop_swa_window")?,
                )?;
            }
            if matches!(family, DeepseekFamily::Glm4MoeLite | DeepseekFamily::GlmDsa) && n_nextn > 0
            {
                w.u32(key("nextn_predict_layers"), n_nextn)?;
            }
        }
        DeepseekFamily::Glm5Next => {
            let layer_types = hp.get("layer_types").and_then(|v| v.as_array().cloned());
            let full_layers: Vec<usize> = hp
                .get("linear_attn_config")
                .and_then(|v| v.get("full_attn_layers").cloned())
                .and_then(|v| v.as_array().cloned())
                .map(|arr| arr.iter().filter_map(count).collect())
                .unwrap_or_default();
            let mut n_kv_heads = Vec::with_capacity(block_count);
            for il in 0..orig_blocks {
                let is_linear = match layer_types.as_ref().and_then(|v| v.get(il)) {
                    Some(t) => t.as_str() == Some("linear_attention"),
                    None => !full_layers.contains(&il),
                };
                n_kv_heads.push(usize::from(!is_linear));
            }
            n_kv_heads.resize(block_count, 1);
            w.i32_array(key("attention.head_count_kv"), &n_kv_heads)?;
            w.u32(key("vocab_size"), hp.count("vocab_size")?)?;
            w.f32(key("attention.layer_norm_epsilon"), 1e-6);
            if n_nextn > 0 {
                w.u32(key("nextn_predict_layers"), n_nextn)?;
            }

            let lac = hp.get("linear_attn_config");
            let conv_kernel = lac
                .as_ref()
                .and_then(|v| v.get("short_conv_kernel_size"))
                .and_then(count)
                .or_else(|| hp.get("linear_conv_kernel_dim").and_then(|v| count(&v)))
                .context("glm5_next config missing short_conv_kernel_size")?;
            let kda_hd = lac
                .as_ref()
                .and_then(|v| v.get("head_dim"))
                .and_then(count)
                .or_else(|| hp.get("linear_head_dim").and_then(|v| count(&v)))
                .context("glm5_next config missing KDA head_dim")?;
            w.u32(key("ssm.conv_kernel"), conv_kernel)?;
            w.u32(key("kda.head_dim"), kda_hd)?;
            if let Some(lb) = lac
                .as_ref()
                .and_then(|v| v.get("gate_lower_bound"))
                .and_then(Json::as_f64)
                .or_else(|| hp.float(&["linear_lower_bound"]))
            {
                w.f32(key("kda.gate_lower_bound"), lb);
            }

            let kv_lora = hp.count("kv_lora_rank")?;
            let qk_nope = hp.count("qk_nope_head_dim")?;
            let qk_rope = hp.find_count(&["qk_rope_head_dim"])?.unwrap_or(0);
            let v_dim = hp.count("v_head_dim")?;
            w.u32(key("attention.q_lora_rank"), hp.count("q_lora_rank")?)?;
            w.u32(key("attention.kv_lora_rank"), kv_lora)?;
            w.u32(key("rope.dimension_count"), qk_rope)?;
            w.u32(key("attention.key_length"), kv_lora + qk_rope)?;
            w.u32(key("attention.value_length"), kv_lora)?;
            w.u32(key("attention.key_length_mla"), qk_nope + qk_rope)?;
            w.u32(key("attention.value_length_mla"), v_dim)?;

            w.u32(
                key("attention.indexer.head_count"),
                hp.count("index_n_heads")?,
            )?;
            w.u32(
                key("attention.indexer.key_length"),
                hp.count("index_head_dim")?,
            )?;
            w.u32(key("attention.indexer.top_k"), hp.count("index_topk")?)?;
            w.u32(
                key("attention.indexer.kpool"),
                hp.find_count(&["index_kpool"])?.unwrap_or(4),
            )?;
            w.bool(
                key("attention.indexer.kpool_select_tail"),
                hp.get("index_kpool_always_select_tail")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
            );
            if let Some(types) = hp.get("indexer_types").and_then(|v| v.as_array().cloned()) {
                let full_flags: Vec<bool> =
                    types.iter().map(|t| t.as_str() == Some("full")).collect();
                w.bool_array(key("attention.indexer.types"), &full_flags);
            }

            w.u32(
                key("hyper_connection.count"),
                hp.find_count(&["hc_mult"])?.unwrap_or(4),
            )?;
            w.u32(
                key("hyper_connection.sinkhorn_iterations"),
                hp.find_count(&["hc_sinkhorn_iters"])?.unwrap_or(20),
            )?;
            w.f32(
                key("hyper_connection.epsilon"),
                hp.float(&["hc_eps"]).unwrap_or(1e-6),
            );

            w.u32(
                key("leading_dense_block_count"),
                hp.find_count(&["first_k_dense_replace"])?.unwrap_or(0),
            )?;
            w.u32(
                key("expert_feed_forward_length"),
                hp.count("moe_intermediate_size")?,
            )?;
            w.u32(
                key("expert_shared_count"),
                hp.find_count(&["n_shared_experts"])?.unwrap_or(1),
            )?;
            w.f32(
                key("expert_weights_scale"),
                hp.float(&["routed_scaling_factor"]).unwrap_or(2.5),
            );
            w.bool(
                key("expert_weights_norm"),
                hp.get("norm_topk_prob")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
            );
            let gating: usize = match hp
                .get("scoring_func")
                .and_then(|v| v.as_str().map(str::to_string))
                .as_deref()
            {
                Some("softmax") => 1,
                _ => 2,
            };
            w.u32(key("expert_gating_func"), gating)?;
            if let Some(limit) = hp.float(&["swiglu_limit"]) {
                #[allow(clippy::cast_possible_truncation)]
                let limits = vec![limit as f32; block_count];
                w.f32_array(key("swiglu_clamp_exp"), &limits);
                w.f32_array(key("swiglu_clamp_shexp"), &limits);
            }
        }
        DeepseekFamily::KimiLinear | DeepseekFamily::KimiK3 | DeepseekFamily::KimiK31 => {
            w.u32(key("vocab_size"), hp.count("vocab_size")?)?;
            let lac = hp
                .get("linear_attn_config")
                .context("Kimi config has no linear_attn_config")?;
            let full_layers: Vec<usize> = lac
                .get("full_attn_layers")
                .and_then(Json::as_array)
                .context("Kimi linear_attn_config has no full_attn_layers")?
                .iter()
                .filter_map(count)
                .collect();
            let kv_heads: Vec<usize> = (0..orig_blocks)
                .map(|il| usize::from(full_layers.contains(&(il + 1))))
                .collect();
            w.i32_array(key("attention.head_count_kv"), &kv_heads)?;
            if let Some(d_conv) = lac.get("short_conv_kernel_size").and_then(count) {
                w.u32(key("ssm.conv_kernel"), d_conv)?;
            }
            if let Some(kda_hd) = lac.get("head_dim").and_then(count) {
                w.u32(key("kda.head_dim"), kda_hd)?;
            }
            if matches!(family, DeepseekFamily::KimiK3 | DeepseekFamily::KimiK31)
                && let Some(lb) = lac.get("gate_lower_bound").and_then(Json::as_f64)
            {
                w.f32(key("kda.gate_lower_bound"), lb);
            }
            if let Some(q_lora) = hp.find_count(&["q_lora_rank", "n_lora_q"])? {
                w.u32(key("attention.q_lora_rank"), q_lora)?;
            }
            let kv_lora = hp
                .find_count(&["kv_lora_rank", "n_lora_kv"])?
                .context("Kimi config has no kv_lora_rank")?;
            w.u32(key("attention.kv_lora_rank"), kv_lora)?;
            let qk_rope = hp
                .find_count(&["qk_rope_head_dim", "n_rot"])?
                .context("Kimi config has no qk_rope_head_dim")?;
            w.u32(key("rope.dimension_count"), qk_rope)?;
            w.u32(key("attention.key_length"), kv_lora + qk_rope)?;
            if matches!(family, DeepseekFamily::KimiK3 | DeepseekFamily::KimiK31) {
                w.u32(key("attention.value_length"), kv_lora)?;
            }
            if let Some(k_mla) = hp.find_count(&["n_embd_head_k_mla"])? {
                w.u32(key("attention.key_length_mla"), k_mla)?;
            } else if let Some(qk_nope) = hp.find_count(&["qk_nope_head_dim"])? {
                w.u32(key("attention.key_length_mla"), qk_nope + qk_rope)?;
            }
            if let Some(v_mla) = hp.find_count(&["n_embd_head_v_mla", "v_head_dim"])? {
                w.u32(key("attention.value_length_mla"), v_mla)?;
            }
            w.u32(
                key("expert_feed_forward_length"),
                hp.count("moe_intermediate_size")?,
            )?;
            w.u32(key("expert_shared_count"), hp.count("num_shared_experts")?)?;
            w.u32(
                key("leading_dense_block_count"),
                hp.count("first_k_dense_replace")?,
            )?;
            if let Some(scale) = hp.float(&["routed_scaling_factor"]) {
                w.f32(key("expert_weights_scale"), scale);
            }
            if matches!(family, DeepseekFamily::KimiK3 | DeepseekFamily::KimiK31) {
                if let Some(norm) = hp.get("moe_renormalize").and_then(|v| v.as_bool()) {
                    w.bool(key("expert_weights_norm"), norm);
                }
                let gating: usize = match hp
                    .get("moe_router_activation_func")
                    .and_then(|v| v.as_str().map(str::to_string))
                    .as_deref()
                {
                    Some("softmax") => 1,
                    _ => 2,
                };
                w.u32(key("expert_gating_func"), gating)?;
                if let Some(latent) = hp.find_count(&["routed_expert_hidden_size"])?
                    && latent > 0
                {
                    w.u32(key("expert_latent_length"), latent)?;
                }
                if let Some(beta) = hp.float(&["activation_situ_beta"]) {
                    w.f32(key("activation.situ_beta"), beta);
                }
                if let Some(lb) = hp.float(&["activation_situ_linear_beta"]) {
                    w.f32(key("activation.situ_linear_beta"), lb);
                }
                if let Some(bs) = hp.find_count(&["attn_res_block_size"])? {
                    w.u32(key("attn_res.block_size"), bs)?;
                }
                if matches!(family, DeepseekFamily::KimiK31)
                    && let Some(dsa) = hp.get("dsa_config")
                {
                    let dsa_layers: Vec<usize> = dsa
                        .get("dsa_layers")
                        .and_then(Json::as_array)
                        .context("Kimi-K3.1 dsa_config has no dsa_layers")?
                        .iter()
                        .filter_map(count)
                        .collect();
                    w.u32(
                        key("attention.indexer.head_count"),
                        dsa.get("index_num_heads")
                            .and_then(count)
                            .context("Kimi-K3.1 dsa_config has no index_num_heads")?,
                    )?;
                    w.u32(
                        key("attention.indexer.key_length"),
                        dsa.get("index_head_dim")
                            .and_then(count)
                            .context("Kimi-K3.1 dsa_config has no index_head_dim")?,
                    )?;
                    w.u32(
                        key("attention.indexer.top_k"),
                        dsa.get("index_topk")
                            .and_then(count)
                            .context("Kimi-K3.1 dsa_config has no index_topk")?,
                    )?;
                    let flags: Vec<bool> = (0..orig_blocks)
                        .map(|il| dsa_layers.contains(&(il + 1)))
                        .collect();
                    w.bool_array(key("attention.indexer.types"), &flags);
                    let eps = dsa
                        .get("index_norm_eps")
                        .and_then(Json::as_f64)
                        .unwrap_or_else(|| hp.float(&["rms_norm_eps"]).unwrap_or(1e-5));
                    w.f32(key("attention.layer_norm_epsilon"), eps);
                }
            }
        }
        DeepseekFamily::HunYuanDense => {
            let rope = normalize_rope_parameters(&hp);
            let rp = full_rope_params(&rope);
            let rtype = rp.get("rope_type").and_then(Json::as_str).unwrap_or("");
            if matches!(rtype, "dynamic" | "xdrope") {
                let alpha = rp.get("alpha").and_then(Json::as_f64).unwrap_or(50.0);
                let base = rp
                    .get("rope_theta")
                    .and_then(Json::as_f64)
                    .unwrap_or(10_000.0);
                let dim = match hp.find_count(&["head_dim"])? {
                    Some(d) => d,
                    None => hp.count("hidden_size")? / hp.count("num_attention_heads")?,
                };
                #[allow(clippy::cast_precision_loss)]
                let scaled_base = base * alpha.powf(dim as f64 / (dim - 2) as f64);
                w.f32(key("rope.freq_base"), scaled_base);
                w.string(key("rope.scaling.type"), "none");
                w.f32(key("rope.scaling.factor"), 1.0);
                if rtype == "dynamic" {
                    w.u32(
                        key("rope.scaling.original_context_length"),
                        HUNYUAN_DYNAMIC_CTX,
                    )?;
                    w.u32(key("context_length"), HUNYUAN_DYNAMIC_CTX)?;
                }
            }
        }
        DeepseekFamily::HunYuanMoe => {
            w.u32(
                key("expert_shared_feed_forward_length"),
                hp.count("intermediate_size")?,
            )?;
            let moe_ff = hp
                .get("moe_intermediate_size")
                .and_then(|v| scalar_or_first_count(&v))
                .context("HunYuanMoE config has no moe_intermediate_size")?;
            w.u32(key("expert_feed_forward_length"), moe_ff)?;
            let topk = hp
                .get("moe_topk")
                .and_then(|v| scalar_or_first_count(&v))
                .context("HunYuanMoE config has no moe_topk")?;
            w.u32(key("expert_used_count"), topk)?;
            let shared = hp
                .get("num_shared_expert")
                .and_then(|v| scalar_or_first_count(&v))
                .context("HunYuanMoE config has no num_shared_expert")?;
            w.u32(key("expert_shared_count"), shared)?;

            let rope = normalize_rope_parameters(&hp);
            let rp = full_rope_params(&rope);
            if rp.get("rope_type").and_then(Json::as_str) == Some("dynamic") {
                let alpha = rp.get("alpha").and_then(Json::as_f64).unwrap_or(1000.0);
                let base = rp
                    .get("rope_theta")
                    .and_then(Json::as_f64)
                    .unwrap_or(10_000.0);
                let dim = hp.count("hidden_size")? / hp.count("num_attention_heads")?;
                #[allow(clippy::cast_precision_loss)]
                let scaled_base = base * alpha.powf(dim as f64 / (dim - 2) as f64);
                w.f32(key("rope.freq_base"), scaled_base);
                w.string(key("rope.scaling.type"), "none");
                w.f32(key("rope.scaling.factor"), 1.0);
                w.u32(
                    key("rope.scaling.original_context_length"),
                    HUNYUAN_DYNAMIC_CTX,
                )?;
                w.u32(key("context_length"), HUNYUAN_DYNAMIC_CTX)?;
            }
        }
    }

    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;

    let vocab_size = hp.find_count(&["vocab_size"])?;
    match family {
        DeepseekFamily::Glm4MoeLite
        | DeepseekFamily::GlmDsa
        | DeepseekFamily::GlmLoop
        | DeepseekFamily::Glm5Next => {
            vocab::write_glm_vocab(
                &checkpoint.dir,
                vocab_size,
                vocab::GLM_MOE_SPECIALS,
                options.tokenizer_pre.as_deref(),
                &mut w,
            )?;
        }
        DeepseekFamily::DeepSeek2
        | DeepseekFamily::DeepSeek32
        | DeepseekFamily::DeepSeek2Ocr
        | DeepseekFamily::Mistral4
        | DeepseekFamily::KimiLinear
        | DeepseekFamily::KimiK3
        | DeepseekFamily::KimiK31 => {
            vocab::write_tiktoken_or_bpe_vocab(
                &checkpoint.dir,
                vocab_size,
                &["tiktoken.model"],
                "kimi-k2",
                None,
                options.tokenizer_pre.as_deref(),
                &mut w,
            )?;
        }
        DeepseekFamily::HunYuanDense => {
            let eod = hp
                .find_count(&["eod_token_id"])?
                .and_then(|v| u32::try_from(v).ok());
            vocab::write_hunyuan_dense_vocab(
                &checkpoint.dir,
                vocab_size,
                eod,
                options.tokenizer_pre.as_deref(),
                &mut w,
            )?;
        }
        DeepseekFamily::HunYuanMoe => {
            let bos_override = if checkpoint.dir.join("hy.tiktoken").is_file() {
                Some(HUNYUAN_MOE_BOS_ID)
            } else {
                None
            };
            vocab::write_tiktoken_or_bpe_vocab(
                &checkpoint.dir,
                vocab_size,
                &["hy.tiktoken"],
                "hunyuan",
                bos_override,
                options.tokenizer_pre.as_deref(),
                &mut w,
            )?;
        }
    }

    let tensors = tensors(checkpoint, &hp, family, orig_blocks, orig_kv_heads)?;
    Ok(Converted {
        metadata: w.into_entries(),
        tensors,
    })
}

#[allow(clippy::too_many_lines)]
fn tensors(
    checkpoint: &Checkpoint,
    hp: &Hparams,
    family: DeepseekFamily,
    orig_blocks: usize,
    orig_kv_heads: Option<usize>,
) -> Result<Vec<Emitted>> {
    let tie_embeddings = hp
        .get("tie_word_embeddings")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let n_experts = match family {
        DeepseekFamily::DeepSeek2
        | DeepseekFamily::DeepSeek32
        | DeepseekFamily::DeepSeek2Ocr
        | DeepseekFamily::Mistral4
        | DeepseekFamily::Glm4MoeLite
        | DeepseekFamily::GlmDsa
        | DeepseekFamily::GlmLoop
        | DeepseekFamily::Glm5Next => hp.find_count(&["n_routed_experts"])?,
        DeepseekFamily::KimiLinear
        | DeepseekFamily::KimiK3
        | DeepseekFamily::KimiK31
        | DeepseekFamily::HunYuanMoe => hp.find_count(&["num_local_experts", "num_experts"])?,
        DeepseekFamily::HunYuanDense => None,
    };

    let full_attn_layers: Vec<usize> =
        if matches!(family, DeepseekFamily::KimiK3 | DeepseekFamily::KimiK31) {
            hp.get("linear_attn_config")
                .and_then(|v| v.get("full_attn_layers").cloned())
                .and_then(|v| v.as_array().cloned())
                .map(|arr| arr.iter().filter_map(count).collect())
                .unwrap_or_default()
        } else {
            Vec::new()
        };

    let mut out = Vec::new();
    let mut pending: HashMap<usize, Vec<String>> = HashMap::new();
    // Kimi-K3 residual attention score fusion: (key) -> (is_norm, source_name)
    let mut res_parts: HashMap<String, (bool, String)> = HashMap::new();

    for source in &checkpoint.order {
        if should_skip_tensor(source) || is_multimodal_tensor(source) {
            continue;
        }
        if matches!(
            family,
            DeepseekFamily::DeepSeek2 | DeepseekFamily::DeepSeek32 | DeepseekFamily::DeepSeek2Ocr
        ) && (source.contains("sam_model") || source.contains("qwen2_model"))
        {
            continue;
        }
        let mut name = source
            .replace("model.language_model.", "model.")
            .replace("language_model.model.", "model.")
            .replace("text_model.", "");
        if let Some(rest) = name.strip_prefix("language_model.") {
            name = if rest.starts_with("lm_head.") {
                rest.to_string()
            } else {
                format!("model.{rest}")
            };
        }
        if tie_embeddings && (name == "lm_head.weight" || name == "model.lm_head.weight") {
            continue;
        }

        // Kimi-K3 cross-layer residual attention: fuse `<x>_res_norm.weight * <x>_res_proj.weight`.
        if matches!(family, DeepseekFamily::KimiK3 | DeepseekFamily::KimiK31) {
            let res_match = [
                ("self_attention_res", "attn_res_score.weight"),
                ("mlp_res", "ffn_res_score.weight"),
                ("output_attn_res", "output_res_score.weight"),
            ]
            .into_iter()
            .find_map(|(prefix, target)| {
                if name.ends_with(&format!("{prefix}_norm.weight")) {
                    Some((prefix, target, true))
                } else if name.ends_with(&format!("{prefix}_proj.weight")) {
                    Some((prefix, target, false))
                } else {
                    None
                }
            });
            if let Some((prefix, target, is_norm)) = res_match {
                let bid_opt = name
                    .strip_prefix("model.layers.")
                    .and_then(|r| r.split_once('.').and_then(|(s, _)| s.parse::<usize>().ok()));
                let key = match bid_opt {
                    Some(bid) => format!("{prefix}.{bid}"),
                    None => prefix.to_string(),
                };
                if let Some((other_is_norm, other_src)) = res_parts.remove(&key) {
                    anyhow::ensure!(
                        other_is_norm != is_norm,
                        "duplicate residual tensor for `{key}`"
                    );
                    let a = checkpoint.read_f32(source)?;
                    let b = checkpoint.read_f32(&other_src)?;
                    anyhow::ensure!(
                        a.len() == b.len(),
                        "residual norm/proj length mismatch for `{key}`: {} != {}",
                        a.len(),
                        b.len()
                    );
                    let fused: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x * y).collect();
                    let gguf_name = match bid_opt {
                        Some(bid) => format!("blk.{bid}.{target}"),
                        None => target.to_string(),
                    };
                    let n = fused.len();
                    out.push(Emitted {
                        name: gguf_name,
                        parts: Vec::new(),
                        concat_axis1: false,
                        op: ValueOp::Generated(fused),
                        shape: vec![n],
                        role_f32: true,
                    });
                } else {
                    res_parts.insert(key, (is_norm, source.to_string()));
                }
                continue;
            }
        }

        if let Some(rest) = name.strip_prefix("model.layers.") {
            let (layer_str, suffix) = rest
                .split_once('.')
                .context("a block tensor with no name")?;
            let bid = layer_str.parse::<usize>()?;
            if matches!(
                family,
                DeepseekFamily::DeepSeek2
                    | DeepseekFamily::DeepSeek32
                    | DeepseekFamily::DeepSeek2Ocr
            ) && bid >= orig_blocks
            {
                continue;
            }

            // MLA kv_b_proj -> split into attn_k_b (transposed) and attn_v_b.
            if matches!(
                family,
                DeepseekFamily::DeepSeek2
                    | DeepseekFamily::DeepSeek32
                    | DeepseekFamily::DeepSeek2Ocr
                    | DeepseekFamily::Mistral4
                    | DeepseekFamily::Glm4MoeLite
                    | DeepseekFamily::GlmDsa
                    | DeepseekFamily::GlmLoop
                    | DeepseekFamily::Glm5Next
                    | DeepseekFamily::KimiLinear
                    | DeepseekFamily::KimiK3
                    | DeepseekFamily::KimiK31
            ) && suffix.ends_with("kv_b_proj.weight")
            {
                let n_head_kv =
                    orig_kv_heads.context("MLA kv_b_proj without num_key_value_heads")?;
                let qk_nope = hp.count("qk_nope_head_dim")?;
                let v_head = hp
                    .find_count(&["n_embd_head_v_mla", "v_head_dim"])?
                    .context("MLA kv_b_proj without v_head_dim")?;
                let shape = checkpoint.shape(source)?;
                let kv_lora = shape[1];
                out.push(Emitted {
                    name: format!("blk.{bid}.attn_k_b.weight"),
                    parts: vec![Part::with_op(
                        source,
                        PartOp::MlaSplitKvB {
                            n_head_kv,
                            qk_nope_head_dim: qk_nope,
                            v_head_dim: v_head,
                            take_v: false,
                        },
                    )],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: vec![n_head_kv, kv_lora, qk_nope],
                    role_f32: false,
                });
                out.push(Emitted {
                    name: format!("blk.{bid}.attn_v_b.weight"),
                    parts: vec![Part::with_op(
                        source,
                        PartOp::MlaSplitKvB {
                            n_head_kv,
                            qk_nope_head_dim: qk_nope,
                            v_head_dim: v_head,
                            take_v: true,
                        },
                    )],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: vec![n_head_kv, v_head, kv_lora],
                    role_f32: false,
                });
                continue;
            }

            // llama.cpp keeps Mistral Small 4's gate and up projections in the one tensor
            if matches!(family, DeepseekFamily::Mistral4) && suffix == "mlp.experts.gate_up_proj" {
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

            // Fused 3D expert tensors saved by transformers 5.x (`mlp.experts.{gate_up_proj,down_proj}`).
            if matches!(
                family,
                DeepseekFamily::DeepSeek2
                    | DeepseekFamily::DeepSeek32
                    | DeepseekFamily::DeepSeek2Ocr
                    | DeepseekFamily::Glm4MoeLite
                    | DeepseekFamily::GlmDsa
                    | DeepseekFamily::GlmLoop
                    | DeepseekFamily::Glm5Next
            ) && matches!(
                suffix,
                "mlp.experts.gate_up_proj" | "mlp.experts.gate_up_proj.weight"
            ) {
                let shape = checkpoint.shape(source)?;
                anyhow::ensure!(
                    shape.len() == 3 && shape[1].is_multiple_of(2),
                    "unexpected gate_up_proj shape for `{source}`: {shape:?}"
                );
                let half_shape = vec![shape[0], shape[1] / 2, shape[2]];
                out.push(Emitted {
                    name: format!("blk.{bid}.ffn_gate_exps.weight"),
                    parts: vec![Part::with_op(source, PartOp::SplitHalf { second: false })],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: half_shape.clone(),
                    role_f32: false,
                });
                out.push(Emitted {
                    name: format!("blk.{bid}.ffn_up_exps.weight"),
                    parts: vec![Part::with_op(source, PartOp::SplitHalf { second: true })],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: half_shape,
                    role_f32: false,
                });
                continue;
            }
            if matches!(
                family,
                DeepseekFamily::DeepSeek2
                    | DeepseekFamily::DeepSeek32
                    | DeepseekFamily::DeepSeek2Ocr
                    | DeepseekFamily::Mistral4
                    | DeepseekFamily::Glm4MoeLite
                    | DeepseekFamily::GlmDsa
                    | DeepseekFamily::GlmLoop
                    | DeepseekFamily::Glm5Next
            ) && matches!(
                suffix,
                "mlp.experts.down_proj" | "mlp.experts.down_proj.weight"
            ) {
                out.push(Emitted {
                    name: format!("blk.{bid}.ffn_down_exps.weight"),
                    parts: vec![Part::plain(source)],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: checkpoint.shape(source)?.to_vec(),
                    role_f32: false,
                });
                continue;
            }

            // Per-expert stacking for DeepSeek2, DeepSeek32, Glm4MoeLite, GlmDsa, KimiLinear, and HunYuanMoe.
            let expert_spec = match family {
                DeepseekFamily::DeepSeek2
                | DeepseekFamily::DeepSeek32
                | DeepseekFamily::DeepSeek2Ocr
                | DeepseekFamily::Glm4MoeLite
                | DeepseekFamily::GlmDsa
                | DeepseekFamily::GlmLoop
                | DeepseekFamily::Glm5Next
                | DeepseekFamily::HunYuanMoe
                    if suffix.starts_with("mlp.experts.") =>
                {
                    Some(("mlp.experts", &DEEPSEEK_EXPERTS))
                }
                DeepseekFamily::KimiLinear | DeepseekFamily::KimiK3 | DeepseekFamily::KimiK31
                    if suffix.starts_with("block_sparse_moe.experts.") =>
                {
                    Some(("block_sparse_moe.experts", &KIMI_EXPERTS))
                }
                _ => None,
            };
            if let Some((prefix, projs)) = expert_spec {
                let experts = n_experts.context("MoE expert tensor without expert count")?;
                let held = pending.entry(bid).or_default();
                held.push(source.to_string());
                if held.len() < experts * 3 {
                    continue;
                }
                let held = pending.remove(&bid).unwrap_or_default();
                for (proj, gguf) in projs {
                    let parts = (0..experts)
                        .map(|e| {
                            let wanted = format!(".{prefix}.{e}.{proj}.weight");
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

            // Kimi-K3 shares `self_attn.g_proj.weight` between KDA (`ssm_g`) and MLA (`attn_gate`).
            if matches!(family, DeepseekFamily::KimiK3 | DeepseekFamily::KimiK31)
                && suffix == "self_attn.g_proj.weight"
            {
                let gguf_role = if full_attn_layers.contains(&(bid + 1)) {
                    "attn_gate.weight"
                } else {
                    "ssm_g.weight"
                };
                out.push(Emitted {
                    name: format!("blk.{bid}.{gguf_role}"),
                    parts: vec![Part::plain(source)],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: checkpoint.shape(source)?.to_vec(),
                    role_f32: false,
                });
                continue;
            }

            if matches!(family, DeepseekFamily::Glm5Next) {
                let mapped = match suffix {
                    "hc_attn_fn" | "hc_attn_fn.weight" => Some(("hc_attn_fn.weight", true)),
                    "hc_attn_base" | "hc_attn_base.weight" => Some(("hc_attn_base.weight", true)),
                    "hc_attn_scale" | "hc_attn_scale.weight" => {
                        Some(("hc_attn_scale.weight", true))
                    }
                    "hc_ffn_fn" | "hc_ffn_fn.weight" => Some(("hc_ffn_fn.weight", true)),
                    "hc_ffn_base" | "hc_ffn_base.weight" => Some(("hc_ffn_base.weight", true)),
                    "hc_ffn_scale" | "hc_ffn_scale.weight" => Some(("hc_ffn_scale.weight", true)),
                    "self_attn.indexer.k_norm.weight" => Some(("indexer.k_norm.weight", false)),
                    "self_attn.indexer.k_norm.bias" => Some(("indexer.k_norm.bias", false)),
                    "self_attn.indexer.weights_proj.weight" => Some(("indexer.proj.weight", false)),
                    "self_attn.indexer.wk.weight" => Some(("indexer.attn_k.weight", false)),
                    "self_attn.indexer.wq_b.weight" => Some(("indexer.attn_q_b.weight", false)),
                    "self_attn.indexer.index_kpool_compress_gate"
                    | "self_attn.indexer.index_kpool_compress_gate.weight" => {
                        Some(("indexer_compressor_gate.weight", true))
                    }
                    "self_attn.indexer.index_kpool_compress_ape"
                    | "self_attn.indexer.index_kpool_compress_ape.weight" => {
                        Some(("indexer_compressor_ape.weight", true))
                    }
                    _ => None,
                };
                if let Some((gguf, role_f32)) = mapped {
                    out.push(Emitted {
                        name: format!("blk.{bid}.{gguf}"),
                        parts: vec![Part::plain(source)],
                        concat_axis1: false,
                        op: ValueOp::None,
                        shape: checkpoint.shape(source)?.to_vec(),
                        role_f32,
                    });
                    continue;
                }
            }

            let mut eff_suffix = suffix.to_string();
            if matches!(
                family,
                DeepseekFamily::KimiLinear
                    | DeepseekFamily::KimiK3
                    | DeepseekFamily::KimiK31
                    | DeepseekFamily::Glm5Next
            ) && eff_suffix.ends_with(".dt_bias")
            {
                eff_suffix = eff_suffix.replace(".dt_bias", ".dt_proj.bias");
            }
            let gguf = BLOCK_TENSORS
                .iter()
                .chain(NEXTN_TENSORS.iter())
                .find(|(from, _)| *from == eff_suffix)
                .map(|(_, to)| *to)
                .with_context(|| {
                    format!("can not map tensor `{source}` (suffix `{eff_suffix}`)")
                })?;

            let mut shape = checkpoint.shape(source)?.to_vec();
            if matches!(
                family,
                DeepseekFamily::KimiLinear
                    | DeepseekFamily::KimiK3
                    | DeepseekFamily::KimiK31
                    | DeepseekFamily::Glm5Next
            ) && matches!(
                suffix,
                "self_attn.q_conv1d.weight"
                    | "self_attn.k_conv1d.weight"
                    | "self_attn.v_conv1d.weight"
                    | "attention.q_conv1d.weight"
                    | "attention.k_conv1d.weight"
                    | "attention.v_conv1d.weight"
            ) {
                if shape.len() == 2 {
                    shape = vec![1, shape[0], 1, shape[1]];
                } else if shape.len() == 3 {
                    shape = vec![1, shape[0], 1, shape[2]];
                }
            }
            let op = if suffix.ends_with(".A_log") {
                ValueOp::NegExp
            } else {
                ValueOp::None
            };
            let role = gguf.strip_suffix(".weight").unwrap_or(gguf);
            let role_f32 = F32_ROLES.contains(&role)
                || (matches!(family, DeepseekFamily::Glm5Next)
                    && matches!(role, "ssm_a" | "ssm_dt.bias" | "exp_probs_b.bias"));
            out.push(Emitted {
                name: format!("blk.{bid}.{gguf}"),
                parts: vec![Part::plain(source)],
                concat_axis1: false,
                op,
                shape,
                role_f32,
            });
            continue;
        }

        let gguf = ROOT_TENSORS
            .iter()
            .find(|(from, _)| *from == name)
            .map(|(_, to)| *to)
            .with_context(|| format!("can not map tensor `{source}` (normalized `{name}`)"))?;
        let role_f32 = gguf.starts_with("loop_gate_");
        out.push(Emitted {
            name: gguf.to_string(),
            parts: vec![Part::plain(source)],
            concat_axis1: false,
            op: ValueOp::None,
            shape: checkpoint.shape(source)?.to_vec(),
            role_f32,
        });
    }

    if let Some((bid, held)) = pending.into_iter().next() {
        anyhow::bail!(
            "block {bid} holds {} unprocessed expert tensors",
            held.len()
        );
    }
    if let Some((key, (_, src))) = res_parts.into_iter().next() {
        anyhow::bail!("unpaired Kimi-K3 residual tensor `{src}` for `{key}`");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_or_first_count_reads_array_and_scalar() {
        assert_eq!(
            scalar_or_first_count(&serde_json::json!([32, 32])),
            Some(32)
        );
        assert_eq!(scalar_or_first_count(&serde_json::json!(16)), Some(16));
        assert_eq!(scalar_or_first_count(&serde_json::json!([])), None);
    }
}

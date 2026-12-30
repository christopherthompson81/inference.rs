//! ERNIE 4.5 / MoE, LFM2 / MoE, EXAONE / 4 / MoE, GPT-OSS, and GLM-4 / MoE HF-to-GGUF converters
//! matching llama.cpp's `conversion/{ernie,lfm2,exaone,gpt_oss,glm}.py`.

use std::collections::HashMap;

use anyhow::{Context, Result};
use serde_json::Value as Json;

use super::metadata::{DefaultValue, Hparams, MetadataWriter, count, write_pooling_metadata};
use super::text::{
    flatten_text_config, full_rope_params, hf_class, is_multimodal_tensor,
    llama3_rope_freqs_with_default, normalize_rope_parameters, partial_rope_freqs,
    should_skip_tensor, write_text_metadata,
};
use super::{
    Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, PartOp, ValueOp, vocab,
};

const QUANTIZATION_VERSION: usize = 2;
const EXPERT_GATING_SIGMOID: usize = 2;
pub(super) const SOLAR_OPEN_CLASS: &str = "SolarOpenForCausalLM";
const F32_ROLES: [&str; 4] = [
    "ffn_gate_inp",
    "ffn_gate_inp_shexp",
    "shortconv.conv",
    "attn_norm_2",
];

const MOE_GROUP_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("n_group", DefaultValue::Count(1)),
    ("topk_group", DefaultValue::Count(1)),
    ("first_k_dense_replace", DefaultValue::Count(1)),
];

const LFM2_DEFAULTS: &[(&str, DefaultValue)] = &[("conv_L_cache", DefaultValue::Count(3))];

const ERNIE_MOE_DEFAULTS: &[(&str, DefaultValue)] =
    &[("moe_layer_interval", DefaultValue::Count(1))];

// the prompts llama.cpp's converter stores with a model that speaks, for its own command line tools
const LFM3_ASR_TEMPLATE: &str = concat!(
    r"{{- bos_token -}}",
    r"{{- '<|im_start|>system\nPerform live ASR.<|im_end|>\n' -}}",
    r"{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}",
);
const LFM3_TTS_TEMPLATE: &str = concat!(
    r#"{%- set names = {"ar": "Arabic", "da": "Danish", "de": "German", "el": "Greek", "en": "American English", "#,
    r#""en-us": "American English", "en-gb": "British English", "fi": "Finnish", "fr": "French", "he": "Hebrew", "#,
    r#""it": "Italian", "ja": "Japanese", "ko": "Korean", "nl": "Dutch", "pl": "Polish", "pt": "Portuguese", "#,
    r#""es": "Spanish", "sv": "Swedish", "tr": "Turkish", "zh": "Chinese"} -%}"#,
    r"{%- set code = (language | lower) if language is defined and language else 'en' -%}",
    r"{%- set lang = names[code] if code in names else language -%}",
    r"{%- set v = (voice | lower) if voice is defined and voice and (voice | lower) in ['female', 'male'] else 'female' -%}",
    r"{{- bos_token -}}",
    r"{{- '<|im_start|>system\nPerform TTS in ' + lang + ' using a ' + v + ' voice.<|im_end|>\n' -}}",
    r"{{- '<|im_start|>user\n' + messages[0]['content'] + '<|im_end|>\n' -}}",
    r"{{- '<|im_start|>assistant\n<|audio_start|>' -}}",
);

const NO_DEFAULTS: &[(&str, DefaultValue)] = &[];

const ROOT_TENSORS: [(&str, &str); 6] = [
    ("model.embed_tokens.weight", "token_embd.weight"),
    ("model.norm.weight", "output_norm.weight"),
    ("model.embedding_norm.weight", "token_embd_norm.weight"),
    ("transformer.wte.weight", "token_embd.weight"),
    ("transformer.ln_f.weight", "output_norm.weight"),
    ("lm_head.weight", "output.weight"),
];

const BLOCK_TENSORS: [(&str, &str); 70] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    ("operator_norm.weight", "attn_norm.weight"),
    ("ffn_norm.weight", "ffn_norm.weight"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    (
        "post_self_attn_layernorm.weight",
        "post_attention_norm.weight",
    ),
    ("pre_feedforward_layernorm.weight", "ffn_norm.weight"),
    ("post_feedforward_layernorm.weight", "post_ffw_norm.weight"),
    ("post_mlp_layernorm.weight", "post_ffw_norm.weight"),
    ("post_operator_norm.weight", "post_attention_norm.weight"),
    ("post_ffn_norm.weight", "post_ffw_norm.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.q_proj.bias", "attn_q.bias"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.k_proj.bias", "attn_k.bias"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.v_proj.bias", "attn_v.bias"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.o_proj.bias", "attn_output.bias"),
    ("self_attn.out_proj.weight", "attn_output.weight"),
    ("self_attn.norm.weight", "attn_norm_2.weight"),
    ("self_attn.qkv_proj.weight", "attn_qkv.weight"),
    ("self_attn.output_gate.weight", "attn_gate.weight"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight"),
    ("self_attn.q_layernorm.weight", "attn_q_norm.weight"),
    ("self_attn.k_layernorm.weight", "attn_k_norm.weight"),
    ("self_attn.index_q_proj.weight", "indexer.q_proj.weight"),
    ("self_attn.index_k_proj.weight", "indexer.k_proj.weight"),
    ("self_attn.index_q_norm.weight", "indexer.q_norm.weight"),
    ("self_attn.index_k_norm.weight", "indexer.k_norm.weight"),
    ("self_attn.sinks", "attn_sinks.weight"),
    ("self_attn.sinks.weight", "attn_sinks.weight"),
    ("conv.in_proj.weight", "shortconv.in_proj.weight"),
    ("conv.conv.weight", "shortconv.conv.weight"),
    ("conv.out_proj.weight", "shortconv.out_proj.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
    ("mlp.gate_up_proj.weight", "ffn_up.weight"),
    ("mlp.gate.weight", "ffn_gate_inp.weight"),
    ("block_sparse_moe.gate.weight", "ffn_gate_inp.weight"),
    ("mlp.router.weight", "ffn_gate_inp.weight"),
    ("mlp.router.bias", "ffn_gate_inp.bias"),
    (
        "mlp.shared_experts.gate_proj.weight",
        "ffn_gate_shexp.weight",
    ),
    ("mlp.shared_experts.up_proj.weight", "ffn_up_shexp.weight"),
    (
        "mlp.shared_experts.down_proj.weight",
        "ffn_down_shexp.weight",
    ),
    (
        "mlp.shared_expert.gate_proj.weight",
        "ffn_gate_shexp.weight",
    ),
    ("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight"),
    (
        "mlp.shared_expert.down_proj.weight",
        "ffn_down_shexp.weight",
    ),
    ("feed_forward.w1.weight", "ffn_gate.weight"),
    ("feed_forward.w2.weight", "ffn_down.weight"),
    ("feed_forward.w3.weight", "ffn_up.weight"),
    ("feed_forward.gate.weight", "ffn_gate_inp.weight"),
    ("feed_forward.expert_bias", "exp_probs_b.bias"),
    (
        "mlp.moe_statics.e_score_correction_bias",
        "exp_probs_b.bias",
    ),
    ("mlp.gate.e_score_correction_bias", "exp_probs_b.bias"),
    ("mlp.e_score_correction_bias", "exp_probs_b.bias"),
    (
        "block_sparse_moe.e_score_correction_bias",
        "exp_probs_b.bias",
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
    ("enorm.weight", "nextn.enorm.weight"),
    ("hnorm.weight", "nextn.hnorm.weight"),
    ("shared_head.head.weight", "nextn.shared_head_head.weight"),
    ("shared_head.norm.weight", "nextn.shared_head_norm.weight"),
    ("ln_1.weight", "attn_norm.weight"),
    ("ln_2.weight", "ffn_norm.weight"),
    ("mlp.c_proj.weight", "ffn_down.weight"),
];

const EXAONE1_BLOCK_TENSORS: [(&str, &str); 9] = [
    ("ln_1.weight", "attn_norm.weight"),
    ("ln_2.weight", "ffn_norm.weight"),
    ("attn.attention.q_proj.weight", "attn_q.weight"),
    ("attn.attention.k_proj.weight", "attn_k.weight"),
    ("attn.attention.v_proj.weight", "attn_v.weight"),
    ("attn.attention.out_proj.weight", "attn_output.weight"),
    ("mlp.c_fc_0.weight", "ffn_gate.weight"),
    ("mlp.c_fc_1.weight", "ffn_up.weight"),
    ("mlp.c_proj.weight", "ffn_down.weight"),
];

const ERNIE_EXPERTS: [(&str, &str); 3] = [
    ("gate_proj", "ffn_gate_exps"),
    ("up_proj", "ffn_up_exps"),
    ("down_proj", "ffn_down_exps"),
];

const LFM2_EXPERTS: [(&str, &str); 3] = [
    ("w1", "ffn_gate_exps"),
    ("w2", "ffn_down_exps"),
    ("w3", "ffn_up_exps"),
];

const STANDARD_MOE_EXPERTS: [(&str, &str); 3] = [
    ("down_proj", "ffn_down_exps"),
    ("gate_proj", "ffn_gate_exps"),
    ("up_proj", "ffn_up_exps"),
];

#[derive(Clone, Copy)]
pub(super) enum DecoderFamily {
    Ernie45,
    PaddleOcr,
    Ernie45Moe,
    Lfm2,
    Lfm3,
    Lfm2Moe,
    Exaone,
    Exaone4,
    ExaoneMoe,
    Minimax01,
    MinimaxM2,
    MinimaxM3,
    GptOss,
    Glm4,
    Glm4Moe,
}

impl DecoderFamily {
    fn gguf_arch(self) -> &'static str {
        match self {
            Self::Ernie45 => "ernie4_5",
            Self::PaddleOcr => "paddleocr",
            Self::Ernie45Moe => "ernie4_5-moe",
            Self::Lfm2 => "lfm2",
            Self::Lfm3 => "lfm3",
            Self::Lfm2Moe => "lfm2moe",
            Self::Exaone => "exaone",
            Self::Exaone4 => "exaone4",
            Self::ExaoneMoe => "exaone-moe",
            Self::Minimax01 => "minimax-01",
            Self::MinimaxM2 => "minimax-m2",
            Self::MinimaxM3 => "minimax-m3",
            Self::GptOss => "gpt-oss",
            Self::Glm4 => "glm4",
            Self::Glm4Moe => "glm4moe",
        }
    }

    fn post_attn_is_post_norm(self) -> bool {
        matches!(self, Self::Exaone4 | Self::GptOss | Self::Glm4Moe)
    }
}

/// The width of an LFM2 feed-forward by its config.
pub(crate) fn lfm2_feed_forward_width(config: &Json) -> Result<usize> {
    lfm2_feed_forward_length(&Hparams::new(config.clone(), LFM2_DEFAULTS))
}

fn lfm2_feed_forward_length(hp: &Hparams) -> Result<usize> {
    let mut ff = hp
        .find_count(&["block_ff_dim", "intermediate_size"])?
        .context("LFM2 config has no block_ff_dim / intermediate_size")?;
    let auto_adjust = hp
        .get("block_auto_adjust_ff_dim")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    if auto_adjust {
        ff = (2 * ff) / 3;
        if let Some(mult) = hp.float(&["block_ffn_dim_multiplier"]) {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss
            )]
            {
                ff = (mult * ff as f64) as usize;
            }
        }
        let mult_of = hp.find_count(&["block_multiple_of"])?.unwrap_or(256);
        ff = ff.div_ceil(mult_of) * mult_of;
    }
    Ok(ff)
}

fn write_lfm3_speech_templates(model_type: Option<&str>, w: &mut MetadataWriter) {
    let mut names = Vec::new();
    let mut write = |name: &str, template: String| {
        w.string(format!("tokenizer.chat_template.{name}"), template);
        names.push(name.to_string());
    };
    match model_type {
        Some("lfm3_audio") => {
            write("asr", LFM3_ASR_TEMPLATE.into());
            write("tts", LFM3_TTS_TEMPLATE.into());
        }
        // it opens every turn with an empty think block
        Some("lfm3_omni") => {
            let speaks = "<think></think><|audio_start|>";
            write("tts", LFM3_TTS_TEMPLATE.replace("<|audio_start|>", speaks));
        }
        _ => return,
    }
    w.string_array("tokenizer.chat_templates", &names);
}

fn lfm3_rope_freqs(hp: &Hparams) -> Result<Emitted> {
    let rope = normalize_rope_parameters(hp);
    let partial = full_rope_params(&rope)
        .get("partial_rotary_factor")
        .and_then(Json::as_f64)
        .unwrap_or(1.0);
    let head_dim = hp.count("head_dim")?;
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]
    let rotated = (partial * head_dim as f64) as usize / 2;
    let pairs = head_dim / 2;
    anyhow::ensure!(
        (1..=pairs).contains(&rotated),
        "LFM3 rotates {rotated} of a head's {pairs} pairs"
    );
    Ok(partial_rope_freqs(rotated, pairs))
}

fn is_ernie_mtp_skip(name: &str) -> bool {
    name.starts_with("model.mtp_block.")
        || name.starts_with("model.mtp_emb_norm.")
        || name.starts_with("model.mtp_hidden_norm.")
        || name.starts_with("model.mtp_linear_proj.")
}

fn squeeze_dim1(shape: &[usize]) -> Vec<usize> {
    if shape.len() >= 2 && shape[1] == 1 {
        let mut out = Vec::with_capacity(shape.len() - 1);
        out.push(shape[0]);
        out.extend_from_slice(&shape[2..]);
        out
    } else {
        shape.to_vec()
    }
}

#[allow(clippy::too_many_lines)]
pub(super) fn convert(
    checkpoint: &Checkpoint,
    family: DecoderFamily,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let mut config = flatten_text_config(&checkpoint.config);
    let class = hf_class(&config).unwrap_or_default().to_string();

    // LFM2 / LFM3 / LFM2-MoE replace scalar num_key_value_heads with a per-layer array (0 on conv layers)
    // before TextModel.set_gguf_parameters runs.
    if matches!(
        family,
        DecoderFamily::Lfm2 | DecoderFamily::Lfm3 | DecoderFamily::Lfm2Moe
    ) && let Json::Object(map) = &mut config
        && let Some(types) = map.get("layer_types").and_then(Json::as_array).cloned()
    {
        let kv = map
            .get("num_key_value_heads")
            .and_then(count)
            .or_else(|| map.get("num_attention_heads").and_then(count))
            .context("LFM2 config has no num_key_value_heads")?;
        let is_attn = |t: &str| {
            if matches!(family, DecoderFamily::Lfm2Moe) {
                t == "full_attention"
            } else {
                t != "conv"
            }
        };
        let kv_arr = types
            .iter()
            .map(|t| {
                Json::from(if t.as_str().is_some_and(is_attn) {
                    kv
                } else {
                    0
                })
            })
            .collect();
        map.insert("num_key_value_heads".to_string(), Json::Array(kv_arr));
    }

    // Lfm2Config mirrors block_ff_dim into intermediate_size so TextModel writes feed_forward_length in place.
    if matches!(family, DecoderFamily::Lfm2)
        && let Json::Object(map) = &mut config
        && !map.contains_key("intermediate_size")
        && let Some(ff) = map.get("block_ff_dim").cloned()
    {
        map.insert("intermediate_size".to_string(), ff);
    }

    // GptOssConfig defaults rope_parameters to YaRN (factor 32, orig_ctx 4096, truncate false, beta 32/1).
    if matches!(family, DecoderFamily::GptOss)
        && let Json::Object(map) = &mut config
        && !map.contains_key("rope_parameters")
        && !map.contains_key("rope_scaling")
    {
        let theta = map
            .get("rope_theta")
            .and_then(Json::as_f64)
            .unwrap_or(150_000.0);
        map.insert(
            "rope_parameters".to_string(),
            serde_json::json!({
                "rope_type": "yarn",
                "rope_theta": theta,
                "factor": 32.0,
                "original_max_position_embeddings": 4096,
                "truncate": false,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
            }),
        );
    }

    let defaults = match family {
        DecoderFamily::ExaoneMoe | DecoderFamily::Glm4Moe => MOE_GROUP_DEFAULTS,
        DecoderFamily::Ernie45Moe => ERNIE_MOE_DEFAULTS,
        DecoderFamily::Lfm2 | DecoderFamily::Lfm2Moe => LFM2_DEFAULTS,
        _ => NO_DEFAULTS,
    };
    let mut hp = Hparams::new(config, defaults);
    if !matches!(
        family,
        DecoderFamily::Lfm2 | DecoderFamily::Lfm3 | DecoderFamily::Lfm2Moe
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
        DecoderFamily::ExaoneMoe | DecoderFamily::Glm4Moe => {
            hp.find_count(&["num_nextn_predict_layers"])?.unwrap_or(0)
        }
        DecoderFamily::Glm4 if class == "GlmOcrForConditionalGeneration" => {
            hp.find_count(&["num_nextn_predict_layers"])?.unwrap_or(0)
        }
        DecoderFamily::Exaone4 if class == "Exaone4_5_ForConditionalGeneration" => {
            hp.find_count(&["num_nextn_predict_layers"])?.unwrap_or(0)
        }
        _ => 0,
    };
    let block_count = orig_blocks + n_nextn;
    let arch = family.gguf_arch();
    let key = |name: &str| format!("{arch}.{name}");

    let mut w = MetadataWriter::default();
    write_text_metadata(arch, &checkpoint.dir, &hp, block_count, outtype, &mut w)?;

    match family {
        DecoderFamily::Ernie45 | DecoderFamily::PaddleOcr => {}
        DecoderFamily::Ernie45Moe => {
            w.u32(key("expert_count"), hp.count("moe_num_experts")?)?;
            w.u32(key("expert_used_count"), hp.count("moe_k")?)?;
            w.u32(
                key("interleave_moe_layer_step"),
                hp.count("moe_layer_interval")?,
            )?;
            w.u32(
                key("leading_dense_block_count"),
                hp.count("moe_layer_start_index")?,
            )?;
            if let Some(moe_ff) = hp.find_count(&["moe_intermediate_size"])? {
                w.u32(key("expert_feed_forward_length"), moe_ff)?;
            }
            if let Some(shared_cnt) = hp.find_count(&["moe_num_shared_experts"])? {
                w.u32(key("expert_shared_count"), shared_cnt)?;
                if shared_cnt > 0
                    && let (Some(ff), Some(kv)) = (
                        hp.find_count(&["intermediate_size"])?,
                        hp.find_count(&["num_key_value_heads"])?,
                    )
                    && kv > 0
                {
                    w.u32(key("expert_shared_feed_forward_length"), ff / kv)?;
                }
            }
        }
        DecoderFamily::Lfm2 => {
            w.u32(key("vocab_size"), hp.count("vocab_size")?)?;
            w.u32(key("shortconv.l_cache"), hp.count("conv_L_cache")?)?;
            if let Some(eps) = hp.float(&["norm_eps"]) {
                w.f32(key("attention.layer_norm_rms_epsilon"), eps);
            }
            w.u32(key("feed_forward_length"), lfm2_feed_forward_length(&hp)?)?;
            write_pooling_metadata(&checkpoint.dir, arch, &hp, &mut w)?;
        }
        DecoderFamily::Lfm3 => {
            w.u32(key("rope.dimension_count"), hp.count("head_dim")?)?;
            let types = hp
                .get("layer_types")
                .and_then(|types| types.as_array().cloned())
                .context("LFM3 config has no layer_types")?;
            let sliding = types
                .iter()
                .map(|kind| kind.as_str() == Some("sliding_attention"))
                .collect::<Vec<_>>();
            w.bool_array(key("attention.sliding_window_pattern"), &sliding);
            w.u32(key("attention.sliding_window"), hp.count("sliding_window")?)?;
            w.u32(key("shortconv.l_cache"), hp.count("conv_L_cache")?)?;
        }
        DecoderFamily::Lfm2Moe => {
            w.u32(
                key("expert_feed_forward_length"),
                hp.count("moe_intermediate_size")?,
            )?;
            w.u32(
                key("leading_dense_block_count"),
                hp.count("num_dense_layers")?,
            )?;
            w.u32(key("expert_gating_func"), EXPERT_GATING_SIGMOID)?;
            w.u32(key("vocab_size"), hp.count("vocab_size")?)?;
            w.u32(key("shortconv.l_cache"), hp.count("conv_L_cache")?)?;
        }
        DecoderFamily::Exaone => {
            let rope = normalize_rope_parameters(&hp);
            let rot_factor = rope
                .get("partial_rotary_factor")
                .and_then(Json::as_f64)
                .unwrap_or(1.0);
            let head_dim = hp.count("hidden_size")? / hp.count("num_attention_heads")?;
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss
            )]
            let rope_dim = (rot_factor * head_dim as f64) as usize;
            w.u32(key("rope.dimension_count"), rope_dim)?;
        }
        DecoderFamily::Exaone4 | DecoderFamily::ExaoneMoe => {
            w.u32(key("vocab_size"), hp.count("vocab_size")?)?;
            if let Some(sw) = hp.find_count(&["sliding_window"])? {
                w.u32(key("attention.sliding_window"), sw)?;
                if let Some(types) = hp.get("layer_types").and_then(|v| v.as_array().cloned()) {
                    let pat: Vec<bool> = types
                        .iter()
                        .map(|t| t.as_str() == Some("sliding_attention"))
                        .collect();
                    w.bool_array(key("attention.sliding_window_pattern"), &pat);
                } else if let Some(pat_val) = hp.get("sliding_window_pattern") {
                    let pat: Vec<bool> = if let Some(s) = pat_val.as_str() {
                        let chars: Vec<char> = s.chars().collect();
                        (0..orig_blocks)
                            .map(|i| chars[i % chars.len()] == 'L')
                            .collect()
                    } else if let Some(period) = count(&pat_val) {
                        (0..orig_blocks)
                            .map(|i| !(i + 1).is_multiple_of(period))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    if pat.len() == orig_blocks {
                        w.bool_array(key("attention.sliding_window_pattern"), &pat);
                    }
                }
            }
            if matches!(family, DecoderFamily::ExaoneMoe) {
                let moe_ff = hp.count("moe_intermediate_size")?;
                let shared_cnt = hp.count("num_shared_experts")?;
                w.u32(key("expert_feed_forward_length"), moe_ff)?;
                w.u32(key("expert_shared_count"), shared_cnt)?;
                w.u32(
                    key("expert_shared_feed_forward_length"),
                    moe_ff * shared_cnt,
                )?;
                if let Some(scale) = hp.float(&["routed_scaling_factor"]) {
                    w.f32(key("expert_weights_scale"), scale);
                }
                if let Some(norm) = hp.get("norm_topk_prob").and_then(|v| v.as_bool()) {
                    w.bool(key("expert_weights_norm"), norm);
                }
                let dense = hp
                    .find_count(&["first_k_dense_replace", "first_last_k_dense_replace"])?
                    .unwrap_or(0);
                w.u32(key("leading_dense_block_count"), dense)?;
                w.u32(key("nextn_predict_layers"), n_nextn)?;
                w.string(key("rope.scaling.type"), "none");
            } else if n_nextn > 0 {
                w.u32(key("nextn_predict_layers"), n_nextn)?;
            }
        }
        DecoderFamily::GptOss => {
            w.u32(key("attention.sliding_window"), hp.count("sliding_window")?)?;
            w.u32(
                key("expert_feed_forward_length"),
                hp.count("intermediate_size")?,
            )?;
        }
        DecoderFamily::Minimax01 => {
            w.u32(
                key("expert_feed_forward_length"),
                hp.count("intermediate_size")?,
            )?;
            let alpha = hp
                .float(&["layernorm_full_attention_alpha", "full_attn_alpha_factor"])
                .unwrap_or(1.0);
            w.f32(key("residual_scale"), alpha);
            let head_dim = match hp.find_count(&["head_dim"])? {
                Some(d) => d,
                None => hp.count("hidden_size")? / hp.count("num_attention_heads")?,
            };
            let rope = normalize_rope_parameters(&hp);
            let rotary_dim = match hp.find_count(&["rotary_dim"])? {
                Some(d) => d,
                None => {
                    let partial = full_rope_params(&rope)
                        .get("partial_rotary_factor")
                        .and_then(Json::as_f64)
                        .unwrap_or(1.0);
                    #[allow(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        clippy::cast_precision_loss
                    )]
                    {
                        (head_dim as f64 * partial).round() as usize
                    }
                }
            };
            w.u32(key("rope.dimension_count"), rotary_dim)?;
            let recurrent: Option<Vec<bool>> =
                if let Some(types) = hp.get("layer_types").and_then(|v| v.as_array().cloned()) {
                    Some(
                        types
                            .iter()
                            .map(|t| t.as_str() == Some("linear_attention"))
                            .collect(),
                    )
                } else {
                    hp.get("attn_type_list")
                        .and_then(|v| v.as_array().cloned())
                        .map(|list| list.iter().map(|v| count(v) == Some(0)).collect())
                };
            if let Some(mut flags) = recurrent {
                flags.resize(block_count, false);
                w.bool_array(key("attention.recurrent_layers"), &flags);
            }
        }
        DecoderFamily::MinimaxM2 => {
            w.u32(
                key("expert_feed_forward_length"),
                hp.count("intermediate_size")?,
            )?;
            let head_dim = match hp.find_count(&["head_dim"])? {
                Some(d) => d,
                None => hp.count("hidden_size")? / hp.count("num_attention_heads")?,
            };
            let rope = normalize_rope_parameters(&hp);
            let rotary_dim = match hp.find_count(&["rotary_dim"])? {
                Some(d) => d,
                None => {
                    let partial = full_rope_params(&rope)
                        .get("partial_rotary_factor")
                        .and_then(Json::as_f64)
                        .unwrap_or(1.0);
                    #[allow(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        clippy::cast_precision_loss
                    )]
                    {
                        (head_dim as f64 * partial).round() as usize
                    }
                }
            };
            w.u32(key("rope.dimension_count"), rotary_dim)?;
            if hp
                .find(&[
                    "score_function",
                    "scoring_func",
                    "score_func",
                    "moe_router_activation",
                    "moe_router_activation_func",
                    "expert_selection_fn",
                    "router_score_func",
                    "router_score_function",
                ])
                .is_none()
            {
                w.u32(key("expert_gating_func"), EXPERT_GATING_SIGMOID)?;
            }
        }
        DecoderFamily::MinimaxM3 => {
            w.u32(
                key("expert_feed_forward_length"),
                hp.count("intermediate_size")?,
            )?;
            let shared_cnt = hp.find_count(&["n_shared_experts"])?.unwrap_or(1);
            w.u32(key("expert_shared_count"), shared_cnt)?;
            let scale = hp.float(&["routed_scaling_factor"]).unwrap_or(2.0);
            w.f32(key("expert_weights_scale"), scale);
            w.bool(key("expert_weights_norm"), true);
            w.u32(key("expert_gating_func"), EXPERT_GATING_SIGMOID)?;
            let n_dense =
                if let Some(freq) = hp.get("moe_layer_freq").and_then(|v| v.as_array().cloned()) {
                    freq.iter().take_while(|v| count(v) == Some(0)).count()
                } else {
                    hp.find_count(&["leading_dense_block_count"])?.unwrap_or(0)
                };
            w.u32(key("leading_dense_block_count"), n_dense)?;
            let head_dim = match hp.find_count(&["head_dim"])? {
                Some(d) => d,
                None => hp.count("hidden_size")? / hp.count("num_attention_heads")?,
            };
            let rope = normalize_rope_parameters(&hp);
            let rotary_dim = match hp.find_count(&["rotary_dim"])? {
                Some(d) => d,
                None => {
                    let partial = full_rope_params(&rope)
                        .get("partial_rotary_factor")
                        .and_then(Json::as_f64)
                        .unwrap_or(1.0);
                    #[allow(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        clippy::cast_precision_loss
                    )]
                    {
                        (head_dim as f64 * partial).round() as usize
                    }
                }
            };
            w.u32(key("rope.dimension_count"), rotary_dim)?;
            let (idx_heads, idx_dim, idx_topk, idx_blk, idx_local) =
                if let Some(sac) = hp.get("sparse_attention_config") {
                    (
                        sac.get("sparse_num_index_heads")
                            .and_then(count)
                            .unwrap_or(4),
                        sac.get("sparse_index_dim").and_then(count).unwrap_or(128),
                        sac.get("sparse_topk_blocks").and_then(count).unwrap_or(16),
                        sac.get("sparse_block_size").and_then(count).unwrap_or(128),
                        sac.get("sparse_local_block").and_then(count).unwrap_or(1),
                    )
                } else {
                    (
                        hp.find_count(&["index_n_heads"])?.unwrap_or(4),
                        hp.find_count(&["index_head_dim"])?.unwrap_or(128),
                        hp.find_count(&["index_topk_blocks"])?.unwrap_or(16),
                        hp.find_count(&["index_block_size"])?.unwrap_or(128),
                        hp.find_count(&["index_local_blocks"])?.unwrap_or(1),
                    )
                };
            w.u32(key("attention.indexer.head_count"), idx_heads)?;
            w.u32(key("attention.indexer.key_length"), idx_dim)?;
            w.u32(key("attention.indexer.top_k"), idx_topk)?;
            w.u32(key("attention.indexer.block_size"), idx_blk)?;
            w.u32(key("attention.indexer.local_blocks"), idx_local)?;
            if let Some(freq) = hp
                .get("sparse_attention_config")
                .and_then(|sac| sac.get("sparse_attention_freq").cloned())
                .and_then(|v| v.as_array().cloned())
            {
                let types: Vec<bool> = freq.iter().map(|v| v.as_u64().unwrap_or(0) != 0).collect();
                w.bool_array(key("attention.indexer.types"), &types);
            }
        }
        DecoderFamily::Glm4 => {
            let rope = normalize_rope_parameters(&hp);
            let partial = full_rope_params(&rope)
                .get("partial_rotary_factor")
                .and_then(Json::as_f64)
                .unwrap_or(0.5);
            let head_dim = match hp.find_count(&["head_dim"])? {
                Some(d) => d,
                None => hp.count("hidden_size")? / hp.count("num_attention_heads")?,
            };
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss
            )]
            let rope_dim = (head_dim as f64 * partial) as usize;
            w.u32(key("rope.dimension_count"), rope_dim)?;
            if n_nextn > 0 || hp.raw().get("num_nextn_predict_layers").is_some() {
                w.u32(key("nextn_predict_layers"), n_nextn)?;
            }
        }
        DecoderFamily::Glm4Moe => {
            let rope = normalize_rope_parameters(&hp);
            let partial = full_rope_params(&rope)
                .get("partial_rotary_factor")
                .and_then(Json::as_f64)
                .unwrap_or(0.5);
            let head_dim = match hp.find_count(&["head_dim"])? {
                Some(d) => d,
                None => hp.count("hidden_size")? / hp.count("num_attention_heads")?,
            };
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss
            )]
            let rope_dim = (head_dim as f64 * partial) as usize;
            w.u32(key("rope.dimension_count"), rope_dim)?;
            if let Some(n) = hp.find_count(&["n_routed_experts"])? {
                w.u32(key("expert_count"), n)?;
            }
            if let Some(n) = hp.find_count(&["moe_intermediate_size"])? {
                w.u32(key("expert_feed_forward_length"), n)?;
            }
            if let Some(n) = hp.find_count(&["n_shared_experts"])? {
                w.u32(key("expert_shared_count"), n)?;
            }
            if let Some(n) = hp.find_count(&["first_k_dense_replace"])? {
                w.u32(key("leading_dense_block_count"), n)?;
            }
            w.u32(key("expert_gating_func"), EXPERT_GATING_SIGMOID)?;
            if let Some(v) = hp.float(&["routed_scaling_factor"]) {
                w.f32(key("expert_weights_scale"), v);
            }
            if let Some(v) = hp.get("norm_topk_prob").and_then(|v| v.as_bool()) {
                w.bool(key("expert_weights_norm"), v);
            }
            if hp.raw().get("num_nextn_predict_layers").is_some() {
                w.u32(key("nextn_predict_layers"), n_nextn)?;
            }
        }
    }

    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;

    let vocab_size = hp.find_count(&["vocab_size"])?;
    match family {
        DecoderFamily::Ernie45 | DecoderFamily::PaddleOcr | DecoderFamily::Ernie45Moe => {
            vocab::write_sentencepiece_vocab(&checkpoint.dir, vocab_size, &mut w)?;
            vocab::write_add_prefix_space(&checkpoint.dir, &mut w)?;
        }
        DecoderFamily::Glm4 => {
            vocab::write_glm_vocab(
                &checkpoint.dir,
                vocab_size,
                vocab::GLM_SPECIALS,
                options.tokenizer_pre.as_deref(),
                &mut w,
            )?;
        }
        DecoderFamily::Glm4Moe => {
            let specials = match class.as_str() {
                SOLAR_OPEN_CLASS => vocab::SOLAR_OPEN_SPECIALS,
                _ => vocab::GLM_MOE_SPECIALS,
            };
            vocab::write_glm_vocab(
                &checkpoint.dir,
                vocab_size,
                specials,
                options.tokenizer_pre.as_deref(),
                &mut w,
            )?;
        }
        _ => {
            vocab::write_auto_vocab(
                &checkpoint.dir,
                vocab_size,
                options.tokenizer_pre.as_deref(),
                &mut w,
            )?;
        }
    }
    if matches!(family, DecoderFamily::Lfm3) {
        write_lfm3_speech_templates(checkpoint.config["model_type"].as_str(), &mut w);
    }

    let tensors = tensors(checkpoint, &hp, family, orig_blocks, block_count, n_nextn)?;
    Ok(Converted {
        metadata: w.into_entries(),
        tensors,
    })
}

#[allow(clippy::too_many_lines)]
fn tensors(
    checkpoint: &Checkpoint,
    hp: &Hparams,
    family: DecoderFamily,
    orig_blocks: usize,
    block_count: usize,
    n_nextn: usize,
) -> Result<Vec<Emitted>> {
    let mut out = Vec::new();
    if matches!(
        family,
        DecoderFamily::Exaone | DecoderFamily::Exaone4 | DecoderFamily::ExaoneMoe
    ) {
        let default_factor = if matches!(family, DecoderFamily::Exaone) {
            8.0
        } else {
            16.0
        };
        if let Some(freqs) = llama3_rope_freqs_with_default(hp, default_factor)? {
            out.push(freqs);
        }
    }

    if matches!(family, DecoderFamily::Lfm3) {
        out.push(lfm3_rope_freqs(hp)?);
    }

    let rope = normalize_rope_parameters(hp);
    let glm4_mrope = matches!(family, DecoderFamily::Glm4) && rope.contains_key("mrope_section");
    let glm4_head_dim = if glm4_mrope {
        match hp.find_count(&["head_dim"])? {
            Some(d) => d,
            None => hp.count("hidden_size")? / hp.count("num_attention_heads")?,
        }
    } else {
        0
    };
    let glm4_rotary_dim = if glm4_mrope {
        let partial = full_rope_params(&rope)
            .get("partial_rotary_factor")
            .and_then(Json::as_f64)
            .unwrap_or(0.5);
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        {
            (glm4_head_dim as f64 * partial) as usize
        }
    } else {
        0
    };

    let n_experts = match family {
        DecoderFamily::Ernie45Moe => Some(hp.count("moe_num_experts")?),
        DecoderFamily::Lfm2Moe
        | DecoderFamily::ExaoneMoe
        | DecoderFamily::Minimax01
        | DecoderFamily::MinimaxM2
        | DecoderFamily::MinimaxM3 => hp.find_count(&["num_local_experts", "num_experts"])?,
        DecoderFamily::Glm4Moe => hp.find_count(&["n_routed_experts"])?,
        _ => None,
    };

    let mut pending: HashMap<usize, Vec<String>> = HashMap::new();
    for source in &checkpoint.order {
        if should_skip_tensor(source) || is_multimodal_tensor(source) {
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
        if matches!(
            family,
            DecoderFamily::Ernie45 | DecoderFamily::PaddleOcr | DecoderFamily::Ernie45Moe
        ) {
            name = name.replace("ernie.", "model.");
        }
        if matches!(family, DecoderFamily::Lfm2 | DecoderFamily::Lfm3) {
            name = name
                .replace("lfm.model.", "model.")
                .replace("lfm.", "model.");
        }
        if matches!(family, DecoderFamily::Ernie45Moe) && is_ernie_mtp_skip(&name) {
            continue;
        }
        if matches!(family, DecoderFamily::MinimaxM3) && name.starts_with("mtp.") {
            continue;
        }

        // EXAONE 4.5 / EXAONE MoE MTP tensor replication and layer offset remapping.
        if matches!(family, DecoderFamily::Exaone4 | DecoderFamily::ExaoneMoe)
            && name.starts_with("mtp.")
        {
            if n_nextn == 0 {
                continue;
            }
            if let Some(layer_rest) = name.strip_prefix("mtp.layers.") {
                let (idx_str, tail) = layer_rest
                    .split_once('.')
                    .context("an EXAONE MTP block tensor with no name")?;
                let idx = idx_str.parse::<usize>()?;
                let share = hp
                    .get("mtp_share_layers")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                if share {
                    for k in 0..n_nextn {
                        let mapped = format!("model.layers.{}.{tail}", orig_blocks + k);
                        emit_block_tensor(
                            checkpoint,
                            hp,
                            family,
                            source,
                            &mapped,
                            n_experts,
                            glm4_mrope,
                            glm4_head_dim,
                            glm4_rotary_dim,
                            &mut pending,
                            &mut out,
                        )?;
                    }
                    continue;
                }
                name = format!("model.layers.{}.{tail}", orig_blocks + idx);
            } else {
                let (stem, suffix) = name
                    .rsplit_once('.')
                    .context("an EXAONE MTP root tensor with no suffix")?;
                let mapped = match stem {
                    "mtp.fc" => "nextn.eh_proj",
                    "mtp.pre_fc_norm_embedding" => "nextn.enorm",
                    "mtp.pre_fc_norm_hidden" => "nextn.hnorm",
                    "mtp.norm" => "nextn.shared_head_norm",
                    _ => continue,
                };
                for bid in orig_blocks..block_count {
                    out.push(Emitted {
                        name: format!("blk.{bid}.{mapped}.{suffix}"),
                        parts: vec![Part::plain(source)],
                        concat_axis1: false,
                        op: ValueOp::None,
                        shape: checkpoint.shape(source)?.to_vec(),
                        role_f32: false,
                    });
                }
                continue;
            }
        }

        if name.starts_with("model.layers.") || name.starts_with("transformer.h.") {
            emit_block_tensor(
                checkpoint,
                hp,
                family,
                source,
                &name,
                n_experts,
                glm4_mrope,
                glm4_head_dim,
                glm4_rotary_dim,
                &mut pending,
                &mut out,
            )?;
            continue;
        }

        let gguf = match name.as_str() {
            "model.embedding_norm.weight" if matches!(family, DecoderFamily::Lfm3) => {
                "output_norm.weight"
            }
            _ => ROOT_TENSORS
                .iter()
                .find(|(from, _)| *from == name)
                .map(|(_, to)| *to)
                .with_context(|| format!("can not map tensor `{source}` (normalized `{name}`)"))?,
        };
        out.push(Emitted {
            name: gguf.to_string(),
            parts: vec![Part::plain(source)],
            concat_axis1: false,
            op: if matches!(family, DecoderFamily::MinimaxM3) && name.ends_with("norm.weight") {
                ValueOp::AddOne
            } else {
                ValueOp::None
            },
            shape: checkpoint.shape(source)?.to_vec(),
            role_f32: false,
        });
    }

    if let Some((bid, held)) = pending.into_iter().next() {
        anyhow::bail!(
            "block {bid} holds {} unprocessed expert tensors",
            held.len()
        );
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn emit_block_tensor(
    checkpoint: &Checkpoint,
    hp: &Hparams,
    family: DecoderFamily,
    source: &str,
    normalized: &str,
    n_experts: Option<usize>,
    glm4_mrope: bool,
    glm4_head_dim: usize,
    glm4_rotary_dim: usize,
    pending: &mut HashMap<usize, Vec<String>>,
    out: &mut Vec<Emitted>,
) -> Result<()> {
    let rest = normalized
        .strip_prefix("model.layers.")
        .or_else(|| normalized.strip_prefix("transformer.h."))
        .with_context(|| format!("unexpected block tensor `{normalized}`"))?;
    let (layer_str, suffix) = rest
        .split_once('.')
        .context("a block tensor with no name")?;
    let bid = layer_str.parse::<usize>()?;

    // ERNIE 4.5 dense: split fused qkv_proj and up_gate_proj.
    if matches!(family, DecoderFamily::Ernie45 | DecoderFamily::PaddleOcr) {
        if suffix == "self_attn.qkv_proj.weight" {
            let heads = hp.count("num_attention_heads")?;
            let kv_heads = hp.find_count(&["num_key_value_heads"])?.unwrap_or(heads);
            let head_dim = match hp.find_count(&["head_dim"])? {
                Some(d) => d,
                None => hp.count("hidden_size")? / heads,
            };
            let shape = checkpoint.shape(source)?;
            let (q_len, k_len, v_len) =
                (heads * head_dim, kv_heads * head_dim, kv_heads * head_dim);
            for (gguf, start, len) in [
                ("attn_q.weight", 0, q_len),
                ("attn_k.weight", q_len, k_len),
                ("attn_v.weight", q_len + k_len, v_len),
            ] {
                out.push(Emitted {
                    name: format!("blk.{bid}.{gguf}"),
                    parts: vec![Part::with_op(source, PartOp::SliceAxis0 { start, len })],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: vec![len, shape[1]],
                    role_f32: false,
                });
            }
            return Ok(());
        }
        if suffix == "mlp.up_gate_proj.weight" {
            let shape = checkpoint.shape(source)?;
            let half = shape[0] / 2;
            for (gguf, start) in [("ffn_gate.weight", 0), ("ffn_up.weight", half)] {
                out.push(Emitted {
                    name: format!("blk.{bid}.{gguf}"),
                    parts: vec![Part::with_op(
                        source,
                        PartOp::SliceAxis0 { start, len: half },
                    )],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: vec![half, shape[1]],
                    role_f32: false,
                });
            }
            return Ok(());
        }
    }

    // GPT-OSS float experts: transpose last 2 dims; gate_up_proj splits even/odd rows.
    if matches!(family, DecoderFamily::GptOss) {
        if suffix == "mlp.experts.down_proj" {
            let shape = checkpoint.shape(source)?;
            anyhow::ensure!(shape.len() == 3, "expected 3D down_proj, got {shape:?}");
            out.push(Emitted {
                name: format!("blk.{bid}.ffn_down_exps.weight"),
                parts: vec![Part::with_op(source, PartOp::TransposeLast2)],
                concat_axis1: false,
                op: ValueOp::None,
                shape: vec![shape[0], shape[2], shape[1]],
                role_f32: false,
            });
            return Ok(());
        }
        if suffix == "mlp.experts.down_proj_bias" {
            out.push(Emitted {
                name: format!("blk.{bid}.ffn_down_exps.bias"),
                parts: vec![Part::plain(source)],
                concat_axis1: false,
                op: ValueOp::None,
                shape: checkpoint.shape(source)?.to_vec(),
                role_f32: false,
            });
            return Ok(());
        }
        if suffix == "mlp.experts.gate_up_proj" {
            let shape = checkpoint.shape(source)?;
            anyhow::ensure!(
                shape.len() == 3 && shape[2].is_multiple_of(2),
                "expected 3D [exp, in, 2*ff] gate_up_proj, got {shape:?}"
            );
            let out_shape = vec![shape[0], shape[2] / 2, shape[1]];
            for (gguf, odd) in [
                ("ffn_gate_exps.weight", false),
                ("ffn_up_exps.weight", true),
            ] {
                out.push(Emitted {
                    name: format!("blk.{bid}.{gguf}"),
                    parts: vec![Part::with_op(
                        source,
                        PartOp::TransposeAndDeinterleaveAxis1 { odd },
                    )],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: out_shape.clone(),
                    role_f32: false,
                });
            }
            return Ok(());
        }
        if suffix == "mlp.experts.gate_up_proj_bias" {
            let shape = checkpoint.shape(source)?;
            let last = *shape.last().context("empty gate_up_proj_bias shape")?;
            let mut out_shape = shape.to_vec();
            *out_shape.last_mut().expect("non-empty") = last / 2;
            for (gguf, odd) in [("ffn_gate_exps.bias", false), ("ffn_up_exps.bias", true)] {
                out.push(Emitted {
                    name: format!("blk.{bid}.{gguf}"),
                    parts: vec![Part::with_op(source, PartOp::DeinterleaveLastAxis { odd })],
                    concat_axis1: false,
                    op: ValueOp::None,
                    shape: out_shape.clone(),
                    role_f32: false,
                });
            }
            return Ok(());
        }
    }

    // Per-expert stacking for ERNIE 4.5 MoE, LFM2-MoE, EXAONE-MoE, and GLM-4-MoE.
    let expert_spec = match family {
        DecoderFamily::Ernie45Moe if suffix.starts_with("mlp.experts.") => {
            Some(("mlp.experts", &ERNIE_EXPERTS))
        }
        DecoderFamily::Lfm2Moe if suffix.starts_with("feed_forward.experts.") => {
            Some(("feed_forward.experts", &LFM2_EXPERTS))
        }
        DecoderFamily::Minimax01 | DecoderFamily::MinimaxM2 | DecoderFamily::MinimaxM3
            if suffix.starts_with("block_sparse_moe.experts.") =>
        {
            Some(("block_sparse_moe.experts", &LFM2_EXPERTS))
        }
        DecoderFamily::ExaoneMoe | DecoderFamily::Glm4Moe if suffix.starts_with("mlp.experts.") => {
            Some(("mlp.experts", &STANDARD_MOE_EXPERTS))
        }
        _ => None,
    };
    if let Some((prefix, projs)) = expert_spec {
        let experts = n_experts.context("MoE expert tensor without expert count")?;
        let held = pending.entry(bid).or_default();
        held.push(source.to_string());
        if held.len() < experts * 3 {
            return Ok(());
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
        return Ok(());
    }

    let gguf = if matches!(family, DecoderFamily::Exaone) {
        EXAONE1_BLOCK_TENSORS
            .iter()
            .find(|(from, _)| *from == suffix)
            .map(|(_, to)| *to)
            .with_context(|| format!("can not map EXAONE tensor `{source}`"))?
    } else if matches!(family, DecoderFamily::Lfm3) && suffix == "self_attn.gate_proj.weight" {
        "attn_gate.weight"
    } else if family.post_attn_is_post_norm() && suffix == "post_attention_layernorm.weight" {
        "post_attention_norm.weight"
    } else {
        BLOCK_TENSORS
            .iter()
            .find(|(from, _)| *from == suffix)
            .map(|(_, to)| *to)
            .with_context(|| format!("can not map tensor `{source}` (suffix `{suffix}`)"))?
    };

    let mut shape = checkpoint.shape(source)?.to_vec();
    if suffix == "conv.conv.weight" {
        shape = squeeze_dim1(&shape);
    }

    let part_op = if glm4_mrope
        && matches!(
            suffix,
            "self_attn.q_proj.weight"
                | "self_attn.q_proj.bias"
                | "self_attn.k_proj.weight"
                | "self_attn.k_proj.bias"
        ) {
        PartOp::NormalToNeox {
            head_dim: glm4_head_dim,
            rotary_dim: glm4_rotary_dim,
        }
    } else {
        PartOp::None
    };

    let role = gguf.strip_suffix(".weight").unwrap_or_default();
    let role_f32 = F32_ROLES.contains(&role)
        || gguf == "exp_probs_b.bias"
        || (matches!(family, DecoderFamily::MinimaxM3) && gguf.starts_with("indexer."));
    let op = if matches!(family, DecoderFamily::MinimaxM3) && source.ends_with("norm.weight") {
        ValueOp::AddOne
    } else {
        ValueOp::None
    };
    out.push(Emitted {
        name: format!("blk.{bid}.{gguf}"),
        parts: vec![Part::with_op(source, part_op)],
        concat_axis1: false,
        op,
        shape,
        role_f32,
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squeeze_dim1_removes_singleton_conv_axis() {
        assert_eq!(squeeze_dim1(&[32, 1, 3]), vec![32, 3]);
        assert_eq!(squeeze_dim1(&[32, 4, 3]), vec![32, 4, 3]);
        assert_eq!(squeeze_dim1(&[32]), vec![32]);
    }

    #[test]
    fn lfm2_feed_forward_length_handles_auto_adjust_and_raw_modes() {
        let raw = Hparams::new(
            serde_json::json!({
                "block_ff_dim": 64,
                "block_auto_adjust_ff_dim": false,
            }),
            NO_DEFAULTS,
        );
        assert_eq!(lfm2_feed_forward_length(&raw).unwrap(), 64);

        let adjusted = Hparams::new(
            serde_json::json!({
                "block_ff_dim": 1000,
                "block_auto_adjust_ff_dim": true,
                "block_ffn_dim_multiplier": 1.5,
                "block_multiple_of": 256,
            }),
            NO_DEFAULTS,
        );
        // (2 * 1000) / 3 = 666 -> * 1.5 = 999 -> ceil to multiple of 256 = 1024
        assert_eq!(lfm2_feed_forward_length(&adjusted).unwrap(), 1024);
    }
}

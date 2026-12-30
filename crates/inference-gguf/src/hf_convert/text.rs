//! Shared `TextModel` conversion base and standard decoder architectures: Llama (plus Mistral, Mixtral, SmolLM3) and
//! Qwen2 / Qwen2MoE / Qwen3 / Qwen3MoE, matching llama.cpp's `conversion/base.py`, `llama.py`, and `qwen.py`.

use std::collections::HashMap;

use anyhow::{Context, Result};
use serde_json::{Map, Value as Json};

use super::metadata::{
    DefaultValue, Hparams, MetadataWriter, count, write_pooling_metadata, write_sampling_metadata,
};
use super::{
    Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, PartOp, ValueOp,
    nemotron_decision, vocab,
};

const QUANTIZATION_VERSION: usize = 2;
// what llama.cpp divides the frequency of a pair by to leave it unrotated
const UNROTATED_FACTOR: f32 = 1e30;
const CODELLAMA_VOCAB_SIZE: usize = 32_016;
const GRANITE_SMALL_VOCAB_SIZE: usize = 49_152;
const DEFAULT_SMOLLM3_NO_ROPE_INTERVAL: usize = 4;
// `_tensor_requires_f32` roles present in Llama / Qwen models
const F32_ROLES: [&str; 2] = ["ffn_gate_inp", "ffn_gate_inp_shexp"];

const EXPERT_GATING_SOFTMAX: usize = 1;
const EXPERT_GATING_SIGMOID: usize = 2;
const EXPERT_GATING_SQRTSOFTPLUS: usize = 4;

const LLAMA_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(32_000)),
    ("hidden_size", DefaultValue::Count(4096)),
    ("intermediate_size", DefaultValue::Count(11_008)),
    ("num_hidden_layers", DefaultValue::Count(32)),
    ("num_attention_heads", DefaultValue::Count(32)),
    ("max_position_embeddings", DefaultValue::Count(2048)),
    ("rms_norm_eps", DefaultValue::Float(1e-6)),
    ("rope_theta", DefaultValue::Float(10_000.0)),
];

const MISTRAL_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(32_000)),
    ("hidden_size", DefaultValue::Count(4096)),
    ("intermediate_size", DefaultValue::Count(14_336)),
    ("num_hidden_layers", DefaultValue::Count(32)),
    ("num_attention_heads", DefaultValue::Count(32)),
    ("num_key_value_heads", DefaultValue::Count(8)),
    ("max_position_embeddings", DefaultValue::Count(131_072)),
    ("rms_norm_eps", DefaultValue::Float(1e-6)),
    ("rope_theta", DefaultValue::Float(10_000.0)),
];

const MIXTRAL_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(32_000)),
    ("hidden_size", DefaultValue::Count(4096)),
    ("intermediate_size", DefaultValue::Count(14_336)),
    ("num_hidden_layers", DefaultValue::Count(32)),
    ("num_attention_heads", DefaultValue::Count(32)),
    ("num_key_value_heads", DefaultValue::Count(8)),
    ("max_position_embeddings", DefaultValue::Count(131_072)),
    ("rms_norm_eps", DefaultValue::Float(1e-5)),
    ("rope_theta", DefaultValue::Float(1_000_000.0)),
    ("num_local_experts", DefaultValue::Count(8)),
    ("num_experts_per_tok", DefaultValue::Count(2)),
];

const SMOLLM3_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(128_256)),
    ("hidden_size", DefaultValue::Count(2048)),
    ("intermediate_size", DefaultValue::Count(11_008)),
    ("num_hidden_layers", DefaultValue::Count(36)),
    ("num_attention_heads", DefaultValue::Count(16)),
    ("num_key_value_heads", DefaultValue::Count(4)),
    ("max_position_embeddings", DefaultValue::Count(32_768)),
    ("rms_norm_eps", DefaultValue::Float(1e-6)),
    ("rope_theta", DefaultValue::Float(2_000_000.0)),
];

const QWEN2_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(151_936)),
    ("hidden_size", DefaultValue::Count(4096)),
    ("intermediate_size", DefaultValue::Count(22_016)),
    ("num_hidden_layers", DefaultValue::Count(32)),
    ("num_attention_heads", DefaultValue::Count(32)),
    ("max_position_embeddings", DefaultValue::Count(32_768)),
    ("rms_norm_eps", DefaultValue::Float(1e-6)),
    ("rope_theta", DefaultValue::Float(10_000.0)),
];

const QWEN2_MOE_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(151_936)),
    ("hidden_size", DefaultValue::Count(2048)),
    ("intermediate_size", DefaultValue::Count(5632)),
    ("num_hidden_layers", DefaultValue::Count(24)),
    ("num_attention_heads", DefaultValue::Count(16)),
    ("max_position_embeddings", DefaultValue::Count(32_768)),
    ("rms_norm_eps", DefaultValue::Float(1e-6)),
    ("rope_theta", DefaultValue::Float(10_000.0)),
    ("num_experts", DefaultValue::Count(60)),
    ("num_experts_per_tok", DefaultValue::Count(4)),
    ("moe_intermediate_size", DefaultValue::Count(1408)),
    ("shared_expert_intermediate_size", DefaultValue::Count(5632)),
];

const QWEN3_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(151_936)),
    ("hidden_size", DefaultValue::Count(4096)),
    ("intermediate_size", DefaultValue::Count(22_016)),
    ("num_hidden_layers", DefaultValue::Count(32)),
    ("num_attention_heads", DefaultValue::Count(32)),
    ("max_position_embeddings", DefaultValue::Count(32_768)),
    ("rms_norm_eps", DefaultValue::Float(1e-6)),
    ("rope_theta", DefaultValue::Float(10_000.0)),
];

const QWEN3_MOE_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(151_936)),
    ("hidden_size", DefaultValue::Count(2048)),
    ("intermediate_size", DefaultValue::Count(6144)),
    ("num_hidden_layers", DefaultValue::Count(24)),
    ("num_attention_heads", DefaultValue::Count(32)),
    ("num_key_value_heads", DefaultValue::Count(4)),
    ("max_position_embeddings", DefaultValue::Count(32_768)),
    ("rms_norm_eps", DefaultValue::Float(1e-6)),
    ("rope_theta", DefaultValue::Float(10_000.0)),
    ("num_local_experts", DefaultValue::Count(128)),
    ("num_experts_per_tok", DefaultValue::Count(8)),
    ("moe_intermediate_size", DefaultValue::Count(768)),
];

const GEMMA_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(256_000)),
    ("hidden_size", DefaultValue::Count(3072)),
    ("intermediate_size", DefaultValue::Count(24_576)),
    ("num_hidden_layers", DefaultValue::Count(28)),
    ("num_attention_heads", DefaultValue::Count(16)),
    ("num_key_value_heads", DefaultValue::Count(16)),
    ("head_dim", DefaultValue::Count(256)),
    ("max_position_embeddings", DefaultValue::Count(8192)),
    ("rms_norm_eps", DefaultValue::Float(1e-6)),
    ("rope_theta", DefaultValue::Float(10_000.0)),
];

const GEMMA2_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(256_000)),
    ("hidden_size", DefaultValue::Count(2304)),
    ("intermediate_size", DefaultValue::Count(9216)),
    ("num_hidden_layers", DefaultValue::Count(26)),
    ("num_attention_heads", DefaultValue::Count(8)),
    ("num_key_value_heads", DefaultValue::Count(4)),
    ("head_dim", DefaultValue::Count(256)),
    ("max_position_embeddings", DefaultValue::Count(8192)),
    ("rms_norm_eps", DefaultValue::Float(1e-6)),
    ("rope_theta", DefaultValue::Float(10_000.0)),
    ("attn_logit_softcapping", DefaultValue::Float(50.0)),
    ("final_logit_softcapping", DefaultValue::Float(30.0)),
    ("sliding_window", DefaultValue::Count(4096)),
];

const OLMOE_DEFAULTS: &[(&str, DefaultValue)] = &[("rms_norm_eps", DefaultValue::Float(1e-5))];

const LLAMA4_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(202_048)),
    ("hidden_size", DefaultValue::Count(5120)),
    ("intermediate_size", DefaultValue::Count(8192)),
    ("intermediate_size_mlp", DefaultValue::Count(16_384)),
    ("num_attention_heads", DefaultValue::Count(40)),
    ("num_key_value_heads", DefaultValue::Count(8)),
    ("head_dim", DefaultValue::Count(128)),
    ("max_position_embeddings", DefaultValue::Count(131_072)),
    ("rms_norm_eps", DefaultValue::Float(1e-5)),
    ("rope_theta", DefaultValue::Float(500_000.0)),
    ("num_local_experts", DefaultValue::Count(16)),
    ("num_experts_per_tok", DefaultValue::Count(1)),
    ("interleave_moe_layer_step", DefaultValue::Count(1)),
];

const QWEN3_ASR_CHAT_TEMPLATE: &str = "\
{%- for message in messages -%}\n\
{{- '<|im_start|>' + message.role + '\\n' -}}\n\
{%- if message.role == 'assistant' and message.reasoning_content is defined and message.reasoning_content -%}\n\
{{- message.reasoning_content + '<asr_text>' -}}\n\
{%- endif -%}\n\
{{- message.content + '<|im_end|>\\n' -}}\n\
{%- endfor -%}\n\
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}\n";

// Higgs Audio v3 STT keeps its Qwen3 decoder at the root and the head among the audio decoder's
pub(super) const HIGGS_AUDIO_CLASS: &str = "HiggsAudio3Model";
const HIGGS_AUDIO_HEAD: &str = "audio_decoder_proj.text_";

const ROOT_TENSORS: [(&str, &str); 4] = [
    ("model.embed_tokens.weight", "token_embd.weight"),
    ("model.norm.weight", "output_norm.weight"),
    ("model.norm.bias", "output_norm.bias"),
    ("lm_head.weight", "output.weight"),
];

const BLOCK_TENSORS: [(&str, &str); 41] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    ("input_layernorm.bias", "attn_norm.bias"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    ("post_attention_layernorm.bias", "ffn_norm.bias"),
    ("pre_attention_layernorm.weight", "attn_norm.weight"),
    ("pre_mlp_layernorm.weight", "ffn_norm.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.q_proj.bias", "attn_q.bias"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.k_proj.bias", "attn_k.bias"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.v_proj.bias", "attn_v.bias"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.o_proj.bias", "attn_output.bias"),
    ("self_attn.gate_proj.weight", "attn_gate.weight"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.gate_proj.bias", "ffn_gate.bias"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.up_proj.bias", "ffn_up.bias"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
    ("mlp.down_proj.bias", "ffn_down.bias"),
    ("feed_forward.gate_proj.weight", "ffn_gate.weight"),
    ("feed_forward.up_proj.weight", "ffn_up.weight"),
    ("feed_forward.down_proj.weight", "ffn_down.weight"),
    ("feed_forward.router.weight", "ffn_gate_inp.weight"),
    (
        "feed_forward.shared_expert.gate_proj.weight",
        "ffn_gate_shexp.weight",
    ),
    (
        "feed_forward.shared_expert.up_proj.weight",
        "ffn_up_shexp.weight",
    ),
    (
        "feed_forward.shared_expert.down_proj.weight",
        "ffn_down_shexp.weight",
    ),
    ("mlp.c_fc.weight", "ffn_up.weight"),
    ("mlp.c_fc.bias", "ffn_up.bias"),
    ("mlp.c_proj.weight", "ffn_down.weight"),
    ("mlp.c_proj.bias", "ffn_down.bias"),
    ("mlp.gate.weight", "ffn_gate_inp.weight"),
    ("block_sparse_moe.gate.weight", "ffn_gate_inp.weight"),
    ("mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight"),
    (
        "mlp.shared_expert.gate_proj.weight",
        "ffn_gate_shexp.weight",
    ),
    ("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight"),
    (
        "mlp.shared_expert.down_proj.weight",
        "ffn_down_shexp.weight",
    ),
    ("mlp.experts.down_proj.weight", "ffn_down_exps.weight"),
];

// Mixtral stacks per-expert weights in w1 (gate), w2 (down), w3 (up) order.
const MIXTRAL_EXPERTS: [(&str, &str); 3] = [
    ("w1", "ffn_gate_exps"),
    ("w2", "ffn_down_exps"),
    ("w3", "ffn_up_exps"),
];

// Qwen2MoE and Qwen3MoE stack per-expert weights in down, gate, up order.
const QWEN_EXPERTS: [(&str, &str); 3] = [
    ("down_proj", "ffn_down_exps"),
    ("gate_proj", "ffn_gate_exps"),
    ("up_proj", "ffn_up_exps"),
];

#[derive(Clone, Copy)]
pub(super) enum TextFamily {
    Llama,
    LlamaEmbed,
    Llama4,
    MuseGlimmer,
    Mistral3,
    SmolLm3,
    Qwen2,
    Qwen2Vl,
    Qwen2Moe,
    Qwen3,
    Qwen3Vl,
    Qwen3Asr,
    Qwen3Moe,
    Qwen3VlMoe,
    Qwen3OmniMoe,
    Gemma,
    Gemma2,
    Starcoder2,
    Olmo,
    Olmo2,
    Olmoe,
    SeedOss,
    Pangu,
}

impl TextFamily {
    fn gguf_arch(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::LlamaEmbed => "llama-embed",
            Self::Llama4 => "llama4",
            Self::MuseGlimmer => "muse-glimmer",
            Self::Mistral3 => "mistral3",
            Self::SmolLm3 => "smollm3",
            Self::Qwen2 => "qwen2",
            Self::Qwen2Vl => "qwen2vl",
            Self::Qwen2Moe => "qwen2moe",
            Self::Qwen3 => "qwen3",
            Self::Qwen3Vl | Self::Qwen3Asr => "qwen3vl",
            Self::Qwen3Moe => "qwen3moe",
            Self::Qwen3VlMoe | Self::Qwen3OmniMoe => "qwen3vlmoe",
            Self::Gemma => "gemma",
            Self::Gemma2 => "gemma2",
            Self::Starcoder2 => "starcoder2",
            Self::Olmo => "olmo",
            Self::Olmo2 => "olmo2",
            Self::Olmoe => "olmoe",
            Self::SeedOss => "seed_oss",
            Self::Pangu => "pangu-embedded",
        }
    }

    fn is_llama_like(self) -> bool {
        matches!(
            self,
            Self::Llama | Self::LlamaEmbed | Self::Mistral3 | Self::SmolLm3
        )
    }

    fn is_qwen_moe(self) -> bool {
        matches!(
            self,
            Self::Qwen2Moe | Self::Qwen3Moe | Self::Qwen3VlMoe | Self::Qwen3OmniMoe | Self::Olmoe
        )
    }

    fn is_qwen3_vl_moe(self) -> bool {
        matches!(self, Self::Qwen3VlMoe | Self::Qwen3OmniMoe)
    }

    fn is_gemma(self) -> bool {
        matches!(self, Self::Gemma | Self::Gemma2)
    }
}

pub(super) fn sub_text_config(raw: &Json) -> Option<&Json> {
    raw.get("text_config")
        .filter(|v| v.is_object())
        .or_else(|| raw.get("llm_config").filter(|v| v.is_object()))
        .or_else(|| raw.get("lm_config").filter(|v| v.is_object()))
        .or_else(|| {
            raw.get("thinker_config")
                .and_then(|t| t.get("text_config"))
                .filter(|v| v.is_object())
        })
        .or_else(|| raw.get("language_config").filter(|v| v.is_object()))
        .or_else(|| raw.get("lfm").filter(|v| v.is_object()))
}

pub(super) fn flatten_text_config(raw: &Json) -> Json {
    let mut config = raw.clone();
    if let Some(text) = sub_text_config(raw).cloned()
        && let (Json::Object(map), Json::Object(text)) = (&mut config, text)
    {
        map.extend(text);
    }
    config
}

pub(super) fn hf_class(config: &Json) -> Option<&str> {
    config
        .get("architectures")
        .and_then(Json::as_array)
        .and_then(|a| a.first())
        .and_then(Json::as_str)
}

fn build_hparams(checkpoint: &Checkpoint, family: TextFamily) -> Result<Hparams> {
    let mut config = flatten_text_config(&checkpoint.config);
    let orig_class = hf_class(&checkpoint.config).unwrap_or_default().to_string();
    let class = hf_class(&config).unwrap_or_default().to_string();
    if matches!(family, TextFamily::Llama4)
        && let Json::Object(map) = &mut config
    {
        // Llama4TextConfig stores expert FFN as `intermediate_size` and dense MLP as `intermediate_size_mlp`.
        let moe = map
            .get("intermediate_size")
            .cloned()
            .unwrap_or_else(|| Json::from(8192u64));
        let mlp = map
            .get("intermediate_size_mlp")
            .cloned()
            .unwrap_or_else(|| Json::from(16_384u64));
        map.insert("intermediate_size_moe".to_string(), moe);
        map.insert("intermediate_size".to_string(), mlp);
    }
    let defaults = match family {
        TextFamily::Llama => match class.as_str() {
            "MistralForCausalLM" => MISTRAL_DEFAULTS,
            "MixtralForCausalLM" => MIXTRAL_DEFAULTS,
            _ => LLAMA_DEFAULTS,
        },
        TextFamily::LlamaEmbed => LLAMA_DEFAULTS,
        TextFamily::Llama4 => LLAMA4_DEFAULTS,
        TextFamily::MuseGlimmer => &[],
        TextFamily::Mistral3 => MISTRAL_DEFAULTS,
        TextFamily::SmolLm3 => SMOLLM3_DEFAULTS,
        TextFamily::Qwen2 | TextFamily::Qwen2Vl => QWEN2_DEFAULTS,
        TextFamily::Qwen2Moe => QWEN2_MOE_DEFAULTS,
        TextFamily::Qwen3 | TextFamily::Qwen3Vl | TextFamily::Qwen3Asr => QWEN3_DEFAULTS,
        TextFamily::Qwen3Moe | TextFamily::Qwen3VlMoe | TextFamily::Qwen3OmniMoe => {
            QWEN3_MOE_DEFAULTS
        }
        TextFamily::Gemma => GEMMA_DEFAULTS,
        TextFamily::Gemma2 => GEMMA2_DEFAULTS,
        TextFamily::Olmoe => OLMOE_DEFAULTS,
        TextFamily::Starcoder2
        | TextFamily::Olmo
        | TextFamily::Olmo2
        | TextFamily::SeedOss
        | TextFamily::Pangu => &[],
    };
    let mut hp = Hparams::new(config, defaults);
    if orig_class == "VLlama3ForCausalLM" || class == "VLlama3ForCausalLM" {
        hp.set_if_missing("num_attention_heads", Json::from(32u64));
    }
    // transformers' config classes default num_key_value_heads to num_attention_heads when omitted.
    if hp
        .find_count(&["num_key_value_heads", "n_kv_heads"])?
        .is_none()
        && let Some(heads) = hp.find_count(&["num_attention_heads", "n_head", "n_heads"])?
    {
        hp.set_if_missing("num_key_value_heads", Json::from(heads));
    }
    // LlamaConfig, MistralConfig, Ministral3Config, and Qwen3Config fill head_dim in AutoConfig.
    let sets_head_dim = match family {
        TextFamily::Llama => class != "MixtralForCausalLM",
        TextFamily::LlamaEmbed
        | TextFamily::Mistral3
        | TextFamily::Qwen3
        | TextFamily::Qwen3Vl
        | TextFamily::Qwen3Asr
        | TextFamily::Qwen3VlMoe
        | TextFamily::Qwen3OmniMoe => true,
        _ => false,
    };
    if sets_head_dim
        && hp.get("head_dim").is_none()
        && let (Some(hidden), Some(heads)) = (
            hp.find_count(&["hidden_size", "n_embd", "dim"])?,
            hp.find_count(&["num_attention_heads", "n_head", "n_heads"])?,
        )
        && heads > 0
    {
        hp.set_if_missing("head_dim", Json::from(hidden / heads));
    }
    // SmolLM3Config and Llama4TextConfig generate no_rope_layers when omitted.
    if matches!(family, TextFamily::SmolLm3 | TextFamily::Llama4)
        && hp.get("no_rope_layers").is_none()
    {
        let layers = hp.count("num_hidden_layers")?;
        let interval = hp
            .find_count(&["no_rope_layer_interval"])?
            .unwrap_or(DEFAULT_SMOLLM3_NO_ROPE_INTERVAL);
        let pattern = (0..layers)
            .map(|i| Json::from(u64::from(!(i + 1).is_multiple_of(interval))))
            .collect::<Vec<_>>();
        hp.set_if_missing("no_rope_layers", Json::Array(pattern));
    }
    Ok(hp)
}

// Mirrors `TextModel.__init__`'s normalization of `rope_parameters` / `rope_scaling`.
pub(super) fn normalize_rope_parameters(hp: &Hparams) -> Map<String, Json> {
    let mut rope = hp
        .get("rope_parameters")
        .filter(|v| v.is_object())
        .or_else(|| hp.get("rope_scaling").filter(|v| v.is_object()))
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();

    let rope_theta = hp.float(&[
        "global_rope_theta",
        "rope_global_theta",
        "rope_theta_global",
        "rope_theta",
        "rotary_emb_base",
    ]);
    let local_rope_theta = hp.float(&[
        "local_rope_theta",
        "rope_local_theta",
        "rope_theta_local",
        "swa_rope_theta",
        "rope_local_base_freq",
    ]);
    let partial = hp.float(&["partial_rotary_factor", "rope_pct", "rope_percent"]);
    let orig_ctx = hp
        .get("original_max_position_embeddings")
        .filter(|v| !v.is_null());

    if !rope.contains_key("full_attention") && !rope.contains_key("sliding_attention") {
        if let Some(local) = local_rope_theta {
            let mut swa = Map::new();
            swa.insert("rope_theta".to_string(), Json::from(local));
            rope.insert("sliding_attention".to_string(), Json::Object(swa));
        }
        if !rope.contains_key("rope_theta")
            && let Some(theta) = rope_theta
        {
            rope.insert("rope_theta".to_string(), Json::from(theta));
        }
        if !rope.contains_key("rope_type")
            && let Some(ty) = rope.get("type").filter(|v| !v.is_null()).cloned()
        {
            rope.insert("rope_type".to_string(), ty);
        }
        if !rope.contains_key("partial_rotary_factor")
            && let Some(p) = partial
        {
            rope.insert("partial_rotary_factor".to_string(), Json::from(p));
        }
        if !rope.contains_key("original_max_position_embeddings")
            && let Some(ctx) = orig_ctx
        {
            rope.insert("original_max_position_embeddings".to_string(), ctx);
        }
    }
    rope
}

pub(super) fn full_rope_params(rope: &Map<String, Json>) -> &Map<String, Json> {
    rope.get("full_attention")
        .and_then(Json::as_object)
        .unwrap_or(rope)
}

#[allow(clippy::too_many_lines)]
pub(super) fn write_text_metadata(
    arch: &str,
    dir: &std::path::Path,
    hp: &Hparams,
    block_count: usize,
    outtype: FloatType,
    w: &mut MetadataWriter,
) -> Result<()> {
    let key = |name: &str| format!("{arch}.{name}");
    w.string("general.architecture", arch);
    w.string("general.type", "model");
    write_sampling_metadata(dir, w);
    w.u32(key("block_count"), block_count)?;
    if let Some(ctx) = hp.find_count(&[
        "max_position_embeddings",
        "n_ctx",
        "n_positions",
        "max_length",
        "max_sequence_length",
        "model_max_length",
    ])? {
        w.u32(key("context_length"), ctx)?;
    }
    if let Some(embd) = hp.find_count(&["hidden_size", "n_embd", "dim"])? {
        w.u32(key("embedding_length"), embd)?;
    }
    if let Some(ff) = hp.find_count(&[
        "prefix_dense_intermediate_size",
        "dense_intermediate_size",
        "intermediate_size",
        "n_inner",
        "hidden_dim",
    ])? {
        w.u32(key("feed_forward_length"), ff)?;
    }
    if let Some(head_val) = hp.find(&["num_attention_heads", "n_head", "n_heads"]) {
        if let Some(arr) = head_val.as_array() {
            let vals: Vec<usize> = arr
                .iter()
                .map(|v| count(v).context("non-count entry in num_attention_heads"))
                .collect::<Result<_>>()?;
            w.i32_array(key("attention.head_count"), &vals)?;
        } else if let Some(heads) = count(&head_val) {
            w.u32(key("attention.head_count"), heads)?;
        }
    }
    if let Some(kv_val) = hp.find(&["num_key_value_heads", "n_kv_heads"]) {
        if let Some(arr) = kv_val.as_array() {
            let vals: Vec<usize> = arr
                .iter()
                .map(|v| count(v).context("non-count entry in num_key_value_heads"))
                .collect::<Result<_>>()?;
            w.i32_array(key("attention.head_count_kv"), &vals)?;
        } else if let Some(kv) = count(&kv_val) {
            w.u32(key("attention.head_count_kv"), kv)?;
        }
    }
    if hp.get("is_causal") == Some(Json::Bool(false))
        || hp.get("use_bidirectional_attention") == Some(Json::Bool(true))
    {
        w.bool(key("attention.causal"), false);
    }

    let rope = normalize_rope_parameters(hp);
    let rope_params = full_rope_params(&rope);
    if let Some(rope_type) = rope_params.get("rope_type").and_then(Json::as_str) {
        let factor = rope_params.get("factor").and_then(Json::as_f64);
        match rope_type {
            "linear" => {
                if let Some(factor) = factor {
                    w.string(key("rope.scaling.type"), "linear");
                    w.f32(key("rope.scaling.factor"), factor);
                }
            }
            "yarn" => {
                if let Some(factor) = factor {
                    w.string(key("rope.scaling.type"), "yarn");
                    w.f32(key("rope.scaling.factor"), factor);
                    let orig = rope_params
                        .get("original_max_position_embeddings")
                        .and_then(count)
                        .context("yarn rope_scaling requires original_max_position_embeddings")?;
                    w.u32(key("rope.scaling.original_context_length"), orig)?;
                    if let Some(trunc) = rope_params.get("truncate").and_then(Json::as_bool) {
                        w.bool(key("rope.scaling.yarn_truncate"), trunc);
                    }
                    if let Some(v) = rope_params
                        .get("extrapolation_factor")
                        .and_then(Json::as_f64)
                    {
                        w.f32(key("rope.scaling.yarn_ext_factor"), v);
                    }
                    if let Some(v) = rope_params
                        .get("attention_factor")
                        .or_else(|| rope_params.get("attn_factor"))
                        .and_then(Json::as_f64)
                    {
                        w.f32(key("rope.scaling.yarn_attn_factor"), v);
                    }
                    if let Some(v) = rope_params.get("beta_fast").and_then(Json::as_f64) {
                        w.f32(key("rope.scaling.yarn_beta_fast"), v);
                    }
                    if let Some(v) = rope_params.get("beta_slow").and_then(Json::as_f64) {
                        w.f32(key("rope.scaling.yarn_beta_slow"), v);
                    }
                }
            }
            "su" | "longrope" => {
                w.string(key("rope.scaling.type"), "longrope");
            }
            // llama3 emits rope_freqs.weight in tensors; default/dynamic write no scaling type here.
            _ => {}
        }
    }
    if let Some(sections) = rope.get("mrope_section").and_then(Json::as_array) {
        let mut padded = sections
            .iter()
            .filter_map(count)
            .take(4)
            .collect::<Vec<_>>();
        while padded.len() < 4 {
            padded.push(0);
        }
        w.i32_array(key("rope.dimension_sections"), &padded)?;
    }
    if let Some(theta) = rope_params.get("rope_theta").and_then(Json::as_f64) {
        w.f32(key("rope.freq_base"), theta);
    }
    if let Some(local) = rope
        .get("sliding_attention")
        .and_then(Json::as_object)
        .and_then(|s| s.get("rope_theta"))
        .and_then(Json::as_f64)
    {
        w.f32(key("rope.freq_base_swa"), local);
    }
    if let Some(no_rope) = hp
        .get("no_rope_layers")
        .and_then(|v| v.as_array().cloned())
        .filter(|a| !a.is_empty())
    {
        let pattern = if no_rope.len() == block_count {
            no_rope
                .iter()
                .map(|x| {
                    x.as_bool()
                        .unwrap_or_else(|| count(x).is_some_and(|n| n != 0))
                })
                .collect::<Vec<_>>()
        } else {
            let skip = no_rope.iter().filter_map(count).collect::<Vec<_>>();
            (0..block_count).map(|i| !skip.contains(&i)).collect()
        };
        w.bool_array(key("attention.rope_pattern"), &pattern);
    }
    if let Some(eps) = hp.float(&["rms_norm_eps", "norm_eps"]) {
        w.f32(key("attention.layer_norm_rms_epsilon"), eps);
    }
    if let Some(eps) = hp.float(&["layer_norm_eps", "layer_norm_epsilon", "norm_epsilon"]) {
        w.f32(key("attention.layer_norm_epsilon"), eps);
    }
    if let Some(experts) =
        hp.find_count(&["num_local_experts", "num_experts", "n_routed_experts"])?
    {
        w.u32(key("expert_count"), experts)?;
    }
    if let Some(used) = hp.find_count(&[
        "num_experts_per_tok",
        "num_experts_per_token",
        "top_k_experts",
    ])? {
        w.u32(key("expert_used_count"), used)?;
    }
    if let Some(groups) = hp.find_count(&["n_group"])? {
        w.u32(key("expert_group_count"), groups)?;
    }
    if let Some(used) = hp.find_count(&["topk_group"])? {
        w.u32(key("expert_group_used_count"), used)?;
    }
    if let Some(score_func) = hp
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
        .and_then(|v| v.as_str().map(str::to_string))
    {
        let code = match score_func.as_str() {
            "softmax" => EXPERT_GATING_SOFTMAX,
            "sigmoid" => EXPERT_GATING_SIGMOID,
            "sqrtsoftplus" => EXPERT_GATING_SQRTSOFTPLUS,
            other => anyhow::bail!("unsupported expert score gating function `{other}`"),
        };
        w.u32(key("expert_gating_func"), code)?;
    }
    if let Some(head_dim) = hp.find_count(&["head_dim"])? {
        w.u32(key("attention.key_length"), head_dim)?;
        w.u32(key("attention.value_length"), head_dim)?;
    }
    w.u32("general.file_type", outtype.file_type() as usize)?;
    Ok(())
}

// RoPE factors that stop every pair of a head but the first `rotated`
pub(super) fn partial_rope_freqs(rotated: usize, pairs: usize) -> Emitted {
    let mut factors = vec![1.0; rotated];
    factors.resize(pairs, UNROTATED_FACTOR);
    Emitted {
        name: "rope_freqs.weight".to_string(),
        parts: Vec::new(),
        concat_axis1: false,
        op: ValueOp::Generated(factors),
        shape: vec![pairs],
        role_f32: true,
    }
}

// `LlamaModel.generate_extra_tensors`: Llama 3 smooth-scaled RoPE frequency factors, in f32 as PyTorch computes them.
pub(super) fn llama3_rope_freqs(hp: &Hparams) -> Result<Option<Emitted>> {
    llama3_rope_freqs_with_default(hp, 8.0)
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub(super) fn llama3_rope_freqs_with_default(
    hp: &Hparams,
    default_factor: f64,
) -> Result<Option<Emitted>> {
    let rope = normalize_rope_parameters(hp);
    let rope_params = full_rope_params(&rope);
    let is_llama3 = rope_params
        .get("rope_type")
        .and_then(Json::as_str)
        .is_some_and(|t| t.eq_ignore_ascii_case("llama3"));
    if !is_llama3 {
        return Ok(None);
    }
    let base = rope_params
        .get("rope_theta")
        .and_then(Json::as_f64)
        .unwrap_or(10_000.0);
    let dim = match hp.find_count(&["head_dim"])? {
        Some(dim) => dim,
        None => {
            let hidden = hp.count("hidden_size")?;
            let heads = hp.count("num_attention_heads")?;
            hidden / heads
        }
    };
    let factor = rope_params
        .get("factor")
        .and_then(Json::as_f64)
        .unwrap_or(default_factor) as f32;
    let low_freq_factor = rope_params
        .get("low_freq_factor")
        .and_then(Json::as_f64)
        .unwrap_or(1.0) as f32;
    let high_freq_factor = rope_params
        .get("high_freq_factor")
        .and_then(Json::as_f64)
        .unwrap_or(4.0) as f32;
    let old_context_len = rope_params
        .get("original_max_position_embeddings")
        .and_then(Json::as_f64)
        .unwrap_or(8192.0) as f32;
    let low_freq_wavelen = old_context_len / low_freq_factor;
    let high_freq_wavelen = old_context_len / high_freq_factor;
    let two_pi = (2.0 * std::f64::consts::PI) as f32;

    let half = dim / 2;
    let mut factors = Vec::with_capacity(half);
    for i in 0..half {
        let exp = (2 * i) as f32 / (dim as f32);
        let freq = 1.0f32 / (base.powf(f64::from(exp)) as f32);
        let wavelen = two_pi / freq;
        let f = if wavelen < high_freq_wavelen {
            1.0f32
        } else if wavelen > low_freq_wavelen {
            factor
        } else {
            let smooth = (old_context_len / wavelen - low_freq_factor)
                / (high_freq_factor - low_freq_factor);
            1.0f32 / ((1.0f32 - smooth) / factor + smooth)
        };
        factors.push(f);
    }
    Ok(Some(Emitted {
        name: "rope_freqs.weight".to_string(),
        parts: Vec::new(),
        concat_axis1: false,
        op: ValueOp::Generated(factors),
        shape: vec![half],
        role_f32: true,
    }))
}

pub(super) fn convert(
    checkpoint: &Checkpoint,
    family: TextFamily,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let hp = build_hparams(checkpoint, family)?;
    let arch = family.gguf_arch();
    let block_count = hp
        .find_count(&["n_layers", "num_hidden_layers", "n_layer", "num_layers"])?
        .context("config has no layer count")?;

    let mut w = MetadataWriter::default();
    if family.is_gemma() {
        write_gemma_metadata(
            arch,
            &checkpoint.dir,
            &hp,
            block_count,
            family,
            outtype,
            &mut w,
        )?;
    } else {
        write_text_metadata(arch, &checkpoint.dir, &hp, block_count, outtype, &mut w)?;
    }

    let key = |name: &str| format!("{arch}.{name}");
    if family.is_llama_like() || matches!(family, TextFamily::Llama4 | TextFamily::Pangu) {
        let vocab_size = hp.count("vocab_size")?;
        w.u32(key("vocab_size"), vocab_size)?;
        let rope_dim = match hp.find_count(&["head_dim"])? {
            Some(d) => d,
            None => hp.count("hidden_size")? / hp.count("num_attention_heads")?,
        };
        w.u32(key("rope.dimension_count"), rope_dim)?;
        if matches!(family, TextFamily::Pangu) && hp.find_count(&["head_dim"])?.is_none() {
            w.u32(key("attention.key_length"), rope_dim)?;
            w.u32(key("attention.value_length"), rope_dim)?;
        }
    }
    if matches!(family, TextFamily::Llama4) {
        w.u32(
            key("interleave_moe_layer_step"),
            hp.count("interleave_moe_layer_step")?,
        )?;
        w.u32(
            key("expert_feed_forward_length"),
            hp.count("intermediate_size_moe")?,
        )?;
        if let Some(types) = hp.get("layer_types").and_then(|v| v.as_array().cloned())
            && !types.is_empty()
            && types.iter().all(|t| t.as_str() == Some("full_attention"))
        {
            w.u32(key("attention.sliding_window"), 0)?;
        }
    }
    if matches!(family, TextFamily::MuseGlimmer) {
        if let Some(cap) = hp.float(&["final_logit_softcapping"]) {
            w.f32(key("final_logit_softcapping"), cap);
        }
        if let Some(mult) = hp.float(&["output_multiplier"]) {
            w.f32(key("logit_scale"), mult);
        }
        if let Some(sw) = hp.find_count(&["sliding_window"])? {
            w.u32(key("attention.sliding_window"), sw)?;
        }
        if let Some(types) = hp.get("layer_types").and_then(|v| v.as_array().cloned()) {
            let pattern: Vec<bool> = types
                .iter()
                .map(|t| t.as_str() == Some("sliding_attention"))
                .collect();
            w.bool_array(key("attention.sliding_window_pattern"), &pattern);
        }
    }
    if matches!(family, TextFamily::Mistral3)
        && hp
            .get("model_type")
            .and_then(|v| v.as_str().map(str::to_string))
            .as_deref()
            == Some("ministral3")
    {
        let rope = normalize_rope_parameters(&hp);
        let rope_params = full_rope_params(&rope);
        if let Some(v) = rope_params.get("mscale_all_dim").and_then(Json::as_f64) {
            w.f32(key("rope.scaling.yarn_log_multiplier"), v);
        }
        if let Some(v) = rope_params
            .get("llama_4_scaling_beta")
            .and_then(Json::as_f64)
        {
            w.f32(key("attention.temperature_scale"), v);
        }
    }
    if matches!(
        family,
        TextFamily::Qwen2Moe
            | TextFamily::Qwen3Moe
            | TextFamily::Qwen3VlMoe
            | TextFamily::Qwen3OmniMoe
    ) {
        if let Some(moe_ff) = hp.find_count(&["moe_intermediate_size"])? {
            w.u32(key("expert_feed_forward_length"), moe_ff)?;
        }
        if let Some(shared_ff) = hp.find_count(&["shared_expert_intermediate_size"])? {
            w.u32(key("expert_shared_feed_forward_length"), shared_ff)?;
        }
    }
    if matches!(
        family,
        TextFamily::Qwen3Vl | TextFamily::Qwen3VlMoe | TextFamily::Qwen3OmniMoe
    ) {
        let vision = checkpoint
            .config
            .get("thinker_config")
            .and_then(|t| t.get("vision_config"))
            .or_else(|| checkpoint.config.get("vision_config"));
        let deepstack_count = vision
            .and_then(|v| v.get("deepstack_visual_indexes"))
            .and_then(Json::as_array)
            .map_or(0, Vec::len);
        w.u32(key("n_deepstack_layers"), deepstack_count)?;
    }
    if matches!(family, TextFamily::Qwen3Asr) {
        w.u32(key("n_deepstack_layers"), 0)?;
    }
    if matches!(family, TextFamily::Olmo) {
        w.f32(key("attention.layer_norm_epsilon"), 1e-5);
        if let Some(clip) = hp.float(&["clip_qkv"]) {
            w.f32(key("attention.clamp_kqv"), clip);
        }
    }
    if matches!(family, TextFamily::Olmo2)
        && let Some(sw) = hp.find_count(&["sliding_window"])?
    {
        w.u32(key("attention.sliding_window"), sw)?;
        let pattern: Vec<bool> =
            if let Some(types) = hp.get("layer_types").and_then(|v| v.as_array().cloned()) {
                types
                    .iter()
                    .map(|t| t.as_str() == Some("sliding_attention"))
                    .collect()
            } else {
                (0..block_count)
                    .map(|i| !(i + 1).is_multiple_of(4))
                    .collect()
            };
        w.bool_array(key("attention.sliding_window_pattern"), &pattern);
    }
    if matches!(family, TextFamily::Olmoe) {
        w.f32(key("attention.layer_norm_rms_epsilon"), 1e-5);
    }
    if matches!(
        family,
        TextFamily::Mistral3 | TextFamily::Qwen2 | TextFamily::Qwen3 | TextFamily::Gemma2
    ) {
        write_pooling_metadata(&checkpoint.dir, arch, &hp, &mut w)?;
    }

    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;

    let vocab_size = hp.find_count(&["vocab_size"])?;
    let orig_class = hf_class(&checkpoint.config).unwrap_or_default();
    if family.is_gemma() {
        vocab::write_gemma_vocab(
            &checkpoint.dir,
            vocab_size,
            matches!(family, TextFamily::Gemma),
            &mut w,
        )?;
    } else if orig_class == "GlmasrModel" {
        vocab::write_glm_vocab(
            &checkpoint.dir,
            vocab_size,
            vocab::GLM_SPECIALS,
            options.tokenizer_pre.as_deref(),
            &mut w,
        )?;
    } else if matches!(family, TextFamily::Llama4 | TextFamily::MuseGlimmer) {
        vocab::write_bpe_vocab_opt(
            &checkpoint.dir,
            vocab_size,
            1,
            options.tokenizer_pre.as_deref(),
            &mut w,
        )?;
        if matches!(family, TextFamily::MuseGlimmer)
            && let Some(eot_id) = find_token_id(&checkpoint.dir, "<|eot|>")
        {
            w.u32("tokenizer.ggml.eot_token_id", eot_id)?;
        }
    } else {
        if family.is_llama_like() || matches!(family, TextFamily::Pangu) {
            vocab::write_add_prefix_space(&checkpoint.dir, &mut w)?;
        }
        vocab::write_auto_vocab(
            &checkpoint.dir,
            vocab_size,
            options.tokenizer_pre.as_deref(),
            &mut w,
        )?;
        if family.is_llama_like() {
            let vs = vocab_size.unwrap_or(32_000);
            if vs == CODELLAMA_VOCAB_SIZE {
                vocab::write_codellama_fim_tokens(&mut w);
            }
            if vs == GRANITE_SMALL_VOCAB_SIZE {
                w.bool("tokenizer.ggml.add_bos_token", false);
            }
        }
        if matches!(family, TextFamily::Qwen3Asr) {
            w.string("tokenizer.chat_template", QWEN3_ASR_CHAT_TEMPLATE);
        }
        if matches!(family, TextFamily::Qwen3Asr | TextFamily::Qwen3OmniMoe)
            && let Some(im_end) = find_added_token_id(&checkpoint.dir, "<|im_end|>")
        {
            w.u32("tokenizer.ggml.bos_token_id", im_end)?;
            w.u32("tokenizer.ggml.eos_token_id", im_end)?;
        }
    }

    if orig_class == nemotron_decision::CLASS {
        let positions = hp.find_count(&["max_position_embeddings"])?;
        nemotron_decision::write(arch, &checkpoint.dir, positions, &mut w)?;
    }

    let tensors = tensors(checkpoint, &hp, family)?;
    Ok(Converted {
        metadata: w.into_entries(),
        tensors,
    })
}

// `GemmaModel` and `Gemma2Model` write their own metadata order rather than delegating to `TextModel`.
fn write_gemma_metadata(
    arch: &str,
    dir: &std::path::Path,
    hp: &Hparams,
    block_count: usize,
    family: TextFamily,
    outtype: FloatType,
    w: &mut MetadataWriter,
) -> Result<()> {
    let key = |name: &str| format!("{arch}.{name}");
    w.string("general.architecture", arch);
    w.string("general.type", "model");
    write_sampling_metadata(dir, w);
    w.u32(key("context_length"), hp.count("max_position_embeddings")?)?;
    w.u32(key("embedding_length"), hp.count("hidden_size")?)?;
    w.u32(key("block_count"), block_count)?;
    w.u32(key("feed_forward_length"), hp.count("intermediate_size")?)?;
    let heads = hp.count("num_attention_heads")?;
    w.u32(key("attention.head_count"), heads)?;
    let kv = hp.find_count(&["num_key_value_heads"])?.unwrap_or(heads);
    w.u32(key("attention.head_count_kv"), kv)?;
    let eps = hp
        .float(&["rms_norm_eps"])
        .context("Gemma config has no rms_norm_eps")?;
    w.f32(key("attention.layer_norm_rms_epsilon"), eps);
    let head_dim = hp.count("head_dim")?;
    w.u32(key("attention.key_length"), head_dim)?;
    w.u32(key("attention.value_length"), head_dim)?;
    w.u32("general.file_type", outtype.file_type() as usize)?;
    let rope = normalize_rope_parameters(hp);
    if let Some(theta) = rope.get("rope_theta").and_then(Json::as_f64) {
        w.f32(key("rope.freq_base"), theta);
    }
    if matches!(family, TextFamily::Gemma2) {
        if let Some(cap) = hp.float(&["attn_logit_softcapping"]) {
            w.f32(key("attn_logit_softcapping"), cap);
        }
        if let Some(cap) = hp.float(&["final_logit_softcapping"]) {
            w.f32(key("final_logit_softcapping"), cap);
        }
        w.u32(key("attention.sliding_window"), hp.count("sliding_window")?)?;
    }
    Ok(())
}

pub(super) fn should_skip_tensor(name: &str) -> bool {
    name.ends_with(".attention.masked_bias")
        || name.ends_with(".attention.bias")
        || name.ends_with(".rotary_emb.inv_freq")
}

// Mirrors `TextModel.filter_tensors` multimodal tower exclusion.
pub(super) fn is_multimodal_tensor(source: &str) -> bool {
    let name = source.strip_prefix("model.").unwrap_or(source);
    const PREFIXES: &[&str] = &[
        "mlp",
        "vit.",
        "vpm.",
        "siglip2.",
        "conformer.",
        "connector.",
        "merger.",
        "resampler.",
        "sound_encoder.",
        "sound_projection.",
        "speech_embeddings.",
        "speech_encoder.",
        "ln_speech.",
        "speech_audio_adapter.",
        "encoder.downsample.",
        "encoder.lfm.",
        "codebook_embedding.",
        "depth_",
        "depthformer.",
        "mask_embedding",
    ];
    const SUBSTRINGS: &[&str] = &[
        "visual.",
        "vision.",
        "audio.",
        "talker.",
        "vision_",
        "audio_",
        "token2wav.",
        "code2wav.",
        "projector.",
        "pre_mm_projector_norm",
        "image_newline",
        "view_seperator",
        "patch_embed",
        "patch_embedding",
        "patch_merger.",
        "patch_merge_mlp.",
    ];
    PREFIXES.iter().any(|p| name.starts_with(p)) || SUBSTRINGS.iter().any(|s| name.contains(s))
}

fn find_token_id(dir: &std::path::Path, token: &str) -> Option<usize> {
    let text = std::fs::read_to_string(dir.join("tokenizer.json")).ok()?;
    let json: Json = serde_json::from_str(&text).ok()?;
    if let Some(arr) = json.get("added_tokens").and_then(Json::as_array) {
        for entry in arr {
            if entry.get("content").and_then(Json::as_str) == Some(token)
                && let Some(id) = entry.get("id").and_then(count)
            {
                return Some(id);
            }
        }
    }
    json.get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(|v| v.get(token))
        .and_then(count)
}

fn find_added_token_id(dir: &std::path::Path, token: &str) -> Option<usize> {
    if let Ok(text) = std::fs::read_to_string(dir.join("tokenizer_config.json"))
        && let Ok(json) = serde_json::from_str::<Json>(&text)
        && let Some(decoder) = json.get("added_tokens_decoder").and_then(Json::as_object)
    {
        for (id_str, entry) in decoder {
            if entry.get("content").and_then(Json::as_str) == Some(token)
                && let Ok(id) = id_str.parse::<usize>()
            {
                return Some(id);
            }
        }
    }
    find_token_id(dir, token)
}

#[allow(clippy::too_many_lines)]
fn tensors(checkpoint: &Checkpoint, hp: &Hparams, family: TextFamily) -> Result<Vec<Emitted>> {
    let class = hf_class(hp.raw()).unwrap_or_default();
    let heads = hp
        .find_count(&["n_heads", "num_attention_heads"])?
        .context("config has no num_attention_heads")?;
    let kv_heads = hp
        .find_count(&["n_kv_heads", "num_key_value_heads"])?
        .unwrap_or(heads);
    let n_experts = hp.find_count(&["num_local_experts", "num_experts"])?;
    let add_model_prefix = matches!(
        class,
        "LlamaModel" | "Qwen2Model" | "Qwen3Model" | HIGGS_AUDIO_CLASS
    );
    let undo_permute =
        family.is_llama_like() || matches!(family, TextFamily::Olmo | TextFamily::MuseGlimmer);

    let tied = hp.get("tie_word_embeddings") == Some(Json::Bool(true));
    let pangu_tied = matches!(family, TextFamily::Pangu) && tied;

    let mut out = Vec::new();
    if (family.is_llama_like() || matches!(family, TextFamily::Llama4))
        && let Some(freqs) = llama3_rope_freqs(hp)?
    {
        out.push(freqs);
    }

    let mut pending: HashMap<usize, Vec<String>> = HashMap::new();
    for source in &checkpoint.order {
        let text_head = source.starts_with(HIGGS_AUDIO_HEAD);
        if should_skip_tensor(source) || (is_multimodal_tensor(source) && !text_head) {
            continue;
        }
        let mut name = source
            .replace("thinker.", "")
            .replace("model.language_model.", "model.")
            .replace("language_model.model.", "model.")
            .replace("text_decoder.model.", "model.")
            .replace("text_model.", "")
            .replace(HIGGS_AUDIO_HEAD, "");
        if let Some(rest) = name
            .strip_prefix("language_model.")
            .or_else(|| name.strip_prefix("text_decoder."))
        {
            name = if rest.starts_with("lm_head.") {
                rest.to_string()
            } else {
                format!("model.{rest}")
            };
        }
        if name == "lm_head.weight" && (family.is_gemma() || pangu_tied) {
            continue;
        }
        if add_model_prefix && !name.starts_with("model.") && !name.starts_with("lm_head.") {
            name = format!("model.{name}");
        }
        let Some(rest) = name.strip_prefix("model.layers.") else {
            let gguf = ROOT_TENSORS
                .iter()
                .find(|(from, _)| *from == name)
                .map(|(_, to)| *to)
                .with_context(|| format!("can not map tensor `{source}`"))?;
            let op = if family.is_gemma() && name.ends_with("norm.weight") {
                ValueOp::AddOne
            } else {
                ValueOp::None
            };
            out.push(Emitted {
                name: gguf.to_string(),
                parts: vec![Part::plain(source)],
                concat_axis1: false,
                op,
                shape: checkpoint.shape(source)?.to_vec(),
                role_f32: false,
            });
            continue;
        };
        let (layer_str, suffix) = rest
            .split_once('.')
            .context("a block tensor with no name")?;
        let bid = layer_str.parse::<usize>()?;

        // Transposed fused 3D expert tensors (Llama 4 and Qwen3-VL-MoE / Qwen3-Omni-MoE).
        if (matches!(family, TextFamily::Llama4)
            && matches!(
                suffix,
                "feed_forward.experts.gate_up_proj" | "feed_forward.experts.gate_up_proj.weight"
            ))
            || (family.is_qwen3_vl_moe()
                && matches!(
                    suffix,
                    "mlp.experts.gate_up_proj" | "mlp.experts.gate_up_proj.weight"
                ))
        {
            let shape = checkpoint.shape(source)?;
            anyhow::ensure!(
                shape.len() == 3 && shape[2].is_multiple_of(2),
                "unexpected transposed gate_up_proj shape for `{source}`: {shape:?}"
            );
            let out_shape = vec![shape[0], shape[2] / 2, shape[1]];
            out.push(Emitted {
                name: format!("blk.{bid}.ffn_gate_exps.weight"),
                parts: vec![Part::with_op(
                    source,
                    PartOp::TransposeLast2AndSplitHalf { second: false },
                )],
                concat_axis1: false,
                op: ValueOp::None,
                shape: out_shape.clone(),
                role_f32: false,
            });
            out.push(Emitted {
                name: format!("blk.{bid}.ffn_up_exps.weight"),
                parts: vec![Part::with_op(
                    source,
                    PartOp::TransposeLast2AndSplitHalf { second: true },
                )],
                concat_axis1: false,
                op: ValueOp::None,
                shape: out_shape,
                role_f32: false,
            });
            continue;
        }
        if (matches!(family, TextFamily::Llama4)
            && matches!(
                suffix,
                "feed_forward.experts.down_proj" | "feed_forward.experts.down_proj.weight"
            ))
            || (family.is_qwen3_vl_moe()
                && matches!(
                    suffix,
                    "mlp.experts.down_proj" | "mlp.experts.down_proj.weight"
                ))
        {
            let shape = checkpoint.shape(source)?;
            anyhow::ensure!(
                shape.len() == 3,
                "unexpected transposed down_proj shape for `{source}`: {shape:?}"
            );
            out.push(Emitted {
                name: format!("blk.{bid}.ffn_down_exps.weight"),
                parts: vec![Part::with_op(source, PartOp::TransposeLast2)],
                concat_axis1: false,
                op: ValueOp::None,
                shape: vec![shape[0], shape[2], shape[1]],
                role_f32: false,
            });
            continue;
        }

        // Fused 3D expert tensors (Qwen2MoE / Qwen3MoE).
        if family.is_qwen_moe()
            && matches!(
                suffix,
                "mlp.experts.gate_up_proj" | "mlp.experts.gate_up_proj.weight"
            )
        {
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
        if family.is_qwen_moe() && suffix == "mlp.experts.down_proj" {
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

        // Per-expert weights stacked once all 3 * n_experts projections for the block are seen.
        let expert_spec =
            if family.is_llama_like() && suffix.starts_with("block_sparse_moe.experts.") {
                Some(("block_sparse_moe.experts", &MIXTRAL_EXPERTS))
            } else if family.is_qwen_moe() && suffix.starts_with("mlp.experts.") {
                Some(("mlp.experts", &QWEN_EXPERTS))
            } else {
                None
            };
        if let Some((prefix, projs)) = expert_spec {
            let experts = n_experts.context("MoE expert tensor without expert count in config")?;
            let held = pending.entry(bid).or_default();
            held.push(source.clone());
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

        let gguf = if matches!(
            family,
            TextFamily::Gemma2 | TextFamily::Olmo2 | TextFamily::SeedOss | TextFamily::MuseGlimmer
        ) {
            match suffix {
                "post_attention_layernorm.weight" => "post_attention_norm.weight",
                "pre_feedforward_layernorm.weight" => "ffn_norm.weight",
                "post_feedforward_layernorm.weight" => "post_ffw_norm.weight",
                _ => BLOCK_TENSORS
                    .iter()
                    .find(|(from, _)| *from == suffix)
                    .map(|(_, to)| *to)
                    .with_context(|| format!("can not map tensor `{source}`"))?,
            }
        } else {
            BLOCK_TENSORS
                .iter()
                .find(|(from, _)| *from == suffix)
                .map(|(_, to)| *to)
                .with_context(|| format!("can not map tensor `{source}`"))?
        };
        // Muse-Glimmer synthesizes QK-norm weights right before `attn_q.weight` to absorb `qk_scale_factor`.
        if matches!(family, TextFamily::MuseGlimmer) && suffix == "self_attn.q_proj.weight" {
            let head_dim = hp.count("head_dim")?;
            let q_scale =
                hp.float(&["qk_scale_factor"])
                    .context("Muse-Glimmer config has no qk_scale_factor")? as f32;
            out.push(Emitted {
                name: format!("blk.{bid}.attn_q_norm.weight"),
                parts: Vec::new(),
                concat_axis1: false,
                op: ValueOp::Generated(vec![q_scale; head_dim]),
                shape: vec![head_dim],
                role_f32: true,
            });
            out.push(Emitted {
                name: format!("blk.{bid}.attn_k_norm.weight"),
                parts: Vec::new(),
                concat_axis1: false,
                op: ValueOp::Generated(vec![1.0f32; head_dim]),
                shape: vec![head_dim],
                role_f32: true,
            });
        }
        let (part_op, op) = if (family.is_gemma() && suffix.ends_with("norm.weight"))
            || (matches!(family, TextFamily::MuseGlimmer) && suffix.ends_with("layernorm.weight"))
        {
            (PartOp::None, ValueOp::AddOne)
        } else if undo_permute {
            if matches!(suffix, "self_attn.q_proj.weight" | "self_attn.q_proj.bias") {
                (PartOp::RotaryPermute { heads }, ValueOp::None)
            } else if matches!(suffix, "self_attn.k_proj.weight" | "self_attn.k_proj.bias") {
                (PartOp::RotaryPermute { heads: kv_heads }, ValueOp::None)
            } else {
                (PartOp::None, ValueOp::None)
            }
        } else {
            (PartOp::None, ValueOp::None)
        };
        let role = gguf.split('.').next().unwrap_or_default();
        let role_f32 = F32_ROLES.contains(&role) && gguf.ends_with(".weight");
        out.push(Emitted {
            name: format!("blk.{bid}.{gguf}"),
            parts: vec![Part::with_op(source, part_op)],
            concat_axis1: false,
            op,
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
    Ok(out)
}

#[cfg(test)]
mod tests {
    use inference_quant::requantize::RequantizeSource;
    use inference_tensor::quantized::gguf_file::Value;

    use super::*;
    use crate::hf_convert::HfGgufSource;

    fn write_minimal_bpe_tokenizer(dir: &std::path::Path, vocab: usize) {
        let mut vocab_map = serde_json::Map::new();
        for i in 0..vocab {
            vocab_map.insert(format!("t{i}"), Json::from(i));
        }
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::json!({
                "model": { "type": "BPE", "vocab": vocab_map, "merges": [] },
                "added_tokens": [],
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::json!({ "bos_token": "t0", "eos_token": "t1" }).to_string(),
        )
        .unwrap();
    }

    fn save_f32_safetensors(dir: &std::path::Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
        let mut header = serde_json::Map::new();
        let mut body = Vec::new();
        for (name, shape, data) in tensors {
            let start = body.len();
            for v in data {
                body.extend_from_slice(&v.to_le_bytes());
            }
            let end = body.len();
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, end],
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
    fn llama3_rope_freqs_respects_smooth_scaling_bounds() {
        let hp = Hparams::new(
            serde_json::json!({
                "hidden_size": 64,
                "num_attention_heads": 2,
                "rope_theta": 500_000.0,
                "rope_scaling": {
                    "rope_type": "llama3",
                    "factor": 32.0,
                    "low_freq_factor": 1.0,
                    "high_freq_factor": 4.0,
                    "original_max_position_embeddings": 8192
                }
            }),
            LLAMA_DEFAULTS,
        );
        let emitted = llama3_rope_freqs(&hp).unwrap().unwrap();
        assert_eq!(emitted.name, "rope_freqs.weight");
        assert_eq!(emitted.shape, vec![16]);
        let ValueOp::Generated(values) = emitted.op else {
            panic!("expected generated tensor");
        };
        assert_eq!(values[0], 1.0);
        assert_eq!(*values.last().unwrap(), 32.0);
        assert!(values.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn qwen3moe_splits_fused_gate_up_and_keeps_router_f32() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_bpe_tokenizer(dir.path(), 8);
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({
                "architectures": ["Qwen3MoeForCausalLM"],
                "vocab_size": 8,
                "hidden_size": 4,
                "intermediate_size": 6,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 2,
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "moe_intermediate_size": 3,
                "max_position_embeddings": 64,
                "rms_norm_eps": 1e-6,
            })
            .to_string(),
        )
        .unwrap();
        // gate_up_proj shape [2, 6, 4]: expert 0 gate=[0..12], up=[12..24]; expert 1 gate=[24..36], up=[36..48]
        let gate_up: Vec<f32> = (0..48).map(|i| i as f32).collect();
        save_f32_safetensors(
            dir.path(),
            &[
                ("model.embed_tokens.weight", vec![8, 4], vec![0.0; 32]),
                ("model.layers.0.mlp.gate.weight", vec![2, 4], vec![0.5; 8]),
                (
                    "model.layers.0.mlp.experts.gate_up_proj",
                    vec![2, 6, 4],
                    gate_up,
                ),
                (
                    "model.layers.0.mlp.experts.down_proj",
                    vec![2, 4, 3],
                    vec![1.0; 24],
                ),
                ("model.norm.weight", vec![4], vec![1.0; 4]),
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
        assert!(matches!(
            source.header().metadata.get("qwen3moe.expert_count"),
            Some(Value::U32(2))
        ));
        // Router weight must stay F32 even when outtype is F16.
        assert_eq!(
            source.header().tensor_infos["blk.0.ffn_gate_inp.weight"].ggml_dtype,
            0
        );
        assert_eq!(
            source.header().tensor_infos["blk.0.ffn_gate_exps.weight"].shape,
            vec![2, 3, 4].into()
        );
        assert_eq!(
            source.header().tensor_infos["blk.0.ffn_up_exps.weight"].shape,
            vec![2, 3, 4].into()
        );
        let mut gate_bytes = vec![0u8; 2 * 3 * 4 * 2];
        source
            .read("blk.0.ffn_gate_exps.weight", 0, &mut gate_bytes)
            .unwrap();
        let gate_vals: Vec<f32> = gate_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::f16::from_le_bytes(*b).to_f32())
            .collect();
        assert_eq!(gate_vals[0], 0.0);
        assert_eq!(gate_vals[12], 24.0);
    }

    #[test]
    fn gemma2_shifts_norms_by_one_and_skips_lm_head() {
        let dir = tempfile::tempdir().unwrap();
        // Minimal SentencePiece tokenizer.model with 4 pieces
        let mut spm = Vec::new();
        for piece in ["<unk>", "<s>", "</s>", "a"] {
            let mut msg = vec![(1 << 3) | 2, piece.len() as u8];
            msg.extend_from_slice(piece.as_bytes());
            spm.push((1 << 3) | 2);
            spm.push(msg.len() as u8);
            spm.extend_from_slice(&msg);
        }
        std::fs::write(dir.path().join("tokenizer.model"), spm).unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({
                "architectures": ["Gemma2ForCausalLM"],
                "vocab_size": 4,
                "hidden_size": 4,
                "intermediate_size": 8,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 2,
                "max_position_embeddings": 64,
                "rms_norm_eps": 1e-6,
                "attn_logit_softcapping": 50.0,
                "final_logit_softcapping": 30.0,
                "sliding_window": 16,
            })
            .to_string(),
        )
        .unwrap();
        save_f32_safetensors(
            dir.path(),
            &[
                ("model.embed_tokens.weight", vec![4, 4], vec![0.1; 16]),
                ("lm_head.weight", vec![4, 4], vec![0.1; 16]),
                ("model.norm.weight", vec![4], vec![0.25, -0.5, 0.0, 1.0]),
                (
                    "model.layers.0.input_layernorm.weight",
                    vec![4],
                    vec![0.5; 4],
                ),
                (
                    "model.layers.0.post_attention_layernorm.weight",
                    vec![4],
                    vec![-0.25; 4],
                ),
                (
                    "model.layers.0.pre_feedforward_layernorm.weight",
                    vec![4],
                    vec![0.1; 4],
                ),
                (
                    "model.layers.0.post_feedforward_layernorm.weight",
                    vec![4],
                    vec![0.2; 4],
                ),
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
        assert!(!source.header().tensor_infos.contains_key("output.weight"));
        assert!(matches!(
            source
                .header()
                .metadata
                .get("gemma2.attention.sliding_window"),
            Some(Value::U32(16))
        ));
        assert!(matches!(
            source
                .header()
                .metadata
                .get("tokenizer.ggml.add_space_prefix"),
            Some(Value::Bool(false))
        ));
        let mut norm_bytes = vec![0u8; 16];
        source
            .read("output_norm.weight", 0, &mut norm_bytes)
            .unwrap();
        let vals: Vec<f32> = norm_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(vals, vec![1.25, 0.5, 1.0, 2.0]);
        assert!(
            source
                .header()
                .tensor_infos
                .contains_key("blk.0.post_attention_norm.weight")
        );
        assert!(
            source
                .header()
                .tensor_infos
                .contains_key("blk.0.ffn_norm.weight")
        );
        assert!(
            source
                .header()
                .tensor_infos
                .contains_key("blk.0.post_ffw_norm.weight")
        );
    }

    #[test]
    fn llama4_swaps_intermediate_sizes_and_transposes_experts() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_bpe_tokenizer(dir.path(), 8);
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({
                "architectures": ["Llama4ForConditionalGeneration"],
                "text_config": {
                    "vocab_size": 8,
                    "hidden_size": 4,
                    "intermediate_size": 6,
                    "intermediate_size_mlp": 10,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 2,
                    "num_local_experts": 2,
                    "num_experts_per_tok": 1,
                    "interleave_moe_layer_step": 1,
                    "layer_types": ["full_attention"]
                }
            })
            .to_string(),
        )
        .unwrap();
        save_f32_safetensors(
            dir.path(),
            &[
                (
                    "language_model.model.embed_tokens.weight",
                    vec![8, 4],
                    vec![0.1; 32],
                ),
                ("language_model.model.norm.weight", vec![4], vec![1.0; 4]),
                ("vision_model.patch.weight", vec![4, 4], vec![0.1; 16]),
                (
                    "language_model.model.layers.0.feed_forward.router.weight",
                    vec![2, 4],
                    vec![0.1; 8],
                ),
                (
                    "language_model.model.layers.0.feed_forward.experts.gate_up_proj",
                    vec![2, 4, 12],
                    vec![0.2; 96],
                ),
                (
                    "language_model.model.layers.0.feed_forward.experts.down_proj",
                    vec![2, 6, 4],
                    vec![0.3; 48],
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
        assert!(matches!(
            source.header().metadata.get("llama4.feed_forward_length"),
            Some(Value::U32(10))
        ));
        assert!(matches!(
            source
                .header()
                .metadata
                .get("llama4.expert_feed_forward_length"),
            Some(Value::U32(6))
        ));
        assert!(matches!(
            source
                .header()
                .metadata
                .get("llama4.attention.sliding_window"),
            Some(Value::U32(0))
        ));
        assert_eq!(
            source.header().tensor_infos["blk.0.ffn_gate_exps.weight"]
                .shape
                .dims(),
            &[2, 6, 4]
        );
        assert_eq!(
            source.header().tensor_infos["blk.0.ffn_up_exps.weight"]
                .shape
                .dims(),
            &[2, 6, 4]
        );
        assert_eq!(
            source.header().tensor_infos["blk.0.ffn_down_exps.weight"]
                .shape
                .dims(),
            &[2, 4, 6]
        );
    }

    #[test]
    fn muse_glimmer_synthesizes_qk_norms_and_shifts_block_norms_only() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_bpe_tokenizer(dir.path(), 8);
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({
                "architectures": ["MuseGlimmerForConditionalGeneration"],
                "text_config": {
                    "vocab_size": 8,
                    "hidden_size": 4,
                    "intermediate_size": 8,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 2,
                    "final_logit_softcapping": 30.0,
                    "output_multiplier": 0.5,
                    "qk_scale_factor": 2.5,
                    "sliding_window": 64,
                    "layer_types": ["sliding_attention"]
                }
            })
            .to_string(),
        )
        .unwrap();
        save_f32_safetensors(
            dir.path(),
            &[
                (
                    "model.language_model.embed_tokens.weight",
                    vec![8, 4],
                    vec![0.1; 32],
                ),
                ("model.language_model.norm.weight", vec![4], vec![0.25; 4]),
                (
                    "model.language_model.layers.0.input_layernorm.weight",
                    vec![4],
                    vec![0.25; 4],
                ),
                (
                    "model.language_model.layers.0.self_attn.q_proj.weight",
                    vec![4, 4],
                    vec![0.1; 16],
                ),
                (
                    "model.language_model.layers.0.self_attn.gate_proj.weight",
                    vec![4, 4],
                    vec![0.1; 16],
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
        let read_f32 = |name: &str, n: usize| -> Vec<f32> {
            let mut buf = vec![0u8; n * 4];
            source.read(name, 0, &mut buf).unwrap();
            buf.as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        };
        assert_eq!(read_f32("output_norm.weight", 4), vec![0.25; 4]);
        assert_eq!(read_f32("blk.0.attn_norm.weight", 4), vec![1.25; 4]);
        assert_eq!(read_f32("blk.0.attn_q_norm.weight", 2), vec![2.5; 2]);
        assert_eq!(read_f32("blk.0.attn_k_norm.weight", 2), vec![1.0; 2]);
        assert!(
            source
                .header()
                .tensor_infos
                .contains_key("blk.0.attn_gate.weight")
        );
    }

    #[test]
    fn meralion2_strips_text_decoder_and_skips_speech_tower() {
        let dir = tempfile::tempdir().unwrap();
        let mut spm = Vec::new();
        for piece in ["<unk>", "<s>", "</s>", "a"] {
            let mut msg = vec![(1 << 3) | 2, piece.len() as u8];
            msg.extend_from_slice(piece.as_bytes());
            spm.push((1 << 3) | 2);
            spm.push(msg.len() as u8);
            spm.extend_from_slice(&msg);
        }
        std::fs::write(dir.path().join("tokenizer.model"), spm).unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({
                "architectures": ["MERaLiON2ForConditionalGeneration"],
                "text_config": {
                    "architectures": ["Gemma2ForCausalLM"],
                    "vocab_size": 4,
                    "hidden_size": 4,
                    "intermediate_size": 8,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 2,
                    "max_position_embeddings": 64,
                    "rms_norm_eps": 1e-6,
                    "attn_logit_softcapping": 50.0,
                    "final_logit_softcapping": 30.0,
                    "sliding_window": 16
                }
            })
            .to_string(),
        )
        .unwrap();
        save_f32_safetensors(
            dir.path(),
            &[
                (
                    "text_decoder.model.embed_tokens.weight",
                    vec![4, 4],
                    vec![0.1; 16],
                ),
                ("text_decoder.lm_head.weight", vec![4, 4], vec![0.1; 16]),
                ("text_decoder.model.norm.weight", vec![4], vec![0.5; 4]),
                ("speech_encoder.conv1.weight", vec![4, 4, 3], vec![0.1; 48]),
                ("ln_speech.weight", vec![4], vec![1.0; 4]),
                (
                    "speech_audio_adapter.mlp_adapter.0.weight",
                    vec![4, 4],
                    vec![0.1; 16],
                ),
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
            source.header().metadata.get("general.architecture"),
            Some(Value::String(s)) if s == "gemma2"
        ));
        assert!(
            source
                .header()
                .tensor_infos
                .contains_key("token_embd.weight")
        );
        assert!(!source.header().tensor_infos.contains_key("output.weight"));
    }
}

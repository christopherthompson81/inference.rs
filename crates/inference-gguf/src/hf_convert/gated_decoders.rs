//! Kolibri, Laguna, Flint, Mellum 2, Aion, Ling 3, MiMo V2, Spark X2.5, MiniCPM5 MoE and Domyn Edge HF-to-GGUF converters matching llama.cpp's
//! `conversion/{bienenelfe1,laguna,flint,mellum,aion,bailingmoe3,mimo,spark2_5,minicpm,domynedge}.py`.

use std::collections::BTreeMap;

use anyhow::{Context, Result};
use serde_json::{Map, Value as Json};

use super::metadata::{Hparams, MetadataWriter, count};
use super::text::{
    flatten_text_config, is_multimodal_tensor, normalize_rope_parameters, should_skip_tensor,
    write_text_metadata,
};
use super::{
    Checkpoint, ConvertOptions, Converted, Emitted, FloatType, MXFP4_GROUP, Part, PartOp,
    SourceDType, ValueOp, vocab,
};

const QUANTIZATION_VERSION: usize = 2;
const FILE_TYPE_MXFP4_MOE: usize = 38;
const EXPERT_GATING_SIGMOID: usize = 2;
const LAGUNA_TURN_END: &str = "</assistant>";
const MIMO_MTP_PREFIX: &str = "model.mtp.layers.";
const MELLUM_MTP_PREFIX: &str = "mtp.layers.";
const MELLUM_MTP_TENSORS: [(&str, &str); 4] = [
    ("mtp.fc.weight", "nextn.eh_proj.weight"),
    ("mtp.pre_fc_norm_embedding.weight", "nextn.enorm.weight"),
    ("mtp.pre_fc_norm_hidden.weight", "nextn.hnorm.weight"),
    ("mtp.norm.weight", "nextn.shared_head_norm.weight"),
];
const EXPERT_BIAS: &str = "mlp.gate.expert_bias";
const MIMO_NORM_EPS: f64 = 1e-5;
const LAYERS_PREFIX: &str = "model.layers.";
const FULL: &str = "full_attention";
const SLIDING: &str = "sliding_attention";
const EXPERTS: &str = "mlp.experts.";

const ROOT_TENSORS: [(&str, &str); 5] = [
    ("model.embed_tokens.weight", "token_embd.weight"),
    ("model.word_embeddings.weight", "token_embd.weight"),
    ("model.embedding.weight", "token_embd.weight"),
    ("model.norm.weight", "output_norm.weight"),
    ("lm_head.weight", "output.weight"),
];

const BLOCK_TENSORS: &[(&str, &str)] = &[
    ("input_layernorm.weight", "attn_norm.weight"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    ("pre_mlp_layernorm.weight", "ffn_norm.weight"),
    ("post_attn_norm.weight", "post_attention_norm.weight"),
    ("post_ffn_norm.weight", "post_ffw_norm.weight"),
    ("final_layernorm.weight", "layer_output_norm.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.out_proj.weight", "attn_output.weight"),
    ("self_attn.qkv_proj.weight", "attn_qkv.weight"),
    ("self_attn.q_k_v_proj.weight", "attn_qkv.weight"),
    ("self_attn.g_proj.weight", "attn_gate.weight"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight"),
    ("self_attn.attention_sink_bias", "attn_sinks.weight"),
    ("self_attn.softmax_offset", "attn_sinks.weight"),
    ("attention.q_proj.weight", "attn_q.weight"),
    ("attention.k_proj.weight", "attn_k.weight"),
    ("attention.v_proj.weight", "attn_v.weight"),
    ("attention.o_proj.weight", "attn_output.weight"),
    ("attention.dense.weight", "attn_output.weight"),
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
    ("attention.dt_bias", "ssm_dt.bias"),
    ("attention.o_norm.weight", "ssm_norm.weight"),
    ("attention.b_proj.weight", "ssm_beta.weight"),
    ("attention.f_proj.weight", "ssm_f_a.weight"),
    ("attention.k_norm.weight", "attn_k_norm.weight"),
    ("pre_attention_norm.weight", "attn_norm.weight"),
    ("post_attention_norm.weight", "post_attention_norm.weight"),
    ("pre_feedforward_norm.weight", "ffn_norm.weight"),
    ("post_feedforward_norm.weight", "post_ffw_norm.weight"),
    ("feedforward.gate_proj.weight", "ffn_gate.weight"),
    ("feedforward.up_proj.weight", "ffn_up.weight"),
    ("feedforward.down_proj.weight", "ffn_down.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
    ("mlp.gate.weight", "ffn_gate_inp.weight"),
    ("mlp.gate.e_score_correction_bias", "exp_probs_b.bias"),
    (EXPERT_BIAS, "exp_probs_b.bias"),
    ("mlp.experts.e_score_correction_bias", "exp_probs_b.bias"),
    ("moe.router.expert_bias", "exp_probs_b.bias"),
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
    ("eh_proj.weight", "nextn.eh_proj.weight"),
    ("enorm.weight", "nextn.enorm.weight"),
    ("hnorm.weight", "nextn.hnorm.weight"),
];

const EXPERT_TENSORS: [(&str, &str); 3] = [
    ("gate_proj", "ffn_gate_exps.weight"),
    ("up_proj", "ffn_up_exps.weight"),
    ("down_proj", "ffn_down_exps.weight"),
];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum GatedFamily {
    Kolibri,
    Laguna,
    Flint,
    Mellum,
    Aion,
    Ling3,
    MimoV2,
    Spark25,
    DomynEdge,
    MiniCpm5Moe,
}

impl GatedFamily {
    fn gguf_arch(self) -> &'static str {
        match self {
            Self::Kolibri => "bienenelfe1",
            Self::Laguna => "laguna",
            Self::Flint => "flint",
            Self::Mellum => "mellum",
            Self::Aion => "aion",
            Self::Ling3 => "bailingmoe3",
            Self::MimoV2 => "mimo2",
            Self::Spark25 => "spark2_5",
            Self::DomynEdge => "domynedge",
            Self::MiniCpm5Moe => "minicpm5_moe",
        }
    }
}

struct Decoder<'a> {
    checkpoint: &'a Checkpoint,
    family: GatedFamily,
    hp: Hparams,
    layers: usize,
    mtp_layers: usize,
}

pub(super) fn convert(
    checkpoint: &Checkpoint,
    family: GatedFamily,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let mut config = flatten_text_config(&checkpoint.config);
    if let Json::Object(map) = &mut config {
        prepare(family, map);
    }
    let hp = Hparams::new(config, &[]);
    let layers = hp.count("num_hidden_layers")?;
    let mtp_layers = match family {
        GatedFamily::Mellum => hp
            .find_count(&["num_nextn_predict_layers", "num_mtp_layers"])?
            .unwrap_or(0),
        GatedFamily::Ling3 => hp.find_count(&["num_nextn_predict_layers"])?.unwrap_or(0),
        // the published configs do not say how many there are
        GatedFamily::MimoV2 => published_mtp_layers(checkpoint),
        _ => 0,
    };
    let decoder = Decoder {
        checkpoint,
        family,
        hp,
        layers,
        mtp_layers,
    };

    let mut w = MetadataWriter::default();
    let arch = family.gguf_arch();
    let blocks = decoder.blocks();
    write_text_metadata(arch, &checkpoint.dir, &decoder.hp, blocks, outtype, &mut w)?;
    match family {
        GatedFamily::Kolibri => decoder.kolibri(&mut w)?,
        GatedFamily::Laguna => decoder.laguna(&mut w)?,
        GatedFamily::Flint => decoder.flint(&mut w)?,
        GatedFamily::Mellum => decoder.mellum(&mut w)?,
        GatedFamily::Aion => decoder.aion(&mut w)?,
        GatedFamily::Ling3 => decoder.ling3(&mut w)?,
        GatedFamily::MimoV2 => decoder.mimo(&mut w)?,
        GatedFamily::Spark25 => decoder.spark(&mut w)?,
        GatedFamily::DomynEdge => decoder.domyn(&mut w)?,
        GatedFamily::MiniCpm5Moe => decoder.minicpm5(&mut w)?,
    }
    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;
    let vocab_size = decoder.hp.find_count(&["vocab_size"])?;
    let pre = options.tokenizer_pre.as_deref();
    vocab::write_auto_vocab(&checkpoint.dir, vocab_size, pre, &mut w)?;
    if family == GatedFamily::Laguna {
        decoder.laguna_turn_end(&mut w)?;
    }
    Ok(Converted {
        tensors: decoder.tensors()?,
        metadata: w.into_entries(),
    })
}

fn prepare(family: GatedFamily, map: &mut Map<String, Json>) {
    match family {
        GatedFamily::Kolibri => {
            if let Some(moe) = map.get("moe_intermediate_size").cloned() {
                map.insert("intermediate_size".to_string(), moe);
            }
        }
        GatedFamily::Ling3 => {
            map.insert("num_key_value_heads".to_string(), Json::from(1));
        }
        _ => {}
    }
}

fn published_mtp_layers(checkpoint: &Checkpoint) -> usize {
    let mtp = checkpoint
        .order
        .iter()
        .filter_map(|name| name.strip_prefix(MIMO_MTP_PREFIX));
    mtp.filter_map(|rest| rest.split_once('.')?.0.parse::<usize>().ok())
        .max()
        .map_or(0, |last| last + 1)
}

/// `int(head_dim * partial_rotary_factor)`
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn rotary_dim(head_dim: usize, rope: &Json) -> usize {
    let partial = rope.get("partial_rotary_factor").and_then(Json::as_f64);
    (head_dim as f64 * partial.unwrap_or(1.0)) as usize
}

impl Decoder<'_> {
    fn blocks(&self) -> usize {
        self.layers + self.mtp_layers
    }

    fn key(&self, name: &str) -> String {
        format!("{}.{name}", self.family.gguf_arch())
    }

    fn array(&self, key: &str, len: usize) -> Result<Option<Vec<Json>>> {
        let Some(Json::Array(values)) = self.hp.get(key) else {
            return Ok(None);
        };
        anyhow::ensure!(
            values.len() == len,
            "`{key}` lists {} layers of {len}",
            values.len()
        );
        Ok(Some(values))
    }

    fn counts(&self, key: &str, len: usize) -> Result<Option<Vec<usize>>> {
        let values = self.array(key, len)?;
        values
            .map(|values| values.iter().map(count).collect::<Option<Vec<_>>>())
            .map(|counts| counts.with_context(|| format!("`{key}` does not list counts")))
            .transpose()
    }

    fn indices(&self, key: &str) -> Result<Vec<usize>> {
        let values = self.hp.get(key);
        let values = values.as_ref().and_then(Json::as_array);
        values
            .and_then(|values| values.iter().map(count).collect())
            .with_context(|| format!("the config has no list of layers as `{key}`"))
    }

    fn sliding_layers(&self) -> Result<Vec<bool>> {
        let types = self
            .array("layer_types", self.layers)?
            .context("the config has no `layer_types`")?;
        types
            .iter()
            .map(|kind| match kind.as_str() {
                Some(SLIDING) => Ok(true),
                Some(FULL) => Ok(false),
                _ => anyhow::bail!("an attention layer of type {kind}"),
            })
            .collect()
    }

    fn required_float(&self, key: &str) -> Result<f64> {
        self.hp
            .float(&[key])
            .with_context(|| format!("the config has no `{key}`"))
    }

    fn norm_topk(&self) -> bool {
        self.hp.get("norm_topk_prob") == Some(Json::Bool(true))
    }

    fn kolibri(&self, w: &mut MetadataWriter) -> Result<()> {
        let hp = &self.hp;
        w.u32(self.key("vocab_size"), hp.count("vocab_size")?)?;
        w.u32(self.key("rope.dimension_count"), hp.count("head_dim")?)?;
        w.u32(self.key("expert_shared_count"), 1)?;
        let moe = hp.count("moe_intermediate_size")?;
        w.u32(self.key("expert_feed_forward_length"), moe)?;
        w.bool(self.key("expert_weights_norm"), self.norm_topk());
        if let Some(window) = hp.find_count(&["sliding_window"])? {
            w.u32(self.key("attention.sliding_window"), window)?;
        }
        w.u32(
            self.key("expert_shared_feed_forward_length"),
            hp.count("shared_expert_intermediate_size")?,
        )?;
        let sliding = self.sliding_layers()?;
        w.bool_array(self.key("attention.sliding_window_pattern"), &sliding);
        w.u32(self.key("expert_gating_func"), EXPERT_GATING_SIGMOID)
    }

    fn flint(&self, w: &mut MetadataWriter) -> Result<()> {
        let hp = &self.hp;
        let moe = hp.count("moe_intermediate_size")?;
        w.u32(self.key("expert_feed_forward_length"), moe)?;
        let shared = hp.count("shared_expert_intermediate_size")?;
        w.u32(self.key("expert_shared_feed_forward_length"), shared)?;
        let dense = self.indices("mlp_only_layers")?;
        anyhow::ensure!(
            dense.iter().copied().eq(0..dense.len()),
            "Flint's GGUF layout has its dense layers first, the config {dense:?}"
        );
        w.u32(self.key("leading_dense_block_count"), dense.len())?;
        w.u32(self.key("expert_shared_count"), shared / moe)?;
        w.bool(self.key("expert_weights_norm"), self.norm_topk());
        w.f32(self.key("expert_weights_scale"), 1.0);
        let window = hp.count("sliding_window")?;
        w.u32(self.key("attention.sliding_window"), window)?;
        let sliding = self.sliding_layers()?;
        w.bool_array(self.key("attention.sliding_window_pattern"), &sliding);
        let no_rope = self.indices("no_rope_layer_indices")?;
        let rotates: Vec<_> = (0..self.layers).map(|i| !no_rope.contains(&i)).collect();
        w.bool_array(self.key("attention.rope_pattern"), &rotates);
        Ok(())
    }

    fn aion(&self, w: &mut MetadataWriter) -> Result<()> {
        let ropes = self.hp.get("rope_parameters").unwrap_or(Json::Null);
        let kind = ropes[SLIDING]["rope_type"].as_str().unwrap_or("default");
        anyhow::ensure!(
            kind == "default",
            "Aion's GGUF layout scales no RoPE of its sliding layers, and the config's is `{kind}`"
        );
        let window = self.hp.count("sliding_window")?;
        w.u32(self.key("attention.sliding_window"), window)?;
        let sliding = self.sliding_layers()?;
        w.bool_array(self.key("attention.sliding_window_pattern"), &sliding);
        Ok(())
    }

    fn mellum(&self, w: &mut MetadataWriter) -> Result<()> {
        let hp = &self.hp;
        for key in ["mlp_layer_types", "mtp_mlp_layer_types"] {
            let types = hp.get(key).unwrap_or(Json::Null);
            anyhow::ensure!(
                types
                    .as_array()
                    .is_none_or(|types| types.iter().all(|kind| kind == "sparse")),
                "Mellum 2's GGUF layout has experts in every layer, the config's `{key}` {types}"
            );
        }
        if let Some(moe) = hp.find_count(&["moe_intermediate_size"])? {
            w.u32(self.key("expert_feed_forward_length"), moe)?;
        }
        if let Some(window) = hp.find_count(&["sliding_window"])?
            && hp.get("use_sliding_window") != Some(Json::Bool(false))
        {
            w.u32(self.key("attention.sliding_window"), window)?;
            let mut sliding = self.sliding_layers()?;
            match self.array("mtp_layer_types", self.mtp_layers)? {
                Some(types) => sliding.extend(types.iter().map(|kind| kind == SLIDING)),
                None => sliding.resize(self.blocks(), true),
            }
            w.bool_array(self.key("attention.sliding_window_pattern"), &sliding);
        }
        if let Some(norm) = hp.get("norm_topk_prob").and_then(|norm| norm.as_bool()) {
            w.bool(self.key("expert_weights_norm"), norm);
        }
        if self.mtp_layers > 0 {
            w.u32(self.key("nextn_predict_layers"), self.mtp_layers)?;
        }
        Ok(())
    }

    /// The width of each layer's attention gate, whose type the config has to state consistently.
    fn laguna_gates(&self, heads: &[usize]) -> Result<Vec<usize>> {
        let per_element = |kind: &Json| match kind.as_str().map(|kind| kind.replace('-', "_")) {
            Some(kind) if kind == "per_element" => Ok(true),
            Some(kind) if kind == "per_head" => Ok(false),
            _ => anyhow::bail!("an attention gate of type {kind}"),
        };
        let gating = self.hp.get("gating").unwrap_or(Json::Null);
        let types = match self.array("gating_types", self.layers)? {
            Some(types) => types.iter().map(per_element).collect::<Result<Vec<_>>>()?,
            None if gating == Json::Bool(true) => vec![false; self.layers],
            None => vec![per_element(&gating)?; self.layers],
        };
        anyhow::ensure!(
            !types.contains(&true) || per_element(&gating).unwrap_or(false),
            "per-element attention gates need `gating` to say \"per-element\", which it does not: {gating}"
        );
        let head_dim = self.hp.count("head_dim")?;
        let widths = heads.iter().zip(types);
        Ok(widths
            .map(|(&heads, per_element)| if per_element { heads * head_dim } else { heads })
            .collect())
    }

    fn laguna_heads(&self) -> Result<Vec<usize>> {
        match self.counts("num_attention_heads_per_layer", self.layers)? {
            Some(heads) => Ok(heads),
            None => Ok(vec![self.hp.count("num_attention_heads")?; self.layers]),
        }
    }

    fn laguna(&self, w: &mut MetadataWriter) -> Result<()> {
        let hp = &self.hp;
        w.u32(self.key("vocab_size"), hp.count("vocab_size")?)?;
        w.i32_array(self.key("attention.head_count"), &self.laguna_heads()?)?;
        if let Some(window) = hp.find_count(&["sliding_window"])?.filter(|&w| w > 0) {
            w.u32(self.key("attention.sliding_window"), window)?;
        }
        let moe = hp.count("moe_intermediate_size")?;
        w.u32(self.key("expert_feed_forward_length"), moe)?;
        w.u32(
            self.key("expert_shared_feed_forward_length"),
            hp.count("shared_expert_intermediate_size")?,
        )?;
        w.bool(self.key("expert_weights_norm"), true);
        let scale = self.required_float("moe_routed_scaling_factor")?;
        w.f32(self.key("expert_weights_scale"), scale);
        w.u32(self.key("expert_gating_func"), EXPERT_GATING_SIGMOID)?;
        let mlps = self
            .array("mlp_layer_types", self.layers)?
            .context("the config has no `mlp_layer_types`")?;
        let dense = mlps.iter().take_while(|kind| *kind == "dense").count();
        w.u32(self.key("leading_dense_block_count"), dense)?;
        self.rotary_dims(w)
    }

    fn rotary_dims(&self, w: &mut MetadataWriter) -> Result<()> {
        let head_dim = self.hp.count("head_dim")?;
        let rope = normalize_rope_parameters(&self.hp);
        let full = rope
            .get(FULL)
            .context("the config has no full-attention rope")?;
        w.u32(self.key("rope.dimension_count"), rotary_dim(head_dim, full))?;
        if let Some(sliding) = rope.get(SLIDING) {
            w.u32(
                self.key("rope.dimension_count_swa"),
                rotary_dim(head_dim, sliding),
            )?;
        }
        Ok(())
    }

    /// The published tokenizer calls the end of a turn an ordinary token and the config lists it beside EOS.
    fn laguna_turn_end(&self, w: &mut MetadataWriter) -> Result<()> {
        w.edit_vocabulary(|_, token, token_type| {
            if token == LAGUNA_TURN_END {
                *token_type = vocab::TOKEN_CONTROL;
            }
        });
        let template = self.checkpoint.dir.join("chat_template.jinja");
        if let Ok(template) = std::fs::read_to_string(template) {
            w.string("tokenizer.chat_template", template);
        }
        let bos = self.hp.find_count(&["bos_token_id"])?;
        let ends = match self.hp.get("eos_token_id") {
            Some(Json::Array(ends)) => ends,
            _ => Vec::new(),
        };
        if let Some(end) = ends.iter().filter_map(count).find(|&end| Some(end) != bos) {
            w.u32("tokenizer.ggml.eot_token_id", end)?;
        }
        Ok(())
    }

    /// Whether an MLA layer rather than a KDA one, as every last layer of a group and the rest past the groups is.
    fn ling3_is_full(&self, layer: usize) -> Result<bool> {
        let group = self.hp.count("layer_group_size")?;
        anyhow::ensure!(group > 0, "`layer_group_size` is 0");
        Ok(layer >= self.layers / group * group || (layer + 1).is_multiple_of(group))
    }

    fn ling3(&self, w: &mut MetadataWriter) -> Result<()> {
        let hp = &self.hp;
        for flag in ["no_kda_lora", "kda_safe_gate"] {
            anyhow::ensure!(
                hp.get(flag) == Some(Json::Bool(true)),
                "Ling 3 without `{flag}` has no GGUF layout"
            );
        }
        let gates = hp.get("gated_attention_proj_granularity_type");
        anyhow::ensure!(
            gates == Some(Json::from("head_wise")),
            "Ling 3's GGUF layout has head-wise attention gates, the config {gates:?}"
        );
        let full = (0..self.blocks())
            .map(|layer| Ok(usize::from(self.ling3_is_full(layer)?)))
            .collect::<Result<Vec<_>>>()?;
        w.i32_array(self.key("attention.head_count_kv"), &full)?;
        w.u32(self.key("vocab_size"), hp.count("vocab_size")?)?;
        let kernel = hp.count("short_conv_kernel_size")?;
        w.u32(self.key("ssm.conv_kernel"), kernel)?;
        w.u32(self.key("kda.head_dim"), hp.count("head_dim")?)?;
        w.bool(self.key("kda.safe_gate"), true);
        let bound = self.required_float("kda_lower_bound")?;
        w.f32(self.key("kda.gate_lower_bound"), bound);
        if let Some(rank) = hp.find_count(&["q_lora_rank"])? {
            w.u32(self.key("attention.q_lora_rank"), rank)?;
        }
        let kv_rank = hp.count("kv_lora_rank")?;
        let nope = hp.count("qk_nope_head_dim")?;
        let rope = hp.count("qk_rope_head_dim")?;
        w.u32(self.key("attention.kv_lora_rank"), kv_rank)?;
        w.u32(self.key("rope.dimension_count"), rope)?;
        w.u32(self.key("attention.key_length"), kv_rank + rope)?;
        w.u32(self.key("attention.key_length_mla"), nope + rope)?;
        w.u32(
            self.key("attention.value_length_mla"),
            hp.count("v_head_dim")?,
        )?;
        let moe = hp.count("moe_intermediate_size")?;
        w.u32(self.key("expert_feed_forward_length"), moe)?;
        w.u32(
            self.key("expert_shared_feed_forward_length"),
            hp.count("moe_shared_expert_intermediate_size")?,
        )?;
        let shared = hp.find_count(&["num_shared_experts"])?.unwrap_or(1);
        w.u32(self.key("expert_shared_count"), shared)?;
        let dense = hp.count("first_k_dense_replace")?;
        w.u32(self.key("leading_dense_block_count"), dense)?;
        let scale = self.required_float("routed_scaling_factor")?;
        w.f32(self.key("expert_weights_scale"), scale);
        w.bool(self.key("expert_weights_norm"), self.norm_topk());
        for (limits, key) in [
            ("expert_swiglu_limit_list", "swiglu_clamp_exp"),
            ("share_expert_swiglu_limit_list", "swiglu_clamp_shexp"),
        ] {
            if let Some(Json::Array(limits)) = hp.get(limits) {
                #[allow(clippy::cast_possible_truncation)]
                let mut limits = limits
                    .iter()
                    .map(|limit| limit.as_f64().unwrap_or(0.0) as f32)
                    .collect::<Vec<_>>();
                limits.resize(self.blocks(), 0.0);
                w.f32_array(self.key(key), &limits);
            }
        }
        if self.mtp_layers > 0 {
            w.u32(self.key("nextn_predict_layers"), self.mtp_layers)?;
        }
        if self.checkpoint.config.get("vision_config").is_some() {
            let sections = hp.get("mrope_section");
            let sections = sections.as_ref().and_then(Json::as_array);
            let sections = sections.map(|s| s.iter().filter_map(count).collect::<Vec<_>>());
            let Some([t, h, w_pairs, ..]) = sections.as_deref() else {
                anyhow::bail!("Ling 3 VL needs `mrope_section`'s three parts");
            };
            anyhow::ensure!(
                (t + h + w_pairs) * 2 == rope,
                "`mrope_section` does not split the {rope} rotary dimensions"
            );
            let sections = [*t, *h, *w_pairs, 0];
            w.i32_array(self.key("rope.dimension_sections"), &sections)?;
        }
        Ok(())
    }

    /// Each layer's use of the window, the MTP layers' with it.
    fn mimo_sliding(&self) -> Result<Vec<usize>> {
        let mut sliding = self
            .counts("hybrid_layer_pattern", self.layers)?
            .context("the config has no `hybrid_layer_pattern`")?;
        sliding.resize(self.blocks(), 1);
        Ok(sliding)
    }

    fn mimo_kv_heads(&self) -> Result<Vec<usize>> {
        let full = self.hp.count("num_key_value_heads")?;
        let local = self.hp.count("swa_num_key_value_heads")?;
        let sliding = self.mimo_sliding()?.into_iter();
        Ok(sliding
            .map(|sliding| if sliding == 1 { local } else { full })
            .collect())
    }

    fn mimo(&self, w: &mut MetadataWriter) -> Result<()> {
        let hp = &self.hp;
        for (local, full) in [
            ("swa_head_dim", "head_dim"),
            ("swa_num_attention_heads", "num_attention_heads"),
            ("swa_v_head_dim", "v_head_dim"),
        ] {
            anyhow::ensure!(
                hp.count(local)? == hp.count(full)?,
                "MiMo V2's GGUF layout has one `{full}`, the config another `{local}`"
            );
        }
        if self.mxfp4_experts()? {
            w.u32("general.file_type", FILE_TYPE_MXFP4_MOE)?;
        }
        w.i32_array(self.key("attention.head_count_kv"), &self.mimo_kv_heads()?)?;
        let window = hp.count("sliding_window")?;
        w.u32(self.key("attention.sliding_window"), window)?;
        w.i32_array(
            self.key("attention.sliding_window_pattern"),
            &self.mimo_sliding()?,
        )?;
        w.u32(self.key("attention.value_length"), hp.count("v_head_dim")?)?;
        let moe = hp.count("moe_intermediate_size")?;
        w.u32(self.key("expert_feed_forward_length"), moe)?;
        let rope = Json::Object(normalize_rope_parameters(hp));
        let rotary = rotary_dim(hp.count("head_dim")?, &rope);
        w.u32(self.key("rope.dimension_count"), rotary)?;
        let eps = hp.float(&["layernorm_epsilon"]).unwrap_or(MIMO_NORM_EPS);
        w.f32(self.key("attention.layer_norm_rms_epsilon"), eps);
        if let Some(scale) = hp.float(&["attention_value_scale"]) {
            w.f32(self.key("attention.value_scale"), scale);
        }
        if self.mtp_layers > 0 {
            w.u32(self.key("nextn_predict_layers"), self.mtp_layers)?;
        }
        Ok(())
    }

    fn mxfp4_experts(&self) -> Result<bool> {
        let quantization = self.hp.get("quantization_config").unwrap_or(Json::Null);
        if quantization["store_dtype"] != "mxfp4" {
            return Ok(false);
        }
        let group = count(&quantization["mxfp4_block_size"]).unwrap_or(MXFP4_GROUP);
        anyhow::ensure!(
            group == MXFP4_GROUP,
            "MXFP4 experts in groups of {group}, a GGUF has {MXFP4_GROUP}"
        );
        Ok(true)
    }

    fn spark(&self, w: &mut MetadataWriter) -> Result<()> {
        let hp = &self.hp;
        anyhow::ensure!(
            hp.get("gate_attn_act_mode") == Some(Json::from("sigmoid"))
                && hp.get("headwise_attn_output_gate") == Some(Json::Bool(true))
                && hp.get("hidden_act") == Some(Json::from("gelu")),
            "Spark X2.5's GGUF layout has head-wise sigmoid gates and GELU, the config does not"
        );
        w.u32(self.key("vocab_size"), hp.count("vocab_size")?)?;
        let window = hp.count("sliding_window")?;
        w.u32(self.key("attention.sliding_window"), window)?;
        let sliding = self.sliding_layers()?;
        w.bool_array(self.key("attention.sliding_window_pattern"), &sliding);
        self.rotary_dims(w)
    }

    fn domyn(&self, w: &mut MetadataWriter) -> Result<()> {
        let hp = &self.hp;
        let positions = self
            .array("position_layers", self.layers)?
            .context("the config has no `position_layers`")?;
        let rotates: Vec<_> = positions.iter().map(|kind| kind == "rope").collect();
        let sizes = self
            .counts("head_sizes", self.layers)?
            .context("the config has no `head_sizes`")?;
        let head_size = |rotated: bool| -> Result<usize> {
            let mut sizes = sizes.iter().zip(&rotates);
            let mut sizes = sizes.by_ref().filter(|&(_, &rope)| rope == rotated);
            let size = sizes.next().map(|(&size, _)| size);
            let size = size.context("Domyn Edge has layers with a rotation and layers without")?;
            anyhow::ensure!(
                sizes.all(|(&other, _)| other == size),
                "Domyn Edge's GGUF layout has one head size for its rotated layers and one for the others"
            );
            Ok(size)
        };
        w.u32(self.key("vocab_size"), hp.count("vocab_size")?)?;
        w.bool_array(self.key("attention.rope_pattern"), &rotates);
        w.bool_array(self.key("attention.sliding_window_pattern"), &rotates);
        let window = hp.count("sliding_window")?;
        w.u32(self.key("attention.sliding_window"), window)?;
        let (full, local) = (head_size(false)?, head_size(true)?);
        w.u32(self.key("attention.key_length"), full)?;
        w.u32(self.key("attention.value_length"), full)?;
        w.u32(self.key("attention.key_length_swa"), local)?;
        w.u32(self.key("attention.value_length_swa"), local)?;
        w.u32(self.key("rope.dimension_count_swa"), local)
    }

    fn head_dim(&self) -> Result<usize> {
        match self.hp.find_count(&["head_dim"])? {
            Some(size) => Ok(size),
            None => Ok(self.hp.count("hidden_size")? / self.hp.count("num_attention_heads")?),
        }
    }

    fn minicpm5(&self, w: &mut MetadataWriter) -> Result<()> {
        let hp = &self.hp;
        anyhow::ensure!(
            hp.get("use_gated_attention") == Some(Json::Bool(true)),
            "MiniCPM5 MoE's GGUF layout has gated attention, the config not"
        );
        w.u32(self.key("vocab_size"), hp.count("vocab_size")?)?;
        w.u32(self.key("rope.dimension_count"), self.head_dim()?)?;
        let moe = hp.count("moe_intermediate_size")?;
        w.u32(self.key("expert_feed_forward_length"), moe)?;
        w.u32(
            self.key("expert_shared_count"),
            hp.count("n_shared_experts")?,
        )?;
        let dense = hp.count("first_k_dense_replace")?;
        w.u32(self.key("leading_dense_block_count"), dense)?;
        let norm = hp.get("norm_topk_prob") != Some(Json::Bool(false));
        w.bool(self.key("expert_weights_norm"), norm);
        let scale = self.required_float("routed_scaling_factor")?;
        w.f32(self.key("expert_weights_scale"), scale);
        Ok(())
    }

    /// Each head of the published `q_proj` is its query's rows and then its gate's.
    fn split_query_gate(&self, source: &str, layer: usize) -> Result<[Emitted; 2]> {
        let heads = self.hp.count("num_attention_heads")?;
        let head_dim = self.head_dim()?;
        let part = |name: &str, take_z| -> Result<Emitted> {
            let mut emitted = self.whole(source, format!("blk.{layer}.{name}"))?;
            emitted.shape[0] = heads * head_dim;
            emitted.parts = vec![Part::with_op(
                source,
                PartOp::SplitQkvz {
                    num_k_heads: heads,
                    q_dim: head_dim,
                    k_dim: 0,
                    v_dim: 0,
                    z_dim: head_dim,
                    take_z,
                },
            )];
            Ok(emitted)
        };
        Ok([
            part("attn_q.weight", false)?,
            part("attn_gate.weight", true)?,
        ])
    }

    fn gate_widths(&self) -> Result<Option<Vec<usize>>> {
        Ok(match self.family {
            GatedFamily::Laguna => Some(self.laguna_gates(&self.laguna_heads()?)?),
            GatedFamily::Spark25 => Some(vec![self.hp.count("num_attention_heads")?; self.layers]),
            _ => None,
        })
    }

    fn tensors(&self) -> Result<Vec<Emitted>> {
        let tied = self.hp.get("tie_word_embeddings") == Some(Json::Bool(true));
        let gates = self.gate_widths()?;
        let mut out = Vec::new();
        let mut experts: BTreeMap<(usize, usize), BTreeMap<usize, String>> = BTreeMap::new();
        for source in &self.checkpoint.order {
            if should_skip_tensor(source)
                || is_multimodal_tensor(source)
                || source.starts_with("linear_proj.")
                || (tied && source == "lm_head.weight")
            {
                continue;
            }
            let mtp = match self.family {
                GatedFamily::MimoV2 => source.strip_prefix(MIMO_MTP_PREFIX),
                GatedFamily::Mellum => source.strip_prefix(MELLUM_MTP_PREFIX),
                _ => None,
            };
            let base = if mtp.is_some() { self.layers } else { 0 };
            if let Some((_, gguf)) = MELLUM_MTP_TENSORS.iter().find(|(from, _)| from == source) {
                out.push(self.whole(source, format!("blk.{}.{gguf}", self.layers))?);
                continue;
            }
            let Some(rest) = mtp.or_else(|| source.strip_prefix(LAYERS_PREFIX)) else {
                let root = ROOT_TENSORS.iter().find(|(from, _)| from == source);
                let (_, gguf) = root.with_context(|| format!("can not map tensor `{source}`"))?;
                out.push(self.whole(source, (*gguf).to_string())?);
                continue;
            };
            let (layer, suffix) = rest
                .split_once('.')
                .context("a block tensor with no name")?;
            let layer = base + layer.parse::<usize>()?;
            if let Some((expert, projection)) = expert(suffix) {
                let held = experts.entry((layer, projection)).or_default();
                held.insert(expert, source.clone());
                continue;
            }
            if suffix == EXPERT_BIAS
                && self.family == GatedFamily::Flint
                && self.hp.get("router_expert_bias") != Some(Json::Bool(true))
            {
                continue;
            }
            if suffix.ends_with(".weight_scale") && self.mxfp4_experts()? {
                continue;
            }
            if suffix.ends_with("g_proj.weight")
                && let Some(&width) = gates.as_ref().and_then(|widths| widths.get(layer))
            {
                let rows = self.checkpoint.shape(source)?[0];
                anyhow::ensure!(
                    rows == width,
                    "{source}: a gate of {rows} outputs, the config says {width}"
                );
            }
            if self.family == GatedFamily::MiniCpm5Moe && suffix == "self_attn.q_proj.weight" {
                out.extend(self.split_query_gate(source, layer)?);
                continue;
            }
            if suffix == "attention.kv_b_proj.weight" {
                out.extend(self.split_kv_b(source, layer)?);
                continue;
            }
            out.push(self.block_tensor(source, layer, suffix)?);
        }
        for ((layer, projection), held) in experts {
            out.push(self.stacked(layer, projection, &held)?);
        }
        Ok(out)
    }

    fn whole(&self, source: &str, name: String) -> Result<Emitted> {
        Ok(Emitted {
            name,
            parts: vec![Part::plain(source)],
            concat_axis1: false,
            op: ValueOp::None,
            shape: self.checkpoint.shape(source)?.to_vec(),
            role_f32: false,
        })
    }

    fn block_tensor(&self, source: &str, layer: usize, suffix: &str) -> Result<Emitted> {
        let gguf = match suffix {
            "attention.g_proj.weight" if self.ling3_is_full(layer)? => "attn_gate.weight",
            "attention.g_proj.weight" => "ssm_g_a.weight",
            _ => {
                let mapped = BLOCK_TENSORS.iter().find(|(from, _)| *from == suffix);
                mapped
                    .with_context(|| format!("can not map tensor `{source}`"))?
                    .1
            }
        };
        let mut emitted = self.whole(source, format!("blk.{layer}.{gguf}"))?;
        emitted.role_f32 = gguf == "ffn_gate_inp.weight" || gguf.starts_with("ssm_conv1d");
        if gguf.starts_with("ssm_conv1d") {
            let (inner, kernel) = (emitted.shape[0], *emitted.shape.last().unwrap_or(&1));
            emitted.shape = vec![1, inner, 1, kernel];
        }
        if gguf == "ssm_a" {
            emitted.op = ValueOp::Exp;
            emitted.shape = vec![emitted.shape.iter().product(), 1];
        }
        let codes = self.checkpoint.tensor(source)?.codes.as_ref();
        if let Some(ranks) = codes.map(|codes| codes.ranks).filter(|&ranks| ranks > 1) {
            let kv_heads = self.mimo_kv_heads()?[layer];
            let head_dim = self.hp.count("head_dim")?;
            let rows = [
                self.hp.count("num_attention_heads")? * head_dim,
                kv_heads * head_dim,
                kv_heads * self.hp.count("v_head_dim")?,
            ];
            emitted.parts = vec![Part::with_op(source, PartOp::GatherRanks { ranks, rows })];
        }
        Ok(emitted)
    }

    fn split_kv_b(&self, source: &str, layer: usize) -> Result<[Emitted; 2]> {
        let heads = self.hp.count("num_attention_heads")?;
        let nope = self.hp.count("qk_nope_head_dim")?;
        let value = self.hp.count("v_head_dim")?;
        let rank = self.checkpoint.shape(source)?[1];
        let half = |name: &str, take_v, shape| Emitted {
            name: format!("blk.{layer}.{name}"),
            parts: vec![Part::with_op(
                source,
                PartOp::MlaSplitKvB {
                    n_head_kv: heads,
                    qk_nope_head_dim: nope,
                    v_head_dim: value,
                    take_v,
                },
            )],
            concat_axis1: false,
            op: ValueOp::None,
            shape,
            role_f32: false,
        };
        Ok([
            half("attn_k_b.weight", false, vec![heads, rank, nope]),
            half("attn_v_b.weight", true, vec![heads, value, rank]),
        ])
    }

    fn stacked(
        &self,
        layer: usize,
        projection: usize,
        held: &BTreeMap<usize, String>,
    ) -> Result<Emitted> {
        let (from, gguf) = EXPERT_TENSORS[projection];
        let wanted = self
            .hp
            .find_count(&["num_experts", "n_routed_experts"])?
            .context("the config has no expert count")?;
        anyhow::ensure!(
            held.len() == wanted && held.keys().copied().eq(0..wanted),
            "layer {layer} holds {} of {wanted} experts' {from}",
            held.len()
        );
        let first = self.checkpoint.tensor(&held[&0])?;
        let packed = first.dtype == SourceDType::U8 && self.mxfp4_experts()?;
        let mut shape = vec![wanted];
        shape.extend_from_slice(&first.shape);
        if packed {
            // two codes to a byte
            shape[2] *= 2;
        }
        let parts = held.values().map(|name| match packed {
            true => {
                let scale = format!("{name}_scale");
                Part::with_op(name, PartOp::Mxfp4Blocks { scale })
            }
            false => Part::plain(name),
        });
        Ok(Emitted {
            name: format!("blk.{layer}.{gguf}"),
            parts: parts.collect(),
            concat_axis1: false,
            op: match packed {
                true => ValueOp::Mxfp4,
                false => ValueOp::None,
            },
            shape,
            role_f32: false,
        })
    }
}

/// The expert and projection of `mlp.experts.{expert}.{projection}.weight`.
fn expert(suffix: &str) -> Option<(usize, usize)> {
    let (expert, rest) = suffix.strip_prefix(EXPERTS)?.split_once('.')?;
    let projection = rest.strip_suffix(".weight")?;
    let projection = EXPERT_TENSORS
        .iter()
        .position(|(from, _)| *from == projection)?;
    Some((expert.parse().ok()?, projection))
}

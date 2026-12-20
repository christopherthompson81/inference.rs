//! Encoder & reranker architectures: BERT, DistilBERT, RoBERTa, XLM-RoBERTa, Nomic BERT / MoE,
//! Jina BERT v2 / v3, ModernBERT, NeoBERT, and EuroBERT, matching llama.cpp's `conversion/bert.py`.

use anyhow::{Context, Result};
use serde_json::Value as Json;

use super::metadata::{
    DefaultValue, Hparams, MetadataWriter, count, write_pooling_metadata, write_sampling_metadata,
};
use super::text::write_text_metadata;
use super::{
    Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, PartOp, ValueOp, vocab,
};

const QUANTIZATION_VERSION: usize = 2;
const DISTILBERT_LAYER_NORM_EPS: f64 = 1e-12;
const NEOBERT_DEFAULT_NORM_EPS: f64 = 1e-6;
const NEOBERT_ROPE_FREQ_BASE: f64 = 10_000.0;
const POOLING_CLS: usize = 2;

const BERT_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(30_522)),
    ("hidden_size", DefaultValue::Count(768)),
    ("num_hidden_layers", DefaultValue::Count(12)),
    ("num_attention_heads", DefaultValue::Count(12)),
    ("intermediate_size", DefaultValue::Count(3072)),
    ("max_position_embeddings", DefaultValue::Count(512)),
    ("type_vocab_size", DefaultValue::Count(2)),
    ("layer_norm_eps", DefaultValue::Float(1e-12)),
    ("pad_token_id", DefaultValue::Count(0)),
];

const DISTILBERT_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(30_522)),
    ("dim", DefaultValue::Count(768)),
    ("n_layers", DefaultValue::Count(6)),
    ("n_heads", DefaultValue::Count(12)),
    ("hidden_dim", DefaultValue::Count(3072)),
    ("max_position_embeddings", DefaultValue::Count(512)),
    ("pad_token_id", DefaultValue::Count(0)),
];

const ROBERTA_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(50_265)),
    ("hidden_size", DefaultValue::Count(768)),
    ("num_hidden_layers", DefaultValue::Count(12)),
    ("num_attention_heads", DefaultValue::Count(12)),
    ("intermediate_size", DefaultValue::Count(3072)),
    ("max_position_embeddings", DefaultValue::Count(512)),
    ("type_vocab_size", DefaultValue::Count(2)),
    ("layer_norm_eps", DefaultValue::Float(1e-12)),
    ("pad_token_id", DefaultValue::Count(1)),
];

const XLM_ROBERTA_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(30_522)),
    ("hidden_size", DefaultValue::Count(768)),
    ("num_hidden_layers", DefaultValue::Count(12)),
    ("num_attention_heads", DefaultValue::Count(12)),
    ("intermediate_size", DefaultValue::Count(3072)),
    ("max_position_embeddings", DefaultValue::Count(512)),
    ("type_vocab_size", DefaultValue::Count(2)),
    ("layer_norm_eps", DefaultValue::Float(1e-12)),
    ("pad_token_id", DefaultValue::Count(1)),
];

const MODERNBERT_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(50_368)),
    ("hidden_size", DefaultValue::Count(768)),
    ("num_hidden_layers", DefaultValue::Count(22)),
    ("num_attention_heads", DefaultValue::Count(12)),
    ("intermediate_size", DefaultValue::Count(1152)),
    ("max_position_embeddings", DefaultValue::Count(8192)),
    ("norm_eps", DefaultValue::Float(1e-5)),
    ("local_attention", DefaultValue::Count(128)),
    ("global_rope_theta", DefaultValue::Float(160_000.0)),
    ("local_rope_theta", DefaultValue::Float(10_000.0)),
];

const EUROBERT_DEFAULTS: &[(&str, DefaultValue)] = &[
    ("vocab_size", DefaultValue::Count(128_256)),
    ("hidden_size", DefaultValue::Count(768)),
    ("num_hidden_layers", DefaultValue::Count(12)),
    ("num_attention_heads", DefaultValue::Count(12)),
    ("num_key_value_heads", DefaultValue::Count(12)),
    ("intermediate_size", DefaultValue::Count(3072)),
    ("max_position_embeddings", DefaultValue::Count(8192)),
    ("rms_norm_eps", DefaultValue::Float(1e-5)),
    ("rope_theta", DefaultValue::Float(10_000.0)),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BertFamily {
    Bert,
    BertClassifier,
    DistilBert,
    Roberta,
    XlmRoberta,
    JinaBertV3,
    NomicBert,
    JinaBertV2,
    ModernBert,
    NeoBert,
    EuroBert,
}

fn is_nomic_moe(config: &Json) -> bool {
    config
        .get("moe_every_n_layers")
        .is_some_and(|v| v.as_u64().is_some_and(|n| n > 0) || v.as_bool() == Some(true))
}

fn is_tokenizer_unigram(dir: &std::path::Path) -> Result<bool> {
    let text = std::fs::read_to_string(dir.join("tokenizer.json"))
        .context("reading tokenizer.json for NomicBertModel")?;
    let json: Json = serde_json::from_str(&text)?;
    match json
        .get("model")
        .and_then(|m| m.get("type"))
        .and_then(Json::as_str)
    {
        Some("Unigram") => Ok(true),
        Some("WordPiece") => Ok(false),
        other => anyhow::bail!("unknown NomicBERT tokenizer type: {other:?}"),
    }
}

fn parse_cls_labels(config: &Json, family: BertFamily) -> Option<Vec<String>> {
    let labels = config
        .get("id2label")
        .and_then(Json::as_object)
        .filter(|m| !m.is_empty())
        .map(|map| {
            let mut pairs: Vec<(Option<usize>, &str, String)> = map
                .iter()
                .filter_map(|(k, v)| {
                    Some((k.parse::<usize>().ok(), k.as_str(), v.as_str()?.to_string()))
                })
                .collect();
            pairs.sort_by(|a, b| match (a.0, b.0) {
                (Some(ai), Some(bi)) => ai.cmp(&bi),
                _ => a.1.cmp(b.1),
            });
            pairs.into_iter().map(|(_, _, v)| v).collect::<Vec<_>>()
        });

    match labels {
        Some(list)
            if family != BertFamily::BertClassifier && list.len() == 2 && list[0] == "LABEL_0" =>
        {
            None
        }
        Some(list) => Some(list),
        None if family == BertFamily::BertClassifier => {
            Some(vec!["LABEL_0".to_string(), "LABEL_1".to_string()])
        }
        None => None,
    }
}

fn filter_name(raw_name: &str, family: BertFamily) -> Option<String> {
    let mut name = raw_name.to_string();
    match family {
        BertFamily::EuroBert => {
            if let Some(rest) = name.strip_prefix("model.") {
                name = rest.to_string();
            }
            if name.ends_with(".rotary_emb.inv_freq") || name == "rotary_emb.inv_freq" {
                return None;
            }
            return Some(name);
        }
        BertFamily::BertClassifier => {
            name = name.replace("pooler.dense", "classifier.dense");
        }
        BertFamily::DistilBert => {
            if let Some(rest) = name.strip_prefix("distilbert.") {
                name = rest.to_string();
            }
            if name.starts_with("vocab_") {
                return None;
            }
        }
        BertFamily::Roberta => {
            if let Some(rest) = name.strip_prefix("roberta.") {
                name = rest.to_string();
            }
        }
        BertFamily::XlmRoberta | BertFamily::JinaBertV3 => {
            if let Some(rest) = name.strip_prefix("roberta.") {
                name = rest.to_string();
            }
            if name.contains(".parametrizations.") {
                name = name.replace(".parametrizations.", ".");
                if let Some(stripped) = name.strip_suffix(".original") {
                    name = stripped.to_string();
                }
            }
        }
        BertFamily::NomicBert => {
            if name.contains("mlp.experts.bias") {
                return None;
            }
        }
        BertFamily::ModernBert => {
            if let Some(rest) = name.strip_prefix("model.") {
                name = rest.to_string();
            }
        }
        BertFamily::NeoBert => {
            if name.starts_with("decoder.") {
                return None;
            }
            if let Some(rest) = name.strip_prefix("model.") {
                name = rest.to_string();
            }
        }
        BertFamily::Bert | BertFamily::JinaBertV2 => {}
    }

    // `BertModel.filter_tensors` shared across all non-EuroBERT families.
    if let Some(rest) = name.strip_prefix("bert.") {
        name = rest.to_string();
    }
    if let Some(stem) = name.strip_suffix(".gamma") {
        name = format!("{stem}.weight");
    }
    if let Some(stem) = name.strip_suffix(".beta") {
        name = format!("{stem}.bias");
    }
    if matches!(
        name.as_str(),
        "embeddings.position_ids" | "pooler.dense.weight" | "pooler.dense.bias"
    ) || name.starts_with("cls.predictions")
        || name.starts_with("cls.seq_relationship")
    {
        return None;
    }
    Some(name)
}

fn split_suffix(name: &str) -> (&str, &str) {
    for suffix in [".weight", ".bias"] {
        if let Some(stem) = name.strip_suffix(suffix) {
            return (stem, suffix);
        }
    }
    (name, "")
}

fn parse_layer_name(stem: &str) -> Option<(usize, &str)> {
    for prefix in [
        "encoder.layer.",
        "encoder.layers.",
        "transformer.layer.",
        "transformer_encoder.",
        "layers.",
        "model.layers.",
    ] {
        if let Some(rest) = stem.strip_prefix(prefix)
            && let Some((bid_str, tail)) = rest.split_once('.')
            && let Ok(bid) = bid_str.parse::<usize>()
        {
            return Some((bid, tail));
        }
    }
    None
}

fn map_tensor_name(name: &str, family: BertFamily) -> Result<String> {
    let (stem, suffix) = split_suffix(name);
    if let Some((bid, tail)) = parse_layer_name(stem) {
        let role = match family {
            BertFamily::EuroBert => match tail {
                "input_layernorm" => "attn_norm",
                "post_attention_layernorm" => "ffn_norm",
                "self_attn.q_proj" => "attn_q",
                "self_attn.k_proj" => "attn_k",
                "self_attn.v_proj" => "attn_v",
                "self_attn.o_proj" => "attn_output",
                "mlp.gate_proj" => "ffn_gate",
                "mlp.up_proj" => "ffn_up",
                "mlp.down_proj" => "ffn_down",
                other => anyhow::bail!("unmapped EuroBERT layer tensor `{other}`"),
            },
            BertFamily::ModernBert => match tail {
                "attn_norm" => "attn_norm",
                "attn.Wqkv" => "attn_qkv",
                "attn.Wo" => "attn_output",
                "mlp_norm" => "ffn_norm",
                "mlp.Wi" => "ffn_up",
                "mlp.Wo" => "ffn_down",
                other => anyhow::bail!("unmapped ModernBERT layer tensor `{other}`"),
            },
            BertFamily::NeoBert => match tail {
                "attention_norm" => "attn_norm",
                "qkv" => "attn_qkv",
                "wo" => "attn_output",
                "ffn_norm" => "ffn_norm",
                "ffn.w12" => "ffn_up",
                "ffn.w3" => "ffn_down",
                other => anyhow::bail!("unmapped NeoBERT layer tensor `{other}`"),
            },
            BertFamily::NomicBert => match tail {
                "attn.Wqkv" => "attn_qkv",
                "attn.out_proj" => "attn_output",
                "norm1" => "attn_output_norm",
                "norm2" => "layer_output_norm",
                "mlp.fc11" | "mlp.fc1" => "ffn_up",
                "mlp.fc12" => "ffn_gate",
                "mlp.fc2" => "ffn_down",
                "mlp.router.layer" => "ffn_gate_inp",
                "mlp.experts.mlp.w1" => "ffn_up_exps",
                "mlp.experts.mlp.w2" => "ffn_down_exps",
                other => anyhow::bail!("unmapped NomicBERT layer tensor `{other}`"),
            },
            BertFamily::JinaBertV2 => match tail {
                "layer_norm_1" => "attn_norm_2",
                "layer_norm_2" | "mlp.layernorm" | "output.LayerNorm" => "layer_output_norm",
                "attention.self.query" => "attn_q",
                "attention.self.key" => "attn_k",
                "attention.self.value" => "attn_v",
                "attention.self.layer_norm_q" => "attn_q_norm",
                "attention.self.layer_norm_k" => "attn_k_norm",
                "attention.output.dense" => "attn_output",
                "attention.output.LayerNorm" => "attn_output_norm",
                "mlp.gated_layers" | "mlp.up_gated_layer" | "intermediate.dense" => "ffn_up",
                "mlp.wo" | "mlp.down_layer" | "output.dense" => "ffn_down",
                other => anyhow::bail!("unmapped JinaBertV2 layer tensor `{other}`"),
            },
            BertFamily::JinaBertV3 => match tail {
                "mixer.Wqkv" | "attn.Wqkv" => "attn_qkv",
                "mixer.out_proj" | "attn.out_proj" => "attn_output",
                "norm1" => "attn_output_norm",
                "norm2" => "layer_output_norm",
                "mlp.fc1" => "ffn_up",
                "mlp.fc2" => "ffn_down",
                other => anyhow::bail!("unmapped JinaBertV3 layer tensor `{other}`"),
            },
            BertFamily::Bert
            | BertFamily::BertClassifier
            | BertFamily::DistilBert
            | BertFamily::Roberta
            | BertFamily::XlmRoberta => match tail {
                "attention.self.query" | "attention.q_lin" => "attn_q",
                "attention.self.key" | "attention.k_lin" => "attn_k",
                "attention.self.value" | "attention.v_lin" => "attn_v",
                "attention.output.dense" | "attention.out_lin" => "attn_output",
                "attention.output.LayerNorm" | "sa_layer_norm" => "attn_output_norm",
                "intermediate.dense" | "ffn.lin1" => "ffn_up",
                "output.dense" | "ffn.lin2" => "ffn_down",
                "output.LayerNorm" | "output_layer_norm" => "layer_output_norm",
                other => anyhow::bail!("unmapped BERT layer tensor `{other}`"),
            },
        };
        return Ok(format!("blk.{bid}.{role}{suffix}"));
    }

    let root = match (family, stem) {
        (BertFamily::NeoBert, "encoder") => "token_embd",
        (BertFamily::NeoBert, "layer_norm") => "enc.output_norm",
        (BertFamily::EuroBert, "embed_tokens") => "token_embd",
        (BertFamily::EuroBert, "norm") => "output_norm",
        (_, "embeddings.word_embeddings" | "embeddings.tok_embeddings" | "embed_tokens") => {
            "token_embd"
        }
        (_, "embeddings.position_embeddings") => "position_embd",
        (_, "embeddings.token_type_embeddings") => "token_types",
        (_, "embeddings.LayerNorm" | "embeddings.norm" | "emb_ln") => "token_embd_norm",
        (_, "final_norm" | "norm" | "encoder.final_layernorm") => "output_norm",
        (_, "classifier" | "classifier.dense" | "pre_classifier" | "dense" | "head.dense") => "cls",
        (_, "classifier.out_proj") => "cls.output",
        (_, "head.norm") => "cls.norm",
        other => anyhow::bail!(
            "unmapped embedding root tensor `{}` ({:?})",
            other.1,
            other.0
        ),
    };
    Ok(format!("{root}{suffix}"))
}

fn requires_f32_role(gguf_name: &str) -> bool {
    gguf_name == "position_embd.weight"
        || gguf_name == "token_types.weight"
        || gguf_name.ends_with(".ffn_gate_inp.weight")
}

#[allow(clippy::too_many_lines)]
pub(super) fn convert(
    checkpoint: &Checkpoint,
    family: BertFamily,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let mut config = checkpoint.config.clone();
    let is_moe = family == BertFamily::NomicBert && is_nomic_moe(&config);
    let nomic_unigram = if family == BertFamily::NomicBert {
        is_tokenizer_unigram(&checkpoint.dir)?
    } else {
        false
    };

    let arch = match family {
        BertFamily::Bert
        | BertFamily::BertClassifier
        | BertFamily::DistilBert
        | BertFamily::Roberta
        | BertFamily::XlmRoberta => "bert",
        BertFamily::JinaBertV3 => "jina-bert-v3",
        BertFamily::NomicBert => {
            if is_moe {
                "nomic-bert-moe"
            } else {
                "nomic-bert"
            }
        }
        BertFamily::JinaBertV2 => "jina-bert-v2",
        BertFamily::ModernBert => "modern-bert",
        BertFamily::NeoBert => "neo-bert",
        BertFamily::EuroBert => "eurobert",
    };

    let defaults = match family {
        BertFamily::Bert | BertFamily::BertClassifier => BERT_DEFAULTS,
        BertFamily::DistilBert => DISTILBERT_DEFAULTS,
        BertFamily::Roberta => ROBERTA_DEFAULTS,
        BertFamily::XlmRoberta | BertFamily::JinaBertV3 => XLM_ROBERTA_DEFAULTS,
        BertFamily::ModernBert => MODERNBERT_DEFAULTS,
        BertFamily::EuroBert => EUROBERT_DEFAULTS,
        BertFamily::NomicBert | BertFamily::JinaBertV2 | BertFamily::NeoBert => &[],
    };

    // Position offset trimming for RoBERTa, XLM-R, Jina v3, and Unigram NomicBERT.
    let uses_pos_offset = matches!(
        family,
        BertFamily::Roberta | BertFamily::XlmRoberta | BertFamily::JinaBertV3
    ) || nomic_unigram;
    let position_offset = if uses_pos_offset {
        let hp_tmp = Hparams::new(config.clone(), defaults);
        hp_tmp.find_count(&["pad_token_id"])?.map(|pad| 1 + pad)
    } else {
        None
    };
    if let Some(offset) = position_offset {
        let hp_tmp = Hparams::new(config.clone(), defaults);
        if let Some(max_pos) = hp_tmp.find_count(&["max_position_embeddings"])?
            && let Json::Object(map) = &mut config
        {
            map.insert(
                "max_position_embeddings".to_string(),
                Json::from(max_pos.saturating_sub(offset)),
            );
        }
    }

    // NomicBERT trained-length override (`NomicBertModel.__init__`).
    if family == BertFamily::NomicBert {
        let npos = config
            .get("n_positions")
            .and_then(count)
            .context("NomicBertModel config has no `n_positions`")?;
        let mtp = config
            .get("max_trained_positions")
            .and_then(count)
            .unwrap_or(2048);
        let adjusted = match (npos, mtp) {
            (8192, 2048) => 2048usize,
            (2048, 2048) => 512usize,
            _ => anyhow::bail!(
                "unrecognized NomicBERT parameters: n_positions={npos}, max_trained_positions={mtp}"
            ),
        };
        if let Json::Object(map) = &mut config {
            map.insert("n_positions".to_string(), Json::from(adjusted));
        }
    }

    let mut hp = Hparams::new(config, defaults);

    if family == BertFamily::ModernBert {
        hp.set_if_missing("hidden_activation", Json::from("gelu"));
        hp.set_if_missing("classifier_pooling", Json::from("cls"));
        hp.set_if_missing("classifier_activation", Json::from("gelu"));
    }

    // Pre-scan filtered tensors so `BertForSequenceClassification` detects `classifier.dense.weight`.
    let cls_out_labels = if family == BertFamily::EuroBert {
        None
    } else {
        parse_cls_labels(&checkpoint.config, family)
    };
    if family == BertFamily::BertClassifier
        && checkpoint
            .order
            .iter()
            .any(|raw| filter_name(raw, family).as_deref() == Some("classifier.dense.weight"))
    {
        hp.set_if_missing("classifier_activation", Json::from("tanh"));
    }

    let block_count = hp
        .find_count(&["n_layers", "num_hidden_layers", "n_layer", "num_layers"])?
        .context("config has no layer count")?;

    let mut w = MetadataWriter::default();
    let key = |name: &str| format!("{arch}.{name}");

    if family == BertFamily::DistilBert {
        // `DistilBertModel.set_gguf_parameters` writes layer_norm_eps before `super().set_gguf_parameters()`.
        w.string("general.architecture", arch);
        w.string("general.type", "model");
        write_sampling_metadata(&checkpoint.dir, &mut w);
        w.f32(
            key("attention.layer_norm_epsilon"),
            DISTILBERT_LAYER_NORM_EPS,
        );
    }

    write_text_metadata(arch, &checkpoint.dir, &hp, block_count, outtype, &mut w)?;

    if family == BertFamily::EuroBert {
        w.bool(key("attention.causal"), false);
        w.string(key("rope.scaling.type"), "none");
        write_pooling_metadata(&checkpoint.dir, arch, &hp, &mut w)?;
    } else {
        w.bool(key("attention.causal"), false);
        write_pooling_metadata(&checkpoint.dir, arch, &hp, &mut w)?;
        if let Some(labels) = &cls_out_labels {
            w.string_array(key("classifier.output_labels"), labels);
        }
    }

    if family == BertFamily::NomicBert && is_moe {
        w.u32(key("moe_every_n_layers"), hp.count("moe_every_n_layers")?)?;
        w.u32(key("expert_used_count"), hp.count("moe_top_k")?)?;
    }

    if family == BertFamily::ModernBert {
        w.u32(
            key("attention.sliding_window"),
            hp.count("local_attention")?,
        )?;
        if let Some(every) = hp.find_count(&["global_attn_every_n_layers"])? {
            w.u32(key("attention.sliding_window_pattern"), every)?;
        }
        w.string(key("rope.scaling.type"), "none");
        w.u32(key("vocab_size"), hp.count("vocab_size")?)?;
        if let Some(act) = hp
            .get("hidden_activation")
            .and_then(|v| v.as_str().map(str::to_string))
        {
            w.string(key("hidden_activation"), act);
        }
    }

    if family == BertFamily::NeoBert {
        let intermediate = hp.count("intermediate_size")?;
        w.u32(key("feed_forward_length"), (2 * intermediate) / 3)?;
        w.f32(key("rope.freq_base"), NEOBERT_ROPE_FREQ_BASE);
        w.string(key("rope.scaling.type"), "none");
        let rms_eps = hp.float(&["norm_eps"]).unwrap_or(NEOBERT_DEFAULT_NORM_EPS);
        w.f32(key("attention.layer_norm_rms_epsilon"), rms_eps);
        w.u32(key("pooling_type"), POOLING_CLS)?;
    }

    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;

    // Vocabulary
    let vocab_size = hp.find_count(&["vocab_size"])?;
    let type_vocab_size = hp.find_count(&["type_vocab_size"])?.unwrap_or(1);
    let pre = options.tokenizer_pre.as_deref();
    match family {
        BertFamily::Bert
        | BertFamily::BertClassifier
        | BertFamily::DistilBert
        | BertFamily::NeoBert => {
            vocab::write_wordpiece_vocab(
                &checkpoint.dir,
                vocab_size,
                type_vocab_size,
                pre,
                &mut w,
            )?;
        }
        BertFamily::Roberta => {
            if checkpoint.dir.join("tokenizer.json").is_file() {
                vocab::write_bpe_vocab_opt(&checkpoint.dir, vocab_size, 1, pre, &mut w)?;
                w.u32("tokenizer.ggml.token_type_count", type_vocab_size)?;
            } else {
                vocab::write_wordpiece_vocab(
                    &checkpoint.dir,
                    vocab_size,
                    type_vocab_size,
                    pre,
                    &mut w,
                )?;
            }
        }
        BertFamily::XlmRoberta | BertFamily::JinaBertV3 => {
            vocab::write_xlmroberta_vocab(
                &checkpoint.dir,
                vocab_size,
                type_vocab_size,
                false,
                &mut w,
            )?;
        }
        BertFamily::NomicBert => {
            if nomic_unigram {
                vocab::write_xlmroberta_vocab(
                    &checkpoint.dir,
                    vocab_size,
                    type_vocab_size,
                    is_moe,
                    &mut w,
                )?;
            } else {
                vocab::write_wordpiece_vocab(
                    &checkpoint.dir,
                    vocab_size,
                    type_vocab_size,
                    pre,
                    &mut w,
                )?;
            }
        }
        BertFamily::JinaBertV2 => {
            let tok_cfg_path = checkpoint.dir.join("tokenizer_config.json");
            let tok_class = std::fs::read_to_string(&tok_cfg_path)
                .ok()
                .and_then(|t| serde_json::from_str::<Json>(&t).ok())
                .and_then(|j| j.get("tokenizer_class")?.as_str().map(str::to_string))
                .unwrap_or_else(|| "BertTokenizer".to_string());
            match tok_class.as_str() {
                "BertTokenizer" => {
                    vocab::write_wordpiece_vocab(
                        &checkpoint.dir,
                        vocab_size,
                        type_vocab_size,
                        pre,
                        &mut w,
                    )?;
                }
                "RobertaTokenizer" => {
                    let pre_tok_type =
                        std::fs::read_to_string(checkpoint.dir.join("tokenizer.json"))
                            .ok()
                            .and_then(|t| serde_json::from_str::<Json>(&t).ok())
                            .and_then(|j| {
                                j.get("pre_tokenizer")?
                                    .get("type")?
                                    .as_str()
                                    .map(str::to_string)
                            });
                    if pre_tok_type.as_deref() == Some("Whitespace") {
                        vocab::write_whitespace_vocab(&checkpoint.dir, vocab_size, &mut w)?;
                    } else {
                        vocab::write_bpe_vocab_opt(&checkpoint.dir, vocab_size, 1, pre, &mut w)?;
                    }
                    w.u32("tokenizer.ggml.token_type_count", 2)?;
                }
                other => {
                    anyhow::bail!("unsupported tokenizer_class `{other}` for JinaBertModel")
                }
            }
        }
        BertFamily::ModernBert => {
            vocab::write_modernbert_vocab(&checkpoint.dir, vocab_size, pre, &mut w)?;
        }
        BertFamily::EuroBert => {
            w.bool("tokenizer.ggml.add_bos_token", false);
            vocab::write_bpe_vocab_opt(&checkpoint.dir, vocab_size, 1, pre, &mut w)?;
        }
    }

    // Tensors
    let mut tensors = Vec::new();
    for raw_name in &checkpoint.order {
        let Some(mut name) = filter_name(raw_name, family) else {
            continue;
        };
        // JinaBertV3 task LoRAs are written to separate adapter GGUFs, not the base model GGUF.
        if family == BertFamily::JinaBertV3
            && (name.ends_with(".0.lora_A") || name.ends_with(".0.lora_B"))
        {
            continue;
        }
        if cls_out_labels.is_some() {
            if name == "classifier.weight" {
                name = "classifier.out_proj.weight".to_string();
            } else if name == "classifier.bias" {
                name = "classifier.out_proj.bias".to_string();
            }
        }

        let src_shape = checkpoint.shape(raw_name)?.to_vec();

        if family == BertFamily::NomicBert && name.contains("mlp.experts.mlp.w1") {
            let n_experts = hp
                .find_count(&["num_local_experts", "num_experts"])?
                .context("NomicBERT MoE missing expert count")?;
            let n_inner = hp.count("n_inner")?;
            let n_embd = hp.count("n_embd")?;
            let gguf_name = map_tensor_name(&format!("{name}.weight"), family)?;
            tensors.push(Emitted {
                role_f32: requires_f32_role(&gguf_name),
                name: gguf_name,
                parts: vec![Part::plain(raw_name)],
                concat_axis1: false,
                op: ValueOp::None,
                shape: vec![n_experts, n_inner, n_embd],
            });
            continue;
        }
        if family == BertFamily::NomicBert && name.contains("mlp.experts.mlp.w2") {
            let n_experts = hp
                .find_count(&["num_local_experts", "num_experts"])?
                .context("NomicBERT MoE missing expert count")?;
            let n_inner = hp.count("n_inner")?;
            let n_embd = hp.count("n_embd")?;
            let gguf_name = map_tensor_name(&format!("{name}.weight"), family)?;
            tensors.push(Emitted {
                role_f32: requires_f32_role(&gguf_name),
                name: gguf_name,
                parts: vec![Part::with_op(
                    raw_name,
                    PartOp::ReshapeAndTransposeLast2 {
                        shape: [n_experts, n_inner, n_embd],
                    },
                )],
                concat_axis1: false,
                op: ValueOp::None,
                shape: vec![n_experts, n_embd, n_inner],
            });
            continue;
        }

        let gguf_name = map_tensor_name(&name, family)?;
        let (part, out_shape) = if name == "embeddings.position_embeddings.weight"
            && let Some(offset) = position_offset
            && src_shape.len() == 2
        {
            let new_rows = src_shape[0].saturating_sub(offset);
            (
                Part::with_op(
                    raw_name,
                    PartOp::SliceAxis0 {
                        start: offset,
                        len: new_rows,
                    },
                ),
                vec![new_rows, src_shape[1]],
            )
        } else {
            (Part::plain(raw_name), src_shape)
        };

        tensors.push(Emitted {
            role_f32: requires_f32_role(&gguf_name),
            name: gguf_name,
            parts: vec![part],
            concat_axis1: false,
            op: ValueOp::None,
            shape: out_shape,
        });
    }

    Ok(Converted {
        metadata: w.into_entries(),
        tensors,
    })
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use inference_quant::requantize::RequantizeSource;
    use inference_tensor::quantized::gguf_file::Value;

    use crate::embedding_gguf::{DecoderEmbeddingGguf, EmbeddingGgufArchitecture};
    use crate::hf_convert::{ConvertOptions, FloatType, HfGgufSource};

    fn write_safetensors(path: &Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, values) in tensors {
            let start = data.len();
            for &v in values {
                data.extend_from_slice(&v.to_le_bytes());
            }
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, data.len()],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&header).unwrap();
        let mut file = Vec::new();
        file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file.extend_from_slice(&header_bytes);
        file.extend_from_slice(&data);
        std::fs::write(path, file).unwrap();
    }

    fn write_minimal_wordpiece(dir: &Path) {
        std::fs::write(
            dir.join("vocab.txt"),
            "[PAD]\n[UNK]\n[CLS]\n[SEP]\nhello\n##s\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::json!({
                "tokenizer_class": "BertTokenizer",
                "pad_token": "[PAD]",
                "unk_token": "[UNK]",
                "cls_token": "[CLS]",
                "sep_token": "[SEP]",
            })
            .to_string(),
        )
        .unwrap();
    }

    fn write_minimal_bpe(dir: &Path) {
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::json!({
                "version": "1.0",
                "model": {
                    "type": "BPE",
                    "vocab": {"<s>": 0, "<pad>": 1, "</s>": 2, "a": 3, "b": 4, "c": 5},
                    "merges": []
                },
                "added_tokens": [
                    {"id": 0, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 1, "content": "<pad>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                    {"id": 2, "content": "</s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
                ]
            })
            .to_string(),
        )
        .unwrap();
    }

    #[test]
    fn roberta_trims_position_embeddings_and_keeps_f32_roles() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_bpe(dir.path());
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({
                "architectures": ["RobertaModel"],
                "model_type": "roberta",
                "vocab_size": 6,
                "hidden_size": 4,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "intermediate_size": 8,
                "max_position_embeddings": 6,
                "type_vocab_size": 1,
                "pad_token_id": 1,
                "layer_norm_eps": 1e-5,
            })
            .to_string(),
        )
        .unwrap();
        // Rows 0..6: each row filled with its row index; pad_token_id=1 => offset 2 => rows [2,3,4,5].
        let pos: Vec<f32> = (0..6).flat_map(|r| [r as f32; 4]).collect();
        write_safetensors(
            &dir.path().join("model.safetensors"),
            &[
                (
                    "roberta.embeddings.word_embeddings.weight",
                    vec![6, 4],
                    vec![0.0; 24],
                ),
                (
                    "roberta.embeddings.position_embeddings.weight",
                    vec![6, 4],
                    pos,
                ),
                (
                    "roberta.embeddings.token_type_embeddings.weight",
                    vec![1, 4],
                    vec![0.0; 4],
                ),
                ("roberta.embeddings.LayerNorm.weight", vec![4], vec![1.0; 4]),
                ("roberta.embeddings.LayerNorm.bias", vec![4], vec![0.0; 4]),
                (
                    "roberta.encoder.layer.0.attention.self.query.weight",
                    vec![4, 4],
                    vec![0.0; 16],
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
        assert_eq!(
            EmbeddingGgufArchitecture::from_architecture("bert"),
            Some(EmbeddingGgufArchitecture::Bert)
        );
        assert!(matches!(
            source.header().metadata.get("bert.context_length"),
            Some(Value::U32(4))
        ));
        // position_embd and token_types stay F32 even when outtype is F16.
        assert_eq!(
            source.header().tensor_infos["position_embd.weight"].ggml_dtype,
            0
        );
        assert_eq!(
            source.header().tensor_infos["token_types.weight"].ggml_dtype,
            0
        );
        assert_eq!(
            source.header().tensor_infos["position_embd.weight"].shape,
            vec![4, 4].into()
        );
        let mut raw = vec![0u8; 4 * 4 * 4];
        source.read("position_embd.weight", 0, &mut raw).unwrap();
        let vals: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(&vals[0..4], &[2.0; 4]);
        assert_eq!(&vals[12..16], &[5.0; 4]);
    }

    #[test]
    fn nomic_bert_moe_reshapes_w1_and_transposes_w2_experts() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_wordpiece(dir.path());
        std::fs::write(
            dir.path().join("tokenizer.json"),
            serde_json::json!({
                "version": "1.0",
                "model": {
                    "type": "WordPiece",
                    "unk_token": "[UNK]",
                    "continuing_subword_prefix": "##",
                    "max_input_chars_per_word": 100,
                    "vocab": {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "hello": 4, "##s": 5}
                }
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({
                "architectures": ["NomicBertModel"],
                "model_type": "nomic_bert_moe",
                "vocab_size": 6,
                "n_embd": 2,
                "n_layer": 1,
                "n_head": 1,
                "n_inner": 3,
                "n_positions": 2048,
                "max_trained_positions": 2048,
                "type_vocab_size": 1,
                "layer_norm_epsilon": 1e-5,
                "rotary_emb_base": 10000.0,
                "moe_every_n_layers": 1,
                "num_experts": 2,
                "moe_top_k": 1,
            })
            .to_string(),
        )
        .unwrap();
        // w2 source shape: [E * n_inner, n_embd] = [6, 2], values 0..12
        // Expert 0 ([3,2]): [[0,1],[2,3],[4,5]] -> transposed ([2,3]): [[0,2,4],[1,3,5]]
        let w2: Vec<f32> = (0..12).map(|i| i as f32).collect();
        write_safetensors(
            &dir.path().join("model.safetensors"),
            &[
                (
                    "embeddings.word_embeddings.weight",
                    vec![6, 2],
                    vec![0.0; 12],
                ),
                (
                    "encoder.layers.0.mlp.router.layer.weight",
                    vec![2, 2],
                    vec![0.0; 4],
                ),
                (
                    "encoder.layers.0.mlp.experts.mlp.w1",
                    vec![6, 2],
                    w2.clone(),
                ),
                ("encoder.layers.0.mlp.experts.mlp.w2", vec![6, 2], w2),
                (
                    "encoder.layers.0.mlp.experts.bias",
                    vec![2, 2],
                    vec![0.0; 4],
                ),
            ],
        );
        let source = HfGgufSource::open(
            dir.path(),
            &ConvertOptions {
                outtype: Some(FloatType::F32),
                tokenizer_pre: Some("bert-bge".to_string()),
            },
        )
        .unwrap();
        assert!(matches!(
            source.header().metadata.get("general.architecture"),
            Some(Value::String(s)) if s == "nomic-bert-moe"
        ));
        assert!(matches!(
            source
                .header()
                .metadata
                .get("nomic-bert-moe.context_length"),
            Some(Value::U32(512))
        ));
        assert_eq!(
            source.header().tensor_infos["blk.0.ffn_up_exps.weight"].shape,
            vec![2, 3, 2].into()
        );
        assert_eq!(
            source.header().tensor_infos["blk.0.ffn_down_exps.weight"].shape,
            vec![2, 2, 3].into()
        );
        let mut raw = vec![0u8; 12 * 4];
        source
            .read("blk.0.ffn_down_exps.weight", 0, &mut raw)
            .unwrap();
        let vals: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        assert_eq!(
            vals,
            vec![0.0, 2.0, 4.0, 1.0, 3.0, 5.0, 6.0, 8.0, 10.0, 7.0, 9.0, 11.0]
        );
    }

    #[test]
    fn neobert_and_eurobert_emit_expected_arch_and_tensor_names() {
        let dir = tempfile::tempdir().unwrap();
        write_minimal_wordpiece(dir.path());
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({
                "architectures": ["NeoBERT"],
                "model_type": "neobert",
                "vocab_size": 6,
                "hidden_size": 4,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "intermediate_size": 9,
                "max_length": 128,
                "norm_eps": 1e-6,
            })
            .to_string(),
        )
        .unwrap();
        write_safetensors(
            &dir.path().join("model.safetensors"),
            &[
                ("model.encoder.weight", vec![6, 4], vec![0.0; 24]),
                ("model.layer_norm.weight", vec![4], vec![1.0; 4]),
                ("decoder.weight", vec![6, 4], vec![0.0; 24]),
                (
                    "model.transformer_encoder.0.qkv.weight",
                    vec![12, 4],
                    vec![0.0; 48],
                ),
            ],
        );
        let source = HfGgufSource::open(
            dir.path(),
            &ConvertOptions {
                outtype: Some(FloatType::F32),
                tokenizer_pre: Some("bert-bge".to_string()),
            },
        )
        .unwrap();
        assert!(matches!(
            source.header().metadata.get("neo-bert.feed_forward_length"),
            Some(Value::U32(6))
        ));
        assert!(matches!(
            source.header().metadata.get("neo-bert.pooling_type"),
            Some(Value::U32(2))
        ));
        assert!(
            source
                .header()
                .tensor_infos
                .contains_key("enc.output_norm.weight")
        );
        assert!(!source.header().tensor_infos.contains_key("output.weight"));

        // EuroBERT is recognized by DecoderEmbeddingGguf.
        let dir2 = tempfile::tempdir().unwrap();
        write_minimal_bpe(dir2.path());
        std::fs::write(
            dir2.path().join("config.json"),
            serde_json::json!({
                "architectures": ["EuroBertModel"],
                "model_type": "eurobert",
                "vocab_size": 6,
                "hidden_size": 4,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "intermediate_size": 8,
                "max_position_embeddings": 128,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
            })
            .to_string(),
        )
        .unwrap();
        write_safetensors(
            &dir2.path().join("model.safetensors"),
            &[
                ("model.embed_tokens.weight", vec![6, 4], vec![0.0; 24]),
                ("model.norm.weight", vec![4], vec![1.0; 4]),
            ],
        );
        let source2 = HfGgufSource::open(
            dir2.path(),
            &ConvertOptions {
                outtype: Some(FloatType::F32),
                tokenizer_pre: Some("default".to_string()),
            },
        )
        .unwrap();
        assert_eq!(
            DecoderEmbeddingGguf::from_metadata(&source2.header().metadata),
            Some(DecoderEmbeddingGguf::EuroBert)
        );
    }
}

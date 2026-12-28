//! Drafter configs of other layouts as the one [`super::DFlashConfig`] reads.

use serde_json::Value;

const SPARK_ARCHITECTURE: &str = "SparkX25DSparkDraftModel";
const MINIMAX_DSPARK_ARCHITECTURE: &str = "DSparkMiniMaxDraftModel";
// Spark's keys, and the common ones they stand for
const SPARK_KEYS: [(&str, &str); 3] = [
    ("dspark_block_size", "block_size"),
    ("dspark_sliding_window", "sliding_window"),
    ("draft_layer_types", "layer_types"),
];
// keys the common layout nests under `dflash_config`
const NESTED_PREFIXES: [&str; 3] = ["lilicorr_", "conv_", "selector_"];
// the speculators library numbers a tap by the layer after it
const SPECULATORS_TAP_OFFSET: u64 = 1;

/// `config` in the common layout, or None when it already is.
pub(super) fn drafter_config(config: &Value) -> Option<Value> {
    if let Some(layers) = config.get("transformer_layer_config") {
        return speculators(config, layers);
    }
    let architecture = config["architectures"][0].as_str()?;
    match architecture {
        SPARK_ARCHITECTURE => Some(spark(config)),
        MINIMAX_DSPARK_ARCHITECTURE => Some(minimax_dspark(config)),
        _ => None,
    }
}

/// A speculators-format DFlash or DSpark config: the backbone's keys nested, the taps counted from 1, and drafting
/// from the anchor off unless it says so.
fn speculators(config: &Value, layers: &Value) -> Option<Value> {
    let taps = config
        .get("aux_hidden_state_layer_ids")?
        .as_array()?
        .iter()
        .map(|id| id.as_u64()?.checked_sub(SPECULATORS_TAP_OFFSET))
        .collect::<Option<Vec<_>>>()?;
    let mut flat = config.clone();
    for (key, value) in layers.as_object()? {
        if key != "architectures" {
            flat[key] = value.clone();
        }
    }
    flat["target_layer_ids"] = taps.into();
    if flat["sample_from_anchor"].is_null() {
        flat["sample_from_anchor"] = false.into();
    }
    let mut nested = serde_json::Map::new();
    for (key, value) in config.as_object()? {
        if NESTED_PREFIXES.iter().any(|prefix| key.starts_with(prefix)) {
            nested.insert(key.clone(), value.clone());
        }
    }
    if flat["markov_rank"].is_null() {
        // DSpark's layers keep their types' own causality
        let non_causal = config["sliding_window_non_causal"]
            .as_bool()
            .unwrap_or(true);
        nested.insert("causal".to_string(), (!non_causal).into());
    }
    flat["dflash_config"] = nested.into();
    Some(flat)
}

/// Spark's: every draft row sees the window before the block and the whole block.
fn spark(config: &Value) -> Value {
    let mut common = config.clone();
    for (theirs, ours) in SPARK_KEYS {
        if let Some(value) = config.get(theirs) {
            common[ours] = value.clone();
        }
    }
    common["is_causal"] = false.into();
    common["window_before_block"] = true.into();
    common
}

/// MiniMax M3.1's DSpark drafter: dense FFN width in `dspark_ffn_hidden_size`, Gemma-style (1 + w) RMSNorm.
fn minimax_dspark(config: &Value) -> Value {
    let mut common = config.clone();
    if let Some(ffn) = config.get("dspark_ffn_hidden_size") {
        common["intermediate_size"] = ffn.clone();
    }
    common["rms_norm_unit_offset"] = true.into();
    common
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::drafter_config;
    use crate::dflash::DFlashConfig;

    fn read(config: &serde_json::Value) -> DFlashConfig {
        serde_json::from_value(drafter_config(config).expect("another layout")).expect("a config")
    }

    #[test]
    fn a_speculators_config_reads_as_the_common_one() {
        let config = json!({
            "architectures": ["Qwen3DSparkModel"],
            "aux_hidden_state_layer_ids": [2, 10, 20],
            "block_size": 8,
            "draft_vocab_size": 32000,
            "markov_head_type": "vanilla",
            "markov_rank": 256,
            "mask_token_id": 7,
            "sample_from_anchor": true,
            "sliding_window_non_causal": false,
            "transformer_layer_config": {
                "hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 1, "head_dim": 256,
                "num_attention_heads": 16, "num_key_value_heads": 2, "rms_norm_eps": 1e-6,
                "layer_types": ["sliding_attention"], "sliding_window": 2048, "vocab_size": 248320,
                "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"}
            }
        });
        let cfg = read(&config);
        assert_eq!(cfg.target_layer_ids().unwrap(), [1, 9, 19]);
        assert_eq!(cfg.reduced_vocab().unwrap(), Some(32000));
        assert_eq!(cfg.layer_attention(0), (true, Some(2048)));
        assert_eq!(cfg.max_drafts(), 8);

        // without a Markov head the window looks ahead, and the anchor does not draft, unless the config says so
        let mut dflash = config;
        dflash["architectures"] = json!(["LiLiCorrDraftModel"]);
        dflash["lilicorr_candidate_topk"] = 8.into();
        let keys = dflash.as_object_mut().unwrap();
        for key in [
            "markov_rank",
            "markov_head_type",
            "sliding_window_non_causal",
            "sample_from_anchor",
        ] {
            keys.remove(key);
        }
        let cfg = read(&dflash);
        assert_eq!(cfg.layer_attention(0), (false, Some(2048)));
        assert_eq!(cfg.max_drafts(), 7);
        assert_eq!(cfg.dflash_config.lilicorr_candidate_topk, Some(8));
    }

    #[test]
    fn a_spark_block_sees_the_window_before_it() {
        let cfg = read(&json!({
            "architectures": ["SparkX25DSparkDraftModel"],
            "draft_layer_types": ["sliding_attention"], "dspark_block_size": 7, "dspark_sliding_window": 512,
            "hidden_act": "gelu", "hidden_size": 2560, "intermediate_size": 10240, "markov_rank": 256,
            "mask_token_id": 2, "num_attention_heads": 16, "num_hidden_layers": 1, "num_key_value_heads": 4,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "sliding_window": 1024, "target_layer_ids": [2],
            "vocab_size": 131072
        }));
        assert_eq!(cfg.layer_attention(0), (false, Some(512)));
        assert_eq!(cfg.window_before_block, Some(true));
        assert_eq!(cfg.max_drafts(), 7);
    }

    #[test]
    fn minimax_m31_dspark_config_reads_ffn_and_unit_norm_offset() {
        let cfg = read(&json!({
            "architectures": ["DSparkMiniMaxDraftModel"],
            "block_size": 8,
            "dspark_ffn_hidden_size": 4096,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "layer_types": ["sliding_attention", "full_attention"],
            "markov_rank": 256,
            "mask_token_id": 2,
            "num_attention_heads": 16,
            "num_hidden_layers": 2,
            "num_key_value_heads": 4,
            "rms_norm_eps": 1e-6,
            "rope_theta": 5000000.0,
            "sliding_window": 1024,
            "target_layer_ids": [1, 10, 20],
            "vocab_size": 131072
        }));
        assert_eq!(cfg.intermediate_size, 4096);
        assert!(cfg.rms_norm_unit_offset);
        assert!(cfg.is_dflash());
    }
}

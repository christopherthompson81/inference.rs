//! Pins each loader's device-map layer sizes and KV planning metadata; a value that moves is a drift to verify.

use serde_json::{Value, json};

use inference_nn::testing::{LoaderSizing, loader_sizing};

use super::*;

const HIDDEN: usize = 64;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 32;
const INTERMEDIATE: usize = 96;
const LAYERS: usize = 3;
const PACK: inference_quant::PackFactor = inference_quant::PackFactor::new(2, 1);

fn sizing(loader: &dyn DeviceMappedModelLoader, config: &Value) -> LoaderSizing {
    loader_sizing(loader, config, PACK)
}

fn decoder_text() -> Value {
    json!({
        "hidden_act": "silu",
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "vocab_size": 128,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 256,
        "rope_scaling": null,
        "quantization_config": null,
        "tie_word_embeddings": false,
    })
}

#[test]
fn glm4_sizing() {
    let mut config = decoder_text();
    config["sliding_window"] = json!(null);
    config["partial_rotary_factor"] = json!(0.5);
    config["head_dim"] = json!(HEAD_DIM);
    config["attention_bias"] = json!(true);
    assert_eq!(
        sizing(&GLM4Loader, &config),
        // KV metadata reports the config head_dim the model builds with; master reported hidden_size / heads (16)
        ((174080, 88064), (2, 32, 32), (256, 3, 64, 4))
    );
    config["attention_bias"] = json!(null);
    assert_eq!(
        sizing(&GLM4Loader, &config),
        // q/k/v biases only when attention_bias is set, as the model loads them; master always counted them (174080)
        ((173056, 87040), (2, 32, 32), (256, 3, 64, 4))
    );
}

#[test]
fn dots3_note_names_its_longest_image() {
    let config = include_str!("../dots3_note/published_config.json");
    let longest = |preprocessor: &str, max_edge| {
        let preprocessor = serde_json::from_str(preprocessor).unwrap();
        Dots3NoteMmLoader
            .longest_media_tokens(config, &preprocessor, max_edge)
            .unwrap()
    };
    assert_eq!(longest("{}", None), Some(1296));
    let published = r#"{"vision_config": {"max_pixels": 1016064}}"#;
    assert_eq!(longest(published, None), Some(1296));
    let halved = r#"{"vision_config": {"max_pixels": 508032}}"#;
    assert_eq!(longest(halved, None), Some(648));
    assert_eq!(longest(published, Some(448)), Some(256));
}

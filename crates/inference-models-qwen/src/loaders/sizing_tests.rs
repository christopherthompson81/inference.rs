//! Pins each loader's device-map layer sizes and KV planning metadata; a value that moves is a drift to verify.

use serde_json::{Value, json};

use image::{DynamicImage, RgbImage};
use inference_nn::{
    media_inputs::image_processor::ImagePreProcessor,
    testing::{LoaderSizing, loader_sizing},
    vision::omni::inputs::OmniPixels,
};
use inference_tensor::Device;

use super::*;

const HIDDEN: usize = 64;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
// differs from HIDDEN / HEADS, so a loader that derives the head dim instead of reading it shows
const HEAD_DIM: usize = 32;
const INTERMEDIATE: usize = 96;
const LAYERS: usize = 3;
const PACK: inference_quant::PackFactor = inference_quant::PackFactor::new(2, 1);

fn sizing(loader: &dyn DeviceMappedModelLoader, config: &Value) -> LoaderSizing {
    loader_sizing(loader, config, PACK)
}

fn qwen2_text() -> Value {
    json!({
        "vocab_size": 128,
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "max_position_embeddings": 256,
        "sliding_window": null,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "quantization_config": null,
        "tie_word_embeddings": false,
    })
}

fn qwen3_text() -> Value {
    let mut config = qwen2_text();
    config["head_dim"] = json!(HEAD_DIM);
    config["max_window_layers"] = json!(LAYERS);
    config["use_sliding_window"] = json!(false);
    config
}

fn qwen_vl(vision_config: Value) -> Value {
    let mut config = qwen2_text();
    config["vision_config"] = vision_config;
    config["rope_scaling"] = json!({ "mrope_section": [2, 3, 3] });
    config["image_token_id"] = json!(100);
    config["video_token_id"] = json!(101);
    config
}

#[test]
fn qwen2_sizing() {
    assert_eq!(
        sizing(&Qwen2Loader, &qwen2_text()),
        ((123904, 62464), (2, 16, 16), (256, 3, 64, 4))
    );
}

#[test]
fn qwen3_sizing() {
    assert_eq!(
        sizing(&Qwen3Loader, &qwen3_text()),
        // q/k/v are built without bias and KV is planned with the config head_dim; master: ((173824, 87808), 16)
        ((172800, 86784), (2, 32, 32), (256, 3, 64, 4))
    );
}

#[test]
fn qwen3_embedding_sizing() {
    assert_eq!(
        sizing(&Qwen3EmbeddingLoader, &qwen3_text()),
        // q/k/v are built without bias and KV is planned with the config head_dim; master: ((173824, 87808), 16)
        ((172800, 86784), (2, 32, 32), (256, 3, 64, 4))
    );
}

#[test]
fn qwen2vl_sizing() {
    let config = qwen_vl(json!({
        "depth": 2,
        "embed_dim": 32,
        "hidden_size": HIDDEN,
        "mlp_ratio": 2.0,
        "num_heads": 2,
        "patch_size": 14,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    }));
    assert_eq!(
        sizing(&Qwen2VLLoader, &config),
        ((123904, 62464), (2, 16, 16), (256, 3, 64, 4))
    );
}

#[test]
fn qwen2_5vl_sizing() {
    let config = qwen_vl(json!({ "depth": 2, "hidden_size": 32, "out_hidden_size": HIDDEN }));
    assert_eq!(
        sizing(&Qwen2_5VLLoader, &config),
        ((123904, 62464), (2, 16, 16), (256, 3, 64, 4))
    );
}

#[test]
fn qwen3vl_sizing() {
    let mut text_config = qwen3_text();
    text_config["rope_scaling"] = json!({ "mrope_section": [8, 4, 4] });
    let config = json!({
        "text_config": text_config,
        "vision_config": { "depth": 2, "hidden_size": 32, "out_hidden_size": HIDDEN },
        "image_token_id": 100,
        "video_token_id": 101,
        "vision_start_token_id": 102,
        "vision_end_token_id": 103,
        "tie_word_embeddings": false,
        "quantization_config": null,
    });
    assert_eq!(
        sizing(&Qwen3VLLoader, &config),
        ((172800, 86784), (2, 32, 32), (256, 3, 64, 4))
    );
}

#[test]
fn mage_vl_sizes_and_quantizes_under_both_of_its_names() {
    let config = json!({
        "text_config": qwen3_text(),
        "vision_config": {
            "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 2,
            "patch_size": 16, "out_hidden_size": HIDDEN, "hidden_act": "gelu", "layer_norm_eps": 1e-6,
        },
        "image_token_id": 100,
        "video_token_id": 101,
    });
    let (sizes, kv, planning) = sizing(&MageVlLoader, &config);
    // the text model's own sizes, with the tower beside its embeddings, head and norm
    let (text_sizes, text_kv, text_planning) = sizing(&Qwen3Loader, &qwen3_text());
    assert_eq!((kv, planning), (text_kv, text_planning));
    assert_eq!(sizes, text_sizes);

    let config = config.to_string();
    let regexes = MageVlLoader.isq_layer_regexes(&config).unwrap();
    let quantized = |name: &str| regexes.iter().any(|regex| regex.is_match(name));
    for text in ["model.language_model", "model"] {
        assert!(quantized(&format!(
            "{text}.layers.1.self_attn.q_proj.weight"
        )));
        assert!(quantized(&format!("{text}.layers.1.mlp.down_proj.weight")));
    }
    assert!(quantized("lm_head.weight"));
    for tower in ["model.visual", "visual"] {
        assert!(!quantized(&format!(
            "{tower}.encoder.layers.1.mlp.fc1.weight"
        )));
    }

    // 4,000,000 pixels in tokens of 32 x 32
    let processor =
        r#"{"min_pixels": 3136, "max_pixels": 4000000, "patch_size": 16, "merge_size": 2}"#;
    let processor = PreProcessorConfig::from_processor_config_json(processor).unwrap();
    let longest = MageVlLoader.longest_media_tokens(&config, &processor, None);
    assert_eq!(longest.unwrap(), Some(3906));
}

#[test]
fn minicpm_o_sizing() {
    let mut config = qwen2_text();
    config["vision_config"] = json!({ "hidden_size": 32, "num_hidden_layers": 2 });
    config["vision_batch_size"] = json!(1);
    config["query_num"] = json!(4);
    assert_eq!(
        sizing(&MiniCpmOLoader, &config),
        // the Qwen2 LLM it builds has q/k/v biases master left out (123392, 61952)
        ((123904, 62464), (2, 16, 16), (256, 3, 64, 4))
    );
}

// a square of the most tokens, one to shrink to it, and a strip
const SIDES: [(u32, u32); 3] = [(1792, 1792), (2500, 2400), (3000, 60)];
const MAX_EDGE: u32 = 900;

/// Holds what `loader` says of the published `processor` config to the tokens `tokens` makes of images.
fn check_longest_image(
    loader: &dyn DeviceMappedModelLoader,
    config: &str,
    processor: &str,
    tokens: impl Fn(&PreProcessorConfig, Option<u32>, DynamicImage) -> usize,
) {
    let processor = PreProcessorConfig::from_processor_config_json(processor).unwrap();
    let longest = |max_edge| {
        let longest = loader.longest_media_tokens(config, &processor, max_edge);
        longest.unwrap().unwrap()
    };
    let made = |max_edge| {
        SIDES.map(|(width, height)| {
            tokens(&processor, max_edge, RgbImage::new(width, height).into())
        })
    };
    assert_eq!(longest(None), 4096);
    assert_eq!(made(None).into_iter().max(), Some(longest(None)));
    assert!(longest(Some(MAX_EDGE)) < longest(None));
    assert!(
        made(Some(MAX_EDGE))
            .into_iter()
            .all(|made| made <= longest(Some(MAX_EDGE)))
    );
}

fn merged([frames, height, width]: [u32; 3]) -> usize {
    (frames * height * width / 4) as usize
}

const MUSE_PROCESSOR: &str = r#"{
    "image_processor": {
        "do_convert_rgb": true, "do_normalize": true, "do_rescale": true, "do_resize": true,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "max_image_tokens": 4096, "merge_size": 2,
        "patch_size": 14, "resample": 1, "rescale_factor": 0.00392156862745098, "temporal_patch_size": 2
    }
}"#;

#[test]
fn muse_glimmer_names_its_longest_image() {
    use crate::muse_glimmer::inputs_processor::MuseGlimmerImageProcessor;
    use inference_nn::vision::omni::inputs::FrameReader;

    let config = json!({
        "text_config": {}, "vision_config": {"video_compression_ratio": 4}, "image_token_id": 1, "video_token_id": 2,
    });
    check_longest_image(
        &MuseGlimmerLoader,
        &config.to_string(),
        MUSE_PROCESSOR,
        |processor, max_edge, image| {
            let processor = MuseGlimmerImageProcessor::new(processor, max_edge, 4, false).unwrap();
            merged(processor.image(&image).unwrap().1)
        },
    );
}

#[test]
fn muse_spark_names_its_longest_image() {
    use crate::muse_spark::{MuseSparkConfig, inputs_processor};

    let config = json!({
        "text_config": {
            "vocab_size": 202048, "hidden_size": 8192, "intermediate_size": 16384, "num_hidden_layers": 62,
            "num_attention_heads": 128, "num_key_value_heads": 16, "head_dim": 64, "hidden_act": "silu",
            "max_position_embeddings": 1048576, "sliding_window": 2048, "rope_parameters": {"rope_theta": 500000.0},
            "num_local_experts": 256, "num_experts_per_tok": 8, "moe_hidden_size": 4096, "moe_intermediate_size": 4096,
        },
        "vision_config": {"patch_size": 14, "merge_size": 2, "patch_temporal": 2},
        "image_token_id": 200092, "video_token_id": 200091, "audio_token_id": 200038,
    })
    .to_string();
    check_longest_image(
        &MuseSparkLoader,
        &config,
        MUSE_PROCESSOR,
        |processor, max_edge, image| {
            let cfg = MuseSparkConfig::from_json(&config).unwrap();
            let processor = inputs_processor(&cfg, processor, max_edge).unwrap();
            let OmniPixels::Own(reader) = &processor.spec.pixels else {
                panic!("Muse Spark reads its own patches");
            };
            merged(reader.image(&image).unwrap().1)
        },
    );
}

#[test]
fn exaone4_5_names_its_longest_image() {
    use crate::qwen2vl::inputs_processor::Qwen2VLImageProcessor;

    let processor = r#"{
        "image_processor": {
            "do_convert_rgb": true, "do_normalize": true, "do_rescale": true, "do_resize": true,
            "image_mean": [0.48145466, 0.4578275, 0.40821073], "image_std": [0.26862954, 0.26130258, 0.27577711],
            "max_pixels": 3211264, "merge_size": 2, "min_pixels": 3136, "patch_size": 14, "resample": 3,
            "rescale_factor": 0.00392156862745098, "temporal_patch_size": 2,
            "size": {"longest_edge": 3211264, "shortest_edge": 3136}
        }
    }"#;
    check_longest_image(
        &Exaone4_5Loader,
        "{}",
        processor,
        |processor, max_edge, image| {
            let media = Qwen2VLImageProcessor::exaone4_5(max_edge)
                .preprocess(vec![image], Vec::new(), processor, &Device::Cpu, (1, 1))
                .unwrap();
            let grid = media.image_grid_thw.unwrap().to_vec2::<u32>().unwrap();
            merged(grid[0].clone().try_into().unwrap())
        },
    );
}

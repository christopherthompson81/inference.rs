//! Pins each loader's device-map layer sizes and KV planning metadata; a value that moves is a drift to verify.

use serde_json::{Value, json};

use inference_nn::paged_attention::{
    CacheMemoryReservations, MemoryGpuConfig, PagedCacheLayers, PagedCacheType, SlidingDemand,
    calculate_cache_config,
};
use inference_nn::testing::{LoaderSizing, loader_sizing};
use inference_tensor::Device;

use super::*;
use crate::gemma4::config::Gemma4BidirectionalAttention;
use crate::gemma4::inputs_processor::Gemma4ImageProcessor;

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

fn gemma_text() -> Value {
    json!({
        "attention_bias": false,
        "head_dim": HEAD_DIM,
        "hidden_activation": "gelu_pytorch_tanh",
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_attention_heads": HEADS,
        "num_hidden_layers": LAYERS,
        "num_key_value_heads": KV_HEADS,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "vocab_size": 128,
        "max_position_embeddings": 256,
        "quantization_config": null,
        "tie_word_embeddings": true,
    })
}

fn gemma2_text() -> Value {
    let mut config = gemma_text();
    config["sliding_window"] = json!(16);
    config["attn_logit_softcapping"] = json!(50.0);
    config["final_logit_softcapping"] = json!(30.0);
    config["query_pre_attn_scalar"] = json!(HEAD_DIM);
    config
}

#[test]
fn gemma_sizing() {
    let mut config = gemma_text();
    config["attention_bias"] = json!(true);
    assert_eq!(
        sizing(&GemmaLoader, &config),
        ((173824, 87808), (2, 32, 32), (256, 3, 64, 4))
    );
}

#[test]
fn gemma2_sizing() {
    assert_eq!(
        sizing(&Gemma2Loader, &gemma2_text()),
        // pre/post feedforward norms counted and KV sized with the config head_dim; master: 172544 and 16
        ((173056, 87040), (2, 32, 32), (256, 3, 64, 4))
    );
}

#[test]
fn embedding_gemma_sizing() {
    assert_eq!(
        sizing(&EmbeddingGemmaLoader, &gemma2_text()),
        // feedforward and q/k norms counted, KV sized with the config head_dim; master: 172544 and 16
        ((173312, 87296), (2, 32, 32), (256, 3, 64, 4))
    );
}

#[test]
fn gemma3_sizing() {
    assert_eq!(
        sizing(&Gemma3Loader, &gemma2_text()),
        // pre/post feedforward and q/k norms counted; master: 172544
        ((173312, 87296), (2, 32, 32), (256, 3, 64, 4))
    );
}

// Gemma 4 E2B's published config, in the parts read here, with a budget of `soft_tokens` an image
fn gemma4_e2b(soft_tokens: usize) -> String {
    json!({
        "text_config": {
            "head_dim": 256, "hidden_activation": "gelu_pytorch_tanh", "hidden_size": 1536,
            "hidden_size_per_layer_input": 256, "intermediate_size": 6144, "max_position_embeddings": 131072,
            "num_attention_heads": 8, "num_hidden_layers": 35, "num_key_value_heads": 1, "num_kv_shared_layers": 20,
            "rms_norm_eps": 1e-6, "sliding_window": GEMMA4_WINDOW, "vocab_size": 262144,
            "vocab_size_per_layer_input": 262144, "layer_types": gemma4_e2b_layer_types(),
        },
        "vision_config": {
            "default_output_length": soft_tokens, "hidden_size": 768, "intermediate_size": 3072,
            "num_attention_heads": 12, "num_hidden_layers": 16, "patch_size": 16, "pooling_kernel_size": 3,
        },
    })
    .to_string()
}

fn gemma4_e2b_layer_types() -> Vec<&'static str> {
    let types = [["sliding_attention"; 4].as_slice(), &["full_attention"]].concat();
    types.repeat(7)
}

const GEMMA4_WINDOW: usize = 512;
const BLOCK: usize = 32;

fn gemma4_pool(config: &str, sequences: usize) -> usize {
    let image = Gemma4Loader
        .longest_image_tokens(config, &PreProcessorConfig::default(), None)
        .unwrap();
    let reservations = CacheMemoryReservations {
        sliding: SlidingDemand {
            sequences: Some(sequences),
            longest_image_tokens: image,
            ..Default::default()
        },
        ..Default::default()
    };
    let cache = calculate_cache_config(
        MemoryGpuConfig::ContextSize(16384),
        reservations,
        Some(BLOCK),
        DType::BF16,
        PagedCacheType::Auto,
        &PagedCacheLayers::default(),
        &*Gemma4Loader.model_config(config).unwrap(),
        &Device::Cpu,
        &[],
        true,
        None,
        None,
        false,
    )
    .unwrap();
    cache.sliding.unwrap().blocks
}

#[test]
fn gemma4_names_its_longest_image() {
    const POOLING: usize = 3;
    for budget in [280, 560, 1120] {
        let config = gemma4_e2b(budget);
        let longest = Gemma4Loader
            .longest_image_tokens(&config, &PreProcessorConfig::default(), None)
            .unwrap();
        assert_eq!(longest, Some(budget));

        let processor = Gemma4ImageProcessor {
            patch_size: 16,
            pooling_kernel_size: POOLING,
            default_output_length: budget,
            max_patches: budget * POOLING * POOLING,
            audio_seq_length: 0,
            raw_audio_frame_size: None,
            video_max_patches: 0,
            is_unified: false,
            supports_images: true,
            supports_audio: false,
            decode_window: None,
            bidirectional_attention: Gemma4BidirectionalAttention::Causal,
            vision_attention_on_full_layers: false,
        };
        let made = [(64, 64), (3000, 2000), (2000, 3000), (20, 60000)].map(|(height, width)| {
            let (height, width) = processor.compute_resize_dims(height, width).unwrap();
            processor.output_tokens_for_size(height, width)
        });
        assert_eq!(made.into_iter().max(), longest, "{made:?}");
    }
}

#[test]
fn gemma4_sliding_pool_holds_a_raised_image_budget() {
    // the window and a 512-token chunk, a block they straddle, the null block
    const ONE: usize = (GEMMA4_WINDOW + 512) / BLOCK + 2;
    assert_eq!(gemma4_pool(&gemma4_e2b(280), 1), ONE);
    assert_eq!(
        gemma4_pool(&gemma4_e2b(1120), 1),
        (GEMMA4_WINDOW + 1120) / BLOCK + 2
    );
    assert_eq!(gemma4_pool(&gemma4_e2b(1120), 4), 4 * (ONE - 1) + 1);
}

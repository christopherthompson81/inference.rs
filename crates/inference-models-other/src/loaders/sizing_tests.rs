//! Pins each loader's device-map layer sizes and KV planning metadata; a value that moves is a drift to verify.

use serde_json::{Value, json};

use image::RgbImage;
use inference_nn::{
    media_inputs::{
        image_prompt::{ImagePrompt, PromptToken},
        preprocessor_config::PreProcessorConfig,
    },
    paged_attention::{
        CacheMemoryReservations, MemoryGpuConfig, PagedCacheLayers, PagedCacheType, SlidingDemand,
        calculate_cache_config,
    },
    testing::{LoaderSizing, loader_sizing},
};
use inference_tensor::{DType, Device};

use super::*;
use crate::{
    cohere::{inputs_processor::Cohere2ImagePrompt, vision::Cohere2VisionConfig},
    step3p5::{inputs_processor::StepImagePrompt, vision::Step3p7Config},
};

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
fn starcoder2_sizing() {
    let mut config = decoder_text();
    config["hidden_act"] = json!("gelu_pytorch_tanh");
    config["norm_epsilon"] = json!(1e-5);
    config["use_bias"] = json!(true);
    config["sliding_window"] = json!(null);
    assert_eq!(
        sizing(&Starcoder2Loader, &config),
        ((100736, 51584), (2, 16, 16), (256, 3, 64, 4))
    );
}

// gates count every input feature, as a GGUF has them, where the checkpoint keeps the first few
#[test]
fn limite_sizing() {
    let config =
        include_str!("../../../inference/tests/fixtures/published_tiny/limite/config.json");
    let config: Value = serde_json::from_str(config).unwrap();
    let whole = inference_quant::PackFactor::ONE;
    let sizes = LimiteLoader.layer_sizes_in_bytes(&config.to_string(), DType::U8, whole, None);
    assert_eq!(sizes.unwrap(), [15556; 6]);
}

#[test]
fn hunyuan_v1_dense_sizing() {
    let mut config = decoder_text();
    config["head_dim"] = json!(HEAD_DIM);
    assert_eq!(
        sizing(&HunYuanDenseV1Loader, &config),
        ((172800, 86784), (2, 32, 32), (256, 3, 64, 4))
    );
}

#[test]
fn paddleocr_vl_text_sizing() {
    let mut config: Value =
        serde_json::from_str(include_str!("../paddleocr_vl/reference_config.json")).unwrap();
    for (key, value) in decoder_text().as_object().unwrap() {
        config[key] = value.clone();
    }
    config["head_dim"] = json!(HEAD_DIM);
    config["rope_scaling"] = json!({"mrope_section": [4, 6, 6], "rope_type": "default"});
    assert_eq!(
        sizing(&PaddleOcrVlLoader, &config),
        ((172544, 86528), (2, 32, 32), (256, 3, 64, 4))
    );
}

const FIXTURES: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../inference/tests/fixtures/published_tiny"
);

// what a module loads its part of a stored tensor as
const LOADED_AS: [(&str, &str); 11] = [
    ("dense_h_to_4h.", "gate_up_proj."),
    ("dense_4h_to_h.", "down_proj."),
    (
        "multi_head_attention.query.",
        "multi_head_attention.q_proj.",
    ),
    ("multi_head_attention.key.", "multi_head_attention.k_proj."),
    (
        "multi_head_attention.value.",
        "multi_head_attention.v_proj.",
    ),
    ("attn.q.", "attn.q_proj."),
    ("attn.kv.", "attn.k_proj."),
    ("attn.attn_query.", "attn.q_proj."),
    ("attn.attn_key.", "attn.k_proj."),
    ("attn.attn_value.", "attn.v_proj."),
    ("mlp.gate_up_proj.", "mlp.gate_proj."),
];

/// What a spec says of its layers against the published names and shapes: every byte counted, MTP heads included, and every
/// projection quantized but the routers and the embeddings.
#[test]
fn decoder_specs_account_for_their_checkpoints() {
    let loaders: [(&str, &dyn NormalModelLoader); 43] = [
        ("hy3", &Hy3Loader),
        ("step3p5", &Step3p5Loader),
        ("kolibri", &AfmoeLoader),
        ("flint", &FlintLoader),
        ("mellum", &MellumLoader),
        ("aion", &AionLoader),
        ("relic", &AionLoader),
        ("gpt2", &Gpt2Loader),
        ("rugpt3xl", &Gpt2Loader),
        ("gpt_neox", &GptNeoXLoader),
        ("bloom", &BloomLoader),
        ("mpt", &MptLoader),
        ("mpt_learned", &MptLoader),
        ("refact", &RefactLoader),
        ("falcon", &FalconLoader),
        ("falcon_11b", &FalconLoader),
        ("falcon_40b", &FalconLoader),
        ("falcon_rw", &FalconLoader),
        ("starcoder", &BigCodeLoader),
        ("codeshell", &BigCodeLoader),
        ("orion", &OrionLoader),
        ("xverse", &XverseLoader),
        ("stablelm", &StableLmLoader),
        ("stablelm_12b", &StableLmLoader),
        ("chatglm", &ChatGlmLoader),
        ("chatglm4", &ChatGlmLoader),
        ("maincoder", &MaincoderLoader),
        ("maion_coder", &MaionCoderLoader),
        ("domyn_edge", &DomynEdgeLoader),
        ("minicpm5_moe", &MiniCpm5MoeLoader),
        ("grok", &GrokLoader),
        ("nemotron", &NemotronLoader),
        ("dbrx", &DbrxLoader),
        ("arctic", &ArcticLoader),
        ("talkie", &TalkieLoader),
        ("openelm", &OpenElmLoader),
        ("deci", &DeciLoader),
        ("baichuan", &BaichuanLoader),
        ("baichuan_13b", &BaichuanLoader),
        ("laguna", &AfmoeLoader),
        ("k2_horizon_mova", &K2HorizonLoader),
        ("smallthinker", &SmallThinkerLoader),
        ("spark2_5", &Spark2_5Loader),
    ];
    let mut wrong = Vec::new();
    for (name, loader) in loaders {
        let dir = std::path::Path::new(FIXTURES).join(name);
        let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
        let mut config: Value = serde_json::from_str(&config).unwrap();
        config["_inference_mtp"] = json!(true);
        let config = config.to_string();
        let file = std::fs::read(dir.join("model.safetensors")).unwrap();
        let tensors = safetensors::SafeTensors::deserialize(&file).unwrap();

        let whole = inference_quant::PackFactor::ONE;
        let layers = loader.layer_sizes_in_bytes(&config, DType::F32, whole, None);
        let ends = loader.non_mapped_size_in_bytes(&config, DType::F32, whole, None, None);
        let sized = layers.unwrap().iter().sum::<usize>() + ends.unwrap();
        let elems = |(_, tensor): (_, safetensors::tensor::TensorView<'_>)| {
            tensor.shape().iter().product::<usize>()
        };
        // OpenAI's GPT-2 stores its causal masks, and older checkpoints their rotary frequencies
        let buffer = |name: &str| name.ends_with(".attn.bias") || name.ends_with(".inv_freq");
        let weights = tensors.iter().filter(|(name, _)| !buffer(name));
        let stored = weights.map(elems).sum::<usize>() * DType::F32.size_in_bytes();
        if sized != stored {
            wrong.push(format!("{name}: {sized} bytes for {stored}"));
        }

        let quantized = loader.isq_layer_regexes(&config).unwrap();
        // a projection's bias goes with its weight
        for (tensor, view) in tensors.iter().filter(|(name, _)| !name.ends_with(".bias")) {
            let kept = [
                "embed_in",
                "in_out_embed",
                "embedding",
                "embed_positions",
                "embed_tokens",
                "model.embed.",
                ".norm.",
                "norm_1",
                "norm_2",
                "norm_f",
                "layernorm",
                "rms_norm",
                "word_embeddings",
                ".attn.bias",
                "wte",
                "wpe",
                "ln_",
                ".gate.weight",
                "router.weight",
                ".router.layer.weight",
                "primary_router",
            ];
            let wanted = view.shape().len() > 1
                && tensor != "lm_head"
                && (tensor.contains(".experts.") || !kept.iter().any(|part| tensor.contains(part)));
            let renames = matches!(name, "refact" | "chatglm" | "chatglm4" | "grok" | "talkie");
            let module = LOADED_AS
                .iter()
                .find(|(stored, _)| renames && tensor.contains(stored))
                .map(|(stored, module)| tensor.replace(stored, module));
            let module = module.as_deref().unwrap_or(tensor);
            if quantized.iter().any(|regex| regex.is_match(module)) != wanted {
                wrong.push(format!("{name}: {tensor} {:?}", view.shape()));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

const MIMO_V2_5: &str = include_str!("../mimo_v2/published_config.json");
const BLOCK: usize = 32;

fn mimo_v2_pool(mem: MemoryGpuConfig, max_edge: Option<u32>) -> usize {
    let image = MimoV2MmLoader
        .longest_media_tokens(MIMO_V2_5, &PreProcessorConfig::default(), max_edge)
        .unwrap();
    let reservations = CacheMemoryReservations {
        sliding: SlidingDemand {
            longest_media_tokens: image,
            ..Default::default()
        },
        ..Default::default()
    };
    let config = MimoV2MmLoader.model_config(MIMO_V2_5).unwrap();
    let cache = calculate_cache_config(
        mem,
        reservations,
        Some(BLOCK),
        DType::BF16,
        PagedCacheType::Auto,
        &PagedCacheLayers::default(),
        &*config,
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
fn a_sliding_pool_holds_the_longest_image() {
    // 4 sequences of a 128-token window and a 512-token chunk
    const USUAL: usize = 4 * 21 + 1;
    const ROOMY: MemoryGpuConfig = MemoryGpuConfig::ContextSize(16384);

    // 8388608 pixels at 32 * 32 a token: 8192 tokens after the window, a block they straddle, the null block
    assert_eq!(mimo_v2_pool(ROOMY, None), (128 + 8192) / BLOCK + 2);
    assert_eq!(mimo_v2_pool(ROOMY, Some(2048)), (128 + 4096) / BLOCK + 2);
    assert_eq!(mimo_v2_pool(ROOMY, Some(1024)), USUAL);
    let short = MemoryGpuConfig::ContextSize(4096);
    assert_eq!(mimo_v2_pool(short, None), (128 + 4096) / BLOCK + 2);
    // memory for fewer tokens than the image has
    assert_eq!(mimo_v2_pool(MemoryGpuConfig::MbAmount(64), None), USUAL);
}

/// The tokens between the first placeholder `prompt` makes of an image and the last, both counted.
fn image_span(prompt: &dyn ImagePrompt, config: &PreProcessorConfig, sides: (u32, u32)) -> usize {
    let image = RgbImage::new(sides.0, sides.1).into();
    let tokens = prompt.prepare(&image, config).unwrap().tokens;
    let is_placeholder = |token: &PromptToken| *token == prompt.placeholder();
    let first = tokens.iter().position(is_placeholder).unwrap();
    tokens.iter().rposition(is_placeholder).unwrap() + 1 - first
}

const STEP_3P7: &str = include_str!("../step3p5/published_config.json");

#[test]
fn step3p7_names_its_longest_image() {
    let config = PreProcessorConfig::default();
    let longest = Step3p7Loader.longest_media_tokens(STEP_3P7, &config, None);
    let longest = longest.unwrap().unwrap();
    // 95 crops of 81 tokens in a column, then the whole image's 169
    assert_eq!(longest, 95 * (81 + 2) + 94 + 169);

    let cfg = Step3p7Config::from_json(STEP_3P7)
        .unwrap()
        .step_vl()
        .unwrap();
    let span = |sides| image_span(&StepImagePrompt::new(&cfg), &config, sides);
    assert_eq!(span((32, 3024)), longest);
    for sides in [(3024, 32), (3024, 3024), (728, 32), (400, 300)] {
        assert!(span(sides) < longest, "{sides:?}");
    }
}

#[test]
fn command_a_names_its_longest_image() {
    // Command A Plus's, and in the parts read here Command A Vision's
    let config = json!({
        "downsample_factor": 2, "max_splits_per_img": 12, "image_token_id": 255031,
        "text_config": {
            "vocab_size": 262144, "hidden_size": 4096, "intermediate_size": 4096, "num_hidden_layers": 32,
            "num_attention_heads": 128,
        },
        "vision_config": {
            "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1152, "image_size": 512, "intermediate_size": 4304,
            "num_attention_heads": 16, "num_channels": 3, "num_hidden_layers": 27, "patch_size": 16,
        },
    })
    .to_string();
    let prompt = Cohere2ImagePrompt::new(&Cohere2VisionConfig::from_json(&config).unwrap());
    // `max_patches` of the processor config and the longest image it makes: every tile's 256 tokens and line break
    for (max_tiles, tiles) in [(12, 12 + 1), (4, 4 + 1), (1, 1)] {
        let json = json!({"max_patches": max_tiles, "resample": 3}).to_string();
        let processor = PreProcessorConfig::from_processor_config_json(&json).unwrap();
        let longest = Cohere2VisionLoader.longest_media_tokens(&config, &processor, None);
        assert_eq!(longest.unwrap(), Some(tiles * 257 - 1));
        let made = [(2048, 1536), (1024, 1024), (300, 200)];
        let made = made.map(|sides| image_span(&prompt, &processor, sides));
        assert_eq!(made.into_iter().max(), Some(tiles * 257 - 1));
    }
}

#[test]
fn small_gpt_neox_models_default_to_f32() {
    let config = std::fs::read_to_string(format!("{FIXTURES}/gpt_neox/config.json")).unwrap();
    let mut config: Value = serde_json::from_str(&config).unwrap();
    // Pythia 160M, 410M and 1B
    for (hidden_size, f32_by_default) in [(768, true), (1024, true), (2048, false)] {
        config["hidden_size"] = json!(hidden_size);
        let by_default = GptNeoXLoader.f32_by_default(&config.to_string());
        assert_eq!(by_default, f32_by_default, "{hidden_size}");
    }
}

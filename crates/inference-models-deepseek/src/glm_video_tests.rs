//! The frames and patch grids the published processors of GLM and Kimi-K2.5 make of a video, as `scripts/glm_video_reference.py` wrote them.

use inference_nn::loaders::MultimodalModelLoader;
use serde_json::{Value, json};

use crate::glm4v::inputs_processor::{
    DEFAULT_MAX_VIDEO_PIXELS, FLASH_MAX_VIDEO_PIXELS, Glm4vInputsProcessor, Glm4vProcessorMeta,
    uses_seconds_timestamps,
};
use crate::glm5_next_vl::inputs_processor::video_size;
use crate::kimi_vl::{
    config::KimiVlVariant,
    preprocess::{KIMI_K25_VIDEO_FRAME_PATCH_LIMIT, target_dimensions},
};
use crate::loaders::{Glm4vLoader, Glm4vMoeLoader, Glm5NextVlLoader, Glm5vLoader, KimiK25Loader};
use crate::media_inputs::{preprocessor_config::PreProcessorConfig, video::VideoFrameSampling};

const GOLDEN: &str = include_str!("../tests/fixtures/glm_video.json");
const PATCH: usize = 14;
const MERGE: usize = 2;
const TEMPORAL: usize = 2;
const RGB: u64 = 3;
const PREPROCESSOR: &str = "preprocessor_config.json";
const VIDEO_PREPROCESSOR: &str = "video_preprocessor_config.json";
const PROCESSOR: &str = "processor_config.json";

fn number(value: &Value) -> usize {
    usize::try_from(value.as_u64().unwrap()).unwrap()
}

// the settings as the pipeline reads them from a checkpoint's files
fn settings(files: &Value) -> PreProcessorConfig {
    let nested = files.get(PROCESSOR).map(Value::to_string);
    let mut config = match files.get(PREPROCESSOR) {
        Some(config) => serde_json::from_value(config.clone()).unwrap(),
        None => PreProcessorConfig::from_processor_config_json(nested.as_ref().unwrap()).unwrap(),
    };
    config.video = match (nested, files.get(VIDEO_PREPROCESSOR)) {
        (Some(nested), _) => PreProcessorConfig::video_section(&nested).unwrap(),
        (None, video) => video.map(|video| serde_json::from_value(video.clone()).unwrap()),
    };
    config
}

fn samples_as_published(name: &str, sampling: VideoFrameSampling, golden: &Value) {
    for sample in golden["samples"].as_array().unwrap() {
        let mut wanted = sample["indices"]
            .as_array()
            .unwrap()
            .iter()
            .map(number)
            .collect::<Vec<_>>();
        // an odd last frame is repeated there, and by our processors
        wanted.dedup();
        let total = number(&sample["total"]);
        let ours = sampling.frame_indices(total, sample["fps"].as_f64().unwrap());
        match sampling {
            VideoFrameSampling::Ends { max_frames, .. } if wanted.len() > max_frames => {
                assert_eq!(ours.len(), max_frames, "{name}: {total} frames");
                assert_eq!(ours.last(), wanted.last());
            }
            // the reference fails on a video too short for one period
            _ if wanted.is_empty() => assert_eq!(ours, [0], "{name}: {total} frames"),
            _ => assert_eq!(ours, wanted, "{name}: {total} frames"),
        }
    }
}

fn sizes_as_published(
    name: &str,
    size: impl Fn(usize, (usize, usize)) -> (usize, usize),
    golden: &Value,
) {
    for grid in golden["grids"].as_array().unwrap() {
        let frames = number(&grid["frames"]);
        let (height, width) = size(frames, (number(&grid["height"]), number(&grid["width"])));
        assert_eq!(
            json!([height / PATCH, width / PATCH]),
            grid["grid"],
            "{name}: {grid}"
        );
    }
}

#[test]
fn videos_are_sampled_and_sized_as_published() {
    let golden: Value = serde_json::from_str(GOLDEN).unwrap();
    for name in [
        "GLM-4.1V-9B-Thinking",
        "GLM-4.5V",
        "GLM-4.6V",
        "GLM-4.6V-Flash",
        "GLM-OCR",
    ] {
        let config = settings(&golden[name]["files"]);
        let sampling = match name {
            "GLM-4.5V" | "GLM-4.6V" => Glm4vMoeLoader.video_frame_sampling("{}", &config),
            _ => Glm4vLoader.video_frame_sampling("{}", &config),
        };
        samples_as_published(name, sampling, &golden[name]);
        // frames scaled down to what a video may take are still as large as the processor makes them
        let kept = config
            .video
            .as_deref()
            .unwrap_or(&config)
            .size
            .as_ref()
            .unwrap();
        assert!(
            sampling.decoded_bytes() / RGB >= u64::from(kept["longest_edge"]),
            "{name}"
        );
        assert_eq!(
            uses_seconds_timestamps(&config, false),
            !matches!(name, "GLM-4.1V-9B-Thinking" | "GLM-4.5V"),
            "{name}"
        );
        // as a GGUF loads: no processor files, so the defaults of the model the text window tells
        for published in [true, false] {
            if !published && name == "GLM-OCR" {
                continue;
            }
            let processor = Glm4vInputsProcessor::new(Glm4vProcessorMeta {
                patch_size: PATCH,
                spatial_merge_size: MERGE,
                temporal_patch_size: TEMPORAL,
                image_token_id: 0,
                default_seconds_timestamps: false,
                max_video_pixels: match name {
                    "GLM-4.6V-Flash" => FLASH_MAX_VIDEO_PIXELS,
                    _ => DEFAULT_MAX_VIDEO_PIXELS,
                },
            });
            let config = match published {
                true => config.clone(),
                false => PreProcessorConfig::default(),
            };
            let size = |frames, size| processor.video_size(&config, frames, size).unwrap();
            sizes_as_published(name, size, &golden[name]);
        }
    }

    let name = "GLM-5.3-Flash";
    let config = settings(&golden[name]["files"]);
    let sampling = Glm5NextVlLoader.video_frame_sampling("{}", &config);
    samples_as_published(name, sampling, &golden[name]);
    let video = config.video.unwrap();
    let kept = video.max_image_tokens.unwrap() * TEMPORAL * (PATCH * MERGE).pow(2);
    assert!(sampling.decoded_bytes() / RGB >= kept as u64);
    let factors = (TEMPORAL, PATCH * MERGE);
    let size = |frames, size| video_size(&video, frames, size, factors).unwrap();
    sizes_as_published(name, size, &golden[name]);

    let none = PreProcessorConfig::default();
    for (name, sampling, limit) in [
        (
            "GLM-5V",
            Glm5vLoader.video_frame_sampling("{}", &none),
            crate::glm5v::inputs_processor::VIDEO_FRAME_PATCH_LIMIT,
        ),
        (
            "Kimi-K2.5",
            KimiK25Loader.video_frame_sampling("{}", &none),
            KIMI_K25_VIDEO_FRAME_PATCH_LIMIT,
        ),
    ] {
        samples_as_published(name, sampling, &golden[name]);
        let size = |_, (height, width)| {
            let merge = (MERGE, MERGE);
            target_dimensions(width, height, PATCH, merge, limit, KimiVlVariant::KimiK25).1
        };
        sizes_as_published(name, size, &golden[name]);
    }
}

#[test]
fn a_gguf_says_by_its_window_which_glm_it_is() {
    for (window, sampling) in [
        (65_536, crate::glm4v::inputs_processor::SAMPLING),
        (131_072, crate::glm4v::inputs_processor::SAMPLING_46),
    ] {
        let config = json!({"model_type": "glm4v", "vision_config": {}, "text_config": {
            "hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2,
            "intermediate_size": 64, "vocab_size": 64, "max_position_embeddings": window,
            "hidden_act": "silu", "rms_norm_eps": 1e-5, "rope_theta": 10000.0}});
        let none = PreProcessorConfig::default();
        assert_eq!(
            Glm4vLoader.video_frame_sampling(&config.to_string(), &none),
            sampling
        );
    }
}

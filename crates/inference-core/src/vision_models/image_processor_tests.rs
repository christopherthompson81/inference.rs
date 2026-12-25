//! The pixel values of each image processor against its published one's, over pictures that all get resized.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use image::{DynamicImage, Rgb, RgbImage};
use inference_json::FromJson;
use inference_models_gemma::gemma3::inputs_processor::Gemma3ImageProcessor;
use inference_models_gemma::gemma3n::inputs_processor::Gemma3nImageProcessor;
use inference_models_gemma::gemma4::config::Gemma4BidirectionalAttention;
use inference_models_gemma::gemma4::inputs_processor::Gemma4ImageProcessor;
use inference_models_llama::idefics2::inputs_processor::Idefics2ImageProcessor;
use inference_models_llama::idefics3::inputs_processor::Idefics3ImageProcessor;
use inference_models_llama::llama4::inputs_processor::Llama4ImageProcessor;
use inference_models_llama::llava::config::Config as LLaVAConfig;
use inference_models_llama::llava::inputs_processor::LLaVAInputProcessor;
use inference_models_llama::mistral3::inputs_processor::Mistral3ImageProcessor;
use inference_models_llama::mllama::inputs_processor::MLlamaImageProcessor;
use inference_models_other::paddleocr_vl::preprocess::preprocess_decoded;
use inference_models_phi::phi3_vision::inputs_processor::Phi3InputsProcessor;
use inference_models_phi::phi4::inputs_processor::Phi4MMInputsProcessor;
use inference_models_ssm::lfm2_vl::config::Tiling;
use inference_models_ssm::lfm2_vl::inputs_processor::Lfm2VlImageProcessor;
use inference_nn::media_inputs::{
    image_processor::ImagePreProcessor, preprocessor_config::PreProcessorConfig,
};
use inference_tensor::{DType, Device, Result, Tensor};
use serde_json::{Value, json};

// written by scripts/image_processors_reference.py
const REFERENCE: &str = include_str!("image_processor_tests.json");
const PICTURES: [(u32, u32); 4] = [(1250, 730), (301, 347), (101, 167), (1380, 1400)];
// the one with an alpha, for the processors that are given it
const SHEER: (u32, u32) = (640, 410);
// the reference's rounding, and rescaling in another order
const TOLERANCE: f32 = 2e-4;
// half a step of BF16 at 2, the largest normalized value
const BF16_TOLERANCE: f32 = 8.1e-3;
// two levels of 255 at a standard deviation of a half, which Torchvision's resize is off Pillow's by, and BF16's rounding
const TORCHVISION_TOLERANCE: f32 = 2.0 / 255.0 / 0.5 + BF16_TOLERANCE;
const GEMMA4_SOFT_TOKENS: usize = 280;
const GEMMA4_POOLING: usize = 3;

// `picture` of scripts/resize_pixels_reference.py
fn picture((width, height): (u32, u32)) -> DynamicImage {
    let rgb = RgbImage::from_fn(width, height, |x, y| {
        let blocks = if (x / 5 + y / 7) % 2 == 0 {
            230
        } else {
            x * y % 200
        };
        Rgb([7 * x + 3 * y, blocks, x * x + 5 * y].map(|c| (c % 256) as u8))
    });
    DynamicImage::ImageRgb8(rgb)
}

fn sheer((width, height): (u32, u32)) -> DynamicImage {
    let mut rgba = picture((width, height)).into_rgba8();
    for (x, y, pixel) in rgba.enumerate_pixels_mut() {
        pixel.0[3] = ((x + 2 * y) % 256) as u8;
    }
    DynamicImage::ImageRgba8(rgba)
}

fn llava(config: &Value, anyres: bool) -> LLaVAInputProcessor {
    let model = json!({
        "image_grid_pinpoints": config.get("image_grid_pinpoints"),
        "projector_hidden_act": "gelu",
        "text_config": {"max_position_embeddings": 64, "model_type": "llama", "rms_norm_eps": 1e-5},
        "vision_config": {
            "hidden_size": 64, "image_size": 336, "intermediate_size": 64, "model_type": "clip_vision_model",
            "num_attention_heads": 1, "num_hidden_layers": 1, "patch_size": 14, "projection_dim": 64,
            "vocab_size": 64,
        },
        "vision_feature_layer": -2,
        "vision_feature_select_strategy": "default",
    });
    LLaVAInputProcessor::new(LLaVAConfig::from_json(&model.to_string()).unwrap(), anyres)
}

fn gemma4() -> Gemma4ImageProcessor {
    let max_patches = GEMMA4_SOFT_TOKENS * GEMMA4_POOLING * GEMMA4_POOLING;
    Gemma4ImageProcessor {
        patch_size: 16,
        pooling_kernel_size: GEMMA4_POOLING,
        default_output_length: GEMMA4_SOFT_TOKENS,
        max_patches,
        audio_seq_length: 0,
        raw_audio_frame_size: None,
        video_max_patches: max_patches,
        is_unified: false,
        supports_images: true,
        supports_audio: false,
        decode_window: None,
        bidirectional_attention: Gemma4BidirectionalAttention::Causal,
        vision_attention_on_full_layers: false,
    }
}

fn pixels(
    processor: &impl ImagePreProcessor,
    image: DynamicImage,
    config: &PreProcessorConfig,
    device: &Device,
) -> Result<Tensor> {
    Ok(processor
        .preprocess(vec![image], vec![], config, device, (1, 1))?
        .pixel_values)
}

fn preprocess(name: &str, config: &Value, image: DynamicImage, device: &Device) -> Result<Tensor> {
    let mut settings = config.clone();
    if name == "phi4" {
        // the audio half, which the constructor asks for
        for key in [
            "audio_compression_rate",
            "audio_downsample_rate",
            "audio_feat_stride",
        ] {
            settings[key] = json!(1);
        }
    }
    let settings = PreProcessorConfig::from_json(&settings).unwrap();
    macro_rules! pixels {
        ($processor:expr) => {
            pixels(&$processor, image, &settings, device)
        };
    }
    match name {
        "gemma3" => pixels!(Gemma3ImageProcessor::new(String::new(), true)),
        "gemma3n" => pixels!(Gemma3nImageProcessor::new(true, false, String::new(), 0)),
        "gemma4" => pixels!(gemma4()),
        "idefics2" => pixels!(Idefics2ImageProcessor::new(None, 1)),
        "idefics3" => pixels!(Idefics3ImageProcessor::new(None, 1)),
        "lfm2_vl" => pixels!(Lfm2VlImageProcessor::with_tiling(
            &Tiling::default(),
            &settings
        )),
        "llama4" => pixels!(Llama4ImageProcessor::new(None, None)),
        "llava" | "llava_padded" => pixels!(llava(config, false)),
        "llava_next" => pixels!(llava(config, true)),
        "mistral3" => {
            let token = String::new;
            pixels!(Mistral3ImageProcessor::new(
                token(),
                token(),
                token(),
                14,
                2
            ))
        }
        "mllama" => pixels!(MLlamaImageProcessor::default()),
        "paddleocr_vl" => Ok(preprocess_decoded(&image, device)?.0),
        "phi3_vision" => pixels!(Phi3InputsProcessor::default()),
        "phi4" => pixels!(Phi4MMInputsProcessor::new(&settings).unwrap()),
        other => unreachable!("no processor for {other}"),
    }
}

// what differs, or nothing
fn difference(pixels: &Tensor, expected: &Value, tolerance: f32) -> Result<Option<String>> {
    let shape = Vec::<usize>::from_json(&expected["shape"]).unwrap();
    let values = Vec::<f32>::from_json(&expected["values"]).unwrap();
    let outer = |dims: &[usize]| {
        dims.iter()
            .copied()
            .filter(|&dim| dim != 1)
            .collect::<Vec<_>>()
    };
    if outer(pixels.dims()) != outer(&shape) {
        return Ok(Some(format!("shape {:?}, not {shape:?}", pixels.dims())));
    }
    let ours = pixels
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let sampled = (0..values.len())
        .map(|i| ours[i * (ours.len() - 1) / (values.len() - 1)])
        .collect::<Vec<_>>();
    let largest = sampled
        .iter()
        .zip(&values)
        .map(|(ours, expected)| (ours - expected).abs())
        .fold(0.0, f32::max);
    Ok((largest > tolerance).then(|| format!("off by {largest}:\n  {sampled:?}\n  {values:?}")))
}

#[test]
fn images_come_out_as_their_published_processors_make_them() -> Result<()> {
    let device = Device::cuda_if_available(0)?;
    let reference = serde_json::from_str::<Value>(REFERENCE).unwrap();
    let mut failures = Vec::new();
    for (name, case) in reference.as_object().unwrap() {
        let tolerance = match name.as_str() {
            "lfm2_vl" | "llama4" => TORCHVISION_TOLERANCE,
            "llava" | "llava_padded" | "llava_next" => BF16_TOLERANCE,
            _ => TOLERANCE,
        };
        let pictures = PICTURES
            .map(|size| (size, picture as fn(_) -> _))
            .into_iter()
            .chain([(SHEER, sheer as fn(_) -> _)]);
        for ((size, drawn), expected) in pictures.zip(case["outputs"].as_array().unwrap()) {
            let pixels = preprocess(name, &case["config"], drawn(size), &device)?;
            if let Some(difference) = difference(&pixels, expected, tolerance)? {
                failures.push(format!("{name} {size:?} {difference}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

// what a processor's published code refuses, except for Idefics2 only where a crop of ours has no pixels
#[test]
fn a_picture_of_any_shape_is_read_or_refused() {
    const LONG: [(u32, u32); 4] = [(1, 4000), (4000, 1), (2, 3000), (3000, 2)];
    const SMALL: [(u32, u32); 4] = [(1, 1), (3, 7), (1, 200), (200, 1)];
    let refused = |name: &str, size: (u32, u32)| match name {
        "paddleocr_vl" | "phi3_vision" => LONG.contains(&size),
        "phi4" => LONG.contains(&size) || matches!(size, (1, 200) | (200, 1)),
        "idefics2" => size.0 == 1,
        _ => false,
    };
    let reference = serde_json::from_str::<Value>(REFERENCE).unwrap();
    let mut failures = Vec::new();
    for (name, case) in reference.as_object().unwrap() {
        for size in LONG.into_iter().chain(SMALL) {
            let read = preprocess(name, &case["config"], picture(size), &Device::Cpu);
            let named = format!("{}x{}", size.0, size.1);
            let expected = match &read {
                Ok(_) => !refused(name, size),
                Err(e) => refused(name, size) && e.to_string().contains(&named),
            };
            if !expected {
                failures.push(format!(
                    "{name} {named}: {:?}",
                    read.map(|t| t.dims().to_vec())
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

//! The op matrix (`inference_tensor::op_matrix`) over tiny vision-language, OCR, and audio LLM models on CPU, CUDA,
//! and Vulkan in F32, BF16, and F16 against each model's CPU F32 step-0 centered log-prob distribution.

use std::path::Path;
use std::sync::Arc;

use image::{DynamicImage, Rgb, RgbImage};
use inference::{
    AudioInput, Model, ModelDType, MultimodalMessages, MultimodalModelBuilder, RequestBuilder,
    TextMessageRole,
};
use inference_tensor::op_matrix::{Case, Entry, Inputs};
use inference_tensor::{DType, Device, Tensor};

#[path = "../../support/audio_flamingo3_tiny.rs"]
mod audio_flamingo3;
#[path = "../../support/deepseek_ocr_tiny.rs"]
mod deepseek_ocr;
#[path = "../../support/fish_realtime_tiny.rs"]
mod fish_realtime;
#[path = "../../support/gemma3_tiny.rs"]
mod gemma3;
#[path = "../../support/glm_asr_tiny.rs"]
mod glm_asr;
#[path = "../../support/granite4_vision_tiny.rs"]
mod granite4_vision;
#[path = "../../support/granite_speech_tiny.rs"]
mod granite_speech;
#[path = "../../support/higgs_audio_tiny.rs"]
mod higgs_audio;
#[path = "../../support/llava_tiny.rs"]
mod llava;
#[path = "../../support/meralion2_tiny.rs"]
mod meralion2;
#[path = "../../support/muse_glimmer_tiny.rs"]
mod muse_glimmer;
#[path = "../../support/paddleocr_vl_tiny.rs"]
mod paddleocr_vl;
#[path = "../../support/qwen2_audio_tiny.rs"]
mod qwen2_audio;
#[path = "../../support/qwen3_asr_tiny.rs"]
mod qwen3_asr;
#[path = "../../support/qwen_vl_tiny.rs"]
mod qwen_vl;
#[path = "../../support/ultravox_tiny.rs"]
mod ultravox;
#[path = "../../support/vibevoice_asr_tiny.rs"]
mod vibevoice_asr;
#[path = "../../support/voxtral_tiny.rs"]
mod voxtral;

use super::{
    BASELINE_FACTOR, GEMMA3_DTYPES, check_matrix, device_name, exact_cpu, model_dtype, runtime,
};

const PROMPT: &str = "describe";
// Larger than every tiny checkpoint's vocabulary so top_logprobs returns the full distribution
const FULL_VOCAB_LOGPROBS: usize = 512;
// Two tokens exercise both multimodal prefill and a decode step; only step 0's distribution is scored
const DECODE_STEPS: usize = 2;
const TONE_HZ: f32 = 440.0;
const MIN_F32_TOL: f32 = 2e-3;
const MIN_F16_TOL: f32 = 2e-3;
const MIN_BF16_TOL: f32 = 1.5e-2;

#[derive(Clone, Copy)]
enum Media {
    Image(u32, u32),
    /// High-contrast stripes whose vision tokens overflow an unscaled F16 post-norm MLP (#1865).
    Stripes(u32, u32),
    Audio {
        sample_rate: u32,
        samples: usize,
    },
}

fn synthetic_image(width: u32, height: u32) -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, y| {
        Rgb([
            ((x * 37 + y * 13) % 256) as u8,
            ((x * 19 + y * 53 + 40) % 256) as u8,
            ((x * 7 + y * 29 + 110) % 256) as u8,
        ])
    }))
}

fn striped_image(width: u32, height: u32) -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_fn(width, height, |x, _| {
        let v = if (x % 8) < 4 { 255 } else { 0 };
        Rgb([v, 255 - v, 128])
    }))
}

fn synthetic_audio(sample_rate: u32, samples: usize) -> AudioInput {
    AudioInput {
        samples: (0..samples)
            .map(|i| {
                0.3 * (2.0 * std::f32::consts::PI * TONE_HZ * i as f32 / sample_rate as f32).sin()
            })
            .collect(),
        sample_rate,
        channels: 1,
    }
}

fn request(media: Media) -> RequestBuilder {
    let messages = match media {
        Media::Image(w, h) => MultimodalMessages::new().add_image_message(
            TextMessageRole::User,
            PROMPT,
            vec![synthetic_image(w, h)],
        ),
        Media::Stripes(w, h) => MultimodalMessages::new().add_image_message(
            TextMessageRole::User,
            PROMPT,
            vec![striped_image(w, h)],
        ),
        Media::Audio {
            sample_rate,
            samples,
        } => MultimodalMessages::new().add_audio_message(
            TextMessageRole::User,
            PROMPT,
            vec![synthetic_audio(sample_rate, samples)],
        ),
    };
    RequestBuilder::from(messages)
        .set_sampler_max_len(DECODE_STEPS)
        .set_sampler_topk(1)
        .return_logprobs(true)
        .set_sampler_topn_logprobs(FULL_VOCAB_LOGPROBS)
}

async fn load(dir: &Path, device: &str, dtype: ModelDType) -> anyhow::Result<Model> {
    Ok(
        MultimodalModelBuilder::new(dir.to_string_lossy().to_string())
            .with_dtype(dtype)
            .with_device(device)
            .with_logging()
            .build()
            .await?,
    )
}

async fn step0_logprobs(model: &Model, media: Media) -> anyhow::Result<Vec<f32>> {
    let response = model.send_chat_request(request(media)).await?;
    let content = response.choices[0]
        .logprobs
        .as_ref()
        .and_then(|lp| lp.content.as_ref())
        .ok_or_else(|| anyhow::anyhow!("missing logprobs"))?;
    anyhow::ensure!(!content.is_empty(), "empty generation");
    let mut pairs: Vec<(u32, f32)> = content[0]
        .top_logprobs
        .iter()
        .map(|t| (t.token_id, t.logprob))
        .collect();
    pairs.sort_by_key(|&(id, _)| id);
    let mean = pairs.iter().map(|&(_, lp)| lp).sum::<f32>() / pairs.len() as f32;
    Ok(pairs.into_iter().map(|(_, lp)| lp - mean).collect())
}

fn eval(
    rt: &tokio::runtime::Runtime,
    dir: &Path,
    media: Media,
    i: &Inputs,
) -> inference_tensor::Result<Tensor> {
    let (device, dtype) = if i.is_reference() {
        ("cpu", ModelDType::F32)
    } else {
        (device_name(i.device()), model_dtype(i.dtype()))
    };
    let row = rt
        .block_on(async {
            let model = load(dir, device, dtype).await?;
            step0_logprobs(&model, media).await
        })
        .map_err(|e| inference_tensor::Error::msg(format!("{e:#}")))?;
    let width = row.len();
    Tensor::from_vec(row, (1, width), &Device::Cpu)
}

type Build = fn() -> anyhow::Result<tempfile::TempDir>;

fn specs() -> Vec<(&'static str, Build, Media)> {
    const IMG: Media = Media::Image(56, 56);
    const AUDIO_16K: Media = Media::Audio {
        sample_rate: 16_000,
        samples: 16_000,
    };
    vec![
        // Vision-language & OCR
        ("gemma3_vl", gemma3::tiny_gemma3, IMG),
        ("qwen2_vl", qwen_vl::tiny_qwen2_vl, IMG),
        ("qwen2_5_vl", qwen_vl::tiny_qwen2_5_vl, IMG),
        ("qwen3_vl", qwen_vl::tiny_qwen3_vl, IMG),
        ("qwen3_vl_moe", qwen_vl::tiny_qwen3_vl_moe, IMG),
        ("qwen3_5_moe_vl", qwen_vl::tiny_qwen3_5_moe, IMG),
        ("exaone4_5_vl", qwen_vl::tiny_exaone4_5, IMG),
        (
            "exaone4_5_vl_stripes",
            qwen_vl::tiny_exaone4_5,
            Media::Stripes(112, 112),
        ),
        ("paddleocr_vl", paddleocr_vl::tiny_checkpoint, IMG),
        (
            "deepseek_ocr",
            deepseek_ocr::tiny_checkpoint,
            Media::Image(300, 200),
        ),
        (
            "granite4_vision",
            granite4_vision::tiny_checkpoint,
            Media::Image(50, 30),
        ),
        ("llava15", llava::tiny_llava15, IMG),
        ("llava_next", llava::tiny_llava_next, IMG),
        ("muse_glimmer", muse_glimmer::tiny_muse_glimmer, IMG),
        // Audio LLMs
        (
            "voxtral",
            voxtral::consolidated_checkpoint,
            Media::Audio {
                sample_rate: 16_000,
                samples: 32_000,
            },
        ),
        ("qwen2_audio", qwen2_audio::tiny_checkpoint, AUDIO_16K),
        (
            "audio_flamingo3",
            audio_flamingo3::tiny_checkpoint,
            AUDIO_16K,
        ),
        ("fish_realtime", fish_realtime::tiny_checkpoint, AUDIO_16K),
        ("glm_asr", glm_asr::tiny_checkpoint, AUDIO_16K),
        ("higgs_audio", higgs_audio::tiny_checkpoint, AUDIO_16K),
        ("ultravox", ultravox::tiny_checkpoint, AUDIO_16K),
        ("meralion2", meralion2::tiny_checkpoint, AUDIO_16K),
        ("granite_speech", granite_speech::tiny_checkpoint, AUDIO_16K),
        ("qwen3_asr", qwen3_asr::tiny_checkpoint, AUDIO_16K),
        (
            "vibevoice_asr",
            vibevoice_asr::tiny_checkpoint,
            Media::Audio {
                sample_rate: 24_000,
                samples: 6_000,
            },
        ),
    ]
}

fn cases(rt: &Arc<tokio::runtime::Runtime>) -> Vec<Case> {
    specs()
        .into_iter()
        .map(|(name, build, media)| {
            let dir = Arc::new(build().unwrap_or_else(|e| panic!("building {name}: {e:#}")));
            let rt = Arc::clone(rt);
            let mut case =
                Case::new(name, move |i| eval(&rt, dir.path(), media, i)).fixed_reference();
            if name == "gemma3_vl" {
                case.dtypes = GEMMA3_DTYPES;
            }
            case
        })
        .collect()
}

fn with_baseline(cases: Vec<Case>, baseline: &[Entry]) -> Vec<Case> {
    let cpu = |name: &str, dtype: DType| {
        baseline
            .iter()
            .find(|e| e.case == name && e.dtype == Some(dtype))
            .and_then(|e| e.measured)
    };
    cases
        .into_iter()
        .map(|mut case| {
            for (dtype, from, floor) in [
                (DType::F32, DType::F16, MIN_F32_TOL),
                (DType::BF16, DType::BF16, MIN_BF16_TOL),
                (DType::F16, DType::F16, MIN_F16_TOL),
            ] {
                let tol = cpu(&case.name, from).map_or(floor, |e| (BASELINE_FACTOR * e).max(floor));
                case = case.with_dtype_tolerance(dtype, tol);
            }
            case
        })
        .collect()
}

fn check(device: &Device, backend: &str) {
    let rt = runtime();
    check_matrix(
        device,
        cases(&rt),
        with_baseline,
        "multimodal",
        &format!("{backend}-multimodal"),
    );
}

#[test]
fn cpu_multimodal_matrix_matches_its_gap_list() {
    check(&Device::Cpu, "cpu");
}

#[test]
fn exact_cpu_multimodal_matrix_matches_its_gap_list() {
    exact_cpu();
    check(&Device::Cpu, "cpu-exact");
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_multimodal_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    check(&device, "cuda");
}

#[cfg(feature = "metal")]
#[test]
fn metal_multimodal_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_metal(0) else {
        eprintln!("skipping: no Metal device");
        return;
    };
    check(&device, "metal");
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_multimodal_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_vulkan(0) else {
        eprintln!("skipping: no Vulkan device");
        return;
    };
    let vendor = inference_tensor::op_matrix::vendor(&device);
    check(&device, &format!("vulkan-{vendor}"));
}

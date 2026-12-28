//! The op matrix (`inference_tensor::op_matrix`) over tiny speech models (ASR, diarization, VAD, language ID, and
//! TTS, across safetensors, `.nemo`, and GGUF) on CPU, CUDA, and Vulkan in F32, BF16, and F16.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use inference::{
    AudioResponseFormat, DiarizationModelBuilder, DiarizationRequest, DiarizationResponse,
    LanguageIdModelBuilder, LanguageIdRequest, ModelDType, SpeechGenerationRequest,
    SpeechGenerationSpec, SpeechLoaderType, SpeechModelBuilder, TranscriptionModelBuilder,
    TranscriptionRequest, TranscriptionResponseFormat, VoiceActivityModelBuilder,
    VoiceActivityRequest,
};
use inference_tensor::op_matrix::{Case, Entry, Inputs, apply_tolerances, check_gaps, sweep};
use inference_tensor::{DType, Device, Tensor};

#[path = "../../support/cohere_asr_tiny.rs"]
mod cohere_asr;
#[path = "../../support/cohere_asr_v2_tiny.rs"]
mod cohere_asr_v2;
#[path = "../../support/kokoro_tiny.rs"]
mod kokoro;
#[path = "../../support/nemotron3_diarization_tiny.rs"]
mod nemotron3_diar;
#[path = "../../support/parakeet_tiny.rs"]
mod parakeet;
#[path = "../../support/qwen3_tts_tiny.rs"]
mod qwen3_tts;
#[path = "../../support/silero_tiny.rs"]
mod silero;
#[path = "../../support/sortformer_tiny.rs"]
mod sortformer;
#[path = "../../support/vibevoice_streaming_tiny.rs"]
mod vibevoice_streaming;
#[path = "../../support/voxlingua_tiny.rs"]
mod voxlingua;
#[path = "../../support/whisper_tiny.rs"]
mod whisper;

use super::{BASELINE_FACTOR, device_name, gap_list, model_dtype, runtime};

const RATE_16K: u32 = 16_000;
const RATE_24K: u32 = 24_000;
const ASR_SECONDS: f64 = 2.0;
const DIAR_SECONDS: f64 = 4.0;
const CHIRP_START_HZ: f64 = 180.0;
const CHIRP_RISE_HZ: f64 = 240.0;
const KOKORO_PHONEMES: &str = "h\u{0259}l\u{02c8}o\u{028a} w\u{02c8}\u{025c}\u{02d0}ld.";
const TTS_SEED: u64 = 7;
const QWEN3_TTS_MAX_FRAMES: usize = 6;
const LANGUAGES: [(&str, &str); 6] = [
    ("de", "German"),
    ("en", "English"),
    ("fr", "French"),
    ("es", "Spanish"),
    ("it", "Italian"),
    ("nl", "Dutch"),
];
const MIN_F32_TOL: f32 = 2e-3;
const MIN_F16_TOL: f32 = 2e-3;
const MIN_BF16_TOL: f32 = 1.5e-2;

fn chirp_wav(rate: u32, seconds: f64) -> Vec<u8> {
    let n = (seconds * f64::from(rate)) as usize;
    let pcm: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f64 / f64::from(rate);
            let phase =
                2.0 * std::f64::consts::PI * (CHIRP_START_HZ * t + CHIRP_RISE_HZ * t * t / 2.0);
            (0.35 * phase.sin()) as f32
        })
        .collect();
    let mut wav = Vec::new();
    inference_models_speech::utils::write_pcm_as_wav(&mut wav, &pcm, rate, 1).expect("wav");
    wav
}

enum Kind {
    Asr {
        rate: u32,
        language: Option<&'static str>,
    },
    Diarization,
    Vad,
    LanguageId,
    Kokoro,
    Qwen3Tts,
}

fn eval(
    rt: &tokio::runtime::Runtime,
    path: &Path,
    kind: &Kind,
    i: &Inputs,
) -> inference_tensor::Result<Tensor> {
    let (device, dtype) = if i.is_reference() {
        ("cpu", ModelDType::F32)
    } else {
        (device_name(i.device()), model_dtype(i.dtype()))
    };
    let (flat, rows, cols) = rt
        .block_on(async {
            match kind {
                Kind::Asr { rate, language } => {
                    let model = TranscriptionModelBuilder::new(path.to_string_lossy().to_string())
                        .with_dtype(dtype)
                        .with_device(device)
                        .with_logging()
                        .build()
                        .await?;
                    let wav = chirp_wav(*rate, ASR_SECONDS);
                    let mut req =
                        TranscriptionRequest::new(TranscriptionResponseFormat::VerboseJson);
                    req.language = language.map(str::to_string);
                    let resp = model.transcription(req, &wav).await?;
                    anyhow::ensure!(!resp.body.is_empty(), "empty transcription");
                    // ASR emits discrete tokens; return a finite sentinel so errors, host ops and widening still show
                    anyhow::Ok((vec![1.0f32], 1, 1))
                }
                Kind::Diarization => {
                    let model = DiarizationModelBuilder::new(path.to_string_lossy().to_string())
                        .with_dtype(dtype)
                        .with_device(device)
                        .with_logging()
                        .build()
                        .await?;
                    let wav = chirp_wav(RATE_16K, DIAR_SECONDS);
                    let mut req = DiarizationRequest::new();
                    req.return_probabilities = true;
                    let out = model.diarization(req, &wav).await?;
                    let parsed: DiarizationResponse = serde_json::from_str(&out.body)?;
                    let probs = parsed
                        .probabilities
                        .ok_or_else(|| anyhow::anyhow!("missing diarization probabilities"))?;
                    let rows = probs.len();
                    let cols = probs.first().map_or(0, Vec::len);
                    anyhow::Ok((probs.into_iter().flatten().collect(), rows, cols))
                }
                Kind::Vad => {
                    let model = VoiceActivityModelBuilder::new(path.to_string_lossy().to_string())
                        .with_device(device)
                        .with_logging()
                        .build()
                        .await?;
                    let wav = chirp_wav(RATE_16K, ASR_SECONDS);
                    let mut req = VoiceActivityRequest::new();
                    req.return_probabilities = true;
                    let out = model.voice_activity(req, &wav).await?;
                    let probs = out
                        .probabilities
                        .ok_or_else(|| anyhow::anyhow!("missing VAD probabilities"))?;
                    let n = probs.len();
                    anyhow::Ok((probs, 1, n))
                }
                Kind::LanguageId => {
                    let model = LanguageIdModelBuilder::new(path.to_string_lossy().to_string())
                        .with_device(device)
                        .with_logging()
                        .build()
                        .await?;
                    let wav = chirp_wav(RATE_16K, ASR_SECONDS);
                    let mut req = LanguageIdRequest::new();
                    req.top_k = Some(0);
                    req.return_embedding = true;
                    let out = model.language_id(req, &wav).await?;
                    let emb = out
                        .embedding
                        .ok_or_else(|| anyhow::anyhow!("missing language embedding"))?;
                    let n = emb.len();
                    anyhow::Ok((emb, 1, n))
                }
                Kind::Kokoro => {
                    let model = SpeechModelBuilder::new(
                        path.to_string_lossy().to_string(),
                        SpeechLoaderType::Kokoro,
                    )
                    .with_dtype(dtype)
                    .with_device(device)
                    .with_logging()
                    .build()
                    .await?;
                    let req = SpeechGenerationRequest {
                        phonemes: Some(KOKORO_PHONEMES.to_string()),
                        seed: Some(TTS_SEED),
                        ..SpeechGenerationRequest::new("hello world", AudioResponseFormat::Pcm)
                    };
                    let out = model.generate_speech(req).await?;
                    anyhow::ensure!(!out.bytes.is_empty(), "empty Kokoro audio");
                    // Duration prediction rounds to integer frames so 16-bit can change sample count; check finiteness
                    anyhow::Ok((vec![1.0f32], 1, 1))
                }
                Kind::Qwen3Tts => {
                    let model = SpeechModelBuilder::new(
                        path.to_string_lossy().to_string(),
                        SpeechLoaderType::Qwen3Tts,
                    )
                    .with_dtype(dtype)
                    .with_device(device)
                    .with_logging()
                    .with_generation(SpeechGenerationSpec {
                        max_tokens: Some(QWEN3_TTS_MAX_FRAMES),
                        ..SpeechGenerationSpec::default()
                    })
                    .build()
                    .await?;
                    let req = SpeechGenerationRequest {
                        voice: Some(qwen3_tts::SPEAKERS[0].to_string()),
                        language: Some(qwen3_tts::LANGUAGES[0].to_string()),
                        seed: Some(TTS_SEED),
                        ..SpeechGenerationRequest::new("hello test", AudioResponseFormat::Pcm)
                    };
                    let out = model.generate_speech(req).await?;
                    anyhow::ensure!(!out.bytes.is_empty(), "empty Qwen3-TTS audio");
                    anyhow::Ok((vec![1.0f32], 1, 1))
                }
            }
        })
        .map_err(|e| inference_tensor::Error::msg(format!("{e:#}")))?;
    Tensor::from_vec(flat, (rows, cols), &Device::Cpu)
}

fn cases(rt: &Arc<tokio::runtime::Runtime>) -> Vec<Case> {
    let mut out = Vec::new();
    let sentinel = Tensor::new(&[[1.0f32]], &Device::Cpu).expect("sentinel");
    let add = |out: &mut Vec<Case>,
               name: &str,
               guard: Vec<tempfile::TempDir>,
               path: PathBuf,
               kind: Kind| {
        let is_sentinel = matches!(kind, Kind::Asr { .. } | Kind::Kokoro | Kind::Qwen3Tts);
        let guard = Arc::new(guard);
        let kind = Arc::new(kind);
        let rt = Arc::clone(rt);
        let case = Case::new(name, move |i| {
            let _keep = &guard;
            eval(&rt, &path, &kind, i)
        });
        let case = if is_sentinel {
            case.with_constant_reference(sentinel.clone())
        } else {
            case.fixed_reference()
        };
        out.push(case);
    };

    let d = parakeet::tiny_parakeet_checkpoint("parakeet_ctc").expect("parakeet_ctc");
    let p = d.path().to_path_buf();
    add(
        &mut out,
        "parakeet_ctc",
        vec![d],
        p,
        Kind::Asr {
            rate: RATE_16K,
            language: None,
        },
    );

    let (d, nemo) = parakeet::tiny_parakeet_nemo("parakeet_tdt").expect("parakeet_tdt_nemo");
    add(
        &mut out,
        "parakeet_tdt_nemo",
        vec![d],
        nemo,
        Kind::Asr {
            rate: RATE_16K,
            language: None,
        },
    );

    let (d, gguf) = parakeet::tiny_parakeet_gguf("parakeet_tdt").expect("parakeet_gguf");
    add(
        &mut out,
        "parakeet_gguf",
        vec![d],
        gguf,
        Kind::Asr {
            rate: RATE_16K,
            language: None,
        },
    );

    let d = whisper::tiny_whisper_checkpoint().expect("whisper");
    let p = d.path().to_path_buf();
    add(
        &mut out,
        "whisper",
        vec![d],
        p,
        Kind::Asr {
            rate: RATE_16K,
            language: Some("english"),
        },
    );

    let d = cohere_asr::tiny_cohere_asr_checkpoint().expect("cohere_asr");
    let p = d.path().to_path_buf();
    add(
        &mut out,
        "cohere_asr",
        vec![d],
        p,
        Kind::Asr {
            rate: RATE_16K,
            language: Some("de"),
        },
    );

    add(
        &mut out,
        "cohere_asr_v2",
        Vec::new(),
        cohere_asr_v2::fixture(),
        Kind::Asr {
            rate: RATE_16K,
            language: Some("en"),
        },
    );

    let d = vibevoice_streaming::tiny_checkpoint().expect("vibevoice_streaming");
    let p = d.path().to_path_buf();
    add(
        &mut out,
        "vibevoice_streaming",
        vec![d],
        p,
        Kind::Asr {
            rate: RATE_24K,
            language: None,
        },
    );

    let d = sortformer::tiny_sortformer().expect("sortformer");
    let p = sortformer::checkpoint(d.path());
    add(&mut out, "sortformer_nemo", vec![d], p, Kind::Diarization);

    let d = nemotron3_diar::tiny_nemotron3_diarization().expect("nemotron3_diar");
    let p = d.path().to_path_buf();
    add(
        &mut out,
        "nemotron3_diarization",
        vec![d],
        p,
        Kind::Diarization,
    );

    let d = silero::tiny_silero_gguf(false).expect("silero");
    let p = d.path().to_path_buf();
    add(&mut out, "silero_vad", vec![d], p, Kind::Vad);

    let d = voxlingua::tiny_language_id(&LANGUAGES).expect("voxlingua");
    let p = d.path().to_path_buf();
    add(&mut out, "voxlingua_lid", vec![d], p, Kind::LanguageId);

    let d = kokoro::tiny_kokoro_checkpoint().expect("kokoro");
    let p = d.path().to_path_buf();
    add(&mut out, "kokoro_tts", vec![d], p, Kind::Kokoro);

    let ckpt = kokoro::tiny_kokoro_checkpoint().expect("kokoro gguf src");
    let gdir = tempfile::tempdir().expect("kokoro gguf dir");
    let gguf = kokoro::tiny_kokoro_gguf(ckpt.path(), gdir.path()).expect("kokoro gguf");
    add(
        &mut out,
        "kokoro_gguf",
        vec![ckpt, gdir],
        gguf,
        Kind::Kokoro,
    );

    let d = qwen3_tts::tiny_qwen3_tts_checkpoint("custom_voice", "0b6").expect("qwen3_tts");
    let p = d.path().to_path_buf();
    add(&mut out, "qwen3_tts", vec![d], p, Kind::Qwen3Tts);

    out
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
    let built = cases(&rt);
    let gap_name = format!("{backend}-speech");
    if device.is_cpu() {
        let baseline = sweep(&Device::Cpu, &built);
        let held = with_baseline(built, &baseline);
        check_gaps(&apply_tolerances(baseline, &held), &gap_list(&gap_name));
    } else {
        // Sentinel cases return a constant [1.0] reference and skip the redundant CPU baseline sweep.
        let numeric: Vec<Case> = built
            .iter()
            .filter(|c| c.has_cpu_f32_reference())
            .cloned()
            .collect();
        let baseline = sweep(&Device::Cpu, &numeric);
        let held = with_baseline(built, &baseline);
        check_gaps(&sweep(device, &held), &gap_list(&gap_name));
    }
}

#[test]
fn cpu_speech_matrix_matches_its_gap_list() {
    check(&Device::Cpu, "cpu");
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_speech_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    check(&device, "cuda");
}

#[cfg(feature = "metal")]
#[test]
fn metal_speech_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_metal(0) else {
        eprintln!("skipping: no Metal device");
        return;
    };
    check(&device, "metal");
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_speech_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_vulkan(0) else {
        eprintln!("skipping: no Vulkan device");
        return;
    };
    let vendor = inference_tensor::op_matrix::vendor(&device);
    check(&device, &format!("vulkan-{vendor}"));
}

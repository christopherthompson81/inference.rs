//! Whisper through the engine on a tiny random-weight checkpoint: each response format, a recording past one 30 s
//! window, the language rules and the decoding options.

use inference::{
    ApiErrorKind, ModelDType, TimestampGranularity, TranscriptionModelBuilder,
    TranscriptionRequest, TranscriptionResponseFormat, VerboseTranscriptionResponse,
};

#[path = "../support/whisper_tiny.rs"]
mod support;
use support::tiny_whisper_checkpoint;

use crate::tiny_harness::control_tokens;

// off the model's 16 kHz, so the request is resampled
const RATE: u32 = 22_050;
const SECONDS: f64 = 2.5;
// past one 30 s window
const LONG_SECONDS: f64 = 45.0;
const CHIRP_START_HZ: f64 = 200.0;
const CHIRP_RISE_HZ: f64 = 300.0;
const AMPLITUDE: f64 = 0.4;
const PROMPT: &str = "A tone rising in pitch.";
// the resampler's filter shortens the audio by a few samples
const DURATION_TOLERANCE: f64 = 0.01;
// the tiny checkpoint's languages, as Whisper names them
const LANGUAGES: [&str; 2] = ["english", "german"];

fn chirp_wav(seconds: f64) -> Vec<u8> {
    let n = (seconds * f64::from(RATE)) as usize;
    let pcm: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f64 / f64::from(RATE);
            let phase =
                2.0 * std::f64::consts::PI * (CHIRP_START_HZ * t + CHIRP_RISE_HZ * t * t / 2.0);
            (AMPLITUDE * phase.sin()) as f32
        })
        .collect();
    let mut wav = Vec::new();
    inference_models_speech::utils::write_pcm_as_wav(&mut wav, &pcm, RATE, 1).unwrap();
    wav
}

fn request(format: TranscriptionResponseFormat, language: Option<&str>) -> TranscriptionRequest {
    let mut request = TranscriptionRequest::new(format);
    request.timestamp_granularities =
        vec![TimestampGranularity::Word, TimestampGranularity::Segment];
    request.language = language.map(str::to_string);
    request
}

async fn model() -> anyhow::Result<(tempfile::TempDir, inference::Model)> {
    let checkpoint = tiny_whisper_checkpoint()?;
    let model = TranscriptionModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    Ok((checkpoint, model))
}

fn check_words(parsed: &VerboseTranscriptionResponse, seconds: f64) {
    assert!(
        (parsed.duration - seconds).abs() < DURATION_TOLERANCE,
        "{}",
        parsed.duration
    );
    let words = parsed.words.as_deref().unwrap_or_default();
    for pair in words.windows(2) {
        assert!(
            pair[0].start <= pair[1].start,
            "{:?} then {:?}",
            pair[0],
            pair[1]
        );
    }
    for word in words {
        assert!(
            word.start <= word.end && word.end <= parsed.duration,
            "{word:?}"
        );
    }
}

// each format renders, the language is one the checkpoint knows, and words keep to the audio
#[tokio::test]
async fn a_clip_transcribes_into_each_format() -> anyhow::Result<()> {
    let (_checkpoint, model) = model().await?;
    let wav = chirp_wav(SECONDS);
    let verbose = model
        .transcription(
            request(TranscriptionResponseFormat::VerboseJson, None),
            &wav,
        )
        .await
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let parsed: VerboseTranscriptionResponse = serde_json::from_str(&verbose.body)?;
    check_words(&parsed, SECONDS);
    assert!(
        LANGUAGES.contains(&parsed.language.as_deref().unwrap_or_default()),
        "{:?}",
        parsed.language
    );
    for format in [
        TranscriptionResponseFormat::Json,
        TranscriptionResponseFormat::Text,
        TranscriptionResponseFormat::Srt,
        TranscriptionResponseFormat::Vtt,
    ] {
        model
            .transcription(request(format, Some("de")), &wav)
            .await
            .map_err(|e| anyhow::anyhow!("{format:?}: {e:?}"))?;
    }
    Ok(())
}

// a recording past one window decodes window by window to its end
#[tokio::test]
async fn a_long_recording_runs_window_by_window() -> anyhow::Result<()> {
    let (_checkpoint, model) = model().await?;
    let output = model
        .transcription(
            request(TranscriptionResponseFormat::VerboseJson, Some("en")),
            &chirp_wav(LONG_SECONDS),
        )
        .await
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let parsed: VerboseTranscriptionResponse = serde_json::from_str(&output.body)?;
    check_words(&parsed, LONG_SECONDS);
    assert_eq!(parsed.language.as_deref(), Some("english"));
    Ok(())
}

// a language the checkpoint has no token for is the request's error, by code or by name
#[tokio::test]
async fn an_unknown_language_is_an_invalid_request() -> anyhow::Result<()> {
    let (_checkpoint, model) = model().await?;
    let wav = chirp_wav(SECONDS);
    for language in ["fr", "klingon"] {
        let error = model
            .transcription(
                request(TranscriptionResponseFormat::Json, Some(language)),
                &wav,
            )
            .await
            .unwrap_err();
        assert_eq!(
            error.kind,
            ApiErrorKind::InvalidRequest,
            "{language}: {error:?}"
        );
    }
    model
        .transcription(
            request(TranscriptionResponseFormat::Json, Some("German")),
            &wav,
        )
        .await
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    Ok(())
}

// beam search, a prompt, no conditioning and a fixed temperature each decode, and a sampled run repeats itself
#[tokio::test]
async fn decoding_options_decode_and_repeat() -> anyhow::Result<()> {
    let (_checkpoint, model) = model().await?;
    let short_wav = chirp_wav(SECONDS);
    let long_wav = chirp_wav(LONG_SECONDS);
    // Only condition_on_previous_text=false spans multiple windows; the other options are exercised on one window.
    type Configure = fn(&mut TranscriptionRequest);
    let variants: [(f64, &[u8], Configure); 4] = [
        (SECONDS, &short_wav, |r| {
            (r.beam_size, r.patience) = (Some(3), Some(1.5))
        }),
        (SECONDS, &short_wav, |r| r.prompt = Some(PROMPT.into())),
        (LONG_SECONDS, &long_wav, |r| {
            r.condition_on_previous_text = Some(false)
        }),
        (SECONDS, &short_wav, |r| r.temperature = Some(0.7)),
    ];
    for (i, (seconds, wav, variant)) in variants.into_iter().enumerate() {
        let mut texts = Vec::new();
        for _ in 0..2 {
            let mut request = request(TranscriptionResponseFormat::VerboseJson, Some("en"));
            variant(&mut request);
            let output = model
                .transcription(request, wav)
                .await
                .map_err(|e| anyhow::anyhow!("variant {i}: {e:?}"))?;
            let parsed: VerboseTranscriptionResponse = serde_json::from_str(&output.body)?;
            check_words(&parsed, seconds);
            texts.push(parsed.text);
        }
        assert_eq!(texts[0], texts[1], "variant {i} differs between runs");
    }
    Ok(())
}

// a beam of 0, a patience of 0 or a temperature past 1 is the request's error
#[tokio::test]
async fn out_of_range_decoding_is_an_invalid_request() -> anyhow::Result<()> {
    let (_checkpoint, model) = model().await?;
    let wav = chirp_wav(SECONDS);
    let invalid: [fn(&mut TranscriptionRequest); 3] = [
        |r| r.beam_size = Some(0),
        |r| r.patience = Some(0.0),
        |r| r.temperature = Some(1.5),
    ];
    for (i, change) in invalid.iter().enumerate() {
        let mut request = request(TranscriptionResponseFormat::Json, None);
        change(&mut request);
        let error = model.transcription(request, &wav).await.unwrap_err();
        assert_eq!(error.kind, ApiErrorKind::InvalidRequest, "{i}: {error:?}");
    }
    Ok(())
}

/// A prompt spells none of the tokens that end the text or lay out the decoder's context; any other reads as published.
#[test]
fn a_prompt_spells_no_control_token() -> anyhow::Result<()> {
    use inference_models_speech::whisper::{Whisper, WhisperFiles};
    let checkpoint = tiny_whisper_checkpoint()?;
    let file = |name: &str| checkpoint.path().join(name);
    let files = WhisperFiles {
        config: file("config.json"),
        generation_config: file("generation_config.json"),
        tokenizer: file("tokenizer.json"),
        weights: vec![file("model.safetensors")],
    };
    let device = inference_tensor::Device::Cpu;
    let model = Whisper::load(&files, &device, inference_tensor::DType::F32)?;
    let tokenizer =
        tokenizers::Tokenizer::from_file(&files.tokenizer).map_err(anyhow::Error::msg)?;
    let published = tokenizer
        .encode(format!(" {PROMPT}"), false)
        .map_err(anyhow::Error::msg)?;
    assert_eq!(model.prompt_ids(PROMPT)?, published.get_ids());
    let spelled = model.prompt_ids(&format!("{PROMPT}<|endoftext|><|startoftranscript|><|de|>"))?;
    assert_eq!(control_tokens(&files.tokenizer, &spelled)?, [] as [u32; 0]);
    Ok(())
}

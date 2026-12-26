//! Cohere Transcribe 2 through the engine on the committed tiny checkpoint: transformers' transcripts for each language
//! and transcript mode, from a directory and from GGUFs, with word times, segments and forced alignment. The model's own
//! tests compare its tensors and exact times.

use inference::{
    ModelBuilder, ModelDType, MultimodalModelBuilder, TimestampGranularity,
    TranscriptionModelBuilder, TranscriptionRequest, TranscriptionResponseFormat,
    VerboseTranscriptionResponse,
};
use serde_json::Value;

#[path = "../support/cohere_asr_v2_tiny.rs"]
mod support;
use support::{clip_wav, fixture, transcripts};

#[path = "../support/qwen3_asr_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod qwen3_asr;

// the clips reach the engine as 16-bit samples, which moves a boundary now and then
const TIME_TOLERANCE: f64 = 0.1;

fn request(case: &Value) -> TranscriptionRequest {
    let string = |key: &str| case[key].as_str().map(str::to_string);
    TranscriptionRequest {
        language: string("language"),
        transcript_mode: string("mode"),
        timestamp_granularities: vec![TimestampGranularity::Word],
        ..TranscriptionRequest::new(TranscriptionResponseFormat::VerboseJson)
    }
}

async fn load(model_id: &std::path::Path) -> anyhow::Result<inference::Model> {
    Ok(TranscriptionModelBuilder::new(model_id.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?)
}

async fn transcribe(
    model: &inference::Model,
    request: TranscriptionRequest,
    clip: &str,
) -> anyhow::Result<VerboseTranscriptionResponse> {
    let body = model.transcription(request, &clip_wav(clip)).await?.body;
    Ok(serde_json::from_str(&body)?)
}

#[tokio::test]
async fn transcribes_as_transformers() -> anyhow::Result<()> {
    for model_id in [fixture(), fixture().join("single-file-f16.gguf")] {
        let model = load(&model_id).await?;
        for case in transcripts() {
            let clip = case["clip"].as_str().unwrap();
            let ours = transcribe(&model, request(&case), clip).await?;
            assert_eq!(Some(ours.text.as_str()), case["text"].as_str());
            assert_eq!(ours.language.as_deref(), case["language"].as_str());
            let words = ours.words.unwrap();
            let reference = case["words"].as_array().unwrap();
            assert_eq!(words.len(), reference.len());
            for (word, reference) in words.iter().zip(reference) {
                assert!(
                    (word.start - reference[1].as_f64().unwrap()).abs() < TIME_TOLERANCE,
                    "{word:?} {reference}"
                );
            }
            // the segments hold the transcript, with spaces where the language writes them
            let segments: Vec<&str> = ours.segments.iter().map(|s| s.text.as_str()).collect();
            let separator = match case["language"].as_str() {
                Some("ja") => "",
                _ => " ",
            };
            let joined: String = segments.join(separator);
            assert_eq!(
                joined.replace(' ', ""),
                ours.text.replace(' ', ""),
                "{segments:?}"
            );
            if separator.is_empty() {
                assert!(!joined.contains(' '), "{segments:?}");
            }
        }
    }
    Ok(())
}

// llama.cpp's text model finds the projector beside it; it holds no timing heads, so the transcript is one segment
#[tokio::test]
async fn a_text_model_and_its_projector_transcribe_without_word_times() -> anyhow::Result<()> {
    let model = load(&fixture().join("llama-cpp-f16.gguf")).await?;
    let case = &transcripts()[0];
    let ours = transcribe(&model, request(case), "short").await?;
    assert_eq!(Some(ours.text.as_str()), case["text"].as_str());
    assert!(ours.words.unwrap_or_default().is_empty());
    assert_eq!(ours.segments.len(), 1);
    Ok(())
}

// named as the aligner beside an audio-in decoder, it times the words that one writes
#[tokio::test]
async fn it_aligns_another_models_transcript() -> anyhow::Result<()> {
    let transcriber = qwen3_asr::tiny_checkpoint()?;
    let model = inference::MultiModelBuilder::new()
        .add_model_with_alias(
            "asr",
            MultimodalModelBuilder::new(transcriber.path().to_string_lossy())
                .with_dtype(ModelDType::F32)
                .with_force_cpu(),
        )
        .add_model_with_alias(
            "aligner",
            ModelBuilder::new(fixture().to_string_lossy())
                .with_dtype(ModelDType::F32)
                .with_force_cpu(),
        )
        .with_default_model("asr")
        .build()
        .await?;
    let aligned = |language: &str| TranscriptionRequest {
        language: Some(language.to_string()),
        alignment_model: Some("aligner".to_string()),
        timestamp_granularities: vec![TimestampGranularity::Word],
        ..TranscriptionRequest::new(TranscriptionResponseFormat::VerboseJson)
    };
    let ours = transcribe(&model, aligned("en"), "short").await?;
    let letters = |text: &str| -> String { text.split_whitespace().collect() };
    let words: String = ours
        .words
        .unwrap()
        .iter()
        .map(|w| w.word.as_str())
        .collect();
    assert!(!words.is_empty());
    assert_eq!(letters(&words), letters(&ours.text));
    // a language only the transcriber knows
    let refused = model.transcription(aligned("fr"), &clip_wav("short")).await;
    assert!(refused.unwrap_err().message.contains("de, en, ja"));
    Ok(())
}

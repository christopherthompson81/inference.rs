//! Whether `/v1/models` says a speech recognition model transcribes live, held against whether it opens a session.

use std::path::Path;

use inference::{
    ApiErrorKind, LanguageIdModelBuilder, Model, ModelBuilder, ModelDType, MultimodalModelBuilder,
    TranscriptionModelBuilder, TranscriptionSessionRequest, VoiceActivityModelBuilder,
};

#[macro_use]
#[path = "../support/concurrent_cases.rs"]
mod concurrent_cases;
#[path = "../support/cohere_asr_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod cohere_asr;
#[path = "../support/cohere_asr_v2_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod cohere_asr_v2;
#[path = "../support/llama_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod llama;
#[path = "../support/parakeet_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod parakeet;
#[path = "../support/qwen3_asr_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod qwen3_asr;
#[path = "../support/silero_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod silero;
#[path = "../support/vibevoice_streaming_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod vibevoice_streaming;
#[path = "../support/voxlingua_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod voxlingua;
#[path = "../support/voxtral_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod voxtral_realtime;
#[path = "../support/whisper_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod whisper;

const RATE: u32 = 16_000;

/// The card's `transcription` section is `expected`, and only a model whose section says it streams opens a session.
async fn assert_streams(model: &Model, expected: Option<bool>) -> anyhow::Result<()> {
    let card = serde_json::to_value(model.models()?.data.swap_remove(0))?;
    let section = expected.map(|streams| serde_json::json!({ "streams": streams }));
    assert_eq!(card.get("transcription"), section.as_ref(), "{card}");
    let opened = model
        .transcription_session(TranscriptionSessionRequest::new(RATE))
        .await;
    assert_eq!(opened.is_ok(), expected == Some(true), "{card}");
    if let Err(refused) = opened {
        assert_eq!(refused.kind, ApiErrorKind::InvalidRequest, "{refused}");
    }
    Ok(())
}

async fn recogniser(dir: &Path) -> anyhow::Result<Model> {
    Ok(TranscriptionModelBuilder::new(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?)
}

async fn multimodal(dir: &Path) -> anyhow::Result<Model> {
    Ok(MultimodalModelBuilder::new(dir.to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?)
}

async fn a_model_that_transcribes_live_says_so() -> anyhow::Result<()> {
    let nemotron = parakeet::tiny_parakeet_checkpoint("nemotron_asr_streaming")?;
    let vibevoice = vibevoice_streaming::tiny_checkpoint()?;
    for dir in [&nemotron, &vibevoice] {
        assert_streams(&recogniser(dir.path()).await?, Some(true)).await?;
    }
    Ok(())
}

async fn a_model_that_transcribes_whole_recordings_says_so() -> anyhow::Result<()> {
    let parakeet = parakeet::tiny_parakeet_checkpoint("parakeet_tdt")?;
    let whisper = whisper::tiny_whisper_checkpoint()?;
    let cohere = cohere_asr::tiny_cohere_asr_checkpoint()?;
    for dir in [
        parakeet.path(),
        whisper.path(),
        cohere.path(),
        &cohere_asr_v2::fixture(),
    ] {
        assert_streams(&recogniser(dir).await?, Some(false)).await?;
    }
    // a decoder that transcribes, served as a multimodal model
    let decoder = qwen3_asr::tiny_checkpoint()?;
    assert_streams(&multimodal(decoder.path()).await?, Some(false)).await
}

async fn a_model_that_does_not_transcribe_has_no_section() -> anyhow::Result<()> {
    let vad = silero::tiny_silero_gguf(false)?;
    let model = VoiceActivityModelBuilder::new(vad.path().to_string_lossy())
        .with_force_cpu()
        .build()
        .await?;
    assert_streams(&model, None).await?;

    let identifier = voxlingua::tiny_language_id(&[("de", "German"), ("en", "English")])?;
    let model = LanguageIdModelBuilder::new(identifier.path().to_string_lossy())
        .with_force_cpu()
        .build()
        .await?;
    assert_streams(&model, None).await?;

    // its name aside, it takes audio in chat requests only
    let chat = voxtral_realtime::consolidated_checkpoint()?;
    assert_streams(&multimodal(chat.path()).await?, None).await?;

    let text = llama::tiny_llama_checkpoint()?;
    let model = ModelBuilder::new(text.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    assert_streams(&model, None).await
}

concurrent_cases!(
    concurrent_cases,
    [
        a_model_that_transcribes_live_says_so: 0,
        a_model_that_transcribes_whole_recordings_says_so: 0,
        a_model_that_does_not_transcribe_has_no_section: 0,
    ]
);

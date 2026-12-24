//! A video file reaching the tiny Qwen omni thinkers of `small_vlm_tiny` through the chat request: its frames alone,
//! or with its own sound where `mm_processor_kwargs` asks for it.

use std::path::Path;
use std::process::Command;

use base64::Engine;
use inference::{
    EncodedKind, Model, ModelDType, MultimodalModelBuilder, RequestBuilder, TextMessageRole,
};

const QUESTION: &str = "Look";
const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/small_vlm_tiny");
// two frames a second, two to a grid of 144 tokens each, between two marks
const SEEN: usize = 3 * 144 + 2;
// what each model makes of 300 mel frames, and the two marks around them
const SOUNDS: [(&str, usize); 2] = [("qwen2_5_omni", 75 + 2), ("qwen3_omni", 39 + 2)];

/// Three seconds of 112x112 at ten frames a second, or nothing without ffmpeg.
pub(crate) fn video(sound: bool) -> anyhow::Result<Option<String>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("clip.mkv");
    let mut command = Command::new("ffmpeg");
    let source = |command: &mut Command, source: &str| {
        command.args(["-f", "lavfi", "-t", "3", "-i", source]);
    };
    command.args(["-v", "error"]);
    source(&mut command, "testsrc=size=112x112:rate=10");
    if sound {
        source(&mut command, "sine=frequency=440:sample_rate=16000");
    }
    command
        .args(["-c:v", "ffv1", "-c:a", "pcm_s16le"])
        .arg(&path);
    match command.status() {
        Ok(status) => anyhow::ensure!(status.success(), "ffmpeg made no clip"),
        Err(_) => return Ok(None),
    }
    let bytes = base64::engine::general_purpose::STANDARD.encode(std::fs::read(path)?);
    Ok(Some(format!("data:video/x-matroska;base64,{bytes}")))
}

pub(crate) async fn prompt_tokens(
    model: &Model,
    video: &str,
    with_sound: bool,
) -> anyhow::Result<usize> {
    let mut request = RequestBuilder::new()
        .add_media_url_message(
            TextMessageRole::User,
            QUESTION,
            EncodedKind::Video,
            vec![video.to_string()],
        )
        .set_sampler_max_len(1);
    if with_sound {
        let kwargs = [("use_audio_in_video".to_string(), true.into())];
        request.request_mut().mm_processor_kwargs = Some(kwargs.into());
    }
    Ok(model.send_chat_request(request).await?.usage.prompt_tokens)
}

#[tokio::test]
async fn a_video_is_heard_where_the_request_asks() -> anyhow::Result<()> {
    let (Some(heard), Some(silent)) = (video(true)?, video(false)?) else {
        eprintln!("skipped: no ffmpeg");
        return Ok(());
    };
    for (name, sound_tokens) in SOUNDS {
        let model = MultimodalModelBuilder::new(Path::new(FIXTURES).join(name).to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .build()
            .await?;
        let text = RequestBuilder::new()
            .add_message(TextMessageRole::User, QUESTION)
            .set_sampler_max_len(1);
        let text = model.send_chat_request(text).await?.usage.prompt_tokens;
        let seen = prompt_tokens(&model, &heard, false).await?;
        assert_eq!(seen, text + SEEN, "{name}");
        assert_eq!(prompt_tokens(&model, &silent, false).await?, seen, "{name}");
        assert_eq!(
            prompt_tokens(&model, &heard, true).await?,
            seen + sound_tokens,
            "{name}"
        );
        assert!(prompt_tokens(&model, &silent, true).await.is_err());
    }
    let vl = MultimodalModelBuilder::new(format!("{FIXTURES}/dots_ocr"))
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let refused = prompt_tokens(&vl, &heard, true).await.unwrap_err();
    assert!(
        format!("{refused:#}").contains("audio of a video"),
        "{refused:#}"
    );
    Ok(())
}

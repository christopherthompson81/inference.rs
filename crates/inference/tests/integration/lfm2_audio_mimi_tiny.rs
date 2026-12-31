//! The tiny LFM2-Audio of `lfm2_audio_tiny` with its first release's codec, Mimi, in place of LFM2.5-Audio's detokenizer:
//! what it says and answers against LiquidAI's `liquid_audio` (scripts/lfm2_audio_mimi_reference.py regenerates the fixture).

use std::path::Path;

use inference::{
    AudioResponseFormat, ModelDType, RequestBuilder, SpeechGenerationRequest, SpeechGenerationSpec,
    SpeechLoaderType, SpeechModelBuilder, TextMessageRole,
};
use inference_models_speech::SpeechOptions;
use inference_models_ssm::lfm2_audio::speech::{Frames, Lfm2AudioSpeaker};
use inference_nn::loaders::MIMI_FILE;
use inference_tensor::{DType, safetensors};

use crate::{
    lfm2_audio_reply_tiny::{
        SAMPLES_PER_FRAME, SPEECH_TENSORS, assert_a_uqff_speaks, assert_replies, clip, load,
        replies, replying_checkpoint, request,
    },
    lfm2_audio_tiny::{
        CPU_SPEECH_TOL, CUDA_SPEECH_TOL, DETOKENIZER, FIXTURES, LongRun, SPEECH_VISIBLE,
        check_frames, speaking_checkpoint, speech,
    },
    lfm2_bidirectional_tiny::devices,
    speech_drawn::{Weight, drawn, samples_off_by},
};

// of the largest sample; the other GELU moves one by 2e-5
const CPU_CODEC_TOL: f32 = 1e-5;
const SPLITS: [usize; 4] = [1, 5, 12, 1000];

#[derive(serde::Deserialize)]
struct Mimi {
    weights: Vec<Weight>,
    /// added to each `cluster_usage` drawn
    usage: f64,
    /// the samples of the frames in speech.json, and of each reply's in replies.json, by their strides
    speech: Vec<f32>,
    replies: Vec<Vec<f32>>,
    /// past the transformer's window
    long: LongRun,
    wrong: std::collections::BTreeMap<String, f32>,
}

fn mimi() -> anyhow::Result<Mimi> {
    let path = Path::new(FIXTURES).join("mimi.json");
    let mimi: Mimi = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    for (mistake, by) in &mimi.wrong {
        anyhow::ensure!(*by > SPEECH_VISIBLE, "the fixture hides {mistake}: {by}");
    }
    Ok(mimi)
}

impl Mimi {
    fn write(&self, checkpoint: &Path) -> anyhow::Result<()> {
        let mut tensors = drawn(&self.weights)?;
        for (name, tensor) in &mut tensors {
            if name.ends_with("cluster_usage") {
                *tensor = (&*tensor + self.usage)?;
            }
        }
        safetensors::save(&tensors, checkpoint.join(MIMI_FILE))?;
        Ok(())
    }
}

fn drop_detokenizer(checkpoint: &Path) -> std::io::Result<()> {
    std::fs::remove_dir_all(checkpoint.join(DETOKENIZER))
}

#[test]
fn mimi_says_what_the_published_code_says() -> anyhow::Result<()> {
    let (speech, mimi) = (speech()?, mimi()?);
    let checkpoint = speaking_checkpoint(&speech)?;
    mimi.write(checkpoint.path())?;
    let samples = |speaker: &Lfm2AudioSpeaker, frames: &Frames, stride, expected: &[f32]| {
        samples_off_by(&speaker.samples(frames)?, stride, expected)
    };
    for device in devices() {
        let load = || Lfm2AudioSpeaker::load(checkpoint.path(), DType::F32, &device);
        // LFM2.5-Audio ships both, and speaks through its own detokenizer
        if checkpoint.path().join(DETOKENIZER).exists() {
            let off = samples(&load()?, &speech.frames, speech.stride, &speech.samples)?;
            assert!(off < CPU_SPEECH_TOL, "the detokenizer off by {off}");
            drop_detokenizer(checkpoint.path())?;
        }
        let tol = match device.is_cpu() {
            true => CPU_CODEC_TOL,
            false => CUDA_SPEECH_TOL,
        };
        let speaker = load()?;
        let options = SpeechOptions {
            voice: Some(speech.voice.clone()),
            ..SpeechOptions::default()
        };
        let prompt = speaker.prompt_ids(&speech.text, &options)?;
        check_frames(&speaker, &prompt, &speech.frames)?;
        let off = samples(&speaker, &speech.frames, speech.stride, &mimi.speech)?;
        assert!(off < tol, "{device:?} off by {off}");
        for at_once in SPLITS {
            let said = speaker.samples_by(&mimi.long.frames, at_once)?;
            let off = samples_off_by(&said, mimi.long.stride, &mimi.long.samples)?;
            eprintln!("{device:?}: {at_once} frames at once off by {off}");
            assert!(off < tol, "{device:?} {at_once} at once off by {off}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn mimi_replies_are_what_the_published_code_says() -> anyhow::Result<()> {
    let (mut replies, mimi) = (replies()?, mimi()?);
    let checkpoint = replying_checkpoint(&replies.rows)?;
    drop_detokenizer(checkpoint.path())?;
    mimi.write(checkpoint.path())?;
    for (reply, samples) in replies.replies.iter_mut().zip(mimi.replies) {
        reply.samples = samples;
    }
    let mut devs = vec![inference_tensor::Device::Cpu];
    if cfg!(feature = "vulkan") {
        devs.extend(inference_tensor::Device::new_vulkan(0).ok());
    }
    assert_replies(
        checkpoint.path(),
        &replies.replies,
        Some(&replies.written),
        &devs,
    )
    .await
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn mimi_replies_are_what_the_published_code_says_on_cuda() -> anyhow::Result<()> {
    let Ok(cuda) = inference_tensor::Device::new_cuda(0) else {
        return Ok(());
    };
    let (mut replies, mimi) = (replies()?, mimi()?);
    let checkpoint = replying_checkpoint(&replies.rows)?;
    drop_detokenizer(checkpoint.path())?;
    mimi.write(checkpoint.path())?;
    for (reply, samples) in replies.replies.iter_mut().zip(mimi.replies) {
        reply.samples = samples;
    }
    assert_replies(
        checkpoint.path(),
        &replies.replies,
        Some(&replies.written),
        &[cuda],
    )
    .await
}

#[tokio::test]
async fn a_uqff_keeps_mimi() -> anyhow::Result<()> {
    let replies = replies()?;
    let checkpoint = replying_checkpoint(&replies.rows)?;
    drop_detokenizer(checkpoint.path())?;
    mimi()?.write(checkpoint.path())?;
    assert_a_uqff_speaks(
        checkpoint.path(),
        &replies.replies[0],
        &[MIMI_FILE],
        &SPEECH_TENSORS,
    )
    .await
}

#[tokio::test]
async fn without_a_codec_it_only_writes() -> anyhow::Result<()> {
    let (speech, replies) = (speech()?, replies()?);
    let checkpoint = speaking_checkpoint(&speech)?;
    drop_detokenizer(checkpoint.path())?;
    let model = load(checkpoint.path(), "cpu", None).await?;
    let written = model
        .send_chat_request(
            RequestBuilder::new()
                .add_message(TextMessageRole::User, "Hello there")
                .set_sampler_max_len(4),
        )
        .await?;
    assert_eq!(written.usage.completion_tokens, 4);
    let clip = clip(&Path::new(FIXTURES).join("clip.wav"))?;
    let refused = model
        .send_chat_request(request(&replies.replies[0], &clip))
        .await;
    let refused = refused.err().map(|err| err.to_string()).unwrap_or_default();
    assert!(refused.contains("text only"), "{refused}");

    let speaker = || {
        SpeechModelBuilder::new(
            checkpoint.path().to_string_lossy(),
            SpeechLoaderType::Lfm2Audio,
        )
        .with_dtype(ModelDType::F32)
        .with_generation(SpeechGenerationSpec {
            temperature: Some(0.0),
            max_tokens: Some(speech.frames.len()),
            ..SpeechGenerationSpec::default()
        })
        .with_force_cpu()
        .build()
    };
    let refused = speaker().await.err().map(|err| format!("{err:#}"));
    let refused = refused.unwrap_or_default();
    assert!(
        refused.contains(MIMI_FILE) && refused.contains(DETOKENIZER),
        "{refused}"
    );
    mimi()?.write(checkpoint.path())?;
    let request = SpeechGenerationRequest {
        voice: Some(speech.voice.clone()),
        ..SpeechGenerationRequest::new(&speech.text, AudioResponseFormat::Pcm)
    };
    let said = speaker().await?.generate_speech(request).await?;
    assert_eq!(
        said.bytes.len(),
        speech.frames.len() * SAMPLES_PER_FRAME * size_of::<i16>()
    );
    Ok(())
}

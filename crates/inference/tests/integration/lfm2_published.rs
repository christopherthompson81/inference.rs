//! LiquidAI's published LFM2.5 checkpoints against their own code: Encoder (masked-LM logits) and ColBERT (token vectors,
//! rerank scores) when `INFERENCE_TEST_LFM2_ENCODERS` is a directory `lfm2_tiny_reference.py --published` and
//! `colbert_rerank_reference.py --published` wrote goldens in, and LFM2.5-Audio's
//! speech and spoken chat replies when `INFERENCE_TEST_LFM2_AUDIO` is one `lfm2_audio_speech_reference.py --published` and
//! `lfm2_audio_reply_reference.py --published` did.

use std::path::Path;

use inference_models_speech::SpeechOptions;
use inference_models_ssm::lfm2_audio::speech::{Frames, Lfm2AudioSpeaker};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::DType;

use crate::{
    lfm2_audio_reply_tiny::{Reply, clip, load, off_by, streamed},
    lfm2_audio_tiny::check_frames,
    lfm2_bidirectional_tiny::{
        assert_matches, assert_ranks, builder, colbert_vectors, device_name, devices, golden,
        masked_lm_logits, ranked,
    },
    speech_drawn::samples_off_by,
};

const ENCODERS_ENV: &str = "INFERENCE_TEST_LFM2_ENCODERS";
// of the largest value: sixteen layers of the flash kernels' half precision
const CUDA_REL_TOL: f32 = 1e-2;
// of a sum over 32 query tokens
const SCORE_TOL: f32 = 5e-2;
const AUDIO_ENV: &str = "INFERENCE_TEST_LFM2_AUDIO";
// of the largest sample
const SPEECH_REL_TOL: f32 = 1e-2;

#[test]
fn the_published_encoders_match_their_code() -> anyhow::Result<()> {
    let Ok(root) = std::env::var(ENCODERS_ENV) else {
        eprintln!("skipping: {ENCODERS_ENV} is not set");
        return Ok(());
    };
    for (name, outputs) in [
        ("encoder", masked_lm_logits as fn(&_, &_, &_) -> _),
        ("colbert", colbert_vectors),
    ] {
        let checkpoint = Path::new(&root).join(name);
        let golden = golden(&checkpoint)?;
        for device in devices() {
            assert_matches(
                name,
                &golden,
                &device,
                CUDA_REL_TOL,
                &outputs(&checkpoint, &golden, &device)?,
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn the_published_colbert_ranks_as_its_code() -> anyhow::Result<()> {
    let Ok(root) = std::env::var(ENCODERS_ENV) else {
        eprintln!("skipping: {ENCODERS_ENV} is not set");
        return Ok(());
    };
    let checkpoint = Path::new(&root).join("colbert");
    let expected = ranked(&checkpoint.join("rerank.json"))?;
    for device in devices() {
        let model = builder(&checkpoint, &device).build().await?;
        assert_ranks(&model, &expected, SCORE_TOL).await?;
    }
    Ok(())
}

#[derive(serde::Deserialize)]
struct Spoken {
    voice: String,
    text: String,
    prompt: Vec<u32>,
    frames: Frames,
    stride: usize,
    samples: Vec<f32>,
}

#[test]
fn the_published_audio_model_speaks_as_its_code() -> anyhow::Result<()> {
    let Ok(root) = std::env::var(AUDIO_ENV) else {
        eprintln!("skipping: {AUDIO_ENV} is not set");
        return Ok(());
    };
    let root = Path::new(&root);
    let golden = std::fs::read_to_string(root.join("speech.json"))?;
    let spoken: Vec<Spoken> = serde_json::from_str(&golden)?;
    let mut failures = Vec::new();
    for device in devices() {
        let speaker = Lfm2AudioSpeaker::load(root, DType::F32, &device)?;
        for said in &spoken {
            let options = SpeechOptions {
                voice: Some(said.voice.clone()),
                ..SpeechOptions::default()
            };
            assert_eq!(speaker.prompt_ids(&said.text, &options)?, said.prompt);
            let frames = check_frames(&speaker, &said.prompt, &said.frames);
            let samples = speaker.samples(&said.frames)?;
            let off = samples_off_by(&samples, said.stride, &said.samples)?;
            eprintln!(
                "{device:?} {}: {frames:?}, samples off by {off}",
                said.voice
            );
            if frames.is_err() || off > SPEECH_REL_TOL {
                failures.push(format!("{device:?} {}: {frames:?}, {off}", said.voice));
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

#[tokio::test]
async fn the_published_audio_model_answers_as_its_code() -> anyhow::Result<()> {
    let Ok(root) = std::env::var(AUDIO_ENV) else {
        eprintln!("skipping: {AUDIO_ENV} is not set");
        return Ok(());
    };
    // SAFETY: no model is loaded yet
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let root = Path::new(&root);
    let golden = std::fs::read_to_string(root.join("replies.json"))?;
    let replies: Vec<Reply> = serde_json::from_str(&golden)?;
    let question = clip(&root.join("question.wav"))?;
    let mut failures = Vec::new();
    for device in devices() {
        let model = load(root, device_name(&device), None).await?;
        for (i, reply) in replies.iter().enumerate() {
            let started = std::time::Instant::now();
            let off = off_by(&model, reply, &question).await;
            let took = started.elapsed();
            eprintln!(
                "{device:?} reply {i}: {:?} in {took:?}",
                off.as_ref().map(|(off, _)| off)
            );
            match off {
                Ok((off, pcm)) if off < SPEECH_REL_TOL => {
                    let (_, parts, _) = streamed(&model, reply, &question).await?;
                    if parts != pcm {
                        failures.push(format!("{device:?} reply {i} streams something else"));
                    }
                }
                other => failures.push(format!("{device:?} reply {i}: {:?}", other.map(|r| r.0))),
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

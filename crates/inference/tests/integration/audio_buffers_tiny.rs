//! Audio buffers on the tiny Fish Realtime: a clip pushed in pieces while it is recorded answers as the clip sent whole.

use std::time::Duration;

use inference::{
    AudioBufferObject, AudioBufferRequest, AudioInput, EncodedKind, Engine, MemoryGpuConfig, Model,
    ModelDType, ModelOperationRequest, MultimodalMessages, MultimodalModelBuilder,
    PagedAttentionMetaBuilder, RequestBuilder, TextMessageRole,
};
use inference_api::{
    api_error::{ApiError, ApiErrorKind},
    audio_buffers::{MAX_BUFFER_SECONDS, MAX_BUFFERS_PER_OWNER},
};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::Device;

#[path = "../support/decode_graphs.rs"]
mod decode_graphs;
#[path = "../support/fish_realtime_tiny.rs"]
mod support;
#[path = "../support/traces.rs"]
mod traces;

const PROMPT: &str = "Hi";
const SAMPLE_RATE: u32 = 16_000;
const STEPS: usize = 8;
// a clip under a block, one that ends on a block, and one of several
const CLIPS: [usize; 3] = [9_001, 16_000, 70_001];
const LONG_CLIP: usize = 70_001;
// lengths no hop, block or padding divides, with a push of nothing and one of several blocks
const PIECES: [usize; 6] = [1, 1237, 0, 37_003, 399, 7001];
// as fish_realtime_tiny: the blocks' K/V go through an f16 cache on CUDA
const TOLERANCE: f32 = 3e-3;
const CONTEXT: usize = 1024;
const HEARD_METRIC: &str = "inference_heard_audio_clips_total";

fn sweep(samples: usize) -> Vec<f32> {
    let rate = f64::from(SAMPLE_RATE);
    (0..samples)
        .map(|i| {
            let t = i as f64 / rate;
            (0.3 * (2.0 * std::f64::consts::PI * (200.0 + 300.0 * t) * t).sin()) as f32
        })
        .collect()
}

fn whole(samples: usize) -> RequestBuilder {
    whole_with(samples, PROMPT)
}

fn whole_with(samples: usize, prompt: &str) -> RequestBuilder {
    let clip = AudioInput {
        samples: sweep(samples),
        sample_rate: SAMPLE_RATE,
        channels: 1,
    };
    MultimodalMessages::new()
        .add_audio_message(TextMessageRole::User, prompt, vec![clip])
        .into()
}

fn naming(buffer: &AudioBufferObject) -> RequestBuilder {
    naming_with(buffer, PROMPT)
}

fn naming_with(buffer: &AudioBufferObject, prompt: &str) -> RequestBuilder {
    RequestBuilder::new().add_media_url_message(
        TextMessageRole::User,
        prompt,
        EncodedKind::Audio,
        vec![buffer.url.clone()],
    )
}

fn builder() -> MultimodalModelBuilder {
    MultimodalModelBuilder::new(support::TINY).with_dtype(ModelDType::F32)
}

async fn cpu_model() -> anyhow::Result<Model> {
    // f16 K/V can move a random router across a tie
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    Ok(builder().with_force_cpu().build().await?)
}

async fn push_in_pieces(engine: &Engine, id: &str, mut samples: &[f32]) -> anyhow::Result<()> {
    for piece in PIECES.iter().cycle() {
        if samples.is_empty() {
            break;
        }
        let (now, later) = samples.split_at(samples.len().min(*piece));
        engine.push_audio_buffer(id, now).await?;
        samples = later;
    }
    Ok(())
}

async fn recorded(engine: &Engine, samples: usize) -> anyhow::Result<AudioBufferObject> {
    let buffer = engine
        .open_audio_buffer(AudioBufferRequest::default())
        .await?;
    push_in_pieces(engine, &buffer.id, &sweep(samples)).await?;
    Ok(engine.audio_buffer(&buffer.id).await?)
}

fn kind<T>(result: Result<T, ApiError>) -> Option<ApiErrorKind> {
    result.err().map(|error| error.kind)
}

async fn assert_answers_as_the_clip(builder: MultimodalModelBuilder) -> anyhow::Result<()> {
    let metrics = decode_graphs::recorder();
    // a cached prompt would answer for the audio
    let model = builder.with_prefix_cache_n(None).build().await?;
    for samples in CLIPS {
        let (clip, _) = traces::greedy(&model, whole(samples), STEPS).await?;
        let buffer = recorded(&model, samples).await?;
        anyhow::ensure!(!buffer.ended && buffer.sample_rate == SAMPLE_RATE);
        anyhow::ensure!(buffer.duration == samples as f64 / f64::from(SAMPLE_RATE));
        for use_of_it in 0..2 {
            decode_graphs::Counters::take(&metrics);
            let (pushed, _) = traces::greedy(&model, naming(&buffer), STEPS).await?;
            anyhow::ensure!(
                traces::close(&pushed, &clip, TOLERANCE),
                "{samples} samples, use {use_of_it}: {pushed:?} vs {clip:?}"
            );
            let heard = decode_graphs::Counters::take(&metrics).total(HEARD_METRIC, &[]);
            anyhow::ensure!(heard == 1, "{heard} clips came encoded");
        }
        anyhow::ensure!(model.audio_buffer(&buffer.id).await?.ended);
    }
    Ok(())
}

#[tokio::test]
async fn a_pushed_clip_answers_as_the_whole_one() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    assert_answers_as_the_clip(builder().with_force_cpu()).await
}

#[tokio::test]
async fn a_pushed_clip_answers_as_the_whole_one_on_cuda() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        return Ok(());
    }
    assert_answers_as_the_clip(builder()).await
}

// only paged attention keeps the recurrent state a repeated prompt starts from
#[tokio::test]
async fn a_buffer_and_its_clip_share_a_cached_prefix_on_cuda() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let paged = PagedAttentionMetaBuilder::default()
        .with_gpu_memory(MemoryGpuConfig::ContextSize(CONTEXT))
        .build()?;
    let model = MultimodalModelBuilder::new(support::TINY)
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(paged)
        .build()
        .await?;
    let buffer = recorded(&model, LONG_CLIP).await?;
    // a hit ends outside the clip, so the text fills the blocks after it
    let prompt = PROMPT.repeat(CONTEXT / 8);
    let (_, cold) = traces::greedy(&model, naming_with(&buffer, &prompt), STEPS).await?;
    let (_, warm) = traces::greedy(&model, whole_with(LONG_CLIP, &prompt), STEPS).await?;
    anyhow::ensure!(cold == 0 && warm > 0, "{cold} then {warm} cached tokens");
    Ok(())
}

#[tokio::test]
async fn a_buffer_outlives_its_models_unload() -> anyhow::Result<()> {
    let metrics = decode_graphs::recorder();
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let model = builder()
        .with_force_cpu()
        .with_prefix_cache_n(None)
        .build()
        .await?;
    let (clip, _) = traces::greedy(&model, whole(LONG_CLIP), STEPS).await?;
    let samples = sweep(LONG_CLIP);
    let (before, after) = samples.split_at(LONG_CLIP / 2);
    let buffer = model
        .open_audio_buffer(AudioBufferRequest::default())
        .await?;
    let unload = || {
        model.unload_model(ModelOperationRequest {
            model_id: buffer.model.clone(),
        })
    };
    push_in_pieces(&model, &buffer.id, before).await?;
    unload()?;
    push_in_pieces(&model, &buffer.id, after).await?;
    decode_graphs::Counters::take(&metrics);
    let (pushed, _) = traces::greedy(&model, naming(&buffer), STEPS).await?;
    anyhow::ensure!(traces::close(&pushed, &clip, TOLERANCE));
    anyhow::ensure!(decode_graphs::Counters::take(&metrics).total(HEARD_METRIC, &[]) == 1);
    // the reload holds nothing of the clip, which its request then encodes whole
    unload()?;
    let (pushed, _) = traces::greedy(&model, naming(&buffer), STEPS).await?;
    anyhow::ensure!(traces::close(&pushed, &clip, TOLERANCE));
    Ok(())
}

#[tokio::test]
async fn a_buffer_is_its_owners_alone() -> anyhow::Result<()> {
    let model = cpu_model().await?;
    let (ours, theirs) = (model.for_owner("ours"), model.for_owner("theirs"));
    let buffer = recorded(&ours, SAMPLE_RATE as usize).await?;
    let id = &buffer.id;
    let body = serde_json::json!({"model": "default", "max_tokens": 1, "messages": [{"role": "user", "content": [
        {"type": "audio_url", "audio_url": {"url": buffer.url}}, {"type": "text", "text": PROMPT}]}]})
    .to_string();
    for other in [&theirs, &*model] {
        let missing = Some(ApiErrorKind::NotFound);
        assert_eq!(kind(other.audio_buffer(id).await), missing);
        assert_eq!(kind(other.push_audio_buffer(id, &[0.0]).await), missing);
        assert_eq!(kind(other.delete_audio_buffer(id).await), missing);
        let chat = other.chat_json(body.as_bytes(), Default::default()).await;
        assert_eq!(kind(chat), missing);
    }
    // the refused request did not end it
    anyhow::ensure!(!ours.push_audio_buffer(id, &[0.0]).await?.ended);
    ours.chat_json(body.as_bytes(), Default::default()).await?;
    let late = ours.push_audio_buffer(id, &[0.0]).await;
    assert_eq!(kind(late), Some(ApiErrorKind::Conflict));
    anyhow::ensure!(ours.delete_audio_buffer(id).await?.deleted);
    let gone = ours.chat_json(body.as_bytes(), Default::default()).await;
    assert_eq!(kind(gone), Some(ApiErrorKind::NotFound));
    Ok(())
}

#[tokio::test]
async fn a_buffer_has_limits() -> anyhow::Result<()> {
    let model = cpu_model().await?;
    let invalid = Some(ApiErrorKind::InvalidRequest);
    for refused in [
        AudioBufferRequest {
            sample_rate: Some(48_000),
            ..Default::default()
        },
        AudioBufferRequest {
            expires_after_seconds: Some(0),
            ..Default::default()
        },
        AudioBufferRequest {
            expires_after_seconds: Some(3601),
            ..Default::default()
        },
    ] {
        assert_eq!(kind(model.open_audio_buffer(refused).await), invalid);
    }
    let request = AudioBufferRequest {
        sample_rate: Some(SAMPLE_RATE),
        ..Default::default()
    };
    let buffer = model.open_audio_buffer(request).await?;
    assert_eq!(
        kind(model.push_audio_buffer_pcm16(&buffer.id, &[0; 3]).await),
        invalid
    );
    let empty = model.send_chat_request(naming(&buffer)).await;
    anyhow::ensure!(empty.is_err_and(|error| error.to_string().contains("holds no audio")));
    model.push_audio_buffer(&buffer.id, &[0.0]).await?;
    let silence = vec![0.0; MAX_BUFFER_SECONDS * SAMPLE_RATE as usize];
    assert_eq!(
        kind(model.push_audio_buffer(&buffer.id, &silence).await),
        Some(ApiErrorKind::PayloadTooLarge)
    );
    assert_eq!(
        model.audio_buffer(&buffer.id).await?.duration,
        1.0 / f64::from(SAMPLE_RATE)
    );

    let owner = model.for_owner("one");
    for _ in 0..MAX_BUFFERS_PER_OWNER {
        owner.open_audio_buffer(Default::default()).await?;
    }
    assert_eq!(
        kind(owner.open_audio_buffer(Default::default()).await),
        Some(ApiErrorKind::RateLimited)
    );
    model
        .for_owner("another")
        .open_audio_buffer(Default::default())
        .await?;
    Ok(())
}

#[tokio::test]
async fn an_unused_buffer_expires() -> anyhow::Result<()> {
    const EXPIRY: u64 = 2;
    const PUSHES: usize = 2;
    let model = cpu_model().await?;
    let owner = model.for_owner("one");
    let request = AudioBufferRequest {
        expires_after_seconds: Some(EXPIRY),
        ..Default::default()
    };
    let buffer = owner.open_audio_buffer(request.clone()).await?;
    // pushes over longer than the expiry keep it
    for _ in 0..PUSHES {
        tokio::time::sleep(Duration::from_secs(EXPIRY) / 3 * 2).await;
        owner.push_audio_buffer(&buffer.id, &[0.0; 100]).await?;
    }
    for _ in 1..MAX_BUFFERS_PER_OWNER {
        owner.open_audio_buffer(request.clone()).await?;
    }
    assert!(owner.open_audio_buffer(request.clone()).await.is_err());
    tokio::time::sleep(Duration::from_secs(EXPIRY) + Duration::from_millis(500)).await;
    assert_eq!(
        kind(owner.audio_buffer(&buffer.id).await),
        Some(ApiErrorKind::NotFound)
    );
    // and the places they took are free
    owner.open_audio_buffer(request).await?;
    Ok(())
}

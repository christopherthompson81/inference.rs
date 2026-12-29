//! Audio buffers over HTTP on a tiny random-weight Fish Audio Realtime, and their refusal by a model that cannot.

use axum::{
    Router,
    body::Body,
    http::{Method, Request, StatusCode},
};
use base64::{Engine as _, prelude::BASE64_STANDARD};
use inference_server_core::inference_server_router_builder::InferenceRsServerRouterBuilder;
use serde_json::{Value, json};
use tower::ServiceExt;

use crate::{cancel::tiny_engine, chat_route::body_text, fish_support};

const ROUTE: &str = "/v1/audio/buffers";
const RATE: u32 = 16_000;
const SAMPLES: usize = 30_001;
const TONE_HZ: f32 = 440.0;
// 100 ms, which no block divides evenly with the odd sample
const PIECE: usize = 3200;
const MAX_TOKENS: usize = 6;

async fn router(engine: &inference_api::Engine) -> anyhow::Result<Router> {
    InferenceRsServerRouterBuilder::new()
        .with_engine(engine)
        .build()
        .await
}

fn tone() -> Vec<f32> {
    (0..SAMPLES)
        .map(|i| (2.0 * std::f32::consts::PI * TONE_HZ * i as f32 / RATE as f32).sin() * 0.3)
        .collect()
}

async fn send(
    app: &Router,
    method: Method,
    path: &str,
    body: impl Into<Body>,
) -> anyhow::Result<(StatusCode, Value)> {
    let request = Request::builder()
        .method(method)
        .uri(path)
        .header("content-type", "application/json")
        .body(body.into())?;
    let response = app.clone().oneshot(request).await?;
    let status = response.status();
    let body = body_text(response).await?;
    Ok((status, serde_json::from_str(&body)?))
}

async fn chat(app: &Router, url: &str) -> anyhow::Result<(StatusCode, Value)> {
    let request = json!({
        "model": "default",
        "messages": [{"role": "user", "content": [
            {"type": "audio_url", "audio_url": {"url": url}},
            {"type": "text", "text": "Hi"},
        ]}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "top_k": 1,
    });
    send(
        app,
        Method::POST,
        "/v1/chat/completions",
        request.to_string(),
    )
    .await
}

#[tokio::test(flavor = "multi_thread")]
async fn a_pushed_buffer_answers_as_its_wav() -> anyhow::Result<()> {
    let dir = fish_support::tiny_checkpoint()?;
    let engine = inference_api::Engine::load(serde_json::from_value(json!({
        "model": {"MultimodalPlain": {"model_id": dir.path().to_string_lossy(), "dtype": "f32"}},
        "runtime": {"device": "cpu"},
    }))?)
    .await?;
    let app = router(&engine).await?;

    let mut wav = Vec::new();
    inference_models_speech::utils::write_pcm_as_wav(&mut wav, &tone(), RATE, 1)?;
    // the samples the WAV holds, after its 44-byte header
    let pcm = wav[44..].to_vec();
    assert_eq!(pcm.len(), 2 * SAMPLES);

    let (status, buffer) = send(&app, Method::POST, ROUTE, "{}").await?;
    assert_eq!(status, StatusCode::OK, "{buffer}");
    assert_eq!(buffer["object"], "audio_buffer");
    assert_eq!(buffer["sample_rate"], RATE);
    let path = format!("{ROUTE}/{}", buffer["id"].as_str().unwrap());
    let append = format!("{path}/append");
    for piece in pcm.chunks(PIECE) {
        let (status, pushed) = send(&app, Method::POST, &append, piece.to_vec()).await?;
        assert_eq!(status, StatusCode::OK, "{pushed}");
    }
    let (_, buffer) = send(&app, Method::GET, &path, Body::empty()).await?;
    assert_eq!(buffer["duration"], SAMPLES as f64 / f64::from(RATE));
    assert_eq!(buffer["ended"], false);

    let (status, pushed) = chat(&app, buffer["url"].as_str().unwrap()).await?;
    assert_eq!(status, StatusCode::OK, "{pushed}");
    let data_url = format!("data:audio/wav;base64,{}", BASE64_STANDARD.encode(&wav));
    let (status, whole) = chat(&app, &data_url).await?;
    assert_eq!(status, StatusCode::OK, "{whole}");
    let text = |response: &Value| response["choices"][0]["message"].clone();
    assert_eq!(text(&pushed), text(&whole));

    let (status, late) = send(&app, Method::POST, &append, vec![0; 2]).await?;
    assert_eq!(status, StatusCode::CONFLICT, "{late}");
    assert_eq!(late["error"]["code"], "audio_buffer_ended");
    let (status, deleted) = send(&app, Method::DELETE, &path, Body::empty()).await?;
    assert_eq!(
        (status, &deleted["deleted"]),
        (StatusCode::OK, &json!(true))
    );
    let (status, _) = send(&app, Method::GET, &path, Body::empty()).await?;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, gone) = chat(&app, buffer["url"].as_str().unwrap()).await?;
    assert_eq!(status, StatusCode::NOT_FOUND, "{gone}");
    assert_eq!(gone["error"]["code"], "audio_buffer_not_found");
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn a_model_that_needs_the_whole_clip_refuses_by_name() -> anyhow::Result<()> {
    let (_dir, engine) = tiny_engine().await?;
    let app = router(&engine).await?;
    let (status, refused) = send(&app, Method::POST, ROUTE, "{}").await?;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{refused}");
    assert_eq!(refused["error"]["code"], "audio_buffers_unsupported");
    Ok(())
}

//! /v1/audio/music/stream on a tiny YuE2: a song's events, one that fails under way and one whose listener leaves.

use std::time::Duration;

use axum::{
    Router,
    body::Body,
    http::{Request, StatusCode, header},
    response::Response,
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use futures::StreamExt;
use inference_server_core::inference_server_router_builder::InferenceRsServerRouterBuilder;
use serde_json::{Value, json};
use tower::ServiceExt;

use crate::chat_route::body_text;
use crate::yue2_support::Checkpoint;

const SONG: &str = "/v1/audio/music";
const STREAM: &str = "/v1/audio/music/stream";
// a song of this many steps would take the tiny model hours
const ENDLESS_STEPS: usize = 100_000_000;
const PATIENCE: Duration = Duration::from_secs(60);
// more tokens than the tiny model reads
const LONG_LYRICS: usize = 3000;

fn asked() -> Value {
    json!({
        "model": "default",
        "prompt": "slow harp",
        "lyrics": "[Verse]\nThe tide turns\n",
        "score_mode": "off",
        "max_duration": 0.4,
        "steps": 1,
        "seed": 5,
        "response_format": "pcm",
    })
}

fn with(field: &str, value: Value) -> Value {
    let mut body = asked();
    body[field] = value;
    body
}

async fn router(dir: &tempfile::TempDir) -> anyhow::Result<Router> {
    let model_id = Checkpoint::read()?.write(dir.path())?;
    let spec = serde_json::from_value(json!({
        "model": {"Speech": {
            "model_id": model_id,
            "arch": "yue2",
            "dtype": "f32",
            "generation": {"steps": ENDLESS_STEPS},
        }},
        "runtime": {"device": "cpu"},
    }))?;
    let engine = inference_api::Engine::load(spec).await?;
    InferenceRsServerRouterBuilder::new()
        .with_engine(&engine)
        .build()
        .await
}

async fn post(app: &Router, route: &str, body: &Value) -> anyhow::Result<Response> {
    let request = Request::post(route).header(header::CONTENT_TYPE, "application/json");
    let request = request.body(Body::from(body.to_string()))?;
    Ok(app.clone().oneshot(request).await?)
}

/// Each event's name and data.
async fn events(app: &Router, body: &Value) -> anyhow::Result<Vec<(String, Value)>> {
    let response = post(app, STREAM, body).await?;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "text/event-stream"
    );
    let text = body_text(response).await?;
    let read = |event: &str| {
        let field = |name| event.lines().find_map(|line| line.strip_prefix(name));
        let (name, data) = (field("event: "), field("data: "));
        let data = serde_json::from_str(data.expect("an event's data"))?;
        Ok((name.expect("an event's name").to_string(), data))
    };
    text.split_terminator("\n\n").map(read).collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_song_streams_its_progress_and_stops_with_its_listener() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let app = router(&dir).await?;

    let listed = Request::get("/v1/models").body(Body::empty())?;
    let listed = body_text(app.clone().oneshot(listed).await?).await?;
    let listed: Value = serde_json::from_str(&listed)?;
    let takes = json!({
        "name": "YuE2",
        "empty_lyrics": true,
        "max_duration": 360.0,
        "guidance_scale": 1.0,
        "steps": ENDLESS_STEPS,
        "score_modes": ["full", "melody", "off"],
    });
    assert_eq!(listed["data"][0]["music"], takes);

    let song = post(&app, SONG, &asked()).await?;
    assert_eq!(song.status(), StatusCode::OK);
    let song = axum::body::to_bytes(song.into_body(), usize::MAX).await?;
    let told = events(&app, &asked()).await?;
    let ((last, details), before) = told.split_last().expect("events");
    let progress = |data: Value| ("progress".to_string(), data);
    // the step and the one tile of its sound
    let expected = [
        json!({"stage": "writing", "seconds_written": 0.0}),
        json!({"stage": "writing", "seconds_written": 0.4}),
        json!({"stage": "rendering", "done": 0, "total": 2}),
        json!({"stage": "rendering", "done": 1, "total": 2}),
        json!({"stage": "rendering", "done": 2, "total": 2}),
    ];
    assert_eq!(before, expected.map(progress));
    assert_eq!(last, "done");
    assert_eq!(details["finish_reason"], "length");
    let audio = details["audio"].as_str().expect("the song's audio");
    assert_eq!(STANDARD.decode(audio)?, song);

    // refused before it starts, and once it has begun
    for (body, begun) in [
        (with("max_duration", json!(361)), 0),
        (with("lyrics", json!("7".repeat(LONG_LYRICS))), 1),
    ] {
        let told = events(&app, &body).await?;
        let names = told.iter().map(|(name, _)| name.as_str());
        let expected = std::iter::repeat_n("progress", begun).chain(["error"]);
        assert!(names.eq(expected), "{told:?}");
        let error = &told[begun].1["error"];
        assert_eq!(error["type"], "invalid_request_error", "{error}");
    }
    let unknown = post(&app, STREAM, &with("voice", json!("x"))).await?;
    assert!(unknown.status().is_client_error());

    let endless = post(&app, STREAM, &with("steps", Value::Null)).await?;
    let mut endless = endless.into_body().into_data_stream();
    let rendering = async {
        while let Some(chunk) = endless.next().await {
            if String::from_utf8_lossy(&chunk?).contains("rendering") {
                return Ok(());
            }
        }
        anyhow::bail!("the song ended")
    };
    tokio::time::timeout(PATIENCE, rendering).await??;
    drop(endless);
    let next = tokio::time::timeout(PATIENCE, post(&app, SONG, &asked())).await??;
    assert_eq!(next.status(), StatusCode::OK);
    Ok(())
}

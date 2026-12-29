//! /v1/models and /v1/audio/speech on a tiny Qwen3-TTS: a client reads what the model takes from its card, and asks for it.

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use inference_server_core::inference_server_router_builder::InferenceRsServerRouterBuilder;
use serde_json::{Value, json};
use tower::ServiceExt;

use crate::chat_route::body_text;
use crate::qwen3_tts_support::{LANGUAGES, SPEAKERS, tiny_qwen3_tts_checkpoint};

const TEXT: &str = "The tide turns.";
const MAX_FRAMES: usize = 4;

async fn said(app: &axum::Router, body: Value) -> anyhow::Result<StatusCode> {
    let request = Request::post("/v1/audio/speech").header("content-type", "application/json");
    let request = request.body(Body::from(body.to_string()))?;
    Ok(app.clone().oneshot(request).await?.status())
}

#[tokio::test]
async fn a_speech_models_card_says_what_a_request_may_ask() -> anyhow::Result<()> {
    let dir = tiny_qwen3_tts_checkpoint("custom_voice", "1b7")?;
    let spec = serde_json::from_value(json!({
        "model": {"Speech": {
            "model_id": dir.path().to_string_lossy(),
            "arch": "qwen3_tts",
            "dtype": "f32",
            "generation": {"max_tokens": MAX_FRAMES},
        }},
        "runtime": {"device": "cpu"},
    }))?;
    let engine = inference_api::Engine::load(spec).await?;
    let app = InferenceRsServerRouterBuilder::new()
        .with_engine(&engine)
        .build()
        .await?;

    let listed = Request::get("/v1/models").body(Body::empty())?;
    let listed = body_text(app.clone().oneshot(listed).await?).await?;
    let listed: Value = serde_json::from_str(&listed)?;
    let takes = &listed["data"][0]["speech"];
    let expected = json!({
        "voice": "required",
        "voices": SPEAKERS,
        "blends_voices": false,
        "invents_voice": false,
        "languages": takes["languages"],
        "reference_audio": "unused",
        "reference_text": "unused",
        "instructions": "optional",
        "instruction_tags": [],
        "speed": false,
        "seed": true,
    });
    assert_eq!(*takes, expected);
    for language in LANGUAGES {
        let languages = takes["languages"].as_array().expect("a list of languages");
        assert!(languages.contains(&language.into()), "{takes}");
    }

    let asked = json!({
        "model": "default",
        "input": TEXT,
        "voice": takes["voices"][0],
        "language": takes["languages"][0],
        "instructions": "slowly",
        "seed": 1,
    });
    assert_eq!(said(&app, asked).await?, StatusCode::OK);
    let voiceless = json!({"model": "default", "input": TEXT});
    assert!(said(&app, voiceless).await?.is_client_error());
    Ok(())
}

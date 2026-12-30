//! /v1/embeddings end to end on a tiny EmbeddingGemma 2: each form of `input`, against transformers' embeddings.

use std::path::{Path, PathBuf};

use axum::{
    body::Body,
    http::{Request, StatusCode},
};
use base64::{Engine as _, prelude::BASE64_STANDARD};
use inference_server_core::inference_server_router_builder::InferenceRsServerRouterBuilder;
use serde_json::{Value, json};
use tower::ServiceExt;

use crate::chat_route::body_text;

const FIXTURE: &str = "../inference/tests/fixtures/embedding_gemma2_tiny";
const TEXT_MODEL: &str = "text-embedder";
const TEXT_MODEL_FILES: [&str; 6] = [
    "modules.json",
    "1_Pooling/config.json",
    "2_Normalize/config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
];
const TOL: f64 = 2e-5;

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE)
}

/// The fixture without its towers.
fn text_model(dir: &Path) -> anyhow::Result<PathBuf> {
    let model = dir.join(TEXT_MODEL);
    for file in TEXT_MODEL_FILES {
        let to = model.join(file);
        std::fs::create_dir_all(to.parent().expect("a file in the model"))?;
        std::fs::copy(fixture().join(file), to)?;
    }
    let config = std::fs::read_to_string(fixture().join("config.json"))?;
    let mut config: Value = serde_json::from_str(&config)?;
    for tower in ["vision_config", "audio_config"] {
        config[tower] = Value::Null;
    }
    std::fs::write(model.join("config.json"), config.to_string())?;
    Ok(model)
}

async fn router(dir: &Path) -> anyhow::Result<axum::Router> {
    let spec = serde_json::from_value(json!({
        "model": {"Embedding": {"model_id": dir.to_string_lossy(), "dtype": "f32"}},
        "runtime": {"device": "cpu"},
    }))?;
    let engine = inference_api::Engine::load(spec).await?;
    InferenceRsServerRouterBuilder::new()
        .with_engine(&engine)
        .build()
        .await
}

async fn embed(app: &axum::Router, input: &Value) -> anyhow::Result<(StatusCode, Value)> {
    let body = json!({"model": "default", "input": input}).to_string();
    let request = Request::post("/v1/embeddings").header("content-type", "application/json");
    let response = (app.clone().oneshot(request.body(Body::from(body))?)).await?;
    let status = response.status();
    Ok((status, serde_json::from_str(&body_text(response).await?)?))
}

async fn embedded(app: &axum::Router, input: &Value) -> anyhow::Result<Value> {
    let (status, reply) = embed(app, input).await?;
    anyhow::ensure!(status == StatusCode::OK, "{status}: {reply}");
    Ok(reply)
}

/// The message of the invalid request error `input` gets.
async fn refused(app: &axum::Router, input: &Value) -> anyhow::Result<String> {
    let (status, reply) = embed(app, input).await?;
    anyhow::ensure!(status == StatusCode::BAD_REQUEST, "{status}: {reply}");
    Ok(reply["error"]["message"].as_str().unwrap_or("").to_string())
}

fn data(name: &str) -> anyhow::Result<String> {
    Ok(BASE64_STANDARD.encode(std::fs::read(fixture().join(name))?))
}

/// A golden part as a chat message's content part.
fn part(golden: &Value) -> anyhow::Result<Value> {
    if let Some(text) = golden.get("text") {
        return Ok(json!({"type": "text", "text": text}));
    }
    if let Some(name) = golden["image"].as_str() {
        let url = format!("data:image/png;base64,{}", data(name)?);
        return Ok(json!({"type": "image_url", "image_url": {"url": url}}));
    }
    let clip = data(golden["audio"].as_str().expect("a clip"))?;
    Ok(json!({"type": "input_audio", "input_audio": {"data": clip, "format": "wav"}}))
}

fn golden() -> anyhow::Result<Vec<Value>> {
    let path = fixture().join("golden.json");
    Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
}

fn difference(ours: &Value, expected: &Value) -> f64 {
    let (ours, expected) = (ours.as_array().unwrap(), expected.as_array().unwrap());
    assert_eq!(ours.len(), expected.len());
    (ours.iter().zip(expected))
        .map(|(a, b)| (a.as_f64().unwrap() - b.as_f64().unwrap()).abs())
        .fold(0., f64::max)
}

#[tokio::test(flavor = "multi_thread")]
async fn each_item_of_parts_gets_its_embedding() -> anyhow::Result<()> {
    let app = router(&fixture()).await?;
    let golden = golden()?;
    let mut input = Vec::new();
    for case in &golden {
        let parts = case["parts"].as_array().expect("parts");
        // a text alone also shows that a list may hold plain strings beside items of parts
        input.push(match parts.as_slice() {
            [part] if part.get("text").is_some() => part["text"].clone(),
            _ => Value::Array(parts.iter().map(part).collect::<anyhow::Result<_>>()?),
        });
    }
    let reply = embedded(&app, &Value::Array(input)).await?;
    let data = reply["data"].as_array().expect("data");
    assert_eq!(data.len(), golden.len());
    for (index, (ours, case)) in data.iter().zip(&golden).enumerate() {
        assert_eq!(ours["index"], index);
        let off = difference(&ours["embedding"], &case["embedding"]);
        assert!(off < TOL, "item {index}: off by {off}");
    }
    let tokens: u64 = (golden.iter())
        .map(|case| case["tokens"].as_u64().unwrap())
        .sum();
    assert_eq!(reply["usage"]["prompt_tokens"], tokens);
    assert_eq!(reply["usage"]["total_tokens"], tokens);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn texts_embed_alike_in_every_form() -> anyhow::Result<()> {
    let app = router(&fixture()).await?;
    let golden = golden()?;
    let texts: Vec<_> = (golden.iter())
        .filter(|case| {
            case["parts"]
                .as_array()
                .is_some_and(|parts| parts.len() == 1)
        })
        .filter(|case| case["parts"][0].get("text").is_some())
        .collect();
    let plain: Vec<_> = (texts.iter())
        .map(|case| case["parts"][0]["text"].clone())
        .collect();
    let list = embedded(&app, &json!(plain)).await?;
    for (index, (case, text)) in texts.iter().zip(&plain).enumerate() {
        let part = part(&case["parts"][0])?;
        for input in [json!(text), json!([[part]])] {
            let alone = embedded(&app, &input).await?;
            assert_eq!(alone["usage"]["prompt_tokens"], case["tokens"]);
            let alone = &alone["data"][0]["embedding"];
            assert!(difference(alone, &case["embedding"]) < TOL, "{input}");
            assert!(difference(alone, &list["data"][index]["embedding"]) < TOL);
        }
    }
    let words = json!([{"type": "text", "text": "the cat "}, {"type": "text", "text": "sat"}]);
    let joined = embedded(&app, &json!([words])).await?;
    let whole = embedded(&app, &json!("the cat sat")).await?;
    assert_eq!(joined["data"], whole["data"]);

    let tokens = embedded(&app, &json!([2, 30, 31, 1])).await?;
    let batch = embedded(&app, &json!([[2, 30, 31, 1], [2, 40, 1]])).await?;
    assert_eq!(batch["data"].as_array().map(Vec::len), Some(2));
    let off = difference(
        &tokens["data"][0]["embedding"],
        &batch["data"][0]["embedding"],
    );
    assert!(off < TOL, "off by {off}");
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn inputs_that_are_not_items_are_refused() -> anyhow::Result<()> {
    let app = router(&fixture()).await?;
    let text = json!({"type": "text", "text": "the cat"});
    let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
    let video = json!({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}});
    for (input, expected) in [
        (text.clone(), "a content part is not an item"),
        (json!([text, image]), "a content part is not an item"),
        (json!(["the hill", text]), "a content part is not an item"),
        (
            json!(["the hill", []]),
            "input item 1: the item has no parts",
        ),
        (json!([]), "at least one entry"),
        (
            json!(["the hill", 3]),
            "expected a string, a list of strings",
        ),
        (
            json!(["the hill", [text, image]]),
            "input item 1: Failed to parse image resource",
        ),
        (json!([[video]]), "text, image and audio parts only"),
        (
            json!([[{"type": "image_url"}]]),
            "must have `image_url` key",
        ),
        (
            json!([[{"type": "picture"}]]),
            "to be one of `text`, `image_url`",
        ),
    ] {
        let message = refused(&app, &input).await?;
        assert!(message.contains(expected), "{input}: {message}");
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn a_text_model_refuses_media_by_name() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let app = router(&text_model(dir.path())?).await?;
    let text = json!({"type": "text", "text": "the cat"});
    for (golden, encoder) in [
        (json!({"image": "wide.png"}), "no image encoder"),
        (json!({"audio": "short.wav"}), "no audio encoder"),
    ] {
        let message = refused(&app, &json!(["the hill", [text, part(&golden)?]])).await?;
        assert!(message.contains(encoder), "{message}");
        assert!(message.contains(TEXT_MODEL), "{message}");
    }
    let parts = embedded(&app, &json!([[text]])).await?;
    let plain = embedded(&app, &json!("the cat")).await?;
    assert_eq!(parts["data"], plain["data"]);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn a_shorter_vector_is_asked_in_dimensions() -> anyhow::Result<()> {
    const LENGTH: usize = 8;
    let dir = tempfile::tempdir()?;
    let model = text_model(dir.path())?;
    let ask = async |app: &axum::Router, dimensions: usize| -> anyhow::Result<_> {
        let body = json!({"model": "default", "input": "the cat", "dimensions": dimensions});
        let request = Request::post("/v1/embeddings").header("content-type", "application/json");
        let request = request.body(Body::from(body.to_string()))?;
        let response = app.clone().oneshot(request).await?;
        let status = response.status();
        let reply: Value = serde_json::from_str(&body_text(response).await?)?;
        Ok((status, reply))
    };

    let (status, reply) = ask(&router(&model).await?, LENGTH).await?;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(reply["error"]["param"], "dimensions");
    assert_eq!(reply["error"]["code"], "invalid_dimensions");

    let path = model.join("config.json");
    let mut config: Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
    config["matryoshka_dimensions"] = json!([LENGTH]);
    std::fs::write(path, config.to_string())?;
    let app = router(&model).await?;
    let full = embedded(&app, &json!("the cat")).await?;
    let full: Vec<f64> = serde_json::from_value(full["data"][0]["embedding"].clone())?;
    let norm = full[..LENGTH].iter().map(|v| v * v).sum::<f64>().sqrt();
    let expected: Vec<_> = full[..LENGTH].iter().map(|v| v / norm).collect();
    let (status, reply) = ask(&app, LENGTH).await?;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let off = difference(&reply["data"][0]["embedding"], &json!(expected));
    assert!(off < TOL, "off by {off}");
    Ok(())
}

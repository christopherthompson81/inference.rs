//! The tools in the body of each protocol's requests, as the chat template is given them.

use axum::{body::Body, http::Request};
use inference_server_core::inference_server_router_builder::InferenceRsServerRouterBuilder;
use serde_json::{Value, json};
use tower::ServiceExt;

use crate::{chat_route::body_text, support};

// Refuses the request with the tools it would have written, so the error carries the prompt's text.
const TEMPLATE: &str = "{% if tools %}{{ raise_exception(tools | tojson) }}{% endif %}";
const SCHEMA: &str = concat!(
    r#"{"required": ["zone"], "properties": {"zone": {"type": "string"}, "#,
    r#""area": {"examples": [1.0, 2], "type": "number"}}, "type": "object", "$defs": {}}"#
);
const MESSAGES: &str = r#""model": "default", "messages": [{"role": "user", "content": "hi"}]"#;
const INPUT: &str = r#""model": "default", "input": "hi""#;

#[tokio::test(flavor = "multi_thread")]
async fn every_protocol_hands_tools_to_the_template_as_sent() -> anyhow::Result<()> {
    let dir = support::tiny_checkpoint()?;
    let template = dir.path().join("refusing.jinja");
    std::fs::write(&template, TEMPLATE)?;
    let spec = serde_json::from_value(json!({
        "model": {"MultimodalPlain": {"model_id": dir.path().to_string_lossy(), "dtype": "f32"}},
        "runtime": {"device": "cpu", "chat_template": template},
    }))?;
    let engine = inference_api::Engine::load(spec).await?;
    let app = InferenceRsServerRouterBuilder::new()
        .with_engine(&engine)
        .build()
        .await?;

    let chat = format!(
        r#"{{"cache_control": {{"type": "ephemeral"}}, "function": {{"parameters": {SCHEMA}, "returns": {{}}, "strict": false, "name": "find_place"}}, "type": "function"}}"#
    );
    let responses = format!(
        r#"{{"parameters": {SCHEMA}, "returns": {{}}, "name": "find_place", "type": "function", "strict": null}}"#
    );
    let from_responses = format!(
        r#"{{"type": "function", "function": {{"parameters": {SCHEMA}, "returns": {{}}, "name": "find_place", "strict": null}}}}"#
    );
    let anthropic = format!(
        r#"{{"cache_control": {{"type": "ephemeral"}}, "defer_loading": false, "input_schema": {SCHEMA}, "input_examples": [{{"zone": "b", "area": 1.0}}], "name": "find_place", "type": "custom", "description": "Finds"}}"#
    );
    let from_anthropic = format!(
        r#"{{"type": "function", "function": {{"parameters": {SCHEMA}, "input_examples": [{{"zone": "b", "area": 1.0}}], "name": "find_place", "description": "Finds"}}}}"#
    );
    for (route, body, sent, written) in [
        ("/v1/chat/completions", MESSAGES, &chat, &chat),
        ("/v1/responses", INPUT, &responses, &from_responses),
        ("/v1/messages", MESSAGES, &anthropic, &from_anthropic),
        (
            "/v1/messages/count_tokens",
            MESSAGES,
            &anthropic,
            &from_anthropic,
        ),
    ] {
        let limit = if route == "/v1/messages" {
            r#""max_tokens": 1, "#
        } else {
            ""
        };
        let body = format!(r#"{{{limit}{body}, "tools": [{sent}]}}"#);
        let request = Request::post(route)
            .header("content-type", "application/json")
            .body(Body::from(body))?;
        let response = body_text(app.clone().oneshot(request).await?).await?;
        let error: Value = serde_json::from_str(&response)?;
        let message = error["error"]["message"].as_str().unwrap_or_default();
        assert!(
            message.contains(&format!("[{written}]")),
            "{route}: {response}"
        );
    }
    Ok(())
}

//! The model manager's routes: an empty server loads models from its folders, serves them under the ids it was given,
//! and unloads them, all an admin's to do.

use std::net::SocketAddr;

use axum::{
    Router,
    body::Body,
    extract::connect_info::MockConnectInfo,
    http::{Request, StatusCode},
};
use inference_api::{
    Engine,
    model_manager::{ModelManager, ModelManagerConfig},
};
use inference_server_core::auth::Peer;
use inference_server_core::inference_server_router_builder::InferenceRsServerRouterBuilder;
use serde_json::{Value, json};
use tower::ServiceExt;

use crate::chat_route::body_text;

const LOOPBACK: [u8; 4] = [127, 0, 0, 1];
const LAN: [u8; 4] = [192, 168, 1, 20];
const PORT: u16 = 40000;

async fn router(folders: Vec<std::path::PathBuf>, peer: [u8; 4]) -> anyhow::Result<Router> {
    Ok(router_keeping(folders, peer, None).await?.0)
}

// The router and its manager, which keeps its loads in `saved_path` when one is given.
async fn router_keeping(
    folders: Vec<std::path::PathBuf>,
    peer: [u8; 4],
    saved_path: Option<std::path::PathBuf>,
) -> anyhow::Result<(Router, std::sync::Arc<ModelManager>)> {
    let engine = Engine::load(serde_json::from_value(
        json!({"runtime": {"device": "cpu"}}),
    )?)
    .await?;
    let manager = ModelManager::new(
        engine.clone(),
        ModelManagerConfig {
            folders,
            saved_path,
            ..Default::default()
        },
    );
    let app = InferenceRsServerRouterBuilder::new()
        .with_engine(&engine)
        .with_model_manager(manager.clone())
        .build()
        .await?
        .layer(MockConnectInfo(Peer::from(SocketAddr::from((peer, PORT)))));
    Ok((app, manager))
}

fn post(path: &str, body: Value) -> Request<Body> {
    Request::post(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

// the SSE stream's events, in order, as `(event, data)`
async fn events(app: &Router, request: Request<Body>) -> anyhow::Result<Vec<(String, Value)>> {
    let response = app.clone().oneshot(request).await?;
    assert_eq!(response.status(), StatusCode::OK);
    let text = body_text(response).await?;
    let mut events = Vec::new();
    for block in text.split("\n\n").filter(|block| !block.trim().is_empty()) {
        let field = |name: &str| {
            block
                .lines()
                .find_map(|line| line.strip_prefix(name))
                .map(str::trim)
                .unwrap_or_default()
                .to_string()
        };
        let data = field("data:");
        events.push((
            field("event:"),
            serde_json::from_str(&data).unwrap_or(Value::Null),
        ));
    }
    Ok(events)
}

async fn json_body(app: &Router, request: Request<Body>) -> anyhow::Result<(StatusCode, Value)> {
    let response = app.clone().oneshot(request).await?;
    let status = response.status();
    let text = body_text(response).await?;
    Ok((status, serde_json::from_str(&text).unwrap_or(Value::Null)))
}

#[tokio::test(flavor = "multi_thread")]
async fn an_empty_server_loads_serves_and_unloads_models_from_its_folders() -> anyhow::Result<()> {
    let chat = crate::support::tiny_checkpoint()?;
    let (asr_dir, nemo) =
        crate::parakeet_support::tiny_parakeet_nemo(crate::parakeet_support::HEADS[0])?;
    let app = router(
        vec![chat.path().to_path_buf(), asr_dir.path().to_path_buf()],
        LOOPBACK,
    )
    .await?;

    let (status, scan) = json_body(
        &app,
        Request::get("/v1/manager/inventory").body(Body::empty())?,
    )
    .await?;
    assert_eq!(status, StatusCode::OK, "{scan}");
    let listed: Vec<&str> = scan["models"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|model| model["path"].as_str())
        .collect();
    assert!(listed.contains(&chat.path().to_str().unwrap()), "{scan}");
    assert!(listed.contains(&nemo.to_str().unwrap()), "{scan}");

    let chat_path = chat.path().to_string_lossy();
    let loaded = events(
        &app,
        post(
            "/v1/manager/load",
            json!({"source": chat_path, "model_id": "chat"}),
        ),
    )
    .await?;
    let (last, model) = loaded.last().unwrap();
    assert_eq!(last, "loaded", "{loaded:?}");
    assert_eq!(
        (model["model_id"].clone(), model["kind"].clone()),
        (json!("chat"), json!("multimodal"))
    );
    assert!(
        loaded.iter().any(|(name, _)| name == "progress"),
        "{loaded:?}"
    );
    let asr = events(
        &app,
        post(
            "/v1/manager/load",
            json!({"source": nemo, "model_id": "asr"}),
        ),
    )
    .await?;
    assert_eq!(
        asr.last().unwrap().1["kind"],
        json!("transcription"),
        "{asr:?}"
    );

    let request =
        json!({"model": "chat", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2});
    let (status, reply) = json_body(&app, post("/v1/chat/completions", request)).await?;
    assert_eq!(status, StatusCode::OK, "{reply}");
    let (_, models) = json_body(
        &app,
        Request::get("/v1/manager/models").body(Body::empty())?,
    )
    .await?;
    let ids: Vec<&str> = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["model_id"].as_str())
        .collect();
    assert_eq!(ids, ["asr", "chat"], "{models}");
    assert_eq!(models["data"][1]["source"], json!(chat_path), "{models}");

    // a second load under an id replaces the first
    let again = events(
        &app,
        post(
            "/v1/manager/load",
            json!({"source": chat_path, "model_id": "chat"}),
        ),
    )
    .await?;
    assert_eq!(again.last().unwrap().0, "loaded", "{again:?}");
    let (status, _) = json_body(
        &app,
        post("/v1/manager/unload", json!({"model_id": "chat"})),
    )
    .await?;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (status, _) = json_body(
        &app,
        post("/v1/manager/unload", json!({"model_id": "chat"})),
    )
    .await?;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (_, models) = json_body(
        &app,
        Request::get("/v1/manager/models").body(Body::empty())?,
    )
    .await?;
    assert_eq!(models["data"].as_array().unwrap().len(), 1, "{models}");

    // a model the engine unloaded is still freed, and forgotten
    let (status, body) =
        json_body(&app, post("/v1/models/unload", json!({"model_id": "asr"}))).await?;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, _) =
        json_body(&app, post("/v1/manager/unload", json!({"model_id": "asr"}))).await?;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (_, models) = json_body(
        &app,
        Request::get("/v1/manager/models").body(Body::empty())?,
    )
    .await?;
    assert_eq!(models["data"], json!([]), "{models}");
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn loads_reach_only_the_folders_and_only_for_admins() -> anyhow::Result<()> {
    let chat = crate::support::tiny_checkpoint()?;
    let elsewhere = crate::support::tiny_checkpoint()?;
    let app = router(vec![chat.path().to_path_buf()], LOOPBACK).await?;
    for source in [
        elsewhere.path().to_string_lossy().into_owned(),
        format!(
            "{}/../{}",
            chat.path().display(),
            elsewhere.path().file_name().unwrap().to_string_lossy()
        ),
        "relative/path/model".to_string(),
    ] {
        let refused = events(
            &app,
            post(
                "/v1/manager/load",
                json!({"source": source, "model_id": "x"}),
            ),
        )
        .await?;
        assert_eq!(refused.last().unwrap().0, "error", "{source}: {refused:?}");
    }
    let source = chat.path().to_string_lossy();
    let assistant = json!({"source": source, "model_id": "x", "mtp": {"model": elsewhere.path()}});
    let refused = events(&app, post("/v1/manager/load", assistant)).await?;
    assert_eq!(
        refused.last().unwrap().0,
        "error",
        "an assistant model is a path of its own: {refused:?}"
    );
    let tokenizer = json!({"source": source, "model_id": "x", "tok_model_id": "org/original"});
    let refused = events(&app, post("/v1/manager/load", tokenizer)).await?;
    assert_eq!(
        refused.last().unwrap().0,
        "error",
        "a checkpoint carries its own config: {refused:?}"
    );
    let outside = elsewhere.path().join("model.safetensors");
    let (status, body) =
        json_body(&app, post("/v1/manager/delete", json!({"path": outside}))).await?;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(elsewhere.path().join("config.json").exists());

    let lan = router(vec![chat.path().to_path_buf()], LAN).await?;
    let source = chat.path().to_string_lossy();
    let (status, body) = json_body(
        &lan,
        post(
            "/v1/manager/load",
            json!({"source": source, "model_id": "x"}),
        ),
    )
    .await?;
    assert_eq!(
        (status, body["error"]["code"].clone()),
        (StatusCode::FORBIDDEN, json!("admin_required"))
    );
    let (status, _) = json_body(
        &lan,
        Request::get("/v1/manager/inventory").body(Body::empty())?,
    )
    .await?;
    assert_eq!(status, StatusCode::FORBIDDEN);
    // what is served is anyone's to see
    let (status, _) = json_body(
        &lan,
        Request::get("/v1/manager/models").body(Body::empty())?,
    )
    .await?;
    assert_eq!(status, StatusCode::OK);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn a_folder_with_a_gguf_of_each_part_is_deleted_as_one_model() -> anyhow::Result<()> {
    let library = tempfile::tempdir()?;
    let package = library.path().join("Song-GGUF");
    std::fs::create_dir(&package)?;
    std::fs::write(
        package.join("config.json"),
        r#"{"model_type": "minimax_music3"}"#,
    )?;
    let parts = [
        "language_model_q4_k.gguf",
        "rvq_depth_decoder_q4_k.gguf",
        "condition_encoder.gguf",
        "transformer_q4_k.gguf",
        "vocoder.gguf",
    ];
    for part in parts {
        std::fs::write(package.join(part), b"part")?;
    }
    let app = router(vec![library.path().to_path_buf()], LOOPBACK).await?;
    // the machine's own cache is listed too
    let listed = async || -> anyhow::Result<Vec<Value>> {
        let request = Request::get("/v1/manager/inventory").body(Body::empty())?;
        let (_, inventory) = json_body(&app, request).await?;
        let models = inventory["models"].as_array().unwrap().iter();
        let ours = |model: &&Value| {
            let path = model["path"].as_str().unwrap();
            std::path::Path::new(path).starts_with(library.path())
        };
        Ok(models.filter(ours).cloned().collect())
    };

    let models = listed().await?;
    assert_eq!(models.len(), 1, "{models:?}");
    assert_eq!(
        (&models[0]["path"], &models[0]["kind"]),
        (&json!(package), &json!("music"))
    );
    let request = post("/v1/manager/delete", json!({"path": package}));
    let (status, deleted) = json_body(&app, request).await?;
    assert_eq!(status, StatusCode::OK, "{deleted}");
    assert_eq!(deleted["freed_bytes"], parts.len() * b"part".len());
    assert!(parts.iter().all(|part| !package.join(part).exists()));
    assert!(listed().await?.is_empty());
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn a_load_is_kept_and_a_restart_loads_what_was_marked() -> anyhow::Result<()> {
    let chat = crate::support::tiny_checkpoint()?;
    let settings = tempfile::tempdir()?;
    let saved_path = settings.path().join("model-settings.json");
    let folders = vec![chat.path().to_path_buf()];
    let (app, _) = router_keeping(folders.clone(), LOOPBACK, Some(saved_path.clone())).await?;
    let chat_path = chat.path().to_string_lossy().to_string();

    let loaded = events(
        &app,
        post(
            "/v1/manager/load",
            json!({"source": chat_path, "model_id": "chat", "max_seqs": 2}),
        ),
    )
    .await?;
    assert_eq!(loaded.last().unwrap().0, "loaded", "{loaded:?}");
    let (status, saved) =
        json_body(&app, Request::get("/v1/manager/saved").body(Body::empty())?).await?;
    assert_eq!(status, StatusCode::OK, "{saved}");
    assert_eq!(
        saved["saved"]["chat"],
        json!({"request": {"source": chat_path, "model_id": "chat", "max_seqs": 2}, "load_at_start": false})
    );

    // an edit without a load: the path names the id, whatever the body's request says
    let kept = json!({"request": {"source": chat_path, "model_id": "other", "paged_cache_type": "q8/q4"},
        "load_at_start": true});
    let response = app
        .clone()
        .oneshot(
            Request::put("/v1/manager/saved/chat")
                .header("content-type", "application/json")
                .body(Body::from(kept.to_string()))?,
        )
        .await?;
    assert_eq!(response.status(), StatusCode::NO_CONTENT);
    let (_, saved) =
        json_body(&app, Request::get("/v1/manager/saved").body(Body::empty())?).await?;
    assert_eq!(saved["saved"]["chat"]["request"]["model_id"], "chat");
    assert_eq!(
        saved["saved"]["chat"]["request"]["paged_cache_type"],
        "q8/q4"
    );

    // a server started on the same file serves what was marked
    let (restarted, manager) = router_keeping(folders, LOOPBACK, Some(saved_path)).await?;
    manager.load_at_start().await;
    let served = manager
        .models()
        .map_err(|error| anyhow::anyhow!(error.message))?;
    assert!(
        served.data.iter().any(|model| model.model_id == "chat"),
        "{served:?}"
    );

    let response = restarted
        .clone()
        .oneshot(Request::delete("/v1/manager/saved/chat").body(Body::empty())?)
        .await?;
    assert_eq!(response.status(), StatusCode::NO_CONTENT);
    let (_, saved) = json_body(
        &restarted,
        Request::get("/v1/manager/saved").body(Body::empty())?,
    )
    .await?;
    assert_eq!(saved["saved"], json!({}));
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn kept_loads_are_an_admins() -> anyhow::Result<()> {
    let app = router(Vec::new(), LAN).await?;
    let (status, _) =
        json_body(&app, Request::get("/v1/manager/saved").body(Body::empty())?).await?;
    assert_eq!(status, StatusCode::FORBIDDEN);
    Ok(())
}

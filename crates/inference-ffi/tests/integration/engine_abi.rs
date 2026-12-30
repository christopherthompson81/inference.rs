//! The engine C ABI end to end on a tiny random-weight PaddleOCR-VL built at test time.

use std::ffi::{CStr, c_char};
use std::ptr::{null, null_mut};

use base64::Engine as _;
use inference_ffi::engine::*;
use inference_ffi::inference_status::{self, *};
use inference_ffi::*;
use serde_json::{Value, json};

#[path = "../../../inference/tests/support/paddleocr_vl_tiny.rs"]
mod support;

#[path = "../../../inference/tests/support/fish_realtime_tiny.rs"]
#[allow(clippy::duplicate_mod)]
mod fish_support;

const MAX_TOKENS: usize = 6;
const PROMPT: &str = "Reply with the single word: ok";
// Long enough that the first poll never has to wait on a slow CI machine, short enough to fail a hang quickly.
const POLL_TIMEOUT_MS: i64 = 60_000;
// The tiny tokenizer's `</s>`.
const TINY_EOS: u32 = 2;

fn last_error() -> String {
    unsafe { CStr::from_ptr(inference_last_error()) }
        .to_string_lossy()
        .into_owned()
}

fn spec(dir: &std::path::Path) -> String {
    json!({
        "model": {"MultimodalPlain": {"model_id": dir.to_string_lossy(), "dtype": "f32"}},
        "runtime": {"device": "cpu"},
    })
    .to_string()
}

fn load(spec: &str) -> (inference_status, *mut inference_engine) {
    let mut engine = null_mut();
    let status =
        unsafe { inference_engine_load(spec.as_ptr().cast::<c_char>(), spec.len(), &mut engine) };
    (status, engine)
}

fn chat_request(stream: bool) -> String {
    json!({
        "model": "default",
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "top_k": 1,
        "stream": stream,
    })
    .to_string()
}

fn take_string(string: *mut inference_string) -> String {
    let text = unsafe {
        let len = inference_string_len(string);
        let data = inference_string_data(string);
        assert_eq!(CStr::from_ptr(data).to_bytes().len(), len);
        CStr::from_ptr(data).to_str().unwrap().to_owned()
    };
    unsafe { inference_string_free(string) };
    text
}

fn chat(engine: *const inference_engine, request: &str) -> (inference_status, Option<String>) {
    let mut response = null_mut();
    let status = unsafe {
        inference_chat(
            engine,
            request.as_ptr().cast::<c_char>(),
            request.len(),
            &mut response,
        )
    };
    (status, (!response.is_null()).then(|| take_string(response)))
}

#[test]
fn chat_and_stream_agree_and_errors_carry_openai_bodies() {
    let dir = support::tiny_checkpoint().unwrap();
    let (status, engine) = load(&spec(dir.path()));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());

    let (status, response) = chat(engine, &chat_request(false));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    assert_eq!(last_error(), "");
    let response: Value = serde_json::from_str(&response.unwrap()).unwrap();
    assert_eq!(response["object"], "chat.completion");
    assert!(response["usage"]["completion_tokens"].as_u64().unwrap() > 0);
    let text = response["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_string();

    let request = chat_request(true);
    let mut stream = null_mut();
    let status = unsafe {
        inference_chat_stream_open(
            engine,
            request.as_ptr().cast::<c_char>(),
            request.len(),
            &mut stream,
        )
    };
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let mut streamed = String::new();
    loop {
        let (mut event, mut done) = (null_mut(), 0);
        let status =
            unsafe { inference_stream_next(stream, POLL_TIMEOUT_MS, &mut event, &mut done) };
        assert_eq!(status, INFERENCE_OK, "{}", last_error());
        if done == 1 {
            assert!(event.is_null());
            break;
        }
        assert!(!event.is_null(), "a {POLL_TIMEOUT_MS} ms poll timed out");
        let event: Value = serde_json::from_str(&take_string(event)).unwrap();
        assert_eq!(event["event"], "chunk", "{event}");
        if let Some(delta) = event["data"]["choices"][0]["delta"]["content"].as_str() {
            streamed.push_str(delta);
        }
    }
    // a finished stream stays finished
    let (mut event, mut done) = (null_mut(), 0);
    assert_eq!(
        unsafe { inference_stream_next(stream, 0, &mut event, &mut done) },
        INFERENCE_OK
    );
    assert_eq!((event.is_null(), done), (true, 1));
    unsafe { inference_stream_free(stream) };
    assert_eq!(streamed, text);

    let (status, response) = chat(engine, "{not json");
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST);
    assert!(response.is_none());
    let error: Value = serde_json::from_str(&last_error()).unwrap();
    assert_eq!(error["error"]["type"], "invalid_request_error");
    assert_eq!(error["error"]["code"], "malformed_json");

    let unknown_model =
        json!({"model": "no-such-model", "messages": [{"role": "user", "content": "hi"}]});
    let (status, _) = chat(engine, &unknown_model.to_string());
    assert_eq!(status, INFERENCE_ERR_NOT_FOUND, "{}", last_error());
    let error: Value = serde_json::from_str(&last_error()).unwrap();
    assert_eq!(error["error"]["code"], "model_not_found", "{error}");
    assert_eq!(error["error"]["param"], "model", "{error}");

    // approvals arrive as stream events, so a blocking call cannot ask for them
    let ask = json!({
        "model": "default",
        "messages": [{"role": "user", "content": "hi"}],
        "agent_permission": "ask",
    });
    let (status, _) = chat(engine, &ask.to_string());
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST);
    let error: Value = serde_json::from_str(&last_error()).unwrap();
    assert_eq!(error["error"]["param"], "agent_permission", "{error}");
    assert_eq!(error["error"]["code"], "unsupported_parameter", "{error}");

    let mut event = null_mut();
    let mut stream = null_mut();
    let request = chat_request(true);
    assert_eq!(
        unsafe {
            inference_chat_stream_open(
                engine,
                request.as_ptr().cast::<c_char>(),
                request.len(),
                &mut stream,
            )
        },
        INFERENCE_OK
    );
    assert_eq!(
        unsafe { inference_stream_next(stream, 0, &mut event, null_mut()) },
        INFERENCE_ERR_INVALID_ARGUMENT
    );
    unsafe { inference_stream_free(stream) };

    unsafe { inference_engine_free(engine) };
}

#[test]
fn an_engine_with_tools_and_cache_sizing_serves() {
    let dir = support::tiny_checkpoint().unwrap();
    let mut spec: Value = serde_json::from_str(&spec(dir.path())).unwrap();
    spec["runtime"]["paged_cache"] = json!({"block_size": 32, "cache_type": "auto"});
    spec["agentic"] = json!({"mcp": {"servers": []}, "shell": {"permission": "deny"}});
    let (status, engine) = load(&spec.to_string());
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let (status, response) = chat(engine, &chat_request(false));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let response: Value = serde_json::from_str(&response.unwrap()).unwrap();
    assert_eq!(response["object"], "chat.completion");
    unsafe { inference_engine_free(engine) };
}

#[test]
fn load_failures_are_classified() {
    let (status, engine) = load("{\"model\": 1}");
    assert_eq!(status, INFERENCE_ERR_INVALID_ARGUMENT);
    assert!(engine.is_null());
    assert!(
        last_error().contains("invalid engine spec"),
        "{}",
        last_error()
    );

    let bad_device =
        json!({"model": {"Plain": {"model_id": "org/model"}}, "runtime": {"device": "tpu:0"}});
    assert_eq!(
        load(&bad_device.to_string()).0,
        INFERENCE_ERR_INVALID_ARGUMENT
    );

    for runtime in [
        json!({"device_layers": ["0:8", "0:8"]}),
        json!({"device_layers": ["eight"]}),
        json!({"paged_cache": {"context_len": 1024, "memory_mb": 512}}),
    ] {
        let spec = json!({"model": {"Plain": {"model_id": "org/model"}}, "runtime": runtime});
        let (status, engine) = load(&spec.to_string());
        assert_eq!(status, INFERENCE_ERR_INVALID_ARGUMENT, "{runtime}");
        assert!(engine.is_null());
    }
    let misspelled = json!({"model": {"Plain": {"model_id": "org/model"}}, "agentic": {"shell": {"no_such_policy": {}}}});
    assert_eq!(
        load(&misspelled.to_string()).0,
        INFERENCE_ERR_INVALID_ARGUMENT
    );

    let missing = tempfile::tempdir().unwrap();
    let (status, engine) = load(&spec(&missing.path().join("absent")));
    assert_eq!(status, INFERENCE_ERR_LOAD_FAILED, "{}", last_error());
    assert!(engine.is_null());
}

#[test]
fn null_arguments_are_rejected_without_crashing() {
    let mut engine = null_mut();
    assert_eq!(
        unsafe { inference_engine_load(null(), 0, &mut engine) },
        INFERENCE_ERR_INVALID_ARGUMENT
    );
    let mut response = null_mut();
    assert_eq!(
        unsafe { inference_chat(null(), c"{}".as_ptr(), 2, &mut response) },
        INFERENCE_ERR_INVALID_ARGUMENT
    );
    assert!(response.is_null());
    unsafe {
        inference_engine_free(null_mut());
        inference_stream_free(null_mut());
        inference_string_free(null_mut());
        assert_eq!(inference_string_len(null()), 0);
        assert_eq!(
            CStr::from_ptr(inference_string_data(null())).to_bytes(),
            b""
        );
    }
    let name = unsafe {
        CStr::from_ptr(inference_status_string(
            inference_status::INFERENCE_ERR_NOT_FOUND as i32,
        ))
    };
    assert_eq!(name.to_str().unwrap(), "INFERENCE_ERR_NOT_FOUND");
}

fn image_request(url: &str) -> String {
    json!({
        "model": "default",
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": "OCR:"},
        ]}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "top_k": 1,
        "logprobs": true,
        "top_logprobs": 1,
    })
    .to_string()
}

fn chat_with_media(
    engine: *const inference_engine,
    request: &str,
    media: &[inference_media],
) -> (inference_status, Option<Value>) {
    let mut response = null_mut();
    let status = unsafe {
        inference_chat_with_media(
            engine,
            request.as_ptr().cast::<c_char>(),
            request.len(),
            media.as_ptr(),
            media.len(),
            &mut response,
        )
    };
    let response =
        (!response.is_null()).then(|| serde_json::from_str(&take_string(response)).unwrap());
    (status, response)
}

fn decoded_tokens(response: &Value) -> Vec<Value> {
    response["choices"][0]["logprobs"]["content"]
        .as_array()
        .unwrap()
        .iter()
        .map(|token| token["top_logprobs"][0]["token_id"].clone())
        .collect()
}

#[test]
fn attached_media_decodes_like_the_same_image_as_a_data_url() {
    let dir = support::tiny_checkpoint().unwrap();
    let (status, engine) = load(&spec(dir.path()));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let png = std::fs::read(std::path::Path::new(support::FIXTURES).join("page_00.png")).unwrap();

    let data_url = format!(
        "data:image/png;base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&png)
    );
    let (status, by_url) = chat_with_media(engine, &image_request(&data_url), &[]);
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let by_url = by_url.unwrap();
    assert!(!decoded_tokens(&by_url).is_empty());

    let media = [inference_media {
        data: png.as_ptr(),
        len: png.len(),
        mime_type: c"image/png".as_ptr(),
    }];
    let (status, by_attachment) = chat_with_media(engine, &image_request("media://0"), &media);
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    assert_eq!(
        decoded_tokens(&by_url),
        decoded_tokens(&by_attachment.unwrap())
    );

    let (status, _) = chat_with_media(engine, &image_request("media://1"), &media);
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST);
    assert!(last_error().contains("media://1"), "{}", last_error());

    let mut response = null_mut();
    let request = image_request("media://0");
    let status = unsafe {
        inference_chat_with_media(
            engine,
            request.as_ptr().cast::<c_char>(),
            request.len(),
            null(),
            1,
            &mut response,
        )
    };
    assert_eq!(status, INFERENCE_ERR_INVALID_ARGUMENT);
    assert!(response.is_null());

    unsafe { inference_engine_free(engine) };
}

fn logprob_request(stream: bool) -> Value {
    json!({
        "model": "default",
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "stream": stream,
        "logprobs": true,
        "top_logprobs": 3,
    })
}

fn token_bytes(entry: &Value) -> Vec<u8> {
    serde_json::from_value(entry["bytes"].clone()).unwrap()
}

#[test]
fn logprobs_follow_the_openai_schema_whole_and_streamed() {
    let dir = support::tiny_checkpoint().unwrap();
    let (status, engine) = load(&spec(dir.path()));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());

    let (status, response) = chat(engine, &logprob_request(false).to_string());
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let response: Value = serde_json::from_str(&response.unwrap()).unwrap();
    let whole = response["choices"][0]["logprobs"]["content"]
        .as_array()
        .unwrap();
    assert!(!whole.is_empty());
    for step in whole {
        let top = step["top_logprobs"].as_array().unwrap();
        assert_eq!(top.len(), 3, "{step}");
        for entry in top.iter().chain([step]) {
            assert_eq!(
                entry["token"].as_str().unwrap(),
                String::from_utf8_lossy(&token_bytes(entry)),
            );
            assert!(entry["logprob"].is_number(), "{entry}");
        }
        assert_eq!(top[0]["token"], step["token"]);
    }

    let request = logprob_request(true).to_string();
    let mut stream = null_mut();
    let status = unsafe {
        inference_chat_stream_open(
            engine,
            request.as_ptr().cast::<c_char>(),
            request.len(),
            &mut stream,
        )
    };
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let streamed = drain(stream)
        .iter()
        .map(|event| event["data"]["choices"][0]["logprobs"].clone())
        .filter(|entry| !entry.is_null())
        .collect::<Vec<_>>();
    // the end token writes no text, so the stream has no entry for it
    assert!(streamed.len() + 1 >= whole.len() && !streamed.is_empty());
    for (streamed, whole) in streamed.iter().zip(whole) {
        let top = |step: &Value| step["top_logprobs"].as_array().unwrap().clone();
        let (streamed_top, whole_top) = (top(streamed), top(whole));
        assert_eq!(streamed_top.len(), whole_top.len());
        for (a, b) in streamed_top
            .iter()
            .zip(&whole_top)
            .chain([(streamed, whole)])
        {
            for field in ["token", "token_id", "bytes"] {
                assert_eq!(a[field], b[field], "{field}");
            }
            // the second request reads its prompt from the prefix cache, which rounds differently
            let logprob = |entry: &Value| entry["logprob"].as_f64().unwrap();
            assert!((logprob(a) - logprob(b)).abs() < 1e-4, "{a} {b}");
        }
    }

    unsafe { inference_engine_free(engine) };
}

fn completion_request(stream: bool) -> String {
    json!({
        "model": "default",
        "prompt": PROMPT,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "top_k": 1,
        "stream": stream,
    })
    .to_string()
}

#[test]
fn completion_and_stream_agree_and_embeddings_need_an_embedding_model() {
    let dir = support::tiny_checkpoint().unwrap();
    let (status, engine) = load(&spec(dir.path()));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());

    let request = completion_request(false);
    let mut response = null_mut();
    let status = unsafe {
        inference_completion(
            engine,
            request.as_ptr().cast::<c_char>(),
            request.len(),
            &mut response,
        )
    };
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let response: Value = serde_json::from_str(&take_string(response)).unwrap();
    assert_eq!(response["object"], "text_completion");
    let text = response["choices"][0]["text"].as_str().unwrap().to_string();

    let request = completion_request(true);
    let mut stream = null_mut();
    let status = unsafe {
        inference_completion_stream_open(
            engine,
            request.as_ptr().cast::<c_char>(),
            request.len(),
            &mut stream,
        )
    };
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let mut streamed = String::new();
    loop {
        let (mut event, mut done) = (null_mut(), 0);
        let status =
            unsafe { inference_stream_next(stream, POLL_TIMEOUT_MS, &mut event, &mut done) };
        assert_eq!(status, INFERENCE_OK, "{}", last_error());
        if done == 1 {
            break;
        }
        assert!(!event.is_null(), "a {POLL_TIMEOUT_MS} ms poll timed out");
        let event: Value = serde_json::from_str(&take_string(event)).unwrap();
        assert_eq!(event["event"], "chunk", "{event}");
        streamed.push_str(
            event["data"]["choices"][0]["text"]
                .as_str()
                .unwrap_or_default(),
        );
    }
    unsafe { inference_stream_free(stream) };
    assert_eq!(streamed, text);

    let request = json!({"model": "default", "input": "hello"}).to_string();
    let mut response = null_mut();
    let status = unsafe {
        inference_embeddings(
            engine,
            request.as_ptr().cast::<c_char>(),
            request.len(),
            &mut response,
        )
    };
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{}", last_error());
    assert!(response.is_null());
    let error: Value = serde_json::from_str(&last_error()).unwrap();
    assert_eq!(error["error"]["type"], "invalid_request_error", "{error}");

    unsafe { inference_engine_free(engine) };
}

fn stored_body(status: inference_status, response: *mut inference_string) -> Value {
    if status == INFERENCE_OK {
        serde_json::from_str(&take_string(response)).unwrap()
    } else {
        assert!(response.is_null());
        serde_json::from_str(&last_error()).unwrap()
    }
}

type ResponseIdCall = unsafe extern "C" fn(
    *const inference_engine,
    *const c_char,
    usize,
    *mut *mut inference_string,
) -> inference_status;

fn by_id(
    call: ResponseIdCall,
    engine: *const inference_engine,
    id: &str,
) -> (inference_status, Value) {
    let mut response = null_mut();
    let status = unsafe {
        call(
            engine,
            id.as_ptr().cast::<c_char>(),
            id.len(),
            &mut response,
        )
    };
    (status, stored_body(status, response))
}

fn drain(stream: *mut inference_stream) -> Vec<Value> {
    let mut events = Vec::new();
    loop {
        let (mut event, mut done) = (null_mut(), 0);
        let status =
            unsafe { inference_stream_next(stream, POLL_TIMEOUT_MS, &mut event, &mut done) };
        assert_eq!(status, INFERENCE_OK, "{}", last_error());
        if done == 1 {
            break;
        }
        assert!(!event.is_null(), "a {POLL_TIMEOUT_MS} ms poll timed out");
        events.push(serde_json::from_str(&take_string(event)).unwrap());
    }
    unsafe { inference_stream_free(stream) };
    events
}

fn request_call(
    call: ResponseIdCall,
    engine: *const inference_engine,
    request: &Value,
) -> (inference_status, Value) {
    by_id(call, engine, &request.to_string())
}

fn open_lease(
    engine: *const inference_engine,
    request: &Value,
) -> (inference_status, *mut inference_device_lease) {
    let request = request.to_string();
    let mut lease = null_mut();
    let status = unsafe {
        inference_device_lease_open(
            engine,
            request.as_ptr().cast::<c_char>(),
            request.len(),
            &mut lease,
        )
    };
    (status, lease)
}

// A build or a machine without CUDA answers device_unavailable; with a device, a lease holds it until freed.
#[test]
fn a_device_lease_holds_its_gpu_until_freed() {
    let dir = support::tiny_checkpoint().unwrap();
    let (status, engine) = load(&spec(dir.path()));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let (status, snapshot) = request_call(inference_devices_snapshot, engine, &json!({}));
    if status != INFERENCE_OK {
        assert_eq!(status, INFERENCE_ERR_UNAVAILABLE, "{snapshot}");
        assert_eq!(
            snapshot["error"]["code"], "device_unavailable",
            "{snapshot}"
        );
        let (status, lease) = open_lease(engine, &json!({"device": 0, "holder": "probe"}));
        assert_eq!((status, lease.is_null()), (INFERENCE_ERR_UNAVAILABLE, true));
        unsafe { inference_engine_free(engine) };
        return;
    }
    assert!(
        snapshot["data"][0]["total"].as_u64().unwrap() > 0,
        "{snapshot}"
    );
    let (status, placed) = request_call(
        inference_device_place,
        engine,
        &json!({"devices": [0], "need": {"bytes": 1}, "displace": "nothing"}),
    );
    assert_eq!(
        (status, placed["status"].clone()),
        (INFERENCE_OK, json!("run")),
        "{placed}"
    );

    let (status, lease) = open_lease(engine, &json!({"device": 0, "holder": "probe"}));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let (_, held) = request_call(inference_devices_snapshot, engine, &json!({"devices": [0]}));
    assert_eq!(held["data"][0]["held_by"], "probe", "{held}");
    let (status, second) = open_lease(engine, &json!({"device": 0, "holder": "other"}));
    assert_eq!(
        (status, second.is_null()),
        (INFERENCE_ERR_INVALID_REQUEST, true)
    );
    let busy: Value = serde_json::from_str(&last_error()).unwrap();
    assert_eq!(busy["error"]["code"], "device_busy", "{busy}");

    unsafe { inference_device_lease_free(lease) };
    let (_, released) = request_call(inference_devices_snapshot, engine, &json!({"devices": [0]}));
    assert_eq!(released["data"][0]["held_by"], Value::Null, "{released}");
    unsafe { inference_engine_free(engine) };
}

#[test]
fn models_unload_reload_and_adapter_management_is_guarded() {
    let dir = support::tiny_checkpoint().unwrap();
    let adapter_root = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let mut spec: Value = serde_json::from_str(&spec(dir.path())).unwrap();
    spec["adapters"] = json!({"runtime_updates": true, "root": adapter_root.path()});
    let (status, engine) = load(&spec.to_string());
    assert_eq!(status, INFERENCE_OK, "{}", last_error());

    let mut response = null_mut();
    assert_eq!(
        unsafe { inference_models_list(engine, &mut response) },
        INFERENCE_OK
    );
    let models: Value = serde_json::from_str(&take_string(response)).unwrap();
    assert_eq!(models["object"], "list", "{models}");
    assert_eq!(models["data"][0]["id"], "default", "{models}");
    assert_eq!(models["data"][1]["status"], "loaded", "{models}");
    let model_id = models["data"][1]["id"].as_str().unwrap().to_string();
    let model = json!({"model_id": model_id});

    for (call, expected) in [
        (inference_model_status as ResponseIdCall, "loaded"),
        (inference_model_unload, "unloaded"),
        (inference_model_unload, "unloaded"),
        (inference_model_status, "unloaded"),
        (inference_model_reload, "loaded"),
        (inference_model_reload, "loaded"),
    ] {
        let (status, response) = request_call(call, engine, &model);
        assert_eq!(status, INFERENCE_OK, "expecting {expected}: {response}");
        assert_eq!(response, json!({"model_id": model_id, "status": expected}));
    }
    let (status, _) = chat(engine, &chat_request(false));
    assert_eq!(
        status,
        INFERENCE_OK,
        "a reloaded model serves again: {}",
        last_error()
    );
    let (status, error) = request_call(
        inference_model_status,
        engine,
        &json!({"model_id": "no-such-model"}),
    );
    assert_eq!(status, INFERENCE_ERR_NOT_FOUND, "{error}");
    assert_eq!(error["error"]["code"], "model_not_found", "{error}");

    let load_adapter = |path: &str| {
        request_call(
            inference_lora_adapter_load,
            engine,
            &json!({"lora_name": "production", "lora_path": path}),
        )
    };
    let (status, error) = load_adapter("missing");
    assert_eq!(status, INFERENCE_ERR_NOT_FOUND, "{error}");
    assert_eq!(error["error"]["code"], "adapter_path_not_found", "{error}");
    let (status, error) = load_adapter(outside.path().to_str().unwrap());
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{error}");
    assert_eq!(error["error"]["code"], "adapter_path_forbidden", "{error}");
    let (status, error) = request_call(inference_lora_adapters_list, engine, &json!({"model": 5}));
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{error}");
    unsafe { inference_engine_free(engine) };

    // without runtime_updates in the spec, adapters can be listed but not changed
    let (status, engine) = load(&self::spec(dir.path()));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    for (call, request) in [
        (
            inference_lora_adapter_load as ResponseIdCall,
            json!({"lora_name": "production", "lora_path": "anywhere"}),
        ),
        (
            inference_lora_adapter_unload,
            json!({"lora_name": "production"}),
        ),
    ] {
        let (status, error) = request_call(call, engine, &request);
        assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{error}");
        assert_eq!(error["error"]["code"], "lora_updates_disabled", "{error}");
    }
    unsafe { inference_engine_free(engine) };
}

#[test]
fn generation_requests_reach_the_engine_and_are_refused_by_a_chat_model() {
    let dir = support::tiny_checkpoint().unwrap();
    let (status, engine) = load(&spec(dir.path()));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());

    let request = json!({"prompt": "a red square", "height": 64, "width": 64}).to_string();
    let mut response = null_mut();
    let status = unsafe {
        inference_image_generation(
            engine,
            request.as_ptr().cast::<c_char>(),
            request.len(),
            &mut response,
        )
    };
    assert!(response.is_null());
    let error: Value = serde_json::from_str(&last_error()).unwrap();
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{error}");
    assert!(
        error["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("incompatible")),
        "{error}"
    );

    // an edit's buffers reach the engine, which refuses them on a chat model as it refuses generation
    let page = std::fs::read(std::path::Path::new(support::FIXTURES).join("page_00.png")).unwrap();
    let truncated = [0x89u8, b'P', b'N', b'G'];
    let media = [&page[..], &truncated[..]].map(|png| inference_media {
        data: png.as_ptr(),
        len: png.len(),
        mime_type: c"image/png".as_ptr(),
    });
    let edit = |request: &Value| {
        let request = request.to_string();
        let mut response = null_mut();
        let status = unsafe {
            inference_image_edit(
                engine,
                request.as_ptr().cast::<c_char>(),
                request.len(),
                media.as_ptr(),
                media.len(),
                &mut response,
            )
        };
        assert!(response.is_null());
        (
            status,
            serde_json::from_str::<Value>(&last_error()).unwrap(),
        )
    };
    let (status, error) = edit(&json!({"prompt": "blue", "images": [{"image_url": "media://2"}]}));
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{error}");
    assert_eq!(error["error"]["param"], "images", "{error}");
    let (status, error) = edit(&json!({"prompt": "blue", "images": [{"image_url": "media://1"}]}));
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{error}");
    assert_eq!(
        error["error"]["code"], "invalid_image",
        "a truncated PNG: {error}"
    );
    let (status, error) = edit(&json!({"prompt": "blue", "images": [{"image_url": "media://0"}]}));
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{error}");
    assert!(
        error["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("incompatible")),
        "{error}"
    );

    let speak = |format: &str| {
        let request = json!({"input": "hello", "response_format": format}).to_string();
        let mut audio = null_mut();
        let status = unsafe {
            inference_speech_generation(
                engine,
                request.as_ptr().cast::<c_char>(),
                request.len(),
                &mut audio,
            )
        };
        assert!(audio.is_null());
        (
            status,
            serde_json::from_str::<Value>(&last_error()).unwrap(),
        )
    };
    let (status, error) = speak("mp3");
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{error}");
    assert_eq!(error["error"]["code"], "invalid_response_format", "{error}");
    let (status, error) = speak("wav");
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{error}");
    assert!(
        error["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("incompatible")),
        "{error}"
    );

    let sing = |body: &Value| {
        let request = body.to_string();
        let mut audio = null_mut();
        let status = unsafe {
            inference_music_generation(
                engine,
                request.as_ptr().cast::<c_char>(),
                request.len(),
                &mut audio,
            )
        };
        assert!(audio.is_null());
        (
            status,
            serde_json::from_str::<Value>(&last_error()).unwrap(),
        )
    };
    let (status, error) = sing(&json!({"prompt": "harp", "key": "C"}));
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{error}");
    let (status, error) = sing(&json!({"prompt": "harp", "response_format": "mp3"}));
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{error}");
    assert_eq!(error["error"]["code"], "invalid_response_format", "{error}");
    let request = json!({"prompt": "harp"}).to_string();
    let mut song = null_mut();
    let status = unsafe {
        inference_music_generation_stream_open(
            engine,
            request.as_ptr().cast::<c_char>(),
            request.len(),
            &mut song,
        )
    };
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let mut events = Vec::new();
    loop {
        let (mut event, mut done) = (null_mut(), 0);
        let status = unsafe { inference_stream_next(song, -1, &mut event, &mut done) };
        assert_eq!(status, INFERENCE_OK, "{}", last_error());
        if done != 0 {
            break;
        }
        events.push(serde_json::from_str::<Value>(&take_string(event)).unwrap());
    }
    unsafe { inference_stream_free(song) };
    assert_eq!(events.len(), 1, "{events:?}");
    assert_eq!(events[0]["event"], "error", "{events:?}");
    let error = &events[0]["data"]["error"]["message"];
    assert!(
        error.as_str().is_some_and(|m| m.contains("incompatible")),
        "{error}"
    );

    let request = json!({"model": "no-such-model", "prompt": "x"}).to_string();
    let mut response = null_mut();
    let status = unsafe {
        inference_image_generation(
            engine,
            request.as_ptr().cast::<c_char>(),
            request.len(),
            &mut response,
        )
    };
    assert_eq!(status, INFERENCE_ERR_NOT_FOUND, "{}", last_error());
    assert!(response.is_null());
    let error: Value = serde_json::from_str(&last_error()).unwrap();
    assert_eq!(error["error"]["code"], "model_not_found", "{error}");

    unsafe {
        assert!(inference_blob_data(null()).is_null());
        assert_eq!(inference_blob_len(null()), 0);
        assert_eq!(
            CStr::from_ptr(inference_blob_mime_type(null())).to_bytes(),
            b""
        );
        inference_blob_free(null_mut());
        inference_engine_free(engine);
    }
}

#[test]
fn files_approvals_and_system_reports() {
    let dir = support::tiny_checkpoint().unwrap();
    let mut spec: Value = serde_json::from_str(&spec(dir.path())).unwrap();
    spec["agentic"] = json!({"agent_permission": "ask"});
    let (status, engine) = load(&spec.to_string());
    assert_eq!(
        status,
        INFERENCE_OK,
        "an engine may ask for approvals: {}",
        last_error()
    );

    let contents = b"col_a,col_b\n1,2\n";
    let mut response = null_mut();
    let status = unsafe {
        inference_file_upload(
            engine,
            contents.as_ptr(),
            contents.len(),
            c"table.csv".as_ptr(),
            c"text/csv".as_ptr(),
            c"user_data".as_ptr(),
            &mut response,
        )
    };
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let uploaded: Value = serde_json::from_str(&take_string(response)).unwrap();
    assert_eq!(uploaded["filename"], "table.csv", "{uploaded}");
    assert_eq!(uploaded["bytes"], contents.len(), "{uploaded}");
    let file_id = uploaded["id"].as_str().unwrap().to_string();

    let mut response = null_mut();
    assert_eq!(
        unsafe { inference_files_list(engine, &mut response) },
        INFERENCE_OK
    );
    let listed: Value = serde_json::from_str(&take_string(response)).unwrap();
    assert!(
        listed["data"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f["id"] == file_id.as_str()),
        "{listed}"
    );
    let (status, fetched) = by_id(inference_file_get, engine, &file_id);
    assert_eq!(status, INFERENCE_OK, "{fetched}");
    assert_eq!(fetched["mime_type"], "text/csv", "{fetched}");

    let mut blob = null_mut();
    let status = unsafe {
        inference_file_content(
            engine,
            file_id.as_ptr().cast::<c_char>(),
            file_id.len(),
            &mut blob,
        )
    };
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let (bytes, mime) = unsafe {
        (
            std::slice::from_raw_parts(inference_blob_data(blob), inference_blob_len(blob))
                .to_vec(),
            CStr::from_ptr(inference_blob_mime_type(blob))
                .to_str()
                .unwrap()
                .to_string(),
        )
    };
    unsafe { inference_blob_free(blob) };
    assert_eq!(
        (bytes.as_slice(), mime.as_str()),
        (&contents[..], "text/csv")
    );

    let (status, deleted) = by_id(inference_file_delete, engine, &file_id);
    assert_eq!(status, INFERENCE_OK, "{deleted}");
    assert_eq!(deleted["deleted"], true, "{deleted}");
    let (status, error) = by_id(inference_file_get, engine, &file_id);
    assert_eq!(status, INFERENCE_ERR_NOT_FOUND, "{error}");
    assert_eq!(error["error"]["code"], "file_not_found", "{error}");
    let mut blob = null_mut();
    let status = unsafe {
        inference_file_content(
            engine,
            file_id.as_ptr().cast::<c_char>(),
            file_id.len(),
            &mut blob,
        )
    };
    assert_eq!((status, blob.is_null()), (INFERENCE_ERR_NOT_FOUND, true));

    let upload = |data: *const u8, len: usize, filename: *const c_char| {
        let mut response = null_mut();
        let status = unsafe {
            inference_file_upload(
                engine,
                data,
                len,
                filename,
                null(),
                c"user_data".as_ptr(),
                &mut response,
            )
        };
        assert!(response.is_null());
        (status, last_error())
    };
    let (status, error) = upload(null(), 0, c"table.csv".as_ptr());
    assert_eq!(status, INFERENCE_ERR_INVALID_ARGUMENT);
    assert!(error.contains("data is NULL"), "{error}");
    let (status, error) = upload(contents.as_ptr(), contents.len(), null());
    assert_eq!(status, INFERENCE_ERR_INVALID_ARGUMENT);
    assert!(error.contains("filename"), "{error}");
    let oversized = vec![0_u8; inference_api::files::MAX_FILE_UPLOAD_BYTES + 1];
    let (status, error) = upload(oversized.as_ptr(), oversized.len(), c"big.bin".as_ptr());
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{error}");
    assert!(error.contains("file_too_large"), "{error}");

    let mut response = null_mut();
    let status = unsafe {
        inference_file_upload(
            engine,
            contents.as_ptr(),
            contents.len(),
            c"table.csv".as_ptr(),
            null(),
            c" ".as_ptr(),
            &mut response,
        )
    };
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{}", last_error());
    assert!(response.is_null());

    let approval_id = "approval-that-was-never-issued";
    let decision = json!({"decision": "approve"}).to_string();
    let mut response = null_mut();
    let status = unsafe {
        inference_approval_resolve(
            engine,
            approval_id.as_ptr().cast::<c_char>(),
            approval_id.len(),
            decision.as_ptr().cast::<c_char>(),
            decision.len(),
            &mut response,
        )
    };
    assert_eq!(status, INFERENCE_ERR_NOT_FOUND, "{}", last_error());
    let error: Value = serde_json::from_str(&last_error()).unwrap();
    assert_eq!(error["error"]["code"], "approval_not_found", "{error}");
    assert!(response.is_null());
    let status = unsafe {
        inference_approval_resolve(
            engine,
            null(),
            0,
            decision.as_ptr().cast::<c_char>(),
            decision.len(),
            &mut response,
        )
    };
    assert_eq!(
        (status, response.is_null()),
        (INFERENCE_ERR_INVALID_ARGUMENT, true)
    );

    for report in [inference_system_info, inference_system_doctor] {
        let mut response = null_mut();
        assert_eq!(
            unsafe { report(&mut response) },
            INFERENCE_OK,
            "{}",
            last_error()
        );
        let report: Value = serde_json::from_str(&take_string(response)).unwrap();
        assert!(report.is_object(), "{report}");
    }
    unsafe { inference_engine_free(engine) };
}

unsafe extern "C" fn unused_tool(
    _: *mut std::ffi::c_void,
    _: *const c_char,
    _: *const c_char,
    _: usize,
    _: *const c_char,
    _: usize,
    result: *mut inference_ffi::callbacks::inference_callback_result,
) {
    unsafe {
        inference_ffi::callbacks::inference_callback_result_fail(result, null());
    }
}

fn upload(engine: *const inference_engine) -> String {
    let contents = b"a,b\n";
    let mut response = null_mut();
    let status = unsafe {
        inference_file_upload(
            engine,
            contents.as_ptr(),
            contents.len(),
            c"table.csv".as_ptr(),
            c"text/csv".as_ptr(),
            c"user_data".as_ptr(),
            &mut response,
        )
    };
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let uploaded: Value = serde_json::from_str(&take_string(response)).unwrap();
    uploaded["id"].as_str().unwrap().to_string()
}

fn for_owner(
    engine: *const inference_engine,
    owner: &str,
) -> (inference_status, *mut inference_engine) {
    let mut scoped = null_mut();
    let status = unsafe {
        inference_engine_for_owner(
            engine,
            owner.as_ptr().cast::<c_char>(),
            owner.len(),
            &mut scoped,
        )
    };
    (status, scoped)
}

#[test]
fn an_owner_handle_reaches_only_what_it_stored() {
    let dir = support::tiny_checkpoint().unwrap();
    let (status, engine) = load(&spec(dir.path()));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let (status, team_a) = for_owner(engine, "team-a");
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let (status, team_b) = for_owner(engine, "team-b");
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    assert_eq!(for_owner(engine, "").0, INFERENCE_ERR_INVALID_ARGUMENT);

    let owned = upload(team_a);
    assert_eq!(by_id(inference_file_get, team_a, &owned).0, INFERENCE_OK);
    for other in [team_b, engine] {
        assert_eq!(
            by_id(inference_file_get, other, &owned).0,
            INFERENCE_ERR_NOT_FOUND
        );
    }
    let unscoped = upload(engine);
    assert_eq!(
        by_id(inference_file_get, team_a, &unscoped).0,
        INFERENCE_ERR_NOT_FOUND
    );

    // the engine stays loaded for the handles still open
    unsafe { inference_engine_free(engine) };
    assert_eq!(by_id(inference_file_get, team_a, &owned).0, INFERENCE_OK);
    unsafe {
        inference_engine_free(team_a);
        inference_engine_free(team_b);
    }
}

fn skill_files(skill_md: &str) -> [inference_skill_file; 1] {
    [inference_skill_file {
        path: c"SKILL.md".as_ptr(),
        data: skill_md.as_ptr(),
        len: skill_md.len(),
    }]
}

#[test]
fn host_callbacks_load_and_skills_are_stored() {
    use inference_ffi::callbacks::*;

    let dir = support::tiny_checkpoint().unwrap();
    let skills_root = tempfile::tempdir().unwrap();
    let mut spec: Value = serde_json::from_str(&spec(dir.path())).unwrap();
    spec["skills"] = json!({"root": skills_root.path()});
    let spec = spec.to_string();
    let definition = json!({
        "type": "function",
        "function": {"name": "lookup", "description": "Looks a word up.", "parameters": {"type": "object"}},
    })
    .to_string();
    let tools = [inference_host_tool {
        definition: definition.as_ptr().cast(),
        definition_len: definition.len(),
        callback: Some(unused_tool),
        user_data: null_mut(),
    }];
    let callbacks = inference_host_callbacks {
        tools: tools.as_ptr(),
        tool_count: tools.len(),
        search: None,
        search_user_data: null_mut(),
        progress: None,
        progress_user_data: null_mut(),
    };
    let mut engine = null_mut();
    let status = unsafe {
        inference_engine_load_with_callbacks(
            spec.as_ptr().cast(),
            spec.len(),
            &callbacks,
            &mut engine,
        )
    };
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    // a registered host tool rides along with requests; this model never calls it
    let (status, _) = chat(engine, &chat_request(false));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());

    let files = skill_files(
        "---\nname: csv-summary\ndescription: Summarizes a CSV file.\n---\nRead the file.\n",
    );
    let mut response = null_mut();
    let status =
        unsafe { inference_skill_upload(engine, files.as_ptr(), files.len(), &mut response) };
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let skill: Value = serde_json::from_str(&take_string(response)).unwrap();
    assert_eq!(skill["name"], "csv-summary", "{skill}");
    let skill_id = skill["id"].as_str().unwrap().to_string();

    let files =
        skill_files("---\nname: csv-summary\ndescription: Summarizes a CSV file, faster.\n---\n");
    let mut response = null_mut();
    let status = unsafe {
        inference_skill_version_upload(
            engine,
            skill_id.as_ptr().cast(),
            skill_id.len(),
            files.as_ptr(),
            files.len(),
            &mut response,
        )
    };
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    take_string(response);

    let mut response = null_mut();
    assert_eq!(
        unsafe { inference_skills_list(engine, &mut response) },
        INFERENCE_OK
    );
    let skills: Value = serde_json::from_str(&take_string(response)).unwrap();
    assert_eq!(skills["data"].as_array().unwrap().len(), 1, "{skills}");
    let mut response = null_mut();
    let status = unsafe {
        inference_skill_versions_list(
            engine,
            skill_id.as_ptr().cast(),
            skill_id.len(),
            &mut response,
        )
    };
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let versions: Value = serde_json::from_str(&take_string(response)).unwrap();
    assert_eq!(versions["data"].as_array().unwrap().len(), 2, "{versions}");

    let files = skill_files("no frontmatter");
    let mut response = null_mut();
    let status =
        unsafe { inference_skill_upload(engine, files.as_ptr(), files.len(), &mut response) };
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{}", last_error());
    assert!(response.is_null());
    unsafe { inference_engine_free(engine) };

    let bad_tools = [inference_host_tool {
        definition: c"not json".as_ptr(),
        definition_len: 8,
        callback: Some(unused_tool),
        user_data: null_mut(),
    }];
    let callbacks = inference_host_callbacks {
        tools: bad_tools.as_ptr(),
        tool_count: 1,
        search: None,
        search_user_data: null_mut(),
        progress: None,
        progress_user_data: null_mut(),
    };
    let mut engine = null_mut();
    let status = unsafe {
        inference_engine_load_with_callbacks(
            spec.as_ptr().cast(),
            spec.len(),
            &callbacks,
            &mut engine,
        )
    };
    assert_eq!(
        (status, engine.is_null()),
        (INFERENCE_ERR_INVALID_ARGUMENT, true)
    );
}

type QueryCall =
    unsafe extern "C" fn(*const inference_engine, *mut *mut inference_string) -> inference_status;

fn query(call: QueryCall, engine: *const inference_engine) -> (inference_status, Value) {
    let mut response = null_mut();
    let status = unsafe { call(engine, &mut response) };
    (status, stored_body(status, response))
}

#[test]
fn tokens_sessions_and_quantization_operations() {
    let dir = support::tiny_checkpoint().unwrap();
    let (status, engine) = load(&spec(dir.path()));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());

    let (status, tokens) = request_call(inference_tokenize, engine, &json!({"text": PROMPT}));
    assert_eq!(status, INFERENCE_OK, "{tokens}");
    assert!(!tokens["tokens"].as_array().unwrap().is_empty());
    let request = json!({"tokens": tokens["tokens"], "skip_special_tokens": true});
    let (status, text) = request_call(inference_detokenize, engine, &request);
    assert_eq!(status, INFERENCE_OK, "{text}");
    // The tiny tokenizer has no decoder, so its word-boundary markers come back as they are.
    let text = text["text"].as_str().unwrap().replace('\u{2581}', " ");
    assert_eq!(text, PROMPT);

    let (status, sessions) = query(inference_sessions_list, engine);
    assert_eq!(
        (status, sessions["data"].as_array().unwrap().len()),
        (INFERENCE_OK, 0)
    );
    let (status, missing) = by_id(inference_session_get, engine, "no-such-session");
    assert_eq!(status, INFERENCE_ERR_NOT_FOUND, "{missing}");
    let (status, deleted) = by_id(inference_session_delete, engine, "no-such-session");
    assert_eq!(
        (status, deleted["deleted"].clone()),
        (INFERENCE_OK, json!(false))
    );

    let put = |id: &str, body: &Value| {
        let body = body.to_string();
        let mut stored = null_mut();
        let status = unsafe {
            inference_session_put(
                engine,
                id.as_ptr().cast::<c_char>(),
                id.len(),
                body.as_ptr().cast::<c_char>(),
                body.len(),
                &mut stored,
            )
        };
        (status, stored_body(status, stored))
    };
    // The session wire format keeps each message field as the engine's `Either`.
    let session = json!({"messages": [{"role": {"Left": "user"}, "content": {"Left": PROMPT}}]});
    for id in ["s1", "s2"] {
        let (status, stored) = put(id, &session);
        assert_eq!(
            (status, stored["id"].clone()),
            (INFERENCE_OK, json!(id)),
            "{stored}"
        );
    }
    let (status, exported) = by_id(inference_session_get, engine, "s1");
    assert_eq!(status, INFERENCE_OK, "{exported}");
    assert_eq!(exported["messages"], session["messages"]);
    let (status, error) = put("s3", &json!({"messages": "not a list"}));
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{error}");
    let (_, sessions) = query(inference_sessions_list, engine);
    let mut ids = sessions["data"].as_array().unwrap().to_vec();
    ids.sort_by_key(|id| id.to_string());
    assert_eq!(ids, [json!("s1"), json!("s2")]);
    let (status, deleted) = by_id(inference_session_delete, engine, "s1");
    assert_eq!(
        (status, deleted["deleted"].clone()),
        (INFERENCE_OK, json!(true))
    );

    let (status, error) = request_call(
        inference_re_isq,
        engine,
        &json!({"ggml_type": "no-such-type"}),
    );
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{error}");
    let (status, error) = request_call(inference_re_isq, engine, &json!({"ggml_type": "q8_0"}));
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{error}");
    assert_eq!(error["error"]["code"], "requantize_failed", "{error}");
    let (status, report) = request_call(inference_calibration_status, engine, &json!({}));
    assert_eq!(
        (status, report["layers"].clone()),
        (INFERENCE_OK, json!(0)),
        "{report}"
    );
    let elsewhere = json!({"model": "no-such-model"});
    let (status, error) = request_call(inference_calibration_status, engine, &elsewhere);
    assert_eq!(status, INFERENCE_ERR_NOT_FOUND, "{error}");
    let (status, error) = request_call(
        inference_re_isq,
        engine,
        &json!({"ggml_type": "q8_0", "model": "no-such-model"}),
    );
    assert_eq!(status, INFERENCE_ERR_NOT_FOUND, "{error}");
    let (status, stats) = query(inference_models_cache_stats, engine);
    assert_eq!(status, INFERENCE_OK, "{stats}");
    assert!(stats["data"][0]["encoder_cache"].is_object(), "{stats}");
    let (status, speculative) = query(inference_models_speculative_stats, engine);
    assert_eq!(status, INFERENCE_OK, "{speculative}");
    assert_eq!(speculative["data"][0]["drafts"], 0, "{speculative}");
    let (status, error) = request_call(inference_calibration_start, engine, &json!({}));
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{error}");
    assert!(
        error["error"]["message"].as_str().unwrap().contains("ISQ"),
        "{error}"
    );

    let mut models = null_mut();
    assert_eq!(
        unsafe { inference_models_list(engine, &mut models) },
        INFERENCE_OK
    );
    let models: Value = serde_json::from_str(&take_string(models)).unwrap();
    assert!(
        models["data"][1]["max_model_len"].as_u64().unwrap() > 0,
        "{models}"
    );
    unsafe { inference_engine_free(engine) };
}

#[test]
fn online_calibration_collects_from_traffic_and_applies() {
    let dir = support::tiny_checkpoint().unwrap();
    let mut spec: Value = serde_json::from_str(&spec(dir.path())).unwrap();
    spec["runtime"]["isq"] = json!("q8_0");
    let (status, engine) = load(&spec.to_string());
    assert_eq!(status, INFERENCE_OK, "{}", last_error());

    let (status, started) = request_call(inference_calibration_start, engine, &json!({}));
    assert_eq!(
        (status, started["collecting"].clone()),
        (INFERENCE_OK, json!(true)),
        "{started}"
    );
    assert!(
        started["layers_tracking"].as_u64().unwrap() > 0,
        "{started}"
    );
    let (status, _) = chat(engine, &chat_request(false));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let (_, collected) = request_call(inference_calibration_status, engine, &json!({}));
    assert!(collected["total_rows"].as_u64().unwrap() > 0, "{collected}");
    let dir = tempfile::tempdir().unwrap();
    let cimatrix = dir.path().join("traffic.cimatrix");
    let request = json!({"save_cimatrix": cimatrix});
    let (status, applied) = request_call(inference_calibration_apply, engine, &request);
    assert_eq!(status, INFERENCE_OK, "{applied}");
    assert!(cimatrix.exists());
    let (_, after) = request_call(inference_calibration_status, engine, &json!({}));
    assert_eq!(after["collecting"], json!(false), "{after}");
    // The requantized model still serves.
    let (status, _) = chat(engine, &chat_request(false));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    unsafe { inference_engine_free(engine) };
}

#[test]
fn one_engine_serves_several_models_by_id() {
    // Two checkpoints, since each model's own id is also registered as an alias of its request id.
    let dirs = [
        support::tiny_checkpoint().unwrap(),
        support::tiny_checkpoint().unwrap(),
    ];
    let model = |dir: &tempfile::TempDir| json!({"MultimodalPlain": {"model_id": dir.path().to_string_lossy(), "dtype": "f32"}});
    let spec = json!({
        "models": [
            {"model": model(&dirs[0]), "model_id": "first"},
            {"model": model(&dirs[1]), "model_id": "second"},
        ],
        "default_model_id": "second",
        "runtime": {"device": "cpu"},
    });
    let (status, engine) = load(&spec.to_string());
    assert_eq!(status, INFERENCE_OK, "{}", last_error());

    let mut models = null_mut();
    assert_eq!(
        unsafe { inference_models_list(engine, &mut models) },
        INFERENCE_OK
    );
    let models: Value = serde_json::from_str(&take_string(models)).unwrap();
    let ids: Vec<_> = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].clone())
        .collect();
    assert!(
        ids.contains(&json!("first")) && ids.contains(&json!("second")),
        "{models}"
    );

    for id in ["first", "second", "default"] {
        let mut request: Value = serde_json::from_str(&chat_request(false)).unwrap();
        request["model"] = json!(id);
        let (status, response) = chat(engine, &request.to_string());
        assert_eq!(status, INFERENCE_OK, "{id}: {}", last_error());
        let response: Value = serde_json::from_str(&response.unwrap()).unwrap();
        assert_eq!(response["object"], "chat.completion", "{id}");
        // A response names the model as /v1/models lists it; "default" resolves to default_model_id.
        let served = if id == "default" { "second" } else { id };
        assert_eq!(response["model"], served, "{response}");

        let mut request: Value = serde_json::from_str(&completion_request(false)).unwrap();
        request["model"] = json!(id);
        let (status, completion) = request_call(inference_completion, engine, &request);
        assert_eq!(
            (status, completion["model"].clone()),
            (INFERENCE_OK, json!(served)),
            "{completion}"
        );
    }
    unsafe { inference_engine_free(engine) };
}

// Two ids and a string answer, as `inference_container_file_get` and `inference_session_fork` take them.
fn by_two(
    call: unsafe extern "C" fn(
        *const inference_engine,
        *const c_char,
        usize,
        *const c_char,
        usize,
        *mut *mut inference_string,
    ) -> inference_status,
    engine: *const inference_engine,
    first: &str,
    second: &str,
) -> (inference_status, Value) {
    let mut response = null_mut();
    let status = unsafe {
        call(
            engine,
            first.as_ptr().cast::<c_char>(),
            first.len(),
            second.as_ptr().cast::<c_char>(),
            second.len(),
            &mut response,
        )
    };
    (status, stored_body(status, response))
}

#[test]
fn what_a_server_needs_beyond_requests_is_exported() {
    let dir = support::tiny_checkpoint().unwrap();
    let (status, engine) = load(&spec(dir.path()));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());

    let (_, models) = query(inference_models_list, engine);
    let defaults = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|card| card["default"] == json!(true));
    assert_eq!(defaults.count(), 1, "{models}");
    for (model, served) in [("default", true), ("no-such-model", false)] {
        let (status, answer) =
            request_call(inference_model_served, engine, &json!({"model_id": model}));
        assert_eq!(
            (status, answer["served"].clone()),
            (INFERENCE_OK, json!(served)),
            "{answer}"
        );
    }
    let (status, tools) = query(inference_mcp_tools_list, engine);
    assert_eq!(
        (status, tools["data"].clone()),
        (INFERENCE_OK, json!([])),
        "{tools}"
    );
    let (status, listed) = by_id(inference_container_files_list, engine, "cntr_unused");
    assert_eq!(
        (status, listed["data"].clone()),
        (INFERENCE_OK, json!([])),
        "{listed}"
    );
    let file_id = upload(engine);
    let (status, outside) = by_two(
        inference_container_file_get,
        engine,
        "cntr_unused",
        &file_id,
    );
    assert_eq!(status, INFERENCE_ERR_NOT_FOUND, "{outside}");
    let mut blob = null_mut();
    let status = unsafe {
        inference_container_file_content(
            engine,
            c"cntr_unused".as_ptr(),
            "cntr_unused".len(),
            file_id.as_ptr().cast::<c_char>(),
            file_id.len(),
            &mut blob,
        )
    };
    assert_eq!((status, blob.is_null()), (INFERENCE_ERR_NOT_FOUND, true));

    let session =
        json!({"messages": [{"role": {"Left": "user"}, "content": {"Left": PROMPT}}]}).to_string();
    let (status, stored) = by_two(inference_session_put, engine, "fork-source", &session);
    assert_eq!(status, INFERENCE_OK, "{stored}");
    let (status, forked) = by_two(
        inference_session_fork,
        engine,
        "fork-source",
        r#"{"num_turns": 0}"#,
    );
    assert_eq!(status, INFERENCE_OK, "{forked}");
    let fork = forked["id"].as_str().unwrap();
    assert_ne!(fork, "fork-source");
    assert_eq!(by_id(inference_session_get, engine, fork).0, INFERENCE_OK);
    let (status, error) = by_two(
        inference_session_fork,
        engine,
        "no-such-session",
        r#"{"num_turns": 0}"#,
    );
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{error}");

    let tune = r#"{"model_id": "org/model", "dtype": "no-such-dtype"}"#;
    let mut response = null_mut();
    let status =
        unsafe { inference_model_tune(tune.as_ptr().cast::<c_char>(), tune.len(), &mut response) };
    assert_eq!(
        (status, response.is_null()),
        (INFERENCE_ERR_INVALID_REQUEST, true)
    );
    unsafe { inference_engine_free(engine) };
}

#[test]
fn models_are_added_made_default_aliased_and_removed_at_runtime() {
    let dir = support::tiny_checkpoint().unwrap();
    let (status, engine) = load(&spec(dir.path()));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let model =
        json!({"MultimodalPlain": {"model_id": dir.path().to_string_lossy(), "dtype": "f32"}});

    let (status, added) = request_call(
        inference_model_add,
        engine,
        &json!({"model": model, "model_id": "second"}),
    );
    assert_eq!(status, INFERENCE_OK, "{added}");
    assert_eq!(added, json!({"model_id": "second", "status": "loaded"}));
    let (status, again) = request_call(
        inference_model_add,
        engine,
        &json!({"model": model, "model_id": "second"}),
    );
    assert_eq!(
        (status, again["error"]["code"].clone()),
        (INFERENCE_ERR_INVALID_REQUEST, json!("model_conflict"))
    );

    let (status, default) = request_call(
        inference_model_set_default,
        engine,
        &json!({"model_id": "second"}),
    );
    assert_eq!(
        (status, default),
        (INFERENCE_OK, json!({"model_id": "second"}))
    );
    let (_, models) = query(inference_models_list, engine);
    let default_card = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|card| card["default"] == json!(true))
        .cloned();
    assert_eq!(
        default_card.map(|card| card["id"].clone()),
        Some(json!("second")),
        "{models}"
    );

    let alias = json!({"alias": "spare", "model_id": "second"});
    let (status, aliased) = request_call(inference_model_alias, engine, &alias);
    assert_eq!((status, aliased), (INFERENCE_OK, alias));
    let (_, served) = request_call(
        inference_model_served,
        engine,
        &json!({"model_id": "spare"}),
    );
    assert_eq!(served["served"], json!(true), "{served}");
    let (status, reserved) = request_call(
        inference_model_alias,
        engine,
        &json!({"alias": "default", "model_id": "second"}),
    );
    assert_eq!(
        (status, reserved["error"]["code"].clone()),
        (INFERENCE_ERR_INVALID_REQUEST, json!("model_conflict"))
    );
    let (status, unknown) = request_call(
        inference_model_alias,
        engine,
        &json!({"alias": "a", "model_id": "no-such-model"}),
    );
    assert_eq!(status, INFERENCE_ERR_NOT_FOUND, "{unknown}");

    let (status, removed) = request_call(
        inference_model_remove,
        engine,
        &json!({"model_id": "second"}),
    );
    assert_eq!(
        (status, removed),
        (INFERENCE_OK, json!({"model_id": "second"}))
    );
    let (_, served) = request_call(
        inference_model_served,
        engine,
        &json!({"model_id": "second"}),
    );
    assert_eq!(served["served"], json!(false), "{served}");
    unsafe { inference_engine_free(engine) };
}

#[test]
fn an_engine_started_empty_serves_the_models_added_to_it() {
    let dir = support::tiny_checkpoint().unwrap();
    let (status, engine) = load(&json!({"runtime": {"device": "cpu"}}).to_string());
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let (_, models) = query(inference_models_list, engine);
    assert_eq!(models["data"], json!([]), "{models}");
    let (status, error) = chat(engine, &chat_request(false));
    assert_eq!(status, INFERENCE_ERR_NOT_FOUND, "{error:?}");

    let model =
        json!({"MultimodalPlain": {"model_id": dir.path().to_string_lossy(), "dtype": "f32"}});
    let (status, added) = request_call(
        inference_model_add,
        engine,
        &json!({"model": model, "model_id": "only", "paged_context_len": 256}),
    );
    assert_eq!(status, INFERENCE_OK, "{added}");
    // the first model added becomes the default
    let (status, response) = chat(engine, &chat_request(false));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let response: Value = serde_json::from_str(&response.unwrap()).unwrap();
    assert!(response["usage"]["completion_tokens"].as_u64().unwrap() > 0);

    let (status, removed) =
        request_call(inference_model_remove, engine, &json!({"model_id": "only"}));
    assert_eq!(
        (status, removed),
        (INFERENCE_OK, json!({"model_id": "only"}))
    );
    let (_, models) = query(inference_models_list, engine);
    assert_eq!(models["data"], json!([]), "{models}");
    let (status, _) = chat(engine, &chat_request(false));
    assert_eq!(status, INFERENCE_ERR_NOT_FOUND);
    unsafe { inference_engine_free(engine) };
}

fn score(
    engine: *const inference_engine,
    request: &Value,
    logits: bool,
) -> (inference_status, Value, Vec<f32>) {
    let request = request.to_string();
    let (mut response, mut blob): (*mut inference_string, *mut inference_blob) =
        (null_mut(), null_mut());
    let out_blob = if logits {
        &mut blob as *mut _
    } else {
        null_mut()
    };
    let status = unsafe {
        inference_prompt_logits(
            engine,
            request.as_ptr().cast::<c_char>(),
            request.len(),
            &mut response,
            out_blob,
        )
    };
    // An invalid argument's detail is plain text, not an error envelope.
    let body = match status {
        INFERENCE_ERR_INVALID_ARGUMENT => Value::String(last_error()),
        status => stored_body(status, response),
    };
    let floats = if blob.is_null() {
        Vec::new()
    } else {
        let bytes = unsafe {
            std::slice::from_raw_parts(inference_blob_data(blob), inference_blob_len(blob))
        };
        let floats = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        unsafe { inference_blob_free(blob) };
        floats
    };
    (status, body, floats)
}

#[test]
fn a_prompt_is_scored_by_log_probabilities_and_its_logits_agree() {
    let dir = support::tiny_checkpoint().unwrap();
    let (status, engine) = load(&spec(dir.path()));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());

    let (status, scored, none) = score(engine, &json!({"prompt": PROMPT}), false);
    assert_eq!(status, INFERENCE_OK, "{scored}");
    assert!(none.is_empty());
    let tokens = scored["tokens"].as_array().unwrap().len();
    let logprobs = scored["token_logprobs"].as_array().unwrap();
    assert_eq!(logprobs.len(), tokens);
    assert!(logprobs[0].is_null());
    assert!(
        logprobs[1..].iter().all(|p| p.as_f64().unwrap() <= 0.0),
        "{scored}"
    );

    let ids: Vec<u32> = scored["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_u64().unwrap() as u32)
        .collect();
    let (status, again, logits) = score(engine, &json!({"prompt": ids, "output": "logits"}), true);
    assert_eq!(status, INFERENCE_OK, "{again}");
    let vocab = again["vocab_size"].as_u64().unwrap() as usize;
    assert_eq!(logits.len(), tokens * vocab);
    // The logprob of token 1 is the log-softmax of row 0 at that token.
    let row = &logits[..vocab];
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = max + row.iter().map(|x| (x - max).exp()).sum::<f32>().ln();
    let expected = row[ids[1] as usize] - lse;
    assert!((again["token_logprobs"][1].as_f64().unwrap() as f32 - expected).abs() < 1e-3);

    let (status, error, _) = score(
        engine,
        &json!({"prompt": PROMPT, "output": "logits"}),
        false,
    );
    assert_eq!(status, INFERENCE_ERR_INVALID_ARGUMENT, "{error}");
    let (status, error, _) = score(engine, &json!({"prompt": [ids[0]]}), false);
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{error}");
    unsafe { inference_engine_free(engine) };
}

const FORCED: &str = "forced";

// Leaves only the vocabulary's last token sampleable, counting the steps it ran in.
unsafe extern "C" fn force_last_token(
    user_data: *mut std::ffi::c_void,
    logits: *mut f32,
    vocab_size: usize,
    _: *const u32,
    context_len: usize,
) -> i32 {
    let calls = unsafe { &*user_data.cast::<std::sync::atomic::AtomicUsize>() };
    calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    if context_len == 0 {
        return 1;
    }
    let logits = unsafe { std::slice::from_raw_parts_mut(logits, vocab_size) };
    logits.fill(f32::NEG_INFINITY);
    logits[vocab_size - 1] = 0.0;
    0
}

unsafe extern "C" fn refuse(
    _: *mut std::ffi::c_void,
    _: *mut f32,
    _: usize,
    _: *const u32,
    _: usize,
) -> i32 {
    1
}

fn register(
    engine: *const inference_engine,
    name: &str,
    callback: inference_ffi::callbacks::inference_logits_processor_callback,
    user_data: *mut std::ffi::c_void,
) -> inference_status {
    unsafe {
        inference_engine_register_logits_processor(
            engine,
            name.as_ptr().cast::<c_char>(),
            name.len(),
            Some(callback),
            user_data,
        )
    }
}

fn unregister(engine: *const inference_engine, name: &str) -> inference_status {
    unsafe {
        inference_engine_unregister_logits_processor(
            engine,
            name.as_ptr().cast::<c_char>(),
            name.len(),
        )
    }
}

fn processed_chat(
    engine: *const inference_engine,
    names: &[&str],
) -> (inference_status, Option<String>) {
    let request = json!({
        "model": "default",
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "logprobs": true,
        "top_logprobs": 1,
        "logits_processors": names,
    });
    chat(engine, &request.to_string())
}

#[test]
fn a_registered_logits_processor_steers_the_requests_that_name_it() {
    let dir = support::tiny_checkpoint().unwrap();
    let (status, engine) = load(&spec(dir.path()));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let calls = Box::new(std::sync::atomic::AtomicUsize::new(0));
    let user_data = std::ptr::from_ref(&*calls).cast_mut().cast();

    assert_eq!(
        register(engine, FORCED, force_last_token, user_data),
        INFERENCE_OK
    );
    assert_eq!(
        register(engine, FORCED, force_last_token, user_data),
        INFERENCE_ERR_INVALID_REQUEST
    );
    assert!(
        last_error().contains("logits_processor_conflict"),
        "{}",
        last_error()
    );

    let (status, response) = processed_chat(engine, &[FORCED]);
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let response: Value = serde_json::from_str(&response.unwrap()).unwrap();
    let tokens = decoded_tokens(&response);
    assert!(!tokens.is_empty(), "{response}");
    assert!(tokens.iter().all(|token| *token == tokens[0]), "{response}");
    assert_eq!(
        calls.load(std::sync::atomic::Ordering::SeqCst),
        tokens.len()
    );

    assert_eq!(
        register(engine, "refusing", refuse, null_mut()),
        INFERENCE_OK
    );
    // The host's failure is the engine's to report, so its detail stays out of the error body.
    let (status, _) = processed_chat(engine, &["refusing"]);
    assert_eq!(status, INFERENCE_ERR_RUNTIME, "{}", last_error());

    assert_eq!(unregister(engine, FORCED), INFERENCE_OK);
    assert_eq!(unregister(engine, FORCED), INFERENCE_ERR_NOT_FOUND);
    let (status, _) = processed_chat(engine, &[FORCED]);
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{}", last_error());
    unsafe { inference_engine_free(engine) };
}

const LATE_TOOL: &str = "late_lookup";

// Forces its tokens then EOS: the next token follows the longest start of them the context already ends with.
struct Script {
    tokens: Vec<u32>,
}

unsafe extern "C" fn play_script(
    user_data: *mut std::ffi::c_void,
    logits: *mut f32,
    vocab_size: usize,
    context: *const u32,
    context_len: usize,
) -> i32 {
    let script = unsafe { &*user_data.cast::<Script>() };
    let context = unsafe { std::slice::from_raw_parts(context, context_len) };
    let played = (0..=script.tokens.len())
        .rev()
        .find(|&n| context.ends_with(&script.tokens[..n]))
        .unwrap_or(0);
    let next = script.tokens.get(played).copied().unwrap_or(TINY_EOS);
    let logits = unsafe { std::slice::from_raw_parts_mut(logits, vocab_size) };
    logits.fill(f32::NEG_INFINITY);
    logits[next as usize] = 0.0;
    0
}

unsafe extern "C" fn counted_tool(
    user_data: *mut std::ffi::c_void,
    _: *const c_char,
    _: *const c_char,
    _: usize,
    _: *const c_char,
    _: usize,
    result: *mut inference_ffi::callbacks::inference_callback_result,
) {
    let calls = unsafe { &*user_data.cast::<std::sync::atomic::AtomicUsize>() };
    calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let answer = "found";
    unsafe {
        inference_ffi::callbacks::inference_callback_result_set(
            result,
            answer.as_ptr().cast(),
            answer.len(),
        )
    };
}

#[test]
fn a_tool_registered_after_load_answers_the_requests_that_name_it() {
    let dir = support::tiny_checkpoint().unwrap();
    let (status, engine) = load(&spec(dir.path()));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());

    let calls = json!([{"name": LATE_TOOL, "arguments": {}}]).to_string();
    let request = json!({"text": calls, "add_special_tokens": false});
    let (status, tokenized) = request_call(inference_tokenize, engine, &request);
    assert_eq!(status, INFERENCE_OK, "{tokenized}");
    let tokens = tokenized["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_u64().unwrap() as u32);
    let script = Box::new(Script {
        tokens: tokens.collect(),
    });
    let script_data = std::ptr::from_ref(&*script).cast_mut().cast();
    assert_eq!(
        register(engine, "late-script", play_script, script_data),
        INFERENCE_OK
    );

    let counter = Box::new(std::sync::atomic::AtomicUsize::new(0));
    let definition = json!({
        "type": "function",
        "function": {"name": LATE_TOOL, "parameters": {"type": "object", "properties": {}}},
    })
    .to_string();
    let tool = inference_ffi::callbacks::inference_host_tool {
        definition: definition.as_ptr().cast(),
        definition_len: definition.len(),
        callback: Some(counted_tool),
        user_data: std::ptr::from_ref(&*counter).cast_mut().cast(),
    };
    assert_eq!(
        unsafe { inference_engine_register_tool(engine, &tool) },
        INFERENCE_OK
    );
    assert_eq!(
        unsafe { inference_engine_register_tool(engine, &tool) },
        INFERENCE_ERR_INVALID_REQUEST
    );
    assert!(
        last_error().contains("host_tool_conflict"),
        "{}",
        last_error()
    );

    let request = json!({
        "model": "default",
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 128,
        "max_tool_rounds": 1,
        "logits_processors": ["late-script"],
        "host_tools": [LATE_TOOL],
    });
    let (status, response) = chat(engine, &request.to_string());
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let response: Value = serde_json::from_str(&response.unwrap()).unwrap();
    assert_eq!(
        response["agentic_tool_calls"][0]["result_content"], "found",
        "{response}"
    );
    assert_eq!(counter.load(std::sync::atomic::Ordering::SeqCst), 1);

    let unregister_tool = |name: &str| unsafe {
        inference_engine_unregister_tool(engine, name.as_ptr().cast(), name.len())
    };
    assert_eq!(unregister_tool(LATE_TOOL), INFERENCE_OK);
    assert_eq!(unregister_tool(LATE_TOOL), INFERENCE_ERR_NOT_FOUND);
    unsafe { inference_engine_free(engine) };
}

#[test]
fn a_chat_tokenizes_as_its_template_renders_it_and_counts_the_same() {
    let dir = support::tiny_checkpoint().unwrap();
    let (status, engine) = load(&spec(dir.path()));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());

    let text = json!({"text": PROMPT, "add_special_tokens": false});
    let (status, plain) = request_call(inference_tokenize, engine, &text);
    assert_eq!(status, INFERENCE_OK, "{plain}");
    let chat = json!({"model": "default", "messages": [{"role": "user", "content": PROMPT}]});
    let (status, templated) = request_call(inference_tokenize_chat, engine, &chat);
    assert_eq!(status, INFERENCE_OK, "{templated}");
    let (plain, templated) = (
        plain["tokens"].as_array().unwrap(),
        templated["tokens"].as_array().unwrap(),
    );
    assert!(templated.len() > plain.len(), "{templated:?}");
    assert!(
        templated
            .windows(plain.len())
            .any(|window| window == plain.as_slice())
    );

    unsafe { inference_engine_free(engine) };
}

// a progress callback's user_data: the events it was given, as JSON
unsafe extern "C" fn record_progress(
    user_data: *mut std::ffi::c_void,
    event: *const c_char,
    event_len: usize,
) {
    let events = unsafe { &*(user_data as *const std::sync::Mutex<Vec<Value>>) };
    let bytes = unsafe { std::slice::from_raw_parts(event.cast::<u8>(), event_len) };
    events
        .lock()
        .unwrap()
        .push(serde_json::from_slice(bytes).unwrap());
}

#[test]
fn a_load_reports_each_stage_from_start_to_end() {
    use inference_ffi::callbacks::*;

    let events = std::sync::Mutex::new(Vec::<Value>::new());
    let dir = support::tiny_checkpoint().unwrap();
    let spec = spec(dir.path());
    let callbacks = inference_host_callbacks {
        tools: null(),
        tool_count: 0,
        search: None,
        search_user_data: null_mut(),
        progress: Some(record_progress),
        progress_user_data: &events as *const _ as *mut std::ffi::c_void,
    };
    let mut engine = null_mut();
    let status = unsafe {
        inference_engine_load_with_callbacks(
            spec.as_ptr().cast(),
            spec.len(),
            &callbacks,
            &mut engine,
        )
    };
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    unsafe { inference_engine_free(engine) };

    let events = events.into_inner().unwrap();
    assert!(!events.is_empty(), "the load reported nothing");
    let mut stages: Vec<&str> = events
        .iter()
        .map(|e| e["stage"].as_str().unwrap())
        .collect();
    stages.dedup();
    for stage in stages {
        let of_stage: Vec<&Value> = events.iter().filter(|e| e["stage"] == stage).collect();
        assert_eq!(of_stage[0]["done"], 0, "{stage}: {of_stage:?}");
        let last = of_stage.last().unwrap();
        assert_eq!(last["done"], last["total"], "{stage}: {of_stage:?}");
        assert_eq!(last["unit"], "items", "{stage}: {of_stage:?}");
    }
}

fn json_call(
    call: unsafe extern "C" fn(
        *const c_char,
        usize,
        *mut *mut inference_string,
    ) -> inference_status,
    request: &Value,
) -> (inference_status, Option<Value>) {
    let request = request.to_string();
    let mut response = null_mut();
    let status = unsafe { call(request.as_ptr().cast(), request.len(), &mut response) };
    let body =
        (status == INFERENCE_OK).then(|| serde_json::from_str(&take_string(response)).unwrap());
    (status, body)
}

fn write_gguf(path: &std::path::Path, architecture: &str) {
    let architecture = inference_tensor::quantized::gguf_file::Value::String(architecture.into());
    let mut file = std::fs::File::create(path).unwrap();
    inference_tensor::quantized::gguf_file::write(
        &mut file,
        &[("general.architecture", &architecture)],
        &[],
    )
    .unwrap();
}

#[test]
fn model_inventory_inspects_scans_and_reports_errors() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("Tiny-Q8_0.gguf");
    write_gguf(&model, "llama");
    write_gguf(&dir.path().join("foreign-Q8_0.gguf"), "audiocpp");

    let (status, inspected) = json_call(inference_model_inspect, &json!({"path": model}));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let inspected = inspected.unwrap();
    assert_eq!(inspected["kind"], "text");
    assert_eq!(inspected["quantization"], "Q8_0");

    let (status, scan) = json_call(
        inference_models_scan,
        &json!({"folders": [dir.path()], "hf_cache": false}),
    );
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let scan = scan.unwrap();
    assert_eq!(scan["models"].as_array().unwrap().len(), 2, "{scan}");
    assert!(scan["hf_cache"].is_null());

    for (call, request) in [
        (
            inference_model_inspect as _,
            json!({"path": dir.path().join("missing.gguf")}),
        ),
        (inference_models_scan as _, json!({"folders": "not a list"})),
        (
            inference_hf_cache_delete as _,
            json!({"repo_id": "../escape"}),
        ),
    ] {
        assert_eq!(
            json_call(call, &request).0,
            INFERENCE_ERR_INVALID_REQUEST,
            "{request}"
        );
    }
}

#[test]
fn a_download_of_cached_files_reports_them_and_ends_done() {
    let hub = tempfile::tempdir().unwrap();
    let repo = hub.path().join("models--acme--tiny");
    let snapshot = repo.join("snapshots").join("abc123");
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs").join("main"), "abc123").unwrap();
    std::fs::write(snapshot.join("config.json"), "{}").unwrap();

    let request = json!({
        "repo_id": "acme/tiny",
        "files": ["config.json"],
        "token_source": "none",
        "hf_cache_path": hub.path(),
    })
    .to_string();
    let mut stream = null_mut();
    let status = unsafe {
        inference_model_download_open(request.as_ptr().cast(), request.len(), &mut stream)
    };
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let events = drain(stream);
    let names = events
        .iter()
        .map(|event| event["event"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(names, ["files", "progress", "done"], "{events:?}");
    assert_eq!(
        events[1]["data"],
        json!({"file": "config.json", "done": 2, "total": 2})
    );
    let files = events[2]["data"]["files"].as_array().unwrap();
    assert!(files[0].as_str().unwrap().ends_with("config.json"));

    let invalid = json!({"repo_id": "acme/tiny", "quant": 4}).to_string();
    let status = unsafe {
        inference_model_download_open(invalid.as_ptr().cast(), invalid.len(), &mut stream)
    };
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST);
}

#[test]
fn tools_reach_the_template_as_the_client_sent_them() {
    let dir = support::tiny_checkpoint().unwrap();
    // refuses the request with the tools it would have written, so the error carries the prompt's text
    let template = dir.path().join("refusing.jinja");
    std::fs::write(
        &template,
        "{% if tools %}{{ raise_exception(tools | tojson) }}{% endif %}",
    )
    .unwrap();
    let mut spec: Value = serde_json::from_str(&spec(dir.path())).unwrap();
    spec["runtime"]["chat_template"] = json!(template);
    let (status, engine) = load(&spec.to_string());
    assert_eq!(status, INFERENCE_OK, "{}", last_error());

    let tools = concat!(
        r#"[{"function": {"parameters": {"required": ["zone"], "properties": {"zone": {"type": "string"}, "#,
        r#""area": {"examples": [1.0, 2], "type": "number"}}, "type": "object"}, "returns": {"type": "string"}, "#,
        r#""name": "find_place"}, "cache_control": {"type": "ephemeral"}, "type": "function"}]"#
    );
    let request = format!(
        r#"{{"model": "default", "messages": [{{"role": "user", "content": "hi"}}], "tools": {tools}}}"#
    );
    let refusal = || {
        let error: Value = serde_json::from_str(&last_error()).unwrap();
        error["error"]["message"].as_str().unwrap().to_string()
    };
    let (status, _) = chat(engine, &request);
    assert_ne!(status, INFERENCE_OK);
    assert!(refusal().contains(tools), "{}", refusal());
    let mut response = null_mut();
    let status = unsafe {
        inference_tokenize_chat(
            engine,
            request.as_ptr().cast(),
            request.len(),
            &mut response,
        )
    };
    assert_ne!(status, INFERENCE_OK);
    assert!(refusal().contains(tools), "{}", refusal());
    unsafe { inference_engine_free(engine) };
}

fn push_audio(
    engine: *const inference_engine,
    id: &str,
    audio: &[u8],
) -> (inference_status, Value) {
    let mut response = null_mut();
    let status = unsafe {
        inference_audio_buffer_push(
            engine,
            id.as_ptr().cast::<c_char>(),
            id.len(),
            audio.as_ptr(),
            audio.len(),
            &mut response,
        )
    };
    let text = if response.is_null() {
        last_error()
    } else {
        take_string(response)
    };
    (status, serde_json::from_str(&text).unwrap())
}

#[test]
fn a_chat_request_names_an_audio_buffer() {
    const SAMPLES: usize = 20_000;
    const PIECE: usize = 7_002;
    let dir = fish_support::tiny_checkpoint().unwrap();
    let (status, engine) = load(&spec(dir.path()));
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let (status, buffer) = by_id(inference_audio_buffer_open, engine, "{}");
    assert_eq!(status, INFERENCE_OK, "{buffer}");
    let id = buffer["id"].as_str().unwrap();
    for piece in vec![1u8; 2 * SAMPLES].chunks(PIECE) {
        let (status, pushed) = push_audio(engine, id, piece);
        assert_eq!(status, INFERENCE_OK, "{pushed}");
    }
    let (status, odd) = push_audio(engine, id, &[0]);
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{odd}");
    let request = json!({
        "model": "default",
        "messages": [{"role": "user", "content": [
            {"type": "audio_url", "audio_url": {"url": buffer["url"]}},
            {"type": "text", "text": PROMPT},
        ]}],
        "max_tokens": MAX_TOKENS,
    })
    .to_string();
    let (status, _) = chat(engine, &request);
    assert_eq!(status, INFERENCE_OK, "{}", last_error());
    let (status, buffer) = by_id(inference_audio_buffer_get, engine, id);
    assert_eq!(status, INFERENCE_OK, "{buffer}");
    assert_eq!(
        (&buffer["ended"], &buffer["duration"]),
        (&json!(true), &json!(1.25))
    );
    let (status, late) = push_audio(engine, id, &[0, 0]);
    assert_eq!(status, INFERENCE_ERR_INVALID_REQUEST, "{late}");
    assert_eq!(late["error"]["code"], "audio_buffer_ended", "{late}");
    let (status, deleted) = by_id(inference_audio_buffer_delete, engine, id);
    assert_eq!((status, &deleted["deleted"]), (INFERENCE_OK, &json!(true)));
    let (status, gone) = by_id(inference_audio_buffer_get, engine, id);
    assert_eq!(status, INFERENCE_ERR_NOT_FOUND, "{gone}");
    unsafe { inference_engine_free(engine) };
}

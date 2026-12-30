---
title: HTTP API semantics
description: Streaming event types, authentication, approval flow, and protocol behavior that the generated OpenAPI reference does not express.
---

Every endpoint, request schema, and response schema is in the [generated HTTP API reference](/reference/http-api-generated/), produced from the server's OpenAPI document. This page covers what a schema cannot say: streaming wire formats, authentication, and cross-request semantics.

## Discovering the API from a running server

- `GET /docs` serves a Swagger UI for the exact build you are running.
- `GET /api-doc/openapi.json` serves the raw OpenAPI document.
- `GET /` is an alias for `GET /health`: returns 200 when the server is up. Neither verifies model load status.

## Authentication

A server is open unless it is given API keys. An open server accepts and ignores `Authorization: Bearer ...` (OpenAI clients) and `x-api-key` plus `anthropic-version` headers (Anthropic clients), so SDKs that require a key at initialization work with any non-empty string. Its clients share one store, so an id it hands out is all it takes to reach that file, session or stored response; ids are random and never listed unless the server opts in.

With keys (`--api-keys-file`, or `INFERENCE_RS_API_KEY` for one key; see the [CLI and TOML reference](/reference/cli-toml-config/)), every request but the `GET /health` and `GET /` probes must carry one, as `Authorization: Bearer <key>` or `x-api-key: <key>`; a missing or unknown key gets 401 with code `invalid_api_key` (in the Anthropic envelope on `/v1/messages`). `/metrics` needs a key too. Each key names an owner. The files, audio buffers, agent sessions, code-execution and shell sandboxes, stored responses, background responses, skills and approvals a request creates are its owner's, and another owner's come back as 404. The exception is a session id another owner holds, which is refused with 400 `session_id ... is in use` rather than taken over, so choose random session ids. `GET /v1/files` lists the caller's own files. Skills uploaded before keys were set belong to no owner and are not visible to keyed requests.

Keys separate what clients store. The server-wide operations (the model manager's routes, model add, remove, unload, reload and tuning, ISQ and calibration, LoRA adapter changes when enabled, the system doctor) are an admin's: a key whose owner the server names with `--admin`, or, on a server without keys, a client connecting from the server's own machine (over loopback, or from the very address it connected to). A request carrying a proxy's forwarding headers (`Forwarded`, `X-Forwarded-For`, `X-Forwarded-Host`, `X-Real-IP`, `Via`) is never local; a proxy that adds none and rewrites `Host` to `localhost` makes every client look local, so put keys on a proxied server. A browser on that machine counts only on the server's own pages at a name for this machine (`localhost`, a loopback address, the address it connected to, or the machine's single-label hostname when it resolves to that address): its `Sec-Fetch-Site` or `Origin` must be the server's, so another site the user opens, or a name rebound to this machine, cannot act as admin. Anyone else gets 403 with code `admin_required`. The stores share their capacity limits (sessions, files and their bytes), so one client can evict another's oldest entries. The KV prefix cache is shared, so the time to the first token can show that another client sent the same prompt prefix. Keys don't encrypt anything: put TLS in front (a reverse proxy) before sending them over a network. An application that mounts its own routes after `build()` covers them with `inference_server_core::auth::require`.

A browser signs in once: `POST /auth/session` with `{"key": "..."}` sets an `HttpOnly`, `SameSite=Strict` cookie naming a server-side session (never the key itself) that the API, the web UI and its media accept in place of a key for 12 hours; `DELETE /auth/session` signs it out. The web UI prompts for a key when a request comes back 401, and each owner sees only its own saved chats. The UI page and its scripts load without a key. A signed-in browser's cookie changes nothing unless the request comes from the server's own origin (`Sec-Fetch-Site` or `Origin`), so another site or port on the same host can't act through it. The MCP endpoint (`--mcp-port`) takes the same keys, as headers only.

## Model routing

The request `model` field selects among loaded models. `"default"` (or omitting the field) targets the configured default model; with a single `-m` model that is the only model. `GET /v1/models` lists real ids plus per-model `status` (`loaded`, `unloaded`, `reloading`), `tools_available`, `mcp_tools_count`, `mcp_servers_connected`, and, for a loaded model (and the `default` entry), `max_model_len` (the longest sequence it accepts: its context length, or what its PagedAttention KV cache holds when that is less), `category` (`text`, `multimodal`, `diffusion`, `transcription`, `voice_activity`, `diarization`, `language_id`, `speech`, `music`, `embedding`), `modalities` (`{"input": [...], "output": [...]}`) and `generation_defaults` (from its `generation_config.json`; its temperature, top-k, top-p, min-p, repetition penalty and `no_repeat_ngram_size` fill a request's unset sampling fields). A speech model also reports `speech`, what a request to it may carry: `voice`, `reference_audio`, `reference_text` and `instructions` (each `unused`, `optional` or `required`), the `voices` it knows by name, its `default_voice` and whether it `blends_voices` named together, whether it `invents_voice` when a request gives none, the `languages` a request may name, the `instruction_tags` its instructions are made of when they are not free text, and whether it takes a `speed` and a `seed`. A model that answers decisions, a chat model with a decision profile included, reports `decision`, what a request to it may carry: the `types` of question it answers (`box` and `boxes` only when it reads pictures), whether a `choice` may set `multiple`, whether the request may set `score_readout`, `abstain_below` and `set_size`, and whether its state may come with `images` and `audio`, which are false when the model loaded without its projector; an embedding model or a reranker has an `embedding` section: whether it `reranks` (answers `/v1/rerank`), the `prompts` its `config_sentence_transformers.json` lists by name (empty when it has none, as in a GGUF; the server adds none of them itself), the `tasks` an embeddings request may name, and the `dimensions` it may ask for (absent when it takes none): `{"type": "list", "sizes": [...]}` for a model with certain sizes, or `{"type": "range", "min", "max"}` for one that takes any between, the greatest being the size it gives unasked; a speech recognition model has a `transcription` section: whether it `streams`, that is, transcribes audio as it arrives over [`/v1/realtime`](/reference/openai-compatibility/#realtime-transcription-sessions) (one that does not refuses such a session and takes whole recordings only); a loaded music model has a `music` section with [what it takes](/guides/models/use-music-models/#what-the-loaded-model-takes). The model a request without `model` goes to carries `default: true`, and on a CUDA device a model reports `memory_bytes` and `memory_device`, what its load took there. See [multiple models](/guides/serve/multiple-models/).

## Model manager

`inference serve` starts empty without `-m` or `-f`, and its model manager loads models into it on request, as the web UI does. `GET /v1/manager/inventory` lists the models in the folders given with `--model-folder` and in the Hugging Face cache, each with the `path` a load names, its `kind` (`text`, `multimodal`, `embedding`, `image_generation`, `speech`, `transcription`, `voice_activity`, `diarization`, `layout`, `projector`, which loads beside a text GGUF, or `drafter`, a DFlash drafter that loads beside the model it drafts for), whether it answers decisions (`decision`) or ranks documents (`reranker`, for an `embedding` model that serves `/v1/rerank`), and, for a text GGUF, the `projectors` beside it. `POST /v1/manager/load` takes `{"source", "model_id"}`, where `source` is an inventory path or a Hugging Face repository id (downloaded when not cached); any other path is refused. It unloads whatever held `model_id`, so an id works as a slot (`chat`, `speech`), and it answers with an event stream: `progress` events (`{"stage", "done", "total", "unit"}`, `unit` being `items` or `bytes`), then `loaded` with the model or `error` with the error envelope. Loads run one at a time. A text GGUF takes `mmproj`, one of its `projectors`; without it, a lone projector loads beside it and several leave it text-only. `tok_model_id` names the Hugging Face repository a text GGUF's config and tokenizer come from when its metadata names no base repository (refused for any other source), and `vad` gives a speech recognition model a Silero VAD inventory `path`, which cuts long recordings at their silences. `paged_context_len` sizes the model's paged KV cache (without paged attention it is ignored), `paged_cache_type` sets how it stores K and V (`auto`, `f8e4m3`, `q2`..`q8`, or `qK/qV`; the server's `--pa-cache-type` when unset), `paged_cache_layers` sets per-layer storage on top of it (`layers=type` items such as `0=q8,20-27=q6`, or `uniform`; the server's `--pa-cache-layers` when unset), `max_seqs` sets how many sequences it serves at once (the server's `--max-seqs` when unset), `mtp` turns on speculative decoding (`{"model", "n_predict", "auto_depth", "draft_sampling", "draft_isq"}`: `model` names a DFlash drafter, and without it the checkpoint's own MTP head drafts), and `device` (`cpu`, `cuda:N`) places a layout model, which loads from the inventory rather than by repository id.

Each successful load is kept on the server under its `model_id`, its request with a `load_at_start` flag: `GET /v1/manager/saved` lists them (`{"saved": {model_id: {"request", "load_at_start"}}}`), `PUT /v1/manager/saved/{model_id}` keeps one without loading it (to change its settings or flag), `DELETE` forgets it, and when `serve` starts it loads every entry flagged `load_at_start`, one after another. The entries live in `~/.cache/inference-rs/model-settings.json` (or under `$XDG_CACHE_HOME`).

`POST /v1/manager/unload` (`{"model_id"}`) frees a model, `POST /v1/manager/download` streams a download into the server's cache with the server's token (`files`, `progress`, then `done`, `canceled` or `error`; closing the stream stops it), and `POST /v1/manager/delete` deletes a cached repository (`{"repo_id"}`) or a GGUF in a `--model-folder` folder (`{"path"}`), never one a served model uses (including a model the server started with or added through `/v1/models/add`). A download's repository id, revision and file names must stay inside the repository. These are an admin's. `GET /v1/manager/models` lists what is served, with each model's `kind`, `status` and the `source` it was loaded from, and `POST /v1/layout/detect` (`{"model", "image", "threshold"}`, the image as base64 or a `data:` URL) returns a layout model's regions in reading order, each with its `label`, `score`, `bbox` and `polygon`; both are anyone's.

## Voice activity detection

`POST /v1/audio/vad` takes a multipart form with the audio as `file` (WAV, MP3, FLAC, OGG, ...) and returns `{"duration", "segments": [{"start", "end"}], "chunk_seconds"}`, times in seconds, from a voice activity model such as Silero VAD. The optional fields are the reference `get_speech_timestamps` parameters: `threshold` (0.5), `neg_threshold` (`threshold - 0.15`), `min_speech_duration_ms` (250), `max_speech_duration_s` (unbounded), `min_silence_duration_ms` (100) and `speech_pad_ms` (30). `return_probabilities=true` adds `probabilities`, one speech probability per `chunk_seconds` (32 ms). See [speech models](/guides/models/use-speech-models/).

## Music

`POST /v1/audio/music` takes a style as `prompt` and `lyrics`, and returns a song as `wav` or `pcm`. `X-Finish-Reason` is `stop` or `length`; `details` answers with JSON that carries the audio, its `duration`, `finish_reason` and `score`. `POST /v1/audio/music/stream` takes the same body and answers with server-sent events: `progress` while the song is written (`seconds_written`) and rendered (`done` of `total` steps), and last `done` with that JSON, or `error`. Closing the connection of either stops the song. See [music models](/guides/models/use-music-models/) for every field and for the license of the weights.

## Audio buffers

`POST /v1/audio/buffers` opens a clip that is pushed while it is recorded (`POST /v1/audio/buffers/{id}/append`, raw 16-bit PCM) and that a chat request then names by its `buffer://` URL. See [speech models](/guides/models/use-speech-models/#audio-buffers).

## Spoken language identification

`POST /v1/audio/language` takes a multipart form with the audio as `file` and returns its likeliest spoken languages, from a language identification model such as VoxLingua107: `{"language", "probability", "ambiguous", "duration", "languages": [{"language", "name", "probability"}]}`, codes in ISO 639-1 and the languages likeliest first. `top_k` (5) is how many to list, 0 for every language the model knows; `ambiguous` is true when the top language is under even odds; `return_embedding=true` adds `embedding`, the pooled utterance embedding (256 values). A clip past a minute is read for its first minute. A transcription request's `language_model` runs the same identification to name an unset `language`. See [speech models](/guides/models/use-speech-models/#voxlingua107-spoken-language-identification).

## Speaker diarization

`POST /v1/audio/diarization` takes a multipart form with the audio as `file` and returns who speaks when, from a diarization model such as Nemotron-3 Diarization or Streaming Sortformer: `{"duration", "num_speakers", "segments": [{"speaker", "start", "end"}], "frame_seconds"}`, times in seconds and speakers numbered by the model's output slots. `threshold` (0.5) is the probability, from 0 to 1, at which a speaker counts as speaking; `return_probabilities=true` adds `probabilities`, one row of every speaker's probability per `frame_seconds` (10 ms); `response_format=rttm` answers with NIST RTTM `SPEAKER` lines instead. See [speech models](/guides/models/use-speech-models/).

## Document layout

`POST /v1/layout/detect` (`{"model", "image", "threshold"}`) returns a page's regions from a loaded layout model, each with its `label`, `score`, `bbox` and `polygon` in page pixels, in reading order. Three models load as `layout`:

- **PP-DocLayoutV3**, from its Hugging Face directory (`PaddlePaddle/PP-DocLayoutV3_safetensors`) or a GGUF of it: 25 classes (`text`, `doc_title`, `paragraph_title`, `table`, `display_formula`, `chart`, `image`, `header`, ...), a predicted reading order, and outlines traced from its masks. `threshold` defaults to 0.5.
- **PP-DocLayoutV4** (PaddleOCR-VL-1.8's layout model), from its Hugging Face directory (`PaddlePaddle/PP-DocLayoutV4_safetensors`) or a GGUF of it: the same 25 classes, each region a quadrilateral (its `polygon` is the four corners, top-left first, clockwise; `bbox` encloses them), and a reading order decoded from its successor and relative-order heads. `threshold` defaults to 0.5.
- **DocLayout-YOLO**, from the folder holding its `torch.save` checkpoint (`juliozhao/DocLayout-YOLO-DocStructBench`, whose file is `doclayout_yolo_docstructbench_imgsz1024.pt`): the classes and input size its checkpoint records (DocStructBench: `title`, `plain text`, `abandon` for headers, footers and page numbers, `figure`, `figure_caption`, `table`, `table_caption`, `table_footnote`, `isolate_formula`, `formula_caption`). It predicts no reading order, so the regions are ordered from their boxes (bands top to bottom, columns left to right), and each polygon is its box's corners. `threshold` defaults to 0.2, the model's own.

With `"crops": true` each region also carries `crop`, the region cut out of the page as a PNG `data:` URL (white outside its outline), ready for a recognizer. `"straighten": true` (which implies `crops`) straightens those crops by the page's geometry, as PaddleOCR-VL's pipeline does with `use_layout_deform`: PP-DocLayoutV4 estimates the page's roll, shear and keystone, and a turned page's crops are turned back exactly, a tilted or keystoned one's (2 degrees or more, with the quarter turn 90% sure) resampled straight, and a flat scan's left alone. A PP-DocLayoutV4 response always carries the page's `geometry` (`roll`, `roll_confidence`, `shear`, `kx`, `ky`), and a straightened one the `correction` applied (`{"quarter_turns": k}` or `{"homography": [[...]]}`); the regions' boxes and polygons stay in the original page's pixels.

## LoRA adapter routing and management

Chat Completions, Completions, and Responses requests can select dynamic LoRA with the top-level `adapter` field. A string selects a loaded alias; `{"generation":"<generation-id>"}` selects one exact generation. Replacing or unloading an alias does not change an in-flight request.

The read-only status route is always registered, even when mutation is disabled. It returns status only when the target model has a dynamic LoRA runtime; for `inference serve`, enable one with `--enable-lora` or a preload. Otherwise it returns 409 with `lora_runtime_unavailable`. `inference serve` enables mutation endpoints only when `INFERENCE_RS_ALLOW_RUNTIME_LORA_UPDATING` is `1`, `true`, `yes`, or `on`. Embedded servers can instead configure `LoraAdapterApiConfig` on `InferenceRsServerRouterBuilder`:

- `POST /v1/load_lora_adapter` loads an alias from a local adapter directory; replacing one requires `load_inplace: true` and may use `expected_generation` for compare-and-set safety.
- `GET /v1/lora_adapters` lists aliases, generation IDs, capacity, and configured limits for a dynamic LoRA model. Sources are redacted unless mutation is enabled.
- `POST /v1/unload_lora_adapter` removes an alias without interrupting in-flight requests; `expected_generation` prevents stale removal.

Set `INFERENCE_RS_LORA_ADAPTER_ROOT` to restrict load paths. Keep that root, its ancestors, and every selected adapter directory writable only by the service operator. Publish adapters at new immutable directory paths instead of replacing an existing selected path. Loads are serialized; concurrent attempts return 429. An admitted load continues if its client disconnects, so verify the generation through the list endpoint after a timeout. The load and unload routes are an admin's (see [authentication](#authentication)); the list route is anyone's. Request schemas and response objects are in the [generated HTTP API reference](/reference/http-api-generated/); stable error-code recovery, setup, and support boundaries are in the [LoRA guide](/guides/customize/lora-adapters/).

## Streaming

Three endpoints stream, each in its own event dialect:

- `POST /v1/chat/completions`: OpenAI chat-completion chunks plus inference.rs agentic events.
- `POST /v1/responses`: OpenAI named Responses events.
- `POST /v1/messages`: Anthropic named message events.

### Streaming: Chat Completions

`stream: true` on `POST /v1/chat/completions` returns [Server-Sent Events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events) (SSE). Unnamed `data:` lines carry chat completion chunks in OpenAI format; the stream terminates with `data: [DONE]`. SSE keep-alive comments (lines starting with `:`) are sent every 10 seconds by default (`KEEP_ALIVE_INTERVAL` env var, milliseconds).

Named events carry the agentic timeline:

| Event | Body |
|---|---|
| (default `data:`) | Chat completion chunk in OpenAI format. Terminator: `data: [DONE]`. |
| `agentic_tool_call_progress` | Tool-loop progress: `round`, `tool_call_id` (pairs a call's phases), `tool_name`, `phase` (`calling` or `complete`), structured `data`. |
| `agentic_tool_approval_required` | A pending agent approval (see below). |
| `file_produced` | A `File` object, emitted once per file as it is produced. |

Tool-progress `data.tool_type` is `code_execution`, `web_search`, `shell`, or `custom`. Code execution events can include `images_base64` and `video_frames_base64`; shell events include commands, stdout/stderr, exit status, and the shell working directory.

### Streaming: Responses

`stream: true` on `POST /v1/responses` uses OpenAI's named Responses events.

Lifecycle and delta events: `response.created`, `response.in_progress`, `response.output_item.added`, `response.content_part.added`, `response.output_text.delta`, `response.content_part.done`, `response.output_item.done`, `response.function_call_arguments.delta`, `response.function_call_arguments.done`.

Terminal events (exactly one ends the stream):

- `response.completed`: the run finished successfully.
- `response.failed`: the run errored.
- `response.incomplete`: the token cap (`max_output_tokens`, or the model's length) stopped the run; `incomplete_details.reason` is `max_output_tokens`. A non-streaming or background response reports the same status. It can be continued with `previous_response_id`.
- `response.cancelled`: the caller cancelled the run (the engine API's `cancel`, or `inference_stream_cancel` in the C ABI); it carries what was generated, with usage, and its message item is `incomplete`. It is stored for fetching but cannot be continued with `previous_response_id`. An HTTP client that disconnects abandons the request instead.

Errors also stream as a named `error` event. The inference.rs `agentic_tool_call_progress` and `file_produced` events are also emitted on this endpoint. Shell tool calls are represented as Responses `shell_call` and `shell_call_output` output items.

### Streaming: Anthropic Messages

`stream: true` on `POST /v1/messages` uses Anthropic's named events: `message_start`, `content_block_start`, `content_block_delta`, `content_block_stop`, `message_delta`, `message_stop`, with idle `ping` events. Deltas are `text_delta`, `thinking_delta` (when the model exposes separate reasoning), and `input_json_delta` (tool-call arguments). inference.rs named events (`agentic_tool_call_progress`, `agentic_tool_approval_required`, `file_produced`) may be interleaved. See the [Anthropic Messages guide](/guides/serve/anthropic-messages-api/).

## Chat response extensions

Non-streaming chat responses carry four inference.rs fields beyond the OpenAI shape (omitted when empty):

- `session_id` (string): reuse in later requests to keep agentic state across messages.
- `agentic_tool_calls` (array): ordered record of tool calls made during the agentic loop. Each entry has `round`, `tool_call_id`, opaque `name`, `arguments`, `result_content`, plus `result_images_base64` and `file_ids` when present.
- `files` (array of `File` objects): see [file wire schemas](#file-wire-schemas-and-semantics).
- `adapter_generation` (string): exact immutable LoRA generation used for the response; omitted for base-model requests.

The `usage` object is a superset of OpenAI's, adding timing fields such as `avg_tok_per_sec`, `avg_prompt_tok_per_sec`, `avg_compl_tok_per_sec`, and total prompt/completion times. A request decoded with a speculative drafter also carries `speculative`: its verify `steps`, the draft tokens `proposed_tokens`, and the `accepted_tokens` the model kept.

## Agent approval flow

`agent_permission: "ask"` requires `stream: true` on HTTP chat and Responses requests; non-streaming requests under `"ask"` (the request's, or the server's `--agent-permission`) return a validation error. When an agent action needs approval, the stream emits:

```text
event: agentic_tool_approval_required
data: {"type":"agentic_tool_approval_required","approval_id":"appr_abc123","session_id":"...","round":1,"tool":{"source":"built_in","kind":"code_execution","label":"Python code"},"arguments":{"code":"...","outputs":[]}}
```

The run pauses until the app answers with `POST /v1/agent/approvals/{approval_id}` (body schema in the [generated reference](/reference/http-api-generated/)). Semantics:

- `decision` is `"approve"` or `"deny"`. A deny may carry `message`, returned to the model as the tool result.
- `remember_for_session: true` on an approve auto-approves later agent actions in the same `session_id`.
- Unanswered approvals are denied after five minutes.
- The response `status` is `"resolved"` (a waiting tool call was released), `"queued"` (the app answered before the runtime started waiting), or `"not_found"` with HTTP 404 (unknown or expired approval id).

Permission levels and how they combine across CLI, HTTP, Python, and Rust are on the [permissions and approvals page](/guides/agents/permissions-and-approvals/).

## File wire schemas and semantics

Agentic runs return typed file outputs as first-class objects. Chat Completions and Anthropic Messages use a `files[]` array in non-streaming responses and `file_produced` events in streams. Responses uses OpenAI-style `container_file_citation` annotations on assistant `output_text` content. User-provided input files can also be uploaded or attached to OpenAI-compatible requests. These schemas are normative because they do not all appear in the OpenAPI document. (The `/v1/files` metadata endpoints *are* in the [generated reference](/reference/http-api-generated/).)

Requesting files (`files` on chat, Responses, and Anthropic Messages requests):

| Field | Type | Notes |
|---|---|---|
| `files[].name` | string | Filename. Required. |
| `files[].format` | string | Format hint (`png`, `csv`, `json`, ...). Inferred from the extension if omitted. |
| `files[].description` | string | Optional hint surfaced to the model. |

`File` object (response `files[]` entries and `file_produced` event bodies):

| Field | Type | Notes |
|---|---|---|
| `id` | string | Stable id. Agent outputs use `file_...`; uploaded/request files and generated images use `file-...`. Each id is random on its own. |
| `name` | string | Filename as written. |
| `format` | string | Open-ended format string. |
| `mime_type` | string | Content-Type. |
| `bytes` | integer | Body size. |
| `created_at` | integer | Unix epoch seconds. |
| `purpose` | string | `agent_output` for agent-produced files, `user_data` for uploaded/request files, `generated_image` for images from `/v1/images/generations` and `/v1/images/edits` with `response_format: "url"`. |
| `source` | object | `{"tool", "round", "turn"}` attribution. |
| `text` | string | Full text body for text files. Absent if elided. |
| `preview` | string | Short UTF-8 preview for text files. |
| `data_base64` | string | Base64 body for binary files. Absent if elided. |
| `code`, `message` | strings | Present instead of a body if the file failed to materialize. |

Semantics:

- `POST /v1/files` accepts multipart `file` and `purpose` fields. Use `purpose="user_data"` for OpenAI-compatible request attachments.
- Responses output files are cited with `container_file_citation` annotations containing `container_id`, `file_id`, and `filename`.
- Responses `input_file` supports `file_id`, `filename` + `file_data`, and `file_url`. Chat Completions `file` content parts support `file_id` and `filename` + `file_data`; file URLs are Responses-only.
- `file_data` is decoded from base64 or a Data URL before use. Base64 is never placed in model context.
- Text-like UTF-8 input files get a decoded preview of up to 4096 chars per file and 32768 chars per request. Agentic runs can inspect more text when file access is available. Non-UTF-8/binary input files are metadata-only in prompt context.
- Input files are mounted into shell/code session workdirs when those tools are active.
- Bodies up to 8 MiB ship inline (`text` or `data_base64`); above that the body field is omitted and clients fetch raw bytes from `GET /v1/files/{id}/content`.
- For agent-produced output files, text is surfaced back to the model as metadata plus the existing 1024-byte preview; agentic runs can inspect more text when file access is available.
- Shell and code execution automatically surface files created during a tool call. Explicit `outputs` and request `files` still provide names/metadata and produce error placeholders for expected files that are missing. Shell can also surface files created in earlier calls via `inference_surface_outputs`. Other files remain in the session working directory.
- Files expire 30 minutes after creation. Each loaded model's store keeps at most 4096 files and 1 GiB of file bodies (as stored: base64 for binary files); past either, the oldest go first. Uploads and chat input files go to the default model's store, generated images to the image model's.
- `GET /v1/files/{id}/content` status codes: 200 body returned, 404 unknown or expired id, 410 body was elided, 422 the file is an error placeholder.
- `GET /v1/containers/{container_id}/files/{file_id}/content` is an OpenAI-compatible alias backed by the same file store.
- On an open server the store is shared by every client. A file id (random) is what grants access: `GET /v1/files` does not list the store unless the server is started with `--allow-file-listing` (it answers 403 otherwise), and a container's routes only list and serve the files that response cited. The web UI there is single-user and shows every saved chat, with the file ids in them. With [API keys](#authentication) each owner reaches, and lists, only its own files.
- Each `agentic_tool_calls` entry in a chat response carries a `file_ids` array attributing files to that tool round.

For examples and supported file-type behavior, see [OpenAI-compatible file inputs](/guides/agents/file-inputs/).

## Skills

`POST /v1/skills` accepts multipart uploaded OpenAI-compatible Skills. Upload either a zip file or files from one top-level skill directory; the directory must contain `SKILL.md` with `name` and `description` frontmatter. Use `GET /v1/skills` to list uploaded skills and `POST /v1/skills/{skill_id}/versions` to add a new version.

Uploading skills does not require shell execution, but running a Responses request with a `skill_reference` does. Start the server with at least `--enable-shell`; prefer `--agent` when you want the full local agent runtime.

## Session semantics

`GET /v1/sessions/{session_id}` exports a `SerializedSession` (404 if missing or another owner's); `PUT` imports one, replacing any session with the same id (a file id already stored keeps its stored body); `DELETE` always returns 200 whether the session existed or not. Session lifecycle and splicing behavior are on the [sessions page](/guides/agents/persist-sessions/).

## Metrics

`GET /metrics` exposes Prometheus text format. HTTP metrics are enabled by default and can be disabled with `--disable-metrics`.

- `http_requests_total` (counter): completed request count, labeled by `method`, `path`, `model`, and `status`.
- `http_request_duration_seconds` (histogram): request latency, labeled by `method`, `path`, `model`, and `status`.
- `http_requests_in_flight` (gauge): requests currently running, labeled by `method`, `path`, and `model`.
- `http_request_body_bytes` (histogram): request body size when the body size is known, labeled by `method`, `path`, and `model`.

Streaming responses additionally record `inference_time_to_first_token_seconds` and `inference_inter_token_latency_seconds` (histograms, same labels as the request-duration histogram). The endpoint also serves the unlabeled `inference_*` engine metrics (throughput, queues, KV cache, prefix cache, speculative decoding). See the [observability guide](/guides/deploy/observability/#prometheus-metrics) for the full table and PromQL examples.

The `path` label is the matched route pattern (e.g. `/v1/responses/{response_id}`), not the concrete URI, so per-request ids do not inflate label cardinality. The `model` label is the resolved model id for inference requests, reads the `model` query parameter for `GET /v1/lora_adapters`, defaults to the server default model when the request omits `model`, uses explicit `model_id` values for model-management requests, uses `unknown` when a required request body cannot be read or parsed as JSON, and uses `none` for routes that do not target a model. Unmatched requests are labeled `<unmatched>`. Health, metrics, docs, UI, and CORS preflight requests are excluded from these HTTP metrics. Returns 503 until the metrics recorder initializes at startup, or when metrics are disabled.

## Response headers

`Content-Type: application/json` for non-streaming responses, `text/event-stream` for streams. The session id (when assigned or matched) is in the response body's `session_id` field, not a header.

## Compatibility

Field-level OpenAI deviations, silently-ignored fields, and Responses API restrictions: [OpenAI compatibility](/reference/openai-compatibility/). Anthropic field and content-block support: [Anthropic Messages API](/guides/serve/anthropic-messages-api/).

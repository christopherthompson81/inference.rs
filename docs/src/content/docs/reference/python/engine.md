---
title: Engine
description: "Load a model and serve requests; streams, results, errors and host callbacks."
sidebar:
  order: 2
---
## `Blob`

Bytes the engine returned with their MIME type: generated speech, or a file's content.

| Field | Type |
| --- | --- |
| `data` | `bytes` |
| `mime_type` | `str` |


## `DeviceLease`

A CUDA device held for GPU work of the caller's own; close (or `with`) releases it.

### `DeviceLease.__init__`

```text
__init__(pointer)
```

### `DeviceLease.close`

```text
close()
```

### `DeviceLease.__enter__`

```text
__enter__()
```

### `DeviceLease.__exit__`

```text
__exit__()
```


## `Engine`

A loaded model serving typed requests; each takes a class from `inference_rs.types` or its JSON string.

Responses come back as those classes, with anything the schema leaves open as parsed JSON. Failures raise
InferenceError with the protocol's error JSON. Calls block and release the GIL, so several threads may share an
engine. Close it, or use `with`. `json` serves the same operations as JSON strings.

### `Engine.__init__`

```text
__init__(
    spec: types.EngineSpec | dict | str,
    callbacks: HostCallbacks | None = None,
)
```

`spec` is what to load and how to run it: an EngineSpec, or its JSON as a dict or string.

### `Engine.close`

```text
close()
```

### `Engine.for_owner`

```text
for_owner(owner: str) -> 'Engine'
```

The same engine acting for `owner`; see `JsonEngine.for_owner`.

### `Engine.__enter__`

```text
__enter__()
```

### `Engine.__exit__`

```text
__exit__()
```

### `Engine.chat`

```text
chat(
    request: types.ChatCompletionRequest | str,
    media: Sequence[MediaAttachment] = (),
) -> types.ChatCompletionResponse
```

### `Engine.chat_stream`

```text
chat_stream(
    request: types.ChatCompletionRequest | str,
    media: Sequence[MediaAttachment] = (),
) -> Stream
```

Events named `chunk` carry a ChatCompletionChunkResponse.

### `Engine.completion`

```text
completion(
    request: types.CompletionRequest | str,
) -> types.CompletionResponse
```

### `Engine.completion_stream`

```text
completion_stream(request: types.CompletionRequest | str) -> Stream
```

Events named `chunk` carry a CompletionChunkResponse.

### `Engine.embeddings`

```text
embeddings(
    request: types.EmbeddingRequest | str,
) -> types.EmbeddingResponse
```

### `Engine.rerank`

```text
rerank(request: types.RerankRequest | str) -> types.RerankResponse
```

### `Engine.decide`

```text
decide(request: types.DecisionRequest | str) -> types.DecisionResponse
```

### `Engine.re_isq`

```text
re_isq(
    ggml_type: str,
    model: str | None = None,
) -> types.ReIsqResponse
```

Requantizes a model that loaded with ISQ; answers once it is requantized.

### `Engine.calibration_start`

```text
calibration_start(model: str | None = None) -> types.CalibrationStatus
```

Starts collecting activation statistics from the requests the engine serves.

### `Engine.calibration_status`

```text
calibration_status(
    model: str | None = None,
) -> types.CalibrationStatus
```

### `Engine.cache_stats`

```text
cache_stats() -> types.CacheStats
```

### `Engine.speculative_stats`

```text
speculative_stats() -> types.SpeculativeStats
```

### `Engine.calibration_apply`

```text
calibration_apply(
    save_cimatrix: str | None = None,
    model: str | None = None,
) -> types.CalibrationStatus
```

Requantizes from the collected statistics; returns the status as it stood before.

### `Engine.list_sessions`

```text
list_sessions() -> types.SessionList
```

### `Engine.get_session`

```text
get_session(session_id: str) -> types.SerializedSession
```

### `Engine.put_session`

```text
put_session(
    session_id: str,
    session: types.SerializedSession | str,
) -> types.SessionStored
```

Imports a session under `session_id`, replacing any session there.

### `Engine.fork_session`

```text
fork_session(session_id: str, num_turns: int) -> types.SessionStored
```

Branches a session into a new one, named by the engine, holding its first `num_turns` turns.

### `Engine.delete_session`

```text
delete_session(session_id: str) -> types.SessionDeleted
```

### `Engine.prompt_logits`

```text
prompt_logits(
    prompt: str | list[int],
    output: str = 'logprobs',
    model: str | None = None,
    audio: Sequence[str] = (),
) -> tuple[types.PromptLogits, array.array | None]
```

Each prompt token's log-probability, and with ``output="logits"`` the row-major logits. ``audio`` holds
the clips (``data:`` URLs) for the prompt's audio placeholders, in order.

### `Engine.register_logits_processor`

```text
register_logits_processor(name: str, processor) -> HostRegistration
```

See `JsonEngine.register_logits_processor`.

### `Engine.register_tool`

```text
register_tool(tool: HostTool) -> HostRegistration
```

See `JsonEngine.register_tool`.

### `Engine.tokenize`

```text
tokenize(
    text: str,
    add_special_tokens: bool = True,
    model: str | None = None,
) -> list[int]
```

### `Engine.tokenize_chat`

```text
tokenize_chat(request: types.ChatCompletionRequest | str) -> list[int]
```

The prompt tokens a chat request renders to, with its tools, reasoning controls and the chat template.

### `Engine.detokenize`

```text
detokenize(
    tokens: Sequence[int],
    skip_special_tokens: bool = True,
    model: str | None = None,
) -> str
```

### `Engine.list_models`

```text
list_models() -> types.ModelObjects
```

### `Engine.add_model`

```text
add_model(spec: types.ModelSpec | str) -> types.ModelStatusResponse
```

Loads another model into the running engine with the runtime settings it was loaded with.

### `Engine.remove_model`

```text
remove_model(model_id: str) -> types.ModelRemoved
```

### `Engine.set_default_model`

```text
set_default_model(model_id: str) -> types.DefaultModel
```

### `Engine.add_model_alias`

```text
add_model_alias(alias: str, model_id: str) -> types.ModelAlias
```

### `Engine.model_served`

```text
model_served(model_id: str) -> bool
```

Whether a request naming `model_id` would be routed, adapter aliases included.

### `Engine.list_mcp_tools`

```text
list_mcp_tools() -> types.McpToolList
```

### `Engine.unload_model`

```text
unload_model(model_id: str) -> types.ModelStatusResponse
```

### `Engine.reload_model`

```text
reload_model(model_id: str) -> types.ModelStatusResponse
```

### `Engine.model_status`

```text
model_status(model_id: str) -> types.ModelStatusResponse
```

### `Engine.list_lora_adapters`

```text
list_lora_adapters(
    model: str | None = None,
) -> types.LoraAdapterListResponse
```

### `Engine.load_lora_adapter`

```text
load_lora_adapter(
    request: types.LoadLoraAdapterRequest | str,
) -> types.LoraAdapterObject
```

### `Engine.unload_lora_adapter`

```text
unload_lora_adapter(
    request: types.UnloadLoraAdapterRequest | str,
) -> types.LoraAdapterObject
```

### `Engine.control_vectors`

```text
control_vectors(
    model: str | None = None,
) -> types.ControlVectorsResponse
```

### `Engine.set_control_vectors`

```text
set_control_vectors(
    request: types.SetControlVectorsRequest | str,
) -> types.ControlVectorsResponse
```

### `Engine.image_generation`

```text
image_generation(
    request: types.ImageGenerationRequest | str,
) -> types.ImageGenerationResponse
```

### `Engine.image_edit`

```text
image_edit(
    request: types.ImageEditRequest | str,
    media: Sequence[MediaAttachment] = (),
) -> types.ImageGenerationResponse
```

### `Engine.speech_generation`

```text
speech_generation(
    request: types.SpeechGenerationRequest | str,
) -> Blob
```

The audio; its MIME type carries the sample rate and channel count.

### `Engine.music_generation`

```text
music_generation(request: types.MusicGenerationRequest | str) -> Blob
```

A song; its MIME type carries the sample rate and channel count, or names JSON (`details`).

### `Engine.music_generation_stream`

```text
music_generation_stream(
    request: types.MusicGenerationRequest | str,
) -> Stream
```

A song as a stream, which `cancel` stops part way.

Events are `progress` (a dict: `stage` `writing` with `seconds_written`, then `rendering` with `done` and `total`)
and last `done` (a MusicWithDetails), `canceled` or `error`.

### `Engine.transcription`

```text
transcription(
    audio: bytes,
    request: types.TranscriptionRequest | str = '{}',
) -> Blob
```

The transcript of encoded audio, in the request's response_format (the blob's MIME type names it).

### `Engine.device_snapshots`

```text
device_snapshots(devices: list[int] | None = None) -> dict
```

What each CUDA device (every visible one by default) holds now, as parsed JSON.

### `Engine.device_place`

```text
device_place(
    need,
    devices: list[int] | None = None,
    displace: str = 'busy',
) -> dict
```

Where work needing `need` ("device", or {"bytes": n}) would go now, as parsed JSON.

### `Engine.device_lease`

```text
device_lease(
    device: int,
    holder: str,
    unload: list[str] | None = None,
    drain_timeout_secs: int | None = None,
) -> DeviceLease
```

Holds CUDA device `device` for `holder`, unloading its models (or `unload`) as they go quiet.

### `Engine.transcription_session`

```text
transcription_session(
    request: types.TranscriptionSessionRequest | str = '{}',
) -> TranscriptionSession
```

A streamed transcription of 16-bit mono PCM pushed as it arrives, on a cache-aware streaming model.

### `Engine.open_audio_buffer`

```text
open_audio_buffer(
    request: types.AudioBufferRequest | str = '{}',
) -> types.AudioBufferObject
```

A clip to push while it is recorded; a chat request names its url in an audio_url part.

### `Engine.push_audio_buffer`

```text
push_audio_buffer(
    buffer_id: str,
    audio: bytes,
) -> types.AudioBufferObject
```

Little-endian 16-bit mono PCM at the buffer's sample_rate; the buffer, once it is encoded.

### `Engine.get_audio_buffer`

```text
get_audio_buffer(buffer_id: str) -> types.AudioBufferObject
```

### `Engine.delete_audio_buffer`

```text
delete_audio_buffer(buffer_id: str) -> types.AudioBufferDeleted
```

### `Engine.diarization`

```text
diarization(
    audio: bytes,
    request: types.DiarizationRequest | str = '{}',
) -> Blob
```

Who speaks when in encoded audio, in the request's response_format (the blob's MIME type names it).

### `Engine.voice_activity`

```text
voice_activity(
    audio: bytes,
    request: types.VoiceActivityRequest | str = '{}',
) -> types.VoiceActivityResponse
```

The speech segments of encoded audio; unset request fields keep the reference defaults.

### `Engine.language_id`

```text
language_id(
    audio: bytes,
    request: types.LanguageIdRequest | str = '{}',
) -> types.LanguageIdResponse
```

The likeliest spoken languages of encoded audio (five unless the request's top_k says otherwise).

### `Engine.resolve_approval`

```text
resolve_approval(
    approval_id: str,
    decision: types.ApprovalDecisionRequest | str,
) -> types.ApprovalDecisionResponse
```

### `Engine.upload_file`

```text
upload_file(
    data: bytes,
    filename: str,
    purpose: str,
    mime_type: str | None = None,
) -> types.FileMetadata
```

### `Engine.list_files`

```text
list_files() -> types.FileListObject
```

### `Engine.get_file`

```text
get_file(file_id: str) -> types.FileMetadata
```

### `Engine.delete_file`

```text
delete_file(file_id: str) -> types.FileDeleted
```

### `Engine.file_content`

```text
file_content(file_id: str) -> Blob
```

### `Engine.list_container_files`

```text
list_container_files(
    container_id: str,
) -> types.ContainerFileListObject
```

### `Engine.get_container_file`

```text
get_container_file(
    container_id: str,
    file_id: str,
) -> types.ContainerFileMetadata
```

### `Engine.container_file_content`

```text
container_file_content(container_id: str, file_id: str) -> Blob
```

### `Engine.upload_skill`

```text
upload_skill(files: Sequence[SkillFile]) -> types.SkillObject
```

### `Engine.upload_skill_version`

```text
upload_skill_version(
    skill_id: str,
    files: Sequence[SkillFile],
) -> types.SkillVersionObject
```

### `Engine.list_skills`

```text
list_skills() -> types.SkillListObject
```

### `Engine.list_skill_versions`

```text
list_skill_versions(
    skill_id: str,
) -> types.AnthropicSkillVersionListObject
```


## `HostCallbacks`

Host functions fixed when an engine loads: `search` returns a JSON array of {title, description, url, content};
`progress` hears every model load in the process while the engine lives, on the loading threads.

| Field | Type | Default |
| --- | --- | --- |
| `tools` | `list` | `factory: list` |
| `search` | `Callable[[str], str] \| None` | optional |
| `progress` | `Callable[[LoadProgress], None] \| None` | optional |


## `HostRegistration`

A logits processor or tool registered on a running engine, holding it open until closed (or its `with` ends).

Closing it unregisters the entry; requests still running that named it fail once it is closed.

### `HostRegistration.__init__`

```text
__init__(
    handle,
    engine,
    unregister_native,
    name: bytes,
    entry_id: int,
)
```

### `HostRegistration.close`

```text
close() -> None
```

### `HostRegistration.__enter__`

```text
__enter__()
```

### `HostRegistration.__exit__`

```text
__exit__()
```


## `HostTool`

A host tool: its OpenAI function definition, and a handler whose return (or exception) the model sees.

Handlers run on engine worker threads, possibly several at once, and must not call back into the engine.

| Field | Type |
| --- | --- |
| `definition_json` | `str` |
| `handler` | `Callable[[HostToolCall], str]` |


## `HostToolCall`

| Field | Type |
| --- | --- |
| `name` | `str` |
| `arguments_json` | `str` |
| `session_id` | `str \| None` |
| `round` | `int \| None` |


## `InferenceError`

A native call returned a non-OK status; `detail` is, for engine calls, the protocol's error JSON.

### `InferenceError.__init__`

```text
__init__(status: int, detail: str, operation: str)
```

### `InferenceError.code`

```text
code()
```

The error JSON's `code` (OpenAI envelope) or `type` (Anthropic envelope), if it has one.


## `JsonEngine`

A loaded model serving JSON strings, as the HTTP server takes and returns them; see `Engine` for classes.

Calls block and release the GIL, so several threads may share an engine. Close it, or use `with`. A host
callback must not hold the last reference to its engine, which would then be freed on the engine's own thread.

### `JsonEngine.__init__`

```text
__init__(
    spec_json: str,
    callbacks: _callbacks.HostCallbacks | None = None,
)
```

### `JsonEngine.abi_version`

```text
abi_version() -> int
```

(major << 16) | (minor << 8) | patch of the ABI the library implements.

### `JsonEngine.build_version`

```text
build_version() -> str
```

### `JsonEngine.init_logging`

```text
init_logging(verbosity: int = 0)
```

The engine's log on stderr, as ``inference serve`` writes it: 0 info, 1 debug, 2 trace (``RUST_LOG``
decides instead when set). The first call in a process sets it.

### `JsonEngine.close`

```text
close()
```

### `JsonEngine.for_owner`

```text
for_owner(owner: str) -> 'JsonEngine'
```

The same engine acting for `owner`: what it stores is that owner's, and it reaches no one else's.

Close it like any engine; this one stays open, with its callbacks, until every engine made from it is closed.

### `JsonEngine.__enter__`

```text
__enter__()
```

### `JsonEngine.__exit__`

```text
__exit__()
```

### `JsonEngine._call`

```text
_call(name: str, value: str) -> str
```

### `JsonEngine._stream`

```text
_stream(name: str, value: str) -> Stream
```

### `JsonEngine._get`

```text
_get(name: str) -> str
```

### `JsonEngine._blob`

```text
_blob(name: str, value: str) -> Blob
```

### `JsonEngine._media`

```text
_media(media: Sequence[MediaAttachment], buffers: _Buffers)
```

### `JsonEngine._skill_files`

```text
_skill_files(files: Sequence[SkillFile], buffers: _Buffers)
```

### `JsonEngine.chat`

```text
chat(request_json: str, media: Sequence[MediaAttachment] = ()) -> str
```

### `JsonEngine.chat_stream`

```text
chat_stream(
    request_json: str,
    media: Sequence[MediaAttachment] = (),
) -> Stream
```

### `JsonEngine.completion`

```text
completion(request_json: str) -> str
```

### `JsonEngine.completion_stream`

```text
completion_stream(request_json: str) -> Stream
```

### `JsonEngine.embeddings`

```text
embeddings(request_json: str) -> str
```

### `JsonEngine.rerank`

```text
rerank(request_json: str) -> str
```

Scores each document against the query with a cross-encoder or a ColBERT model, most relevant first.

### `JsonEngine.decide`

```text
decide(request_json: str) -> str
```

Answers typed questions (choice, score, noul) about a state with a decision model.

### `JsonEngine.list_models`

```text
list_models() -> str
```

### `JsonEngine.add_model`

```text
add_model(request_json: str) -> str
```

Loads another model into the running engine; the request is one entry of the spec's "models".

### `JsonEngine.remove_model`

```text
remove_model(request_json: str) -> str
```

### `JsonEngine.set_default_model`

```text
set_default_model(request_json: str) -> str
```

### `JsonEngine.add_model_alias`

```text
add_model_alias(request_json: str) -> str
```

### `JsonEngine.model_served`

```text
model_served(request_json: str) -> str
```

Whether a request naming the model in {"model_id"} would be routed: {"model_id", "served"}.

### `JsonEngine.list_mcp_tools`

```text
list_mcp_tools() -> str
```

The tools the engine's MCP servers give the default model.

### `JsonEngine.unload_model`

```text
unload_model(request_json: str) -> str
```

### `JsonEngine.reload_model`

```text
reload_model(request_json: str) -> str
```

### `JsonEngine.model_status`

```text
model_status(request_json: str) -> str
```

### `JsonEngine.list_lora_adapters`

```text
list_lora_adapters(request_json: str = '{}') -> str
```

### `JsonEngine.load_lora_adapter`

```text
load_lora_adapter(request_json: str) -> str
```

### `JsonEngine.unload_lora_adapter`

```text
unload_lora_adapter(request_json: str) -> str
```

### `JsonEngine.control_vectors`

```text
control_vectors(request_json: str = '{}') -> str
```

### `JsonEngine.set_control_vectors`

```text
set_control_vectors(request_json: str) -> str
```

### `JsonEngine.image_generation`

```text
image_generation(request_json: str) -> str
```

### `JsonEngine.image_edit`

```text
image_edit(
    request_json: str,
    media: Sequence[MediaAttachment] = (),
) -> str
```

### `JsonEngine.speech_generation`

```text
speech_generation(request_json: str) -> Blob
```

Speaks text; the blob's MIME type carries the sample rate and channel count.

### `JsonEngine.music_generation`

```text
music_generation(request_json: str) -> Blob
```

Writes a song; the blob's MIME type carries the sample rate and channel count, or names JSON with `details`.

### `JsonEngine.transcription`

```text
transcription(request_json: str, audio: bytes) -> Blob
```

Transcribes encoded audio (WAV, MP3, FLAC, ...); the blob's MIME type names the response format.

### `JsonEngine.transcription_stream`

```text
transcription_stream(
    request_json: str,
    audio: bytes | None = None,
) -> Stream
```

Transcribes a whole recording as `started`, per-window `window` and `progress`, and a last `done`,
`canceled` or `error` event; `audio` bytes, or None with a local file's `path` in the request.

### `JsonEngine.diarization_stream`

```text
diarization_stream(
    request_json: str,
    audio: bytes | None = None,
) -> Stream
```

Diarizes a whole recording as `started`, a `progress` after each chunk, and a last `done`, `canceled` or
`error` event; `audio` bytes, or None with a local file's `path` in the request.

### `JsonEngine.music_generation_stream`

```text
music_generation_stream(request_json: str) -> Stream
```

A song that `cancel` stops part way: one `done` (the `details` JSON), `canceled` or `error` event.

### `JsonEngine.device_snapshots`

```text
device_snapshots(request_json: str = '{}') -> str
```

What each CUDA device holds now: free and total bytes, its lease holder and its resident models.

### `JsonEngine.device_place`

```text
device_place(request_json: str) -> str
```

Where work with a need would go now, and which models it would unload; or why it must wait.

### `JsonEngine.device_lease`

```text
device_lease(request_json: str) -> DeviceLease
```

Holds a CUDA device for the caller, unloading its models as they go quiet; blocks while they drain.

### `JsonEngine.transcription_session`

```text
transcription_session(
    request_json: str = '{}',
) -> TranscriptionSession
```

Opens a streamed transcription on a cache-aware streaming recogniser; it keeps the engine open.

### `JsonEngine.open_audio_buffer`

```text
open_audio_buffer(request_json: str = '{}') -> str
```

A clip to push while it is recorded; a chat request names its url in an audio_url part.

### `JsonEngine.push_audio_buffer`

```text
push_audio_buffer(buffer_id: str, audio: bytes) -> str
```

Little-endian 16-bit mono PCM at the buffer's sample_rate; the buffer, once it is encoded.

### `JsonEngine.get_audio_buffer`

```text
get_audio_buffer(buffer_id: str) -> str
```

### `JsonEngine.delete_audio_buffer`

```text
delete_audio_buffer(buffer_id: str) -> str
```

### `JsonEngine.diarization`

```text
diarization(request_json: str, audio: bytes) -> Blob
```

Who speaks when in encoded audio; the blob's MIME type names the response format (JSON or RTTM).

### `JsonEngine.voice_activity`

```text
voice_activity(request_json: str, audio: bytes) -> str
```

The speech segments of encoded audio, from a voice activity model.

### `JsonEngine.language_id`

```text
language_id(request_json: str, audio: bytes) -> str
```

The likeliest spoken languages of encoded audio, from a language identification model.

### `JsonEngine._call2`

```text
_call2(name: str, first: str, second: str) -> str
```

### `JsonEngine._blob2`

```text
_blob2(name: str, first: str, second: str) -> Blob
```

### `JsonEngine._pair`

```text
_pair(name: str, first: str, second: str) -> ctypes.c_void_p
```

### `JsonEngine.resolve_approval`

```text
resolve_approval(approval_id: str, decision_json: str) -> str
```

Answers the approval an agentic_tool_approval_required stream event named.

### `JsonEngine.upload_file`

```text
upload_file(
    data: bytes,
    filename: str,
    purpose: str,
    mime_type: str | None = None,
) -> str
```

### `JsonEngine.re_isq`

```text
re_isq(request_json: str) -> str
```

### `JsonEngine.calibration_start`

```text
calibration_start(request_json: str = '{}') -> str
```

### `JsonEngine.calibration_status`

```text
calibration_status(request_json: str = '{}') -> str
```

### `JsonEngine.cache_stats`

```text
cache_stats() -> str
```

Each loaded model's cumulative prefix- and encoder-cache counters; diff two readings for a span.

### `JsonEngine.speculative_stats`

```text
speculative_stats() -> str
```

Each loaded model's cumulative speculative decoding counters; zero without a proposer.

### `JsonEngine.calibration_apply`

```text
calibration_apply(request_json: str = '{}') -> str
```

### `JsonEngine.list_sessions`

```text
list_sessions() -> str
```

### `JsonEngine.get_session`

```text
get_session(session_id: str) -> str
```

### `JsonEngine.put_session`

```text
put_session(session_id: str, session_json: str) -> str
```

### `JsonEngine.register_logits_processor`

```text
register_logits_processor(
    name: str,
    processor,
) -> _callbacks.HostRegistration
```

Makes `processor(logits, context)` selectable by name in a request's "logits_processors".

Each decoding step it edits `logits` (a ctypes float array of the vocabulary's size) in place, given `context`,
every token so far, the prompt's included; both are valid only during the call. It runs on engine worker
threads, and an exception fails the request. Every engine sharing this one sees it. The result keeps the
engine open until it is closed, which unregisters the processor.

### `JsonEngine.register_tool`

```text
register_tool(
    tool: _callbacks.HostTool,
) -> _callbacks.HostRegistration
```

Registers `tool` after load; a chat request offers it to the model by naming it in "host_tools".

Every engine sharing this one sees it. The result keeps the engine open until it is closed, which
unregisters the tool.

### `JsonEngine.fork_session`

```text
fork_session(session_id: str, request_json: str) -> str
```

Branches a session into a new one the engine names; the request is {"num_turns"}, the answer {"id"}.

### `JsonEngine.delete_session`

```text
delete_session(session_id: str) -> str
```

### `JsonEngine.prompt_logits`

```text
prompt_logits(request_json: str) -> tuple[str, array.array | None]
```

Scores a prompt: the response JSON, and with "output": "logits" its row-major f32 logits.

### `JsonEngine.tokenize`

```text
tokenize(request_json: str) -> str
```

### `JsonEngine.tokenize_chat`

```text
tokenize_chat(request_json: str) -> str
```

Tokenizes a chat completion request as the chat template renders it, to {"tokens"}.

### `JsonEngine.detokenize`

```text
detokenize(request_json: str) -> str
```

### `JsonEngine.list_files`

```text
list_files() -> str
```

### `JsonEngine.get_file`

```text
get_file(file_id: str) -> str
```

### `JsonEngine.delete_file`

```text
delete_file(file_id: str) -> str
```

### `JsonEngine.file_content`

```text
file_content(file_id: str) -> Blob
```

### `JsonEngine.list_container_files`

```text
list_container_files(container_id: str) -> str
```

The files a container (a code-running session) produced.

### `JsonEngine.get_container_file`

```text
get_container_file(container_id: str, file_id: str) -> str
```

### `JsonEngine.container_file_content`

```text
container_file_content(container_id: str, file_id: str) -> Blob
```

### `JsonEngine.upload_skill`

```text
upload_skill(files: Sequence[SkillFile]) -> str
```

### `JsonEngine.upload_skill_version`

```text
upload_skill_version(skill_id: str, files: Sequence[SkillFile]) -> str
```

### `JsonEngine.list_skills`

```text
list_skills() -> str
```

### `JsonEngine.list_skill_versions`

```text
list_skill_versions(skill_id: str) -> str
```


## `LoadProgress`

A model-load stage's progress: `done` of `total` `unit`s ("items" or "bytes").

| Field | Type |
| --- | --- |
| `stage` | `str` |
| `done` | `int` |
| `total` | `int` |
| `unit` | `str` |


## `MediaAttachment`

A buffer a request names by position: an image, audio or video URL of media://0 is the first.

| Field | Type | Default |
| --- | --- | --- |
| `data` | `bytes` | required |
| `mime_type` | `str \| None` | optional |


## `SkillFile`

One file of a skill upload: its path within the skill (SKILL.md, scripts/run.py) and bytes.

| Field | Type |
| --- | --- |
| `path` | `str` |
| `data` | `bytes` |


## `Status`

Mirrors inference_status.


## `Stream`

A streaming request's events; close it, or use `with`, to abandon it. An open stream keeps its engine.

### `Stream.__init__`

```text
__init__(engine: Handle | None, pointer)
```

### `Stream.next`

```text
next(timeout: float | None = None) -> StreamEvent | None
```

The next event within `timeout` seconds; None on a timeout, or at the end (then `done` is True).

### `Stream.cancel`

```text
cancel()
```

Asks the request to stop; keep reading for its final event, which carries usage. Safe from any thread.

### `Stream.__iter__`

```text
__iter__() -> Iterator[StreamEvent]
```

### `Stream.close`

```text
close()
```

### `Stream.__enter__`

```text
__enter__()
```

### `Stream.__exit__`

```text
__exit__()
```


## `StreamEvent`

A stream event by protocol name; a failed request ends with an `error` event holding the error JSON.

| Field | Type |
| --- | --- |
| `name` | `str` |
| `data` | `object` |

---

<small>Generated from [`bindings/python/inference_rs`](https://github.com/christopherthompson81/inference.rs/blob/master/bindings/python/inference_rs).</small>

---
title: Models, adapters, files and skills
description: "Model status and cache counters, the model manager, LoRA adapters, control vectors, files, skills, approvals, sessions, MCP tools, calibration, tokenization, prompt scoring and the media generation calls."
sidebar:
  order: 7
---
## `ApprovalDecision`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `ApprovalDecision.APPROVE` | `'approve'` |
| `ApprovalDecision.DENY` | `'deny'` |


## `ApprovalDecisionRequest`

Decision payload for a pending agentic tool approval.

| Field | Type | Default |
| --- | --- | --- |
| `decision` | `ApprovalDecision` | required |
| `message` | `str \| None` | optional |
| `remember_for_session` | `bool \| None` | optional |


## `ApprovalDecisionResponse`

| Field | Type |
| --- | --- |
| `status` | `str` |


## `AudioBufferDeleted`

| Field | Type |
| --- | --- |
| `deleted` | `bool` |
| `id` | `str` |
| `object` | `str` |


## `AudioBufferObject`

A buffer as its client sees it.

| Field | Type |
| --- | --- |
| `created_at` | `int` |
| `duration` | `float` |
| `ended` | `bool` |
| `expires_at` | `int` |
| `id` | `str` |
| `model` | `str` |
| `object` | `str` |
| `sample_rate` | `int` |
| `url` | `str` |


## `AudioBufferRequest`

Opens an audio buffer on a model that hears audio as it is recorded (Fish Realtime): mono audio at the model's rate is pushed as it arrives and encoded there and then, and a chat request names the buffer in place of the clip; an inference.rs extension.

| Field | Type | Default |
| --- | --- | --- |
| `expires_after_seconds` | `int \| None` | optional |
| `model` | `str \| None` | optional |
| `sample_rate` | `int \| None` | optional |


## `AudioResponseFormat`

Audio format options for speech generation responses.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `AudioResponseFormat.MP3` | `'mp3'` |
| `AudioResponseFormat.OPUS` | `'opus'` |
| `AudioResponseFormat.AAC` | `'aac'` |
| `AudioResponseFormat.FLAC` | `'flac'` |
| `AudioResponseFormat.WAV` | `'wav'` |
| `AudioResponseFormat.PCM` | `'pcm'` |


## `CacheStats`

Cache counters for each loaded model, counted since it loaded (the prefix ones since its engine last started); a caller diffs two readings to see what the requests between them used.

| Field | Type |
| --- | --- |
| `data` | `list[ModelCacheStats]` |
| `object` | `str` |


## `CalibrationApplyRequest`

| Field | Type | Default |
| --- | --- | --- |
| `model` | `str \| None` | optional |
| `save_cimatrix` | `str \| None` | optional |


## `CalibrationStatus`

| Field | Type |
| --- | --- |
| `collecting` | `bool` |
| `layers` | `int` |
| `layers_tracking` | `int` |
| `max_rows` | `int` |
| `min_rows` | `int` |
| `total_rows` | `int` |


## `ContainerFileListObject`

| Field | Type |
| --- | --- |
| `data` | `list[ContainerFileMetadata]` |
| `object` | `str` |


## `ContainerFileMetadata`

OpenAI-compatible container file metadata backed by the same in-process file store.

| Field | Type | Default |
| --- | --- | --- |
| `bytes` | `int` | required |
| `container_id` | `str` | required |
| `created_at` | `int` | required |
| `filename` | `str` | required |
| `format` | `str \| None` | optional |
| `id` | `str` | required |
| `mime_type` | `str` | required |
| `object` | `str` | required |
| `source` | `SourceMeta` | required |


## `ControlVectorFile`

A control vector file (llama.cpp's GGUF, `direction.<layer>`, or a safetensors file with those names) and the scale its directions are added at.

| Field | Type | Default |
| --- | --- | --- |
| `path` | `str` | required |
| `scale` | `float \| None` | optional |


## `ControlVectors`

The control vectors a model is steered by: each layer's output gains the files' (and derived vectors') directions for it, summed at their scales, within `layer_range` when one is given. A looped model's repeated layers add theirs on every pass. A derived vector is reported back as its cached file.

| Field | Type | Default |
| --- | --- | --- |
| `derived` | `list[DerivedControlVector] \| None` | optional |
| `files` | `list[ControlVectorFile] \| None` | optional |
| `layer_range` | `list[int] \| None` | optional |
| `loop_guidance` | `float \| None` | optional |


## `ControlVectorsResponse`

The control vectors a model is steered by after the request.

| Field | Type |
| --- | --- |
| `vectors` | `ControlVectors` |


## `DefaultModel`

The model a request without `model`, or naming `default`, goes to.

| Field | Type |
| --- | --- |
| `model_id` | `str` |


## `DerivedControlVector`

A control vector derived on the loaded model from contrasting texts (llama.cpp's `cvector-generator` `mean` method): each positive text pairs with the negative one at its index, and the vector is their layer outputs' mean difference, normalized per layer. Derived once and cached, keyed on the model and the texts.

| Field | Type | Default |
| --- | --- | --- |
| `method` | `str \| None` | optional |
| `negative` | `list[str]` | required |
| `positive` | `list[str]` | required |
| `scale` | `float \| None` | optional |


## `DetokenizeRequest`

| Field | Type | Default |
| --- | --- | --- |
| `model` | `str \| None` | optional |
| `skip_special_tokens` | `bool \| None` | `True` |
| `tokens` | `list[int]` | required |


## `DetokenizeResponse`

| Field | Type |
| --- | --- |
| `text` | `str` |


## `DiarizationRequest`

Speaker diarization request; the audio travels beside it (a multipart `file` over HTTP).

| Field | Type | Default |
| --- | --- | --- |
| `model` | `str \| None` | optional |
| `response_format` | `DiarizationResponseFormat \| None` | optional |
| `return_probabilities` | `bool \| None` | optional |
| `threshold` | `float \| None` | optional |


## `DiarizationResponse`

| Field | Type | Default |
| --- | --- | --- |
| `duration` | `float` | required |
| `frame_seconds` | `float` | required |
| `num_speakers` | `int` | required |
| `probabilities` | `list[list[float]] \| None` | optional |
| `segments` | `list[DiarizationSegment]` | required |


## `DiarizationResponseFormat`

What a diarization answers with.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `DiarizationResponseFormat.JSON` | `'json'` |
| `DiarizationResponseFormat.RTTM` | `'rttm'` |


## `DiarizationSegment`

One speaker's turn, in seconds from the start of the audio; speakers are the model's output slots.

| Field | Type |
| --- | --- |
| `end` | `float` |
| `speaker` | `int` |
| `start` | `float` |


## `EncoderCacheStats`

| Field | Type |
| --- | --- |
| `hits` | `int` |
| `misses` | `int` |


## `FileDeleted`

| Field | Type |
| --- | --- |
| `deleted` | `bool` |
| `id` | `str` |
| `object` | `str` |


## `FileListObject`

| Field | Type |
| --- | --- |
| `data` | `list[FileMetadata]` |
| `object` | `str` |


## `FileMetadata`

OpenAI file metadata + inference.rs extensions (`format`, `mime_type`, `source`, `truncated`).

| Field | Type | Default |
| --- | --- | --- |
| `bytes` | `int` | required |
| `created_at` | `int` | required |
| `filename` | `str` | required |
| `format` | `str \| None` | optional |
| `id` | `str` | required |
| `mime_type` | `str` | required |
| `object` | `str` | required |
| `purpose` | `str` | required |
| `source` | `SourceMeta` | required |
| `truncated` | `bool \| None` | optional |


## `GenerationDefaults`

| Field | Type | Default |
| --- | --- | --- |
| `do_sample` | `bool \| None` | optional |
| `max_length` | `int \| None` | optional |
| `max_new_tokens` | `int \| None` | optional |
| `min_p` | `float \| None` | optional |
| `no_repeat_ngram_size` | `int \| None` | optional |
| `repetition_penalty` | `float \| None` | optional |
| `suppress_tokens` | `list[int] \| None` | optional |
| `temperature` | `float \| None` | optional |
| `top_k` | `int \| None` | optional |
| `top_p` | `float \| None` | optional |


## `ImageChoice`

| Field | Type | Default |
| --- | --- | --- |
| `b64_json` | `str \| None` | optional |
| `url` | `str \| None` | optional |


## `ImageEditRequest`

Image edit request: one image to edit, or several subject references for a new scene.

| Field | Type | Default |
| --- | --- | --- |
| `guidance_scale` | `float \| None` | optional |
| `height` | `int \| None` | optional |
| `images` | `list[ImageReference]` | required |
| `model` | `str \| None` | optional |
| `n` | `int \| None` | optional |
| `prompt` | `str` | required |
| `response_format` | `ImageGenerationResponseFormat \| None` | optional |
| `seed` | `int \| None` | optional |
| `steps` | `int \| None` | optional |
| `width` | `int \| None` | optional |


## `ImageGenerationRequest`

Image generation request

| Field | Type | Default |
| --- | --- | --- |
| `guidance_scale` | `float \| None` | optional |
| `height` | `int \| None` | optional |
| `model` | `str \| None` | optional |
| `n` | `int \| None` | optional |
| `prompt` | `str` | required |
| `response_format` | `ImageGenerationResponseFormat \| None` | optional |
| `seed` | `int \| None` | optional |
| `steps` | `int \| None` | optional |
| `width` | `int \| None` | optional |


## `ImageGenerationResponse`

| Field | Type |
| --- | --- |
| `created` | `int` |
| `data` | `list[ImageChoice]` |


## `ImageGenerationResponseFormat`

Image generation response format

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `ImageGenerationResponseFormat.URL` | `'url'` |
| `ImageGenerationResponseFormat.B64_JSON` | `'b64_json'` |


## `ImageReference`

One image an edit request conditions on.

| Field | Type |
| --- | --- |
| `image_url` | `str` |


## `LanguageIdRequest`

Spoken language identification request; the audio travels beside it (a multipart `file` over HTTP). A clip past a minute is read for its first minute.

| Field | Type | Default |
| --- | --- | --- |
| `model` | `str \| None` | optional |
| `return_embedding` | `bool \| None` | optional |
| `top_k` | `int \| None` | optional |


## `LanguageIdResponse`

| Field | Type | Default |
| --- | --- | --- |
| `ambiguous` | `bool` | required |
| `duration` | `float` | required |
| `embedding` | `list[float] \| None` | optional |
| `language` | `str` | required |
| `languages` | `list[LanguageScore]` | required |
| `probability` | `float` | required |


## `LanguageScore`

A language and how likely the audio is in it.

| Field | Type |
| --- | --- |
| `language` | `str` |
| `name` | `str` |
| `probability` | `float` |


## `LoadLoraAdapterRequest`

| Field | Type | Default |
| --- | --- | --- |
| `expected_generation` | `str \| None` | optional |
| `load_inplace` | `bool \| None` | `False` |
| `lora_name` | `str` | required |
| `lora_path` | `str` | required |
| `model` | `str \| None` | optional |


## `LogitsOutput`

What a scored prompt carries besides the token log-probabilities.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `LogitsOutput.LOGPROBS` | `'logprobs'` |
| `LogitsOutput.LOGITS` | `'logits'` |


## `LoraAdapterListResponse`

| Field | Type |
| --- | --- |
| `data` | `list[LoraAdapterObject]` |
| `generations` | `list[LoraResidentGenerationObject]` |
| `max_adapters` | `int` |
| `max_bytes` | `int` |
| `max_rank` | `int` |
| `object` | `str` |
| `resident_bytes` | `int` |
| `resident_generations` | `int` |
| `retired_generations` | `int` |


## `LoraAdapterObject`

| Field | Type | Default |
| --- | --- | --- |
| `bytes` | `int` | required |
| `generation` | `str` | required |
| `id` | `str` | required |
| `object` | `str` | required |
| `rank` | `int` | required |
| `revision` | `str \| None` | optional |
| `source` | `str \| None` | optional |


## `LoraResidentGenerationObject`

| Field | Type |
| --- | --- |
| `active_leases` | `int` |
| `aliases` | `list[str]` |
| `bytes` | `int` |
| `generation` | `str` |
| `rank` | `int` |
| `retired` | `bool` |


## `ManagedDeleteRequest`

What to delete: a repository from the Hugging Face cache, or a GGUF in a model folder.

| Field | Type | Default |
| --- | --- | --- |
| `path` | `str \| None` | optional |
| `repo_id` | `str \| None` | optional |


## `ManagedDeletion`

| Field | Type |
| --- | --- |
| `deleted` | `str` |
| `freed_bytes` | `int` |


## `ManagedDownloadRequest`

A download into the server's Hugging Face cache.

| Field | Type | Default |
| --- | --- | --- |
| `files` | `list[str] \| None` | optional |
| `quant` | `str \| None` | optional |
| `repo_id` | `str` | required |
| `revision` | `str \| None` | optional |


## `ManagedKind`

How a managed model serves requests.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `ManagedKind.TEXT` | `'text'` |
| `ManagedKind.MULTIMODAL` | `'multimodal'` |
| `ManagedKind.EMBEDDING` | `'embedding'` |
| `ManagedKind.IMAGE_GENERATION` | `'image_generation'` |
| `ManagedKind.SPEECH` | `'speech'` |
| `ManagedKind.TRANSCRIPTION` | `'transcription'` |
| `ManagedKind.VOICE_ACTIVITY` | `'voice_activity'` |
| `ManagedKind.DIARIZATION` | `'diarization'` |
| `ManagedKind.LANGUAGE_ID` | `'language_id'` |
| `ManagedKind.MUSIC` | `'music'` |
| `ManagedKind.LAYOUT` | `'layout'` |


## `ManagedLoadRequest`

A load: what to load, the id requests will name it by, and how to run it.

| Field | Type | Default |
| --- | --- | --- |
| `control_vectors` | `ControlVectors \| None` | optional |
| `device` | `str \| None` | optional |
| `loop_guidance_logits` | `bool \| None` | optional |
| `loop_passes` | `int \| None` | optional |
| `max_seqs` | `int \| None` | optional |
| `mmproj` | `str \| None` | optional |
| `model_id` | `str` | required |
| `mtp` | `MtpSpec \| None` | optional |
| `paged_cache_layers` | `PagedCacheLayers \| None` | optional |
| `paged_cache_type` | `PagedCacheType \| None` | optional |
| `paged_context_len` | `int \| None` | optional |
| `paged_kv_on_host` | `bool \| None` | optional |
| `source` | `str` | required |
| `tok_model_id` | `str \| None` | optional |
| `vad` | `str \| None` | optional |
| `vision` | `bool \| None` | optional |


## `ManagedModel`

A served model and where it came from.

| Field | Type | Default |
| --- | --- | --- |
| `kind` | `ManagedKind` | required |
| `model_id` | `str` | required |
| `projector` | `str \| None` | optional |
| `source` | `str \| None` | optional |
| `status` | `ModelStatus` | required |
| `vad` | `str \| None` | optional |


## `ManagedModels`

| Field | Type |
| --- | --- |
| `data` | `list[ManagedModel]` |


## `McpToolList`

The tools the engine's MCP servers provide to the default model; built-in tools aren't listed.

| Field | Type |
| --- | --- |
| `data` | `list[McpToolObject]` |
| `object` | `str` |


## `McpToolObject`

| Field | Type | Default |
| --- | --- | --- |
| `description` | `str \| None` | optional |
| `name` | `str` | required |


## `Modality`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `Modality.TEXT` | `'text'` |
| `Modality.AUDIO` | `'audio'` |
| `Modality.VISION` | `'vision'` |
| `Modality.VIDEO` | `'video'` |
| `Modality.EMBEDDING` | `'embedding'` |


## `ModelAlias`

Another id requests can name a served model by.

| Field | Type |
| --- | --- |
| `alias` | `str` |
| `model_id` | `str` |


## `ModelCacheStats`

| Field | Type | Default |
| --- | --- | --- |
| `encoder_cache` | `EncoderCacheStats \| None` | optional |
| `model_id` | `str` | required |
| `prefix_cache_hits` | `int` | required |
| `prefix_cache_sequences` | `int` | required |


## `ModelCategory`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `ModelCategory.TEXT` | `'text'` |
| `ModelCategory.MULTIMODAL` | `'multimodal'` |
| `ModelCategory.DIFFUSION` | `'diffusion'` |
| `ModelCategory.TRANSCRIPTION` | `'transcription'` |
| `ModelCategory.VOICE_ACTIVITY` | `'voice_activity'` |
| `ModelCategory.DIARIZATION` | `'diarization'` |
| `ModelCategory.LANGUAGE_ID` | `'language_id'` |
| `ModelCategory.SPEECH` | `'speech'` |
| `ModelCategory.MUSIC` | `'music'` |
| `ModelCategory.EMBEDDING` | `'embedding'` |


## `ModelMemory`

What one model's load took on its device: the device's used memory before and after it, with cached pool blocks returned first.

| Field | Type |
| --- | --- |
| `bytes` | `int` |
| `device` | `int` |


## `ModelModalities`

| Field | Type |
| --- | --- |
| `input` | `list[Modality]` |
| `output` | `list[Modality]` |


## `ModelObject`

Model information metadata about an available mode

| Field | Type | Default |
| --- | --- | --- |
| `adapter_generation` | `str \| None` | optional |
| `category` | `ModelCategory \| None` | optional |
| `created` | `int` | required |
| `decision` | `DecisionCapabilities \| None` | optional |
| `default` | `bool \| None` | optional |
| `embedding` | `EmbeddingCapabilities \| None` | optional |
| `generation_defaults` | `GenerationDefaults \| None` | optional |
| `id` | `str` | required |
| `max_model_len` | `int \| None` | optional |
| `mcp_servers_connected` | `int \| None` | optional |
| `mcp_tools_count` | `int \| None` | optional |
| `memory_bytes` | `int \| None` | optional |
| `memory_device` | `int \| None` | optional |
| `modalities` | `ModelModalities \| None` | optional |
| `music` | `MusicCapabilities \| None` | optional |
| `object` | `str` | required |
| `owned_by` | `str` | required |
| `parent` | `str \| None` | optional |
| `root` | `str \| None` | optional |
| `speech` | `SpeechCapabilities \| None` | optional |
| `status` | `str \| None` | optional |
| `tools_available` | `bool \| None` | optional |
| `transcription` | `TranscriptionCapabilities \| None` | optional |


## `ModelObjects`

Collection of available models

| Field | Type |
| --- | --- |
| `data` | `list[ModelObject]` |
| `object` | `str` |


## `ModelOperationRequest`

The body of an unload, reload or status request.

| Field | Type |
| --- | --- |
| `model_id` | `str` |


## `ModelRemoved`

| Field | Type |
| --- | --- |
| `model_id` | `str` |


## `ModelServed`

Whether a request naming `model_id` would be routed: a served model, the `default` alias, or a LoRA adapter.

| Field | Type |
| --- | --- |
| `model_id` | `str` |
| `served` | `bool` |


## `ModelStatus`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `ModelStatus.LOADED` | `'loaded'` |
| `ModelStatus.UNLOADED` | `'unloaded'` |
| `ModelStatus.RELOADING` | `'reloading'` |


## `ModelStatusResponse`

| Field | Type | Default |
| --- | --- | --- |
| `memory` | `ModelMemory \| None` | optional |
| `model_id` | `str` | required |
| `status` | `ModelStatus` | required |


## `MusicCapabilities`

What a loaded music model takes in a music request. Every one takes `seed`, `guidance_scale` from 0 to 20 and `steps` from 1 to 1000.

| Field | Type |
| --- | --- |
| `empty_lyrics` | `bool` |
| `guidance_scale` | `float` |
| `max_duration` | `float` |
| `name` | `str` |
| `score_modes` | `list[MusicScoreMode]` |
| `steps` | `int` |


## `MusicFinishReason`

Why a song ended.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `MusicFinishReason.STOP` | `'stop'` |
| `MusicFinishReason.LENGTH` | `'length'` |


## `MusicGenerationRequest`

Music generation request. A field the loaded model has no use for is an error.

| Field | Type | Default |
| --- | --- | --- |
| `details` | `bool \| None` | optional |
| `guidance_scale` | `float \| None` | optional |
| `lyrics` | `str \| None` | optional |
| `max_duration` | `float \| None` | optional |
| `model` | `str \| None` | optional |
| `prompt` | `str` | required |
| `response_format` | `AudioResponseFormat \| None` | optional |
| `score` | `str \| None` | optional |
| `score_mode` | `MusicScoreMode \| None` | optional |
| `seed` | `int \| None` | optional |
| `steps` | `int \| None` | optional |


## `MusicScoreMode`

The score a music model writes before it sings, in ABC notation.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `MusicScoreMode.FULL` | `'full'` |
| `MusicScoreMode.MELODY` | `'melody'` |
| `MusicScoreMode.OFF` | `'off'` |


## `MusicWithDetails`

The answer to a music request with `details`.

| Field | Type | Default |
| --- | --- | --- |
| `audio` | `str` | required |
| `content_type` | `str` | required |
| `duration` | `float` | required |
| `finish_reason` | `MusicFinishReason` | required |
| `score` | `str \| None` | optional |


## `PromptInput`

One of: `Union[str, list[int]]`.


## `PromptLogits`

| Field | Type |
| --- | --- |
| `token_logprobs` | `list[float \| None]` |
| `tokens` | `list[int]` |
| `vocab_size` | `int` |


## `PromptLogitsRequest`

| Field | Type | Default |
| --- | --- | --- |
| `audio` | `list[str] \| None` | optional |
| `model` | `str \| None` | optional |
| `output` | `LogitsOutput \| None` | optional |
| `prompt` | `PromptInput` | required |


## `ReIsqRequest`

| Field | Type | Default |
| --- | --- | --- |
| `ggml_type` | `str` | required |
| `model` | `str \| None` | optional |


## `ReIsqResponse`

Answered once the model is requantized; a model not loaded with ISQ is a `requantize_failed` error.

| Field | Type |
| --- | --- |
| `ggml_type` | `str` |


## `SavedModel`

A load the manager keeps under its model id: the request its last successful load used, and whether the server loads it again when it starts.

| Field | Type | Default |
| --- | --- | --- |
| `load_at_start` | `bool \| None` | optional |
| `request` | `ManagedLoadRequest` | required |


## `SavedModels`

The loads the manager keeps, by model id.

| Field | Type |
| --- | --- |
| `saved` | `dict[str, SavedModel]` |


## `SerializedSession`

Wire format. Images and video frames are base64 PNGs, a video's sound a base64 WAV of 32-bit floats.

| Field | Type | Default |
| --- | --- | --- |
| `files` | `list[Any] \| None` | optional |
| `images` | `list[str] \| None` | optional |
| `messages` | `list[Any]` | required |
| `videos` | `list[SerializedVideo] \| None` | optional |


## `SessionDeleted`

| Field | Type |
| --- | --- |
| `deleted` | `bool` |
| `id` | `str` |


## `SessionForkRequest`

Branches a session into a new one, named by the engine, with the source's first `num_turns` turns (0 copies all).

| Field | Type |
| --- | --- |
| `num_turns` | `int` |


## `SessionList`

| Field | Type |
| --- | --- |
| `data` | `list[str]` |


## `SessionStored`

| Field | Type |
| --- | --- |
| `id` | `str` |


## `SetControlVectorsRequest`

Steers a model (the default one unless `model` names another) by `vectors` from its next step; empty `files` stops. Changing the files or their scales on a steered model rewrites its vectors in place, keeping its CUDA graphs.

| Field | Type | Default |
| --- | --- | --- |
| `model` | `str \| None` | optional |
| `vectors` | `ControlVectors` | required |


## `SignInRequest`

`{"key"}` to sign a browser in.

| Field | Type |
| --- | --- |
| `key` | `str` |


## `SkillListObject`

| Field | Type |
| --- | --- |
| `data` | `list[SkillObject]` |
| `object` | `str` |


## `SkillListQuery`

| Field | Type | Default |
| --- | --- | --- |
| `limit` | `int \| None` | optional |
| `page` | `str \| None` | optional |
| `source` | `str \| None` | optional |


## `SkillObject`

| Field | Type |
| --- | --- |
| `created_at` | `int` |
| `description` | `str` |
| `id` | `str` |
| `latest_version` | `int` |
| `name` | `str` |
| `object` | `str` |


## `SkillVersionObject`

| Field | Type |
| --- | --- |
| `created_at` | `int` |
| `description` | `str` |
| `id` | `str` |
| `name` | `str` |
| `object` | `str` |
| `skill_id` | `str` |
| `version` | `int` |


## `SourceMeta`

Which agentic tool produced the file, and when in the session.

| Field | Type | Default |
| --- | --- | --- |
| `round` | `int` | required |
| `tool` | `str` | required |
| `tool_call_id` | `str \| None` | optional |
| `turn` | `int` | required |


## `SpeculativeStats`

Speculative decoding counters for each loaded model, counted since it loaded; all zero without a proposer.

| Field | Type |
| --- | --- |
| `data` | `list[ModelSpeculativeStats]` |
| `object` | `str` |


## `SpeechCapabilities`

What a loaded speech model takes beyond a speech request's `input`, each field named for the request's.

| Field | Type | Default |
| --- | --- | --- |
| `blends_voices` | `bool` | required |
| `default_voice` | `str \| None` | optional |
| `instruction_tags` | `list[str]` | required |
| `instructions` | `SpeechOptionUse` | required |
| `invents_voice` | `bool` | required |
| `languages` | `list[str]` | required |
| `reference_audio` | `SpeechOptionUse` | required |
| `reference_text` | `SpeechOptionUse` | required |
| `seed` | `bool` | required |
| `speed` | `bool` | required |
| `voice` | `SpeechOptionUse` | required |
| `voices` | `list[str]` | required |


## `SpeechGenerationRequest`

Speech generation request

| Field | Type | Default |
| --- | --- | --- |
| `input` | `str` | required |
| `instructions` | `str \| None` | optional |
| `language` | `str \| None` | optional |
| `model` | `str \| None` | optional |
| `phonemes` | `str \| None` | optional |
| `reference_audio` | `str \| None` | optional |
| `reference_text` | `str \| None` | optional |
| `response_format` | `AudioResponseFormat \| None` | optional |
| `seed` | `int \| None` | optional |
| `speed` | `float \| None` | optional |
| `timestamps` | `bool \| None` | optional |
| `voice` | `str \| None` | optional |


## `SpeechGenerationSpec`

Speech sampling for every generation of the loaded model; an unset field keeps the architecture's default.

| Field | Type | Default |
| --- | --- | --- |
| `cfg_scale` | `float \| None` | optional |
| `exaggeration` | `float \| None` | optional |
| `max_tokens` | `int \| None` | optional |
| `speed` | `float \| None` | optional |
| `steps` | `int \| None` | optional |
| `temperature` | `float \| None` | optional |
| `top_k` | `int \| None` | optional |
| `top_p` | `float \| None` | optional |


## `SpeechOptionUse`

What a model makes of one option of a request.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `SpeechOptionUse.UNUSED` | `'unused'` |
| `SpeechOptionUse.OPTIONAL` | `'optional'` |
| `SpeechOptionUse.REQUIRED` | `'required'` |


## `SpeechSegment`

A span of speech, in seconds from the start of the audio.

| Field | Type |
| --- | --- |
| `end` | `float` |
| `start` | `float` |


## `SpeechWithTimestamps`

The answer to a speech request with `timestamps`.

| Field | Type |
| --- | --- |
| `audio` | `str` |
| `content_type` | `str` |
| `duration` | `float` |
| `words` | `list[SpeechWord]` |


## `SpeechWord`

A word of a speech request's `input` and when it is spoken, in seconds from the start of the audio.

| Field | Type |
| --- | --- |
| `end` | `float` |
| `ipa` | `str` |
| `start` | `float` |
| `word` | `str` |


## `TimestampGranularity`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `TimestampGranularity.WORD` | `'word'` |
| `TimestampGranularity.SEGMENT` | `'segment'` |


## `TokenizeRequest`

| Field | Type | Default |
| --- | --- | --- |
| `add_special_tokens` | `bool \| None` | `True` |
| `model` | `str \| None` | optional |
| `text` | `str` | required |


## `TokenizeResponse`

| Field | Type |
| --- | --- |
| `tokens` | `list[int]` |


## `TranscriptionCapabilities`

What a loaded speech recognition model does with audio.

| Field | Type |
| --- | --- |
| `streams` | `bool` |


## `TranscriptionDelta`

The text one push to a streamed transcription adds.

| Field | Type |
| --- | --- |
| `delta` | `str` |


## `TranscriptionRequest`

Speech recognition request; the audio itself travels beside it (a multipart `file` over HTTP).

| Field | Type | Default |
| --- | --- | --- |
| `alignment_model` | `str \| None` | optional |
| `beam_size` | `int \| None` | optional |
| `condition_on_previous_text` | `bool \| None` | optional |
| `diarization_model` | `str \| None` | optional |
| `language` | `str \| None` | optional |
| `language_model` | `str \| None` | optional |
| `model` | `str \| None` | optional |
| `overlap_pass` | `bool \| None` | optional |
| `patience` | `float \| None` | optional |
| `prompt` | `str \| None` | optional |
| `response_format` | `TranscriptionResponseFormat \| None` | optional |
| `task` | `TranscriptionTask \| None` | optional |
| `temperature` | `float \| None` | optional |
| `timestamp_granularities` | `list[TimestampGranularity] \| None` | optional |
| `transcript_mode` | `str \| None` | optional |


## `TranscriptionResponse`

| Field | Type |
| --- | --- |
| `text` | `str` |


## `TranscriptionResponseFormat`

What a transcription answers with: OpenAI's formats.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `TranscriptionResponseFormat.JSON` | `'json'` |
| `TranscriptionResponseFormat.TEXT` | `'text'` |
| `TranscriptionResponseFormat.SRT` | `'srt'` |
| `TranscriptionResponseFormat.VERBOSE_JSON` | `'verbose_json'` |
| `TranscriptionResponseFormat.VTT` | `'vtt'` |
| `TranscriptionResponseFormat.WAV` | `'wav'` |
| `TranscriptionResponseFormat.PCM` | `'pcm'` |


## `TranscriptionSegment`

A timed span of a transcript, about a sentence.

| Field | Type | Default |
| --- | --- | --- |
| `end` | `float` | required |
| `id` | `int` | required |
| `speaker` | `int \| None` | optional |
| `start` | `float` | required |
| `text` | `str` | required |


## `TranscriptionSession`

A streamed transcription: push 16-bit mono PCM as it arrives, then finish; close (or `with`) abandons it.

### `TranscriptionSession.__init__`

```text
__init__(engine: Handle, pointer)
```

### `TranscriptionSession.push`

```text
push(audio: bytes) -> str
```

Little-endian 16-bit mono PCM at the session's rate; the text it adds, often none for a short piece.

### `TranscriptionSession.finish`

```text
finish() -> tuple[str, Blob]
```

The text the last audio adds, and the whole transcript in the session's response_format.

### `TranscriptionSession.close`

```text
close()
```

### `TranscriptionSession.__enter__`

```text
__enter__()
```

### `TranscriptionSession.__exit__`

```text
__exit__()
```


## `TranscriptionSessionRequest`

Opens a streamed transcription on a streaming model (Nemotron streaming ASR, VibeVoice-ASR Streaming): mono audio is pushed as it arrives and each push returns the text it adds; an inference.rs extension.

| Field | Type | Default |
| --- | --- | --- |
| `language` | `str \| None` | optional |
| `model` | `str \| None` | optional |
| `prompt` | `str \| None` | optional |
| `response_format` | `TranscriptionResponseFormat \| None` | optional |
| `sample_rate` | `int \| None` | optional |
| `timestamp_granularities` | `list[TimestampGranularity] \| None` | optional |


## `TranscriptionTask`

What a recognizer writes: the speech in its own language, or an English translation of it (Whisper only).

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `TranscriptionTask.TRANSCRIBE` | `'transcribe'` |
| `TranscriptionTask.TRANSLATE` | `'translate'` |


## `TranscriptionWord`

A timed word of a transcript, in seconds from the start of the audio.

| Field | Type | Default |
| --- | --- | --- |
| `end` | `float` | required |
| `speaker` | `int \| None` | optional |
| `start` | `float` | required |
| `word` | `str` | required |


## `TuneModelRequest`

| Field | Type | Default |
| --- | --- | --- |
| `cpu` | `bool \| None` | optional |
| `dtype` | `str \| None` | optional |
| `hf_revision` | `str \| None` | optional |
| `max_batch_size` | `int \| None` | optional |
| `max_image_length` | `int \| None` | optional |
| `max_num_images` | `int \| None` | optional |
| `max_seq_len` | `int \| None` | optional |
| `model_id` | `str` | required |
| `profile` | `TuneProfileRequest \| None` | optional |
| `requested_isq` | `str \| None` | optional |
| `token_source` | `str \| None` | optional |


## `TuneProfileRequest`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `TuneProfileRequest.QUALITY` | `'quality'` |
| `TuneProfileRequest.BALANCED` | `'balanced'` |
| `TuneProfileRequest.FAST` | `'fast'` |


## `UnloadLoraAdapterRequest`

| Field | Type | Default |
| --- | --- | --- |
| `expected_generation` | `str \| None` | optional |
| `lora_int_id` | `int \| None` | optional |
| `lora_name` | `str` | required |
| `model` | `str \| None` | optional |


## `VerboseTranscriptionResponse`

| Field | Type | Default |
| --- | --- | --- |
| `duration` | `float` | required |
| `language` | `str \| None` | optional |
| `segments` | `list[TranscriptionSegment]` | required |
| `task` | `str` | required |
| `text` | `str` | required |
| `words` | `list[TranscriptionWord] \| None` | optional |


## `VoiceActivityRequest`

Voice activity request; the audio travels beside it (a multipart `file` over HTTP). An unset field keeps the reference `get_speech_timestamps` default.

| Field | Type | Default |
| --- | --- | --- |
| `max_speech_duration_s` | `float \| None` | optional |
| `min_silence_duration_ms` | `float \| None` | optional |
| `min_speech_duration_ms` | `float \| None` | optional |
| `model` | `str \| None` | optional |
| `neg_threshold` | `float \| None` | optional |
| `return_probabilities` | `bool \| None` | optional |
| `speech_pad_ms` | `float \| None` | optional |
| `threshold` | `float \| None` | optional |


## `VoiceActivityResponse`

| Field | Type | Default |
| --- | --- | --- |
| `chunk_seconds` | `float` | required |
| `duration` | `float` | required |
| `probabilities` | `list[float] \| None` | optional |
| `segments` | `list[SpeechSegment]` | required |

---

<small>Generated from [`bindings/python/inference_rs`](https://github.com/christopherthompson81/inference.rs/blob/master/bindings/python/inference_rs).</small>

---
title: Engine spec
description: "What to load and how to run it: EngineSpec, the ModelSelected variants and their options."
sidebar:
  order: 3
---
## `AdapterSpec`

Runtime LoRA adapter management; listing adapters is always allowed.

| Field | Type | Default |
| --- | --- | --- |
| `root` | `str \| None` | optional |
| `runtime_updates` | `bool \| None` | optional |


## `AgentPermission`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `AgentPermission.AUTO` | `'auto'` |
| `AgentPermission.ASK` | `'ask'` |
| `AgentPermission.DENY` | `'deny'` |


## `AgenticSpec`

| Field | Type | Default |
| --- | --- | --- |
| `agent_permission` | `AgentPermission \| None` | optional |
| `code_execution` | `CodeExecutionConfig \| None` | optional |
| `max_tool_rounds` | `int \| None` | optional |
| `mcp` | `McpClientConfig \| None` | optional |
| `sandbox` | `SandboxMode \| None` | optional |
| `sandbox_limits` | `SandboxLimits \| None` | optional |
| `sandbox_profile` | `SandboxProfile \| None` | optional |
| `search` | `SearchSpec \| None` | optional |
| `shell` | `ShellConfig \| None` | optional |
| `tool_dispatch_url` | `str \| None` | optional |


## `AnyMoeConfig`

| Field | Type | Default |
| --- | --- | --- |
| `batch_size` | `int \| None` | optional |
| `epochs` | `int \| None` | optional |
| `expert_type` | `AnyMoeExpertType` | required |
| `gate_model_id` | `str \| None` | optional |
| `hidden_size` | `int` | required |
| `loss_csv_path` | `str \| None` | optional |
| `lr` | `float \| None` | optional |
| `training` | `bool \| None` | optional |


## `AnyMoeExpertType`

One of: `Union[Literal['fine_tuned'], AnyMoeExpertTypeLoraAdapter]`.


## `AnyMoeExpertTypeLoraAdapter`

| Field | Type |
| --- | --- |
| `alpha` | `float` |
| `rank` | `int` |
| `target_modules` | `list[str]` |


## `AnyMoeSpec`

The AnyMoE layer to build on top of the loaded model.

| Field | Type | Default |
| --- | --- | --- |
| `config` | `AnyMoeConfig` | required |
| `layers` | `list[int] \| None` | optional |
| `mlp` | `str` | required |
| `model_ids` | `list[str]` | required |
| `path` | `str` | required |
| `prefix` | `str` | required |


## `CodeExecutionConfig`

Python code execution config.

| Field | Type | Default |
| --- | --- | --- |
| `permission` | `CodeExecutionPermission \| None` | optional |
| `python_path` | `str \| None` | optional |
| `sandbox_policy` | `SandboxPolicy \| None` | optional |
| `timeout_secs` | `int \| None` | optional |
| `working_directory` | `str \| None` | optional |


## `CodeExecutionPermission`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `CodeExecutionPermission.AUTO` | `'auto'` |
| `CodeExecutionPermission.ASK` | `'ask'` |
| `CodeExecutionPermission.DENY` | `'deny'` |


## `DiffusionLoaderType`

The architecture to load the diffusion model as.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `DiffusionLoaderType.FLUX` | `'flux'` |
| `DiffusionLoaderType.FLUX_OFFLOADED` | `'flux-offloaded'` |
| `DiffusionLoaderType.HIDREAM_O1` | `'hidream-o1'` |
| `DiffusionLoaderType.HIDREAM_O1_DEV` | `'hidream-o1-dev'` |
| `DiffusionLoaderType.IDEOGRAM_4_6` | `'ideogram-4.6'` |
| `DiffusionLoaderType.IDEOGRAM_4_6_INT8` | `'ideogram-4.6-int8'` |


## `EmbeddingLoaderType`

The architecture to load the embedding model as.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `EmbeddingLoaderType.EMBEDDINGGEMMA` | `'embeddinggemma'` |
| `EmbeddingLoaderType.EMBEDDINGGEMMA2` | `'embeddinggemma2'` |
| `EmbeddingLoaderType.QWEN3EMBEDDING` | `'qwen3embedding'` |
| `EmbeddingLoaderType.BERT` | `'bert'` |
| `EmbeddingLoaderType.NOMICBERT` | `'nomicbert'` |
| `EmbeddingLoaderType.MODERNBERT` | `'modernbert'` |
| `EmbeddingLoaderType.NEOBERT` | `'neobert'` |
| `EmbeddingLoaderType.LLAMAEMBEDDING` | `'llamaembedding'` |
| `EmbeddingLoaderType.MODERNBERTDECISION` | `'modernbertdecision'` |
| `EmbeddingLoaderType.LFM2DECISION` | `'lfm2decision'` |
| `EmbeddingLoaderType.LFM2BIDIRECTIONAL` | `'lfm2bidirectional'` |
| `EmbeddingLoaderType.T5ENCODER` | `'t5encoder'` |


## `EngineSpec`

What to load and how to run it: the JSON form of the options `inference serve` takes. With neither `model` nor `models` the engine starts empty, and `add_model` loads what it serves.

| Field | Type | Default |
| --- | --- | --- |
| `adapters` | `AdapterSpec \| None` | optional |
| `agentic` | `AgenticSpec \| None` | optional |
| `anymoe` | `AnyMoeSpec \| None` | optional |
| `default_model_id` | `str \| None` | optional |
| `model` | `ModelSelected \| None` | optional |
| `model_id` | `str \| None` | optional |
| `models` | `list[ModelSpec] \| None` | optional |
| `runtime` | `RuntimeSpec \| None` | optional |
| `skills` | `SkillsSpec \| None` | optional |


## `Exl3WriteConfig`

An EXL3 model to write from a calibration file, laid out as exllamav3's converter writes one: each linear encoded at `bits` (the output head at `head_bits`, default 6) on `codebook` (`3inst`, `mcg` or `mul1`, the default), the other tensors copied.

| Field | Type | Default |
| --- | --- | --- |
| `bits` | `float` | required |
| `codebook` | `str \| None` | optional |
| `head_bits` | `float \| None` | optional |
| `output` | `str` | required |
| `resident` | `bool \| None` | optional |


## `HessiansConfig`

Each linear's input Hessian over a calibration text, `<key>.safetensors` each in exllamav3's `--hessians` layout.

| Field | Type | Default |
| --- | --- | --- |
| `calibration_file` | `str` | required |
| `chunk_size` | `int \| None` | `1024` |
| `output` | `str` | required |
| `per_expert` | `bool \| None` | optional |
| `resident` | `bool \| None` | optional |
| `twin` | `str \| None` | optional |
| `twin_free_routes` | `bool \| None` | optional |


## `InOrderQuantizeConfig`

A dense float GGUF quantized with GPTAQ in the order the model runs its linears: each group of them (q/k/v, output, gate/up, down) is fit to the full-precision model's outputs on the inputs the groups quantized before it give it.

| Field | Type | Default |
| --- | --- | --- |
| `calibration_file` | `str` | required |
| `chunk_size` | `int \| None` | `1024` |
| `gptq_damp` | `float \| None` | `0.1` |
| `imatrix` | `str \| None` | optional |
| `llama_cpp` | `bool \| None` | optional |
| `output` | `str` | required |
| `tensor_types` | `list[str]` | required |


## `IsqOrganization`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `IsqOrganization.DEFAULT` | `'default'` |
| `IsqOrganization.MOQE` | `'moqe'` |


## `KldBaseJob`

A KL-divergence base to write: the text, the tokens a chunk, the most chunks and the file.

| Field | Type |
| --- | --- |
| `chunks` | `int` |
| `n_ctx` | `int` |
| `output` | `str` |
| `text` | `str` |


## `KldScoreConfig`

| Field | Type | Default |
| --- | --- | --- |
| `bases` | `list[str]` | required |
| `candidates` | `list[str] \| None` | optional |
| `scores_out` | `str \| None` | optional |


## `LoraAdapterSpec`

Alias and source used to preload a LoRA adapter.

| Field | Type | Default |
| --- | --- | --- |
| `alias` | `str` | required |
| `base_model_name` | `str \| None` | optional |
| `revision` | `str \| None` | optional |
| `source` | `str` | required |


## `LoraRuntimeConfig`

Admission limits for a dynamic LoRA runtime.

| Field | Type | Default |
| --- | --- | --- |
| `max_adapters` | `int \| None` | `16` |
| `max_bytes` | `int \| None` | `8589934592` |
| `max_rank` | `int \| None` | `256` |


## `McpClientConfig`

Configuration for MCP client integration

| Field | Type | Default |
| --- | --- | --- |
| `auto_register_tools` | `bool \| None` | `True` |
| `max_concurrent_calls` | `int \| None` | optional |
| `servers` | `list[McpServerConfig] \| None` | optional |
| `tool_timeout_secs` | `int \| None` | optional |


## `McpServerConfig`

Configuration for an individual MCP server

| Field | Type | Default |
| --- | --- | --- |
| `bearer_token` | `str \| None` | optional |
| `enabled` | `bool \| None` | optional |
| `id` | `str \| None` | optional |
| `name` | `str` | required |
| `resources` | `list[str] \| None` | optional |
| `source` | `McpServerSource` | required |
| `tool_prefix` | `str \| None` | optional |


## `McpServerSource`

One of: `Union[McpServerSourceHttp, McpServerSourceProcess, McpServerSourceWebSocket]`.


## `McpServerSourceHttp`

HTTP-based MCP server using JSON-RPC over HTTP

| Field | Type | Default |
| --- | --- | --- |
| `headers` | `dict[str, str] \| None` | optional |
| `timeout_secs` | `int \| None` | optional |
| `type` | `Literal['Http']` | `'Http'` |
| `url` | `str` | required |


## `McpServerSourceProcess`

Local process-based MCP server using stdin/stdout communication

| Field | Type | Default |
| --- | --- | --- |
| `args` | `list[str]` | required |
| `command` | `str` | required |
| `env` | `dict[str, str] \| None` | optional |
| `type` | `Literal['Process']` | `'Process'` |
| `work_dir` | `str \| None` | optional |


## `McpServerSourceWebSocket`

WebSocket-based MCP server for real-time bidirectional communication

| Field | Type | Default |
| --- | --- | --- |
| `headers` | `dict[str, str] \| None` | optional |
| `timeout_secs` | `int \| None` | optional |
| `type` | `Literal['WebSocket']` | `'WebSocket'` |
| `url` | `str` | required |


## `MeasureConfig`

One of: `Union[MeasureConfig0, MeasureConfig1, MeasureConfig2, MeasureConfig3]`.


## `MeasureConfig0`

| Field | Type |
| --- | --- |
| `hessians` | `HessiansConfig` |


## `MeasureConfig1`

The model streamed a layer at a time through the load's device and scored against KL-divergence bases.

| Field | Type |
| --- | --- |
| `score` | `KldScoreConfig` |


## `MeasureConfig2`

The model streamed as for `score`, its logits recorded as a new base.

| Field | Type |
| --- | --- |
| `write_base` | `KldBaseJob` |


## `MeasureConfig3`

A dense float GGUF quantized a group of linears at a time, each on the inputs the groups before it give it.

| Field | Type |
| --- | --- |
| `quantize` | `InOrderQuantizeConfig` |


## `MmprojSelection`

How a GGUF spec without `mmproj_filename` gets its multimodal projector.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `MmprojSelection.GIVEN` | `'given'` |
| `MmprojSelection.ARTIFACT_REPO` | `'artifact_repo'` |
| `MmprojSelection.ANY` | `'any'` |
| `MmprojSelection.REQUIRED` | `'required'` |


## `ModelDType`

DType for the model.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `ModelDType.AUTO` | `'auto'` |
| `ModelDType.BF16` | `'bf16'` |
| `ModelDType.F16` | `'f16'` |
| `ModelDType.F32` | `'f32'` |


## `ModelSelected`

One of: `Union[ModelSelectedRun, ModelSelectedPlain, ModelSelectedLora, ModelSelectedGGUF, ModelSelectedGGML, ModelSelectedMultimodalPlain, ModelSelectedDiffusionPlain, ModelSelectedSpeech, ModelSelectedTranscription, ModelSelectedDiarization, ModelSelectedVoiceActivity, ModelSelectedLanguageId, ModelSelectedEmbedding]`.


## `ModelSelectedDiarization`

Select a speaker diarization model (Nemotron-3 Diarization, or a Streaming Sortformer `.nemo`)

| Field | Type | Default |
| --- | --- | --- |
| `dtype` | `ModelDType \| None` | `ModelDType.AUTO` |
| `model_id` | `str` | required |


## `ModelSelectedDiffusionPlain`

Select a diffusion model, without quantization or adapters

| Field | Type | Default |
| --- | --- | --- |
| `arch` | `DiffusionLoaderType` | required |
| `dtype` | `ModelDType \| None` | `ModelDType.AUTO` |
| `model_id` | `str` | required |


## `ModelSelectedEmbedding`

Select an embedding model, without quantization or adapters

| Field | Type | Default |
| --- | --- | --- |
| `arch` | `EmbeddingLoaderType \| None` | optional |
| `calibration_file` | `str \| None` | optional |
| `dtype` | `ModelDType \| None` | `ModelDType.AUTO` |
| `from_uqff` | `str \| None` | optional |
| `hf_cache_path` | `str \| None` | optional |
| `imatrix` | `str \| None` | optional |
| `model_id` | `str` | required |
| `quant` | `str \| None` | optional |
| `tokenizer_json` | `str \| None` | optional |
| `topology` | `str \| None` | optional |
| `write_uqff` | `UqffWriteSpec \| None` | optional |


## `ModelSelectedGGML`

Select a GGML model.

| Field | Type | Default |
| --- | --- | --- |
| `dtype` | `ModelDType \| None` | `ModelDType.AUTO` |
| `gqa` | `int` | required |
| `max_batch_size` | `int \| None` | `1` |
| `max_seq_len` | `int \| None` | `4096` |
| `quantized_filename` | `str` | required |
| `quantized_model_id` | `str` | required |
| `tok_model_id` | `str` | required |
| `tokenizer_json` | `str \| None` | optional |
| `topology` | `str \| None` | optional |


## `ModelSelectedGGUF`

Select a GGUF model.

| Field | Type | Default |
| --- | --- | --- |
| `calibration_file` | `str \| None` | optional |
| `dtype` | `ModelDType \| None` | `ModelDType.AUTO` |
| `hf_cache_path` | `str \| None` | optional |
| `imatrix` | `str \| None` | optional |
| `lora_adapters` | `list[LoraAdapterSpec] \| None` | optional |
| `lora_runtime_config` | `LoraRuntimeConfig \| None` | optional |
| `matformer_config_path` | `str \| None` | optional |
| `matformer_slice_name` | `str \| None` | optional |
| `max_batch_size` | `int \| None` | `1` |
| `max_edge` | `int \| None` | optional |
| `max_image_length` | `int \| None` | optional |
| `max_num_images` | `int \| None` | optional |
| `max_seq_len` | `int \| None` | `4096` |
| `measure` | `MeasureConfig \| None` | optional |
| `mmproj_filename` | `str \| None` | optional |
| `mmproj_selection` | `MmprojSelection \| None` | optional |
| `organization` | `IsqOrganization \| None` | optional |
| `quant` | `str \| None` | optional |
| `quantized_filename` | `str \| None` | optional |
| `quantized_model_id` | `str` | required |
| `tok_model_id` | `str \| None` | optional |
| `tokenizer_json` | `str \| None` | optional |
| `topology` | `str \| None` | optional |
| `write_uqff` | `UqffWriteSpec \| None` | optional |


## `ModelSelectedLanguageId`

Select a spoken language identifier: a SpeechBrain ECAPA-TDNN classifier (VoxLingua107), a directory or HF repo

| Field | Type |
| --- | --- |
| `model_id` | `str` |


## `ModelSelectedLora`

Select a LoRA architecture

| Field | Type | Default |
| --- | --- | --- |
| `adapters` | `list[LoraAdapterSpec] \| None` | optional |
| `arch` | `NormalLoaderType \| None` | optional |
| `calibration_file` | `str \| None` | optional |
| `dtype` | `ModelDType \| None` | `ModelDType.AUTO` |
| `from_uqff` | `str \| None` | optional |
| `hf_cache_path` | `str \| None` | optional |
| `imatrix` | `str \| None` | optional |
| `matformer_config_path` | `str \| None` | optional |
| `matformer_slice_name` | `str \| None` | optional |
| `max_batch_size` | `int \| None` | `1` |
| `max_edge` | `int \| None` | optional |
| `max_image_length` | `int \| None` | optional |
| `max_num_images` | `int \| None` | optional |
| `max_seq_len` | `int \| None` | `4096` |
| `mmproj_selection` | `MmprojSelection \| None` | optional |
| `model_id` | `str` | required |
| `organization` | `IsqOrganization \| None` | optional |
| `quant` | `str \| None` | optional |
| `runtime_config` | `LoraRuntimeConfig \| None` | optional |
| `tokenizer_json` | `str \| None` | optional |
| `topology` | `str \| None` | optional |
| `write_uqff` | `UqffWriteSpec \| None` | optional |


## `ModelSelectedMultimodalPlain`

Select a multimodal plain model, without quantization or adapters

| Field | Type | Default |
| --- | --- | --- |
| `arch` | `MultimodalLoaderType \| None` | optional |
| `calibration_file` | `str \| None` | optional |
| `dtype` | `ModelDType \| None` | `ModelDType.AUTO` |
| `from_uqff` | `str \| None` | optional |
| `hf_cache_path` | `str \| None` | optional |
| `imatrix` | `str \| None` | optional |
| `matformer_config_path` | `str \| None` | optional |
| `matformer_slice_name` | `str \| None` | optional |
| `max_batch_size` | `int \| None` | `1` |
| `max_edge` | `int \| None` | optional |
| `max_image_length` | `int \| None` | `1024` |
| `max_num_images` | `int \| None` | `1` |
| `max_seq_len` | `int \| None` | `4096` |
| `model_id` | `str` | required |
| `organization` | `IsqOrganization \| None` | optional |
| `quant` | `str \| None` | optional |
| `tokenizer_json` | `str \| None` | optional |
| `topology` | `str \| None` | optional |
| `write_uqff` | `UqffWriteSpec \| None` | optional |


## `ModelSelectedPlain`

Select a plain model, without quantization or adapters

| Field | Type | Default |
| --- | --- | --- |
| `arch` | `NormalLoaderType \| None` | optional |
| `calibration_file` | `str \| None` | optional |
| `dtype` | `ModelDType \| None` | `ModelDType.AUTO` |
| `exl3_out` | `Exl3WriteConfig \| None` | optional |
| `from_uqff` | `str \| None` | optional |
| `hf_cache_path` | `str \| None` | optional |
| `imatrix` | `str \| None` | optional |
| `matformer_config_path` | `str \| None` | optional |
| `matformer_slice_name` | `str \| None` | optional |
| `max_batch_size` | `int \| None` | `1` |
| `max_seq_len` | `int \| None` | `4096` |
| `measure` | `MeasureConfig \| None` | optional |
| `model_id` | `str` | required |
| `organization` | `IsqOrganization \| None` | optional |
| `quant` | `str \| None` | optional |
| `tokenizer_json` | `str \| None` | optional |
| `topology` | `str \| None` | optional |
| `write_uqff` | `UqffWriteSpec \| None` | optional |


## `ModelSelectedRun`

Select a model for running via auto loader

| Field | Type | Default |
| --- | --- | --- |
| `calibration_file` | `str \| None` | optional |
| `dtype` | `ModelDType \| None` | `ModelDType.AUTO` |
| `exl3_out` | `Exl3WriteConfig \| None` | optional |
| `from_uqff` | `str \| None` | optional |
| `hf_cache_path` | `str \| None` | optional |
| `imatrix` | `str \| None` | optional |
| `matformer_config_path` | `str \| None` | optional |
| `matformer_slice_name` | `str \| None` | optional |
| `max_batch_size` | `int \| None` | `1` |
| `max_edge` | `int \| None` | optional |
| `max_image_length` | `int \| None` | optional |
| `max_num_images` | `int \| None` | optional |
| `max_seq_len` | `int \| None` | `4096` |
| `measure` | `MeasureConfig \| None` | optional |
| `model_id` | `str` | required |
| `organization` | `IsqOrganization \| None` | optional |
| `quant` | `str \| None` | optional |
| `tokenizer_json` | `str \| None` | optional |
| `topology` | `str \| None` | optional |
| `write_uqff` | `UqffWriteSpec \| None` | optional |


## `ModelSelectedSpeech`

| Field | Type | Default |
| --- | --- | --- |
| `arch` | `SpeechLoaderType \| None` | optional |
| `dac_model_id` | `str \| None` | optional |
| `dtype` | `ModelDType \| None` | `ModelDType.AUTO` |
| `generation` | `SpeechGenerationSpec \| None` | optional |
| `model_id` | `str` | required |


## `ModelSelectedTranscription`

Select a speech recognition model

| Field | Type | Default |
| --- | --- | --- |
| `arch` | `TranscriptionLoaderType \| None` | optional |
| `dtype` | `ModelDType \| None` | `ModelDType.AUTO` |
| `model_id` | `str` | required |
| `vad_model_id` | `str \| None` | optional |


## `ModelSelectedVoiceActivity`

Select a voice activity detection model: a Silero VAD GGUF file, a directory or HF repo holding one

| Field | Type |
| --- | --- |
| `model_id` | `str` |


## `ModelSpec`

One of several models an engine serves; unset settings fall back to `runtime`'s.

| Field | Type | Default |
| --- | --- | --- |
| `chat_template` | `str \| None` | optional |
| `control_vectors` | `ControlVectors \| None` | optional |
| `device_layers` | `list[str] \| None` | optional |
| `encoder_cache_memory_bytes` | `int \| None` | optional |
| `hf_config_overrides` | `dict[str, Any] \| None` | optional |
| `hf_revision` | `str \| None` | optional |
| `isq` | `str \| None` | optional |
| `jinja_explicit` | `str \| None` | optional |
| `lazy` | `bool \| None` | optional |
| `max_model_len` | `int \| None` | optional |
| `max_seqs` | `int \| None` | optional |
| `model` | `ModelSelected` | required |
| `model_id` | `str \| None` | optional |
| `mtp` | `MtpSpec \| None` | optional |
| `paged_cache_layers` | `PagedCacheLayers \| None` | optional |
| `paged_cache_type` | `PagedCacheType \| None` | optional |
| `paged_context_len` | `int \| None` | optional |
| `paged_kv_on_host` | `bool \| None` | optional |
| `pinned` | `bool \| None` | optional |
| `recipe_vision` | `bool \| None` | optional |
| `residual_activations` | `bool \| None` | optional |


## `ModelSpeculativeStats`

| Field | Type |
| --- | --- |
| `accepted_per_position` | `list[int]` |
| `draft_tokens_accepted` | `int` |
| `draft_tokens_proposed` | `int` |
| `drafts` | `int` |
| `drafts_per_width` | `list[int]` |
| `model_id` | `str` |


## `MtpDraftSampling`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `MtpDraftSampling.AUTO` | `'auto'` |
| `MtpDraftSampling.GREEDY` | `'greedy'` |
| `MtpDraftSampling.PROBABILISTIC` | `'probabilistic'` |


## `MtpSpec`

MTP speculative decoding, drafting with an assistant model or the head built into the checkpoint.

| Field | Type | Default |
| --- | --- | --- |
| `auto_depth` | `bool \| None` | optional |
| `checkpoint` | `str \| None` | optional |
| `draft_head_probes` | `int \| None` | optional |
| `draft_isq` | `str \| None` | optional |
| `draft_sampling` | `MtpDraftSampling \| None` | optional |
| `draft_tree` | `bool \| None` | optional |
| `greedy_tolerance` | `float \| None` | optional |
| `model` | `str \| None` | optional |
| `n_predict` | `int \| None` | optional |


## `MultimodalLoaderType`

The architecture to load the multimodal model as.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `MultimodalLoaderType.PHI3V` | `'phi3v'` |
| `MultimodalLoaderType.IDEFICS2` | `'idefics2'` |
| `MultimodalLoaderType.INTERNVL` | `'internvl'` |
| `MultimodalLoaderType.LLAVA_NEXT` | `'llava_next'` |
| `MultimodalLoaderType.LLAVA` | `'llava'` |
| `MultimodalLoaderType.BAILING_MOE_V3_VL` | `'bailing_moe_v3_vl'` |
| `MultimodalLoaderType.DEEPSEEK_OCR` | `'deepseek_ocr'` |
| `MultimodalLoaderType.GRANITE4_VISION` | `'granite4_vision'` |
| `MultimodalLoaderType.NEMOTRON_TRANSCRIBE` | `'nemotron_transcribe'` |
| `MultimodalLoaderType.NEMOTRON_OMNI` | `'nemotron_omni'` |
| `MultimodalLoaderType.GRANITE_SPEECH` | `'granite_speech'` |
| `MultimodalLoaderType.LFM2VL` | `'lfm2vl'` |
| `MultimodalLoaderType.LFM3_VL` | `'lfm3_vl'` |
| `MultimodalLoaderType.LFM3_AUDIO` | `'lfm3_audio'` |
| `MultimodalLoaderType.LFM3_OMNI` | `'lfm3_omni'` |
| `MultimodalLoaderType.LFM2_AUDIO` | `'lfm2_audio'` |
| `MultimodalLoaderType.DEEPSEEK_V4_VL` | `'deepseek_v4_vl'` |
| `MultimodalLoaderType.KIMI_K3_VL` | `'kimi_k3_vl'` |
| `MultimodalLoaderType.INKLING2_VL` | `'inkling2_vl'` |
| `MultimodalLoaderType.VLLAMA` | `'vllama'` |
| `MultimodalLoaderType.DOTS_OCR` | `'dots_ocr'` |
| `MultimodalLoaderType.QWEN2VL` | `'qwen2vl'` |
| `MultimodalLoaderType.IDEFICS3` | `'idefics3'` |
| `MultimodalLoaderType.MINICPMO` | `'minicpmo'` |
| `MultimodalLoaderType.MINICPM_V` | `'minicpm_v'` |
| `MultimodalLoaderType.LIGHTON_OCR` | `'lighton_ocr'` |
| `MultimodalLoaderType.MAGE_VL` | `'mage_vl'` |
| `MultimodalLoaderType.JANUS_PRO` | `'janus_pro'` |
| `MultimodalLoaderType.SARASHINA2_VISION` | `'sarashina2_vision'` |
| `MultimodalLoaderType.YOUTU_VL` | `'youtu_vl'` |
| `MultimodalLoaderType.COGVLM` | `'cogvlm'` |
| `MultimodalLoaderType.SENSENOVA_U1` | `'sensenova_u1'` |
| `MultimodalLoaderType.PHI4MM` | `'phi4mm'` |
| `MultimodalLoaderType.PHI4_VISION` | `'phi4_vision'` |
| `MultimodalLoaderType.QWEN2_5VL` | `'qwen2_5vl'` |
| `MultimodalLoaderType.QWEN2_5_OMNI` | `'qwen2_5_omni'` |
| `MultimodalLoaderType.EXAONE4_5` | `'exaone4_5'` |
| `MultimodalLoaderType.GEMMA3` | `'gemma3'` |
| `MultimodalLoaderType.MISTRAL3` | `'mistral3'` |
| `MultimodalLoaderType.MISTRAL4_VL` | `'mistral4_vl'` |
| `MultimodalLoaderType.NEMOCHONK_VL` | `'nemochonk_vl'` |
| `MultimodalLoaderType.LLAMA4` | `'llama4'` |
| `MultimodalLoaderType.GEMMA3N` | `'gemma3n'` |
| `MultimodalLoaderType.QWEN3VL` | `'qwen3vl'` |
| `MultimodalLoaderType.QWEN3VLMOE` | `'qwen3vlmoe'` |
| `MultimodalLoaderType.QWEN3_OMNI_MOE` | `'qwen3_omni_moe'` |
| `MultimodalLoaderType.QWEN3_ASR` | `'qwen3_asr'` |
| `MultimodalLoaderType.QWEN2_AUDIO` | `'qwen2_audio'` |
| `MultimodalLoaderType.AUDIOFLAMINGO3` | `'audioflamingo3'` |
| `MultimodalLoaderType.HIGGS_AUDIO` | `'higgs_audio'` |
| `MultimodalLoaderType.FISH_REALTIME` | `'fish_realtime'` |
| `MultimodalLoaderType.VIBEVOICE_ASR` | `'vibevoice_asr'` |
| `MultimodalLoaderType.QWEN3_5` | `'qwen3_5'` |
| `MultimodalLoaderType.QWEN3_5MOE` | `'qwen3_5moe'` |
| `MultimodalLoaderType.QWEN4EXP` | `'qwen4exp'` |
| `MultimodalLoaderType.VOXTRAL` | `'voxtral'` |
| `MultimodalLoaderType.VOXTRAL_CHAT` | `'voxtral-chat'` |
| `MultimodalLoaderType.MERALION2` | `'meralion2'` |
| `MultimodalLoaderType.ULTRAVOX` | `'ultravox'` |
| `MultimodalLoaderType.GLM_ASR` | `'glm_asr'` |
| `MultimodalLoaderType.GEMMA4` | `'gemma4'` |
| `MultimodalLoaderType.MUSE_GLIMMER` | `'muse_glimmer'` |
| `MultimodalLoaderType.MUSE_SPARK` | `'muse_spark'` |
| `MultimodalLoaderType.DIFFUSIONGEMMA` | `'diffusiongemma'` |
| `MultimodalLoaderType.PADDLEOCR_VL` | `'paddleocr_vl'` |
| `MultimodalLoaderType.KIMI_VL` | `'kimi_vl'` |
| `MultimodalLoaderType.KIMI_K25` | `'kimi_k25'` |
| `MultimodalLoaderType.GLM4V` | `'glm4v'` |
| `MultimodalLoaderType.GLM4V_MOE` | `'glm4v_moe'` |
| `MultimodalLoaderType.GLM5V` | `'glm5v'` |
| `MultimodalLoaderType.GLM5_NEXT_VL` | `'glm5_next_vl'` |
| `MultimodalLoaderType.COHERE2_VISION` | `'cohere2_vision'` |
| `MultimodalLoaderType.STEP3P7` | `'step3p7'` |
| `MultimodalLoaderType.STEP3VL` | `'step3vl'` |
| `MultimodalLoaderType.DOTS3_NOTE_MM` | `'dots3_note_mm'` |
| `MultimodalLoaderType.MIMO_V2_MM` | `'mimo_v2_mm'` |
| `MultimodalLoaderType.HUNYUAN_VL` | `'hunyuan_vl'` |
| `MultimodalLoaderType.HY_V4_FLASH_VL` | `'hy_v4_flash_vl'` |
| `MultimodalLoaderType.MINIMAX_M3_VL` | `'minimax_m3_vl'` |


## `NetworkMode`

Network access permitted to sandboxed processes.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `NetworkMode.NONE` | `'none'` |
| `NetworkMode.LOOPBACK` | `'loopback'` |
| `NetworkMode.FULL` | `'full'` |


## `NormalLoaderType`

The architecture to load the normal model as.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `NormalLoaderType.MISTRAL` | `'mistral'` |
| `NormalLoaderType.GEMMA` | `'gemma'` |
| `NormalLoaderType.MIXTRAL` | `'mixtral'` |
| `NormalLoaderType.LLAMA` | `'llama'` |
| `NormalLoaderType.PHI2` | `'phi2'` |
| `NormalLoaderType.PHI3` | `'phi3'` |
| `NormalLoaderType.QWEN` | `'qwen'` |
| `NormalLoaderType.QWEN2` | `'qwen2'` |
| `NormalLoaderType.QWEN2MOE` | `'qwen2moe'` |
| `NormalLoaderType.GEMMA2` | `'gemma2'` |
| `NormalLoaderType.STARCODER2` | `'starcoder2'` |
| `NormalLoaderType.PHI3_5MOE` | `'phi3.5moe'` |
| `NormalLoaderType.BAILING_MOE_V3` | `'bailing_moe_v3'` |
| `NormalLoaderType.DOTS3_NOTE` | `'dots3_note'` |
| `NormalLoaderType.DEEPSEEKV2` | `'deepseekv2'` |
| `NormalLoaderType.MISTRAL4` | `'mistral4'` |
| `NormalLoaderType.MISTRAL_LARGE4` | `'mistral_large4'` |
| `NormalLoaderType.NEMOCHONK` | `'nemochonk'` |
| `NormalLoaderType.DEEPSEEKV3` | `'deepseekv3'` |
| `NormalLoaderType.DEEPSEEKV32` | `'deepseekv32'` |
| `NormalLoaderType.DEEPSEEKV4` | `'deepseekv4'` |
| `NormalLoaderType.QWEN3` | `'qwen3'` |
| `NormalLoaderType.GLM4` | `'glm4'` |
| `NormalLoaderType.GLM4MOELITE` | `'glm4moelite'` |
| `NormalLoaderType.GLM4MOE` | `'glm4moe'` |
| `NormalLoaderType.GLM_MOE_DSA` | `'glm_moe_dsa'` |
| `NormalLoaderType.GLM_LOOP` | `'glm_loop'` |
| `NormalLoaderType.GLM5_NEXT` | `'glm5_next'` |
| `NormalLoaderType.DOTS1` | `'dots1'` |
| `NormalLoaderType.QWEN3MOE` | `'qwen3moe'` |
| `NormalLoaderType.SMOLLM3` | `'smollm3'` |
| `NormalLoaderType.GRANITEMOEHYBRID` | `'granitemoehybrid'` |
| `NormalLoaderType.GRANITE` | `'granite'` |
| `NormalLoaderType.GRANITEMOE` | `'granitemoe'` |
| `NormalLoaderType.GRANITEMOESHARED` | `'granitemoeshared'` |
| `NormalLoaderType.GRANITE_SWA` | `'granite_swa'` |
| `NormalLoaderType.GRANITEMOE_SWA` | `'granitemoe_swa'` |
| `NormalLoaderType.GPT_OSS` | `'gpt_oss'` |
| `NormalLoaderType.FALCON_H1` | `'falcon_h1'` |
| `NormalLoaderType.JAMBA` | `'jamba'` |
| `NormalLoaderType.RWKV6` | `'rwkv6'` |
| `NormalLoaderType.RWKV7` | `'rwkv7'` |
| `NormalLoaderType.ARWKV` | `'arwkv'` |
| `NormalLoaderType.KIMI_LINEAR` | `'kimi_linear'` |
| `NormalLoaderType.KIMI_K3` | `'kimi_k3'` |
| `NormalLoaderType.QRWKV6` | `'qrwkv6'` |
| `NormalLoaderType.MAMBA` | `'mamba'` |
| `NormalLoaderType.FALCON_MAMBA` | `'falcon_mamba'` |
| `NormalLoaderType.MAMBA2` | `'mamba2'` |
| `NormalLoaderType.NEMOTRON_H` | `'nemotron_h'` |
| `NormalLoaderType.NEMOTRON_H_PUZZLE` | `'nemotron_h_puzzle'` |
| `NormalLoaderType.HUNYUANV1DENSE` | `'hunyuanv1dense'` |
| `NormalLoaderType.HUNYUANV1MOE` | `'hunyuanv1moe'` |
| `NormalLoaderType.HY_V3` | `'hy_v3'` |
| `NormalLoaderType.HY_V4` | `'hy_v4'` |
| `NormalLoaderType.HY_V4_FLASH` | `'hy_v4_flash'` |
| `NormalLoaderType.XING4_0` | `'xing4_0'` |
| `NormalLoaderType.RAON1` | `'raon1'` |
| `NormalLoaderType.QWEN3NEXT` | `'qwen3next'` |
| `NormalLoaderType.QWEN3_5` | `'qwen3_5'` |
| `NormalLoaderType.QWEN3_5MOE` | `'qwen3_5moe'` |
| `NormalLoaderType.QWEN4EXP` | `'qwen4exp'` |
| `NormalLoaderType.CLOVER_MOE` | `'clover_moe'` |
| `NormalLoaderType.OLMO` | `'olmo'` |
| `NormalLoaderType.OLMO2` | `'olmo2'` |
| `NormalLoaderType.OLMO3` | `'olmo3'` |
| `NormalLoaderType.ERGO` | `'ergo'` |
| `NormalLoaderType.ERNIE4_5` | `'ernie4.5'` |
| `NormalLoaderType.ERNIE4_5MOE` | `'ernie4.5moe'` |
| `NormalLoaderType.OLMOE` | `'olmoe'` |
| `NormalLoaderType.LFM2` | `'lfm2'` |
| `NormalLoaderType.LFM3` | `'lfm3'` |
| `NormalLoaderType.LFM2_MOE` | `'lfm2_moe'` |
| `NormalLoaderType.INKLING2_LOOP` | `'inkling2_loop'` |
| `NormalLoaderType.EXAONE` | `'exaone'` |
| `NormalLoaderType.EXAONE_MOE` | `'exaone_moe'` |
| `NormalLoaderType.EXAONE4` | `'exaone4'` |
| `NormalLoaderType.MINIMAX_01` | `'minimax_01'` |
| `NormalLoaderType.MINIMAX_M2` | `'minimax_m2'` |
| `NormalLoaderType.MINIMAX_M3` | `'minimax_m3'` |
| `NormalLoaderType.COHERE` | `'cohere'` |
| `NormalLoaderType.COHERE2` | `'cohere2'` |
| `NormalLoaderType.COHERE2_MOE` | `'cohere2_moe'` |
| `NormalLoaderType.SEED_OSS` | `'seed_oss'` |
| `NormalLoaderType.BAILING_MOE` | `'bailing_moe'` |
| `NormalLoaderType.BAILING_MOE_V2` | `'bailing_moe_v2'` |
| `NormalLoaderType.SARVAM_MOE` | `'sarvam_moe'` |
| `NormalLoaderType.SARVAM_MLA` | `'sarvam_mla'` |
| `NormalLoaderType.STEP3P5` | `'step3p5'` |
| `NormalLoaderType.MIMO_V2` | `'mimo_v2'` |
| `NormalLoaderType.INTERNLM2` | `'internlm2'` |
| `NormalLoaderType.INTERNLM3` | `'internlm3'` |
| `NormalLoaderType.LLADA` | `'llada'` |
| `NormalLoaderType.CHAMELEON` | `'chameleon'` |
| `NormalLoaderType.ARCEE` | `'arcee'` |
| `NormalLoaderType.APERTUS` | `'apertus'` |
| `NormalLoaderType.NANBEIGE` | `'nanbeige'` |
| `NormalLoaderType.JAIS2` | `'jais2'` |
| `NormalLoaderType.AFMOE` | `'afmoe'` |
| `NormalLoaderType.SPARK2_5` | `'spark2_5'` |
| `NormalLoaderType.SMALLTHINKER` | `'smallthinker'` |
| `NormalLoaderType.GROVEMOE` | `'grovemoe'` |
| `NormalLoaderType.GPT2` | `'gpt2'` |
| `NormalLoaderType.BLOOM` | `'bloom'` |
| `NormalLoaderType.MPT` | `'mpt'` |
| `NormalLoaderType.REFACT` | `'refact'` |
| `NormalLoaderType.FALCON` | `'falcon'` |
| `NormalLoaderType.GPT_BIGCODE` | `'gpt_bigcode'` |
| `NormalLoaderType.STABLELM` | `'stablelm'` |
| `NormalLoaderType.XVERSE` | `'xverse'` |
| `NormalLoaderType.ORION` | `'orion'` |
| `NormalLoaderType.GROK` | `'grok'` |
| `NormalLoaderType.NEMOTRON` | `'nemotron'` |
| `NormalLoaderType.DBRX` | `'dbrx'` |
| `NormalLoaderType.ARCTIC` | `'arctic'` |
| `NormalLoaderType.TALKIE` | `'talkie'` |
| `NormalLoaderType.OPENELM` | `'openelm'` |
| `NormalLoaderType.DECI` | `'deci'` |
| `NormalLoaderType.PLM` | `'plm'` |
| `NormalLoaderType.HRM_TEXT` | `'hrm-text'` |
| `NormalLoaderType.MAINCODER` | `'maincoder'` |
| `NormalLoaderType.MAION_CODER` | `'maion_coder'` |
| `NormalLoaderType.CHATGLM` | `'chatglm'` |
| `NormalLoaderType.BAICHUAN` | `'baichuan'` |
| `NormalLoaderType.GPT_NEOX` | `'gpt_neox'` |
| `NormalLoaderType.FLINT` | `'flint'` |
| `NormalLoaderType.MELLUM` | `'mellum'` |
| `NormalLoaderType.AION` | `'aion'` |
| `NormalLoaderType.DOMYN_EDGE` | `'domyn_edge'` |
| `NormalLoaderType.MINICPM5_MOE` | `'minicpm5_moe'` |
| `NormalLoaderType.RICURSIVE` | `'ricursive'` |
| `NormalLoaderType.METIS16` | `'metis16'` |
| `NormalLoaderType.LIMITE` | `'limite'` |
| `NormalLoaderType.QUARK` | `'quark'` |
| `NormalLoaderType.ZAYA1` | `'zaya1'` |
| `NormalLoaderType.K2_HORIZON` | `'k2_horizon'` |
| `NormalLoaderType.PLAMO` | `'plamo'` |
| `NormalLoaderType.PLAMO2` | `'plamo2'` |
| `NormalLoaderType.PLAMO3` | `'plamo3'` |
| `NormalLoaderType.JAIS` | `'jais'` |
| `NormalLoaderType.BEAM` | `'beam'` |
| `NormalLoaderType.MAPLE` | `'maple'` |
| `NormalLoaderType.BITNET` | `'bitnet'` |
| `NormalLoaderType.DREAM` | `'dream'` |
| `NormalLoaderType.LLADA_MOE` | `'llada_moe'` |
| `NormalLoaderType.RND1` | `'rnd1'` |
| `NormalLoaderType.MINICPM` | `'minicpm'` |
| `NormalLoaderType.MINICPM3` | `'minicpm3'` |
| `NormalLoaderType.T5` | `'t5'` |


## `PagedCacheSpec`

How much the paged-attention KV cache holds; at most one of `context_len`, `memory_mb` and `memory_fraction`.

| Field | Type | Default |
| --- | --- | --- |
| `block_size` | `int \| None` | optional |
| `cache_layers` | `PagedCacheLayers \| None` | optional |
| `cache_type` | `PagedCacheType \| None` | optional |
| `context_len` | `int \| None` | optional |
| `kv_on_host` | `bool \| None` | optional |
| `memory_fraction` | `float \| None` | optional |
| `memory_mb` | `int \| None` | optional |


## `RuntimeSpec`

| Field | Type | Default |
| --- | --- | --- |
| `chat_template` | `str \| None` | optional |
| `control_vectors` | `ControlVectors \| None` | optional |
| `decode_latency_target_ms` | `int \| None` | optional |
| `device` | `str \| None` | optional |
| `device_layers` | `list[str] \| None` | optional |
| `disable_eos_stop` | `bool \| None` | optional |
| `embeddings_on_host` | `bool \| None` | optional |
| `encoder_cache_memory_bytes` | `int \| None` | optional |
| `hf_config_overrides` | `dict[str, Any] \| None` | optional |
| `hf_revision` | `str \| None` | optional |
| `isq` | `str \| None` | optional |
| `jinja_explicit` | `str \| None` | optional |
| `load_recipes` | `bool \| None` | optional |
| `log` | `str \| None` | optional |
| `max_decode_steps_before_prefill` | `int \| None` | optional |
| `max_model_len` | `int \| None` | optional |
| `max_num_batched_tokens` | `int \| None` | optional |
| `max_prefill_chunk_tokens` | `int \| None` | optional |
| `max_seqs` | `int \| None` | optional |
| `moe_expert_cache` | `int \| None` | optional |
| `mtp` | `MtpSpec \| None` | optional |
| `no_kv_cache` | `bool \| None` | optional |
| `paged_attn` | `bool \| None` | optional |
| `paged_cache` | `PagedCacheSpec \| None` | optional |
| `prefix_cache_checkpoint_tokens` | `int \| None` | optional |
| `prefix_cache_dir` | `str \| None` | optional |
| `prefix_cache_disk_gib` | `int \| None` | optional |
| `prefix_cache_disk_ttl_mins` | `int \| None` | optional |
| `prefix_cache_n` | `int \| None` | optional |
| `prefix_cache_ram_gib` | `int \| None` | optional |
| `recipe_dir` | `str \| None` | optional |
| `recipe_vision` | `bool \| None` | optional |
| `residual_activations` | `bool \| None` | optional |
| `seed` | `int \| None` | optional |
| `throughput_logging` | `bool \| None` | optional |
| `token_source` | `str \| None` | optional |


## `SandboxLimits`

Limits that replace a sandbox profile's; unset ones keep the profile's.

| Field | Type | Default |
| --- | --- | --- |
| `max_cpu_secs` | `int \| None` | optional |
| `max_memory_mb` | `int \| None` | optional |
| `max_procs` | `int \| None` | optional |
| `network` | `NetworkMode \| None` | optional |


## `SandboxMode`

Whether tools that run model-written code are sandboxed.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `SandboxMode.AUTO` | `'auto'` |
| `SandboxMode.ON` | `'on'` |
| `SandboxMode.OFF` | `'off'` |


## `SandboxPolicy`

Policy applied to a sandboxed process.

| Field | Type | Default |
| --- | --- | --- |
| `extra_env` | `list[str] \| None` | optional |
| `extra_fs_read` | `list[str] \| None` | optional |
| `extra_fs_write` | `list[str] \| None` | optional |
| `max_cpu_secs` | `int \| None` | `600` |
| `max_file_sz_mb` | `int \| None` | `256` |
| `max_memory_mb` | `int \| None` | `2048` |
| `max_open_fds` | `int \| None` | `1024` |
| `max_procs` | `int \| None` | `64` |
| `network` | `NetworkMode \| None` | `NetworkMode.LOOPBACK` |
| `strict` | `bool \| None` | `False` |


## `SandboxProfile`

The starting policy for sandboxed tools: `restricted` or `developer` (toolchain paths, full network by default).

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `SandboxProfile.RESTRICTED` | `'restricted'` |
| `SandboxProfile.DEVELOPER` | `'developer'` |


## `SearchEmbeddingModel`

Embedding model used for ranking web search results internally.

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `SearchEmbeddingModel.EMBEDDING_GEMMA` | `'embedding_gemma'` |


## `SearchSpec`

| Field | Type | Default |
| --- | --- | --- |
| `embedding_model` | `SearchEmbeddingModel \| None` | optional |


## `ShellConfig`

Shell execution config.

| Field | Type | Default |
| --- | --- | --- |
| `permission` | `AgentPermission \| None` | optional |
| `sandbox_policy` | `SandboxPolicy \| None` | optional |
| `shell_path` | `str \| None` | optional |
| `timeout_secs` | `int \| None` | optional |
| `working_directory` | `str \| None` | optional |


## `SkillsSpec`

Where uploaded skills are kept; requests reference them from the shell tool.

| Field | Type | Default |
| --- | --- | --- |
| `root` | `str \| None` | optional |


## `SpeechLoaderType`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `SpeechLoaderType.DIA` | `'dia'` |
| `SpeechLoaderType.KOKORO` | `'kokoro'` |
| `SpeechLoaderType.QWEN3_TTS` | `'qwen3_tts'` |
| `SpeechLoaderType.POCKET_TTS` | `'pocket_tts'` |
| `SpeechLoaderType.OMNIVOICE` | `'omnivoice'` |
| `SpeechLoaderType.CHATTERBOX` | `'chatterbox'` |
| `SpeechLoaderType.OUTETTS` | `'outetts'` |
| `SpeechLoaderType.VOXCPM2` | `'voxcpm2'` |
| `SpeechLoaderType.ZONOS3` | `'zonos3'` |
| `SpeechLoaderType.FISH_S2` | `'fish_s2'` |
| `SpeechLoaderType.DRAMA3` | `'drama3'` |
| `SpeechLoaderType.YUE2` | `'yue2'` |
| `SpeechLoaderType.MINIMAX_MUSIC3` | `'minimax_music3'` |
| `SpeechLoaderType.LFM2_AUDIO` | `'lfm2_audio'` |


## `TranscriptionLoaderType`

Members and the names they are sent as; each member is a `str` enum whose `.value` is that name.

| Member | Wire/config name |
| --- | --- |
| `TranscriptionLoaderType.PARAKEET` | `'parakeet'` |
| `TranscriptionLoaderType.WHISPER` | `'whisper'` |
| `TranscriptionLoaderType.COHERE_ASR` | `'cohere_asr'` |
| `TranscriptionLoaderType.COHERE_ASR_V2` | `'cohere_asr_v2'` |
| `TranscriptionLoaderType.VIBEVOICE_STREAMING` | `'vibevoice_streaming'` |
| `TranscriptionLoaderType.HIBIKI` | `'hibiki'` |
| `TranscriptionLoaderType.TINYASR` | `'tinyasr'` |


## `UqffWriteSpec`

One of: `Union[str, UqffWriteSpecConfig]`.


## `UqffWriteSpecConfig`

| Field | Type | Default |
| --- | --- | --- |
| `base_model` | `str \| None` | optional |
| `output` | `str` | required |
| `repo_id` | `str \| None` | optional |
| `types` | `list[str] \| None` | optional |

---

<small>Generated from [`bindings/python/inference_rs`](https://github.com/christopherthompson81/inference.rs/blob/master/bindings/python/inference_rs).</small>

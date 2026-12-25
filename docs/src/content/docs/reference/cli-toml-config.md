---
title: TOML configuration
description: Schema for the config file inference from-config reads, with the CLI flag each key maps to.
---

`inference from-config -f <path>` reads a TOML file. The top-level `command` field selects `serve` or `run`. Every key maps to a CLI flag of the same subcommand; the mapping is listed per table below. For per-flag semantics, see the [generated CLI reference](/reference/cli/).

## Minimal example

```toml
command = "serve"

[server]
host = "0.0.0.0"
port = 1234

[[models]]
model_id = "Qwen/Qwen3-4B"

[models.quantization]
quant = "4"
```

`inference from-config -f this.toml` runs the server.

## Top-level fields

| Field | Type | Applies to | Purpose |
|---|---|---|---|
| `command` | string | both | `"serve"` or `"run"`. |
| `default_model_id` | string | serve | Model id treated as the default. Must match one of the `[[models]]` entries. |
| `thinking` | bool | run | Legacy thinking toggle (alias: `enable_thinking`). If both reasoning controls are omitted, the model's chat template decides whether it thinks. Maps to `--thinking` on `inference run`. |
| `reasoning_effort` | string | run | `off`, `low`, `medium`, `high`, `xhigh`, or `max`; `none` aliases `off`. Omit to leave effort unspecified. Maps to `--reasoning-effort`. |

## `[global]` section

| Field | CLI flag | Default | Purpose |
|---|---|---|---|
| `seed` | `--seed` | not set | Sampling seed. |
| `log` | `-l`, `--log` | not set | Log file for requests/responses. |
| `token_source` | `--token-source` | `cache` | Token source string (`literal:<token>`, `env:<var>`, `path:<file>`, `cache`, `none`). |

`-v`/`--verbose` has no TOML equivalent; use `RUST_LOG` instead.

## `[runtime]` section

| Field | CLI flag | Default | Purpose |
|---|---|---|---|
| `max_seqs` | `--max-seqs` | 4 | Max concurrent sequences per model; a `[[models]]` entry's `max_seqs` overrides it. |
| `max_num_batched_tokens` | `--max-num-batched-tokens` | 4096 | Most tokens one paged-attention scheduler step processes. |
| `max_prefill_chunk_tokens` | `--max-prefill-chunk-tokens` | 512 | CUDA prompt-token quantum used while decode is resident, and for recurrent prefill batching. |
| `max_decode_steps_before_prefill` | `--max-decode-steps-before-prefill` | 8 | Most decode steps before a waiting prefill batch is admitted. |
| `no_embeddings_on_host` | `--no-embeddings-on-host` | false | Keep the token embedding in VRAM; by default an untied one lives in pinned host memory the GPU reads over the bus. |
| `moe_expert_cache` | `--moe-expert-cache` | not set | Keep GGUF MoE experts in host memory and cache this many per layer on the GPU (CUDA); the CPU runs the rest. Unset, the loader chooses. See [MoE expert offload](/guides/perf/moe-expert-offload/). |
| `no_kv_cache` | `--no-kv-cache` | false | Disable KV cache entirely. |
| `prefix_cache_n` | `--prefix-cache-n` | 16 | Prefix caches retained (0 to disable). |
| `prefix_cache_dir` | `--prefix-cache-dir` | not set | Directory that also keeps prefix cache entries on disk, so long sessions survive eviction and restarts. Hybrid models on CUDA with paged attention. |
| `prefix_cache_disk_gib` | `--prefix-cache-disk-gib` | 64 | Most the prefix cache directory may hold, in GiB; the least recently used entries go first. |
| `prefix_cache_ram_gib` | `--prefix-cache-ram-gib` | 8 (at most an eighth of RAM) | Host memory for prefix cache entries, in GiB, in front of `prefix_cache_dir` or on its own; 0 keeps none in memory. |
| `prefix_cache_checkpoint_tokens` | `--prefix-cache-checkpoint-tokens` | 16384 | Tokens between a long prompt's recurrent checkpoints in the host prefix cache, the most a request that diverges early redoes; 0 keeps only the final ones. |
| `prefix_cache_disk_ttl_mins` | `--prefix-cache-disk-ttl-mins` | 60 | Minutes a host prefix cache entry (in memory or on disk) outlives its last use, unless its request names a TTL. |
| `chat_template` | `-c`, `--chat-template` | not set | Custom chat template file (`.json` or `.jinja`), applied to every model. Per-model `chat_template` in `[[models]]` overrides it. |
| `jinja_explicit` | `-j`, `--jinja-explicit` | not set | Explicit Jinja template override. Per-model `jinja_explicit` also exists. |
| `matformer_config_path` | `--matformer-config-path` | not set | MatFormer (nested-submodel) slice config (CSV/JSON). |
| `matformer_slice_name` | `--matformer-slice-name` | not set | MatFormer slice to load. Requires `matformer_config_path`. |
| `mtp` | `--mtp` | false | MTP speculative decoding with the head built into the checkpoint. Conflicts with `mtp_model`. |
| `mtp_model` | `--mtp-model` | not set | [MTP (multi-token prediction)](/guides/perf/speculative-decoding/) assistant model id or path. |
| `mtp_n_predict` | `--mtp-n-predict` | not set | MTP draft tokens proposed per target step; with `mtp_auto_depth`, the most a step drafts. |
| `mtp_auto_depth` | `--mtp-auto-depth` | false | Each step drafts the depth that has paid best so far, from acceptance and measured step time. |
| `mtp_draft_sampling` | `--mtp-draft-sampling` | `auto` | MTP draft policy: `auto`, `greedy`, or `probabilistic`. |
| `mtp_draft_isq` | `--mtp-draft-isq` | not set | Weight type of the MTP assistant model, such as `q4k` or `q8_0`; unset, the model's ISQ (a GGUF's drafter stays BF16). |
| `mcp_config` | `--mcp-config` | not set | [MCP (Model Context Protocol)](/guides/agents/connect-mcp-server/) client configuration JSON for outbound servers. Also reads `MCP_CONFIG_PATH` if unset. |
| `agent` | `--agent` (alias `--agentic`) | false | Shortcut for `enable_search = true` + `enable_code_execution = true` + `enable_shell = true`. |
| `enable_search` | `--enable-search` | false | Enable the built-in web search tool. |
| `search_embedding_model` | `--search-embedding-model` | not set | Search reranker; `embedding-gemma` is the only accepted value. Requires `enable_search` (or `agent`). |
| `enable_code_execution` | `--enable-code-execution` | false | Enable Python code execution. |
| `code_exec_python` | `--code-exec-python` | `python` on Windows, `python3` elsewhere | Python interpreter. Requires `enable_code_execution` (or `agent`). |
| `code_exec_timeout` | `--code-exec-timeout` | 60 | Per-call timeout in seconds. Requires `enable_code_execution` (or `agent`). |
| `code_exec_workdir` | `--code-exec-workdir` | per-session temp dir | Code execution working directory. Requires `enable_code_execution` (or `agent`). |
| `enable_shell` | `--enable-shell` | false | Enable the built-in shell tool for Responses `tools[*].type="shell"`. |
| `shell_path` | `--shell-path` | `/bin/sh` on Unix, `cmd` on Windows | Shell executable. Requires `enable_shell` (or `agent`). |
| `shell_timeout` | `--shell-timeout` | 600 | Per-call shell timeout in seconds. Requires `enable_shell` (or `agent`). |
| `shell_workdir` | `--shell-workdir` | per-session temp dir | Root directory for per-session shell working directories. Requires `enable_shell` (or `agent`). |
| `skills_dir` | `--skills-dir` | system temp dir | Directory for uploaded OpenAI-compatible Skills. Requires `enable_shell` (or `agent`). |
| `agent_permission` | `--agent-permission` | `auto` | `auto`, `ask`, or `deny`: whether model-requested agent actions run automatically, require approval, or are denied. `code_exec_permission` / `--code-exec-permission` are accepted as aliases. |

## `[server]` section (serve only)

| Field | CLI flag | Default | Purpose |
|---|---|---|---|
| `host` | `--host` | `0.0.0.0` | Bind address. |
| `port` | `-p`, `--port` | 1234 | TCP port. |
| `no_ui` | `--no-ui` | false | Disable the built-in web UI (mounted at `/ui` by default). |
| `code_roots` | `--code-root` (repeat) | none | Directories the web UI's Code tab may open projects under, given as absolute paths (a leading `~/` is the home directory); without one the tab offers only its demo. Its agent reads, edits and runs commands on the server's machine, so only admins reach it. |
| `allow_file_listing` | `--allow-file-listing` | false | Let an open server's `GET /v1/files` list every stored file. Its store is shared by every client, so enable it only for trusted ones. A keyed server always lists each owner's own files. |
| `allow_model_management` | `--allow-model-management` | false | Serve `POST /v1/models/add`, `/remove`, `/default` and `/alias`, which change the served models at runtime. Adding a model loads any local path or hub repo the server can reach, so enable it only for trusted clients. Only admins reach them. |
| `model_folders` | `--model-folder` (repeat) | none | Folders of models the [model manager](/reference/http-api/#model-manager) offers admins, beside the Hugging Face cache. |
| `admins` | `--admin` (repeat) | none | Key owners who may load, unload, download and delete models and run the other server-wide operations. Without keys, only clients on the server's own machine may. |
| `api_keys_file` | `--api-keys-file` | not set | File of `name = key` lines (blank lines and `#` comments skipped). Every request but `/health` must then carry a key, and each name is an owner that reaches only what it stored. `INFERENCE_RS_API_KEY` adds one more key, owned by `default`. See [authentication](/reference/http-api/#authentication). |
| `mcp_port` | `--mcp-port` | not set | Also expose the loaded model as an MCP server on this port (JSON-RPC 2.0 at `POST /mcp`). See [serve over MCP](/guides/agents/expose-as-mcp/). |
| `max_tool_rounds` | `--max-tool-rounds` | not set | Default cap on agentic tool loop rounds. Per-request values from the HTTP API override it; the safety cap is 256 when unset. |
| `tool_dispatch_url` | `--tool-dispatch-url` | not set | URL to POST tool calls to for server-side execution. Only configurable server-side, never per-request. |
| `disable_access_log` | `--disable-access-log` | false | Disable info-level HTTP access logs. |
| `access_log_format` | `--access-log-format` | `text` | Access-log format: `text` or `json`. |
| `access_log_health` | `--access-log-health` | false | Include health, metrics, docs, and UI requests in HTTP access logs. |
| `disable_request_id_header` | `--disable-request-id-header` | false | Stop echoing `x-request-id` on responses. |
| `disable_metrics` | `--disable-metrics` | false | Disable Prometheus HTTP metrics and recorder installation. |
| `jobs_dir` | `--jobs-dir` | the cache's `engine-jobs` | Where jobs (world generation, reconstruction) keep their folders. |
| `world_models` | `--world-models` | not set | The world-generation checkpoints for jobs: a folder holding them under their repository names, or a Hugging Face repo laid out the same way, fetched by the first job. See [3D worlds](/guides/models/generate-3d-worlds/). |
| `job_placement` | `--job-placement` | `fastest` | How much a job may unload to run: whatever it needs (`fastest`), only idle models (`when-quiet`), or nothing (`no-eviction`). |
| `job_devices` | `--job-device` (repeat) | every visible device | CUDA device ordinals jobs may run on. |

:::caution
The default `host = "0.0.0.0"` binds on all interfaces, exposing the server to your network. Without `api_keys_file` (or `INFERENCE_RS_API_KEY`) the server is open to anyone who can reach it. Set `host = "127.0.0.1"` for local-only access, or give it keys, and put TLS in front before exposing it.
:::

The MCP *client* configuration (`mcp_config`) lives under `[runtime]`, not `[server]`: it applies to `run` as well as `serve`.

## `[paged_attn]` section

| Field | CLI flag | Default | Purpose |
|---|---|---|---|
| `mode` | `--paged-attn` | `auto` | `auto` (on for CUDA, off for Metal/CPU), `on`, or `off`. |
| `context_len` | `--pa-context-len` | not set | Allocate KV cache for this context length. |
| `memory_mb` | `--pa-memory-mb` | not set | KV cache budget in MB. Conflicts with `context_len`. |
| `memory_fraction` | `--pa-memory-fraction` | not set | KV cache budget as fraction of VRAM (0.0 to 1.0). Conflicts with `context_len` and `memory_mb`. |
| `block_size` | `--pa-block-size` | not set | Tokens per block. |
| `cache_type` | `--pa-cache-type` | `auto` | KV cache storage: `auto`, `none`, `f8e4m3`, `q2`..`q8`, or `qK/qV`; see [paged attention](/guides/perf/paged-attention/). |
| `cache_layers` | `--pa-cache-layers` | not set | Per-layer KV cache storage on top of `cache_type`: `layers=type` items such as `0=q8,20-27=q6`, or `uniform` (the type everywhere, without the model's profile or the general rule). |

## `[sandbox]` section

OS-level isolation for the code-execution subprocess. Mechanics and threat model: [sandbox reference](/reference/sandbox/).

| Field | CLI flag | Default | Purpose |
|---|---|---|---|
| `mode` | `--sandbox` | `auto` | `auto` (on for Linux/macOS, no-op elsewhere), `on` (missing isolation is a hard error), or `off`. |
| `profile` | `--sandbox-profile` | `developer` | `developer` or `restricted`; see the [sandbox reference](/reference/sandbox/). |
| `max_memory_mb` | `--sb-max-memory-mb` | 2048 | Per-session memory cap in MiB. |
| `max_cpu_secs` | `--sb-max-cpu-secs` | 600 | Per-session CPU time cap in seconds. When rlimits apply, this is raised before execution to at least the enabled code or shell timeout. |
| `max_procs` | `--sb-max-procs` | 64 | Per-session process/thread cap. |
| `network` | `--sandbox-network` | profile-dependent | `none`, `loopback`, or `full`. Defaults to `full` for `developer`, `loopback` for `restricted`. |

## `[[models]]` array

Each entry defines one loaded model.

| Field | Type | Required | Purpose |
|---|---|---|---|
| `kind` | enum | no | Defaults to `auto`. Set to `text`, `multimodal`, `diffusion`, `speech`, or `embedding` only to force a loader. |
| `model_id` | string | yes | Hugging Face id or local path. |
| `tokenizer` | path | no | Local tokenizer.json. |
| `arch` | enum | no | Architecture override (text models). |
| `diffusion_arch` | enum | no | With `kind = "diffusion"`: `flux` (default), `flux-offloaded`, `hidream-o1` or `hidream-o1-dev`. |
| `dtype` | enum | no | `auto`, `f16`, `bf16`, `f32`. |
| `hf_overrides` | JSON object | no | Recursively merged Hugging Face config overrides. |
| `max_model_len` | integer | no | Runtime prompt-plus-output context limit. |
| `max_seqs` | integer | no | Concurrent sequences for this model, in place of `[runtime] max_seqs`. |
| `chat_template` | path | no | Chat template override for this model. |
| `jinja_explicit` | path | no | Jinja override for this model. |
| `matformer_config_path` | path | no | MatFormer slice config (CSV/JSON). |
| `matformer_slice_name` | string | no | MatFormer slice to load. |
| `lazy` | bool | no | Register the model without loading it: it loads on its first request, under its `model_id`. |
| `pinned` | bool | no | Never evict this model to make room for another. |

Each `[[models]]` entry can carry nested sections whose field shapes mirror the corresponding CLI flags:

| Section | Purpose |
|---|---|
| `[models.format]` | Weight format selection and overrides (`format`, `quantized_file`, `mmproj`, `tok_model_id`, and GGML `gqa`). |
| `[models.adapter]` | LoRA adapter configuration. |
| `[models.quantization]` | Quantization and artifact selection: `quant` (same as `--quant`), `isq` (explicit ISQ, same as `--isq`), `from_uqff`, `isq_organization`, `imatrix`, `calibration_file`. |
| `[models.device]` | Device placement: `cpu`, `vulkan`, `device_layers`, `topology`, `hf_cache`, `max_seq_len`, `max_batch_size`. The models share one device: `cpu` and `vulkan` must each be consistent across every entry, and not both set. |
| `[models.multimodal]` | Multimodal load-time caps: `max_edge` (resize images to this longest edge, aspect kept), `max_num_images` (per request), `max_image_length` (largest image dimension planned for in device mapping), `encoder_cache_memory_mb` (encoder cache cap in MiB). |

Dynamic LoRA uses structured adapter entries and explicit per-request selection. For `command = "run"`, the top-level `adapter` key selects the initial alias; omit it to run the base model.

```toml
command = "run"
adapter = "code"

[[models]]
model_id = "Qwen/Qwen3-4B"

[models.adapter]
enable_lora = true
lora = [
  { alias = "code", source = "org/code-lora", revision = "refs/pr/7" },
  { alias = "math", source = "./math-adapter" },
]
lora_max_adapters = 16
lora_max_rank = 256
lora_max_bytes = 8589934592
```

`revision` is optional and defaults to `main` for each remote adapter independently of the base model revision. It is ignored for local adapter directories. `enable_lora` is needed only when no adapter is preloaded. `lora_max_adapters`, `lora_max_rank`, and `lora_max_bytes` limit loaded adapters.

The CLI and server use the same dynamic adapter configuration for supported GGUF models:

```toml
command = "serve"

[[models]]
model_id = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"

[models.quantization]
quant = "4"

[models.adapter]
lora = [
  { alias = "philosophy", source = "closestfriend/brie-qwen2.5-0.5b" },
]
```

Multimodal GGUF supports dynamic language-model LoRA. Vision, audio, and projector adapters are not
supported. GGML does not support LoRA.

## Server without preloaded models

A LAN server whose admins load models from the UI, launched the same way each time:

```toml
command = "serve"

[server]
host = "0.0.0.0"
port = 1234
model_folders = ["/srv/models"]
api_keys_file = "/etc/inference-rs/api-keys"
admins = ["alice", "bob"]
```

## Multi-model example

```toml
command = "serve"
default_model_id = "Qwen/Qwen3-4B"

[server]
host = "0.0.0.0"
port = 1234

[runtime]
enable_search = true
search_embedding_model = "embedding-gemma"

[[models]]
model_id = "Qwen/Qwen3-4B"

[models.quantization]
quant = "4"

[[models]]
model_id = "google/gemma-4-E4B-it"

[models.quantization]
quant = "4"
```

When a multimodal GGUF repository contains an unambiguous compatible set, the model ID and
quantization level also select its projector and supporting assets:

```toml
[[models]]
model_id = "unsloth/gemma-4-E4B-it-GGUF"

[models.quantization]
quant = "4"
```

Use the format overrides only when you want an exact artifact or asset source. The filename suffix
still selects GGUF automatically:

```toml
[[models]]
model_id = "unsloth/gemma-4-E4B-it-GGUF"

[models.format]
quantized_file = "gemma-4-E4B-it-Q4_K_M.gguf"
mmproj = "mmproj-BF16.gguf"
tok_model_id = "google/gemma-4-E4B-it"
```

## Validation

Invalid configs abort startup with a message identifying the problem:

- At least one entry in `[[models]]` for `run`. A `serve` config may list none: the server starts empty, and admins load models through the [model manager](/reference/http-api/#model-manager) from `model_folders` and the Hugging Face cache.
- `default_model_id` matches a `model_id` in `[[models]]`.
- `cpu` and `vulkan` are each consistent across all models when set, and not both true.
- `search_embedding_model` requires `enable_search = true` (or `agent = true`).
- `code_exec_python`, `code_exec_timeout`, and `code_exec_workdir` each require `enable_code_execution = true` (or `agent = true`).

## CLI usage notes

Flag interactions that hold on the command line and as TOML keys:

- `quant` (CLI `--quant`, TOML key `quant`) selects a matching GGUF or [UQFF (Universal Quantized File Format)](/reference/uqff-format/) artifact when available. Source checkpoints without a matching UQFF use [ISQ (in-situ quantization)](/reference/quantization-types/). It conflicts with `isq` (`--isq`, the explicit ISQ level) and `from_uqff` (`--from-uqff`). `inference tune` evaluates explicit levels and rejects `quant = "auto"` (`--quant auto`).
- `--calibration-file` conflicts with `--imatrix`.
- Multimodal GGUF repositories select a projector when one compatible candidate can be identified.
  Use `mmproj` (`--mmproj`) to choose explicitly and `tok_model_id` (`--tok-model-id`) to override
  the configuration, tokenizer, and processor source. Dynamic language-model LoRA keeps the
  selected projector. Vision, audio, and projector adapters are unsupported.
- Dynamic `lora` entries require unique, nonempty aliases and sources. GGML does not support LoRA. `[models.adapter]` rejects unknown keys, including the removed `xlora` and `legacy_lora` settings.
- `--matformer-slice-name` requires `--matformer-config-path`.
- `inference run`: `--image`, `--video`, and `--audio` require `-i`/`--input`.
- `inference bench`: `--prompt-len` and `--depth` accept comma-separated values for sweeps.
  - Each `--prompt-len` value produces a prefill measurement at that prompt length.
  - Each `--depth` value produces a decode measurement that prefills `depth` tokens and then generates `--gen-len` tokens.
  - `--depth` must be greater than 0 when `--gen-len` is greater than 0.

## Server behavior notes

- **CORS and body limit.** Not exposed as CLI flags or TOML keys. Defaults: any origin; methods `GET`, `POST`, `PUT`, `DELETE`; allowed headers `Content-Type`, `Authorization`, `x-api-key`, `anthropic-version`, `anthropic-beta`, `x-request-id`; exposed headers `x-request-id`; 50 MB request body limit. Configure programmatically through `InferenceRsServerRouterBuilder` in `inference-server-core`.
- **Authentication.** Set `api_keys_file` (or `INFERENCE_RS_API_KEY`) to require keys; see [authentication](/reference/http-api/#authentication). TLS is not built in: put a reverse proxy (nginx, Caddy, Traefik) in front for it.
- **Logging and metrics.** Access logs are written to normal server stdout/stderr by default, with request ids and route/status/latency metadata. `GET /metrics` exposes Prometheus HTTP metrics by default. See [observability](/guides/deploy/observability/).
- **Payload logging.** `-v` enables debug detail and `-vv` trace-level file/cache internals; `RUST_LOG` module filters (e.g. `RUST_LOG=inference_core=debug,tower_http=info`) override both. `-l <path>` logs all requests and responses to a file.

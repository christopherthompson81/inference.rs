---
title: "inference serve"
description: "Start HTTP/MCP server and (optionally) the UI at /ui"
sidebar:
  order: 2
---

<!-- Generated from clap definitions by inference-cli docgen. Do not edit. -->

Start HTTP/MCP server and (optionally) the UI at /ui

```
inference serve [OPTIONS] [COMMAND]
```

| Option | Default | Description |
|---|---|---|
| `-m, --model-id <MODEL_ID>` |  | Hugging Face model ID or local model directory; optional when `-f` names local files |
| `-t, --tokenizer <TOKENIZER>` |  | Path to local tokenizer.json file |
| `-a, --arch <ARCH>` |  | Model architecture (auto-detected if not specified) |
| `--dtype <DTYPE>` | `auto` | Model data type |
| `--hf-overrides <HF_OVERRIDES>` |  | Recursively merged JSON overrides for the Hugging Face model config |
| `--max-model-len <MAX_MODEL_LEN>` |  | Runtime model context length |
| `--residual-activations <true\|false>` |  | Quantized matmuls also read each int8 activation block's residual [default: the model's choice, on for Gemma 4]. Possible values: `true`, `false`. |
| `--format <FORMAT>` |  | Model format: plain (safetensors), GGUF, or GGML. Auto-detected from `-f` when not specified. Possible values: `plain`, `gguf`, `ggml`. |
| `-f, --quantized-file <QUANTIZED_FILE>` |  | GGUF/GGML filename(s); the suffix selects the format (semicolon-separated for multiple) |
| `--mmproj <MMPROJ>` |  | GGUF projector or a checkpoint's safetensors tower shard; auto-selected when unambiguous (`none` skips it) |
| `--tok-model-id <TOK_MODEL_ID>` |  | Optional model ID overriding configuration, tokenizer, and processor assets for a quantized model |
| `--gqa <GQA>` | `1` | GQA value for GGML models |
| `--enable-lora` | `false` | Enable dynamic LoRA without preloading an adapter. Supports compatible text and multimodal language models, including GGUF. Vision, audio, and projector adapters are unsupported |
| `--lora <ALIAS=SOURCE\|JSON>` |  | Preload a language-model LoRA adapter as ALIAS=SOURCE. Supports compatible text and multimodal language models, including GGUF. Remote adapters use revision main. May be repeated. Vision, audio, and projector adapters are unsupported |
| `--lora-max-adapters <LORA_MAX_ADAPTERS>` | `16` | Maximum loaded LoRA aliases and, independently, resident adapter generations |
| `--lora-max-rank <LORA_MAX_RANK>` | `256` | Maximum rank accepted for a LoRA adapter |
| `--lora-max-bytes <BYTES>` | `8589934592` | Maximum memory used by loaded adapters |
| `--quant <QUANT>` |  | Quantization target. Inference commands select a matching GGUF or UQFF artifact when available. Source checkpoints without a matching UQFF use in-situ quantization. `tune` evaluates the requested level instead of selecting an artifact. Accepts numeric levels (`2`, `3`, `4`, `5`, `6`, `8`) or supported quantization names |
| `--isq <IN_SITU_QUANT>` |  | In-situ quantization target. Accepts numeric levels (`2`, `3`, `4`, `5`, `6`, `8`) or raw quant names (`q4k`, `q8_0`, etc.). Supports compatible GGUF sources |
| `--from-uqff <FROM_UQFF>` |  | UQFF artifact to load. Accepts a filename, numeric quantization level (`2`, `3`, `4`, `5`, `6`, `8`), or quantization type (`q4k`, `afq8`, etc.). Report-declared artifacts and conventional shard names expand to all of their shards. Use semicolons only to list disjoint shards manually |
| `--isq-organization <ISQ_ORGANIZATION>` |  | ISQ organization strategy: default or moqe |
| `--imatrix <IMATRIX>` |  | imatrix file for enhanced quantization |
| `--calibration-file <CALIBRATION_FILE>` |  | Calibration file for imatrix generation |
| `--cpu` | `false` | Force CPU-only execution |
| `--vulkan` | `false` | Run on Vulkan (a `vulkan` build), a discrete GPU where there is one; ops without a Vulkan kernel run on the CPU |
| `-n, --device-layers <DEVICE_LAYERS>` |  | Device layer mapping (format: ORD:NUM;... e.g., "0:10;1:20") Omit for automatic device mapping |
| `--topology <TOPOLOGY>` |  | Topology YAML file for device mapping |
| `--hf-cache <HF_CACHE>` |  | Custom Hugging Face cache directory |
| `--max-seq-len <MAX_SEQ_LEN>` | `4096` | Max sequence length for automatic device mapping |
| `--max-batch-size <MAX_BATCH_SIZE>` | `1` | Max batch size for automatic device mapping |
| `--paged-attn <MODE>` | `auto` | PagedAttention mode - auto: enabled on CUDA, Vulkan, and CPU, disabled on Metal (default) - on: force enable (fails if unsupported) - off: force disable. Possible values: `auto`, `on`, `off`. |
| `--pa-context-len <CONTEXT_LEN>` |  | Allocate KV cache for this context length. If not specified, the cache holds one sequence at the model's full context, fitted to the free memory |
| `--pa-memory-mb <MEMORY_MB>` |  | GPU memory to allocate in MBs (alternative to context-len) |
| `--pa-memory-fraction <MEMORY_FRACTION>` |  | GPU memory utilization fraction 0.0-1.0 (alternative to context-len/memory-mb) |
| `--pa-block-size <BLOCK_SIZE>` |  | Tokens per block (default: 32 on CUDA) |
| `--pa-cache-type <CACHE_TYPE>` | `auto` | KV cache storage: auto (the model's dtype, or q8 to leave GPU room for offloaded MoE experts), none (the model's dtype), f8e4m3, nvfp4 (CPU, CUDA and Vulkan; the format Qwen4 is trained for, a q4 cache's size), q2..q8 (K and V at those bits), or qK/qV such as q8/q4 |
| `--pa-cache-layers <CACHE_LAYERS>` |  | Per-layer KV cache storage on top of --pa-cache-type: layers=type items such as 0=q8,20-27=q6, or uniform (the type everywhere, without the model's profile or the general rule) |
| `--pa-kv-on-host` | `false` | Keep the attention K/V in host memory the GPU reads over the bus (CUDA, discrete Vulkan GPUs): the context grows to the host's memory and the model's window, at the cost of bus reads each step; QSA's indexer keys stay in VRAM |
| `--encoder-cache-memory-mb <ENCODER_CACHE_MEMORY_MB>` |  | Maximum logical tensor memory retained by the multimodal encoder cache, in MiB |
| `--max-edge <MAX_EDGE>` |  | Maximum edge length for image resizing (aspect ratio preserved) |
| `--max-num-images <MAX_NUM_IMAGES>` |  | Maximum number of images per request |
| `--max-image-length <MAX_IMAGE_LENGTH>` |  | Maximum image dimension for device mapping |
| `-p, --port <PORT>` | `1234` | HTTP server port |
| `--host <HOST>` | `0.0.0.0` | Bind address |
| `--no-ui` | `false` | Disable the built-in web UI (served at /ui by default) |
| `--code-root <DIR>` |  | Let the web UI's Code tab open projects in this directory or under it (a leading `~/` is the home directory); repeat for more. Without one the tab offers only its demo. Its agent runs commands here, so only admins may use it |
| `--allow-file-listing` | `false` | Let an open server's GET /v1/files list every stored file (a keyed one lists each owner's own) |
| `--allow-model-management` | `false` | Serve the routes that add and remove models at runtime; adding one loads any path or hub repo the server reaches |
| `--api-keys-file <API_KEYS_FILE>` |  | File of `name = key` lines; each request must carry a key and sees only its owner's data (and INFERENCE_RS_API_KEY) |
| `--model-folder <DIR>` |  | A folder of models (GGUF files, model directories, `.nemo` files) that admins can load from; repeat for more. The Hugging Face cache is always offered |
| `--admin <OWNER>` |  | A key owner (a name from --api-keys-file, or `default` for INFERENCE_RS_API_KEY) who may load, unload, download and delete models; repeat for more. Without keys only clients on this machine may |
| `--mcp-port <MCP_PORT>` |  | Also expose the loaded model as an MCP server on this port (JSON-RPC 2.0 at POST /mcp) |
| `--max-tool-rounds <MAX_TOOL_ROUNDS>` |  | Default maximum tool-call rounds for the agentic loop. Per-request values from the HTTP API override this. Safety cap: 256 if unset |
| `--tool-dispatch-url <TOOL_DISPATCH_URL>` |  | URL to POST tool calls to for server-side execution. For security, this is only configurable server-side (not per-request via HTTP API) |
| `--disable-access-log` | `false` | Disable per-request HTTP access logs |
| `--access-log-format <ACCESS_LOG_FORMAT>` | `text` | Format for HTTP access logs. Possible values: `text`, `json`. |
| `--access-log-health` | `false` | Include health, metrics, docs, and UI requests in HTTP access logs |
| `--disable-request-id-header` | `false` | Disable the x-request-id response header |
| `--disable-metrics` | `false` | Disable Prometheus HTTP metrics and the metrics recorder |
| `--jobs-dir <DIR>` |  | Where jobs (world generation, reconstruction) keep their folders; defaults to the cache's `engine-jobs` |
| `--world-models <DIR_OR_REPO>` |  | The world-generation checkpoints for jobs: a folder holding them under their repository names (`WorldStereo/`, `Wan2.1-I2V-14B-480P-Diffusers/`, `moge-2-vitl-normal/`, `HY-World-2.0/`, `lpips-vgg/`), or a Hugging Face repo laid out the same way, fetched by the first job. WorldMirror comes from `tencent/HY-World-2.0` when neither has it |
| `--job-placement <JOB_PLACEMENT>` | `fastest` | How much a job may unload to run: whatever it needs (`fastest`), only idle models (`when-quiet`, waiting while a model in its way serves requests), or nothing (`no-eviction`, running only where it fits). Possible values: `fastest`, `when-quiet`, `no-eviction`. |
| `--job-device <ORDINAL>` |  | A CUDA device jobs may run on; repeat for more. Every visible one by default |
| `--max-seqs <MAX_SEQS>` | `4` | Maximum concurrent sequences per model; each holds memory while it runs, so raise it for a busy shared server |
| `--max-num-batched-tokens <MAX_NUM_BATCHED_TOKENS>` |  | Maximum tokens processed in one paged-attention scheduler step [default: 4096, or the prompt chunk if longer] |
| `--no-embeddings-on-host` | `false` | Keep the token embedding in VRAM; by default an untied one lives in pinned host memory the GPU reads over the bus |
| `--control-vector <FILE[:SCALE]>` |  | Steer the model by a control vector file (llama.cpp's GGUF or a safetensors file, `direction.<layer>`): `FILE` or `FILE:SCALE` (scale 1 when none is given), repeatable, the scaled directions summed |
| `--control-vector-texts <POSITIVE:NEGATIVE[:SCALE]>` |  | Steer the model by a control vector derived on it from contrasting texts: `POSITIVE:NEGATIVE[:SCALE]`, two files of one text a line (`\n` for a newline in one), the lines pairing by number, as llama.cpp's `cvector-generator` reads them; derived once and cached. Repeatable |
| `--control-vector-layer-range <START> <END>` |  | Steer only layers START..=END (0-based) by the control vectors |
| `--loop-guidance <W>` |  | A looped model's (Inkling 2's) loop guidance strength: the coda's input pushed away from the first pass's output by this much (LoopCD-Hidden; about 0.2 to 0.3 for generation), or with `--loop-guidance-logits` the adaptive strength's ceiling (0.5 is the authors' recipe) |
| `--loop-guidance-logits` | `false` | Load a looped model for LoopCD-Logits: the coda also runs on the first pass's output (in KV slots of its own, about 11% slower decode) and loop guidance contrasts the two passes' logits |
| `--loop-passes <N>` |  | A looped model's (Inkling 2's) passes of its looped core, its trained count when unset: fewer decode faster and more think deeper; above the trained count only on a model trained over several (TML's varloop: 1 to 5) |
| `--moe-expert-cache <EXPERTS>` |  | Keep MoE experts (GGUF or EXL3, on CUDA) in host memory and cache this many per layer on the GPU; the CPU runs a GGUF layer's other experts, and the GPU reads an EXL3 layer's over the bus |
| `--max-prefill-chunk-tokens <MAX_PREFILL_CHUNK_TOKENS>` |  | CUDA prompt-token quantum used while decode is resident and for recurrent prefill batching [default: 512, or for MoE experts in host memory the longest chunk the expert cache leaves room for, up to 8192] |
| `--max-decode-steps-before-prefill <MAX_DECODE_STEPS_BEFORE_PREFILL>` | `8` | Maximum decode steps before a waiting prefill batch is admitted |
| `--decode-latency-target-ms <DECODE_LATENCY_TARGET_MS>` |  | The longest a running decode should wait between tokens while prompts prefill, in milliseconds: prompt steps beside decodes are sized to it from the measured prefill rate, and decodes wait at most one of them (in place of the decode steps above). Unset: the fixed chunk and decode steps |
| `--no-kv-cache` | `false` | Disable KV cache entirely |
| `--prefix-cache-n <PREFIX_CACHE_N>` | `16` | Number of prefix caches to hold (0 to disable) |
| `--prefix-cache-dir <PREFIX_CACHE_DIR>` |  | Directory that keeps prefix cache entries on disk too, so long sessions (agent loops) survive eviction and restarts. Hybrid models on CUDA with paged attention |
| `--prefix-cache-disk-gib <PREFIX_CACHE_DISK_GIB>` |  | Most the prefix cache directory may hold, in GiB; the least recently used entries go first |
| `--prefix-cache-ram-gib <PREFIX_CACHE_RAM_GIB>` |  | Host memory for prefix cache entries, in GiB: in front of `--prefix-cache-dir`, or on its own without one; default 8 (at most an eighth of the machine's memory), 0 keeps none in memory |
| `--prefix-cache-checkpoint-tokens <PREFIX_CACHE_CHECKPOINT_TOKENS>` |  | Tokens between a long prompt's recurrent checkpoints in the host prefix cache, so a request that diverges early in it (an edited earlier turn) redoes at most this many; default 16384, 0 keeps only the final ones |
| `--prefix-cache-disk-ttl-mins <PREFIX_CACHE_DISK_TTL_MINS>` |  | Minutes a host prefix cache entry (in memory or on disk) outlives its last use, unless its request names a TTL (an Anthropic `cache_control` breakpoint: 5 minutes, or its `ttl`); default 60 |
| `-c, --chat-template <CHAT_TEMPLATE>` |  | Custom chat template file (.json or .jinja) |
| `-j, --jinja-explicit <JINJA_EXPLICIT>` |  | Explicit JINJA template override |
| `--matformer-config-path <MATFORMER_CONFIG_PATH>` |  | Path to a MatFormer config (CSV/JSON describing available slices). See model card |
| `--matformer-slice-name <MATFORMER_SLICE_NAME>` |  | MatFormer slice to load (must match a slice name in the config file) |
| `--mtp` | `false` | Enable MTP speculative decoding with the head built into the model checkpoint |
| `--mtp-model <MTP_MODEL>` |  | MTP assistant model id or path |
| `--mtp-n-predict <MTP_N_PREDICT>` |  | Number of MTP draft tokens to propose per target step; with `--mtp-auto-depth`, the most a step drafts |
| `--mtp-auto-depth` | `false` | Draft the depth that has paid best so far each step, from acceptance and measured step time |
| `--mtp-draft-tree` | `false` | Draft a tree of --mtp-n-predict nodes, verified in one target forward, instead of a chain (drafters with a candidate selector, such as UBTree, on targets that verify trees) |
| `--mtp-greedy-tolerance <NATS>` |  | Greedy verification also accepts an MTP draft whose logit is within this many nats of the target's top one (a near-tie), so output is no longer bit-exact greedy; off (0) by default |
| `--mtp-draft-sampling <MTP_DRAFT_SAMPLING>` | `auto` | MTP draft sampling policy. Auto uses probabilistic DFlash2 drafting when supported. Possible values: `auto`, `greedy`, `probabilistic`. |
| `--mtp-draft-isq <MTP_DRAFT_ISQ>` |  | Weight type of the MTP assistant model, or of a built-in MTP head's draft-only lm_head copy, e.g. q5_0 or q8_0; unset, the model's ISQ (q8_0 for a GGUF's assistant model) and the built-in head drafts through the target's lm_head |
| `--mtp-checkpoint <MTP_CHECKPOINT>` |  | A checkpoint directory (safetensors), or llama.cpp's GGUF of a DeepSeek V4 DSpark drafter, the built-in MTP head's weights load from in place of the model's own, e.g. an updated MTP module beside an older GGUF; implies --mtp |
| `--mtp-draft-head-probes <CLUSTERS>` |  | The draft head reads only this many of the target head's clusters a draft row (FlashHead): a smaller read for some acceptance, output unchanged; the clustering is made once per head (CUDA) and cached |
| `--mcp-config <MCP_CONFIG>` |  | Path to an MCP client configuration JSON. Also reads `MCP_CONFIG_PATH` if unset |
| `--agent` | `false` | Build a local agent: enables web search, Python code execution, and shell execution, runs the agentic tool loop with a per-session temp workdir. Equivalent to passing `--enable-search --enable-code-execution --enable-shell` together |
| `--enable-search` | `false` | Enable web search (requires embedding model) |
| `--search-embedding-model <SEARCH_EMBEDDING_MODEL>` |  | Search embedding model to use. Requires `--enable-search` or `--agent`. Possible values: `embedding-gemma`. |
| `--enable-code-execution` | `false` | Enable Python code execution tool (WARNING: allows arbitrary code execution) |
| `--enable-shell` | `false` | Enable shell execution tool (WARNING: allows arbitrary command execution) |
| `--code-exec-python <CODE_EXEC_PYTHON>` |  | Python interpreter path for code execution. Requires code execution to be on (via `--enable-code-execution` or `--agent`). Defaults to `python3` |
| `--code-exec-timeout <CODE_EXEC_TIMEOUT>` |  | Code execution timeout in seconds (default: 60). Requires code execution to be on |
| `--code-exec-workdir <CODE_EXEC_WORKDIR>` |  | Working directory for code execution. Defaults to a temp dir; use "." for cwd. Requires code execution to be on |
| `--shell-path <SHELL_PATH>` |  | Shell executable path. Requires shell execution to be on. Defaults to /bin/sh |
| `--shell-timeout <SHELL_TIMEOUT>` |  | Shell execution timeout in seconds (default: 600). Requires shell execution to be on |
| `--shell-workdir <SHELL_WORKDIR>` |  | Root directory for per-session shell working directories. Defaults to temp dirs |
| `--skills-dir <SKILLS_DIR>` |  | Directory for uploaded OpenAI-compatible Skills. Defaults to the system temp directory |
| `--agent-permission <PERMISSION>` | `auto` | Agent action permission mode. Possible values: `auto`, `ask`, `deny`. |
| `--sandbox <MODE>` | `auto` | Sandbox mode. Possible values: `auto`, `on`, `off`. |
| `--sandbox-profile <PROFILE>` |  | Sandbox policy profile. Possible values: `restricted`, `developer`. |
| `--sb-max-memory-mb <MEMORY_MB>` |  | Per-session memory cap in MiB (default: 2048) |
| `--sb-max-cpu-secs <CPU_SECS>` |  | Per-session CPU time cap in seconds (default: 600). Raised to at least enabled code/shell timeouts |
| `--sb-max-procs <PROCS>` |  | Per-session process/thread cap (default: 64) |
| `--sandbox-network <NETWORK>` |  | Network access permitted to the sandboxed session. Possible values: `none`, `loopback`, `full`. |

## inference serve auto

Auto-detect model type (recommended)

```
inference serve auto [OPTIONS] --model-id <MODEL_ID>
```

| Option | Default | Description |
|---|---|---|
| `-m, --model-id <MODEL_ID>` | required | Hugging Face model ID or local path to model directory |
| `-t, --tokenizer <TOKENIZER>` |  | Path to local tokenizer.json file |
| `-a, --arch <ARCH>` |  | Text model architecture; forces the text loader instead of auto-detection |
| `--dtype <DTYPE>` | `auto` | Model data type |
| `--hf-overrides <HF_OVERRIDES>` |  | Recursively merged JSON overrides for the Hugging Face model config |
| `--max-model-len <MAX_MODEL_LEN>` |  | Runtime model context length |
| `--residual-activations <true\|false>` |  | Quantized matmuls also read each int8 activation block's residual [default: the model's choice, on for Gemma 4]. Possible values: `true`, `false`. |
| `--format <FORMAT>` |  | Model format: plain (safetensors), GGUF, or GGML. Auto-detected from `-f` when not specified. Possible values: `plain`, `gguf`, `ggml`. |
| `-f, --quantized-file <QUANTIZED_FILE>` |  | GGUF/GGML filename(s); the suffix selects the format (semicolon-separated for multiple) |
| `--mmproj <MMPROJ>` |  | GGUF projector or a checkpoint's safetensors tower shard; auto-selected when unambiguous (`none` skips it) |
| `--tok-model-id <TOK_MODEL_ID>` |  | Optional model ID overriding configuration, tokenizer, and processor assets for a quantized model |
| `--gqa <GQA>` | `1` | GQA value for GGML models |
| `--enable-lora` | `false` | Enable dynamic LoRA without preloading an adapter. Supports compatible text and multimodal language models, including GGUF. Vision, audio, and projector adapters are unsupported |
| `--lora <ALIAS=SOURCE\|JSON>` |  | Preload a language-model LoRA adapter as ALIAS=SOURCE. Supports compatible text and multimodal language models, including GGUF. Remote adapters use revision main. May be repeated. Vision, audio, and projector adapters are unsupported |
| `--lora-max-adapters <LORA_MAX_ADAPTERS>` | `16` | Maximum loaded LoRA aliases and, independently, resident adapter generations |
| `--lora-max-rank <LORA_MAX_RANK>` | `256` | Maximum rank accepted for a LoRA adapter |
| `--lora-max-bytes <BYTES>` | `8589934592` | Maximum memory used by loaded adapters |
| `--quant <QUANT>` |  | Quantization target. Inference commands select a matching GGUF or UQFF artifact when available. Source checkpoints without a matching UQFF use in-situ quantization. `tune` evaluates the requested level instead of selecting an artifact. Accepts numeric levels (`2`, `3`, `4`, `5`, `6`, `8`) or supported quantization names |
| `--isq <IN_SITU_QUANT>` |  | In-situ quantization target. Accepts numeric levels (`2`, `3`, `4`, `5`, `6`, `8`) or raw quant names (`q4k`, `q8_0`, etc.). Supports compatible GGUF sources |
| `--from-uqff <FROM_UQFF>` |  | UQFF artifact to load. Accepts a filename, numeric quantization level (`2`, `3`, `4`, `5`, `6`, `8`), or quantization type (`q4k`, `afq8`, etc.). Report-declared artifacts and conventional shard names expand to all of their shards. Use semicolons only to list disjoint shards manually |
| `--isq-organization <ISQ_ORGANIZATION>` |  | ISQ organization strategy: default or moqe |
| `--imatrix <IMATRIX>` |  | imatrix file for enhanced quantization |
| `--calibration-file <CALIBRATION_FILE>` |  | Calibration file for imatrix generation |
| `--cpu` | `false` | Force CPU-only execution |
| `--vulkan` | `false` | Run on Vulkan (a `vulkan` build), a discrete GPU where there is one; ops without a Vulkan kernel run on the CPU |
| `-n, --device-layers <DEVICE_LAYERS>` |  | Device layer mapping (format: ORD:NUM;... e.g., "0:10;1:20") Omit for automatic device mapping |
| `--topology <TOPOLOGY>` |  | Topology YAML file for device mapping |
| `--hf-cache <HF_CACHE>` |  | Custom Hugging Face cache directory |
| `--max-seq-len <MAX_SEQ_LEN>` | `4096` | Max sequence length for automatic device mapping |
| `--max-batch-size <MAX_BATCH_SIZE>` | `1` | Max batch size for automatic device mapping |
| `--paged-attn <MODE>` | `auto` | PagedAttention mode - auto: enabled on CUDA, Vulkan, and CPU, disabled on Metal (default) - on: force enable (fails if unsupported) - off: force disable. Possible values: `auto`, `on`, `off`. |
| `--pa-context-len <CONTEXT_LEN>` |  | Allocate KV cache for this context length. If not specified, the cache holds one sequence at the model's full context, fitted to the free memory |
| `--pa-memory-mb <MEMORY_MB>` |  | GPU memory to allocate in MBs (alternative to context-len) |
| `--pa-memory-fraction <MEMORY_FRACTION>` |  | GPU memory utilization fraction 0.0-1.0 (alternative to context-len/memory-mb) |
| `--pa-block-size <BLOCK_SIZE>` |  | Tokens per block (default: 32 on CUDA) |
| `--pa-cache-type <CACHE_TYPE>` | `auto` | KV cache storage: auto (the model's dtype, or q8 to leave GPU room for offloaded MoE experts), none (the model's dtype), f8e4m3, nvfp4 (CPU, CUDA and Vulkan; the format Qwen4 is trained for, a q4 cache's size), q2..q8 (K and V at those bits), or qK/qV such as q8/q4 |
| `--pa-cache-layers <CACHE_LAYERS>` |  | Per-layer KV cache storage on top of --pa-cache-type: layers=type items such as 0=q8,20-27=q6, or uniform (the type everywhere, without the model's profile or the general rule) |
| `--pa-kv-on-host` | `false` | Keep the attention K/V in host memory the GPU reads over the bus (CUDA, discrete Vulkan GPUs): the context grows to the host's memory and the model's window, at the cost of bus reads each step; QSA's indexer keys stay in VRAM |
| `--encoder-cache-memory-mb <ENCODER_CACHE_MEMORY_MB>` |  | Maximum logical tensor memory retained by the multimodal encoder cache, in MiB |
| `--max-edge <MAX_EDGE>` |  | Maximum edge length for image resizing (aspect ratio preserved) |
| `--max-num-images <MAX_NUM_IMAGES>` |  | Maximum number of images per request |
| `--max-image-length <MAX_IMAGE_LENGTH>` |  | Maximum image dimension for device mapping |

## inference serve text

Text generation model with explicit configuration

```
inference serve text [OPTIONS] --model-id <MODEL_ID>
```

| Option | Default | Description |
|---|---|---|
| `-m, --model-id <MODEL_ID>` | required | Hugging Face model ID or local path to model directory |
| `-t, --tokenizer <TOKENIZER>` |  | Path to local tokenizer.json file |
| `-a, --arch <ARCH>` |  | Text model architecture; forces the text loader instead of auto-detection |
| `--dtype <DTYPE>` | `auto` | Model data type |
| `--hf-overrides <HF_OVERRIDES>` |  | Recursively merged JSON overrides for the Hugging Face model config |
| `--max-model-len <MAX_MODEL_LEN>` |  | Runtime model context length |
| `--residual-activations <true\|false>` |  | Quantized matmuls also read each int8 activation block's residual [default: the model's choice, on for Gemma 4]. Possible values: `true`, `false`. |
| `--format <FORMAT>` |  | Model format: plain (safetensors), GGUF, or GGML. Auto-detected from `-f` when not specified. Possible values: `plain`, `gguf`, `ggml`. |
| `-f, --quantized-file <QUANTIZED_FILE>` |  | GGUF/GGML filename(s); the suffix selects the format (semicolon-separated for multiple) |
| `--mmproj <MMPROJ>` |  | GGUF projector or a checkpoint's safetensors tower shard; auto-selected when unambiguous (`none` skips it) |
| `--tok-model-id <TOK_MODEL_ID>` |  | Optional model ID overriding configuration, tokenizer, and processor assets for a quantized model |
| `--gqa <GQA>` | `1` | GQA value for GGML models |
| `--enable-lora` | `false` | Enable dynamic LoRA without preloading an adapter. Supports compatible text and multimodal language models, including GGUF. Vision, audio, and projector adapters are unsupported |
| `--lora <ALIAS=SOURCE\|JSON>` |  | Preload a language-model LoRA adapter as ALIAS=SOURCE. Supports compatible text and multimodal language models, including GGUF. Remote adapters use revision main. May be repeated. Vision, audio, and projector adapters are unsupported |
| `--lora-max-adapters <LORA_MAX_ADAPTERS>` | `16` | Maximum loaded LoRA aliases and, independently, resident adapter generations |
| `--lora-max-rank <LORA_MAX_RANK>` | `256` | Maximum rank accepted for a LoRA adapter |
| `--lora-max-bytes <BYTES>` | `8589934592` | Maximum memory used by loaded adapters |
| `--quant <QUANT>` |  | Quantization target. Inference commands select a matching GGUF or UQFF artifact when available. Source checkpoints without a matching UQFF use in-situ quantization. `tune` evaluates the requested level instead of selecting an artifact. Accepts numeric levels (`2`, `3`, `4`, `5`, `6`, `8`) or supported quantization names |
| `--isq <IN_SITU_QUANT>` |  | In-situ quantization target. Accepts numeric levels (`2`, `3`, `4`, `5`, `6`, `8`) or raw quant names (`q4k`, `q8_0`, etc.). Supports compatible GGUF sources |
| `--from-uqff <FROM_UQFF>` |  | UQFF artifact to load. Accepts a filename, numeric quantization level (`2`, `3`, `4`, `5`, `6`, `8`), or quantization type (`q4k`, `afq8`, etc.). Report-declared artifacts and conventional shard names expand to all of their shards. Use semicolons only to list disjoint shards manually |
| `--isq-organization <ISQ_ORGANIZATION>` |  | ISQ organization strategy: default or moqe |
| `--imatrix <IMATRIX>` |  | imatrix file for enhanced quantization |
| `--calibration-file <CALIBRATION_FILE>` |  | Calibration file for imatrix generation |
| `--cpu` | `false` | Force CPU-only execution |
| `--vulkan` | `false` | Run on Vulkan (a `vulkan` build), a discrete GPU where there is one; ops without a Vulkan kernel run on the CPU |
| `-n, --device-layers <DEVICE_LAYERS>` |  | Device layer mapping (format: ORD:NUM;... e.g., "0:10;1:20") Omit for automatic device mapping |
| `--topology <TOPOLOGY>` |  | Topology YAML file for device mapping |
| `--hf-cache <HF_CACHE>` |  | Custom Hugging Face cache directory |
| `--max-seq-len <MAX_SEQ_LEN>` | `4096` | Max sequence length for automatic device mapping |
| `--max-batch-size <MAX_BATCH_SIZE>` | `1` | Max batch size for automatic device mapping |
| `--paged-attn <MODE>` | `auto` | PagedAttention mode - auto: enabled on CUDA, Vulkan, and CPU, disabled on Metal (default) - on: force enable (fails if unsupported) - off: force disable. Possible values: `auto`, `on`, `off`. |
| `--pa-context-len <CONTEXT_LEN>` |  | Allocate KV cache for this context length. If not specified, the cache holds one sequence at the model's full context, fitted to the free memory |
| `--pa-memory-mb <MEMORY_MB>` |  | GPU memory to allocate in MBs (alternative to context-len) |
| `--pa-memory-fraction <MEMORY_FRACTION>` |  | GPU memory utilization fraction 0.0-1.0 (alternative to context-len/memory-mb) |
| `--pa-block-size <BLOCK_SIZE>` |  | Tokens per block (default: 32 on CUDA) |
| `--pa-cache-type <CACHE_TYPE>` | `auto` | KV cache storage: auto (the model's dtype, or q8 to leave GPU room for offloaded MoE experts), none (the model's dtype), f8e4m3, nvfp4 (CPU, CUDA and Vulkan; the format Qwen4 is trained for, a q4 cache's size), q2..q8 (K and V at those bits), or qK/qV such as q8/q4 |
| `--pa-cache-layers <CACHE_LAYERS>` |  | Per-layer KV cache storage on top of --pa-cache-type: layers=type items such as 0=q8,20-27=q6, or uniform (the type everywhere, without the model's profile or the general rule) |
| `--pa-kv-on-host` | `false` | Keep the attention K/V in host memory the GPU reads over the bus (CUDA, discrete Vulkan GPUs): the context grows to the host's memory and the model's window, at the cost of bus reads each step; QSA's indexer keys stay in VRAM |

## inference serve multimodal

Multimodal model

```
inference serve multimodal [OPTIONS] --model-id <MODEL_ID>
```

| Option | Default | Description |
|---|---|---|
| `-m, --model-id <MODEL_ID>` | required | Hugging Face model ID or local path to model directory |
| `-t, --tokenizer <TOKENIZER>` |  | Path to local tokenizer.json file |
| `-a, --arch <ARCH>` |  | Text model architecture; forces the text loader instead of auto-detection |
| `--dtype <DTYPE>` | `auto` | Model data type |
| `--hf-overrides <HF_OVERRIDES>` |  | Recursively merged JSON overrides for the Hugging Face model config |
| `--max-model-len <MAX_MODEL_LEN>` |  | Runtime model context length |
| `--residual-activations <true\|false>` |  | Quantized matmuls also read each int8 activation block's residual [default: the model's choice, on for Gemma 4]. Possible values: `true`, `false`. |
| `--format <FORMAT>` |  | Model format: plain (safetensors), GGUF, or GGML. Auto-detected from `-f` when not specified. Possible values: `plain`, `gguf`, `ggml`. |
| `-f, --quantized-file <QUANTIZED_FILE>` |  | GGUF/GGML filename(s); the suffix selects the format (semicolon-separated for multiple) |
| `--mmproj <MMPROJ>` |  | GGUF projector or a checkpoint's safetensors tower shard; auto-selected when unambiguous (`none` skips it) |
| `--tok-model-id <TOK_MODEL_ID>` |  | Optional model ID overriding configuration, tokenizer, and processor assets for a quantized model |
| `--gqa <GQA>` | `1` | GQA value for GGML models |
| `--enable-lora` | `false` | Enable dynamic LoRA for the language model without preloading an adapter. Vision, audio, and projector adapters are unsupported |
| `--lora <ALIAS=SOURCE\|JSON>` |  | Preload a language-model LoRA adapter as ALIAS=SOURCE. Remote adapters use revision main. May be repeated. Vision, audio, and projector adapters are unsupported |
| `--lora-max-adapters <LORA_MAX_ADAPTERS>` | `16` | Maximum loaded LoRA aliases and, independently, resident adapter generations |
| `--lora-max-rank <LORA_MAX_RANK>` | `256` | Maximum rank accepted for a LoRA adapter |
| `--lora-max-bytes <BYTES>` | `8589934592` | Maximum memory used by loaded adapters |
| `--quant <QUANT>` |  | Quantization target. Inference commands select a matching GGUF or UQFF artifact when available. Source checkpoints without a matching UQFF use in-situ quantization. `tune` evaluates the requested level instead of selecting an artifact. Accepts numeric levels (`2`, `3`, `4`, `5`, `6`, `8`) or supported quantization names |
| `--isq <IN_SITU_QUANT>` |  | In-situ quantization target. Accepts numeric levels (`2`, `3`, `4`, `5`, `6`, `8`) or raw quant names (`q4k`, `q8_0`, etc.). Supports compatible GGUF sources |
| `--from-uqff <FROM_UQFF>` |  | UQFF artifact to load. Accepts a filename, numeric quantization level (`2`, `3`, `4`, `5`, `6`, `8`), or quantization type (`q4k`, `afq8`, etc.). Report-declared artifacts and conventional shard names expand to all of their shards. Use semicolons only to list disjoint shards manually |
| `--isq-organization <ISQ_ORGANIZATION>` |  | ISQ organization strategy: default or moqe |
| `--imatrix <IMATRIX>` |  | imatrix file for enhanced quantization |
| `--calibration-file <CALIBRATION_FILE>` |  | Calibration file for imatrix generation |
| `--cpu` | `false` | Force CPU-only execution |
| `--vulkan` | `false` | Run on Vulkan (a `vulkan` build), a discrete GPU where there is one; ops without a Vulkan kernel run on the CPU |
| `-n, --device-layers <DEVICE_LAYERS>` |  | Device layer mapping (format: ORD:NUM;... e.g., "0:10;1:20") Omit for automatic device mapping |
| `--topology <TOPOLOGY>` |  | Topology YAML file for device mapping |
| `--hf-cache <HF_CACHE>` |  | Custom Hugging Face cache directory |
| `--max-seq-len <MAX_SEQ_LEN>` | `4096` | Max sequence length for automatic device mapping |
| `--max-batch-size <MAX_BATCH_SIZE>` | `1` | Max batch size for automatic device mapping |
| `--paged-attn <MODE>` | `auto` | PagedAttention mode - auto: enabled on CUDA, Vulkan, and CPU, disabled on Metal (default) - on: force enable (fails if unsupported) - off: force disable. Possible values: `auto`, `on`, `off`. |
| `--pa-context-len <CONTEXT_LEN>` |  | Allocate KV cache for this context length. If not specified, the cache holds one sequence at the model's full context, fitted to the free memory |
| `--pa-memory-mb <MEMORY_MB>` |  | GPU memory to allocate in MBs (alternative to context-len) |
| `--pa-memory-fraction <MEMORY_FRACTION>` |  | GPU memory utilization fraction 0.0-1.0 (alternative to context-len/memory-mb) |
| `--pa-block-size <BLOCK_SIZE>` |  | Tokens per block (default: 32 on CUDA) |
| `--pa-cache-type <CACHE_TYPE>` | `auto` | KV cache storage: auto (the model's dtype, or q8 to leave GPU room for offloaded MoE experts), none (the model's dtype), f8e4m3, nvfp4 (CPU, CUDA and Vulkan; the format Qwen4 is trained for, a q4 cache's size), q2..q8 (K and V at those bits), or qK/qV such as q8/q4 |
| `--pa-cache-layers <CACHE_LAYERS>` |  | Per-layer KV cache storage on top of --pa-cache-type: layers=type items such as 0=q8,20-27=q6, or uniform (the type everywhere, without the model's profile or the general rule) |
| `--pa-kv-on-host` | `false` | Keep the attention K/V in host memory the GPU reads over the bus (CUDA, discrete Vulkan GPUs): the context grows to the host's memory and the model's window, at the cost of bus reads each step; QSA's indexer keys stay in VRAM |
| `--encoder-cache-memory-mb <ENCODER_CACHE_MEMORY_MB>` |  | Maximum logical tensor memory retained by the multimodal encoder cache, in MiB |
| `--max-edge <MAX_EDGE>` |  | Maximum edge length for image resizing (aspect ratio preserved) |
| `--max-num-images <MAX_NUM_IMAGES>` |  | Maximum number of images per request |
| `--max-image-length <MAX_IMAGE_LENGTH>` |  | Maximum image dimension for device mapping |

## inference serve diffusion

Image generation model (diffusion)

```
inference serve diffusion [OPTIONS] --model-id <MODEL_ID>
```

| Option | Default | Description |
|---|---|---|
| `-m, --model-id <MODEL_ID>` | required | Hugging Face model ID or local path to model directory |
| `-t, --tokenizer <TOKENIZER>` |  | Path to local tokenizer.json file |
| `-a, --arch <ARCH>` |  | Text model architecture; forces the text loader instead of auto-detection |
| `--dtype <DTYPE>` | `auto` | Model data type |
| `--hf-overrides <HF_OVERRIDES>` |  | Recursively merged JSON overrides for the Hugging Face model config |
| `--max-model-len <MAX_MODEL_LEN>` |  | Runtime model context length |
| `--residual-activations <true\|false>` |  | Quantized matmuls also read each int8 activation block's residual [default: the model's choice, on for Gemma 4]. Possible values: `true`, `false`. |
| `--diffusion-arch <DIFFUSION_ARCH>` | `flux` | Diffusion architecture: flux, flux-offloaded, hidream-o1 or hidream-o1-dev |
| `--cpu` | `false` | Force CPU-only execution |
| `--vulkan` | `false` | Run on Vulkan (a `vulkan` build), a discrete GPU where there is one; ops without a Vulkan kernel run on the CPU |
| `-n, --device-layers <DEVICE_LAYERS>` |  | Device layer mapping (format: ORD:NUM;... e.g., "0:10;1:20") Omit for automatic device mapping |
| `--topology <TOPOLOGY>` |  | Topology YAML file for device mapping |
| `--hf-cache <HF_CACHE>` |  | Custom Hugging Face cache directory |
| `--max-seq-len <MAX_SEQ_LEN>` | `4096` | Max sequence length for automatic device mapping |
| `--max-batch-size <MAX_BATCH_SIZE>` | `1` | Max batch size for automatic device mapping |

## inference serve speech

Speech synthesis model

```
inference serve speech [OPTIONS] --model-id <MODEL_ID>
```

| Option | Default | Description |
|---|---|---|
| `-m, --model-id <MODEL_ID>` | required | Hugging Face model ID or local path to model directory |
| `-t, --tokenizer <TOKENIZER>` |  | Path to local tokenizer.json file |
| `-a, --arch <ARCH>` |  | Text model architecture; forces the text loader instead of auto-detection |
| `--dtype <DTYPE>` | `auto` | Model data type |
| `--hf-overrides <HF_OVERRIDES>` |  | Recursively merged JSON overrides for the Hugging Face model config |
| `--max-model-len <MAX_MODEL_LEN>` |  | Runtime model context length |
| `--residual-activations <true\|false>` |  | Quantized matmuls also read each int8 activation block's residual [default: the model's choice, on for Gemma 4]. Possible values: `true`, `false`. |
| `--cpu` | `false` | Force CPU-only execution |
| `--vulkan` | `false` | Run on Vulkan (a `vulkan` build), a discrete GPU where there is one; ops without a Vulkan kernel run on the CPU |
| `-n, --device-layers <DEVICE_LAYERS>` |  | Device layer mapping (format: ORD:NUM;... e.g., "0:10;1:20") Omit for automatic device mapping |
| `--topology <TOPOLOGY>` |  | Topology YAML file for device mapping |
| `--hf-cache <HF_CACHE>` |  | Custom Hugging Face cache directory |
| `--max-seq-len <MAX_SEQ_LEN>` | `4096` | Max sequence length for automatic device mapping |
| `--max-batch-size <MAX_BATCH_SIZE>` | `1` | Max batch size for automatic device mapping |

## inference serve embedding

Embedding model

```
inference serve embedding [OPTIONS] --model-id <MODEL_ID>
```

| Option | Default | Description |
|---|---|---|
| `-m, --model-id <MODEL_ID>` | required | Hugging Face model ID or local path to model directory |
| `-t, --tokenizer <TOKENIZER>` |  | Path to local tokenizer.json file |
| `-a, --arch <ARCH>` |  | Text model architecture; forces the text loader instead of auto-detection |
| `--dtype <DTYPE>` | `auto` | Model data type |
| `--hf-overrides <HF_OVERRIDES>` |  | Recursively merged JSON overrides for the Hugging Face model config |
| `--max-model-len <MAX_MODEL_LEN>` |  | Runtime model context length |
| `--residual-activations <true\|false>` |  | Quantized matmuls also read each int8 activation block's residual [default: the model's choice, on for Gemma 4]. Possible values: `true`, `false`. |
| `--format <FORMAT>` |  | Model format: plain (safetensors), GGUF, or GGML. Auto-detected from `-f` when not specified. Possible values: `plain`, `gguf`, `ggml`. |
| `-f, --quantized-file <QUANTIZED_FILE>` |  | GGUF/GGML filename(s); the suffix selects the format (semicolon-separated for multiple) |
| `--mmproj <MMPROJ>` |  | GGUF projector or a checkpoint's safetensors tower shard; auto-selected when unambiguous (`none` skips it) |
| `--tok-model-id <TOK_MODEL_ID>` |  | Optional model ID overriding configuration, tokenizer, and processor assets for a quantized model |
| `--gqa <GQA>` | `1` | GQA value for GGML models |
| `--quant <QUANT>` |  | Quantization target. Inference commands select a matching GGUF or UQFF artifact when available. Source checkpoints without a matching UQFF use in-situ quantization. `tune` evaluates the requested level instead of selecting an artifact. Accepts numeric levels (`2`, `3`, `4`, `5`, `6`, `8`) or supported quantization names |
| `--isq <IN_SITU_QUANT>` |  | In-situ quantization target. Accepts numeric levels (`2`, `3`, `4`, `5`, `6`, `8`) or raw quant names (`q4k`, `q8_0`, etc.). Supports compatible GGUF sources |
| `--from-uqff <FROM_UQFF>` |  | UQFF artifact to load. Accepts a filename, numeric quantization level (`2`, `3`, `4`, `5`, `6`, `8`), or quantization type (`q4k`, `afq8`, etc.). Report-declared artifacts and conventional shard names expand to all of their shards. Use semicolons only to list disjoint shards manually |
| `--isq-organization <ISQ_ORGANIZATION>` |  | ISQ organization strategy: default or moqe |
| `--imatrix <IMATRIX>` |  | imatrix file for enhanced quantization |
| `--calibration-file <CALIBRATION_FILE>` |  | Calibration file for imatrix generation |
| `--cpu` | `false` | Force CPU-only execution |
| `--vulkan` | `false` | Run on Vulkan (a `vulkan` build), a discrete GPU where there is one; ops without a Vulkan kernel run on the CPU |
| `-n, --device-layers <DEVICE_LAYERS>` |  | Device layer mapping (format: ORD:NUM;... e.g., "0:10;1:20") Omit for automatic device mapping |
| `--topology <TOPOLOGY>` |  | Topology YAML file for device mapping |
| `--hf-cache <HF_CACHE>` |  | Custom Hugging Face cache directory |
| `--max-seq-len <MAX_SEQ_LEN>` | `4096` | Max sequence length for automatic device mapping |
| `--max-batch-size <MAX_BATCH_SIZE>` | `1` | Max batch size for automatic device mapping |
| `--paged-attn <MODE>` | `auto` | PagedAttention mode - auto: enabled on CUDA, Vulkan, and CPU, disabled on Metal (default) - on: force enable (fails if unsupported) - off: force disable. Possible values: `auto`, `on`, `off`. |
| `--pa-context-len <CONTEXT_LEN>` |  | Allocate KV cache for this context length. If not specified, the cache holds one sequence at the model's full context, fitted to the free memory |
| `--pa-memory-mb <MEMORY_MB>` |  | GPU memory to allocate in MBs (alternative to context-len) |
| `--pa-memory-fraction <MEMORY_FRACTION>` |  | GPU memory utilization fraction 0.0-1.0 (alternative to context-len/memory-mb) |
| `--pa-block-size <BLOCK_SIZE>` |  | Tokens per block (default: 32 on CUDA) |
| `--pa-cache-type <CACHE_TYPE>` | `auto` | KV cache storage: auto (the model's dtype, or q8 to leave GPU room for offloaded MoE experts), none (the model's dtype), f8e4m3, nvfp4 (CPU, CUDA and Vulkan; the format Qwen4 is trained for, a q4 cache's size), q2..q8 (K and V at those bits), or qK/qV such as q8/q4 |
| `--pa-cache-layers <CACHE_LAYERS>` |  | Per-layer KV cache storage on top of --pa-cache-type: layers=type items such as 0=q8,20-27=q6, or uniform (the type everywhere, without the model's profile or the general rule) |
| `--pa-kv-on-host` | `false` | Keep the attention K/V in host memory the GPU reads over the bus (CUDA, discrete Vulkan GPUs): the context grows to the host's memory and the model's window, at the cost of bus reads each step; QSA's indexer keys stay in VRAM |


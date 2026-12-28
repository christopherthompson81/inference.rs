---
title: "inference bench"
description: "Run performance benchmarks for base or LoRA model generation"
sidebar:
  order: 23
---

<!-- Generated from clap definitions by inference-cli docgen. Do not edit. -->

Run performance benchmarks for base or LoRA model generation

```
inference bench [OPTIONS] [COMMAND]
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
| `--no-kv-cache` | `false` | Disable KV cache entirely |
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
| `--mtp-checkpoint <MTP_CHECKPOINT>` |  | A checkpoint directory (safetensors), or llama.cpp's GGUF of a DeepSeek V4 DSpark drafter, the built-in MTP head's weights load from in place of the model's own; implies --mtp |
| `--mtp-draft-head-probes <CLUSTERS>` |  | The draft head reads only this many of the target head's clusters a draft row (FlashHead) |
| `--moe-expert-cache <EXPERTS>` |  | Keep MoE experts (GGUF or EXL3, on CUDA) in host memory and cache this many per layer on the GPU; the CPU runs a GGUF layer's other experts, and the GPU reads an EXL3 layer's over the bus |
| `--control-vector <FILE[:SCALE]>` |  | Steer the model by a control vector file (llama.cpp's GGUF or a safetensors file, `direction.<layer>`): `FILE` or `FILE:SCALE` (scale 1 when none is given), repeatable, the scaled directions summed |
| `--control-vector-texts <POSITIVE:NEGATIVE[:SCALE]>` |  | Steer the model by a control vector derived on it from contrasting texts: `POSITIVE:NEGATIVE[:SCALE]`, two files of one text a line (`\n` for a newline in one), the lines pairing by number, as llama.cpp's `cvector-generator` reads them; derived once and cached. Repeatable |
| `--control-vector-layer-range <START> <END>` |  | Steer only layers START..=END (0-based) by the control vectors |
| `--loop-guidance <W>` |  | A looped model's (Inkling 2's) loop guidance strength (LoopCD-Hidden; about 0.2 to 0.3 for generation), or with `--loop-guidance-logits` the adaptive strength's ceiling (0.5 is the authors' recipe) |
| `--loop-guidance-logits` | `false` | Load a looped model for LoopCD-Logits (the coda also runs on the first pass's output; about 11% slower decode) |
| `--loop-passes <N>` |  | A looped model's (Inkling 2's) passes of its looped core, its trained count when unset (more than trained only on a varloop model) |
| `--adapter <ADAPTER>` |  | LoRA adapter alias to benchmark. Omit to benchmark the base model |
| `--prompt-len <PROMPT_LEN>` | `512` | Input lengths used to measure time to first token. Zero skips TTFT. Accepts comma-separated values for sweeps |
| `--gen-len <GEN_LEN>` | `128` | Output tokens per decode request. Values below 2 skip decode metrics |
| `--depth <DEPTH>` | `4` | Input context lengths used to measure decode TPOT. Accepts comma-separated values for sweeps |
| `--iterations <ITERATIONS>` | `3` | Number of benchmark iterations |
| `--warmup <WARMUP>` | `1` | Number of warmup runs per benchmark case (discarded) |

## inference bench auto

Auto-detect model type (recommended)

```
inference bench auto [OPTIONS] --model-id <MODEL_ID>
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

## inference bench text

Text generation model with explicit configuration

```
inference bench text [OPTIONS] --model-id <MODEL_ID>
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

## inference bench multimodal

Multimodal model

```
inference bench multimodal [OPTIONS] --model-id <MODEL_ID>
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

## inference bench diffusion

Image generation model (diffusion)

```
inference bench diffusion [OPTIONS] --model-id <MODEL_ID>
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

## inference bench speech

Speech synthesis model

```
inference bench speech [OPTIONS] --model-id <MODEL_ID>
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

## inference bench embedding

Embedding model

```
inference bench embedding [OPTIONS] --model-id <MODEL_ID>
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


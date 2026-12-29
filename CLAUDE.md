# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## ABSOLUTE RULE: nothing leaves this machine without explicit approval

Never push, publish, or send ANY code or content off this machine unless Eric explicitly approves that specific action in that specific instance. No `git push`, no PR creation, no PR merges, no releases, no package publishes, no remote API writes. EVER. Prior approval of a plan does not count as approval to push; ask immediately before the push itself. Commits to the local working tree are fine; everything remote requires a fresh, explicit yes.

## Project Overview

inference.rs is a blazing-fast LLM inference engine written in Rust. It supports text, multimodal, image generation, and speech models with Rust and Python SDKs, plus OpenAI HTTP and MCP APIs.

## Essential Commands

### Building
```bash
# Basic release build
cargo build --release

# With CUDA support (Linux)
cargo build --release --features "cuda"

# With Metal support (macOS)
cargo build --release --features metal

# Install CLI binary
cargo install --path crates/inference-cli --features <features>
```

### Testing & Quality
```bash
# Run the workspace tests (CPU, under nextest)
scripts/local_ci.sh --tests

# Format code (uses rustfmt, ruff, clang-format)
make fmt

# Check formatting
cargo fmt --all -- --check

# Run clippy
cargo clippy --workspace --tests --examples -- -D warnings

# Canonical local checks (default: --lint --tests). Use these rather than ad-hoc cargo invocations: each mode always
# builds the same package/feature set, so artifacts are reused instead of rebuilt per combination.
# --docs checks the docs of the crates that differ from master (rustdoc is never incremental); --docs-all checks all.
# Neither renders HTML (`cargo doc` does): rendering merges into target/doc under a lock that serialized the runs.
# --bindings builds libinference_ffi and runs the C# (needs the .NET SDK) and Python binding tests.
# --size builds the CUDA C ABI library under the bundle profile and fails on growth past scripts/bundle_size_baseline.json
# (the file, its sections, and `copies`: code in functions compiled more than once, listed when it grows);
# --size-update rewrites the baseline, committed with the change that moved it.
# --metal is the macOS counterpart of --cuda; the metal-only paths are invisible to a CPU or CUDA lint.
# --vulkan lints and tests inference-vulkan with its `vulkan` feature (needs glslc; GPU tests skip without a device).
# --gaps checks the CUDA and Vulkan gap lists on every GPU model in the machine; run it after changing a kernel, a gap
# list or a limit.
scripts/local_ci.sh [--lint] [--tests] [--cuda] [--metal] [--vulkan] [--gaps] [--slim] [--docs|--docs-all] [--bindings] [--size|--size-update]

# Deep checks on real checkpoints (reference parity, end-to-end real weights), on request; not part of local_ci.sh
scripts/deep_checks.sh
# The Metal kernels under Metal's own validation (macOS): fails on an access past a buffer, which results can hide
scripts/deep_checks.sh --metal-bounds

# Every run records what its modes built (target/debug/.ledger) and deletes what no mode recorded in 3 days; a build by
# hand outside the modes survives a day. --sweep deletes all but the selected modes' artifacts (on-request examples too).
scripts/local_ci.sh --lint --tests --cuda --sweep

# Iterate on a few tests with the suites' own build: a `cargo nextest -p ...` builds another variant of every crate it
# touches (cargo unifies features per selection), which is what fills target/debug.
scripts/local_ci.sh --tests --cuda --filter='test(/^nemotron_omni_tiny::/)'

# The `inference` binary for local runs, built one way and recorded in the ledger (not `cargo build -p inference-cli`)
scripts/build_cli.sh cuda

# Housekeeping measurements (duplication, unused deps; --ir, --incremental, --crate-time, --slow-tests LOG); the routine is in
# docs/src/content/docs/developer/housekeeping.md
scripts/housekeeping.sh

# After changing routes, schemas or CLI flags: regenerates docs/openapi.json, the Python types, the CLI and Python references
make docs-regen
```

### Running Models
```bash
# Run interactive mode (model type auto-detected)
inference run -m <model_id>

# Run with GGUF quantized model
inference run --format gguf -m <repo> -f <file>

# Run server
inference serve -p 1234 -m <model_id>

# Run server (built-in web UI is on by default at /ui; pass --no-ui to disable)
inference serve -m <model_id>

# Run benchmarks
inference bench -m <model_id>
```

## Models

When integrating a new model, make sure it respects all of the varbuilder `.pp` calls. In Candle, a VarBuilder maintains an internal path vector that acts like a “current working directory” for model weights; every call to pp("sub") (alias for push_prefix) clones the builder and appends sub, so successive calls accumulate a dotted prefix such as transformer.h.0 while leaving the original builder untouched . When you eventually call get(...), Candle joins that prefix with the tensor name (prefix + "." + name) and looks it up in the checkpoint backend, producing keys that exactly match the dot-separated names emitted by PyTorch’s state_dict/named_parameters, which means PyTorch-trained weights can be loaded without any renaming  ￼. This lets you recreate the PyTorch module tree in Rust by “walking” it: e.g. vb.pp("word_embeddings") grabs word_embeddings.*, while a chain like vb.pp("encoder").pp("layers").pp(i.to_string()) targets keys such as encoder.layers.0.*, exactly as shown in community tutorials porting Transformers models to Candle  ￼. As one maintainer put it, the prefix system lets you “cd” around the parameter hierarchy, giving a lightweight namespace mechanism that keeps Candle fully compatible with PyTorch naming conventions while remaining ergonomic to use.

You should also look for a model.safetensors.index.json file for the model at hand to verify correct structure.

## Architecture Overview

### Workspace Structure
- `crates/inference-core/` - Core inference engine, model implementations, pipelines
- `crates/inference-models-{deepseek,gemma,llama,other,phi,qwen,ssm}/` - Model families (one crate per family, built on `inference-nn`): text models plus the vision models built on their text stacks, each behind an `inference-core` feature (`models-llama`, ...; all on by default). A multimodal model's input processor (a `MultimodalInputsProcessor` over `inference_nn::media_inputs`) lives beside it; its `Processor` (chat template actions) stays in core. `--slim` checks core with no families and with each family alone (skipped when nothing core builds on differs from master)
- `crates/inference-drafters/` - External speculative drafters (DFlash, DFlash 2, DSpark): separate models drafting from a target's tapped hidden states, its embeddings and lm_head. No target model dependency; the model-family crates build on it
- `crates/inference-models-{speech,diffusion}/` - Speech (Dia, Kokoro) and image generation (FLUX) models, always built; their loaders, `SpeechLoaderType`/`DiffusionLoaderType` and request processors stay in core
- `crates/inference-models-decision/` - Decision models' formats: how each family reads a question (prompt layouts, the `systemone` template, `json.dumps` text) and how its scores become an answer. No engine calls; inference-api's decision modules tokenize and run the passes over it. The profile and heads stay in inference-nn and the model crates
- `crates/inference-nn/` - Model-facing building blocks: layers, attention and its metadata, KV/paged caches, GDN, MoE, device mapping, the loader traits with their sizing and placement helpers (`loaders`), and the CUDA/Metal kernels behind them
- `crates/inference-cli/` - The `inference` binary (run, serve, agent, bench, quantize, uqff, tune, doctor, login, cache, from-config, update, uninstall, completions). A downstream consumer: it depends on inference-api and the server crates, never on core
- `crates/inference-api/` - The engine surface with no HTTP: OpenAI request/response types, request parsing and dispatch, chat as an engine operation, the server/engine builder. The HTTP server builds on it and the C ABI exposes it; add engine features here, not in the server
- `crates/inference-jobs/` - Long GPU work queued beside the engine: world generation and reconstruction jobs, their records and events (`JobQueue`, shared by server-core and the CLI). It places and leases devices through the engine's device operations; server-level work (#701), so not in `Engine`, the C ABI or the SDK
- `crates/inference-chat-protocols/` - Chat protocols a server offers over the engine's chat operation (Anthropic Messages, OpenAI Responses): translations onto `Engine::chat`/`chat_stream`/`chat_events` and back. Server-level work (#701), so not in `Engine` or the C ABI; server-core uses it
- `crates/inference-http/` - HTTP building blocks the server and the web UI share, below both so they build side by side: error envelopes and JSON extraction (`handler_core`), API keys and sessions (`auth`), the observability middleware (`metrics`), SSE stream outcomes, the route names (`route_registry`), the TCP listener, the UI uploads directory and the body limit. Server-core re-exports its modules under the same names
- `crates/inference-server-core/` - HTTP framing over `inference_api::Engine`: routes, SSE, the MCP server, over `inference-http`'s auth and metrics. Each request acts through the `Engine` scoped to its owner; engine logic belongs in inference-api. Like the web UI and the C ABI it depends on inference-api, not core (core is a dev-dependency for its tests)
- `crates/inference-webui/` - The chat web UI `serve` mounts at `/ui`: its HTTP handlers over the engine (on `inference-http`, not server-core), the Svelte source (`webui/`) and the built bundle it embeds (`static/`, rebuilt with `npm run build` in `webui/`)
- `crates/inference/` - Rust SDK: builders that produce an `EngineSpec`, request builders that produce a `ChatCompletionRequest`, and `Model`, which wraps `inference_api::Engine` (and derefs to it). It depends on inference-api, never on core; a type the SDK needs from core is re-exported through `inference_api::sdk`
- `crates/inference-vision/` - Image processing utilities
- `crates/inference-quant/` - Quantization implementations (ISQ, GGUF, GPTQ, etc.)
- `crates/inference-paged-attn/` - PagedAttention implementation
- `crates/inference-audio/` - Audio processing
- `crates/inference-agent/` - The agent layer: the tool-calling loop over the engine (registered tools, MCP, code execution, files, web search and its ranking). Core's `AgentRunner` is the seam; engine builders install `inference_agent::runner()`, and without one the engine rejects agentic requests
- `crates/inference-coder/` - The coding agent behind `inference agent`: a client-side tool loop (read, write, edit, bash, grep, glob) with permissions and JSONL sessions, over `inference_api::Engine` or an OpenAI-compatible server through one `ChatBackend` trait. It depends on inference-api, never on core
- `crates/inference-selection/` - Which model and quant to load and what fits this machine, above core: `ModelSelected` and the loader it builds, quant/GGUF/UQFF discovery, auto-tuning, paged KV planning and the doctor. Core's `LoaderSource` is the seam its reload path rebuilds loaders through
- `crates/inference-gguf/` - GGUF to Hugging Face translation below core: config synthesis from GGUF metadata, tensor-name bindings per architecture, and the GGUF tokenizer. The pipelines that run GGUF models stay in core
- `crates/inference-mcp/` - Model Context Protocol client
- `crates/inference-protocol/` - The wire protocol with no candle dependency (so it compiles alongside the kernel builds): request options, response bodies, tool types with their call parsers and grammars, reasoning parsers, chat templates (rendering messages into prompt text; EOS detection and `generation_config.json` stay in core), image response encoding, files. Core re-exports it; the engine-internal `Request`/`Response` channel types stay in core
- `crates/inference-recon/` - 3D reconstruction and world generation (WorldMirror, WorldStereo-2, Gaussian splats) that `inference-jobs` runs
- `crates/inference-layout/` - Document layout detection (PP-DocLayoutV3) with custom CPU/CUDA kernels
- `crates/inference-ffi/` - C ABI (`libinference_ffi`, header `include/inference.h`) for bindings in other languages. `tests/integration/engine_coverage.rs` fails when a public `Engine` method has no ABI entry and no listed reason
- `crates/inference-code-exec/` - The Python code-execution tool the agent layer runs
- `crates/inference-sandbox/` - OS-level sandboxing for the subprocesses tools spawn
- `crates/inference-macros/` - Proc macros for defining tools
- `crates/inference-json/` - JSON decoding through shared per-field helpers (`FromJson`), cheaper to compile than serde's per-type visitors; `#[derive(FromJson)]` (`inference-json-derive`) reads the type's `#[serde]` attributes and also implements `Deserialize` through a `Value`, so swapping `Deserialize` for `inference_json::FromJson` in a derive list is the whole migration
- `crates/inference-tensor/` - The tensor layer every crate builds on (`Tensor`, devices, CPU/CUDA/Metal backends, quantized storage, safetensors/pickle/npy) with neural-net building blocks under `nn`; derived from candle-core and candle-nn, owned here (its README lists what changed)
- `crates/inference-tensor-kernels/` - The CUDA kernels inference-tensor's backend loads, built into SASS fatbins under the `cuda` feature
- `crates/inference-flash-attn-v3/` - FlashAttention-3 for Hopper prefill, from candle-flash-attn-v3; excluded from `--workspace` builds (its sm90 CUTLASS instances are heavy), built by inference-nn's `flash-attn-v3` feature
- `crates/inference-fattn/` - Flash attention kernels (llama.cpp's fattn): prefill, packed, paged and fp8 attention for every CUDA build
- `crates/inference-kernel-build/` - Build-time CUDA (nvcc) compilation for the kernel crates' `build.rs`, derived from cudaforge (its README lists what changed)
- `crates/inference-metal-compile/` - Build-time Metal shader compilation for the kernel crates
- `crates/inference-vulkan/` - Vulkan compute kernels (SPIR-V that `build.rs` compiles with `glslc`) and the `Context` that builds them, on `vulkan-kernel-kit`. All behind its `vulkan` feature (the crate is empty without it); no dependency on inference-tensor. Design and runs: `docs/investigations/vulkan_backend_investigation.md`
- `crates/vulkan-kernel-kit/` - The Vulkan runtime under inference-vulkan, meant to leave the workspace (`docs/proposals/vulkan_kernel_framework.md`): device, streams with hazard tracking, the stream-ordered pool, capture and replay, pipelines and their cache, the profiler (`VULKAN_KIT_PROFILE`). It names no `inference-*` crate (`--vulkan` checks) and no models; its device tests are behind `device-tests`
- `bindings/csharp/` - .NET bindings over the C ABI (`InferenceRs.slnx`, with an Avalonia demo app in `examples/AvaloniaDemo` that the solution build checks); its P/Invoke declarations (`Native/NativeMethods.g.cs`) and Python's ctypes table are generated from `include/inference.h` by `python3 bindings/scripts/generate_native.py` (also in `make docs-regen`): after changing the header, rerun it; a Python test fails while either is stale
- `bindings/python/` - the Python SDK: a pure-Python ctypes package over the C ABI (`inference_rs`), whose `_native.py` signature table is generated as above; `scripts/release/build_wheels.py` builds wheels that bundle the library. Its typed classes (`inference_rs/types.py`) are generated from `docs/openapi.json`: after regenerating that, run `python3 bindings/python/scripts/generate_types.py`
- Kernel sources live in `<crate>/kernels/{cuda,metal}/` and are built ahead of time, never with NVRTC at runtime; each kernel crate's `third_party/README.md` records upstream provenance and license.

### Key Design Patterns

1. **Pipeline Architecture**: All models implement the `Pipeline` trait in `crates/inference-core/src/pipeline/mod.rs`. Text and multimodal decoders (from safetensors, GGUF or UQFF) run in one `DecoderPipeline` (`pipeline/decoder.rs`) over a `DecoderModel` enum, with the state in `DecoderCore`; embedding, speech, diffusion and GGML models have their own pipelines.

2. **Model Loading**: Models are loaded through `Loader` traits that handle different formats and quantizations. See `crates/inference-core/src/pipeline/loaders/mod.rs` (the `Loader` trait) and `pipeline/loading.rs`.

3. **Request Handling**: Clients (the server, web UI, CLI and C ABI) call `inference_api::Engine`; it sends requests over core's channels to the per-model engine loops in `crates/inference-core/src/engine/mod.rs`. Core state (`Engine::state()`) is private to inference-api.

4. **Device Management**: Automatic and manual device mapping for multi-GPU setups handled in `crates/inference-nn/src/device_map/`.

### Adding New Features

When adding new model architectures:
1. Implement the model in its family crate, `crates/inference-models-<family>/`, with its input processor (`<model>/inputs_processor.rs`); its processor factory goes in core's `crates/inference-core/src/vision_models/<model>/processor.rs`, beside a module that re-exports the model
2. Add its loader beside the model in `crates/inference-models-<family>/src/loaders/` and list it in that crate's `inference_nn::boxed_loaders!`, so its vtable and trait defaults compile there. A multimodal loader's `MultimodalProcessorFactory` impl stays in core's `vision_models/<model>/processor.rs`, written with `processor_factory!`; unless the model needs its own `Processor` methods, it returns `media_processor(inputs processor, special tokens, template action)`.
3. Add one row to `normal_loader_table!` (or `multimodal_loader_table!`) in `crates/inference-nn/src/loaders/types.rs`. The row gives
   the CLI name, the HF class, the `model_type` (text only) and the loader. inference-nn expands the enum variant, parsing, display and
   HF detection from it, and core expands its feature-gated loader dispatch from the same row. Embedding loaders are listed by hand in
   `EmbeddingLoaderType` (`embedding_loaders/mod.rs`).
4. Add the GGUF bindings in `crates/inference-gguf/src/` if the model loads from GGUF
5. If the model runs f32 matmuls on the CPU, try bf16 first: `scripts/bf16_check.sh` runs it with and without bf16 matmul inputs on a long input (minutes of audio, thousands of tokens) and compares by the model's own measure. A model that passes sets `GeneralMetadata::bf16_matmuls` in its loader; one that fails stays f32, with the result noted beside the setting. Existing models stay f32 until measured the same way.

When adding new quantization methods:
1. Implement in `crates/inference-quant/src/`
2. Add to quantization loading logic in pipelines
3. Update documentation in `docs/src/content/docs/reference/quantization-types.md`

### Important Files to Know

- `crates/inference-core/src/engine/mod.rs` - Main engine orchestration
- `crates/inference-core/src/pipeline/mod.rs` - Pipeline trait and common logic
- `crates/inference-http/src/route_registry.rs` - HTTP API endpoints (routes wired in `inference_server_router_builder.rs`)
- `bindings/python/inference_rs/_typed.py` - Python SDK entry point (`Engine`)
- `examples/rust/` - Rust SDK examples (`inference-examples`, not a default member: build with `-p inference-examples --example <name>`)

### Pull Requests

Never include a "Test plan" section in PR descriptions.

### Code Style (Extremely important & convention for this codebase)

**Comments.** Default to none. Only add when the *why* isn't obvious from the code: hidden constraints, invariants, surprising edge cases, references to a spec/HF source. Never paraphrase what the next line does, never restate the function name, never narrate steps.

- Multi-line comments are discouraged in code, and only really allowed in documentation or where they are the best way to communicate information.
- Code comments should be one line each, up to ~120 cols. No multi-paragraph `///` blocks, no bulleted lists in doc comments, no `// === Section ===` or `// ── Section ──` banners.
- Tone for inline code comments should be terse, casual, and never explaining what the code directly below does.
- Only include code comments if they add new information, and never just for the sake of it.

- Unless otherwise instructed, use ASCII only. No em-dashes (`—`), en-dashes (`–`), ellipses (`…`), smart quotes, or box-drawing characters. Do not use `--`. It's ok to use `...`, `"`, `'` when appropriate.
- Don't reference the current task / PR / fix / commit in comments — that belongs in the PR description and rots as the codebase evolves.
- Trailing inline annotations like `// already sent above` are fine when terse.

**Magic values.** Hoist durations, sizes, sentinels, and other constants to named `const`s at the top of the file. A sentinel value that crosses module boundaries (e.g. one place sets `Some(0)`, another checks for it) must be a `pub const`, not a literal both sides happen to share.

**Function shape.** When a function passes 6+ args, prefer wrapping the invariants in a small context struct (e.g. `DispatchCtx<'a>`). Don't add error handling, fallbacks, or validation for scenarios that can't actually occur — trust internal code and framework guarantees. Don't add backwards-compatibility shims unless explicitly asked.

**Generic entry points.** Release builds compile a generic function again in every crate that calls it. In the crates others build on (tensor, nn, quant), keep a public generic function's generic part to converting its arguments, then call a non-generic body (`fn reshape<S: ShapeWithOneHole>` converts the shape and calls `reshape_to(Shape)`). The same goes for an op that differs only in data, such as a kernel name: pass the data, don't make it a type parameter. `--size` reports the copies.

### Testing Approach

You should *always* run `cargo check`/`cargo c` before returning to make sure code compiles. If code does not compile, only make edits.

Avoid returning TODOs.

- Unit tests are colocated with source files
- Integration tests in `tests/` directories
- `scripts/local_ci.sh --tests` (CPU), `--cuda` (GPU) and `--metal` (macOS) run the whole workspace suite. Narrow with a test-name filter only for quick iteration, and keep the same features.
- CUDA kernel sets (quant, fattn, nn, paged attention, and one quant library per GGUF type from `kernels/cuda/*/*_instance_<type>.cu`, opened when a layer of that type is placed on a GPU) are shared libraries opened at runtime through `inference_tensor::kernel_library!` (#425): dev builds keep them under `target/debug/cuda-kernels` (one copy for every variant and test binary), release-type builds in `~/.cache/inference-rs/kernels/built`, and each build records its path; every build links one copy per GPU arch into `sm<arch>/` dirs, and the loader takes the highest arch every visible GPU runs. Packages ship them in a `kernels/` dir beside the library; `scripts/release/package_kernels.py` lays a release build out per arch with a checksummed manifest, and a library found nowhere downloads from the release (core's `kernel_fetch`, into `~/.cache/inference-rs/kernels/<version>/`). The CUTLASS sm90/sm121 extras still link statically.
- Put build env (CC/CXX/NVCC) and model paths (INFERENCE_TEST_*) in `~/.cargo/config.toml` `[env]`, not on the command line: build scripts track them, and changing one rebuilds the dependency tree.
- Tests run under cargo-nextest (one process per test; see `.config/nextest.toml` for the GPU group sized by VRAM). It is required for `--features cuda`: plain `cargo test` shares one CUDA context across a binary's tests, so the memory-pool tests interfere. Install: `curl -LsSf https://get.nexte.st/latest/linux | tar zxf - -C ~/.cargo/bin`, `/mac` on macOS.
- Real-checkpoint tests are deep checks, not part of `local_ci.sh`: they form the `deep` nextest profile, which `scripts/deep_checks.sh` runs on request. Parity against another implementation verifies an adoption once (a reference that needs the other project's build goes in a `scripts/*_parity.sh`, like `gguf_perplexity_parity.sh`). Engine behavior is tested on tiny random-weight checkpoints built at test time (see `crates/inference/tests/integration/paddleocr_vl_tiny.rs`).
- Each crate's integration tests are modules of one binary, `tests/integration/main.rs`, since a binary per file re-monomorphizes and links the whole stack. Add a test file there as a `mod`; nextest selects it by `package(<crate>) & test(/^<module>::/)`.
- GPU tests use `skip_without_cuda!()` instead of `#[ignore]`, so `--features cuda` runs them wherever a device exists. Keep `#[ignore]` for hardware this suite can't assume (SM90, SM121, cuTile), benchmarks, and tests that write files.
- Each GPU test process costs ~0.12 s of CUDA context creation, which the driver serializes, so the CUDA suite's wall follows the number of GPU processes. Small kernel tests in a module run as cases of one test: drop the case's `#[test]` and list it in the module's `inference_tensor::gpu_cases!(cuda_cases, [...])`, which runs each case and fails naming every failing one (`INFERENCE_TEST_CASE=<substring>` runs only matching cases). A case left unlisted is dead code, which clippy rejects. Vulkan tests group the same way, as `vulkan_cases`: each process loads every pipeline (0.6 s alone, 2 s beside others). Cases that set the environment, capture, or need their own context stay tests.
- A model test module's tests share one process the same way, run concurrently: list each `async fn` case with its measured peak VRAM (MiB, alone) in `concurrent_cases!(concurrent_cases, [...])` (`tests/support/concurrent_cases.rs`), which runs them as tasks within a per-process VRAM budget. Keep a test as its own `#[tokio::test]` when it touches process-global state (a metrics recorder, `disable_graphs` or other environment, the device's free memory) or its future is not `Send`.
- A check worth running by hand is a test worth committing.
- Python tests run from the checkout against `target/debug`; `scripts/local_ci.sh --bindings` builds the library and runs them

### Common Pitfalls

1. **Feature Flags**: Many features are gated behind Cargo features. Always check what features are needed for your use case.
2. **Device Indices**: CUDA device selection uses 0-based indexing
3. **Chat Templates**: Models may need specific chat templates - check `chat_templates/` directory
4. **Quantization**: Different quantization methods have different hardware requirements
5. **Never use `Tensor::{from_vec,arange}` in hot loops**: `Tensor::{from_vec,arange}` with a GPU device causes a CPU-to-GPU sync. If you need a small tensor on GPU during forward, either precompute it at model init or start of forward pass.

6. **CUDA graph capture shares the process**: engines in one process share the CUDA context, and CUDA rejects some calls while any stream of it captures; on another thread they fail or, worse, succeed while invalidating the capture (a module unload, a cuBLAS/cuRAND/cuDNN handle destroy, a context synchronize, a memory pool trim or attribute change, peer access setup). Hold `inference_tensor::cuda_backend::capture_scope()` from before `begin_capture` until the capture ends, and `context_wide_scope()` around any such call (cudarc's module and library handle drops already do).

### Vision/Audio Model Pitfalls

7. **Vision encoder attention must be bidirectional (non-causal)**:  `Sdpa.run_attention` with `flash_params: None` defaults to `causal = seq_len > 1` on the CUDA flash path, which silently breaks vision/audio encoders. Always pass `Some(&FlashParams::empty(false))` for any encoder that needs bidirectional attention. Its empty cumulative sequence lengths make the flash backend take the non-varlen kernel path, so the forward pass allocates no tensors.

8. **`torch.bucketize(right=True)` requires `Ok(i) => i + 1`**: Rust's `binary_search_by` returns `Ok(i)` at the found position (bisect_left semantics). For `right=True` (bisect_right), you must use `Ok(i) => i + 1` to insert after equal elements. `Err(i) => i` is correct for both.

9. **Mistral `consolidated.safetensors` stores Q/K weights with interleaved head dimensions**: When loading from Mistral-native `consolidated.safetensors` (as opposed to HF-converted `model.safetensors`), the Q and K projection weights use an interleaved layout within each head: `[x0, x_{d/2}, x1, x_{d/2+1}, ...]` instead of the sequential HF layout `[x0, x1, ..., x_{d/2-1}, x_{d/2}, ...]`. This means you must use `is_gptx=false` (GPT-J/adjacent-pair style) for `RotaryEmbedding`, NOT `is_gptx=true` (GPT-NeoX/half-split style). Using the wrong RoPE style produces completely wrong attention outputs (cosine similarity ~0.02 with reference). To diagnose: compare a Q or K weight tensor between `consolidated.safetensors` and `model.safetensors` — if they differ (cosine ~0.02), apply the un-interleave: `reshape(n_heads, head_dim/2, 2, dim).permute(0,2,1,3)` and verify cosine ~1.0.

10. **Causal Conv1d padding formula**: For causal convolution (left-pad only, no right-pad), the correct left padding is `effective_kernel_size - stride`, NOT `(kernel_size - 1) * dilation` (which is the total padding for non-causal). For example, with kernel_size=3, stride=2, dilation=1: left_pad = 3 - 2 = 1, not 2. Verify against the HF model's `VoxtralRealtimeCausalConv1d` or equivalent source.

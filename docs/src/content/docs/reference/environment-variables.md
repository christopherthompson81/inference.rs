---
title: Environment variables
description: Environment variables read by inference at build time or runtime.
---

User-facing environment variables read by `inference` or its build scripts. Standard Cargo build variables such as `OUT_DIR` and `TARGET` are omitted.

## Hugging Face

| Variable | Purpose |
|---|---|
| `HF_HOME` | Root of the Hugging Face cache. Default `~/.cache/huggingface`. |
| `HF_HUB_CACHE` | Hugging Face hub cache location. |
| `HF_TOKEN` | Auth token. Overrides any token saved by `inference login` at `$HF_HOME/token`. |
| `HF_HUB_TOKEN` | Auth token fallback when `HF_TOKEN` is not set. |
| `HF_ENDPOINT` | Hub base URL for ranged file reads and FLUX downloads. Default `https://huggingface.co`. Model downloads and repository listings don't use it yet, so it is not enough to point everything at a mirror. |
| `HF_HUB_OFFLINE` | Set to `1`/`true`/`yes`/`on` to disable all Hugging Face Hub network calls. Files and listings are then served only from `$HF_HUB_CACHE`/`$HF_HOME/hub`, and a missing file errors out. Also skips the `inference doctor` connectivity check. |

If `--token-source env:NAME` is used, inference.rs reads the environment variable named by `NAME` as the token source.

For the offline workflow (pre-downloading models, local paths), see [run models](/guides/models/run-any-model/).

## Logging

| Variable | Purpose |
|---|---|
| `RUST_LOG` | Override the `tracing` log filter. Examples: `inference_core=debug,tower_http=info`, `trace`. CLI users can usually use `-v` or `-vv` instead. |
| `INFERENCE_RS_DEBUG` | `INFERENCE_RS_DEBUG=1` enables extra debug-level engine tracing. |

## Quantization and loading

| Variable | Purpose |
|---|---|
| `INFERENCE_RS_NO_MMAP` | `INFERENCE_RS_NO_MMAP=1` loads safetensors without mmap. |
| `INFERENCE_RS_ISQ_SINGLETHREAD` | If set, runs [ISQ (in-situ quantization)](/reference/quantization-types/) single-threaded. |
| `INFERENCE_RS_REQUIRE_PAGED_ATTN` | If set, a load that asks for [paged attention](/guides/perf/paged-attention/) where this build cannot serve it fails instead of going on without it, as the Metal test suite wants. |

## CPU runtime

| Variable | Purpose |
|---|---|
| `RAYON_NUM_THREADS` | Sets the default CPU worker count used by Candle and Rayon-backed CPU kernels unless a more specific variable is set. |
| `CANDLE_NUM_THREADS` | Sets Candle's CPU worker count. This overrides the fallback from `RAYON_NUM_THREADS` for Candle's own thread pools. |
| `CANDLE_CPU_MASK` | Linux only. Pins CPU worker threads to a cpulist such as `15-19` or `5-9,15-19`. If no explicit thread-count variable is set, the mask size also becomes the default worker count. |
| `CANDLE_CPU_AFFINITY` | Linux only. Set to `1` to try Candle's automatic high-capacity CPU affinity mask on heterogeneous CPUs. Default is off. |
| `INFERENCE_RS_CPU_KV_F32` | Set (to anything but `0`) to keep the CPU KV cache in f32 where it would otherwise use f16 (on CPUs with fast f16 support). |
| `INFERENCE_RS_FORCE_AVX2` | Set to `1` to use the AVX2 attention kernels on a CPU that also has AVX-512. |
| `CANDLE_BARRIER_POOL_SPIN_LIMIT` | Advanced CPU tuning. Overrides the spin count used by Candle's persistent barrier pool before worker threads park. |
| `INFERENCE_CPU_NO_BF16` | Keeps large CPU f32 matmuls in f32 for the models that opt into bf16 inputs. On a CPU with AVX-512 BF16, a model measured to hold its outputs under them (Parakeet's offline encoder, the Nemotron-3 diarizer) runs its f32 matmuls of 2^26 multiply-adds or more and 256 or more output columns with bf16 inputs and f32 sums, at about twice the rate. |
| `INFERENCE_CPU_BF16` | Lets every model's CPU forward take bf16 matmul inputs as above, to measure a model not yet opted in (`scripts/bf16_check.sh`). |
| `INFERENCE_CPU_EXACT` | Set to `1` for the CPU's reference path, to check a GPU backend or a faster CPU kernel against. Quantized weights run without rounding activations: each matmul dequantizes its weight and multiplies in f32, and bf16 matmul inputs are off. In f16 and bf16, each matmul, convolution, pooling, sum, mean, softmax and RMS norm runs in f32 and rounds its result once (by default, an ARM CPU with FP16 sums f16 products in f16). Slow (about 3 times slower scoring a 0.6B Q4_K_M). Use the dtype of the run you check: `--dtype f16` for an f16 one, `--dtype f32` for the most accurate reference. The KV cache stays in the run's dtype, without `INFERENCE_RS_CPU_KV_F32`. |
| `INFERENCE_CPU_GEMM_SMT` | Set to `0` to keep large CPU f32 matmuls on one thread per physical core. On a CPU with SMT (more logical CPUs than physical cores), they run on every logical CPU by default, as does the fused relative-position attention without AVX-512 BF16: an i7-10700K's large products ran 30-70 % faster. Ignored when `RAYON_NUM_THREADS` is set. |

See [CPU threads and affinity](/guides/perf/throughput-tuning/#cpu-threads-and-affinity) for examples.

## Sandbox

| Variable | Purpose |
|---|---|
| `INFERENCE_RS_SANDBOX` | `auto`, `on`, or `off`. Overrides the sandbox only when the resolved mode is `auto`; `on` and `off` in CLI/TOML win. See [sandbox reference](/reference/sandbox/). |
| `INFERENCE_RS_MAX_OUTPUT_BYTES` | Largest file, in bytes, that code execution or the shell surfaces as an output; a larger one comes back as an error placeholder. Default 256 MiB. |

## Server and UI

| Variable | Purpose |
|---|---|
| `MCP_CONFIG_PATH` | [MCP (Model Context Protocol)](/guides/agents/connect-mcp-server/) client configuration path used when `--mcp-config` is not passed. |
| `INFERENCE_RS_API_KEY` | One more API key for `serve`, owned by `default`, alongside any in `--api-keys-file`. With either, every request but `/health` must carry a key. See [authentication](/reference/http-api/#authentication). |
| `KEEP_ALIVE_INTERVAL` | SSE (Server-Sent Events) keep-alive interval in milliseconds. Falls back to the default if missing or invalid. |
| `INFERENCE_RS_ALLOW_RUNTIME_LORA_UPDATING` | Set to `1`, `true`, `yes`, or `on` to enable runtime LoRA load and unload endpoints. Disabled by default; the read-only route remains registered, but the target model must have a dynamic LoRA runtime. See [LoRA adapters](/guides/customize/lora-adapters/#enable-http-mutation). |
| `INFERENCE_RS_LORA_ADAPTER_ROOT` | Canonical directory root allowed for runtime LoRA adapter paths. Use this whenever runtime LoRA updating is enabled in production. |
| `XDG_CACHE_HOME` | Base cache directory for web UI state. The UI uses `$XDG_CACHE_HOME/inference`. |
| `HOME` | Fallback for web UI cache path when `XDG_CACHE_HOME` is not set. |

## CUDA kernel libraries

CUDA builds load their kernels at runtime from separate shared libraries (`libinferencequant.so`, `libinferencefattn.so`,
`libinferencenn.so`, `libinferencepagedattention.so`), plus one per GGUF quantization type (`libinferencequant_q4_k.so`,
`libinferencequant_iq2_xs.so`, ...), opened only when a model holds weights of that type. Each GPU architecture has its
own copy, in an `sm<arch>/` directory (`sm86/`, `sm90a/`). The loader opens the copy of the architecture this build
compiled for the GPU (`sm86` for an RTX 30, and also for an RTX 40 in a build without `89`), looking in
`$INFERENCE_KERNEL_DIR`, the directory of the binary or library that loads them, its `kernels/` directory and the
directory the build put them in, in that order. A missing one fails model loading with an error naming it. A process
loads one copy, so the visible GPUs must need the same architecture; on a machine with mixed GPUs, set
`CUDA_VISIBLE_DEVICES` to GPUs of one architecture.

A library found in none of those places is downloaded from the GitHub release of this version, checked against the
release's manifest (`kernels-cu<major>.json`: the build id this binary expects and the file's SHA-256), and kept in
`~/.cache/inference-rs/kernels/<version>/sm<arch>/`, the last place the loader looks. A binary built from source finds
its kernels where its build put them, since no release carries kernels of its build. `inference kernels fetch`
downloads them ahead of time for a machine that will be offline (run it on that machine, with its GPU visible).
`inference kernels prune` removes other versions' downloads, partial downloads a day old, and build dirs no binary has
opened a library from for 30 days and no running process holds; a binary built with `cargo install` whose build dir it
removed must be reinstalled.

| Variable | Purpose |
|---|---|
| `INFERENCE_KERNEL_DIR` | Directory holding the kernel libraries; searched first. |
| `INFERENCE_KERNEL_CACHE` | Where downloaded kernel libraries are kept, as `<dir>/<version>/sm<arch>/`. Default `$XDG_CACHE_HOME/inference-rs/kernels`, else `~/.cache/inference-rs/kernels`. |
| `INFERENCE_KERNEL_URL` | Where kernel libraries and their manifest download from, instead of this version's GitHub release: an `https` mirror, or plain `http` to this machine (`127.0.0.1`, `localhost`) for testing. |
| `INFERENCE_KERNEL_DOWNLOAD` | `0` stops kernel libraries from downloading; a missing one is then an error. |
| `INFERENCE_KERNEL_BUILD_CACHE` | Build time. Where release-type builds (`cargo install`, wheels) keep the kernel libraries they build. Default `$XDG_CACHE_HOME/inference-rs/kernels/built`, else `~/.cache/inference-rs/kernels/built`. Dev builds use `target/debug/cuda-kernels`. |

## CUDA acceleration

| Variable | Purpose |
|---|---|
| `INFERENCE_RS_CUDA_PHASE_TIMINGS` | Set to `1` or `true` to log per-phase CUDA latencies (component, batch, rows) at info level. For debugging: it synchronizes the stream at every timed phase. |
| `INFERENCE_RS_CUDA_GRAPHS` | CUDA graph acceleration is enabled by default when supported. Set to `0`, `false`, `no`, or `off` to disable. See [CUDA graphs](/guides/perf/paged-attention/#cuda-graphs). |
| `INFERENCE_RS_DFLASH_ADAPTIVE` | Set to `1` or `true` to use full DFlash draft depth for batches up to 2 and depth 1 above that. Only applies when `--mtp-n-predict` is not set. |
| `INFERENCE_RS_GDN_DECODE_KERNEL` | Overrides the CUDA GDN decode kernel for benchmarking or troubleshooting. Accepted values are `auto` (default), `baseline`, `cooperative`, `pipelined`, `vmajor4`, and `vmajor32`; an incompatible forced kernel returns an error. The value-major kernels need compute capability 8.0 or newer. |
| `INFERENCE_RS_GDN_PREFILL_KERNEL` | Overrides the CUDA GDN prefill kernel. Accepted values are `auto` (default), `vmajor1`, `vmajor2`, `vmajor4`, `vmajor8`, `chunked` (64-token chunks, picked automatically from 48 tokens), `cutile` (cuTile builds, head dim 128), and `flashinfer-sm90` (Hopper builds only). |
| `INFERENCE_RS_FP8_SM90_PROVIDER` | Selects the SM90 provider for compatible 128x128 blockwise FP8 weights. DeepGEMM decode is selected automatically on Linux with CUDA 12.8 or newer; set `cutlass` to disable it, or `deepgemm`/`auto` to select it explicitly. Kernels are prepared before graph capture, with clean CUTLASS fallback when JIT or cache preparation is unavailable. |
| `INFERENCE_RS_DEEPGEMM_CACHE_DIR` | Overrides the owner-private, content-versioned DeepGEMM cubin and JIT-header cache. Defaults below `XDG_CACHE_HOME`, then `~/.cache`. |
| `INFERENCE_RS_DEEPGEMM_NVCC` | Path to the `nvcc` executable used only when a DeepGEMM kernel is absent from the cache. A populated cache does not require runtime `nvcc`. |
| `INFERENCE_RS_NO_MLA` | Disables MLA acceleration for DeepSeek V2/V3 when set to `1`. Use only for compatibility troubleshooting. |
| `INFERENCE_RS_GGUF_AFFINE_BACKEND` | Set to `on` to speed up GGUF matmuls at batch sizes of 8 or more. Off by default because it keeps a second copy of the quantized weights, taking that memory from the KV cache. Worth enabling for production serving with high concurrency. |
| `INFERENCE_RS_MOE_BACKEND` | Overrides the MoE experts backend. `fused` (also `native`, `legacy`, `wmma`) selects the fused CUDA kernels, `cutile` the cuTile grouped GEMM, `cutlass` the CUTLASS grouped GEMM, and `fast` the gather-based path used on Metal, CPU, and ISQ. Unset, the fastest eligible backend is chosen; on cuTile builds, checkpoints whose experts carry 128x128 block-FP8 scales use the cuTile blockwise FP8 grouped GEMM unless `fast` is forced. |
| `INFERENCE_RS_CUTILE_TUNE` | Controls the cuTile kernel autotuner that runs during warmup on cuTile builds. `auto` (default) reuses a persisted tuning record whose provenance (kernel source, GPU architecture, candidate set) matches and measures candidate configs for each registered kernel shape (MoE experts, FP8 GEMMs, routed LoRA) otherwise, `force` re-measures, and `off` uses the built-in policies. |
| `INFERENCE_RS_CUTILE_TUNE_CACHE` | Directory holding the autotuner's records, one JSON file per kernel, shape, and GPU model. Defaults to `cutile_tune` under `XDG_CACHE_HOME/inference`, then `~/.cache/inference`. |
| `CUDA_TOOLKIT_PATH` | CUDA toolkit root used by cuTile for headers, `tileiras`, and Tile IR bytecode compatibility. Recommended when multiple CUDA toolkits are installed. |
| `CUTILE_TILEIRAS_PATH` | Path to a specific `tileiras` executable. Takes precedence over `CUDA_TOOLKIT_PATH` and automatic discovery. |
| `CUTILE_SETUP_DIAGNOSTICS` | Set to `1` to print cuTile toolkit and `tileiras` discovery diagnostics. |
| `CUTILE_JIT_LOG` | Set to `1` to print cuTile JIT and persistent-cache diagnostics. |
| `CUTILE_JIT_TIMING` | If set, prints per-stage cuTile compilation timings and bounds-check placement counts. |
| `CUTILE_BYTECODE_VERSION` | Advanced override for the emitted Tile IR bytecode version, such as `13.2`. Normally inferred from the selected toolkit or `tileiras`. |

## Multi-GPU and multi-node

| Variable | Purpose |
|---|---|
| `INFERENCE_RS_NO_NCCL` | Disables NCCL for single-machine multi-GPU inference when set to `1`. Also set this for ring deployments when the binary includes NCCL. |
| `INFERENCE_RS_MN_GLOBAL_WORLD_SIZE` | Total NCCL tensor-parallel world size across nodes. Presence of this variable enables multi-node NCCL mode. |
| `INFERENCE_RS_MN_LOCAL_WORLD_SIZE` | Local NCCL tensor-parallel size contributed by each node. |
| `INFERENCE_RS_MN_HEAD_NUM_WORKERS` | Set on the head node: number of worker nodes. |
| `INFERENCE_RS_MN_HEAD_PORT` | Set on the head node: listening port for worker connections. |
| `INFERENCE_RS_MN_WORKER_SERVER_ADDR` | Set on worker nodes: address of the head node. |
| `INFERENCE_RS_MN_WORKER_ID` | Set on worker nodes: worker index (0-based). |
| `RING_CONFIG` | Path to the ring backend JSON config. Setting it selects the ring backend when built with the `ring` feature. If the binary also has `nccl`, set `INFERENCE_RS_NO_NCCL=1` as well. |

See the [distributed inference guide](/guides/perf/distributed-inference/) for use.

## GPU memory

| Variable | Purpose |
|---|---|
| `INFERENCE_RS_IGPU_MEMORY_FRACTION` | Fraction of integrated GPU memory usable on CUDA systems with iGPUs. Default 0.75. |

## Build-time

These are read by build scripts, not at runtime.

| Variable | Purpose |
|---|---|
| `INFERENCE_RS_METAL_PRECOMPILE` | `INFERENCE_RS_METAL_PRECOMPILE=0` skips Metal kernel precompilation at build time; kernels are compiled at runtime on first use. Also accepts `false`, `no`, and `off`. |
| `INFERENCE_RS_METAL_PLATFORMS` | Limits which Metal platform metallibs are precompiled. Accepts comma-separated `macos`, `ios`, `tvos`, or `all`; defaults to all platforms. For local macOS development, use `INFERENCE_RS_METAL_PLATFORMS=macos`. |
| `CUDA_NVCC_FLAGS` | Extra compiler options passed to CUDA builds. |
| `INFERENCE_RS_INSTALL_TAG` | Pins the installers to a specific release tag (e.g. `v0.9.2`): the prebuilt is downloaded from that release, and a source build checks out that git tag. Default is the latest stable release (prebuilt) or latest `master` (source). |
| `INFERENCE_RS_INSTALL_FROM_SOURCE` | `INFERENCE_RS_INSTALL_FROM_SOURCE=1` makes the shell and PowerShell installers skip the prebuilt download and build from the latest `master` (bleeding edge) instead of the latest stable release. |
| `INFERENCE_RS_INSTALL_NCCL` | `INFERENCE_RS_INSTALL_NCCL=1` forces the shell and PowerShell installers to add the `nccl` feature for CUDA builds even if NCCL is not detected. |
| `INFERENCE_RS_INSTALL_NO_NCCL` | `INFERENCE_RS_INSTALL_NO_NCCL=1` makes the shell and PowerShell installers skip the `nccl` feature. |
| `INFERENCE_RS_INSTALL_ALLOW_CUDA_MISMATCH` | `INFERENCE_RS_INSTALL_ALLOW_CUDA_MISMATCH=1` lets a source build continue when local `nvcc` is newer than the CUDA version reported by the NVIDIA driver. |
| `INFERENCE_RS_INSTALL_YES` | `INFERENCE_RS_INSTALL_YES=1` auto-confirms every installer prompt (non-interactive installs for CI/containers; used by `inference update`). |
| `INFERENCE_RS_INSTALL_IGNORE_FFMPEG` | `INFERENCE_RS_INSTALL_IGNORE_FFMPEG=1` skips the installer's FFmpeg step, leaving any existing FFmpeg untouched. |
| `INFERENCE_RS_GIT_REVISION` | Git revision embedded in the binary by the build script. |

## Internal

Not intended for direct use.

| Variable | Purpose |
|---|---|
| `__INFERENCE_RS_DAEMON_INTERNAL` | Set by the engine on spawned worker processes. |

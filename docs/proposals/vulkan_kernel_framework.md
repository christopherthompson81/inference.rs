# Vulkan Kernel Development Framework: proposal and requirements

Status: proposal, 2026-12-10. Scoped as its own project but started inside the inference.rs workspace, to be split out
once it shows a benefit (see "Relation to inference.rs"). inference.rs's Vulkan backend (`crates/inference-vulkan`) is
its first user and the source of most of its first version.

## Why

Bringing Qwen4-35B-A3B to parity on the Vulkan backend took about five days of kernel work. The CUDA backend reached a
comparable state in about a day and a half. The kernels themselves were not the hard part. The time went into finding out
*why* a kernel was slow, and into rebuilding infrastructure CUDA ships with. The log is
`docs/investigations/vulkan_qwen4_speed_investigation.md` (Runs 63-70). The concrete costs:

| What happened on Vulkan | What CUDA gives instead |
|---|---|
| The exact Q8_0 matvec was ~2x CUDA's time. Finding the cause (uncoalesced f32 activation reads and too few loads in flight per thread) took a series of throwaway probe builds: drop the activation reads, drop the conversions, add `restrict`, stage in shared memory, sweep lanes per block (Run 67) | Nsight Compute names the limiter (memory, latency, occupancy) and the uncoalesced access on the first profile |
| The in-house timestamp profiler has a ~3 us floor per dispatch (a tiny dispatch reads 3.4 us), so per-kernel numbers could not be compared with CUDA's kernel durations (Run 68) | Per-kernel durations with no per-dispatch floor |
| A probe looked 2x faster only because removing a binding removed a barrier; the comparison needed the hazard check forced (Run 68) | Kernels on one stream are ordered by default |
| A microbenchmark read a 2.2 MB weight from L2 and overstated its speed until the bench rotated 8 copies (Run 65) | The same trap exists, but Nsight shows the L2 hit rate |
| Staging copies on a second compute queue slowed every compute kernel; on NVIDIA they ran on the SMs. Only a transfer-only queue uses the copy engines (Run 70) | An async memcpy on its own stream uses a copy engine with no further choice |
| Wide loads from a 16-bit binding need aliased 64- and 128-bit bindings plus alignment branches (`wide_words.glsl`) | Pointers and `reinterpret_cast` to `uint4` |
| Stream ordering, a stream-ordered pool, cross-stream hazards, capture and replay, and per-model streams were all built by hand in `inference-vulkan` | Streams, the caching allocator, and CUDA graphs |
| A driver thread compiling a pipeline in the background crashes at process exit about 3 runs in 4; found with gdb, never fixed (Run 65) | Not observed |

## What exists (2026)

| Effort | What it is | Gap for this use |
|---|---|---|
| [Slang](https://developer.nvidia.com/blog/differentiable-slang-a-shading-language-for-renderers-that-learn/) (NVIDIA, hosted by Khronos) | One source compiled to SPIR-V (Vulkan), CUDA, Metal, D3D and CPU; generics, modules, autodiff | A language only: no profiler, benchmark harness or runtime. Its [2026 slides](https://developer.download.nvidia.com/ProGraphics/nvpro-samples/SlangLab/Slides-2026.pdf) list Vulkan as not yet stable for academic use |
| [CubeCL](https://github.com/tracel-ai/cubecl) (Tracel, behind Burn) | Rust kernels compiled to CUDA, ROCm, Metal and SPIR-V/WGSL through wgpu | Its docs say tensor cores aren't used on its WebGPU path; it is built around its own kernel library more than hand-tuned kernels |
| [rust-gpu](https://rust-gpu.github.io/blog/transition-announcement) | Rust compiled to SPIR-V | Graphics-first; compute is secondary |
| [Rust-CUDA](https://rust-gpu.github.io/blog/2025/08/11/rust-cuda-update), [cuda-oxide and cutile-rs](https://developer.nvidia.com/blog/introducing-cuda-rust-two-tracks-for-writing-gpu-kernels/) | Rust compiled to NVIDIA GPUs | NVIDIA only, so not Vulkan |
| LLVM's [SPIR-V backend](https://www.llvm.org/docs/SPIRVUsage.html), MLIR compilers (IREE), Triton | Compiler infrastructure | The SPIR-V work is mostly the OpenCL flavor; Vulkan's addressing model differs. No Triton Vulkan backend found |
| [nvdriver](https://phoronix.com/news/NVDRIVER-0.1) | A Rust replacement for NVIDIA's kernel module | A different layer: it keeps NVIDIA's userspace compilers, so kernel authoring is unchanged |
| Mesa NVK and its NAK compiler (Rust) | An open Vulkan driver for NVIDIA | Shows what SPIR-V becomes, but is not yet near NVIDIA's own driver in speed |

Every effort above is a language or a compiler. None of them provides the measurement loop (profile, explain, A/B,
verify) or the runtime pieces CUDA ships. That loop is where the Vulkan days went, so it is this project's core.

## Goal

Cut the time from "a correct kernel" to "a kernel near the hardware's limit" on Vulkan to within about 1.5x of the CUDA
equivalent, for compute kernels that read quantized weights (matvecs, tiled matmuls, attention, reductions, copies).

## Requirements

### R1. Measurement without guesswork (highest priority)

1. GPU time per dispatch without the per-dispatch floor. Timestamps go inside a batch of repeated dispatches, and the
   floor is reported separately.
2. Hardware counters through `VK_KHR_performance_query` where the driver exposes them (DRAM bytes, L2 hit rate,
   occupancy, stalls). Elsewhere, a documented hand-off to the vendor tool: Nsight Graphics GPU Trace on NVIDIA, Radeon
   GPU Profiler on AMD.
3. Achieved bandwidth and FLOP rate against the device's measured peaks, from a built-in roofline calibration (copy,
   fill and FMA kernels per device).
4. A limiter verdict per kernel (memory, latency, occupancy, ALU, barrier) from counters, or from the R1.5 probes where
   counters are missing.
5. Automatic probes as a fallback: the same kernel with its activation reads, weight reads or writes stubbed out, run as
   a matrix. This is the manual work of Run 67, automated.
6. Compiler statistics per pipeline from `VK_KHR_pipeline_executable_properties`: registers, spills, shared memory,
   occupancy, and ISA text where the driver gives it (RADV does).

### R2. A benchmark harness that cannot fool you

1. Shape sweeps from a declared list (the model's real shapes), with weights rotated past L2 by default.
2. A/B of kernel variants in alternated pairs, logging clocks, temperature and throttle reasons, and reporting the
   spread.
3. Hazard parity: a variant that drops a buffer keeps the same barriers, or the harness says it doesn't.
4. A correctness check against a reference (CPU or a known-good kernel) on every bench run, with a declared tolerance.
5. Break probes: a mutation (off-by-one offset, a skipped reduction step) that must fail the correctness check,
   confirming the check bites.

### R3. A kernel language with pointers and generics

1. Pointer access to buffers (`buffer_device_address`), with typed wide loads that need no aliased bindings, and
   alignment stated or asserted rather than branched on.
2. Generics or templates over block type, tile shape and thread layout, so a family (12 quant types x tile sizes) is
   one source.
3. First-class subgroup ops (shuffle, clustered reduce) and cooperative matrices (`VK_KHR_cooperative_matrix`,
   NVIDIA's cooperative matrix 2 where present).
4. Optional single-source CUDA output from the same kernel for cross-checking. This is where Slang fits; adopt it rather
   than build a language if its Vulkan path proves stable enough.
5. Specialization constants for tuning knobs, so variants need no rebuild of the host binary.

### R4. A runtime with CUDA's defaults

1. Streams with automatic hazard tracking: a barrier only where a dispatch touches what an earlier one wrote.
2. A stream-ordered buffer pool that is safe across streams. inference-vulkan has one to extract.
3. Copies on transfer-only queues by default where the device has them, with buffers shared across queue families.
4. Capture and replay (graphs), including what may not be replayed (host waits, host-written tables) reported as errors.
5. Timeline-semaphore ordering between streams, with no unsubmitted-wait deadlocks.
6. Pipeline compilation that finishes before exit: no background driver compiles racing teardown.

### R5. A fast inner loop

1. Shader hot reload: edit, rebuild SPIR-V, rerun the bench in seconds without relinking the host program.
2. A persistent pipeline cache keyed by source, defines and driver version.
3. Headless runs over SSH; no window system.

### R6. Portability

1. Tier 1: NVIDIA proprietary on discrete GPUs, and AMD RADV.
2. Tier 2: Intel, NVK, and integrated GPUs (shared memory, no transfer queue).
3. Per-device capability report: subgroup sizes, cooperative matrix shapes, queue families, peak bandwidth.

## Non-goals

- Graphics.
- A new shading language, unless Slang and rust-gpu both prove unfit (see R3.4).
- Replacing CUDA, or writing a driver.
- A tensor library or an autotuner that searches a large space. Tuning stays explicit, over declared variants.

## Relation to inference.rs

inference.rs's `inference-vulkan` already holds a first version of R4 and parts of R2: streams with hazard tracking, the
stream-ordered pool, capture and replay, the transfer lane, the timestamp profiler and the decode benchmark. The project
would start by extracting those into a standalone crate with no inference-specific code, then add R1 on top. inference.rs
stays its first user and its proving ground, much as Burn is for CubeCL.

### In the monorepo first, split once proven

The framework starts as a crate in the inference.rs workspace (working name `vulkan-kernel-kit`, under
`crates/vulkan-kernel-kit`), so extracting from `inference-vulkan` and proving the gain on real kernels happens in one
tree, one commit at a time. It is written to leave with no rework:

- No dependency on any `inference-*` crate. Dependencies point one way: `inference-vulkan` depends on the kit, never the
  reverse. A check in `scripts/local_ci.sh --vulkan` fails if the kit's manifest names an `inference-*` crate.
- No inference vocabulary in its API: no models, quant recipes or MoE. Block types and kernels stay in
  `inference-vulkan`; the kit knows buffers, streams, pipelines, timings and counters.
- Its own tests, its own README, and its own investigation doc (`docs/investigations/vulkan_kernel_kit_investigation.md`).
  Its benches take kernels and shapes as inputs, so inference.rs's model shapes stay in inference.rs.
- Its own license header and version from the start (MIT, as the workspace), so the split needs no relicensing.
- Commits that touch the kit touch only the kit where they can, so `git filter-repo --path crates/vulkan-kernel-kit`
  later yields a clean history.

Split when both hold:

1. The benefit is shown: the success replay below (Runs 65, 67, 68-70 through the kit) reaches the same conclusions in at
   most half the time, or a new kernel family lands within the 1.5x-of-CUDA target.
2. It has a use outside inference.rs, or its own release cadence, so living in the engine's workspace costs more than
   it saves.

If phase 2 shows no benefit, the kit folds back into `inference-vulkan` as its runtime module and the split is dropped.
The extraction (phase 1) is worth keeping either way: it separates the runtime from the kernels.

## Phases

1. Extract: R4 (runtime) and the existing bench into `crates/vulkan-kernel-kit`, with inference-vulkan depending on it
   unchanged. Done when inference.rs's Vulkan suite passes on the extracted crate and the dependency check is in CI.
2. Measure: R1.1, R1.3, R1.6 and R2. Done when re-running Run 67's investigation takes one command, not a dozen probe
   builds.
3. Counters: R1.2 and R1.4 on NVIDIA and RADV.
4. Language: trial Slang on one kernel family (the Q8_0 matvecs), compared for speed and lines of code against the
   GLSL versions. Adopt or drop on that result.
5. Portability: R6 tier 2.

## Time estimates

In working days at the pace of the inference.rs Vulkan work (Claude Code doing the work, with the user approving each
push). For scale: the CUDA side of the Qwen4 port took ~1.5 days and the Vulkan speed work ~5.

| Phase | Estimate | What drives it | Main risk |
|---|---|---|---|
| 1. Extract the runtime and bench | 3-5 days | `Context` holds the kernel registry, the quantized-activation cache and pipeline caches beside the runtime; separating them and moving the tests is most of it | Hidden coupling found mid-split (stream code that knows about kernels) |
| 2. Measurement and harness | 6-10 days | In-batch repeated timestamps, a roofline calibration per device, `pipeline_executable_properties` stats, the A/B runner with clock and throttle logging, correctness and break probes, and a stub-point convention for automatic probes | Probes that stub reads also change barriers or occupancy; this needs hazard parity (R2.3) |
| 3. Counters and limiter verdicts | 4-8 days | `VK_KHR_performance_query` plumbing, per-vendor counter names, verdict heuristics checked against this week's known answers | Least certain: NVIDIA's Linux driver may expose few counters to Vulkan. If so, this phase becomes a hand-off to Nsight Graphics (~2 days) |
| 4. Slang trial | 4-7 days | `slangc` in the build, porting the Q8_0 matvec family (plain, exact, GLU, split MoE), A/B against GLSL | Slang's SPIR-V may be slower, or its Vulkan path not ready (then: drop, ~2 days spent) |
| 5. Portability tier 2 | 5-10 days | Intel, NVK and integrated GPUs | Hardware: only the RTX 3090 is available here; the laptop iGPU is off limits. Blocked without other devices |
| Success replay | 2-3 days | Re-running Runs 65, 67 and 68-70 through the framework | None |

Total: about 25-45 working days. Phases 1 and 2 (~10-15 days) carry most of the value: they turn the probe work that cost
most of this week into commands. Phases 3 and 4 have go/no-go points that can end them early. Phase 5 waits on hardware.

## How success is measured

- Replay this week's three worst investigations (the exact matvec, the GLU tail, offloaded prefill staging) with the
  framework, and compare the time to the same conclusions.
- A new kernel family ported from CUDA reaches within 10% of CUDA's speed in no more than 1.5x the CUDA development time.

## Open questions

- Does NVIDIA's driver expose enough through `VK_KHR_performance_query` to make R1.4 work without Nsight Graphics?
- Is Slang's Vulkan output as fast as hand-written GLSL for these kernels? Phase 4 answers it.
- Should the framework own the kernel library (quantized matvecs and matmuls), or stay infrastructure only? The proposal
  says infrastructure only.

# vulkan-kernel-kit investigation

The runs behind `crates/vulkan-kernel-kit`, the Vulkan kernel development framework proposed in
`docs/proposals/vulkan_kernel_framework.md`. Its phases are that document's; each run says which phase it serves.

## Run 1 - 2026-12-10 19:30

Phase 1 (extract). Question: does `inference-vulkan` run unchanged on a runtime crate that knows nothing about
inference, and does the extra layer cost anything?

What moved: `stream.rs`, `memory.rs` and `pipeline.rs` whole, and the device half of `context.rs` (as `device.rs`),
into `crates/vulkan-kernel-kit`. `inference-vulkan` keeps the kernels and a `Context` that wraps the kit's `Device`
(and derefs to it), with its own `Recorder` around the kit's, so the kernels' `impl Recorder` blocks stay as they were.

The couplings found, and what replaced each:

| In the old `Context` | Now |
|---|---|
| The kernel and matrix-core pipelines, built in `Context::open` and destroyed in its teardown | Built by `inference-vulkan` through `kit::PipelineCache`; freed by a `Device::on_teardown` hook once the device is idle |
| The quantized-activation cache, invalidated by every copy, fill, write and writable dispatch binding | `Device::on_write`, a hook given each buffer about to be written; the cache is cleared around captures by the wrapper |
| Per-stream fused-matvec counters in each lane, raw memory | A pooled buffer per stream in the wrapper, retained by each dispatch that binds it |
| `MatrixCores` deciding which cooperative-matrix extensions to enable, reading the shader set and env vars | `kit::Options` (subgroup width, int8 and cm2 wanted) in, `kit::Features` (what the device enabled) out |
| The pipeline-statistics diagnostic, on private instance helpers | `kit::pipeline_statistics`, a first piece of phase 2's R1.6 |

Not moved: the decode benchmark (`scratchpad` scripts over the CLI) is model-level and stays out; the proposal's "existing
bench" for phase 1 turned out to be only the runtime's own `copy_bandwidth` test, which moved.

Renamed: `INFERENCE_VULKAN_{PROFILE,LABELS,HOST_PHASES,CAPTURE_TRACE}` are now `VULKAN_KIT_*`. The matrix-core switches
(`INFERENCE_VULKAN_NO_CM2`, `INFERENCE_VULKAN_NO_INT8_CM`) stay, being kernel choices.

Checks:
- `scripts/local_ci.sh --vulkan`: 109 of 109 pass, as before (the kit's 13 runtime tests were `inference-vulkan`'s).
  The kit's device tests run under its `device-tests` feature, which only `--vulkan` turns on.
- `--vulkan` fails if `crates/vulkan-kernel-kit/Cargo.toml` names an `inference-*` crate.

Speed, offloaded Qwen4-35B-A3B UD-Q5_K_S on the 3090 (default plan), master's build (`fin`, #1203) against this branch
(`kit`), alternated. Full runs (decode, three ~12K prompts, decode again, greedy text), two rounds:

| | decode | prompts (tok/s) | decode after |
|---|---|---|---|
| fin | 108.6, 109.6 | 2903 2880 2936, 2947 2892 2900 | 109.0, 110.7 |
| kit | 107.0, 106.5 | 2921 2887 2936, 2846 2870 2915 | 110.9, 110.4 |

Greedy text byte-identical. The first decode read 2.3% low on `kit` in both rounds, so decode alone, three rounds:

| | r1 | r2 | r3 | mean |
|---|---|---|---|---|
| fin | 105.7 | 106.4 | 105.9 | 106.0 |
| kit | 107.0 | 105.9 | 109.3 | 107.4 |

Level: the first-decode gap was run-to-run spread (decode replays captured steps, so the wrapper's recording costs
barely enter it). Phase 1 is done by the proposal's measure; next is phase 2 (measurement and harness).

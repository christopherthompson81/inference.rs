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

## Run 2 - 2026-12-10 21:00

Phase 2, R1.1 and R1.3. Question: can the kit time a kernel without the old profiler's ~3 us per-dispatch floor, and
measure the device's peaks to read that time against?

What was added: `Timer` (a timestamp query pool) with `Recorder::mark` (a barrier, then a timestamp, then the next
command waits); `Bench` under a new `bench` feature (its four built-in kernels need `glslc`, which GitHub's CPU CI lacks,
so the feature is off there): `time` records `warmup + reps` repetitions in one command buffer and times the `reps`
between two marks; `floor` times an empty kernel that writes one word, chained on barriers; `roofline` times a grid-stride
copy (128 MB each way), read (256 MB) and register-only FMA kernel.

Command: `cargo nextest run -p vulkan-kernel-kit --features device-tests --no-capture -E 'test(roofline)'` (3090).

| | 3090 measured | spec |
|---|---|---|
| read | 912 GB/s | 936 GB/s |
| copy (read + write) | 862 GB/s | |
| FMA, 8 chains a thread | 22.6 TFLOP/s | 35.6 |
| FMA, 16 chains a thread | 34.1 TFLOP/s | 35.6 |
| chained empty dispatch | 1.02 us | |

The FMA kernel needed 16 independent vec4 chains a thread to fill the pipes; 8 read 64% of spec. Kept 16. The
chained floor is 1.0 us, a third of the old profiler's per-dispatch floor (Run 68 of the Qwen4 log: 3.4 us for a tiny
dispatch), since it holds no timestamp per dispatch.

`matvec_bandwidth_at_decode_shapes` (inference-vulkan, ignored bench) moved onto `Bench`, weights rotated past L2
(copies up to 64 MB). Command: `cargo nextest run -p inference-vulkan --features vulkan,vulkan-kernel-kit/device-tests
--no-capture --run-ignored only -E 'test(matvec_bandwidth_at_decode_shapes)'`.

```
NVIDIA GeForce RTX 3090: read 912 GB/s, a chained dispatch's floor 1.03 us
Q8_0 10304 x 2688: 37.13 us, 793 GB/s, 87% of read (3 copies)
Q8_0 2688 x 4096: 17.17 us, 681 GB/s, 75% of read (6 copies)
Q8_0 4096 x 2688: 17.22 us, 679 GB/s, 74% of read (6 copies)
Q8_0 256 x 2688: 5.23 us, 140 GB/s, 15% of read (16 copies)
Q5_0 3712 x 2688: 12.35 us, 555 GB/s, 61% of read (10 copies)
Q5_0 2688 x 3712: 14.04 us, 489 GB/s, 54% of read (10 copies)
Q4_0 4096 x 2816: 11.42 us, 568 GB/s, 62% of read (11 copies)
Q4_0 2816 x 4096: 12.17 us, 533 GB/s, 58% of read (11 copies)
Q4_0 8192 x 2816: 19.33 us, 671 GB/s, 74% of read (6 copies)
Q4_0 2816 x 8192: 22.43 us, 579 GB/s, 63% of read (6 copies)
Q4_0 2048 x 2816: 6.57 us, 493 GB/s, 54% of read (16 copies)
Q4_0 2816 x 2112: 8.26 us, 405 GB/s, 44% of read (16 copies)
Q4_0 1024 x 2816: 5.45 us, 297 GB/s, 33% of read (16 copies)
Q6K 262144 x 2816: 770.74 us, 786 GB/s, 86% of read (1 copies)
Q8_0 262144 x 2816: 866.49 us, 905 GB/s, 99% of read (1 copies)
```

Each time includes the matvec's activation quantize where it has one, and its chained floor. The large Q8_0 reads at
99% of the roofline; the 2-4K-row Q4_0 and Q5_0 shapes at 44-74%, which is where decode-shaped work loses. The small
ones sit on the floor (256 rows: 5.2 us, of which ~1 us a dispatch).

`scripts/local_ci.sh --vulkan`: 110 of 110 (the roofline test added). Next in phase 2: R2's harness (A/B in alternated
pairs with clock and throttle logging, correctness against a reference, break probes) and R1.6's statistics beside
each timing.

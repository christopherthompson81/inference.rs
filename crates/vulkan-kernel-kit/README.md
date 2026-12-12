# vulkan-kernel-kit

A Vulkan compute runtime for writing and measuring kernels, with the defaults CUDA gives a kernel author:

- **Streams** on the device's compute queues, a batch of command buffers each, with barriers only where a dispatch
  touches what an earlier one wrote (hazards read from the SPIR-V's `NonWritable` decorations).
- **A transfer stream** on a transfer-only queue (the copy engines) where the device has one.
- **A stream-ordered buffer pool** shared across streams: a buffer dropped while queued work still uses it returns
  to the pool for later work on the same stream, and another stream waits on its last writer.
- **Capture and replay**: a step's command buffers kept and resubmitted, failing where a replay cannot repeat
  the step (a host wait, a host upload).
- **Pipelines** built from SPIR-V across the machine's cores, with a persistent cache per device and driver.
- **A profiler**: GPU time per dispatch or per batch, host time per recording phase, and debug labels for an
  external GPU profiler.
- **Compiler statistics** per pipeline (`VK_KHR_pipeline_executable_properties`).
- **Measuring** (the `bench` feature, whose built-in kernels need `glslc`): GPU time per repetition of recorded work in
  one command buffer (`Bench::time`, over a `Timer`), the per-dispatch floor beneath it (`Bench::floor`), and the
  device's copy and read bandwidth and FMA rate (`Bench::roofline`).
- **Comparing** (also `bench`): `Bench::compare` times variants in alternated rounds, checks each against a reference,
  runs break probes (a mutation its check must catch), logs clocks, temperature and what slowed them (`nvidia-smi` on
  NVIDIA), and flags variants recorded with different barriers, which can look faster for that alone, and variants
  whose samples' range meets the first variant's: their ratio (marked `~`) is within the rounds' noise.
- **Variants without a rebuild** (also `bench`): `compile` runs `glslc` on a shader with defines now, and
  `Bench::pipeline` builds the result, so a kernel variant is a define. `Compare::serial` makes each repetition wait for
  the last, as dependent work does, where independent repetitions would overlap.
- **Limiter verdicts** (also `bench`): `Bench::diagnose` builds a kernel as given and with each of `PROBES` defined
  (`PROBE_NO_W`, `PROBE_NO_X`, `PROBE_NO_Y`: weights, activations or writes stubbed out, which the kernel honours in
  its source), times them against the roofline and the dispatch floor, and names the limiter: dispatch, memory, latency
  on one access, or compute and occupancy. A kernel adds probes of its own work through `Subject::work_probes`
  (`("decode", "PROBE_NO_DEQUANT")`: a define that stubs out that work, leaving the accesses), named in the verdict
  when theirs is the largest saving. A kernel that reads past the measured roofline gives the verdict "unknown" and a
  problem: the roofline was measured slow, most often beside another process on the GPU.
- **Matrix shapes**: `Device::cooperative_matrix_shapes` lists every cooperative-matrix multiply the driver offers
  (sizes, component types, scope), as kernels are written per shape and the shapes differ by vendor and driver;
  `Device::cooperative_matrix_flexible_shapes` lists NVIDIA's cooperative matrix 2 granularities.
  `Bench::check_matrix_shape` multiplies int8 or f16 matrices of any shape on one subgroup against a CPU reference and
  says whether the driver lists it: `Listed`, `Unlisted` (it works anyway, outside the spec) or `Fails` (with why). A
  driver may build a shape it does not list and compute nothing: RTX 3090, driver 620.70.10, int8 16x8x16 returns
  zeros.
- **Warm clocks**: timings start from a warm-up that runs until the memory clock leaves idle (by `nvidia-smi` on NVIDIA,
  half a second elsewhere), and a timing taken at an idle or slowed clock is retaken or reported.
- **Compiled statistics** beside each timing: with `VULKAN_KIT_STATISTICS` set, pipelines carry the driver's
  statistics (registers, local and shared memory on NVIDIA), and a comparison lists each variant's pipelines with them.

It knows buffers, streams, pipelines and timings. Kernels and their shaders belong to its users.

Status: extracted from inference.rs's `inference-vulkan` crate, which is its first user. The plan and requirements are in
inference.rs's `docs/proposals/vulkan_kernel_framework.md`, and runs are logged in
`docs/investigations/vulkan_kernel_kit_investigation.md`.

## Use

```rust
use std::sync::Arc;
use vulkan_kernel_kit::{Buffer, Device, Options, PipelineCache, PipelineSpec};

let device = Device::open(0, &Options::default())?;
let cache = PipelineCache::open(&device)?;
let pipelines = cache.build_all(&device, &[PipelineSpec::new(SPIRV, 2, 8, "scale")])?;
cache.finish(&device);
let x = Arc::new(Buffer::with_f32(&device, &[1.0; 1024])?);
let y = Arc::new(Buffer::new(&device, 4096)?);
device.record(|r| {
    pipelines[0].dispatch(r, &[x.buffer, y.buffer], &push, [4, 1, 1]);
    r.retain(x.clone());
    r.retain(y.clone());
    Ok(())
})?;
let out = y.read_f32()?;
```

Pipelines made this way are the caller's to destroy: register that with `Device::on_teardown`, which runs once the
device is idle and about to be destroyed.

## Measure

```rust
let bench = Bench::new(&device)?;
let peak = bench.roofline()?.read_gbps;
// weights[i % n]: copies rotated through, so repetitions read past L2
let ns = bench.time(50, 200, |r, i| {
    pipeline.dispatch(r, &[weights[i % n].buffer, y.buffer], &push, groups);
    Ok(())
})?;
println!("{:.2} us, {:.0}% of read", ns / 1e3, 100.0 * bytes as f64 / ns / peak);
```

Comparing two kernels, each checked, with a probe the check must catch:

```rust
let mut variants = vec![
    Variant::new("tiled", |r, i| tiled(r, i)).checked(|| error(&y_tiled)),
    Variant::new("plain", |r, i| plain(r, i)).checked(|| error(&y_plain)),
    Variant::new("plain, one row short", |r, i| short(r, i)).checked(|| error(&y_short)).mutant(),
];
let comparison = bench.compare(&mut variants, &Compare { tolerance: 1e-5, ..Default::default() })?;
print!("{comparison}");
assert!(comparison.problems.is_empty(), "{:?}", comparison.problems);
```

## Hardware counters

NVIDIA's Linux driver exposes no `VK_KHR_performance_query`, so the kit's verdicts come from the probes above. For
counters, Nsight Systems samples them whatever API runs the work, without attributing them to a dispatch: run a bench
long enough to fill the window, under
`nsys profile --gpu-metrics-devices=0 --gpu-metrics-set=ga10x --gpu-metrics-frequency=100000 <test binary> <test>`
(the set per architecture: `nsys profile --gpu-metrics-set=help`), and read DRAM read and write throughput, SM issue and
compute warps in flight from its `GPU_METRICS` table (`nsys export --type sqlite`). Nsight Graphics' GPU Trace gives
counters per dispatch.

## Environment

| Variable | Effect |
|---|---|
| `VULKAN_KIT_PROFILE` | GPU time per kernel, printed every 5 s, with copies, updates and fills as rows of their own, the bytes the host read back and uploaded (a count and the largest), and device memory allocated and freed, waits on a batch for room and the most held (a working set past the room beside the long-lived buffers churns through these every window while its kernels look fine); `batches` times whole batches only. Its planner reads only rows whose op declared its work (`Recorder::profile_shape`'s multiply-adds, `Recorder::profile_bytes`). A dispatch's time is how far it moved the stream's end, so one that ran beside its predecessor (no barrier between) shows only what it added, and its row gives no rate |
| `VULKAN_KIT_HOST_PHASES` | Host recording time per phase, printed every 5 s; `alloc` with its parts: waiting on batches for room, freeing idle buffers, new device memory |
| `VULKAN_KIT_LABELS` | A debug label per dispatch, named after its pipeline, for an external GPU profiler |
| `VULKAN_KIT_CAPTURE_TRACE` | Print each host upload or wait inside a capture with its backtrace |
| `VULKAN_KIT_STATISTICS` | Pipelines carry the driver's compiled statistics (`Pipeline::statistics`), listed in comparisons |

## Tests

Tests that open a device are behind the `device-tests` feature and skip without one:
`cargo test -p vulkan-kernel-kit --features device-tests`.

## License

MIT, as `LICENSE`.

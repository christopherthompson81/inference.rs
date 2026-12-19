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
- **Dispatch counts** for tests: `count_dispatches` tallies each pipeline's dispatches while it lives, and
  `DispatchCount::assert_ran` fails a test whose op routed its call past the build it means to check.
- **Workgroups a compute unit** at run time (the `residency` feature, whose probe kernel needs `glslc`; `bench`
  implies it): `Pipeline::workgroups_a_unit` for a spec built `.resident()`, from its statistics and the unit's limits
  (`Device::unit_limits`: a shared-memory probe run once a device and driver and cached).
- **Measuring** (the `bench` feature, whose built-in kernels need `glslc`): GPU time per repetition of recorded work in
  one command buffer (`Bench::time`, over a `Timer`), the per-dispatch floor beneath it (`Bench::floor`), and the
  hardware (`Bench::roofline`, each peak the fastest of three timings): the device's copy and read bandwidth; the rate
  of each unit multiply-adds run on (f32 and f16 FMA, int8 dot products, and every operand and accumulator pair of
  cooperative matrices the driver lists, each checked against a CPU product before it is timed, so a pair the driver
  lists but computes wrongly shows why instead of a rate); and the host's side: copies over the bus both ways, a
  shader's reads of host memory, one host thread's copies, and the PCIe link (Linux), with the host port's top speed,
  which an older CPU's caps below a newer GPU's. Where the driver gives the compute units (NVIDIA SMs, AMD CUs), it
  also measures how many workgroups of each of several shared-memory sizes a unit holds at once (a probe timed at k
  workgroups a unit), with NVIDIA's invocations and registers a unit; with a pipeline's `Pipeline::footprint` (its
  workgroup size from its SPIR-V, registers and shared memory from the driver's statistics) that gives its workgroups a
  unit (`Peaks::resident`). `Roofline` prints as a report; `Roofline::bound` gives the least time
  work of given multiply-adds and bytes can take on the fastest unit a sample's pipelines ran on (`Sample::units`).
- **Units**: each pipeline names what its multiply-adds run on from its SPIR-V (`Pipeline::unit`): its cooperative
  matrices' widest operand and accumulator types, else int8 dot products, else f32 FMA. The profile's planner and
  `Bench::diagnose` read a kernel against that unit's peak.
- **Comparing** (also `bench`): `Bench::compare` times variants in alternated rounds, checks each against a reference,
  runs break probes (a mutation its check must catch), logs clocks, temperature and what slowed them (`nvidia-smi` on
  NVIDIA), and flags variants recorded with different barriers, which can look faster for that alone, and variants
  whose samples' range meets the first variant's: their ratio (marked `~`) is within the rounds' noise.
- **Variants without a rebuild** (also `bench`): `compile` runs `glslc` on a shader with defines now, and
  `Bench::pipeline` builds the result, so a kernel variant is a define. `Compare::serial` makes each repetition wait for
  the last, as dependent work does, where independent repetitions would overlap.
- **Limiter verdicts** (also `bench`): `Subject::shipped` starts a subject from a shipped pipeline (its source, target, subgroup and constants). `Bench::diagnose` builds a kernel as given and with each of `PROBES` defined
  (`PROBE_NO_W`, `PROBE_NO_X`, `PROBE_NO_Y`: weights, activations or writes stubbed out, which the kernel honours in
  its source), times them against the roofline and the dispatch floor, and names the limiter: dispatch, memory, latency
  on one access, or compute and occupancy. A kernel adds probes of its own work through `Subject::work_probes`
  (`("decode", "PROBE_NO_DEQUANT")`: a define that stubs out that work, leaving the accesses), named in the verdict
  when theirs is the largest saving. `Subject::traffic` gives the bytes it actually moves where they pass its useful
  bytes (tiles re-read per workgroup, partials), and the verdict reads those against the bandwidth. With `Subject::macs` its multiply-adds are read against its unit's peak: compute
  bound from 75% of it, else "occupancy or issue" where no access costs much. A kernel that reads past the measured
  roofline, or computes past its unit's peak, gives the verdict "unknown": the roofline was measured slow (most often
  beside another process on the GPU), or its declared work or unit is wrong. Its grid probe replays the kernel cut to
  one workgroup (and to one wave, where the residency is known: the device opened under `VULKAN_KIT_STATISTICS`): one workgroup alone taking 60% of the whole grid's
  time gives the verdict "chain", its own serial work the limit, to split over more workgroups or threads. A grid-stride
  kernel hands the cut workgroups' work to the one left, which the probe flags rather than reads.
- **Hardware counters** (also `bench`, NVIDIA): `Bench::counters` samples the device's counters every 20 us through
  NVIDIA's NvPerf runtime while recorded work replays, and gives warps active, issue and DRAM shares of peak and the
  warps stalled per instruction issued for each stall reason (long scoreboard, wait, not selected, ...). With
  `VULKAN_KIT_COUNTERS` set, every `compare` variant and `diagnose` carries them. The runtime
  (`libnvperf_grfx_host.so`, NVIDIA/nvperf-core's releases, under NVIDIA's Nsight Perf SDK license) is loaded at run
  time from `VULKAN_KIT_NVPERF` or `~/.cache/vulkan-kernel-kit/nvperf/`; without it there are none. Samples cover the
  whole device, so the GPU should run nothing else meanwhile. NvPerf's per-range profiler would attribute counters per
  dispatch, but does not complete on an RTX 3090 (driver 620.70.10), and as a user the driver refuses its registers.
  In a profiled run, `VULKAN_KIT_PROFILE_COUNTERS` attributes the sampler's samples instead: each sample's span and
  the dispatches' timestamps are one clock, so a sample is the kernel and shape whose dispatches fill 80% of it (and of
  the work in it); one metric group a run, picked by index or label, read on a thread of its own.
- **Matrix shapes**: `Device::cooperative_matrix_shapes` lists every cooperative-matrix multiply the driver offers
  (sizes, component types, scope), as kernels are written per shape and the shapes differ by vendor and driver;
  `Device::cooperative_matrix_flexible_shapes` lists NVIDIA's cooperative matrix 2 granularities.
  `Bench::check_matrix` (`check_matrix_shape` for int8 and f16) multiplies matrices of any listed operand and
  accumulator types (f16, bf16, fp8, int8; the newer types need a `glslc` that knows them) and any shape on one subgroup
  against a CPU reference and says whether the driver lists it: `Listed`, `Unlisted` (it works anyway, outside the spec) or `Fails` (with why). A
  driver may build a shape it does not list and compute nothing: RTX 3090, driver 620.70.10, int8 16x8x16 returns
  zeros.
- **Fragment layouts**: KHR cooperative-matrix fragments are opaque, but a kernel that indexes a lane's elements by
  row and column at compile time (scales loaded once a block, say) has to know them. `Bench::matrix_layout(operand,
  accumulator, shape)` gives each lane's (row, col) of every element of the A, B and accumulator fragments, read by
  loading each bit of every position as a 0/1 matrix (exact in every type). On an RTX 3090 every listed shape's
  accumulator puts lane l at rows l / 4 (+ 8) and columns 2 (l % 4) (+ 1, + 8), and the int8 16 x k A operand rows
  l / 4 (+ 8) and columns 4 (l % 4) + 0..3 (+ 16), B its transpose (mma.m16n8k32's fragments: a lane's 4 consecutive k
  bytes are one word, so it can fill A and B from registers). `shaders/include/kit_matrix_layout.glsl` (passed to
  dependents' build scripts as `DEP_VULKAN_KERNEL_KIT_INCLUDE`) carries those layouts (`kit_nv_acc16_row/col`,
  `kit_nv_i8_a16_row/col`, `kit_nv_i8_b16_row/col`), the position fill (`KIT_FILL_POSITIONS`) and the per-element
  check (`kit_layout_at`) a kernel pinning one runs once.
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
| `VULKAN_KIT_PROFILE` | GPU time per kernel, printed every 5 s and once more as the stream goes or the process exits (a run shorter than a window still prints; a process that exits holding its device prints its last window, so the windows sum to the run: `scripts/vulkan_cuda_cross_reference.py` sets them per category against an nsys export of the same run on CUDA), replays included (each copies its captured batches' timestamps out before the next replay resets them, so replays submitted back to back are all timed), with copies, updates and fills as rows of their own, the bytes the host read back and uploaded (a count and the largest), and device memory allocated and freed, waits on a batch for room and the most held (a working set past the room beside the long-lived buffers churns through these every window while its kernels look fine), device buffers of 1 MiB or more held since before the window that nothing has read (dead weight crowding the pool), the idle gaps before a batch submitted after a read-back (attributed per `readback_span` site when labelled), dtype conversions totalled by `producer > convert > consumer`, higher-level `decline_scope` totals by `(op, reason)`, per-phase step totals when `profile_phase` is active, and each row's workgroups a dispatch; `batches` times whole batches only. Opening the device prints the hardware report (`Roofline`). Its planner reads only rows whose op declared its work (`Recorder::profile_shape`'s multiply-adds, `Recorder::profile_bytes`, and `Recorder::profile_host_bytes` for what it reads from host memory over the bus), with `Recorder::profile_traffic` for the bytes it actually moves (given as a multiple of the useful ones and a share of the read bandwidth: near the bandwidth, its own re-reads are its limit), each against its pipeline's unit: a compute-bound row names a faster unit for its work where one is 1.2x its own (a wider-accumulator matrix kernel the narrower accumulator, an FMA kernel the matrices), a row faster than its bound is flagged (its declared work or unit is wrong), and the host transfers read against the measured bus rates. A row whose dispatches average fewer workgroups than the device has compute units (NVIDIA SMs, AMD CUs, where the driver says) is flagged: within two dispatch floors a dispatch as launch cost (fewer, larger dispatches), past them as each workgroup's chain (more workgroups or threads, which `diagnose`'s grid probe confirms), and one whose part-full last waves would idle 5% or more of its time says so, with its workgroups a unit and what limits them (profiling captures the driver's statistics for it): a bound, since a kernel sharing bandwidth runs its last wave faster alone. A dispatch's time is how far it moved the stream's end, so one that ran beside its predecessor (no barrier between) shows only what it added: a row's rate and bound read from its dispatches that waited on a barrier (and homogeneous same-kernel overlapped pairs whose combined span covers all members), scaled to its whole time, and none at all if none waited. A row without a shape label is split by its grid, and kernels whose grid rows differ widely are listed for one. An op says why a dispatch is not its faster kernel (`Recorder::profile_fallback`), and the profile totals each fallback kernel's time by reason |
| `VULKAN_KIT_DISPATCH_REPORT` | Set to `1` (stderr) or a file path to report built pipelines that never dispatched when a device drops (also queryable via `untouched_pipelines()`) |
| `VULKAN_KIT_MEMORY` | Set to `1` (stderr) or a file path to print a memory report on device drop (also queryable via `Device::memory_report()`): live/idle bytes by pool class, phase high-water marks, room waits by stream and size, arena fragmentation (`ArenaStats`), and backtraces of the largest allocations |
| `VULKAN_KIT_ARENA_CAP_MB` | Optional cap in MiB on total device memory blocks the arena opens (also configurable from a memory planner via `Device::set_arena_cap`) |
| `VULKAN_KIT_PROFILE_COUNTERS` | With `VULKAN_KIT_PROFILE`, one metric group's hardware counters over the run (its index or a word of its label, as the opening line lists them; else group 0: issue, warps active, DRAM), each 20 us sample attributed to the kernel and shape whose dispatches fill it, printed every 8 sessions and at exit (NvPerf, NVIDIA) |
| `VULKAN_KIT_PROFILE_STEPS` | With `VULKAN_KIT_PROFILE` (either mode), a file each step `profile_step` marks (the engine marks each decode step or prompt chunk) is written to as JSON lines: the mark's label and host time, and per stream its batches' GPU time and, under the per-dispatch profile, its kernels and shapes; `scripts/vulkan_profile_steps.py` lists the steps and diffs one set of steps' kernels against another's. Marked steps also put per-step figures in the printed window |
| `VULKAN_KIT_HOST_PHASES` | Host recording time per phase, printed every 5 s; `alloc` with its parts: waiting on batches for room, freeing idle buffers, new device memory |
| `VULKAN_KIT_RECORD` | A directory to record the run's dispatches into (with capture replay off: a captured batch never finishes): the first of each pipeline, push constants, grid and bound buffers' sizes, with its SPIR-V, profile label and count in the run, and the bound buffers of up to 1 MiB copied just before it (tables, lengths, indices). `Bench::replay_recorded` runs each alone, larger buffers zeroed, over its whole grid and cut to one workgroup, ranked by its time times its count: the shapes the run ran, as bench cases (a row whose binding landed in host memory says so); `replay_recorded_checking_fill` also times each with its large bindings filled nonzero, alternated with zeroed, and `Replayed::fill_sensitive` flags one whose time moved past 5% and the rounds' spread: its time follows its data, which the zeroed replay misstates (`replay_a_recording` with `VULKAN_KIT_CHECK_FILL`). `Bench::replay_against` runs one against `Candidate`s over its own buffers (an edited shader with `Candidate::spirv`, or any dispatches), with their times and how far the bindings it writes end from the recorded pipeline's; the ignored `record::tests::replay_a_candidate` does it from shader sources. With `set_source_lookup` (a shader's source by its SPIR-V) each record names its source, and `search_variants` replays one pipeline's records against every combination of `variant_grid`'s defines (`NAME=a,b;OTHER=c`), each compiled from that source by `compile_variant` (a define the source sets rewritten, others passed on), and `#N=a,b` axes setting specialization constant N on the recorded SPIR-V with no recompile: their time over the shipped build across the run, rounds paired and busy rounds dropped, flagged where their output differs; the ignored `record::tests::search_a_recordings_variants` runs one. `uncovered_shapes` lists the shapes a model's recording dispatched that no bench run recorded the same way did (by pipeline and profile label, its grid where unlabelled), most dispatches first, with the shapes the benches ran that pipeline at, and `rank_by_time` ranks them by the model recording's replayed GPU time x count; the ignored `record::tests::report_shapes_no_bench_covers` prints it |
| `VULKAN_KIT_LABELS` | A debug label per dispatch, named after its pipeline, for an external GPU profiler |
| `VULKAN_KIT_CAPTURE_TRACE` | Print each host upload or wait inside a capture with its backtrace |
| `VULKAN_KIT_STATISTICS` | Pipelines carry the driver's compiled statistics (`Pipeline::statistics`), listed in comparisons |
| `__GL_SHADER_DISK_CACHE` | NVIDIA's shader disk cache: the kit sets it to `0` before the driver loads unless it is set (pipelines served from it ran some kernels 5-15x slower for a step seconds after load); the kit's own pipeline cache carries load |

## Tests

Tests that open a device are behind the `device-tests` feature and skip without one:
`cargo test -p vulkan-kernel-kit --features device-tests`.

## License

MIT, as `LICENSE`.

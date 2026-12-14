# vulkan-kernel-kit investigation

The runs behind `crates/vulkan-kernel-kit`, the Vulkan kernel development framework proposed in
`docs/proposals/vulkan_kernel_framework.md`. Its phases are that document's; each run says which phase it serves.

## Run 1 - 2026-12-10 19:00 (approximate; merged 19:17)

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

## Run 2 - 2026-12-10 19:25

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

## Run 3 - 2026-12-10 19:41

Phase 2, R2 (the harness). Question: can one command do what Run 67 of the Qwen4 log took a dozen probe builds for
(is the exact Q8_0 matvec slow, against what, and is the comparison fair), and does the harness catch the traps those
runs fell into?

What was added (kit, `bench` feature): `Bench::compare` over `Variant`s (a repetition closure, an optional check
returning an error, and a `mutant` flag for break probes), `Compare` (rounds, warmup, reps, tolerance), and `Telemetry`
(`nvidia-smi` by the device's PCI address from VK_EXT_pci_bus_info: SM and memory clocks, temperature, and the
clock-event reasons that mean power or thermal limits). Rounds alternate the variants' order. Probes are checked, not
timed. Each sample counts the barriers and commands a repetition records (`Recorder::barriers`, `commands`), and the
comparison flags variants whose barriers differ.

Kit self-test (`bench::tests::a_comparison_checks_probes_and_barriers`, 3090):

```
  copy                              6.78 us  x1.000  spread  0.0%  1.0 barriers 1.0 commands a rep, error 0.000e0
  copy, one word short         (break probe, error 1.600e1)
  copy, rotating outputs            6.40 us  x0.943  spread  0.0%  0.5 barriers 1.0 commands a rep
  clocks 1965-1965 MHz, 47-47 C
  PROBLEM: copy, rotating outputs records 0.5 barriers a rep, copy 1.0: one may be faster for its ordering alone
```

The same copy into two alternating outputs drops every other barrier and reads 6% faster for that alone: Run 68's trap
(a probe that dropped a binding dropped its barrier), now flagged.

Then `inference-vulkan`'s `exact_and_int8_matvecs_compare_at_qwen4_shapes` (ignored bench), the exact Q8_0 matvec
against the int8-activation one at Qwen4's 2048-wide hidden state, both checked against the CPU reference, with a probe
reading the activations one float off. Command: `cargo nextest run -p inference-vulkan --features
vulkan,vulkan-kernel-kit/device-tests --no-capture --run-ignored only -E 'test(exact_and_int8)'`.

```
Q8_0 2048 x 2048 (4.5 MB, 16 copies):
  exact (f32 activations)          11.37 us  x1.000  spread  0.1%  1.0 barriers 1.0 commands a rep, error 1.141e-7
  int8 activations                  7.74 us  x0.681  spread  0.3%  1.0 barriers 1.0 commands a rep, error 4.067e-3
  exact, activations shifted   (break probe, error 1.666e0)
  clocks 1755-1755 MHz, 45-45 C
Q8_0 4096 x 2048 (8.9 MB, 8 copies):
  exact (f32 activations)          20.31 us  x1.000  spread  0.1%  1.0 barriers 1.0 commands a rep, error 1.116e-7
  int8 activations                 13.53 us  x0.666  spread  0.5%  1.0 barriers 1.0 commands a rep, error 3.978e-3
Q8_0 2048 x 4096 (8.9 MB, 8 copies):
  exact (f32 activations)          16.53 us  x1.000  spread  0.1%  1.0 barriers 1.0 commands a rep, error 1.218e-7
  int8 activations                 12.81 us  x0.775  spread  0.3%  1.0 barriers 1.0 commands a rep, error 4.142e-3
Q8_0 512 x 2048 (1.1 MB, 16 copies):
  exact (f32 activations)           5.03 us  x1.000  spread  0.2%  1.0 barriers 1.0 commands a rep, error 7.199e-8
  int8 activations                  4.74 us  x0.943  spread  0.2%  1.0 barriers 1.0 commands a rep, error 4.331e-3
```

Findings:
- The exact matvec takes 1.3-1.5x the int8 one at Qwen4's shapes; 2048 x 2048 runs at 396 GB/s, 43% of the read
  roofline (Run 2). One command, under a second, with both outputs checked.
- The command count exposed a trap in the comparison itself: the int8 variant records 1.0 command a repetition, not 2,
  because the activations never change, so the quantized-activation cache skips the quantize after the first. Its time
  leaves out work every real decode step pays. A fair version rewrites `x` each repetition; noted for the replay.
- The checks bite: the probe's error is 1.5-1.7 against a tolerance of 2e-2.

`scripts/local_ci.sh --vulkan`: 111 of 111. Left in phase 2: R1.6's compiler statistics beside each variant's timing,
and the success replay of Runs 65, 67 and 68-70.

## Run 4 - 2026-12-10 19:54

Phase 2, R1.6. Question: can each variant's timing carry the compiler's view of its kernels (registers, spills, shared
memory) without a second device build, and is Run 3's int8 timing fair once its quantize is paid?

What was added: `VULKAN_KIT_STATISTICS` enables VK_KHR_pipeline_executable_properties on the device where it is
supported (`Features::statistics`); pipelines are then built with statistics capture and keep the driver's executables
(`Pipeline::statistics`). A recorder notes each pipeline with statistics it dispatches, once (`Recorder::pipelines`;
nothing is noted, and no lock taken, without the variable), and `Bench::sample` and `compare` carry them, printed under
each variant by `Executable::summary`. This covers cooperative-matrix and subgroup-pinned pipelines as built, which the
separate-device `pipeline_statistics` could not.

Finding: NVIDIA's "Local Memory Size" reads 68719476736 (2^36) for every pipeline on the 3090. A probe shader with a
dynamically indexed 512-float private array read 68719478784, 2^36 + 2048: the low bits are the spilled bytes, and bit 36
is a flag. `summary` masks it.

Run 3's int8 variant now rewrites the activations each repetition (as do the exact one and the probe), so the
int8 path pays its quantize as a decode step does. Command: `VULKAN_KIT_STATISTICS=1 cargo nextest run -p
inference-vulkan --features vulkan,vulkan-kernel-kit/device-tests --no-capture --run-ignored only -E
'test(exact_and_int8)'`.

```
Q8_0 2048 x 2048 (4.5 MB, 16 copies):
  exact (f32 activations)          14.50 us  x1.000  spread  3.4%  2.0 barriers 2.0 commands a rep, error 1.141e-7
    mat_vec_exact_q8_0: 39 registers, 0 B local, 1024 B shared
  int8 activations                 13.38 us  x0.923  spread  1.2%  3.0 barriers 3.0 commands a rep, error 4.067e-3
    quantize_q8_1: 63 registers, 0 B local, 0 B shared
    mat_vecs_q8_0: 67 registers, 0 B local, 256 B shared
Q8_0 4096 x 2048:  exact 23.34 us, int8 18.88 us (x0.809)
Q8_0 2048 x 4096:  exact 21.20 us, int8 20.53 us (x0.969; mat_vecs_long_q8_0, 64 registers, 512 B shared)
Q8_0 512 x 2048:   exact  8.19 us, int8 10.33 us (x1.261)
```

(Each also printed the probe caught, clocks 1755 MHz at 44-47 C, and the barrier warning: int8 records 3 barriers a
repetition to exact's 2. Here the warning names a real dependency, the quantize before the matvec, not a dropped one; the
harness cannot tell which, so it warns and the reader decides.)

Findings:
- Run 3's 1.3-1.5x int8 lead was mostly its cached quantize. Paid each time, int8 leads by 3-19% at 2048-4096 rows and
  loses by 26% at 512 rows: a separate quantize dispatch and its barrier cost ~3 us here, more than a small matvec's
  bytes save. The exact matvec, which needs no quantize, is the better kernel for the small projections at decode.
- Neither kernel spills; the int8 matvec holds 67 registers to the exact one's 39.
- The repetition's update itself adds ~3 us to both (the copy and its barrier): what a decode step pays where the
  activations come from the step before is a dispatch's barrier, not an update, so absolute times here run high; the
  ratio is the fair part.

`scripts/local_ci.sh --vulkan`: 112 of 112 (the statistics test added). Left in phase 2: the success replay.

## Run 5 - 2026-12-10 20:03

The proposal's success replay. Question: do Runs 67, 68 and 70 of the Qwen4 speed log (the exact matvec's layout, the
GLU's fused int8 tail, copies beside kernels) reach the same conclusions through the kit, and how much faster?

Added for it: `kit::compile` (runtime `glslc`, defines and the source's include directory) and `Bench::pipeline` (a
variant pipeline from that SPIR-V, destroyed with the bench), so a variant is a define, not a probe build;
`Compare::serial` (a barrier after each repetition, as a decode step's next layer waits); in `inference-vulkan`,
`LANES_PER_BLOCK` as a define in `mat_vec_exact_q8_0.comp` with `mat_vec_exact_on` dispatching any build of it, and
`glu_mat_vec_fused(op, false)` for the unfused GLU.

Run 67, `replay_exact_matvec_lanes_a_block` (2.4 s, `VULKAN_KIT_STATISTICS=1`):
```
Q8_0 exact 8192 x 256 (16 copies):
  mat_vec_exact_q8_0, 8 lanes       9.62 us  x1.000   33 registers
  mat_vec_exact_q8_0, 4 lanes       6.82 us  x0.709   39 registers
  mat_vec_exact_q8_0, 2 lanes       6.59 us  x0.686   35 registers
  mat_vec_exact_q8_0, 1 lanes       8.92 us  x0.928   34 registers
  as shipped                        6.83 us  x0.710
  as shipped, activations shifted (break probe, error 1.840e0)
Q8_0 exact 260 x 8192 (16 copies):
  8 lanes 8.10 us, 4 lanes 6.72 (x0.829), 2 lanes 7.03 (x0.869), 1 lane 9.49 (x1.172), as shipped 6.72
```
Same conclusion: 4 lanes a block, the shipped build; 2 is a wash (better on the short rows, worse on the long), 1 lane
loses on both. All match the CPU within 1.5e-7, none spills. Run 67's figures carried the profiler's ~3.5 us floor (8
lanes 9.6 / 8.3, 4 lanes 6.6 / 6.5); these do not, so the ratios are sharper (x0.71 / x0.83).

Run 68, `replay_glu_int8_tail` (0.8 s), `serial`:
```
shared expert, Q8_0 GLU 2 x 512 x 2048 then down 2048 x 512:
  GLU, int8 tail fused              9.96 us  x1.000  2.0 barriers 2.0 commands a rep, error 0
    glu_mat_vecs_q8_0_q8: 63 registers, 272 B shared; mat_vecs_q8_0: 67 registers
  GLU, then quantize_q8_1          11.80 us  x1.184  3.0 barriers 3.0 commands a rep, error 0
    glu_mat_vecs_q8_0: 112 registers, 512 B shared; quantize_q8_1: 63; mat_vecs_q8_0: 67
  fused, gate and up swapped   (break probe, error 8.378e-1)
```
Same conclusion: the fused tail stays, 1.8 us a pair cheaper. Two traps the harness caught on the way, each the kind
Run 68 lost time to:
- The first version's break probe passed its check (error 0): the test's gate and up weights were byte-identical
  (`weights` draws the same blocks every call), so swapping them changed nothing. The harness reported it; up's blocks
  are now reversed.
- Without `serial`, the fused pair recorded 1 barrier a repetition to the unfused pair's 2 and read 8.5 against 9.8 us:
  its down projection reads the GLU's int8 blocks, not its float output, so the next repetition's GLU depended on
  nothing and overlapped it. That is Run 68's "only 510 of 2040 dispatches after a barrier" overlap; the barrier-count
  warning flagged it. Real decode's next layer waits, so the replay runs serial.

Run 70, `replay_copies_beside_kernels` (kit, ~10 s; 64 MB host-to-device copies looping beside each kernel, 3
alternated rounds, medians):
```
read 256 MB, alone: 294.2 us (x1.00)
read 256 MB, copies on a compute queue: 4857.2 us (x16.51), copies 11.8 GB/s
read 256 MB, copies on the transfer queue: 304.8 us (x1.04), copies 11.9 GB/s
fma, alone: 3833.4 us (x1.00)
fma, copies on a compute queue: 8821.3 us (x2.30), copies 7.6 GB/s
fma, copies on the transfer queue: 3849.5 us (x1.00), copies 12.0 GB/s
```
Same conclusion, starker: a copy on a compute queue takes the SMs from the kernels beside it (Run 70 saw 1.3-2.9x on
`moe_sort` and the matmuls, with copies only part of the time); on the transfer queue it costs them 0-4% at the same
~12 GB/s (PCIe gen 3).

Time to the conclusions, from git (the Qwen4 log's run headings are not wall-clock times: its Runs 65-71 landed in
commits from 2026-12-09 22:38 to 2026-12-10 12:17):
- Runs 65-68 (bookkeeping pass, exact matvec, GLU tail): after 66b4e1135 (12-09 22:38) to 103dcecf4 (12-10 08:56),
  about 10 h of wall clock across a night, the matvec and GLU probes a build each.
- Runs 69-70 (prefill staging): 103dcecf4 (08:56) to 810c8edb9 (09:59), about 1 h, mostly whole-model runs.
- The replay: the three tests and the kit's compile/pipeline/serial written in ~20 min (19:54 to 20:06 here, with the
  kit's phases 1-2 already in place); running all three takes ~13 s, against a rebuild and a model run a probe before.

Not replayed: Run 65's bookkeeping and Run 69's host-pass bound. Both are whole-model questions (a throwaway build
dropping a pass, end-to-end tok/s); the kit times kernels, not a model's step.

`scripts/local_ci.sh --vulkan`: 112 of 112.

## Run 6 - 2026-12-10 20:22

Question: can the barrier warning tell a variant's extra steps (int8's quantize before its matvec: more barriers, all
real) from a variant overlapping its next repetition (Run 68's trap: fewer barriers between repetitions)?

Change: `Bench::sample` records one more repetition, untimed, after a full barrier, and counts its barriers: those are
the ones within a repetition (`Sample::barriers_within`); the rest of a repetition's barriers order it after the one
before (`Outcome::between`). `compare` warns only when the between counts differ, and prints both.

Kit self-test, a fourth variant (a copy, then a copy of that: one barrier within):
```
  copy                              6.02 us  barriers 0.0 within + 1.0 between, 1.0 commands a rep
  copy, rotating outputs            5.76 us  barriers 0.0 within + 0.5 between, 1.0 commands a rep
  copy, then copy that             12.29 us  barriers 1.0 within + 1.0 between, 2.0 commands a rep
  PROBLEM: copy, rotating outputs waits on 0.5 barriers between repetitions, copy on 1.0: ...
```
The exact and int8 matvecs (Run 4) now read 2.0 within + 0.0 between and 3.0 within + 0.0 between: no warning, where
Run 4's flagged them.

In the full `--vulkan` suite the self-test also logged "clocks held down by power cap" (the suite's other GPU tests ran
beside it); its first version asserted no problem named the chained variant and failed on that. It now asserts only on
the barrier warning.

Also: the Qwen4 speed log's run headings (61 of 72 dated after the commits that recorded them, Run 72 a day late) now
carry their commits' times, with a note under the title.

`scripts/local_ci.sh --vulkan`: 112 of 112.

## Run 7 - 2026-12-10 20:29

Phase 3 (R1.2 counters, R1.4 limiter verdicts), its go/no-go question: does the NVIDIA Linux driver expose hardware
counters to Vulkan?

`vulkaninfo` on the 3090 (driver 620.70.10): no `VK_KHR_performance_query` among its device extensions. Counters do not
come through Vulkan here, as the proposal feared.

Second route, Nsight Systems 2024.6 GPU metrics (sampled whatever API runs): `nsys profile --trace=vulkan
--gpu-metrics-devices=0 --gpu-metrics-set=ga10x --gpu-metrics-frequency=100000` on the kit's roofline test. It works
for Vulkan: GPC clock, GPU/SM active, SM issue, compute warps in flight (occupancy), unallocated warps, DRAM read and
write throughput, PCIe RX/TX, copy engines, at 100 kHz. Maxima over the run: DRAM read 99% (the read kernel), SM issue
99% (the FMA kernel), compute warps 96 a cycle. So the counters a limiter verdict needs exist for Vulkan work.

What it lacks is attribution. A second trace (`--vulkan-gpu-workload=individual`, `VULKAN_KIT_LABELS=1`) recorded only
API calls (`VULKAN_API`, 91 binds, 12 submits): no GPU workload ranges and no debug labels, so samples cannot be joined
to a kernel's window. Both traces also slowed the test from ~1 s to ~57 s.

Implications:
- R1.2 on NVIDIA becomes the documented hand-off the proposal allowed: nsys GPU metrics over a bench run long enough to
  dominate the samples, or Nsight Graphics GPU Trace (installed under /opt/nvidia) for per-dispatch counters.
- R1.4's verdicts come from the R1.5 probes, which work on any vendor: the same kernel built with its activation reads,
  weight reads or writes stubbed out (`kit::compile` defines), timed against the base and the roofline.
- RADV (where `VK_KHR_performance_query` exists) is the laptop's 780M, which stays untouched; its counter path is left
  for when that hardware is in scope.

## Run 8 - 2026-12-10 20:39

R1.4 and R1.5: limiter verdicts from automatic probes, checked against Run 67's answers.

Added: `Bench::diagnose` over a `Subject` (a shader source, its defines and layout, the bytes a repetition reads): the
kernel built as given and with each of `PROBES` (`PROBE_NO_W`, `PROBE_NO_X`, `PROBE_NO_Y`), timed in 3 alternated
rounds, read against the roofline and the chained-dispatch floor. Verdict order: within 2 floors -> dispatch; at least
75% of the read roofline -> memory; else the probe saving the most, if 10% or more -> latency on that access; else
compute or occupancy. `mat_vec_exact_q8_0.comp` honours the three probes (`W16`, `XV` macros and a store guard).

First run (`diagnose_exact_matvec`, roofline measured in each diagnosis) gave two impossible results: 4 lanes at
8192 x 256 in 40.4 us (6.8 in Run 5) and 260 x 8192 at 557% of a roofline that had read ~64 GB/s. A rerun was clean
except one case (9.4 against 6.7 us, the roofline 467 GB/s). Repeated rooflines in one process were stable (912 GB/s six
times) and buffers never landed in host memory (probe: 12 rounds of 256 MB + 16 x 4 MB, none host).

Cause, by probe (a 4 MB read timed after 1.5 s idle, four times, `nvidia-smi` right after):
```
spin 0:  3.17 us (SM 1755, mem 9751 MHz)   3.17   9.73 (SM 345, mem 810)   11.42 (SM 210, mem 405)
spin 4:  2.87 us (SM 1965, mem 9751)       3.12  14.59 (SM 450, mem 810)   18.23 (SM 210, mem 405)
```
The 3090 drops to an idle state a few seconds idle (memory 405 MHz against 9751), and a short timing runs 3-6x slow. A
15 ms spin-up per timing does not lift it: from idle, sustained FMA load took 31, 5 and 37 warm-up steps (2.1 s, 0.5 s,
2.2 s) before the memory clock reached its maximum. The telemetry did not flag it: an idle clock sets no throttle reason.

Fix: `Bench::warm_up` (FMA batches until `nvidia-smi` shows the memory clock at 90% of `clocks.max.mem` or more, up to
5 s; 0.5 s without telemetry), run before the roofline, a comparison and a diagnosis; telemetry is now sampled right
after each timing, and a timing taken at a slowed or idle clock (`GpuState::problem`) is retaken once warm, else
reported. The roofline is measured once per `Bench`.

Two runs from idle (8 s apart), `diagnose_exact_matvec`:
```
exact 8192 x 256, 1 lane a block:   8.02 / 8.06 us, 31% of read; no weights -28%, no activations -38%, no writes -1%
  verdict: latency on activations (38%)
exact 8192 x 256, 8 lanes a block:  8.55 / 9.61 us, 29% / 26%; no weights -15% / -14%, no activations -8%
  verdict: latency on weights
exact 8192 x 256, 4 lanes (shipped): 6.81 / 7.42 us, 36% / 33%; no weights -23%, no activations -15%
  verdict: latency on weights (22-23%)
exact 260 x 8192, 4 lanes:          6.94 / 7.31 us, 36% / 34%; no weights -26%, no activations -19%
  verdict: latency on weights (25-26%)
exact 16384 x 8192, 4 lanes:        175.5 / 176.3 us
  verdict: memory, 89% of the read roofline
```
Against Run 67's hand probes: a lane a block's activation stub saved 41% there (9.2 -> 5.4), 38-39% here, verdict
activations (Run 67: uncoalesced activation reads); 8 lanes: weights (Run 67: a block a lane freed the weight side). The
shipped 4-lane kernel still waits on its weight reads at decode shapes (a quarter of its time, a third of the roofline):
the next lever for it is more weight loads in flight a thread. The verdicts took ~10 s a run, against Run 67's probe
builds.

`scripts/local_ci.sh --vulkan`: 113 of 113 (the verdict order test added).

## Run 9 - 2026-12-10 20:48

Phase 4, the Slang trial, first kernel. Question: is Slang's SPIR-V as fast as hand-written GLSL on the exact Q8_0
matvec, and does its Vulkan path work for this code (16-bit storage, subgroup shuffles and sums, push constants,
shared memory)?

Setup: slangc 2026.23.1 (the GitHub release, unpacked to `~/.local/opt`, `SLANGC` in `~/.cargo/config.toml`);
`kit::compile` picks `slangc` (`-target spirv -profile spirv_1_5 -O3`) for a `.slang` source.
`shaders/mat_vec_exact_q8_0.slang` is a line-for-line port of the GLSL (149 lines against 162), the same probes
included. Translation notes: `StructuredBuffer<uint16_t>` for the u16 reads, `WaveReadLaneAt(v, lane ^ off)` for
`subgroupShuffleXor`, `WaveActiveSum`/`WaveIsFirstLane`, the subgroup id as `index / WaveGetLaneCount()`, and
`[ForceUnroll]`. It compiled on the first try with one warning (the profile widened for the subgroup operations).

`slang_trial_exact_matvec` (`VULKAN_KIT_STATISTICS=1`; both built at test time, alternated A/B, both checked against
the CPU, then each diagnosed):
```
SPIR-V: glsl 8,716 bytes, slang 29,596
registers: glsl 39, slang 35; neither spills; 1024 B shared each
                     A/B slang/glsl   diagnose glsl / slang          verdict (both)
8192 x 256           0.960            6.81 / 6.75 us                 latency on weights (23% / 18%)
260 x 8192           0.951            6.89 / 6.24 us                 latency on weights
2048 x 2048          0.968            11.05 / 11.84 us               latency on weights
2048 x 2048, 4 rows  0.994            22.62 / 19.52 us               latency on activations (29% / 26%)
16384 x 8192         1.028            175.9 / 179.3 us               memory (89% / 87%); A/B spread 9-10%, power cap
```
Errors against the CPU are identical (1.1e-7 to 1.5e-7) for both builds at every shape.

Findings:
- Slang's SPIR-V runs level with GLSL here (within 5% either way in the A/B), with 4 fewer registers. The open question
  in the proposal ("is Slang's Vulkan output as fast as hand-written GLSL") is answered yes for this kernel on NVIDIA.
- The harness disagrees with itself by up to ~7% on the same kernel between its alternated A/B and the separate
  diagnosis (2048 x 2048: A/B slang 3% faster, diagnosis 7% slower; 4 rows: A/B level, diagnosis 14% faster). Differences
  under ~10% need the A/B, repeated, not a diagnosis.
- The trial's real question is the generic family: the plain and GLU matvecs are one GLSL body (`mat_vec_head.glsl` +
  `mat_vec_main.glsl`, 280 lines) specialised by `#ifdef` (GLU, Q8_OUT, SHORT_ROWS) and a per-type include into 30
  stub shaders. Next: port that body to Slang with an interface for the block type and generic parameters for GLU and
  the int8 tail, and A/B the Q8_0 plain and GLU builds.

## Run 10 - 2026-12-10 20:52

Phase 4, second kernel: can one generic Slang body replace the `#ifdef`-specialised GLSL matvec family, at no cost?

`shaders/mat_vecs.slang` (208 lines): `mat_vec_head.glsl` + `mat_vec_main.glsl`'s arithmetic as
`mat_vecs<B : IBlock, let G : bool>`. The block type is an interface (`SUPER_VALUES`, `SUPER_U16`, `unpack_sub`,
`block_dot`) with `Q8_0` and `Q4_0` implementing it, the GLU a generic bool, THREADS and ROWS defines. Left out: the
int8 output tail (Q8_OUT), the short-row build, and the other 11 block types. The type picks by `-DBLOCK=Q8_0`, one
entry point a build. `int8_dot.glsl`'s packed dot is `dot4add_i8packed`. It compiled first try (the same profile
warning as Run 9).

`slang_trial_mat_vecs` (activations quantized once outside the timing, both builds dispatched with the same buffers,
both checked against the CPU at 2e-2; `VULKAN_KIT_STATISTICS=1`), slang time / glsl time:
```
                         Q8_0 plain   Q8_0 GLU          Q4_0 plain   Q4_0 GLU
2048 x 2048, 1 row       0.985/0.985  0.965/0.965       0.992/0.991  0.986/0.980
512 x 2048, 1 row        0.989/0.991  0.948/0.950       1.000/1.000  0.980/0.982
2048 x 2048, 4 rows      0.985/0.984  (5.658)/0.950     0.992/0.993  0.965/0.966
2048 x 8192, 1 row       0.996/0.995  0.987/0.986       0.981/0.980  0.995/0.995
registers glsl/slang     67/64 (long 64/60)  112/116    68/60 (long 59/60)  111/115
```
(two runs a cell). Errors identical to the GLSL at every case. The one outlier (5.66x) came with a 757% spread on GLSL
and 131% on Slang; the rerun read 0.950 at 0.2%. The harness reported no problem for it: a spread that large is not
yet a flagged problem, and should be.

Findings:
- Slang matches or beats GLSL on every case (0-5% faster, GLU the most), from one generic body. Slang's case for the
  family stands: types as an interface instead of an include per type and `#define`s for COEF/XSCALE/W16 selection.
- The adoption cost is the toolchain: the slangc release unpacks to 255 MB (the compiler library 32 MB; 146 MB is
  an LLVM library slangc loads only for CPU targets), a build-time dependency beside glslc for anyone building the
  Vulkan feature. Shipped SPIR-V grows 3-3.5x (28-43 KB a build at -O3 against 8-9 KB from glslc), which counts
  against the embedded kernels' size.
- Why bigger (opcode count, Q8_0 plain): Slang's 1,616 instructions against glslc's 605, 222 labels against 36 and
  128 packed dots against 16. Not debug info: `[ForceUnroll]` unrolls in the SPIR-V (8 activation rows x 2 rows x 8
  dots), where glslc leaves `[[unroll]]` loops rolled with a hint for the driver. With `[unroll]` (the hint) the same
  Slang source builds to 9,224 bytes, smaller than glslc's 10,504; its speed is not yet measured.
- Not tested: the remaining 11 block types (K-quants and i-quants, with shared lookup tables), Q8_OUT's atomics and
  clustered subgroup ops, the MoE matvecs, the cooperative-matrix prompt matmuls (Slang's `CoopMat` path on NVIDIA's
  `VK_NV_cooperative_matrix2` is the riskiest piece), and the laptop's RADV.

## Run 11 - 2026-12-10 21:06

Question: is Run 10's 0-5% Slang win from Slang, or from `[ForceUnroll]` unrolling in the SPIR-V? `mat_vecs.slang`
now uses the `[unroll]` hint unless built with `FORCE_UNROLL`; `slang_trial_mat_vecs` times GLSL, Slang with the hint
and Slang forced, three ways, two runs.

```
                       hint/glsl (2 runs)   forced/glsl (2 runs)
Q8_0 plain, 4 shapes   0.997-1.002          0.987-0.995 (one 1.058)
Q8_0 GLU,   4 shapes   0.999-1.002          0.947-0.987
Q4_0 plain, 4 shapes   0.998-1.004          0.985-1.001
Q4_0 GLU,   4 shapes   0.998-1.009          0.955-0.995
registers: hint = glsl (67 Q8_0 plain); forced 64 plain, 116 GLU against 112
```
With the hint, Slang's build runs exactly as GLSL (same registers, within 0.5%): the Slang compiler adds nothing to
speed. The win is the unrolling done before NVIDIA's compiler sees the loop, worth 3-5% on the GLU matvecs and ~1% on
the plain ones. That is available to GLSL without Slang (hand-unrolled loops, or an unroll pass over the SPIR-V at
build time).

Implication: Slang's case reduces to authoring (generics and interfaces in place of `#ifdef`s and an include a type)
against a 255 MB build dependency. Harvest the unroll in the GLSL instead.

## Run 12 - 2026-12-10 21:15

Run 11's unroll in GLSL: `mat_vec_main.glsl` gains an `UNROLL_M` path (the activation-row accumulation and reduction
loops as eight guarded macro expansions, `ACCUM_ROW`/`REDUCE_ROW`); `unrolled_mat_vecs_compare` (the Slang trial
bench, rewritten; the Slang shaders removed) A/Bs each shipped build against its stub compiled with `UNROLL_M`, two
runs. Q8_0/Q4_0 check against the CPU, Q4_K/Q6_K against the shipped output (identical: error 0 in every case).

unrolled / shipped, run 1 / run 2 (noisy readings, spread > 20%, dropped):
```
                     1 row 2048^2   1 row 512x2048   4 rows 2048^2   1 row 2048x8192
Q8_0 plain           1.001/1.004    1.022/1.022      0.971/0.969     1.003/1.003
Q8_0 GLU             0.976/0.976    0.976/0.973      0.949/0.946     0.992/0.992
Q4_0 plain           1.018/-        1.039/-          0.973/0.974     -/0.989
Q4_0 GLU             0.998/0.998    1.010/1.008      0.956/0.953     -/1.008
Q4_K plain           -/-            1.018/1.019      0.968/0.969     1.034/1.033
Q4_K GLU             1.007/1.007    1.005/1.004      0.953/0.952     1.017/1.016
Q6_K plain           1.005/1.003    1.015/1.018      -/0.963         1.007/1.006
Q6_K GLU             1.001/1.000    -/-              0.958/0.958     0.994/0.994
```
The hand unroll is not Slang's forced build: it wins 3-5% wherever 4 activation rows run (every type, plain and GLU),
and 2.5% on the 1-row Q8_0 GLU, but costs 1-4% on most 1-row plain cases. Registers: Q8_0 plain 67 -> 64, Q4_0 68 ->
60, Q8_0 GLU 112 -> 114, Q4_0 GLU 111 -> 106.

The harness flagged one sample (memory at 810 MHz, retaken) but none of the 90-1118% spreads; their medians held.

Implication: unrolling pays for multi-row (verify) dispatches, not single-row decode. Options: a second build of the
family used for 2-8 rows (doubles those pipelines), or leave as is.

## Run 13 - 2026-12-10 21:16

Does the unroll's gain grow with activation rows? The same bench at 2 and 8 rows (one run; spreads over 20% dropped):
```
unrolled / shipped   2048^2, 2 rows   2048^2, 8 rows   512x2048, 2 rows   512x2048, 8 rows
Q8_0 plain           0.990            0.935            1.000              0.925
Q8_0 GLU             0.971            0.930            0.955              0.898
Q4_0 plain           1.006            0.929            1.011              0.925
Q4_0 GLU             0.969            0.921            0.974              0.905
Q4_K plain           -                0.928            0.998              -
Q4_K GLU             0.980            0.919            0.980              0.916
Q6_K plain           1.005            0.935            -                  0.931
Q6_K GLU             0.969            -                0.970              0.914
```
It grows with rows: 7-10% at 8 (a DFlash verify of 7 drafts and the token), 3-5% at 4, 2-4% on GLU at 2 and level on
plain at 2. With Run 12's 1-row losses, the rule is the unrolled build from 2 rows (GLU) and 3 (plain) up, the shipped
one below.

## Run 14 - 2026-12-10 21:30

Shipped: the unrolled builds as their own stubs (`mul_mat_vecs_multi_*`, `mul_mat_vecs_multi_long_*`,
`mul_mat_vecs_glu_multi_*`, 29 of them, `#define UNROLL_M` over the existing stub), picked from 3 activation rows
(plain) and 2 (GLU, the fused Q8_0 one included); 1-row decode keeps the shipped builds. `--vulkan`: 113 of 113.

End to end, `scratchpad/vk/dflash_ab.sh kit unroll`: Qwen4-35B-A3B UD-IQ4_XS on Vulkan (default offload plan) with
its DFlash 2 drafter (q4k, 7 drafts, so 8-row verifies), steady greedy 600-token decode, alternated twice, 18:57's
binary against this branch's:
```
kit 53.9  unroll 53.9  kit 53.7  unroll 53.8 tok/s; greedy 200-token text identical
```
Level, as expected for this model: its verify time is the offloaded experts and the MoE matvecs, which take their own
code path (the `moe_mat_vecs` builds do not reach the unrolled loops), and acceptance here is low (len ~2). No stock
dense 27B GGUF is on disk (recipe A's IQ4_KS does not run on Vulkan) to show the dense gain end to end. The next
lever along this line is the same unroll in the MoE matvecs.

## Run 15 - 2026-12-10 22:34

**Change:** two kit additions the verify-matvec work needed. `Device::cooperative_matrix_shapes` lists the driver's
cooperative-matrix multiplies (the 3090: 17, int8 16x8x32 and 16x16x32 among them, f16 16x8x16 / 16x8x8 / 16x16x16).
`Subject::work_probes`: a kernel's own probes beside the access ones, each a define stubbing out a kind of work; the
verdict reads "work on <name>" when its saving is the largest. New device test
`a_work_probe_names_the_work_that_bounds_a_kernel` (subject `shaders/tests/probed.comp`, a read and a dependent FMA
chain).

**Found:** the test's first subject was memory bound (256 FMAs a 16-byte word: "memory: 82%"); at 4096 its no-weights
stub, a constant, let the compiler fold the whole chain ("no weights -98%", verdict latency on weights). With the stub
from the index: no fma -95%, verdict work on fma. The rule (a stub must stay unknown to the compiler) is now in
`PROBES`' doc. On `mul_mvc_iq4_ks` the work probes put decode at 5-12% and products at 15-30% (backend log Run 74).

## Run 16 - 2026-12-10 23:28

**Question:** which kit gaps slowed the recipe A work (backend Runs 71-76), and whether the measures that close them
would have caught what they missed.

Three gaps:
- The live profile charged a copy, update or fill to the next dispatch's timestamp.
- It never counted the host's own reads and writes of device memory.
- A comparison printed a ratio however noisy its rounds were.

The DFlash drafter's full-vocabulary readback (backend Run 76) was found only through `perf`, and `convert_f16` read
15-85 us in a bench because it carried the activation upload.

**Added:**
- Recorder transfers (`copy`, `copies`, `update`, `fill`) are profiled as rows of their own.
- `Buffer` reads (`read_into`, `read_mapped`, `PendingRead::finish`) and in-place or inline writes are counted
  while profiling, giving a line per window: "host transfers: read back N MB in K (largest L MB), uploaded ...".
- `Outcome::overlaps`: a comparison marks a ratio `~` and lists a problem when a variant's samples meet the first's.
- Tests: `a_profile_counts_host_transfers_and_times_copies_apart` (device; break probes: no copy row fails, no byte
  count fails) and `a_ratio_within_the_rounds_noise_is_marked` (unit).

**Checked on recipe A + DFlash 2 (3090):**
- With the device top-k: "read back 19.1 MB in 233 (largest 0.24 MB)".
- A scratch build with the host top-k put back: "read back 438.6 MB in 184 (largest 6.95 MB)", plus a `copy` row of
  141 us each.

The 6.95 MB is one draft block's logits (7 rows of 248K floats), so the first profile would have named it.

The first cut keyed copy rows by byte count, which split the table into a row per size; they are one row per kind
now.

## Run 17 - 2026-12-10 23:58

**Question:** why `a_work_probe_names_the_work_that_bounds_a_kernel` failed once in a full `--vulkan` run (passing
alone, three of three).

**Found:** its diagnosis read "memory: 467% of the read roofline" against a roofline of 15 GB/s (the 3090 reads about
900), while the FMA probe saved 95%. The read roofline is measured once per bench, with no check on the result; that
time it was measured beside the suite's other GPU tests. A share past 100% can only mean a roofline measured slow,
yet it still won the verdict as "memory".

**Changed:**
- A share past 110% of the measured roofline makes the verdict "unknown: ... measured slow; rerun with the GPU to
  itself", with a problem saying the same, instead of "memory".
- A unit case reuses that failing run's own numbers.
- `.config/nextest.toml` runs the kit's `diagnose::` tests alone, as it runs the rlimit test.

## Run 18 - 2026-12-11 05:45

**Question:** after the dot matmul change (backend Run 81), the live profile listed `matmul_f32_dot` at
`m=8 n=96 k=5120` as 0.1-0.2 us a dispatch and 39-77 TFLOPS, past the 3090's peak. Why?

**Found:** a dispatch's time is its end timestamp less the previous dispatch's (BOTTOM_OF_PIPE each), the advance of
the stream's end. That row never waited on a barrier: it reads the same input as the n=1280 product beside it and
finishes inside that one's span, so it only adds ~0.1 us. The total is right (the spans add up); the row's rate is
not a rate.

**Change:** a row shows a rate only when every one of its dispatches waited; otherwise "(N overlapped: marginal time,
no rate)". Unit test `a_rate_shows_only_where_every_dispatch_waited`; README says what a dispatch's time is.

## Run 19 - 2026-12-11 07:20

**Question:** NVIDIA's Vulkan driver lists int8 cooperative matrices only at K = 32, while Ampere's int8 MMA also
takes K = 16 (CUDA's Q6_K verify kernel uses it, one MMA per 16-value sub-block). Does the driver's compiler take the
unlisted shape anyway, or does cooperative matrix 2 offer it as a flexible size?

**Change:** `Bench::check_matrix_shape(operands, m, n, k)` builds a one-subgroup multiply of the shape
(`shaders/checks/matrix_shape.comp`, int8 into int32 or f16 into f32), runs it on small integers (exact in either
type) against the CPU's products, and reports `Listed`, `Unlisted` or `Fails(why)`.
`Device::cooperative_matrix_flexible_shapes` reads VK_NV_cooperative_matrix2's flexible granularities (a hand-loaded
entry point; ash 0.38 predates the extension). `Features::shader_int8`: shaderInt8 is enabled wherever the device has
it with cooperative matrices (it was enabled only for RDNA3's int8 layout). Device test
`listed_matrix_shapes_check_out_and_unlisted_ones_are_tried`: every listed int8 and f16 subgroup shape must come back
`Listed`, then the candidates are tried.

**Found (RTX 3090, driver 620.70.10):**

| shape | result |
|---|---|
| the 5 listed int8 and f16 subgroup shapes | `Listed` |
| int8 16x8x16 | `Fails("wrong: 128 of 128 products, first (0, 0): 0 for 34")` |
| int8 16x16x16 | `Fails("wrong: 254 of 256 products, ...")` |
| f16 16x8x32 | `Unlisted` (correct) |

Flexible granularities: int8 K = 32 at every scope (subgroup; workgroups of 32 to 256 invocations), f16 K = 16.

**Implies:** the int8 K = 16 shapes build and silently compute zeros: no K = 16 int8 path on this driver, listed or
not. The check's `Fails` on them is also its negative case (a shape that runs but is wrong is caught).

## Run 20 - 2026-12-12 06:03

Question: the Gemma 4 12B Vulkan work (`sliding_window_kv_investigation.md` Runs 11-13) leaned on the profiler; where
did it fall short, and do the fixes catch what it missed?

Shortcomings found there:
- The planner never ranked the attention kernels (the largest prompt cost): `paged_prefill`, `qsa_rows_attention`
  and `paged_decode` declared no work, so their rows had no bound. Their throughput was worked out by hand.
- `VULKAN_KIT_HOST_PHASES` put ~520 us a dispatch in `alloc` and stopped there; splitting it took temporary timers.
- Nothing reported device-memory churn, which was the actual fault (a dead context-sized cache crowding the pool).
- A memory note said decode profiles need `INFERENCE_VULKAN_REPLAY=0`.

Changes:
- The three attention ops declare their useful work: (row, key) pairs within causal and window bounds times heads
  times both head widths as multiply-adds, each kv head's positions read once (`CacheShape::position_bytes`, a
  quantized row's data and scales) plus f32 query and output rows as bytes. Rows key on heads, kv heads, head size
  and window, not context, so a prompt's chunks pool into one row. QSA and decode declare their bound (every cell of
  the width, the longest context), since kept cells and context lengths are on the device.
- `alloc` prints its parts: waiting on batches for room, freeing idle buffers (stale drain, `make_room`, the
  out-of-memory retry's drain), new device memory.
- Each profile window prints device memory allocated and freed (MB, count, largest), waits on a batch for room, and
  the most device memory held.

Checks (Gemma 4 12B, 3090, `needle.py 170000` = 39,306 tokens):
- Prefill planner: `paged_prefill_cm2_h512 heads=16/1 head=512` 2,396 ms a window, 47% of its compute bound, 25.6% of
  GPU time lost, first row; the sliding build 61%.
- Decode planner: `paged_decode_stream_c64_f16 heads=16/8 head=256 window=1024` first row at 42% of its bandwidth
  bound (154 ms a window lost), ahead of the q4_0 GLU matvec at 90%.
- The dead preallocation put back for one build: each window 40-43 GB allocated and freed in ~3,300 allocations,
  ~1,600 waits for room; `alloc` 514 us = 328 waiting for room + 70 freeing + 115 new memory. Without it: 0 allocated,
  0 waits, 23.7 GB held.
- Replay: Gemma 4 does not replay decode by default (`replays_vulkan_decode`), which is why its profile looked like a
  replay-off one. Forced on (`INFERENCE_VULKAN_REPLAY=1`), the profile times replayed dispatches as usual (340K a
  window). Replay itself is slower here, 57-59 tok/s against 68: ~3.5 ms a token of idle between batches.

## Run 21 - 2026-12-12 07:30

Post-analysis: what the kit gave the Gemma 4 12B prompt work (`sliding_window_kv_investigation.md` Runs 11-14), and
why it ended with llama.cpp's `test-backend-ops` answering the questions.

Helped:
- The profile's per-kernel rows named the head-512 prompt kernel, and its dispatch counts (~16 a layer a chunk) led to
  the piece cap fix. Host phases and (after Run 20) the churn line explain host stalls directly.
- The planner, once the attention ops declared work, put that kernel first.

Did not help, by what llama.cpp was needed for:
- What this op can reach on this GPU. `Peaks` holds one compute rate, the scalar f32 FMA probe (34-36 TFLOPS), and
  `plan` clips each row's bound to its measured time. Matrix-core kernels beat that bound: the q4_0 cm2 matmuls printed
  53-66 TFLOPS while their planner rows said "100% of its compute bound, 0.0 ms lost". Run 13 read that as "the
  matmuls are done"; it was the planner's peak that was wrong. Against the 3090's tensor-core ceilings (~71 dense with
  f32 accumulation, ~142 with f16), those matmuls sit near the f32 one and at under half the f16 one, which is where
  llama.cpp's 84-92 TFLOPS come from (Run 14). The head-512 attention read "47% of its compute bound" against 34; against
  71 it is ~22%. With matrix-core peaks the planner would have pointed at accumulation precision without llama.cpp.
- Trying a kernel variant. The kit's `Bench::compare` (checks, mutant probes, diagnose) exists, but only the matvecs
  have benches; nothing benches paged prefill or decode. Each direct-load variant cost a CLI rebuild (~5-10 min) and
  needle runs of minutes, one of them past a 600 s timeout, where a bench would have timed it in seconds against the
  staged kernel at Gemma's shapes.
- Why a variant is slow. The direct loads lost 4x and 1.4x and the reason is still unknown: NVIDIA exposes no
  `VK_KHR_performance_query`, and the kit's diagnose probes only run under a bench.
- A reference time for the same op. Correct peaks cover most of this; an external number stays useful as a
  cross-check, not as the way to find the bound.

Next for the kit, by what they would have saved here:
1. Matrix-core peaks in the roofline (f16 inputs with f32 and with f16 accumulation; int8 where the driver computes
   it), ops declaring which unit their multiply-adds run on, and the planner flagging a row that beats its bound
   instead of clipping it to 100%.
2. Benches for paged prefill and decode at model shapes (Gemma 4 head 512 and its sliding 256, a Qwen head 128 / 256),
   so `Bench::compare` and `diagnose` take attention variants.

## Run 22 - 2026-12-12 07:55

Question: Run 21's first gap. What does the kit need to know about the hardware (device and host) so a kernel's bound
comes from the machine it runs on, not from one scalar FMA probe, and does that change what the planner says?

Changes:
- `Bench::roofline` measures every unit multiply-adds run on: f32 FMA (as before), packed f16 FMA, int8 dot products,
  and each operand and accumulator pair of cooperative matrices the driver lists at subgroup scope, on its largest
  listed shape. A pair is multiplied against a CPU product first (`Bench::check_matrix`, any listed type: f16, bf16,
  fp8, int8); one that computes wrongly or will not build is reported with why, not timed. bf16 and fp8 types and
  matrices are enabled where the device has them (`VK_KHR_shader_bfloat16`, `VK_EXT_shader_float8`).
- The host's side: copies over the bus both ways, a shader's reads of host memory (what `--pa-kv-on-host` and offloaded
  weights read at), one host thread's copies, and the PCIe link from sysfs at the device's PCI address
  (`VK_EXT_pci_bus_info`) with the host port's top speed.
- Each pipeline names its unit from its SPIR-V (`OpTypeCooperativeMatrixKHR` component types and uses; `OpSDot` and
  kin; else f32 FMA). The planner reads each row against its unit, names a faster unit for a compute-bound row (1.2x
  or more), flags a row faster than its bound, reads `profile_host_bytes` against the bus, and the host transfer line
  against the measured bus rates. Attention ops declare a host-memory cache's reads as host bytes.
- `Bench::diagnose` reads `Subject::macs` against the pipeline's unit; `Sample::units` lists a timing's pipelines and
  units, and `Roofline::bound` gives the least time some work can take on the fastest of them.

Probe pitfalls hit on the way (each a factor in the reported peak, so worth keeping):
- The matrix probe first read 155 TFLOPS f16 into f32 (spec ~71): it tested only `sum[0]`, and Ampere runs a
  16x16x16 multiply as two 16x8 instructions, element 0 in the first; the compiler dropped the second. Folding every
  element into the test gave 78.4 (the spec at the 3090's ~1.86 GHz boost rather than 1.695).
- Identical accumulator chains can merge; each now starts from a different value (no change measured here, kept as a
  guard for other compilers).
- One process read every peak ~10% low (f32 FMA 34.0 against 37.5) with bf16 matrices at half and uploads at 7.6 GB/s:
  a clock dip during single timings. Each peak is now the fastest of three.

Command: `cargo nextest run -p vulkan-kernel-kit ... --features vulkan,vulkan-kernel-kit/device-tests -E
'test(roofline_and_floor)' --no-capture` (3090, LAN server idle beside it), three runs within 1%:
- device: read 889 GB/s, copy 840, f32 FMA 37.1-37.8 TFLOPS, f16 FMA 38.3-39.4, int8 dot 48 TOPS.
- matrices: i8/u8 into i32/u32 16x16x32 304-306 TOPS; f16 into f16 152-153; f16 into f32 79.0-79.6; bf16 into f32
  79.0-79.6. Every listed pair multiplies correctly, int8 included.
- host: upload 12.4 GB/s, download 13.0, shader reads of host memory 12.2-12.5, one thread copies 15.9 GB/s, 16
  threads; PCIe 8 GT/s x16 while transferring. The 3090 takes 16 GT/s x16 but its port (the i7-10700K's x16
  controller) tops out at 8 GT/s: the host caps every transfer at PCIe 3 (15.8 GB/s, ~13 measured). Expert offload and
  host K/V on this box run at half what the GPU could take.

So against Run 21: the q4_0 cm2 matmuls (53-66 TFLOPS, f16 into f32) are 67-83% of their unit's 79, not 100% of 34,
and f16 into f16 peaks at 152 beside them, which the planner now names. The head-512 prompt attention's "47% of its
compute bound" becomes ~20%.

Command: `attention_against_its_bounds` (new, `#[ignore]` benchmark, replaces `prompt_attention_throughput`): a
512-row prompt chunk and a decode step at 4K / 16K / 32K over f16 caches at four model shapes, timed by the kit, each
against its bound on the fastest unit its pipelines ran on (useful multiply-adds within causal and window bounds; each
kv head's cache read once). 6.7 s for all of it; this run's process sat ~10% under the peaks above, so shares read
~10% high:
- Gemma 4 full (16/1, head 512, block 32): prompt 4.17 / 17.06 / 34.24 ms, 15.5-15.9 TFLOPS, 22-23% of its compute
  bound (f16 into f32). Decode 77 / 376 / 743 us: 90-109 GB/s of cache, 10-12% of its bandwidth bound.
- Gemma 4 sliding (16/8, head 256, window 1024): prompt 0.50-0.54 ms, 23-25%. Decode 29 us, 33%.
- Qwen4 full (16/2, head 256, block 16): prompt 1.25 / 4.55 / 9.00 ms, 37-43%. Decode 40 / 85 / 206 us, 23-45%.
- GQA head 128 (32/8, block 16, the cm1 prompt kernel): prompt 19-21%. Decode 51-57%.

Findings the bench gives that nothing showed before:
- Gemma 4's head-512 decode is the worst kernel by its bound, at 10%: 743 us at 32K for 67 MB of cache. Sixteen
  query heads share one kv head; the kernel likely reads the cache once per head group slice rather than once.
- Every prompt kernel sits at 20-43% of the f16-into-f32 matrix peak; the head-128 cm1 build is as far off as Gemma's
  head 512, so the 1.2x llama.cpp lead (Run 21) is not specific to head 512.

The first CLI run printed no matrix peaks: the probe kernels compiled at runtime with whatever `glslc` the process
found, and outside cargo that was the system's 2023 one (no `GL_EXT_bfloat16`, and it failed the f16 peak kernel too).
A runtime that needs a shader compiler to know its own hardware is wrong, so the check and peak kernels are now built
in: one SPIR-V per operand and accumulator pair from `build.rs` (a pair the build's glslc cannot compile is left out
with a warning and reported "not built"), with m, n, k and the workgroup width as specialization constants
(`PipelineSpec::constants`, ids 0..n). The kit's 27 device tests pass with them, peaks unchanged.

Command: `serve.sh .../inference peaks --vulkan` with `VULKAN_KIT_PROFILE=1`, `needle.py 80000` (18,631 tokens, 12.7 s,
correct) then `dec.py` (512 tokens, 67.2 tok/s). The profile opens with the hardware report (matrices 79 / 143 /
291-303 as above, host 12.5 / 13.1 GB/s, the PCIe 3 cap). Planner, prompt window:
- `paged_prefill_cm2_h512` 20% of its compute bound (f16>f32 matrix), first row; `paged_prefill_cm2` (sliding) 25%.
- `mul_mm_cm2_q4_0` rows at 38-84% of the f16>f32 matrix bound, each with "f16>f16 matrix peaks at 143"; before this
  run they read 100% of a 34 TFLOPS FMA bound with 0 ms lost.
Decode window (prompt tail and decode): `paged_decode_h512_f16` 13% of its bandwidth bound (f32 FMA), as the bench
found; the q4_0 matvecs named int8 dot at 56-90%; host transfers 170 MB read back, 13 ms at the bus's 13.1 GB/s.

Next (not in this change): the head-512 decode kernel (10-13% of its bound at 16-32K), the prompt attention kernels
(20-43% of the matrix peak), and f16 accumulation for the q4_0 matmuls (143 against 79; needs a KLD check).

## Run 23 - 2026-12-12 08:12

Question: replay Run 21's four shortcomings with Run 22's kit. Would it now give what llama.cpp and the end-to-end
runs had to?

1. What the op can reach. The planner on Gemma 4 (Run 22) puts each q4_0 cm2 matmul at 38-84% of the f16-into-f32
   matrix bound and prints "f16>f16 matrix peaks at 143" beside it: accumulation precision as the lever, which is what
   llama.cpp's `_f16acc` pipelines (84-92 TFLOPS) showed. The head-512 prompt attention reads 19-20%, not 47%. Answered
   by the kit alone.
2. Trying a kernel variant. New `prompt_attention_variants_compare` (`#[ignore]`): `.comp` files from
   `INFERENCE_VULKAN_PREFILL_VARIANTS`, compiled at run time, dispatched through the new `paged_prefill_on` (the op with
   a variant cm2 pipeline, as `mat_vec_exact_on` is for the matvec), compared in alternated rounds against the shipped
   kernel at Gemma 4's full-attention shape (16/1, head 512, block 32, shuffled table, random f16 caches), each checked
   against the shipped output, with a break probe (the first variant with its K reads stubbed out). Run 14's variants
   from the scratchpad, in a copy of the shader directory:
   - 4K: shipped 4.25 ms; staged rebuilt at run time 4.23 (within noise, the control); V direct 10.38 (2.44x); K and V
     through decode functors 63.4 (14.9x). 16K: 16.9 / 17.3 / 43.0 (2.54x) / 264.6 (15.6x). Every variant error 0
     (bit-identical), the break probe 0.36-0.40: the check reaches the kernel.
   - Run 14 got the same ranking from a CLI rebuild a variant and needle runs of minutes (one past 600 s); here 97 s
     for all of it, mostly the functor variant's own time.
3. Why a variant is slow. Diagnose with the kernel's own probes (`PROBE_NO_K`, `PROBE_NO_V`: the cache reads stubbed
   out, added to the scratch copies; the direct variant's V read becomes a shared-memory load), 4K:
   - V direct: "work on v loads: 78% of the time". The tensor load of V from the paged cache is the whole loss, not the
     K staging (10%).
   - Shipped (staged): V staging 33%, K staging 15-16%. The kernel waits on its cache reads about half its time at 20%
     of the matrix peak: the rewrite's target is overlapping the next tile's reads with this tile's multiplies (double
     buffering), not the matrix work.
   - Functor: "occupancy or issue: no access costs 10%": the decode callbacks themselves.
   Run 14 could not say why the direct loads lost; this does.
4. A reference time. The kit gives 19-20% of the matrix bound, so 5x headroom, without llama.cpp; llama.cpp's 19-21
   TFLOPS (24-27% of 78.4) says only that 1.2x of it is reached elsewhere. A cross-check, no longer the way to find
   the gap.

Kit and harness gaps this replay hit, fixed in it:
- Diagnose compiled for Vulkan 1.2 only; cm2 kernels need SPIR-V 1.6: `Subject::target`.
- The op had no way to take a variant pipeline: `paged_prefill_on` (inference-vulkan). Decode and the matmuls'
  cm2 path have none yet; each op benched with variants needs one.

Still short:
- Diagnose reads declared useful bytes ("0% of the read roofline" here), but attention reads each K/V tile once per
  row group, so the traffic it actually moves is many times that; a traffic figure beside the useful one would say
  whether the probes' 50% is bandwidth or latency.
- No stall counters (NVIDIA has no performance query); the probes stood in for them here because the kernel's loads
  could be stubbed one at a time.

## Run 24 - 2026-12-12 08:30

Question: replay the work behind #1239 (`sliding_window_kv_investigation.md` Runs 12-13) with its faults put back.
Would the kit now have given what tracing `zeros`, temporary timers in `Buffer::placed`, `perf` and llama.cpp did?
Run 20 put one fault back but only checked that the new counters lit up.

Method: one CLI build with three temporary toggles (not committed; kept as a scratch patch): the dead per-request
preallocation (`REPLAY_PREALLOC`), prompt attention in pieces on a discrete GPU (`REPLAY_PIECES`), the cm1 head-512
kernel in place of cm2 (`REPLAY_CM1`). Gemma 4 12B q4_0 on the 3090, `VULKAN_KIT_PROFILE=1 VULKAN_KIT_HOST_PHASES=1`,
one 39,306-token needle prompt each, after a warm-up prompt; `dec.py` for decode.

Times: clean 32.7 s, preallocation 62.8, pieces 34.2, cm1 56.4; all correct. Each fault reproduces.

With #1240's kit:
- cm1 (Run 12's start): planner first row `paged_prefill_cm_h512_f16` at 8% of its f16>f32 matrix bound, 55% of the
  GPU time lost. Run 12 worked its ~5 TFLOPS out by hand. Answered.
- Preallocation (Run 12's churn): each window 59 GB allocated and freed in 4,467 allocations (largest 33.55 MB), 1,840
  waits for room, the GPU idle 2.4 s of 5, `alloc` 446 us = 246 waiting for room + 82 freeing + 118 new memory. The
  churn and its cost are plain. The cause is not: nothing names what crowds the pool, and "held at most" reads 23.8 GB
  against the clean run's 23.5 (the pool sits at the device's limit either way). Fill rows' host time (1,172 us each
  against 290) is a hint at best.
- Pieces (Run 13): worse than before. Ten of the head-512 kernel's 592 dispatches ran beside their predecessor, so its
  whole row lost its rate and dropped out of the planner: the top kernel vanished. Nothing gives a dispatch's
  workgroup count, so Run 13's "20 workgroups on 82 SMs" could be neither checked nor found.
- Decode (Run 13): the idle line's 346 gaps over 1 ms (435 ms) and the transfer line's 342 read-backs of 1.05 MB carry
  Run 13's "~1.3 ms gap behind each logits read", but only by matching counts by eye. The planner also has
  `paged_decode_h512_f16` at 9% of its bandwidth bound, new since Run 13.

Fixed in the kit:
- A row is read from its dispatches that waited on a barrier, its share of the bound scaled to all its time, and noted
  "read from the dispatches that waited (N overlapped)"; only a row none of whose dispatches waited is left out.
- Each profiled dispatch records its workgroups; the dispatch table gives them a dispatch, and a planner row averaging
  fewer than the device's compute units says so (`Device::compute_units`: VK_NV_shader_sm_builtins, VK_AMD_shader_core_
  properties; ash 0.38's Arm struct predates its core count). The roofline report gives the count (82 here).
- The idle line counts the gaps before a batch submitted after a host read-back, with their time and mean.
- While profiling, each device buffer is tracked from its making to its drop; one read (a read-only binding, a copy's
  source, or a writable binding of what was already written: state updated in place) counts as used. Buffers of 1 MiB
  or more held since before the window that nothing read are reported.

Rerun with the fixes (same toggles):
- Preallocation: "unread device memory: 671.1 MB in 8 buffers older than the window that nothing has read (largest
  83.89 MB)": the per-layer caches, nothing else. Clean run: no such line (below 1 MiB, the first version counted up to
  1,653 buffers of at most 20 KB, 2.3 MB in all, while prefill ran: per-chunk state freed at the request's end).
- Pieces: the head-512 row is back, 20% of its bound, "(20 overlapped)". Its dispatches average 477 workgroups,
  whole chunks 256 (shorter pieces take more context splits), so Run 13's reading was wrong: no SMs sat idle. The
  pieces' 4% shows as the kernel at 15.3 TFLOPS against 16.0 and `paged_decode_reduce` 42.8 ms a window against 15.5.
  Taking whole chunks on a discrete GPU was right; the reason given was not. The small-grid note stays silent, rightly.
- Decode: "342 after a read-back, 428.6 ms (1253 us each): the host's turn with what it read". Run 13's gap, stated.
- Times unchanged with the tracking (32.8 / 62.9 / 34.2 s).

Still short:
- A dead buffer is found, not named: its size class says which op made it (83.89 MB = a context-sized f32 row of one
  kv head), not which caller. A label at allocation (the op recording) would.
- The whole-chunk head-512 kernel runs 256 workgroups on 82 SMs at one workgroup an SM (its shared memory), so 3.1
  waves, the last 12% full: up to ~22% of its time. Workgroups a compute unit (from shared memory and registers) would
  let the planner name wave quantization; a split count giving a multiple of 82 is the experiment.

## Run 25 - 2026-12-12 09:42

Question: two of Run 23-24's open gaps stand between the kit and the next Gemma 4 attention fix: the bytes a kernel
actually moves (is the head-512 prompt kernel's ~50% waiting bandwidth or latency?) and wave quantization (256
workgroups on 82 SMs). Close both, then test the wave idea.

Changes:
- Declared traffic: `Recorder::profile_traffic` beside the useful bytes. Prompt attention declares each row group's
  visible keys and values (a workgroup re-reads them), each split's queries and its partials (`PagedPrefill::traffic`);
  decode its head splits' re-reads and partials. The planner gives it as a multiple of the useful bytes and a share
  of read bandwidth; `Subject::traffic` makes diagnose read it in place of the useful bytes.
- Residency: the roofline probes how many 32-invocation workgroups of seven shared-memory sizes a compute unit holds at
  once (`shaders/residency.comp`, its shared array a specialization constant, timed at k workgroups a unit), with
  NVIDIA's invocations an SM (VK_NV_shader_sm_builtins) and 64K registers. `Pipeline::footprint`: its workgroup size
  from its SPIR-V (`LocalSize`, `LocalSizeId` or a `WorkgroupSize` built-in of specialization constants), registers and
  shared memory from the driver's statistics, which profiling now captures. `Peaks::resident` takes the tightest
  limit; the profile sums each dispatch's part-full last wave's idle share and the planner names it from 5%.

Found:
- 3090 residency: 2 at 48 KB, 4 at 24 KB, 6 at 16 KB, 8 at 12 KB, 12 at 8 KB, 16 at 6 KB and 3 KB: ~100 KB of shared
  memory and 16 workgroups an SM, Ampere's published limits. The head-512 prompt kernel (128 invocations, 255
  registers, 48,784 B) holds 2 an SM, not 1 as Run 24 assumed: 256 workgroups are 1.56 waves of 164, not 3.1 of 82.
- Variant bench diagnose with traffic, 4K: shipped (staged) "54% of read (moved; its useful bytes 0%)", V direct 23%.
  The shipped kernel's waiting is largely bandwidth: each 2-row workgroup re-reads its keys and values (~2 GB a call at
  4K, against a 6 MB L2). The direct load's loss is latency.
- Gemma 4 profile, 39,306 tokens: `paged_prefill_cm2_h512 ... 20% of its compute bound ...; moves 168.2x its useful
  bytes, at 54% of read bandwidth; part-full last waves idle 22% of it (2 workgroups a compute unit, by shared
  memory)`. The q4_0 matmuls show 22-27% wave idle; `m=2048` (64 workgroups) is flagged under one a compute unit.
- The wave experiment (`attention_against_its_bounds`, splits forced by a scratch override; the partials budget holds
  Gemma 4's 512-row chunk to one split at any context): splits 1-6 at 4K / 16K / 32K all within +-4% (splits 1: 4.03 /
  16.49 / 33.16 ms; 3: 3.97 / 16.05 / 32.11; 5: 4.16 / 16.64 / 33.04). Five splits, 7.8 waves near full, gain
  nothing. A part-full last wave of a kernel at half the bandwidth gets the bandwidth to itself and runs faster, so
  the idle estimate is only a bound: the note now says "up to". Negative result: the split count is not the lever.

Implies: the head-512 prompt kernel's lever is its re-reads (rows a workgroup: at 2 rows x 16 heads a workgroup each
key tile serves 32 query rows), then overlapping its loads; not its grid.

## Run 26 - 2026-12-12 19:15

Question: can the kit read hardware counters (warp stall reasons, occupancy) for its own Vulkan dispatches on the 3090,
through NvPerf (`NVIDIA/nvperf-core`: Apache-2.0 headers, EULA runtime `libnvperf_grfx_host.so` from its GitHub release,
2026.4.1, sha256 checked)? The umbrella `nsight-perf-sdk-for-ai` README says Blackwell/Rubin and CUDA only.

Probe (C, scratch, outside the repo): `NVPW_InitializeHost`/`InitializeTarget`, a Vulkan instance, `NVPW_VK_LoadDriver`,
then `NVPW_GPU_PeriodicSampler_IsGpuSupported`. Device count is 0 until a driver is loaded; after it: "NVIDIA GeForce RTX
3090 (GA102)", supported 1. The runtime carries GA10x/AD10x/GH100/GB* chip tables, the Vulkan range profiler
(`NVPW_VK_Profiler_*`: per-command-buffer push/pop range, multi-pass queue sessions) and the stall metrics
(`smsp__average_warps_issue_stalled_*_per_issue_active`, `smsp__pcsamp_warps_issue_stalled_*`).

Prototype: metrics evaluator -> raw dependencies -> raw metrics config and counter data prefix, then a queue session
around two labelled dispatches (a memory stream and a dependent FMA chain). Needs `NVPW_InitializeTarget` before
`NVPW_VK_LoadDriver` (status 3 otherwise), the device extensions the profiler asks for (`VK_KHR_timeline_semaphore`)
with the `timelineSemaphore` feature on. 12 metrics (time, warps active, SM and DRAM throughput, 8 stall reasons) =
53 raw counters, 36 passes; `gpu__time_duration` alone = 1 pass.

Raw finding: every session, even the 1-pass one, never completes on the GPU: `vkQueueWaitIdle` hangs, and polling
`DecodeCounters` for 1 s never collects the pass. The plain dispatch without a session finishes. Kernel log at each run:
28 lines of `NVRM: GPU0 gpuValidateRegOffset_IMPL: User does not have permission to access register offset 0x5x3ac0`
(and 0x...a54, 0x...8c0, 0x...854 across the GPCs). The Nsight Graphics GPU Trace runs (Runs 45-47 of the backend log)
logged the same denials and finished with triage metrics only, which is likely why their export has no stall reasons.
Driver 620.70.10, `RmProfilingAdminOnly: 0`.

Why (open-gpu-kernel-modules 620.85.02, `gpu_access.c`, `gpu_register_access_map.c`): a regop passes for a user only if
the offset is in the chip's compiled user register access map; `RmProfilingAdminOnly=0` only stops RM from removing the
profiling ranges from that map. These 28 offsets are not in it at all; only `osIsAdministrator()` bypasses the check.
So the graphics-side PerfWorks profiler on this driver needs root (or the capability RM treats as admin) on the 3090.

Implies: the kit's NvPerf path is feasible only as a privileged run. Next: confirm the prototype under sudo returns the
12 metrics for both dispatches with plausible values (stream: DRAM-bound, long scoreboard; chain: wait/math). If it
does, the kit loads the runtime when `VULKAN_KIT_PROFILE` asks for counters and says plainly when it is not root.

## Run 27 - 2026-12-12 19:33

Question: does the range profiler complete as root, and if not, does NvPerf's periodic sampler (what Nsight Graphics
GPU Trace does) give stall reasons without root?

Root (user ran it via sudo): no regop denials in the kernel log any more, but the 1-pass and the 36-pass sessions both
still time out on the first pass's fence (5 s), and the process then sits in the driver until SIGKILL lands (Ctrl-C does
nothing). Negative: `NVPW_VK_Profiler_*` replay sessions do not run on this 3090/driver 620.70.10 at all; dropped.

Periodic sampler (scratch C prototype, normal user): `NVPW_GPU_PeriodicSampler_*`, GPU time-interval trigger every
20 us, `NVPA_ACTIVITY_KIND_REALTIME_SAMPLED` config built through the `NVPW_Device_*` metrics evaluator with the
sampler's counter availability, one Start/Stop range around a 200-dispatch command buffer of one kernel, first and last
sample dropped, sample means. Metrics greedily packed into single-pass groups, the workload rerun once per group.
3400-4900 samples a run, none dropped or merged. Raw results (memory stream / dependent FMA chain):

    dram__throughput pct of peak                         94.97 / 7.44
    smsp__issue_active pct of peak                        6.69 / 99.06
    sm__warps_active pct of peak                         82.75 / 96.49
    stalled per issue (stalled_X.sum / issue_active.sum):
      long_scoreboard_pipe_l1tex                         68.06 / 0.00
      lg_throttle                                        33.71 / 0.00
      misc                                               23.85 / 0.03
      short_scoreboard                                    8.19 / 0.01
      not_selected                                        0.43 / 7.58
      wait                                                0.76 / 2.92
      selected                                            1.00 / 0.98   (1 by definition: sanity check)

Not collectible in one sampling pass: the `_per_issue_active.ratio` metrics (2-3 passes, so take the `.sum` counters
and divide), `long_scoreboard.sum` and `mio_throttle.sum` (2 passes; `long_scoreboard_pipe_l1tex` covers the memory
part), `sm__throughput` (15 passes). `smsp__pcsamp_*` names are not in this evaluator.

Implies: the kit can get stall reasons as a normal user by sampling while a bench replays one kernel; no per-dispatch
ranges, so the measured window must hold one kernel only (the benches already replay one kernel back to back). Next:
the kit side behind `VULKAN_KIT_PROFILE`: dlopen the runtime when present, sample each bench kernel's replay window,
print the stall breakdown beside the existing verdict.

## Run 28 - 2026-12-12 19:55

Question: can the kit give per-kernel stall reasons in its own benches, and what do they say about the decode attention
kernels still behind CUDA?

Built: `counters.rs` in the kit (`bench` feature): dlopens `libnvperf_grfx_host.so` (`VULKAN_KIT_NVPERF`, else the kit's
cache dir), opens the periodic sampler through the kit's own Vulkan instance/device (`NVPW_VK_LoadDriver`,
`NVPW_VK_Device_GetDeviceIndex`), packs the metrics into single-pass configs, and samples while `Bench::sample` replays
the work for >= 5 ms of GPU time per config. `Bench::counters`; `VULKAN_KIT_COUNTERS` adds them to every `compare`
variant and `diagnose`.

First version required `smsp__issue_active.sum` in every config: every stall counter then failed to pack (a stall
counter takes a pass to itself beside it), all 17 reported unavailable. Fix: the first config is led by the issue count
(it also tells busy samples from idle ones); stall-only configs are summed over every sample, idle ones adding nothing,
and read as (stalls / GPU ns) / (issues / GPU ns). Check: `selected` (one warp a issue by definition, from a different
pass than the issues) = 0.977 on the bench's FMA kernel; now a test assertion (0.9-1.1). FMA kernel: issue 98%, DRAM
0%, warps active 49%, `not selected` 4.5. All 17 stall reasons collect (`mio_throttle_pipe_mio` and
`long_scoreboard_pipe_l1tex` in place of the two-pass totals).

`decode_attention_at_each_chunk` with `VULKAN_KIT_PROFILE=1 VULKAN_KIT_COUNTERS=1` (step = decode + reduce together),
raw lines at the engine's picks (chunk None):

    head 256, 8 kv, 1024 pos (tile 23.2 us):   warps active 25%, issue 13%, DRAM 34%; long scoreboard 7.4,
                                               no instruction 5.9, wait 2.4, short scoreboard 1.7, barrier 1.1
    head 256, 8 kv, 4096 pos (tile 19.8 us):   warps 26%, issue 15%, DRAM 38%; long sb 7.1, wait 2.4, no instr 1.8
    head 256, 8 kv, chunk 32 stream (17.9 us): warps 23%, issue 22%, DRAM 37%; long sb 5.9, wait 1.8 (no `no instr`)
    head 512, 2 kv, 1024 pos (c32, 21.3 us):   warps active 8%, issue 13%, DRAM 1%; long sb 2.3, wait 1.9, short 0.7
    head 512, 2 kv, 4096 pos (c64, 50.7 us):   warps 12%, issue 17%, DRAM 28%; long sb 4.0, wait 1.8
    head 256, 2 kv, 1024 pos (c32, 12.3 us):   warps 8%, issue 13%, DRAM 0%; wait 2.0, long sb 1.7

Reading:
- head 512 (Gemma 4 global layers, CUDA ~28 us vs our 52 in the model): 8% of warp slots active, few stalls per issue,
  DRAM idle (the cache is L2-resident at 1024 positions): starved of warps, not of bandwidth or latency hiding per warp.
  The lever is more independent work in flight (CUDA's fattn runs stream-k over 80 blocks), not memory changes.
- the tile kernel at 8 kv heads shows `no instruction` 1.8-5.9 a issue that the stream kernel does not: its unrolled
  code misses the instruction cache. Less unrolling may buy back the 1.3 us it trails the chunk-32 stream kernel here.
- `wait` ~2 a issue everywhere: fixed-latency dependent chains (the softmax/accumulate arithmetic), second-order.

Next: head-512 decode with more workgroups in flight (split the head's value columns or positions further, as CUDA's
stream-k does), measured with these counters; then the tile kernel's unrolling.

## Run 29 - 2026-12-12 21:53

**Question:** the decode round (#1246, backend Run 102) found three places the profile misled or said nothing
(#1247): an unlabelled kernel's decode and prompt calls averaged into one row (the reduce: 8 us "each" over 2-6 us
decode calls and 37 us prompt ones); a fallback kernel's time unseen (Gemma 4 12B's 1-kv-head global layers sat in
`paged_decode_h512_f16` because their group of 16 failed the stream kernel's gate); and the small-grid advice
("fewer, larger dispatches") pointing the wrong way. This run takes the first two.

**Change:**
- An unlabelled dispatch's row is keyed by its grid (`grid <=N`, the power of two at or above its workgroups), and one
  line names the unlabelled kernels whose grid rows differ more than 3x a dispatch. The reduce now carries
  `rows= chunks= head=`.
- `Recorder::profile_fallback(reason)`: an op says why the next dispatch is not its faster kernel; the profile totals
  each (kernel, reason) and its share of the window. inference-vulkan reports the stream decode's gate (quantized or
  f32 cache, an uneven group split, a head without a build) and the cm2 / cm prompt attention's.
- The counters test now runs alone (it rode with the GPU suite and read "selected" 1.19 against 0.9-1.1: the sampler
  sees the whole GPU and reruns the workload per metric group).

**Command:** `INFERENCE_VULKAN_REPLAY=0 VULKAN_KIT_PROFILE=1 inference bench --vulkan [--pa-cache-type q8] --format
gguf -m gemma-4-12b-qat -f gemma-4-12b-it-qat-q4_0.gguf --prompt-len 4096 --gen-len 128`.

**Finding:**
- q8 KV: `fallbacks: 289.1 ms (5.9% of the GPU time) in kernels their ops chose over a faster one`, all decode:
  `paged_decode_h256_quant` 196.5 ms and `paged_decode_h512_quant` 92.6 ms, "stream reads f16 caches, not quantized
  ones". A quantized cache's decode has no in-place stream build; the f16 cache's step is ~2x faster.
- f16 KV: no fallback line. The reduce's rows: decode `rows=64 chunks=1` 2.9-3.1 us; prompt `rows=8192 chunks=1`
  36.6 us (head 256) and 70.4 us (head 512). A one-chunk reduce only copies, so prompt passes pay 7.4 ms over the window
  for nothing: the prompt kernel could write its output when it does not split.
- Still unlabelled with wide spreads: `convert_f16`, `embed_q6_k`, `paged_cache_write_f16`, `rms_norm_q8`, `rope`.

**Next:** the one-workgroup / one-wave probe for the small-grid advice (#1247 item 3); the quantized decode's stream
build and the one-chunk prompt reduce go to the backend log.

## Run 30 - 2026-12-12 22:06

**Question:** can the kit tell a dispatch bound by each workgroup's own chain from one bound by launch cost (#1247
item 3)? The planner told Gemma 4 12B's 512-head decode (64 workgroups, 47 us) "fewer, larger dispatches"; the fix was
the opposite.

**Change:**
- The planner reads a small grid against the dispatch floor: within two floors a dispatch, launch cost ("fewer, larger
  dispatches"); past them, "most units idle while each workgroup's chain runs; split its work over more workgroups or
  threads". The 47 us dispatch is ~43 floors: the second.
- `Bench::diagnose` replays the kernel with every dispatch cut to one workgroup (and to one wave, where the residency
  is known), through a bench-only grid cap on `Pipeline`'s dispatch. One workgroup alone at 60% of the whole grid's
  time or more gives the verdict "chain", ahead of the probes' and occupancy's (kept in brackets); a bound verdict
  (dispatch, memory, compute) stays. One alone past 1.5x the whole is a grid-stride kernel handing it the cut
  workgroups' work: flagged as a problem, never read as a chain.
- `paged_decode_at` takes a variant build of the same geometry, for diagnosis.

**Command:** `cargo test -p vulkan-kernel-kit --features bench,device-tests --lib -- diagnose::`;
`cargo test -p inference-vulkan --features vulkan --lib -- --ignored --nocapture diagnose_stream_decode_grid`.

**Finding:**
- Test kernel (dependent FMA chain, no stride): 8 workgroups 224.5 us, one alone 224.5 us (100%): "chain"; 8192
  workgroups 744.6 us, one alone 14.9 us (2%): "compute or occupancy". The grid-stride `probed.comp` (1024
  workgroups): one alone 8711 us, 145x the whole: flagged, verdict unchanged ("work on fma").
- paged_decode_stream at 2 kv heads of 512, 1024 positions, chunk 32 (with its reduce): the 128-thread build 24.4 us,
  one workgroup alone 23.9 (98%): "chain"; the 512-thread build 15.5 us, one alone 14.2 (91%): still "chain", which
  the 16-position chunks then cut further (backend Run 102). The verdict names the fix that worked, first time.
- The one-wave probe did not run: `diagnose`'s builds carry no driver statistics, so the residency is unknown.

**Next:** driver statistics on diagnose's builds (for the wave probe), then recorded model shapes replayed as bench
cases (#1247 item 4).

## Run 31 - 2026-12-12 22:29

**Question:** can a model run's own dispatches become bench cases (#1247 item 4)? Last round the hand-written bench ran
Gemma 4 26B's 2 kv heads of 512 while 12B runs 1, and the gap stayed hidden.

**Change:**
- `VULKAN_KIT_RECORD=<dir>`: `Pipeline`'s dispatch writes the first of each (pipeline, push constants, grid, bound
  buffers' sizes) with its SPIR-V, specialization constants, profile label and a running count. Bound buffers of up to
  1 MiB are copied into mapped host buffers just before it, in stream order (the copies keep the dispatch's profile
  marks off themselves). A snapshot is written once its batch has released it (its only owner left the recording).
  Every allocation path (pooled, exact, imported) notes its buffer's size for this; `profile_shape` keeps a label
  while recording even unprofiled.
- `Bench::replay_recorded` rebuilds each pipeline, restores the snapshots, zeroes the rest, and times the whole grid
  and one workgroup alone; records whose buffers will not allocate are skipped with the reason.
- The ignored `record::tests::replay_a_recording` prints a recording (`VULKAN_KIT_REPLAY_DIR`) ranked by time alone
  times count.

**Command:** `INFERENCE_VULKAN_REPLAY=0 VULKAN_KIT_RECORD=<dir> inference bench --vulkan --format gguf -m gemma-4-12b-qat
-f gemma-4-12b-it-qat-q4_0.gguf --prompt-len 1024 --gen-len 64` (decode 78.0 tok/s while recording: only first
dispatches pay), then `VULKAN_KIT_REPLAY_DIR=<dir> cargo test -p vulkan-kernel-kit --features bench,device-tests --lib
-- --ignored --nocapture replay_a_recording`.

**Finding** (169 dispatches, 44 MB; the first pass missed every weight-bound kernel until exact and imported buffers
noted their sizes):
- Replayed times match the model's: GLU q4_0 15360 x 3840 79.8 us (85 in the model's profile), zero weights and all.
- Decode, by time in the run: GLU 964 ms, down projection (`mat_vecs_long` 3840 x 15360) 550, lm head q6_k 248 (953
  us a call), `rms_norm_q8` 244 ms over 48576 calls on ONE workgroup at ~5.0 us each (and 85 ms at 8 workgroups,
  98% one alone: chain); `quantize_q8_1` at 2-8 workgroups ~4 us, chain; `mat_vecs_q4_0` 2048 x 3840 6.25 us, one
  workgroup alone 66%: chain.
- Prompt (512-row matmuls): `mul_mm_cm2_q4_0` 3840 x 512 x 15360 1044 us on 120 workgroups, one alone 870 us (83%):
  chain, under a wave, a split-k candidate; 2048 x 512 x 3840 on 64 workgroups 92%.
- `map_f32`, `copy_b32`, `rope` and `paged_cache_write_f16` stride over capped grids: flagged, their one-workgroup
  times unread.

**Next:** the decode norms on one workgroup and the prompt matmul's split-k go to the backend log; the coverage report
(recorded shapes no bench case runs) is #1247 item 4's last part.

## Run 32 - 2026-12-13 00:16

**Question:** #1247's two additions before the next leads: a paired A/B runner that refuses builds that load
differently, and a recorded dispatch replayed against a candidate build. And with them, where Qwen4's
`hyper_inject_norm` stands.

**Change:**
- `scripts/ab_bench.py`: two builds (binaries, or revisions built with `build_cli.sh` in a clean checkout) run
  A B B A on one `inference bench` command. Each run logs the GPU's clocks, temperature, power and throttle reasons
  before and after it, and each build's load facts (device map, dtype, fused attention, KV cache, window pool). A pair
  whose facts differ is refused. A run that crashes after its table keeps its numbers and fails the A/B at the end.
- `Bench::replay_against`: a recorded dispatch against `Candidate`s over its own buffers, each run once on freshly
  restored buffers to compare the bindings the pipeline writes (words that differ, largest relative difference), then
  timed. `Candidate::spirv` rebuilds the recorded pipeline from other SPIR-V; `Fill::Pattern` puts varying finite
  values where the snapshot limit left zeros, so a weight-bound kernel's output means something.
- The ignored `replay_a_candidate` does it from shader sources (`VULKAN_KIT_CANDIDATE=path?DEFINE=1,...`).

**Commands:** `scripts/ab_bench.py --a-rev d444ad590 --b-rev 0bc72d563 -- --vulkan --format gguf -m gemma-4-12b-qat ...
--prompt-len 1024 --gen-len 128`; `VULKAN_KIT_RECORD=<dir> inference bench --vulkan ... Qwen4-35B-A3B UD-IQ4_XS
--prompt-len 1024 --gen-len 128` (104.5 tok/s decode, 3418 tok/s prefill, all 40 layers on the GPU), then
`replay_a_recording` and `replay_a_candidate` on it, and `VULKAN_KIT_PROFILE=1` the same run for the model's own times.

**Finding:**
- The A/B's first real run: decode 77.3 (A) against 81.3 (B), then run 3 B exited by SIGABRT after its table, glibc
  "corrupted double-linked list" at exit. 28 more runs of the two builds (16 short, 12 full) exited clean: about 1 in
  31, in both builds' code (the #1248 kit is in both). Not chased here; the runner now keeps such a run's numbers.
- **The full replay was wrong for prompt kernels on a large model.** Replayed `hyper_inject_norm` over 4096
  workgroups took 1802 us, `gdn_chunk_scan` 2095, `gdn_chunk_prepare` 2084; the model's profile says 143, 451, 274.
  Replayed alone through the candidate path: 144 us. The pool kept every replayed dispatch's buffers (Qwen4's expert
  and head bindings are GBs), so later dispatches' buffers landed in host memory and read over PCIe. Now each
  replayed dispatch's buffers are released before the next (`release_idle`), and a row whose binding still lands in
  host memory says so. After: `gdn_chunk_scan` 464 us (451 in the model), no host rows. Gemma's recording barely
  moved (its prompt matmul 1044 -> 1061 us, still 83% one workgroup alone): the split-k lead stands.
- Candidate check: `hyper_inject_norm.comp` rebuilt as a candidate matches the recorded pipeline word for word
  (16384 / 65536 / 16777216 words) at every recorded shape.
- Qwen4 decode by time in the run (per token at ~40 layers): `mat_vec_exact_q8_0` m=260 6.0 us chain (~80 a token,
  ~5%); `moe_router` ONE workgroup 9.1 us (40 a token, ~3.7%); the router logits `matmul_f32_dot` n=257 7.5 us, 72%
  one alone (~3%); `hyper_inject_norm` 4 workgroups 2.7 us, chain (~77 a token, ~2.2%); `hyper_q8` Mix 2.3 us on 8
  workgroups and ScaledSilu 1.9 us on one (~3.5% together). Prompt: `hyper_inject_norm` 144 us x 40 layers, ~2% of
  the 300 ms; the gdn chunk kernels and the cm2 matmuls take more.

**Next:** `hyper_inject_norm` alone is ~2% of Qwen4 decode; its single-workgroup neighbours (router, router logits,
hyper mix) add up to ~12%, so they go together. Gemma's prompt split-k stands at ~20% of its prefill.

## Run 33 - 2026-12-13 00:51

**Question:** can a kernel crate ask at run time how many of its pipeline's workgroups a compute unit holds (#1247's
"workgroups a wave from the kit"), without the bench feature or VULKAN_KIT_STATISTICS?

**Change:** `resident.rs`: `Device::unit_limits` runs the residency probe
once a device and driver, caching the result in the user's cache directory (the probe behind a `residency` feature,
which `bench` implies, so a build without it needs no `glslc`); `PipelineSpec::resident()` captures the
driver's statistics for that spec alone (the device enables VK_KHR_pipeline_executable_properties wherever offered);
`Pipeline::workgroups_a_unit` puts the two together. `Peaks::resident` and the bench's probe use the same code.

**Command:** `cargo test -p vulkan-kernel-kit --features bench,device-tests --lib -- a_resident_pipeline`.

**Finding:** 3090 limits `[(49152, 2), (24576, 4), (16384, 6), (12288, 8), (8192, 12), (6144, 16), (3072, 16)]`, 1536
invocations, 65536 registers; a probe-sized resident pipeline reports the probe's count; uncached probe 0.37 s. First
user: inference-vulkan's split-k (backend log Run 108).

## Run 34 - 2026-12-13 01:07

**Question:** an inference profile run segfaulted at exit (backend log Run 107): main thread in `Pipeline::destroy`
(`vkDestroyPipeline`), a driver thread in its SPIR-V compiler (`_nv002nvvm`, libnvidia-gpucomp) in memcmp. Does
building many pipelines and destroying them at once reproduce it (a lead for #1218)?

**Command:** a throwaway ignored test building N residency-probe pipelines (distinct specialization constants) through
`build_all`, then destroying them all and dropping the device; each run a fresh process. 60 runs at N=128 with an empty
`XDG_CACHE_HOME` each, then 100 runs at N=512 from a warm cache.

**Finding:** 0 of 160 crashed. Either the background compile needs heavier shaders (the crashing run had just compiled
the cm2 matmul builds), or the destroy is a bystander and the corruption came earlier. No reproduction; nothing posted
to #1218. Next try: the same shape with the cm2 builds (inference-vulkan's `Kernels`), or a whole-model exit loop under
core dumps.

## Run 35 - 2026-12-13 09:15

**Question:** where `scripts/ab_bench.py`'s run-to-run noise comes from on the 3090, and whether a stopping rule
lets an A/B end once settled instead of after a fixed count.

**Commands:** `ab_bench.py --a X --b X --pairs 4` (the same build both sides) on Gemma 4 12B q4_0 decode, plain and
with each run under `taskset -c 2-7`; the stopping rule replayed over the session's earlier A/B numbers.

**Finding:**
- A/A, same binary: decode 81.1-84.0 tok/s (3.5%) with the SM clock 1950-1965 MHz in every run; the per-pair ratio's
  spread about 1.3%. Pinned: 80.6-84.1, memory clock 9751 MHz throughout, per-pair spread about 0.7%. Neither the clocks
  (locking them would hold what already holds) nor the host's cores; neighbouring runs slow together (runs 3 and 4 at
  81.7 and 80.6, the rest 82.9-84.1), a drift over minutes that pairing cancels in part. Inside a run decode spreads
  +-0.6.
- The host's CPU runs `powersave` with `balance_performance`; changing it needs root, untried.
- A 95% interval checked after every pair called the q/k/v fusion settled at 2 pairs (+0.80 +-0.75) and unsettled at 3
  (+1.10 +-1.32): looking each pair and stopping at the first interval past zero calls noise a result. At 99% none of
  the session's A/Bs settles in 3-6 pairs at this noise; resolving 0.5% would take some 30 pairs.

**Change:** `ab_bench.py` runs pairs until the decision row's (`--decide`, Decode by default) 99% interval on the
per-pair ratios excludes no change or sits within `--resolution` (0.5%) of it, between `--min-pairs` (3) and
`--max-pairs` (8), `--pairs N` for a fixed count; every row reports its interval; the GPU's memory clock is logged
beside the SM clock. Clock locking and core pinning were tried in the script and dropped, neither moving the spread.

**Next:** whole-run A/Bs cannot get much cheaper at this noise. The cheaper path for a GPU-side change is in-process: a
recorded decode step replayed with A's and B's pipelines alternating (the candidate replay over a whole step), free of
loads and drift; host-side changes stay on whole runs.

## Run 36 - 2026-12-13 09:53

**Question:** can the kit see inside replays well enough to say why replay gives Gemma 4 12B nothing (vulkan backend
Runs 111-112)?

**Commands:** `INFERENCE_VULKAN_REPLAY=0|1 VULKAN_KIT_PROFILE=batches VULKAN_KIT_HOST_PHASES=1 inference bench --vulkan
... gemma-4-12b-it-qat-q4_0 --prompt-len 1024 --gen-len 600`, across the changes below.

**Finding:**
- The batch-only profile was blind inside replays: captured batches got no query pool in that mode, and the reap read
  one tick of a pool sized for dispatches. Giving captures a pool with a closing stamp fixed the off-lookahead case.
- Host spans (new `host_span`, printed under `VULKAN_KIT_HOST_PHASES`) put a replay step at 300-400 us of host time:
  the kit's replay submit 100-155 us (the open batch's submit ~30, `vkQueueSubmit` of the capture ~100, reap 0.3),
  input writes 82-106, logits copy 45-54, host metadata 42-53, model hooks <1.
- Tried and reverted: captures without SIMULTANEOUS_USE, waiting for the previous replay first. The submit fell to
  63-83 us but the wait added 45-60 us.
- The real cause was elsewhere (backend Run 113): Gemma never ran the one-token lookahead, so every replay waited on
  the host. With the lookahead running, a replay's next replay is submitted before it is reaped and resets the
  capture's shared pools: 405 of ~418 replays a window read `VK_NOT_READY` (the step failed outright at first).

**Change:** under the batch-only profile each replay is submitted between two stamp command buffers (reset and
start stamp, end stamp) over a query pool of its own, recycled from the stream at reap; captures carry pools only for
the per-dispatch profile, where an overlapped replay is now skipped and counted ("N replays untimed") instead of
failing the step. With it, Gemma's replayed decode reads busy 4985 of 5000 ms, idle 15 ms (replay off: 4791 busy, 210
idle): the GPU is saturated and what remains to CUDA is kernel time.

**Next:** the per-dispatch profile under lookahead times only replays nothing overlapped; a per-replay pool there
needs the dispatch stamps outside the captured buffers, not worth it while the batch view answers the question.

## Run 37 - 2026-12-13 10:51

**Question:** is the prefill spread of backend Run 114 (TTFT 740-1210 tok/s, +-70-170 within a run) the GPU's
PowerMizer Adaptive mode ramping from P8 (210 MHz SM, 405 MHz memory at idle) at each ~1 s prefill?

**Command:** `nvidia-settings -a '[gpu:0]/GPUPowerMizerMode=0|1'` (Adaptive, Prefer Maximum Performance; no root),
5 s settle, then `inference bench --vulkan ... gemma-4-12b-it-qat-q4_0 --prompt-len 1024 --gen-len 300 --iterations
5`, 3 alternating pairs, the Run 114 build; Adaptive restored after.

**Finding:**
- Adaptive: TTFT 1755.9 +-23.9, 1757.1 +-60.1, 1687.8 +-33.7; decode 83.7 +-0.3, 83.2 +-1.3, 83.1 +-2.3.
- Maximum Performance: TTFT 1628.1 +-164.7, 1639.5 +-79.3, 1548.7 +-287.2; decode 85.6 +-0.3, 85.3 +-0.2, 85.7 +-0.5.
- So not the ramp: Maximum Performance makes prefill ~7% slower and noisier, decode ~2.5% faster and steadier.
  Likely the 370 W cap: memory held at full clock leaves the SM less of the budget in compute-bound prefill, which
  then rides the power limit; memory-bound decode gains from never dropping the memory clock.
- The large spread of Run 114 came with `--gen-len 600` and the default 3 iterations: the same build reads TTFT
  ~1700 at `--gen-len 300 --iterations 5` against 740-1210 there. A prefill after a long decode reads slower;
  unexplained (heat after 7 s at the power cap is a guess), and it means prefill and decode want separate runs.

**Next:** leave the desktop on Adaptive; A/Bs keep both sides in one mode anyway. For consistency the lever is an SM
clock locked below where the power cap bites (`nvidia-smi -lgc`, needs root), which should take out both the boost
and power-cap swings; prefill rows measured in their own short-decode runs.

## Run 38 - 2026-12-13 11:16

**Question:** does an SM clock locked below the power cap narrow the A/B spread (Runs 35, 37)?

**Commands:** `ab_bench.py --a X --b X --pairs 4 [--lock-clocks] -- --vulkan ... gemma-4-12b-it-qat-q4_0 --prompt-len
1024 --gen-len 600`, the same build both sides, locked (`sudo -n gpu-clocks lock 1695`, a root-owned script the
user installed with a sudoers rule for it alone) then unlocked straight after.

**Finding:**
- Locked at 1695 MHz (186-196 W, well under the 370 W cap): decode 83.0-85.8 tok/s, per-pair interval +-3.6% (99%);
  TTFT 1113-1732, +-26%.
- Unlocked (1965 MHz, ~240 W): decode 83.9-86.7, +-3.2%; TTFT 1598-1861, +-10.6%.
- Locking takes out neither spread and widens prefill's. Today's A/A spread is also wider than Run 35's (per-pair
  0.7-1.3%), so the noise moves with something outside the GPU's clocks and power: the desktop sharing the GPU is the
  likeliest, untested.
- The first locked attempt was refused: two runs of one build sized the KV cache 12559 and 12561 MB (free VRAM moves
  with the desktop), and load facts had to match exactly.

**Change:** load facts match with their numbers within 1%. `--lock-clocks` tried and dropped from `ab_bench.py`.

**Next:** whole-run A/Bs stay at this noise; the in-process step A/B (Run 35's Next) is the way to cheaper decisions
for GPU-side changes.

## Run 39 - 2026-12-13 20:39

**Question:** after #1205 (closed; `vulkan_qwen4_speed_investigation.md` Runs 69-89, PRs #1259-#1261), what did the
kit do for that work, what did the work route around, and what was missing? Measured against the proposal's phase 2
test: re-running an investigation should take one command, not a dozen probe builds.

**Used, and it decided things:**
- `VULKAN_KIT_PROFILE` per-kernel GPU time found the target: the dense quantized prompt matmuls, 135 ms against CUDA's
  ~92 of a 2K prompt (qwen4 Run 85). Summing the rows after warmup and bucketing them took scratch scripts
  (`vk_kernels.py`, `cats.py`), and CUDA's side came from hand-written `nsys` sqlite queries.
- The profile's per-op host column was misread as recording cost; it is the host time since the dispatch before,
  waits included, and was renamed so (#1260).
- `VULKAN_KIT_HOST_PHASES` ruled allocation out of the post-load slowdown (qwen4 Run 84, now #1265).
- New in the runtime: `HostEvent` and `Recorder::wait_host_then_copy` (#1260), a host-set event that holds recorded
  work until the host rings it. The alternative, a shader polling mapped host memory, never saw the host's write on the
  3090 (`coherent volatile` and memory-model atomics alike), and one long poll lost the device.
- New in the capability report: `Features::int8_matrix_depth` (#1261). The old check accepted only AMD with RDNA3's
  16-deep int8 shape, which hid that NVIDIA lists 32-deep int8 shapes. The int8 prompt matmul was AMD-only until then.
- `print_pipeline_statistics` showed the int8 matmul at 255 registers (one workgroup an SM).

**Routed around, though the kit has it:**
- `Bench::diagnose` (R1.5 probes, defines compiled at run time). The int8 matmul's probes ("unscaled", "no weight
  reads", qwen4 Run 86) were done by editing the shader and rebuilding the test binary, about 15 cycles of 1-2 min
  each over ~2 h. As `work_probes` defines on a `Subject` they would have been one call.
- `Bench::compare` (alternated variants, a correctness check each, mutants as break probes). Variants were compared
  instead by an env var across processes in `prompt_matmul_throughput`, which times without alternation or checks.
- `VULKAN_KIT_COUNTERS` (the NvPerf sampler, `counters.rs`). A scratch copy of the Run 27 prototype was extended to
  sample another process instead (it segfaulted twice: it opens `stream.spv` from its working directory). Its finding
  decided the next step: the int8 kernel issued 1.9x cm2's instructions at the same ~2 warps a sub-partition.
- Why: the op-level bench in `inference-vulkan` was the nearest thing to extend, and the variants started as source
  edits, not defines. Nothing in that path points at `diagnose` or `compare`, and no prompt-matmul `Subject` exists
  for them to take.

**Missing, and what it cost:**
- The cooperative-matrix accumulator layout. KHR fragments are opaque, and pinning NVIDIA's layout made the int8 kernel
  1.25x faster (qwen4 Run 88). Reading it took an in-shader probe matrix, an output-dump hack, and one wrong guess
  (bits 1 and 2 of the element index swapped) caught by the reference test. A `Bench::matrix_layout(operand,
  accumulator, shape)` giving each lane's (row, col) would make this a lookup, and the shader-side check reusable.
- Statistics for the pipeline as specialized. `print_pipeline_statistics` builds the SPIR-V standalone with default
  specialization constants, so the int8 kernel's default depth had to be edited to see NVIDIA's build.
- `VULKAN_KIT_PROFILE` printed nothing during two `prompt_matmul_throughput` runs (6 s and 10 s); its window rows
  never appeared. Cause not checked. A summary on exit would cover benches shorter than a window.
- No CUDA cross-reference. Matching a Vulkan dispatch to CUDA's kernel at the same shape meant reading nsys grid sizes
  by hand (`mul_mat_q` grid 1024 = 8192 x 2048 tiles).
- No ISA on NVIDIA (the driver gives none), so the instruction mix stays a guess. The sampler's issued-instruction
  count was the best evidence of where the cost went.

**Verdict:** for this investigation, phase 2's goal held only where its tools were used. Profile-driven targeting
took one command. Kernel diagnosis was the dozen-build loop again, mostly because its entry points weren't where the
work started.

**Next, in order of time saved:**
1. A prompt-matmul `Subject` in `inference-vulkan` (the dense and expert int8/cm2 kernels at a model's declared
   shapes), so `compare` and `diagnose` are the default for that family; matvecs and attention have theirs.
2. `Bench::matrix_layout`, and the pinned-layout check as a kit helper.
3. A profile summary at exit, and pipeline statistics per specialization (`Pipeline::statistics` already carries them
   for built pipelines).
4. A per-category report (matmuls, attention, elementwise), plus a script that reads nsys kernel times by shape for
   the CUDA side.

## Run 40 - 2026-12-13 21:32

**Question:** #1247's open item "decode-path KLD (decode steps teacher-forced, logits against the base)". Decode
fusions (#1252, #1253), the pair matvec (#1255) and split sums reorder decode arithmetic, checked so far by greedy
identity only. `sliding_window_kv_investigation.md` Runs 24-26 approximated decode precision by routing prompt
matmuls through the decode matvec (`TEMP_ALL_MATVEC`), not by running decode.

**Change:** a request can carry `TeacherForcing` (tokens and a row scorer). Each step's logits row goes to the scorer
on the device, then the given token is fed in place of a sampled one; device sampling and the lookahead turn off for
such a sequence (`token_sampling_plan`). `PromptLogitsRequest::decode_from` prefills the prompt before that row and
scores every later row from a decode step; `quantize kld --resident --decode` scores a base that way over a paged
cache. The tiny Llama test writes a reference from the prompt pass and scores it through decode steps: rounding only.
Break probe: scoring the prompt's last row as the first decode row (rows one off) gives KLD 0.4-2.7 and fails it.

**Run:** Gemma 4 12B QAT q4_0 against `base1k_f32cache.bin` (24 chunks of 1024, 12,264 scored rows), `--pa-cache-type
auto`, CLI built `cuda,vulkan` at this branch (master f60d711b1 + the change):

| device, path | mean KLD | median | p99 | same top | PPL | wall |
|---|---|---|---|---|---|---|
| Vulkan, prompt | 0.00873 | 0.00006 | 0.1014 | 98.34% | 436.78 | 192 s (beside a lint build) |
| Vulkan, decode steps | 0.00772 | 0.00005 | 0.0899 | 98.39% | 436.22 | 446 s |
| CUDA, prompt | 0.00763 | 0.00009 | 0.0520 | 98.61% | 440.23 | 21 s |
| CUDA, decode steps | 0.00509 | 0.00008 | 0.0457 | 98.72% | 440.37 | 160 s |

- Decode is as precise as the prompt path on both backends, and where Runs 26-27 put it with residual activations
  (~0.006-0.007): the decode fusions and the pair matvec cost nothing measurable.
- Vulkan's prompt KLD reads 0.0087 here against 0.0051 "Vulkan shipped" in sliding-window Run 22 (2026-12-12, same
  base). Not yet explained: the prompt path may have moved since (the Q4_0 two-block reads, the fusions are decode
  only), or Run 22 ran another cache type. Worth a bisect before blaming a change.
- Cost: 12K teacher-forced steps take 2.5-7.5 min (host sampling, no lookahead), so a decode KLD fits a PR check on a
  model that fits in VRAM.

**Next:** bisect the Vulkan prompt KLD between Run 22's binary and now; Qwen4 (offloaded MoE) decode KLD.

## Run 41 - 2026-12-13 21:51

**Question:** Qwen4 35B-A3B decode KLD, offloaded as it is served. Correction to Run 40's "Qwen4's GGUFs don't fit the
3090": they don't fit whole, but the resident scorer loads them as `serve` does, experts offloaded to the planner's
cache. The first try failed only because `quantize kld -m` took one GGUF file ("1 GGUF shards were supplied, but split
metadata declares 2"); it now takes a split GGUF's shards `;`-separated, as `-f` does.

**Run:** UD-Q5_K_S (two shards) against `llama-bf16-wikib-c512-ch40.kld` (llama.cpp's BF16 logits, 40 chunks of 512,
10,200 scored rows), the planner's default offload on each backend:

| device, path | mean KLD | median | p99 | same top | PPL (base 7.5550) | wall |
|---|---|---|---|---|---|---|
| Vulkan, prompt | 0.03640 | 0.01170 | 0.4219 | 92.35% | 7.5541 | 148 s |
| Vulkan, decode steps | 0.05559 | 0.01953 | 0.5886 | 90.98% | 7.6317 | 303 s |
| CUDA, prompt | 0.04060 | 0.01368 | 0.4804 | 92.30% | 7.5833 | 42 s |
| CUDA, decode steps | 0.05588 | 0.01993 | 0.5856 | 90.56% | 7.5971 | 122 s |

- Qwen4's decode is ~0.017 KLD (40-50%) further from BF16 than its prompt pass, on both backends alike, and loses
  1.4-1.7 points of top-token agreement. Gemma 4's (Run 40) wasn't, but Gemma 4 decodes with residual activations
  (sliding-window Run 27); Qwen4's loader doesn't set `residual_activations`, so its decode matvecs read q8_1
  activations, the floor sliding-window Runs 24-25 measured at ~0.1 on Gemma 4. Likeliest cause; not yet shown.
- Both backends agree, so it isn't one backend's kernel. Prompt-only KLD (every recipe comparison so far) understates
  what generation sees for this model.

**Next:** the same runs with residual activations on for Qwen4 (`--residual-activations true`, which `quantize kld`
doesn't expose yet), and their decode cost.

## Run 42 - 2026-12-13 23:41

**Question:** #1247's prompt-matmul `Subject` item (Run 39's first "next"): can `diagnose` and `compare` take the dense
prompt matmuls, so the int8 work of #1261 would have been one call instead of ~15 shader-edit rebuilds?

**Kit change:** `Subject` gains `subgroup` and `constants`, and `Bench::specialized_pipeline` builds a pipeline as a
shipped spec does (required subgroup size, specialization constants). Before, `diagnose` could not build the int8
kernel as it ships: its K depth is specialization constant 0 (32 on NVIDIA, 16 on AMD), its subgroup pinned at 32.

**Fixture** (`kernels.rs` tests, `PromptMatmul`): a family (cm2 f16 or int8), a type (Q8_0, Q4_0, Q5_0) and a shape;
the weights rotated past L2, the activations converted to f16 or quantized as the op prepares them, any build of the
family dispatched as the op dispatches it (no K split), and a check against an f64 product on sampled outputs (error
as a share of the output's absolute mass). `prompt_matmul_subjects_check_their_builds` (in the `--vulkan` suite) runs
each family's shipped build on Q8_0 and Q4_0 with a break probe (rows read at half their length):

| 384 x 2048, 256 tokens | shipped error | break probe error |
|---|---|---|
| cm2 Q8_0 / Q4_0 | 2.0e-5 / 2.7e-5 | 0.110 / 0.147 |
| int8 Q8_0 / Q4_0 | 2.9e-4 / 3.1e-4 | 0.110 / 0.147 |

Tolerances 2e-4 (cm2) and 2e-3 (int8).

**Benches** (ignored, by hand), Qwen4's 2K-prompt Q8_0 shapes (rows, cols, tokens):

`compare_prompt_matmul_families` (5 alternated rounds, checked):

| shape | int8 | cm2 | cm2 / int8 | errors |
|---|---|---|---|---|
| 2048, 4096, 2048 | 507 us | 619 us | 1.22 | 2.9e-4 / 2.4e-5 |
| 8192, 2048, 2048 | 938 us | 1218 us | 1.30 | 5.0e-4 / 3.7e-5 |
| 512, 2048, 2048 | 63 us | 147 us | 2.32 | 4.2e-4 / 3.7e-5 |

Level with #1261's hand-timed 566 / 958 / 99 us (int8) and 678 / 1231 / 144 (cm2); some rounds flagged power-capped.

`diagnose_prompt_matmuls`:
- int8 at 23-26% of its i8 matrix peak (301 TFLOPS), cm2 at 73-75% of its f16 peak (78 TFLOPS): "occupancy or issue"
  for both large shapes; no access probe saves over 7%.
- 512 x 2048 (64 workgroups): "chain: one workgroup alone takes 93% of the 64 workgroups' time" for both families.
  cm2 splits K there in production since #1251 (this fixture dispatches unsplit); int8 has no split. A split-K for
  the int8 build is the next candidate the kit names for Qwen4's small dense matmuls.

**Verdict:** the family now takes `diagnose` (stub probes through defines) and `compare` (alternated, checked,
mutants) in one call each. Not covered: the expert (`moe_*`) builds, whose routing tables need their own fixture.

## Run 43 - 2026-12-14 00:26

**Question:** #1247's replay opt-in check: a model's replayed decode against its eager decode (tokens and logits),
run before `replays_vulkan_decode` turns replay on for it. Until now this was greedy chat output compared by hand
(vulkan backend Run 114 for dense Gemma 4).

**Tool:** `scripts/vulkan_replay_check.py -- <serve args>` serves the model under `INFERENCE_VULKAN_REPLAY=0` then
`=1` and sends both the same greedy completions, 256 tokens each:
- without logprobs (device sampling, so the one-token lookahead replays ahead): the text;
- with top-5 logprobs (each step back on the host first): every step's token and logprobs.

Three prompt lengths (120, 1500 and 6000 characters of `--text`, README.md by default), each alone and as 3 rows of one
request (`n`). Tokens must match; logprobs within 1e-3 nats. The server now counts decode captures and replayed steps
(`inference_vulkan_decode_{captures,replays}_total` on `/metrics`). The check fails when the eager server replayed, or
when the replayed one replayed nothing (a model that cannot replay would otherwise pass unchecked).

**Findings while building it:**
- Concurrent separate requests are not comparable: eager against eager (`--control`) differed by 0.77 nats on
  Gemma 4 12B, since which steps the requests share depends on arrival time, and a step's logits move with its rows.
  Batches therefore come from one request's `n` rows, which the scheduler adds together. Rows of one batch at different
  positions stay unchecked for that reason.
- `n` > 1 failed on Gemma 4 12B (Vulkan, Q4_0) with HTTP 500, "input tensor is not contiguous": equal-length rows cut to
  their last token (`LogitsSelection::Decode`, `narrow` on dim 1) are a strided view past one row, and the quantized
  head's matmul takes contiguous input only. The cut is now made contiguous (unit test
  `equal_rows_cut_to_their_last_token_are_contiguous`).
- Break probe: with the replay's host-input write skipped (positions stale), the check fails at step 1 of the
  6000-character prompt, alone and in every batch row.

**Results** (both checks pass, eager control 0 nats as well):

| model | captures | replayed steps | largest logprob difference | tokens |
|---|---|---|---|---|
| Gemma 4 12B Q4_0 (replays by default) | 4 | 3056 | 0 | identical |
| Qwen3.8 27B recipe A (does not) | 4 | 3056 | 0 | identical |

3056 is every decode step: 12 requests (6 of one row, 6 of three sharing their steps) of 255 steps after the prompt
pass make 3060, less the 4 that ran as captures.

**Next:** Qwen3.8 27B (the Qwen3.5 layout without QSA) passes the correctness half of the opt-in. Its replayed requests
ran no faster here (7.4-13.5 s against 7.5-12.6 s eager, one pass each), so opting it in waits on a bench A/B.

## Run 44 - 2026-12-14 05:44

**Question:** #1247's "bench and `diagnose` repeats alternate the builds and report each one's spread and an interval
on the difference". `diagnose` already alternated its builds (3 rounds) and `compare` its variants (5). But both
printed point medians: `compare` a ratio (noise marked only when two variants' sample ranges met) and `diagnose` probe
deltas with no spread at all. Run 42's probe deltas (+7%, -1%, +6%) could not be told from the 3090's +-5% drift.

**Change:**
- `paired_ratio(samples, base)`: each round's ratio of one build to another (both in run order), geometric mean,
  95% Student-t interval. Pairing by round cancels drift the builds share.
- `compare` prints `x1.195 (1.184-1.239)` and marks `~` when the interval holds 1. This replaces the range-overlap
  rule, which missed a steady small change inside wide drift: 2% at 100/110/120 now reads as a difference.
- `diagnose` prints its build's spread over the rounds and each probe as `+1.4% (-0.8..+3.8%)`. Rounds go 3 -> 5,
  since at 3 the t factor is 4.3. A build whose rounds spread past 20% is reported as a problem.

**Command:** `cargo nextest run ... --run-ignored all -E 'test(/diagnose_prompt_matmuls|compare_prompt_matmul_families/)'`
(Run 42's benches), 3 then 5 rounds.

**Finding:**

`compare` (5 rounds), cm2 over int8:

| shape | ratio (95% interval) |
|---|---|
| 2048, 4096, 2048 | 1.195 (1.184-1.239) |
| 8192, 2048, 2048 | 1.302 (1.291-1.312) |
| 512, 2048, 2048 | 2.245 (2.234-2.258) |

`diagnose`:
- **Run 42's deltas were noise:** every probe at the two large shapes is within its interval of no change (e.g. cm2
  2048x4096 "no writes" -1.9% (-8.0..+4.7%)). The verdicts stand, since they ignore savings under 10% anyway; the
  printed deltas were what misled.
- **A cold first subject:** at 3 rounds, the process's first subject (int8 2048x4096) had one round 3.4x slow. Its
  medians still read a plausible 488 us; the interval read -37% (-91..+368%) and flagged it. At 5 rounds, a different
  stray round spread it 239%, now stated as a problem.
- **Clocks still ramping:** raw rounds of the first subject on a quiet run were 552, 491, 488, 486, 486 us for the build
  and the same shape for each probe: the first rounds of a process run ~13% slow. The warm-up before round 0 ends when
  the clocks leave idle, and they keep rising after that. Pairing cancels it where the builds share it.
- The small shapes are steady: 512x2048 spreads 0.1%, intervals +-0.1%.

**Next:** a longer warm-up (until two timed repetitions agree) would remove the first-subject ramp; not needed while
the intervals report it.

## Run 45 - 2026-12-14 06:05

**Question:** #1247's "a test helper running every build of a kernel family against a reference, reporting the builds
that differ". The prompt-matmul reference tests go through `mat_vec`, so they check only the build the dispatcher picks
for each shape on the device at hand. On the 3090 that leaves, for one, cm2's Q8_0 build (int8 takes Q8_0 since
#1261), and every KHR 64- and 128-tile build (cm2 takes their shapes).

**Change:**
- `every_build(builds, tolerance, run)`: each build's worst error, every build past the tolerance (or failing to run)
  named with its error, in one report.
- `PromptMatmul` covers all five dense families: cm2, int8, KHR 64-tile, KHR 128-tile, scalar tiles, each with its own
  activations (f16 or q8_1), push words, bindings and tiles. Its f64 reference is now taken over the weights the
  device's `embed` gather dequantizes (checked against the CPU's in inference-tensor), so it reads every block type,
  not only Q8_0/Q4_0/Q5_0. `finite_weights` keeps every type's scales finite and small.
- `every_prompt_matmul_build_matches_its_reference` (in the `--vulkan` suite): every build the context holds, each
  family by each block type, dispatched directly at 320 x 2048 x 200 tokens (partial tiles of rows and tokens).

**Command:** `cargo nextest run ... -E 'test(/every_prompt_matmul_build/)'`, then with every build told half its K (a
break probe).

**Finding:** 55 builds on the 3090 (cm2 9 types, int8 Q8_0, the KHR tiles and the scalar tiles 15 each), all within
tolerance:

| family | worst error (type) | tolerance |
|---|---|---|
| cm2 | 3.6e-5 (Q6K) | 2e-4 |
| KHR 64 / 128 | 6.7e-5 (NVFP4) | 2e-4 |
| int8 | 2.7e-4 (Q8_0) | 2e-3 |
| scalar tiles | 7.7e-4 (NVFP4) | 2e-3 |

The half-K probe fails all 55, the closest at 4.7e-2. No build differs today. The test runs the builds no dispatcher
path reaches on this device, which before this ran only on the devices whose dispatch picks them.

**Next:** the expert (`moe_*`) builds, which need routing tables in the fixture; then the same helper over the
attention and matvec families.

## Run 46 - 2026-12-14 06:15

**Question:** Run 45's every-build helper over the expert prompt matmuls: does every build hold, and does each cm2 tile
width write exactly its own routes?

**Change:**
- An `ExpertMatmul` fixture covers the four expert families: cm2 (`moe_mm_cm2`, a build a tile width of 16 to 128
  routes), KHR (`moe_mmc`), int8 (`moe_mmq_cm`) and the scalar tiles (`moe_mm`).
- Inputs: 8 experts of 320 x 2048, with 400 routes in a scattered order. Per-expert counts of 200, 100, 50, 25, 12, 8,
  4 and 1 give tiles of every cm2 width. Routes are sorted, gathered (f16) or quantized (int8) as the op does them.
- The reference is an f64 product over the stack the embedding gather dequantizes.
- The output is filled with NaN before each build, so each build's routes show. Every route must be written by
  exactly one of a family's builds.
- `every_expert_matmul_build_matches_its_reference` runs in the `--vulkan` suite.

**Command:** `cargo nextest run ... -E 'test(/every_expert_matmul_build/)'`, then with every build told half its K.

**Finding:** 66 builds on the 3090: cm2 9 types x 4 widths, KHR 15, scalar tiles 15. The int8 expert build is not
built on NVIDIA.

| family | worst error (type) | tolerance |
|---|---|---|
| cm2 (f16 sums) | 6.0e-4 (Q6K) | 2e-3 |
| KHR | 8.3e-5 (NVFP4) | 2e-4 |
| scalar tiles | 1.2e-3 (NVFP4) | 2e-3 |

- **The cm2 expert builds missed the f16-activation tolerance** (2e-4) at first: 2.1-6.0e-4 against the dense cm2
  builds' 3.6e-5. They sum in f16 (`F32_ACC` unset in every `moe_mm_cm2_*.comp`). That is #819's recorded choice,
  llama.cpp's MUL_MAT_ID, with KLD vs BF16 0.01857 against 0.01849 then. The dense builds took f32 sums there, after f16
  missed a test's tolerance 3 runs in 30. They are now held to their own f16-sum tolerance.
- **Width coverage:** the widths split the routes 25 / 25 / 50 / 300, each route once.
- **Break probe:** half K fails all 66, the closest at 3.8e-2.

**Next:** whether the expert cm2 builds should sum in f32 as the dense ones do (attention went to f32 sums after a KLD
finding): a kit `compare` of the two builds at Qwen4's expert shape, and a prompt KLD.

## Run 47 - 2026-12-14 06:31

**Question:** Run 46's open question: should the cm2 expert builds sum in f32, as the dense ones do? They take every
prompt's expert matmuls on NVIDIA, Qwen4's included.

**Commands:**
- `compare_expert_cm2_sums` (ignored bench, `kernels.rs`): Qwen4's 2K-prompt expert matmuls, 256 experts, 16,348
  routes uneven over them (16 to 112 an expert). The shipped builds (all four widths a repetition) against the same
  sources built with `F32_ACC`, 5 alternated rounds, each checked against the f64 product.
- `inference quantize kld -m <UD-Q5_K_S shards> --kld-base llama-bf16-wikib-c512-ch40.kld --resident --device
  vulkan:0`, on the shipped build and on one with `#define F32_ACC` in every `moe_mm_cm2_*_n*.comp` (36 files,
  reverted after).

**Finding:**

| expert matmul | f16 sums (shipped) | f32 sums | ratio (95% interval) |
|---|---|---|---|
| Q4_K gate/up, 512 x 2048 | 954 us, error 5.0e-4 | 1152 us, error 4.4e-5 | 1.207 (1.171-1.239) |
| Q6_K down, 2048 x 512 | 1349 us, error 1.0e-3 | 1388 us, error 1.2e-4 | 1.028 (1.026-1.033) |

| Qwen4 UD-Q5_K_S, Vulkan prompt | mean KLD | median | p99 | same top | PPL (base 7.5550) |
|---|---|---|---|---|---|
| f16 expert sums (shipped) | 0.03528 | 0.01178 | 0.3929 | 92.60% | 7.5295 |
| f32 expert sums | 0.03585 | 0.01180 | 0.4054 | 92.46% | 7.5581 |

- f32 sums cut the kernel error ~10x and cost 21% on the gate/up shape (the larger K), 3% on down. Some rounds were
  power-capped; the intervals hold.
- The KLD doesn't move: medians 0.01178 against 0.01180, means within Gemma's noise (Run 28 there), f32 if anything
  slightly further from BF16. As #819 found on Lightning, the expert sums' f16 rounding is below what the model's
  quantization leaves.

**Verdict:** keep f16 sums for the cm2 expert builds; the test holds them to their own tolerance (Run 46). The bench
stays for a later shape or model where the K grows.

## Run 48 - 2026-12-14 06:44

**Question:** local CI slowed sharply after Run 47. Is the kit's pipeline cache (171 MB in `~/.cache/inference-rs/vulkan/`)
the cause?

**Finding:**
- **Not the slowdown:** that was a rebuild. Run 47's temporary shader edit, and its revert, each reran inference-vulkan's
  build script, which rebuilt it and every crate above it in each CI mode's profile. The suites themselves ran at their
  usual times (Vulkan 58.6 s).
- **Why the cache grows:** a driver keeps every entry it loads, and the kit writes the whole cache back whenever it
  grew. Every shader edit and every bench variant (diagnose probes, the f32-sum builds) has added entries no later
  build reads.
- **Its cost**, one Vulkan test process (`a_gated_norms_blocks_match_quantizing_its_output`):

| cache | test time | file |
|---|---|---|
| 171 MB | 0.55-0.60 s | 171 MB |
| none (first run) | 8.8 s | written: 12.8 MB |
| 12.8 MB | 0.33-0.42 s | 12.8 MB |

**Change:** a cache file past 64 MiB (5x a full set) is not loaded. That process compiles what it uses (~9 s, once)
and writes back only those pipelines, so the file stays bounded without tracking entries. With the 171 MB file back in
place, the first test ran 6.6 s and wrote 12.8 MB; the next ran 0.40 s.

## Run 49 - 2026-12-14 06:51

**Question:** #1247 item 13 for the decode matvecs. Does every `mat_vecs_*` build match its reference, including the
ones a given model's shapes never pick? Run 41 left Qwen4's decode ~0.017 KLD above its prompt pass on both backends.

**Change:** the op's build choice moved into `Kernels::mat_vec_build(ty, rows, cols, x_rows, weight_offset)`, the one
place that picks a build. The test reaches each build through the op itself (matrix-core verify matvec off), at shapes
that make it pick that build:
- plain: 320 x 2048, 1 row
- unrolled: 4 rows
- wide: 4096 rows, unrolled
- long Q8_0/Q4_0: 4096 cols, 1 and 4 rows
- Q4_0 pairs vs long: 4096 vs 4128 cols, 1 row
- Q6_K short: 512 cols

Each shape runs with residual rows off and on. The f64 reference uses weights the embedding gather dequantizes. A list
of pipeline names from `kernels!` checks that every `mat_vecs_*` build was picked.

**Command:** `cargo nextest run -p vulkan-kernel-kit -p inference-vulkan --features
inference-vulkan/vulkan,vulkan-kernel-kit/device-tests -E 'test(/every_decode_matvec_build/)'`

**Finding:**
- **Coverage and result:** every build is picked (51 builds over 104 runs) and all pass.
- **Worst errors**, as a share of the output's absolute mass:

| build | worst error |
|---|---|
| `mat_vecs_multi_nvfp4`, `mat_vecs_multi_wide_nvfp4` | 1.4e-3 |
| `mat_vecs_nvfp4` | 8.9e-4 |
| `mat_vecs_short_q6_k` | 8.7e-4 |
| every other build | below 8.7e-4 |

  These sit at the int8-activation level the scalar prompt tiles showed (Run 45).
- **Break probe:** with each build told half its cols, all 104 runs fail (min 4.8e-2).
- **Not the decode gap:** no build is off its reference by more than its activation rounding, so Run 41's decode gap
  isn't one broken build. q8_1 activation rounding stays the likelier cause.

**Next:** the matrix-core verify matvec (`mul_mvc`) and the GLU / expert matvecs, which have their own build choices;
then attention.

## Run 50 - 2026-12-14 10:17

**Question:** #1247 item 13 for the rest of the matvecs: the GLU decode matvecs, the expert decode matvecs (cache-only
and split over a host stack) and the matrix-core verify matvec. Does every build match its reference?

**Change:** the GLU's build choice moved into `Kernels::glu_mat_vec_build` and `glu_writes_q8`, as Run 49 did for the
plain matvec. Three tests reach each build through its op:
- `every_glu_matvec_build_matches_its_reference`:
  - SiluMul over distinct gate and up weights, 1 and 4 rows, residual rows on and off.
  - Q8_0's int8-output builds are also checked through the Q8_0 matvec that reads their blocks next. It must give,
    bit for bit, what it gives over the output quantized afresh.
- `every_expert_matvec_build_matches_its_reference`:
  - 6 cached and 4 host experts, three route sets: a token's 8 routes over one row (one skipped), a row a route, and a
    split set with two host routes admitted into cache slots.
  - Skipped routes must read zero, and the admitted experts' bytes must match the host's.
- `every_verify_matvec_build_matches_its_reference`: `mul_mvc` plain and fused, at the smallest matrix it takes
  (10240 x 4096) and 6 and 8 rows, every 97th row checked.

**Finding:**
- **Coverage and result:** every build is picked and all pass on the 3090.

| family | builds (runs) | worst error | break probe (half cols) |
|---|---|---|---|
| GLU | 32 (60) | 9.3e-4 (NVFP4) | all 60 fail, min 2.3e-2 |
| expert | 30 (45) | 1.35e-3 (NVFP4) | all 45 fail, min 6.1e-2 |
| verify (IQ4_KS only on this device) | 2 (4) | 2.5e-5 | all 4 fail, min 1.09 |

- **A race in `moe_mat_vecs_split_iq4_ks`**, found on the expert test's first run:
  - The failure was intermittent: 17 of 30 runs failed, with errors from 2.9e-2 to 6.7e-2.
  - Cause: as the split build reads a host expert it copies the expert into a cache slot, then reads the rows back
    from there. Each workgroup copied its 8 rows' bytes as if rows were contiguous. IQ4_KS is uploaded in interleaved
    16-row groups, so a workgroup copied half a group and read back bytes its neighbour hadn't copied yet.
  - The copy itself ended whole, which is why the admitted bytes matched. Only the products read in that pass were
    wrong, on every step that admitted an IQ4_KS expert.
  - Fix: a type's reader names its layout group (`ROW_GROUP`, 16 for IQ4_KS, 1 elsewhere), and the copy takes the whole
    groups covering the workgroup's rows. A neighbour writes the same bytes, so the overlap is harmless. After the fix,
    30 of 30 runs pass.
- **GLU int8-output error is rounding, not a bug:** checked against the f64 product, the matvec reading these builds'
  output was 2.6e-3 (1 row) and 3.9e-3 (4 rows) off. The same matvec over the output quantized afresh was off by
  exactly the same amounts. So the excess is int8 rounding of the GLU's output (heavier-tailed than the test
  activations), and the bit-for-bit comparison is the check that holds.

**Next:** attention (paged decode and prompt builds, flash attention, sparse attention), the last family of item 13.

## Run 51 - 2026-12-14 10:52

**Question:** #1247 item 13 for attention, the last family. Does every paged decode and prompt attention build match
an f64 reference, including builds a given shape or device never picks?

**Change:** the build choice moved into `Recorder::decode_plan` (decode) and `Recorder::prefill_build` (prompt), each
the one place that picks a build. Two tests share one reference:
- **Caches:** written on the host in the layout each shape reads (vLLM's f32 and f16 layouts, rotated 2..8-bit rows,
  NVFP4 rows) and decoded on the host. The reference doesn't depend on the device's cache writes. Quantized rows are
  read as stored: the op attends in the rotated space, and its caller rotates the query in and the output back out.
- **Shapes:** head sizes 64-512, 1-16 query heads a kv head, whole contexts and a 100-position window, the 1/sqrt(head)
  scale.
- `every_decode_attention_build_matches_its_reference`: two sequences (300 and 37 positions) over scattered blocks,
  each chunk override (16-128 positions a workgroup) as well as the op's own choice.
- `every_prompt_attention_build_matches_its_reference`: 72 causal rows ending a 300-position context, every 9th row
  checked. It runs under the default context and one with matrix cores off (the scalar builds). The KHR matrix-core
  builds also run in place of cm2 ones, through the op's bench hook; on NVIDIA cm2 takes their shapes, but other GPUs
  pick them.

**Finding:**
- **Decode:** 16 builds over 912 runs, all within tolerance.
  - Errors are at most 3e-6, except the 512-wide builds at 2e-4. Those stage the query and K/V tiles as f16 to fit
    shared memory (the shader says so); their sums stay f32.
  - Two builds can never be picked: `paged_decode_h256_f16` and `paged_decode_h512_f16`. An f16 cache at those widths
    always takes a stream build, and the only shapes the stream builds refuse (a query group that doesn't split
    evenly) are ones these refuse too. The test names them, so a change in reachability shows up.
- **Prompt:** 19 builds over 416 runs, all picked, worst error 1.9e-4 (the matrix-core builds' f16 tiles).
- **Break probe:** with the scale doubled, every run fails (decode min 0.13, prompt min 0.078).
- **A bench-only hole, closed:** a decode chunk override past 64 positions sent a quantized cache to the `quant_rows`
  build, which covers only 32 or 64 positions a workgroup, so positions past those went unread (errors 0.16-0.46).
  The op never picks such a chunk itself, but a bench could. The op now refuses an override its build can't take.
- **Test data, not a kernel issue:** with keys up to 12 (NVFP4 test scales up to 2^1) and a 0.125 scale, the f16
  staging showed errors up to 5.8e-3. The test now keeps NVFP4 values within 1.5, as the other caches' are.
- **Already tested elsewhere:** the other attention kernels are single builds (or a prompt/decode pair), each with a
  Vulkan test against a reference: flash attention (`fused_vulkan_attention_matches_its_definition`: prompt, decode
  and matrix-core paths), the sparse-attention rows and scores (paged-attn and tensor suites), and the biased decode.

**Item 13 status:** every multi-build family now has an every-build test: dense and expert prompt matmuls (Runs
45-46), every matvec family (Runs 49-50), and decode and prompt attention.

**Follow-up:** both unreachable decode builds deleted. `paged_decode` now returns no build for an f16 cache past
128-wide heads, and the op refuses such a shape rather than falling back. The decode test now requires every build
to be picked.

## Run 52 - 2026-12-14 11:42

**Question:** #1247 item 16. Can a recorded model run drive a `#define` variant search on its own shapes, with no
hand-written test? The same round adds the expert prompt-matmul fixture item 15 left open, and item 21.

**Change:**
- **Recording names its source.** inference-vulkan's build writes each shader's source path beside its SPIR-V, and
  the context registers a lookup with the kit (`set_source_lookup`). A record's `dispatch.txt` gains a `source` line.
- **Compiling a variant.** `compile_variant(recorded, defines)` rebuilds from that source. A `#define` the `.comp`
  sets is rewritten in place (glslc refuses a `-D` that the source redefines), other defines are passed with `-D`,
  and the target follows the recorded SPIR-V's version.
- **The search.** `search_variants` replays every record of one pipeline against each combination from
  `variant_grid("NAME=a,b;OTHER=c")`, weighting each dispatch by its count in the run.
  - It reports a paired ratio with a 95% interval and the milliseconds saved over the run.
  - It flags any build whose written words differ from the shipped build's.
  - Builds that fail to compile come back with their errors.
- **The bench.** The ignored `search_a_recordings_variants` runs it from the environment.

**Command:** recorded Gemma 4 12B QAT Q4_0 with `INFERENCE_VULKAN_REPLAY=0 VULKAN_KIT_RECORD=<dir> inference bench
--vulkan ... --prompt-len 1024 --gen-len 64`. Then:
`VULKAN_KIT_REPLAY_DIR=<dir> VULKAN_KIT_CANDIDATE_NAME=glu_mat_vecs_q4_0 VULKAN_KIT_VARIANTS="MATVEC_THREADS=32,64,128"
VULKAN_KIT_FILL=pattern cargo test -p vulkan-kernel-kit --features bench,device-tests --lib -- --ignored --nocapture
search_a_recordings_variants`.

**Finding:**
- **Sources recorded:** 163 of 165 records name their source. The two without one are kit-internal.
- **First search, unusable.** Intervals ran +-100 to 400%, and the sign flipped between runs. Per-round times showed
  why:
  - Most replays took about 81 us, but some rounds took 169 to 1220 us.
  - The 3090 sat at 210 MHz between replays: a replay restores and reads back its buffers on the host, and the clocks
    drop while it does.
  - An unscored warm round didn't help.
- **The fix:**
  - `Bench::warm_up` (clocks seen to leave idle) runs before every replay.
  - Rounds go from 5 to 9.
  - A round in which any build ran past 1.25x its own median is dropped, and the count kept is printed.
- **After the fix:**
  - Shipped `MATVEC_THREADS=64` scores +0.1% (-0.0..+0.3%), which is the noise floor.
  - 32 threads is +14.8% (+14.4..+15.1%), slower.
  - 128 threads is -2.2% (-2.8..-1.5%), 21 ms over the run.
  - A second run kept 5 of 9 rounds, with wider intervals (128: -5.6%, -11.9..+1.1). The desktop shares this GPU.
  - With pattern weights, no variant's output differed.
- **128 threads is a lead, not a decision.** Per the kit-first rule, it needs a decode A/B on the model before the
  shipped value moves.
- **The expert fixture.** `ExpertMatmul` gains `subject` (through the new `Subject::shipped`) and `dispatch_raw`. The
  benches use a 35B-A3B MoE's 2K prompt: 256 experts, 16348 routes, IQ4_XS.
  - **The reference was too heavy.** It dequantized the whole stack (1 GB of f32 at these shapes) though only every
    37th row is checked. It now gathers only the checked rows, and the every-build test still passes.
  - **`compare_expert_matmul_families`:**

    | Shape (rows x cols) | cm2 | KHR | Tiles |
    |---|---|---|---|
    | 512 x 2048 | 1030 us | 1.52x | 1.53x |
    | 2048 x 512 | 920 us | 1.99x | 1.54x |

    The int8 family isn't built for IQ4_XS on this context.
  - **`diagnose_expert_matmuls`:**
    - cm2's n16 band is chain-bound: one workgroup alone takes 66% of the dispatch.
    - The n64 and n128 bands reach 36-60% of the f16 matrix peak at 26-39% of the read roofline. The verdict is
      occupancy or issue.
    - KHR and tiles reach 15-23% of read.
  - **An accounting bug, fixed.** Each cm2 build was first charged the whole stack's bytes, so it read 225-473% of the
    roofline. It is now charged only the experts in its route band.
- **Item 21, profile at exit.** `Profile`'s window print is its own method, and dropping the profile prints what is
  left. A 0.1 s test under `VULKAN_KIT_PROFILE` now prints its summary, where before it printed nothing.
- **Item 21, statistics as specialized.**
  - `print_pipeline_statistics` used to build raw `.spv` files on a bare device: no specialization constants, no
    required subgroup, no matrix-core features (so cm shaders failed).
  - It now opens a context under `VULKAN_KIT_STATISTICS` and reads each pipeline as built. `all` lists all 387 by
    registers.
- **A leak found on the way.** `CoopKernels::destroy` missed 9 kinds of pipeline: matmul_f32/_bh, the bf16/f16 cm
  matmuls, the cm64 set, flash_attn_relpos, mul_mvc, mul_mmq_cm and moe_mmq_cm. Both kernel sets now have one `all()`
  list, which destroy and the statistics share.

**Next:** local CI. The 128-thread GLU matvec goes to a decode A/B when kernel work resumes.

## Run 53 - 2026-12-14 12:11

**Question:** is Run 52's lead real? The variant search had the Q4_0 GLU matvec (`glu_mat_vecs_q4_0`) at
`MATVEC_THREADS=128` 2.2% faster than the shipped 64, on Gemma 4 12B's recorded shape (15360 x 3840).

**Command:** two CLI builds, master and master with `#define MATVEC_THREADS 128` in `mul_mat_vecs_glu_q4_0.comp`.
- **Per-kernel time:** `VULKAN_KIT_PROFILE=1 inference bench --vulkan --format gguf -m gemma-4-12b-qat -f
  gemma-4-12b-it-qat-q4_0.gguf --prompt-len 512 --gen-len 256`, the builds alternated 64, 128, 64, 128.
- **Whole run:** `scripts/ab_bench.py` with 4 to 10 pairs on the same command, without the profiler.

**Finding:**
- **Per-kernel time (the decision):**

  | Run | 64 threads | 128 threads |
  |---|---|---|
  | First | 79.92 us | 78.44 us |
  | Second | 79.98 us | 78.40 us |

  That's -1.9%, the same in both alternations. Each run had 36720 dispatches (all decode), and the GLU's total fell
  from 2935 to 2880 ms.
- **Whole-run A/B:** decode -0.3% +-1.4% (99%) over 10 pairs, with B ahead in 5 of 10. It didn't settle at +-0.5%.
  The expected gain is 1.5 us on each of 48 layers, about 0.5% of a 14.5 ms token. That is below the A/B's
  resolution, and 3090 decode sits at the power cap. The A/B doesn't contradict the kernel time.
- **Correctness:** the every-build GLU test passes, and the replay showed no output difference with pattern weights.
- **Not shipped:** Run 54 found 128 threads loses at narrower widths.

**Next:** the same search on the other GLU types (the Q4_K and IQ4 families in the Qwen recipes) when there's a
recording of a model that runs them.

## Run 54 - 2026-12-14 12:28

**Question:** does Run 53's 128-thread Q4_0 GLU hold at other model widths? With fewer 32-value blocks per row than
threads, part of each workgroup has nothing to do. The same search covered the Q4_K and IQ4_XS GLUs.

**Command:**
1. Recorded the op at four FFN shapes, hidden 2048 to 5120: `VULKAN_KIT_RECORD=<dir> cargo test -p inference-vulkan
   --features vulkan --lib -- --ignored record_glu_matvec_shapes` (the new ignored bench).
2. Searched `MATVEC_THREADS=64,128` on each record alone with `search_a_recordings_variants`, pattern fill.

The Q4_0 records came from the branch build, so their shipped baseline is 128. Q4_K and IQ4_XS ship 64.

**Finding:** each value is time against the shipped build.

| Type, shape | 64 threads | 128 threads |
|---|---|---|
| Q4_0, 6144 x 2048 | **-16.4%** (-18.3..-14.4) | shipped |
| Q4_0, 9728 x 2560 | **-5.4%** (-5.9..-4.9) | shipped |
| Q4_0, 15360 x 3840 | +1.0% (+0.4..+1.7) | shipped |
| Q4_0, 13824 x 5120 | +0.5% (-6.0..+7.5) | shipped |
| Q4_K, 2048 to 5120 | shipped | +5% to +34% |
| IQ4_XS, 2048 to 5120 | shipped | +9% to +36% |

- **The shape risk is real.** 128 threads helps Q4_0 only at Gemma's 3840 width, by about 1-2%, and costs 16% at
  2048 and 5% at 2560: half or more of each workgroup has no block.
- **At 5120, Q4_0 is a tie.** The 128 rebuild read +6.8% against its identical shipped self (7 of 9 rounds kept),
  which is that shape's noise.
- **Q4_K and IQ4_XS lose at every width.** Their 128-thread builds also gave different words (relative to 3.8e-3, a
  different summation order with pattern weights).

**Decision:** drop the 128-thread Q4_0 GLU. A 1-2% kernel gain at one width doesn't pay for a 16% loss at another,
and choosing threads by width needs a second build for a 0.5% decode effect.
## Run 55 - 2026-12-14 12:40

**Question:** #1247 item 12. `PAGED_STREAM_WAVE = 64`, a 3090 constant, decides how long the wide-head (512-thread)
decode stream builds keep 16-position chunks; it also sizes the partials. Can it come from the device, so other GPUs
get their own boundary?

**Command:** `VULKAN_KIT_PROFILE=1 cargo test -p inference-vulkan --features vulkan --lib -- --ignored --nocapture
decode_attention_at_each_chunk`. The bench gains a 640-position length and prints the wave in use.

**Finding:**
- **The kit's residency overshoots.** With the wave set to the compute units times the 16-position build's
  workgroups a unit (`Pipeline::workgroups_a_unit`), the 3090 got 164: 82 SMs x 2.
- **The real crossover is near one workgroup a unit.** Decode plus reduce for 512-wide heads, 2 kv heads:

  | Positions | 16-position chunks | 32-position chunks | 16-chunk workgroups |
  |---|---|---|---|
  | 512 | 12.3 us | 13.0 us | 64 |
  | 640 | 12.1 us | 13.3 us | 80 |
  | 768 | 14.6 us | 13.7 us | 96 |
  | 1024 | 16.6 us | 14.3 us | 128 |

  So at 164, the op kept 16-position chunks at 768 and 1024 and lost 1-2 us there.
- **Why:** past one workgroup a unit, the reduce's extra chunks cost more than the extra parallelism saves, even
  though two workgroups fit. The old 64 was a conservative guess at the same boundary: it gave up 1.2 us at 640.
- **The change:** the wave is the device's compute units (`ops::stream_wave`), with 64 where the driver doesn't say.
  The context holds it, and `PagedDecode::partials_bytes` takes the context.
- **At 82, the op's pick is the fastest build** at every length for 512-wide heads with 1 or 2 kv heads (Gemma 4 12B
  and 26B).
  - For 256-wide heads, it misses by 0.5 us at one point (8 kv heads, 384 positions: 32 at 11.1 against 16 at 10.6);
    the old 64 made the same choice there.
  - Gains over the old 64 come at 640 positions: 12.1 against 13.3 us for 512-wide heads, 10.3 against 10.7 for
    256-wide.
- **Correctness:** the decode attention tests pass, the every-build test among them.

**On other GPUs:** this is a measured rule on one GPU (one 16-position workgroup a unit), now scaled by each device's
own unit count rather than a fixed 64. The 780M (12 CUs) would keep 16-position chunks only to 96 positions on one kv
head. That boundary isn't measured; the laptop is left alone.

## Run 56 - 2026-12-14 13:17

**Question:** #1247 item 14 asks for one build measured against its `#define` form before variants go through
specialization constants. Does the driver compile a specialization-constant build to the same kernel?

**Command:** a temporary ignored bench, removed once it had answered. Each of the seven `paged_decode_stream` builds
as shipped (`STREAM_CHUNK` a `#define`, one `.comp` each) against the same source with `CHUNK` as
`layout(constant_id = 0)`. The pairs were alternated in `Bench::compare` (5 rounds), checked word for word against the
shipped output, under `VULKAN_KIT_STATISTICS=1`:
- narrow (128 threads): 32, 64 and 128 positions, 8 kv heads of 128, 4096 positions;
- wide (512 threads): 16, 32, 64 and 128 positions, 2 kv heads of 512, 1024 positions. The 16-position build can't
  take 4096: its chunks pass the partials' wave.

**Finding:**
- **Output:** bit-identical in all seven.
- **Registers and shared memory:** identical in all seven (91, 39, 40 or 59 registers by build). The one exception:
  the narrow 128-position build's shared memory reads 20560 B against 20544.
- **Time:** every pair is within noise.
  - Ratios run from 0.96 to 1.00, with paired intervals holding 1.
  - The one outlier, the wide 128 at x1.18, has a spread of 29% and an interval of 0.91..1.16.
- **So on NVIDIA's compiler, the specialization constant gives the `#define` build's kernel.**

**Change:** the stream builds take their chunk as specialization constant 0.
- The seven `.comp` files become two, `paged_decode_stream_f16` (128 threads) and `paged_decode_stream_wide_f16`
  (512 threads; renamed from `wide_c128`).
- Each pipeline sets its chunk in `kernels!`. The pipeline names are unchanged, so profiles and recordings read as
  before.
- `diagnose_stream_decode_grid` builds its subjects with `Subject::shipped`, constants included, rather than by
  file name. It diagnoses as before: c32 24.5 us, wide c32 15.4 us.
- **Correctness:** the decode attention tests pass, the every-build test among them. All 16 builds are still picked.

**Open:** other drivers (AMD, Intel) weren't measured; the laptop is left alone. A specialization constant is core
Vulkan, and the matvec's `ROWS` and the int8 matmul's depth already use one. Variant search over constants (a grid
axis that sets a pipeline's constants rather than recompiling) is the next step for item 14.

## Run 57 - 2026-12-14 13:26

**Question:** item 14's second half. Can the variant search vary a pipeline's specialization constants on the
recorded SPIR-V, with no recompile? Run 56 found a constant compiles to its `#define` form's kernel.

**Change:**
- **A new axis.** A grid axis named `#N` (`VULKAN_KIT_VARIANTS="#0=16,32;OTHER=a,b"`) sets specialization constant N.
- **No recompile where it isn't needed.** A variant with only constant axes keeps the recorded SPIR-V, so glslc
  doesn't run. One with defines too compiles from the source as before, and its constants apply on top.
- **Known defaults only.** A constant past those the recorded build sets is refused, since its default is unknown.
- **The kit side.** `Candidate::specialized` builds a recorded pipeline with given constants, and `Candidate::spirv`
  shares its body.
- **The test shader.** `chain.comp` gains a `REPEAT` constant (the chain's length a multiple of `iterations`), and
  the kit's variant-search test adds `#0=4` and `#1=2`.

**Command:** `cargo nextest run -p vulkan-kernel-kit --features device-tests --no-capture -E 'test(/variant/)'`

**Finding:**
- **`#0=4`: +302.9% (+296.0..+310.0%).** Four times the chain reads as four times the time. The output is unchanged
  (the kernel writes nothing either way), and the SPIR-V is the recorded one.
- **`#1=2` is refused.** The build sets one constant.
- **The other rows are as before.** The two STEP rows, identical builds, read -1.9% together: that's this run's drift
  between the recorded build and its rebuilds, well inside the noise of the kernels the search is for.

**Item 14 status:** both halves done. The measurement and the stream conversion went in with #1283; this adds the
search over constants.

## Run 58 - 2026-12-14 14:09

**Question:** #1247 item 9. Which shapes does a model's run dispatch that no bench measures? This is the gap behind
#1246, where "the hand-written bench ran another model's shapes".

**Change:**
- **`uncovered_shapes(model, benches)`.** It reads recordings' metadata only (a bench run's snapshots may never be
  written). Every shape the model's recording dispatched that none of the bench recordings did is listed, most
  dispatches first. A shape is the pipeline plus its profile label, or its grid where unlabelled, the way the profile
  keys rows. Each row lists the shapes the benches did run that pipeline at, or says it was never benched.
- **The bench side needs nothing new.** Benches dispatch through the same `Pipeline::dispatch`, and ops set the same
  labels, so `VULKAN_KIT_RECORD` over a bench run records the bench's coverage.
- **The report.** The ignored `record::tests::report_shapes_no_bench_covers` prints it from `VULKAN_KIT_REPLAY_DIR`
  (the model) and `VULKAN_KIT_BENCH_DIRS` (colon-separated). A unit test pins the matching.

**Commands:**
1. Recorded every inference-vulkan ignored bench:
   `VULKAN_KIT_RECORD=<dir> VULKAN_KIT_PROFILE=1 cargo test -p inference-vulkan --features vulkan --lib -- --ignored --test-threads=1`.
   All 33 passed in 1672 s and wrote 875 records, under the 1024 cap.
2. Ran the report against the earlier Gemma 4 12B and Qwen4 35B-A3B decode recordings.

**Finding:**
- **Gemma 4 12B:** 109 shapes (of 163 records) and 51K of 188K dispatches (27%) are uncovered.
  - The top two pipelines were never benched: `paged_cache_write_f16` (10K) and `qkv_norm_rope` (10K).
  - Decode matvecs are benched only at other widths: `mat_vecs_q4_0` m=512 and m=8192 at k=3840 (2K each, benched at
    k=2816 shapes), and `mat_vecs_pair_q4_0` m=3840 k=8192.
  - The prompt `mul_mm_cm2_q4_0` is benched only at 2816/4096-wide shapes, not Gemma's 3840.
- **Qwen4 35B-A3B:** 224 shapes and 616K of 705K dispatches (87%) are uncovered.
  - Never benched: `hyper_q8`/`hyper` (hyper-connections, 41K + 20K), `mat_vecs_short_q6_k` (41K),
    `hyper_inject_norm` (40K), `moe_router` (20K), `gdn_recurrence` (15K) and `ssm_conv_step` (15K).
  - Also never benched are the decode expert matvecs, `moe_mat_vecs_iq4_xs` m=1024 k=2048 e=256 and
    `moe_mat_vecs_q4_k` m=2048 k=512 (20K each), and `mat_vecs_q5_k` (2 x 15K). The expert benches cover the prompt
    matmuls and `expert_matvec_bandwidth_at_decode`'s other families.
  - `mat_vec_exact_q8_0` m=256+4 shows as uncovered beside a benched m=260+0: the label splits the same rows
    differently. Matching is exact by design, so near-misses list beside it.
- **The ranking is by dispatches, not time.** A small shape run often can top a big one; weighting by time needs a
  replay (`replay_recorded` already ranks a model's records by time x count).

**Implication:** the benches follow the kernels that were being tuned, not the model's mix. The never-benched rows
point at Qwen4's decode expert matvecs and hyper-connection kernels, and at Gemma's cache write and qkv_norm_rope,
as the unmeasured parts of decode. The next decode round can start from this list instead of hand-picked shapes.

## Run 59 - 2026-12-14 14:21

**Question:** a #1247 item added after Run 58. Does ranking the uncovered shapes by GPU time, not by dispatch count,
change which gaps matter?

**Change:**
- **`rank_by_time(uncovered, replayed)`.** Each `Uncovered` row now keeps its model records. The function sets each
  row's GPU ms over the run from the model recording's `replay_recorded` (per-dispatch time x count) and sorts by it.
  A row with a host-memory binding is marked `(host)`.
- **The report.** `report_shapes_no_bench_covers` replays the model's recording (warmup 5, reps 20), ranks the rows
  and prints the uncovered share of the replayed run.

**Command:** `VULKAN_KIT_REPLAY_DIR=<model> VULKAN_KIT_BENCH_DIRS=<Run 58's bench recording> cargo test -p vulkan-kernel-kit --features device-tests --lib -- --ignored --nocapture report_shapes_no_bench_covers`,
on the same Gemma 4 12B and Qwen4 35B-A3B recordings (each a prompt then decode). Every record replayed, none on host.

**Finding:**
- **Gemma 4 12B: 27% of dispatches, but 52% of replayed GPU time** (2511 of 4813 ms).
  - By time, the prompt matmuls at Gemma's 3840 widths lead: `mul_mm_cm2_q4_0` m=15360 k=3840 (693 ms) and m=3840
    k=15360 (414 ms). They're benched only at 2816/4096 widths.
  - Next: the lm_head `mat_vecs_q6_k` m=262144 k=3840 (259 ms) and the never-benched `glu_mat_vecs_multi_q4_0` verify
    GLU (133 ms).
  - Run 58's top two by count drop to 28 ms (`qkv_norm_rope`) and 17 ms (`paged_cache_write_f16`).
- **Qwen4 35B-A3B: 88% of replayed GPU time** (4915 of 5579 ms), close to its 87% of dispatches, but the order changes.
  - Leaders: `hyper_inject_norm` at prompt size (331 ms), `mat_vecs_q5_k` m=8192 (295 ms), the GDN prompt kernels
    `gdn_chunk_prepare` and `gdn_chunk_scan` (278 + 275 ms, only 120 dispatches each), and the decode expert matvec
    `moe_mat_vecs_iq4_xs` (274 ms).
  - `hyper_q8`, top by count (41K dispatches each), sits at 93 and 69 ms.
- **Caveat:** these are replay times. Each dispatch runs alone, with buffers over 1 MiB zeroed, so overlap in the run
  and data-dependent time are both absent. The zero-fill check is the next #1247 item.

**Implication:** the count ranking pointed at small, frequent decode kernels. Time points at the prompt matmuls'
widths (Gemma) and at GDN and hyper-connection prompt kernels plus the decode expert and q5_k matvecs (Qwen4). Time
is the ranking to plan bench work from.

## Run 60 - 2026-12-14 14:33

**Question:** a #1247 item added after Run 58. Weights and caches over 1 MiB replay zeroed. Does that misstate any
recorded dispatch's time, so that the replayed times behind Run 59's ranking aren't the model's?

**Change:**
- **`Bench::replay_recorded_checking_fill`.** It runs `replay_recorded` and also times each dispatch that has a large
  binding with those bindings filled nonzero. The fill is `vkCmdFillBuffer` with 0x3800_3c00 (halves 1.0 and 0.5,
  finite as halves and as a float). Zeroed and nonzero timings alternate over 3 rounds each.
- **`Replayed::fill_sensitive`.** It flags the dispatch when the medians' ratio moves past both a 5% floor and the
  larger of the two groups' spreads.
- **The report.** `replay_a_recording` takes `VULKAN_KIT_CHECK_FILL` and lists the flagged dispatches.
- **The test.** A test shader, `data_loop.comp`, loops as many times as its input says: none over zeros. The kit
  test records it beside `chain` with a 2 MiB input. `data_loop` flags at x209; `chain` doesn't (x1.02, inside its
  spread).

**Commands:**
`VULKAN_KIT_CHECK_FILL=1 VULKAN_KIT_REPLAY_DIR=<recording> cargo test -p vulkan-kernel-kit --features device-tests --lib -- --ignored --nocapture replay_a_recording`,
on Run 58's Gemma 4 12B and Qwen4 35B-A3B recordings.

**Finding:**
- **The first try used the zeroed rounds' spread only.** It flagged Gemma's `mul_mm_cm2_q4_0` m=3840 k=4096 at x0.94.
  A matmul has no data-dependent path, so this was noise in the nonzero rounds. Taking the larger of both groups'
  spreads clears it.
- **With that fix:**
  - **Gemma 4:** 0 of 102 dispatches with large bindings flag.
  - **Qwen4:** 1 of 150 flags: `ranked_topk_part` at x0.94 (33 us, 9 dispatches, 0.3 ms over the run). It reproduced
    at x0.94 in three runs, so it's real. A top-k over the 248K logits is the one kernel here with a data-dependent
    path.
- **Limit:** both fills are uniform. A kernel whose time follows the data's distribution (top-k, sorting, routing
  over real logits) is measured by neither. The flag shows that its time moves with content, and that's where
  replayed times are suspect.

**Implication:** zeroed replay doesn't misstate the kernels that matter in either recording. Matmuls, matvecs,
attention, GDN and the hyper-connection kernels time the same over zeros and nonzero data, so Run 59's ranking by
replayed time stands. The one flag is the sampler's top-k, which is small.

## Run 61 - 2026-12-14 15:04

**Question:** #1247 item 11, counters in context. Can the periodic sampler's samples be attributed to the dispatches
of a real model run, rather than read only over a replayed kernel? This is the per-dispatch view the dead range
profiler (Run 27) would have given.

**Probe (one clock):**
- **The API.** NvPerf gives each sample's span (`NVPW_PeriodicSampler_CounterData_GetSampleTime`) and reads its clock
  (`NVPW_GPU_PeriodicSampler_GetGpuTimestamp`, only inside a session: outside, status 18, invalid context state).
- **The test.** The new `counters::tests::the_sampler_and_vulkan_timestamps_share_a_clock` reads the sampler's clock,
  submits a Vulkan timestamp, and reads the clock again, three times. The Vulkan stamp fell between the two reads
  each time (stamp 694528, 14912 and 12992 ns after the first read; reads 747104, 65984 and 105152 ns apart). Same
  clock, both in ns.
- **Groups on the 3090.** Group 0 is issue + warps active + DRAM; group 1 is issue %; groups 2-18 hold one stall
  reason each.

**Change:**
- **The sampler.** `Sampler::begin`/`finish` split the session out of `measure_group`. `finish` returns each sample's
  values with its span.
- **`ContextCounters`, under `VULKAN_KIT_PROFILE` + `VULKAN_KIT_PROFILE_COUNTERS`.**
  - The profile notes every dispatch's interval and key (kernel, shape label) as it reads its timestamps.
  - A thread of its own runs ~1 s sessions of one group back to back. Each session's samples go to the key whose
    dispatches cover 80% of the sample and 80% of the dispatch time in it (`pure_key`, unit-tested).
  - Group 0 drops samples issuing under 5% of the busiest, as the bench path does.
  - It prints every 8 sessions and at exit.
- **The group.** It's named by index or by a word of its label (`long scoreboard`); the opening line lists them.
- **Transfers aren't attributed.**

**Commands:**
`VULKAN_KIT_PROFILE=1 VULKAN_KIT_PROFILE_COUNTERS=<group> inference bench --vulkan --format gguf -m gemma-4-12b-qat
-f gemma-4-12b-it-qat-q4_0.gguf --prompt-len 1024 --gen-len 300`, plus a profile-only run as the baseline.

**Dead ends, in order:**
1. **Rotating all 19 groups, ~1 s each, through one run.** Each group saw only the phase (prompt or decode) then
   running. Most rows had samples but no values for the groups that mattered, and the first session filled with model
   loading, so group 0 (issue) never saw a dispatch. Fixed by starting at the first dispatch and taking one group a
   run, which is what the item asked for.
2. **Reading sessions on the profile's reap path, under the stream lock.** Stopping, decoding and evaluating ~36K
   samples stalled submission:

   | Run | Prompt (tok/s) | Decode (tok/s) |
   |---|---|---|
   | Profile only | 1993 | 87.6 |
   | Group 0, reading on the reap path | 1095 | 50.9 |
   | Long scoreboard, reading on the reap path | 388 | 28.9 |

   Per-kernel GPU times were unchanged (`mul_mm_cm2_q4_0` m=15360: 931-1007 us against 950-1013 us), so the stall
   was on the host. Fixed with the reader thread: prompt 1981, decode 85.9 and 86.2 tok/s, about 2% off.
3. **An abort at exit** (`double free or corruption`). The CLI exits without dropping the device, so the reader could
   be inside an NvPerf session while NvPerf's exit handlers ran. Fixed with an `atexit` handler, registered after
   NvPerf loads (so it runs first), that stops and joins the reader. That also gives the final print. Two reruns
   exited 0.
4. **A `copy` row taking 24-28K samples in the stall runs.** Its intervals hold what ran around the transfer (the
   profile's untimed overlapped replays); group 0's idle filter had dropped most of them. Transfers are now not noted,
   so those samples count as uncovered.

**Finding (Gemma 4 12B):**
- **Group 0:** 53K of 396K samples attributed.
  - Prompt matmuls (`mul_mm_cm2_q4_0`): warps active 13-16%, DRAM 7-17%.
  - Decode matvecs: DRAM 82-92% (`glu_mat_vecs_q4_0` 92%, `mat_vecs_q6_k` 88% against the planner's 91% of the
    bandwidth bound, `mat_vecs_pair_q4_0` 82%). `glu_mat_vecs_multi_q4_0` n=2 reads DRAM 80% at warps active 40%.
- **Long scoreboard (l1tex):** 81K of 239K samples attributed.
  - Decode matvecs: 1.26-1.67M stalled warps per us.
  - Prompt matmuls: 0.13-0.24M.
  - `mat_vecs_q6_k`, the lm_head: 0.45M.

**Open:**
- **Stalls per issue across runs.** Stall groups have no issue counter in the same pass, so they print stalled warps
  per us. Stalls per issue need group 0's issue rate from another run.
- **Small kernels.** A kernel shorter than a sample (20 us) only gets samples where its dispatches run back to back.

## Run 62 - 2026-12-14 15:34

**Question:** #1247 item 17. Can the profile time every dispatch of replays that overlap (the one-token lookahead
submits step N+1's replay while step N's runs), not only the replays nothing overlaps (#1254 skipped and counted
the rest)?

**Change:**
- **A copy per replay.** Under the per-dispatch profile, each replay's submit ends in a command buffer of its own that
  copies every captured batch's written timestamps (`vkCmdCopyQueryPoolResults`, `WAIT`) into a host-visible buffer.
  It then makes them visible to the host. Copies are kept spare per stream and grown when a capture needs more.
- **Reading at reap.** Reap reads the copy, not the capture's pools.
- **Ordering.** The first captured batch records a full barrier before it resets its pool. A replay's resets therefore
  wait for the replay before it, copy included. Replays already opened on a barrier after everything before them, so
  this one moves earlier rather than adding a wait.
- **Gone:** the "replays untimed (overlapped by the next)" count.

**Test:** `bench::tests::a_profile_times_every_overlapping_replay`. It captures 3 memory reads (256 MiB each, a few ms)
and replays them 32 times back to back without synchronizing.
- On master: 9 of 96 dispatches timed (fails).
- With the change: 96 of 96 (passes).
- With 3 empty dispatches, the old code passed too, because each replay finished before the next was submitted. The
  replays have to run long to overlap.

**Command:** `VULKAN_KIT_PROFILE=1 inference bench --vulkan --format gguf -m gemma-4-12b-qat -f
gemma-4-12b-it-qat-q4_0.gguf --prompt-len 1024 --gen-len 300`, with master's build and the branch's run in the same
session.

**Finding:**
- **Coverage.** In a decode window (5 s), master's profile saw 689 ms of GPU time and 17,161 dispatches. Its idle line
  read 4.3 s, mostly "after a read-back" (11 ms each), which was really the untimed replays. The branch sees 4866 ms
  and 255,358 dispatches, with idle 138 ms (305 us after each read-back). Master's profile missed ~93% of decode.
- **Per-dispatch times are unchanged.** For example, `glu_mat_vecs_q4_0` m=15360 reads 85.0 against 86.9 us,
  `mat_vecs_pair_q4_0` 48.1 against 47.4 us, the lm_head `mat_vecs_q6_k` 1031 against 1012 us, and
  `paged_decode_stream_wide_c64` 13.2 against 13.3 us. The counts are 21x master's.
- **Decode under the profile:** 82.6, 82.1 and 81.9 tok/s against master's 83.9 and 84.0, about 2% slower. This is
  presumably the host reading ~20x the timestamps in reap (`Profile::add` per dispatch), since the GPU times match.

**Next:** none for this item. The profile's decode windows are now the steady state the model runs in.

## Run 63 - 2026-12-14 15:51

**Question:** #1247 item 22, the CUDA cross-reference. For one workload, where does Vulkan's GPU time differ from
CUDA's, by category (matmuls, attention, norms, elementwise...) and then by kernel and shape?

**Change:**
- **`scripts/vulkan_cuda_cross_reference.py <nsys sqlite> <vulkan log> [--rows N]`.**
  - CUDA side: kernel launches from an nsys export, grouped by short name and grid/block.
  - Vulkan side: the `VULKAN_KIT_PROFILE` windows summed by kernel and declared shape.
  - Both are binned by one ordered regex table, with each category's totals and their ratio; `--rows` lists each
    side's costliest kernels.
  - Vulkan's transfer commands get a category of their own (see below).
- **The kit: the profile prints at exit.** It prints the window since its last print when the process exits holding
  its device, which the CLI does. Before this, a run's last window (up to 5 s) was lost, so the windows didn't sum to
  the run. This is an `atexit` handler over the profiled devices (weak references). It `try_lock`s each stream, reaps
  with a wait, and drops the profile. The `atexit` declaration moved from `counters` to `stream::at_exit`.

**Commands (same session, same bench):**
- `nsys profile --cuda-graph-trace=node --trace=cuda --export=sqlite -o gemma_cuda inference bench --format gguf
  -m gemma-4-12b-qat -f gemma-4-12b-it-qat-q4_0.gguf --prompt-len 1024 --gen-len 300`. CUDA: 2152 tok/s prompt, 88.3
  decode.
- `VULKAN_KIT_PROFILE=1 inference bench --vulkan ...` (same arguments).

**Check: the same work.** lm_head ran 1206 times on CUDA (`mmvq_gguf_q6_k`) and 1205 on Vulkan (`mat_vecs_q6_k`
m=262144). The exit window printed (1.2 s, 36K dispatches).

**Finding (Gemma 4 12B q4_0, whole run):**

| Category | CUDA ms | Vulkan ms | Vulkan/CUDA |
|---|---|---|---|
| matmul | 12371 | 12899 | 1.04x |
| norm | 945 | 1199 | 1.27x |
| attention | 1111 | 1092 | 0.98x |
| quantize | 463 | 279 | 0.60x |
| copy (kernels) | 215 | 115 | 0.54x |
| kv write | 136 | 187 | 1.37x |
| elementwise | 47 | 173 | 3.72x |
| other | 16 | 34 | 2.09x |
| Vulkan transfers | - | 1163 | - |

- **Kernels alone:** CUDA 15302 ms, Vulkan 15977 ms (+4.4%).
- **Matmuls:**
  - Fused GLU matvec: 83.1 us against CUDA's 80.7 us.
  - lm_head: Vulkan 1016 against 1053 us, ahead.
  - Down projection: Vulkan's `mat_vecs_pair_q4_0` takes 46.4 us a dispatch at 57408 dispatches. CUDA's plain
    q4_0 matvec takes 29.2 us at 114912. The launches pair differently, so compare the category totals.
- **Norms:** `qkv_norm_rope` 5.0 us against CUDA's `qkv_rms_norm_rope_positions` 2.5 us (290 against 121 ms). The
  fused residual + norm (`rms_norm_q8` 7.1 us, CUDA 6.3 us) makes up the rest.
- **Quantize is cheaper on Vulkan,** partly because CUDA quantizes for each matvec while Vulkan's norms emit q8.
- **Elementwise:** prompt-only GeluMul/Add, 126 ms more.

**Dead end: Vulkan transfers.** Their 1163 ms aren't comparable. `copy` grid <=1 took 1819 dispatches at 624 us
each. A transfer's interval runs from the timestamp before it. When it opens a batch (the read-back after a replay),
that timestamp is the batch's opening top-of-pipe stamp, written as soon as the queue reaches the batch, so the
interval holds the replay still running ahead of it. Writing the opening stamp at bottom of pipe instead only cut it
to 456 us, and it serialized batches: prompt fell 1950 -> 660 tok/s. Reverted. The script reports transfers apart
and prints the kernels-only totals.

**Next:**
- **Compare per token.** The cross-reference covers prompt and decode together. Running each on its own (`--gen-len`
  small, or `--prompt-len` small) splits them.
- **Candidates to port from CUDA (CUDA first):** `qkv_norm_rope` (2x), and the down projection's pairing against
  CUDA's plain matvec.

## Run 64 - 2026-12-14 16:13

**Question:** #1247 item 20. Can the kit give a cooperative-matrix fragment's layout (each lane's elements' row and
column) as a lookup, instead of qwen4 Run 88's in-shader probe, output dump and one wrong guess? And can the int8
matmul's pinned-layout check become a shared helper?

**Change:**
- **`Bench::matrix_layout(operand, accumulator, [m, n, k]) -> MatrixLayout`.** Per fragment (A, B, the accumulator),
  per lane, each element's (row, col).
  - The kernel is `shaders/matrix/layout.comp`, built for each operand/accumulator pair beside `check` and `peak`.
  - It loads every bit of every position (row * cols + col) as a 0/1 matrix, which is exact in fp8 and int8 alike,
    and ORs the bits back together in each lane.
  - `MatrixLayout::covers` says whether the lanes hold every place exactly once.
- **`shaders/include/kit_matrix_layout.glsl`.** It holds NVIDIA's 16x16 accumulator layout (`kit_nv_acc16_row/col`),
  the position fill (`KIT_FILL_POSITIONS`) and the per-element check (`kit_layout_at`).
  - The kit declares `links = "vulkan_kernel_kit"` and prints `cargo:include`, so `inference-vulkan`'s build script
    passes `-I$DEP_VULKAN_KERNEL_KIT_INCLUDE` to glslc.
  - `mul_mmq_cm_main.glsl` uses the include instead of its inline formulas.

**Commands:**
- `cargo nextest run -p vulkan-kernel-kit --features device-tests -E 'test(matrix_layouts_cover_their_fragments)'
  --no-capture`
- `scripts/local_ci.sh --tests --vulkan --filter='test(/matrix_core_prompt_matmuls_match_their_reference/)'`

**Finding (RTX 3090):**
- **13 listed subgroup shapes read:** f16 into f16/f32 at 16x16x16, 16x8x16 and 16x8x8; i8/u8 into i32/u32 at
  16x16x32 and 16x8x32; bf16 into f32 at 16x16x16. Every fragment covers its matrix exactly once.
- **The int8 16x16 accumulator** matches the pinned formula lane for lane, the one Run 88 found by hand. The f16, f32
  and bf16 accumulators share it (lane 0: (0,0) (0,1) (0,8) (0,9) (8,0) (8,1) (8,8) (8,9)).
- **A fragments** step by row in the same way: lane 0 of f16 A 16x16 holds (0,0) (0,1) (0,8) (0,9) (8,...). For the
  int8 32-deep A it holds 4 consecutive columns, then +16.
- **B fragments** are the transpose: lane 0 holds (0,0) (1,0) (8,0) (9,0) ...
- **The reference test passes** with the include. Break probe: the helper's row formula taking bit 1 instead of bit 2
  makes `matrix_core_prompt_matmuls_match_their_reference` fail (the check writes NaNs).
- **SPIR-V against master's source** (`moe_mmq_cm_iq4_nl`, `mul_mmq_cm_iq3_s`, `mul_mmq_cm_iq4_ks`):
  - A whole-fragment check macro (its own loop, not unrolled) came out 780 bytes smaller and different. That changes
    the kernel, so it was dropped.
  - The per-element `kit_layout_at`, called in the shader's own unrolled loop, leaves one difference: the position
    fill's loop, which runs one iteration per thread once per workgroup (THREADS = CM * CM = 256). That adds 140
    bytes. `spirv-dis` (SPIRV-Tools, installed after this run started), with ids normalized, shows the 10 lines of
    that loop around the fill's store as the only change; the check, the matrix loads and the main loop are
    instruction for instruction master's.

**Caught by local CI:** `prompt_matmul_subjects_check_their_builds` failed. The kit's run-time compile (variants,
probes) passed glslc only the source's own directory, so the include wasn't found. Run-time compiles now also get
the kit's `shaders/include`; then 174 Vulkan and 3554 CPU tests passed.

**Next:** none for this item. #1247's checklist is complete.

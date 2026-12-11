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

# CPU K-quant activations investigation (#1751)

The CPU rounds the activations of K-quant matmuls to Q8_K, one int8 scale per 256 values, as ggml does. The Vulkan and
CUDA kernels take one per 32.

## Run 1 - 2026-12-26

Question: why does a Q4_K_M model diverge more on the CPU than on Vulkan, and which of them is right?

Command: `inference quantize kld --resident --dtype f32` on Qwen3-0.6B Q4_K_M, against a base its f32 safetensors wrote
on the CPU (WikiText-2 test, 20 chunks of 512, 5,100 positions). Ryzen 7840U (AVX-512 VNNI) and its Radeon 780M. The
truth is the same GGUF with every tensor dequantized to F32, which no quantized kernel touches.

```
                                KLD       same top   time
truth, CPU                      0.063082  87.04 %    76 s
truth, Vulkan                   0.063092  87.04 %    19 s
CPU, INFERENCE_CPU_EXACT=1      0.06308   87.04 %    82 s
Vulkan, matrix cores            0.06426   86.80 %    14 s
Vulkan, int8 (780M default)     0.06467   86.88 %    15 s
CPU, default                    0.07082   85.80 %    30 s
```

Finding: the CPU's activation rounding costs 0.0077 +- 0.0005 a chunk, 12 % of the KLD, worse in all 20 chunks. Vulkan's
costs 0.0012 to 0.0016. Unquantized, the CPU and Vulkan agree (KLD 0.000002 against the base), so attention, the norms
and the f16 KV cache are not part of it.

A first exact path scored 0.0678: it missed the fused kernel that q/k/v and gate/up take on AVX-512
(`gemv_fused_shared_lhs`), which quantizes activations itself.

Implication: check GPU backends against `INFERENCE_CPU_EXACT=1` or a dequantized file, not the default CPU path. A scale
per 32 values for the K-quant kernels, as #655 gave Q8_0, should recover most of the 0.0077.

## Run 2 - 2026-12-26

Question: with the x86 Q4_K and Q6_K tiles taking q8_0 activations (a scale per 32), how much of the gap closes, and
what does it cost?

Command: as Run 1, and with `--decode` (each token fed alone over a paged cache). Speed: `decode_matvec_bandwidth`,
three runs a side, alternating, on the `balanced` power profile; medians below.

```
                           KLD before   after     same top before   after
prompt                     0.07082      0.06501   85.80 %           86.69 %
decode                     0.07124      0.06608   86.08 %           86.69 %

Q4_K 2048x8192   x512      13.4 ms      10.7 ms
Q4_K 2048x8192   x1        235 us       237 us
Q6_K 2048x32768  x512      84.4 ms      83.1 ms
Q6_K 2048x32768  x1        1076 us      1199 us   (not a tiled kernel, unchanged: 1026-1199 against 1042-1232)
```

Finding: three quarters of the prompt's rounding cost is gone (0.0077 to 0.0019 over the exact path), at no measured
cost in speed. The CPU now scores near Vulkan's int8 path (0.0647).

Not covered: one-row Q6_K, and Q2_K, Q3_K and Q5_K, still take Q8_K activations, as do the ARM kernels. The AMX and
AVX-VNNI kernels changed with the others but have not run: this CPU has neither.

## Run 3 - 2026-12-26

Question: can Q5_K, and Q6_K at one row, take a scale per 32 too, without slowing decode?

Change: Q5_K gets packed tiles for prompt rows (it had none on x86). One-row Q5_K and Q6_K read the weight's own blocks
through new AVX-512 and AVX2 kernels, so decode needs no second copy of the weight.

Command: as Run 2, on Qwen3-0.6B with every matrix Q5_K or Q6_K (`quantize gguf`, no imatrix); speed from
`inference bench --cpu` (512-token prompt, 128 tokens decoded), two runs a side.

```
                        before           after
Q5_K prompt KLD         0.05521          0.04824
Q6_K decode KLD         0.01777          0.01224
Q5_K prompt             71-72 T/s        384 T/s (one run)
Q5_K decode             38-39 T/s        57 T/s
Q6_K decode             41-47 T/s        52-54 T/s

one-row matmul, median of 4
Q5_K 2048x8192, AVX-512      545 us      293 us
Q5_K 2048x8192, AVX2         543 us      345 us
Q6_K 2048x32768, AVX-512     1393 us     1285 us
Q6_K 2048x32768, AVX2        1400 us     1471 us
```

Finding: both are more accurate, and decode is faster on AVX-512. With AVX2 forced, one-row Q6_K is 5 % slower at the
median, inside the runs' spread. The scale per 32 means eight float sums a superblock where Q8_K needs one: in a single
running sum each waits for the last, which cost AVX2 Q6_K 29 %. Four sums take that back.

The tiers this CPU lacks passed `cpu_matmul_tests` under Intel's SDE 10.17 (`-spr`, a `target-cpu=x86-64-v3` build), and
its instruction counts show the AMX and AVX-VNNI kernels ran. That covers Run 2's kernels; Q5_K's AVX-VNNI tile ran too,
and has not changed since. Speed there is unmeasured.

Still on Q8_K: Q2_K, Q3_K, and ARM.

## Run 4 - 2026-12-26

Question: do Q2_K and Q3_K gain from a scale per 32 too, and can one tile serve prompts and decode?

Change: both get packed tiles with their 2-bit planes and integer scales kept, 5 % larger than the blocks, so one-row
matmuls read them too. An AVX2 kernel reads the blocks where the output count is not a multiple of 16.

Command: as Run 3. Every matrix is Q3_K, or Q2_K for speed. A Qwen3-0.6B wholly in Q2_K is unusable (KLD 10.2 even with
exact activations), so its KLD is of a file with `ffn_gate` and `ffn_up` in Q2_K and the rest in Q8_0.

```
                        before           after            INFERENCE_CPU_EXACT=1
Q3_K prompt KLD         0.64576          0.63718          0.63611
Q3_K decode KLD         0.64518          0.63577
Q2_K mix prompt KLD     1.13966          1.13758          1.13552
Q2_K mix decode KLD     1.14084          1.13683
Q3_K prompt             56-58 T/s        491-496 T/s
Q3_K decode             34-35 T/s        87-89 T/s
Q2_K prompt             145-157 T/s      513-552 T/s
Q2_K decode             72-75 T/s        108-109 T/s

2048x8192 matmul, median of 3
Q3_K x512, AVX-512      278.8 ms         15.7 ms
Q3_K x512, AVX2         279.6 ms         31.6 ms
Q3_K x1, AVX-512        572 us           162 us
Q3_K x1, AVX2           562 us           179 us
Q2_K x512, AVX-512      73.6 ms          14.0 ms
Q2_K x512, AVX2         78.6 ms          23.6 ms
Q2_K x1, AVX-512        190 us           107 us
Q2_K x1, AVX2           180 us           117 us
```

Finding: faster at every shape, and nine tenths of Q3_K's rounding cost is gone; in the Q2_K mix, half. The tiles sit
beside the blocks, so a weight takes twice its memory once used, as Q4_K's does.

The AVX-VNNI tiles passed `cpu_matmul_tests` under SDE as in Run 3. Speed there is unmeasured.

Still on Q8_K: the ARM kernels, and the CPU expert kernels of `inference-quant` (`gguf/cpu_experts.rs`).

## Run 5 - 2026-12-26

Question: should the CPU expert kernels (`gguf/cpu_experts.rs`), which are separate and round per 256, take a scale per
32 as well?

Command: `quantize kld --resident --device cpu --dtype f32` on Qwen3.6-35B-A3B with IQ4_XS experts (WikiText-2 test, 6
chunks of 512, 1,530 positions). A scratch build ran the experts on dequantized rows with their inputs left exact,
rounded per 32 or rounded per 256. The base is the exact one, so each KLD is the cost of the experts' rounding alone;
every other matmul rounds as it ships.

```
                              KLD       same top   PPL
exact experts (the base)                           5.474
per 32, simulated             0.00526   97.39 %    5.500
per 256, simulated            0.00603   97.78 %    5.508
per 256, the shipping kernels 0.00605   97.39 %    5.545
```

Finding: per 32 recovers 0.0008 +- 0.0003 a chunk, 13 % of the cost, better in 5 of 6 chunks, and picks no more of the
base's tokens. In the dense model of Run 2 it recovered three quarters. The simulated and shipping per-256 scores agree,
so the simulation is fair.

Implication: not worth new kernels for about a dozen types, each with one-token, four-token and tiled forms. Most of the
cost is in rounding to int8 at all, and why experts are more sensitive to that is not known. One model and one type.

## Run 6 - 2026-12-26

Question: can the ARM kernels take a scale per 32 for all five K-quants, without slowing prompts or decode?

Change: Q4_K, Q5_K and Q6_K keep their packed tiles of 8 output rows, with new kernels for i8mm and for dotprod alone,
now at any row count. Q2_K, Q3_K and output counts 8 does not divide read the weight's own blocks.

Command: KLD as Run 2, on an Apple M5 (4 performance and 6 efficiency cores; dotprod and i8mm) with unsloth's
Qwen3-0.6B Q4_K_M and a base written on the same machine. Model speed from `inference bench --cpu` (512-token prompt,
128 tokens decoded), four runs a side, alternating. Matmuls: medians of 2 to 4 runs a side, alternating, on 10 threads
unless noted. A scratch build hid i8mm for the dotprod rows.

```
                            before           after            INFERENCE_CPU_EXACT=1
Q4_K_M prompt KLD           0.07019          0.06372          0.06209
Q4_K_M decode KLD           0.06934          0.06311
Q4_K_M prompt same top      85.55 %          86.92 %          87.04 %
Q4_K_M decode same top      86.12 %          86.82 %
Q4_K_M prompt               212-227 T/s      394-408 T/s
Q4_K_M decode               109-112 T/s      107-117 T/s

2048x8192 matmul
Q4_K x512, i8mm             61.4 ms          29.6 ms
Q4_K x512, dotprod          48.2 ms          35.9 ms
Q5_K x512, i8mm             71.2 ms          37.8 ms
Q5_K x512, dotprod          45.9 ms          42.4 ms
Q6_K x512, i8mm             40.5 ms          35.8 ms
Q6_K x512, dotprod          44.8 ms          42.4 ms
Q3_K x64                    21.6 ms          13.8 ms
Q2_K x64                    11.8 ms          10.7 ms
Q4_K x1                     107 us           107 us
Q5_K x1                     168 us           154 us
Q6_K x1                     228 us           173 us
Q3_K x1                     347 us           230 us
Q2_K x1                     184 us           174 us

1024x1024 matmul, one row, one thread
Q4_K                        14.1 us          14.0 us
Q5_K                        26.1 us          23.0 us
Q6_K                        32.7 us          23.3 us
Q3_K                        56.0 us          37.5 us
Q2_K                        32.3 us          28.1 us
```

Finding: four fifths of the prompt's rounding cost is gone (0.0081 to 0.0016 over the exact path), better in all 20
chunks at the prompt and in decode. One-row Q4_K is level and every other shape is faster. Its first version was 5 %
slower on one thread: correcting for the mins in floats took too many operations a superblock. The activations' sums now
come scaled to 22-bit integers, prepared once a row; 16 bits missed the test's 1e-5 bound.

Not covered: KLD of the other four types, which only `cpu_matmul_tests` checks here. The f16 matmul path and, as Run 5
decided, the expert kernels still take Q8_K.

# Quantization types allocated by measured sensitivity (#1013, item 1)

Goal: pick each tensor group's GGUF type from its measured KLD cost per byte saved, for a target size or KLD, instead
of by hand. The Qwen3.6-35B-A3B iGPU sweep (qwen36_35b_a3b_recipe_investigation Runs 16-17) found the groups' costs
add near-linearly, so a single-group sweep predicts combined recipes. Tool: `scripts/quant_sweep.py` (`sweep`, then
`allocate`); quantization with `inference quantize gguf` (ik_llama.cpp's search, #1008/#1011), KLD with the
perplexity example, so no llama.cpp tool is involved.

## Run 1 - 2026-11-18 21:30

Question: can the whole loop run on our tooling, on a small model of the 35B's architecture?

Setup: Qwen3.5-2B (hybrid GDN like Qwen3.6-35B-A3B, dense FFN, tied embeddings: `token_embd` is also the head, 509M
of its 1.9B weights) converted to a BF16 GGUF with llama.cpp's `convert_hf_to_gguf.py --no-mtp`. The perplexity
example gained `--kld-base-write` (a `llama-perplexity --kl-divergence-base` file written by our engine: the text
tokenized as llama-perplexity does, chunks of `--kld-ctx`, each chunk's second half recorded). WikiText-2 test, 40
chunks of 512, as the recipe runs.

Base written in 57 s. BF16 scored against its own base: KLD mean -0.00001, 100% same top token (the base's u16
encoding). All-Q8_0 (F32 `ssm_alpha/beta/conv1d`): 2,015,477,472 bytes, KLD 0.00150, 96.97% same top. One sweep
point costs ~48 s (3 s to quantize, 44 s to score).

Sweep: seven groups (`ffn_gate`+`ffn_up`, `ffn_down`, GDN `attn_qkv`, `attn_gate`, `ssm_out`, full attention
q/k/v/output, `token_embd`) each lowered alone from all-Q8_0 to Q6_K, Q5_K, Q4_K, IQ4_XS and Q3_K, no imatrix.

## Run 2 - 2026-11-18 22:10

Sweep results (bytes saved from all-Q8_0 at 2,015,477,472 B, KLD 0.00150; no imatrix):

```
group          Q6_K              Q5_K              Q4_K              IQ4_XS            Q3_K
ffn_gate_up    146 MB  0.00228   227 MB  0.00540   302 MB  0.01472   321 MB  0.01604   382 MB  0.06175
ffn_down        73 MB  0.00200   113 MB  0.00445   151 MB  0.01139   160 MB  0.01162   191 MB  0.04100
attn_qkv        55 MB  0.00182    85 MB  0.00273   113 MB  0.00747   120 MB  0.00696   143 MB  0.02441
attn_gate       18 MB  0.00161    28 MB  0.00210    38 MB  0.00335    40 MB  0.00354    48 MB  0.01111
ssm_out         18 MB  0.00218    28 MB  0.00529    38 MB  0.01482    40 MB  0.01177    48 MB  0.05020
attention       21 MB  0.00197    33 MB  0.00380    44 MB  0.00926    47 MB  0.00968    56 MB  0.03585
token_embd     123 MB  0.00233   191 MB  0.00398   254 MB  0.01235   270 MB  0.01420   322 MB  0.04747
```

Per byte, `ssm_out` is the dearest group and `attn_gate` the cheapest; Q3_K is a cliff in every group; IQ4_XS
beats Q4_K on the GDN projections and `ssm_out` while costing more on the FFN and the (tied) embeddings.

Allocation against uniform recipes at the same size (`allocate`'s exhaustive search, then `measure`, four models
scored at once):

```
recipe              bytes           KLD measured  predicted   99%     same top
uniform Q5_K        1,310,441,184   0.01831       0.01875     0.1049  92.43%
allocated (Q5_K)    1,308,671,712   0.01665       0.01708     0.0883  92.86%
uniform Q4_K        1,075,429,088   0.06880       0.06436     0.4000  85.58%
allocated (Q4_K)    1,073,397,472   0.05089       0.04728     0.2675  87.92%
uniform IQ4_XS      1,016,676,064   0.06458       0.06481     0.3624  86.93%
```

Allocated picks at the Q4_K size: IQ4_XS for `ffn_gate`/`ffn_up`, `attn_qkv`, `attn_gate` and `token_embd`, Q4_K for
`ffn_down`, Q6_K for `ssm_out` and the full attention. At the IQ4_XS size the best mix was all IQ4_XS (anything
smaller per group reaches Q3_K).

Findings: at the same size the allocation cuts KLD 26% at ~4.4 bits (p99 0.27 against 0.40, top token +2.3 points)
and 9% at ~5.4 bits. The sum of single-group deltas predicts within 2-8%; at the 4-bit points the measured KLD runs
~7% above the sum (the errors compound slightly). Five recipes scored in 4.5 min with `--jobs 4`: the scoring is CPU
bound (~400 CPU-s a point: the logits come back to the host and every row walks the 248K vocabulary), so jobs
mostly share the cores; moving the KLD onto the GPU beside the logits would be the next speedup.

Next: the 35B (an imatrix, its BF16 again, ~10 min a point), then Hessian error feedback (#1013 item 2).

## Run 3 - 2026-11-19 08:10

Question: does scoring on the GPU, beside the logits, take the scoring off the CPU?

Change: `PromptLogitsRequest::reference` (llama-perplexity's base encoding: per-row scale and floor, u16 codes) makes
the engine score `KL(reference || model)`, the top-token match and the reference log-prob of the next token where the
logits were computed, 64 rows at a time; only the codes go up and three numbers a row come back. The perplexity
example sends each chunk's base records that way.

Findings along the way:

- The first try ran at 3.2 s a chunk (CPU scoring: 0.8 s): raw logits move to the host per forward (step.rs
  `scatter`), so the tensor ops ran on the CPU. A request flag (`raw_logits_on_device`) keeps them on the device.
- With them kept, chunk 2 on read garbage (PPL 2512): the API thread read them on another stream before the step's
  kernels finished. The step now synchronizes before handing device logits over.
- Same top-1 85.49% against the CPU's 85.58%: a device argmax may take any tie, llama-perplexity the first index
  (bf16 logits tie at the top often enough). `first_max` picks the first.

Result (uniform Q4_K, 40 chunks): PPL 12.2411, KLD mean 0.06880, median 0.04845, p99 0.40003, same top 85.58%, equal
to the CPU scorer; the divergence takes ~30 ms a chunk, a whole scoring run 7.4 s (33 s before, 4.9 CPU-s against
57). The five Run 2 recipes re-measured equal to Run 2.

But the five recipes still take 178-220 s: quantizing now dominates (~44 s a k-quant recipe at ~7 cores, the dev
build's debug assertions on). Points run whole on each worker (quantize then score): jobs 1 220 s, 2 190 s, 3 178 s
(2,275 CPU-s: the quantizers contend). Next: reuse tensors across points (the base and each group/type quantized
once, a point's file assembled by copying), and a quantizer built without debug assertions.

## Run 4 - 2026-11-19 08:50

Question: with scoring off the CPU, can a sweep point stop re-quantizing the whole model?

Change: `inference quantize gguf --reuse <earlier.gguf>` (repeatable) copies a tensor an earlier output from the same
source, imatrix and quantizer holds at its planned type instead of quantizing it again (a requantize test pins that a
reusing run writes the identical file). `quant_sweep.py sweep` quantizes and scores the base once, keeps it while the
points run, and every point reuses it, so a point quantizes only its group; `measure` takes `--reuse` too.

Command: `sweep` over two of the seven groups (`ffn_gate_up`, `ssm_out`, five types each) with `--jobs 2`.

Result: base and 10 points in 103.5 s (594 CPU-s), ~9.4 s a point against ~48 s in Run 1; every KLD, p99 and top
equal to Run 2's. The full seven-group sweep is now ~6 min instead of ~29. The remaining time is the group's own
quantization (the FFN at ~5 bits is the largest) and the 7 s score.

## Run 5 - 2026-11-19 10:30

Question: the Qwen3.6-35B-A3B sweep on our tooling, and does allocation beat the hand recipe R1 there?

Setup: BF16 GGUF reconverted from the safetensors (71.1 GB), Unsloth imatrix, base = R0 (IQ4_XS experts, F32 router /
GDN small tensors, Q8_0 the rest; 20,273,121,216 B, KLD 0.01825). Nine groups, each point an overlay (#1017) of its
group scored over the base (27 s a point). The two IQ4_KSS expert points failed: `quantize gguf` could not write the
type (fixed since, ik parity investigation Run 5). The experts-down IQ4_KS point failed to score once (a test build
replaced the example binary mid-run) and was rerun.

Bytes saved (negative: added) and KLD added against the base:

```
group         Q6_K              Q5_K              Q4_K              IQ4_XS            other
exps_gate_up                                                                          IQ4_KS -43 MB -0.00108, IQ3_KS +2902 MB +0.01604
exps_down                                                                             IQ4_KS -86 MB -0.00028, IQ3_KS +1419 MB +0.01067
shexp          +31 MB +0.00023   +48 MB +0.00075   +64 MB +0.00176   +69 MB +0.00219
attn_qkv      +122 MB +0.00003  +189 MB +0.00070  +252 MB +0.00203  +267 MB +0.00359
attn_gate      +61 MB -0.00022   +94 MB +0.00046  +126 MB +0.00176  +134 MB +0.00108
ssm_out        +61 MB -0.00014   +94 MB +0.00073  +126 MB +0.00288  +134 MB +0.00285
attention      +73 MB +0.00028  +112 MB +0.00116  +150 MB +0.00416  +159 MB +0.00349
token_embd    +123 MB +0.00029                    +254 MB +0.00048
output        +123 MB +0.00027  +191 MB +0.00145  +254 MB +0.00568
```

Readings: IQ4_KS experts beat IQ4_XS for 43 / 86 MB more (gate/up -0.0011 KLD, the largest single gain); token
embeddings at Q4_K are nearly free (+0.0005 for 254 MB); the untied output head is not (+0.0057 at Q4_K, top-1 -1.7
points); Q6_K on `attn_gate` / `ssm_out` scoring below the Q8_0 base is within noise (~0.0003 here).

Allocated picks (`allocate`): at the base's size IQ4_KS experts + Q6_K `attn_qkv`/`attn_gate`/`ssm_out` (predicted
20.16 GB, KLD 0.0166); at 19.5 GB IQ4_KS gate/up, Q5_K `attn_qkv`/`attn_gate`, Q6_K the rest, Q4_K embeddings
(predicted 0.0195; R1, hand-made at the same size, measured 0.0194 with ik's tool); at 18.5 GB IQ3_KS experts-down
(predicted 0.0280). Their measurement was stopped: each needed ~14 min of CPU expert quantizing, which Run 6 removes.

## Run 6 - 2026-11-19 12:00

Question: where does a sweep point's time go now, and can the quantizing leave the CPU?

CPU: the quantizer ran on rayon's global pool (8 physical cores). Four layers of gate/up experts at IQ4_KS with the
imatrix: 8 threads 79.7 s, 16 (SMT) 63.5 s, identical bytes. `quantize gguf` now runs in the logical-CPU pool. Batching
experts per CPU call gained nothing (852 s against ~780 s for a whole group): the search was already compute-bound.

GPU (`kernels/cuda/gguf_quantize`, IQ4_KS first): the CPU port's every product, sum and fused multiply-add as an
explicit rounding intrinsic, so nvcc contracts nothing. First version (a thread per block, a thread per row): 9.6 s for
the four layers, kernels 6.2 s of it (the row pass serial over 2,048 values per row, 512 threads a launch). Then: a
warp per block for the search (the CPU's eight interleaved partial sums chained lane j - 8 to lane j by shuffles), a
weights pass, the row pass split (row scale, per-block indices and refit terms, a serial add of the terms per row);
experts batched ~1 GiB a call with a per-expert imatrix; the codebook tables in shared memory (constant memory
serialized the lanes' differing indices); bf16 uploaded and widened on the GPU.

```
four layers of gate/up experts, IQ4_KS, imatrix   wall
CPU, 16 threads                                   58-62 s
GPU, per expert, first kernels                    9.6 s
GPU, chunked + split kernels                      8.2 s (kernels 3.5 s, search 2.8 s)
GPU, tables in shared memory                      7.8 s
GPU, bf16 widened on the GPU                      4.6 s   (a Q8_0 run of the same tensors, mostly I/O: 3.2 s)
```

Every version wrote the CPU's bytes: GPU tests compare f32, multi-expert and bf16 inputs against `iq_quantize`, and the
four-layer outputs `cmp` equal. A whole expert group drops from ~13 min to ~45 s; `--cpu` keeps the CPU path.

Next: the same for IQ4_XS, IQ4_KSS, IQ3_KS and the K-quants the sweeps use, then rerun Run 5's measurements.

## Run 7 - 2026-11-19 13:10

Question: the other types the sweeps quantize on expert tensors (IQ4_KSS, IQ4_XS, IQ3_KS) on the GPU, byte-exact.

Shared parts moved to `gguf_quantize/iq4k_common.cuh` (tables, rounding, f16 bits, weights, row scale). Per type:

- IQ4_KSS: a thread per block for the search (one serial fit chain per try, the parity pruning inside it); the row
  refit is a fused chain across the row, so the block pass stores each value's level and a row pass chains them in the
  CPU's order. Matched the CPU on the first run.
- IQ4_XS: no row scale; a thread per block for weights (raw imatrix, sigma2 summed per lane), the search from both
  codebook ends and the step-by-step refinement; a thread per super-block for the f16 scale and indices. First run:
  1,001 bytes differing, all in the f16 scales' low byte (CPU 0x02af, GPU 0x0200): the library builds with
  `--use_fast_math`, whose flush-to-zero makes `__float2half_rn` drop subnormal f16 results. A bit-level conversion
  (the `half` crate's) fixed it; IQ3_KS's f16 row scale uses it too.
- IQ3_KS: a warp per block as IQ4_KS (8-value codebooks), the row's f16 scale, a thread per super-block for the packed
  bits (its eight blocks share bytes) and levels, the row refit chained per row. Matched on the first run.

```
four layers of gate/up experts, imatrix   CPU (16 threads)   GPU     identical
IQ4_KS                                    58 s               4.6 s   yes
IQ4_KSS                                   188 s              13.1 s  yes
IQ4_XS                                    61 s               3.4 s   yes
IQ3_KS                                    44 s               5.9 s   yes
```

GPU tests compare all four with the CPU ports on f32 rows (plain and imatrix, three shapes, a zeroed block and row),
per-expert imatrix slices and bf16 rows. K-quants stay on the CPU: the sweeps use them only on the small non-expert
groups.

## Run 8 - 2026-11-19 13:45

Question: Run 5's stopped measurements, now that the experts quantize on the GPU; does allocation beat R1?

The two IQ4_KSS expert points and the allocated recipes as overlays over the base (six points in 13.4 min with GPU
quantizing; two more in 5.6 min):

```
point                                   bytes            KLD predicted  KLD measured  p99     same top
base (R0)                               20,273,121,216                  0.01825       0.1835  94.38%
exps_gate_up IQ4_KSS                    19,628,246,976                  0.02023       0.2026  93.83%
exps_down IQ4_KSS                       20,015,171,520                  0.01962       0.1942  94.27%
allocated at the base's size            20,158,302,144   0.01656        0.01686       0.1816  94.61%
R1 (hand-made, as an overlay)           19,968,231,360                  0.01995       0.2086  94.15%
allocated at R1's size                  19,904,022,464   0.01704        0.01829       0.1968  94.42%
allocated at 19.5 GB                    19,490,736,064   0.01945        0.02006       0.2160  93.71%
allocated at 19.5 GB, IQ4_KSS down      19,436,922,816   0.01896        0.02019       0.2023  94.03%
allocated at 18.5 GB (IQ3_KS down)      18,399,315,904   0.02799        0.02947       0.3178  92.78%
```

(R1's size differs from its 19.50 GB file of Run 17: this base keeps the MTP layer's experts at IQ4_XS.)

Findings: at R1's size the allocation measures 8% lower KLD (0.0183 against 0.0200), with a lower p99 and a higher
top-1 match. Predictions ran 2-5% under the measurement for the first four recipes and 6-7% for the two with Q4_K
embeddings: Q4_K `token_embd` cost +0.0005 alone but +0.0014 on top of the 20.27 GB recipe (compounding, or partly
noise at ~0.0003). IQ4_KSS gate/up was the cheapest single saving per byte (+0.0020 for 645 MB), but IQ4_KSS down
inside the 19.5 GB recipe measured no better than without it. A pick should be measured before it is trusted; with
GPU quantizing that is ~1-3 min a recipe.

## Run 9 - 2026-11-19 14:30

Question (#1013 item 2): does GPTQ-style error feedback, kept inside the GGUF formats, lower KLD?

Method: full input Hessians (`X^T X / n`) of every text linear of Qwen3.5-2B, collected with forward hooks in a
transformers prototype (scratch `collect_hessians.py`, 128 chunks of 512 tokens, keyed by llama.cpp's GGUF names;
the 35B's V-head reorder of `ssm_out`'s input columns applied when key and value heads differ). `quantize gguf
--hessians` then quantizes a matrix a block of columns at a time with the type's own byte-exact quantizer (the
Hessian's diagonal as its importances) and carries each block's error onto the columns not yet quantized:
`W_rest -= E U_bb^-1 U_b,rest`, `U` the inverse Hessian's upper Cholesky factor (cuSOLVER). `--hessian-weights-only`
keeps the diagonal weighting without the feedback, the baseline. Only types whose blocks carry their own scales for
now (the K-quants, Q4_0-Q8_0, IQ4_NL, IQ4_XS); about a minute for the 2B.

First run, WikiText-train calibration, scored on WikiText test (same domain), then on the repo's docs (another):

```
2B, uniform type      none              Hessian weights   GPTQ (damp 0.01)
Q4_K   wiki / docs    0.0688 / 0.0598   0.0414 / 0.0405   0.0298 / 0.0443
IQ4_XS wiki / docs    0.0646 / 0.0593   0.0505 / 0.0442   0.0317 / 0.0462
```

The feedback fit the calibration's domain (-28% / -37%) and lost on the other (+9% / +5%): GPTQ's calibration
overfitting. Held-out sets for the next grid: WikiText test, the docs' even-numbered files (docs B), and 400 Rust
sources from the repo (never calibrated on); a second calibration mixes WikiText train with the docs' odd files in
4 KB pieces. Q4_K:

```
calibration, method          wiki     docs B   rust
none                         0.06880  0.05461  0.04984
wiki, Hessian weights        0.04143  0.03819  0.03349
wiki, GPTQ damp 0.01         0.02975  0.04371  0.04214
wiki, GPTQ damp 0.1          0.03036  0.03835  0.03667
wiki, GPTQ damp 1.0          0.03173  0.03618  0.03237
mixed, Hessian weights       0.04234  0.03596  0.03080
mixed, GPTQ damp 0.01        0.03346  0.02269  0.02226
mixed, GPTQ damp 0.1         0.03209  0.02319  0.02208
```

Findings: with a varied calibration the feedback lowers KLD 24-37% against the same Hessians used as weights only, on
every held-out set, Rust included; damping trades in-domain gain for robustness when the calibration is narrow (1.0
on WikiText alone still beat the weights everywhere). `--gptq-damp` defaults to 0.1.

Next: Hessian collection in the engine (the EXL3 writer's per-linear Hessians) rather than transformers; the row-scale
types (IQ4_KS, IQ4_KSS, IQ3_KS: the row scale has to be fixed before the first block); MoE experts, whose per-expert
gate/up Hessians would not fit on disk for the 35B (16 MB each, 10,240 of them), so the feedback would run as the
engine collects, layer by layer, as the EXL3 writer does.

## Run 10 - 2026-11-19 15:20

Question: GPTQ feedback for the row-scaled types (IQ4_KS, IQ4_KSS, IQ3_KS), whose row scale the CPU quantizers fix
from all of a row's block scales before encoding any block.

Change: each split into a block search and a block encoder, the row functions rebuilt from them (ik parity script 0
bytes for all three; IQ3_KS now pinned in `the_ik_quantizer_writes_ik_llamas_bytes` too). GPTQ takes a row's scale
from an ordinary first pass, then per 256 columns searches each block's scale on the columns as fed forward, encodes
against the fixed row scale (decoding to `d * level`), carries the error on, and refits the row scale at the end.

Qwen3.5-2B, every matrix at the type, mixed calibration (Run 9's), KLD:

```
type, method                 wiki     docs B   rust
IQ4_KS none                  0.06277  0.05663  0.04521
IQ4_KS Hessian weights       0.04354  0.03499  0.02997
IQ4_KS GPTQ                  0.03170  0.02208  0.01987
IQ3_KS none                  0.32068  0.27427  0.26983
IQ3_KS Hessian weights       0.20556  0.15577  0.14163
IQ3_KS GPTQ                  0.15954  0.09677  0.09432
```

-27 to -37% (IQ4_KS) and -22 to -38% (IQ3_KS) against the same Hessians as weights only. The row-scaled path runs on
the CPU a super-block at a time (~90 s for the 2B).

Next: Hessians from the engine instead of transformers (the safetensors loader's linears already collect them, the
EXL3 writer's path), keyed by GGUF name through `gguf_tensor_names`; for MoE, one pooled Hessian per layer for the
gate/up experts (they share the layer input; ~16 MB a layer instead of 4 GB) and per-expert ones for down (1 MB each).

## Run 11 - 2026-11-19 15:45

Question: Hessians from the engine instead of the transformers prototype, in a form the 35B's experts fit.

Change: `inference quantize hessians -m <checkpoint> --calibration-file <text> -o <dir>` loads the checkpoint's text
model on the host (a multimodal one's alone, as an EXL3 write does) and streams it through the GPU a layer at a time
(the EXL3 writer's loop): each layer's Hessians over the calibration states, written as `<linear>.safetensors`
(`hin`, exllamav3's layout), q/k/v and gate/up sharing one; the head's over the final normed states. Stacked gate/up
experts read the layer's shared input, so they take the shared expert's Hessian (their pooled second moment); other
stacks write one per expert (a 35B down expert's is 1 MB). `quantize gguf --hessians <dir>` binds each file to the
tensor its weight loads from (`<stack>.<e>.<proj>` to expert e, `lm_head` to the output or, tied, `token_embd`), the
GDN output projection's Hessian reordered as the converter orders its V heads; GPTQ runs per expert for stacks.

Qwen3.5-2B, the mixed calibration's first ~65K tokens: 151 Hessians in 30 s (5.4 GB). GPTQ, KLD:

```
type, Hessians                 wiki     docs B   rust
Q4_K, prototype (Run 9)        0.03209  0.02319  0.02208
Q4_K, engine                   0.02749  0.01941  0.01859
IQ4_KS, prototype (Run 10)     0.03170  0.02208  0.01987
IQ4_KS, engine                 0.02597  0.01755  0.01724
```

The engine's do better mainly because they include the head's: the tied `token_embd` now gets the feedback too.
Against no calibration at all (Q4_K 0.0688 / 0.0546 / 0.0498) that is -60 / -64 / -63%.

## Run 12 - 2026-11-19 18:40

Question: GPTQ on Qwen3.6-35B-A3B with the engine's Hessians.

`quantize hessians` over the same ~65K mixed tokens, the model streamed from the host (67 GB of BF16): 40 layers in
49 min (~60 s a layer; ~10 min of loading before), 10,571 files, 17 GB (dense Hessians, a pooled one for each gate/up
expert stack from the shared expert, 256 per-expert down ones a layer). `quantize gguf --hessians` bound 371 of them.

The allocated recipe at R1's size (Run 8: IQ4_KS experts, Q6_K `attn_qkv`/`attn_gate`/`ssm_out`, Q4_K `token_embd`,
Q8_0 the rest), WikiText KLD:

```
calibration, method                        KLD      p99     same top
Unsloth imatrix, no feedback (Run 8)       0.01829  0.1968  94.42%
our Hessians' diagonals, no feedback       0.01718  0.1785  94.22%
our Hessians, GPTQ                         0.01672  0.1666  94.61%
```

The feedback gives 2.7% here against 24-37% on the 2B; the calibration alone 6% over Unsloth's imatrix. Suspects:
the gate/up experts take the pooled (all-token) Hessian rather than their own routed rows', and each down expert's
Hessian comes from ~2K rows (65K tokens x 8 of 256 experts).

Two false starts on the way: the first run left 169 tensors BF16 (the run script's `while read` dropped the rules
file's unterminated last line, `\.weight$=q8_0`); and the first GPTQ took 66 s a layer at 7.5 of 16 threads and 3%
GPU, the experts one at a time. Experts sharing a Hessian are rows of one matrix to GPTQ, so a stack now goes in one
pass, and experts with their own Hessians run side by side: 37 min for the recipe.

## Run 13 - 2026-11-19 19:25

GPTQ's row-scaled loop on the GPU (each row's scale from the type's kernels, then per super-block the block search,
the encoding against that scale with its levels, the row's fit sums continued in the CPU's order; the error and its
carry already ran there). A GPU test checks the bytes equal the CPU loop's for IQ4_KS, IQ4_KSS and IQ3_KS.

The 35B recipe: 252 s against 2,219 s (8.8x), KLD 0.01672 / p99 0.1666 / 94.61%, the same file's.

## Run 14 - 2026-11-20 01:00

Where a 35B Hessian dump's 64 s a layer goes (the 4x calibration run, `quantize hessians` from the safetensors on an
external USB drive): the drive reads at 71 MB/s at 100% utilization, ~1.7 GB a layer; the process at one core, the GPU
idle between bursts, `memmove` high in the profile. The host load also built every layer (126 GB) though the
streamed collector rebuilds each on the GPU, the states crossed to the host and back for each layer, and each layer
ran twice (collect, then propagate).

Changes: the states stay on the GPU when they fit (4 GiB; the 35B's 4x set is ~1.1 GB); one pass a layer collects and
propagates (the layer as loaded, so nothing is lost); a Hessian dump skips the host layer build as an EXL3 write does;
and `quantize hessians -m <file>.gguf` collects from a full-precision GGUF through its native bindings, read-ahead
ranges from the GGUF's tensor table, so the BF16 GGUF on NVMe serves and the safetensors are not needed.

2B check, Q4_K GPTQ scored on WikiText: Hessians from the GGUF 0.02731, from the safetensors 0.02749 (the Hessians
differ by 0.04% median, 0.2% worst, down projections: bf16 rounding of the GGUF's stored norms). The states-on-GPU,
one-pass change alone gave bit-identical Hessians on the 2B.

35B 4x collection from the GGUF: 419 s total, 10-13 s a layer (was 61-67 s), peak RSS 71 GB.

## Run 15 - 2026-11-20 01:30

Experiment A: the alloc-r1size recipe (Run 12) with GPTQ from Hessians over 4x the calibration tokens (1,080,000
characters of the WikiText + docs mix), gate/up still pooled.

```
Hessians                 KLD mean   p99     same top-1
1x (Run 12/13)           0.01672    0.1666  94.61%
4x                       0.01680    0.1738  94.33%
```

No gain: the token count was not what held the 35B back (down experts' ~2K rows each included). That leaves the
pooled gate/up Hessians as the suspect; experiment B collects each expert's own.

## Run 16 - 2026-11-20 02:40

Experiment B: each gate/up expert's own routed Hessian (`INFERENCE_PER_EXPERT_HESSIANS`, collected from the GGUF over
the 4x tokens; up binds to the gate's files, one input). First stored in bf16 to halve the 168 GB: 255 of layer 0's
256 experts then failed to factor ("the damped Hessian is not positive definite"), min eigenvalue of H + 0.1 mean
diag -0.04 to -0.18 (mean diag ~0.3). Each expert sees a few thousand rows of 2048 inputs, so its Hessian is near
singular and bf16's rounding outweighs the damping. Stored instead as f32 packed upper triangles (`hin_upper`): exact,
96 GB with the down experts, collected in 12 min (17-19 s a layer).

```
Hessians                        KLD mean   p99     same top-1
pooled gate/up, 1x (Run 13)     0.01672    0.1666  94.61%
pooled gate/up, 4x (Run 15)     0.01680    0.1738  94.33%
per-expert gate/up, 4x          0.01699    0.1784  94.54%
```

No gain either: an expert's own few thousand rows fit GPTQ no better than the pooled second moment. Neither suspect
from Run 12 explains the 35B's small feedback gain.

The quantize took 991 s (pooled: ~230 s) with 8 s between GPU bursts: a CPU triangular inverse per 256-column block
per expert (column-strided, 45% of samples), then the 256 Hessian files of a stack read and unpacked one at a time
(64%). Row-wise back substitution for the inverse, the files loaded in parallel and the triangle mirrored in 64x64
tiles: 470 s, KLD 0.01699 unchanged.

## Run 17 - 2026-11-20 03:30

Why GPTQ's feedback moves the 35B so little (Run 12: diag-only 0.01718, GPTQ 0.01672, -2.7%; the 2B -27% to -34%).
`INFERENCE_GPTQ_REPORT=1` logs each GPTQ tensor's output error over the calibration inputs, `tr(dW H dW^T) /
tr(W H W^T)`, summed over experts, and the Hessians' off-diagonal share of their Frobenius norm. Both modes of each
model quantized with it (the 2B from its GGUF Hessians, the 35B recipe from the pooled 4x ones); medians per kind:

```
2B, Q4_K / IQ4_KS        gptq/diag err   diag rel_err   offdiag
attn_* / attn_qkv/gate   0.52-0.56       7e-4 - 3e-3    0.80
attn_output              0.35            8.8e-3         0.98
ffn_gate / ffn_up        0.55            1.4e-3 / 4e-3  0.81
ffn_down                 0.49            4.4e-3         0.93
ssm_out                  0.59-0.60       4.7e-3         0.91

35B recipe
attn_* (Q8_0)            0.27-0.35       4e-6 - 7e-5    0.78-0.96
attn_qkv / gate (Q6_K)   0.58 / 0.63     8e-5 / 2e-5    0.80
ssm_out (Q6_K)           0.61            2.6e-4         0.92
shexp (Q8_0)             0.61-0.67       1e-5 - 3e-5    0.35-0.96
ffn_gate/up_exps (IQ4_KS) 0.72           3.0e-3/4.8e-3  0.96
ffn_down_exps (IQ4_KS)   0.86            4.6e-3         0.75
```

The error sits in the routed experts (rel_err 3-5e-3 against <= 2.6e-4 for everything else), and there GPTQ cuts it
by 28% (gate/up) and 14% (down), against ~45-50% on every 2B tensor. Damping is not the cause: the 35B's expert input
Hessians are flatter, not heavier-tailed (layer 20: mean/median diagonal 1.21 vs the 2B's 1.95, max/mean 47 vs 250,
0.29% of eigenvalues below the 0.1 mean-diagonal damping vs 12.4%); a near-isotropic input leaves the feedback little
correlation to trade error along. Down experts' inputs are flatter still (expert 0: max/mean 10.9, none below).

And the cut that is there barely reaches KLD: a 14-28% lower error on the tensors carrying nearly all of it gave
-2.7% KLD, where the 2B's ~50% gave ~30%. Measured in-sample (the calibration's own Hessians), so the next check is
the same error over Hessians of the evaluation text: if the cut holds out of sample, the loss is between layer error
and KLD (propagation, routing among 256 experts) and sequential GPTQ / router agreement come next; if it vanishes,
the feedback is fitting the calibration and is done for this model's experts.

## Run 18 - 2026-11-20 03:15

Out of sample: Run 17's two 35B files (same bytes, checked) with the report measured over Hessians of the KLD's own
text (`INFERENCE_GPTQ_REPORT_HESSIANS`, the head of wiki.test.raw, ~21K tokens, collected in 109 s):

```
gptq/diag err            in sample (calibration)   out of sample (eval text)
ffn_gate/up_exps         0.72                      0.78
ffn_down_exps            0.86                      0.99
shexp                    0.61-0.67                 0.65-0.67
attn_* / attn_qkv/gate   0.27-0.63                 0.29-0.67
ssm_out                  0.61                      0.64
output                   0.36                      0.42
```

Two findings. The down experts' cut vanishes out of sample: each has its own Hessian over a few thousand routed rows
(133K tokens x 8 / 256 ~ 4K, for 512 inputs), and the feedback fits those rows' noise. The same reason per-expert
gate/up Hessians (Run 16) did worse than pooled ones. Every pooled or dense Hessian (gate/up from the shared input,
shexp, attention, ssm_out) keeps most of its cut: gate/up 22% out of sample.

That 22% still reaches KLD weakly. Rough share: gate/up IQ4_KS -> IQ3_KS (about 4x the error) added 0.0171 KLD in the
sweep, so their part at IQ4_KS is ~0.0057 and a 22% cut predicts ~-0.0013; the whole recipe moved -0.0005. So some
loss between layer error and output remains (propagation through 40 layers, routing), on top of the down experts'
feedback being noise.

Next: the down experts' Hessians shrunk toward their stack's mean (more effective rows), or their feedback off; then
sequential GPTQ (each layer's Hessians collected with the layers before it quantized) for the propagation gap.

## Run 19 - 2026-11-20 04:30

GPTQ quantize speed, the 35B recipe with the pooled 4x Hessians (a pass of ~214 s). Per kind: the expert stacks 156 s
(gate/up 1.1-1.4 s each, down 1.1 s), Q6_K attn_qkv/attn_gate/ssm_out 38 s, the head and embedding 11 s. Timers in a
stack: the IQ4_KS fixed-scale encode 0.80 s (8 launches over 131K rows), the carry 15 ms, reading and widening the
BF16 0.18 s. ncu on `iq4_ks_search`: L1/TEX 99.7%, DRAM 1.5%, issue slots 38%: bound by its shuffles (a warp per
32-value block, four chained sums of ~11 shuffles per scale try, 31 tries).

Changes, each checked byte for byte (the full recipe's file identical to the one before, `cmp`; the GPU-vs-CPU and
batched-vs-alone tests):
- `iq4_ks_search`: eight lanes per block, lane k running the CPU's partial sum k over values k, k + 8, ... in
  registers, the eight added in `hsum_float_8`'s order by three xor shuffles (IEEE addition commutes, so the pairs
  are the same): 38 ms to 7.5 ms a call.
- `iq4_ks_blocks`: a thread per value pair instead of per block (coalesced).
- the super-block bytes copied into the output in parallel, not stripped byte by byte then scattered serially.
- `quantize_blocks` / `from_float_imatrix`: tasks sized to fill every thread (a GPTQ call encodes one block column,
  2 tasks of 1024 blocks on 16 threads for ssm_out).
- per-expert Hessians: the stack's experts in one batched GPU pass (per-expert importance through the kernels'
  rows-per-importance, the carry a batched matmul over stacked factors, up to 2 GiB a batch).
- `quantize gguf` turns off cudarc's per-buffer event tracking (one stream): 37,440 event creates and destroys, ~20 s
  of contended API time over four down stacks, half their setup.
- BF16 widening in parallel; the values copy before upload only when a column is dead.

```
                          before   after
whole recipe              214 s    127 s
ffn_gate/up_exps (41)     110 s    44 s
ffn_down_exps (41)        46 s     44 s
attn_qkv/gate, ssm_out    38 s     22 s
```

Left: a down stack reads 256 Hessian files (0.16 s) and its weights (0.19 s) before the GPU starts; prefetching the
next tensor during the current one's GPU pass would hide that (~25 s). The IQ4_KSS and IQ3_KS searches still use
the chained warp sums.

## Run 20 - 2026-11-20 04:25

First probe of the propagation gap (Run 18): GPTQ with each layer's Hessians collected from the activations of a
model whose earlier layers are already quantized ("true sequential" GPTQ's inputs), done cheaply as one round of a
fixed point: `quantize hessians` over the quantized GGUF itself (its earlier layers quantized with full-precision
Hessians, so one iteration of the sequential scheme), then the BF16 quantized again with those Hessians. Needed:
Hessian tracking on quantized GGUF layers (`GgufMatMul::begin_track_hessian`, input statistics on `GgufRawMatMul`,
the ik types' layer), and `weight_rank` reading a quantized layer's shape.

```
2B, Q4_K on the linears (embedding BF16)   wiki     docsB    rust
Hessians from the BF16 model               0.02233  0.01582  0.01596
from the quantized model                   0.02195  0.01637  0.01632

35B recipe (pooled 4x calibration)         KLD mean  p99     same top-1
Hessians from the BF16 model               0.01680   0.1738  94.33%
from the quantized model                   0.01710   0.1746  94.31%
```

No gain on either (the 2B mixed within ~3%, the 35B +1.8%). On the 35B the routed down experts' Hessians did not
collect from the quantized model (the fused GGUF expert path does not call the routed-stats hook), so they came from
the BF16 dump; their feedback is noise out of sample anyway (Run 18).

Sequential inputs alone fit `Q X_q` to `W X_q`, the drifted input times the original weight, which does not undo the
drift. The objective that does is the asymmetric one (GPTAQ): `min ||W X_fp - Q X_q||`, solved as GPTQ on the target
`W C H_q^-1` with `C = X_fp X_q^T`, which needs each linear's full-precision and quantized inputs side by side (both
models streamed together), and does not apply to routed experts whose rows route differently in the two models.

## Run 21 - 2026-11-20 04:50

Run 19's leftover: each GPTQ tensor's Hessians and source values loaded before its GPU pass (a down stack 0.16 s of
Hessian files and 0.19 s of weights). A second thread now reads the next GPTQ tensor's Hessians and values (its own
reader, widened to f32) while the GPU quantizes the current one, handed over a one-deep channel.

```
35B recipe, pooled 4x Hessians   before   after
whole                            127 s    106 s   (peak RSS 6.0 GB; same bytes, cmp)
ffn_down_exps (41)               44 s     36 s
ffn_gate/up_exps (82)            44 s     35 s
```

## Run 22 - 2026-11-20 05:15

Question (after a literature pass: GPTAQ is dense-only; MoEQuant, EAQuant, VSRAQ, GEMQ, ProQuant treat routing):
how much does the quantized 35B's routing drift from the BF16 model's?

`INFERENCE_ROUTE_DUMP=<file>` makes `moe_router_topk` append each call's expert ids and weights. Both models streamed
through `quantize hessians` over the evaluation text (the head of wiki.test.raw, ~21K tokens; BF16 GGUF 103 s, the
GPTQ recipe file 20 s), each on its own states, so the drift is end to end: every layer routes on the hidden state
its own quantized predecessors produced.

```
layer   top-8 Jaccard   same top-8 set   same top-1   BF16 route weight on dropped experts
0       0.930           69.6%            94.1%        0.022
10      0.925           68.2%            94.6%        0.025
15      0.883           54.2%            91.3%        0.047
20      0.841           43.0%            88.7%        0.062
25      0.804           33.7%            81.5%        0.084
30      0.807           35.7%            82.4%        0.087
35      0.832           40.8%            87.5%        0.072
39      0.875           52.2%            87.8%        0.052
all     0.865           50.7%            89.4%        0.055
```

Routing drift is large and grows with depth to layers 25-30: two tokens in three change at least one of their eight
experts there, one in five its top expert, though the flips are mostly low-weight experts (5.5% of the routing weight
on average). Whether it is a large share of the KLD needs the quantized model run with the BF16 routes forced.

Two false starts: the BF16 model in the perplexity example maps layers 13-39 to the host, where the first MoE layer
failed (`dtype mismatch in matmul, lhs: F32, rhs: BF16`: host layers run in f32 while an expert stack keeps its bf16,
fixed: the unquantized gather takes its input in the weight's dtype), and after the fix it ran ~3.5 min a chunk
(27 host layers) and stopped with an internal error two chunks in. The streamed collector does the same in 103 s.

## Run 23 - 2026-11-20 06:10

A streamed KLD scorer, `inference quantize kld -m <model> --kld-base <llama-perplexity base>`: the model streamed a
layer at a time through the GPU (as `quantize hessians`) over the base's own chunks, each chunk's second half scored
against the base's records by the engine's own divergence code (`LogitsReference`, `divergence`, now in
`inference_nn::logits_reference` with a base reader), f32 logits. The 35B's BF16 scores in 115 s, a quantized file in
~20 s; the engine could not run the BF16 35B (27 host layers, ~3.5 min a chunk, then an error).

Validated on a small MoE that fits the GPU in BF16 (OLMoE-1B-7B, 64 experts top-8; BF16 GGUF from llama.cpp's
converter, base from llama-perplexity, 40 x 512 of wiki.test):

```
KLD vs llama.cpp BF16 base     engine     streamed
OLMoE BF16                     0.00495    0.00495
OLMoE Q4_K                     0.10956    0.10957
Qwen3.5-2B Q4_K (our base)     0.02233    0.02205
35B GPTQ recipe                0.01680    0.01665
35B BF16                       -          0.00556
```

A false start found the cause of every streamed-vs-engine mismatch so far (Runs 20, 22 and the first forced-route
numbers): the streamed path put BOS at a chunk's first position for any model with a BOS token, where llama-perplexity
(and the engine's scoring) swaps it in only when encoding adds one. Qwen3.6 adds none, so the streamed 35B read a
different first token in every chunk: PPL 7.54 against 5.82, KLD 0.316 for its BF16. Found bottom-up: OLMoE's routes
differed already at layer 0, at position 0 entirely; a per-layer dump showed the layer-0 input (the embedding) off in
row 0 only. (`quantize hessians` still prepends the BOS to its calibration chunks; Runs 14-22's Hessians and route
dumps ran on BOS-prefixed chunks.)

Our BF16 35B is 0.00556 from llama.cpp's BF16: a third of the recipe's 0.0167 is between the two engines, not the
quantization.

Forced routing, measured right (`INFERENCE_ROUTE_DUMP` on the BF16 run, `INFERENCE_ROUTE_FORCE` on the quantized,
the same calls in the same order):

```
35B                     own routes   BF16 routes forced
GPTQ recipe             0.01665      0.01168
Q4_K experts            0.01767      0.01229
```

Above the 0.0056 floor, forcing the BF16 routes takes the recipe from 0.0111 to 0.0061: routing flips are ~45% of
the KLD the quantization adds. Routing agreement over these chunks: top-8 Jaccard 0.903, same top-8 set 60.7%, same
top-1 92.9% (layer 25: 0.871 / 51.2% / 91.2%), weight on dropped experts 3.5%. Router consistency is worth pursuing.

## Run 24 - 2026-11-20 07:40

Where the routing flips come from: each recipe group quantized alone (the rest BF16, the router and GDN small tensors
F32), scored with `quantize kld` against the llama.cpp BF16 base with its own routes and with our BF16's routes
forced. Excess over our BF16 (0.00556):

```
group (alone)              own routes   BF16 routes forced   routing share
exps gate/up (IQ4_KS)      0.00702      0.00393              44%
exps down (IQ4_KS)         0.00508      0.00259              49%
token_embd (Q4_K)          0.00213      0.00011              95%
ssm_out (Q6_K)             0.00204      0.00054              74%
attn_qkv (Q6_K)            0.00174      0.00023              87%
attn_gate (Q6_K)           0.00099      0.00005              95%
full attention (Q8_0)      0.00046      0.00008              83%
shexp (Q8_0)               0.00025      0.00006              76%
output (Q8_0)              0.00002      0.00002              -
```

Outside the routed experts nearly all of a group's harm is through the routing: an error in the residual stream
(the embedding, GDN, attention, the shared expert) costs little at its own outputs and much through the routes it
flips downstream. The routed experts' is half and half. So router consistency is the lever for every group; the
allocation sweep (Run 5) priced the non-expert groups by an effect that is mostly routing.

## Run 25 - 2026-11-20 08:00

GPTAQ on the 35B recipe, its statistics from the twin stream (Run 24's commit): the BF16 model over the 4x
calibration with the GPTQ recipe file as its twin, each dense input paired (`hin` the twin's Hessian, `dxx` the
cross moment), 462 s; the routed down experts' Hessians from the BF16 dump. The twin stream reproduces the two-pass
forced-route KLD exactly (0.01168), so the pairing is right; a GPU test pins GPTAQ below GPTQ on synthetic drift.

```
recipe, quantize kld vs llama.cpp BF16          KLD mean
GPTQ (BF16 Hessians)                            0.01665 / 0.01695 (BOS-free Hessians)
twin Hessians, no residual term (scale 0)       0.01674
GPTAQ, twin routed as BF16, scale 1 / 0.5 / .25 0.01873 / 0.01736 / 0.01728
GPTAQ, twin on its own routes, scale 1 / 0.5    0.01900 / 0.01747
```

A cheaper router-aware fix, the routers refit in closed form so that on the quantized model's inputs they give the
BF16 model's logits (`W' = W (C + H) H^-1` at the MoE input, patched into the F32 `ffn_gate_inp`; the shared-expert
gate too in the first try):

```
statistics           router + shexp gate   router only   router only, half
twin routed as BF16  0.01770               0.01758       -
twin own routes      -                     0.01785       0.01654
```

and routing agreement after the refit barely moves (top-8 Jaccard 0.9025 to 0.9039, same set 60.7% to 61.2%).

Every linear correction of the input drift loses (one within noise). The drift each layer sees is not a linear
function of its input that a weight or router change can undo: much of it is downstream of discrete routing flips,
and a least-squares fit to it reshapes the softmax weights more than it saves routes. One-shot GPTAQ also corrects for
the GPTQ file's drift rather than its own (the paper quantizes sequentially); a fused sequential build could still
differ, but the router refit, which has no such mismatch, does not help either. Next lever for routing: reducing
the drift itself, or a learned (gradient) router-consistency objective (EAQuant, VSRAQ), a larger build.

(Runs 32 to 35 take this up again: the solver here was not exact, and on a dense model the correction wins.)

## Run 26 - 2026-11-20 09:10

Question: how does the allocated GPTQ recipe compare with Unsloth's published quants of about its size, on one
scorer? ik's `llama-perplexity --kl-divergence` (WikiText, c512, 40 chunks, the BF16 base of every run here) on all
three; the recipe rebuilt from `hessians-4x-nobos` (the Run 12 rules, 104 s, 19,904,022,464 B).

```
file                         bytes            KLD                  p99     same top   PPL(Q)/PPL(base)
Unsloth UD-IQ4_NL_XL         19,500,506,080   0.02329 +/- 0.00063  0.2458  93.39%     1.0141
ours, allocated + GPTQ       19,904,022,464   0.01599 +/- 0.00041  0.1712  94.60%     1.0042
Unsloth UD-Q4_K_S            20,893,015,008   0.01604 +/- 0.00047  0.1739  94.28%     1.0037
```

Ours matches UD-Q4_K_S (KLD within error, lower p99, higher top-1 match) at 989 MB (4.7%) smaller, and is 31% under
UD-IQ4_NL_XL at 2% larger. llama-perplexity scores the recipe 0.01599 where our engine scored the same recipe 0.0167-0.0170:
the engine's BF16 floor against this base (0.0056, Run 23) shows up as about 0.001 on a quantized file.

Next: the drift-reduction allocation (bits where routing flips start) to widen the margin at a fixed size.

## Run 27 - 2026-11-20 09:40

Question: does a router fit with the published router-consistency objectives (EAC-MoE's TopK-MSE, VSRAQ's rank and
boundary-margin terms) recover the routing that Run 25's full least-squares refit did not?

`INFERENCE_STREAM_ROUTER_DUMP` (new, with a twin): each layer's MoE input in the BF16 model (`xf`) and the GPTQ
recipe twin on its own routes (`xq`), over the 1x calibration (65K tokens, 40 layers in 3 min, 21 GB). A scratch
fitter (PyTorch) fits each F32 router on 80% of the tokens to the BF16 logits `W x_fp` and reports top-8 Jaccard on
the other 20%:

```
method                                         held-out Jaccard (mean of 40 layers)   same set
none                                           0.9055                                 0.627
full least squares (Run 25's objective)        0.9081                                 0.638
per-row TopK-MSE (k 16), closed form, ridge    0.8802                                 0.558
TopK-MSE + rank + margin, Adam, 400 steps      0.9005                                 0.613
same, 2000 steps, weaker anchor                0.8823                                 0.553
```

The per-row fit lets an expert's logits rise freely on the tokens it should not take (train agreement falls at
layer 30); the gradient fits overfit (train up, held-out down). Why nothing fits, per layer:

```
layer  input drift  logit drift sd  BF16 top-8 margin p10/p50  tokens with a flip  drift R2 from x_q (train/held)
0      5.2%         0.032           0.008/0.054                20%                 0.896/0.882
1      5.8%         0.027           0.007/0.050                21%                 0.611/0.566
2      6.1%         0.034           0.008/0.051                23%                 0.465/0.405
5      6.8%         0.038           0.007/0.045                28%                 0.229/0.143
10     8.9%         0.053           0.008/0.055                30%                 0.122/0.040
20     14.4%        0.086           0.006/0.041                48%                 0.089/0.014
30     14.4%        0.093           0.007/0.046                40%                 0.113/0.024
39     12.2%        0.053           0.006/0.046                33%                 0.106/0.019
```

Past the first layers 1-4% of the router logits' drift is linearly predictable from the quantized input: it is
noise to any router, at a spread (0.05-0.09) the size of the median routing margin, so a third to a half of tokens
flip an expert. Layers 0-4 looked fixable (held-out Jaccard 0.945 -> 0.961 with full least squares), but refitting
only those scores worse with llama-perplexity (recipe 0.01599; layers 0-4 0.01629, layers 0-2 0.01618), and on
WikiText layer 0's agreement moves 0.9161 -> 0.9174 only (all layers 0.9037 -> 0.9054): the early drift is each
token's own embedding error, learned for the calibration's tokens (the random held-out split shares them).

Router-side fixes have nothing to work with on this model at this bit width; the published gains are at W4A4, 3 bits
and NVFP4, and VSRAQ's 4-bit hybrid (Nemotron-3-Nano) moved WikiText PPL 10.79 -> 10.70. The lever is the drift
itself. Next: Hessians weighting each expert row by its routing weight squared (how its error reaches the output).

## Run 28 - 2026-11-20 10:05

Question: do Hessians weighting each routed expert row by its routing weight (MoEQuant's affinity guidance; w^2 is
how a routed expert's error reaches the output) beat the unweighted ones? An env switch scaled each slot's row by
w^(p/2) before the routed Hessian; the 4x calibration again, the recipe quantized from each set, ik llama-perplexity:

```
down experts' Hessians     KLD      p99     same top
unweighted (recipe)        0.01599  0.1712  94.60%
weighted by w              0.01680  0.1807  -
weighted by w^2            0.01700  0.1904  94.61%
```

Both lose (only the down experts change: gate/up take the shared expert's Hessian). Weighting concentrates each
expert's ~2K rows onto its strongly routed few, and these statistics already overfit (Run 17). Switch removed.

## Run 29 - 2026-11-20 10:40

Question: priced inside the recipe rather than alone, which groups should move? Each group's type changed in the
GPTQ recipe (`--reuse` of the rest), ik llama-perplexity. The sweep's prices were isolated, and Run 8 had shown
compounding (Q4_K `token_embd` +0.0005 alone, +0.0014 in the recipe). A second BF16 base on later WikiText text
(40 chunks from byte 600,000; experts on the host, 213 s) checks what the first set finds.

```
move (from the recipe, 19,904,022,464 B)   bytes          KLD set A   KLD set B
none                                       19,904,022,464  0.01599     0.01565
token_embd q4_k -> q6_k                    20,035,135,424  0.01600
token_embd q4_k -> q8_0                    20,158,302,144  0.01568
attn_qkv q6_k -> q8_0                      20,025,919,424  0.01679     0.01593
attn_qkv q6_k -> q5_k                      19,837,175,744  0.01752
attn_gate q6_k -> q8_0                     19,964,970,944  0.01626
attn_gate q6_k -> q5_k                     19,870,599,104  0.01728
ssm_out q6_k -> q8_0                       19,964,970,944  0.01527     0.01530
ssm_out q6_k -> q5_k                       19,870,599,104  0.01905
shexp q8_0 -> q6_k                         19,872,786,368  0.01735
attention q8_0 -> q6_k                     19,831,392,192  0.01654
output q8_0 -> q6_k                        19,780,855,744  0.01615
exps down iq4_ks -> iq4_kss                19,560,089,536  0.01889
exps gate/up iq4_ks -> iq4_kss             19,216,156,608  0.02012
ssm_out q8_0, output q6_k                  19,841,804,224  0.01544     0.01547
  + token_embd q6_k                        19,972,917,184  0.01399     0.01446
  + token_embd q8_0                        20,096,083,904  0.01385     0.01454
  + token_embd q8_0, attention q6_k        20,023,453,632  0.01402
Unsloth UD-Q4_K_S                          20,893,015,008  0.01604     0.01580
Unsloth UD-IQ4_NL_XL                       19,500,506,080  0.02329     0.02152
```

Two upgrades measure worse (`attn_qkv` and `attn_gate` to Q8_0, the first on both sets): a change reshuffles the
near-tie flips of Run 27, so one move's KLD carries about +/-0.0008 of that on 40 chunks, and only larger effects
read. Moves compound: `token_embd` Q6_K alone gives nothing, with `ssm_out` Q8_0 beside it -0.0014 / -0.0010 (two
drift sources feeding the same flips). `ssm_out` is the most sensitive group per byte both ways (+0.0031 for 33 MB
down, -0.0007 / -0.0004 for 61 MB up); `output` Q6_K is a cheap saving.

The new recipe (`ssm_out` Q8_0, `output` Q6_K, `token_embd` Q6_K, the rest as Run 12) measures 0.01399 / 0.01446:
8-12% under the recipe for 69 MB (0.35%), and 8-13% under UD-Q4_K_S at 920 MB smaller. Allocation should be priced
in context (greedy moves from a recipe, measured jointly) and checked on a second text, not added from isolated costs.

## Run 30 - 2026-11-20 11:40

Question: where does an in-context point's time go, and is the GPU or CPU idle? One move (`attn_gate` Q8_0) timed
by stage with utilization sampled each second, then nsys and perf on the scorer:

```
stage                                              time    GPU        CPU (16 threads)
full-file quantize with --reuse (20 GB rewritten)  29 s    ~0%        ~10%
overlay quantize (--only)                          5 s     low        ~10%
model load, ours / llama.cpp                       15 / 14 s  ~15%    ~10%
40 chunks scored, ours / llama.cpp                 12 / 8 s   60-100%  ~10%
```

The load was one thread: raw GGUF weights copied out of the mapped file into a `Vec` (52% of its samples), then
pageable host-to-device copies (30%), while the file reads at 13 GB/s from the page cache and the copies themselves
took 2.2 s of GPU time. Pinned staging buffers filled on every core plus uploads straight from the mapping: 10 s ->
3.6 s. Scoring left the GPU idle ~60 ms a chunk while the example built the next chunk's 127 MB reference on its one
thread; read ahead on a thread of its own: 40 chunks 21.5 s -> 12.6 s end to end (scores identical; 2,700 tok/s
against llama.cpp's 2,510). Sending 4 or 8 chunks at once changed nothing (the engine runs them in turn).

The two scorers disagree on that one move (ours -0.0007, llama.cpp 0.0000): on 40 chunks a move's flip reshuffle
outweighs it, so the greedy loop needs paired per-chunk errors and more text per point. The streamed scorer
(`quantize kld`, 16 s) builds each layer once per pass (0.2 s a layer, 0.05 s of it upload), so every candidate of
a round can ride one pass on its own 80 MB of states, the shared layers uploaded once.

## Run 31 - 2026-11-20 12:45

Question: can every in-context move of a round be scored in one pass, and what does a measured greedy loop find
around the v2 recipe (Run 29)?

`quantize kld` with `INFERENCE_STREAM_CANDIDATES` (overlays from `quantize gguf --only`): each candidate rides the
streamed pass on its own states, which it shares with the model until its embedding or a layer it replaces sets them
apart (a head-only move costs only its scoring); each chunk's base records are read and decoded once for every run.
Three candidates (`attn_gate` / `token_embd` / `output` Q8_0) score exactly as each merged file does alone (0.01530 /
0.01534 / 0.01479, the model 0.01494), in 34.5 s against 68 s apart. Stacking 2-8 chunks into one layer call saved
20% but moved the candidates' scores by up to 0.0004 (a different rounding order reshuffles the near-tie routes),
so it was dropped.

On the way: the streamed scorer had turned nondeterministic (the same file 0.0217 / 0.0178 / 0.0154). The pinned
staging of Run 30 returned before its copy landed, where a pageable copy does not, and the quant kernels launched on
the per-thread default stream read the weights early; the staged copy now waits for its last chunk (0.01494 three
times, as before staging; the 20 GB load still 3.7 s).

`scripts/quant_sweep.py refine` (both WikiText bases, 80 chunks, paired per-chunk KLD change and its standard error,
a move taken when it beats twice that and fits): round 1 from v2 at its size (19,972,917,184 B, 0.01515):

```
move                       bytes          dKLD
exps_gate_up iq4_kss       -687,865,856   +0.00286 +/- 0.00039
exps_down iq4_kss          -343,932,928   +0.00149 +/- 0.00025
attn_qkv q5_k               -66,846,720   +0.00087 +/- 0.00027
attn_qkv q8_0              +121,896,960   -0.00021 +/- 0.00025
attn_gate q5_k              -33,423,360   +0.00072 +/- 0.00029
attn_gate q8_0              +60,948,480   +0.00020 +/- 0.00035
ssm_out q6_k                -60,948,480   +0.00106 +/- 0.00031
attention q6_k              -72,630,272   +0.00032 +/- 0.00025
shexp q6_k                  -31,236,096   -0.00015 +/- 0.00021
token_embd q5_k             -67,543,040   +0.00017 +/- 0.00021
token_embd q8_0            +123,166,720   +0.00021 +/- 0.00019
output q5_k                 -67,543,040   +0.00047 +/- 0.00005
output q8_0                +123,166,720   -0.00015 +/- 0.00002
```

Nothing beats its noise within the size and no up/down pair is predicted to gain, so v2 is a local optimum at this
size to what 80 chunks resolve (~0.0002-0.0004 per move). Head-only moves have tiny errors (they do not reshuffle
routes): `output` Q8_0 is a real but small gain (-1% for 123 MB). The round took 15 min: recipe 2 min, 18 overlays
~9 min, two passes 2 min each (6.5 s a candidate); overlays now carry over between rounds (each depends only on its
group's type).

## GPTAQ again, on a dense model (rules written 2026-12-26 05:22, before any result on a real model)

Run 25 left open whether GPTAQ's correction helps at all: its solver never corrected the first block, every layer was
corrected for the drift of a file made without corrections, nothing measured a layer's output on held-out text, and
the only model was a mixture of experts. The retest, on Qwen3-0.6B (28 layers, 196 linears):

- One chain per arm: each group of linears (q/k/v, then o, gate/up, down) is quantized on the inputs the quantized
  groups before it give, over 131,072 calibration tokens. `plain` is GPTQ from those inputs' Hessians; `shrunk` is
  GPTAQ, each linear's cross moment scaled by how well a map fit on half of the calibration chunks predicts the output
  drift on the other half (0 to 1); `full` is GPTAQ unscaled, for the record.
- Q4_K on every linear, the embedding (also the head) BF16, damping 0.1. The bytes come from `quantize gguf`.
- Three calibration draws that share no text (WikiText train, mixed prose, this repository's docs and Python). Three
  evaluation texts: WikiText test, the docs' other files, Rust sources; 80 chunks of 512 each. KLD from
  `quantize kld` against bases our own engine writes from the BF16 model, both in f32.
- A win: `shrunk` below `plain` on each of the three texts by more than twice the standard error of the paired
  per-chunk difference (averaged over the draws), in at least 8 of the 9 draw and text pairs, and by 3% or more on
  average. The reverse on the same terms is a loss, anything else is no effect. Held-out output error of each layer is
  reported beside it but does not decide.
- Second type: Q3_K under the same rule, where the drift is larger. Q4_K decides whether to go on to the mixture of
  experts.

## Run 32 - 2026-12-26 06:07

`python3 sim.py`: the simulation behind the retest, run again. Question: does an exact solve beat the residual term we
ship, on single synthetic layers scored on inputs no statistic saw? 512 columns, 64 rows, drift 10% of the input's
norm, `r2` of its energy a linear map of the input and the rest noise, block-scaled rounding, mean of three seeds.
`exact target` is GPTQ on `W + W C H^-1`; `shrunk` scales the move by its fit on held-out calibration rows.

```
decay r2   drift block bits       unquantized           GPTQ     as shipped  block-correct   exact target  exact, shrunk
0.5   0.0  0.1   256   4            9.920e-03      1.862e-02      1.867e-02      1.867e-02      1.876e-02      1.862e-02
0.5   0.0  0.1   32    8            9.920e-03      9.944e-03      1.001e-02      1.001e-02      1.007e-02      9.945e-03
0.5   0.02 0.1   256   4            9.912e-03      1.861e-02      1.864e-02      1.862e-02      1.854e-02      1.850e-02
0.5   0.02 0.1   32    8            9.912e-03      9.936e-03      9.900e-03      9.899e-03      9.871e-03      9.838e-03
0.5   0.2  0.1   256   4            9.874e-03      1.857e-02      1.810e-02      1.806e-02      1.676e-02      1.676e-02
0.5   0.2  0.1   32    8            9.874e-03      9.901e-03      8.955e-03      8.949e-03      8.083e-03      8.085e-03
0.5   0.8  0.1   256   4            9.788e-03      1.847e-02      1.635e-02      1.624e-02      1.076e-02      1.076e-02
0.5   0.8  0.1   32    8            9.788e-03      9.819e-03      5.830e-03      5.795e-03      2.114e-03      2.114e-03
1.5   0.0  0.1   256   4            9.907e-03      1.533e-02      1.544e-02      1.554e-02      1.523e-02      1.528e-02
1.5   0.0  0.1   32    8            9.907e-03      9.911e-03      9.945e-03      9.939e-03      9.954e-03      9.912e-03
1.5   0.02 0.1   256   4            9.914e-03      1.540e-02      1.546e-02      1.527e-02      1.533e-02      1.508e-02
1.5   0.02 0.1   32    8            9.914e-03      9.918e-03      9.791e-03      9.779e-03      9.775e-03      9.770e-03
1.5   0.2  0.1   256   4            9.904e-03      1.553e-02      1.461e-02      1.421e-02      1.320e-02      1.319e-02
1.5   0.2  0.1   32    8            9.904e-03      9.908e-03      8.301e-03      8.237e-03      8.045e-03      8.046e-03
1.5   0.8  0.1   256   4            9.848e-03      1.567e-02      1.201e-02      1.141e-02      7.866e-03      7.866e-03
1.5   0.8  0.1   32    8            9.848e-03      9.851e-03      3.245e-03      3.000e-03      2.167e-03      2.167e-03
```

The figures quoted for the steeper spectrum at 4 bits (0.0153 / 0.0154 / 0.0152 at r2 0, 0.0157 / 0.0120 / 0.0079 at
0.8) reproduce, and the other three settings agree on the order. The residual term gets part of the gain because it
never moves the first block and moves each later one by the earlier blocks only; carried per block, as the paper has it
(`block-correct`), it is little better. On pure noise the exact target costs up to 1.3% (sampling error in `C`),
which the shrinkage removes. What it cannot say is how much of a real model's drift is linear: at r2 0.02, Run 27's
range, the exact solve gains 0.4 to 1.5% of a layer's error.

Change: `with_cross` now keeps `C H^-1` and the passes round `W + W C H^-1`; the residual term is gone from the host
and CUDA carries. The unit test scores on inputs outside the statistics, on the host and on the GPU, with a mostly
linear drift and with pure noise. Its first form failed on noise (GPTAQ 0.0152 against 0.0133): the test's generator, a
power-of-two LCG, makes rows a power of two apart correlate, so the "noise" was predictable from the calibration rows
only. With splitmix64 it is noise.

## Run 33 - 2026-12-26 06:10

Question: on real layers, is the drift predictable on other text, and does the correction lower a layer's held-out
output error? The first four layers of Qwen3-0.6B's `shrunk` chain (Q4_K, draw 0), each linear also quantized as
`plain`, as `full` and by the old residual solver from the same statistics. Error is `|W X_fp - Q X_q|^2 / |W X_fp|^2`
over the head of the three evaluation texts (32 chunks each), averaged over them; `R2` is the share of the output's
drift the map fit on one half of the calibration predicts on the other, `W alone` the error left with unquantized
weights on the drifted inputs.

```
probe variants ['shrunk', 'plain', 'full', 'residual']
linear        lambda      R2   W alone    shrunk     plain      full  residual    shrunk/plain      full/plain  residual/plain
attn_q          0.75   0.169    0.0018    0.0024    0.0028    0.0024    0.0026           0.886           0.886           0.957
attn_k          0.75   0.171    0.0016    0.0021    0.0025    0.0021    0.0024           0.888           0.888           0.957
attn_v          0.75   0.167    0.0048    0.0066    0.0077    0.0066    0.0073           0.889           0.889           0.961
attn_output     0.94   0.302    0.0079    0.0082    0.0100    0.0082    0.0090           0.788           0.788           0.902
ffn_gate        1.00   0.264    0.0009    0.0012    0.0014    0.0012    0.0013           0.838           0.838           0.940
ffn_up          1.00   0.270    0.0054    0.0071    0.0083    0.0071    0.0079           0.838           0.838           0.944
ffn_down        0.90   0.215    0.0071    0.0083    0.0092    0.0083    0.0087           0.852           0.853           0.938
all             0.87   0.222    0.0042    0.0051    0.0060    0.0051    0.0056           0.853           0.853           0.942
layers 0-6      0.87   0.222    0.0042    0.0051    0.0060    0.0051    0.0056           0.853           0.853           0.942
shrunk lower than plain on 25 of 28
full lower than plain on 25 of 28
residual lower than plain on 25 of 28
```

Unlike the mixture of experts' routers (Run 27, 1 to 4%), a fifth of a dense layer's drift is a linear map of its
input that carries over to other text, and correcting it takes 15% off a layer's held-out error, where the residual
solver took 6%. (The three linears without a gain are layer 0's q/k/v, which see no drift.) Even held-out calibration
text asks for nearly the whole correction (mean factor 0.87, zeros included), so `shrunk` and `full` are the same to three
digits here. Next: whether a lower error at each layer lowers the model's KLD.

## Run 34 - 2026-12-26 09:15

Question: the one the rules above decide, does the correction lower Qwen3-0.6B's KLD at Q4_K? Nine chains (06:13 to
09:10, about 5 minutes for `plain`, 7 for `shrunk`), each chain's 196 linears joined into one overlay with
`quantize gguf --only --reuse`, then `quantize kld -m qwen3-0.6b-bf16.gguf --kld-base ... --candidate ... --dtype f32`.
`oneshot`, added after draw 0's scores and outside the rules, is GPTQ from the full-precision model's Hessians over
the same tokens: it asks whether `plain` is a fair baseline.

```
model                   wiki 0.00000 docs -0.00000 rust -0.00000
plain-q4_k-0            wiki 0.05049 docs 0.04586 rust 0.03931
plain-q4_k-1            wiki 0.05100 docs 0.04627 rust 0.04122
plain-q4_k-2            wiki 0.05167 docs 0.04554 rust 0.04078
shrunk-q4_k-0           wiki 0.03813 docs 0.03034 rust 0.02931
shrunk-q4_k-1           wiki 0.03977 docs 0.03075 rust 0.03246
shrunk-q4_k-2           wiki 0.04021 docs 0.03017 rust 0.03170
oneshot-q4_k-0          wiki 0.05094 docs 0.04597 rust 0.03965
oneshot-q4_k-1          wiki 0.05232 docs 0.04534 rust 0.04206
oneshot-q4_k-2          wiki 0.05156 docs 0.04562 rust 0.04084
shrunk - plain wiki  -0.01168 +/- 0.00055 (-22.9%, -21.4 se)  per draw -24.2% -22.0% -22.5%
shrunk - plain docs  -0.01547 +/- 0.00053 (-33.7%, -29.3 se)  per draw -33.8% -33.8% -33.5%
shrunk - plain rust  -0.00928 +/- 0.00060 (-23.0%, -15.4 se)  per draw -24.7% -21.7% -22.5%
shrunk: 9/9 lower, mean -26.5%
```

A win on every term: below `plain` on all three texts by 15 to 29 standard errors, in 9 of 9 pairs, 26.5% on average.
The draws agree within 3 points of each other. `plain` and `oneshot` score alike, so the baseline is not a weak one,
and sequential inputs alone gain nothing, as Run 20 found. The Rust text, whose language is in no calibration draw,
gains as much as WikiText.

The layers, draw 0 (`plain` here quantized from the `shrunk` chain's own inputs, so only the correction differs):

```
shrunk-q4_k-0 variants ['shrunk', 'plain']
linear        lambda      R2   W alone    shrunk     plain    shrunk/plain
attn_q          0.93   0.090    0.0068    0.0074    0.0079           0.932
attn_k          0.89   0.073    0.0135    0.0141    0.0147           0.944
attn_v          0.94   0.079    0.0242    0.0258    0.0272           0.940
attn_output     0.84   0.161    0.0268    0.0264    0.0297           0.874
ffn_gate        0.95   0.104    0.0059    0.0064    0.0068           0.924
ffn_up          0.95   0.104    0.0148    0.0160    0.0172           0.924
ffn_down        0.68   0.100    0.0400    0.0295    0.0427           0.816
all             0.88   0.102    0.0189    0.0179    0.0209           0.907
layers 0-6      0.90   0.182    0.0075    0.0084    0.0094           0.874
layers 7-13     0.89   0.070    0.0272    0.0278    0.0293           0.943
layers 14-20    0.91   0.072    0.0206    0.0213    0.0225           0.943
layers 21-27    0.83   0.082    0.0202    0.0143    0.0223           0.870
shrunk lower than plain on 193 of 196
```

At the same inputs the correction takes 9% off a linear's held-out error (geometric mean; 8 to 10% by text; draws 1 and
2 give the same), on every linear but layer 0's q/k/v, which see no drift. Each linear also hands less drift to the
next: against the `plain` chain's own linears the `shrunk` chain's errors are 31% lower and the drift reaching them
27% lower, which is the size of the KLD gain. Held-out calibration text asks for most of the correction everywhere
(mean factor 0.88; the late `ffn_down` ask for the least, 0.46 to 0.57).

So GPTAQ helps on a dense model, given an exact solve and corrections made in order, each for the drift that is left.

## Run 35 - 2026-12-26 09:32

Question: does it hold at Q3_K, and is the shrinkage needed? One draw instead of the three the rules name: Q4_K had
decided, so this is the one confirming run and the other two draws' chains were stopped. The same commands with `q3_k`,
and the unscaled `full` chain at Q4_K, draw 0.

```
model                   wiki 0.00000 docs -0.00000 rust -0.00000
plain-q3_k-0            wiki 0.21384 docs 0.17849 rust 0.17256
shrunk-q3_k-0           wiki 0.15369 docs 0.11866 rust 0.12505
full-q4_k-0             wiki 0.03813 docs 0.03111 rust 0.03031
shrunk - plain wiki  -0.06016 +/- 0.00322 (-28.1%, -18.7 se)  per draw -28.1%
shrunk - plain docs  -0.05983 +/- 0.00245 (-33.5%, -24.5 se)  per draw -33.5%
shrunk - plain rust  -0.04751 +/- 0.00384 (-27.5%, -12.4 se)  per draw -27.5%
shrunk: 3/3 lower, mean -29.7%
```

Q3_K gains as much (29.7%; the layers' errors at the same inputs are 9.5% lower, on 193 of 196). `full` against
`shrunk` at Q4_K (Run 34's draw 0: 0.03813 / 0.03034 / 0.02931) is level on WikiText and 2.5% and 3.4% worse on the
docs and Rust: nearly all of the gain is the correction itself, and the shrinkage is a small one on top, from one draw.

What this does not show: one 0.6B model, two block-scaled types, no imatrix or mixed recipe. The collector we ship
(`quantize hessians --twin`) still measures every layer's drift on a finished file, and neither it nor
`quantize gguf` works out the shrinkage; the chains here came from a scratch script driving `quantize gguf` a group of
linears at a time. To use this, the engine needs a pass that collects, corrects and quantizes each layer in order.
Whether a mixture of experts gains is open: its routing flips are not a linear drift (Run 27), its dense linears' drift
may be. That is the next experiment, not started.

## Run 36 - 2026-12-26 10:10

Question: does the tiny-model test fail when the pass is wrong? It rebuilds each tensor on its own: `quantize hessians
--twin` over each half of the chunks, the twin holding exactly the tensors written before it, the scale from a
separate elimination in f64, then the solver. It compares bytes, as the share of a tensor's bytes that differ (limit 0.15).

```
pass                                              tensors past 0.15 of 13   their distances   from plain GPTQ
as written                                        0  (largest 0.11)         -                 0.36-0.65
groups in reverse order                           7                         0.45-0.76         -
the copy's layer never rebuilt between groups     10                        0.45-0.81         -
the copy's states reset to the model's per layer  7 (all of layer 1)        0.36-0.61         -
```

Each fault fails it. Two false starts, both in the test. The first text was one sentence repeated, and the tiny tokenizer
writes a space as three tokens, so cutting the text by characters did not cut it at the engine's chunks, while the
repeats made both halves alike. It now uses random letters, one token each. And even the right pass is not
byte-identical: the two sum the same moments in another order, and a row whose scale search ties moves whole.

## Run 37 - 2026-12-26 10:13

Question: does one command, `quantize gguf --calibration-file`, do what the scratch chain did for `shrunk`? It streams
the BF16 model and the copy being quantized side by side, collects each group's H and C on the inputs the finished
groups give the copy, fits the drift map on the even chunks, scales it by the odd ones, and writes the group before the
next is collected.

Calibration is Run 34's draw 0 decoded back to text (the command reads text, not token ids): 131,051 tokens against
131,072. The text re-tokenizes a few tokens shorter, so the chunk edges move by up to 21 tokens and only 15% of the
ids sit where they were.

```
inference quantize gguf -m qwen3-0.6b-bf16.gguf -o engine-q4_k-0.gguf --calibration-file calib0.txt --chunk-size 512 \
  --tensor-type '^blk\.\d+\.(attn_(q|k|v|output)|ffn_(gate|up|down))\.weight$=q4_k'
score.sh s36.json shrunk-q4_k-0 engine-q4_k-0
```

```
        engine    scratch chain   paired difference over 80 chunks
wiki    0.03835   0.03813         +0.00021 +/- 0.00063 (+0.6%)
docs    0.02993   0.03034         -0.00041 +/- 0.00042 (-1.4%)
rust    0.02911   0.02931         -0.00020 +/- 0.00066 (-0.7%)
fitted scale, mean of 196 linears    0.877 against 0.884 (mean difference 0.007, largest 0.085)
wall                                 101 s against about 7 min (which also ran `plain` beside)
peak on the GPU                      2.6 GiB against 5.3 GiB
```

The same result: each difference is within one standard error and far below the spread between draws (up to 11%, Run
34). The bytes differ. The inputs already do, by the moved chunk edges, and the chain also multiplied by dequantized
weights in f32 where the engine runs its Q4_K kernels, and summed its moments in f64 where the engine sums in f32. These
three were not told apart. Layer 0's q/k/v, which see no drift, get a scale of 0 and so plain GPTQ.

## GPTAQ on a mixture of experts (rules written 2026-12-26 10:49, before any result)

Qwen3.6 35B A3B (40 layers, 256 experts, 8 a token), Run 29's recipe (`alloc_v2`: experts IQ4_KS, `ssm_out` and
attention Q8_0, `attn_qkv`/`attn_gate`/embedding/output Q6_K, the shared expert Q8_0), quantized in the order the
model runs by one pass, so that every arm differs in its corrections alone:

- `plain`: no correction, GPTQ from the Hessians of the inputs the copy gives. `dense`: the linears outside the
  expert stacks corrected. `everything`: the stacks too. Same rules, bytes, calibration text and order.
- Gate and up experts read every token, so a layer's drift map is one function for all of them: one Hessian, cross
  moment and scale a layer, over all tokens (~135K rows a half for 2,048 inputs; an expert's own ~4,200 would be mostly
  noise). Down experts read their own rows (512 inputs, ~4,200 rows a half): each its own. One with fewer rows than
  inputs in either half gets no correction and the stack's mean Hessian, in every arm.
- The copy takes the model's routes while calibrating, so rows pair one to one. The files are scored on their own
  routes; the KLD on the BF16 model's routes and the routes' agreement with it (top-8 Jaccard, same set) go beside it.
- Scored by `quantize kld` against our own engine's BF16 base on three texts (WikiText test, docs, Rust; 80 chunks of
  512), paired by chunk. An arm wins if its KLD is under `plain`'s on all three, each by more than two standard errors
  of the paired difference, and by 5% or more on average. The winner is run once more on a second calibration draw. If
  both win, `everything` is taken only if it beats `dense` by more than two standard errors on average. Anything else
  is a loss.
- Early stop: over the first 10 layers of `everything`, each linear is also quantized from half of the calibration
  chunks with the correction and without, at the same inputs. If the correction does not lower the output error on
  the other half's rows for most linears, the run stops there.
- Recorded a layer, on held-out rows: the share of the input drift's effect on the output of the router and of each
  linear that a linear map of the copy's inputs foretells. Run 27 put the router's at 1 to 4% from 52K rows for 2,048
  inputs, which reads low.

## Run 38 - 2026-12-26 11:14

Question: does the tiny mixture-of-experts test fail when the pass pairs or pools the experts' rows wrongly? The test
rebuilds the experts on its own: the MoE inputs of the model and of a copy holding the tensors written so far, from a
separate diagnostic run (`INFERENCE_STREAM_ROUTER_DUMP`); the routes, and each down expert's inputs in both, worked out
from the weights in f64; then the moments, scales and solver. A tiny Qwen3.5 with five experts, one of which no token
takes. The share of each tensor's bytes that differ (limit 0.15):

```
pass                                             gate, up        down          verdict
as written                                       0.03-0.05       0.02, 0.09    passes
the copy's rows one off within the experts       0.03-0.08       0.80, 0.81    fails
down fit as one matrix                           0.03-0.06       0.35, 0.37    fails
gate and up fit an expert at a time              0.23-0.30       0.04, 0.09    fails
the copy on its own routes                       -               -             the pass itself refuses ("routed unlike")
a stopped run started over                       -               -             fails the test of going on by layer
```

A run now leaves its finished layers (an overlay a group, both models' states, a record of the settings) beside the
output and goes on from them. A stopped and continued run writes the same bytes as a whole one.

The first run on the 35B, `everything` at layer 0, ran out of GPU memory in the down experts: 21.7 GB with the model's
layer, the copy's, both models' states and the moments held at once. The model now runs a layer once, its linears'
inputs kept on the host, and only then is the copy's layer built; states stay on the host. Peak 11 GB, 2.5 minutes a
layer with the held-out check. The tiny tests pass on it unchanged.

Calibration: `calib_mix_4x.txt` is not the file Runs 14-29 used. It holds documentation dated after them and gives
297,558 tokens where they had about 260 chunks of 1024: the same mix, made again later. Every arm uses it alike, so
the arms compare, but these KLDs do not compare with Run 29's 0.0140.

## Run 39 - 2026-12-26 12:15

Question: why is `ssm_out` the one tensor the correction makes worse? Over the first three layers of the 35B, held-out
output error corrected / plain was 1.00, 1.11 and 1.15 for it and below 1 for all eight others.

The pass scrambled its columns. The converter tiles the GDN's value heads, and a layer built from the GGUF runs them
tiled, so the moments are already in the tensor's order; the pass reordered them again, as is right only for a
checkpoint's layer. Hessian and drift both, so its plain GPTQ was wrong too. A new test on a tiny dense Qwen3.5 (2 key
heads, 4 value heads) rebuilds `ssm_out` on its own:

```
pass                 scale   bytes apart (limit 0.15)
moments reordered    0.732   0.475   fails
as captured          0.732   0.029   passes
```

The dense pass as first written had the fault, for every hybrid model with more value heads than key heads; the
Qwen3-0.6B results (Runs 32-37) have no GDN and stand. The three layers are discarded and the arm starts over.

The same reorder is applied to Hessians read from files (`quantize gguf --hessians`), which record no order: right for
ones collected from a checkpoint, wrong for ones collected from a GGUF. Read from the code, untested, not fixed here.
The 35B's runs from GGUF Hessians had it on `ssm_out`, at Q6_K or Q8_0.

## Run 40 - 2026-12-26 12:30

Question: the early stop. Over the first ten layers of `everything`, is each linear's held-out output error lower with
the correction than without, both quantized from the same Hessian and read on the copy's own drifted inputs?

`quantize gguf -m <BF16> --calibration-file calib_mix_4x.txt --chunk-size 1024` with the v2 rules, resumed a layer at a
time (12:30 to 13:20). Error over the odd chunks; the map was fit on the even ones. Means over the layers, the ratio a
geometric mean:

```
tensor            scale   drift foretold   corrected / plain   lower
attn_qkv           0.98       22%               0.760           8/8
attn_gate          0.98       23%               0.753           8/8
ssm_out            0.73      3.5%               0.966           8/8
attn_q, k, v       1.00    12-14%           0.865-0.883         6/6
attn_output        0.35      0.5%               0.995           2/2
gate, up shexp     0.95    18-19%           0.780-0.794        20/20
down shexp         0.45      0.2%               0.998          10/10
gate, up exps      0.94       18%           0.943-0.944        20/20
down exps          0.47      7.8%               0.960          10/10
router (kept F32)  0.97       21%                  -              -
```

Lower on 92 of 92, so the arm goes on. Two cautions. The scale is itself chosen on these held-out rows, one number a
tensor (one an expert for the downs), which flatters the correction a little. And the share foretold falls with depth:
the router's 50, 40, 24% at layers 0-2 is the embedding's own error, and from layer 3 on it is 11-17%, gate and up 13%
down to 7.8%, the experts' downs 7.7% to 3.7%. In layers 1-9, 143 experts were short of rows in one half (at most 34 a
layer) and took the stack's Hessian with no correction. GPU peak 10.7-12.8 GB a layer.

## Run 41 - 2026-12-26 18:09

Question: the BF16 model's KLD bases over wiki, docs and rust, 80 chunks of 512 each, for the rule. Three failures of
the tooling before any base was written:

- From the external disk a layer took 33-57 s, so no run could end inside its 290 s limit. Reading the file into the
  page cache first did not help: with 60 GB of memory free, `kswapd` evicted it about as fast as it was read, and the
  file never got past 35% resident. Turning readahead off changed nothing. A temporary copy on NVMe did help: 1-3 s a
  layer, a base in 1-2 minutes. It is removed again.
- Making room for that copy, the worktree's `target/debug` was deleted, and with it the CUDA kernel libraries the
  experiment's binary opens at runtime: "`libinferencenn.so` is not installed for this GPU's arch".
- Another checkout's libraries, copied beside the binary, did not load either: they carry a build id. The binary was
  rebuilt from the same source and its own libraries kept beside it.

The two quantized files were written before all this, by the earlier binary.

## Run 42 - 2026-12-26 18:31

Question: the one the rules above decide, does the correction lower the 35B's KLD? `everything` against `plain`, both
19,972,917,184 bytes, `quantize kld --dtype f32` a text at a time; `BF16 routes` replays the full-precision model's
routes (`INFERENCE_ROUTE_DUMP`, `INFERENCE_ROUTE_FORCE`). Paired by chunk:

```
routes        text   plain     everything   difference               change   chunks lower
own           wiki   0.01305   0.01299      -0.00007 +/- 0.00030      -0.5%   46/80
own           docs   0.01295   0.01181      -0.00114 +/- 0.00027      -8.8%   61/80
own           rust   0.00929   0.00954      +0.00024 +/- 0.00021      +2.6%   36/80
own           mean                                                    -2.2%
BF16 routes   wiki   0.00550   0.00542      -0.00007 +/- 0.00008      -1.4%   41/80
BF16 routes   docs   0.00432   0.00395      -0.00037 +/- 0.00007      -8.5%   60/80
BF16 routes   rust   0.00391   0.00405      +0.00014 +/- 0.00008      +3.7%   29/80
BF16 routes   mean                                                    -2.1%

routing agreement with BF16    wiki            docs            rust
plain        Jaccard, same set 0.9211  67.4%   0.9136  65.0%   0.8926  59.1%
everything   Jaccard, same set 0.9212  67.5%   0.9156  65.7%   0.8925  59.0%
```

A loss: one text of three is lower by more than two standard errors, and the mean cut is 2.2% where the rule asks 5%.
So `dense` and the second calibration draw were not run, and whether correcting only the dense linears does better is
not known.

It is not the routing: the two arms route alike, and on the BF16 routes the result is the same. There was little for the
map to foretell. The share of the held-out output drift it predicts, in percent, mean over the layers:

```
                    plain, layers                        everything, layers
tensor              0-2    3-9   10-29  30-39  all       0-2    3-9   10-29  30-39  all
router             29.4    6.8    2.6    2.4    5.3     38.1   14.5   14.8   22.1   18.3
attn_qkv           45.9    6.3    1.7    2.0    7.0     48.8    9.2    5.7    4.4   10.3
attn_gate          46.5    6.6    1.8    2.1    7.1     49.5   10.1    6.2    4.8   10.9
attn_q               -    10.0    2.1    2.0    3.6       -    12.0    5.9    3.6    6.4
gate, exps         35.0    6.5    2.0    2.0    5.3     39.8    9.7    5.5    3.4    8.3
down, exps         18.3    5.6    1.7    2.8    3.9     15.7    5.1    1.5    2.7    3.5
gate, shexp        37.0    6.6    1.6    1.9    5.2     42.3   11.1    7.0    4.1    9.6
ssm_out            17.0    4.6    1.2    1.5    3.4      6.2    1.9    0.7    0.5    1.4
```

The first three layers' drift is the embedding's error, mostly linear. From layer 10 on `plain`'s is about 2% linear,
near Run 27's 1-4%, where the dense model's was 17% in its first layers (Run 33). In both arms 1,427 of the 10,240
experts were short of rows in one half.

The per-layer check (Run 40) was lower on 92 of 92 linears and did not foresee this: it scores the calibration mix's own
held-out rows. The mix holds WikiText and documentation, and the text that gained is documentation; the Rust text, in no
part of the mix, lost if anything. That the gain is particular to the calibration text is a reading, not tested.

The pass goes on refusing models with experts, and the code for them (per-expert moments, resuming by layer) is not
kept. `quantize gguf --hessians` on files collected from a GGUF still has the `ssm_out` order of Run 39, untested.

## Soft routing at the cutoff (rules written 2026-12-30 01:55, before any result)

The idea: a quantized model's router sees drifted hidden states, so a token near the cutoff takes the wrong expert. Keep
the experts on both sides of the cutoff instead, each weighted by the chance that the full-precision model would have
taken it.

**Not the model that was planned.** No file of Qwen3.6 35B A3B is on disk any more, neither the BF16 nor a recipe, and
nothing is downloaded for this. The one mixture of experts with its full-precision weights here is OLMoE-1B-7B-0125
(16 layers, 64 experts, 8 a token, routing weights not renormalized; Run 23 used an OLMoE too). It is small enough to
score in seconds. A loss on it is evidence against the idea and not proof for the 35B; a win would have to be shown again
on a 35B before anything is built.

- The quantized model: the experts IQ4_KS, everything else but the F32 routers and norms Q6_K, no importance data, so its
  drift is on the large side, which favors the idea.
- The strongest form comes first. For each layer, 256 real drift vectors (the full-precision router's logits less the
  quantized model's, a token at a time) are drawn from a text that is not scored. A token's weights are the mean, over
  its own logits plus each of them, of the weights the router would give. That is the expected weight of each expert
  given the drift, with the drift's true shape and its correlation between experts, and nothing cheaper can know more
  from a layer's drift alone. The heaviest K experts run.
- Arms: K = 16 at the measured drift (the one that decides); K = 8, 12 and 32, and K = 16 at half the drift, to read it by.
- Beside them: the quantized model as it is, and on the full-precision model's routes, which is the most that routing
  can give.
- A win: over WikiText's test, documentation and Rust, 80 chunks of 512 each (no line of them in the drift's text), the
  KLD is lower on all three, each by more than two standard errors of the difference paired by chunk, and by 5% or more on
  average. That is the rule of Runs 38 to 42.
- The stop: WikiText first. If no arm cuts its KLD by 5%, the other two texts are scored once, for the record, and it ends
  there: no other settings.

## Run 43 - 2026-12-30 02:20: soft routing on OLMoE

Question: does weighting the experts near the cutoff by the chance the full-precision model takes them lower the KLD?

`quantize gguf --checkpoint <OLMoE> --tensor-type '_exps=iq4_ks' --tensor-type '(attn_(q|k|v|output)|token_embd|output)\.weight=q6_k'`
(3.8 GB); `quantize kld -m <checkpoint> --kld-base <new> --text <t> --chunks 80 --dtype f32` for the bases, with
`INFERENCE_ROUTER_LOGITS_DUMP` and `INFERENCE_ROUTE_DUMP`; then the GGUF against each base with `INFERENCE_SOFT_ROUTES`
(the drift draws), `_K` and `_SCALE`, or `INFERENCE_ROUTE_FORCE`. The RTX 5080, 4 s a plain run and 7 s a soft one.

The drift fitted on the calibration mix (64 chunks) holds on WikiText: its sd by layer is 0.020 to 0.088 fitted and 0.020
to 0.097 there, against a median gap between the 8th and 9th logit of 0.037 to 0.108. 15 to 33% of the tokens of a
layer change an expert. The soft weights' squared error against the full-precision ones is 0.76 of the hard ones', near
the issue's estimate of 0.71.

```
KLD (change, paired by chunk)     WikiText                  documentation             Rust
quantized                         0.05821                   0.03437                   0.02271
full-precision routes             0.03622 -37.8% (33 se)    0.02182 -36.5% (23 se)    0.01684 -25.8% (18 se)
soft, 16 experts                  0.05226 -10.2% (19 se)    0.03077 -10.5% (14 se)    0.02114  -6.9%  (9 se)
soft, 8                           0.05618  -3.5%  (6 se)
soft, 12                          0.05240 -10.0% (18 se)
soft, 32                          0.05235 -10.1% (20 se)
soft, 16, half the drift          0.05352  -8.1% (16 se)
no drift, 16 slots                0.05855  +0.6%  (2 se)
```

- By the rule it wins: lower on all three texts by 9 to 19 standard errors, 9.2% on average. That is about a quarter of
  what the full-precision routes give.
- The gain is all there by 12 experts. With 8 it is a third of that, so most of it needs more experts run.
- With no drift and 16 slots the routes are the plain ones and 8 slots weigh nothing: +0.6% is what reordering the sums
  does, and the size below which nothing here means anything.

It is one small model, quantized without importance data, and it runs more experts a token. Two things decide whether
that is worth anything, so they come next.

## Controls and a 35B (rules written 2026-12-30 02:42, before their results)

Run 44, OLMoE, all three texts:
- What the extra experts cost against spending the same on bits: a decode step reads the experts it runs, so 12 experts at
  IQ4_KS (4.25 bits) read as much as 8 at 6.4 bits. Beside soft 12 and soft 10 stand the experts at Q6_K (6.56 bits, 1.54
  times the bytes) and Q5_K (5.5 bits, 1.29 times) with plain routes. If those are lower at the same bytes read, soft
  routing is only of use where VRAM and not speed is the limit.
- Whether the drift's shape matters: the same with independent normal draws of each layer's sd (a file could carry one
  number a layer), and with the layers' drifts in reverse order.

Run 45, Qwen4-35B-A3B (256 experts, 8 a token), the only 35B mixture here with two files: UD-IQ4_XS scored against R5
(47 GB). R5 is not full precision (0.039 of KLD from the BF16 model in its own log), so this asks whether soft routes
bring a quantized model nearer a finer one at that size, not what the KLD against BF16 becomes. 40 chunks a text, the
drift from 32 chunks of the calibration mix. The same rule for 16 experts, with 12 and 10 beside and R5's routes as the
most there is.
- If Qwen4 fails the rule, the idea is a small model's and it stops.

## Run 44 - 2026-12-30 02:42: what the gain costs, and what it needs to know (OLMoE)

Question: is it the extra experts, the drift or its shape, and would the same bytes read be better spent on bits? The files
and command of Run 43; the other two GGUFs differ only in the experts' type.

```
KLD change, paired by chunk (80 each)        expert bytes read    WikiText    docs      Rust
soft, 9 experts                              1.125                 -9.6%       -9.7%     -6.0%
soft, 10                                     1.25                  -9.9%      -10.7%     -6.9%
soft, 12                                     1.5                  -10.0%      -10.3%     -6.5%
12, independent normal draws                 1.5                   -9.5%       -9.6%     -5.8%
12, the layers' drifts in reverse order      1.5                   -7.1%       -6.8%     -4.3%
experts Q5_K, plain routes                   1.29                 -57.5%      -56.6%    -65.1%
experts Q6_K, plain routes                   1.54                 -74.2%      -72.7%    -79.5%
```

- Bits are far the better use of the same bytes read, here by five times or more. Soft routing takes no VRAM for its gain,
  and that is its only case.
- One more expert than the model's own 8 gives nearly all of it.
- One number a layer nearly does: normal draws at each layer's sd lose about half a point to the real ones. The wrong
  layers' drifts lose about 3, so the size of the drift matters some, but any reasonable softening helps.

## Run 45 - 2026-12-30 02:57: Qwen4-35B-A3B, UD-IQ4_XS against R5

Question: does it hold at 256 experts and 35B? `quantize kld -m "<shard 1>;<shard 2>" --kld-base <R5's base>`, 40 chunks a
text, 11 s a plain run and 16 s a soft one. The streamed scorer refused split GGUFs (it opened each shard alone to plan
its reads, which the split check rejects); that is fixed, with a test.

```
KLD against R5 (change, paired by chunk)     WikiText                  documentation             Rust
UD-IQ4_XS                                    0.07450                   0.03519                   0.02005
R5's routes                                  0.02756 -63.0% (18 se)    0.01297 -63.2% (18 se)    0.00816 -59.3% (11 se)
soft, 16 experts                             0.06025 -19.1% (13 se)    0.02881 -18.1% (11 se)    0.01702 -15.1%  (9 se)
soft, 12                                     0.06070 -18.5% (12 se)    0.02890 -17.9% (11 se)    0.01719 -14.3%  (8 se)
soft, 10                                     0.06270 -15.8% (11 se)    0.02946 -16.3% (10 se)    0.01757 -12.4%  (8 se)
```

- It passes the rule at 16 experts: lower on all three by 9 to 13 standard errors, 17.4% on average; 12 and 10 pass too
  (16.9 and 14.8%). At 16 it is lower on 38 to 40 of 40 chunks of each text.
- The gain is larger than OLMoE's. The routes matter more here (about 60% of the KLD, against 26 to 38%) and flip more:
  22% of the tokens in the first layer change an expert and about 65% in the 31st.
- It is above the 13% the issue took for a rough ceiling, which came from another model and from a single sd.
- R5 is itself quantized. Against the BF16 model the gain can be smaller: the fitted drift is the drift from R5.

## Run 46 - 2026-12-30 03:07: Qwen4 at 8 and 9 experts, and the next quantization up

Question: how few extra experts give the gain at this size, and what do bits give for the same bytes read? The bases written
again (UD-IQ4_XS scored the same to the last digit), then K = 8 and 9 and UD-Q5_K_S. These settings were chosen after
Run 45 and decide nothing.

```
KLD against R5, change           bytes read    WikiText    docs      Rust
soft, 8 experts                  1             +1.3%       +0.7%     +1.9%   (all within 1 se)
soft, 9                          1.125 *       -12.9%      -11.6%    -8.9%   (5 to 9 se)
soft, 10                         1.25 *        -15.8%      -16.3%    -12.4%
soft, 12                         1.5 *         -18.5%      -17.9%    -14.3%
UD-Q5_K_S                        1.29          -34.5%      -33.0%    -35.7%  (10 to 16 se)
* of the experts' bytes; UD-Q5_K_S's is its whole file against UD-IQ4_XS's
```

- Nothing is free: with the model's own 8 experts the soft weights give nothing here.
- Q5_K_S gives twice what soft routing gives at about the same bytes read, and takes 29% more memory (9.2 GB) for it.

## Soft routing: where it stands

It wins by the rule on both models, and it is not a way to a better model at a given speed: more bits are. It is worth
something only where memory is full and decode speed is to spare, and then 10 experts for 8 are the setting to look at:
-15% of KLD on the 35B for 25% more expert bytes read a token.

Not measured: decode speed with more experts; the KLD against a BF16 35B; Qwen3.6 35B; a file quantized with our own
recipe, whose drift is smaller; long contexts; experts offloaded to the host, where each extra expert is also a
possible miss. The hook runs only in the streamed scorer, on the CPU or CUDA, for routers without a selection bias.
It is not on master: the `INFERENCE_SOFT_ROUTES` and `INFERENCE_ROUTER_LOGITS_DUMP` settings above are an experiment's.

## Blended expert Hessians (rules written 2026-12-30 03:40, before any result)

An expert's own Hessian fits the few rows it saw, and the pooled one is no expert's. Blend them by the rows: expert e with
n rows gets `(n H_e + m H_pooled) / (n + m)`, one m over all layers. The pooled one is over all the stack's routed rows,
which for gate and up is the Hessian of every token. A down expert's inputs are its own hidden units, so its stack's
pooled Hessian has no such meaning and is only something to shrink toward.

- OLMoE-1B-7B-0125, Run 43's recipe (experts IQ4_KS, the rest Q6_K, routers and norms F32), GPTQ from the Hessians of the
  whole calibration mix, each expert's collected once. Every arm is the same bytes in size and differs in m alone.
- The extremes: `recipe` (gate and up pooled, down each its own: what the 35B recipe does), `pooled` (all pooled) and
  `own` (m = 0).
- The blends: m = 4096, 16384 and 65536 rows, over all three stacks, and over gate and up alone with down its own. Six
  files, no other value.
- The choice: the blend with the lowest KLD on a text that is neither scored nor in the mix (equal parts of WikiText's
  test past the scored part, documentation and Rust from other files; 60 chunks of 512).
- A win: the chosen blend's KLD against `recipe`'s, over the three scored texts of Run 43 (80 chunks each), lower on all
  three, each by more than two standard errors of the difference paired by chunk, and by 5% or more on average; and lower
  than `own` and `pooled` on all three by more than two standard errors, or it is no more than one of the extremes.
- Only after a win: the same on an eighth of the mix, about two rows an input for gate and up as the 35B had in Run 16.
  With the whole mix an OLMoE expert sees several times that, which favors its own Hessian.

## Run 47 - 2026-12-30 04:01: blended expert Hessians on OLMoE

Question: does an expert's Hessian blended with its stack's by its rows beat the pooled one at the same bytes?

`quantize hessians -m <checkpoint> --calibration-file <mix> --per-expert` once (36 s, 289K tokens), its routes dumped to
count each expert's rows and pool each stack; then `quantize gguf --checkpoint <OLMoE> --hessians <dir>` an arm (43 s) with
`INFERENCE_BLEND_HESSIANS=<m gate and up>,<m down>`, and `quantize kld`. An expert saw 29,463 rows at the median (5 to 95%:
10,595 to 86,250; the least 3,549), 14 for each of gate and up's 2,048 inputs. The 35B's had about two (Run 16).

The choosing text (60 chunks), change against `recipe` (0.02452), +- one standard error:

```
own                    -5.3% +- 1.7
pooled                 +4.2% +- 1.7
m                      4096            16384           65536
all three stacks       -3.3% +- 1.8    -4.6% +- 1.8    -1.4% +- 1.9
gate and up alone      -2.6% +- 1.7    -2.6% +- 1.5    -1.5% +- 1.8
```

So m = 16384 over all three stacks goes to the scored texts:

```
KLD (change, paired by chunk)     WikiText                 documentation            Rust
no Hessians (Run 43)              0.05821                  0.03437                  0.02271
recipe                            0.04623                  0.02479                  0.01616
pooled                            0.04792 +3.7% (3.8 se)   0.02590 +4.5% (4.4 se)   0.01654 +2.4% (1.3 se)
own                               0.04382 -5.2% (4.5 se)   0.02341 -5.6% (5.3 se)   0.01597 -1.2% (0.6 se)
blend, m = 16384                  0.04473 -3.3% (3.4 se)   0.02379 -4.0% (3.7 se)   0.01538 -4.8% (2.6 se)
blend against own                 +2.0% (1.8 se)           +1.6% (1.4 se)           -3.7% (2.1 se)
```

- By the rule it loses, on both counts: 4.0% under `recipe` on average, short of 5%, and not under `own`, which is lower on
  two of the three texts.
- It is under `pooled` (all three stacks pooled) by 7 to 8% on each text, but `own` does that too, so the rows' weighting
  earns nothing by itself.
- With this many rows an expert's own Hessian is as good as any: pooling costs 1 to 6% a text, in the down experts as in gate
  and up. That is the opposite of the 35B's Run 16, whose experts saw a seventh of the rows an input.
- It stops here, as the rules say. Not tested: the blend where rows are few, as on the 35B, which is where an expert's own
  Hessian lost. There its loss to the pooled one was 1% (Run 16), so there is little to win back.
- `INFERENCE_BLEND_HESSIANS` is the experiment's own setting and is not on master.

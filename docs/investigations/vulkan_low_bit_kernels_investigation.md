# Vulkan kernels for TQ1_0, TQ2_0, Q1_0 and Q2_0

The CPU and CUDA run these four GGUF types; Vulkan had no kernel for them. GPU: an RTX 3090 shared with a desktop.
"Error" in the tables is the op matrix's worst RMS error a row, relative to the row.

## Run 1 - 2026-12-23 14:42

**Question:** what exactly is missing on Vulkan for the four types?

**Command:** `scripts/local_ci.sh --vulkan --filter='test(op_matrix) | test(vulkan_expert)'` on the unchanged tree.

**Finding:** 120 unrecorded gaps, not only the experts: each type fails at every count of rows (1, 3, 8, 70, 200) and dtype
(F32, BF16, F16), 15 cases for its linear and 15 for its experts.

| type | linear | experts |
| --- | --- | --- |
| TQ1_0, TQ2_0 | error: "Tq1_0 weights are not supported on Vulkan(...)" | the same error |
| Q1_0, Q2_0 | the same error | `cpu:moe_experts_mapped_cpu`: the CPU kernels run them, a round trip a layer |

The recorded list (`vulkan-nvidia.gaps`) has no line for these types, and neither has `vulkan-amd.gaps`. The test stops at the first
list that differs, so the paged and the loader matrices behind it have not run since these types became writable. The
token embedding (`RawGgufTensor::embedding`), the fused GLU matvec and the offloaded split matvec take the same
`BlockWeight`, which does not exist for these types: they are missing too, but no gap list covers them.

**Implies:** one cause, `GgufType::vulkan_block_kind` having no kernels to name. Every path hangs off `BlockType`, whose
shaders are stubs around one `<type>_int8.glsl` with an `unpack_sub`; the work is four of those and their stubs. The
encoder `quantize_tq.comp` exists but only its own test calls it.

## Run 2 - 2026-12-23 14:56

**Question:** do the two published models run on Vulkan today?

**Command:** `inference quantize kld -m <file> --kld-base <llama.cpp's logits> --resident --device vulkan:0`, then `cuda:0`; the text
is a README, 6 chunks of 512.

**Finding:**

| model | Vulkan | CUDA: mean / median / PPL | base PPL |
| --- | --- | --- | --- |
| a 20B MoE, TQ1_0 with a Q4_K head | "Error: Tq1_0 weights are not supported on Vulkan(...)" at load | 0.0926 / 0.0359 / 47.9 | 46.3 |
| BitNet b1.58 2B, TQ2_0 | "Error: Tq2_0 weights are not supported on Vulkan(...)" at load | 2.005 / 1.456 / 26.1 | 97.5 |

BitNet's CUDA figure is no rounding: llama.cpp's `bitnet` graph applies SiLU in the MLP, and this model was trained with
squared ReLU, which this engine reads it with. Its own perplexity over the text is 26 against 97.

**Implies:** llama.cpp's logits are no base for BitNet. Its base is this engine's own: CUDA, F32 activations, over the same
text.

## Run 3 - 2026-12-23 14:59

**Question:** do the four types run through the shared shaders with nothing but an unpack routine each?

**Command:** the op matrices, the Vulkan tests and all of inference-vulkan's, under `scripts/local_ci.sh --vulkan --filter=...`.

**Finding:** yes. Each type is one `<type>_int8.glsl` whose `unpack_sub` turns 32 values into signed int8 codes (the -1 folded in, so
no block needs the activations' sums), and 14 stubs that name it: embedding, matvec (one row, several, wide), GLU matvec,
tiled and matrix-unit matmuls, expert matvec (grouped, split for offload) and expert matmuls. All 120 gaps close:

| rows or tokens | linear kernel, error | experts kernel, error |
| --- | --- | --- |
| 1 | `mat_vecs`, 3.5e-3 to 4.2e-3 | `moe_mat_vecs`, 8.4e-3 to 1.0e-2 |
| 3, 8 | `mat_vecs_multi`, 3.8e-3 to 4.5e-3 | `moe_mat_vecs`, 9.5e-3 to 1.2e-2 |
| 70 | `mul_mmc`, 2.0e-4 (bf16 1.9e-3) | `moe_mmq_cm`, 1.2e-2 to 1.4e-2 |
| 200 | `mul_mmq_cm`, 4.3e-3 to 4.9e-3 | `moe_mmc`, 4.2e-4 to 1.9e-3 |

Q2_K's linears are at 3.8e-3 to 4.4e-3 through the same int8 kernels. 207 of 208 tests pass. The matrix still fails, on the
next list: `isq_q2k_*` and `uqff_q2k_*` are off by 3.4e-2 to 4.5e-2 (18 cases), whatever kernel reads them.

**Implies:** the Q2_K *encoder* on Vulkan differs from the CPU's. It arrived the day before, called byte-exact, while the matrix was
already stopping at an earlier list, and its own test only asks for output that is not all zero. A byte test for every
encoder comes next.

## Run 4 - 2026-12-23 15:11

**Question:** which blocks do the Vulkan weight encoders write differently from the CPU's?

**Command:** a new test, `vulkan_weight_encoders_write_the_cpu_bytes`: 97 rows of 2816 values, each type's blocks against
`QTensor::quantize`.

**Finding:** Q4_K 66 of 1067 blocks, Q5_K 342, Q6_K 1055; Q2_K and Q3_K none. The wrong way round, and the comparison was at fault:
in-situ quantization on the CPU goes through `cpu_blocks`, which follows ik_llama.cpp's quantizer (fused multiply-adds) "so a
weight is the same on every device", and CUDA's kernels port that one. `QTensor::quantize` follows ggml's. Q4_K to Q6_K on Vulkan
follow ik_llama.cpp; the new Q2_K and Q3_K follow ggml.

**Implies:** the Q2_K/Q3_K shader is the one to change: its three helpers to `fma`, the flat-range test to ik_llama.cpp's, and the
levels of the search kept where a group's scale rounds to zero (it wrote zeros).

## Run 5 - 2026-12-23 15:20

**Question:** does that close the last gaps?

**Command:** the byte test against `quantize_blocks(.., Quantizer::IkLlama)`, with evenly spread values, a zero block, one-signed, flat
and faint groups added; then `vulkan_quantized_op_matrix_matches_its_gap_list`.

**Finding:** all ten types write the CPU's bytes, and the matrix passes, its paged and loader lists too, with no gap list touched.
The Q1_0 and Q2_0 encoders added to `quantize_tq.comp` match the CPU's bytes from F32, F16 and BF16 as well.

**Implies:** what is left of ik_llama.cpp's Q2_K on Vulkan is its shortcut for a tensor that is already ternary (the levels stored
as they are); the CPU and CUDA take it, the shader searches scales instead.

## Run 6 - 2026-12-23 15:25

**Question:** does the byte test hold on other values?

**Command:** the same test again; its normal values were drawn unseeded.

**Finding:** one of 1067 Q5_K blocks differs, by one unit in the last place of its scale. `quantize_k_weight.comp` divides with one
correction step (`q + r / b`), which rounds wrong near a tie; the other encoders carry the exact division.

**Implies:** the test draws fixed values, and more of them (6600 blocks), so it shows this each time; the shader takes the exact
division.

## Run 7 - 2026-12-23 15:29

**Question:** do the published models score on Vulkan as they do on CUDA?

**Command:** `inference quantize kld --resident --device vulkan:0` and `cuda:0`; `--decode` feeds the tokens one at a time through a
paged cache, so it scores the decode kernels. Bases: llama.cpp's logits for the MoE; for BitNet and the two 1.7B files this
engine's own on CUDA in F32 (`--text`).

**Finding:** mean / median / PPL, 6 chunks of 512 tokens (the MoE's decode: 2 chunks).

| model | base PPL | Vulkan | CUDA |
| --- | --- | --- | --- |
| 20B MoE, TQ1_0, prompt | 46.3 | 0.0859 / 0.0321 / 48.6 | 0.0926 / 0.0359 / 47.9 |
| 20B MoE, TQ1_0, decode | 32.8 | 0.0647 / 0.0199 / 32.0 | 0.1011 / 0.0312 / 30.1 |
| BitNet 2B, TQ2_0, prompt | 25.89 | 0.00018 / 0.00010 / 26.04 | 0.00043 / 0.00029 / 26.07 |
| BitNet 2B, TQ2_0, decode | 25.89 | 0.00016 / 0.00010 / 26.05 | 0.00041 / 0.00028 / 26.07 |
| 1.7B, Q1_0 (published), prompt | 22.42 | 0.00023 / 0.00014 / 22.48 | 0.00048 / 0.00033 / 22.51 |
| 1.7B, Q2_0 (published), prompt | 18.48 | 0.00024 / 0.00013 / 18.55 | 0.00048 / 0.00035 / 18.58 |

llama.cpp differs from itself by 0.087 / 0.031 on the MoE (flash attention on and off). Greedy text over 48 tokens and four
prompts: the same on both backends for both 1.7B files; BitNet's splits late on two of four; the MoE's reads as CUDA's and
llama.cpp's do and differs from both, as those do from each other.

Against llama.cpp's own logits the two 1.7B files are at 0.034 / 0.017 and 0.033 / 0.016 on CUDA and Vulkan alike, where llama.cpp is at
0.0004 from itself. The files set YaRN scaling, and this engine takes it from the original config.

**Implies:** the kernels are sound. The 0.033 is the model's reading, not a kernel's, and is not looked into here.

## Run 8 - 2026-12-23 15:34

**Question:** how fast are they beside CUDA, and are the kernels at fault where Vulkan is behind?

**Command:** `inference bench --prompt-len 512,2048 --gen-len 256`, a dev build; then `VULKAN_KIT_PROFILE=1`; then the kernels alone with
`vulkan_op_matrix_speed` (4096 x 4096).

**Finding:** the first round, with the GPU to itself and a CPU load of 5:

| model | | prompt 512 / 2048, tok/s | decode, tok/s |
| --- | --- | --- | --- |
| 20B MoE, TQ1_0 | Vulkan | 9667 / 9760 | 219 +- 33 |
| | CUDA | 7125 / 7232 | 368 |
| BitNet 2B, TQ2_0 | Vulkan | 8710 / 9510 | 181 |
| | CUDA | 14524 / 15755 | 200 |

Vulkan's decode follows the CPU: 75 to 120 tok/s for the MoE while another build kept the load over 14, with CUDA unchanged. The
profile puts the MoE's GPU time at 2.96 ms a token (1.24 ms of it in TQ1_0 matvecs) against CUDA's 2.72 ms wall, so the rest is
the host recording some 650 dispatches a token. Replay is opt-in by model; forcing it on (`INFERENCE_VULKAN_REPLAY=1`)
changed nothing here.

The kernels alone, us, F32 activations. A first sweep read 620 to 850 at 512 rows while another process used the GPU; these are two
quiet repeats:

| type | 1 row | 8 rows | 512 rows |
| --- | --- | --- | --- |
| Q1_0 | 8.2 | 21.0 | 290, 283 |
| Q2_0 | 9.9 | 22.2 | 312, 311 |
| TQ2_0 | 13.2 | 25.0 | 322, 321 |
| TQ1_0 | 19.3 | 32.7 | 343, 339 |
| Q2_K | 10.0 | 24.0 | 330, 340 (matrix-core `cm2` build) |
| IQ2_KS | 18.4 | 31.3 | 390, 385 |

BitNet's prompt spends 119 of about 170 ms in its matmuls, at 56 TFLOPS, the rate Q2_K's best build has.

**Implies:** no `cm2` builds for these types: the int8 matrix-core kernel is level with Q2_K's or ahead. BitNet's prompt gap
to CUDA is not in the type's unpacking. TQ1_0's matvec, the slowest of the four, costs what IQ2_KS's does.

## Run 9 - 2026-12-23 15:47

**Question:** does each test see a broken kernel?

**Command:** the block-weight, split-expert, encoder, kernel-build and op matrix tests, with one unpack broken per type and build
(TQ1_0's digit order, TQ2_0's last sub-block, Q1_0's last nibble, Q2_0's second sub-block), then breaks compiled into one stub only.

**Finding:** for every type the op matrix, the uneven-row test, the raw GGUF test and the block-weight test fail, each naming the type.
Encoders: `<` for `<=` on a -0's bits fails Q1_0; Q2_K's level search without
its fused multiply-add gives 1058 of 6600 other blocks; the K-quant division as it was gives 1 of 6600 Q5_K blocks, and none once exact.

One break passed: Q2_0's encoder inverting the maximum after a round trip through f16. The test had no value that tells the two
maxima apart, so it got one (2.0015 and 0.50005 of it). It still passed, though the module held the round trip, while scaling the maximum
by 1.0002 fails Q2_0 and giving TQ1_0 the f32 maximum fails TQ1_0. So the test sees the difference and the break did nothing;
the likely reason is the driver folding `unpackHalf2x16(packHalf2x16(x))` to `x`. TQ1_0 and TQ2_0 have the same round trip with the
packed word stored as well, and are right on that value.

**Implies:** the unpacks and encoders are pinned; the build tests (`every_*_build_matches_its_reference`) passed under these breaks,
since they take their reference from the same unpack, so the stubs need a probe of their own (Run 11). A driver that folds the round
trip in the ternary encoders would now show in the encoder test.

## Run 10 - 2026-12-23 15:59

**Command:** `scripts/local_ci.sh --lint`, then `scripts/local_ci.sh --vulkan`.

**Finding:** lint clean; 270 of 270 tests pass, the op matrix's gap list among them with the recorded list unchanged.

## Run 11 - 2026-12-23 16:10

**Question:** is each stub covered, not only the unpack they share?

**Command:** 14 builds, each with the scale 5 % off in one type's copy of one stub, the types taking turns; the same tests.

**Finding:** all 14 are caught.

| stub | broken for | tests that fail |
| --- | --- | --- |
| `embed` | TQ1_0 | raw GGUF rows, and all five build tests, whose reference it is |
| `mul_mat_vecs` | TQ2_0 | op matrix, uneven rows, raw GGUF, GLU, decode builds |
| `mul_mat_vecs_multi` | Q1_0 | op matrix, uneven rows, block weights, GLU, decode builds |
| `mul_mat_vecs_glu` | Q2_0 | GLU, GLU builds |
| `mul_mat_vecs_glu_multi` | TQ1_0 | GLU, GLU builds |
| `mul_mm` | TQ2_0 | prompt builds |
| `mul_mmc` | Q1_0 | op matrix, uneven rows, prompt builds |
| `mul_mmcl` | Q2_0 | prompt builds |
| `mul_mmq_cm` | TQ1_0 | op matrix, uneven rows, raw GGUF, block weights, prompt builds |
| `moe_mat_vecs` | TQ2_0 | op matrix, uneven rows, block weights, split experts, expert matvec builds |
| `moe_mat_vecs_split` | Q1_0 | split experts, expert matvec builds |
| `moe_mm` | Q2_0 | expert matmul builds |
| `moe_mmc` | TQ1_0 | op matrix, uneven rows, block weights, expert matmul builds |
| `moe_mmq_cm` | TQ2_0 | op matrix, uneven rows, expert matmul builds |

**Implies:** `mul_mm`, `mul_mmcl` and `moe_mm`, which this GPU does not pick here, are held by the build tests alone. Each stub was
broken for one of the four types; the tests run the same cases for all four.

## Run 12 - 2026-12-23 17:51

**Question:** why did CUDA repeat itself on a Maple prompt, and why is its decode KLD (0.101) above its prompt KLD (0.078)?

**Command:** `quantize kld --resident [--decode] [--dtype f32] [--residual-activations true]` on Maple TQ1_0, against the llama.cpp
base (2 chunks) and against a base written by this engine's own F32 prompt pass (6 chunks).

**Finding:** means:

| CUDA path | against llama.cpp | against our F32 prompt pass |
| --- | --- | --- |
| prompt | 0.0780 | 0.0857 |
| prompt, F32 | 0.0767 | (the base) |
| decode | 0.1011 | 0.0859 |
| decode, F32 | 0.0741 | 0.0647 |
| decode, residual activations | 0.0679 | 0.0658 |

**Implies:** F32 decode differs from the F32 prompt pass by 0.065, so that is what rounding alone does to this model; int8
activations add about 0.02. The 0.101 was two chunks' spread: over six, decode and prompt are level. No kernel fault. Residual
activations would take the 0.02 back; left off, as their cost in speed was not measured.

## Run 13 - 2026-12-23 17:51

**Question:** does the ternary GGUF run on the CPU, and with its experts offloaded?

**Command:** `serve --cpu`, 12 then 48 greedy tokens; `perf record` on the server.

**Finding:** 12 tokens did not finish in 90 s. The CPU had no ternary dot, so every routed expert was dequantized whole. With one,
48 tokens still took 64.6 s and the profile showed the same fallback: the CPU experts took only plain activations, and Maple's
SwiGLU is clamped. DeepSeek V4 and GLM-5-Next clamp too, and Kimi K3 and Inkling 2 cap theirs, so none of their GGUF experts
could run on the CPU or be offloaded. With both fixed, 48 tokens take 5.5 s (i7-10700K, the machine busy with other builds; load 32).

| Maple TQ1_0 against llama.cpp, 2 chunks | mean KLD |
| --- | --- |
| CPU prompt | 0.0635 |
| CUDA decode, unquantized cache | 0.1011 |
| CUDA decode, q8 cache | 0.0904 |
| CUDA decode, q3 cache | 0.2519 |

Offload turns an `auto` cache into q3, which wrote "Notre-Diemond" here; the unquantized cache gives clean text with the same
offloaded experts. The first test with two ternary types also failed: "8 Tq2_0 experts of 512x256 overflow the expert stack". The
prompt staging was sized once a process, so a second offloaded model with larger experts failed its first long prompt.

**Implies:** the CPU experts take every GLU the CUDA kernels take, the staging grows, and Maple keeps its cache's dtype under offload.

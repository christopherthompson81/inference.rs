# Vulkan BF16 activations (#1299)

Vulkan's kernels take F32 activations, where CUDA runs BF16. On an offloaded MoE model that is what still separates
the two backends' memory after #1294 (`vulkan_memory_investigation.md`, Runs 10-11): a prompt's working set about
twice CUDA's, and the file's unquantized layer tensors stored F32.

Plan:
1. `--dtype bf16` correct on discrete Vulkan, widening at the edges of kernels that take F32 only: Qwen3-8B (plain
   attention), Qwen3.5-0.8B (GDN), then Qwen4 (hyper-connections, QSA, MoE). KLD against a Vulkan F32 base, CUDA
   BF16 as the yardstick.
2. Native BF16 reads and writes, kernel family by family, in the order the kit profiler ranks what the widening
   costs.
3. Unquantized layer weights in BF16.
4. BF16 the auto dtype on discrete Vulkan once it is no slower and its KLD matches CUDA's; iGPUs stay F32.

## Run 1 - 2026-12-14 23:44

Question: what fails first with BF16 activations on Vulkan today? Master f12c80e24, `serve_peak.sh` with
`--vulkan --dtype bf16`, Qwen4-35B-A3B UD-Q5_K_S offloaded, 40K prompt, chunk 1024.

Loads (212 slots, same after-load VRAM as F32: 21,495 MiB, so nothing stored is smaller), then the first step fails:
`reshape_and_cache: Vulkan caches are f32, f16, quantized or NVFP4, without K/V scales, got BF16`. The main cache is
q3; the BF16 one is QSA's indexer key cache (`qsa.rs` `write_rows`), which takes the activation dtype.

Qwen3-8B Q4_K_M fails the same way on its main cache: `PagedAttention KV cache type is auto (BF16)`.

## Run 2 - 2026-12-14 23:49

Changes: `cache_activation_dtype` gives an F16 cache for BF16 activations on Vulkan (as for F32; its attention kernels
read f16 caches); the cache write and the prompt and decode attention widen BF16 inputs and narrow their outputs back
(`widened`). The quantized matmuls already decline BF16 input (`mat_vec` returns `None`), so they take the generic
fallback.

`small_gen.sh` (serve, greedy 200 tokens on a 25-token and a 2,858-token prompt, VRAM every 100 ms), Qwen3-8B Q4_K_M:

| run | decode tok/s | 2.9K prompt tok/s | peak over load |
|---|---|---|---|
| Vulkan F32 | 125.5 / 124.2 | 2,934 | 1,163 MiB |
| Vulkan BF16 (widening) | 92.5 / 87.6 | 2,704 | 651 MiB |
| CUDA BF16 | 144.5 / 141.4 | 4,869 | 458 MiB |

Runs; the working set already near CUDA's. Decode 26% slower: the fallbacks.

## Run 3 - 2026-12-14 23:54

Question: what does BF16 cost in accuracy on Vulkan? `quantize kld --resident` gained `--dtype` (it forced auto).
Base: Qwen3-8B Q4_K_M on Vulkan F32, wikitext-2 test, 12 chunks of 2,048 (`kld_small.sh`).

| scored as | mean KLD | median | p99 | same top | PPL |
|---|---|---|---|---|---|
| Vulkan F32 (self) | 0.00000 | 0.00000 | 0.0000 | 99.99% | 8.4512 |
| Vulkan BF16 | 0.00041 | 0.00013 | 0.0040 | 99.17% | 8.4653 |
| CUDA BF16 | 0.00195 | 0.00066 | 0.0187 | 98.14% | 8.4672 |
| CUDA F32 | 0.00187 | 0.00061 | 0.0172 | 98.35% | 8.4631 |

BF16 on Vulkan moves the logits a fifth as far as the backends already differ from each other: numerics are not the
obstacle. Next: what the fallbacks cost (profiler), then Qwen3.5-0.8B.

## Run 4 - 2026-12-14 23:55

Question: where does BF16 decode lose its 26%? `VULKAN_KIT_PROFILE=1`, `small_gen.sh` on Qwen3-8B Q4_K_M, the 5 s
window over decode.

Every fused kernel declines BF16, so its op runs as the generic one: each RoPE is `map_bf16` Mul/Add/Sub plus
`copy_b16` and `index_b32` (8,972 to 17,944 dispatches each in the window), each norm a lone `rows_bf16` RmsNorm
(9,096), and every quantized mat-vec first widens its input (`convert_bf16 > quantize_q8_1`: 49,668 `convert_bf16`
dispatches). 287,346 dispatches in 5 s, at ~1-3 us each plus the barriers between them. The matvecs themselves are the
F32 path's (`mat_vecs_q4_k`, the same times).

Order for native BF16: the quantized mat-vec's input (quantize to q8_1 straight from bf16) and output, then the fused
norms (`add_rms_norm`, `residual_then_rms_norm`, `row_norm`), `qkv_norm_rope`, GLU.

## Run 5 - 2026-12-14 23:57

Qwen3.5-0.8B Q8_0 (GDN layers), `small_gen.sh`, same binary as Run 4:

| run | decode tok/s | 2.9K prompt tok/s |
|---|---|---|
| Vulkan F32 | 506.3 / 498.8 | 28,304 |
| Vulkan BF16 (widening) | 246.3 / 158.0 | 4,341 |
| CUDA BF16 | 985.2 / 885.0 | 60,146 |

Runs unchanged; the GDN kernels decline BF16 (`gdn_recurrence` returns `None` unless F32), so the prompt takes the
generic recurrence: 6.5x slower.

## Run 6 - 2026-12-15 00:03

KLD for Qwen3.5-0.8B as Run 3 (Vulkan F32 base, wikitext-2, 12 chunks of 2,048):

| scored as | mean KLD | median | p99 | same top | PPL |
|---|---|---|---|---|---|
| Vulkan F32 (self) | 0.00000 | 0.00000 | 0.0000 | 99.99% | 15.0869 |
| Vulkan BF16 | 0.00127 | 0.00093 | 0.0067 | 97.74% | 15.0929 |
| CUDA BF16 | 0.00123 | 0.00092 | 0.0063 | 97.94% | 15.0810 |

Vulkan BF16 sits where CUDA BF16 does. CUDA F32 does not run this model (`prepare_recurrence_inputs_cuda only supports
f16/bf16`). Writing the base (Vulkan F32) aborted at exit with `corrupted size vs. prev_size while consolidating` after
the base was complete: the heap corruption #1218 tracks, on master's F32 path.

## Run 7 - 2026-12-15 00:08

Qwen4-35B-A3B UD-Q5_K_S offloaded, `--vulkan --dtype bf16`, failures in order and their fixes:
- QSA's pooled keys norm in F32 off CUDA, with the weight in the model dtype (`unsupported dtype for rmsnorm F32`):
  the weight now takes the pooling dtype.
- QSA's GEMM scoring: F32 pooled keys times BF16 queries (`dtype mismatch in matmul`): the queries widen.
- The recurrent pool's row copy moves 32-bit words; one state is a single BF16 value a slot: `copy_rows` gained 16-bit
  units (`copy_rows_halves`, the same SPIR-V under a spec constant), used where a row or offset is not whole words.

Then it runs. 40K prompt (chunk 1024): 34.9 s (F32 14.8 s). Greedy decode, `dec_text2.sh` (1,000 tokens, two prompts):

| run | decode tok/s |
|---|---|
| Vulkan F32 | 122.2 / 121.1 |
| Vulkan BF16 (widening) | 74.1 / 73.3 |
| CUDA BF16 | 122.5 / 121.2 |

All three texts coherent and diverging early, as greedy creative text does under any change; on the second prompt Vulkan
BF16 and CUDA BF16 agree for 214 characters, each with Vulkan F32 for 111. Its peak above load (1,550 MiB) is the
arena's ceiling, not its need (memory investigation, Run 10).

Step 1 done for these three models: BF16 runs on Vulkan, at CUDA's accuracy, slower by what the widening costs.

## Run 8 - 2026-12-15 00:24

Run 7 as a test: `flash_next_vulkan_bf16_scores_as_f32` (tiny Flash-Next at Qwen4's heads, discrete Vulkan) scores the
dense, masked and gathered prompts and a long prompt through decode steps in F32 and BF16, and bounds the mean
|log-prob| difference.

How far is BF16 from F32 on this checkpoint? Scores dumped from the CUDA and the Vulkan test builds (one binary does not
carry both) and compared to Vulkan F32's, 408 positions:

| scored as | mean | median | p90 | max |
|---|---|---|---|---|
| CUDA BF16 | 0.470 | 0.202 | 1.331 | 5.29 |
| Vulkan BF16 (widening) | 0.599 | 0.268 | 1.665 | 5.78 |

The random checkpoint amplifies BF16 rounding on CUDA too; Vulkan's 27% more fits the widening path rounding between
every generic op where CUDA's fused kernels round once. Bound 0.75. By prompt (Vulkan BF16): dense 7 rows 0.213, masked
99 rows 0.317, gathered 299 rows 0.701, decode steps 95 rows 0.365.

Break probes:
- BF16 `paged_decode` returning zeros: passes. It never runs; with BF16 the QSA layers' decode declines its kernels
  (`qsa_rows_attention` returns `None` unless F32) and attends through generic ops.
- BF16 keys zeroed in the cache write: 0.587 / 1.253 / 1.516 / 1.287 by prompt (~1.39 overall): fails.

## Run 9 - 2026-12-15 05:06

Step 2, first family: the quantized matvec reads and writes bf16. `MatVec` gained `x_bf16`/`y_bf16`; `quantize_q8_1`
and `convert_f16` have twins reading bf16 (spec constant `X_BF16`); the decode matvecs store bf16 under a `pc.m` bit
(no twin pipelines for the 51 builds); the tiled, matrix-core and verify builds stage f32 and narrow once. GGUF matmuls
(`qmatmul_forward`, `block_matmul`) pass bf16 through. Test `bf16_matvecs_store_the_f32_sums_rounded`: decode,
verify and prompt rows give the f32 sums rounded, bit for bit (break probe: a truncating narrowing fails it).

`small_gen.sh`, Qwen3-8B Q4_K_M, `--vulkan --dtype bf16` (texts identical to Run 2's):

| run | decode tok/s | 2.9K prompt tok/s |
|---|---|---|
| widening (Run 2 binary, rerun) | 90.7 / 89.9 | 2,706 |
| native matvec I/O | 93.4 / 89.5 | 2,701 |

Barely moved. The profile shows why: `convert_bf16` still runs ~100K times in 5 s (~6 a layer a token), now as other
ops narrowing their f32 outputs (attention's `paged_decode_reduce > convert_bf16`, RoPE's `map_bf16` chain, the
widened cache write) before a matvec reads them; dispatches 352K -> 348K. The matvec's own edges were a small share; the
generic ops between them are the cost. Next: the fused norms and `qkv_norm_rope` in bf16, then attention's q and output.

## Run 10 - 2026-12-15 05:40

The rest of a dense decoder layer's kernels in bf16, each by the profile's next gap (Qwen3-8B Q4_K_M, `small_gen.sh`):

| change | decode tok/s | 2.9K prompt | dispatches in the 5 s window |
|---|---|---|---|
| Run 9 (matvec I/O) | 93.4 / 89.5 | 2,701 | 348K |
| `rms_norm_q8` bf16 (norm + int8 blocks, `rows_half` takes it) | 99.7 / 91.0 | 2,706 | |
| `rope` bf16 (tables in x's dtype) | 104.1 / 99.9 | 2,783 | 293K |
| `add_rms_norm` bf16 | 103.4 / 91.2 | 2,788 | 260K |
| GGUF `quantized_act_type` None on Vulkan | 122.9 / 105.2 | 2,878 | 160K |
| GLU matvec bf16 | 118.1 / 106.3 | 2,881 | 142K |
| cache write and decode attention bf16 (f16 cache) | 124.1 / 119.8, 125.0 / 119.3 | 2,890 | 130K |

The large step was not a kernel: GGUF linears reported F32 as their activation type on Vulkan, so `forward_autocast`
widened every matvec's input and narrowed its output around the native path (`convert_bf16 > convert_bf16 >
quantize_q8_1`). Vulkan now handles the dtype in `qmatmul_forward`, as the CPU does.

The norm rounds its sum and output to bf16 before quantizing them, so the cached int8 blocks are the written row's
(test `a_bf16_norms_blocks_match_quantizing_its_output`; break probe: blocks of the unrounded values fail it). Decode
attention reads a bf16 query and its reduce writes bf16 under push words (`q_bf16`, `o_bf16`), not twin pipelines over
its 14 builds; a quantized cache's query still widens (its Hadamard rotation is f32). Tests: `rope` bf16 against the CPU
(zeroing store probe fails it), `vulkan_bf16_rows_write_an_f16_cache_as_their_f32_values` (shifted read probe fails it),
`vulkan_bf16_decode_rounds_the_f32_queries_output` bit for bit at heads 64/128/256 (zeroing store probe fails it, once
the two callers stopped widening the query themselves: with them the probe passed, the native path never ran).

Alternating pairs, same binary: F32 125.1 / 124.8 and 121.0 / 111.6, BF16 124.1 / 119.8 and 125.0 / 119.3; prompt F32
2,934 / 2,931, BF16 2,890 / 2,890. The 5 s decode window now runs F32's kernel set (130K dispatches, F32 139K).

KLD against the Vulkan F32 base (Run 3's text): mean 0.00055, median 0.00012, p99 0.0040, same top 99.22%, PPL 8.4572
(base 8.4336); the widening path was 0.00041 and CUDA BF16 0.00195. More values round to bf16 where they are made (the
GLU's product, the norm's sum), still a quarter of CUDA's error.

## Run 11 - 2026-12-15 06:01

Qwen3.5-0.8B Q8_0 (GDN) on Run 10's binary, `small_gen.sh` (short decode / 2.9K-prompt decode, prompt tok/s):

| | short | long | prompt |
|---|---|---|---|
| F32 | 502.5 | 498.8 | 28,304 |
| BF16, Run 10 | 402.4 | 254.8 | 3,121 |

The GDN cache's conv state takes the activation dtype, so a bf16 model's conv state is bf16 and the fused Vulkan conv
(which wanted f32) declined, leaving the composite: 69K `copy_b16`, 63K `map_bf16`, 57K `rows_bf16` in a 5 s decode
window. The recurrence and gated norm took f32 inputs, widened and narrowed around each.

Changes, each an `ACT_BF16` twin of its SPIR-V:
- conv step and prompt conv: x, weight, bias, the conv-state pool and out in bf16 (the pool's entries are inputs moved
  as their bits, so a bf16 pool loses nothing the input had). Prompt 3,121 -> 25,777, decode 497.5 / 497.5.
- recurrence: mixed, b, a and its output bf16; the state, a_log and dt_bias stay f32. The chunked prompt path (several
  kernels) still reads f32, widened once a prompt (`GdnRecurrence::chunked`).
- gated norm (and its int8-block build): x, gate, weight and out bf16, the values rounded to bf16 before they are
  quantized, as `rms_norm_q8`'s.

Tests: the conv, recurrence and gated-norm tests run bf16 against the CPU's f32 over the rounded inputs;
`a_gated_norms_blocks_match_quantizing_its_output` checks the bf16 blocks byte for byte. Break probes fail each:
zero bf16 store in the conv step, in the prompt conv, in the recurrence; no rounding before the norm's blocks.

Alternating pairs: F32 495.0 / 497.5 and 510.2 / 500.0, BF16 500.0 / 496.3 and 500.0 / 498.8; prompt F32 27,760 /
28,304, BF16 25,549 / 26,009 (8% behind: the chunked recurrence's widening and the prompt kernels not yet in bf16).
Decode window converts 84.6K -> 3.5K. KLD from the Vulkan F32 base: mean 0.00124, median 0.00092, p99 0.0065, same
top 97.93%, PPL 15.1059 (Run 6: Vulkan BF16 widening 0.00127, CUDA BF16 0.00123).

## Run 12 - 2026-12-15 06:29

The BF16 prompt's remaining gap on Qwen3.5-0.8B (Run 11: 8%). A profile of repeated 2.9K prompts (each with its own
prefix, one output token; `prompt_prof.sh`) put 14.8K `convert_bf16` (380 ms of 5 s) beside F32's kernels: every
prompt matmul stored f32 into a staging buffer narrowed after (`split_k_sum > convert_bf16`), and the chunked
recurrence widened mixed, b and a and narrowed its output.

- The int8 matrix-core prompt matmul (`mul_mmq_cm_*`) stores bf16 itself under a bit of its row count
  (`MMQ_Y_BF16`); the cm2 build's split-K sum has a bf16 twin; only an f32-only build (unsplit cm2, mmc/mmcl, the
  scalar tiles, the matrix-core matvec) still stages, each at its own dispatch. Window converts 14.8K -> 4.1K.
- The chunked recurrence's inputs and scan kernels read and write bf16 (`ACT_BF16`); the widening is gone.

Break probes fail `bf16_matvecs_store_the_f32_sums_rounded` (zero mmq bf16 store; zero split-sum bf16 store) and
`vulkan_gdn_recurrence_matches_the_cpu` (zero scan store; inputs reading the next token's b).

Alternating pairs (prompt / long decode): F32 27,236 / 497.5 and 27,760 / 500.0; BF16 28,304 / 500.0 and 28,029 /
498.8. The prompt is level now. KLD unchanged (mean 0.00124, same top 97.93%): the widening was exact, so reading bf16
gives the kernels the same values. Qwen3-8B: BF16 124.7 / 115.3 and prompt 2,875, F32 123.9 / 123.7 and 2,913.

## Run 13 - 2026-12-15 06:54

Qwen4-35B-A3B UD-Q5_K_S offloaded, `dec_text2.sh` (two 1,000-token greedy decodes), Vulkan F32 122-123 tok/s
throughout. BF16 on Run 12's binary: 88.4 / 87.2. Its profile against F32's, per layer-token (`moe_router_256`
counts one): F32 runs `hyper_q8` 4, `hyper_inject_norm` 2, `hyper` 1.2; BF16 ran 20 `map_bf16` and 19
`convert_bf16` instead, the hyper-connection kernels and their Qwen gate (`on_vulkan`) taking f32 only.

| change | BF16 tok/s | converts a layer-token |
|---|---|---|
| Run 12 | 88.4 / 87.2 | 19 |
| hyper kernels bf16 (`hyper`, `hyper_q8`, `hyper_inject_norm`; GatedAdd in the MoE) | 107.4 / 105.5 | 15 |
| exact Q8_0 matvec bf16 (the hyper reads' mix-down and inject pair) | 112.3 / 110.3 | 4.9 |
| joined router + shared-expert gate product in bf16 too | 118.0 / 113.6 | 3.8 |

The hyper kernels round what they store before a later read uses it: `hyper_q8` quantizes the bf16 value it
writes, `hyper_inject_norm` norms the streams as stored. The exact matvec reads four bf16 activations as a uvec2 at
the vec4 offsets, summing in f32. The joined product was F32-only because `exact_f32_products` keeps f32 matmuls off
matrix cores; a bf16 product runs the dot kernel either way, so joining changes no value, only dispatches (the 1-row
gate alone took one workgroup, 6.4 us).

Tests: `vulkan_hyper_ops_match_their_formulas`, `vulkan_hyper_inject_norm_matches_its_ops` and
`vulkan_exact_q8_0_matvec_keeps_f32_activations` run bf16 against the f32 ops over rounded inputs;
`a_maps_blocks_match_quantizing_its_output` checks the bf16 Mix's blocks byte for byte. Break probes fail them: no
rounding before `hyper_q8`'s blocks, a zero bf16 streams store, swapped bf16 lanes in the exact matvec. The tiny
Flash-Next check (`flash_next_vulkan_bf16_scores_as_f32`) reads a mean |log-prob| error of 0.609 (Run 8's widening
path 0.599, CUDA BF16 0.470).

Left on this model (3.8 converts a layer-token): the MoE router reads f32 logits and the expert matvecs take and give
f32, so the gated shared-expert add runs in f32 with its operands widened and its sum narrowed.

## Run 14 - 2026-12-15 07:07

Qwen4's MoE in bf16: the expert matvecs quantize bf16 activations themselves (`quantize_rows_as`/`quantized_as` for
the decode and tiled builds, a bf16 twin of `moe_gather_f16` for the matrix-core prompt), their route outputs still
f32; the router kernels read bf16 logits (`LOGITS_BF16`), their weights f32. inference-nn's `route_outputs` and
`moe_router_topk` stopped widening.

`dec_text2.sh`: BF16 119.3 / 116.2 and 113.6 / 115.4, F32 123.0 / 121.7 (Run 13: BF16 118.0 / 113.6). The texts keep
Run 13's hashes: bf16 values widen exactly, so the kernels see the same numbers. Converts 3.8 -> 2.9 a layer-token;
left: the route combine (an f32 `matmul_f32` of the weights by the route rows, then narrowed), the quantized cache's
query widening on the attention layers (its Hadamard rotation is f32), QSA's indexer keys.

Tests: `vulkan_expert_matvecs_match_the_dequantized_experts` (every type, decode and prompt routes) and
`the_vulkan_router_routes_as_the_cpu_does` (every score and weight function) check bf16 input gives exactly what its
f32 values do. Break probes fail them: the bf16 gather's pair swapped, the router reading the neighbouring logit.

## Run 15 - 2026-12-15 07:09

`serve_peak.sh inference.bf12 "--vulkan --dtype bf16"` and `"--vulkan"`: Qwen4-35B-A3B UD-Q5_K_S offloaded, the 40,208-token
prompt. BF16 14.5 s, F32 14.88 s (Run 7: BF16 34.9 s against F32 14.8 s). Peak over load 1262 MiB BF16, 1281 MiB F32:
the prompt chunk's activations are a small part of it. The long-prompt gap from Run 7 is gone; BF16 prompts are level
with F32 or slightly ahead, as on Qwen3.5 (Run 12).

## Run 16 - 2026-12-15 07:30

Question: what is left of Qwen4's BF16 decode gap (Run 14: ~116 against F32 122)? `VULKAN_KIT_PROFILE=1` over
`dec_text2.sh`, F32 and BF16 kernel totals side by side: the largest loss was `matmul_bf16_dot`, the per-output product
over the unquantized weights. It loaded one 16-bit value at a time while `matmul_f32_dot_vec4` loads four floats. The
router (n=257, k=2048) took 8.5 us against F32's 6.0, the 8192-row product 108.9 us against 75.0 (half the bytes),
the 2048-row one 24.6 us against 1.0.

Change: `matmul_bf16_dot_vec4` (and its f16 build), the same shader loading four 16-bit values as a uvec2 when both
operands run along k from four-value boundaries (`contiguous_k`, now shared with the f32 path).

After: router 5.8 us, 8192 rows 56.1 us, 2048 rows 10.5 us. `dec_text2.sh` BF16 117.3 / 118.0 and 121.1 / 119.1, F32
121.8 / 121.6. The BF16 text changed (sums in the four-wide order). KLD unchanged: Qwen3.5-0.8B 0.00124, Qwen3-8B
0.00055. The tiny Flash-Next BF16 log-prob error was 0.609 before this change (Run 13's figure); tolerance stays 0.75.

`vulkan_dot_matmul_rows_match_their_one_row_products` gained a k = 1001 case for the one-at-a-time loads. Break probe:
b's lanes swapped fails it. (Swapping both operands' lanes alike passed, since the dot product is the same.)

## Run 17 - 2026-12-15 07:54

The converts left in Run 16's BF16 profile, ~32 a token, with two fixes:

- BF16 to F16 (the indexer keys and the quantized cache's f16 rows) converted through f32, two dispatches. `convert_bf16.comp` gained a
  mode reading the other 16-bit float (`convert_other_half`), rounding as through f32; `to_dtype` takes it for contiguous
  BF16 <-> F16. Same text (41a9838d).
- The MoE route combine ran an f32 `matmul_f32` (m=1 n=2048 k=8, ~2.3 us) then `convert_bf16` (~2.2 us) a layer. New
  `moe_combine` (one thread a value, the k weighted route rows summed, f32 or bf16 stored) replaces both on Vulkan, for
  F32 layers too: 2.5 us a layer. Same texts in both dtypes (the same sum order).

`dec_text2.sh inference.bf15`, alternating: BF16 122.3 / 120.4 and 121.7 / 120.3, F32 122.0 / 119.4 and 122.4 / 121.5.
BF16 decode is level with F32 on Qwen4-35B-A3B (Run 7: 88 against 122). Converts left ~12 a token, under 1% of GPU time:
f16 cache rows (`convert_half_f16 > paged_rows_write`) and `convert_bf16 > map_bf16 > quantize_q8_1_bf16`.

Tests: `vulkan_half_conversions_match_the_cpu` checks BF16 <-> F16 bitwise against the CPU (break probe: reading the
source as this half fails it); `vulkan_moe_combine_sums_each_rows_routes` (f32 and bf16, decode and prompt rows; break
probe: the bf16 sum scaled by 0.98 fails it). `--lint --vulkan` 186/186.

## Run 18 - 2026-12-15 08:12

Quantized KV caches under BF16 activations. `small_gen.sh` on Qwen3-8B Q4_K_M with `--pa-cache-type q8` before the change: BF16
111.4 / 102.5 tok/s (25-token / 2.9K-token prompts), F32 123.7 / 111.5. A profile normalized per decoded token (the lm_head
matvec counting tokens) put BF16 ~440 us a token over F32: the cache's Hadamard rotation is f32, so a BF16 query widened
before it (`convert_bf16`, 4096 values a layer), attention's output narrowed after it, and K and V widened before the
quantized write (1024 values each); `hadamard_32` itself ran 148 us a token more.

Change: `hadamard_32` builds reading bf16 (the query's rotation) or writing bf16 (the output's unrotation), used by the
paged decode when a BF16 query meets a rotated cache; `paged_cache_write_quant` reads bf16 K/V rows (`ACT_BF16`).
Prefill and QSA rows still widen.

After (`inference.bf16`): q8 BF16 123.2 / 111.4, F32 120.5 / 111.4; q4 three rounds BF16 117.0, 114.2, 113.1 / 111.3,
108.0, 110.9, F32 125.1, 116.8, 117.4 / 111.5, 100.2, 98.0 (this pair drifts ~5% round to round). BF16 texts unchanged:
the bf16 values widen exactly. The 2.9K prompt stays ~2% slower in BF16 (prefill's widening).

Tests: `vulkan_quantized_cache_scores_as_its_dequantized_rows` checks a BF16 query decodes bitwise as its f32 values (output
rounded) and BF16 K/V rows write the same cache units as their f32 values, for q8, q4, q3/q5 and NVFP4. Break probes fail
it: the bf16 unrotation truncating, the rotation reading the neighbouring value, the write reading the neighbouring key.

## Run 19 - 2026-12-15 08:24

The rest of the quantized-cache paths: prefill and QSA's row attention take a BF16 query as Run 18's decode does (the
rotation reading it, the unrotation writing bf16 output), with helpers shared by the three (`rotated_bf16`,
`query_for`, `narrowed_out`). Their callers (inference-nn's Vulkan prefill, Qwen's QSA rows and masked prefill) stopped
widening a BF16 query. QSA rows over an unrotated (f16) cache returns the query's dtype now, as the others do.

`small_gen.sh inference.bf17` Qwen3-8B q8 cache, alternating: BF16 116.3 / 2946 and 122.9 / 2937 (decode tok/s / 2.9K prompt
tok/s), F32 124.9 / 2937 and 118.0 / 2931. Run 18 had the BF16 prompt ~2% behind; now level. `serve_peak.sh` Qwen4-35B-A3B
(auto q3 cache, layer 3 q8): BF16 14.44 s, F32 14.93 s for the 40,208-token prompt.

Tiny Flash-Next BF16 mean log-prob error: 0.609 again (unchanged to four digits since Run 13); its tolerance tightened
0.75 -> 0.66. Real checkpoints' KLD sit at CUDA's (Qwen3.5-0.8B 0.00124 against CUDA BF16 0.00123), so the tiny model's gap
to CUDA's 0.47 was left.

Tests: `vulkan_quantized_cache_scores_as_its_dequantized_rows` adds prefill, `vulkan_qsa_rows_attend_their_kept_cells` the
gathered and masked rows: a BF16 query bitwise its f32 values' output rounded (`assert_bf16_as_f32`). Break probe: prefill's
rotation told the query is f32 fails both. `--lint --vulkan` 186/186.

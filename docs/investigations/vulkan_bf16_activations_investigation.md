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

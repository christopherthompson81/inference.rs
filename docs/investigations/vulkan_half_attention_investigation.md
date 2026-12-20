# Vulkan 16-bit attention investigation (#1323)

#1323 (filed from the op matrix's Run 5 and speed column Run 8 in `backend_coverage_sweep_investigation.md`): Vulkan's
flash attention took only F32 at heads 64 and 128; BF16/F16 at any head and F32 at 256/512 ran eager, 16-bit decode
20-33x CUDA. This log follows what is left of it and closes it.

## Run 1 - 2026-12-17 20:04

**Question:** what do the attention rows dispatch now, and what does each gap cost?

**Commands:**
- `NEXTEST_SUCCESS_OUTPUT=immediate scripts/local_ci.sh --vulkan --filter='test(=op_matrix::vulkan_quantized_op_matrix_matches_its_gap_list)'`
  (the attention cases are part of that matrix; each row lists its kernels).
- `INFERENCE_OP_MATRIX_SPEED_TABLE=... cargo nextest run -p vulkan-kernel-kit -p inference-vulkan -p inference-tensor
  -p inference-paged-attn -p inference-nn -p inference-drafters -p inference --features
  vulkan,vulkan-kernel-kit/device-tests --run-ignored only --no-capture -E 'test(=op_matrix::speed::vulkan_op_matrix_speed)'`
  (`local_ci.sh` has no way to run ignored tests; `NEXTEST_RUN_IGNORED=only` through it ran 0 tests. This is
  `--vulkan`'s own package and feature set, so the build is shared.) 308 s.

**Raw findings (kernels per row, 3090):**
- Decode, every head (64-512) and group: `flash_decode_split_{bf16,f16}` reads the 16-bit operands, then
  `paged_decode_reduce` writes f32 and a `convert_*` narrows it. The only gap is that narrowing.
- Causal prompt and verify, heads 128-512: `paged_prefill_cm2{,_h128,_h512}` (`paged_prompt_attn` writes K/V into an
  f16 paged cache first). Q widened (`widen_f16`/`convert_bf16`), output narrowed after the reduce.
- Prompt d64, bidirectional d64/128, `attn_blocks`: `flash_attn_cm`, which takes Q, K, V widened to f32 and writes f32
  (`vulkan_backend::flash_attn`: "the prompt kernels take them widened (exactly) to f32").
- Eager at every dtype (F32 included, so not listed as F32 gaps): bidirectional d256/512 (`matmul_*_cm64`, `rows`),
  softcap prompt/decode d256 (`matmul_*_cm64` / `matmul_*_dot`), sinks prompt/decode/window d64 (`matmul_*`).
- The paged op matrix (`vulkan-nvidia-paged.gaps`) has no gaps: models on paged attention already run 16-bit natively.

Speed column (us, share of the kit's roofline):

| case | f32 | bf16 | f16 | 16-bit conversion share |
|---|---|---|---|---|
| prompt 2048, head 256 16q/2kv | 1,515 (29%) | 1,616 | 1,656 | 8% |
| prompt 2048, head 128 32q/8kv | 1,471 (30%) | 1,558 | 1,610 | 8% |
| decode 32K, head 256 | 240 (61%) | 208 | 209 | 1% |
| decode 32K, head 128 | 338 (87%) | 214 | 216 | 1% |
| decode 4K, head 256 | 43.7 | 38.9 | 39.1 | 4-5% |
| decode 4K, head 128 | 58.0 | 44.2 | 44.5 | 4% |

Run 8 had 16-bit decode at 9,720 us (head 128, 32K) against CUDA's 297: now 214. `paged_decode_reduce` is 9% of the
prompt and 22-30% of the 4K decodes.

**Implies:** the issue's headline (16-bit eager, 20-33x) is already fixed. What is left: (1) the kernels read 16-bit Q
and write the output's dtype themselves (prefill_cm2's Q, the reduce's output, flash_attn_cm's operands and output),
~8% of a prompt; (2) the eager shapes (bidirectional 256/512, softcap, sinks), which need flash support and are not in
the speed table yet. Start with (1).

## Run 2 - 2026-12-17 20:32

**Question:** with the kernels reading 16-bit Q and writing the output's dtype, which rows close, does anything break,
and what does it save?

**Change:** `half4.glsl` (an operand read four values at a time from f32, bf16 or f16, its type in the offset word's
top two bits) in the four paged prefill mains (cm2, cm, wide, scalar; QSA's rows share the cm2 one and pass f32) and
`flash_attn_cm` (Q, K, V, and its output through `y_half`); `paged_decode_reduce`'s `o_bf16` word now a type (0/1/2).
`PagedPrefill::half`; `FlashAttn::half` now covers the output too, a prompt's only where `supports_half_prompt` (the
matrix-core kernel). Backend: `paged_prefill_in_pieces` binds an unrotated 16-bit query as it is (the model's paged
prompt path as well as `paged_prompt_attn`), `flash_attn` allocates the output in the activation dtype.

**Commands:** `INFERENCE_OP_MATRIX_UPDATE=1 scripts/local_ci.sh --vulkan --filter='test(/matrix_matches|attention|attn|prefill|paged|flash/)'`,
then the speed column as in Run 1.

**Raw findings:**
- Correction to Run 1: the paged op matrix does list gaps (`kv_*` rows; Run 1 grepped only `attn` rows). After: every
  BF16 `kv_*` row closed; the F16 ones lost `convert_half_f16` (the prompt part) and keep `convert_f16,widen_f16`, the
  paged decode kernels' (they take bf16 queries, not f16).
- Main matrix: every BF16 `attn_*` row closed except the eager shapes; F16 decode rows closed; F16 prompt rows keep one
  `widen_f16` (`attn_blocks`, `*_prompt`, `*_verify`). `gemma3_eager` F16 lost `convert_half_f16`.
- Two tests timed out at 120 s in that run (`every_decode_attention_build`, `every_prompt_attention_build`); alone they
  pass in 3 and 9 s, so contention with the matrices running beside them.
- New checks: `every_prompt_attention_build_matches_its_reference` reruns each build over the same queries as bf16 or
  f16 (alternating; the queries now multiples of 1/64, exact in both) and requires the f32 output rounded, bit for bit;
  `fused_vulkan_attention_matches_its_definition` runs each case over bf16 and f16 operands against the f32 call over
  the same rounded values (bit for bit on the matrix-core prompt build, one rounding step for decode's own builds).
  Probes: `half4.glsl` reading bf16 as f16 fails both; the reduce storing the other 16-bit type fails both.
- Speed column (us, before -> after): prompt 2048 head 128 bf16 1,558 -> 1,461, f16 1,610 -> 1,493 (f32 1,522);
  head 256 bf16 1,616 -> 1,467, f16 1,656 -> 1,519 (f32 1,543). Decode 4K head 128 bf16 44.2 -> 42.9; 32K unchanged
  (the conversion was 1%). 16-bit prompts now at or under F32.
- Left in the prompt rows: `copy_b16` 11-12% (the query's `(rows, heads)` transpose before the kernel; F32 pays the
  same as `copy_b32`) and `paged_decode_reduce` 9-10%.

**Implies:** commit this step. Next: f16 queries in the paged decode kernels (the F16 `kv_*` rows), the F16 prompt
rows' remaining `widen_f16`, then the eager shapes.

## Run 3 - 2026-12-17 20:51

**Question:** Run 2 left the F16 `kv_*` rows widening (`convert_f16,widen_f16`): the paged decode kernels, the cache
writes and the quantized caches' rotations took bf16 but not f16. Does giving them f16 close those rows?

**Change:** the decode mains (plain and stream) read the query through `LOAD4` by a type word (`q_bf16` became
`q_type`); the cache writes' `ACT_BF16` became `ACT_TYPE` (0/1/2, new `paged_cache_write_f16_f16` and
`paged_cache_write_quant_f16` builds) reading through `half_bits_to_f32` (new in `half4.glsl`); `hadamard_32`'s HALVES
holds `x`'s type and `o`'s (new `_from_f16`, `_to_f16` builds). `PagedWrite`/`PagedDecode` carry `half: Option<Half>`
for `bf16: bool`, `HadamardHalves` is `From(Half)`/`To(Half)`; the backend's `rotated_bf16` became `rotated_half`.

**Commands:** `INFERENCE_OP_MATRIX_UPDATE=1 scripts/local_ci.sh --vulkan --filter='test(/matrix_matches/)'`, then the
attention/paged filter; break probes with no UPDATE env.

**Raw findings:**
- Closed: every F16 `kv_dense_*`, `kv_q8*`, `kv_q4*`, `kv_q3*` row, and the F16 `attn_prompt`/`attn_verify`/`attn_window`
  rows (their decode step ran the paged decode). 4 gap files, 7 lines added (reworded rows), 85 removed over Runs 2-3.
- Left: `kv_nvfp4_*` at both 16-bit dtypes (an unrotated quantized cache's decode takes an f32 query: the check
  `half && quant` in `decode_plan`, and `paged_decode_quant_rows_main` has no 16-bit read), `attn_blocks_d64_g1`,
  `kimi_linear_*`, `gemma3_eager` and the eager shapes of Run 1.
- Tests: `vulkan_bf16_rows_write_an_f16_cache_as_their_f32_values` and `vulkan_bf16_decode_rounds_the_f32_queries_output`
  now run bf16 and f16 (renamed `vulkan_half_*`). Probes: `half_bits_to_f32` reading f16 as bf16 fails the write test
  (and both matrices, and `gpt_oss_decodes_alike_on_cpu_and_vulkan`); `unpack_half4` reading f16 as bf16 fails the
  decode test at head 64; the rotation storing the other 16-bit type fails the op matrix (`kv_q8_decode_d128` bf16
  1.0, f16 17 off). No unit test covers the rotation's halves; the op matrix does.
- Speed column not rerun: its decode rows run `flash_decode_split`, and the prompt kernels did not change since Run 2.

**Implies:** commit Runs 2-3 as one step. Next: NVFP4 caches' 16-bit query (both dtypes), then the eager shapes.

## Run 4 - 2026-12-17 21:05

**Question:** the NVFP4 cache rows widened at both 16-bit dtypes. NVFP4 caches are not rotated, so can the decode read
the 16-bit query as the f16 cache's decode does?

**Change:** `decode_plan` rejects a 16-bit query only over a rotated cache (was: any quantized one); the backend's
decode keeps the query 16-bit unless the cache is rotated. A first try also gave `paged_decode_quant_rows_main` a
16-bit read: a probe zeroing its type passed every test, as those builds serve only the 2..8-bit caches, always rotated
into f32; reverted.

**Commands:** `INFERENCE_OP_MATRIX_UPDATE=1 scripts/local_ci.sh --vulkan --filter='test(/matrix_matches/)'`, the
attention filter, then a probe forcing type 0 in `paged_decode_main`'s `load_q` under `CACHE_QUANT`.

**Raw findings:** all 8 `kv_nvfp4_*` rows closed (bf16 and f16, decode and verify, heads 128 and 256); the paged op
matrix lists no widened rows now (its f8e4m3 cache rows are errors at every dtype, F32 included: not this issue). The probe fails the op matrix (`kv_nvfp4_decode_d128` bf16 1.1, f16 0.92 off; f32 0.18).

**Implies:** commit. Left from Run 1: `attn_blocks_d64_g1`, the kimi rows, `gemma3_eager` and the eager shapes.

## Run 5 - 2026-12-17 21:12

**Question:** what converts in the rows left (eager shapes, `attn_window_decode_d256`, `attn_blocks`, the eager model
rows)?

**Command:** `mx2/probe.patch` (a backtrace in the Vulkan `to_dtype` under `PROBE_CONVERT`), then
`PROBE_CONVERT=1 NEXTEST_SUCCESS_OUTPUT=immediate scripts/local_ci.sh --vulkan --filter='test(/vulkan_quantized_op_matrix_matches/)'`,
grepping the attention frames. (`INFERENCE_TEST_CASE=attn_` did not narrow the sweep: the whole matrix ran.)

**Raw findings (16-bit -> f32 unless noted, counts over the attention cases):**
- `naive::attention_scores` -> `Tensor::matmul_f32` -> `matmul_as`: 8 from `grouped_sdpa` (`run_attention_noflash`: the
  bidirectional 256/512 and softcap shapes) and 10 from `sinks_attn_unfused`. The eager scores widen Q and K so the
  product sums in f32; the probabilities and V go the same way.
- `sinks::sinks_attn_unfused` itself: 5 from the op matrix's sinks cases, 4 from `PagedAttention::try_regular_prompt`.
- `eager_attention_mask`: the f32 mask narrowed to the layer dtype (f32 -> 16-bit), 4 + 2.
- `paged_decode` closure: 2, the sinks tensor (`to_dtype(f32)`), a head's worth of values.
- `vulkan_flash_attn` -> `flash_attn`: 2, the shapes `supports_half_prompt` refuses (`attn_blocks_d64_g1`, d64
  bidirectional): the non-matrix-core kernel's f32 operands.

**Implies:** the bulk is eager attention's f32 products. Two routes: (a) a matmul taking 16-bit operands and summing to
f32 (no widened copies; every eager shape and the eager model rows at once), or (b) fused kernels for the eager shapes
(sinks in flash_attn_cm's prompt, softcap, heads 256/512 bidirectional), which also drop the score matrix. (b) is the
speed win where those shapes are hot (gpt-oss sinks, Gemma softcap); (a) is the smaller change. Neither shape is in the
speed column yet.

## Run 6 - 2026-12-17 21:39

**Question:** how far are the eager shapes from CUDA, and does routing sinks through the kernels that already end in
`paged_decode_reduce` (which applies a sink score) close the sinks rows?

**Commands:** speed column with new rows (`speed.rs`: sinks at gpt-oss's head 64, 64 over 8 heads; softcap 50 at
Gemma 2's head 256, 16 over 8; bidirectional at 256 (16/16) and 512 (8/8); 2048-position prompts, 4K decodes), on
Vulkan and on CUDA (`cargo nextest run --profile cuda --features cuda --workspace --lib --bins --tests --run-ignored
only -E 'test(=op_matrix::speed::cuda_op_matrix_speed)'`, `--cuda`'s targets so its build is reused).

**Raw findings, before (us, Vulkan f32 / bf16 / f16; CUDA f32 / bf16 / f16):**

| row | Vulkan | CUDA |
|---|---|---|
| sinks prompt h64 | 85,320 / 89,920 / 89,779 | 1,198 / 695 / 929 |
| sinks decode 4K | 728 / 974 / 979 | 591 / 36.5 / 40.7 |
| softcap prompt h256 | 10,312 / 11,236 / 11,169 | 1,609 / 1,070 / 1,281 |
| softcap decode 4K | 310 / 621 / 625 | 124 / 47.8 / 51.9 |
| bidirectional h256 | 4,350 / 5,241 / 5,162 | 3,115 / 2,556 / 2,746 |
| bidirectional h512 | 3,209 / 3,876 / 3,841 | 3,312 / 3,019 / 3,058 |

The sinks prompt was 78% `copy_b32` (the unfused path's copies).

**Change:** `paged_decode_reduce` reads sink scores in their dtype (its `sinks` word their type plus one);
`inference_vulkan::Sinks` on `PagedDecode`, `PagedPrefill` and `FlashAttn` (a decode's); `sinks` on the tensor
layer's `FlashAttn`, `PagedPrefill`, `PagedPromptAttn`. inference-nn: `vulkan_sinks_attn` sends a causal sinks prompt to
`paged_prompt_attn` and a decode (window covering its keys) to the split decode; the model's paged prompt
(`vulkan_paged_prefill`) takes sinks (no longer "not plain") and f16 queries as they are.

**After:** every sinks row closed (`attn_sinks_*`, `kv_dense_sinks_*`), and `llama_paged`/`gemma3_paged`/`ernie4_5_moe_paged`
f16 lost `convert_half_f16`. Speed: sinks decode 42.3 / 39.0 / 39.0 (CUDA 591 / 36.5 / 40.7); sinks prompt 2,961 /
2,918 / 2,939, `paged_prefill_cm_f16` 84% (head 64 at 8 query heads a kv head takes the KHR matrix-core build, not
cm2), still 2.4-4x CUDA. Probe: the reduce reading f16 sinks as bf16 fails the op matrix (`attn_sinks_prompt_d64_g8`,
`attn_sinks_window_prompt_d64_g8` f16 1.1 off) and `gpt_oss_decodes_alike_on_cpu_and_vulkan`.

**Implies:** commit sinks. Next: softcap in the prompt and decode kernels (10x and 6-13x CUDA), bidirectional through
the paged prompt kernels, and the head-64 prompt build (sinks prompt 2.4-4x CUDA).

## Run 7 - 2026-12-18 00:14

**Question:** with softcap in the fused prompt and decode kernels, how far does the softcap row close on CUDA, and what
does carrying a cap cost attention that has none?

**Change:** `softcap.glsl`'s `soft_cap` (cap tanh(s / cap) on a scaled score, masked scores left, the tanh argument
clamped at 15) in every paged prompt, paged decode, split decode and flash kernel, a push word each (0 for none).
`softcap: Option<f32>` on `inference_vulkan::{PagedPrefill, PagedDecode, FlashAttn}` and the tensor layer's
`FlashAttn`, `PagedPrefill`, `PagedPromptAttn`, `PagedDecode`. inference-nn sends a softcap (other than 1.0) through
`vulkan_flash_attn`, `vulkan_sinks_attn` and the paged prompt instead of declining it; `vulkan_paged_prefill`'s "plain"
no longer excludes it; inference-paged-attn's Vulkan decode and the gathered QSA decode take it.

**Raw findings:**

- First cut put the cap inside cm2's `mask_score` (a per-element callback): the same-session A/B (master shaders vs
  these, `INFERENCE_OP_MATRIX_SPEED_TABLE` both ways) had plain prompt kernels slower with no cap at all:
  `paged_prefill_cm2_h128` 1,019-1,051 -> 1,080-1,122 us, `paged_prefill_cm2` 1,131-1,142 -> 1,163-1,188,
  `paged_prefill_cm_f16` 2,453-2,485 -> 2,620-2,634. Moving the cap to its own loop under a uniform `pc.softcap > 0`
  branch helped head 256 but not the rest.
- `attention_against_its_bounds` (the kit bench, master vs runtime check): GQA head 128 512 rows over 16K 3.27 ->
  4.99 ms, over 32K 6.32 -> 9.65 ms (+52%). Register counts (`print_pipeline_statistics`) barely moved (cm2_h128
  214 -> 215, same allocation step), so not occupancy. Decode builds flat (stream, split: 0.99-1.015).
- Odd one: the runtime-check build made Gemma 4 full (cm2_h512) 10% faster than master (3.81 -> 3.46 ms at 4K, 31.02
  -> 28.06 at 32K). Not kept (the twins below are master's code); a lead for the h512 build.
- Fix: the prompt builds compile the cap only in softcap twins (`SOFTCAP_SPECIALIZED`, constant 0 `CAPPED`): 21 twins
  (`paged_prefill*_capped`, `paged_prefill_cm*_capped`, `paged_prefill_cm2*_capped`), picked where the op has a cap.
  Decode keeps the runtime check. After: the bench back to master (head 128 at 16K 3.26 ms, h512 0.98, Qwen4 0.97);
  the speed column's 486 non-softcap rows median 1.000 against master shaders.
- Softcap rows (us, f32 / bf16 / f16): prompt 10,312 / 11,236 / 11,169 -> 2,262 / 2,220 / 2,218 (CUDA 1,609 / 1,070 /
  1,281); decode 310 / 621 / 625 -> 98.6 / 68.2 / 67.6 (CUDA 124 / 47.8 / 51.9). Prompt is 78-79%
  `paged_prefill_cm2_capped`.
- Op matrix: `attn_softcap_prompt_d256_g4` and `attn_softcap_decode_d256_g4` bf16/f16 closed (no widening).
- Tests: the decode and prompt build tests run every build with a cap (0.5, which bends their ~0.5 scores a tenth) as
  well, against an f64 reference that caps; `fused_vulkan_attention_matches_its_definition` adds a cap of 2. Probes:
  `soft_cap` returning the score uncapped failed every decode and prompt build with the cap and none without, and the
  fused test (1.575 vs 1.542); skipping the cap in the twins failed all 21 twins and nothing else.
- Bug on the way: the QSA rows push gained the cap word but `QSA_ROWS_PUSH_BYTES` stayed 16 words; the kit's push-size
  assert caught it in the Qwen4 tiny tests and `vulkan_qsa_rows_attend_their_kept_cells`.

**Implies:** commit softcap. The softcap prompt is still 1.4-2.1x CUDA (the cm2 build's tile, not the cap), and the
16-bit softcap decode 1.3-1.4x. The AMD lists need the four softcap rows closed on the 780M. Next: bidirectional through
the paged prompt kernels, then the head-64 prompt build.

## Run 8 - 2026-12-18 08:46

Question: can bidirectional (encoder) attention take the paged prompt kernels, which already run 16-bit queries at
heads to 512, so the `attn_bidirectional_d256/d512` bf16/f16 rows stop widening to f32 eager matmuls?

Change: each prompt kernel's per-row length `context - rows + pos + 1` becomes `diag + pos`, `diag` a push word:
`context - rows + 1` causally, `context` bidirectionally (rows then run past the context, clamped by the tile end; cm2's
mask clamps it to the context, since its last tile's zero keys would otherwise score 0). `vulkan_flash_attn` tries
`paged_prompt_attn { bidirectional: true }` first for a maskless non-causal prompt with no window.

First try, a `bidirectional` flag selecting the length in `seen_len`: correct, but cm2's per-element mask paid for the
select. `attention_against_its_bounds`, master shaders vs branch alternated twice under the branch's Rust:

| shape | master ms | flag ms | ratio |
|---|---|---|---|
| GQA head 128, 512 rows over 4096 | 1.19 / 1.18 | 1.28 / 1.26 | 1.072 |
| GQA head 128 over 16384 | 3.30 / 3.27 | 4.41 / 4.38 | 1.338 |
| GQA head 128 over 32768 | 6.28 / 6.31 | 8.08 / 8.28 | 1.299 |
| Qwen4 full over 16384 | 4.51 / 4.50 | 4.59 / 4.63 | 1.023 |
| Gemma 4 full (h512) over 16384 | 15.55 / 15.66 | 15.47 / 15.71 | 0.999 |

With `diag` (same arithmetic as master per element, a min in cm2's mask): every shape 0.994-1.004 (head 128 over 16384:
3.32 / 3.29 master, 3.32 / 3.30 branch).

Speed column (`vulkan_op_matrix_speed`, a head-128 bidirectional row added for the run only), master -> branch, us:

| case | dtype | master | branch | kernel |
|---|---|---|---|---|
| bidirectional head128 q16 kv16 ctx2048 | bf16 / f16 / f32 | 2442 / 2443 / 1917 | 1435 / 1444 / 1477 | paged_prefill_cm2_h128 |
| bidirectional head256 q16 kv16 ctx2048 | bf16 / f16 / f32 | 5236 / 5164 / 4350 | 3372 / 3393 / 3458 | paged_prefill_cm2 |
| bidirectional head512 q8 kv8 ctx2048 | bf16 / f16 / f32 | 3877 / 3835 / 3218 | 5141 / 5163 / 5244 | paged_prefill_cm2_h512 |

Head 512 lost 1.3-1.6x to eager matmuls: a full square on cm2_h512 (22% of compute bound causally, Run 7's lead) against
two dense matmuls. `paged_prompt_attn` declines bidirectional heads past 256 (`PROMPT_BIDIRECTIONAL_MAX_HEAD`); with
that, head 512 measured 1.000 and the other 486 rows a median of 1.000. `bnb_nf4_512_rows f32` and
`isq_hqq4_512_rows bf16` swing 0.08x / 11x: an ~8 ms stall that lands on whichever runs first, seen in earlier tables
too, not this change.

Checks: `every_prompt_attention_build_matches_its_reference` gains a bidirectional case per shape (72 rows over 300
positions, all seen). A probe ignoring the flag failed 228 bidirectional cases and no causal one; the op matrix then
read `attn_bidirectional_d128/d256/d512` f32/bf16/f16 as off. The `diag` version first failed cm2 bidirectionally
(error ~1.2e-2, the unclamped last tile), then passed. Gap list: the two `attn_bidirectional_d256_g4` rows close; d512
stays widened.

Next: cm2_h512's rate (Gemma 4 full prompts, then head 512 encoders).

## Run 9 - 2026-12-18 11:33

**Question:** `attn_window_decode_d256_g4` bf16/f16 still widen. Which path does a windowed decode take, and what does
moving it onto the fused decode buy?

**Finding:** a decode under a window took `run_attention_noflash` with the window as an f32 mask (the widening) into
`flash_decode_split` over every key. A decode's window is its last `window` keys, so narrowing K and V to them leaves a
plain decode (`decode_window_keys`, also the sinks decode's, which declined a window short of its keys). The kernel took
contiguous K and V, so the narrowed cache was copied first; `flash_decode_split` gains `key_stride` (the rows a kv
head's keys span) and the tensor layer passes a decode's K and V in place when each head's rows are a run.

Speed column, new row `attention_window_decode_head256_q16_kv8_ctx4096` (Gemma 3's sliding layers, window 1024), us,
bf16 / f16 / f32:

| | time | top kernels |
|---|---|---|
| master (mask, every key) | 68.8 / 68.1 / 95.6 | flash_decode_split 80-90% |
| narrowed, copied | 61.2 / 61.2 / 76.0 | copy 54-59% |
| narrowed, in place | 24.6 / 24.8 / 32.4 | flash_decode_split 85-88% |

The other decode rows held (one f32 head-256 32K read 259.6 against 240.7, then 240.3 on a rerun).

**Checks:** the gap list closes both `attn_window_decode_d256_g4` rows and opens none. Probes: a window ignored (every
key kept) read the row off at f32/bf16/f16; the shader ignoring `key_stride` read it off the same way.

Next: `attn_blocks_d64_g1` (the non-matrix-core prompt kernel's f32 operands) and cm2_h512's rate.

## Run 10 - 2026-12-18 12:43

**Question:** what widens in `attn_blocks_d64_g1` (bf16/f16), and does the prompt test's AMD ring timeout come from a
long submit?

**Findings:**
- `attn_blocks` (a custom additive mask, head 64) runs `flash_attn_cm` natively. The widening was the mask: the tensor
  layer's `flash_attn` converted every mask to f32 before the kernel read it. `flash_attn`, `flash_attn_cm` and
  `flash_decode_split` now read the mask in its own type (`mask_value.glsl`, the buffer bound again as u32 words; the
  kernels' mask word carries the type). The conversion pass is gone from every masked Vulkan flash call.
- Both `attn_blocks_d64_g1` rows close and nothing opens. Probes: reading the other half of each word, and ignoring
  16-bit masks, each read the row off at bf16 and f16. The first probe needed an odd block (31, was 30): with even
  blocks both halves of every word hold the same value, so a swapped half passed.
- `every_prompt_attention_build_matches_its_reference`, all 1008 submits timed on the 3090: the longest is 8.7 ms
  (`paged_prefill_cm_h512_quant`, head 512, group 16, causal), the longest bidirectional one 7.9 ms; the test takes
  ~25 s. The 780M's dmesg shows compute ring timeouts (no page faults). No single submit stands out, so the timeouts
  look like suite contention over the test's longer run (#1411 took it from 756 submits to 1008); asked the laptop
  for the same timings on the 780M.

Left in #1323: `attn_bidirectional_d512_g4` (eager on purpose until cm2_h512 is faster).

## Run 11 - 2026-12-18 14:27

**Question:** why does `paged_prefill_cm2_h512` hold at 22% of its compute bound, and what would close the bidirectional
d512 rows (eager on purpose since Run 8)?

**Speed column with Gemma 4's full head (512, 16 over 1) added, us, bf16 / f16 / f32:**

| row | Vulkan | CUDA |
|---|---|---|
| prompt head512 q16 kv1 ctx2048 | 4,596 / 4,630 / 4,722 (cm2_h512 87%) | 7,856 / 7,568 / 7,742 |
| bidirectional head512 q8 kv8 ctx2048 | 3,902 / 3,863 / 3,229 (eager) | 3,030 / 3,060 / 3,319 |
| decode head512 q16 kv1 ctx32768 | 539 / 563 / 573 | 40,732 / 39,973 / 228 |
| decode head512 q16 kv1 ctx4096 | 91.2 / 91.4 / 94.1 | 1,524 / 1,465 / 47.6 |

At Gemma 4's grouping Vulkan already beats CUDA's prompt (CUDA's 16-bit head-512 decode through this path is 70-180x
its f32: a CUDA gap). Only the group-1 bidirectional shape trails CUDA (cm2_h512 5,141 there, Run 8).

**Pipeline statistics** (`VULKAN_KIT_STATISTICS=1`): cm2_h512 and cm2 (head 256) both sit at 255 registers and spill
(local memory 656 and 304 bytes a thread), shared 48,272 and 48,400 bytes.

**Experiments** (`attention_against_its_bounds`, Gemma 4 full, 512 rows over 4096 / 16384 / 32768, ms):
- master: 3.81 / 15.49 / 31.51 (22%).
- BR 16 for h512 (from 32): no spills (158 registers, 37 KB shared) but 6.70 / 27.08 / 53.63. Each staged tile serves
  half the rows; staging, not the spills, dominates.
- Staging probes (`PROBE_NO_K` / `PROBE_NO_V`, results wrong, time only): no K 3.23 / 13.10 / 26.34; no V 2.37 / 9.57 /
  19.37; neither 1.77 / 6.90 / 13.63 (40 TFLOPS). Staging is over half the kernel, V's the larger part (~1.4 ms at 4K).
- V loaded in place from the cache (a block's V is (dims, position), the column-major B of P V; whole tiles in one block,
  the tail staged): every cm2 build slower, including builds whose tiles never took the direct path (16-position
  blocks): Gemma 4 full 6.14 / 24.40 / 49.29, Qwen4 full 2.37 / 9.44 / 18.61 (was 1.24 / 4.58 / 9.12), head 128 1.33 /
  4.81 / 8.99 (was 1.23 / 3.37 / 6.38). The global-memory `coopMatLoad` compiled in costs the whole kernel. Correct
  (the prompt build test passed). Reverted; patch kept out of tree.

**Implies:** the lever is staging cost, not spills; a global coopMatLoad is not the way on this driver. Left to try: wider
staging loads (16-byte V loads, positions 8 a thread), overlapping the next tile's K staging with P V (shared memory
caps at 48 KB on NVIDIA's Vulkan, so a second buffer does not fit beside V at 512 wide), and K/V staging split by dims
as CUDA's nbatch_K2/nbatch_V2 do.

## Run 12 - 2026-12-18 14:49

**Question:** do wider staging loads cut cm2's staging cost (Run 11's lever)?

**Change tried:** K staged with one 16-byte load a (position, eight dims) instead of two 8-byte ones, and V with 8
positions a 16-byte load (was 4 a thread, 8 bytes) in every non-QSA cm2 build.

**Raw findings** (`attention_against_its_bounds`, 512 rows over 4096 / 16384 / 32768, ms; master rerun in the same
session):

| shape | master | wide, every build | wide, h512 only |
|---|---|---|---|
| Gemma 4 full (h512) | 3.92 / 15.99 / 32.38 | 3.33 / 13.46 / 26.96 | 3.35 / 13.50 / 26.99 |
| Gemma 4 sliding (cm2) | 0.50 / 0.53 / 0.56 | 0.47 / 0.52 / 0.52 | 0.50 / 0.53 / 0.53 |
| Qwen4 full (cm2) | 1.24 / 4.60 / 9.23 | 1.33 / 4.98 / 9.90 | 1.27 / 4.74 / 9.17 |
| GQA head 128 (cm2_h128) | 1.19 / 3.39 / 6.35 | 1.26 / 4.22 / 8.14 | 1.20 / 3.37 / 6.32 |

The wide loads help 512 wide (15-17%) and cost 128 wide (up to 28%) and Qwen4's 256 (8%), so only the h512 build takes
them (`CM2_WIDE_STAGING`). Gemma 4 full now 20 TFLOPS (26% of its bound). Probe: the wide V's two halves swapped failed
16 cm2_h512 cases (plain and capped) in `every_prompt_attention_build_matches_its_reference`.

**Implies:** keep for h512. The group-1 bidirectional shape (cm2_h512 5,141 us at 2048, Run 8) still loses to eager
(3,902) after 15%, so `PROMPT_BIDIRECTIONAL_MAX_HEAD` stays 256. Left: overlap of staging with the matrix work, and K/V
staged by dims halves as CUDA's MMA kernel does.

## Run 13 - 2026-12-18 18:08

**Question (#1422):** gpt-oss's sinks prompt (head 64, 64 query heads over 8) trailed CUDA 4.2x on the KHR build
`paged_prefill_cm_f16`, the one prompt shape with no cm2 build. Does a 64-wide cm2 build close it?

**Change:** `paged_prefill_cm2_h64` and `_h64_quant` (`CM2_HS 64`, BR 64, softcap twins too): cm2's kernel is generic in
head width, and sinks apply in `paged_decode_reduce`, which cm2 already ends in. The bounds bench gains gpt-oss's full
and 128-key sliding attention.

**Raw findings** (`attention_against_its_bounds`, 512 rows, ms):

| shape | build | 4096 | 16384 | 32768 |
|---|---|---|---|---|
| gpt-oss full | cm_f16 (master) | 2.60 (12.4 TFLOPS) | 10.35 | 20.95 (13.0) |
| gpt-oss full | cm2_h64 | 0.85 (37.8) | 3.21 | 6.50 (41.9) |
| gpt-oss sliding 128 | cm_f16 (master) | 0.29 | 0.29 | 0.29 |
| gpt-oss sliding 128 | cm2_h64 | 0.17 | 0.17 | 0.17 |

Speed column, `attention_sinks_prompt_head64_q64_kv8_ctx2048`, us bf16 / f16 / f32: master 2,905 / 3,131 / 5,378;
cm2_h64 1,430 / 1,441 / 1,463 (CUDA 689 / - / -). Other rows level. `every_prompt_attention_build_matches_its_reference`
and the QSA cases pass (6/6).

**Implies:** head 64 now trails CUDA 2.1x, like head 128 (2.2x). Every 2048-key prompt row spends 10-19% in
`paged_decode_reduce` and 8-13% in the query copy beside the attention kernel; CUDA's fattn runs neither at that
context. Next: a direct-output path for prompts whose context needs no KV split.

## Run 14 - 2026-12-18 18:48

**Question:** at 2048 keys the prompt runs as one split (2048 rows' partials pass the 32 MB budget), so
`paged_decode_reduce` only normalizes and converts. Does writing the output from the cm2 kernel itself save that pass?

**Check first:** `PREFILL_MIN_SPAN` raised to force one split changed no row (all within 1%): they were one split already.

**Change:** a `direct` push word: with one split on a cm2 build, the kernel keeps each pair's max and sum in shared
memory, computes the reduce's factor (the sink as one more score, `w / (w l + e^(s - M) + 1e-6)`), and writes the
output in its type (f32/bf16/f16) where the partials would go; no reduce dispatch. Sinks bind at binding 6; the prompt
builds' bindings 6 -> 7 and push words 18 -> 23 (the KHR builds ignore the new ones).

**Raw findings** (speed column, us, bf16 / f16 / f32):

| row | before | direct |
|---|---|---|
| sinks prompt h64 q64 kv8 | 1,430 / 1,441 / 1,463 | 1,150 / 1,157 / 1,191 |
| prompt h128 q32 kv8 | 1,414 / 1,425 / 1,475 | 1,240 / 1,250 / 1,309 |
| prompt h256 q16 kv2 | 1,473 / 1,498 / 1,509 | 1,285 / 1,308 / 1,343 |
| softcap prompt h256 q16 kv8 | 2,213 / 2,223 / 2,319 | 2,057 / 2,058 / 2,146 |
| bidirectional h256 q16 kv16 | 3,381 / 3,397 / 3,465 | 3,199 / 3,211 / 3,284 |
| prompt h512 q16 kv1 | 3,919 / 3,944 / 4,050 | 3,592 / 3,609 / 3,728 |

The attention kernel's own time is unchanged (h64: 944 vs 943 us); the reduce is gone. Tests: attention, QSA and
prefill cases 21/21. Break probes: ignoring the sink fails `gpt_oss_decodes_alike_on_cpu_and_vulkan`; swapping the 16-bit
output type fails it and `every_prompt_attention_build_matches_its_reference`.

**Implies:** the query copy (`copy_b16`/`copy_b32`, 8-16%) is next: the prompt reads Q only once, so a strided read in
the kernel could replace it.

## Run 15 - 2026-12-20 12:57

**Question (#1422):** how close can cm2 prompt attention get to CUDA by removing (1) per-element masking/division and
`exp` overhead inside the cm2 tile loop, (2) causal tail-wave imbalance, and (3) the Q/O transposes and temporary paged
cache writes around non-paged prompts (`paged_prompt_attn`), plus testing register/shared-memory levers (>48 KB smem,
`BC = 64`, `HS` slicing, double buffering)?

**Core cm2 kernel experiments (`attention_against_its_bounds`, 512 rows over 4096 / 16384 / 32768, 3090, ms):**
- Baseline (`master`): h64 `0.83 / 3.19 / 6.48` (54%), h128 `1.17 / 3.32 / 6.24` (56%), h256 Qwen4 `1.25 / 4.61 / 9.10`
  (38%), h512 Gemma 4 `3.27 / 13.38 / 26.84` (26%). Pipeline stats (`VULKAN_KIT_STATISTICS=1`): h64 128 regs / 0 B spill
  / 21.3 KB smem; h128 214 regs / 0 B / 23.8 KB; h256 255 regs / 288 B / 48.9 KB; h512 255 regs / 240 B / 48.5 KB.
- **Kept -- interior-tile fast path + precomputed `row_len[BR]` + `exp2` + `inv_cap` + V-overlapped-with-softmax on
  aliased builds + descending-`z` longest-job-first scheduling:**
  - Precomputing `row_len[BR]` removes per-element `(pair0 + r) / group` integer division in `mask_score`, and skipping
    `mask_score` + `zero_masked` on fully unmasked interior tiles (`p0 + BC <= first_seen` and inside window) plus
    `exp2` (Q pre-scaled by `LOG2E`, `store_m` multiplied by `LN2`) and precomputed `inv_cap` gave large wins on h64
    (`0.64 / 2.35 / 4.88`, 73% of 78.4 TFLOPS peak), h128 (`0.77 / 2.66 / 5.22`, 67%), and h256 (`0.98 / 3.63 / 7.40`,
    47%).
  - On h512 (already at 255 regs), compiling the `interior` branch increased spills from 240 to 416 B/thread (3.27 ->
    3.73 ms); `CM2_NO_INTERIOR` kept spills at 240 B and, with `exp2` + staging V before softmax (overlapping V loads
    with softmax under `CM2_ALIAS_KV`), improved h512 to `3.24 / 13.21 / 26.71` ms.
  - Descending-`z` scheduling (`pair0 = (gl_NumWorkGroups.z - 1u - gl_WorkGroupID.z) * BR`) puts the longest causal
    rows in the first wave so the final partial wave runs short rows instead of idling SMs (saved 10-19% on 2048-token
    causal prompts: softcap h256 1,474 -> 1,190 us, prompt h256 1,122 -> 942 us, prompt h512 3,803 -> 3,431 us).
- **Tested and discarded:**
  - Replacing `coopMatReduceNV(em_wide, ...)` with shared `row_l` + `coopMatPerElementNV(o, scale_o)`: hurt h128 (2.67
    -> 3.38 ms) and h256 (3.73 -> 4.08 ms); the driver's broadcast already avoids materializing `em_wide`.
  - `BC = 64` on h64 and h128: blew up registers (h64 128 -> 225, halving occupancy from 4 -> 2 WG/SM; h128 208 -> 248)
    and slowed both by ~35% (h64 2.29 -> 3.21 ms, h128 2.67 -> 3.65 ms).
  - Slicing `HS` in half (`CM2_SPLIT_H` on h256/h512): barely moved spills (h256 256 -> 224 B, h512 416 -> 400 B) and
    slightly slowed h256 (3.73 -> 4.02 ms); the cm2 compiler already tiles the inner MMA dimensions.
  - `coopMatReduceNV(..., add_reduce)` in place of `coopMatMulAdd(pa, ones, rowsum)`: 3-6% slower across h64/h128/h256.
  - Non-aliased >48 KB smem on `flash_prompt_cm2_h512` (68,992 B): NVIDIA's Vulkan driver does compile and run >48 KB
    smem, but exceeding 49,152 B cuts Ampere's 100 KB SM residency from 2 -> 1 WG/SM, slowing h512 1.72x (3.87 -> 6.65
    ms).
  - Double-buffering K+V on `flash_prompt_cm2_h128` (37,632 B smem, 201 regs, 1 barrier/tile): flat (~1%, 874 vs 877 us
    bf16), confirming h128 at 50% of peak is bounded by 2 WG/SM occupancy + cm2 issue rate, not staging latency.

**Layout and contiguous-KV wins (`flash_prompt_cm2` + `head_major`):**
- Added contiguous-KV cm2 prompt builds (`flash_prompt_cm2{,_h64,_h128,_h512}`, specialized on `(CAPPED, KV_TYPE)` via
  specialization constants 0 and 1 so staging carries zero runtime type branches). `paged_prompt_attn` dispatches one
  single kernel directly over `(batch, heads, seq, head_size)` Q, K, V, eliminating `Tensor::zeros` x2, K/V/Q/O
  transposes (`copy_b16`/`copy_b32`), and `paged_cache_write` (14-18% of every 2048-token prompt). On h64/h128/h256,
  V stages row-major and loads via `gl_CooperativeMatrixLayoutRowMajor`; on h512, a 4x8 in-register transpose into
  column-major smem (`CM2_CONTIG_V_COLMAJOR`, `CM2_V_PAD 0`) saved 408 us on bidirectional h512 (4,279 -> 3,867 us),
  matching eager while fully fused and closing both `attn_bidirectional_d512_g4` rows in `vulkan-nvidia.gaps`.
- Added native `head_major` Q/O layout to `paged_prefill` (cm2) and `paged_decode_reduce` (`rows` push word), so real
  paged LLM prefill (`paged_attention.rs`, `qsa.rs`) skips both Q and O `copy_b16` transposes automatically whenever
  Q arrives transposed from `(heads, rows, head_size)`.

**Same-session speed column (3090, 2048-position prompts, us, bf16 / f16 / f32):**

| row | Vulkan (`#1422` start, bf16) | Vulkan (now, bf16 / f16 / f32) | CUDA (bf16 / f16 / f32) | ratio (bf16 / f16 / f32) |
|---|---|---|---|---|
| sinks prompt h64 q64 kv8 (gpt-oss) | 2,905 | 626 / 607 / 652 | 673 / 904 / 1,166 | 0.93x / 0.67x / 0.56x |
| prompt h256 q16 kv2 (Qwen4 full) | 1,481 | 942 / 934 / 1,020 | 959 / 1,211 / 1,471 | 0.98x / 0.77x / 0.69x |
| bidirectional h256 q16 kv16 | 3,393 | 2,276 / 2,267 / 2,451 | 2,479 / 2,682 / 3,042 | 0.92x / 0.85x / 0.81x |
| softcap prompt h256 q16 kv8 (Gemma 2) | 2,243 | 1,190 / 1,170 / 1,373 | 1,048 / 1,258 / 1,574 | 1.14x / 0.93x / 0.87x |
| prompt h128 q32 kv8 | 1,441 | 877 / 874 / 939 | 632 / 851 / 1,113 | 1.39x / 1.03x / 0.84x |
| prompt h512 q16 kv1 (Gemma 4 full) | 4,596 | 3,431 / 3,464 / 3,826 | 2,819 / 3,282 / 3,750 | 1.22x / 1.06x / 1.02x |
| bidirectional h512 q8 kv8 | 3,902 | 3,867 / 3,849 / 4,642 | 3,175 / 3,375 / 3,738 | 1.22x / 1.14x / 1.24x |

**Assessment:** Vulkan now beats CUDA on 3 of 7 prompt shapes in bf16 (4 of 7 in f16, 5 of 7 in f32) and sits within
1.14x-1.39x in bf16 (1.03x-1.14x in f16) on the remaining shapes. What remains on bf16 h128 (1.39x) and h512 (1.22x)
is the structural floor of `NV_cooperative_matrix2` (205-255 registers -> 2 WG/SM, plus ~8-14 KB driver reduction
scratch) versus CUDA's hand-tuned PTX FlashAttention-2 with 99 KB opt-in shared memory.

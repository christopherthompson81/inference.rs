# Qwen4 NVFP4 KV cache investigation

Issue #1149: vLLM serves Qwen4-35B-A3B's QSA layers with an NVFP4 KV cache, which the model is trained for. Does that
format beat our quantized caches (q4/q8 with a 32-wide rotation) on this model?

## Run 1 - 2026-12-08 05:00

Question: what exactly is the format?

Source: vLLM main, the Qwen4 path rather than its generic NVFP4 writer: `_store_qat_row` in
`vllm/models/qwen4_exp/nvidia/ops/qsa_nvfp4.py` (PR #71659, merged 2026-12-04), its readers (FlashInfer on SM89/90/10x,
`ops/qsa_nvfp4_triton.py` on SM12x, PR #72087) and the indexer (`nvidia/qsa_indexer.py`). Neither the model repo nor
transformers ships a fake-quant reference; the name ("QAT"), the guard ("QSA QAT NVFP4 KV cache requires
Qwen4MoeForConditionalGeneration") and a trainer reporting bit-identical vLLM/Megatron logprobs with NVFP4 KV are the
evidence it is what the model was trained against.

- K (after its RMSNorm and partial RoPE, rounded to bf16) and V, each head vector (256) as 16 groups of 16
- scale per group: `e4m3(clamp(amax * (1/6), 2^-9, 448))`; no second-level or per-tensor scale (unit k_scale/v_scale)
- values: E2M1 codes by comparing |x| with the decoded scale times the midpoints 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5
  (alternately > and >=: round to nearest even), sign from the float's sign bit; two codes a byte, even dim low
- row: [K data 128 B | K scales 16 B | V data 128 B | V scales 16 B] per (token, KV head): 4.5 bits a value
- no rotation; Q stays bf16; attention dequantizes in the kernel (E2M1 x E4M3 is exact in f16)
- the indexer's pooled keys: plain e4m3, no scale (RMSNormed before); its raw key cache stays bf16

Same size as our q4 (4 bits + an f16 scale per 32). The difference is the grid (non-uniform E2M1 against a uniform
midpoint grid), the group (16 against 32), the scale type (e4m3 against f16) and no rotation.

Next: simulate each type in the QSA layer (K/V quantized and dequantized after RoPE, before attention and the cache,
as training saw it) and score KLD against the BF16 base.

## Run 2 - 2026-12-08 05:40

Question: at 512 tokens, what does each 4.5-bit format cost against no quantization?

Command: a temporary `INFERENCE_KV_FAKE=<type>` in the QSA layer (head dim 256: the main K/V, not the indexer) that
quantizes and dequantizes K and V after RoPE, before attention and the cache, so every read of them sees the type
(as training saw NVFP4); `inference quantize kld -m Qwen4-35B-A3B-R5.gguf --kld-base llama-bf16-wikib-c512-ch40.kld`
(BF16 reference, 40 chunks of 512, 10,200 positions).

```
K/V             mean KLD   delta     median    p99      same top   PPL (base 7.5550)
none            0.03798    -         0.01302   0.4146   92.30%     7.5137
q8 (ours)       0.03818    +0.0002   0.01288   0.4170   92.52%     7.5822
nvfp4 (vLLM)    0.04656    +0.0086   0.01602   0.5095   91.56%     7.5564
q4 (ours, H32)  0.04669    +0.0087   0.01588   0.5254   91.48%     7.5726
q4, no rotation 0.04567    +0.0077   0.01604   0.4782   91.85%     7.6019
```

Finding: at 4.5 bits a value NVFP4 and our q4 cost the same (+0.0086 against +0.0087), and the rotation does not help
here (without it +0.0077); q8 is free. PPL moves by noise at this sample. The reference is BF16 K/V, which is not the
model's trained setting either, so this cannot show NVFP4 closer to what the model expects; it shows it no closer to
BF16. At 512 tokens every QSA layer attends densely (budget 2,048); longer chunks next.

## Run 3 - 2026-12-07 12:30

Question: does the real NVFP4 cache (#1149: write/gather kernels byte-exact with a CPU reference of vLLM's
`_store_qat_row`, fattn decode/prefill reading it, `--pa-cache-type nvfp4`) serve Qwen4 correctly and at speed?

Command: `serve` UD-IQ4_XS, plain decode, 6 greedy prompts, `--pa-cache-type nvfp4 | q8 | q4`.

```
cache   tok/s (6 prompts)                 VRAM
nvfp4   134.7 132.3 135.5 132.3 136.0 136.5   23746 MiB
q8      135.3 134.5 138.2 131.9 134.7 135.1   23744 MiB
q4      135.0 134.9 137.5 132.7 136.4 137.4   23742 MiB
```
Decode speed is level across the three; the text is coherent. The first NVFP4 run logged `Failed writing a recurrent
prefix to the disk store: named symbol not found`: no `index_select` instance for i16 data (the NVFP4 cache dtype).
Added `is_{i64,u32,u8}_i16`; the rerun logs no failures.

## Run 4 - 2026-12-07 12:45

Question: what does `quantize kld --resident --pa-cache-type <t>` read for R5 against the BF16 base?

```
none   0.03842   q8 0.03842   q4 0.03842   nvfp4 0.03842    (every digit equal, PPL 7.5817 each)
```
Finding: the flag measures nothing here. Below QSA's dense context (2,048) the QSA layers attend as ordinary prompt
attention over the fresh K/V, never reading the cache back (the known limit of prompt scoring, noted in the KV quant
work; the flag was added for Inkling 2, whose attention always reads its cache). Fix for NVFP4 only, since it is the
model's trained format: prompt attention over fresh rows reads them through `nvfp4_round_trip` (bit-equal to what the
cache gathers back, idempotent; the write still quantizes the unrounded rows). After it, R5 `--pa-cache-type nvfp4`
reads 0.04636 against the BF16 base, as Run 2's simulation (0.04656).

Next: a base with NVFP4 K/V. The BF16 GGUF (111 GB) does not fit this machine (Run 69 of the Qwen4 doc); the
established near-BF16 base is BF16 with Q8_0 experts (q8exps, ~0.001 from BF16), scored with the `perplexity`
example. Write `q8exps-nvfp4kv-wikib-c512-ch40.kld` from it with `--pa-cache-type nvfp4`, then score R5, R4 and
UD-IQ4_XS with NVFP4 K/V against it, and with unquantized K/V against the plain q8exps base.

## Run 5 - 2026-12-07 15:10

Question: with NVFP4 K/V on both sides (the model's trained setting), do the recipes sit closer to the base? That is,
did the recipes' KLD come from comparing against the wrong K/V type?

Command: the `perplexity` example (cuda, dev). Base: BF16 with Q8_0 experts (q8exps, copied back from the external
drive; ~0.001 from BF16), `--kld-base-write q8exps-nvfp4kv-wikib-c512-ch40.kld --kld-ctx 512 --kld-chunks 40
--moe-expert-cache 64 --pa-cache-type nvfp4` (2 min). Each recipe `--moe-expert-cache 128 --pa-cache-type
nvfp4|none --kld-base <base>`, the same 40 chunks of 512 of wiki_b.

```
model     K/V     base K/V   mean KLD   median    p99      same top   PPL (base)
q8exps    nvfp4   none       0.03752    0.01268   0.4046   92.90%     7.5901 (7.5428)
R5        none    none       0.03874    0.01279   0.4170   92.38%     7.5443 (7.5428)
R5        nvfp4   none       0.04488    0.01618   0.4880   91.40%     7.5480 (7.5428)
R5        nvfp4   nvfp4      0.04570    0.01677   0.4568   91.52%     7.5328 (7.5766)
R4        none    none       0.04643    0.01672   0.5123   91.25%     7.5761 (7.5428)
R4        nvfp4   none       0.05551    0.01939   0.6468   90.83%     7.6087 (7.5428)
R4        nvfp4   nvfp4      0.05592    0.02068   0.5932   90.43%     7.5991 (7.5766)
UD-IQ4_XS none    none       0.06498    0.02294   0.7048   89.74%     7.5598 (7.5428)
UD-IQ4_XS nvfp4   nvfp4      0.07200    0.02607   0.7467   89.29%     7.5627 (7.5766)
```

Findings:
- No. Matching NVFP4 on both sides does not shrink any recipe's KLD (R5 0.0387 -> 0.0457, R4 0.0464 -> 0.0559,
  UD 0.0650 -> 0.0720); the weight error and the K/V error stack (sub-additively), and the ranking R5 < R4 < UD holds
  either way. Qwen4's weight-quantization KLD is real, not an artifact of the reference's K/V type.
- NVFP4 K/V alone moves the near-BF16 model by 0.0375, as much as R5's weights, and raises its PPL 7.5428 -> 7.5901.
  QAT made the model tolerate NVFP4, not prefer it: unquantized K/V is the same computation without the noise.
- The vendor ships a default K/V that drifts this far, so Qwen4's KLD scale runs high in general (sensitive output
  distributions); comparing its absolute KLD against Qwen3.6's 0.014-0.02 overstates how much worse it quantizes.
  Within the model KLD still ranks recipes.
- Limits: 512-token chunks (every QSA layer dense; selection runs from 2,048), wiki text, and KLD/PPL, not task
  accuracy. Rounding fresh K/V in prefill follows the QAT training setting; whether vLLM's prefill reads rounded rows
  is unverified.

## Run 6 - 2026-12-07 15:50

Question: with K/V in pinned host memory (`--pa-kv-on-host`), does a 4.5-bit cache beat q8 by moving fewer bytes over
the bus?

Command: `serve` R5, default sizing, `--pa-kv-on-host --pa-cache-type q8|nvfp4|q4`; a 56,626-token prompt (wiki_b's
first 250,000 characters) once with `max_tokens 1` (prefill), then again prefix-cached for 256 streamed greedy tokens.
The first NVFP4 attempt failed at load: `unsupported dtype I16 for empty_mapped_host`; added the i16 case, and NVFP4
to the tiny host-vs-VRAM test (`flash_next_kv_on_host_decodes_as_in_vram`), which now runs both.

```
cache    prefill 56.6K            decode (prefix cached)
q8       24.7 / 24.6 s (2296)     11.45 / 11.54 ms   (87.3 / 86.7 tok/s)
nvfp4    22.4 / 22.4 s (2526)     11.41 / 11.60 ms   (87.6 / 86.2 tok/s)
q4       22.3 s (2541)            11.19 ms           (89.3 tok/s)
```
Finding: prefill over the host is ~10% faster at 4.5 bits (staging each chunk's prefix copies half the bytes); decode
is level, as Run 99 of the Qwen4 doc predicts (the VRAM block cache already hides the bus). NVFP4 and q4 cost the same
at the same size; the case for NVFP4 is the model's trained format, not speed.

## Run 7 - 2026-12-08 19:30

NVFP4 KV cache on Vulkan: `kv_quant.glsl` takes NVFP4 rows at `bits` NVFP4_BITS (16, as CUDA's cache reports): the
readers (`QUANT_READER`, the matrix-core prefill builds' `QUANT_TILE`) decode a code and its scale through f16 bit
placement (an E2M1 code's 3 bits read as 2^-14 of its value, an E4M3 byte's 7 as 2^-8), and the quantizing write
(`paged_cache_write_quant.comp`) gives each thread four 16-value groups: bf16-rounded inputs, the absmax / 6 scale
rounded to E4M3 (nearest even, subnormals included), codes by nvfp4_quantize's midpoints, an infinite or NaN group's
scale the E4M3 NaN. The cache is HND I16 rows as on CUDA (`cache_engine`'s Vulkan HND layouts take NVFP4 layers), no
rotation (`CacheShape::rotated`), the QSA decode gather copies its 16-bit units; `--pa-cache-type nvfp4` is no longer
CUDA's alone.

Tests: `vulkan_nvfp4_cache_rows_match_the_reference` (the write against nvfp4_quantize byte for byte: scattered
slots, a skipped one, zero, tiny (subnormal scale), wide and NaN groups) and `vulkan_quantized_cache_scores_as_its_
dequantized_rows` with an NVFP4 case (prefill and decode against the dequantized rows).

PPL, Qwen4-35B-A3B UD-IQ4_XS, 12,288-token window (`--llama-cpp-ctx 12288`): F16 7.3519, NVFP4 7.3515, q4 7.3369.
(The first NVFP4 run failed: the Vulkan HND layout only took `Quant` layers, so NVFP4 ones fell to vLLM's 5-D float
layout as I16.) ~8K prefill and 400-token decode, alternated (tok/s):
```
            prefill 8,168 / 7,756        decode
F16         3165 3078 | 3181 3026       104.2 | 96.6
NVFP4       2614 2576 | 2545 2563       100.2 | 97.6
```
Decode level; prefill ~18% slower: quantized caches take `paged_prefill_cm_wide_quant` (the KHR kernel), not the
cm2 one (Run 27 of the Vulkan Qwen4 doc). A cm2 build reading NVFP4 (or any quantized) rows in its staging would
remove that.

Aside, a separate bug: Vulkan perplexity runs with a q4 cache (and buffers spilled to host memory) end in glibc heap
corruption ("corrupted double-linked list", "double free or corruption") at exit about one run in three, on builds
from before today's changes too (#1167's) as well as master; F16 runs did not show it.

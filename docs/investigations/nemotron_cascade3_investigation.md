# Nemotron-Labs Cascade-3 30B-A3B

nvidia/Nemotron-Labs-Cascade-3-30B-A3B: a post-train of NVIDIA-Nemotron-3-Nano-30B-A3B-Base (`nemotron_h`: 23 Mamba-2,
6 attention and 23 MoE layers, hidden 2688, 128 routed experts 1856 wide with 6 active plus a shared one, ReLU^2), the
layout of Nemotron 3.5 Lightning (`nemotron_lightning_cpu_investigation.md`) without its MTP layer. Chat template:
`<think>` reasoning (`enable_thinking`, `truncate_history_thinking`), Qwen3-Coder XML tool calls. Checkpoint (BF16,
59 GiB) in /mnt/data/models/nemotron-labs-cascade-3-30b-a3b. Goals: run it, then a 3090 recipe judged by KLD vs BF16.

## Run 1 - 2026-12-18 20:12

**Question:** does it load and chat on the existing Nemotron-H support?

**Commands:** `scripts/build_cli.sh cuda` (master be2c90ee7); `inference run -m <dir> --isq q4_0 -i "<fibonacci prompt>"`,
then the same with `--pa-context-len 32768`.

**Findings:**
- Without a context length the load fails: "not enough memory is left for the KV cache on Cuda after the weights (0 MB
  available for it)". About 1.4 GiB of desktop use, ~17 GB of Q4_0 weights; the model's own context is 1M (6 KB of
  BF16 K/V a token over its 6 attention layers, 6 GiB at 1M), so a shorter fitted context should have loaded.
- At 32K it loads and answers correctly: reasoning, then a short iterative `fib`. Prompt 33 tokens at 846 tok/s,
  decode 506 tokens at 320 tok/s.

**Implies:** the architecture, template and tokenizer need nothing. Next: why the default load sizes no KV.

## Run 2 - 2026-12-18 20:14

**Question:** why does the default load (no `--pa-context-len`) find no room for the K/V?

**Commands:** the same `--isq q4_0` load with temporary planner logs in `auto_device_map.rs` (removed after) and
`nvidia-smi` sampled every 300-500 ms.

**Findings:**
- It fails in the device-map plan before any weight reaches the GPU (VRAM stays at the desktop's 1.45 GB).
- The plan sizes the weights at 21,298,659,968 bytes; the default memory mode is
  `BestEffortMbAmount { target_mb: 6144 }`. 21.3 GB plus the 1.5 GB post-load reservation passes the ~22.4 GB free,
  so the budget is 0 MB.
- The 32K load peaks at 18.98 GB with the desktop: the process holds ~17.5 GB, weights, cache and reservations
  included. The checkpoint is 31.58 B parameters (29.4 B in routed experts), all BF16: Q4_0 at 4.5 bpw is ~17.8 GB.
- The estimate divides BF16 bytes by `block_pack_factor`, a whole number rounded down: Q4_0's 64 -> 18 bytes a block
  is 3.56, counted as 3 (63.2 GB / 3 = 21.1 GB). Q8_0's 1.88 counts as 1, sized as BF16. `with_source_ends` corrects
  this for the embedding and head only.

**Implies:** an engine-wide over-estimate for every ISQ load (~19% at 4-bit, ~88% at Q8_0), not a Cascade-3 issue.
GGUF loads size from their files, so the recipe work does not hit it. No existing issue.

## Run 3 - 2026-12-18 22:16

**Question:** can we write the BF16 KL-divergence base (WikiText test, 512-token chunks, 40 of them) from the native
GGUF (PR #1435's converter; llama.cpp's BF16 conversion deleted)?

**Commands:** `inference quantize kld -m Cascade-3-BF16-native.gguf --kld-base bf16-wiki-c512-ch40.kld --text
wiki.test.raw` from the GGUF's directory.

**Findings:**
- First try: "Could not find `` on Hugging Face". A bare GGUF filename's parent is `""`, which `quantize kld` passed on
  as the model ID. Fixed as the run path already does it (an empty parent is `.`).
- Second try ran on the CPU (~6 cores, 75 GB RSS, GPU idle) and logged "Collecting Hessians for 164 layers ... (29
  tokens) in 46 pass(es)". The streamed base writer only fires when the model implements `LayerStream`; Nemotron-H
  (the bespoke `granite` hybrid) did not, so the job file was read as 29 tokens of calibration text and the run wrote
  100 GB of Hessians into a directory named like the base. Stopped and deleted.
- The container was not the problem: a GGUF loads through the same normal loader with its tensors bound to HF names,
  and the streamed runners read either container.

**Changes:**
- `LayerStream` for the granite hybrid model (Nemotron-H, Granite 4 hybrids): each block rebuilt on the GPU from the
  checkpoint or another checkpoint of it, run alone over whole sequences (Mamba from zero state, attention over a fresh
  cache); the host load builds no blocks while streaming. A model whose logits are scaled (Granite's
  `logits_scaling`) does not stream, since the runners read the head's logits as they are. Parallel blocks (Falcon-H1)
  bail.
- `LayerStream::checkpoint_layers`: a granite block holds two checkpoint layers (a mixer and the MoE after it), so the
  read-ahead takes the block's checkpoint layers, not its index.
- A base job or base handed to a model that cannot stream now fails, naming `--resident`, instead of collecting
  Hessians over the job file.
- `GgufModelBuilder::with_hessians_out` (the SDK could not stream from a GGUF).
- Tests (CUDA): the tiny Nemotron-H's F32 base streamed from the checkpoint and from its converted GGUF scores against
  the host model at mean KLD ~7.6e-6 (tolerance 2e-5); with the streamed Mamba blocks' output scaled 1.01 it reads
  8.2e-5, so the test sees a 1% error. A first tolerance of 1e-4 passed that break.

**Implies:** rerun the base streamed.

## Run 4 - 2026-12-18 22:37

**Question:** the BF16 base, then Hessians for GPTQ, streamed through the GPU.

**Base:** `quantize kld --text wiki.test.raw` from the native GGUF: 47 s, 40 chunks of 512 (2.7 GB). The BF16 GGUF
scored against it: mean KLD -0.00001, same top 100.00 %, PPL 8.8035 (base 8.7949).

**Hessians:** `quantize hessians -m Cascade-3-BF16-native.gguf --calibration-file eval/exl3-cal/cal.txt` (exllamav3's
mixed calibration, 480 chunks of 1025 tokens, ~492K tokens; not the scored text).
- First two tries: CUDA out of memory in the MoE experts' forward, at layer 8 and then layer 5. nvidia-smi rose to
  20.5 GB inside layer 1 and on to 23.4 GB.
- A temporary probe of the pool's in-use bytes after each 8-chunk batch: an MoE layer grows ~216 MB a batch (44 MB of
  output, ~180 MB of routed inputs pending until the 131K-row flush, then ~1.76 GB of per-expert down Hessians).
  Peak in use ~12.2 GB, far below what the pool had reserved; and with the probe's sync after each batch the run got
  past layer 15 at the same ~9 s a layer.
- Cause: the next layer builds ahead on another thread's stream, and the pool lets one stream reuse another's frees
  only once they have completed. Unsynced, the main thread queues batches far ahead of the GPU, its frees stay
  pending, and the builder's allocations take new memory. Fix: synchronize after each batch in `forward_batched`.
- With it: 3:49, 163 Hessians (5.7 GB), peak 20.0 GB on the device (desktop included), 70 GB host RSS.

**Implies:** recipes next. R1 = routed experts IQ4_XS, other matrices Q8_0 (norms, router, Mamba scalars F32), GPTQ.

## Run 5 - 2026-12-18 22:55

**Question:** R1 (experts IQ4_NL) and R2 (up Q5_0, down IQ4_NL), other matrices Q8_0, GPTQ over the Run 4 Hessians.

- Width probe first: 2688 and 1856 are not multiples of 256, so only 32-value block types fit (Q4_0/1, Q5_0/1,
  IQ4_NL, Q8_0). IQ4_XS, the K-quants and the ik row-scaled types all refuse the rows.
- The first R1 ran at ~1400 % CPU, GPU idle: GPTQ's per-column-block encoder had no IQ4_NL kernel on the GPU, so each
  block went to the CPU quantizer. Added `launch_iq4_nl_encode` (the existing IQ4_NL row kernel's block body, also
  writing the decoded values GPTQ carries). The GPU/CPU GPTQ tests now include IQ4_NL alone and batched over experts,
  byte-equal; a wrong decoded value fails them.
- With it each recipe writes in ~1 min (1:35 including the score):

| recipe | size | mean KLD | median | p99 | same top | PPL |
|---|---|---|---|---|---|---|
| R1 | 17.59 GiB | 0.06278 | 0.02514 | 0.6289 | 89.58 % | 8.8731 |
| R2 | 19.30 GiB | 0.05884 | 0.02373 | 0.5743 | 89.89 % | 8.7879 |

**Implies:** a Q8_0 control, to see the floor.

## Run 6 - 2026-12-18 23:20

**Question:** where is the floor? Everything Q8_0, then one group Q8_0 at a time (the rest BF16), no GPTQ.

- (The machine rebooted during the first try; the all-Q8_0 quantize itself takes ~70 s, GPU-bound.)

| Q8_0 group | mean KLD | median | p99 | same top | PPL |
|---|---|---|---|---|---|
| everything | 0.05697 | 0.01938 | 0.6272 | 90.39 % | 8.7570 |
| routed experts | 0.01626 | 0.00610 | 0.1630 | 94.87 % | 8.7851 |
| shared experts | 0.01649 | 0.00583 | 0.1930 | 94.70 % | 8.7710 |
| ssm_in + ssm_out | 0.04516 | 0.01614 | 0.4754 | 91.23 % | 8.7781 |
| attention q/k/v/o | 0.01430 | 0.00642 | 0.1293 | 94.88 % | 8.8099 |
| token_embd + output | 0.01971 | 0.00649 | 0.2338 | 94.07 % | 8.7844 |

- All-Q8_0 scores about as R1. Attention alone (0.2 % of the weights) costs 0.014: suspicious.
- The attention Q8_0 tensors against BF16 (gguf-py dequantize): relative RMS 0.55 % each, max abs error at the block
  scale. The weights are right.
- Temporary probe: prompt batches through the dequantized weight in F32 instead of MMQ (q8_1 activations): attention
  only 0.01346 vs 0.01430. Activation rounding is not it.

**Implies:** either the model is this sensitive, or our BF16 path is. llama.cpp's own KLD of the same attention-only
file against its own BF16 base on the same text decides it.

## Run 7 - 2026-12-18 23:45

**Question:** is ~0.014 for attention-only Q8_0 the model or our scorer? llama.cpp (4d5cff2d5) `llama-perplexity` on
the same two GGUFs, WikiText-2 test, `-c 512 --chunks 40 -fa on -ot exps=CPU`, its own BF16 base.

- llama.cpp BF16: PPL 8.7821 (base pass), 8.7747 (as the KLD base); ours 8.7949.
- Attention-only Q8_0 in llama.cpp: mean KLD 0.01101 +/- 0.00028, median 0.00458, p99 0.0940, same top 95.68 %.
  Ours on the same file: 0.01430 (MMQ), 0.01346 (F32 compute); median 0.00642, same top 94.88 %.

**Implies:** the scorer is broadly right: Cascade-3 is this sensitive, Q8_0 on 0.2 % of the weights costs ~0.011
in llama.cpp too. Ours reads ~25-30 % higher (median ~40 %); small enough to judge recipes by, worth a look later
(BF16 path precision vs llama.cpp's, or which positions/text are scored).

## Run 8 - 2026-12-19 00:05

**Question:** does keeping every non-expert matrix in BF16 protect the model better than spending the bytes on the
experts? X1 = routed experts IQ4_NL (GPTQ), everything else as stored (BF16 matrices, F32 vectors).

- X1: 19.51 GiB, mean KLD 0.04739, median 0.01893, p99 0.4531, same top 91.11 %, PPL 8.8779.
- Against R1 (same experts, the rest Q8_0) 0.06278 at 17.59 GiB, and R2 (up Q5_0) 0.05884 at 19.30 GiB: the ~2 GiB
  on the non-expert matrices buys 0.015, where ~1.7 GiB on expert up buys 0.004.
- Fits Run 6: Q8_0 on any single non-expert group costs 0.014-0.045 alone, out of proportion to its size (attention
  0.2 % of the weights, 0.014), and the costs are subadditive (sum 0.111, all together 0.057). A greedy sweep that
  moves one group at a time from all-Q8_0 undervalues this: restoring one group while the others stay rounded gains
  little.

**Implies:** refine from X1 (non-expert groups start at BF16 and may step down), cap raised to 21.5e9 B.

## Run 9 - 2026-12-18 23:56

**Question:** refine from X1 (spec: experts up/down in three layer bands, ladder iq4_nl/q5_0/q5_1/q8_0; shexp, ssm_in,
ssm_out, attention, token_embd, output from BF16 down q8_0/q5_1/q5_0), cap 21.5e9 B.

- First try: the embedding and head candidates failed ("this stack does not build its embedding from other
  weights"): Nemotron-H's stream gained `embed_from` / `head_from`.
- Second try, round 1: bands b and c of the experts scored dKLD exactly 0 +/- 0. Candidates name checkpoint layers
  (`blk.N`, 0-51) and the scorer matched them against streamed layers (29 fused blocks), so a candidate was rebuilt
  at the wrong blocks: late ones never, band a and the dense groups in part. Fixed through `checkpoint_layers`;
  test `a_late_layer_candidate_scores_as_its_whole_file` (tiny, candidate vs the whole file within 1e-6; with the
  old match the candidate reads ~1e-7 against ~2.5e-5). Also the pair sort crashed on tied deltas (compared dicts).
- Round 1's single-group numbers before the fix are void; Run 6's per-group table (whole files) stands.

**Implies:** rerun the refine.

## Run 10 - 2026-12-19 00:04

**Question:** the refine from X1 with the candidate fix (23:56 to 00:04, two rounds).

- Round 1 (X1, 20.96e9 B, 0.04739): every expert band one step up helps (up_a -0.0119 +/- 0.0030, up_c -0.0025,
  down_c -0.0018, down_b -0.0014, up_b -0.0012, down_a -0.0003 +/- 0.0028); none fits alone. Down a step: output
  +0.00003 (free), shexp -0.0005 +/- 0.0009, embd +0.0009, ssm_in +0.0017, attn +0.0029, ssm_out +0.0117. Pair taken:
  up_a=q5_0 + output=q8_0.
- Round 2 (21.26e9 B, 0.03552, the recipe's own file): the upward moves still help (~0.001-0.003 each) but none
  fits the remaining 0.24e9 B; downward moves all cost (ssm_out +0.019, embd +0.005, ssm_in +0.003, shexp +0.0017,
  attn +0.0018). Done.
- Result R3: experts IQ4_NL but layers 1-17's up at Q5_0, output Q8_0, every other matrix BF16: 21.26e9 B (19.80 GiB),
  mean KLD 0.0355 (X1 0.0474, R1 0.0628).
- Early layers' up projections carry most of the expert error (0.012 for 0.64e9 B); ssm_out is the most sensitive
  dense matrix.

**Implies:** the cap decides the rest; finer bands in the early layers may pay more per byte.

## Run 11 - 2026-12-19 00:15

**Question:** how much context R3 leaves, and what a quantized KV cache costs.

- `serve` with R3 (21.26e9 B) on the 3090, cache fitted to free memory (22.6 GB in use with the desktop): BF16 KV
  305,792 tokens, q8 575,648, q4 947,040 (model max 1,048,576). Only the 6 attention layers cache K/V (2 KV heads x
  128): 6 KiB a token in BF16; the 23 Mamba layers hold ~50 MB of state whatever the length.
- `quantize kld --resident --decode --pa-cache-type T` against the c512 base:

| KV | mean KLD | median | p99 | same top | PPL |
|---|---|---|---|---|---|
| BF16 | 0.03593 | 0.01496 | 0.3349 | 91.77 % | 8.8460 |
| q8 | 0.03791 | 0.01598 | 0.3429 | 91.54 % | 8.8527 |
| f8e4m3 | 0.06769 | 0.03071 | 0.6134 | 88.76 % | 8.8838 |
| q4 (layer 3 at q8) | 0.22069 | 0.10713 | 1.7713 | 80.12 % | 9.6411 |
| q3 (layer 3 at q8) | 0.40964 | 0.22478 | 2.9097 | 73.34 % | 11.1591 |

- (Resident BF16-KV decode 0.0359 vs the streamed 0.0355: the decode path's own cost is ~0.0004.)
- q8 costs +0.002; q4 and q3 are far off what they cost Qwen. Monotonic, so likely this model (6 attention layers do
  all the position lookups) rather than a broken kernel; not ruled out.

**Implies:** q8 (576K). Check q8 at long context, where cache error compounds, before calling it.

## Run 12 - 2026-12-19 00:26

**Question:** does q8 KV's cost grow with context? A BF16 base of WikiText in 8 chunks of 8192 (16384 ran out of
memory: a chunk's logits over the 131K vocab are 8.6 GB in f32), then R3 `--resident --decode` through each cache.

| KV | mean KLD | median | p99 | same top | PPL (base 7.4222) |
|---|---|---|---|---|---|
| BF16 | 0.02260 | 0.01029 | 0.1966 | 93.40 % | 7.4715 |
| q8 | 0.02387 | 0.01091 | 0.2003 | 93.10 % | 7.4898 |

- q8 adds 0.0013 (6 %) at 8K, as it added 0.002 (5.5 %) at 512: no growth with context.
- R3's own KLD is lower over long chunks (0.0226 vs 0.0359): the late positions of a long chunk lean on context more
  than on the weights' rounding.

**Implies:** R3 with a q8 KV cache: 575,648 tokens on the 3090 for ~0.024-0.038 KLD.

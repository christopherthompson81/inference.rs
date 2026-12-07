# FlashHead drafting investigation

Issue #1148: a FlashHead-style clustered LM head (arXiv 2603.14591) for drafters. The target verifies every draft, so
an approximate draft head costs acceptance, never output. This log sizes the head's share of a drafting step first.

## Run 1 - 2026-12-07 20:30

Question: what share of a speculative step is the draft head on Qwen4-35B-A3B (CUDA, 3090), for built-in MTP and for
DFlash 2? The head is `output.weight`, Q6_K 248,320 x 2,048 (398 MiB; ~0.55-0.6 ms a full read here).

Command: `q4_bench.sh` (UD-IQ4_XS, 16K context, two prompts x2, greedy, 600 tokens, thinking off) with
`INFERENCE_RS_CUDA_PHASE_TIMINGS=1`; step wall time = request time / steps, the drafter's share = wall less the
target graph's phase time (MTP's drafter is not phase-timed; DFlash's is, `dflash_graph`).

```
config     code / prose tok/s    steps   wall/step   target graph    drafting        head reads/step
plain      133-136 / 136         1956    7.6 ms      7.60 ms         -               -
MTP 1      182, 177 / 138, 142    976    11.35 ms    9.98 ms (2 r)   ~1.37 ms        1 (~0.6 ms)
MTP 3      178, 168 / 130, 134    716    16.5 ms     12.62 ms (4 r)  ~3.9 ms         3 (~1.7 ms)
DFlash 3   234, 237 / 154, 154    644    13.46 ms    11.98 ms (4 r)  1.25 ms         1 (~0.55 ms, 3 rows)
```

Finding: the head is ~11% of an MTP 3 step and ~5% of MTP 1, but only ~4% of a DFlash 3 step, and DFlash 3 is the
fastest configuration by a wide margin (234 vs 178-182 tok/s on code). Even a free MTP head (MTP 3 at ~14.8 ms a step,
~200 tok/s on code) stays below DFlash 3. So FlashHead's ceiling on this model's best setup is ~4% (the one head read
in a DFlash pass, its 3 draft rows probing their own clusters), before any acceptance loss; MTP gains more in share but
does not change which drafter to run. The Qwen3.8 27B ceiling (dflash2 Runs 15-17) was ~3-5% of a step on the same
reasoning.

## Run 2 - 2026-12-07 21:00

Question: the same split on Qwen3.8 27B, the dense target that leans hardest on drafting: recipe A, q3 KV, DFlash 2 at
7 drafts with its q4k drafter (the LAN setup), 16K context, sampled (0.6 / top-p 0.95, seed 7; this model loops under
greedy).

```
config      code / prose tok/s    steps   wall/step   target graph (8 rows)   dflash graph
plain       46.6, 46.0 / 46       1720    21.9 ms     21.91 ms                -
DFlash 7    186, 192 / 107, 113    402    27.7 ms     23.51 ms                3.38 ms
```

The drafter reads the target's Q6_K head (248,320 x 5,120, ~1.04 GB): 1.46 ms a pass (dflash2 Run 15, the same
kernel), ~43% of the draft pass and ~5.3% of a step, against ~4% on Qwen4 (Run 1). The verify's own head read stays
dense (exact output). A FlashHead draft head over 8 rows (7 drafts + anchor) reads the union of the rows' probed
clusters: at ~v/16 a row (the paper's c = 8016, p = 512 scaled to 248K) between ~v/2 (disjoint) and ~v/16 (shared), so
~2.6-5% of a step before acceptance. What decides it is containment and the union, both measurable without the kernel:
cluster the head offline, then a shadow drafter head logging FlashHead's top-1/top-k agreement with the dense head and
the union's size.

## Run 3 - 2026-12-07 21:50

Question: how often would a clustered draft head still hold the dense head's picks on the 27B, and how much of the
head would the draft rows read together?

Clustering (scratchpad `cluster.py`, a throwaway; the engine's own GGUF reader and the GPU belong to a real build):
equal-size spherical k-means over the recipe A head's rows (Q6_K dequantized), 7,760 clusters of 32 tokens, 20
iterations at ~27 s on the CPU; mean cosine to the centroid 0.464 -> 0.516, ~570 tokens a pass placed off their best
32 candidate clusters by the capacity rule.

Shadow (temporary `flashhead_shadow` in `DFlashProposer::finish_proposals`, graphs off so it runs eagerly): per draft
row, the top-p centroids by `h . c`; does the dense head's top-1 (and each of its top-8) fall in a probed cluster, and
what share of the clusters do the step's rows probe together. DFlash 2 at 7 drafts, the q27 bench (code + prose,
sampled), 400 steps of 7 rows:

```
probes p   per row     top-1 held   top-8 held   union read (7 rows)
32         0.41%       95.7%        84.6%        1.1%
64         0.82%       97.4%        91.0%        2.2%
128        1.65%       98.4%        94.5%        4.6%
256        3.30%       98.9%        96.7%        9.1%
512        6.60%       99.4%        98.0%        17.0%
```

The rows overlap heavily: 7 rows at p = 128 would read 11.5% if disjoint, they read 4.6%. Estimate at p = 256: the
head pass reads ~9% of its rows plus the centroids (7,760 x 5,120: ~80 MB bf16, ~40 MB q8), ~0.2-0.25 ms of the
1.46 ms pass, saving ~1.2 ms of a 27.7 ms step (~4.4%). A top-1 miss (1.1% of rows) ends the accepted run there when the
dense pick would have been taken; at ~5 tokens a step that costs ~2% of accepted tokens. Net ~+2-3% (p = 512: misses
0.6%, ~17% read, similar net). Building it needs top-p centroid selection on the GPU and a Q6_K matvec over an index
list of head rows (gathered by token id, so no permuted copy of the head: a second ~1 GB head does not fit the 262K
setup), writing a -inf vocabulary row the selector reads unchanged.

## Run 4 - 2026-12-07 23:30

Question: does a clustered draft head pay on the 27B (DFlash 2, 7 drafts)? Built: `ClusteredHead` (inference-quant),
a `QuantMethod` over the dense head whose forward scores the Q8_0 centroids with the plain matvec, selects each row's
p best clusters (`cluster_select.cu`, a 4-pass radix select into one bit a row a cluster), fills the logits with -inf
and runs `mmvq_gguf_<type>_clusters` (one block a cluster of 32 head rows by token id, reading them once for every row
whose bit is set). `clustered_head::tests` holds it to the dense head on every probed token, -inf elsewhere. The draft
head is wrapped at drafter attach; clusters from Run 3.

Sampled (`q27_bench`, 2 prompts x2, 2 rounds), tok/s code / prose: dense 186-188 / 109-110, p=256 191-193 / 100,
p=512 214-216 / 105-106. Sampled drafts change the realized text (hashes differ), so these compare different outputs.

Greedy, 3 rounds: the prose output is identical in all three (hash 880255c7): dense 101.1-101.7, p=256 104.1-104.6,
p=512 103.0-103.4. The code output differs between dense and clustered (different acceptance changes the verify's batch
shapes, enough to flip a near-tie), so its 191 vs 178-182 again compares different texts.

Phase timer, six greedy prompts (five texts identical between the two):

```
                 draft pass (8 rows)   target graph   steps
dense            3.44 ms               24.32 ms       623
clustered p=256  2.67 ms               24.37 ms       647 (+3.9%)
identical texts: 101.2/103.7, 198.7/193.1, 125.7/126.4, 183.2/183.1, 164.6/164.8 tok/s
```

Finding: about level. The clustered head saves 0.77 ms of the dense head's 1.46 (it still takes ~0.7 ms to read ~9% of
the head, where the bytes alone are ~0.13 ms), and acceptance costs ~3.9% more steps (Run 3 estimated ~2% from 1.1%
top-1 misses). Next: profile the ~0.7 ms (kernel latency vs the select/fill/centroid steps).

## Run 5 - 2026-12-08 00:30

Question: with the clustering made in the engine and the gather kernel tuned, does the clustered draft head pay?

Kernel (`bench_clustered_head`, the 27B's Q6_K head shape, 8 rows, ~9% of the head probed): dense 1,345 us; clustered
490 us at 4 warps a cluster, 357 at 8, 324 at 16 (Nsight: gather 207 us ~450 GB/s, centroid scores 64 us as an MMQ
over the 42 MB Q8_0 centroids, select 37 us, fill 9 us). A wider select block changed nothing.

In-engine clustering (`cluster_head`): equal-size spherical k-means on CUDA, 15 iterations, rows dequantized 4,096 at a
time (Candle's kernels for its types, the GGUF kernels' for the rest), each round placing the unplaced rows in their
best cluster with room, most similar first; 36.7 s for the 27B's head, then read from the user cache
(`draft-heads/<fingerprint>.bin`). Its first run fell back to dense: the GGUF dequantizer table has no standard types
(Candle's has, f32 and f16; IQ4_NL/IQ4_XS/IQ3_S are dequantized on the host by Candle's `QTensor::dequantize`, and MXFP4
has no GPU dequantizer at all). Those three dense-only runs differed by up to 1.5% on identical texts: the noise floor.

Phase timer, six greedy prompts (texts identical except one at p = 512):

```
                 draft pass   target graph   steps          tok/s on identical texts vs dense
dense            3.41 ms      23.95 ms       623            -
clustered p=256  2.50 ms      23.67 ms       647 (+3.9%)    +1.5 +3.2 +0.4 -3.3 +3.3 -0.5 (mean +0.8%)
clustered p=512  2.73 ms      23.68 ms       641 (+2.9%)    +1.1 +2.6 +1.3 -2.2 +2.6     (mean +1.1%)
```

Finding: level within the noise. The head now saves ~0.7-0.9 ms of a ~27.4 ms step (2.5-3.3%), and the extra steps
(2.9-3.9%: DFlash 2's selector reads each position's top-k, and Run 3's top-8 held only 96.7-98%) take it back.
Reading more clusters trades the same way. A drafter that reads the head once per drafted token (MTP: ~11% of an MTP 3
step on Qwen4, Run 1) has three times the head share against a similar acceptance cost; that is where it could pay.

## Run 6 - 2026-12-08 01:30

Question: does the clustered head pay where the head is read once per drafted token? Built-in MTP on Qwen4-35B-A3B
(UD-IQ4_XS, its GGUF's MTP layer, which predates Qwen's 2026-12-07 MTP update), 3 drafts, the head wrapped at MTP
attach (MTP already reads `draft_lm_head`). Clustering of the Q6_K head (248,320 x 2,048) in the engine: 18.9 s.
Six greedy prompts (`q4p_bench`), every text identical across configs; tok/s over all six, per round:

```
round   dense    p=256    p=128    p=64
1       145.8    151.9    167.4
2       145.2    149.9    154.6
3       144.1             148.3    150.2
4       144.3             151.4    146.2
```

Finding: a real gain, +3-5% (p = 128: 148-155 against 144-146 in the three steady rounds; round 1's 167 is an outlier
the other configs do not share), at 64-256 probes alike. One row a step reads ~1.6% of the head at p = 128 where the
dense head reads all of it, three times a step. MTP 3 stays slower than DFlash 2 at 3 drafts on this model (Run 1), so
the gain matters where MTP is the drafter a model has.

## Run 7 - 2026-12-08 03:00

Question: Qwen updated Qwen4-35B-A3B's MTP module on 2026-12-07 ("Update MTP weights (1207)": the three BF16 shards
holding its 31 `mtp.*` tensors; config unchanged; "the main model weights remain unchanged"). How does it draft, and
does the clustered head still pay on it?

The engine now loads a built-in head from a checkpoint directory (`--mtp-checkpoint DIR`, `mtp.checkpoint` in an
engine spec): the head's `mtp.*` tensors read from the directory's safetensors in place of the GGUF's `nextn` block,
quantized to Q8_0 as they load (the GGUF's own head type, which the planner sized it at). Qwen4 UD-IQ4_XS, MTP 3,
six greedy prompts, every text identical across the three:

```
                                    round 1   round 2
old MTP layer (the GGUF's)          146.6     146.2
updated layer (--mtp-checkpoint)    190.8     192.3     +31%
updated + clustered head p=128      203.9     206.2     +7% over the updated layer
```

The update alone is worth +31% here; the clustered head adds ~7% on top (more than Run 6's +3-5% on the old layer:
with more drafts accepted, the head's reads are a larger share of the useful work).

## Run 8 - 2026-12-08 04:00

Question: with the updated MTP layer and the clustered head, how does MTP compare with DFlash 2 on Qwen4? Six greedy
prompts, 2 rounds (tok/s over all six):

```
DFlash 2, 3 drafts                       241.1  242.8
updated MTP + clustered p=128, 3 drafts  207.1  206.5
updated MTP + clustered p=128, 4 drafts  201.5  203.7
```

DFlash 2's texts differ from MTP's (its verify shapes differ), so per prompt: the four 600-token code answers run
253-274 tok/s with DFlash 2 against 218-238 with MTP. DFlash 2 stays ~13% ahead on this model; MTP at 4 drafts is a
little slower than at 3.

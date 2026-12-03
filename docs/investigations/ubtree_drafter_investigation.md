# UBTree drafter for Qwen3.8 27B

Question: does inclusionAI's UBTree drafter (`inclusionAI/Qwen3.8-27B-UBTree`, MIT, rev 57a986e7) beat DFlash 2 at 7
drafts on the 3090 with recipe A?

What it is (read from the SGLang fork in github.com/inclusionAI/ubtree, `srt/speculative/ubtree_*`):

- Backbone: a DFlash (v1) drafter, 5 full-attention layers, hidden 5120, 24 heads / 4 KV heads of 256, block 16
  (anchor + 15 drafts), target layers 5/19/33/47/61; 1.84B parameters in BF16 (3.68 GB).
- Selector (the same residual bigram as DFlash 2's candidate selector, with two additions): top-64 candidates per
  draft position from the target's head; edge score `alpha[d] * unary + lambda[d] * <pred[prev] * W h_d, succ[cand]>`,
  log-softmaxed over the 64. `alpha`/`lambda` are per-depth `exp(log_scale)`; the predecessor/successor codebooks are
  not stored but materialized at load as `silu(E W_in) W_out` over the target's token embedding table `E`
  (`[vocab, 256]` each).
- Tree: best-first over the 15 x 64 x 64 edge lattice to a node budget (the TP8 profile uses 32 nodes with the root;
  the checkpoint default is 65). The target verifies all nodes in one forward with a tree mask; GDN layers need a
  per-node recurrent state (factorized "GDN tree" state, accepted-path commit). Sampled requests sample the target at
  each node and walk the matching child, no rejection sampling.
- Published (TP8 H-class, xhigh thinking, greedy): acceptance 6.55 at 32 nodes vs DFlash2 4.52 at 8 nodes.

On this card a verify row is not free: Run 15 of the DSpine investigation priced 8 rows at 28.9 ms and 16 at 34.2 ms
a step, and found a 16-row tree over DSpine's own candidates never beat the 16-row chain. UBTree's selector is trained
for trees, so its alternatives may be better. Plan: load it as a chain drafter first (its selector's greedy or sampled
path, verified like DFlash 2), then log each step's tree and score it offline against the committed text (exact for
greedy, and for sampled under target-sampling verification) to bound what tree verification would buy before building it.

The published numbers are TP8: the BF16 target and drafter split over 8 data-center GPUs (`--tp-size 8`), each card
reading an eighth of every weight per step, so 32 verify rows cost little more than one. On one 3090 every row reads
the whole quantized target.

## Run 1 - 2026-12-02 20:05

Change (branch feat/ubtree-drafter): `Qwen3UBTreeModel` loads as a DFlash v1 drafter whose candidate selector takes
`ubtree_selector.*`: top-64 candidates, per-depth unary/correction scales (unary on the logits, correction on the
projected hidden), codebooks built on the first prefill from the target's embedding through the two factor MLPs.
Chain drafting only (the selector's greedy or sampled path, verified like DFlash 2). Recipe A, 32K q8 KV, drafter
q8_0, fixed 7 drafts. `cbseq.sh`: six tasks one at a time, 400 tokens, thinking off; accepted drafts per step from
/metrics.

| drafter | sampled 0.7, task 0 | greedy, six tasks: tok/s | greedy accepted/step |
|---|---|---|---|
| DFlash 2 | 182 | 148-196 | 3.73 |
| UBTree chain, selector | 131 | 99-138 | 2.38 |
| UBTree backbone argmax, no selector (diagnostic env) | - | 96-136 | 2.14 |

The selector lifts the backbone 11%, so the selector port is doing something right; the backbone itself drafts far
below DFlash 2 on this text. UBTree runs eager (the paged CUDA graph path skips drafters with a selector), so its
tok/s is low beyond acceptance too. Open: a backbone port mismatch, or a drafter trained on thinking traces
(xhigh) that drafts thinking-off code and prose poorly.

## Run 2 - 2026-12-02 21:00

**Question:** what would tree verification buy? The selector is trained for trees, so its chain undersells it (the
user's point).

Thinking on, greedy, fixed 7 (same harness): UBTree chain 1.83 accepted/step vs DFlash 2 2.29 (80%, against 64%
thinking off): it drafts its training distribution (thinking traces) better, still below DFlash 2 as a chain.

Tree bound: env `UBTREE_TREE_LOG` (diagnostic) writes, at each eager step at 15 drafts, the selector's greedy chain and
the best-first tree to 64 nodes over the 15 x 64 x 64 edge log-probabilities (`ubtree::best_first_tree`, selection
order, so its first N nodes are the N-node tree). `treescore.py` (scratchpad) rebuilds each sequence's committed
tokens from consecutive steps (anchor + accepted chain prefix; 0 conflicts) and scores each tree as the deepest node
whose root path matches them, exact for greedy. Six tasks each, 400 tokens. Node counts include the root, so a tree of
N nodes is an N-row verify.

| accepted/step | thinking off (620 steps) | thinking on (759 steps) |
|---|---|---|
| DFlash 2 chain 7 (Run 1 / above, 8 rows) | 3.73 | 2.29 |
| UBTree chain 7 / 15 | 2.53 / 2.76 | 1.96 / 2.10 |
| UBTree tree 8 nodes | 2.90 | 2.26 |
| UBTree tree 16 nodes | 3.62 | 2.84 |
| UBTree tree 32 nodes | 4.14 | 3.25 |
| UBTree tree 64 nodes | 4.60 | 3.59 |

The tree is worth a lot over UBTree's own chain (32 nodes +50% thinking off, +55% on) and over DFlash 2 on thinking
text (+24% at 16 nodes, +42% at 32). Priced at this card's step costs (DSpine Run 15, recipe A: 8 rows 28.9 ms, 16
rows 34.2 ms; 32 rows not measured, ~45 ms from the 32-row tiled matvec bench) and before any tree attention or
GDN per-node state cost, tokens/s = (accepted + 1) / step:

| | thinking off | thinking on |
|---|---|---|
| DFlash 2 chain 7 (8 rows) | 4.73 / 28.9 = 164 | 3.29 / 28.9 = 114 |
| UBTree tree 16 | 4.62 / 34.2 = 135 | 3.84 / 34.2 = 112 |
| UBTree tree 32 | 5.14 / ~45 = ~114 | 4.25 / ~45 = ~94 |

Finding: on the 3090 a UBTree tree at best ties DFlash 2 on thinking text (16 nodes) and loses elsewhere; the extra
acceptance costs more verify rows than it saves, as in DSpine Run 15. The published gain needs near-free rows (TP8).
Caveats: greedy only; trees scored at the chain's step positions; the UBTree draft (16 rows, 1.84B) is priced like
DSpine's.

## Run 3 - 2026-12-02 22:00 (design, no run)

The user wants a tree verifier as an option regardless (a tree spends rows where a chain's tail stops paying: at 8
rows UBTree's tree accepts 2.90 against its chain's 2.53, and the chain saturates past 11 rows while the tree keeps
growing). How a chain verify runs today, and what a tree changes:

- Staging: drafts sit on the `Sequence` and the next decode forward runs `[anchor, drafts...]` as extra rows
  (`inputs_processor` make_completion_chunk: slots and positions contiguous from the sequence's length). A tree
  stages its nodes in parent-before-child order with their parents; the row index stays the KV slot (base + node),
  while RoPE takes base + depth (`ctx.text_positions` already feeds explicit position ids into Qwen3.5's cos/sin).
- Full attention: `PagedAttention::write_rows` then `attend_selected` (fattn's paged kernels with a per-row mask over
  the cached cells, already used by QSA): the prefix open, the tree tail open only at a node's ancestors and itself.
- GDN: the verify kernel (`gdn_spec_recurrence.cu`) keeps the state in registers and steps row by row, logging each
  row's transition (key, delta, decay) for a lazy commit of the first `keep_rows` on the next step. A tree kernel keeps
  the starting state and, per node, replays its ancestors' logged transitions (each the chain's own `add_scaled`)
  before running the node as the chain runs a row: bitwise the chain's arithmetic along every path. Conv: each node's
  window is its three nearest ancestors, or the conv state past the root.
- Acceptance: walk from the root; greedy takes the target's argmax at the node, sampled samples the target there with
  the sequence's sampler; descend to the child holding that token, else it is the bonus token. No draft
  probabilities, no rejection sampling: the committed text is a target sample either way.
- Commit: move the accepted path's rows to the front (path indices only grow, so in place is safe) in the GDN
  transition log and conv inputs, the full-attention KV slots, and the drafter's captured taps; then the chain's
  `keep_rows` commit applies unchanged.
- Drafter: UBTree builds its edges on the device and the tree best-first (64 candidates, budget from config); DFlash 2
  the same over its stored codebooks.

Milestones: (1) target tree forward on a tiny Qwen3.5 checkpoint, each node's logits equal to the chain forward over
its root path; (2) staging, acceptance and commit, a tiny greedy run with tree drafts equal to plain decode; (3) UBTree
and DFlash 2 tree proposals, then the 27B bench; (4) CUDA graphs for tree steps and kernel speed.

## Run 4 - 2026-12-02 23:40

Tree verification built (branch feat/ubtree-drafter): `--mtp-draft-tree` / `mtp.draft_tree` drafts a best-first tree
of `n_predict` nodes from the drafter's whole block (UBTree's 15 positions x 64 candidates; edges on the device, the
tree on the host). The target runs the nodes as verify rows: RoPE at base + depth, full attention through fattn's
masked paged kernel (prefix + ancestors), GDN through the tree branches of the fused verify and speculative conv
kernels (each node's products with the starting state plus its ancestors' logged deltas; kernel test: every node of
two 12-node trees equals the chain kernel over its root path, conv bitwise). Acceptance walks the tree sampling the
target as plain decode does. Commit rewrites the accepted path's K/V into slots base..base+a (`write_rows`), reorders
the drafter capture and the GDN pending transitions so the chain commit keeps them. Tree steps run without CUDA graphs.

Greedy text against plain decode (3 tasks, 200 tokens; first differing character): tree 260 / 639 / 609, UBTree chain
260 / 98 / 115, DFlash 2 at 7: 260 / 20 / 555: the tree holds greedy output as long as a chain verify does.

`cbseq.sh`, six tasks one at a time, 400 tokens:

| accepted/step (tok/s range) | greedy, thinking off | greedy, thinking on | sampled 0.7, thinking off |
|---|---|---|---|
| DFlash 2 chain 7 (8 rows, graphs) | 3.73 (148-196) | 2.29 (102-146) | 2.82 (106-181) |
| UBTree tree 15 nodes (16 rows, eager) | 3.74 (105-163) | 2.71 (88-108) | 3.60 (98-192) |
| UBTree tree 7 nodes (8 rows, eager) | 2.82 (99-143) | - | - |

Live acceptance matches the offline bound (Run 2: 3.62 at 16 nodes, 2.90 at 8). Sampled is where the tree gains most
(+28% over DFlash 2), thinking text next (+18%). Step time is the loss: ~36 ms against DFlash 2's ~27 ms. Of that, the
16-row width costs ~5 ms on this card (DSpine Run 15/16); the rest is the eager tree step (no target or drafter
graphs) and host work (edges read back, the mask built per step, the commit's host reads). Next: a tiny-model test,
then CUDA graphs for tree steps and the host round trips.

## Run 5 - 2026-12-03 01:00

Tiny-model test (`qwen3_5_text_tiny::hybrid_ubtree_draft_trees_keep_greedy_output`): a tiny Qwen3.5 with 128-wide
GDN heads (the fused verify, whose transition log trees need) and a tiny UBTree (zero final norm, so its candidates
tie to the head's first ids, which the target's greedy replies use, and trees get accepted).

First tried against plain decode: drifts past the 0.06 logprob tolerance. Not the tree: a chain verify on the same
fixture drifts identically (prompt 2 step 7: -0.0835 from plain in both). Then against chain verify, all rounds:
batch 1 exact over 8 steps with accepted paths (so the K/V rewrite, capture and GDN reorders hold), batched rounds
drift. Narrowed: (a) a chain-shaped tree (1 candidate) that never accepts matches the chain at every batch, so the
forward is batch-clean; (b) with prefix caching off, round 2 matches exactly but round 1 does not, in a way that
follows which sequences happened to verify together. The fused GDN verify picks its reduction pairing from
batch x heads, and a tree and a chain accept differently, so they batch different sequences: run-to-run numerics, not
state corruption. The test decodes each prompt alone (same scheduling both runs), 24 tokens, and requires tree steps
(a `speculative_tree` graph-dispatch skip) and accepted nodes: passes.

## Run 6 - 2026-12-03 01:40

nsys, one greedy request, 300 tokens (`profc.sh`, `profsum.py` in the scratchpad), tree 15 nodes against DFlash 2 at 7:

| per step | tree (16 rows) | DFlash 2 (8 rows) |
|---|---|---|
| GPU time | 33.8 ms | 28.5 ms |
| GPU busy share of wall | 86% | 97% |
| kernel launches | ~1875 (eager) | ~1410 (graphs) |
| tiled IQ4_KS matvec | 19.4 ms | 18.2 ms |
| `mul_mat_q` (Q6_K head and drafter at 16 rows) | 5.6 ms | 2.6 ms |
| GDN verify | 2.3 ms | 1.2 ms |
| top-64 over the vocabulary (15 rows) | 1.3 ms | - |
| host-to-device / device-to-host copies | 396 / 43 | 37 / 2 |

The bulk weights barely notice 16 rows (the tiled matvec, +1.2 ms). The step's extra cost: the 16-row output head on
MMQ (no tensor-core config beats it there, DSpine Run 16), the tree's top-64 and GDN, and ~5 ms of host time an eager
step leaves the GPU idle for. First fixes: the commit's per-layer key-bank reads (both banks reordered instead), one
path upload per sequence, per-step attention inputs cached on the step: device-to-host 43 -> 12 a step, busy share
unchanged (launch-bound, not sync-bound). The ranked top-k kernel is the same two-stage kernel (no gain).

Projected with CUDA graphs for tree steps (~34 ms a step): sampled 4.6 / 34 = 135 tok/s against DFlash 2's 130, thinking
greedy 109 against 112. The tree pays on this card only where acceptance gains most (sampled), and by a few percent.

## Run 7 - 2026-12-03 04:30

CUDA graphs for tree steps: the trees ride the graph's metadata buffers (parents, row 0 cells and sequence cells
per device, refreshed each replay with the RoPE positions), the mask is a kernel over those
(`speculative_tree.cu`, checked against the host-built mask), the per-sequence block table a strided copy, and the
model's graph state carries the step whose recorded K/V rows (the graph's own buffers) the commit reads. Tree graphs
capture at their first step, not at startup (a key flag keeps them apart from chain graphs). Fixes on the way: host-
staged metadata rebuilt from its rows dropped the tree (materialization and the replay's update). The commit's GDN
reorder is one batched kernel over every layer (was ~310 small kernels a step).

Profile, one greedy request: GPU busy 86% -> 90%, eager kernels per step 636 -> ~310 (the eager drafter and the
commit's K/V and capture moves left). Host timing: tree drafting 5.9 ms a step (the 15-row head, the k=64 top-k, the
edges), proposing in all 6.8 ms. The top-k cost follows k: with 32 candidates (a config copy) drafting is 4.6 ms and
acceptance holds (greedy thinking off 3.83 vs 3.74 at 64; at 16, 3.58).

`cbseq.sh` (one seed) with 32 candidates, against DFlash 2 at 7 run back to back:

| tok/s, six tasks | tree 15 nodes, k=32 | DFlash 2 |
|---|---|---|
| greedy, thinking off | 119-182 | 148-196 |
| greedy, thinking on (mean) | 110 | 117.5 |
| sampled 0.7, seed 1000 (mean) | 149 | 139.5 |

Sampled with three seeds per task (`cbseeds.sh`, 18 runs, tokens over time): tree 130.0 tok/s at 3.43 accepted/step,
DFlash 2 136.1 at 3.17. The one-seed lead was the seed; across seeds the tree's acceptance edge is +8% and its step
(~34 ms against ~30.6) loses more than that. Where the step's extra time goes: the 16-row verify head and the 15-row
draft head on MMQ (~1.3 ms each over DFlash 2's 8 and 7 rows), GDN at 16 rows (+1 ms), the top-k and edges, and the
eager drafter. Finding: with graphs, the tree is within 5% of DFlash 2 sampled and greedy-thinking and ~15% behind on
greedy code/prose; it does not beat it on this card.

## Run 8 - 2026-12-03 07:00

Speed work on the graph-captured tree step. Timestamped marks on the host phases (per step, sampled, 15 nodes):
the verify forward to the first sampled row 26.8 ms, each further path row 0.18 ms of host sampling, the tree commit
0.86 ms of host launches, drafting 0.7 ms of launches then 4.2 ms waiting on the drafter's GPU work, the edge readback,
tree build and next step's inputs 0.2 ms together. DFlash 2 shows no drafting wait: its drafter runs from a graph with
its tokens on the device, so it overlaps the host.

| change | sampled, 3 seeds: tok/s (accepted/step) |
|---|---|
| Run 7 (15 nodes, k=32) | 130.0 (3.43) |
| tree depth capped at 7: the draft head scores 7 rows, on the tensor-core matvec | 134.8 (3.47) |
| depth 8 | 130.0 (3.38) |
| drafter block cut to the anchor + 7 rows as well | 120.2 (3.01) |
| 11 nodes (12 rows) | 113.9 (2.91) |
| commit gathers each tensor once (one flat row index) instead of per sequence and layer | 135.3 (3.47) |
| target rows sampled on the device in one call (`submit_cuda_topk_batch`) | 130.0 (3.26), dropped |
| DFlash 2 at 7 | 136.1 (3.17) |

Kept: depth 7 and 32 candidates as tree defaults (`TREE_MAX_DEPTH`, `TREE_CANDIDATES`), the gathered commit. The
device-sampled walk was slower (the top-k kernel over all 16 rows costs more than the ~4 host draws a walk makes; greedy
A/B with identical acceptance: 160 vs 165 tok/s on task 0) and its sampled acceptance fell, so it is out.

The output head is not the 16-row cost it looked like: kernel bench on recipe A's Q6_K head, 8 rows on the tensor-core
matvec 1.37 ms, 16 rows on MMQ 1.55 ms. What a 16-row verify adds over 8 rows, per step: the tiled IQ4_KS matvec
+1.5 ms, GDN +1.1 ms, attention and conv +0.5 ms, the heads +0.4 ms, small bf16 copies and matmuls +0.5 ms.

Where it stands (one seed, greedy): thinking on, tree 118.1 tok/s at 2.81 accepted/step against DFlash 2's 117.5 at
2.29; thinking off, tree 120-165 against 148-196. Sampled across seeds: 135.3 against 136.1. With +23% acceptance on
thinking text the tree only ties, because its step costs ~32 ms against ~28.

## Run 9 - 2026-12-03 10:00

Branch perf/tree-verify-speed (after #1109).

GDN tree kernel (`tree_verify_timing`, an ignored bench at the 27B's 16/48 heads of 128, one layer): chain 8 rows
18.5 us, chain 16 29.0, tree 16 44.6 (conv 9.1 of it). The sequential phase looped over every earlier node (skipping
non-ancestors by a zero weight) and the pair phase dotted all 256 node pairs; with per-node ancestor lists (at most
the tree's depth) and the conv loading each node's input once per channel: tree 16 36.7 us (~0.4 ms a step over 48
layers). The kernel case's tree nodes match the chain kernel over their paths to ~1e-9.

Host phases (marks): greedy walks now read every row's argmax in one call (each further row 0.18 -> 0.006 ms); the
tree commit's cache and transition moves are deferred until the drafter has launched (0.47 -> 0.07 ms before the
drafter, though the moved work lands ahead of the draft head, so the step gains ~0.15 ms).

Correction to Runs 7-8's sampled numbers. The kernel change alone (verified exact) moved 3-seed sampled acceptance
3.47 -> 3.18: sampled generations follow rounding, so 18 runs of 400 tokens do not average a build's trajectories
out, and Run 8's sampled rows differ within that noise. Six seeds (36 runs):

| sampled 0.7, 6 seeds x 6 tasks | tok/s | accepted/step |
|---|---|---|
| tree, 15 nodes | 124.6 | 3.16 |
| DFlash 2 at 7 | 137.9 | 3.12 |

The tree's sampled acceptance edge is ~1%, not the 8-28% one- and three-seed runs showed. Why: DFlash 2 drafts by
sampling its selector's distribution and verifies by rejection sampling, accepting a draft with min(1, p/q), which
across a position is sum min(p, q); the tree's nodes are chosen deterministically (best-first) and verified by target
sampling, accepting at a node with the target mass on its children. Greedy is unaffected (deterministic, Run 8's
thinking-on tie at +23% acceptance stands). To make trees pay under sampling, the tree would have to be sampled from
the selector's distribution and verified by multi-candidate rejection sampling (SpecInfer-style: each child accepted
with min(1, p/q), the target residual renormalized after each rejection).

## Run 10 - 2026-12-03 03:45

Question: does a sampled tree, verified by recursive rejection sampling, lift sampled acceptance above the
best-first tree's (Run 9: 3.16 against DFlash 2's 3.12)?

Build: each row's children are drawn without replacement (Gumbel top-m) from softmax(edge log-probs / T) under the
drawn parent; the shape (children per row) is still best-first over the edge lattice, so it never looks at the draws.
The tree carries each row's draft distribution over its children's candidates, and the verifier walks it by recursive
rejection sampling without replacement (Jeon et al.): a child is accepted with min(1, p/q), and on a rejection the
target becomes norm(max(p - q, 0)) and q drops the rejected child. Unit checks: first children follow the edge
distribution (20k trees), and the walk's output matches the target distribution (200k trials, within 0.005).

`T=0.7 SEEDS="1000 2000 3000 4000 5000 6000" cbseeds.sh s6rrs u15t.json` (36 runs of 400 tokens):

| sampled 0.7, 6 seeds x 6 tasks | tok/s | accepted/step |
|---|---|---|
| sampled tree + rejection walk, 15 nodes | 80.4 | 3.14 |
| best-first tree + target-sampling walk (Run 9) | 124.6 | 3.16 |
| DFlash 2 at 7 (Run 9) | 137.9 | 3.12 |

No acceptance gain: every scheme lands at ~3.1-3.2 accepted per step at T=0.7, so under sampling the ceiling is the
drafter's agreement with the target, not how the tree is drawn or verified. The speed loss is the walk building each
visited row's full-vocabulary target distribution on the host (the target-sampling walk samples on the device), which
is not worth moving to the device for no acceptance. Kept on the local branch exp/sampled-tree only; the tree stays
best-first. On this card the tree drafter is a greedy-only option.

## Run 11 - 2026-12-03 04:40

Question: the case for trees was a tree beating a chain from the same drafter, but every bench so far set UBTree's
tree (a backbone ~30% weaker) against DFlash 2's chain. Does a tree over DFlash 2's own drafts beat its chain? The
tree path already drafts from any selector: `d2t15.json` is `q27_fixed7.json` with `draft_tree: true`, n_predict 15
(depth capped by DFlash 2's block of 7). Build: perf/tree-verify-speed (best-first tree, target-sampling walk).

Greedy, `T=0 cbseq.sh` (six tasks, 400 tokens; harmonic mean tok/s):

| greedy | thinking off acc | tok/s | thinking on acc | tok/s |
|---|---|---|---|---|
| DFlash 2 chain, 7 | 3.73 | 166.5 | 2.29 | 115.8 |
| DFlash 2 tree, 15 nodes | 4.07 | 156.9 | 3.46 | 137.4 |
| DFlash 2 tree, 7 nodes | 3.59 | 157.9 | | |

Sampled 0.7, 6 seeds x 6 tasks (`cbseeds.sh`, sum tokens / sum time; chain thinking off from Run 9):

| sampled | thinking off acc | tok/s | thinking on acc | tok/s |
|---|---|---|---|---|
| DFlash 2 chain, 7 | 3.12 | 137.9 | 2.15 | 104.3 |
| DFlash 2 tree, 15 nodes | 4.07 | 146.8 | 2.64 | 110.4 |

The tree over DFlash 2 wins three of four: +19% greedy thinking on, +6% sampled either way; it loses 6% greedy
thinking off, where DFlash 2's chain already accepts 3.7 of 7 and siblings cost depth (the 7-node tree accepts less
than the 7-chain there). Sampled, its acceptance is 30% (off) and 23% (on) above the chain's, so Run 10's reading
that sampled acceptance is capped by drafter agreement held for UBTree's backbone, not for trees: UBTree's sampled
trees were the weak part. The tree verifier pays on the 3090 with DFlash 2 as the drafter.

## Run 12 - 2026-12-03 05:30

Size sweep of DFlash 2 trees, greedy (`T=0 cbseq.sh`, six tasks, harmonic mean tok/s; 15 from Run 11):

| nodes | thinking off acc | tok/s | thinking on acc | tok/s |
|---|---|---|---|---|
| chain 7 | 3.73 | 166.5 | 2.29 | 115.8 |
| 9 | 3.67 | 148.1 | 2.75 | 119.2 |
| 11 | 4.02 | 157.1 | 3.11 | 128.3 |
| 13 | 3.94 | 151.9 | 3.10 | 126.8 |
| 15 | 4.07 | 156.9 | 3.46 | 137.4 |

15 nodes (16 rows, the verify cap) is best in both modes; smaller trees lose acceptance faster than they save row
cost, so none closes the thinking-off gap to the chain.

## Run 13 - 2026-12-03 09:20

Question: what would trees past the 16-row verify cap accept with DFlash 2's drafts (UBTree's README serves 32
nodes)? Acceptance only: a larger verify step's cost means nothing until it is tuned. Diagnostic (local branch
diag/d2-tree-log, not for merge): with `DRAFT_TREE_LOG` set the chain drafter runs eager and logs each step's 7-chain
and best-first tree of 63 nodes (`tree_proposals`, 32 candidates, depth <= 7); `treescore7.py` reconstructs the
committed greedy text from the chain steps (0 conflicts) and scores each tree prefix. `q27_fixed7.json`, `T=0 cbseq.sh`,
six tasks, 400 tokens: 505 steps thinking off, 719 on.

| nodes (rows) | thinking off acc | tokens/step | thinking on acc | tokens/step |
|---|---|---|---|---|
| chain 7 (8) | 3.75 | 4.75 | 2.34 | 3.34 |
| 7 (8) | 3.94 | 4.94 | 2.60 | 3.60 |
| 11 (12) | 4.36 | 5.36 | 2.90 | 3.90 |
| 15 (16) | 4.59 | 5.59 | 3.11 | 4.11 |
| 23 (24) | 4.87 | 5.87 | 3.33 | 4.33 |
| 31 (32) | 5.01 | 6.01 | 3.45 | 4.45 |
| 47 (48) | 5.16 | 6.16 | 3.61 | 4.61 |
| 63 (64) | 5.25 | 6.25 | 3.72 | 4.72 |

Offline 15 nodes differs from the live tree runs (Run 11: 4.07 off, 3.46 on) because each live run follows its own
greedy trajectory; the ratios are the usable part. Doubling 15 -> 31 nodes adds 7.5% (off) and 8.5% (on) tokens per
step; 63 nodes adds 12% and 15%. DFlash 2's block caps depth at 7, so extra nodes only widen the tree and the curve
flattens fast. For 31 nodes to pay, rows 17-32 together must add under ~8% to a step; rows 9-16 add ~18% today
(~0.66 ms a row), so each further row would need to cost under a third of that.

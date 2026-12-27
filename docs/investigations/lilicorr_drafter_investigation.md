# LiLiCorr drafters

A LiLiCorr drafter (`LiLiCorrDraftModel`, arXiv 2608.20530) is a DFlash backbone whose drafts come from a small
transformer that scores the lattice of each row's top-k candidates together. Goal: load NVIDIA's drafter for
Nemotron-3.5-Bolt-74B-A9B-24GB from its safetensors and its GGUF, check it against the runtime NVIDIA's card names
(vLLM) and against llama.cpp, and see whether it pays on the RTX 3090.

## Run 1 - 2026-12-27 03:22

**Question:** what is in the drafter, which code is the reference, and what do we lack to run it?

**Command:** `hf download` of `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr` (962 MB) and its `-GGUF` twin
(998 MB); both headers read by hand; vLLM's `lilicorr.py` and speculators at f7096899, llama.cpp's
`src/models/lilicorr.cpp` at 525dba565.

**Finding:** the card names vLLM and gives no code of its own, so vLLM outranks llama.cpp here.

- Backbone: 5 layers, hidden 4096, 32 heads x 128 with 2 KV heads, block 8 (7 drafts), taps [1, 18, 35, 51, 68, 85],
  DFlash 2's dynamic convolutions (2 taps, 16 channels a group) but no candidate selector, an attention sink a head, and
  every layer sliding over 1024 tokens without being causal (`use_swa`, `swa_window_size`, `causal: false`).
- Scorer: width 1024, 2 layers of 8 heads over 7 slots x 8 candidates. A candidate is its target embedding, its row's
  normed hidden, five features of its log-probability and rank, and a slot and a rank embedding; attention adds a learned
  bias a slot distance and one within a slot. The output factors give a score for each pair of candidates in neighbouring
  slots, and the anchor's, from the fused taps of the last committed token, scores the first slot. A greedy or sampled
  walk reads only these scores.
- Weights: `fc`, the MLPs and most of the scorer are ModelOpt NVFP4, the rest BF16. The GGUF keeps NVFP4 blocks with a
  tensor scale beside each (`<name>.scale`), names the scorer's layers as blocks past the backbone's, and expands the
  attention bias to [heads, 56, 56].
- Our side had the backbone, the walk (DSpine's table) and a per-sequence head context (Inkling 2's). Missing: the scorer,
  `use_swa` / `swa_window_size` / `causal` in the config (ignored until now, so a drafter that set only those would have
  loaded with full attention), and in the GGUF loader the sinks and the NVFP4 tensor scales (also ignored).

**Implication:** the scorer is the one new module. vLLM's own class can run on tiny random weights with its imports
stood in for, which gives an outside reference for the arithmetic (`scripts/lilicorr_tiny_reference.py`); acceptance on
the real pair against llama.cpp checks the whole drafter.

## Run 2 - 2026-12-27 03:32

**Question:** does our scorer compute what vLLM's does, and does a draft read the right context row?

**Command:** `scripts/local_ci.sh --tests --filter='package(inference-drafters)'` over the fixture
`scripts/lilicorr_tiny_reference.py` writes (vLLM's own `lilicorr.py` classes on random weights).

**Finding:** 51 passed, the scores on the CPU among them, the sampled walk, and the test that a draft reads the last
committed row's context. The Vulkan case passed in 6 ms without a device: this mode builds without Vulkan, so it checked
nothing there.

**Implication:** the arithmetic is right; acceptance on the real pair checks the backbone and the wiring.

## Run 3 - 2026-12-27 03:58

**Question:** does the drafter pay on Bolt, and does it accept what llama.cpp's does?

**Command:** `inference serve --format gguf -f NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf --pa-context-len 4096
--max-seqs 1`, plain and with `--mtp-model <drafter> --mtp-n-predict 3|7`; llama.cpp (1.2.0-dev, 56354d960) on the same
files, `--spec-type draft-lilicorr --spec-draft-n-max 3`, `-c 4096` plain and `-c 2048 -b 256 -ub 128` drafting (at 4096
and depth 7 its CUDA backend aborted out of memory). Four greedy prompts, thinking off, 384 tokens, after a warm-up.
RTX 3090 with ~0.9 GB used by the desktop. The model's GGUF has no MTP block (843 tensors, blocks 0-87, no `nextn`), so
there is no MTP to compare with.

| tok/s (accepted per step) | code | prose | chat | math |
|---|---|---|---|---|
| ours, plain | 86.7 | 86.6 | 86.6 | 86.5 |
| ours, 3 drafts | 105.5 (2.23) | 76.1 (1.35) | 91.1 (1.72) | 128.9 (2.71) |
| ours, 7 drafts | 103.2 (3.75) | 59.9 (1.60) | 81.8 (2.50) | 141.2 (4.85) |
| ours, 7 drafts, GGUF drafter | 100.1 (3.68) | 56.7 (1.51) | 72.4 (2.15) | 152.8 (5.45) |
| llama.cpp, plain | 89.7 | 89.8 | 89.7 | 89.7 |
| llama.cpp, 3 drafts | 143.0 (2.25) | 107.3 (1.43) | 119.0 (1.70) | 159.9 (2.66) |

**Finding:** acceptance is llama.cpp's at 3 drafts (2.23 / 1.35 / 1.72 / 2.71 against 2.25 / 1.43 / 1.70 / 2.66), so the
drafter is right. Speed is not: a step takes 31 ms against llama.cpp's 23. The load log says why: with the drafter's
reservation the planner no longer fits Bolt's experts, keeps 322 of 496 a layer on the GPU, turns the K/V to q8, and has
room for one recurrent checkpoint lane where 4 were asked for. The table above is an offloaded model's.

The replies also differ from plain ones, early (8 to 96 tokens in). The two servers ran different K/V types (q8 and
BF16) and experts on different devices, and the margins between the top two tokens at the splits are small (0.05 to 0.25
nats), so this run cannot say whether drafting itself changes the output.

**Implication:** measure again with the experts resident, and compare greedy output at one K/V type.

## Run 4 - 2026-12-27 04:18

**Question:** why do Bolt's experts leave the GPU with the drafter, and does asking for all of them help?

**Command:** `--pa-context-len 2048 --prefix-cache-n 0 --max-prefill-chunk-tokens 256 --pa-cache-type none
--moe-expert-cache 496`, 2, 3 and 7 drafts.

**Finding:** the planner still caps the cache at 336 of 496 experts a layer. The 1940 MiB it reserves here is 1 GiB for
an offloaded model's prompts, added once the experts leave, and 916 MiB of drafter, so the estimate is right: plain Bolt
already takes 21.6 GiB of the 24, the desktop 1.0, and the drafter 0.9 more. It falls short by a few hundred MiB, and
`--moe-expert-cache` cannot override that.

| tok/s (accepted per step) | code | prose | chat | math |
|---|---|---|---|---|
| 2 drafts | 100.1 (1.65) | 79.8 (1.11) | 96.2 (1.47) | 118.0 (1.91) |
| 3 drafts | 107.9 (2.31) | 76.4 (1.30) | 95.6 (1.77) | 130.7 (2.63) |
| 7 drafts | 104.6 (3.67) | 63.1 (1.69) | 74.6 (2.11) | 157.2 (5.46) |

Four "Failed to bind CUDA context while restoring graph memory pool" warnings appear as the drafter's graphs are
captured. Qwen3.8 27B with its DFlash 2 drafter logs the same four, so they are not this drafter's: the capture's output
tokens are freed after the graph's upload and before its first launch, which CUDA rejects.

**Implication:** with offloaded experts, drafting pays on code, chat and math and loses on prose; 3 drafts is the best
fixed depth. Map the layers by hand (`-n 0:88`) to see a resident model's speed.

## Run 5 - 2026-12-27 04:24

**Question:** with every expert resident, what does a drafted step cost, and does drafting change greedy output?

**Command:** Run 4's settings with `-n 0:88` instead of `--moe-expert-cache`, 3 drafts; the first 256 tokens' logprobs
against the plain server's under the same settings. VRAM 23.57 GiB loaded, 23.83 after (22.57 and 22.64 plain).

| tok/s (accepted per step) | code | prose | chat | math |
|---|---|---|---|---|
| plain (Run 3) | 86.7 | 86.6 | 86.6 | 86.5 |
| 3 drafts | 117.3 (2.28) | 85.3 (1.46) | 93.9 (1.69) | 131.4 (2.74) |

| | common tokens | chosen logprob difference, median / max | plain's margin at the split |
|---|---|---|---|
| code | 87 | 0.0007 / 0.17 | 0.056 |
| prose | 16 | 0.005 / 0.09 | 0.18 |
| chat | 8 | 0.013 / 0.04 | 0.087 |
| math | 26 | 0.000 / 0.05 | 0.064 |

**Finding:** resident experts take a step from 31 to 28 ms, still over llama.cpp's 23. The replies split from plain
decoding's at near ties, and the logprobs before a split move by what the external-drafter log for Lightning found for
every drafter on this architecture: a many-row pass and one-row steps round differently (the chunked Mamba scan, BF16
activations). The tiny tests hold drafted output equal to plain output, token for token.

## Run 6 - 2026-12-27 04:26

**Question:** is the drafter the slow part of the step?

**Command:** `nsys profile -t cuda --cuda-graph-trace=node` around Run 5's server, the code prompt; the kernels of two
steps, by millisecond.

**Finding:** no. The GPU is busy ~95 % of the step. Bolt's 4-row verify takes 23 ms (12 ms for one plain row), the
Mamba replay after a rejection 3, and the whole draft about 3.3: the backbone 2, the target's head over 7 rows 0.65, the
lattice and the walk under 0.5. In the verify, `mmvq_gguf_iq2_xxs_moe_cuda` and `mmvq_gguf_nvfp4_bf16_plain_cuda4` take
6 ms each and `iq2_xxs_bf16_plain_cuda4` 2.

**Implication:** nothing to win in the drafter. The gap to llama.cpp is in the target's 4-row kernels and the replay,
which every drafter on Bolt pays; that is work for the target's own log.

## Run 7 - 2026-12-27 04:26

**Question:** do the new tests fail when what they cover is broken?

| broken on purpose | test that failed |
|---|---|
| the scorer's two probability features swapped | `the_lattice_scores_match_the_reference` |
| the same-slot attention bias dropped | `the_lattice_scores_match_the_reference` |
| the anchor's context read from the first new row, not the last | `a_draft_reads_the_last_committed_row` |
| a captured graph's context not refreshed before a replay | `cuda_cases` |

## Run 8 - 2026-12-27 04:34

**Question:** does the sampled walk accept as the greedy one on the real pair, and does the scorer match on Vulkan?

**Command:** Run 5's server at temperature 1, seed 11; `scripts/local_ci.sh --vulkan --filter='test(/lilicorr/)'`.

**Finding:** 115.1 / 80.0 / 88.0 / 130.1 tok/s with 2.28 / 1.34 / 1.56 / 2.69 accepted per step, against 2.28 / 1.46 /
1.69 / 2.74 greedy; the replies differ from the greedy ones.

The Vulkan case failed at first: 0.007 off over 4 rows of 4 candidates, 5e-6 over 2 rows. From 16 rows up an F32 product
goes to the matrix cores, which take its inputs as f16; with `exact_f32_products` the case holds at 1e-3. The candidates
and the greedy walk were the reference's either way, so the scorer itself keeps the backend's fast products.

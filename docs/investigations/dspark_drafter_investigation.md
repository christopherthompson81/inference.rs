# DSpark drafter investigation

Issue #585: DSpark draft models (DFlash backbone plus a Markov head and a confidence head). Target here: the
Qwen3.8 27B drafter `RadixArk/Qwen3.8-27B-DSpark` against the DFlash 2 drafter we serve today
(`incoai/Qwen3.8-27B-DFlash2`, 7 drafts, q4k), on the RTX 3090 with the recipe-A IQ4_KS target.

## Run 1 - 2026-10-22 16:56

Question: what does the DSpark checkpoint need beyond our DFlash path, and is it likely to beat DFlash 2 here?

Read: the checkpoint's `config.json`, `README.md`, `dflash.py` and `dspark.py` (SpecForge), its safetensors header,
llama.cpp 970b51ce7 `src/models/dflash.cpp` (`build_dspark_markov_head`), and our `crates/inference-models-qwen/src/dflash.rs`.

Licensing: the architecture code is DeepSeek's DeepSpec (MIT) via TorchSpec and SpecForge, so implementing it is
fine. The RadixArk card says `license: other` and gives no terms; that bears on downloading the weights, not on our code.

The checkpoint: 1.86B BF16, five full-attention Qwen3 layers (hidden 5120, 32 q heads, 8 kv heads), taps 5/19/33/47/61
(same as DFlash 2), `block_size` 7, mask 248070, no embedding or head of its own (it uses the target's). Extra
tensors: `markov_head.markov_w1` [248320, 256], `markov_head.markov_w2` [248320, 256], `confidence_head.proj` [1, 5376]
plus bias.

What differs from our DFlash 1/2 path:
- Row semantics. SpecForge drafts from every row: the noise block is `[anchor, mask x 6]` and row j predicts the token
  at start+j+1, so 7 rows give 7 drafts and the verify is 8 wide. Our z-lab path runs `[anchor, mask x n]` and drafts
  from rows 1..n. Same draft positions, one fewer row.
- Markov head. Draft i's logits get `markov_w2 . markov_w1[prev]`, where prev is the anchor for draft 0 and the
  (biased, argmax) pick of draft i-1 after that, so the picks chain position by position. llama.cpp does this
  in-graph and greedy. Each step reads `markov_w2` (127 MB BF16) once per draft: about 0.9 GB, roughly 1 ms on the
  3090 for 7 drafts, against a ~30 ms step.
- Confidence head. Predicts each draft's acceptance from [hidden; markov_w1[prev]] for an early cutoff. Optional.
- Draft-side YaRN. `rope_parameters` is yarn, factor 32 over 8192 (DFlash 2 uses default RoPE, theta 1e7). Our
  `validate_rope_type` rejects any draft-side scaling today.
- Full attention. All five layers are `full_attention` (non-causal, no window); DFlash 2's are 2048-token windows.
  Our windowed KV pool, and with it the CUDA graphs and paged prefix state, need every layer windowed, so this
  drafter would run the eager path with a context cache that grows with the whole prompt.

That last point is the expensive one here. The drafter keeps K and V for every context token: 5 layers x 2 x 8 heads
x 128 x 2 bytes = 20 KB per token in BF16, 5.2 GB at 262K. The target's whole q3 KV cache is about 14 KB per token
(16 full-attention layers), and the 262K setup leaves ~650 MB free, so at the same memory the context would drop to
roughly 100K. Each draft step would also read the drafter's whole context KV (2.6 GB at 128K, ~3 ms).

Published acceptance (SGLang, NVFP4 target, temperature 1.0, thinking on, gamma 7): code 3.3-4.1, chat 3.2-3.7,
math 3.9-4.5, against DSpark v1's 2.6-3.6. The card doesn't compare against DFlash 2. Our DFlash 2 on the agentic
coding workload gives 3.4-4.2 tokens per step at 7 drafts (model card, #545), so the two may be close.

Implication: measure before building. llama.cpp runs both drafters (DFlash 2 and DSpark share its `dflash` arch), so
an A/B there on the same target, prompts and sampling answers whether DSpark accepts more, independent of our code.
If it doesn't clearly win, the Markov head alone isn't worth a full-attention drafter's memory on a 24 GB card.

## Run 2 - 2026-10-22 17:11

Question: does DSpark accept more than DFlash 2 on the same target, prompts and sampling?

Command: llama.cpp 970b51ce7 `llama-server`, Unsloth IQ4_XS target (mainline can't load IQ4_KS), both drafters
converted with `convert_hf_to_gguf.py --target-model-dir` to Q8_0, `--spec-type draft-dflash` or `draft-dspark`,
`--spec-draft-n-max 7`, `-fa on -c 16384 -ctk q8_0 -ctv q8_0 -b 1024 -ub 256` (f16 KV at 16K didn't fit beside the
desktop's 1.3 GB). The cardbench prompts in one turn each: coding (write tests) and design review, short and at 7K
tokens of `read_file` results; model default sampling (temperature 1.0, top_k 20, top_p 0.95, thinking on), seeds 1
and 2, 1,024 tokens max, two alternating passes per drafter. Acceptance from the response `timings`. Script:
`ab.py` and `run_ab.sh` in the session scratchpad. The DSpark log shows `draft-dspark`, `block_size=7`,
`sample_from_anchor=true`, and the GGUF carries `markov_w1`, `markov_w2` and `conf_proj`; the confidence cutoff
(`--spec-draft-conf-min`) stays at its default, off.

```
workload   ctx drafter runs tokens    acc/prop  rate tok/s mean
code         0 dflash     4    472   374/658    0.57       90.6
code         0 dspark     4    472   362/742    0.49       78.5
code      7000 dflash     4   2328  1694/4406   0.38       66.5
code      7000 dspark     4   2328  1686/4458   0.38       62.0
review       0 dflash     4   4096  2474/11290  0.22       47.5
review       0 dspark     4   4096  2376/11976  0.20       43.6
review    7000 dflash     4   1260   902/2492   0.36       62.3
review    7000 dspark     4   1638  1208/2982   0.41       66.9

all:  dflash 8156 tokens, 5444/18846 accepted (0.289), 3.03 tokens per step
      dspark 8534 tokens, 5632/20158 accepted (0.279), 2.96 tokens per step
pass means (tok/s): dflash 67.2 66.3, dspark 62.5 63.0
```

GPU at 54-63 C and 1950-1965 MHz at each server start, without the 0x20 software thermal slowdown bit (reasons 0x0, 0x400, 0x600).

Finding: DSpark is no better than DFlash 2 here. Tokens per step are 2.96 against 3.03, and it wins only the 7K
review case, whose outputs differ (1,638 vs 1,260 tokens). Decode is 5-7% slower in llama.cpp, matching the Markov
head's sequential per-draft projections plus a drafter that attends to the whole context. The workloads with
identical outputs (both code cases, short review) make the comparison exact there: DSpark proposed more drafts for
the same tokens, so it took more steps.

Implication: don't build DSpark for the Qwen3.8 27B target. On this card it would cost about 60% of the 262K
window (Run 1) for slightly lower acceptance. The Markov head on its own is cheap, so if a DSpark drafter appears
for a target with no DFlash 2 drafter (Gemma 4, LFM2.5, Ling), it is worth revisiting, with the full-attention
backbone as the cost to design around (quantized or windowed drafter KV).

## Run 3 - 2026-10-22 17:35

Question: does our DSpark implementation (anchor-row drafting, the chained Markov head, draft-side YaRN, the eager
full-attention path) accept what llama.cpp's does?

Command: `target/debug/inference serve --format gguf -m /mnt/data/models -f Qwen3.8-27B-IQ4_XS.gguf --pa-context-len
32768 --pa-cache-type q8 --mtp-model <drafter> --mtp-n-predict 7 --mtp-draft-isq q8_0`, the same prompts, seeds and
sampling as Run 2 (`ab_ours.py`, acceptance from the `/metrics` proposed and accepted counters), two alternating
passes per drafter. The load log shows `DSpark ... (block of 7, depth 7, greedy draft, taps [5, 19, 33, 47, 61])` and
the drafter's own YaRN (factor 32 over 8192).

```
            runs  tokens  proposed  accepted  rate   tokens/step  tok/s (wall)
DFlash 2     16    7784    15554      5560    0.357     3.50          75.4
DSpark       16    8152    19040      5428    0.285     3.00          49.8
llama.cpp (Run 2): DFlash 2 3.03, DSpark 2.96 tokens/step
```

Finding: our DSpark accepts what llama.cpp's does (3.00 against 2.96 tokens per step), so the row semantics, the
Markov chain and the RoPE match the reference. Our DFlash 2 accepts more than llama.cpp's (3.50 against 3.03); its
probabilistic selector is a likely reason, unconfirmed. DSpark's wall speed is two thirds of DFlash 2's: no CUDA
graphs on the full-attention path, and every draft attends the drafter's whole context cache.

Implication: DSpark is supported for Qwen3.5/3.8 targets. Left for later: a paged cache for full-attention drafters
(graphs, memory accounting), the confidence cutoff, the speculators format, Qwen3 dense targets.

## Run 4 - 2026-12-27 03:20

Question: which published DSpark drafters do we refuse, and what can each be checked against?

Command: read the configs and tensor names of the drafters Hugging Face lists for `dspark`, and the loaders of vLLM and
llama.cpp (525dba565).

| drafter | what we lack | reference |
|---|---|---|
| CohereLabs, North-Mini-Code 1.0 | recurrent head (`rnn`), own `lm_head` over 32,000 tokens with `d2t`, RoPE over adjacent pairs, no Q/K norms | vLLM's `CohereDSparkModel` |
| RedHatAI, Qwen3.6 35B-A3B | the speculators config layout, own `lm_head` over 32,000 tokens | vLLM; acceptance by position on the card |
| iFlytek, Spark X2.6 4B | fused QKV, a gate per head, a norm per tap, GELU, a window that ends at the block | llama.cpp's `dspark.cpp`; acceptance length on the card |

Finding: no published drafter uses the `gated` head, so nothing independent can check it on real weights. Inkling 2's
recurrent head already works here: its loader has its own. A DSpark GGUF used to load as a plain DFlash drafter, silently
without its Markov head.

Implication: build the three; check the heads against vLLM's classes on random weights
(`scripts/dspark_tiny_reference.py`).

## Run 5 - 2026-12-27 04:49

Question: do the chains match vLLM's, and do the new drafters keep a target's greedy output?

Command: `scripts/local_ci.sh --tests --cuda` and `--vulkan`, `--filter='package(inference-drafters) | ...'`.

Finding: 81 CPU tests, 82 of 83 with CUDA and 3 on Vulkan pass, the recurrent and vanilla chains over a reduced
vocabulary on all three among them. The one failure was the new test itself: it ran two engines in one process, and the
metrics recorder installs once. Split in two.

## Run 6 - 2026-12-27 04:59

Question: does Spark X2.6 4B's drafter accept what llama.cpp's does, and what does it give?

Command: the Q8_0 GGUF, `--pa-context-len 8192 --max-seqs 1`, plain and with 7 drafts, from the publisher's safetensors
and from its GGUF; llama.cpp (56354d960) with `--spec-type draft-dspark --spec-draft-n-max 7` on the same two GGUFs.
Four greedy prompts, thinking off, 384 tokens; RTX 3090 (VRAM with the desktop's 1,017 MiB).

| tok/s (tokens per step) | code | prose | chat | math | VRAM, MiB |
|---|---|---|---|---|---|
| ours, plain | 148.9 | 148.9 | 148.8 | 148.7 | 6,597 |
| ours, safetensors | 273.0 (3.76) | 134.4 (1.84) | 187.3 (2.55) | 368.2 (5.05) | 7,825 |
| ours, GGUF | 242.0 (3.48) | 126.9 (1.80) | 161.8 (2.28) | 339.2 (4.80) | 7,953 |
| llama.cpp, plain | 123.7 | 122.3 | 123.2 | 123.5 | 5,967 |
| llama.cpp, GGUF | 214.0 (3.72) | 122.0 (1.83) | 154.4 (2.40) | 254.4 (5.04) | 7,705 |

Finding: acceptance is llama.cpp's (the replies differ, so the counts do by a few drafts). RoPE over halves is right,
whatever the config's `rope_interleave: true` means; llama.cpp ignores the key too. Code gains 83 %, a word problem 147 %,
and open prose loses 10 % at 7 drafts.

## Run 7 - 2026-12-27 05:01

Question: does Cohere's drafter (recurrent head, 32,000 of 262,144 tokens) run on North-Mini-Code, and what does it give?

Command: Run 6's server and prompts on the UD-IQ4_XS GGUF. llama.cpp has no `CohereDSparkModel`, and the card gives no
acceptance.

| tok/s (tokens per step) | code | prose | chat | math | VRAM, MiB |
|---|---|---|---|---|---|
| plain | 164.9 | 164.9 | 164.8 | 164.4 | 16,551 |
| 3 drafts | 178.0 (2.52) | 108.0 (1.50) | 143.1 (1.96) | 236.0 (3.25) | 17,267 |
| 7 drafts | 120.1 (2.82) | 71.8 (1.65) | 89.3 (2.05) | 176.6 (4.06) | 17,525 |

Finding: it drafts, and pays only at 3 drafts on code (8 %) and a word problem (44 %): a verified row reads its own
experts. The head itself is checked by Run 5's fixture.

The replies leave plain decoding's early (1 to 155 tokens in), by up to 1.2 nats on code's second token, where the top
four lie within 0.8. Eager and captured passes agree to the bit, with and without drafts, and 1 and 7 drafts agree with
each other, so the difference is one row against several.

## Run 8 - 2026-12-27 05:27

Question: is that a fault in our verify, or this model's rounding?

Command: `/v1/completions` with logprobs on one prompt, then the prompt plus the first k tokens again, so that a
many-row prefill scores what a one-row decode did; the same on llama.cpp.

Finding: the target alone does it, in both engines. Largest difference over a position's top five: 0.06 to 1.2 nats here
and 0.06 to 1.3 in llama.cpp; the first choice moves by 0.1 at most in both. The IQ4_XS experts and a router with narrow margins
(`mistral4_cohere_dots3_repair`) amplify rounding. Not the drafter's.

## Run 9 - 2026-12-27 05:26

Question: does the reduced-vocabulary drafter for Qwen3.6 35B-A3B (speculators layout) reach its card's acceptance?

Command: as Run 6 on the UD-IQ4_XS GGUF. Card: 4.58 tokens per step on HumanEval, 5.03 on math, 3.76 on writing, at 8
drafts.

| tok/s (tokens per step) | code | prose | chat | math | VRAM, MiB |
|---|---|---|---|---|---|
| plain | 166.2 | 166.1 | 166.1 | 166.0 | 18,183 |
| 4 drafts | 249.0 (3.46) | 173.0 (2.36) | 230.8 (3.15) | 306.9 (4.22) | 18,897 |
| 8 drafts | 210.9 (3.92) | 138.3 (2.42) | 185.1 (3.31) | 334.3 (6.19) | 19,159 |

Finding: code and math bracket the card's; prose falls short of its writing set, on one prompt with a 4-bit target. At 4
drafts it gains on every prompt, 4 to 85 %.

## Run 10 - 2026-12-27 05:55

Question: do the new tests fail when what they cover is broken?

| broken on purpose | test that failed |
|---|---|
| the recurrent head's gate applied the wrong way round | `the_chains_match_the_reference` |
| picks left as draft ids | `the_chains_match_the_reference` |
| Q and K rows left in adjacent-pair order | `reordered_rows_rotate_as_adjacent_pairs` |
| a target id accepted twice | `draft_ids_map_to_distinct_target_ids` |

## Run 11 - 2026-12-27 06:11

Question: do the tests that walk many models, and every drafter's, still pass?

Command: `scripts/local_ci.sh --tests`, `--cuda` and `--vulkan`, filtered to `batches_tiny`, `chunks_tiny`,
`kept_prefix_tiny`, `isq_tiny`, `device_split_tiny`, `uqff_reload_tiny`, `gguf_sweep_tiny`, `image_sizes_tiny` and
`detected_tiny`, then to the modules with drafters and `inference-drafters`.

Finding: all pass: 13 and 219 on the CPU, 19 and 229 with CUDA, 3 and 17 on Vulkan.

## Run 12 - 2026-12-27 06:50

Question: does an MTP head with its own reduced LM head (`d2t`) load and draft for Qwen3.5-family targets?

Weights: the only public files found are GGUF heads for Qwen3.8-27B (`qwen35`): a block 64, `output.weight` of 32,768
rows in NVFP4 and an I32 `d2t`. None was found in safetensors, nor any for the MoE, which shares the code but was not
run with one.

Findings, each a fault of the first version:

- An I32 table was refused where I64 was asked for. The new tiny test failed on it.
- On the GPU a GGUF's I32 table then failed with `named symbol not found`: CUDA has no I32 to I64 cast. The table is now
  read on the host. The tiny test reads safetensors, so only the real file showed this.
- A model that carries its own head was itself taken for a head file (`nextn` metadata was the only sign), which left
  no model: `at least one GGUF file is required`. A head file is now one without a first block. The unit test had hidden
  this by giving its model split keys; it no longer does.
- The tiny test compared acceptance of an untrained head, which was 0 of 51 both ways. Its LM head now has two loud
  opposite rows, so drafts are taken, and the test asserts that they are.
- llama.cpp 525dba565 refuses the published file: its NVFP4 `output.weight` lacks `output.scale`. We read it as scale 1,
  which cannot change a greedy draft.

## Run 13 - 2026-12-27 06:57

Question: is the reduced head's acceptance llama.cpp's, and what does it gain over the full head?

Command: `inference serve --format gguf -f "MODEL;HEAD" --mtp --mtp-n-predict N --pa-context-len 8192 --max-seqs 1`,
greedy, 384 tokens, one run per cell; llama.cpp with `--spec-type draft-mtp -md HEAD --spec-draft-n-max 3`, on a copy
of the head with `output.scale` of 1 added.

Tokens per second, with accepted drafts per step in brackets, on a mostly IQ4_KS Qwen3.8-27B:

| head | drafts | code | prose | chat | math |
|---|---|---|---|---|---|
| none | - | 46.4 | 46.4 | 46.3 | 46.2 |
| the model's | 2 | 97.4 (1.74) | 73.2 (1.08) | 85.3 (1.41) | 105.4 (1.94) |
| 32K file | 2 | 96.1 (1.49) | 77.4 (1.03) | 87.5 (1.28) | 111.1 (1.85) |
| the model's | 3 | 113.1 (2.42) | 68.6 (1.11) | 92.0 (1.82) | 123.5 (2.72) |
| 32K file | 3 | 114.6 (2.10) | 75.2 (1.05) | 96.2 (1.63) | 134.8 (2.61) |

VRAM after the run, desktop included: 16,045 MiB plain, 16,669 with the model's head and 16,701 with the file, 3 drafts.

The same head and an IQ4_XS model, 3 drafts, in both engines:

| engine | | code | prose | chat | math |
|---|---|---|---|---|---|
| ours | accepted/proposed | 255/384 | 206/528 | 233/450 | 277/315 |
| llama.cpp | accepted/proposed | 254/385 | 198/552 | 235/443 | 278/315 |
| ours | tok/s | 88.9 | 64.0 | 75.2 | 108.8 |
| llama.cpp | tok/s | 100.7 | 71.0 | 87.8 | 122.2 |

Acceptance agrees. The reduced head loses a few drafts and gains 1 to 10% in speed at 3 drafts. We are 10 to 14%
slower than llama.cpp on this pair; plain decode of this file was not timed, so where that comes from is open.

## Run 14 - 2026-12-27 06:59

Question: do the new tests fail when what they cover is broken?

| broken on purpose | test that failed |
|---|---|
| logits gathered from the wrong rows | `logits_land_on_their_target_ids` |
| the model's own head block kept | `a_reduced_mtp_head_file_replaces_the_models_head` |
| a model with a head taken for a head file | `a_reduced_mtp_head_file_replaces_the_models_head` |
| `d2t` not bound from a GGUF | `qwen35_nextn_block_binds_the_built_in_mtp_head` |
| draft ids used as target ids | `an_mtp_head_with_its_own_vocabulary_drafts_as_with_the_models` |

## Run 15 - 2026-12-27 07:05

Question: do the tests that walk many models, and every drafter's, still pass? Same commands as run 11.

Finding: all pass: 13 and 220 on the CPU, 19 and 230 with CUDA, 3 and 17 on Vulkan.

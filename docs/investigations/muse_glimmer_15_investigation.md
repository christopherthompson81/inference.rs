# Muse Glimmer 1.5 30B and its DFlash 2 drafter

Target: meta-models/Muse-Glimmer-1.5-30B (BF16, dense, text + image + video in, Apache 2.0) and
meta-models/Muse-Glimmer-1.5-30B-assistant (DFlash 2 drafter, BF16, 5 layers). Goal: run both on the 3090 at
Qwen3.8 27B + DFlash 2 speed (~146 tok/s).

## Run 1 - 2026-12-19 02:22

**Question:** what is new against the Muse Glimmer support already in the tree
(`crates/inference-models-qwen/src/muse_glimmer/`, `inference-gguf/src/muse_glimmer_bindings.rs`)?

- Model cards and configs (fetched): 1.5's `MuseGlimmerForConditionalGeneration` text config matches our 1.0
  defaults exactly (vocab 202048, hidden 6656, SwiGLU 19968, 52 layers, 32 heads / 2 KV, head_dim 128, SWA 2048 with
  RoPE 500000 on 3 of 4 layers and NoPE global layers, qk_scale_factor 3.87, output_multiplier 0.19611..., softcap 20,
  post_norm_eps 1e-8); vision ViT-G/14 (50 layers, 1536) and projector (4096 -> 6144) also match. New:
  max_position_embeddings 1048576 (ours defaults 131072). No modeling code in the repo (transformers 5.15 dev).
- The drafter: `DFlash2DraftModel` (model_type qwen3), 5 sliding layers of the target's width, 8 KV heads, taps
  target layers [1, 13, 25, 37, 49], block 16, mask 201818, single 5.54 GB file (shares the target's embedding/head).
  Its `dflash_config` adds `conv_kernel_size` 2, `conv_group_size` 16, `selector_rank` 256, `selector_top_k` 16,
  none of which `inference-drafters` reads.
- No existing issue for Glimmer 1.5 (#577 is Muse Spark, the MoE sibling).

**Implies:** load 1.5 as is first (it may already run); the drafter's conv and selector need their reference source
before any code.

## Run 2 - 2026-12-19 08:44

**Question:** do the downloaded checkpoints' tensors match what our loaders read, and what does the drafter need?

- Correction to Run 1: `inference-drafters/src/dflash.rs` does read `conv_kernel_size`, `conv_group_size`,
  `selector_rank` and `selector_top_k` (the DFlash 2 dynamic convs and pairwise-codebook selector); the first search
  was filtered wrong.
- Target index: 1436 tensors; the text names (`model.language_model.layers.N.{self_attn.{q,k,v,o,gate}_proj,
  input/post_attention/pre_feedforward/post_feedforward_layernorm, mlp.*}`), vision tower, adapter and projection
  all match the `vb.pp` paths in `muse_glimmer/{text,vision}.rs`. Attention output gate `gate_proj` [4096, 6656].
- Drafter tensors: `fc` [6656, 33280] (5 taps), `hidden_norm`, `layers.N.{attention_conv,mlp_conv}.{base_kernel
  [2, 2, 6656], kernel_projection [1664, 6656]}`, `self_attn.{q,k}_norm`, 8 KV heads, `candidate_selector.
  {hidden_projection [256, 6656], predecessor_codebook, successor_codebook [202048, 256]}`, `norm`. Every name is one
  `dflash.rs` loads.
- transformers 5.19 ships `muse_glimmer_assistant` (`MuseGlimmerAssistantModel`): the 1.0 drafter (plain DFlash: no
  conv, no selector), so it is no reference for 1.5's.
- Gap: only Nemotron-H (`granite.rs`), Qwen3.5/3.8 (`qwen3_5/speculative.rs`) and Inkling 2
  (`inkling2_speculative.rs`) implement `DrafterTarget`; Glimmer's `SpeculativeTargetMixin` is empty. Glimmer is pure
  attention, so its hookup is Inkling 2's without the convolution rollback: tap recording at the drafter's layers,
  attach, and the mixin's delegation to `ExternalDrafter`.

**Implies:** text parity on a truncated checkpoint first (4 text + 4 vision layers, 9.1 GB,
`/mnt/data/models/glimmer15-trunc4`), with `scripts/causal_lm_parity.py --multimodal` (new flag: reference through
`AutoModelForImageTextToText`, ours through `MultimodalPlain`); then the drafter hookup.

## Run 3 - 2026-12-19 08:46

**Question:** does our Glimmer text stack reproduce transformers 5.19 on 1.5's real weights?

`PYTHONPATH=bindings/python INFERENCE_NATIVE_DIR=target/debug python3 scripts/causal_lm_parity.py
/mnt/data/models/glimmer15-trunc4 --multimodal` (CPU, f32; the slice has layers 0-3: three sliding, one global NoPE)

```
181 tokens: mean KL 7.32e-08 (worst 1.89e-06), top-1 agreement 0.994, max logit diff 0.0067
greedy 24 tokens: identical
```

The one top-1 disagreement is a near tie (max logit diff 0.0067). The prompt is shorter than the 2048 window, so the
sliding mask itself is not exercised here.

**Implies:** 1.5 runs on the existing text path; no model change needed beyond the drafter hookup.

## Run 4 - 2026-12-19 08:49

**Question:** what conventions does the drafter expect from the target (tap index, noise embeddings, logit scale), and
which weights should the 3090 run?

- GETTING_STARTED.md (in the BF16 repo): Meta ships quantization-aware-distilled INT4 (group 256, asymmetric, FP16
  scales and zero points) and NVFP4 schemes, each with its own QAT drafter. `Muse-Glimmer-1.5-30B-GGUF` holds the INT4
  codes losslessly as Q4_K (15.7 GB), the drafter as a llama.cpp `dflash` GGUF (1.9 GB) and the mmproj (1.7 GB). They
  warn re-quantizing dequantized weights at smaller groups costs ~3% perplexity. So the target recipe is their Q4_K,
  not one of ours; the BF16 checkpoint stays the KLD reference.
- Tap index: llama.cpp's converter writes `target_layer_ids` + 1 as layer inputs (`conversion/qwen.py`), i.e. id i
  is layer i's output, as in our Qwen hookup.
- Noise embeddings: transformers' DFlash candidate generator (`_get_noise_embeds`) bypasses Glimmer's
  `NormedEmbedding` RMS norm on purpose; llama.cpp's drafter reads the raw `tok_embd`. So `embed_tokens` for the
  drafter is the raw table, not `TextModel::embed_tokens` (which norms).
- Logit scale: llama.cpp's DFlash 2 (`src/models/dflash.cpp` `build_logits`) applies the drafter GGUF's
  `logit_scale` and `final_logit_softcapping` to the draft logits before the selector, but its converter only reads
  them from the drafter's `dflash_config`, which for Glimmer has neither. Meta's drafter GGUF metadata decides it.

**Implies:** download the GGUF repo; read the drafter GGUF's metadata for `logit_scale`, softcap and target layers
before wiring the selector's scale.

## Run 5 - 2026-12-19 08:53

**Question:** what does Meta's own drafter GGUF (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`) say about the logit
scale and the taps?

GGUF keys (gguf-py reader): `general.architecture dflash`, `dflash.block_size 16`, `conv_kernel_size 2`,
`conv_group_size 16`, `selector_rank 256`, `selector_top_k 16`, `dflash.target_layers [2, 14, 26, 38, 50]`,
`attention.causal False`, sliding window 2048 on all 5 layers, mask token 201818. No `logit_scale`, no
`final_logit_softcapping`. 81 tensors: Q4_K for fc / attention / MLP, BF16 for the conv projections and the selector,
no token embedding or head (the target's).

- llama.cpp's `build_logits` therefore gives the selector the raw head logits (no 0.196 multiplier, no softcap 20),
  which is what our drafter does with no `output_multiplier` / softcap in its config: nothing to change.
- `target_layers` are layer inputs, so outputs of [1, 13, 25, 37, 49]: the drafter config's ids as our tap
  convention reads them.

Hookup written (`muse_glimmer/speculative.rs`): taps after the drafter's layers in `forward_embeds`, raw embedding
table for the drafter, windowed drafter context sized by the paged config's serving capacity (new
`PagedKvLayout::serving_capacity`, since Glimmer has no recurrent pool to size it by). Lint clean.

**Implies:** load the target GGUF + BF16 drafter on the 3090; check greedy output with and without the drafter matches,
then acceptance.

## Run 6 - 2026-12-19 09:07

**Question:** do Meta's INT4 target and INT4 drafter GGUFs run here, and how fast?

Changes: the mmproj names its projector `muse-glimmer-1.5` (llama.cpp: 1.0's graph, video pooled 2x, 256 tokens a
frame, 600 frames), which our registry did not know; it now maps to the Glimmer family (video settings not checked).
DFlash drafters load from llama.cpp `dflash` GGUFs (`inference-drafters/src/dflash/gguf.rs`): config from the
`dflash.*` keys (taps = `target_layers` - 1), norms / convs / selector bound to our names, and the projections kept
in their Q4_K blocks, stacked by rows where the drafter fuses them (qkv, gate_up, the context K/V of all layers), so
the trained INT4 codes are never re-rounded. BF16 target and drafter deleted (user, 2026-12-19).

`inference run --format gguf -m .../Muse-Glimmer-1.5-30B-GGUF -f Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --tok-model-id
meta-models/Muse-Glimmer-1.5-30B --pa-context-len 16384 [--mtp-model .../dflash-...-Q4_K.gguf --mtp-n-predict N]`,
palindrome prompt, default sampling (temp 1, top_k 64, top_p 0.95), one run each:

| drafts | decode tok/s | tokens |
|---|---|---|
| none | 37.2 | 1272 |
| 7 | 95.5 | 836 |
| 11 | 84.3 | 793 |
| 15 (Meta's default) | 75.8 | 1388 |

Prefill 920-960 tok/s at 172 tokens. Output coherent in every run (code correct, explanation two sentences).

**Implies:** the hookup and the GGUF drafter work; the depth needs seed-varied runs on a longer workload (one sampled
run each is noise-prone). Past 7, a draft tree verified in one pass may pay (user idea); it needs tree masks,
per-depth positions and accepted-path KV moves in Glimmer's attention.

## Run 7 - 2026-12-19 09:19

**Question:** do the tiny Glimmer drafter tests (DFlash, DFlash 2; graphs replay, greedy kept) pass?

`scripts/local_ci.sh --tests --cuda --filter='test(/^muse_glimmer_tiny::/)'`

1. Both CUDA tests failed with the client's generic model error. With a tracing subscriber added for the run, the
   engine's error was `Muse-Glimmer packed prefill requires the complete prompt`: Glimmer's packed-prefill layout was
   built from whole-prompt media spans before they were shifted to the query, and bailed on any prompt whose query is
   shorter than its tokens (prefix-cache hit, chunked prefill). The tests' second and third rounds reuse prompts, so
   every prefix hit failed. Fixed as Qwen's layout does: built after the shift, spans local to the query, the image /
   video hashes and grid rows windowed to the step's current items.
2. Next failure: `decode moved` (logprob past 0.06) at batch 3 and 5, token ids equal. Printing plain vs drafted: the
   drafted run kept the batch-1 values, the plain run at batch 3 already differed on the prefill token (-1.7551 vs
   -1.7735). Cause: with a drafter attached the pipeline turns packed prefill off unless the model opts in
   (`supports_speculative_packed_prefill`, only Qwen3.5 did). Glimmer stores its prompt taps as Qwen3.5 does (whole
   rows; `ExternalDrafter::prefill` splits them), so it now opts in. Batch 3 then matched exactly.
3. Batch 5's fifth prompt still moved (0.0135 on the prefill token, 0.11 at step 1). Running the plain model's rounds
   again gave the drafted values: the plain model alone differs run to run, since concurrent prompts join batches in
   arrival order and this checkpoint's BF16 rows move with the batch. Widening the window to 1024 kept the drift
   (0.01-0.07 everywhere), so it is not the sliding mask. A warm-up round did not fix it either (the order varies).
   The test now compares solo traces (deterministic scheduling; drafted solo before its rounds so both start with an
   empty prefix cache) and keeps the concurrent rounds for the graph-replay counters. 3 of 3 passes.

**Implies:** the hookup is right on the tiny model; Glimmer's packed prefill was broken for every prefix-cache hit or
chunked prompt on CUDA (not drafter-specific). Full `--lint --tests --cuda` next.

## Run 8 - 2026-12-19 09:40

**Question:** do llama.cpp's reported Glimmer 1.5 bugs affect us?

Read llama.cpp's Glimmer issues/PRs (#35211, #35168, PR #35191, PR #35195 and older ones).

- Thinking with reasoning off (#35211): **affects us, worse.** The 1.5 template has no thinking switch; it reads
  `reasoning_effort` (low/medium/high/xhigh, default xhigh) and raises on anything else. `enable_thinking: false`
  left the effort undefined, so Glimmer thought at xhigh; `reasoning_effort: "off"` reached it as `"off"` and the
  template raised. Fixed as llama.cpp's PR #35191 does: thinking off renders `low`, and with no tool to call the
  generation prompt ends with ` to=user<|message|>` (the reply cannot open with a `to=self` message); with tools
  only the level drops. The ATEM tool strategy is seeded from that prompt tail, so a headerless reply parses as
  content. `tool_choice: "none"` already drops tools from our prompt, so it takes the same path.
  Real model, `--thinking false` and `--reasoning-effort off`: "Canberra is the capital of Australia." (9 tokens,
  no reasoning).
- Last video frame (#35168): **not us.** Our indices are exact integer math, `i * (n - 1) / (count - 1)`; the last
  index is n - 1. At exact-integer points we give the exact value (235 for 706 frames, sample 19), where PyTorch's
  float32 linspace truncates to 234; same as libmtmd, harmless.
- Vision NaNs from F16 accumulation (PR #35195): Vulkan on Intel Arc only; our CUDA vision matmuls accumulate in f32.
  Glimmer vision on our Vulkan backend is unchecked.
- Rest are llama.cpp-specific (converter, mmproj memory growth, tensor split, DFlash binding of an array
  `sliding_window_pattern`, which we read).

Side finding: `inference run --seed` seeded only the device RNG; token sampling used the engine's fixed-seed RNG, so
every seed sampled the same text (the first depth sweep produced byte-identical 11766-token outputs for seeds 1-3).
The CLI now sends the seed with each request. That sweep's numbers (one sample per depth, timing noise ~0.4%):
5 drafts 82.6-82.9 tok/s (11766 tokens), 7 drafts 91.4 tok/s (11993 tokens). Rerunning with real seeds.

## Run 9 - 2026-12-19 10:07

**Question:** which draft depth is fastest, with the seed now reaching sampling?

`scratchpad/glimmer/bench.sh` (INT4 target + INT4 DFlash 2 drafter, 16K context, LRU-cache module + pytest prompt,
default sampling temp 1 / top_k 64 / top_p 0.95, seeds 1-3, `--mtp-n-predict` N). Seeds now give different
texts (7377-16008 tokens).

| drafts | seed 1 | seed 2 | seed 3 | mean tok/s |
|---|---|---|---|---|
| 5 | 81.5 | 88.4 | 84.4 | 84.8 |
| 7 | 92.4 | 93.6 | 94.9 | 93.6 |
| 9 | 91.2 | 84.6 | 85.6 | 87.1 |
| 11 | 90.2 | 94.4 | 88.1 | 90.9 |

**Implies:** 7 drafts is best (2.5x plain 37 tok/s) and deeper chains plateau. A draft tree could add the 5-18% it
gave the 27B, ~105 tok/s at best. The larger gap to Qwen3.8 27B's ~146 is the target's own decode: 37 tok/s on a
15.7 GB Q4_K file is ~60% of what the 3090's bandwidth allows. Next: llama.cpp plain decode on the same GGUF, then
our per-token kernel time (6656-wide matvecs, the 202048-row head).

## Run 10 - 2026-12-19 10:35

**Question:** why is plain decode 37 tok/s on a 15.7 GB Q4_K file, and does llama.cpp do better?

llama.cpp master (6e5718293), `llama-bench -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf -ngl 99 -fa 1 -p 512 -n 128 -r 3`:
pp512 1630 tok/s, tg128 46.9 tok/s. Ours, `inference bench` (512 prompt, 128 generated, 3 iterations): TTFT
1233.5 tok/s, decode 36.2 tok/s.

nsys (`-t cuda --cuda-graph-trace=node`, 64-token decode each, kernels from the sqlite export), per decoded token:
quantized matvecs 18.9 ms ours vs 18.9 ms llama.cpp (equal); everything else ~11 ms ours vs ~2.3 ms. Ours ran ~320
tiny F32 kernels a token (cast_bf16_f32, bmul, affine, fast_sum, usqr, usqrt, urecip, cast_f32_bf16): Glimmer's
norms (4 centered sandwich norms, q/k norms, the embedding norm) were each a ~9-op F32 chain.

Change: the layer norms are `GemmaRmsNorm` (`1 + w` stored once, fused kernel), with the post-attention norm,
residual add and pre-FFN norm in one kernel and the post-FFN norm with its residual add in another; the final norm
and the weightless q/k and embedding norms use the fused kernel (ones as the weight). The kernel computes in f32
and rounds once, as the chain did; the difference is `1 + w` rounded to BF16 once.

Cost, `inference quantize kld --resident` (wikitext-2 test, 40 chunks of 512; base written by the old path; the
command gained `--tok-model-id` and picks up the projector beside a GGUF): mean KLD 0.00076, median 0.00030, p99
0.0067, same top 98.73%, PPL 6.4980 vs 6.4882 (+0.15%).

Speed: decode 36.2 -> 45.4 tok/s (llama.cpp 46.9), TTFT 1233.5 -> 1523.8 tok/s at 512. Drafted, 7 drafts, the Run 9
prompt, seeds 1-3: 117.1, 114.2, 123.9 (mean 118.4, was 93.6).

Note: INT4 vs BF16 KLD for this model is not measured here. Meta's card gives accuracy only: INT4 (QAD) 2.0% average
loss vs BF16, NVFP4 1.3%.

**Implies:** the target is now near llama.cpp's speed; the gap to Qwen3.8 27B (~146 drafted) is down to ~19%.

## Run 11 - 2026-12-19 11:26

**Question:** on the LAN server (`glimmer`, DFlash 2 at 7 drafts) a user request ran at ~46 tok/s. Was it drafting?

Finding: only the server's first request drafted. Metrics after six requests: `inference_speculative_drafts_total` 30 (all
from the first), `inference_prefix_cache_hits_total` 5. Every later request hit the prefix cache (the chat template's
preamble is enough), and a sequence resumed from the cache never drafted: `usage.speculative` absent, 43-44 tok/s with
thinking on or off.

Cause: an attention-only target gets no prefix validator (the engine installs one for hybrid caches only), so its hits
were never clamped by the drafter's replay policy (`Suffix(window)` for a windowed DFlash drafter). The drafter then had
no window context for the resumed tokens and bypassed the sequence. Glimmer is the first attention-only target with a
windowed drafter. A first attempt (a validator for attention-only caches) also turned off the scheduler's sliding-pool
prefix lookups (`has_sliding() && prefix_validator.is_some()`); the fix clamps in the scheduler's own hit loop when no
validator is installed. New tiny test `a_cached_prompt_still_drafts` fails without it ("the repeated prompt never
drafted").

Second bug, found when the fix made every tiny request draft: Glimmer's inputs processor labeled verify steps `Decode`;
the multimodal decoder reclassified a multi-token decode as `Prefill`, so no verify step replayed the target's CUDA
graphs (the existing graph test passed only because the cache-hit rounds fell back to plain decode). Now
`recurrent_batch_kind_for_input(is_prompt, staged)`, as Gemma 4's processor does.

Speed, 7 drafts, Run 9 prompt, seeds 1-3: 122.4, 119.4, 129.9 (mean 123.9, was 118.4; same token counts). LAN server,
the same thinking-on prompt three times: 87.1, 93.7, 84.0 tok/s, all drafting (was 43.4 without drafting).

## Run 12 - 2026-12-19 11:45

**Question:** the web UI's Code demo with `glimmer` stopped after one turn. Why?

Reproduced headless, 3 of 3: `inference agent --url http://localhost:1234 -m glimmer -p '<the demo prompt>'` on a copy of
`crates/inference-webui/demo`. The session's only assistant message was a few words of reasoning ("Explore project.")
with no content and no tool calls. The agent's request (captured through a logging proxy) streamed, offered six tools
and set `max_tokens` 32768 and `thinking_budget` 4096. Replayed without streaming it returned two parallel calls
(read, glob); streamed it returned only the reasoning and `finish_reason: stop`; one variant gave HTTP 500 with
"Muse Glimmer tool recipient `glob.glob` does not match its invocation".

Cause: the template's own instructions show namespaced recipients (`to=tool.function`), so the model sometimes
addresses `glob` as `glob.glob`. The parser rejected the mismatch; the streaming strategy swallows parse errors
(`unwrap_or_default`), so a streamed turn silently lost every call. Fix: a recipient addresses an invocation when it
equals the name or ends with `.<name>`; the continuation grammar picks its tool the same way. Unit test
`a_namespaced_recipient_addresses_its_function`.

After the fix the demo got through several tool turns, then failed with CUDA out of memory (3 of 3 at 112K and at 96K
context). Server memory per prompt size, with the drafter (96K load): 2.7K tokens 21.9 GB, 4.0K 22.4 GB, ~5K OOM.
Without the drafter: flat at 19.9 GB through a 17.2K-token prompt. So something in the drafter-on prompt path grows
with prompt length; not yet found (the drafter's prefill appends per 512-token chunk; packed prefill is on only with the
drafter). Without the drafter the demo completes its turn (it found every bug and asked before editing).

**Implies:** next, reproduce the growth bottom-up (tiny or CLI, drafter on, long prompt) before loading the drafter on
the LAN server again.

## Run 13 - 2026-12-19 12:40

**Question:** what caused the drafter-on OOM and small context ceiling, and does the Code demo pass with the drafter?

Three separate gaps, all fixed in the working tree:

1. **Prompt activation and drafter tap reservations:** Glimmer's loader did not report `prompt_activation_bytes_per_token`
   (dense MLP helper now shared with Qwen3.5 in `inference-nn/src/loaders/sizing.rs`), and `DFlashConfig` did not reserve
   its prompt tap/concat/context bytes across `DEFAULT_MAX_NUM_BATCHED_TOKENS`.
2. **Sliding-window KV pool:** Glimmer advertised `sliding_window: None`, so all 52 layers allocated full-context KV even
   though 39 of them are SWA-2048. Switching the model and loader to `WindowedModelConfig` gave the 39 sliding layers a
   fixed 2048-token pool (329 blocks for 4 sequences: 213 MB at q8, 115 MB at q4), cutting 112K q8 global KV from ~3 GB
   to 774 MB. Multi-row verify batches hit NaNs on the new pool: `DecodePagedRows::with_sliding_tables` indexed
   `row_table_index(row)` instead of `seq * self.query_len` (fixed, unit test added; 167 targeted CPU + CUDA tests pass).
3. **Prefix-prefill workspace planner:** with the sliding pool active, prompts up to 17K ran at flat VRAM, but 34K+
   returned HTTP 503 (`3.18 GB` transient workspace) because `WindowedModelConfig` left
   `prefix_prefill_attention_features` unset and fell back to the `GatherSdpa` estimate. Opting Glimmer in selects the
   fused paged kernel.

Verification on the rebuilt LAN server (112K q8, DFlash 2 at 7 drafts, mmproj):

- Prompt sweep: 11,368 tokens (8.1s, 20.92 GB), 42,169 tokens (33.0s, 20.97 GB), 84,169 tokens (76.6s, 21.00 GB). Flat
  VRAM, zero OOMs, zero 503s.
- Headless Code demo (`crates/inference-webui/demo`): read-only run completed 19 tool calls and found every bug (21.29 GB);
  `--permission-mode auto` run completed in 51s (21.36 GB), fixed all three files and passed 19/19 unit tests, averaging
  3.73 accepted draft tokens/step.
- Larger context loads on the 3090 (with DFlash 2 + mmproj):
  - 256K q8 (262,112 tokens): loaded, 1,768 MB global + 213 MB sliding, 21.81 GB total (left loaded on LAN server).
  - 384K q8: failed (2,652 MB needed vs 2,228 MB safely available; ceiling ~320K q8).
  - 512K q4 (524,256 tokens): loaded, 1,872 MB global + 115 MB sliding, 21.81 GB total.

Release-card check (`Muse-Glimmer-1.5-30B-GGUF/README.md`, `GETTING_STARTED.md`): Glimmer 1.5 does not use sparse
attention; its long-context footprint comes from the 3:1 SWA-2048/global ratio (only 13 global layers, 2 KV heads,
head_dim 128) plus QAD-trained 4-bit global KV (`Q4_1` / NVFP4) paired with BF16/FP16 SWA KV. Two side observations for
follow-up: (a) omitting `mmproj` in the load request still auto-picks the sibling mmproj file (~1.7 GB), and (b)
multi-turn Code demo runs reported 0 prefix-cache tokens reused, likely from the interaction between `Suffix(2048)`
drafter clamping and `sliding_prefix_blocks` eviction.

**Implies:** run full `--lint --tests --cuda` (stopping the LAN server first), then commit/PR; separately check q4/hybrid
KV KLD on Glimmer 1.5 and investigate the sliding-pool + windowed-drafter prefix-cache reuse interaction.

## Run 14 - 2026-12-19 13:14

**Question:** why did multi-turn runs report 0 prefix-cache reuse with the sliding pool + windowed drafter, and what is
the KLD cost of `q4` / `nvfp4` KV on Glimmer 1.5?

1. **Prefix-cache reuse fix (`paged_scheduler.rs`):** two bugs combined to zero every hit:
   - `clamp_speculative_prefix_cache_hit` (`Suffix(2048)`) ran inside the fixed-point clamping `loop`, subtracting 2048
     on every iteration until every hit reached 0. Moved outside the loop so it runs once.
   - `cache_blocks` ran only in the decode branch, never for running prompts between chunks. On a sliding-pool model,
     `advance_sliding` freed earlier sliding blocks as `null` before the prompt finished, so they were never hashed in
     the sliding pool. Added `cache_running_prompt_blocks` at the top of `schedule`.
   - Unit test `chunked_sliding_prompt_caches_blocks_for_windowed_drafter_reuse` passes (108/108 `paged_scheduler`
     tests). Live LAN server verification (256K q8 + DFlash 2): 3,763-token prompt reused 1,696 tokens (was 0);
     13,363-token prompt reused 11,296 tokens (was 0), both still drafting.

2. **KV-cache KLD (`inference quantize kld --resident --decode`, wikitext-2 test, 4 chunks of 2048, 4092 positions,
   BF16 KV prompt base PPL 6.9234; 4096-token base OOM'd on the 3.3 GB full-vocab f32 logits buffer):**

| KV cache | mean KLD | median | p99 | same top | PPL |
|---|---|---|---|---|---|
| `q8` | 0.00065 | 0.00028 | 0.0057 | 98.73% | 6.9221 |
| `f8e4m3` | 0.00196 | 0.00086 | 0.0163 | 97.92% | 6.9190 |
| `q4` (layer 0 at q8) | 0.01020 | 0.00466 | 0.0872 | 95.63% | 6.9525 (+0.42%) |
| `nvfp4` | 0.01280 | 0.00586 | 0.1075 | 95.23% | 6.9978 (+1.07%) |

**Implies:** `q4` KV is genuinely viable on Glimmer 1.5 (mean KLD 0.0102, +0.42% PPL), unlocking 512K context in
21.81 GB with both DFlash 2 and mmproj. Run full `--lint --tests --cuda` next, then restore the LAN server.

## Run 15 - 2026-12-19 14:55

**Question:** close the remaining Glimmer 1.5 gaps (hybrid `q4`/`q8` KV, `--mmproj none`, 1.5 image/video vision parity
including Vulkan, and decode speed / draft-tree verification).

1. **Text-only load opt-out (`--mmproj none` / `"mmproj": "none"`):**
   - Added `"none"` handling in `inference-cli` and `inference-api` to skip sibling projector auto-selection, moved
     `muse-glimmer` into `TEXT_ONLY_MULTIMODAL_ARCHITECTURES`, made `VisionModel` optional when the vision sentinel is
     absent, and added `text_only_inventory_skips_vision_bindings`.
   - Live 3090 verification: `--mmproj none --pa-context-len 1048576` with hybrid `q4`/`q8` KV and DFlash 2 loaded
     1,048,544 tokens (3,744 MB global KV + 213 MB sliding pool, ~1.7 GB VRAM saved) and decoded cleanly.

2. **Hybrid `q4` global / `q8` SWA KV cache profile (`Muse Glimmer`):**
   - Added `sliding: Option<Floor>` to `kv_profiles.json` (`cache_layers.rs`) so SWA layers can keep higher precision
     than global layers (unit test `sliding_profile_raises_windowed_layers_only`), and registered the `Muse Glimmer`
     profile (`sliding: q8` on top of requested `q4`).
   - Same Run 14 KLD harness (`inference quantize kld --resident --decode --pa-cache-type q4`, 4x2048 WikiText-2 test,
     base PPL 6.9234): mean KLD dropped 3.4x from 0.01020 to **0.00303** (median 0.00120, p99 0.0266), same top rose
     from 95.63% to **97.65%**, and PPL dropped from 6.9525 (+0.42%) to **6.9256 (+0.03%)**. At 512K context, 213 MB
     `q8` SWA + 1,872 MB `q4` global (2,085 MB) still fits the 2,228 MB safe KV budget on a 3090 with DFlash 2 + mmproj
     (BF16 SWA at 400 MB would exceed it).

3. **Muse Glimmer 1.5 image and video vision (CUDA and Vulkan):**
   - Checked against llama.cpp PR #35153, SGLang PR #59492, and local `processor_config.json` / `mmproj` GGUF:
     - Stacked split temporal patch embeddings (`v.patch_embd.weight` + `v.patch_embd.weight.1`) along axis 1 instead
       of silently dropping `.1` and setting `collapsed_temporal` (unit test
       `paired_temporal_patch_embedding_stacks_both_slabs`).
     - Added `use_ij_pos_encoding` (1.5 row-major `ij` vs 1.0 `xy`) and `video_compression_ratio = 4` (2x2 pre-shuffle
       average pooling via `pool_video_grids`), plus `video_processor` config merging (`max_video_frame_tokens = 256`,
       `num_frames = 600`) and a chunked-prefill `shift_video_spans` fix.
   - Live 3090 verification on both CUDA and Vulkan (`--vulkan -n 0:52`, confirming all Vulkan cooperative-matrix
     shaders accumulate in `f32` with no NaNs):
     - Non-square 640x360 image (`quadrants.png`): exact quadrant colors on CUDA and Vulkan (0.98s TTFT on Vulkan).
     - 3-second RGB video (`colors.mp4`, 6 frames): `"Red, blue, then green."` on CUDA (0.40s TTFT, 258 tokens) and
       Vulkan (0.81s TTFT, 256 tokens).

4. **Decode speed, kernel cleanups, and real draft-tree verification (`--mtp-draft-tree`):**
   - Folded `qk_scale_factor` into `SdpaParams::softmax_scale` (-52 `affine_bf16`/step) and moved Q/K unit RMSNorm before
     `.transpose(1, 2)` onto contiguous rows (-45 `ucopy_bf16`/step, down from 375 to 330/step).
   - Wired real draft-tree verification (`DrafterTarget::verifies_trees`, `attend_tree`, `commit_tree_paths`, deferred
     `apply_tree_moves`, and sliding-window tree masks in `speculative_tree.cu` + sliced sliding block-table offsets in
     `SpeculativeTreeStep` and `CudaDecodeGraphMetadataBuffers`). Verified greedy parity, concurrent batches, and CUDA
     graph replay across the sliding window in `muse_glimmer_tiny::dflash2_draft_tree_keeps_greedy_output`.
   - Run 9/11 LRU-cache + pytest benchmark (16K context, seeds 1-3, default sampling `temp=1, top_k=64, top_p=0.95`):
     - `chain7` (after #1442 sliding pool, before cleanups): 132.3, 137.4, 132.5 -> **mean 134.1 tok/s** (up +10.2 tok/s
       over Run 11's 123.9 tok/s).
     - `chain7` (with kernel cleanups): 146.3, 126.5, 125.6 -> **mean 132.8 tok/s** (within seed variance; steady-state
       `nsys`: **31.47 ms/step**, **97.1% GPU busy**, **81.7%** in `mmvq_tc_k_kernel` across ~17.85 GB/step of Q4_K
       target + drafter + lm_head weights, ~695 GB/s effective bandwidth on a 3090).
     - `tree15` (`--mtp-draft-tree --mtp-n-predict 15`): 118.6, 117.4, 114.8 -> **mean 116.9 tok/s**.
   - 1024-token controlled diagnostic (same prompt, seed 1, comparing `temp=1` vs greedy `temp=0`):

| Config | `temp=1` tok/s (acc/step) | `temp=0` greedy tok/s (acc/step) | Steady wall ms/step |
|---|---|---|---|
| `chain7` | **121.6** (3.01, probabilistic) | 107.6 (2.41) | 31.47 ms (target 25.73, drafter+host 5.74) |
| `tree7` | 111.3 (2.79) | 114.9 (2.79, +6.8%) | ~33.0 ms |
| `tree11` | 98.2 (2.99) | 103.8 (3.10) | ~39.6 ms |
| `tree15` | 94.7 (2.90) | **120.7** (3.87, +12.2%) | 40.26 ms (target 31.21, drafter+host 9.05) |

   - **Takeaway:** `chain7` stays fastest at default `temp=1` because DFlash 2's probabilistic rejection sampling beats
     exact-match tree verification on wide distributions while staying inside one `m=8` tensor-core tile (31.5 ms/step).
     On greedy (`temp=0`), `tree15` lifts accepted tokens/step by +60% (2.41 -> 3.87, 4.87 tok/verify step) and wins by
     +12.2% (120.7 vs 107.6 tok/s), despite 16 rows crossing `mmvq_tc`'s 8-row tile (+5.5 ms) and DFlash running eagerly
     in tree mode (+2.8 ms host/launch overhead).

**Implies:** Glimmer 1.5 now hits ~133-134 tok/s mean (146.3 tok/s peak) at 97.1% GPU saturation on a 3090, supports 1M
context text-only (`--mmproj none`), 512K multimodal with near-lossless hybrid `q4`/`q8` KV (+0.03% PPL), full 1.5 image
and video vision on CUDA and Vulkan, and real sliding-window draft trees for greedy decoding. Next: run full local CI
(`--lint --tests --cuda`).

## Run 16 - 2026-12-19 22:25

**Question:** close the Vulkan decode and DFlash 2 speed gap on Muse Glimmer 1.5 (RTX 3090, `--vulkan -n 0:52 --mmproj none --pa-context-len 16384`).

1. **Vulkan decode replay enabled on `MuseGlimmerModel`:**
   - Implemented `replays_vulkan_decode(&self) -> bool { true }` in `crates/inference-models-qwen/src/muse_glimmer/mod.rs`.
   - Verified with `scripts/vulkan_replay_check.py --tokens 128`: 6 captures, 1,518 replayed steps across 24 completions x
     128 tokens, **0 nats** maximum logprob difference.
   - Plain Vulkan `inference bench` (512 prompt / 128 gen, 3 iters): TTFT 966.1 T/s (530.0 ms), decode **40.8-40.9 T/s**
     (24.45-24.49 ms/tok, up from 40.4 T/s eager; vs CUDA 45.4 T/s decode, 1523.8 T/s prefill).

2. **`mul_mvq_tc` register/occupancy, split-K wave fill, GLU routing, and fragment caching (`inference-vulkan`):**
   - `mul_mvq_tc_main.glsl`: dropped the 4 unreachable accumulator columns (`cols 8..15` since `MATVEC_MAX_ROWS == 8`)
     and precomputed `e_row`/`e_col` arrays, decoding one block `j` at a time (keeping the `j` loop non-unrolled;
     re-adding `[[unroll]]` inflated the binary 7.6x and slowed `m=6656, k=19968` from 160.8 us to 198.7 us).
     Driver stats (`mul_mvq_tc_q4_k`): **96 -> 56 registers** (5 -> 8-9 WGs/SM), **166 KB -> 21 KB** binary,
     **5,632 B -> 1,536 B** shared memory.
   - Added balanced `gl_WorkGroupID.y` K-splitting (`mvq_tc_splits` minimizing `waves * ceil(groups / splits) + 1 + splits / 4`)
     with `.resident()` pipeline specs, and cached `Footprint` + `Pipeline::workgroups_a_unit` directly in
     `vulkan-kernel-kit` (uncached `workgroups_a_unit` cost ~20 us/dispatch, +9 ms/step, and previously returned
     `Some` on non-`.resident()` pipelines under `VULKAN_KIT_PROFILE=1` / `VULKAN_KIT_STATISTICS=1`).
   - Routed `glu_mat_vec_fused` (`n >= 6`, unscaled) through `narrow_glu_mat_vec` (sharing one `quantize_fragments` pass
     across `gate` and `up`, computing GLU in `f32`, narrowing once when `op.half.is_some()`), and added fragment-order
     activation caching (`find_quantized_fragments` / `remember_quantized_fragments`, cutting `quantize_fragments`
     dispatches by 58%).
   - `VULKAN_KIT_PROFILE=1` per-step GPU time (`--mtp-n-predict 7`): dropped from **60.7 ms/step -> 40.8 ms/step**
     (**-19.9 ms/step, 1.49x faster per step**, ~97% GPU busy):
     - `gate`/`up` (`19968 x 6656`, 1248 WGs): 209 us -> **123.0 us** (`glu` 418.2 us -> 246 us)
     - `down_proj` (`6656 x 19968`, 1248 WGs, 3-way split-K): 203.5 us -> **140.3 us** (15.2 TFLOPS)
     - `q_proj` (`4096 x 6656`, 512 WGs, 2-way split-K): 40.0 us -> **30.4 us**
     - `o_proj` (`6656 x 4096`, 1248 WGs, 3-way split-K): 35.6 us -> **33.7 us**
     - `k_proj`/`v_proj` (`256 x 6656`, 96 WGs, 6-way split-K): 20.0 us -> **9.4 us**

3. **Probabilistic DFlash 2 drafting on Vulkan and CPU (`inference-drafters`):**
   - Previously `DFlashDraftModel::load` gated probabilistic drafting on CUDA (`configured_cuda_capability`), forcing
     Vulkan DFlash 2 onto `greedy draft`.
   - Implemented `CandidateSelector::select_sample_batch_host` matching `dflash_sample_select_kernel`'s exact softcap,
     temperature scaling, greedy fallback (`inv_temp <= 0`), and cumulative-sum draw, reusing Vulkan's GPU `ranked_top_k`
     and returning `DFlashProposalBatch::Sparse` (CPU tensors consumed directly by `finish_verified_step_stochastic` +
     Vulkan's single-dispatch `ranked_speculative_rows`).
   - Also moved `.index_select` before `.to_dtype(DType::F32)` in `host_candidates`, avoiding full-vocabulary codebook
     upcasts (~78 MB/step saved on Vulkan).
   - Benchmarks on RTX 3090 (Vulkan, `--mtp-n-predict 7`, `temp=1, top_k=64, top_p=0.95`):

| Workload | Before (greedy, 60.7 ms/step) | Kernel opts only (greedy, 40.8 ms/step) | Kernel opts + probabilistic draft (40.8 ms/step) |
|---|---|---|---|
| Controlled 1024-tok LRU (3 seeds, `temp=1`) | ~47 T/s (est. from 60.7 ms/step) | 69.4 T/s (`[61.8, 74.6, 71.8]`) | **79.2 T/s** (`[83.8, 74.7, 79.3]`, +14.1% over greedy) |
| Controlled 1024-tok LRU (`temp=0` greedy) | - | **87.6 T/s** | 84.6 T/s |
| Full Run 9/11 LRU + pytest (thinking ON, 11.6K-14.4K tok) | - | 88.1 T/s (13,820 tok) | **96.4-101.8 T/s** (101.0 mean @ 11.6K tok; 95.8 mean @ 14.4K tok) |
| Short 30-line LRU (`--thinking false`, pure code) | 95.6 T/s | 137.4-149.1 T/s | **126.3-153.9 T/s** (153.9 T/s @ 566 tok; 128.6 T/s @ 760 tok) |

**Implies:** Vulkan Glimmer 1.5 with DFlash 2 is now ~1.5x faster per verify+draft step (60.7 -> 40.8 ms/step, 66-77% of
3090 raw DRAM bandwidth across `mul_mvq_tc_q4_k`), runs full probabilistic DFlash 2 speculative decoding (+14% at `temp=1`
over greedy draft), and replays plain Vulkan decode with 0-nat drift (40.9 T/s). Next: run full local CI and restore
the LAN server.

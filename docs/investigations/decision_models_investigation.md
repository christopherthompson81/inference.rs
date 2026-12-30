# Decision models investigation (#660)

Decision models answer typed questions (choice, score, noul) about a `state` in one forward pass, generating no
tokens. #660 was filed for `ModernBertDecisionModel` (laya, Julia-1); this investigation scopes the whole class.

## Run 1 - 2026-10-27 19:18

Question: what does llama.cpp (970b51ce7, the reference) support as decision models, through what API, and which
checkpoints exist?

Command: read `tools/server/server-decision.{h,cpp}`, `common/common.h` (`common_decision_type`),
`src/models/{modern-bert,vllm-decision2,clef}.cpp`, `gguf-py/gguf/constants.py` (`Keys.Decision`),
`conversion/bert.py`, and the `/v1/systemone` section of `tools/server/README.md`; Hub searches by type name.

Finding: one endpoint, `POST /v1/systemone`, TypeSafe-compatible (typesafe.ai API): a `state` (text, object, array, or
chat messages with images), `files` / `images`, and `questions` keyed by id, each `choice` (criteria: option ->
description), `score` (2-10 level descriptions) or `noul` (optional true / false descriptions). The answer per
question: `choice` + `probabilities` + `confidence`; `score` (expected level) + `legend` + `probabilities` +
`confidence`; `noul` (P(true)). Probabilities are scaled by temperatures stored in the model
(`<arch>.decision.temperature.<type>[.<n-options bucket>]`, plus `score_bias`). Prompts come from a `systemone` chat
template in the model; a question can be evaluated in several option orders ("variants") and averaged.

Thirteen types, by how they read the answer:
- label logits at the last prompt token, on an ordinary causal LLM: openjev, lev (noul on a rating scale), nimble (all
  questions in the prompt), pplx-decider (1-2 letter labels), lfm2-d1 (labels by question type), granite-switch (a
  decision aLoRA), h2o-lightning (labels after an answer prefill), vllm-d3 (non-causal attention);
- hidden-state dot products: kev (last token against one end token per option);
- decision heads reading the embeddings output: laya / Julia-1 (ModernBERT plus `head_layers` pre-norm blocks, one
  marker token per option, three token types for the question types), lfm2-d1-omni (laya-like, another layout),
  vllm-decision2 (its own `vllm-decision2` architecture, options marked in the batch), clef (its own architecture, all
  questions in one prompt, decided jointly).

Checkpoints with real use (Hub downloads): clef-flash (Cloudflare, ~77K GGUF + 44K), laya (convaiinnovations, 58K;
multilingual 16K), kev-4b / 0.8b (52K GGUF), vllm-d3 (36K), h2o-lightning-4b (21K), Bespoke-Nimble-9B (21K),
OpenJev (14K), Julia-1 (12K), pplx-decider (11K), vllm Decision-2.0 (3.5K), granite-switch 4.1 (3K). Sizes run from
0.8B to 27B.

Implication: a scope decision. The endpoint, request parsing, answer formatting and temperatures are shared by all
types; the label-logit family rides on decoders we already run; laya / Julia-1, lfm2-d1-omni, vllm-decision2 and clef
each need a model head; kev needs hidden-state outputs.

## Run 2 - 2026-10-27 19:43

Question: does the first `/v1/systemone` path (decision checkpoints detected by their files, configs merged, the
ModernBERT decision head, prompts as laya's `build_sequence` / Julia-1's `sequence` build them) answer as the models'
own code does?

Command: `laya_ref.py` / `julia_ref.py` (laya's `RLAgent.system_one`, Julia-1's `TransformerEngine` +
`predict_typed`, CPU F32) over `decision_requests.py` (three states, eight questions: choice with 2/3/5 options,
score with 4/5 levels, noul with and without criteria, an object state, a state past laya's 512 tokens); then
`inference serve --cpu --dtype f32` on each checkpoint and `compare.py` (answers) / `compare_logits.py` (laya's
unrounded logits at its temperatures).

```
laya vs its rounded answers:      worst 4.70e-05, every choice the same (laya rounds to 4 decimals)
laya vs its logits + temperatures: worst 8.00e-07
Julia-1 vs its answers:           worst 9.63e-01, two choices differ
```

Finding: laya is exact. Julia-1 is not, though it runs the same model code, so the difference is in what reaches it
(its option rendering, its budgets, or its mmBERT tokenizer's encoding), not the head.

Implication: debug Julia-1 from its token ids (ours against `julia.data.sequence`) before its scores.

## Run 3 - 2026-10-27 19:48

Question: is Run 2's Julia-1 mismatch in its rendering, budgets or tokenizer?

Command: Julia-1's server log, then `ss -ltnp` on the port; rerun `compare.py` against `julia_ref.json` once the port
was free.

```
Error: Failed to bind the HTTP server to 0.0.0.0:18431 ... Address already in use (os error 98)
LISTEN 0.0.0.0:18431 users:(("inference",pid=561208)) - the laya server of the logits run, still up
Julia-1 vs its answers (its own server this time): worst 5.47e-06, every choice the same
```

Finding: none of the three. Run 2's Julia-1 run never served Julia-1: a laya server left from the run before still
held the port, so laya answered Julia-1's questions. Served on its own, Julia-1 matches its own engine to F32
precision, with its description-only options, its 256-token head budget and its 8192-token context.

Implication: both phase-1 checkpoints are exact. Next: the C ABI, the Python / C# / Rust SDK, tiny-checkpoint tests
and the docs, with `/v1/decisions` as the route and `/v1/systemone` as its TypeSafe alias.

## Run 4 - 2026-10-27 19:59

Question: do laya's variant folders (`multilingual/`, `typed-decisions/`, no root `config.json`) load by their files,
and does the multilingual one (its own encoder and tokenizer) match laya's code?

Command: `inference serve --cpu --dtype f32` on each folder, one request to `/v1/decisions`; `laya_ref.py` on
`multilingual/` (laya's code from the repository root on the path) and `compare_logits.py`.

```
multilingual:    loads, route -> billing (0.99999), angry 0.059
typed-decisions: loads, route -> billing (0.843),   angry 0.683
multilingual vs laya's logits + temperatures: worst 1.42e-06
```

Finding: both load from their folders alone, through `/v1/decisions` (the descriptive route; `/v1/systemone` stays
TypeSafe's alias), and the multilingual variant is exact. `typed-decisions/` was only loaded, not compared.

Implication: phase 1 is complete for the ModernBERT decision models: laya (three variants) and Julia-1.

## Run 5 - 2026-10-27 20:20

Question: phase 2, the label-logit types: what does llama.cpp's runtime do for them, where does each type's prompt
come from, and what does our engine lack?

Command: read `tools/server/server-decision.cpp` (`init`, `render_options`, `render`, `fill_task`,
`get_temperature`, `get_decision_confidence`, `format_answer`), `conversion/qwen.py` (`OpenJevModel`), openjev's
`helper/shim.py`; our `engine_logits.rs`, `pipeline/step.rs`, `pipeline/inputs_processor.rs`.

Finding:
- Prompts: llama.cpp's converter writes each type's prompt as a `systemone` chat template (ported from the model
  repo's shim; openjev's is a Qwen chat turn listing `[A] key: description` options and ending in an empty `<think>`
  block), its temperatures (`<arch>.decision.temperature.<type>[.<bucket>]`, buckets `2`, `3_5`, `6_10`, `11`; lev
  `small`/`mid`/`large`), score biases and `<arch>.decision.type`. The runtime renders the template with the state,
  the question and its options (each with a `label` for the coded types), tokenizes with special tokens parsed, and
  reads the logits of one label token per option at the last prompt position.
- Labels: openjev A-Z then a-z, each a single token; lev / granite-switch / nimble / pplx-decider / vllm-d3 the codes
  A-Z then AA-ZZ that are single tokens; h2o-lightning the `<arch>.decision.labels` texts; lfm2-d1 per question type,
  groups of tokens per option. Noul's options are `[true, false]` for openjev, granite-switch, lfm2-d1 and
  h2o-lightning. lev shows a choice in two orders and averages the reversed one back; its noul is read as a rating
  scale (9 labels) and answered as the expected rating.
- Answers: softmax at the temperature, plus the score bias for its level count; the variants averaged. Confidence is
  per type: TypeSafe's published formulas (choice `(p_max - 1/k) / (1 - 1/k)`, score one minus the mean distance to
  the mode over a uniform's) for most, normalized entropy for vllm-d3 and vllm-decision2. llama.cpp also uses
  TypeSafe's for laya, where laya's own code (and phase 1) uses normalized entropy; phase 1 follows laya.
- Our engine: `engine_logits` returns every position's full logits (`return_raw_logits` widens the logits window to
  the whole prompt in the inputs processor); a decision needs one position's.

Implication: (1) a last-position raw-logits mode: the forward returns logits instead of sampling, the inputs
processor keeps its usual last-token window; (2) the label-logit runtime ported from llama.cpp, driven by a decision
profile the GGUF's metadata gives (the safetensors checkpoints get built-in profiles, from the converter's templates,
later); (3) parity against llama.cpp's `/v1/systemone` on the same GGUF, starting with the smallest checkpoints.

## Run 6 - 2026-10-27 20:43

Question: does the label path (GGUF decision profile, `systemone` template rendered with a llama.cpp-style
`tojson`, label logits read by a capture logits processor on a one-token pass) match llama.cpp's `/v1/systemone` on
the nimble GGUF (Qwen3.5 9B, Q4_K_M)?

Command: llama.cpp `build_cuda/bin/llama-server -m Bespoke-Nimble-9B-v3-Q4_K_M.gguf -ngl 99 -c 8192 [-np 1]`;
ours `target/debug/inference serve --format gguf -m <dir> -f Bespoke-Nimble-9B-v3-Q4_K_M.gguf` (CUDA, bf16);
`scratchpad/decision/server_ref.py` (saves a server's answers over the synthetic `decision_requests.py` set),
`compare.py`, and `logit_check.py` (renders one prompt with jinja2, tokenizes it on llama.cpp, then both servers'
next-token top logprobs on those ids).

Finding:
- Engine: no new raw-logits mode was needed. A `CustomLogitsProcessor` sees the last position's logits before
  sampling (no penalties in deterministic sampling), so a `max_len: 1` completion over the rendered token ids with a
  capture processor yields the label logits; the prefix cache shares the request's common prompt.
- Prompt: token counts per request equal llama.cpp's (944, 1270, 1838), and both servers agree on the top labels.
- llama.cpp is not deterministic with its default 4 slots: the same request gave noul 0.398 then 0.373. With `-np 1`
  it repeats exactly, and its decision answer equals the one its own `/completion` logits give.
- Against the single-slot reference: same choice on every question; probabilities differ by up to 5.7e-2 (route
  3e-5, kind 9e-5; the near-even ones most). Our logprobs come in multiples of 1/16: the logits leave lm_head in bf16,
  whose step at magnitude 8-16 is 0.0625, so a label gap carries up to ~0.06 of rounding, which is the size of the
  differences. `--dtype f32` to rule it out fails on this model (`fused_decode_recurrence_cuda only supports
  f16/bf16`).

Implication: the label path matches up to bf16 logit rounding; f32 logits (lm_head in f32) would tighten every
label-type answer and is its own change across the models' heads. Next: a second family with the other options
(noul true first, canonical legend, entropy confidence), then tests.

## Run 7 - 2026-10-27 20:50

Question: does a second label family (vllm-d3-nano, Qwen3.5 2B, Q8_0: canonical legend, entropy confidence) match?

Command: as Run 6 with `ggml-org/vllm-d3-nano-GGUF` `vllm-d3-nano-Q8_0.gguf`; llama.cpp needs `-b 4096 -ub 4096`
here (`input (810 tokens) is too large to process. increase the physical batch size`), then `compare.py` and
`logit_check.py` on the `kind` question.

Finding:
- Same choices and prompt token counts (326, 388, 1621), but probabilities off by up to 0.12 and confidences far
  apart (kind 0.978 vs 0.702), more than bf16 rounding on a Q8_0 model explains.
- On identical token ids the raw next-token logprobs differ (llama.cpp top label -0.04, ours -0.39), so the gap is
  the forward, not the decision path.
- The GGUF sets `qwen35.attention.causal = false`: llama.cpp's `vllm_d3.py` converter writes it ("the full attention
  layers see the whole prompt", the checkpoint's `attention_mode: noncausal_full_attention`) and llama.cpp reads it
  into `hparams.causal_attn`, which also forces the whole prompt into one ubatch (the batch-size error above). We
  run the full-attention layers causally.

Implication: vllm-d3 needs a non-causal prompt pass in Qwen3.5's full-attention layers, with no prefix cache and no
chunked prefill for such a model; that is a model-side change of its own. Until then a GGUF whose decision profile
needs non-causal attention loads without the profile (with a warning), and `/v1/decisions` on a model without one
fails with a clear message instead of answering wrong.

## Run 8 - 2026-10-27 21:01

Question: can pplx-decider be checked against llama.cpp, and does OpenJev-Flash carry a profile?

Command: dumped the decision metadata of `perplexity-ai/pplx-decider-flash-gguf-v1.2` (`decider-flash-v1.2-q8_0.gguf`)
and `openjev/OpenJev-Flash-9B-GGUF` (`OpenJev-Flash-9B-Q4_K_M.gguf`); read pplx-decider-flash-v1.2's
`decision_config.json` and grepped llama.cpp's conversion and runtime for `noncausal` / `attention_mode`.

Finding:
- Neither GGUF has `<arch>.decision.*` or a `systemone` template (their publishers converted them, not llama.cpp's
  decision converter), so neither server serves them as decision models. Both deleted.
- Perplexity's GGUF sets `qwen35.attention.causal = false`, and the checkpoint's `decision_config.json` says
  `attention_mode: noncausal_full_attention` (with `pooling: last`).
- llama.cpp writes `causal = false` only in `VllmD3Model` (a subclass of `PplxDeciderModel`); `PplxDeciderModel`
  itself does not, and nothing else reads `attention_mode`. So a pplx-decider GGUF from llama.cpp's converter would
  run causally there (read from the code and config, not run). A candidate upstream report.
- The tiny decision test also passed under `nimble` after moving it off `pplx-decider`.

Implication: pplx-decider and vllm-d3 both need non-causal full attention; their families now load without a
decision profile whatever the GGUF's causal flag says. Supported and checked: nimble (Run 6); openjev next on
`ggml-org/OpenJev-GGUF` Q4_K_M (19.4 GB); lev has no GGUF to check against yet.

## Run 9 - 2026-10-27 21:41

Question: does openjev (letter labels, noul listed true first, per-type temperatures) match llama.cpp?

Command: `ggml-org/OpenJev-GGUF` `OpenJev-Q4_K_M.gguf` (Qwen3.5 27B, causal, `temperature.choice/score = 0.85`,
`noul = 1.555`); llama.cpp `llama-server -ngl 99 -c 8192 -np 1` alone on the GPU for `server_ref.py`, then ours
`serve --format gguf` alone, then `compare.py`.

Finding:
- First attempt: the llama.cpp server was still running (20 GB), so our auto device map put layers 2-63 on the CPU
  (17-19 prompt tok/s). Rerun with the GPU free: all 64 layers on cuda[0].
- With the default sequence count our third request failed with `CUDA_ERROR_OUT_OF_MEMORY`: the plan reserved 48 MB of
  activations (`max_seq_len: 4096, max_batch_size: 1`) for a 19.4 GB model on the 24 GB card, while a request's
  questions prefill together. `--max-seqs 1` serves it. A planning gap of its own (the concurrent prefill a decision
  request makes is not in the activation reserve), not a decision-path bug.
- With `--max-seqs 1`: token counts equal (239, 298, 1550), same choice on every question, probabilities within
  5.5e-2 (route 2e-5, kind 4e-5, repro noul 0.0332 vs 0.0330, which confirms the true-first order and noul's
  temperature); the near-even answers differ most, as in Run 6 (bf16 logits).

Implication: nimble and openjev match llama.cpp up to bf16 logit rounding. Left for later: f32 logits, non-causal
full attention (pplx-decider, vllm-d3), the activation reserve for concurrent prefill, lev (no GGUF to test).

## Run 10 - 2026-10-27 22:13

Question: with Qwen3.5's full-attention layers reading the prompt bidirectionally, does vllm-d3-nano match llama.cpp?

Command: Qwen3.5 `is_causal` (from the GGUF's `attention.causal`, or forced for the pplx-decider / vllm-d3 families):
prompt steps of the full-attention layers get an all-zero mask and `causal: false` flash params, the model refuses a
prompt with cached or earlier-chunk positions, packed prefill is off, and the pipeline sets no prefix cache and a
whole-context prompt chunk. `serve --format gguf ... vllm-d3-nano-Q8_0.gguf` with default flags, then `compare.py`
against Run 7's single-slot `d3_ref.json`.

Finding:
- First try (with `--prefix-cache-n 0 --max-prefill-chunk-tokens 8192`): `packed prefill requires causal varlen
  attention support` on the batched questions; packed prefill now reports unsupported for such a model.
- Then, with default flags: same choice on every question, worst probability difference 8.3e-3 (Run 7, causal:
  0.124); route 1.7e-4, kind 3.3e-4, repro 2.7e-4.
- Tiny Qwen3.5 checkpoint (CPU f32 and paged CUDA bf16): with `is_causal: false` the first row's logits move when
  the last token changes, with the causal default they do not.

Implication: vllm-d3 is served; pplx-decider takes the same path (forced non-causal, since llama.cpp's converter
does not write the flag for it) but has no llama.cpp-converted GGUF to check against.

## Run 11 - 2026-10-27 22:26

Question: how much of the nimble gap (Run 6, worst 5.7e-2) does an f32 lm_head output close?

Command: `ModelForwardContext::lm_head` feeds a GGUF head an f32 input (its kernels sum in f32 and write the input's
dtype, so the logits come out f32); nimble `compare.py` against `nimble_ref1.json`, then `logit_check.py` on
`repro` and `next` with llama.cpp (`-np 1`) beside ours.

Finding:
- Our logprobs no longer come in 1/16 steps.
- Decision answers: angry 1.0e-2 -> 4.1e-3, urgency 3.1e-2 -> 1.2e-2, route 3e-5 -> 6e-6; repro (5.7e-2 -> 5.1e-2)
  and next (3.5e-2 -> 5.3e-2) stay. Worst 5.25e-2.
- Raw logits on llama.cpp's token ids: next's A-B gap 0.864 vs llama.cpp 0.878 (close), so its decision gap comes
  from how the request's questions run (prefix reuse and batching on both sides), not the forward. repro's gap 2.06
  vs 1.50: the forward itself differs there, from bf16 activations over 32 layers (llama.cpp keeps f32
  activations); f32 activations are not an option for Qwen3.5 on CUDA (Run 6).

Implication: Run 6's "bf16 logit rounding is the size of the differences" was only part of it. The f32 head removes
the rounding at no measurable cost; the rest is activation precision and batching, not the decision path.
- Cost: `inference bench` on Qwen3.5-0.8B Q8_0 (CUDA), decode 128 tokens at depth 4: 553.1 / 553.2 tok/s before,
  551.5 / 549.6 after (about 0.4%, on a model whose 248K-row head is a large share of each step).
- Test: a tiny llama GGUF with a Q8_0 head, loaded in bf16 on the CPU, returns logits with nonzero low 16 bits; it
  fails without the change (an F32 GGUF head loads as a plain tensor and is left alone).

## Run 12 - 2026-10-27 22:55

Question: why does openjev 27B run out of memory on a request's batched questions (Run 9), and what should reserve
for it?

Command: `scratchpad/reserve/measure.sh`: a fresh `serve --prefix-cache-n 0 --max-prefill-chunk-tokens N
--max-num-batched-tokens N` per N, GPU memory sampled every 20 ms during one N-token completion, peak minus the
loaded level; Qwen3.5 0.8B Q8_0, nimble 9B and openjev 27B Q4_K_M. Then openjev's three requests twice in a row.

Finding:
- Peak prefill memory grows linearly: 0.8B 66 / 130 / 258 / 514 MiB at 512 / 1024 / 2048 / 4096 tokens; 9B 130 /
  226 / 482 / 962; 27B 194 / 354 MiB at 512 / 1024, and 1280 fails. The card exposes ~24143 MiB, so after loading
  the 27B (23689 MiB in use) about 450 MiB is left, against a planned activation reserve of 48 MB: the Qwen3.5
  estimate counts eager attention scores, which flash attention never materializes, and nothing else.
- The prompt pre-flight before each step (trim the pool, split the batch, or refuse) sized only the attention
  workspace, so a batch of the request's questions passed it and then failed in the forward. Request 2 alone
  succeeds on a fresh server; after requests 0 and 1 the pool holds ~300 MiB of other-shaped blocks.
- Per token, the most any length took: 135 / 266 / 397 KB (the 27B's 512-token point carries a fixed ~34 MiB). Dense
  Qwen3.5 now reports `66 KiB + 19 B x intermediate_size` (135.7 / 301 / 398 KB), which covers each.
- The pre-flight adds that estimate times the step's prompt tokens for a batch of more than one sequence. Applied to a
  single sequence too, it refused request 2's lone 512-token chunk (204 MB estimated, ~194 MiB real): one prompt's
  chunk is admitted on its attention workspace as before.
- Result: the six requests all succeed, `inference_cuda_prompt_batch_reductions_total 4`, no rejections, no OOM;
  openjev parity unchanged (worst 4.6e-2). A single sequence with a chunk past the headroom (`--max-prefill-chunk-tokens
  1536` on the 27B) still fails in the forward, as before.

Implication: a request's questions no longer exhaust memory; the load-time reserve is left alone (raising it would
take KV room from tuned setups), and the per-token figure is reported for dense Qwen3.5 only.

## Run 13 - 2026-10-28 08:22

Question: does kev (`ggml-org/Kev-0.8B-GGUF`, Q8_0) answer as llama.cpp's `/v1/systemone` does, with its pointer head
loaded in place of Qwen3.5's LM head and read from the raw-logits rows?

Command: `llama-server -m Kev-0.8B-Q8_0.gguf -np 1 -ngl 99` and `server_ref.py kev_ref.json`; then `inference serve
--format gguf -m .../kev -f Kev-0.8B-Q8_0.gguf` and `compare.py kev_ref.json` over the same three requests.

Finding:
- The GGUF is Qwen3.5 with `embedding_length_out 512`, `cls.output.{weight (Q8_0), bias}`, tied embeddings and no
  `output.weight`; one temperature (2.351) for all three types. llama.cpp's readout: the `[q | k]` rows of the last
  prompt token and of each `<|box_end|>`, `q_last . k_option / sqrt(256)`, then the shared softmax.
- Ours: same prompt token counts (106 / 156 / 1475), same choice on all 8 questions, worst difference 1.33e-2 (a noul),
  the rest 4.9e-4 to 8.5e-3. A chat request to the model is refused (its output is the head, not vocabulary logits).

Implication: kev is supported; the remaining gap is of the size the label families show (bf16 activations).

## Run 14 - 2026-10-28 08:48

Question: does h2o-lightning (`h2oai/h2o-lightning-4b-gguf`, Q4_K_M) answer as llama.cpp does, with its texts written
the way its Python shim writes them?

Command: `llama-server -np 1 -ngl 99` with `server_ref_h2o.py` over the shared set plus one h2o request (no type and
no instructions, `yes`/`no` noul aliases, a one-level score, `<|im_end|>` and `</think>` in the state, floats such as
1e20 and 1e-7, non-ASCII object instructions, a trailing-space last option); then ours with `compare_h2o.py`. Also
`h2o_long.py`: one ~140 KB log state past the 32000-token budget, against both (llama.cpp with `-c 40000`).

Finding:
- The GGUF (h2oai's own) carries `decision.labels` (255, each with a leading space, after the `Answer:` prefill), per-type
  temperatures (0.75 / 0.65 / 0.8) and `image` 1.0, a `qwen2` pre-tokenizer on `qwen35`.
- Prompt token counts equal on all four requests (297 / 343 / 1595 / 635) and on the long one (64158); same choice on
  all 12 questions; worst difference 5.85e-2 (a score), most under 1e-2; the long state within 3e-3.

Implication: h2o-lightning is supported for text. Image input (its mmproj) stays open with the other families'.

## Run 15 - 2026-10-28 09:11

Question: does lfm2-d1 (`LiquidAI/d1-3B-GGUF`, Q8_0, LFM2) answer as llama.cpp does, with labels chosen per question
and each scored by the best logit of its spellings?

Command: `llama-server -np 1 -ngl 99` with `server_ref_d1.py` over the shared set plus two d1 requests (a null state;
an object state with floats, letter keys, underscore keys, 30 options, a described noul); ours with `compare_d1.py`.

Finding:
- The GGUF has no temperatures (all 1) and a template that writes a non-text state with `tojson(indent=2)`, which our
  `tojson` did not take; it now takes `indent`, `separators` and `ensure_ascii`, and writes floats as Python's `repr`,
  as llama.cpp's jinja does.
- Prompt token counts equal on all five requests (152 / 239 / 1498 / 27 / 576), same choice on all 13 questions, worst
  difference 1.10e-2 (a noul), most under 5e-3.
- A first tiny-model check failed on a test bug, not the code: the tiny GGUF's choice temperature is 2.0 and the
  expected value used 1.0.

Implication: lfm2-d1 is supported for text. Its noul needs single-token `yes` / `no` (as in llama.cpp).

## Run 17 - 2026-10-28 10:46

Question: does clef (`ggml-org/Clef-Flash-GGUF`, Q4_K_M; Qwen3.5-9B with a joint head) answer as llama.cpp does?

Command: `llama-server -np 1 -ngl 99 -b 8192 -ub 8192 -c 16384` (at the default batch of 512, the 925-token request
fails: clef needs the whole prompt in one batch), `server_ref.py` over the shared set and `server_ref_clef.py` with
one clef request (unsorted object keys, a literal `<<clef:sep>>` and `<|im_end|>` in the state, choice keys
out of order, object instructions and descriptions, floats, a described noul); ours with `compare.py` /
`compare_clef.py`.

Finding:
- The GGUF is `general.architecture clef` with `qwen35`'s keys under `clef.`, `decision.{routing_block_count 2,
  block_count 4, head_count 16}`, layer-norm eps 1e-5, head width 1024 and feed-forward 4096 (from the tensor shapes),
  Q8_0 head matrices, f32 norms and biases, a BF16 1-D `scorer_out`, a Q8_0 `output.weight` that the lexical prior
  reads by option token. No temperatures.
- Ours renames the architecture to `qwen35` at load, binds the head under llama.cpp's names, runs the trunk through
  the raw-logits pass (its output is then the normed hidden state), and a `JointDecision` engine request runs the
  head over those rows and the span layout built from the piecewise tokenized template.
- Prompt token counts equal (324 / 392 / 925 / 328), same choice on all 11 questions, choices sorted alike; worst
  difference 6.7e-2 (a noul), the rest under 2.3e-2.

Implication: clef is supported for text (#670). The hidden rows go to the host between the two steps (16 KB a token
at 4096 wide), fine for its prompts; image input stays open.

## Run 18 - 2026-10-28 11:16

Question: does vllm-decision2 (`vllm-sr/Decision-2.0-Kai-0.6B`, Qwen3 with an option head) answer as llama.cpp does?

Command: the published `vllm-sr/Decision-2.0-Kai-0.6B-GGUF` (Q8_0) in `llama-server`; then llama.cpp's
`convert_hf_to_gguf.py --outtype q8_0` on the safetensors repo, served with `-np 1 -b 8192 -ub 8192 -c 16384`;
`server_ref.py` over the shared set and `server_ref_d2.py` with one more request (noul criteria listing `true` first,
a 5-level score with an object level, object instructions and descriptions), and one with a numeric instruction;
ours with `compare.py` / `compare_d2.py`.

Finding:
- vllm-sr's own GGUFs are another layout (`general.architecture qwen3`, `decision.type decision2`,
  `decision2.candidate_*` tensors, no `systemone` template): llama.cpp refuses them (`wrong number of tensors;
  expected 320, got 310`). Only llama.cpp's conversion is supported, here and there.
- The conversion: `general.architecture vllm-decision2` with qwen3's keys under it, `decision.{option_norm,
  query_norm, key, query, option_mlp, query_mlp, scorer_out}` in F32 (head width 256), LayerNorm eps 1e-5, a score bias
  for 5 levels, and a template with one question per prompt whose option spans come before the question span.
- Ours renames the architecture to `qwen3`, loads the head on the shared decoder (its output is then the normed
  hidden state), and reuses clef's piece layout and `JointDecision` request, one prompt per question. The first run
  failed on that order: options were tied to the question before them; in a one-question prompt they now belong to
  it.
- Prompt token counts equal (284 / 361 / 1568 / 342), same choice on all 11 questions, worst difference 2.1e-2;
  the key-sorted legend is the same; both refuse the numeric instruction with the same check.

Implication: vllm-decision2 is supported from llama.cpp's conversion (#671).

## Run 19 - 2026-10-28 12:17

Question: does lfm2-d1-omni (`LiquidAI/d1-omni-600M-GGUF`, Q8_0) answer text questions as llama.cpp does?

Command: `llama-server -np 1 -ngl 99 -b 16384 -ub 16384 -c 16384` with `server_ref.py` over the shared set, then
`server_ref_omni.py` with three more requests (a null state; yes/no noul descriptions, special-token text and a
literal `<<d1omni:sep>>` in the state, 40 long options past their budget; a ~4000-line state past the 16384-token
limit); ours with `compare.py` / `compare_omni.py`.

Finding:
- The GGUF is `lfm2` with `attention.causal false`, 16 trunk blocks (short convolutions, attention blocks with 8 KV
  heads) and 2 head blocks (fused qkv, LayerNorms and a ReLU MLP with biases, 16 heads), `token_types`, a `cls.*`
  scorer, the mask token in `tokenizer.ggml.mask_token_id`, temperatures by question type and option bucket.
- Ours loads it as an embedding model (`lfm2decision`): the trunk under its GGUF names with centred three-tap
  convolutions and non-causal attention, laya's head blocks and scorer. The API renders the template, cuts the
  question and option pieces to their budgets and the state to the room left, and sends the tokens with their
  `[MASK]` markers (`RequestMessage::DecisionTokens`).
- The profile was first dropped: the non-causal check written for Qwen3.5's types refused `lfm2`; it does not apply
  to an encoder.
- Prompt token counts equal on all six requests (152 / 224 / 1496 / 37 / 1055 / 16384); same choice on 11 of 12
  questions, worst difference 2.0e-2. The other is a near-tie of 40 options (0.0562 against 0.0532 at the top),
  which a 4.3e-3 difference flips.

Implication: lfm2-d1-omni is supported for text (#672). Images and audio, through its mmproj, stay open.

## Run 20 - 2026-10-28 13:24

Question: do the label-coded types answer image questions as llama.cpp does, through the multimodal pipelines?

Command: two synthetic PNGs (a red sign reading STOP, a receipt-like card; `scratchpad/media`), sent once as `images`
and once as an `image_url` part of a chat-message state (`media_requests.py`), to `llama-server --mmproj ...` and
to ours (the projector found beside the GGUF), for h2o-lightning-4b (Qwen3.5), d1-3B (LFM2-VL) and vllm-d3-nano
(Qwen3.5, bidirectional); `media_compare.py` side by side.

Finding:
- The prompt renders each image as the model's own one-image placeholder (`<|vision_start|><|image_pad|><|vision_end|>`
  for Qwen, `<image>` for LFM2-VL), which a `MultimodalTokens` request carries with the images; the inputs processor
  expands it as it does a chat's. Prompt token counts then equal llama.cpp's on every request (h2o 332 / 365, d1
  236 / 318, d3 356 / 403), so the image spans are the same length.
- The usage first counted one placeholder an image (174 against 332); it now reads the prompt tokens of the pass.
- vllm-d3 failed: `a bidirectional Qwen3.5 prompt runs in one pass` with offsets 42, the prompt split at the image by
  the media-aware chunk planner. A model that reads its prompt both ways now gets no scheduler-visible prompt
  chunks and no step-level plan.
- Same choice on every question; worst difference h2o 6.8e-3, d1 7.8e-4, d3 2.5e-2.

Implication: images work for the label types (openjev, pplx-decider and vllm-d3 share h2o's Qwen path; openjev and
pplx not run). clef (images in its joint prompt) and lfm2-d1-omni (images and audio through its own encoders) are
next.

## Run 21 - 2026-10-28 13:52

Question: does clef answer image questions as llama.cpp does?

Command: `llama-server --mmproj mmproj-Clef-Flash-Q8_0.gguf -np 1 -b 8192 -ub 8192 -c 16384` over `media_requests.py`;
ours (the projector beside the GGUF) the same; `media_compare.py`.

Finding:
- First run: `multimodal GGUF architecture clef is not supported`: the multimodal and config-synthesis paths open the
  archive without the `clef` -> `qwen35` rename. One helper now aliases clef and vllm-decision2 wherever a model
  archive opens; Qwen3.5's multimodal model passes `joint_decision` to its text model.
- Second run: two choices wrong (worst 0.86) and 289 / 304 tokens against 299 / 314. The Qwen inputs processor
  detokenizes the prompt, expands each image placeholder and tokenizes the whole text again, which merges tokens
  across clef's piece boundaries and moves the spans. A prompt that arrives as tokens (`MultimodalTokens`) now keeps
  them: each image placeholder is replaced by the run of pads the expansion gives it, and later passes keep the
  sequence's tokens. Its spans then move by the images' expansion (they all come after the images).
- Then: prompt token counts equal (299 / 314), same choice on all four questions, worst difference 9.2e-3; h2o's
  image answers unchanged (6.8e-3).

Implication: clef takes images. lfm2-d1-omni's images and audio need its own vision and audio encoders under the
LFM2 encoder, the remaining media item.

## Run 22 - 2026-10-28 14:30

Question: what does lfm2-d1-omni's image and audio input take, from llama.cpp's code (`conversion/lfm2.py`
`D1OmniMmprojModel`, `tools/mtmd/models/{siglip,conformer}.cpp`, `mtmd.cpp`, `mtmd-audio.cpp`, `src/models/lfm2.cpp`,
`server-decision.cpp` `fill_task_d1omni`) and `mmproj-d1-omni-600M-Q8_0.gguf`'s metadata?

Finding:
- One projector GGUF with two towers under llama.cpp's clip names. Vision (`v.*`, `mm.1` / `mm.2`): LFM2-VL's
  SigLIP2 NaFlex tower (768 wide, 12 blocks, patch 16, learned positions resized), pixel unshuffle by 2, the projector
  MLP with the exact (erf) GELU and no input norm; images normalized to [-1, 1]; LFM2-VL's tiles and thumbnail
  without separator tokens. Audio (`a.*`, `mm.a.mlp.*`): a NeMo FastConformer (512 wide, 17 blocks, 8 heads, dw
  striding to 8x, relative positions, 128 mel bins), its adapter (LayerNorm, MLP with erf GELU) and a residual block
  (LayerNorm, down, up); features as NeMo's (preemphasis 0.97, natural log, per-feature normalization, symmetric
  Hann window), clips padded to 0.5 s and cut to 30 s, one frame per hop.
- The media embeddings come first in the batch, positions continuing into the text. In the trunk the media never
  read the text; in the head the text and the media read only their own kind; a short convolution's last media entry
  does not read the text on its right.
- The prompt budget becomes 896 tokens with images and 15360 with audio (capped by what the media leave of 16384);
  the markers move by the media's length; answers with media are uncalibrated (temperature 1). A request has images
  or one audio clip, not both.

Implication: our pieces cover most of it (LFM2-VL's tower and image processor; Parakeet's FastConformer and NeMo
features, under other names). Plan: images first (the projector merged into the d1-omni load, the vision tower,
the media prefix and its masks, media carried by `DecisionTokens`), checked against llama.cpp; then audio.

## Run 23 - 2026-10-28 14:40

Question: do lfm2-d1-omni's image answers and token counts match llama.cpp's?

Command: `llama-server -m d1-omni-600M-Q8_0.gguf --mmproj mmproj-d1-omni-600M-Q8_0.gguf -np 1 -ngl 99 -b 16384
-ub 16384 -c 16384` against `inference serve ... --mmproj mmproj-d1-omni-600M-Q8_0.gguf` (CUDA, BF16), over
`media_requests.py` (two 320x240 synthetic images, a data URL and a chat-state `image_url` part), then two more: a
1200x800 synthetic chart (tiled) and two images in one request.

Finding:
- The first load failed: `Expected text AutoDeviceMapParams for this model!`. The `--mmproj` path hands the
  embedding loader multimodal params, and the default activation estimate only took text ones; it now reads the
  sequence length and batch from either.
- Answers matched at once (worst 9.9e-4, same choices), but usage was 57 / 109 against 217 / 269: the media rows
  (80 an image here) are built inside the model, so the sequence never counted them. The model now keeps a
  request's projected media in `DecisionMedia` (computed once, shared by its questions) and the API adds their rows.
- Then: usage equal on all four requests (217, 269, 3630 tiled, 185 for two images); worst differences 9.9e-4,
  1.7e-3 and 1.8e-2 (the two-image question), same choices everywhere.
- llama.cpp caps the text at min(896, 16384 - media rows) and refuses below 64. The API cuts the text before the
  rows are known, so the model refuses a prompt whose media and text overflow the 16384 positions (llama.cpp would
  cut the text further). Only many large tiled images reach it; audio (at most 375 rows) cannot.

Implication: images work. Audio next: the projector's FastConformer and adapter.

## Run 24 - 2026-10-28 14:46

Question: does lfm2-d1-omni's audio path (our Parakeet encoder over the projector's `a.*` tensors, NeMo features,
the adapter and its residual block) match llama.cpp's?

Command: the same two servers over three synthetic clips sent as `files` data URLs: a 3 s 440 Hz tone, 1.7 s of
white noise at 22.05 kHz (resampled) and a 0.125 s blip (padded to 0.5 s).

Finding:
- llama.cpp's graph (`models/conformer.cpp`, shared with LFM2-Audio) is NeMo's FastConformer: dw_striding to 8x,
  macaron SiLU feed-forwards at half weight, Transformer-XL relative attention with no input scaling, a symmetric
  kernel-9 depthwise conv with the batch norm folded into a scale and shift, then the adapter (LayerNorm, MLP with
  erf GELU) and `x + up(gelu(down(LayerNorm(x))))`. Its features normalize over `samples / hop` frames, as our
  `NemoMel` does; the positions are the same sinusoid table.
- Our encoder takes llama.cpp's tensors renamed, the 1x1 and depthwise convs reshaped to PyTorch's layouts and the
  conv norm read as already folded when the GGUF has no running statistics.
- First run: usage equal (144, 112, 82); worst differences 1.6e-3, 3.7e-3, 4.5e-3 on the choices and 7.9e-3,
  8.5e-3, 1.7e-2 on the noul questions; same choices on all six.
- Every media request logged `CUDA memory maintenance failed ... CUDA_ERROR_INVALID_CONTEXT` (images too; none for
  text). With the media cache disabled it went away: the cached device tensor was freed when the request dropped
  its `DecisionMedia`, off the engine thread. The cache now holds a host copy; no warnings since, answers unchanged.
- Images with audio, or two clips, are refused with a 400 before any model work.

Implication: d1-omni takes images and audio with llama.cpp's token counts. Left: unit tests, the guide, full CI.

## Run 25 - 2026-10-28 16:00

Question: what does granite-switch (#679) take, from llama.cpp's code (`src/models/granite-switch.cpp`,
`conversion/granite.py` `GraniteSwitchModel`, `server-decision.cpp`) and the 3B preview's `config.json` /
`adapter_index.json`, and which of our pieces can carry it?

Finding:
- A dense, all-attention Granite (embedding, residual, attention and logit multipliers; fused `attn_qkv` in the
  GGUF; the checkpoint's `num_hidden_layers` counts weightless switch layers the converter drops). Every q, k, v,
  o, gate, up and down projection carries stacked LoRA factors `{slots, rank, in}` / `{slots, out, rank}`; slot 0
  is zero (the base model) and slot `i + 1` adapter `i`. The 3B preview lists 12 adapters (citations, query
  rewrite, hallucination detection, answerability, guardrails, ...), each `lora` or `alora`, each with a control
  token; a GGUF with a `decision` adapter is a decision model.
- Routing: a one-head attention layer after the blocks, K = +gain (15) at a control token and -gain elsewhere,
  V = the token's slot, Q = 1, causal. A token's slot is the rounded mean of the slots of the control tokens at or
  before it (one visible control token outweighs the rest by e^30), 0 with none. The control token's own input
  embedding is that of a substitute token (`adapter.token_ids_substitute`).
- Decisions: a label-logit type, codes A..Z then the two-letter codes that are one token, noul true first. The
  `systemone` template opens the question turn with `<|decision|> DECISION` (the control token stands for the
  first token of `### DECISION`), so everything after it runs the decision aLoRA.
- Ours: the runtime LoRA path already applies per-row (per-token) slots: `LoraExecution` keeps `row_slots` over the
  flattened tokens, filled today per sequence from the request's adapter lease, and every linear built with a
  registry is wrapped (`maybe_wrap_dynamic_lora`). Granite exists (`granite.rs`, the GGUF `granite` architecture).

Implication: plan
1. the `graniteswitch` GGUF loaded as our dense Granite (fused qkv split, multipliers);
2. its stacked factors registered as resident runtime adapters, one per slot;
3. each step's execution given per-token row slots from the control tokens (the router's rule, computed on the
   host from the sequence's tokens);
4. the substitute embeddings for control tokens;
5. the decision profile on the label path, then parity against llama.cpp with the 8B Q8_0 GGUF.

## Run 26 - 2026-10-28 16:22

Question: does granite-switch, built as planned in Run 25, match llama.cpp on decisions and on chat?

Command: `inference serve -m <dir> -f granite-switch-4.1-8b-Q8_0.gguf` against `llama-server -np 1 -ngl 99 -c 16384`,
over `decision_requests.py` (`server_ref.py`), then greedy raw completions (`chat_cmp.py`): one through the base
model, one with `<|guardian-core|>` in the prompt. Negative control: the same decisions with the step's switched
execution dropped.

Finding:
- The 8B Q8_0 GGUF: 40 blocks, fused `attn_qkv`, tied embeddings, 2 adapters (`<|guardian-core|>` slot 1,
  `<|decision|>` slot 2, substitutes `<` and `###`), rank 64, BF16 factors `{slots, rank, in}` / `{slots, out, rank}`.
- First load: `hybrid cache has no recurrent state pool`. Our Granite always kept a hybrid cache, and the engine
  reserves recurrent state for any hybrid cache; an all-attention Granite now keeps a normal one.
- Then decisions matched on the first run: usage equal (209, 263, 1534), worst difference 1.3e-2 (a score question),
  same choices on all eight.
- Control (no adapter deltas, substitution kept): worst 0.435 (a choice's probability), so the decision adapter
  carries the answers.
- Chat: the same greedy text and token counts on both ("The capital of France is Paris.", 20 + 8 tokens; "Yes" from
  the guardian adapter, 34 + 2).
- A unit test of the routing rule failed on a tie (slots 1 and 2 visible: llama.cpp rounds 1.5 up); the e^-30 leak
  computed in f64 left 1.49999999999997. The slot is now computed in f32, as the router's softmax runs.

Implication: granite-switch decides and chats through its adapters. Left: tests, the guide, full CI.

## Run 27 - 2026-10-28 18:56

Question: do laya and Julia-1 load from llama.cpp's GGUFs (`ggml-org/Laya-GGUF`, `ggml-org/Julia-1-GGUF`) and match
llama.cpp's server?

Command: `llama-server -np 1 -ngl 99 -b 8192 -ub 8192` (the default batch refuses the 742-token request) and
`inference serve -m <dir> -f <file>` over `decision_requests.py` (`server_ref.py`); for Julia-1 also our safetensors
checkpoint, and the BF16 GGUF in both (ours `--dtype f32`).

Finding:
- The GGUFs: `modern-bert` with `decision.type = laya`, `block_count` = the encoder's blocks plus
  `decision.block_count` head blocks (biased, plain MLP), `cls.*` the scorer and `token_types` the type embedding;
  per-layer `feed_forward_length` arrays; `decision.max_head_tokens` (192 laya, 256 Julia-1); laya's temperatures as
  `decision.temperature.<type>[.<2|3_5|6_10|11>]`, Julia-1 none. Both name the family `laya`; only the `systemone`
  template tells them apart (laya writes a score's options as `level <key>`, Julia-1 the descriptions alone).
- Ours: the ModernBERT GGUF bindings for the encoder's blocks under `encoder.`, the head blocks and scorer under the
  safetensors names, and a decision section from the metadata (family from the template, specials from the
  tokenizer, `max_len` the context as llama.cpp cuts, the head budget, temperatures). The ModernBERT config reader now
  takes a per-layer array's first value. Julia-1 also needed llama.cpp's `mmbert` pre-tokenizer: added as its
  `tokenizer.json` builds it (byte-fallback BPE, spaces as `▁`, Metaspace split, control tokens whole).
- laya Q8_0: usage equal (136, 193, 1494), worst 9.2e-3 (a score question), same choices.
- Julia-1 Q8_0: usage equal (110, 166, 1478), same choices, but score and noul probabilities apart by up to 0.39; our
  safetensors run is as far from both (0.34 from our GGUF, 0.25 from llama.cpp). BF16 GGUF in both: worst 5.8e-2 (the
  same score question), the rest within 2.5e-2. llama.cpp's own answer to that question moves from a score of 2.37
  (BF16) to 2.86 (Q8_0): Julia-1's uncalibrated score and noul logits are quantization sensitive.

Implication: both load from GGUF; Julia-1's parity holds at BF16. Next: tests, then pplx-decider on real weights.

## Run 28 - 2026-10-28 19:15

Question: does lev, which had no GGUF to check against (Runs 7, 8), match llama.cpp?

Command: `interfaze-ai/lev` (a LoRA on `Qwen/Qwen3.5-4B`) through llama.cpp's converter, which merges the adapter
into the base (`python3 -E convert_hf_to_gguf.py <lev dir> --outtype q8_0`, 4.5 GB); then `llama-server -np 1 -ngl 99
-c 16384` and `inference serve -m <dir> -f lev-Q8_0.gguf` over `decision_requests.py`.

Finding:
- The converter merges at its own scale (`lora_alpha / r` = 2); the release's `lev_release.json` also lists an
  `adapter_scale` of 0.25, which it does not read. Both engines run the converted GGUF, so the comparison stands
  either way.
- Usage equal (488, 608, 2448); same choices on all eight questions; worst 3.3e-2 (a noul question, read on the 0-8
  rating scale, which spreads a small logit difference over nine labels); choices within 6.9e-3, scores within 7.3e-3.

Implication: lev is verified. Left in #660: pplx-decider on real weights.

## Run 29 - 2026-10-28 19:35

Question: does pplx-decider match llama.cpp on real weights?

Command: `perplexity-ai/pplx-decider-flash-v1.2` (safetensors, `decision_config.json`, `readout.safetensors`) through
`python3 -E convert_hf_to_gguf.py --outtype q8_0` (the published `pplx-decider-flash-gguf-v1.2` has no decision
profile, Run 8); `llama-server -np 1 -ngl 99 -b 8192 -ub 8192 -c 16384` and `inference serve -m <dir> -f <file>` over
`decision_requests.py`; then the same GGUF copied with `qwen35.attention.causal = false` added (gguf-py's
`copy_with_new_metadata`) under llama.cpp.

Finding:
- The converted GGUF has `qwen35.decision.type` but no `attention.causal`, as Run 8 read from the converter's code.
- Against llama.cpp on it: usage equal (311, 373, 1611), same choices, but probabilities apart by up to 0.21 (a
  choice question), in both directions. Ours runs the family non-causally, as the checkpoint's `attention_mode:
  noncausal_full_attention` says; llama.cpp runs it causally.
- With `causal = false` set, llama.cpp against ours: usage equal, same choices, worst 1.3e-2 (a noul question), the
  choices within 5.2e-4.

Implication: pplx-decider is verified. llama.cpp's `PplxDeciderModel` conversion should write `causal = false`, as
its `VllmD3Model` subclass does: a report for the user to file upstream. With laya and Julia-1 from GGUF (Run 27) and
lev (Run 28), #660's listed items are all checked.

## Run 30 - 2026-12-30 09:18

Question: do Clef 2 and Clef Omni, over Qwen4 MoE and the Qwen3-Omni thinker, answer as llama.cpp does on tiny random
weights, as Clef does?

Command: `scripts/clef_tiny_reference.py` (llama.cpp 6e5718293 converts each checkpoint; `llama-server` answers from the
F32-widened pair on the CPU) and `tests/integration/clef_tiny.rs`; then the published `joint_schema_model.py` of
clef-omni over transformers' thinker, on the same text requests.

Finding:
- Clef: within 1.6e-5 of llama.cpp at once, from safetensors, from llama.cpp's pair and from ours.
- Clef 2 and Clef Omni: apart by 2e-4 to 1.6e-2, more with a longer prompt. The published code gives our numbers (1e-6),
  not llama.cpp's.
- `llama-eval-callback` against a hand-written first layer: everything before the rotation is equal, and the rotated
  queries are not. Not the F16 keys and values of flash attention (`-fa off` moves nothing), nor the frequencies'
  repeated products: at `rope_theta` 256, where those are exact, the gap grows to 0.33.
- llama.cpp's interleaved rotation gives a frequency that no section claims the fourth position, which is 0 for text;
  transformers gives it the time position. The tiny sections `[4, 2, 2]` leave one frequency of eight so, the published
  `[24, 20, 20]` two of 64 (the 62nd and 63rd, 1e6^-0.95 and 1e6^-0.97: a turn of 0.016 at position 8192).
- With the sections `[3, 3, 2]`, which claim all eight, llama.cpp and the published code agree to 4e-8.
- A request that spells `<<clef:` reads differently in the published code, which has no markers to protect: ours and
  llama.cpp's put a space for the colon.

Implication: the fixtures use sections that claim every frequency. On the real models the gap is llama.cpp's and small.

## Run 31 - 2026-12-30 09:39

Question: what is left of the gap for pictures and clips, and why does a UQFF of a Clef answer 0.002 to 0.04 apart from
the model that wrote it?

Command: the tiny tests again, the published `joint_schema_model.py` on every request with media, and a listing of the
written UQFF's tensors.

Finding:
- llama.cpp is up to 0.06 from the published code on Clef Omni's clips, in tiny weights; ours is within 5e-6 of it on every
  request whose media fit the model's sizes. The Clef Omni fixture therefore holds the published code's answers.
- A picture that must be resized: within 3e-3 for Clef Omni (each library resamples in its own way), 7e-3 for Clef 2.
- Two clips of different lengths: 0.054. transformers pads the shorter to the longer before the mel, so the shorter's last
  frame differs (0.69 at that frame, nothing elsewhere). Ours reads each clip alone, as llama.cpp does.
- The UQFF: a published head was quantized under its published names and also written in full under llama.cpp's, and the
  loader preferred the full ones. The writing model ran the quantized head, the reloaded one the full head.
- Clef and Clef 2 with pictures of the model's own sizes: 4e-4 and 1e-3 from llama.cpp. The published Clef Omni, whose
  tower is the same code here, agrees with ours to 1e-6 on such pictures, so this gap is taken to be llama.cpp's.

Implication: a head's layers now go by llama.cpp's names whatever file they came from; the written and reloaded models
agree within the test's 1e-3, and the file has the head once.

## Run 32 - 2026-12-30 10:36

Question: does the published Clef Omni answer as in llama.cpp, with pictures and clips?

Command: `scripts/decision_parity.py` on a third party's Q4_K_M GGUF and BF16 projector (made by an older converter: type
`clef`, no pixel budget), with drawn pictures, a synthesized sentence and a tone; then sharper questions about the same
media in F32 and BF16. llama.cpp 6e5718293 on the CPU (its build has no code for this GPU), ours on an RTX 5080 with the
experts in host memory.

Finding:
- Prompts have the same number of tokens in every request.
- Text: within 0.05, 0.002 on the longest. Pictures: within 0.015.
- Clips: up to 0.12, and 0.32 for the sentence with a picture ("what does the file hold?", torn between speech and text).
  Questions with one right answer about the same media agree to 0.01: what the speaker talks about, whether they want
  their money back, how late the order was, whether there is a house. The torn ones move as much between our own F32 and
  BF16 (0.075) as between ours and llama.cpp's (0.17 and 0.10).
- The audio encoder, tiny, against the published code: clips of 4 to 13 s, so with a second attention window, within 1e-5,
  but for 9 s (8e-4) and 10 s (0.014). A choice of experts that flips on a tie would do that; not looked into.
- llama.cpp pads a clip under one second to a full chunk before its convolutions and the published code does not, which
  explains the tiny gap of Run 31. Ours follows the published code.

Implication: the port answers as its references do. The pinned clips now include one of 12 s.

## Run 33 - 2026-12-30 13:02

Question: is the tiny 10 s clip's 0.014 a choice of experts that flips on a tie?

Command: the published code on the CPU, on the tiny Clef Omni, printing each layer's margin between the last expert chosen
and the first left out; again with noise of 1e-5 (relative) on the audio embeddings.

Finding: yes.

| Clip | Smallest margin | With the noise | Answer moves |
|---|---|---|---|
| 9 s | 1.5e-5 (token 761) | flips | 7.6e-4 |
| 10 s | 1.3e-5 (layer 1, token 358) | flips | 1.4e-2 |
| 11 s | larger | no flip | 2.5e-5 |

These are the gaps of Run 32. Other questions about the 10 s clip have no tie and no jump.

Implication: nothing to fix. Random weights of this size leave routers near ties; pinned requests need a clear margin.

## Run 34 - 2026-12-30 13:36

Question: where does the 0.32 of Run 32 (a sentence with a picture, "what does the file hold?") open?

Command: the input embeddings and every layer's output dumped from both programs on the same Q4_K_M GGUF, for the sentence
at 22.05 kHz (the clip of Run 32) and as a 16 kHz copy. Ours on an RTX 5080 (BF16, F32) and on the exact CPU path;
llama.cpp 525dba565 on the CPU, with and without its repacked kernels. The published audio encoder, given this projector's
weights, on the same clips after several resamplers.

Finding:

Audio rows, median distance relative to the row's norm:

| Clip, pair | Embeddings | Layer 0 | Layer 5 | Layer 24 | Layer 47 |
|---|---|---|---|---|---|
| 16 kHz, ours exact - llama.cpp | 0.003 | 0.007 | 0.037 | 0.070 | 0.172 |
| 16 kHz, llama.cpp repacked - not | 0 | 0.000 | 0.017 | 0.069 | 0.174 |
| 16 kHz, ours F32 - ours exact | 0.0003 | 0.004 | 0.017 | 0.062 | 0.173 |
| 22 kHz, ours exact - llama.cpp | 0.128 | 0.166 | 0.156 | 0.169 | 0.277 |

- It opens before the encoder, in the resampler. On the 16 kHz copy our embeddings are the published encoder's to 1e-4.
- On the 22 kHz clip ours are 0.011 from the published encoder's after soxr HQ, librosa's default; llama.cpp's are 0.126
  from it (it lets miniaudio resample). Both soxr and ours take out the band just under 8 kHz, whose mel bins then sit
  at their floor. With our filter's cutoff at 0.99 of the band in place of 0.95, the distance to torchaudio's resampler
  falls from 0.114 to 0.014 and the one to soxr rises to 0.110. So the clip's top band is nearly all of it.
- The references split the same way: transformers loads audio with librosa or, when it is installed, torchcodec, which is
  ffmpeg. From the encoder's rows after ffmpeg (the 16 kHz copy is its), ours are 0.105, soxr's 0.103, llama.cpp's 0.052.
- What is left at 16 kHz grows through the layers as rounding does. llama.cpp differs from itself as much, by the choice of
  kernels alone, and its "speech" moves from 0.628 to 0.751 with it.

"Speech" in the answer to "what does the file hold?":

| | 16 kHz | 22 kHz | 16 kHz with the picture |
|---|---|---|---|
| ours, exact | 0.666 | 0.477 | 0.414 |
| ours, F32 | 0.729 | 0.559 | 0.358 |
| ours, BF16 | 0.741 | 0.570 | 0.295 |
| llama.cpp | 0.628 | 0.723 | 0.314 |
| llama.cpp, not repacked | 0.751 | 0.691 | 0.359 |

Implication: no change here. Our resampler agrees with librosa's and not with ffmpeg's or torchaudio's. Its cutoff
stays at 0.95: every audio model shares it, and one clip on one encoder is no reason to move it. Parity runs with audio should use 16 kHz clips, and a
torn question's answer is only good to about 0.12 in either program. This is a separate cause from Run 33's.

## Run 35 - 2026-12-30 15:22

Question: why does Clef Omni's 12 s clip fail on CUDA when the prompt is read in chunks of 32 tokens?

Command: `clef_tiny::questions_are_answered_in_chunks`, printing the lengths that the memory check before a step assumes and
those the step's attention has.

Finding: "prompt KV gather requires 2826416 bytes, exceeding its preflight workspace limit of 2481152 bytes". The check
assumes no piece is longer than a chunk (32 tokens); a clip goes in whole, here 156. Clips of 11200 samples fit a chunk.

Implication: a bug of every model with images or clips, not of Clef: a medium that takes more tokens than the prompt's
chunk could be refused in a type that has no in-place kernel (F32). The check now reads the lengths off the chunk plan.

## Run 36 - 2026-12-30 15:36

Question: does the published Clef 2 (Q4_K_M, BF16 projector) answer as llama.cpp does, with the documented command?

Command: `scripts/decision_parity.py` on the pair with four texts, a drawing of a house and a picture of a note (ours on
the 5080, experts partly on the host; llama.cpp on the CPU). Then the same requests to our F32 and to llama.cpp with
`--no-repack`.

Finding: the documented command did not start: the GGUF names no base model, so no config was found. It does with
`--tok-model-id`. Token counts agree everywhere. The largest difference of any answer's value:

| | default - llama.cpp | F32 - llama.cpp | default - F32 | llama.cpp - not repacked |
|---|---|---|---|---|
| short | 0.043 | 0.014 | 0.053 | 0.008 |
| chat | 0.004 | 0.004 | 0.004 | 0.005 |
| object | 0.019 | 0.021 | 0.010 | 0.040 |
| long | 0.014 | 0.043 | 0.030 | 0.026 |
| house | 0.225 | 0.042 | 0.195 | 0.090 |
| note | 0.027 | 0.009 | 0.037 | 0.020 |

"Photo" for the house: F32 0.593, default 0.411 (text 0.414), llama.cpp 0.635, not repacked 0.545.

Implication: the images are read alike, since F32 is within 0.05 of llama.cpp. The house is a drawing that is neither a
photo nor a page of text, and llama.cpp moves by 0.09 on it by itself; our default's rounding moves it by 0.2, more than
that. Only this torn question shows it. A pair without a base model now gets its config from its own metadata.
The documented command now starts, and its answers are within 0.04 of those with `--tok-model-id`.

## Run 37 - 2026-12-30 15:50

Question: why does the exact CPU (`INFERENCE_CPU_EXACT=1`) answer Run 36's requests with an internal error?

Command: each request alone, then "long" (2115 tokens) with the refused check's values printed, on the exact and the
ordinary CPU.

Finding: only "long" fails: "QSA gather takes a contiguous paged cache", with room for 33 pages of 32 cells (1056) where a
row keeps 2051. The ordinary CPU answers it. The exact CPU's cache is `(pages, heads, parts, block_size, run)`, and the
page count was divided by `parts` (64) instead of the block size (32).

Implication: a bug of Qwen4's sparse attention on the exact CPU, not of Clef: prompts past the indexer's budget (2048) fail.
The tiny test's budget of 8 needs one page by either number, so it could not see it; it now also runs one that needs two.
That test fails without the fix and passes with it, and the real model answers the long prompt on the exact CPU (300 s).

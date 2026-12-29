# MAI-Code-1.1-Flash (llama.cpp's `maion-coder`)

Microsoft's coding model, published through its model catalog as one GGUF and a DFlash drafter, with no safetensors and
no Python code. References: llama.cpp's MIT source (`src/models/maion-coder.cpp`, `src/models/dflash.cpp`) and the
headers of the published GGUFs (MIT).

## Run 1 - 2026-12-29 10:36

**Command:** range requests for the first 48 MiB of the model's GGUF, and the whole drafter (381,214,016 bytes); a
header dump of both.

**Question:** what is the architecture, and what of it does the engine lack?

**Finding:**

- Model file 56,307,620,832 bytes, not downloaded. 42 layers, hidden 3584, dense feed-forward 3584, 48 heads over 8
  K/V heads of 128, RoPE base 10000, RMS norms (1e-5) before and after attention and feed-forward, Q/K norms per head.
- Layers repeat five sliding (window 512) and one full. llama.cpp applies RoPE to the sliding ones alone.
- Every second layer routes: 512 experts of width 2688 in a latent space of 1536, 8 a token. The router reads the full
  hidden state, softmax, its top weights renormalized; no scale, no bias, no shared expert.
- Stored in Q2_K (attention Q/K, experts' gate and up, latent projections, embedding), Q3_K, Q4_K, Q4_0 (experts' down)
  and Q6_K (head); norms and router F32.
- The template is OpenAI's Harmony, over a `gpt-4o` tokenizer of 201,088 tokens; end `<|return|>`, turn end `<|call|>`.
- Drafter: DFlash 2, five layers, non-causal, window 8192 on the first four, block 8, taps 2, 11, 21, 31, 40, a
  selector of rank 256 over 16 candidates. Q4_K_M: `attn_v` and `ffn_down` of layers 2 and 4 are Q6_K.

**Implication:** the shared decoder has all of it but plain latent experts: its latent experts are Muse Spark's, with a
norm of the input and of each expert's output. Those become optional. The drafter should be refused as it is: our loader
stacks a layer's Q, K and V, and every layer's K and V, into one weight, and bails when their types differ.

## Run 2 - 2026-12-29 10:44

**Command:** `scripts/maion_coder_parity.py <llama.cpp> <build> --write`

**Question:** does a tiny random GGUF under the published keys load in llama.cpp, and does a forward pass written from
its graph agree with it, so that either can be the reference?

**Finding:** yes; six layers, window 8, prompt 24, then 6 greedy tokens: largest logit difference 1.3e-5. Seeds whose
router has a token's last chosen expert within 1e-3 of the next are skipped: the kept one has 1.9e-3.

**Implication:** the fixture's logits are llama.cpp's.

## Run 3 - 2026-12-29 10:48

**Command:** a target of the published width, depth and vocabulary over small random layers (1.1 GB, six head rows 40
times the rest), answered by `llama-server` on the CPU with the published drafter, 3 drafts.

**Question:** can the drafter be compared with llama.cpp's without the model's weights, by the drafts each takes?

**Finding:** no. The target repeats one token and llama.cpp takes 0 of 279 drafts: the drafter follows its own states,
not a head that likes few tokens.

**Implication:** the comparison waits for the model itself; `scripts/maion_coder_published_parity.py` runs on that.

## Run 4 - 2026-12-29 12:16

**Command:** `scripts/local_ci.sh --tests` over the touched crates and `published_tiny::(maion_coder|answers_the_same|flint)`;
then `scripts/maion_coder_parity.py` on the CPU; then router margins over random seeds, one thread.

**Question:** does ours match llama.cpp's fixture, and why did the parity script never finish?

**Finding:** 652 of 653 tests pass, the fixture's among them (safetensors, GGUF, a batch). The failure is the new test of
fused drafter projections: 0.021 apart where 0.02 was allowed, on unseeded weights. The parity script was stopped after 55
minutes looking for a seed whose routes are all 1e-3 clear. The large shape (12 layers, 8 of 32 experts) has a median
margin of 4e-6 over 29 tokens and 2e-6 over 66, and at best 4.7e-5 in 212 seeds. The small one passes for 47 of 196 and
9 of 252. Six layers and 3 of 12 experts, as wide as the large one: 2 of 341 over 29 tokens, none of 262 over 66 (8.4e-4).

**Implication:** every token of every routed layer may be a near tie, so the large shape was the wrong design. The margin
stays, and the unit test's bound, tighter than 8-bit inputs allow, is now 0.1 beside the 1 or more of a wrong order.

## Run 5 - 2026-12-29 12:20

**Command:** clear seeds among 200 for a second shape made for its dimensions, not its size: four layers of which two
route and the full one is dense, window 4, six heads of 32 over a hidden size of 96, 3 of 12 experts, latent 48.

**Question:** does it need a search?

**Finding:** clear for 24 of 200 (10 tokens and 5 more) and 34 of 200 (3 and 10). The small shape, its prompts cut to 24
and 6 or 5 and 12: 45 and 85 of 200.

**Implication:** a handful of seeds each. PyTorch alone refuses a seed, before llama.cpp or ours runs, and the script
gives up after 100 and prints how many it refused.

## Run 6 - 2026-12-29 12:25

**Command:** `scripts/maion_coder_parity.py` on the CPU with `INFERENCE_CPU_EXACT=1`; beside it, a probe whose model ends at
its last routed layer with the router as its head, so that every engine's logits are the router's, against an f64 pass.

**Question:** is ours exact on the exact path, and which router margin does f32 rounding need?

**Finding:** the largest error of a router score, over 23 seeds: PyTorch 3.1e-6, llama.cpp 1.2e-6, ours 1.9e-6. With a
margin of 2e-5 (two scores in each of two engines, and headroom) 8 seeds are taken for 2 refused, in 5 seconds. All 16
runs (two shapes, paged and not) pick llama.cpp's tokens; the largest logit difference is 1.8e-5 over a prompt and
1.6e-5 decoding.

**Implication:** the CPU's logit tolerance goes from 2e-4 to 5e-5. CUDA keeps 1e-3 and 2e-2, its attention being in half
precision; the committed fixture keeps the wider margin, as CUDA's tests read it, and regenerates byte for byte.

## Run 7 - 2026-12-29 12:49

**Command:** the shared sweeps (`batches_tiny`, `chunks_tiny`, `kept_prefix_tiny`, `isq_tiny`, `device_split_tiny`,
`uqff_reload_tiny`, `gguf_sweep_tiny`) with the published and drafter tests, on the CPU and a 3090;
`scripts/maion_coder_parity.py --device cuda:0`; Run 6's probe on CUDA; the new tests against broken code.

**Question:** does it hold on CUDA and with its experts in host memory, and can the tests fail?

**Finding:**

- 70 tests pass on the CPU, 85 on CUDA, the one with two cached experts a layer among them.
- Parity on CUDA: 16 of 16 runs pick llama.cpp's tokens; logits up to 2.0e-2 apart, which is the whole tolerance (one
  seed; the others stay within 1.2e-2). The fixture is 8.7e-3 apart on CUDA, where seven other published models are 1.6e-3
  to 1.0e-2.
- CUDA moves a router's score by up to 1.9e-3, 1.2e-3 at the median: more than the 1e-3 margin that seeds have to clear.
- Breaks: RoPE on the full layers instead of the sliding ones puts the fixture 8.07 apart; a drafter's outputs joined in
  reverse, 6.8; the wrong number of experts a row stops the offloaded run. Router weights that are not renormalized
  change nothing: the norm after the feed-forward takes out a token's scale.

**Implication:** a CUDA run could still pick another expert than llama.cpp at a margin of 1e-3, though none did. The margin
stays, as few seeds clear a wider one; a failing run prints its seed and margin and scores the same model on
the CPU's exact path: right there with a thin margin, it is likely a flipped route; wrong there, the model. CUDA's logit tolerance goes from 2e-2 to 3e-2, over the 2.0e-2 measured and far under
what the breaks do. The renormalization stays uncaught: the norm behind it leaves almost nothing of it in the output.

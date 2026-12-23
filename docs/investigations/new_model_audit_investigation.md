# Audit of the models added in #1527 and later

Master's test job had been failing for more than a day, and one cause was a model registered under another model's GGUF
architecture. This log covers those failures and a review of every model merged since #1527.

## Run 1 - 2026-12-23 06:37

**Question:** do the CUDA kernels for TQ2_0 run a real model?

**Command:** `inference run -m <BitNet 2B TQ2_0 dir> -f <file>.gguf -i "What is the capital of France? ..."`

**Finding:** no. Every CUDA request failed with `apply-rotary-positions expects rank 1 positions`. With that fixed the
answer repeated until the context was full; with `--paged-attn off`, and on the CPU, it was right. The model passes
`(batch, seq)` positions and keeps its own KV cache while its loader claims paged attention, which points at
the paged scheduler never resetting that cache (read from the code, not traced). 15 other decoders had both defects.

**Implies:** fixed for those 16 in #1615. Any model that ignores its `AttentionImplementation` has the second defect.

## Run 2 - 2026-12-23 06:43

**Question:** which tests fail on master, and why?

**Command:** `scripts/local_ci.sh --lint --tests --cuda`, against the failures in master's CI log

**Finding:** eight tests in both, a ninth (the CUDA op matrix) only on a GPU, and `iq_quantize_checks`, which #1615 fixed.

| Test | Cause |
| --- | --- |
| 5 Qwen3-VL and Qwen3.5 prefill pins, `flash_next_text_and_image` | #1527 made the vision tower take Qwen3-Omni's tensor names where they exist; a synthesized checkpoint has every name, so the tests built the Omni layout. Real checkpoints were not affected |
| `every_loader_synthesizes_a_native_config` | 18 models with no GGUF binding were registered as Seed-OSS, DeepSeek 2 or HunYuan MoE because the test wanted an entry for every model |
| `openapi_matches_committed` | not regenerated for the new model names |
| CUDA op matrix, Q2_K, Q4_K, Q5_K, Q6_K ISQ and UQFF | #1592 moved CUDA ISQ to the ik_llama.cpp quantizer; CPU ISQ stayed on llama.cpp's |

**Implies:** two of these reached users. Seed-OSS and HunYuan MoE GGUFs no longer resolved to a model, since an
architecture resolves by itself only with one candidate. ISQ gave other weights on the CPU than on a GPU: the encoders
are byte-exact, but no test compared `apply_isq` itself across devices.

## Run 3 - 2026-12-23 06:55

**Question:** which other models claim paged attention without implementing it?

**Command:** a scan of the files added since #1526 for an unused `_attention_mechanism` beside a `KvCache`

**Finding:** 27 more loaders: Bailing MoE v1, v2, v3 and v3 VL, Sarvam, Cohere, Cohere 2, Cohere 2 MoE and its vision
model, Dots 1, dots.ocr, dots3-note, Hy4, InternLM 2 and 3, InternVL, Jais, LFM2-Audio, MiMo V2 and V2.5, MiniCPM 1/4 and
3, MiniCPM-V, Muse Spark, Phi-4 vision, Step 3.5 and 3.7. Four integration tests asserted the false claim.

**Implies:** corrected from the code; none of these was run on a real checkpoint.

## Run 4 - 2026-12-23 06:58

**Question:** do the fixes hold with the original pinned values?

**Command:** `scripts/local_ci.sh --lint --tests --cuda`

**Finding:** yes for the Qwen pins and the op matrix's gap list, neither of which was edited. The GGUF config test went on
to AFMoE: the fixture's list of MoE models lacked AFMoE, SmallThinker, K2 Horizon, Beam and Maple.
`expert_stack_per_slab_commutes` compared ISQ with the old quantizer and now uses ISQ's own.

**Implies:** a loop that stops at its first failure hid four more; the test now names every failing model.

## Run 5 - 2026-12-23 07:13

**Question:** do the models added since #1527 match their references?

**Command:** read-only reviews of the code against transformers 5.19, llama.cpp and the published configs and tensor names; at
least one decisive defect per issue then checked by hand. No model was run.

**Finding:** 21 issues were reopened: #559 #563 #566 #567 #572 #573 #574 #575 #577 #579 #580 #581 #582 #583 #587 #589
#590 #591 #741 #742 #744. Each has a comment that separates what was checked by hand from what a review only reported.

- 17 multimodal loaders return the text-only `BasicProcessor`, whose inputs the decoder's multimodal path cannot downcast,
  so every request should panic.
- Several published configs do not parse (Step 3.5, MiMo-V2-Flash, LLaDA-MoE).
- Pocket TTS never receives its text; Chatterbox and OmniVoice encode text as raw bytes; DiariZen embeds an all-zero fbank.
- T5 decodes only its start token.
- No problem was found in the dots.llm1 text model.

**Implies:** the tests build synthetic weights under our own tensor names, so they cannot see a wrong name, config field or
missing processor. A new model needs its published config and tensor list checked, and one run on a real checkpoint.
The models in #592, #593 and #594 follow in Run 6.

## Run 6 - 2026-12-23 07:15

**Question:** do the text models of #592 and #593, and Maple, match their references?

**Command:** the same review against the published configs and tensor lists, then
`inference run --format gguf -m <Maple GGUF dir> -f <TQ1_0 file>.gguf -i "What is the capital of France? ..."`

**Finding:** no; #592, #593 and #594 were reopened, 24 issues in all.

- Maple stops at load, with and without paged attention: `model.layers.13.mlp.experts.0.gate_proj.weight` is missing.
- SmallThinker, Spark 2.5, K2 Horizon, GroveMoE, Laguna, Kolibri-1 and PLaMo 1-3 read tensor names their checkpoints lack.
- Arcee rotates adjacent pairs where transformers rotates halves. The review found the parity fixture too small to show it.
- No forward-pass bug was found from safetensors in Trinity-Mini, Apertus, Nanbeige, InternLM 2/3, MiniCPM 4 or BitNet.

**Implies:** a parity test must be shown to fail with the wrong RoPE layout before it counts. Maple's file is small enough
to run on every change to its loader.

## Run 7 - 2026-12-23 07:34

**Question:** do the over-large models of #1502 to #1516 have the same problems?

**Command:** read-only reviews against published configs, tensor lists, headers and reference code; the items marked (c) were
then checked by hand. No model was run.

**Finding:** the model code mostly matches its references; the published files are what fails.

| Model | Published checkpoint | Cause |
| --- | --- | --- |
| DeepSeek V4 | does not load | experts are FP4 packed in I8 with `.scale` tensors; we know `weight_scale` and `weight_scale_inv` (c) |
| DeepSeek V3.2 | safetensors should run | `deepseek32` GGUFs: we require `indexer_k_norm`, llama.cpp writes `indexer.k_norm` (c) |
| Kimi K2.5 | does not load | int4 `pack-quantized` experts are not a supported format (c) |
| Kimi K3 | should load, chat is wrong | our default template uses K2's markers (c); the repo's encoder reportedly uses others |
| Kimi-VL-A3B | should run | nothing found |
| GLM-5, 5.1, 5.2 | should run | nothing found |
| GLM-5.3, GLM-5.2-FP8 | does not load | `indexer.weights_proj` has no FP8 scale and is excluded under another name (c) |
| GLM-5.3-Flash, GLM-4.xV, GLM-OCR | text and images should run | video is capped at 32 frames |
| MiniMax M2 | does not load | the FP8 expert loader reads `gate_proj`, the checkpoint has `w1` (c) |
| MiniMax M3 | does not load | `size` is a list in the preprocessor config (c); its vision attention is causal on CUDA (c) |
| MiniMax Text-01, M1 | should load | the chat template indexes message content as a list |

The DeepSeek V4 parity test of #1507 skips and passes unless `DSV4_PARITY_FIXTURE` is set (c), and neither the fixture nor
its generator is committed, so its numbers cannot be reproduced from the repository.

**Implies:** the tests use F32 weights, our own GGUF converter's output and a substitute chat template. A quantized
checkpoint, llama.cpp's own tensor names and the shipped template each need a test built from the published files.
GLM-OCR, GLM-4.6V-Flash and Kimi-VL-A3B are small enough to run for real.

# Repairing the dense models and Maple

Models merged without a run of their published checkpoints: Maple, then Arcee, Jais 2, Jais 1, PLaMo 1 to 3, Apertus,
Nanbeige 4.2 and Beam. Each needs a tiny checkpoint in the published layout that matches a reference, with a test shown
to fail on the likely mistakes, and a run of the real weights against a reference.

## Run 1 - 2026-12-23 10:26

**Question:** why does Maple's GGUF stop at layer 13, and what does its forward pass do that the reference does not?

**Command:** read `crates/inference-models-other/src/maple/mod.rs` beside modeling_maple.py, llama.cpp's
`src/models/maple.cpp`, the published `config.json`, the tensor list and the GGUF's metadata.

**Finding:**
- The loader asks for the stacked experts as dense tensors, 1 GB for each projection in F32. The allocation fails at
  layer 13, `if let Ok(..)` drops the error, and the per-expert names it tries next are not in the file.
- The embedding is `model.word_embeddings` in the checkpoint; the model read `model.embed_tokens`.
- The gate was clamped at -7 too; the reference clamps it at 7 only.
- The layer pattern was hardcoded, positions came from the first sequence of a batch, there was no paged attention or
  device map, and each token ran its experts one by one after a copy of the router's output to the host.

**Implies:** nothing in the copy is worth keeping: `DecoderSpec` has the partial RoPE, NoPE layers, windows, q/k norm, and
`Activation::ClampedSilu` is this clamp.

## Run 2 - 2026-12-23 10:35

**Question:** do deepgrove's Python code and llama.cpp agree on a tiny checkpoint, so either can be the reference?

**Command:** `scripts/published_tiny_reference.py <llama.cpp> <build> --remote-code <dir> --only maple`

**Finding:** the first try differed by 4.22. transformers 5 builds a model on the meta device, where this code's
`inv_freq` buffer is lost; building it directly gave 6e-3. The rest is llama.cpp's flash attention on the CPU, which is off
by that much even with F32 weights and cache: with it disabled the two agree within 5e-6, and Python in F64 is
within 5e-6 of F32.

**Implies:** `llama_cpp_logits.cpp` disables flash attention, and the script fails when the two references differ by 1e-4.
The two differ on purpose in one place: FlashAttention's window `(512, 0)` is 512 keys behind the token, 513 with
itself, where llama.cpp and our kernels count 512 with it. The stand-in for `flash_attn` follows llama.cpp.

## Run 3 - 2026-12-23 10:39

**Question:** does the rewritten Maple match the reference on the tiny checkpoint, and does the fixture see mistakes?

**Command:** `scripts/local_ci.sh --tests [--cuda] --filter='test(/^published_tiny::/)'`

**Finding:** three steps to a pass.
- Off by 4.5 at first: the fixture kept one row more than the harness counts, so every row was compared with its neighbour.
- Then off by 4e-3 with the right tokens. The CPU cache holds keys and values in F16; the same rounding in the Python
  reference moves it by 6e-3. The test sets `INFERENCE_RS_CPU_KV_F32=1`.
- Now, largest difference over the prompt's last 8 rows and 6 decode steps, safetensors and GGUF, eager and paged:
  5.7e-6 on the CPU, 9.0e-3 on CUDA (its prompt kernel takes 16-bit operands).
- With one config field wrong: adjacent RoPE 3.2, full rotary width 3.7, window 9 for 8 4.0, no global layer 1.2, no
  clamp 2.8.

**Implies:** the tests of the other models here run zero weights and check the shape of the output, so they see none of
this. Each is replaced by a case of `published_tiny`.

## Run 4 - 2026-12-23 10:46

**Question:** does the published Maple GGUF (TQ1_0 experts, Q4_K head) load, and does it match llama.cpp?

**Command:** `llama-perplexity -f README.md -c 512 --chunks 6 -ngl 99 -fa off --save-all-logits <base>`, then
`inference quantize kld -m <gguf> --kld-base <base> --resident`; the same with `-c 2048 --chunks 2`, past the window of 512.

**Finding:** it loads in 4.4 s, where it stopped at layer 13 before. KL divergence from that base:

| run | 512: mean / median / PPL | 2048: mean / median / PPL |
| --- | --- | --- |
| llama.cpp CUDA, flash attention off (the base) | - / - / 46.3 | - / - / 77.9 |
| llama.cpp CUDA, flash attention on | 0.087 / 0.031 / 47.5 | 0.128 / 0.031 / 80.9 |
| llama.cpp CPU | 0.096 / 0.040 / 47.9 | 0.147 / 0.039 / 82.1 |
| ours, F32 | 0.084 / 0.031 / 46.4 | 0.132 / 0.030 / 79.7 |
| ours, default dtype | 0.093 / 0.036 / 47.9 | 0.164 / 0.035 / 81.5 |

Greedy text: "The capital of France is" -> " Paris. Paris is known for the Eiffel Tower, the Louvre Museum, and the Notre
Dame Cathedral ...", the same facts as llama.cpp in other words. Both fall into a loop on a Japanese prompt.

**Implies:** 1.7-bit experts behind a 256-way router amplify rounding, so llama.cpp is this far from itself and this file
cannot show a difference under about 0.1. The exact check is the tiny one; the BF16 checkpoint is the next.

## Run 5 - 2026-12-23 10:55

**Question:** are the reported faults of Arcee and Jais 2 real?

**Command:** the `arcee` and `jais2` cases of `published_tiny` on the unchanged models.

**Finding:** both fail. The loaders passed `false` for the pairing, so safetensors rotated adjacent pairs: Arcee is off by
3.1 (its YaRN scaling was ignored too), Jais 2 by 2.3. For the GGUFs it is the other way round: llama.cpp's converter
permutes Arcee's Q and K and leaves Jais 2's alone, while the schema table had half-split for both. Not in the reports:
- a published Jais 2 GGUF does not load at all, because the `jais-2` pre-tokenizer was unknown (`jais` too);
- Jais 2 ignored transformers 5's `rope_parameters`, so its base fell back to 10000;
- both config readers dropped `head_dim`, and Jais 2's dropped the LayerNorm epsilon.

**Implies:** a shared `RopeParameters` reads `rope_scaling` and `rope_parameters` into the decoder's `RopeKind`. After the
fix the largest difference is 3.4e-6 on the CPU, 2.9e-3 on CUDA. Wrong pairing 2.5 and 2.3, no YaRN 1.8, wrong base 0.6.

## Run 6 - 2026-12-23 10:59

**Question:** does the real AFM-4.5B match llama.cpp, from its safetensors and from its published GGUF?

**Command:** the published safetensors converted to a BF16 GGUF, `llama-perplexity` on that as the base (512 tokens, 6
chunks), then `inference quantize kld --resident`.

**Finding:** base PPL 18.02.

| run | mean KLD | median | PPL |
| --- | --- | --- | --- |
| ours, safetensors | 0.00089 | 0.00048 | 18.08 |
| ours, BF16 GGUF | 0.00083 | 0.00051 | 18.11 |
| ours, published Q4_K_M | 0.05442 | 0.02488 | 18.58 |
| llama.cpp, published Q4_K_M | 0.05444 | 0.02452 | 18.63 |

Greedy text over 48 tokens is the same as llama.cpp's for two of four prompts and splits late on the others, such as
" Paris. is a true statement. True. The Eiffel Tower is located in London. False ...".

**Implies:** AFM is proven and listed again.

## Run 7 - 2026-12-23 11:03

**Question:** can Jais 2 be run on its published weights?

**Finding:** no. Both official repositories (safetensors and GGUF) sit behind an access form, so not even the config is
readable here. A public fine-tune in the same layout is the nearest thing; it says nothing about the official config.

**Implies:** Jais 2 stays off the page until someone with access runs the official file.

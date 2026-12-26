# NemoChonk (Mistral's hybrid MoE) port

What NemoChonk is, where its reference lies, and what each run showed.

## Run 1 - 2026-12-26 02:40

**Question:** which published code defines the model, under which licence, and what do the checkpoints hold?

**Commands:** `git show origin/master:src/models/nemochonk.cpp` and `conversion/{nemochonk,pixtral,llava}.py` in a
llama.cpp clone (`525dba565`); a clone of Mistral's vLLM fork (`16916ca8d`); `params.json`, `tekken.json`, the index and
the safetensors headers (by HTTP range) of `mistralai/NemoChonk-Nano-95B-A7B-Preview` and `...-Flash-422B-A24B-Preview`.

**Finding:**

- llama.cpp is MIT, the vLLM fork Apache 2.0; the weights carry Mistral's own open-weight licence. Transformers 5.19 and
  5.27.1 have no such model (their `mistral_large4` is another one), so llama.cpp is the reference.
- Nano: 72 sublayers (`M` recurrent, `*` attention, `-` dense, `E` experts) make 40 blocks; the checkpoint numbers
  sublayers, llama.cpp's GGUF numbers blocks. Flash: 92 sublayers, routing bias on logits, decay bounded at -20.
- Nano's `params.json` names an FP8 quantization, yet its weights are BF16 with stray `qscale_weight` tensors beside
  them. Flash names none. In both the routed experts alone are packed, as MXFP4 (`weight` two codes to a byte,
  `weight_scale` E8M0 per 32): `converted.PackMxfp4RoutedExperts` says so, `quantization` does not.
- The repositories hold neither `config.json` nor a chat template, and four `consolidated-0000N-of-00004` shards.

**Implies:** the config is read from `params.json` and recognized by its `hybrid_layer_pattern` and `gdp`; the packed
experts follow `converted`; the template is llama.cpp's transcription of Mistral's encoder.

## Run 2 - 2026-12-26 02:57

**Question:** how does the image half differ from Pixtral as we run it?

**Commands:** `mistral_common` 1.13.1's `tokens/tokenizers/image.py` (Apache 2.0) and llama.cpp's `mtmd-image.cpp`.

**Finding:** the tower and projector are Pixtral's with a patch merger, under Mistral's names and with rotary pairs of
neighbours (Transformers permutes Q and K for halves). The pixels differ: `cv2.resize` with `INTER_CUBIC` on float
pixels (four taps, a = -0.75, no antialiasing), sides rounded to the nearest, where Transformers' Pixtral uses Pillow's
antialiased bicubic on 8-bit pixels and rounds down.

**Implies:** the shared tower takes both spellings, and the image prompt a choice of resize.

## Run 3 - 2026-12-26 03:12

**Question:** does llama.cpp take a tiny random NemoChonk, and does it draft and see images so that both can be pinned?

**Command:** `scripts/nemochonk_tiny_reference.py`, over a CPU build of llama.cpp `525dba565`.

**Finding:**

- The first tiny config was refused ("unsupported NemoChonk configuration"): llama.cpp fixes the recurrent head sizes at
  128 and 64, so the fixture keeps those and shrinks everything else.
- Two checkpoints came out: `score` (biased scores, normalized) and `logit` (biased logits, plain sigmoid, bounded
  decay), 0.7 MB each, with 6 greedy steps of logits.
- Random weights never draft right. An output head that only ever chooses between two tokens repeated one of them; one
  choosing among four gives a varied answer whose drafts are right 8, 8 and 9 times of 40 by place.

**Implies:** the Rust test makes the same edit to the head and compares drafts taken with those llama.cpp's drafts predict.

## Run 4 - 2026-12-26 03:42

**Question:** does the first complete build agree with llama.cpp on the tiny checkpoints?

**Command:** `scripts/local_ci.sh --tests --cuda --filter='test(/^nemochonk_tiny::/)'` (CPU suite, then CUDA).

**Finding:**

- Safetensors: logits off by 4.3e-6 on the CPU, 1.25e-2 on CUDA (whose MXFP4 kernel rounds activations to int8).
  Images off by 7.3e-4. Drafts taken equal those llama.cpp's drafts predict; a UQFF reloads as written.
- GGUF: no load. The bindings named the expert stacks `w1`/`w2` where the loader reads `up_proj`/`down_proj`.
- The test against the published headers failed, and was right to: the released files keep experts under their mixer's
  layer index and only a dense feed-forward under its own. The fixture and the config had given experts their own index,
  so both agreed with each other and neither would have loaded the real checkpoint. llama.cpp's converter takes both.
- Turning `renorm_strategy` moves nothing (4.6e-6): a norm follows the routed sum, so the scale of the weights cancels.
  `routed_scale` cancels the same way.

**Implies:** index experts by their mixer, regenerate the fixture (same logits), rename the GGUF stacks, and leave
`renorm_strategy` out of the list of settings the test turns.

## Run 5 - 2026-12-26 04:08

**Question:** with the layer index and the GGUF names fixed, what still differs on the tiny checkpoints?

**Command:** as Run 4, with one row of differences a position.

**Finding:**

- `score` from its GGUF was off by 3.87 while `logit` was off by 5.7e-6. The first lies beside a `params.json`, which the
  GGUF loader read instead of the file's metadata; it describes the published tensors' layout, not the converted one.
- After ignoring it, safetensors and GGUF agree to 6.2e-6 on the CPU, paged and not.
- On CUDA one position of `logit` was off by 0.2, the others by 3e-2. The same GGUF widened to F32 is off by 5.7e-6 there,
  so the model is right on CUDA and MXFP4's int8 activations move one position's routing.

**Implies:** `logit` keeps its experts in BF16, which holds MXFP4's values exactly, and is held to 1e-4 on CUDA too;
`score` covers the MXFP4 kernels.

## Run 6 - 2026-12-26 04:14

**Question:** does a published GGUF score as llama.cpp scores it?

**Commands:** `llama-perplexity --kl-divergence-base` (CPU build of `525dba565`) over unsloth's UD-IQ2_XXS of the Nano
(26.8 GB), 4 chunks of 512 tokens of this repository's README; then the `perplexity` example with `--kld-base` and
`--moe-expert-cache 64` on a 3090.

**Finding:** mean KLD 0.00385, median 0.00171, p99 0.0303, same top token 97.55%, perplexity 5.4692 against 5.4525 over
1020 positions. The whole GPU held at most 9.8 GB, the desktop's included.

**Implies:** the real weights, the tokenizer's tokens aside (the base holds them), the 40 blocks and offloaded low-bit
experts are right. 512-token chunks stay under the indexer's 2048 keys, so the sparse path on real weights is still open.

## Run 7 - 2026-12-26 04:24

**Question:** is the sparse path right on real weights, and does our tokenizer read text as llama.cpp's does?

**Commands:** the same GGUF and tools over one chunk of 4096 tokens (`--moe-expert-cache 48`); then a base of our own from
the same text, to compare the tokens in the two files.

**Finding:** mean KLD 0.00329, median 0.00086, p99 0.0337, same top token 95.07%, perplexity 4.3182 against 4.3136 over the
2047 scored positions, each of which has more than 2048 keys to pick from.
The 4096 tokens are equal.

**Implies:** the indexer's selection holds on published weights.

## Run 8 - 2026-12-26 04:27

**Question:** do the shared sweeps over tiny checkpoints hold for NemoChonk?

**Finding:** 74 CPU tests, one failure; 84 CUDA tests, none. On the CPU with paged attention, a request answered beside
others differs from the same one alone (0.18 at the third token of a 4-token prompt), text and image model alike. The long
and the late requests agree.

## Run 9 - 2026-12-26 04:43

**Question:** which of the two answers of Run 8 is wrong?

**Command:** a probe test: the same request unpaged, paged alone, and paged beside prompts of 4, 5, 9 and 41 tokens, with
the sums of each attention layer's queries and outputs.

**Finding:** the paged answer alone. Without a mask the paged cache returns tokens before heads, and the layer swapped heads
and head width once more, so every decode step of a sequence that still fits the indexer's top-k (2048 tokens on published
models) mixed up its heads. Beside a long request the step went through the gathered sparse path, which was right.

Nothing before had run that path: the goldens' prompts exceed the tiny top-k, and `perplexity` only scores prompts.

**Implies:** the output's order now follows the mask, and the goldens gained a prompt of 3 tokens whose answer outgrows the
top-k of 6.

## Run 10 - 2026-12-26 04:50

**Finding, after the fix:**

- CPU: both prompts, safetensors and GGUF, paged and not: at most 6.2e-6.
- CUDA with BF16 experts: 5.8e-6 for the long prompt, 8.5e-4 for the short one (flash attention's f16 rows).
- CUDA with MXFP4 experts: at most 4.1e-2.
- The batch, chunk, kept-prefix and split sweeps pass on both.

## Run 11 - 2026-12-26 04:56

**Question:** does the published Nano answer, call tools, draft and read a picture through the server?

**Commands:** `inference serve` on a 3090 with UD-IQ2_XXS, a 4096-token context and `--moe-expert-cache 48`; again with the
MTP head's own GGUF (Q8_0) and `--mtp`; again with the Q8_0 image tower and `--moe-expert-cache 16`. Greedy, low effort.

**Finding:**

- Plain: a correct function, the reasoning split from the answer, 24.2 tokens/s, 9.1 GB in use on the whole GPU.
- MTP, 3 drafts: 305 of 423 drafts accepted (72%; by place 121, 101 and 83 of 141). 9.3 GB, and slower than plain (19.7 s
  against 17.5 s for the same 400 tokens): with this many experts on the CPU, verifying four tokens costs more than it
  saves. The text left plain's after some 70 tokens, at a choice between two near-equal wordings.
- Picture: a drawing of a red circle, a blue square and a line of text was described correctly, text and sides included.
- Tools: asked for two cities, the model planned two calls and one came back. The engine ended the turn at the first
  complete call, as it did not know that this format chains them.
- The template refuses an effort other than low, high or max; that is Mistral's own rule.

**Implies:** a chained call now keeps the turn open, and the same request returns both cities. `reasoning_effort: none` is an
error for this model.

## Run 12 - 2026-12-26 06:48

**Question:** the sweeps over every tiny model hold Vulkan to the CPU, and there NemoChonk was off by 2e-2, at one token by 0.54.
Is that a fault or rounding?

**Command:** `logits_match_llama_cpp_on_vulkan`; the sweeps' requests on the CPU with an f16 and an f32 cache; then the same
requests token by token, CPU against Vulkan, from the fixture with MXFP4 experts and the one with BF16 experts.

**Finding:**

- Vulkan matches llama.cpp's logits: within 2e-3 with BF16 experts, 5e-2 with MXFP4 ones.
- The CPU moves by 1e-3 at most between the two caches, so the cache does not explain it.
- With BF16 experts Vulkan stays within 5e-4 of the CPU over every prompt and decoded token. With MXFP4 ones it is 5e-3 to 5e-2
  off, and 0.1 to 0.5 at 3 of the 81 tokens.
- On CUDA a streamed measurement is 3.2e-4 from the resident one, past the sweep's 1e-4.

**Implies:** Vulkan's MXFP4 matmul rounds activations to int8, as CUDA's does, which moves every token a little and now and then
tips a close choice of expert or key. The sweeps allow the model that much. They also found that MXFP4 layers gave no weight
shape, which stopped the streamed measurement; they do now. CUDA's MXFP4 layers still collect no Hessians.

## Run 13 - 2026-12-26 08:26

**Question:** what does llama.cpp's converter write from Mistral's own files, so ours can be held to it byte for byte?

**Command:** `scripts/nemochonk_gguf_reference.py <llama.cpp>`: a tiny checkpoint with `tekken.json`, two shards, a biased
router in logit space, a decay floor, MXFP4 experts, FP8 weights in blocks of 32 columns and one FP8 scale left beside a BF16
weight, as the released Nano has 112 of.

**Finding:**

- `--outtype bf16` is needed: llama.cpp's `auto` refuses FP8 scaled in blocks.
- A first try gave the vision tower FP8 as well, and the converter stopped at its scales ("Can not map tensor
  `vision_encoder...wk.qscale_weight`"). No released file has that, so the fixture keeps the tower in BF16.
- Two runs of the script write the same files.
- `tokenizer.ggml.scores` is an array of i32 zeros, not of floats, and a token's merges are all its splits into two tokens, in
  order of their ranks.

**Implies:** the fixture `native` holds both GGUFs. Scores and merges are written the same way.

## Run 14 - 2026-12-26 08:31

**Question:** which tensors would llama.cpp write from the released Nano and Flash?

**Command:** the same script, which lays the released headers over files that hold nothing and stops llama.cpp's writer before
the data; then a scratch comparison with the released headers and the published GGUFs' headers.

**Finding:**

- The condensed lists in `published/` expand to the released headers exactly: 60749 tensors (Nano, its 112 stray scales aside)
  and 77432 (Flash).
- llama.cpp's Nano has the names and shapes of the published IQ2_XXS file, all 1048, and its MTP block those of the published
  MTP file.

**Implies:** `published/{nano,flash}_gguf.txt` are what our converter has to give for the released checkpoints.

## Run 15 - 2026-12-26 09:12

**Question:** does our converter write the same files?

**Command:** `inference quantize gguf --checkpoint` and `quantize mmproj -m` on the `native` fixture, and the first again with
the released Nano's `tekken.json` (262144 tokens) in place of the fixture's; `scripts/hf_gguf_compare.py` against llama.cpp's.

**Finding:** no difference in any of the three: 49 metadata keys and 97 tensors for the text model, 21 and 25 for the
projector, order, types and bytes included. `general.name` and `general.size_label`, which llama.cpp takes from the directory
and its card, are the only keys left out.

**Implies:** the sigmoids and the retention's diagonal agree with torch's to the last bit here, so no tolerance is needed.

## Run 16 - 2026-12-26 09:33

**Question:** do the tests hold it, and does the converted file answer as its checkpoint?

**Command:** `scripts/local_ci.sh --tests` over inference-gguf, `nemochonk_tiny::` and `gguf_sweep_tiny::`.

**Finding:** 285 of 286 pass.

- The converted `native` file gives the logits of its checkpoint (FP8 worked out, as our loader reads none in blocks) within
  1e-4, and reads the same tokens, with nothing beside it. In the sweep the `score` checkpoint and its image tower answer
  the same from their GGUFs.
- The converter gives the released Nano and Flash the tensors in `published/*_gguf.txt`: names, types, shapes and blocks.
- The failure is the older `score` reference, which has no `tokenizer.ggml.pre`: the script that wrote it patched llama.cpp's
  vocabulary for a tokenizer it does not know. By hand, that key is the only difference in 44 keys and 142 tensors.

**Implies:** the byte comparison of text models uses `native` alone; `score` stays for its projector.

## Run 17 - 2026-12-26 09:33

**Question:** the same tests with that settled, and lint.

**Finding:** 263 of 263 pass, lint is clean.

**Implies:** left for later are Mistral's dense, mixture-of-experts and Large 4 checkpoints without a `config.json`. Each needs
its `params.json` mapped onto the converter's Hugging Face names, unpermuted queries and keys, YaRN's keys, the chat template
of its tokenizer's version and, for the older ones, a SentencePiece vocabulary; the last two run through DeepSeek's converters.

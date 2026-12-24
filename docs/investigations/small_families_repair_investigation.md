# Repair of T5, the diffusion language models, EmbeddingGemma 2 and DiariZen

These families were merged against synthetic tests alone. Question for each: does it answer from its published
checkpoint as the authors' code does?

## Run 1 - 2026-12-24 00:10

Question: what do the published T5 checkpoints hold, and what does transformers 5.19 do with them?

Command: configs and state dicts of `google-t5/t5-small`, `google/flan-t5-small`, `google/t5-v1_1-small`,
`google/mt5-small` and `google/umt5-small`; `T5ForConditionalGeneration.from_pretrained` on flan-t5-small.

Finding:

- The decoder never saw the prompt: the merged model encoded and decoded the same token ids, so it was no
  encoder-decoder at all.
- t5-small's config leaves out `feed_forward_proj`, `num_decoder_layers`, `tie_word_embeddings` and
  `relative_attention_max_distance`. umt5-small's leaves out `model_type`, so a config cannot say which model has a
  position bias in every layer. The weights can.
- FLAN-T5, mT5, T5 v1.1 and UMT5 each have an `lm_head.weight` that differs from `shared.weight`.
- transformers multiplies the decoder's output by `d_model ** -0.5` when the head is the embedding. 5.19 also does it
  for UMT5, whose configs never ask for it; transformers 4 and llama.cpp do not.
- mT5 and T5 v1.1 have no `tokenizer.json`, only `spiece.model`. Loading failed on them.
- llama.cpp converts all five as `t5`. We had no such architecture.

Implication: rewrite over one T5 encoder shared with FLUX and Wan, which already had a second one.

## Run 2 - 2026-12-24 00:50

Question: do the rewritten T5 models match transformers on tiny checkpoints in the published layout?

Command: `scripts/t5_tiny_reference.py <llama.cpp>`, then `scripts/local_ci.sh --tests --cuda --filter='test(/^t5_tiny::/)'`

Findings, as the largest log-probability difference over 14 greedy steps, on the CPU:

- T5 v1.0 3.3e-6, FLAN-T5 1.2e-5, the same alone, together and from the converted GGUF. The encoder's embeddings are
  within 2e-5.
- No T5 could load at first. The grammar engine reads a tokenizer's decoder and refused T5's plain Metaspace, which
  the published FLAN-T5 `tokenizer.json` has too. Fixed in `llg/byte_tokenizer.rs`.
- A converted GGUF names no unknown token, so text with a piece outside the vocabulary failed. llama.cpp takes id 2.
- The converter also writes `<extra_id_N>` as `[PADn]`. A GGUF therefore cannot read those from text. That is the
  file's loss, not ours; token ids still work.
- UMT5 was off by 5.3. The fault was in my reference: transformers 5.19 forces `tie_word_embeddings` to true for
  UMT5 and scales by it, so clearing `scale_decoder_outputs` did nothing.
- Quantized to Q8_0 at load, FLAN-T5 is off by up to 0.28. transformers with Q8_0 weights is off by 0.28 on the same
  prompt. (I took this as settled. Run 4 shows it was not.)
- With row 0's prompt length used for every row's masks, all tests still passed. Four requests never shared a batch.
  With 24 requests, prompts of 17 and 24 tokens share batches in about half the rounds, and the same fault then fails
  three of the four generation tests (3.5 to 4.9 off, or a wrong token).

Implication: the tiny checkpoints are done. Next, the published weights.

## Run 3 - 2026-12-24 01:08

Question: do the published T5 checkpoints give the reference's tokens and probabilities?

Command: transformers 5.19 in F32 on the CPU, 32 greedy steps for six texts, against `inference serve -m <checkpoint>`
on an RTX 3090 (dtype chosen by the loader: F32), `/v1/completions` with 10 logprobs, each text alone, then twelve
requests at once. For the encoder, five texts through `/v1/embeddings`.

| Checkpoint | Tokens equal | Largest logprob difference |
|---|---|---|
| `google-t5/t5-small` (v1.0) | 192 of 192 | 3e-5 |
| `google/t5-v1_1-small` | 192 of 192 | 2e-4 |
| `google/flan-t5-small` | 192 of 192 | 2e-5 (CPU 0.008, with its f16 K/V cache) |
| `google/mt5-small` | 192 of 192 | 3.1e-3 |
| `google/umt5-small` | 192 of 192 | 8.2e-4 |

The twelve at once gave the same tokens. The texts were tokenized by us; every length matched the reference's.
`sentence-transformers/sentence-t5-base` in F32 is within 4e-8 per component. In bf16, which the loader picks for this
F16 file, components are within 1e-3.

What this run found:

- mT5 and T5 v1.1 failed on every request: `index-select only supports contiguous tensors`. Their `.bin` files store
  matrices column by column, and the pickle reader returned them transposed in place. It now returns them contiguous.
- In bf16 an embedding's length was off by up to 0.4%, because the normalization itself ran in bf16. It now runs in
  F32, for every embedding model.

GGUFs written by llama.cpp's converter from `flan-t5-small` and `umt5-small`, against the same F32 reference:

- F16: FLAN-T5's three texts without extra ids agree to 0.02, with one part of ways at a gap of 0.001 (step 6).
  UMT5's four agree on all tokens; one of them is 1.0 off on one unlikely token. `llama-simple` gives the same text.
- `<extra_id_0>` in a text becomes several tokens, in `llama-tokenize` too.
- `llama-completion` crashes on these files; `llama-simple` runs them.

No GGUF for the encoder alone: llama.cpp's converter leaves out Sentence-T5's projection, so the file is another model.

Implication: the quantized files need a reference of their own.

## Run 4 - 2026-12-24 01:27

Question: is a quantized T5 off by its weights' rounding alone?

Command: transformers on the converted `flan-t5-small` GGUFs' own weights, dequantized with gguf-py, against the engine
on the same files; six texts of 32 steps alone, then eighteen requests at once.

| File | Before: tokens equal, largest difference | After |
|---|---|---|
| F16 | all, 5e-5 | all, 5e-5 |
| Q8_0, CUDA | all, 0.005 | all, 0.005 |
| Q4_K_M, CUDA | one text of six, 2.0; changed by up to 0.6 with the batch | all, 8e-4 |
| Q8_0, CPU | two texts of six, 1.2 | run on the tiny checkpoint only: 2e-5 |

- The kernels of GGUF formats round activations to int8 blocks. T5's activations have outliers, which take the other
  values of their block to zero. The CUDA kernels of Q4_0, Q5_0 and Q8_0 can also read what the rounding lost; the
  others, and the CPU's, cannot.
- FLUX's and Wan's encoder already dequantized its weights for each product. Now every T5 does, except where the CUDA
  kernel reads the remainder. The output head needs it as much as the layers: with the layers alone fixed, Q4_K_M was
  still 1.5 off.
- The tiny test compared Q8_0 with F32 and allowed 0.35. It now compares with transformers on Q8_0's own rounding of
  the weights: 2e-5 on the CPU, 5e-3 on CUDA. The old products were at least 0.08 off there.

Implication: T5 is listed. A quantized T5 costs a dequantization a product, most of all on a CPU; that was not timed.
FLUX and Wan run the shared encoder; a tiny test holds their GGUF route to the dense one, but neither was run again on
its own weights.

## Run 5 - 2026-12-24 01:36

Question: do Dream, LLaDA, LLaDA-MoE and RND1 agree with their authors' code on tiny checkpoints in the published layout?

Command: `scripts/masked_diffusion_reference.py tiny`, then `scripts/local_ci.sh --tests --cuda` on
`masked_diffusion_tiny`.

Before, reading the code: LLaDA looked for tensors no checkpoint has. Each family had its own denoising loop, with one
fixed schedule and greedy choices, which ignored the request's sampling and `generation_config.json`. Now one loop
(`inference-nn/src/masked_diffusion.rs`) runs the three schedules, over the shared decoder.

The logits of a half-masked text, largest difference: LLaDA 2.4e-6 and Dream 2.8e-6 on the CPU, 3.6e-3 and 2.8e-3 on
CUDA, where flash attention takes F32 states as F16. A wrong `rope_theta`, `num_experts_per_tok` or `norm_topk_prob`
moves each by more than 0.05.

The denoised tokens found four more faults, two of them in the reference:

- Dream's code, run as its README does, keeps the 50 likeliest tokens: transformers' default `top_k` reaches it through
  the model config, although the published `generation_config.json` says `null`. The confidences are then of those 50
  only, and other places are filled first. The tiny reference now passes `top_k=None`.
- The first prompts held ids the tiny tokenizer lacks.
- A LLaDA GGUF ran with GELU. Its metadata names no activation, and ours fell back to the wrong one.
- An RND1 GGUF closed its text with the published end token, whatever the file's was.

A case is kept only if its tokens stay the same when the logits move by 5e-3 at random, so that CUDA can be held to them.

Dead end that cost something: the first RND1 reference built the published 30B sizes, since its config class writes them
over the file's. It allocated 103 GB and the kernel killed it at 01:38. The scripts now run under a memory limit.

Implication: every family passes, alone and six requests at once, from safetensors and GGUF, on both devices.

## Run 6 - 2026-12-24 02:22

Question: does EmbeddingGemma 2 agree with transformers?

Command: `scripts/embedding_gemma2_reference.py tiny` and `published`, `embedding_gemma2_tiny`, and
`inference serve -m google/embeddinggemma-2`.

What was wrong: the `language_model.` prefix was missing; `per_layer_config` and `rope_parameters` were not read; the
per-layer inputs had other tensor names, and the projection was skipped in silence when its name was not found; the
embeddings were not scaled, the values not normed, and GELU was the exact one; the towers were placeholders. The pooling
config, in sentence-transformers 6's form, did not parse.

| | Tiny | Published, 15 to 2469 tokens |
|---|---|---|
| Texts, F32, CPU | 3.8e-7 | not run |
| Texts, F32, CUDA | 2.2e-4 | 1.4e-4 at 2469 tokens, 3e-5 or less up to 42 |
| Texts, BF16, CUDA | not run | 1.6e-3, cosine at least 0.99995 |

Fourteen requests at once give the same. Config mistakes that move the tiny embeddings by more than 0.02: a window of 3
for 4, full attention on every layer, one RoPE base for both kinds of layer, SiLU for GELU.

The picture agreed at once (9e-7). The clip did not: 5.4e-3. Transformers and llama.cpp let a Gemma 4 audio frame see
the 11 frames before it. Ours saw 12, as Gemma 3n does. Letting transformers see 12 gave the same 5.4e-3. With the reach
corrected the clip agrees to 2.5e-7. This is Gemma 4's own tower, so every Gemma 4 clip over half a second was off.

Implication: the fix goes in the shared tower, in its own commit.

## Run 7 - 2026-12-24 02:48

Question: does EmbeddingGemma 2 also agree from the published GGUF, and do the towers on the published weights?

Command: `embedding_gemma2_tiny::published_pictures_and_clips_embed_as_the_reference` with
`INFERENCE_TEST_EMBEDDING_GEMMA2` naming the checkpoint, and `inference serve --format gguf` on
`unsloth/embeddinggemma-2-GGUF`, `--dtype f32`.

A picture of 30x45 patches and a clip of 400 frames: 3.2e-7 and 3.0e-7 on the CPU, 5.5e-4 and 3.3e-5 on CUDA.

The GGUF did not load at first. The repository holds an mmproj file, which the engine picks up by itself, and with one the
load goes down the multimodal path and asks for a config. An encoder's requests carry text only, so the file is now left
unread, with a warning.

Then, over the seven texts of 15 to 2469 tokens on CUDA: BF16 file 1.4e-4 at worst, the same as the safetensors; Q8_0 file
2.6e-3, cosine at least 0.99979. Token counts are equal.

## Run 8 - 2026-12-24 03:17

Question: do the diffusion models agree with their authors' code on published weights?

Command: `scripts/masked_diffusion_reference.py published` (the authors' code on the CPU, over a published Q4_K_M GGUF
expanded to F32) and `inference serve --format gguf --pa-memory-mb 512` with the same file on CUDA. Greedy, three
questions, then the six requests at once.

| Model | Tokens equal, by question | GPU memory | Time, ours and theirs |
|---|---|---|---|
| LLaDA 8B, 64 tokens | 64, 64, 64 | 5.7 GB | 1.6 s, 355 to 851 s |
| LLaDA-MoE 7B-A1B, 64 tokens | 64, then two that part at the first token | 5.6 GB | 1.0 s, 178 to 819 s |
| Dream 7B, 48 tokens, entropy, 32 steps | 48, 43, 48 | 5.2 GB | not noted |
| Dream 7B, 48 tokens, maskgit_plus, 16 steps | 48 | 5.2 GB | not noted |

The times compare a GPU with a loaded CPU, so they say nothing about the code. Six at once give each request's own tokens.
The chat templates give the reference's prompt lengths, 9 of 9.

Where Dream parts, theirs says "Red, blue, and" and ours ends the text at once. LLaDA-MoE's two answers are both coherent
in ours and theirs. The guess is that rounding decides: our quantized products round activations to 8 bits, theirs run
F32. Run 9 checks that.

The first Dream run took 11.7 GB of the GPU, more than meant: the paged K/V pool sizes itself to the free memory although
these models never use it. `--pa-memory-mb` caps it.

RND1 has one GGUF, Q8_0 at 32.5 GB, too large for this machine's limits here, so it was not run on published weights.

## Run 9 - 2026-12-24 03:38

Question: is rounding what parts Dream's second answer and LLaDA-MoE's second and third?

Command: our engine on the CPU at `--dtype f32` over the same Q4_K_M weights expanded to F32, so nothing is quantized.

Dream's "primary colors" answer now equals theirs, 48 of 48. LLaDA-MoE's third equals it, 64 of 64. LLaDA-MoE's second
still parts at its first token, where theirs prefers its choice by 0.32 in the logits. F32 rounding does not do that by
itself, so the guess was not enough.

The first pass's logits, ours against theirs: 2.4 at most, 0.24 on average. From there:

- The same with F32 and F16 K/V, so not the cache.
- One layer of the published weights: 1.7e-5. Two layers: 3.4e-3, all of it from one token of layer 0.
- Moving their embeddings by 1e-5 moves their logits by only 1e-4. This looked like proof of a fault in ours. It was not:
  noise that small happened to change no route.
- That token's 8th and 9th experts score 2.3e-8 apart, the smallest gap of the pass's 1488. We took the one, they the
  other. LLaDA-MoE's routing is nearly flat, 1.6% to an expert, so such ties are common.
- With their code made to take our expert there, for that one token, all logits agree to 4.6e-5.
- Their own code moves as far when its embeddings move by 1e-3: 2.0 at most, 0.19 on average.

Implication: ours is right, and LLaDA-MoE's text cannot be held to another implementation's token for token.

Found on the way: dense experts on the CPU copy every routed expert's weights for each token, 2 GB for each projection of
a 33-token pass, on one thread. LLaDA-MoE at F32 or BF16 therefore spends more than four minutes on the load's trial
request. This is old, and holds for every mixture-of-experts model run dense there; quantized ones are not affected (26 s
for the same request). A product grouped by expert exists, for the shape CUDA uses. Giving the CPU that shape brought the
request to 93 s.

That change is not kept. The loader matrix failed with it: "jamba f16 off" on CUDA. CUDA's error was the same as before,
2.3e-2. Its limit is twice the CPU's own F16 error, and that fell from 2.3e-2 to 3.2e-3, because the CPU no longer took the
other side of a routing tie that CUDA still takes. The speed-up needs those lists looked at on every backend, so it is
better done alone.

## Run 10 - 2026-12-24 04:53

Question: how much of DiariZen is there, and what would the published model need?

Read against `BUT-FIT/diarizen-wavlm-large-s80-md` and the authors' repository (code MIT, weights CC BY-NC 4.0):

- The published file holds 599 tensors, 69.5M values. Ours asks for other names, and for other layers.
- WavLM: published, seven pruned convolutions each with a layer norm, a weight-normed positional convolution, 24
  transformer layers with their own head counts and widths (four have no attention left), and a gated relative position bias. Ours is one convolution
  with a stride of 320 and layers without biases in the products.
- Conformer: published, two half-step feed-forwards around attention and a 31-wide convolution with batch norm, four
  layers. Ours has one feed-forward and no convolution.
- WeSpeaker: published, a ResNet34 over Kaldi fbank with statistics pooling masked by speaker, in a repository of its own.
  Ours is four residual MLP blocks, and `diarize_reporting` feeds it `Tensor::zeros`.
- Clustering: the PLDA matrices are in two npz files that nothing reads, and the refinement is not the authors' VBx.
- The transcription pipeline never builds a DiariZen diarizer, so no request reaches this code.

Implication: nothing here can be repaired in place. It is a new port of about the size of the other three families, and it
is left for a change of its own. The model stays off the supported list.

## Run 11 - 2026-12-24 04:59

Question: does the whole suite pass?

Command: `scripts/local_ci.sh --lint`, then `--tests --cuda` without `a_full_device_evicts_the_idle_model`.

Lint is clean. 3990 tests pass on the CPU, 4247 on CUDA, 3 more on their own. No quantization or Vulkan code changed, so
`--vulkan` was not run. The Gemma 4 audio correction is shared with Vulkan and was not measured there.

## Run 12 - 2026-12-24 08:06

Question: port DiariZen, or take the stand-in out?

Decision: out. The Nemotron-3 and Sortformer diarizers cover the task, the published weights are non-commercial, and no
request reached the code. `diarization/diarizen` and its loader type are gone; a port would start from Run 10's list.

Command: `scripts/local_ci.sh --lint`. Clean.

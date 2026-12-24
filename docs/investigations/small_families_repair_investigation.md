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
| Q8_0, CPU | two texts of six, 1.2 | all (tiny checkpoint: 2e-5) |

- The kernels of GGUF formats round activations to int8 blocks. T5's activations have outliers, which take the other
  values of their block to zero. The CUDA kernels of Q4_0, Q5_0 and Q8_0 can also read what the rounding lost; the
  others, and the CPU's, cannot.
- FLUX's and Wan's encoder already dequantized its weights for each product. Now every T5 does, except where the CUDA
  kernel reads the remainder. The output head needs it as much as the layers: with the layers alone fixed, Q4_K_M was
  still 1.5 off.
- The tiny test compared Q8_0 with F32 and allowed 0.35. It now compares with transformers on Q8_0's own rounding of
  the weights: 2e-5 on the CPU, 5e-3 on CUDA. The old products were 0.09 off there.

Implication: T5 is listed. A quantized T5 costs a dequantization a product, most of all on a CPU; that was not timed.
FLUX and Wan run the shared encoder; a tiny test holds their GGUF route to the dense one, but neither was run again on
its own weights.

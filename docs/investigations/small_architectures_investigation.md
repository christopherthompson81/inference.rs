# Domyn Edge, Quark, Limite, Metis 1.6 and MiniCPM5 MoE

Five architectures llama.cpp had and we did not. Fixtures and goldens come from `scripts/published_tiny_reference.py`, whose
reference is llama.cpp at 525dba565; the tests are `published_tiny::*` and `hf_convert::*`. The runs below are on the
published weights. Times are local, from `date`.

## Run 1 - 2026-12-30 18:15 (do the published checkpoints convert as llama.cpp converts them?)

Command: `convert_hf_to_gguf.py` and `inference quantize gguf --checkpoint <dir> --cpu`, compared by
`scripts/hf_gguf_compare.py`.

- Limite: 38 metadata keys and 552 tensors, no difference.
- Domyn Edge: 434 tensors alike. The one difference was the model card's data sets, which the script now leaves out.
- Quark: ours refused it. The hash of its tokenizer was not in our table.
- Metis: ours wrote F16, llama.cpp BF16. Both guess the type from the first tensors, but llama.cpp goes past those in F32
  and we stopped at the first, a router in F32.

Implication: the last two are ours, and the second can meet any checkpoint of mixed types. Both fixed, the guess with a test.
Afterwards Metis has no difference, and Quark only in 12 tensors of sigmoids, at most 2 ulps apart.

## Run 2 - 2026-12-30 18:40 (do they score real text as llama.cpp does?)

Command: `llama-perplexity --kl-divergence-base` on the CPU over 4 chunks of 512 tokens of our own documentation, then the
`perplexity` example with `--kld-base` on the RTX 5080 (Metis on the RTX 3090 with graphs and the same card without).

| Model, file | PPL ours | PPL llama.cpp | KLD mean | KLD median |
| --- | --- | --- | --- | --- |
| Quark, F16 | 34.88 | 34.86 | 0.0011 | 0.0007 |
| Limite, BF16 | 512.1 | 489.4 | 0.0019 | 0.0013 |
| Domyn Edge, BF16 | 16.70 | 16.68 | 0.0004 | 0.0003 |
| MiniCPM5 MoE, Q4_K_M | 13.13 | 13.17 | 0.0192 | 0.0141 |
| Metis, BF16 | 28.99 | 28.85 | 0.0047 | 0.0023 |

The safetensors checkpoints of the first three score the same as their GGUFs, within 0.0003 of KLD.

- llama.cpp's CPU build does not run Metis from its own BF16 file (no buffer for `stream_embd`) nor from F16 (it aborts in an
  add), so its reference is an F32 conversion. With `--dtype f32` ours is at a median of 0.00002.
- MiniCPM5 MoE is further off than our CPU and GPU are from each other (0.0079). With the same weights written out as F16
  both sides are at 0.0012: the rest is the rounding of quantized products, which moves which experts are chosen.
- Limite's perplexity is as high in llama.cpp. It is a model for mathematics; see Run 3.

## Run 3 - 2026-12-30 18:54 (do they answer?)

Command: `inference serve` and one greedy question each. Limite counts 360's divisors and sums the odd ones correctly (24 and
78). Metis, from both files, and MiniCPM5 MoE name Paris and the Seine. Quark names Paris and leaves the river out, at 150M
parameters. Domyn Edge, a base model, continues a text about the Rhine fluently and with mistakes.

Quark, Limite and Metis were slow for their size: they did not opt into captured decode graphs.

## Run 4 - 2026-12-30 18:58 (decode graphs)

Command: 400 greedy tokens alone and 200 for each of four at once, with `INFERENCE_RS_CUDA_GRAPHS` 0 and 1.

| Model, GPU | Alone, off | Alone, on | Four, off | Four, on |
| --- | --- | --- | --- | --- |
| Quark, 5080 | 250 | 674 | 849 | 2059 |
| Limite, 5080 | 86 | 174 | 308 | 620 |
| Metis, 3090 | 76 | 125 | 186 | 212 |
| Metis, 5080 | 79 | 154 | 263 | 277 |

(tokens per second.) The text is the same with and without, but for Metis's four at once. Those differ from run to run
without graphs too, some within ten characters, which looked early for rounding. In F32 three repeats of the batch and the
four alone are all the same text, so no sequence reads another's: it is BF16's rounding, which the size of the batch moves.

## Run 5 - 2026-12-30 19:12 (the cross-model sweeps)

Command: `scripts/local_ci.sh --lint --tests --cuda` over `measure_tiny`, `batches_tiny`, `published_tiny` and `gguf_sweep_tiny`.

- Quark, Limite and Metis do not stream a layer at a time for `inference tune`'s measurements and load whole instead, as the
  other stacks of their own do. Listed as known gaps.
- Limite in a batch on CUDA was 0.0218 from its reference, over the 0.02 allowed. Not the batch: alone the same prompt gives
  0.0218 too, another 0.19, and 16-bit K/V on the CPU moves it 0.07 where other models move 0.001. The fixture's mix of
  earlier layers was drawn around zero (its three biases add up to 0.36, the published ones to about 10), so it nearly
  cancels and the norm after it magnifies any rounding. The fixture's biases are now about 2 each, with a new reference from
  llama.cpp; the tolerance is as it was.

## Run 6 - 2026-12-30 19:41 (experts in host memory, and files llama.cpp quantized)

Question: `device_split_tiny` failed for Metis, whose fixture had experts 24 wide, no whole block of a GGUF type. With 32 the
test passes; does the published model do the same? Command: `llama-quantize` to Q8_0, then `inference serve` with and without
`--moe-expert-cache 32`.

- Every request failed: `unexpected rank, expected: 2, got: 1 ([256])`. Not the offloading: `llama-quantize` writes a matrix
  of one row, the continuation's output, as a vector, which a converter's file does not have. Fixed, with a test.
- Then Metis answers from host memory at 126 to 139 tokens per second with decode graphs and 70 to 77 without, against 145 to 173
  with its experts on the GPU (the RTX 5080; the offloaded runs were on the RTX 3090).
- Quark, Limite and Domyn Edge load from `llama-quantize`'s files as they are.

Implication: a converter's file and a quantizer's differ in more than their types; run one of each.

## Run 7 - 2026-12-30 19:59 (two failures in the full suite)

- `batches_tiny` on the CPU: Quark failed with "non-contiguous rhs". Two prompts of one length that arrive together attend as a
  batch, and the unfused attention with sinks made only the query contiguous. It depends on when the requests arrive, so
  the runs before passed. Fixed in the shared path, with a test of a batch that fails without it.
- `cuda_topk_ranks_every_row`: two equal values of 20,000 random ones came in another order. The values were right and the
  order of equal ones is not defined, so the test now checks that each index points at its value.

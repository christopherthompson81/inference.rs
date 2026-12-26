# Measuring quantizations: which models stream, on which devices

`quantize kld` and `quantize hessians` build a model a layer at a time on the device from the host, so it may be larger
than the device. This log covers widening that to more models and devices, and how streamed results are held to the
resident ones.

## Run 1 - 2026-12-25 14:58

Question: what of the plan is already there? Read of the code, no run.

- Streams: every `CausalLm` with a rebuilding stack, Qwen3.5/3.6 text (with Qwen4 and Flash-Next) and the Granite-hybrid
  stack (Nemotron-H). No multimodal model: the multimodal drive never forwarded `layer_stream()`.
- Scoring was a Hessian collection told apart by sniffing the calibration file's magic; writing a base went through a job
  file under the same pretence.
- Six environment switches carried what flags should: twin, twin routes, candidates, scores out, per-expert Hessians. The
  twin and candidates went through process statics.
- Streaming was tied to `Device::new_cuda(0)` and to the model being loaded with the CPU as its device; a build without
  CUDA collected over the CPU.
- Resident and streamed Hessians were not the same measurement: the resident head saw only each chunk's last row, and the
  shared-expert rule was the streamed path's own.

Implication: name the measurement in the load (`MeasureConfig`), let the load's device be the one streamed through, and
share the rules of what a Hessian file holds.

## Run 2 - 2026-12-25 15:17

Command: `cargo nextest run -p inference ... --features cuda,vulkan -E 'test(/^measure_tiny::/)'` (every tiny checkpoint:
two bases of different lengths scored in one streamed pass and over the engine, then Hessians both ways; CPU, F32).

Question: does a streamed measurement equal the resident one on the models that stream today?

Finding: no. 131 faults over 168 models, 49.7 s:

- Scores wrong where the model scales or bounds its logits (Cohere, Gemma 2, MiniCPM, Beam, Chameleon, PLaMo 2): the
  streamed path stopped at the head. This was so before this work.
- ALiBi, looped stacks and Falcon-H1 claimed to stream and failed at the first layer.
- Resident Hessians lacked `up_proj` for stacked experts, and named the head after the module where a checkpoint calls it
  something else.
- Resident calibration failed on every model with recurrent slots (Qwen3.5 and its relatives), also before this work.
- 77 models did not stream at all, most of them multimodal over a decoder that does.

Implication: give `LayerStream` the model's own finish for its logits, let every shared stack rebuild its layers (also those
with a builder of their own), forward it from the multimodal models, and give the calibration drive a recurrent slot.

## Run 3 - 2026-12-25 15:24

Command: the same sweep after those changes.

Finding: 30 faults, 27.7 s. ALiBi streams over a fresh K/V cache, Falcon-H1 with its parallel block built out, and the MLA
stacks with the layers that reuse a selection built together with the one that made it. Left: models with a stack of their
own, a looped stack, and Flash-Next's resident calibration, which lacked the token window its n-gram embedding reads.

Implication: one shared stream for own stacks (`StackStream`: a closure over the constructor's layer loop) rather than an
implementation of the trait per model; first users Gemma 4, gpt-oss, Qwen3-Next, then DeepSeek V4, GLM-5 Next and KDA/MLA.

## Run 4 - 2026-12-25 15:39

Command: the CPU sweep with the own-stack streams in place.

Finding: 24 faults in 11.2 s (the machine otherwise idle). 16 models load whole (listed below); the other 8 were the
resident Hessian writer's: it told layers from outer linears by `.layers.`, which `transformer.h.N` has not, and took every
outer linear as wide as the vocabulary for the head. The layer is now the key's first number, the head is found by name.

Models that do not stream, and why they are left:

- Inkling 2 and Kimi K3: a layer mixes in the outputs of all layers before it (Inkling 2 also passes over them in loops), so
  the state a stream hands on is every earlier state. The measurement holds one state a chunk; out of proportion.
- Nanbeige: passes over its layers more than once.
- RWKV 6 and 7, ARWKV, QRWKV 6: a layer reads the token shift and state of its own cache.
- LFM2, Llama 4, MiniMax 01 and M3, Muse Glimmer: a stack of their own, not among the families asked for. `StackStream`
  takes them as it does Gemma 4: a closure over the constructor's layer loop.

Also seen: a panic on an engine thread after a multimodal model's streamed load. The engine's dummy request ran on a model
without its layers; the multimodal loader did not say the load was only to measure, as the text loader does. Fixed.

## Run 5 - 2026-12-25 15:51

Command: the sweep on the CPU, CUDA and Vulkan, the GPUs' streamed runs against the CPU's resident ones; candidates,
several bases, `per_expert` and a twin over a tiny MoE GGUF.

Finding: CPU clean (34 s beside the desktop). CUDA 106 faults, Vulkan 5. Three were real: the muted tokens' mask stayed
on the host (Chameleon), Gemma 4's positions were not flat for CUDA's rotary kernel. The rest was the wrong reference:
CUDA's attention rounds to half precision, streamed or not. A candidate that replaces the head was 1.7e-3 apart from the same
file loaded whole, more than its own effect of 1.1e-3: the stream multiplied by the dequantized head, where the loaded
model's kernel also rounds the activations.

Implication: compare against the model resident on the same device; a quantized head runs its own kernel in the stream too.
Scores of models with a quantized head therefore move a little from those recorded before.

## Run 6 - 2026-12-25 15:57

Command: the same, resident on the same device.

Finding: Vulkan has no fault at 1e-4 (23.5 s), CUDA 10, eight of them FP8 checkpoints (21.4 s). The head candidate agrees.
The resident `per_expert` collection wrote the stacked `up_proj` files that the streamed one leaves to `gate_proj`; aligned.

## Run 7 - 2026-12-25 16:01

Command: the CUDA sweep over the `_fp8` checkpoints, printing each chunk's divergence both ways.

Finding: the resident engine is the one that is off, not the stream. For the FP8 GLM MoE with sparse attention its own base
scores 0.010 and the stream 0.158 against it; against the CPU's base (Run 5) the same stream is within 5.1e-4. The others are
alike and smaller. The chunked-prompt sweep already allows this model 0.2 on CUDA.

Implication: the FP8 models' reference is the CPU, at 1e-3.

## Run 8 - 2026-12-25 16:14

Command: the measurement tests again, now with the FP8 reference on the CPU.

Finding: all pass over 168 models, 16 gaps: CPU 4.3 s, CUDA 13.1 s, Vulkan 9.9 s, several at once.

## Run 9 - 2026-12-25 16:24

Command: `quantize kld` on a real 0.8B hybrid-attention multimodal model: two bases (8 chunks of 512 and of 256 tokens)
streamed from its BF16 checkpoint, then its Q8_0 GGUF and a candidate (four `ffn_down` and the embedding at Q4_K) scored
against both at once, streamed and `--resident`, on CUDA and Vulkan, all in BF16.

Finding: the model agrees (0.0021 streamed, 0.0018 resident; the two round BF16 apart). The candidate did not: 0.0051
streamed against 0.0163. The model ties its head to the embedding, and a streamed candidate replaced only the embedding.
The tiny test had an untied model alone.

## Run 10 - 2026-12-25 16:28

Command: the same with a candidate's embedding also taken as the head where the GGUF has no head of its own.

| | base of 512 | base of 256 |
|---|---|---|
| CUDA streamed / resident | 0.01647 / 0.01629 | 0.01513 / 0.01512 |
| Vulkan streamed / resident | 0.01646 / 0.01626 | 0.01533 / 0.01495 |

Implication: candidates scored before on models with tied embeddings that replaced the embedding understated its cost. The
candidate test now has a tied model too.

## Run 11 - 2026-12-25 18:09

Can the K/V cache layer sweep keep one loaded model and change each layer's cache type in place? The script loaded the
model once a layer through a running server.

Tiny llama, paged, CUDA and Vulkan: the KL scores of every decode step equal those of a model loaded with the same
`--pa-cache-layers`, exactly, and going back to the base gives the base's scores exactly.

Then the published 0.6B Qwen3 on CUDA, 4 chunks of 512, `quantize kv-layers` at the default q3 K, q8 V probe:

| layer | 0 | 5 | 4 | 7 | 1 | 10 | every other |
|---|---|---|---|---|---|---|---|
| perplexity, relative change | +19.6% | +6.1% | +2.9% | +2.0% | +1.9% | +1.1% | under 1% |

152 s for 28 layers and one load (5.4 s a layer, decoding 2044 tokens each time). A fresh load with
`quantize kld --resident --decode --pa-cache-layers 0=q3/q8` scores 0.21748 against the sweep's 0.217478 for layer 0.

Implication: the script goes. The two worst layers, 0 and 5, are the two its profile already protects. Four chunks leave about 1% of noise (layer 3 comes out at -1.2%), so a profile to keep
wants more of them.

## Run 12 - 2026-12-25 18:33

`quantize recipe`: the sweep, allocate, measure and refine loop of the script this replaces, in one process over the
layer stream. First a run on the 0.8B Qwen3.5 checkpoint (safetensors, converted as it is read), 16 chunks of 512:
groups found, then every type of every group priced.

23 moves in 31.8 s, quantizing included. One finding: every type of the `mtp` group priced alike, KLD 0.04380 +/- 0,
since no score runs the draft head. An allocation would always give it the smallest type. The draft head's own tensors
are now a rule at q6_k in the recipe that `groups` writes, not a group.

## Run 13 - 2026-12-25 18:39

The whole loop with a limit of 560 MB, from the groups' starting types:

| | bytes | KLD |
|---|---|---|
| starting recipe | 511378368 | 0.04380 |
| allocated: predicted | 556077504 | 0.01719 |
| allocated: measured | 556077504 | 0.01644, -0.02736 +/- 0.00297 from the start |
| refined from the start, not from the allocation | 553567168 | 0.02218 |

Sweep 30.2 s, measure 10.4 s, two rounds of refine 27.3 s, a third by `--resume` 13.5 s with the same scores as the
second. `quantize gguf --recipe` on the refined recipe writes the same bytes as the model refine kept, and that file
loaded whole scores 0.02184.

Refining from the start stops at 0.02218 after one step: no single step helps within the 6 MB left, and no pair fits.
The allocation, which moves several groups at once, is 26% lower at half a percent more bytes. So refine from an
allocation, as the guide now says; the search is the script's, unchanged.

## Run 14 - 2026-12-25 19:20

Which types belong on a recipe's ladder? The default had five (IQ4_KSS, IQ4_KS, Q5_K, Q6_K, Q8_0). One sweep of 29 types
over each of the five groups of the 0.8B Qwen3.5 checkpoint, 16 chunks of 512, no imatrix.

Finding: failed after 223 s of quantizing, "overlay tensor `blk.3.attn_k.scale` is not in the model". An F8_E4M3 tensor has a
scale tensor beside it, which a model at another type has no place for. A recipe with that type on a ladder of several is
now refused when it is read.

## Run 15 - 2026-12-25 19:25

What does each ISQ type cost? The same checkpoint and base, `quantize kld --resident --dtype bf16` with the runtime's ISQ
type set (a temporary switch, not kept), the whole model at each type (heads and embeddings promoted as ISQ does).

| type | bits | KLD | | type | bits | KLD |
|---|---|---|---|---|---|---|
| none | 16 | 0.0008 | | Q4K | 4.5 | 0.0696 |
| HQQ8 | 9 | 0.0013 | | Q4_1 | 5 | 0.0802 |
| Q8_0 | 8.5 | 0.0017 | | Q4_0 | 4.5 | 0.1073 |
| AFQ8 | 8.5 | 0.0017 | | AFQ4 | 4.5 | 0.1131 |
| Q6K | 6.56 | 0.0056 | | HQQ4 | 5 | 0.1364 |
| AFQ6 | 6.5 | 0.0073 | | Q3K | 3.44 | 0.3359 |
| Q5K | 5.5 | 0.0185 | | MXFP4 | 4.25 | 0.7873 |
| Q5_1 | 6 | 0.0199 | | AFQ3 | 3.5 | 0.8767 |
| Q5_0 | 5.5 | 0.0255 | | Q2K | 2.63 | 2.5048 |
| | | | | AFQ2 | 2.5 | 6.2434 |

- FP8 fails on CUDA (sm_86): "named symbol not found" at the first prompt. Q8_1 and Q8K are refused by name on CUDA.
- On the CPU (19:51): FP8 0.0085 at 8 bits, F8Q8 0.0114 at 8.25. Both are larger than Q6K and diverge more.
- MXFP4 does worse here than its GGUF form should: in Run 16 it costs 0.025 to 0.035 a group, near Q4_0's 0.007 to 0.032,
  while the whole model at it costs seven times Q4_0. ISQ's encoder takes its scale as floor(log2(max / 6)), which clips a
  block's largest values by up to half; ggml's searches. Read from the code, not proved by a run.

Implication: on CUDA and the CPU the K-quants and Q8_0 cover the frontier, so `tune`'s table stays as it is there: every
other type is larger than one listed or diverges more. On Metal Q5K fills the gap between AFQ6 and AFQ4, and Q3K has 38% of
AFQ3's divergence at its size; both join the table, not the recommendation, as their speed on Metal is not measured. MXFP4
moves to the lowest tier. A type asked for with `--isq` was left out of the table, and `tune` then recommended no
quantization; it is now added to the table.

## Run 16 - 2026-12-25 19:42

Run 14 without F8_E4M3: 28 types, 135 moves, 315 s. Changes in KLD from the starting recipe (0.04380; the standard errors are
about a tenth of the larger changes), `*` for a type nothing smaller beats:

| type | bits | token_embd | attention | recurrent | recurrent_out | ffn |
|---|---|---|---|---|---|---|
| IQ2_KS | 2.19 | +0.3223 * | +0.3369 * | +0.2721 * | +0.9625 * | +0.6505 * |
| Q2_K | 2.62 | +0.2106 * | +0.2808 * | +0.1897 * | +0.7152 * | +0.4406 * |
| IQ2_KL | 2.69 | +0.1470 * | +0.1536 * | +0.1166 * | +0.3342 * | +0.2704 * |
| IQ3_XXS | 3.06 | +0.1494 | +0.1480 * | +0.0877 * | +0.4845 | +0.2209 * |
| IQ3_KT | 3.12 | +0.0604 * | +0.0792 * | +0.0567 * | +0.1772 * | +0.1431 * |
| IQ3_KS | 3.19 | +0.0498 * | +0.0597 * | +0.0470 * | +0.0920 * | +0.0831 * |
| IQ3_S | 3.44 | +0.0641 | +0.0858 | +0.0536 | +0.1736 | +0.1510 |
| Q3_K | 3.44 | +0.0657 | +0.0592 | +0.0465 | +0.0850 | +0.0846 |
| IQ3_K | 3.44 | +0.0398 * | +0.0440 * | +0.0316 * | +0.0574 * | +0.0640 * |
| IQ4_KSS | 4.00 | +0.0207 | +0.0325 | +0.0246 | +0.0786 | +0.0303 |
| IQ4_KT | 4.00 | +0.0163 * | +0.0251 * | +0.0158 * | +0.0578 | +0.0181 * |
| MXFP4 | 4.25 | +0.0322 | +0.0259 | +0.0253 | +0.0257 | +0.0350 |
| IQ4_XS | 4.25 | +0.0055 * | +0.0144 * | +0.0096 * | +0.0160 * | -0.0000 * |
| IQ4_KS | 4.25 | +0.0044 * | +0.0119 * | +0.0089 * | +0.0157 * | +0.0000 |
| NVFP4 | 4.50 | +0.0250 | +0.0229 | +0.0191 | +0.0257 | +0.0566 |
| Q4_0 | 4.50 | +0.0065 | +0.0203 | +0.0140 | +0.0315 | +0.0075 |
| IQ4_NL | 4.50 | +0.0059 | +0.0142 | +0.0091 | +0.0166 | -0.0002 |
| Q4_K | 4.50 | +0.0000 | +0.0131 | +0.0087 | +0.0200 | -0.0019 |
| IQ4_K | 4.50 | -0.0013 * | +0.0112 * | +0.0078 * | +0.0133 * | -0.0093 * |
| Q4_1 | 5.00 | +0.0032 | +0.0141 | +0.0095 | +0.0242 | +0.0003 |
| IQ5_KS | 5.25 | -0.0084 * | +0.0022 * | +0.0017 * | +0.0041 * | -0.0213 * |
| Q5_0 | 5.50 | -0.0078 | +0.0039 | +0.0036 | +0.0056 | -0.0177 |
| Q5_K | 5.50 | -0.0094 | +0.0028 | +0.0025 | +0.0044 | -0.0216 |
| IQ5_K | 5.50 | -0.0095 * | +0.0017 * | +0.0011 * | +0.0036 * | -0.0227 * |
| Q5_1 | 6.00 | -0.0077 | +0.0025 | +0.0024 | +0.0052 | -0.0207 |
| Q6_K | 6.56 | -0.0117 * | +0.0000 * | +0.0000 * | +0.0019 * | -0.0262 * |
| IQ6_K | 6.62 | -0.0118 * | -0.0000 * | -0.0008 * | +0.0003 * | -0.0261 |
| Q8_0 | 8.50 | -0.0127 * | -0.0007 * | -0.0010 * | +0.0000 * | -0.0276 * |

- IQ3_KS, IQ3_K, IQ4_KS, IQ4_K, IQ5_KS, IQ5_K, IQ6_K and Q8_0 are on the frontier in all or nearly all groups. The widest
  gain over the old ladder is IQ5_KS: 5% smaller than Q5_K, better in three groups and within 0.001 in the other two.
- IQ4_KT beats IQ4_KSS at the same size in every group, but has no GPU quantizer (times below), GPTQ does not cover it and
  the CPU dequantizes it. IQ4_KSS is dominated, and stays for those reasons as the step between 3.2 and 4.25 bits.
- On the frontier only by a hair of size: Q2_K is 2% smaller than IQ2_KL for 1.4 to 2.1 times its cost, IQ3_KT 2% smaller
  than IQ3_KS for 1.2 to 1.9 times, IQ3_XXS 4% smaller for 1.9 to 5.3 times.
- Dominated: IQ3_S, Q3_K, MXFP4, NVFP4, Q4_0, IQ4_NL, Q4_1, Q5_0, Q5_1, and Q4_K and Q5_K by ik_llama.cpp's types. Of those
  with 32-value blocks IQ4_NL is the best at 4 bits, then Q5_0, Q5_1 and Q8_0.
- 2 bits cost 0.12 to 0.33 a group at best (IQ2_KL): past the knee.

Implication: the default is IQ3_KS, IQ4_KSS, IQ4_KS, IQ5_KS, Q6_K, Q8_0; `--wide` adds IQ2_KL, IQ3_K, IQ4_KT, IQ4_K, IQ5_K, IQ6_K
and llama.cpp's IQ4_XS, Q4_K, Q5_K.

What each type takes to write (19:52, the ffn group of 72 tensors, including the start): IQ4_KS 1.5 s, IQ4_K 1.5, Q5_K 1.5, IQ3_KS
1.6, Q6_K 1.7, IQ5_K 1.8, IQ6_K 1.8, IQ5_KS 2.4, IQ4_KSS 2.7, IQ4_KT 23.3.

## Run 17 - 2026-12-25 20:12

Do the new ladders give better recipes? Allocations from Run 16's prices limited to the old default, the new default and the
wide ladder, for two sizes, scored by `recipe measure` on the same base. Each ladder also keeps the type the swept recipe
started from, so the embeddings may stay at Q4_K in the middle column.

| size limit | old | new | wide |
|---|---|---|---|
| 460 MB | 0.0547 | 0.0547, the same recipe | 0.0451 |
| 560 MB | 0.0164 (556.1 MB) | 0.0144 (558.8 MB) | 0.0125 (556.8 MB) |

- The predictions were 0.0545, 0.0446, 0.0172, 0.0151 and 0.0130: within 5%. The scored text is also the text the prices
  were taken on, so this checks the arithmetic, not how it carries over to other text.
- The new default gains 12% at the larger size and nothing at the smaller one. The wide one gains 18% and 24% over the
  old, from IQ4_K, IQ5_K and IQ6_K.
- The default sweep takes 43 s (25 moves). With `--device cpu --wide` the ladder keeps ten types.
- `refine` from the wide ladder at 560 MB, two rounds, 95 s: it tried siblings each round, took ffn=iq4_k, then ffn=iq5_ks.
- `tune` on the same model recommends Q6K as before, and `--isq fp8` adds one row and recommends that.

Implication: the wide ladder is worth its time when a recipe is meant for a GPU and will be kept; the default is for a first
look. No more types to try.

## Run 18 - 2026-12-25 20:25

Why is ISQ to MXFP4 so much worse than Q4_0 (0.79 against 0.107)? A script quantized single layers of the same 0.8B
checkpoint with the ISQ encoder's rule, the GGUF encoder's, and the best of three exponents around it. Squared error over
the weights' own:

| layer | ISQ encoder | GGUF encoder | best of 3 exponents | Q4_0 |
|---|---|---|---|---|
| embed_tokens | 0.0393 | 0.0133 | 0.0126 | 0.0075 |
| layers.3.mlp.down_proj | 0.0437 | 0.0131 | 0.0125 | 0.0076 |
| range over the layers tried | 0.037-0.044 | 0.0131-0.0141 | 0.0125-0.0132 | 0.0075-0.0085 |

- The ISQ encoder took floor(log2(max / 6)) as the exponent, so a block's largest value lands at 6 to 12 steps where the
  format ends at 6. In 55 to 68% of blocks it is above 8 and clipped. The GGUF encoder's floor(log2(max)) - 2 puts it at 4 to 8.
- Run 15 and its follow-ups took the GGUF encoder to search the scale. It does not: it only picks the right octave. A search is
  worth 5% of the error, and would no longer write llama.cpp's bytes.

Implication: one encoder for both. The layouts differ only in which values share a byte and where the scales sit, so the CPU
and CUDA encoders are the GGUF ones with the layer's packing, and Vulkan writes GGUF blocks, which its layer reads anyway.
The CPU, CUDA and Vulkan tests compare bytes; the CPU and CUDA ones fail on the old encoder. Metal has no encoder and
takes the CPU's.

## Run 19 - 2026-12-25 20:45

Why does `--isq fp8` stop at the first prompt on an sm_86 GPU with "named symbol not found"? One FP8 layer against its
dequantized weight, as a CUDA test: a forward of 1 and of 20 rows and an embedding lookup.

```
cargo nextest run -p inference-quant --features cuda --profile cuda -E 'test(/fp8::.*cuda_cases/)'
case cuda_fp8_layer_matches_its_dequantized_weight: FAILED in 737.38ms: DriverError(CUDA_ERROR_NOT_FOUND, "named symbol not found")
```

- The missing kernel is the index select over E4M3 rows that an embedding lookup uses. It was compiled for sm_89 and
  later only, with the FP8 arithmetic, though it copies bytes. Compiled from sm_80 the case passes.
- The first tolerance, 0.005 of the largest value, failed for BF16 (0.0246 of 4.4 at 20 rows): that is BF16's own rounding,
  which the test now allows for by dtype.
- Up to 8 rows now go through the per-tensor FP8 GEMV with one scale for the whole weight, as published per-tensor FP8
  checkpoints do. More rows (a prompt) still dequantize the weight at each forward.

Implication: Run 20 checks a whole model.

## Run 20 - 2026-12-25 20:57

Do both fixes hold for a whole model? The base of the earlier runs was gone, so it was written again from the same text;
Q4_0 is the control.

```
inference quantize kld -m <0.8B> --device cuda:0 --text text.txt --ctx 512 --chunks 16 --kld-base a.kld
inference quantize kld -m <0.8B> --resident --device cuda:0 --dtype bf16 --kld-base a.kld    # with ISQ set by a local switch
```

| ISQ | before | now | median | same top |
|---|---|---|---|---|
| Q4_0 | 0.107 | 0.1073 | 0.0736 | 78.8% |
| MXFP4 | 0.79 | 0.1966 | 0.1509 | 71.9% |
| FP8 | failed (0.0085 on the CPU) | 0.0090 | 0.0070 | 91.4% |

Implication: MXFP4 costs a quarter of what it did and is still twice Q4_0 at the same size, as Run 18's layers say (1.7
times the squared error). It stays above 0.15, so the Degraded tier stays.

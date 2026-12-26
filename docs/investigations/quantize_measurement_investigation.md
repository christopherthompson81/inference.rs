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

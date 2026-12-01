# Qwen3.8 27B: NVIDIA's NVFP4 QAD checkpoint against recipe A

Question: does `nvidia/Qwen3.8-27B-NVFP4-QAD` (quantization-aware distillation, BF16 teacher) give a lower KLD than
recipe A (IQ4_KS bulk, 14.06 GiB, ik KLD 0.0169) at a size that still fits 262K context on the 3090?

Checkpoint layout (hf_quant_config.json, MIXED_PRECISION): NVFP4 for every MLP projection, 38 of 48 GDN layers'
`in_proj_qkv`/`in_proj_z`/`out_proj` and `lm_head`; FP8 for the 16 full-attention layers' q/k/v/o and the other 10
GDN layers; BF16 embedding; FP8 KV hint. Bytes: layers 13.95 GiB, head 0.67, embedding 2.37, MTP 0.69, vision 0.86.
Text model as stored: 16.98 GiB (recipe A 14.06).

## Run 1 - 2026-12-01 13:30

Command: `inference quantize kld -m <dir> --kld-base Qwen3.8-27B-gguf/bf16-wiki-c512-ch40.kld` (streamed scorer,
40 chunks of 512 WikiText tokens, base from ik llama-perplexity over the BF16 GGUF).

Engine changes needed first: ModelOpt NVFP4 layers only ran through cuTile (Blackwell). On other CUDA archs an
unsharded, bias-free NVFP4 layer with one tensor scale now becomes llama.cpp NVFP4 blocks run by the GGUF kernels
(`gguf_nvfp4_linear`, already used by Inkling's experts and the DFlash markov head), both at load and when a host
layer moves to the GPU; the parallel-layer wrappers forward `weight_dims` so the streamed scorer sees the shape.

| model | KLD mean | median | p99 | same top | PPL (base 5.9281) |
|---|---|---|---|---|---|
| recipe A (our scorer) | 0.01726 | 0.00714 | 0.1784 | 94.43% | 5.9469 |
| QAD as stored | 0.02490 | 0.01088 | 0.2534 | 93.05% | 5.9009 |

Finding: on WikiText the QAD checkpoint is 44% further from BF16 than recipe A, while its perplexity is lower than
BF16's own. A broken kernel path would raise perplexity, so this reads as a model that moved: QAD trained 1.26B
tokens of Nemotron chat/agent SFT data against BF16 targets, so it matches the teacher on that distribution, not
necessarily on WikiText. Activations run at q8_1 here, where QAD trained with NVFP4 activations (input_scale ignored).

Next: a chat-distribution KLD base (thinking traces, tool calls, code) written from the BF16 checkpoint
(`quantize kld --text`), then recipe A and QAD scored on both bases. Downloading Qwen/Qwen3.8-27B (BF16) for it.

## Run 2 - 2026-12-01 14:25 (conclusion, no run)

The user's read of Run 1: a KLD of ~0.025 from BF16 means the QAD checkpoint is a functionally different (if similar)
model, not a quantization of the same one, so KLD against BF16 cannot rank it against recipe A on any text. The
chat-base run was stopped before finishing and is dropped. Comparing QAD with recipe A would take task evals, and at
17.0 GiB of text weights it does not fit 262K context under the 23.5 GiB ceiling anyway. Shelved; kept: ModelOpt NVFP4
dense layers now run on pre-Blackwell CUDA through the GGUF NVFP4 kernels.

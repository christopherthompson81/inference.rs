---
title: Quantization types
description: Supported runtime ISQ and pretrained checkpoint formats, numeric shorthands, and backend constraints.
---

Quantization types supported by inference.rs, including ISQ (in-situ quantization) and pretrained
checkpoints. For format selection guidance and underlying tradeoffs, see the
[quantization guide](/guides/quantization/quantize-a-model/).

For `run`, `serve`, and `bench`:

- `--quant N` selects a matching pre-quantized artifact. For safetensors sources, a missing UQFF
  falls back to runtime ISQ.
- `--isq N` forces runtime ISQ and skips the
  [UQFF (Universal Quantized File Format)](/reference/uqff-format/) lookup.

For a GGUF repository, `--quant` selects a matching published file. To requantize GGUF weights
instead, select an exact file with `-f` and pass `--isq`. See
[GGUF support](/reference/gguf-support/) for the accepted file formats. GGUF selection
requires an explicit bit width or format name; `--quant auto` is not supported.

## Numeric shorthands

inference.rs resolves N to a format based on the detected backend (see table). This happens when `--quant` falls back to runtime ISQ, or when you pass `--isq N` directly.

| Shorthand | Metal resolves to | CUDA / CPU resolves to |
|---|---|---|
| `2` | AFQ2 | Q2K |
| `3` | AFQ3 | Q3K |
| `4` | AFQ4 | Q4K |
| `5` | Q5K | Q5K |
| `6` | AFQ6 | Q6K |
| `8` | AFQ8 | Q8_0 |

## Sensitive tensor precision

Token embeddings and output heads use a higher-precision default than the rest of an aggressively
quantized model:

| Default model type | Effective embedding and output-head type |
|---|---|
| AFQ2, AFQ3, AFQ4 | AFQ6 |
| AFQ6, AFQ8 | AFQ8 |
| Q2K, Q3K, Q4K, Q4_0, Q4_1 | Q6K |
| Q5K, Q6K, Q8K, Q5_0, Q5_1, Q8_0, Q8_1 | Q8_0 |

Q8_0 is the common high-precision Q target because quantized embedding kernels support it across
CPU, CUDA, and Metal. This policy applies to token embeddings, quantized per-layer token embeddings,
`lm_head`, and the top-level `output` head. Gemma 4 applies it to the PLE token-embedding table while
keeping PLE projections at the model default and norms dense. Gemma 3n applies it to the PLE
token-embedding table in the default full configuration; explicit MatFormer slices keep that table
dense.

Each supported model loader declares the exact language embedding and output-head paths that receive
this policy. A similarly named tensor in a vision, audio, or auxiliary subtree is not promoted merely
because its name ends in `embed_tokens`, `word_embeddings`, or `lm_head`.

A tied output head reuses the effective embedding instead of storing a second copy. An explicit
per-tensor ISQ type in a [topology](/guides/perf/topology/) takes precedence over these
defaults.

## Format-specific types

### AFQ family

Affine quantization, optimized for Apple Silicon. Runs on Metal (native kernels), CUDA
(dedicated backend), and CPU (fallback).

| Type | Bits |
|---|---|
| `afq2` | 2 |
| `afq3` | 3 |
| `afq4` | 4 |
| `afq6` | 6 |
| `afq8` | 8 |

### Q*K family

GGML K-quant formats, supported on all backends. Metal runs Q8K with its scales rounded to 16 bits,
as Q8_0 stores them; a saved UQFF file keeps the full ones.

| Type | Bits |
|---|---|
| `q2k` | 2 |
| `q3k` | 3 |
| `q4k` | 4 |
| `q5k` | 5 |
| `q6k` | 6 |
| `q8k` | 8 |

### Legacy GGML types

Supported for GGUF compatibility:

| Type | Bits |
|---|---|
| `q4_0`, `q4_1` | 4 |
| `q5_0`, `q5_1` | 5 |
| `q8_0`, `q8_1` | 8 |

### FP8

E4M3 FP8 can be produced with ISQ or loaded directly from native FP8, compressed-tensors, and
NVIDIA ModelOpt checkpoints. The checkpoint adapters normalize tensor names, scale shapes, target
rules, exclusions, and tensor-parallel shards into the same linear runtime schemes. The
compressed-tensors metadata may use either `quantization_config` or the legacy
`compression_config` key.

| Checkpoint format | Supported dense linear schemes |
|---|---|
| Native `quant_method: "fp8"` | Tensor-scaled W8A16, static or dynamic tensor-scaled W8A8, and 128x128 weight with dynamic 1x128 activation scaling |
| compressed-tensors | Symmetric E4M3 W8A16 with tensor, channel, or block weight scales; static tensor W8A8; dynamic per-token tensor/channel W8A8; and dynamic block W8A8 |
| ModelOpt | `FP8`, `FP8_PER_CHANNEL_PER_TOKEN`, `FP8_PB_WO`, and `MIXED_PRECISION` configurations combining supported FP8, [NVFP4](#nvfp4), and unquantized layers |

Weight scales may be stored as `weight_scale` or `weight_scale_inv`; both names contain the
dequantization multiplier. Static activation scales may be stored as `input_scale` or
`activation_scale`. Scalar, channel `[N]`/`[N, 1]`, block `[N/128, K/128]`, and ModelOpt block
`[N/128, 1, K/128, 1]` layouts are normalized automatically. Older ModelOpt repositories that
place their configuration in `hf_quant_config.json` are also detected.

On cuTile builds, W8A16 keeps E4M3 weights resident and converts each weight tile to BF16 or F16
inside the GEMM. Tensor and channel W8A8 use dedicated CUDA static-tensor or dynamic per-token
activation quantizers followed by a cuTile FP8 GEMM. The existing 128x128 block W8A8 providers
remain available, including CUTLASS and cuTile paths. Without cuTile, CUDA still keeps W8A16
weights as their E4M3 bytes (rows of whole 16-value chunks): decode steps of up to eight rows read
them in a W8A16 matvec, and longer passes dequantize each weight per pass for the matmul. Vulkan
stores them as Q8_0 and other devices dequantize them at load. The dequantized fallback does not
emulate activation quantize/dequantize rounding.

The checkpoint adapters currently cover dense projections and recognized `gate_up_proj`/`qkv_proj`
fusions. Partitioned tensor scales require equal-size fused chunks that the model loader exposes as
separate output shards. Direct fused linears with a vector of scales, MXFP8, E5M2/FNUZ, asymmetric
FP8, output-activation quantization, FP8 KV cache checkpoint metadata, and checkpoint-specific MoE
scale layouts are separate formats.

| Type | Bits | Layout |
|---|---|---|
| `fp8` | 8 | E4M3 (4-bit exponent, 3-bit mantissa) |
| `f8q8` | 8 | CPU-only F8Q8 weights |

### NVFP4

Load pretrained NVFP4 safetensors checkpoints directly. NVFP4 stores two E2M1 values per byte,
with an E4M3 scale per 16 weights and a separate FP32 global scale.

| Checkpoint format | Supported schemes |
|---|---|
| NVIDIA ModelOpt | `NVFP4` (W4A4), `W4A16_NVFP4`, and `MIXED_PRECISION` combining supported FP8/NVFP4 schemes and unquantized layers |
| compressed-tensors `nvfp4-pack-quantized` | Symmetric `tensor_group` weights with `group_size: 16`; W4A16 or calibrated W4A4 with `dynamic: "local"` input activations |

W4A16 preserves BF16/F16 activations. W4A4 quantizes activation blocks to E2M1 using the
checkpoint's calibrated global scale. The loader preserves this choice, including mixed checkpoints,
and reads older ModelOpt metadata from `hf_quant_config.json`. ModelOpt uses `weight_scale_2` and
`input_scale`; compressed-tensors uses reciprocal `weight_global_scale` and `input_global_scale`.
These conventions are normalized during loading.

On Apple GPUs, a binary built with `metal` runs both schemes from the packed weights, dense and MoE, in F32, BF16 or
F16. Apple GPUs have no 4-bit float arithmetic, so W4A4 rounds its activations to E2M1 as calibrated but multiplies them
in F32: it matches the checkpoint's scheme and is no faster than W4A16.

On CUDA, the kernels described below require an NVIDIA Blackwell GPU, CUDA 13.3 or newer, a compatible `tileiras`,
and a binary built with `cuda,cutile`. Use BF16 or F16 model dtype. With CUDA 13.3 selected in the
build and runtime environment, load [NVIDIA's Qwen3-14B-NVFP4 checkpoint](https://huggingface.co/nvidia/Qwen3-14B-NVFP4):

```bash
cargo install --path crates/inference-cli --features cuda,cutile
inference run -m nvidia/Qwen3-14B-NVFP4 --dtype bf16
```

The model config selects NVFP4 automatically; omit `--quant` and `--isq`. See
[cuTile setup](/developer/moe-backends/) for toolkit selection and installation.

The Rust API and Python source builds also expose the `cutile` feature. Run the Rust example with:

```bash
cargo run --release -p inference-examples --example nvfp4 --features cuda,cutile
```

For the [Python SDK](/developer/from-source/#python-sdk), build the library with
`cargo build --release -p inference-ffi --features cuda,cutile`.

Dense and MoE projections are supported. Experts within each projection must share a quantization
scheme, and input-dimension shards must align to 16 weights. NVFP4 creation through ISQ and NVFP4 UQFF
serialization are not supported. A GGUF file's NVFP4 tensors load through the GGUF kernels instead, on any CUDA
GPU, on Vulkan and Metal, and on the CPU (see [GGUF support](/reference/gguf-support/)).

The CUDA backend uses a dedicated matrix-vector kernel for small decode batches. Larger dense
batches use tiled matrix multiplication; W4A4 activations are quantized once and reused across
output tiles. Packed checkpoint tensors are made contiguous during loading. Kernel compilation is
warmed before CUDA graph capture.

On SM 12.1 with CUDA 13.3, eligible large dense W4A4 projections use CUTLASS with BF16 or F16
outputs. Weight scales are prepared during loading, and activation scales are converted for each
native matrix multiplication. Eligible decode batches use a weight-first tile when packed weights
and block scales fill at least the GPU L2 cache. Selection depends on hardware and matrix
dimensions; output rounding still happens before bias addition.

Compatible projections can share packed weights and quantized activations through the common
projection loader. W4A4 projections share an activation buffer only when their normalized calibrated
input scales match exactly. Each output row retains its own weight scale. These optimizations apply
to supported ModelOpt and compressed-tensors checkpoints without model-specific configuration.

Compatible gated feed-forward projections fuse activation, multiplication, and NVFP4 quantization
for both packed and separate gate/up outputs. SiLU, ReLU, and sigmoid preserve the activation and
product rounding of the unfused path; other activations use the existing path.

To measure decode, prefill, and expert projections on your GPU:

```bash
cargo run --release -p inference-quant --features cuda,cutile --example nvfp4_bench -- --graph
```

The benchmark checks its outputs and emits JSON with median GPU and host latency. Use
`--suite decode`, `--suite dense`, or `--suite moe` to select cases, `--f16` for FP16, and
`--w4a16` to preserve activations. Repeated projections can benefit from the GPU cache; measure
full-model generation separately when comparing inference throughput.

### MXFP4

4-bit microscaling format for CUDA and Metal. CPU is not supported; CUDA kernel availability
depends on the build and GPU.

| Type | Bits |
|---|---|
| `mxfp4` | 4 |

### HQQ

Half-quadratic quantization.

| Type | Bits |
|---|---|
| `hqq4` | 4 |
| `hqq8` | 8 |

### FV510

Sub-2-bit tail-biting trellis quantization (`v51_hyb_l16_tb` tiles of 576 weights with
`R = diag(s) (Q^T kron H)` incoherence rotation and a self-contained 1024x4 Gaussian codebook),
stored natively in UQFF. Supports 2D dense linears and 3D stacked MoE experts with per-expert
variable rates from 1.0 to 2.0 bpw (default 1.5 bpw, rate 6).

| Type | Bits |
|---|---|
| `fv510` | 1.0-2.0 (default 1.5) |

## GPTQ and AWQ

Not ISQ types, pre-quantized formats. Load directly when a Hugging Face model is available as GPTQ or AWQ:

```bash
inference run --format plain -m <gptq-or-awq-repo>
```

inference.rs detects the quantization from the model's config. No `--quant` or `--isq` required.

GPTQ loads at 2, 3, 4 and 8 bits, AWQ at 4. CUDA runs AWQ and symmetric 4-bit GPTQ, act-order (shuffled `g_idx`)
included, on Marlin's kernels where the groups are 64, 128 or all inputs (`group_size` -1). Everything else loads the same
way on every device: up to 4 bits in group order as Q4_1 blocks, symmetric 8-bit weights in group order as Q8_0 blocks,
and act-order weights or 8 bits with zero points dense in the model's dtype.

See the [quantization guide](/guides/quantization/quantize-a-model/) for format selection.

## EXL3

ExLlamaV3's trellis quants (`quant_method: exl3`, any bitrate including half-integer ones, and each of its 3INST,
mcg and mul1 codebooks) load like GPTQ and AWQ: from the model's config, with no `--quant` or `--isq`.

```bash
inference run -m <exl3-model-dir>
```

On CUDA the weights stay as their trellises, dense layers and MoE experts alike, and run through exllamav3's own
kernels, so a model takes its quantized size in memory. Tensors on the mul1 codebook multiply single tokens with int8
activations, as exllamav3 does by default; `EXL3_INT8_GEMV=0` keeps them f16. Kernel shapes are timed on first use
and cached in `~/.cache/inference-rs/exl3_autotune_v1.bin`.

Elsewhere the weights are reconstructed into dense layers as they load, so a model takes its unquantized size in
memory. Add `--isq` to quantize the reconstructed layers again.

`inference quantize exl3` writes one (CUDA), in exllamav3's layout, which both engines load:

```bash
inference quantize exl3 -m <full-precision model> --calibration-file <text> -o <out dir> --bits 4 [--codebook mul1]
```

It goes a layer at a time as exllamav3's converter does: each layer's input Hessians come from the calibration
text run through the model with every layer before it already replaced by its encoding, so each encoding
compensates the error the earlier ones leave. Bits are 1 to 8, or 1.5, 2.5 and 3.5 on mul1; the output head takes
`--head-bits` (6 by default), its Hessian over every calibration row. A tensor whose sides are not multiples of 128
is zero-padded to them, as exllamav3 stores one. MoE experts are encoded each against the rows its router sent it;
routers stay in full precision. A tied model's head is written as its own `lm_head`, which loads in place of the
embedding.

The model loads on the host in bf16 and streams through the GPU: the calibration text's hidden states stay in host
memory, and each layer is built on the GPU from the checkpoint, its Hessians collected over those states, encoded,
run over the states once more and dropped. A model may be far larger than the GPU, which holds only one layer in
full precision and its Hessians; host memory holds the model and the states (hidden size x calibration tokens in
bf16). A linear whose encoding runs out of GPU memory (a large vocabulary's head, or a batch of experts) is retried:
a batch of experts in halves, and a linear alone with its full-size working tensors in host memory, moved to the GPU
a chunk of columns at a time. An encode holds at most about three input-width-squared f32 matrices on the GPU (the
Hessian waits in host memory while LDLQ runs), so a 70B-class down_proj (28672 inputs) takes about 9 GiB. Models
outside the shared decoder stack don't stream: `--resident` loads one on the GPU instead, where each
layer costs a calibration pass through the model up to it.

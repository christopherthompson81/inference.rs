# CPU K-quant activations investigation (#1751)

The CPU rounds the activations of K-quant matmuls to Q8_K, one int8 scale per 256 values, as ggml does. The Vulkan and
CUDA kernels take one per 32.

## Run 1 - 2026-12-26

Question: why does a Q4_K_M model diverge more on the CPU than on Vulkan, and which of them is right?

Command: `inference quantize kld --resident --dtype f32` on Qwen3-0.6B Q4_K_M, against a base its f32 safetensors wrote
on the CPU (WikiText-2 test, 20 chunks of 512, 5,100 positions). Ryzen 7840U (AVX-512 VNNI) and its Radeon 780M. The
truth is the same GGUF with every tensor dequantized to F32, which no quantized kernel touches.

```
                                KLD       same top   time
truth, CPU                      0.063082  87.04 %    76 s
truth, Vulkan                   0.063092  87.04 %    19 s
CPU, INFERENCE_CPU_EXACT=1      0.06308   87.04 %    82 s
Vulkan, matrix cores            0.06426   86.80 %    14 s
Vulkan, int8 (780M default)     0.06467   86.88 %    15 s
CPU, default                    0.07082   85.80 %    30 s
```

Finding: the CPU's activation rounding costs 0.0077 +- 0.0005 a chunk, 12 % of the KLD, worse in all 20 chunks. Vulkan's
costs 0.0012 to 0.0016. Unquantized, the CPU and Vulkan agree (KLD 0.000002 against the base), so attention, the norms
and the f16 KV cache are not part of it.

A first exact path scored 0.0678: it missed the fused kernel that q/k/v and gate/up take on AVX-512
(`gemv_fused_shared_lhs`), which quantizes activations itself.

Implication: check GPU backends against `INFERENCE_CPU_EXACT=1` or a dequantized file, not the default CPU path. A scale
per 32 values for the K-quant kernels, as #655 gave Q8_0, should recover most of the 0.0077.

# llama.cpp's F8_E4M3 tensors (GGUF type 43)

One E4M3 byte per weight, with a separate F32 `<weight>.scale` that multiplies it: one value for a matrix or one per output
row, and for an expert stack one value, one per expert, or one per output row of each expert. The engine already runs FP8
from safetensors, so the type should map onto those layers.

## Run 1 - 2026-12-24 15:45

**Command**: `scripts/published_tiny_reference.py <llama.cpp> <build> --only qwen3_moe_fp8`, then `qwen3_moe_modelopt_fp8`.

**Question**: which FP8 checkpoints does llama.cpp's converter keep as F8_E4M3, and with what scales?

**Finding**:

- It keeps the bytes only with `--outtype auto`, and only for scales per tensor or per output row. Block scales (DeepSeek
  V4's 128x128 ones) are dequantized.
- compressed-tensors' layout, a scale per output row: attention stays F8, but Qwen3-MoE's 54 expert matrices are
  dequantized to BF16 with a warning. ModelOpt's, a scale per tensor: the experts stay F8 with one scale each.
- A first attempt found no seed with clear routes in 1144: a softmaxed router over a small gate leaves nearly equal
  experts. A gate three times as wide and a margin of 0.001 give one at once.
- llama.cpp is within 6.4e-06 and 5.1e-06 of Transformers over the same values, with the same tokens.

**Implication**: two fixtures cover scales per row, per tensor and per expert. Only our own writer makes scales per row of
each expert, which llama.cpp's loader takes.

## Run 2 - 2026-12-24 15:55

**Command**: `cargo nextest run -p inference --features cuda --test integration -E 'test(/^published_tiny::fp8_gguf/)'`.

**Question**: do both files answer as the reference, and does a UQFF written from one?

**Finding**, largest difference of any logit, the same paged and not:

| Device, activations | per row | per tensor and expert |
|---|---|---|
| CPU, F32 | 4.4e-06 | 3.9e-06 |
| CUDA, F32 | 7.2e-03 | 7.2e-03 |
| CUDA, BF16 | 8.6e-02 | 8.6e-02 |

The same files with their F8 tensors multiplied out to F32 give the same three numbers, so what is left is the rounding of
16-bit activations and not of the type. The UQFF (Q8_0) reloads with a difference of 0 on both devices. With the scales
read as ones, the test fails at its first case, off by 4.4.

The safetensors checkpoints behind both files do not load: "Checkpoint FP8 experts ... require blockwise weight scales".
That is older than this work and left as it is, so the test loads the GGUFs only.

## Run 3 - 2026-12-24 15:58

**Command**: the Qwen3-MoE file in F32, requantized with `(attn_[qkv]|attn_output|_exps)\.weight$=f8_e4m3`, then read by
llama.cpp, the engine and Transformers.

**Question**: does llama.cpp read what `inference quantize gguf` writes, with its scales per row of each expert?

**Finding**: llama.cpp's logits are bit for bit those it gives for the same values in F32. The engine is 6.3e-03 from
llama.cpp and so is Transformers in F32: llama.cpp rounds the activations that meet the file's BF16 tensors to BF16 (it is
0.024 from the reference on the unmodified file for the same reason). A first comparison was off by 4.7 because
llama.cpp's helper prints one more row than the fixtures keep.

**Implication**: the writer's layout is right.

## Run 4 - 2026-12-24 17:20

**Command**: `cargo nextest run -p inference --features cuda --test integration -E 'test(/published_tiny::fp8/)'`, which
now loads the safetensors beside the GGUFs made from them.

**Question**: does a safetensors mixture of experts with an FP8 scale per row (compressed-tensors) or per tensor
(ModelOpt) load, and answer as its GGUF does?

**Finding**: it was refused ("require blockwise weight scales"); it now builds the GGUF path's layer, and gives the
numbers of Run 2's table to every digit, paged or not. Its UQFF then failed to reload ("missing FP8 weight scale at
prefix model.embed_tokens"): under these configs the embedding table was read as a packed weight even where it is stored
plain. It is now read plain unless it holds codes, and the reload is off by 0 on both devices. Each fix undone fails the
test with the message above.

**Implication**: the usual FP8 releases load from both file formats through one layer.

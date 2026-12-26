# GPTQ feedback over more GGUF types, sources and devices

`quantize gguf --hessians` (history in `quant_allocation_investigation.md`, Runs 7-25) fed errors forward for ggml's
block types, IQ4_NL / IQ4_XS and IQ4_KS / IQ4_KSS / IQ3_KS, from a float GGUF, on CUDA only, and ran GPTAQ an expert at
a time. Questions here: which further types gain from the feedback, and what a CPU pass costs.

## Run 1 - 2026-12-25 20:03

Hessians and base for a dense 0.6B text model (BF16 safetensors, tied head), all later runs' inputs: 400 KB of a varied
calibration text, and 40 chunks of 512 tokens of wiki.test.raw, held out from the calibration.

```
quantize hessians -m <checkpoint> --calibration-file cal.txt -o hess                                      5.5 s
quantize kld -m <checkpoint> --kld-base base.kld --text wiki.test.raw --ctx 512 --chunks 40                6.0 s
```

Finding on the way: the checkpoint stores `lm_head.weight` though its config ties it, the converted GGUF carries it as
`output.weight` (as llama.cpp's converter writes it), and loading that GGUF with the checkpoint as `--tok-model-id` is
refused ("config has `tie_word_embeddings=true`, but GGUF `output.weight` is present"). Scored without
`--tok-model-id`. Not part of this work.

## Run 2 - 2026-12-25 20:21

What does a CPU pass cost? `quantize gguf --checkpoint <dir> --hessians hess --tensor-type
'blk\..*(attn_(q|k|v|output)|ffn_(gate|up|down))\.weight$=<type>' [--cpu] [--hessian-weights-only]`, 196 matrices with
inputs of 1024 to 3072 columns, development build, 8 cores; the CUDA times from Run 3.

```
        weights only, CPU   feedback, CPU   feedback, CUDA   KLD CPU / CUDA
IQ4_K   17.1 s              45.2 s          5.1 s            0.04075 / 0.04100
Q4_K    8.6 s               36.0 s          4.8 s            0.05550 / 0.05539
```

The feedback adds ~28 s to 196 matrices, whatever the type: usable for small dense models. The factorization grows with
the cube of the inputs' width and an expert stack has one for each expert, so a large model wants the GPU. The bytes of the two passes differ (the carried
errors round differently), their encoders' do not (tested for every type on the same carried values). No Vulkan pass:
it would need the factorization there, so a Vulkan plan takes the CPU's.

## Run 3 - 2026-12-25 20:23

Which types gain? Every type whose blocks carry their own scale, and the row-scaled ones, on the same matrices (the rest
BF16), the Hessians' diagonals as an imatrix against the full feedback (damping 0.1), KLD to the full-precision model.

```
type       weights only   feedback   change   time, feedback
IQ1_S      8.702          6.138      -29%     6.5 s
IQ2_XXS    3.420          1.864      -45%     10.4 s
IQ2_XS     1.997          1.272      -36%     14.1 s
IQ2_S      1.870          0.953      -49%     6.8 s
IQ2_KS     2.320          1.204      -48%     53.0 s (CPU encoder)
IQ2_K      1.549          0.874      -44%     7.2 s
IQ2_KL     0.868          0.513      -41%     23.1 s (CPU encoder)
IQ3_XXS    0.543          0.328      -40%     9.7 s
IQ3_S      0.326          0.228      -30%     10.7 s
IQ3_K      0.275          0.169      -38%     5.9 s
MXFP4      0.250          0.190      -24%     4.5 s
NVFP4      0.195          0.0940     -52%     4.2 s
IQ4_K      0.0574         0.0410     -29%     5.1 s
IQ5_KS     0.0231         0.0167     -28%     23.1 s (CPU encoder)
IQ5_K      0.0179         0.0133     -26%     7.0 s
IQ6_K      0.00604        0.00488    -19%     6.9 s
Q4_K       0.0806         0.0554     -31%     4.8 s (already covered, for reference)
```

No family loses, so none is left out. IQ1_S gains and stays unusable on a model this small; it (and IQ1_M, not scored)
came with the grid types at no extra code. IQ2_KS, IQ2_KL and IQ5_KS have no kernels that encode against a row scale
fixed first, so their blocks are encoded on the CPU between GPU carries: 3 to 10 times the others' time, worth kernels
(as IQ3_KS has) only if a large model is written in them. The trellis types do not
fall out of this: they are row-scaled with a search of their own over the whole row's scale, so each would need its row
quantizer split into a first pass and a fixed-scale encoder as IQ2_KS's was. They are refused where a Hessian covers
the tensor, as is every other quantized type without feedback, instead of silently quantizing without it.

## Run 4 - 2026-12-25 21:01

Does `--checkpoint <dir> --hessians` write what the float GGUF in between does? The 0.6B in IQ4_K on CUDA, straight
from its safetensors, and through a BF16 GGUF converted from them: `cmp` finds the two files identical. Tiny
checkpoints cover what this model has not (`hf_convert_tiny::hessians_bind_to_a_checkpoint_as_to_its_float_gguf`):
permuted Q/K rows, an expert stack with a Hessian for each expert, and a gated delta net whose output projection's
columns the converter reorders, where the Hessian must follow; leaving that order out fails the test.

Found by that test: a text-only checkpoint of a family whose names carry a multimodal root (`model.layers.` against
`model.language_model.layers.`) bound none of its Hessians, from a GGUF either. Both roots bind now.

An IQ4_KT rule over a tensor with a Hessian is refused before the output file is made.

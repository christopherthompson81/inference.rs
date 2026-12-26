# Prism's ternary types and the rest of ik_llama.cpp's

`PTQ1_0`, `PQ2_0`, the BitNet types, the `_R16` layouts and the other types ik_llama.cpp defines that this engine does not
read. The four low-bit types before them (Q1_0, Q2_0, TQ1_0, TQ2_0) are in `vulkan_low_bit_kernels_investigation.md`.

## Run 1 - 2026-12-25 15:03

**Question:** which of these types occur in files people have published?

**Command:** a script over Hugging Face's public search API and each GGUF's header (range requests of 4 MB), counting tensor
types; about 60 repositories found by the types' and families' names. References: llama.cpp `db5c038`, ik_llama.cpp
`e311981` (both of today).

**Finding:**

| type | id | published in |
| --- | --- | --- |
| `PTQ1_0` | 143 | Prism's Ternary-Bonsai 2 and 2.5 (2B to 27B, millions of downloads) and many finetunes; a drafter's embedding |
| `PQ2_0` | 142 | the same families, and the first Ternary-Bonsai (1.7B to 27B) |
| `I2_S` | 36 | microsoft/bitnet-b1.58-2B-4T, bitnet-embedding-0.6b, VibeVoice-ASR; tiiuae's Falcon3 and Falcon-E 1.58bit (`llama`) |
| `IQ2_BN`, `IQ2_BN_R4` | 135, 335 | one BitNet 2B repository, one file each |
| `IQ4_KS_R16` | 345 | an Inkling 2 Mini file (24 tensors beside 25 IQ4_KS) |
| `Q6_0` | 133 | one Qwen4 35B file: its per-layer embedding |
| `NVFP4_KS`, `F8_E4M3_KS`, `F8_E4M3_B128` | 168-170 | FP4/FP8 conversions of Qwen3, LFM2.5, Qwen3.8, Qwen4 and Inkling 2 (8.8 GB and up) |
| `IQ4_NT`, `IQ3_NT` | 171, 172 | one repository: Llama 3.1 8B (3.5 GB and up), Qwen3.8 27B, Inkling 2 Mini |
| Agention's six trellis types | 144-149 in the files | "Gyro" files of Qwen3.8-Flash-Next, Qwen4 35B, Inkling 2 (7.7 GB and up), millions of downloads |
| `IQ1_BN`, `IQ3_KS_R16`, `IQ5_KS_R16`, `Q8_0_R16`, `BF16_R16`, `PTQ1_0_R8`, `PQ2_0_R8`, `IQ1_S_R4`, `IQ1_M_R4` | | no file found |

Two traps in the ids. Agention's files store their types under 144 to 149, which are IQ4_KS, IQ2_KS, IQ4_KSS and three
activation types in ik_llama.cpp; the key `agention.trellis.state_bits` tells the two apart. And the files named `Q2_0` in
the first Ternary-Bonsai repositories have PQ2_0's size under Q2_0's id (42): blocks of 128 written by a fork before the id
was settled; the same repositories have a `PQ2_0` file and a `Q2_0_g64` one.

**Implies:** PTQ1_0 deserves kernels of its own (its scale spans 128 values, so it is no TQ1_0). PQ2_0's packing is Q2_0's with
one scale for two blocks: it converts without loss, 34 bytes to 36. An Agention file must not be read as IQ4_KS.

## Run 2 - 2026-12-25 15:33

**Question:** do PTQ1_0 and PQ2_0 encode, load and multiply right on every backend that builds here?

**Commands:** `make_goldens.py` (the references' own quantizers, compiled out of the two checkouts: 1024 values, thresholds
included) and `make_low_bit_goldens.py` (ik_llama.cpp's repack functions); then
`cargo nextest run -p inference-quant -p inference-tensor --features cuda --profile cuda` and
`cargo nextest run -p inference-vulkan -p inference-tensor -p inference-nn --features vulkan`.

**Finding:** the CUDA run passed whole (614 tests). The Vulkan run passed but for the two op matrix tests: they build a layer from
the bytes the encoder wrote, and PQ2_0 has no dequantizer, since a PQ2_0 tensor turns into Q2_0 while the archive reads
it. The helper that builds those layers now converts as the archive does.

Making the goldens turned up a fault in the encoders already there: llama.cpp divides by the f32 maximum and only then
rounds the scale to f16, while the TQ1_0 and TQ2_0 encoders here (CPU, CUDA and Vulkan) divided by the rounded scale. A
value just past half the maximum became 0 instead of 1. Two of the goldens' values sit there.

The CUDA instance adds a library of 715 KB (sm86, uncompressed; TQ1_0's is 703 KB, Q1_0's 674 KB).

**Implies:** no Vulkan or CPU shape is left out; the published file's logits come next.

## Run 3 - 2026-12-25 15:39

**Question:** do the published files give the reference's logits?

**Commands:** ik_llama.cpp's `llama-perplexity --kl-divergence-base` (CPU, wikitext-2, chunks of 512) on Ternary-Bonsai-2-2B,
then `inference quantize kld --resident --device {cuda:0,vulkan:0,cpu}`; and a script comparing the dequantized values of the
repository's Q2_0, PQ2_0 and PTQ1_0 files.

**Finding:** the three files hold the same values, bit for bit (151 of 151 tensors). But every one of them scores as noise here: mean KLD
11.9, perplexity 1.6 million against 20.8, and the PTQ1_0 file scores exactly as the Q2_0 file does, which loaded before
this work. The type is not at fault: the second generation's files list `prism.hadamard.*` keys. Their weights are stored
rotated, and each matmul's input must be multiplied by signs and a Walsh-Hadamard matrix of 512 first (the embedding's
output by the inverse). Headers read: Ternary-Bonsai-2 2B, 4B, 27B and 2.5 27B have the keys, the first Ternary-Bonsai
(1.7B, 27B) does not.

**Implies:** the rotation is a feature of the models, not of the types, and is not built here. Such a file loaded without a
word and answered noise; it is now refused with the key's name. The logits are checked on the first generation instead.

## Run 4 - 2026-12-25 15:42

**Question:** would a GPU encoder for Q1_0 and Q2_0 pay?

**Command:** `inference quantize gguf` on a 2.0 GB BF16 file (page cache warm), its blocks' matrices to each type, twice.

**Finding:** seconds for the whole command: Q1_0 on the CPU 3.5 and 3.3, Q2_0 on the CPU 3.0 and 3.2, TQ2_0 on the CPU 3.6 and 3.0,
TQ2_0 on CUDA 4.6 and 3.9.

**Implies:** no. These encoders are one pass without a search; the GPU's start costs more than they do. Nothing calls Vulkan's
encoders of these types but their tests.

## Run 5 - 2026-12-25 15:58

**Question:** do PQ2_0 and PTQ1_0 give the reference's logits on a model without the rotation?

**Commands:** Ternary-Bonsai-1.7B, the published PQ2_0 file and a PTQ1_0 one whose codes a script repacked from it without loss;
ik_llama.cpp's `llama-perplexity --kl-divergence-base` on the CPU, then `inference quantize kld` against that. Our side needs
`--tok-model-id` here, since the files state a YaRN scaling that Qwen3's config synthesis refuses.

**Finding:** the first scores were a mean KLD of 0.024 (8 chunks, CUDA, Vulkan and CPU within 0.0005 of each other, PTQ1_0 the same as
PQ2_0). That is 50 times our int8 activations' own noise, so something else differed. The files ask for YaRN with a factor
of 4; the Qwen3 model here has no YaRN at all and drops the config's `rope_scaling` without a word (removing it from the config
changes no digit). With the factor and the type patched out of both files, 4 chunks, against ik_llama.cpp's PTQ1_0:

| file | CUDA | Vulkan | CPU |
|---|---|---|---|
| PTQ1_0 | 0.00051 | 0.00023 | 0.00017 |
| PQ2_0 | 0.00051 | 0.00023 | 0.00017 |

Perplexity 16.4095 against 16.4070. The earlier 0.024 is the missing YaRN and nothing of the types.

Vulkan's PQ2_0 expert stacks convert BF16 and F16 activations once more than Q2_0's: the fused Vulkan loader copies stacks out
of the file's mapping, and a converted tensor has none, as with every CPU-repacked file. The int8 kernels are the same. Recorded
in the op matrix's gap lists.

**Break probes:** a flipped bit in the PQ2_0 conversion, and the f16-rounded maximum in the encoders, each fail their tests. A
wrong power of three in the Vulkan unpacking passes inference-vulkan's tests, which compare a kernel with the embedding shader
over the same unpacking, and inference-tensor's, which compare two kernels; inference-nn's
`vulkan_gguf_block_weights_match_their_dequantized_rows` covers it, and fails with the wrong
power.

**Implies:** the two types are done. YaRN for Qwen3 is a separate fault.

## Run 6 - 2026-12-25 16:12

**Question:** can the BitNet types run on the ternary kernels that exist, and do the published files give the reference's logits?

**Commands:** `make_bitnet_goldens.py` (ik_llama.cpp's encoders and decoders), the archive and repack tests; then
`inference quantize kld --resident` on microsoft/bitnet-b1.58-2B-4T-gguf (I2_S) and ik_llama.cpp-made IQ2_BN and IQ2_BN_R4 files of
the same model, against ik_llama.cpp's CPU logits of the IQ2_BN file (8 chunks of 512).

**Finding:** all three types hold codes for -1, 0 and 1, so Q2_0 takes them while they load: 2.25 bits a value instead of 2 (TQ2_0
would be 2.06, but needs rows of 256). Their scale is an f32 for the whole tensor (I2_S) or a row (IQ2_BN), and Q2_0 has an
f16: none of the published scales survives that rounding. The blocks take the rounded scale and the layer multiplies its
output by what is left of it (about 1), so nothing is lost. In the published IQ2_BN files every row of a tensor has the same
scale, but for rows of zeros; were they to differ, they would stay rounded (at most 1 part in 2048).

| file | CUDA | Vulkan | CPU |
|---|---|---|---|
| IQ2_BN | 0.00061 | 0.00021 | |
| IQ2_BN_R4 | 0.00061 | | |
| I2_S | 0.00271 | 0.00229 | 0.00215 |

Same top token 98.0% (CUDA) and 99.0% (Vulkan) on IQ2_BN. The I2_S file's 210 ternary tensors equal the IQ2_BN file's exactly (a script over both
files); it differs in its embedding, F16 against IQ4_NL, and in a head tied to that instead of a Q6_K one, which is the
rest of its KLD. The October ik_llama.cpp crashes on the I2_S file, so it has no base of its own.

Two things besides the types kept the files from loading: their architectures, `bitnet-b1.58` and `bitnet-25`, and the
missing `tokenizer.ggml.pre`. The tokenizer is Llama 3's, which these two architectures now default to.

**Implies:** no new kernels. IQ1_BN, which no published file uses, came with it: the same conversion with base-3 digits.

## Run 7 - 2026-12-25 16:14

**Question:** which of the other repacked layouts, and `Q6_0`, can be unpacked while loading?

**Commands:** `make_low_bit_goldens.py` and `make_converted_goldens.py` (ik_llama.cpp's `repack_*` and `dequantize_row_*`), then
`nextest -p inference-quant -p inference-gguf -E 'test(/repack|converted|pq2_0|archive|convert|weight_source/)'`: 105 passed.

**Finding:** `BF16_R16`, `IQ4_KS_R16` and `IQ5_KS_R16` only reorder their base type's blocks, and go back to them byte for byte;
`Q6_0_R4` likewise, and `Q6_0` (f16 scale, 6-bit integers) is a Q8_0 with smaller integers, exact.

The one published `IQ4_KS_R16` file has it on 24 expert stacks with rows of 1152 values: whole blocks of 32, but not of the 256
that IQ4_KS has, so its base type cannot hold them. Those rows are read as Q8_0, whose blocks are of 32 too: the table's values are
integers that fit, and a block's scale is rounded to f16 (1 part in 2048). That costs twice the bytes; a kernel for
tails of IQ4_KS would not be worth it for 24 tensors of one file. The file itself (14.5 GB) was not run.

Left, refused by name: `IQ3_KS_R16` keeps an f32 row scale where `IQ3_KS` has an f16 one and has a quantizer of its own, `Q8_0_R16` is
made at run time only, `IQ1_S_R4` and `IQ1_M_R4` are quantizations of their own. No published file has any of the four.

## Run 8 - 2026-12-25 16:27

**Question:** what can be done for the types with a published file that are left: `F8_E4M3_KS`, `F8_E4M3_B128`, `NVFP4_KS` and Agention's trellis
types?

**Commands:** `make_scaled_goldens.py` (ik_llama.cpp's `*_to_fp32_row` and `dequantize_row_nvfp4_ks`), then the
`rows_with_stored_scales_match_the_reference` tests on the CPU, CUDA and Vulkan.

**Finding:** all three put f32 scales between codes whose kernels exist. Taken apart while loading, the FP8 ones are what the FP8
layers already run (a scale a row, or a grid of 1 x 128), matrices and expert stacks alike. `NVFP4_KS` is NVFP4 with an
f32 scale a row: the layer multiplies its output by it, in F32, since the blocks' values run to 2688 before the scale and F16 sums would
overflow. The first comparison failed in the last bit only: the reference multiplies the two scales in another order.

These three keep their own type id in the archive, unlike the types that convert: a reader that takes the blocks alone would lose the scales, so
one that does not know them refuses them by name.

Expert stacks of `NVFP4_KS` are refused by name: the fused expert kernels take one scale an expert, not one a row, and
dequantizing an expert at a time would be far too slow. So of the published files the Qwen3.8 27B one should load, and the Inkling 2 Mini and
Flash-Next ones cannot. None of the published files with these types is under 8.8 GB; none was run.

Agention's files store trellis types under the ids of `IQ4_KS`, `IQ2_KS`, `IQ4_KSS` and three CPU types, told apart by
`agention.trellis.state_bits` alone. They were read as the wrong type; now they are refused as `TQ2_T`, `TQK6`, and so on.
`IQ4_NT` and `IQ3_NT` have one published repository (Run 1) and quantizers and tables of their own; they are refused by name
until more files use them.

Whole-crate runs after it: 619 passed (inference-quant and inference-tensor, CUDA) and 1260 passed (inference-gguf, inference-quant and inference-nn,
Vulkan). Each of these made its test fail: dropping I2_S's residual scale, the row scales of a layer's output, the table bit of
IQ4_KS_R16, and one of the trellis ids.

## Run 9 - 2026-12-25 16:46

**Question:** can the first Ternary-Bonsai `*-Q2_0.gguf` files, PQ2_0 blocks under the id of Q2_0, be told from real Q2_0 files?

**Commands:** the tensor offsets of 20 published files (range requests); four tensors of the 1.7B file against its PQ2_0 sibling; the
`pq2_0_blocks_under_the_id_of_q2_0_load_as_themselves` test; `quantize kld` on that file.

**Finding:** yes. A tensor of either type fills the space up to the next one, and the sizes differ by 36 to 34. In the 1.7B, 4B, 8B and
27B files (and a copy of the 8B) every type-42 tensor has PQ2_0's size; in the `_g64` files and in 2B and 9B of Ternary-Bonsai 2 every one has Q2_0's.
The bytes of the four tensors are those of the PQ2_0 file. Loaded (at 18:22), the file scores 0.00058 on CUDA, digit for digit as its sibling.

The rule asks every type-42 tensor to fit PQ2_0 and at least one not to fit Q2_0 (padding hides the difference in tensors of a few hundred
values). A file with both sizes fails the offset check that was there before, as these files did until now.

## Run 10 - 2026-12-25 16:47

**Question:** does anything tell 1bitLLM's BitNet models (SiLU) from Microsoft's (squared ReLU) under architecture `bitnet`?

**Command:** the metadata of the GGUFs that a search for `bitnet` finds, the three original configs, and the converters.

**Finding:** configs do (`hidden_act`), and were read already. Of eight `bitnet` files one says so: a 2B-4T conversion with
`bitnet.hidden_activation = relu2`. That key is now read. The others name no activation; llama.cpp runs them all
with SiLU, wrong for Microsoft's, and this engine with squared ReLU, wrong for 1bitLLM's. Layer counts and vocabularies would tell the known
models apart, but that is guessing by model, so it is left.

**Implies:** 1bitLLM's models need their original config beside the GGUF (`--tok-model-id`).

## Run 11 - 2026-12-25 18:02

**Question:** do the files with Hadamard-rotated weights give the reference's logits once their layers rotate the activations?

**Commands:** the metadata of the published Ternary-Bonsai 2 and 2.5 files (range requests); the `hadamard_tiny` and
`gguf::hadamard` tests; `inference quantize kld --resident` on Ternary-Bonsai-2-2B against ik_llama.cpp's CPU logits (4
chunks of 512, 1020 positions; its log says `PrismML Hadamard enabled: 150 rotated weights`).

**Finding:** the files come in three shapes: 2B with blocks of 512 and a tied head, 9B with 4096 and 27B with 1024, both of these
with `gdn_v_grouped` (the input of `ssm_out` is regrouped by key head before the signs). A tied table is folded once and read
two ways: a matmul rotates its activations, a lookup unfolds the rows it takes. One wrapper around the loaded layer does both.

| Ternary-Bonsai-2-2B | CUDA | Vulkan | CPU |
|---|---|---|---|
| PTQ1_0, mean KLD | 0.00048 | 0.00021 | 0.00011 |
| PQ2_0, Q2_0 | 0.00048 | | |

Perplexity 20.82 against 20.79. These are the figures of the unrotated 1.7B in Run 5, so the rotation adds nothing.

A tiny Qwen3.5 GGUF with rotated weights against the same weights stored plainly, largest difference of any logit: 2.3e-4 in F32
(3.7e-6 on Vulkan) and 0.038 in Q8_0, where the two weights' activations round to 8 bits differently; tied and untied alike.

**Break probes, all caught:** no rotation of the activations, a rotation in place of the unfolding for lookups, no regrouping of the value
heads, a dense load that keeps the folded weight (these four by the tiny model, on every backend), and the regrouping
in the wrong direction (by the unit test; the tiny model has 2 by 2 heads and cannot see it).

Ternary-Bonsai-2-9B PTQ1_0, for the shapes the 2B lacks (blocks of 4096, 32 value heads to 16 key heads; 2 chunks, 510 positions): 0.00051
on CUDA, 0.00022 on Vulkan, 0.00011 on the CPU, perplexity 14.75 against 14.73. The 27B files, over the size limit for these runs, were
not run; the unit test covers three value heads to a key head.

**Implies:** the layer is right. What it costs is the next question.

## Run 12 - 2026-12-25 18:08

**Question:** does Qwen3 with YaRN follow the references, and do they agree with each other?

**Commands:** `inference quantize kld --resident` on Ternary-Bonsai-1.7B PQ2_0 (YaRN, factor 4, 8192 original positions), its RoPE read from
the file, against ik_llama.cpp and llama.cpp; a script comparing the two references.

| reference | CUDA | Vulkan | CPU |
|---|---|---|---|
| ik_llama.cpp (8 chunks) | 0.00058 | | |
| llama.cpp (4 chunks) | 0.00055 | 0.00028 | 0.00021 |

**Finding:** both, where Run 5 had 0.024 without YaRN. The two references had looked 0.050 apart to a script of mine, which cannot be if
this engine is within 0.0006 of each. The script was wrong: llama-perplexity stores every token more than 16 nats
below the top as if it were at 16 (ik_llama.cpp's build keeps 24), and the script took that floor for probability. Leaving those
tokens out, as both programs' own scoring and `quantize kld` do, they are 0.00026 apart.

The same silence was in other models. Now read through the shared `RopeParameters`: Qwen2, Qwen2-MoE, Qwen3, Qwen3-MoE, dots.llm1,
StarCoder2, Seed-OSS, ERNIE 4.5, Mixtral, Gemma and Gemma 2, from a config and from a GGUF. Kinds it does not know are an error,
which the first draft extended to `dynamic`: `gguf_sweep_tiny` then refused InternVL, whose published Qwen2 text configs name it. It acts only past
the trained length, so it now reads as no scaling, as InternLM and Qwen here already had it.
RND1 writes `"rope_scaling": false`, which the same draft could not read.
Still dropped without a word: Qwen, Qwen3-Next, LLaDA, LLaDA-MoE, Chameleon, PLaMo, Maple, DeepSeek-OCR, Phi-2, BitNet, OLMo 1 and
OLMoE, Muse Spark; Mistral reads the nested `rope_parameters` only, and GLM-4 and MiniMax only the theta and
the partial factor in theirs.

## Run 13 - 2026-12-25 18:11

**Question:** how much of a token is the rotation?

**Command:** `inference bench` on Ternary-Bonsai-2-2B PTQ1_0, 1024 prompt tokens, 128 decoded, CUDA (3090), alternating
between builds; the first build skips the rotation of matmuls and so answers noise at the same shapes.

| | time to first token | a decoded token |
|---|---|---|
| no rotation | 84 ms | 4.85 ms |
| two small matmuls a block (the Kronecker factors) | 161 ms | 8.13 ms |
| one matmul with the whole matrix | 147 ms | 7.53 ms |

**Finding:** the rotation is 35 to 40 % of a decoded token, though its arithmetic is next to nothing: about 150 rotations of five
to nine small ops each. One matmul in place of two and their transposes gains 8 %, so GPUs take the whole matrix up to
blocks of 1024 (4 MiB); at 4096 it would be 64 MiB read for every rotation. The CPU keeps the factors. No time for the CPU: the
unoptimized build did not finish within 200 s.

**Implies:** a fused kernel (signs and butterflies in one pass, or inside the matvec) could win back up to a third of the token. Not
started; it is a decision for later.

The 2B scored again with the whole matrix: 0.00047, 0.00022 and 0.00011.

## Run 14 - 2026-12-25 20:48

**Question:** does a fused kernel compute the same rotation as the tensor ops?

**Command:** `cargo nextest run -p inference-quant ... -E 'test(/gguf::hadamard/)'`, comparing the kernel with the CPU's Kronecker
factors for blocks of 8, 16, 512, 1024 and 4096, with and without signs and grouped value heads, in F32, F16 and BF16,
both ways.

**Finding:** yes, on CUDA and on Vulkan. With one butterfly's minus turned into a plus, both tests fail at the first block size.
The kernel regroups, applies the signs and runs radix-8 butterflies in shared memory, a workgroup of 256 threads (128 on
Vulkan) a block. The Vulkan port was one shader and one recorder function.

## Run 15 - 2026-12-25 20:59

**Question:** what is it worth, and does the KLD hold?

**Command:** `inference bench` as in Run 13 (2-2B PTQ1_0, 1024 prompt tokens, 128 decoded, 3090, dev build), one binary with a
local switch between the ops and the kernel, alternating, three rounds on CUDA and two on Vulkan.

| | time to first token | a decoded token |
|---|---|---|
| CUDA, tensor ops | 97.9, 98.1, 98.2 ms | 4.71, 4.71, 4.70 ms |
| CUDA, fused | 60.1, 60.8, 60.5 ms | 3.26, 3.28, 3.28 ms |
| Vulkan, tensor ops | 96.1, 96.5 ms | 5.52, 5.60 ms |
| Vulkan, fused | 81.7, 82.7 ms | 4.10, 4.21 ms |

KLD against the same logits as before: 2-2B 0.00048 in BF16 on CUDA (0.00047 with the whole matrix, 0.00048 with the factors)
and 0.00021 in F32 on Vulkan (0.00022); 2-9B, with blocks of 4096 and grouped value heads, 0.00047 on CUDA (0.00051).

**Finding:** 30% off a decoded token and 38% off the prompt on CUDA, 25% and 15% on Vulkan. The ops themselves
measure faster than in Run 13 (4.71 against 7.53 ms), so the numbers of the two runs do not compare; why was not looked into. The kernel
runs inside the captured decode graph.

**Implies:** both backends use the kernel for blocks up to 4096; the CPU, Metal and wider blocks keep the ops.

## Run 16 - 2026-12-25 22:45

**Question:** can expert stacks of `NVFP4_KS` run through the expert kernels with a scale a row, without new kernel variants?

**Command:** `cargo nextest run -p inference-quant -p inference-nn --features cuda --profile cuda -E '...'` over the expert,
scale and offload tests, and the sizes of the kernel libraries before and after.

**Finding:** yes. The kernels already took a scale an expert; they now take a flag that says the scales are one a row of each
expert (`[experts, rows]`). The expert matvecs, the grouped GLU quantize and the weighted reduce read it. The down projection's scales
reach the grouped path through the reduce, so a stack with scales no longer falls back to gathering its experts. All 47
kernel libraries together grew by 12,840 bytes (51,006,816 to 51,019,656); most of them by 8. Stacks written to a GGUF, 6 experts
with a different scale in each row, match dense experts of the same values within 2 % (int8 activations) for 1, 5 and 80 tokens: on the CPU, on
CUDA resident and with 3 of 6 experts cached, and as one `ffn_gate_up_exps` stack.

A fault found on the way: a stack with one scale for the whole tensor (llama.cpp's NVFP4 `.scale`) ran without that scale on the CUDA
and CPU expert kernels, which only looked for a scale an expert. It is now spread over the experts.

**Implies:** the load no longer refuses these stacks, and the offload planner counts them as NVFP4.

With the flag forced to zero, the CUDA tests of row-scaled stacks fail (off by 1.4 of 1).

## Run 17 - 2026-12-25 23:17

**Question:** the same on Vulkan?

**Command:** the same tests built with the `vulkan` feature.

**Finding:** a decode step, yes; a prompt of 40 tokens was off by 625 of 672. The matrix-core prompt kernels for experts sum in f16
and clamp at 65504, and the blocks of an `NVFP4_KS` row run to 2688 before the row's scale, so the sums saturate. The tests' own
stacks had small block scales and hid it; they now use scales near the largest, as the reference's encoder writes them.
Dense matrices sum in f32 already. Inputs of a row-scaled stack are now taken 1/256 as large and the row scales 256 times: off by less
than 2 %. With that factor set to 1 the test fails (0.98 of 1).

**Implies:** one more op a projection, on row-scaled stacks only. NVFP4 stacks with a scale an expert go the old way: their files
measured level with CUDA before.

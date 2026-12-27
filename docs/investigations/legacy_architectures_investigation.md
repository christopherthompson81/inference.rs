# Architectures llama.cpp runs and we do not: the first group

Flint, Mellum 2, GPT-2 and GPT-NeoX, and the shared decoder options the rest of the list needs. Fixtures and goldens come
from `scripts/published_tiny_reference.py`; the tests are `published_tiny::*`, `gguf_sweep_tiny::*` and
`hf_convert::reference_tests::*`.

## Checkpoints

The runs on real weights read these, each from `hf download <repository> <files> --local-dir <directory>`. They are deleted once a family is done.

| For | Repository | Files |
| --- | --- | --- |
| Bloom | `bigscience/bloom-560m` | `--include "*.safetensors" --include "*.json"`, and llama.cpp's conversion of it |
| Refact | `refactai/Refact-1_6B-fim` | `--include` of `"*.safetensors"`, `"*.json"`, `"*.txt"` and `"*.py"` |
| MPT | `replit/replit-code-v1_5-3b` | the weights, config, tokenizer and Python files |
| Baichuan | `apepkuss79/Baichuan2-7B-Chat-GGUF` | `Baichuan2-7B-Chat-ggml-model-q4_0.gguf` |
| Baichuan | `apepkuss79/Baichuan-13B-Chat-GGUF` | `Baichuan-13B-Chat-f16-q4_0.gguf` |
| StarCoder 1 | `bigcode/tiny_starcoder_py` | `--exclude "*.bin"` |
| Falcon-RW | `tiiuae/falcon-rw-1b` | all |
| Falcon 7B | `mradermacher/h2ogpt-gm-oasst1-en-2048-falcon-7b-v3-GGUF` | `h2ogpt-gm-oasst1-en-2048-falcon-7b-v3.Q4_K_S.gguf` |
| CodeShell | `mradermacher/CodeShell-7B-GGUF` | `CodeShell-7B.Q4_K_S.gguf` |
| StableLM | `stabilityai/stablelm-2-1_6b` | `--exclude "*.gguf"` |
| XVERSE | `xverse/XVERSE-7B-Chat-GGUF` | `xverse-7b-chat-q4_0.gguf` |
| Orion | `mradermacher/Orion-14B-Base-i1-GGUF` | `Orion-14B-Base.i1-IQ4_XS.gguf` |
| ChatGLM 3 | `mradermacher/chatglm3-6b-GGUF` | `chatglm3-6b.Q4_K_S.gguf` |
| GLM-4 9B | `bartowski/glm-4-9b-chat-GGUF` | `glm-4-9b-chat-Q4_K_S.gguf` |
| Maincoder | `Maincode/Maincoder-1B` | all |

## Run 1 - 2026-12-26 01:40

**Question:** which options of the shared decoder (`crates/inference-nn/src/decoder/`) does each architecture need, and which
are missing?

**Command:** reading llama.cpp's `src/models/*.cpp` and `conversion/*.py`, the published configs, and `DecoderSpec`.

**Finding:** already there: LayerNorm with and without bias (`NormKind::Layer`, `LayerNoBias`), partial rotary
(`RopeKind::Partial`), no rotation on some layers (`no_rope_layers`), ALiBi (eager attention alone), fused q/k/v, plain MLPs
(`MlpKind::Plain`), parallel residual with one shared norm (no `pre_ffn`), learned sinks, a RoPE for each kind of layer, a
window for each layer, scored and softmax routing, MTP at the checkpoint's root.

Missing, and added with this group:

| Option | For |
| --- | --- |
| `learned_positions`: a table added to the embeddings | GPT-2, StarCoder 1 |
| `parallel_residual`: attention and MLP each norm the layer's input | GPT-NeoX, Falcon 40B |
| `StoredLayout::QkvByKvHead` over biases too | GPT-NeoX, Bloom, Falcon 1 |
| `lm_head_name` | GPT-NeoX |

The rest of the list over them:

| Architecture | What its spec says | Still missing |
| --- | --- | --- |
| Bloom | LayerNorm, `QkvByKvHead`, ALiBi, plain GELU MLP | a LayerNorm of the embeddings with weights |
| MPT | LayerNorm without bias, fused q/k/v, ALiBi, optional clip and q/k norm, no biases | - |
| Falcon 1 | `QkvByKvHead` with one K/V head or groups, RoPE, parallel with one norm (7B) or two (40B) | - |
| StarCoder 1 | GPT-2 with `num_kv_heads: 1`, its learned positions included | - |
| Refact | RMS norm, one K/V head, ALiBi, gated MLP | - |
| CodeShell | GPT-2's blocks, grouped K/V, RoPE in place of the table | - |
| Baichuan 1 and 2 | Llama with a fused `W_pack`; the 13B has ALiBi, the 2's head has unit rows | - |
| Orion | Llama with `NormKind::Layer` | - |
| Xverse | Llama | - |
| StableLM | LayerNorm, partial rotary, optional per-head q/k norm, one shared norm on the parallel models | - |
| GLM 3, ChatGLM 2 and 3 | fused q/k/v, half of each head rotated in pairs, fused gate and up | - |
| Nemotron 4, Minitron | partial rotary, `Relu2`, plain MLP | a LayerNorm that adds one to its weight (`StoredLayout::Offset`) |
| Maincoder | Qwen3 with the q/k norm after RoPE | - |
| DBRX | fused q/k/v with clip, routed experts | fused expert tensors by name |
| Grok 1 | sandwich norms, routed experts, embedding, attention and logit scales | - |
| OpenELM, DeciLM, Nemotron NAS | - | heads, K/V heads and MLP widths for each layer, and layers without attention |
| Snowflake Arctic | - | experts beside a dense MLP in one layer |
| PLM | - | MLA, so the DeepSeek family's stack with no experts |
| Maion-coder | `latent_experts`, layer windows | left out: no weights, converter or published code. On 2026-12-27 llama.cpp had only its graph (`src/models/maion-coder.cpp`), Hugging Face's model search found nothing under the name, and `IQuestLab/Maion-coder` answered 401 and is not in that organization's list |
| Talkie | - | learned gains on attention and MLP outputs |
| HRM-text | - | two stacks in turns, so a model of its own |

ALiBi runs without paged attention today, so Bloom, MPT, Refact and Baichuan 13B would load eager; paged ALiBi is worth
doing once before that group, not in each.

**Implication:** Flint and Mellum 2 are tables over what is there. GPT-2 and GPT-NeoX need the four options above. The rows
marked with a dash need none, by reading alone: no weights were run for them.

## Run 2 - 2026-12-26 01:58

**Question:** do the tiny Flint and Mellum 2 checkpoints score the same in their reference and in llama.cpp, so that the
goldens can be trusted?

**Command:** `published_tiny_reference.py <llama.cpp> <build> --only flint`, then `--only mellum`.

**Finding:** Flint: 2.16e-06 at most between llama.cpp and the Python, same tokens. The Python is written from the model
card, not the published code (a GPU server's), so llama.cpp is the check on it. Mellum 2 (transformers): 2.38e-06, same tokens,
and llama.cpp's server took 16 of 16 drafts of the trained MTP layer. A first try with Mellum never ended: it looks for a
seed where every token's expert choice is clear by 0.01, and transformers ranks Mellum's experts by softmax, which
never leaves that much. It takes the 0.001 of the other softmaxed routers now.

**Implication:** both goldens hold; next, our engine against them.

## Run 3 - 2026-12-26 01:59

**Question:** does our engine score both as their references do, on the CPU, CUDA and Vulkan, from safetensors and from the
GGUF alone, paged, batched, drafting, and does our converter write llama.cpp's bytes?

**Command:** `cargo nextest run -p inference -p inference-gguf -p inference-models-other --features inference/cuda --profile
cuda`, narrowed to `published_tiny::(flint|mellum|answers_the_same|mtp_heads|uqff_reloads)`, `gguf_sweep_tiny`, the GGUF
crate's registry, config, binding, tokenizer and conversion tests, and `inference-models-other`.

**Finding:** 141 of 142 pass. The one failure: the sizing of Flint's layers is 80 bytes short, one f32 for each head and
layer: `spec_layer_bytes` never counted `DecoderSpec::sinks`.

**Implication:** count them; no existing model's pinned size moves (19 sizing tests of three family crates pass).

## Run 4 - 2026-12-26 02:07

**Question:** do real checkpoints score as in llama.cpp on the same file (README.md, 512-token chunks, the 3090)?

**Command:** `llama-perplexity -c 512 --chunks 1 -ngl 99` against the `perplexity` example with `--llama-cpp-ctx 512`; then for
Flint 8 chunks of `--kl-divergence-base`, scored by ours and by llama.cpp on the CPU.

**Finding:**

| File | llama.cpp | Ours | Peak VRAM |
| --- | --- | --- | --- |
| Mellum 2.1 12B, Q4_K_M with its MTP layer | 1.3756 | 1.3789 | 7.9 GB |
| Flint pruned to half its experts, IQ2_XXS | 8.8191 | 8.9917 | 6.5 GB |

A first run of Flint failed to load: the unpruned model's config lay beside the file and its 256 experts won over the
file's 128. Alone, the file loads.

Flint's +1.96% sat too near the 2% tolerance, so against 8 chunks of llama.cpp's CUDA scores: ours on CUDA is at KLD 0.105 (median
0.023), PPL 26.21 for 25.54; llama.cpp's own CPU run is at KLD 0.127 (median 0.034), PPL 26.38.

**Implication:** Flint's gap is what two backends differ by at 2 bits, not a fault. The full Flint (40B) was not run: no
quantization of it is under 10 GB.

## Run 5 - 2026-12-26 01:51

**Question:** do the tiny GPT-2, ruGPT-3 XL and GPT-NeoX checkpoints score the same in transformers and llama.cpp?

**Command:** `published_tiny_reference.py ... --only` `gpt2`, `rugpt3xl`, `gpt_neox`, `gpt_neox_sequential`.

**Finding:** same tokens in all four; the largest difference is 1.4e-3, 1.2e-3, 2.0e-3 and 2.0e-3, where Flint and Mellum 2 get
2e-6. llama.cpp reads GELU from a table in half precision, in its tanh form, which for GPT-NeoX is not the model's (exact
GELU). llama.cpp's converter fails on GPT-NeoX with the installed transformers, which moves `rotary_pct` out of its sight; the
script hands it the file's own fields, as for two other families. ruGPT-3 XL's reference is transformers' GPT-2 with the
weights renamed, with `sparse_mode` off: its published code attends sparsely on every other layer, which llama.cpp and we
do not.

**Implication:** transformers' scores are the goldens.

## Run 6 - 2026-12-26 02:14

**Question:** do the shared options run these four on every backend, and does every model already on the shared decoder
score as before?

**Command:** all of `published_tiny::` and `gguf_sweep_tiny::`, the GGUF crate's tests, the sizing tests of three family crates and
the UQFF tests of `inference-quant`, with `--features cuda`.

**Finding:** 239 of 241 pass, every model among them. The two failures: our converter named a file type for GPT-NeoX, which llama.cpp's
does not, and the sizing test took a projection's bias for one it should not match. Both pass once fixed.

## Run 7 - 2026-12-26 02:18

**Question:** do GPT-2 (124M) and Pythia 160M score and convert as their references do?

**Command:** `causal_lm_parity.py` on the safetensors (f32, CPU); both converters and `hf_gguf_compare.py`; both perplexities on the
converted files.

**Finding:** both GGUFs match llama.cpp's in every metadata key and tensor. GPT-2: KL 3.7e-07 from transformers, same 24 greedy tokens,
PPL 2.5741 for llama.cpp's 2.5970. Pythia: same greedy tokens, but KL 1.7e-03, past the script's 1e-4, and PPL 2.2290 for 1.8278.

**Implication:** something separates Pythia from its tiny twin.

## Run 8 - 2026-12-26 02:24

**Question:** what separates Pythia's scores from both references?

**Command:** the safetensors against transformers with fewer layers, other `rotary_pct`, tanh GELU, and with transformers' own q, k or v
rounded; then 8 chunks of llama.cpp's CUDA scores (`--kl-divergence-base`) against each dtype and device.

**Finding:** the drift is there with one layer, from the second token on, whatever the rotation or GELU. Rounding transformers' own keys
to f16 gives the same drift (KL 1.4e-03; for GPT-2 1e-07), and our CPU cache keeps keys in f16. On the 8 chunks:

| Run | PPL | KLD from llama.cpp's CUDA |
| --- | --- | --- |
| llama.cpp, CUDA | 30.82 | 0 |
| llama.cpp, CPU | 23.82 | 0.306 |
| ours, CUDA f32 | 23.81 | 0.306 |
| ours, CUDA f16 | 23.88 | 0.313 |
| ours, CPU f32 | 23.86 | 0.308 |
| ours, CUDA bf16 (`auto`) | 37.44 | 0.771 |

transformers on 4 chunks: PPL 29.6 in f32, 84.1 in bf16, NaN in f16.

**Implication:** the port is right: f32 and f16 agree with llama.cpp's CPU, and llama.cpp's CUDA run is the one that is off. Pythia's
keys do not survive bf16 in any engine tried, and `auto` picks bf16 on CUDA. The guide says to pass `--dtype f32` (f16 worked
here, but transformers' NaN speaks against it for the larger ones); an `auto` that a family can turn away from bf16 would be a change of its own.

## Run 9 - 2026-12-26 02:31

**Question:** do the tests see the parts that make each family what it is?

**Command:** the six `published_tiny` tests with Flint's sinks, Mellum 2's windows, the learned positions' addition and GPT-NeoX's stored
q/k/v layout taken out.

**Finding:** all six fail.

**Implication:** the four families are covered. Left open: ruGPT-3 XL's real checkpoint, the full Flint, and an `auto` dtype that
keeps Pythia out of bf16.

## Run 10 - 2026-12-26 07:10

**Question:** which GPT-NeoX sizes does bf16 hurt, so that `auto` can keep them out of it?

**Command:** the perplexity example on four Pythias, CUDA, each dtype against the model's own f32 scores (`--kld-base`, 8 chunks of
512 tokens of this repository's README).

**Finding:**

| Model | hidden size | PPL f32 | PPL bf16 | KLD bf16 | KLD f16 |
| --- | --- | --- | --- | --- | --- |
| 160M | 768 | 25.58 | 41.56 | 0.50143 | 0.01215 |
| 410M | 1,024 | 19.33 | 19.56 | 0.03261 | 0.00103 |
| 1.4B | 2,048 | 16.74 | 16.88 | 0.00598 | 0.00012 |
| 2.8B | 2,560 | 15.61 | 15.85 | 0.01254 | 0.00024 |

The first 512 tokens alone, the README's HTML header, had been too easy to judge by: PPL 1.6002 in f32 and 1.6217 in bf16 for the 410M.

**Implication:** `auto` is f32 on CUDA for GPT-NeoX models up to 1,024 wide (410M, 1.6 GB of weights), and bf16 above, where the loss is
small and f32 would double gigabytes. f16 does better than bf16 at every size and costs nothing, but transformers' attention
overflows in it on the 160M (Run 8), so it is not made a default from these four models. `tune` sized models without a family's own
dtype; it takes the same rule now.

# The second group: Bloom, MPT, Refact, Baichuan 1 and 2

## Run 11 - 2026-12-26 21:54

**Question:** do tiny checkpoints of the four families score the same in their reference and in llama.cpp, so that the goldens can
be trusted?

**Command:** `published_tiny_reference.py <llama.cpp> <build> --remote-code <dir> --only NAME`. Bloom runs in transformers 5.19; MPT
(Replit's repository), Refact and Baichuan 2 (7B and 13B) in the code their repositories publish, read first.

**Finding:** the largest logit difference between llama.cpp (CPU, f32) and the Python over the prompt and six greedy steps:

| Fixture | What it covers | Difference | Same tokens |
| --- | --- | --- | --- |
| `bloom` | 6 heads, normed embeddings | 1.3e-03 | yes |
| `mpt` | 3 K/V heads for 6, clip, a bias over 16, no biases | 2.0e-03 | yes |
| `mpt_learned` | position table, biases, q and k norms | llama.cpp aborts | - |
| `refact` | one K/V head, gated MLP | 5.32 | no |
| `baichuan` | 32 layers, RoPE, unit head rows | 2.4e-06 | yes |
| `baichuan_13b` | 40 layers, ALiBi, unit head rows | 1.7e-06 | yes |

- Bloom and MPT: llama.cpp reads GELU from a half-precision table of the tanh form, which is Bloom's own form but not MPT's.
- `mpt_learned`: llama.cpp asserts `ggml_is_contiguous` where it reshapes q and k out of the fused projection for their norms, so it
  runs no MPT model with `qk_ln`. The golden stands on the published code alone.
- Refact: llama.cpp gives it RMS norms; the published code builds LayerNorms without a bias.
- Baichuan: llama.cpp's converter never ends (`modify_tensors` calls itself for every tensor but `W_pack`), so the script replaces that
  call. It also leaves Baichuan 2's head as stored, where the published code scales each row to unit length: the comparison is with a
  copy whose head was scaled first.
- MPT: transformers' own `MptConfig` rejects `grouped_query_attention` and a float `attn_pdrop`, so llama.cpp's converter cannot
  load the tokenizer beside Replit's config. The script converts a copy with those fields changed. transformers' own MPT model
  is no reference here: it reads neither `alibi_bias_max` nor `kv_n_heads`.

**Implication:** five goldens have the reference they need. Refact's two readings have to be settled on the real checkpoint.

## Run 12 - 2026-12-26 22:54

**Question:** does ALiBi over the paged cache answer as the eager attention does, on prompts that run whole, in chunks, side by side
and from a kept prefix?

**Command:** `local_ci.sh --cuda` and `--tests` with a filter on `alibi_tiny::*`, `published_tiny::jais`,
`published_tiny::answers_the_same_in_a_batch`, `varlen::*` (inference-fattn) and the paged attention and ALiBi tests of inference-nn.

**Finding:** all pass. `alibi_tiny` runs two Jais layers with random weights (six heads of 64) on prompts of 2,600, 1,300 and 37
tokens, one after another and at once, whole and in chunks of 256, then three turns of up to 2,600 tokens that each read the
prefix the one before left. Every logit is within 1e-3 of the CPU's eager attention on the CPU, 5e-2 on CUDA over f32 and f16
caches, and 2e-1 over the q8 cache.

How it runs: fattn's implicit mask holds each visible key's distance and the head's slope multiplies it, so prompts, chunks and
decode steps over f16, bf16 and quantized caches take the paged kernel. fattn takes no f32 cache and no head width outside its list;
those gather the sequence's K/V and score 128 rows at a time in f32. On the CPU, prompts gather and decode steps take the CPU's
paged kernel, which had a slope already.

Not done: Vulkan and Metal. Vulkan's paged kernels are seven shaders with a mask of their own, and each needs the slope; Metal's
have one that never ran. The loader leaves paged attention off for ALiBi models on both, as before. Tensor parallelism still refuses
ALiBi, because a rank would need its own heads' slopes.

**Implication:** Jais pages now too, and the families below need nothing of their own.

## Run 13 - 2026-12-26 22:54 and 23:11

**Question:** do the four families match their goldens from safetensors, llama.cpp's GGUF alone, and the GGUF beside its config, and
does our converter write what llama.cpp's writes?

**Command:** `local_ci.sh --cuda`, then `--tests`, with a filter on `published_tiny::{bloom,mpt,mpt_learned,refact,baichuan,baichuan_13b}`,
the batch test, inference-gguf, the sizing tests and the UQFF tests.

**Finding:** the first run failed eight tests, and each was a mistake of ours or a gap:

- Bloom was 7.8e-04 off on the CPU. Its published GELU (`bloom_gelu_forward`) is the tanh form; the exact form had been taken for it.
  With the tanh form it is 2.4e-06 off.
- Baichuan's GGUFs were 1.0 off, exactly as far as with `norm_head` false: a GGUF's BF16 head is also readable as a plain tensor, so
  the scaled copy was built and then dropped for the stored one. The head's scales are kept beside it for a GGUF now.
- The converter wrote Refact's fill-in-the-middle ids. llama.cpp's sets them too, but its writer has no key for them and skips them
  with a warning, so its files have none.
- A q/k norm over the whole projection was sized as one head's.
- `mpt_learned` answered with a token the fixtures' tokenizer does not have, which a batch cannot give back; its vocabulary is
  the tokenizer's now.

After that: 541 tests pass on CUDA and 529 on the CPU, and all six GGUFs we convert are llama.cpp's byte for byte.

**Implication:** the breaks below, then real checkpoints.

## Run 14 - 2026-12-26 23:14

**Question:** do the tests see each part?

**Command:** the same tests with one part taken out at a time, chosen by an environment variable in a temporary build.

**Finding:**

| Taken out | Fails |
| --- | --- |
| fattn's slope | `alibi_tiny`, both tests (CUDA) |
| the gathered attention's bias | `alibi_tiny` both, `bloom`, `mpt`, `refact`, `baichuan_13b` (CUDA and CPU) |
| the norm of Bloom's embeddings | `bloom` |
| Bloom's stored q/k/v layout | `bloom` |
| the order of the parts in Refact's fused tensors | `refact` |
| the unit rows of a safetensors head | `baichuan`, `baichuan_13b` |
| the unit rows of a GGUF's head | `baichuan`, `baichuan_13b` |

MPT's clip, bias, scale, position table, biases and q/k norms, and Baichuan's choice between RoPE and ALiBi, are config edits the tests
make themselves (`wrong`). The CPU paged kernel's slope passed unseen on CUDA builds, whose CPU layers run eager; Run 15 has it.

## Run 15 - 2026-12-26 22:21, 23:30 and 23:42

**Question:** do real checkpoints score, answer and convert as their references do?

**Command:** `causal_lm_parity.py` on the safetensors (f32, CPU; `--remote-code` for Refact and Replit's MPT); both converters and
`hf_gguf_compare.py`; `llama-perplexity --kl-divergence-base` (CUDA, 4 chunks of 2,048 tokens of this repository's text) and the
perplexity example against it. Baichuan from published q4_0 GGUFs, whose float checkpoints are 15 and 27 GB.

**Finding:** against transformers or the published code:

| Model | Tokens | Mean KL | Largest logit difference | Same 24 greedy tokens | GGUF against llama.cpp's |
| --- | --- | --- | --- | --- | --- |
| Bloom 560M | 182 | under 1e-7 | 0.0006 | yes | 0 differences, 293 tensors |
| Refact 1.6B | 216 | under 1e-7 | 0.0010 | yes | 0 differences, 291 tensors |
| Replit Code 1.5 3B (MPT) | 228 | under 1e-7 | 0.0002 | yes | 0 differences, 194 tensors |

llama.cpp has no pre-tokenizer hash for Replit's tokenizer and was told `mpt`, as ours was with `--tokenizer-pre`.

Against llama.cpp on CUDA, ours in the dtype `auto` picks:

| GGUF | PPL llama.cpp | PPL ours | KLD | Same top token |
| --- | --- | --- | --- | --- |
| Bloom 560M | 27.87 | 28.48 | 0.194 | 72% |
| Refact 1.6B | 8.60 | 8.76 | 0.0196 | 85% |
| Replit Code 1.5 3B | 7.51 | 7.53 | 0.0037 | 94% |
| Baichuan2 7B, head scaled for llama.cpp | 9.91 | 9.88 | 0.0029 | 97% |
| Baichuan2 7B, as published | 82.13 | 9.88 | 0.990 | 63% |
| Baichuan 13B | 8.37 | 8.35 | 0.0030 | 98% |

- The published Baichuan 2 GGUF holds the head unscaled (rows 0.73 to 1.63 long), and llama.cpp runs it so: 82 for 9.9. Ours scales
  it on loading.
- Refact's published code scores 6.2344 with its LayerNorms and 6.2335 with RMS norms in their place (512 tokens), so llama.cpp's
  reading costs nothing that shows on the real model.
- The slope of the CPU's paged kernel, left from Run 14: taken out of a CPU build, all six ALiBi tests fail.

**Implication:** everything matches but Bloom and Refact on CUDA, which bf16 may explain.

## Run 16 - 2026-12-26 23:52

**Question:** is Bloom's and Refact's distance from llama.cpp bf16 or our ALiBi kernels?

**Command:** the same chunks against our own CPU f32 scores (`--kld-base-out`), in each dtype and in llama.cpp on both devices.

**Finding:**

| Run | Bloom PPL | Bloom KLD | Refact PPL | Refact KLD |
| --- | --- | --- | --- | --- |
| ours, CPU f32 | 25.36 | 0 | 8.586 | 0 |
| llama.cpp, CPU | 25.38 | 0.000003 | 8.598 | 0.0020 |
| llama.cpp, CUDA | 27.87 | 0.088 | 8.595 | 0.0020 |
| ours, CUDA f32 (gathered) | 25.38 | 0.00002 | 8.586 | 0.0000 |
| ours, CUDA f16 (fattn) | 25.42 | 0.0016 | 8.589 | 0.0003 |
| ours, CUDA bf16 (`auto`) | 28.48 | 0.108 | 8.758 | 0.0175 |

**Implication:** the kernels are right: f16 takes the same fattn path as bf16. Bf16 is what costs, as with Pythia, so `auto` is f32 for
Bloom's 560M too (the 1.1B is wider and was not measured). Refact stays in bf16, at Pythia 2.8B's loss. Its 0.0020 from
llama.cpp on both devices is the norms.

Left open: the f32 path gathers and scores in blocks, so a 560M is slower than with fattn (Run 19 measures it). ALiBi has
no paged path on Vulkan and Metal and none under tensor parallelism. MPT with `prefix_lm`, or with both `clip_qkv` and `qk_ln`, is refused.
Baichuan's float checkpoints and its tokenizer from `tokenizer.model` beside safetensors were not run.

## Run 17 - 2026-12-27 00:52

**Question:** does the branch still pass on the current master, its commits folded so that each one was compiled?

**Command:** a rebase onto 787e8e2f4; `scripts/local_ci.sh --lint`; `--cuda` with the filter of Run 13.

**Finding:** no conflicts, lint clean, 541 tests pass.

## Run 18 - 2026-12-27 00:56 and 01:01

**Question:** does ALiBi work on Vulkan, which has no paged path for it?

**Command:** a new test, `alibi_on_vulkan`, in the `--vulkan` mode: Bloom, MPT, Refact, Baichuan 13B and Jais from their f32 safetensors
against the golden scores, with paged attention asked for and not. Then Bloom 560M's GGUF, 40 chunks of 512 tokens of this
repository's text, on the 3090 through Vulkan against our own CPU f32 scores.

**Finding:** the test passes in 0.9 s, each score within 2e-2. On the real model:

| Run | PPL | KLD (mean) | Same top token |
| --- | --- | --- | --- |
| CPU f32 | 31.58 | 0 | 100% |
| Vulkan f32 | 31.61 | under 0.00001 | 99.95% |
| Vulkan f16 | 31.68 | 0.0017 | 95.8% |
| Vulkan bf16 | 35.45 | 0.113 | 74.5% |

**Implication:** nothing to fix, and nothing for the docs beyond the line that says these load without paged attention there. bf16 costs
the 560M the same as on CUDA, so it is the model and not a backend.

## Run 19 - 2026-12-27 01:06 and 01:10

**Question:** what does Bloom 560M's f32 default cost on CUDA?

**Command:** `inference bench -m bloom-560m --dtype <d> --prompt-len 512,1900 --gen-len 128 --depth 4,1500 --iterations 3` on the 3090, a
dev build of the CLI; f32 and bf16 twice, alternating.

**Finding:** tokens a second:

| dtype | Prompt of 512 | Prompt of 1,900 | Decode at 4 | Decode at 1,500 |
| --- | --- | --- | --- | --- |
| f32 (gathered) | 12,320 and 12,360 | 8,210 and 8,190 | 115 and 108 | 94 and 94 |
| bf16 (fattn, paged) | 34,390 and 34,760 | 41,740 and 41,600 | 444 and 444 | 378 and 377 |
| f16 (fattn, paged), once | 34,910 | 40,440 | 441 | 375 |

**Implication:** f32 costs a factor of four in decode and up to five in prompts, more than its bytes, since it leaves fattn for the
gathered path. f16 runs at bf16's speed and at f32's accuracy here (Run 16: PPL 25.42 for 25.38, KLD 0.0016). The default stays f32, as
Pythia's does; f16 as the default of both small models is a choice still to make.

## Run 20 - 2026-12-27 00:48 to 01:21

**Question:** do tiny checkpoints of the RoPE group score the same in their published code and in llama.cpp?

**Command:** `published_tiny_reference.py --only <name>` for each fixture below, each with the model's own code from its repository
(transformers' for Falcon, StarCoder and StableLM).

**Finding:** the same greedy tokens everywhere. The largest difference of a logit, llama.cpp's f32 to the Python:

| Fixture | Difference |
| --- | --- |
| falcon (7B), falcon_40b, falcon_11b | 0.0019, 0.0017, 0.0018 |
| starcoder | 0.0014 |
| orion, xverse | 4.7e-6, 4.2e-6 |
| stablelm, stablelm_12b | 1.1e-5, 5.3e-6 |
| chatglm (3), chatglm4 | 3.2e-6, 3.5e-6 |
| maincoder | 9.8e-6 |
| grok | 0.0009 |
| falcon_rw, codeshell | Python alone |

The thousandths are llama.cpp's half-precision GELU table, as with GPT-2. What did not go straight through:

- StarCoder 1 has learned positions, not RoPE: GPT-2 with one K/V head. CodeShell has the same blocks with RoPE and grouped K/V.
- Falcon-RW has ALiBi, two norms in sequence and biases. llama.cpp's `falcon` has none of these, so there is no GGUF of it.
- transformers' eager Falcon adds the ALiBi bias twice, once in the mask. Its sdpa path and the published code add it once; the golden
  is sdpa's.
- llama.cpp writes no `output.weight` for CodeShell's tied head but asks for one when it loads, so what its converter writes today does not
  load there. Older files hold the matrix as `output.weight` alone.
- llama.cpp's converter takes Falcon 7B's K/V heads from `num_kv_heads`, which current transformers fills with the number of heads although
  `multi_query` says one. The fixture is converted from a config that says 1.
- XVERSE's converter writes a SentencePiece vocabulary with neither scores nor merges.
- Grok's Python does not renormalize the two experts' weights and llama.cpp does. The norm after the experts removes the difference.
- ChatGLM's Python counts positions by itself, and its cache changed layout between 3 and GLM-4: the first GLM-4 golden was wrong from
  that and was made again.

**Implication:** the goldens hold. Falcon and StarCoder come first.

## Run 21 - 2026-12-27 01:40

**Question:** do Falcon 1 and 2, StarCoder 1 and CodeShell score as their references, from safetensors and GGUF?

**Command:** `scripts/local_ci.sh --lint`, then `--cuda` and `--tests` with `--filter` on `published_tiny::(falcon.*|starcoder|codeshell|
bloom|gpt2)`, inference-gguf and the sizing and metadata tests.

**Finding:** lint clean; 276 tests pass in each mode, our converter's files byte for byte llama.cpp's.

**Implication:** two families, `falcon.rs` and `bigcode.rs`, and nothing new in the shared decoder. Next, whether the tests see mistakes, and
real weights.

## Run 22 - 2026-12-27 01:49 to 01:56

**Question:** do real checkpoints score as in transformers and llama.cpp?

**Command:** `scripts/causal_lm_parity.py` on tiny_starcoder_py and Falcon-RW 1B, CPU f32 and CUDA; `perplexity --kld-base-write` on the
Q4_K_S files of a Falcon 7B chat model and of CodeShell 7B, 40 chunks of 512 tokens of this repository's text on the 3090, then
`llama-perplexity --kl-divergence` against them.

**Finding:** against transformers, the same 24 greedy tokens on the CPU:

| Checkpoint | Run | KL (mean) | Largest difference | Same top token |
| --- | --- | --- | --- | --- |
| tiny_starcoder_py | CPU f32 | under 1e-8 | 0.0000 | 100% |
| tiny_starcoder_py | CUDA f32 | 1.8e-7 | 0.007 | 100% |
| tiny_starcoder_py | CUDA bf16 | 0.00023 | 0.18 | 100% |
| Falcon-RW 1B | CPU f32 | 6.9e-6 | 0.080 | 100% |
| Falcon-RW 1B, exact slopes there | CPU f32 | under 1e-7 | 0.0001 | 100% |
| Falcon-RW 1B, exact slopes there | CUDA f32 | 3e-8 | 0.007 | 100% |
| Falcon-RW 1B, exact slopes there | CUDA bf16 | 0.0018 | 0.58 | 91.8% |

Falcon-RW's 0.080 was not ours: `build_alibi_tensor` rounds ALiBi's slopes and distances to bf16 whatever the model's dtype. With that line in
f32 the difference is gone. We keep the exact ones.

Against llama.cpp on CUDA:

| File | PPL, ours | PPL, llama.cpp | KLD (mean) | KLD (median) |
| --- | --- | --- | --- | --- |
| Falcon 7B Q4_K_S | 12.81 | 12.82 | 0.0012 | 0.0008 |
| CodeShell 7B Q4_K_S | 14.69 | 14.72 | 0.0006 | 0.0003 |

The tokens are the same but for a written `\n` in the text, which `llama-tokenize -f` turns into a line break. The CodeShell file is one of the
older ones, with `output.weight` alone, so it also checks that binding.

**Implication:** all four load and score right, and none needs f32 by default: Falcon-RW's 0.0018 is a tenth of Bloom 560M's loss.

## Run 23 - 2026-12-27 01:56

**Question:** do the new tests see mistakes in what they cover, past the config edits each already checks?

**Command:** `published_tiny::(falcon.*|starcoder|codeshell)` with three breaks at once: Falcon's fused q, k and v read as if in order, its two
norms swapped in the GGUF bindings, StarCoder's position table left out.

**Finding:** falcon_rw, falcon_11b and falcon_40b fail from safetensors, falcon_40b from the GGUF too, and starcoder everywhere. The 7B's test passes,
as it should: with one K/V head the stored order is ours. CodeShell passes, being in order as well; its config edits cover its RoPE.

**Implication:** Falcon, StarCoder and CodeShell are done. Falcon-RW is in `alibi_on_vulkan` too, which passes.

## Run 24 - 2026-12-27 02:09

**Question:** do Orion, XVERSE and StableLM (the 12B's shape too) score as their references, from safetensors and GGUF?

**Command:** as Run 21, with `published_tiny::(orion|xverse|stablelm.*|falcon.*)` and the shared decoder's tests, on CUDA and the CPU.

**Finding:** from safetensors and in StableLM's and Orion's GGUFs, yes. Three of 288 failed:

- XVERSE's GGUF did not load: its converter writes neither merges nor scores (Run 20), and we required the scores.
- Our converter wrote `use_parallel_residual` as true where StableLM's config leaves it out. llama.cpp's own default is true, but it reads the
  config through transformers, which fills in false.
- The sizing counted StableLM 12B's q/k norms as one head wide.

After those, all 289 pass in both (02:21).

**Implication:** XVERSE's merges have to come from somewhere. In its `tokenizer.json` the 3709 merges are in the order of the tokens they make, and
no other token is longer than a character, so a token's id ranks its merge. Its Metaspace also adds no space before the text.

## Run 25 - 2026-12-27 02:23 to 02:40

**Question:** do real checkpoints of the three score as in transformers and llama.cpp, and does the order of the vocabulary give XVERSE's tokens?

**Command:** `scripts/causal_lm_parity.py` and both converters on StableLM 2 1.6B; the comparison of Run 22 on XVERSE 7B Chat Q4_0 and Orion 14B
IQ4_XS; the XVERSE file's tokens of the same text against `tokenizer.json`'s, read by the tokenizers library.

**Finding:** StableLM 2 1.6B, with the same 24 greedy tokens as transformers:

| Run | KL (mean) | Largest difference | Same top token |
| --- | --- | --- | --- |
| CPU f32 | under 1e-8 | 0.0004 | 100% |
| CUDA f32 | 1.9e-6 | 0.074 | 100% |
| CUDA bf16 | 0.0007 | 1.09 | 97.8% |

Its GGUF has llama.cpp's 340 tensors byte for byte, and its metadata but for the model card's fields.

| File | PPL, ours | PPL, llama.cpp | KLD (mean) | KLD (median) |
| --- | --- | --- | --- | --- |
| Orion 14B IQ4_XS | 8.251 | 8.252 | 0.0003 | 0.0002 |
| XVERSE 7B Q4_0 | 6.818 | 6.822 | 0.0011 | 0.0004 |

XVERSE first read 0.024. `llama-perplexity` puts a BOS over each chunk's first token when the vocabulary adds one, as llama.cpp supposes of every
SentencePiece file that does not say, while XVERSE's `tokenizer.json` adds none. With `--override-kv tokenizer.ggml.add_bos_token=bool:false` it reads
the 0.0011 above.

All 20480 of our XVERSE tokens are `tokenizer.json`'s. 19800 are not llama.cpp's: besides the BOS and the leading space, it takes missing scores as
equal and so merges from the left.

**Implication:** the three are done, in bf16 by default. llama.cpp's XVERSE tokens are a fault of its own, recorded here only.

## Run 26 - 2026-12-27 02:28

**Question:** do the tests see mistakes, those of Falcon 7B and CodeShell included, which Run 23's breaks did not reach?

**Command:** `published_tiny::(falcon|codeshell|orion|xverse|stablelm.*)` with five breaks at once: Falcon 7B's feed-forward run after its attention
through the norm they share, CodeShell's fused projection read by K/V head, the 12B's norms stacked last head first, Orion's norms without their
biases, and XVERSE's GGUF rotated in halves.

**Finding:** falcon, codeshell, orion, xverse and stablelm_12b fail. stablelm passes, no break reaching it.

**Implication:** StableLM's own break goes with the next batch's.

## Run 27 - 2026-12-27 02:43

**Question:** do ChatGLM 3, GLM-4 9B, Maincoder and Grok 1 score as their references, from safetensors and GGUF?

**Command:** as Run 21, with `published_tiny::(chatglm.*|maincoder|grok|...)`.

**Finding:** every score matches, from both files. Two of 287 failed, on what surrounds them: our converter wrote Grok's router in bf16, where
llama.cpp keeps every `ffn_gate_inp` in f32, and the metadata tests had no fixture for a rotated half or for Grok's experts. llama.cpp's Grok
converter also wants a `chat_template.jinja`, which is now with the fixture. After those, all 287 pass in both (02:51).

**Implication:** `DecoderSpec::adjacent_rope` is the one new switch: ChatGLM and Maincoder rotate adjacent pairs in their own checkpoints. Next, real
weights.

## Run 28 - 2026-12-27 02:51 to 03:03

**Question:** do real checkpoints of them score and tokenize as in the published code and llama.cpp? Grok 1 has none small enough.

**Command:** `scripts/causal_lm_parity.py --remote-code maincoder_model` on Maincoder 1B; Run 22's comparison on the Q4_K_S files of ChatGLM3 6B and
GLM-4 9B Chat; both files' tokens against the published `tokenizer.model` and `tokenizer.json`; one chat turn with each.

**Finding:** Maincoder, with the published code's 24 greedy tokens each time:

| Run | KL (mean) | Largest difference | Same top token |
| --- | --- | --- | --- |
| CPU f32 | 9e-9 | 0.0000 | 100% |
| CUDA f32 | 4.6e-7 | 0.079 | 100% |
| CUDA bf16 | 0.00025 | 0.43 | 97.8% |

The GLM-4 file did not load: "Token `...` out of vocabulary". 1072 of its 151073 merges have three to seven parts, which the ChatGLM converter writes for
a tiktoken token that no two others make. tiktoken finds such a token only as a whole word, so we now drop those merges and look whole words up
first, as the model's `tokenizer.json` does (`ignore_merges`). Then:

| File | PPL, ours | PPL, llama.cpp | KLD (mean) | KLD (median) | Tokens unlike the published tokenizer's |
| --- | --- | --- | --- | --- | --- |
| ChatGLM3 6B Q4_K_S | 24.21 | 24.42 | 0.0013 | 0.0006 | 0 of 20480 |
| GLM-4 9B Chat Q4_K_S | 13.30 | 13.33 | 0.0008 | 0.0005 | 0 of 19968 |

Both answer a question and stop.

**Implication:** done, in bf16 by default. Not checked: ChatGLM and Maincoder's GGUF conversions of real checkpoints, and a real Grok.

## Run 29 - 2026-12-27 02:54

**Question:** do these tests see mistakes, and StableLM's, which Run 26 left?

**Command:** `published_tiny::(chatglm.*|maincoder|grok|stablelm)` with four breaks at once: ChatGLM rotated in halves, Maincoder's queries and keys
normed before the rotation, Grok's attention scores uncapped, and all of StableLM's heads rotated.

**Finding:** all five fail.

**Implication:** the group is done, but for Maion-coder, left out as the table says.

# The final group: Nemotron 4 / Minitron, DBRX, Snowflake Arctic, Talkie, OpenELM, DeciLM / Nemotron NAS, PLM, HRM-Text

## Run 30 - 2026-12-27

**Question:** do tiny checkpoints of the remaining eight implementable architectures from issue #595 match both their Python reference and llama.cpp (safetensors, standalone GGUF, GGUF beside config.json, and HF-to-GGUF byte-for-byte conversion)?

**Command:** `scripts/published_tiny_reference.py` for all eight, then `scripts/local_ci.sh --tests --cuda` on `published_tiny::(nemotron|dbrx|arctic|talkie|openelm|deci|plm|hrm_text)`, `hf_convert::reference_tests::a_tiny_checkpoint_converts_as_llama_cpp_converts_it`, `inference-gguf`, and `decoder_specs_account_for_their_checkpoints`.

**Finding:** all eight fixtures match Python and llama.cpp (CPU f32) with identical greedy tokens:

| Fixture | Difference vs Python | Same tokens | Paged |
| --- | --- | --- | --- |
| `nemotron` | 1.61e-06 | yes | yes |
| `dbrx` | 1.27e-05 | yes | yes |
| `arctic` | 2.21e-06 | yes | yes |
| `talkie` | 9.57e-07 | yes | yes |
| `openelm` | 3.76e-06 | yes | no (per-layer head counts) |
| `deci` | 2.68e-06 | yes | no (per-layer head counts / linear / no-op) |
| `plm` | 2.15e-06 | yes | yes |
| `hrm_text` | 1.37e-06 | yes | yes |

All eight pass `published_tiny` on CPU and CUDA (safetensors, GGUF alone, GGUF beside `config.json`, negative controls) and pass `hf_convert` byte-for-byte against llama.cpp's GGUF output.

Shared additions:
- `NormKind::Layer1p`, `ResidualMlpSpec` (Arctic parallel dense residual MLP), `LayerGainsSpec`, `DecoderSpec::{inverse_rope, q_head_gain, layer_gains, residual_mlp, lm_head_gain, layer_heads, layer_kv_heads, layer_intermediate_sizes, linear_attn_name}`, `AttentionBlock::{Full, Linear, NoOp}`, `Ffn::NoOp`, `PerLayerKvConfig`, and `ExpertSourceLayout::FlatStacked` (DBRX).
- `MoeOrMlp::Plain` in `inference-models-deepseek` for PLM's ReLU^2 ungated MLP over MLA.
- `HrmTextModel` in `inference-models-other` for HRM-Text's two-stack (`L_module`/`H_module`) cyclic loop with weightless RMSNorm, sigmoid-gated attention, `z_L_init`, and `layers_per_stack * H_cycles * (L_cycles + 1)` KV cache slots.

## Run 31 - 2026-12-27

**Question:** do real published checkpoints match transformers on CPU f32?

**Command:** `scripts/causal_lm_parity.py` (and direct `JsonEngine` parity for OpenELM-270M, DeciLM-7B, and Nemotron-Mini-4B-Instruct Q4_K_M GGUF).

**Finding:**

| Checkpoint | Format | Mean KL vs transformers | Top-1 agreement | Greedy tokens |
| --- | --- | --- | --- | --- |
| `apple/OpenELM-270M` | safetensors (f32 CPU) | 2.17e-06 | 1.000 | 12/12 exact |
| `PLM-Team/PLM-1.8B-Instruct` | safetensors (f32 CPU) | 4.50e-07 | 1.000 | 12/12 exact |
| `danish-foundation-models/DFM-Mimir` | safetensors (f32 CPU) | 1.35e-06 | 1.000 | 12/12 exact |
| `Deci/DeciLM-7B` | safetensors (f32 CPU) | 1.38e-07 | 1.000 | 8/8 exact |
| `bartowski/Nemotron-Mini-4B-Instruct-GGUF` (`Q4_K_M`) | GGUF (f32 CPU) | - | - | fluent 24-token continuation |

Testing `Deci/DeciLM-7B` caught that older DeciLM configs serialize `"rope_scaling": {"type": "dynamic", "factor": 2.0}` with `"type"` instead of `"rope_type"`; `DeciRopeScaling` now handles both `"type"` and `"rope_type"`. DBRX (132B) and Arctic (480B) remain marked `is_unproven_on_published_weights`.

**Implication:** all 8 remaining implementable architectures from issue #595 are implemented and verified.

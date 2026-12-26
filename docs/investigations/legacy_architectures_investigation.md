# Architectures llama.cpp runs and we do not: the first group

Flint, Mellum 2, GPT-2 and GPT-NeoX, and the shared decoder options the rest of the list needs. Fixtures and goldens come
from `scripts/published_tiny_reference.py`; the tests are `published_tiny::*`, `gguf_sweep_tiny::*` and
`hf_convert::reference_tests::*`.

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
| StarCoder 1 | GPT-2 with `num_kv_heads: 1` | - |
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
| Maion-coder | `latent_experts`, layer windows | - |
| Talkie | - | learned gains on attention and MLP outputs |
| HRM-text | - | two stacks in turns, so a model of its own |

ALiBi runs without paged attention today, so Bloom, MPT, Refact and Baichuan 13B would load eager; paged ALiBi is worth
doing once before that group, not in each.

**Implication:** Flint and Mellum 2 are tables over what is there. GPT-2 and GPT-NeoX need the four options above. The rows
marked with a dash need none, by reading alone: no weights were run for them.

## Run 2 - 2026-12-26 02:03

**Question:** do the tiny Flint and Mellum 2 checkpoints score the same in their reference and in llama.cpp, so that the
goldens can be trusted?

**Command:** `published_tiny_reference.py <llama.cpp> <build> --only flint`, then `--only mellum`.

**Finding:** Flint: 2.16e-06 at most between llama.cpp and the Python, same tokens. The Python is written from the model
card, not the published code (a GPU server's), so llama.cpp is the check on it. Mellum 2 (transformers): 2.38e-06, same tokens,
and llama.cpp's server took 16 of 16 drafts of the trained MTP layer. A first try with Mellum never ended: it looks for a
seed where every token's expert choice is clear by 0.01, and transformers ranks Mellum's experts by softmax, which
never leaves that much. It takes the 0.001 of the other softmaxed routers now.

**Implication:** both goldens hold; next, our engine against them.

## Run 3 - 2026-12-26 02:00

**Question:** does our engine score both as their references do, on the CPU, CUDA and Vulkan, from safetensors and from the
GGUF alone, paged, batched, drafting, and does our converter write llama.cpp's bytes?

**Command:** `cargo nextest run -p inference -p inference-gguf -p inference-models-other --features inference/cuda --profile
cuda`, narrowed to `published_tiny::(flint|mellum|answers_the_same|mtp_heads|uqff_reloads)`, `gguf_sweep_tiny`, the GGUF
crate's registry, config, binding, tokenizer and conversion tests, and `inference-models-other`.

**Finding:** 141 of 142 pass. The one failure: the sizing of Flint's layers is 80 bytes short, one f32 for each head and
layer: `spec_layer_bytes` never counted `DecoderSpec::sinks`.

**Implication:** count them; no existing model's pinned size moves (19 sizing tests of three family crates pass).

## Run 4 - 2026-12-26 02:15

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

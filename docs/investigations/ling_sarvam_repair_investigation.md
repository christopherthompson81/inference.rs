# Ling, Ring and Sarvam repair investigation

Ling / Bailing MoE v1 to v3, Ling 3.0 VL and Sarvam MoE, which were merged with tests on synthetic weights under names of
our own. The aim is to run each as its publisher ships it.

## Run 1 - 2026-12-24 09:12

Question: what do the published files say, against what our ports read? Read the configs, safetensors headers (names,
dtypes, shapes), tokenizer files, chat templates and modeling code of 20 repositories of the four families, and
llama.cpp's converter and graphs.

| Family | What the published files have that ours did not do |
|---|---|
| Ling 1.x | rotation half against half (ours paired neighbours); `norm_head`, logits by the head's columns over their lengths; a GGUF |
| Ling 2.0 | `query_layernorm` and `key_layernorm`; rotation of half a head (`partial_rotary_factor`, or `rotary_dim` in Ling-1T); 8 groups of experts of which 4 are kept, by the sum of a group's best two; renormalized weights; a GGUF |
| Sarvam-30B | the same GGUF, whose vocabulary has Gemma's pipeline under the pre-tokenizer `sarvam-moe` |
| Ling 3.0 | KDA under `attention.` with full-rank `f_proj` and `g_proj`, a learned decay (`A_log`, `dt_bias`), convolutions and beta; ours had a linear attention of its own under `linear_attn.`; `g_proj` by head and `dense` on the MLA layers; `q_lora_rank` null in half the models; `expert_swiglu_limit_list` and its twin for shared experts; blockwise FP8 |
| Ling 3.0 VL | Qwen3-VL's tower under `model.visual` with the projections apart (`linear_proj`), M-RoPE of three planes over the MLA layers, no image processor at all in ours |

All of them also lacked paged attention, batches of unequal prompts and residual tensors.

Not of these families: Ling 2.6 (`BailingMoeV2_5ForCausalLM`), which says `model_type` "bailing_hybrid" as Ling 3.0 does
but has Lightning Attention-2 layers. Sarvam-105B (`SarvamMLAForCausalLM`) is DeepSeek-V3's decoder without a query LoRA.

Implication: Ling 1, 2.0 and Sarvam become specs of the shared decoder. Ling 3.0 shares one KDA and MLA model with
Kimi-Linear, whose KDA is the one the repository has. Sarvam-105B is a config for the DeepSeek family.

## Run 2 - 2026-12-24 09:28

Command: `python3 -P scripts/published_tiny_reference.py <llama.cpp> <build> --remote-code DIR --only NAME`

Question: do the publishers' own code and llama.cpp agree on tiny checkpoints in the published layout? Largest logit
difference over a 24-token prompt and the cached steps after it, tokens equal in every case:

| Case | Difference |
|---|---|
| ling (`norm_head`) | 2.4e-6 |
| ling2 | 2.6e-6 |
| sarvam | 2.3e-6 |
| ling3 | 7.8e-6 |
| ling3_flash (limits) | 7.8e-6 |
| ling3_fp8 | 1.1e-5 |
| sarvam_mla | Python alone, llama.cpp has no converter |

Dead ends on the way:

- Ling 3.0's published code attends to the tokens ahead under transformers' default attention: the mask helper returns
  none for SDPA while the MLA layers always run the eager path. With `attn_implementation="eager"` it agrees with
  llama.cpp.
- It takes KDA from a package that needs a GPU. The stand-in in the script differed until its output had the
  `1 / sqrt(head_dim)` scale, which matters through the epsilon of the norm behind it.
- 16 experts never clear a router margin of 0.01, so these cases ask for 0.001.
- The Ling-3.0-tiny code ignores `expert_swiglu_limit_list`; the code of 3.1 and later applies it, as llama.cpp does.

## Run 3 - 2026-12-24 09:30

Command: `cargo nextest run ... -E 'test(/^published_tiny::(ling|sarvam)/)'` on the code as it was.

Question: do the new tests fail without the fixes? All seven do.

| Case | Failure |
|---|---|
| ling | safetensors prefill off by 0.739 |
| ling2 | prefill off by 1.13, another token |
| sarvam | safetensors pass; "Unknown normal-model GGUF architecture `bailingmoe2`" |
| ling3, ling3_fp8 | no `model.layers.0.linear_attn.q_proj` |
| ling3_flash | `q_lora_rank: invalid type: null` |
| sarvam_mla | no loader |

## Run 4 - 2026-12-24 09:58

Command: the same tests on the new code, on the CPU and CUDA, from safetensors and GGUF, with and without paged attention.

Finding: `ling`, `ling2` and `ling3` pass at once. What did not, and why:

| Case | Failure | Cause |
|---|---|---|
| ling3_flash | off by 0.115 everywhere | the limits clamp after SiLU; the shared clamp works before it |
| ling3_fp8 | no scale for `layers.0.attention.b_proj` | `modules_to_not_convert` names modules by suffix |
| ling3_fp8, CUDA | off by 0.36 | the fixture: bf16 in and out of the FP8 kernels moves KDA's state that far in Python as well |
| sarvam GGUF | `bailingmoe2` has no adapter beside a config.json | Sarvam shares Ling 2.0's architecture name |

The FP8 fixture's weights are now drawn until rounding its scaled layers to bf16 in the reference leaves the tokens alone
(largest move under 0.08, top token leading by twice that): before, the reference itself moved by 0.36 on the last rows.

The largest differences now: 1.9e-5 on the CPU over all seven, and on CUDA 4.7e-3, but 0.017 for sarvam_mla and 0.073 for
ling3_fp8.

## Run 5 - 2026-12-24 10:09

Command: `small_vlm_tiny_reference.py ling3_vl` and `small_vlm_tiny::ling3_vl_answers_as_published`

Question: do images, their M-RoPE positions and the projector match the published code, from safetensors and a GGUF pair?

Finding: yes, within 2.1e-4 on the CPU and 0.012 on CUDA. On the way:

- The two projections are as wide as the text model between them; the shared merger assumed its own width.
- llama.cpp writes `rope.dimension_sections` as signed integers, which the config synthesis refused.
- The recurrent state bounds what the prefix cache can hand out, so the test asks that some image chat is served from it.
- The rotary part of a query is a quarter of a head, so wrong rows and columns barely showed (0.15); the fixture scales it.

## Run 6 - 2026-12-24 10:15

Command: `llama-perplexity --kl-divergence-base` on the CPU, then the `perplexity` example with `--kld-base` on CUDA, over
this repository's guides: 4 chunks of 512 tokens, then one longer chunk.

| Model | Context | PPL ours | PPL llama.cpp | KLD mean | KLD median | Same top token |
|---|---|---|---|---|---|---|
| Ling-3.0-tiny IQ4_XS | 512 | 6.5780 | 6.5724 | 0.0073 | 0.0013 | 97.35% |
| | 4096 | 9.0792 | 9.0491 | 0.0039 | 0.0015 | 97.56% |
| Ling-mini-2.0 IQ4_XS, 64 experts cached | 512 | 8.0285 | 7.9003 | 0.0141 | 0.0022 | 96.96% |
| | 3584 | 10.3365 | 10.2137 | 0.0133 | 0.0047 | 95.76% |
| Ling-lite-1.5-2507 IQ4_XS, 16 cached | 512 | 7.2999 | 7.4243 | 0.0132 | 0.0027 | 96.18% |
| | 3584 | 9.2197 | 9.2892 | 0.0160 | 0.0060 | 95.31% |

## Run 7 - 2026-12-24 10:23

Command: one prompt six times at temperature 0 with `logprobs`, Ling-mini-2.0, against llama.cpp on the CPU.

Question: under expert offload the same request gave three different answers. Is the offloaded decode step wrong?

| Second token | P(" are") | P(" have") |
|---|---|---|
| llama.cpp, CPU | 0.96 | 0.03 |
| resident | 0.93 | 0.06 |
| offload, 254 of 256 cached, K/V as chosen (q3) | 0.03 to 0.09 | 0.91 to 0.97 |
| offload, 64 cached, K/V as chosen (q3) | 0.52 to 0.96 | under 0.02 to 0.45 |
| offload, 254, 64 or 1 cached, `--pa-cache-type none` | 0.92 to 0.95 | 0.04 to 0.06 |
| offload, 254 cached, `--pa-cache-type q8` | 0.94 | 0.05 |

Finding: neither the experts nor the model. Offload quantizes the K/V cache to q3 by itself, and Ling-mini-2.0 does not
take that; Ling-3.0-tiny does (0.98 either way). The first token, from the prefill, never moved. Scores above are
without K/V quantization. Whether q3 should stay offload's default is not settled here.

## Run 8 - 2026-12-24 10:27

Command: chats over HTTP: plain, thinking, streamed, a tool call, a forced one, a tool result, a system prompt.

Finding: Ling-3.0-tiny and Ling-mini-2.0 answer, call and stop as they should. "Always answer in French" is ignored by
Ling-mini-2.0 in llama.cpp as well, from the same 37 prompt tokens. Ling-lite-1.5-2507's reasoning came out as the answer:
its template only opens `<think>` in the generation prompt, and the parser wanted both tags in the template. Ring-mini-2.0's
does the same, on every reply. A template that writes the opening tag is now enough. Ling 1.5 has no tools in its template, so
a forced call fails.

## Run 9 - 2026-12-24 10:33

Command: every tiny test of the models the shared changes reach (756), on the CPU and CUDA, then the new ones over code broken
on purpose.

Finding: all 756 pass. Each break fails:

| Broken | Fails as |
|---|---|
| no newline after an image's end marker | 116 prompt tokens for 117 |
| text positions on the MLA layers | another token, off by 8.16 |
| a restored prefix snapshot without KDA's state | another token, off by 3.50, only on CUDA with paged attention and an image chat |
| no expert groups in Ling 2.0 | off by 2.61 |

## Run 10 - 2026-12-24 10:44

Command: `perplexity`, then chats, over a published Sarvam-30B GGUF.

Finding: it did not load: "Token `[30 escaped spaces]` out of vocabulary". llama.cpp's converter writes the added tokens that are
runs of U+2581 as spaces and leaves 465 merges naming the escaped ones. The tiny file has no such token, which is why it passed;
a unit test has one now. With them restored, 143 texts (guides, four scripts, chat markers, calls, runs of spaces) get the
ids of the published tokenizer.json. So do the same texts from the publisher's own GGUF, which calls its tokenizer `llama`,
but for one that holds U+2581 itself.

| Model | Context | PPL ours | PPL llama.cpp | KLD mean | KLD median | Same top token |
|---|---|---|---|---|---|---|
| Sarvam-30B Q4_K_M, 16 of 128 experts cached | 512 | 4.7336 | 4.7105 | 0.0177 | 0.0027 | 95.98% |
| | 3584 | 7.3641 | 7.4855 | 0.0174 | 0.0092 | 94.14% |

Calls, forced calls, results, streams and end tokens work. It reasons with `enable_thinking` false too, though its template
then writes `<|nothink|>`; llama.cpp gets the same reply from the same 24 tokens.

## Run 11 - 2026-12-24 11:45

Command: chats and `perplexity` over the published Ling-3.0-tiny int4 safetensors (compressed-tensors `pack-quantized`).

Question: do published safetensors run, in a format the tiny tests do not cover?

Finding: yes. PPL 6.7156, where the IQ4_XS GGUF has 6.5780 (the two are quantized differently, so no KLD against it is
meaningful); chats, calls and end tokens work. The same greedy request gave two answers. From GGUF the model is bit for bit the
same over five runs of 36 tokens, paged or not, so no state is left behind; the int4 file's logprobs move by 1/16 to 1/8, a step
of bf16 at that size, from the first token on. That is the bf16 path of packed int4, not this model.

## Run 12 - 2026-12-24 11:48

Command: `perplexity` over Ling-3.0-flash-VL IQ2_XXS (36.7 GB), 8 of 512 experts a layer cached.

Finding, twice over:

1. "cached experts cannot run the indexed matvec" at the first decode step, so no chat could answer. The offloaded decode took only
   experts whose gate and up projection have one type; this file has IQ2_XXS gates with IQ3_XXS ups in nine layers. The kernel
   path that runs the two apart was there and strode over `up` by the gate's size. Mixed types take it now. A test with a mix
   fails without it.
2. Mean KLD 0.187, median 0.036, against llama.cpp, ten times the other models'.

The first guess for the second, noise from 2-bit weights, was wrong: our bf16 and CPU runs are 0.024 and 0.033 from our f32 run
(medians 0.0036 and 0.0047), and all three as far from llama.cpp. llama.cpp gives a file with `rope.dimension_sections` its
M-RoPE mode, which pairs a head's first half with its second. The published code pairs neighbours (`rope_interleave`, true by
default in all four VL repositories), as llama.cpp does for the text models, and its converter permutes nothing. The same file
without that one key:

| Context | Reference | PPL ours | PPL llama.cpp | KLD mean | KLD median | Same top token |
|---|---|---|---|---|---|---|
| 512 | as shipped | 4.3801 | 4.4110 | 0.1873 | 0.0360 | 87.25% |
| 512 | without the key | 4.3886 | 4.4225 | 0.0267 | 0.0044 | 96.08% |
| 3584 | as shipped | | 6.7586 | | | |
| 3584 | without the key | 6.1752 | 6.2526 | 0.0280 | 0.0118 | 92.46% |

The longer window shows the weights prefer neighbours as well. llama.cpp is the one at fault here.

## Run 13 - 2026-12-24 12:06

Command: image, text and tool chats over the same file with its projector.

Finding: a drawn picture's three shapes with their colours and places, the number written in it, which of two pictures has
the triangle and the other's colours, a count while thinking: all right. Calls, forced calls, results, streams and a system
prompt work too, at 7.2 GiB with the desktop's 1.4.

## Run 14 - 2026-12-24 12:08

Command: `cargo nextest run` over inference, inference-models-deepseek, -models-other, -nn, -gguf and -quant with `cuda`, narrowed to
these models and every other one the shared changes reach.

Finding: 903 pass. Not run: the whole suite, Vulkan, Metal.

## Run 15 - 2026-12-24 12:43

Command: this branch's diff applied on a master that had gained Hy3, Hy4, HunyuanVL and Step, then the reference scripts of
both sides again.

Question: does one copy of what both sides added (the clamped SwiGLU, the MLA output gate, the experts' activation, the
fixtures' harness) still match the published code of every model?

Finding: yes. Worst logit differences: ling 2.4e-6, ling2 2.6e-6, ling3 7.8e-6, ling3_flash 7.8e-6, ling3_fp8 7.2e-6, sarvam
2.3e-6, hy3 4.4e-6 against llama.cpp. The merged script first dropped the MTP weights Ling 3.0 flash's Python model builds
itself, and it now keeps those. A forced tool call on a template without tools answered 500; it is the client's error, so
it answers 400.

## Run 16 - 2026-12-24 12:53

Command: the same greedy request sent 7 or 8 times to Ling-3.0-tiny-int4 over HTTP, counting the different answers.

Question: why do identical requests to the int4 model differ? A prefix-cache hit splits the prompt differently, so it was the
first suspect.

| Server | Different answers |
|---|---|
| as shipped | 7 of 7 |
| `--prefix-cache-n 0` | 7 of 7 |
| no prefix cache, `CUBLAS_WORKSPACE_CONFIG=:4096:8` | 8 of 8 |
| no prefix cache, `CUDA_LAUNCH_BLOCKING=1` | 7 of 8 |
| no prefix cache, `--dtype f32` | 8 of 8 |
| no prefix cache, `--paged-attn off` | 7 of 8 |
| the IQ4_XS GGUF | 1 of 5 |

Finding: not the prefix cache, cuBLAS, a launch race or paging. A hash of each layer's prompt outputs showed the embeddings,
norms and attention repeat bit for bit, and the routed experts' output is the first to change (layer 3 or 10, varying). A
prompt under 32 tokens and every decode step take the fused decode kernels, whose down projection ran each expert in its own
block and added it to the output with `atomicAdd`: the f32 sum followed the order in which the blocks finished. Every Q4_0,
Q5_0, Q8_0 and Q2_K to Q6_K expert model took that kernel; IQ types take the indexed matvec, which adds in order.

## Run 17 - 2026-12-24 13:06

Command: the down kernel rewritten so that one block runs all of a token's experts for its rows, an expert per warp, and adds
them in routing order. A test repeats one call 32 times and compares bits; then the server runs again; then 500 calls timed.

Finding: the test fails on the old kernel at its first repeat and passes on the new one. The server gives
1 answer of 8 with the prefix cache and without it, paged or not. The two fused decode kernels together, Q4_K, best of 12:

| Hidden, intermediate, top k, tokens | Old, us | 4 rows, 8 warps | 8 rows, 8 warps | 4 rows, 16 warps | 8 rows, 16 warps |
|---|---|---|---|---|---|
| 1536, 512, 8, 1 | 25.3 | 25.3 | 28.2 | 24.2 | 26.9 |
| 1536, 512, 8, 4 | 63.3 | 66.3 | 66.0 | 120.4 | 85.1 |
| 2048, 1536, 4, 1 | 42.5 | 44.3 | 51.3 | 45.9 | 57.4 |
| 4096, 1024, 16, 1 | 147.4 | 159.9 | 176.5 | 169.8 | 226.5 |

4 rows and 8 warps stay: level to 8% slower than the old kernels.

## Run 18 - 2026-12-24 13:20

Command: `cargo nextest run` over the same crates as Run 14 with `cuda` and every tiny model test, then inference-core,
inference-protocol and inference-selection on the CPU, and clippy over the 14 touched crates with and without `cuda`.

Finding: 1081 of 1081 pass with `cuda` and 955 of 955 on the CPU, once the supported-models page was regenerated; clippy is
clean. An expert layer whose gate and up have different types stopped the fused decode at an assertion; it now takes the
indexed matvec, with a test. GPTQ's fallback kernels in `q_gemm.cu` also sum with `atomicAdd` and were left as they are.
Not run: the whole suite, Vulkan, Metal.

## Run 19 - 2026-12-24 16:48

Question: do the `atomicAdd` sums of GPTQ's kernels (`q_gemm.cu`), left in Run 18, make identical requests differ?

Command: read `gptq_cuda.rs` and the kernels, then `cargo nextest run -p inference-quant --features cuda -E
'test(repeated_calls_give)'`: a 4096 to 1024 layer at 2, 4 and 8 bits, 1, 7 and 100 rows, 32 calls each on the 3090.

Finding: every call gives the same bits, because no layer reaches those kernels. `gptq_linear` always repacks 4 and 8 bits
to Marlin, whose thread blocks add their parts in turn (each waits for its slice's index on a lock); 2 and 3 bits are
expanded to F16 for cuBLAS. `gemm_half_q_half_alt` needs 4 or 8 bits outside Marlin and `gemm_half_q_half_cuda_part`
needs `use_exllama`, which every constructor sets to false.

Implication: nothing to fix; the kernels stay as they are and the test stays as a guard. Were they ever called, the order
is not their only fault: they add into an output that is allocated without being zeroed.

## Run 20 - 2026-12-25 01:48

Question: which published Ling 3.x checkpoints carry MTP weights, what does the layer compute, and what can check it?

Command: every inclusionAI Ling-3.x repository's `config.json`, safetensors index and shard headers (no weights), the
published `modeling_bailing_moe_v3*.py`, vLLM 0.34's `bailing_moe_v3_mtp.py` and llama.cpp's `graph_mtp` for Ling.

Finding: one layer at `model.layers.{num_hidden_layers}`, and no embedding or output head of its own.

| Checkpoint | MTP layer | `num_nextn_predict_layers` |
|---|---|---|
| Ling-3.0-flash with its base, Fin and Sante siblings; also fp8, fp4, int4 | 42 | 1 |
| Ling-3.0-tiny-base, -base-30T, -base-midtrain | 24 | 1 |
| Ling-3.1-flash, its base and Sante sibling (fp8, MXFP4) | 72 | 1 |
| Ling-3.2-air (VL, fp8) | 42 | 1 |
| Ling-3.2-flash (VL, fp8) | 72 | absent; the README says the weights are there and off by default |
| Ling-3.0-tiny, -fp8 | none | 0 |
| Ling-3.0-tiny-int4 | none | 1 |
| Ling-3.0-flash-VL and its fp8, fp4, int4, LingSante-3.1-air-VL | none | |

Tensors: `eh_proj [h, 2h]`, `enorm`, `hnorm`, `final_layernorm`, then the names of a full-attention MoE layer (`attention.*`
with `g_proj`, `mlp.*`). BF16 in the plain ones; the fp8 files scale `eh_proj` in 3.0-flash and keep it BF16 in 3.1 and 3.2.

The three implementations agree: `eh_proj(cat[enorm(embedding of token p+1), hnorm(state of p after the stack's norm)])`,
a gated rotary MLA layer over the MoE, always full attention, with K/V of its own at the target's positions, then
`final_layernorm` and the shared `lm_head`. The normed output is what the next chained draft reads. The SwiGLU limit lists
have one more entry than the stack has layers, the MTP layer's (10 in 3.2-flash). The VL model hands the layer the same
rotary tables as the stack, images' rows and columns included.

Implication: the shared DeepSeek head fits with `final_layernorm` and `attention` for names. KDA's state has no positions to
trim, so rejected drafts are undone by replay, as in GLM-5.3-Flash. An absent `num_nextn_predict_layers` counts as one layer
when `--mtp` asks, and a checkpoint without the weights stops the load. llama.cpp is the runnable reference: its server has
to take the drafts of a trained tiny head. The one small checkpoint with the layer is Ling-3.0-tiny-base (16 GB in BF16).

## Run 21 - 2026-12-25 02:26

Question: does our MTP layer draft what the references draft, for text and after images?

Command: `scripts/published_tiny_reference.py ... --only ling3_flash` and `scripts/small_vlm_tiny_reference.py --only
ling3_vl`, which add a trained MTP layer to the two tiny checkpoints; then `cargo nextest run -p inference --test
integration` on `ling3*` and `mtp_heads_draft_as_trained`, without and with `cuda`.

Finding: 600 training steps left Ling's text head short (loss 9.2, a wanted token 2.1 behind), so it trains for 3000: the
drafts lead by 2.58, and llama.cpp's server takes 16 of 16 with the same tokens. The stack's reference logits did not move.
For the VL model the published layer is the reference: with an image before them its drafts lead by 4.1, and trail by 4.4
when every token is a position of its own. All drafts are taken by us on CPU and CUDA, from safetensors, GGUF and UQFF.

The first VL run failed outright: a drafted answer left the plain one. `ImagePromptProcessor` called every step after the
prompt a plain decode, so the KDA layers kept nothing to go back to when verifying. It now asks for staged drafts as the
other processors do. This reaches every image model on that processor. The only other one there that keeps a recurrent state
and takes drafters is MiniCPM-V over Qwen3.5: its verify steps had the same wrong label, and no test of ours drafts with it.

Breaks, each failing `ling3_answers_the_same_with_refused_drafts` or `ling3_vl_drafts_after_images`: no rewind of the KDA
state (another answer), no image planes (2 of 3 drafts taken), plain decode for verify steps (another answer), `enorm` and
`hnorm` swapped (9 of 24 taken). With both norms drawn near 1 a swap would hardly show, so Ling's are drawn uneven. An
attempt to swap them through `MtpSpec` changed nothing: the shared DeepSeek builder names the two itself.

Implication: UQFF, GGUF, images and host-offloaded experts (Q8_0 copies, a cache of 2 slots, CUDA) all draft. `--mtp` on a
config with 0 layers, or with a layer whose weights are missing, stops the load with a message.

## Run 22 - 2026-12-25 02:37

Question: does a published checkpoint draft well, and is its answer the plain one?

Command: `inference serve --format gguf` (dev build, `cuda`) on a Q4_K_M GGUF of Ling-3.0-tiny-base (4.7 GiB), RTX 3090,
four greedy completions of up to 384 tokens, `--mtp` (1 draft) against none.

Finding: 661 of 687 drafts taken (96%); 193 to 196 tok/s against 143; 6.6 GiB in use against 6.2. Three answers are the same
over all 384 tokens. The fourth parts at token 22, where the first two candidates are 0.04 apart.

One candidate there had moved by 0.37, so the top candidates' largest move per token was compared over 200 tokens:
| | p90 | largest |
|---|---|---|
| plain decode against the same tokens as a prompt | 0.09 to 0.14 | 0.37 |
| 1 draft against plain | 0.09 to 0.13 | 0.37 |
| 3 drafts against plain (299 of 867 refused) | 0.07 to 0.10 | 0.36 |

The moves do not grow along an answer. Implication: rounding between kernels, not a state left wrong by refused drafts.

Seen beside it, with and without `--mtp`: stopping the server logs `step - Model failed with error: flashinfer_mla_decode
metadata for 1 rows has request indices [2] ...` once, after the last answer. Not looked into.

## Run 23 - 2026-12-25 03:13

Command: `inference serve --format gguf` on the Ling-3.0-tiny-base Q4_K_M GGUF (RTX 3090), three completions of one prompt of
40 repeated sentences, then SIGINT; `kimi_linear_tiny::a_prompt_chunk_of_one_token_scores_as_one_chunk_on_cuda`.
Question: what runs an MLA decode with `request indices [2]` for one row?

- Not the shutdown. Before the fix all three completions fail with that error and the client gets a 500; nothing is logged at
  the stop. The tiny test fails too ("The model failed to process the request").
- The step is a prompt step of one token. MLA layers take it through the decode kernel, which reads one unsplit tile a row.
  The metadata of decode steps plans that for the standard backend, but a prompt step's still planned tiles of 256 tokens of
  K/V, so any row holding more than 256 tokens had two or more.
- A prompt step has one token when a prompt chunk or a prefix cache hit leaves one: hybrid models (Ling 3, Kimi-Linear) end a
  chunk at the last full block, so there a prompt one token longer than its blocks is enough.
- The error seen "once, after the last answer" was most likely the prefill of the finished reply, which the engine queues when
  a reply ends and whose answer nobody reads. Inferred from the code, not watched.
- Both builders now share `decode_tiles`. After it the three completions answer, the log has no error, and the test's
  answer after a one-token chunk is that of the whole prompt.

## Run 24 - 2026-12-25 03:31

Question: Run 21's label fault also reached MiniCPM-V over Qwen3.5. Does drafting with it leave the answers alone now, and
which other models that read media keep recurrent state and draft?

Command: `small_vlm_tiny::minicpmv_answers_the_same_with_refused_drafts` (an external DFlash drafter of random weights, 3
drafts, 24 tokens, prompts with and without images), then the same with `image_prompt.rs` calling a verify step a decode.

- With the label right the answers are those without drafts, and every prompt has refused drafts. With it wrong the first
  drafted request fails ("The model failed to process the request"), so the fault gave errors rather than wrong text.
- MiniCPM-V's config can also turn on Qwen3.5's own MTP head; the tiny checkpoint has no weights for one, so only the external
  drafter is tested.
- The others, all through `recurrent_batch_kind_for_input`: Qwen3.5 / 3.6 VL and EXAONE 4.5 (one processor, tested on the GPU
  after an image), Qwen3.8-Flash-Next VL (the same processor, no test until `flash_next_dflash_keeps_greedy_output`),
  GLM-5.3-Flash VL, Inkling 2 VL and Ling 3 VL (tested after images).
- Nemotron Omni, Granite 4 Vision, Granite Speech, LFM2-VL, LFM2-Audio, Kimi K3 VL and the ASR models with recurrent layers label
  a step prompt or decode only, and take no drafter.

## Run 25 - 2026-12-25 04:10

Question: do the two drafting tests of Run 24 hold on the GPU?

Command: `minicpmv_answers_the_same_with_refused_drafts` and `qwen_vl_tiny::concurrent_cases` with `cuda`, in F32, first with a
drafter of one full-attention layer, then of one sliding layer (window 32), then with the verify label wrong.

- With the full-attention drafter both failed, for reasons that are not the label:
  - Qwen3.8-Flash-Next: "cache shape [189, 1, 32, 16] incompatible with key [5, 1, 64]". The drafter's paged layers start at
    `paged_first_layer: self.cfg.num_layers` (`qwen3_5/speculative.rs`), which is where the QSA indexer's own auxiliary layers
    start (`qsa_cache_layers_at`), so the drafter writes into the indexer's. Not fixed.
  - MiniCPM-V: "fattn takes f16, bf16, fp8 e4m3 or quantized (u8) K and V", got F32. A full-attention drafter's paged layers
    do not run in F32. Not fixed; F32 is a test's dtype, and other dtypes were not tried here.
- With the sliding drafter, which keeps its K/V in a pool of its own, both pass. The tests use that one, so neither covers a
  full-attention drafter.
- With the label wrong MiniCPM-V and the Qwen3.5 MTP cases fail to process, and Flash-Next answers with other tokens.

## Run 26 - 2026-12-25 08:08

Question: do the published Ling 2.6 and Ling VL take video, and how does it differ from several images?

Command: configs, templates and code of the repositories, read; then `scripts/small_vlm_tiny_reference.py --only ling3_vl` with two
chats over videos added, and `ling3_vl_answers_as_published`.

Finding: Ling 2.6 (flash and 1T) is a text model without a processor, so its refusal stays. All four Ling VL repositories take video:

- The same tower, projections and centered positions as an image. Two frames go in as one temporal patch, the last one twice where
  their number is odd.
- `<|video_start|>`, then for each pair `<0.2 seconds><|vision_start|>`, its tokens and `<|vision_end|>`, then `<|video_end|>`. No line break
  after a pair, where an image has one. The time is the mean of the pair's.
- Two frames a second, at most 32, evenly from the first to the last. The frames' size depends on their number (4718592 pixels in
  all, a pair counting once) and is resized by OpenCV's cubic filter, which does not smooth when it shrinks.

| Chat | Largest difference of a log-probability |
|---|---|
| a video, our resize adding the taps first to last | 6.6e-3 |
| the same, last to first as OpenCV does | 9.3e-5 |

The first differed in one or two values of 147456 a frame, by one level: the order of a sum of four floats decides a tie. OpenCV's IPP
build rounds about 5% of the values the other way, so the script turns it off.

Not covered: their second way to pick frames (`VIDEO_FETCH_VERSION=v2`, by how much the picture changes), which is off by default.

## Run 27 - 2026-12-25 09:11

Command: the `ling3_vl` tests and `image_sizes_tiny` with `cuda`; then `ling3_vl_answers_as_published` with
`INFERENCE_RS_CPU_KV_F32=0`.

Question: the first video chat is off by 0.12 on CUDA (0.107 with paged attention), over the 0.06 allowed. A fault or rounding?

Finding: rounding. The CPU is within 9.3e-5 with an f32 K/V cache, and off by 0.17 on the same chat once only that cache is
f16; the other chats stay under 0.04 both ways. The least of the script's mistakes moves an answer by 10.4.

Implication: this fixture gets a CUDA limit of 0.25. The image-size sweep now lists it as reading video, and it answers every size.

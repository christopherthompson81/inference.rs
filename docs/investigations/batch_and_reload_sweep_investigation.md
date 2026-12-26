# Batches and UQFF reloads over every tiny checkpoint

Two sweeps over the tiny generative checkpoints: a request beside others against the same request alone
(`batches_tiny`), and a Q8_0 UQFF against the model that wrote it (`uqff_reload_tiny`). Both take their models from
`tiny_models.rs`. UQFF has no unquantized type; a Q8_0 write still stores the layers its predicates leave out as they
are, so it covers both.

## Run 1 - 2026-12-25 08:41

`cargo nextest run -p inference --test integration -E 'test(/^batches_tiny::/) | test(/^uqff_reload_tiny::/)'`, models
loaded through the auto-detecting `ModelBuilder`, the long request read from a stream. Which models answer otherwise in a
batch, and which UQFFs do not come back?

80 batch faults and 17 reload faults, most of them the harness's:

| what | finding |
|---|---|
| `long` differs on 36 models | a stream has no chunk for a step that adds no text, so that step's log-probability is not sent; the steps it does send agree. A streaming matter, not a batch one: the sweep only takes "decoding has begun" from a stream |
| `gemma4`, `llama4` media | these tiny checkpoints have no tower |
| `mamba2` does not load | the auto-detecting loader reads `config.json` without the reader for bare `Infinity`; the text loader has it |
| `dots3` does not load | detected as `dots3_note_mm`, though its `vision_config` has only `adapter_out_dim` |
| `mistral_small4` does not load | FP8 tensors looked for under other names; the multimodal loader reads it |

The last three are loader faults outside the sweeps. The sweeps load by kind from here on.

## Run 2 - 2026-12-25 08:44

The same command, loading by kind, all requests but the herald not streamed. Batches: no fault in any model, paged or not,
which has to be shown to mean something (Run 3). Reloads: 13 faults, none a wrong answer.

| models | the load says | cause |
|---|---|---|
| glm4, glm4v, glm_ocr, plamo3 | writing: duplicate tensor key `mlp.gate_up_proj.weight.format` | the fused gate and up projection is loaded as two layers of one name |
| mamba, mamba2, falcon_mamba, nemotron_h, nemotron_h_puzzle | reading: no `backbone.norm_f.weight` | the residual tensors are written under other names |
| kimi_k3_text | reading: no `language_model.model.norm.weight` | the same |
| inkling2, inkling2_text | reading: no `input_layernorm`, no vision embeddings | residual tensors left out |
| nemotron_omni | reading: no `patch_generator.pos_embed` | the towers left out |

## Run 3 - 2026-12-25 08:50

The reload sweep after five fixes: no fault left. A UQFF is written with the fused gate and up projection whole (it reads
back in halves as before); the hybrids and Kimi K3 name their residual tensors by the prefix they loaded from; Inkling 2 and
its vision tower, and Nemotron Omni's vision and sound towers, list theirs.

## Run 4 - 2026-12-25 09:04

Can the sweeps fail? Four temporary breaks, 167 models:

| break | seen in |
|---|---|
| rows of a CUDA step's logits reversed | nothing: that path never runs on the CPU, a break in the wrong place |
| a step's logits handed to its sequences in reverse | all 167 models; paged, 163 in `short` and `late`, 164 in `long`, 60 in `media`; unpaged, 137 in `short` |
| every row of a decode step at the first row's position | 130 models; the 37 left take no positions or make their own (state-space models, M-RoPE) |
| the last residual tensor left out of a UQFF | 166 models; `olmo` has none, its norms have no weights |

Unpaged, only prompts of one length share a step, so the other requests there run in turn, and the herald stream has the
short prompt's length but not its tokens: with the same tokens the swapped rows would have been equal.

## Run 5 - 2026-12-25 09:21

The batch sweep on the 3090, paged, four models at once: 10.6 s, 2.2 GB in use at the peak with the desktop's 1.1 GB.
Does the GPU's batching change an answer?

166 of 167 models agree within 1e-3. `glm_moe_dsa_fp8` is off by 2.6e-2 in `short`, the same tokens, the same in five
further runs.

## Run 6 - 2026-12-25 09:23

That model alone, answering a prompt by decoding and by prefilling the same tokens. Is it the batch, or its rounding?

| `glm_moe_dsa_fp8` | decode against prefill, alone | beside a prompt of its length | beside a long prompt |
|---|---|---|---|
| CUDA, paged | 1.1e-2 to 2.3e-2 | 4.8e-7 | 2.6e-2 |
| CUDA, unpaged | 1.0e-2 to 3.5e-1 | 0 | 0 |
| CPU | 6e-5 to 5.9e-4 | 0 | 0 |

Its rounding: the FP8 kernels read and write BF16 (its own test allows 1.5e-1 from the CPU for that), and rows of
unequal length take another path than a lone row. It gets a tolerance of 5e-2 on CUDA; the others keep 1e-3.

## Run 7 - 2026-12-25 09:28

Both sweeps with the final tree: the batch sweep 12.6 s on the CPU and 9.7 s on CUDA, the reload sweep 6.5 s, no gaps.

Left open, outside the sweeps:

- `image_sizes_tiny::a_medium_the_model_does_not_read_is_refused` fails on this branch: Ling 3.0 VL reads videos now, and
  the test's `VIDEO_MODELS` does not list it.
- Nemotron Transcribe writes a UQFF without its audio tower, as Nemotron Omni did. It has no tiny checkpoint to show it.
- An FP8 layer on cuBLASLt (compute capability 8.9 and up) scales its inputs by one factor for the whole batch, by the
  code: a request's rounding would depend on its neighbours there. A 3090 does not take that path.
- The auto-detecting loader fails on three of the checkpoints (Run 1), and streams leave out the log-probabilities of
  steps that add no text.

## Run 8 - 2026-12-25 10:10

The leftovers of Run 7: is each our fault, and what do the published repositories have?

| what | published | change |
|---|---|---|
| `mamba2` | Mamba-Codestral's `config.json` has the bare `Infinity` | the auto-detecting loader reads configs as the others do |
| `dots3` | dots3-note's has whole tower configs, and towers | the fixture's alone: it named two towers it does not have, and no longer does |
| `mistral_small4` | Mistral Small 4 has the same class, text type and FP8 names, so it failed too | detection stopped at `mistral3` for the class, where the multimodal loader goes on to the text model's type; it is now asked |
| streams | vLLM sends a chunk for every token, its text empty if need be, with its log-probability, the end token's too | the same here, for completions and chats |
| Nemotron Transcribe | | the audio encoders and the word timestamp head are listed; a tiny checkpoint joins both sweeps |

The batch sweep compares its stream too now. All pass. With the five changes undone: the three models do not load, Nemotron
Transcribe's UQFF misses `w_qkv.weight`, and 84 streams (42 models, paged and not) come out short.

What stays different from vLLM: the tokens of a stop string that ended a request are not in the stream's log-probabilities.

## Run 9 - 2026-12-25 10:57

Command: the CUDA batch sweep's requests ten times over each FP8 and MiMo model, printing each request's difference.

Question: the full suite failed once on `mimo_v2_fp8 paged stream`, off by 1.2e-3 against 1e-3. A batch fault or rounding?

Finding: rounding. `mimo_v2`, the same architecture in F32, stays within 1.4e-6 on every request; `mimo_v2_fp8`'s stream moves by
7.4e-4 to 1.2e-3 in all 11 rounds and its other requests by 7.2e-7 at most. Its FP8 kernels work in BF16, whose steps are 4e-3
of a value. The seven other FP8 models stay under 7e-4, but for `glm_moe_dsa_fp8` (3.2e-2, its limit is 5e-2).

Implication: `mimo_v2_fp8` gets a CUDA limit of 5e-3.

## Run 10 - 2026-12-25 10:28

`cargo nextest run -p inference --test integration --features vulkan -E 'test(/_on_vulkan$/) & ...'`: three sweeps on
the 3090 through Vulkan, paged, four models at once: batches (also against the CPU's F32 scores), a kept prefix, and
prompts read in chunks of 8 and 13 tokens against whole. Which models does Vulkan answer otherwise?

| sweep | wall | faults |
|---|---|---|
| batches | 20.0 s | 253 |
| chunks | 29.7 s | 1220 |
| kept prefix | 7.8 s | 200 |

No model is refused at load. Requests fail or are wrong by whole tokens, in 54 cases with a server error, among them
models that answer when the device is theirs alone. That points at the models sharing the device, not at the models.

## Run 11 - 2026-12-25 10:50

The chunk sweep on the CPU, with a later chunk's positions restarted at 0 on purpose. Does it notice?

It passes, with the break and without it, alone and beside others. The scheduler reads a prompt in chunks on CUDA and
Vulkan only, so `with_max_prefill_chunk_tokens` does nothing on the CPU and the sweep compared a prompt with itself.
At 10:54, with that gate forced open, the CPU's chunks score as the whole prompt for all 167 models (162 s). The CPU
sweep is dropped; the chunk sweep runs on the GPUs.

## Run 12 - 2026-12-25 10:57

A Vulkan capture (a decode step recorded once and replayed) belonged to the stream, which every engine of a process
records on. While one engine captured, another's work landed in its capture and never ran, or was refused. The capture
now belongs to the thread that began it; other threads' work on the stream is submitted as usual. The kit's device
tests: 62 pass with a new one, `a_capture_leaves_other_threads_work_alone`; `a_work_probe_names_the_work_that_bounds_a_kernel`
timed out beside the other work on the machine and passes in 3.3 s at 12:10.

## Run 13 - 2026-12-25 10:58 and 11:10

The three sweeps again, as they are and with `INFERENCE_VULKAN_NO_COOPMAT=1` (exact f32 products in place of the matrix
cores' f16 ones). What is left, and how much of it is rounding?

| | batches | chunks | kept prefix |
|---|---|---|---|
| matrix cores | 18.4 s | 37.6 s | 8.8 s |
| without | 13.9 s | 31.1 s | 8.0 s |

`deepseek_v3`, `minicpm3` and `mimo_v2_flash` fail every request. Without the matrix cores only six models are left past
1e-3 in chunks (`dots3` 2.3e-1, `glm_moe_dsa_fp8` 1.2e-1, `glm_moe_dsa` 1.3e-2, `hy4` 3.8e-3, `deepseek_v32` 1.7e-3,
`deepseek_v4` 1.0e-3) and one with a kept prefix (`dots3` 5.6e-2), so the rest was the matrix cores' rounding. The sweeps
run without them, to hold the engine to 1e-3. `deepseek_v32`, `glm5_next`, `glm_moe_dsa` and `glm_moe_dsa_fp8` refuse the
kept prefix's 75-token prompt: their configs end at 64. They get one of 40.

## Run 14 - 2026-12-25 11:14

Every model's answers written out per setting and compared with the CPU's in F32. Where does a drift come from?

| Vulkan setting | off the CPU |
|---|---|
| unpaged, no matrix cores | within 1e-4, but for the rows below |
| `mimo_v2_fp8` | 4e-3, its FP8 kernels |
| `qwen3_vl_moe`, `small_vlm/lighton_ocr3`, `small_vlm/ling3_vl` with a picture | 1e-1, 2e-1, 9e-1; an F32 tower: 2e-5 to 2e-4 |
| `glm5_next`, `glm5_next_vl`, the long prompt's step 3 | 8e-2, 1e-1; CUDA 8e-2 too |
| paged, no matrix cores | mostly up to 4e-2, and whole tokens for `smallthinker` and `small_vlm/ling3_vl` |

- The tower: Vulkan runs it in BF16 by design. The CPU with a BF16 tower drifts by 1e-2 to 3e-1 as well.
- `glm5_next`: its sparse attention cuts scores to 0 and keeps some of the equal ones, which the sorts order otherwise.
- Paged: the cache is F16. The CPU with an F16 cache against an F32 one drifts by the same amount model by model
  (`olmo` 2.7e-2, `kimi_k3_text` 6e-2, `dots3` 1.1e-1), and `smallthinker` answers with the same other token.

## Run 15 - 2026-12-25 11:19

The models that failed, one at a time, with warnings on. Each a fault of its own:

| models | cause | change |
|---|---|---|
| `llama4` | a prompt's first chunk ignored the chunk masks and attended over a plain window: wrong past `attention_chunk_size` tokens (8192 in published models) | the masked prompt goes to SDPA |
| `mimo_v2_flash` | paged decode refused 16 query heads of 192 over one KV head | the query heads are summed in two parts |
| `deepseek_v3`, `minicpm3` | heads of 12, where the paged kernels take multiples of 8 | loads without PagedAttention, with a warning |

At 11:21 all four match the CPU.

## Run 16 - 2026-12-25 11:35

CUDA's chunk sweep (run at 11:12: 32.8 s, 100 models past 1e-3, `sarvam_mla` 3.1e-1) against the CPU's scores. Is a
chunk wrong, or the whole prompt?

The chunked answers are the closer ones: `apertus` 3e-4 off the CPU in chunks and 2e-2 whole, `olmo` 8e-3 and 1e-2,
`sarvam_mla` 1e-3 and 3e-1. A whole prompt runs on the half-precision fused attention, a later chunk on the paged one.
Nothing to fix; CUDA's paged path stays as it is.

## Run 17 - 2026-12-25 11:43

`mimo_v2` and `mimo_v2_flash` beside others are wrong from the first token on Vulkan. Attention alone, layer by layer:
off by 4.7 with a batch of 3 and one KV head, exact with a batch of 1 or with two KV heads. `Tensor::contiguous` leaves a
transposed tensor as it is when the stray stride is on a dim of one, and Vulkan's matmul took its batch stride from
that dim. It now skips dims of one. After it both models are within 2.3e-3 (11:46).

## Run 18 - 2026-12-25 11:49

`flash_next` and `flash_next_vl` part from their own answer at a decode step beside others, and not with
`INFERENCE_VULKAN_REPLAY=0`. Ruled out: the replay's one-token lookahead, the batched captures (with either off the
fault stays), and the state pool growing (it does not). Leaving out the captures of a lone sequence fixes it.

A lone sequence's recurrent layers work on its row of the state in place, so the capture holds that row's offset. The
sequence that decoded alone after the others had finished sat in slot 2, and replayed slot 0's capture: it read and
advanced another sequence's state. The slot is now part of what a capture is found by. At 11:50 both models pass.

## Run 19 - 2026-12-25 11:51 to 11:58

What is still over the tolerances, against Run 14's drift between an F16 and an F32 cache on the CPU:

| sweep on Vulkan | models past 1e-3 | not covered by the F16 cache's own drift |
|---|---|---|
| batches | 38 | none but `smallthinker`, whose expert flips on the CPU too |
| chunks | 7 | none |
| kept prefix | 4 | none |

Two whole-token differences needed more than sizes, so the router's scores were printed:

- `small_vlm/ling3_vl`, step 3: experts 4 and 11 score 1.01092 and 1.01043 on the CPU, and change places on Vulkan.
- `sarvam_mla` on CUDA: experts 3 and 7 are 2.4e-4 apart in one row of the whole prompt, and change places in chunks.

`llama4` keeps no prefix: its loader takes no prefix cache.

## Run 20 - 2026-12-25 11:59 to 12:03

With tolerances per model and flips on the gap lists, six models at once on Vulkan and the chunk sweep down to three
loads a model (whole, chunks of 8 alone, chunks of 13 beside others):

| sweep | Vulkan | CUDA |
|---|---|---|
| batches | 14.1 s | 9.5 s |
| chunks | 17.9 s | 18.3 s |
| kept prefix | 7.9 s | the test there before, 8.4 s |

## Run 21 - 2026-12-25 12:03

Broken on purpose, does each sweep fail?

| break | seen in |
|---|---|
| a later chunk's positions restart at 0 | chunks: 144 models on CUDA; chunks and kept prefix on Vulkan: 136 |
| two rows of a step's logits swapped | batches on Vulkan: 164 models |

The models left take no positions or make their own, as in Run 4.

## Run 22 - 2026-12-25 12:06

The Vulkan sweeps once with the matrix cores on, a user's default. No request fails. Past 1e-1 are `sarvam_mla` (3.2e-1),
`inkling2` with a clip or picture (2.2e-1), `small_vlm/minicpmv4_7_moe`, `minimax_m3_vl` and `kimi_k3_text`; and
`deepseek_v4_vl`, `glm_moe_dsa`, `kimi_k3_text` and `small_vlm/ling3_vl` part by a token. All are within
their tolerances without the cores. They are mixtures of experts, so flips are likely, but only `ling3_vl` and `sarvam_mla` were looked at.

## Run 23 - 2026-12-25 12:09 to 12:13

The device tests of the kernel kit, `inference-vulkan`, `inference-tensor` and `inference-nn` for captures, replays and
paged attention (199, then 336 with every attention, decode and matmul test, then 188). Why did no test show that decode
refuses 16 heads of 192? `every_decode_attention_build_matches_its_reference` skipped what the op refuses. It now has
that head size, and an F16 cache may refuse only 9 query heads a KV head, which split unevenly. It passes; so does all
the rest. Quantized and F32 caches have builds missing at 192 for some shapes, which it still skips.

## Run 24 - 2026-12-25 12:17 to 12:26

All sweeps with `image_sizes_tiny` and the tests of the models the fixes touch (Llama 4, gpt-oss, Gemma 4, MiMo V2,
Flash-Next, Qwen3.5, GLM 5 Next), each build in turn. Clippy with `-D warnings` is clean without features, with `cuda`
and with `vulkan`.

| build | tests | batches | chunks | kept prefix |
|---|---|---|---|---|
| CPU | 50 of 50 | 6.3 s | | 4.7 s |
| Vulkan | 57 of 57 | 19.2 s | 20.9 s | 10.1 s |
| CUDA | 55 of 55 | 9.7 s | 19.1 s | |

3.8 GB of VRAM in use at the peak, with the desktop's 1 GB. The chunk sweep is at its limit of 20 s, so it decodes a
step less, and Vulkan runs eight models at once.

## Run 25 - 2026-12-25 12:44 to 12:56

The Vulkan and CUDA sweeps beside another build and test run, which kept all cores busy. Do they hold when requests
meet in other steps?

Not at first: `smallthinker paged late` agreed with its own answer, so its gap counted as closed. Whether its expert
flips there depends on which requests share the step. That case, and `sarvam_mla other beside others` on CUDA for the
same reason, are now left out rather than listed as gaps; the flips of a request alone stay on the lists. After that
the Vulkan sweeps pass five times of five and the CUDA ones three of three.

| sweep | machine quiet | busy |
|---|---|---|
| batches, Vulkan | 15.5 and 17.6 s | 27 to 43 s |
| chunks, Vulkan | 17.1 and 17.8 s | 36 to 49 s |
| kept prefix, Vulkan | 8.3 and 9.2 s | 11 to 29 s |
| batches, CUDA | 9.4 to 10.4 s | |
| chunks, CUDA | 18.5 to 22.5 s | |

Six models at once on CUDA (12:57) are no faster: 20.2 and 22.8 s for chunks, 12.3 s for batches. It stays at four.

## Run 26 - 2026-12-25 18:03

The blockwise FP8 GLM model on CUDA: its mean KL divergence is 0.16 from the CPU's when the model is loaded whole
(about 0.01 is the score itself), while the layer stream is within 5e-4. Is that BF16 rounding a random router
amplifies, or a fault? One layer at a time, against the CPU's scores of the same tokens:

| layers | sparse attention off, whole | sparse attention on, whole | on, streamed |
|---|---|---|---|
| 1 | 1.7e-3 | 6.4e-2 | 2.0e-4 |
| 2 | 4.2e-3 | 1.4e-1 | 2.6e-4 |
| 3 | 8.1e-3 | 1.2e-1 | 3.2e-4 |
| 4 | 1.7e-2 | 1.6e-1 | 5.1e-4 |

The first layer is dense, so it is not the experts. A trace of the linears shows the whole model's activations are F32
and go through the FP8 matmul; the stream makes no FP8 matmul at all, as it dequantizes the layers it loads.
`fp8_blockwise_matmul` had kernels for F16 and BF16 only, so it rounded F32 activations to BF16, summed in F32,
rounded the sum to BF16 and gave it back as F32. The sparse attention's top-k then picks other tokens.

So it is a fault: an F32 model computed every FP8 linear in BF16. The kernel now has an F32 instance. One layer whole:
2.0e-4, as streamed. A kernel test holds the product to 1e-6 of its largest entry; BF16 leaves about 2e-3.

What it was hiding, every FP8 model included:

| check, on CUDA | allowed before | now |
|---|---|---|
| chunked prompts: Kolibri, Laguna, Ling 3, MiniMax M2 | 5e-2 | 1e-2, as every model |
| chunked prompts: GLM, Spark 2.5 | 2e-1 | 1e-2 |
| beside other requests: GLM; MiMo V2 | 5e-2; 5e-3 | 1e-3 |
| kept prefixes, all | 1.5e-1 | 5e-2 |
| streamed against whole, all | 1e-3 of the CPU | 1e-4 of CUDA's whole model |
| GLM against transformers, F32 | 1.5e-1 | 1e-2 (1.9e-3 seen) |
| MiniMax M2 against transformers, F32 | 5e-2 | 1e-2 (3.2e-3 seen) |
| published configs and small vision models | 1.5e-1, 2.5e-1 | 2e-2, 6e-2 |

A model loaded in BF16, the usual way to serve one, has BF16 activations with or without this and is unchanged.

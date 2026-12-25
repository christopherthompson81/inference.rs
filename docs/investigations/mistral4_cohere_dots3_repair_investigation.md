# Mistral Small 4, the Cohere models and dots.llm1 / dots3-note against their published checkpoints

These were written from papers and configs, tested on synthetic checkpoints in the layout the code expected, and merged
without a run of their published weights. This log follows making each one answer as published, with an outside reference
for every claim. It continues `mid_vlm_repair_investigation.md`. Until run 9 the times are those of the files the runs wrote.

## Run 1 - 2026-12-24 02:48

**Question**: what does the published Mistral Small 4 hold that our port does not read?

**Commands**: the published configs, chat template and `safetensors` headers (index and range reads of the headers), beside
those of two published FP8 mixture-of-experts checkpoints of Qwen's, against our loader.

**Findings**:
- The stacked expert codes have their scales beside them as `experts.gate_up_proj_scale_inv` and `experts.down_proj_scale_inv`.
  We looked for `gate_up_proj.weight_scale_inv`, found none, and read the codes as weights.
- The stacks are `[experts, 2 * intermediate, hidden]` and `[experts, hidden, intermediate]`. We expected them transposed.
- The FP8 linears of the vision tower and the head are not quantized, and neither is the embedding.
- The text model is under `language_model.model`, the head beside it, the tower is Pixtral's with a patch merger.

**Implication**: the FP8 reader changes for every stacked FP8 checkpoint, so it keeps both orientations, told apart by the
down projection's shape. The vision path is Mistral 3's, which LightOnOCR has too: one implementation for the three.

## Run 2 - 2026-12-24 02:56

**Question**: can Transformers be the reference for the FP8 file?

**Command**: a tiny checkpoint with the published names and dtypes, read by `Mistral3ForConditionalGeneration` with
`dequantize=True`.

**Findings**: Transformers dequantizes the linears and leaves the stacked experts' scales unread, with a warning in its load
report. The reference therefore gets the experts' weights from the same codes and scales, multiplied out by the script.

## Run 3 - 2026-12-24 03:15

**Question**: does llama.cpp's pair agree?

**Command**: `scripts/small_vlm_tiny_reference.py --only mistral_small4`, which converts the checkpoint too.

**Findings**:
- The architecture is `mistral4`, DeepSeek 2's tensors with an adjacent rotary. We had bound it to `deepseek2`.
- The converter leaves the query temperature (`llama_4_scaling_beta`) out of the file, and llama.cpp then runs without it.
  Past the original context the two differ.
- LightOnOCR's fixture is the same, byte for byte, after the shared Pixtral class.

**Implication**: the config read from the GGUF takes the published temperature when the file has none.

## Run 4 - 2026-12-24 03:16 and 03:22

**Question**: does the port answer as Transformers does?

**Command**: `scripts/local_ci.sh --tests --cuda` filtered to `mistral_small4`, `lighton_ocr` and `mistral4`.

**Findings**:
- First run: images differed, as the tower's resize was not Pillow's. Fixed.
- Second run: from the FP8 file and from the GGUF pair, paged and not, alone and together, the CPU is within 8.0e-5 and CUDA
  within 0.0566 of Transformers' log-probabilities. Images are cached and prompts reuse their prefix.
- Quantizing the FP8 checkpoint on load stopped at the embedding: "missing FP8 weight scale". The published embedding is
  plain, in an FP8 checkpoint. It is now read as such.

## Run 5 - 2026-12-24 03:20

**Question**: what do the published Cohere checkpoints hold, and which of the audit's reports are real?

**Commands**: the configs, tokenizers and headers of Command R, R+, R7B, A, A Vision, A Plus and North Mini Code, from ungated
copies where the original is gated, against our model; then `scripts/published_tiny_reference.py` for four tiny ones.

**Findings**:
- The rotary pairs are adjacent. Ours were half-split.
- The layer norm has no bias and the q and k norms of R+ are one row for each head, `[8, 128]`. Ours read others.
- R7B's config names no layer types, only `sliding_window_pattern` 4. Global layers have no positions.
- Cohere 2's experts are chosen by the sigmoid of the router, or its softmax, and the shared ones are averaged with them.
- Paged attention was off, and a batch took the first sequence's position.
- Transformers and llama.cpp agree: 6.9e-7 (Cohere), 2.3e-6 (Cohere 2), 1.1e-5 (the mixture of experts), with the same tokens.
  llama.cpp reads R+'s norms only in a model of 64 layers or more, so that one has Transformers alone.

**Implication**: all of them are the shared decoder with three additions: the two kinds of norm, sigmoid routing and an
averaged shared expert.

## Run 6 - 2026-12-24 03:31

**Question**: what does Command A's vision path do?

**Command**: `scripts/small_vlm_tiny_reference.py --only command_a_plus`, from the published config, processor and template.

**Findings**:
- SigLIP over up to 12 tiles with a thumbnail last, a pixel shuffle, and a gated projector whose second half is the gate.
  Each tile's patches are followed by a line break token.
- Ours had a text-only processor, and could not take an image.
- The reference moves by 2.1 to 11.8 for each of the mistakes the script makes on purpose.
- llama.cpp's converter finds the projector's second linear only when the tower has more than two layers.

## Run 7 - 2026-12-24 03:33

**Question**: what does dots.llm1 need?

**Commands**: the published config and index; `scripts/published_tiny_reference.py --only dots1`.

**Findings**:
- The names were right. A batch took the first sequence's position, experts ran one token at a time, attention was not paged,
  and GGUFs were refused.
- llama.cpp is within 8.6e-6 of Transformers, with the same tokens.

**Implication**: it is Qwen 3's attention with DeepSeek V3's experts, both in the shared decoder. The model of its own goes.

## Run 8 - 2026-12-24 03:34

**Question**: do the Cohere text models answer as Transformers does?

**Command**: `scripts/local_ci.sh --tests --cuda` filtered to the four, the FP8 tests and the crates changed.

**Findings**:
- Every safetensors run passes, on the CPU and CUDA, paged and not.
- Every GGUF run is refused: the tokenizer had no `command-r` nor `cohere2moe` split. The first takes digits one by one, then
  GPT-2's split, over composed characters. The second takes digits in threes from the right, then words with their marks.
- A test's edit was no mistake: without `layer_types` the mixture of experts derives the published ones.
- Quantizing Mistral Small 4 on load now stops at the stacked experts, which the FP8 layer dequantized as one matrix there.

## Run 9 - 2026-12-24 03:46

Command: `scripts/local_ci.sh --tests [--cuda] --filter=...` over the tests above, then `scripts/published_tiny_reference.py
cohere2_moe` and `scripts/small_vlm_tiny_reference.py command_a_plus` with changed weights.

Question: why do Cohere's mixtures of experts match Transformers on the CPU (1e-5) and not on CUDA (2.4 on `cohere2_moe`'s
prefill, 1.5 on `command_a_plus`)?

Finding: ties in the fixtures' routers. Transformers itself, run in bf16 on the CPU, picks other experts than in f32 at four
positions of `cohere2_moe` and is off by up to 2.04 there; the margins between the last chosen expert and the next were as
small as 0.0004. The generator now takes the first seed where every margin is above 0.01. In `command_a_plus`, with
hundreds of image tokens, each of two experts is chosen instead, so that model's test no longer covers which experts are
picked; `cohere2_moe` does. Then `command_a_plus` was still at 0.061 against a tolerance of 0.06; Transformers in f16 is off
by up to 0.092 there, so the text weights were made smaller. No tolerance changed. All pass on the CPU and CUDA.

Implication: a mixture-of-experts fixture has to be checked in half precision by its reference before our CUDA run says
anything.

## Run 10 - 2026-12-24 03:50

Command: the same tests on the CPU with one fix at a time taken out, then `scripts/local_ci.sh --slim`.

Question: does each test fail without its fix?

Finding:

| Taken out | Result |
| --- | --- |
| plain embedding of an FP8 checkpoint | `mistral_small4` does not load |
| halved sum of routed and shared experts | `command_a_plus` off by 3.0 |
| the same halving added to dots.llm1 | `dots1` off by 1.49 |
| Command A's line breaks | `command_a_plus` finds no image tokens |
| Mistral 4's query temperature in a GGUF | `mistral_small4` off by 0.39 to 2.5 from the GGUF alone |
| Pixtral's cut to whole merges | `mistral_small4` fails |
| Cohere2 MoE's pre-tokenizer | the tokenizer profile test fails |

`--slim` passes for every family alone, `models-deepseek` included.

## Run 11 - 2026-12-24 03:56

Command: `llama-perplexity --kl-divergence-base` on the CPU, then the `perplexity` example with `--kld-base` on CUDA, over
Command R7B's Q4_K_M GGUF: 4 chunks of 512 tokens, then 1 of 6144, past its window of 4096. Then a chat through the CLI.

Question: does Cohere2 match llama.cpp on real weights, and does its window?

Finding:

| Context | PPL ours | PPL llama.cpp | KLD mean | KLD median | Same top token |
| --- | --- | --- | --- | --- | --- |
| 4 x 512 | 11.2752 | 11.2675 | 0.00101 | 0.00052 | 98.43% |
| 6144 | 9.3523 | 9.3541 | 0.00042 | | 98.86% |

The chat answers a question of fact and writes a correct small function.

## Run 12 - 2026-12-24 04:06

Command: the same over North-Mini-Code-1.0 (30B mixture of experts) in a 2-bit GGUF of 9.2 GiB, 4 x 512, then a chat on the CPU.

Question: does Cohere2 MoE match llama.cpp on real weights?

Finding: first, the file did not load: it names its pre-tokenizer `tiny_aya`, which llama.cpp reads with the same patterns as
`cohere2moe`. With that name added: PPL 13.3985 against 13.4705, KLD mean 0.01275, median 0.00655, p99 0.102, same top token
95.88%. On the CPU the chat answers an arithmetic question and one of fact. The larger KLD than Run 11's was not split into
its causes; a 2-bit mixture of experts magnifies rounding.

The scoring run peaked at 12.8 GB on the GPU, 11.6 of them its own: over the 10 GB meant for this work. A repeat needs
expert offload.

## Run 13 - 2026-12-24 04:16

Command: `scripts/published_tiny_reference.py dots3` with transformers 5.27, then variants of it with attention, window or
sparse selection taken out.

Question: Transformers and llama.cpp were 4 to 8 logits apart on the tiny dots3-note. Which is wrong, and where?

Finding: two causes, neither in the published weights.

- The converter: with a transformers that knows the model, `AutoConfig` moves `rope_theta` into `rope_parameters`, and the
  GGUF gets the window's theta for every layer. Reading `config.json` directly fixes the fixture. Then dense attention and the
  window agree to 1e-5.
- llama.cpp's graph rotates the indexer's queries and keys in halves; Transformers and SGLang rotate them in adjacent
  pairs. With the indexer's rows reordered so that halves are pairs, llama.cpp matches Transformers at every position. So
  llama.cpp selects other tokens than the reference once a prompt is longer than `index_topk` (2048).

Implication: the golden is Transformers'. Our indexer already rotated in pairs.

## Run 14 - 2026-12-24 04:34

Command: `scripts/local_ci.sh --tests --cuda --filter='test(/^published_tiny::/)'` with a new `dots3` case and
`answers_the_same_in_a_batch`, three requests of different lengths at once, each checked against the golden's own rows.

Question: does dots3-note's text model match Transformers, and do these models answer the same in a batch?

Finding: alone, dots3-note is within 1.4e-5 of Transformers on the CPU and 4e-3 on CUDA, paged or not, from safetensors and
from the GGUF. One CUDA step was off by 0.067 at first: a near tie in the sparse selection, where Transformers itself in f16 or
bf16 selects other tokens than in f32 and is off by up to 1.6. The generator now asks for a clear selection too.

In a batch without paged attention, two older faults of shared code appeared:

- A sliding cache's buffer size and write position follow how its sequence grew (one prompt of 26 tokens, or 24 and two
  answers), and the batch took the first sequence's for all: a panic where the sizes differ, wrong tokens where only the
  positions do. Every model with a sliding window was open to it.
- The sparse indexer kept its keys in one cache per model, so any two requests at once read each other's. DeepSeek-V3.2 and
  GLM-5 use the same indexer. Its keys now ride in the sequence's own K cache.

Implication: paged attention, the default on CUDA, had neither fault, which is why nothing had shown them.

## Run 15 - 2026-12-24 04:43

Command: Run 11's comparison over Aya 23 8B in Q4_K_M, whose architecture is Command R's; the published `dots3` and batch
tests with one fix at a time taken out.

Question: does `CohereForCausalLM` match llama.cpp on real weights, and does each new test fail without its fix?

Finding: PPL 13.8473 against 13.8665, KLD mean 0.00085, median 0.00051, same top token 98.24%.

| Taken out | Result |
| --- | --- |
| the norm of dots3's rotated key | `dots3` off by 0.84, batch test fails |
| the indexer's rotation in pairs | `dots3` off by 2.06, batch test fails |
| the write position when laying out a sliding cache | nothing failed at first; the unit test now has that case and fails |

Listing: Command A Vision is listed again. It, Mistral Small 4 and dots.llm1 are marked as never run on their published
weights, all too large here. dots3-note is marked too and stays unlisted: only its text model runs.

## Run 16 - 2026-12-24 04:53

Command: `scripts/local_ci.sh --lint`, `--slim`, `--vulkan`, and `--tests --cuda` over everything but
`a_full_device_evicts_the_idle_model`, which needs the whole GPU.

Question: did the shared changes keep the other models' results?

Finding: lint and slim are clean; 3980 tests pass in the CPU suite and 4238 in the CUDA one.
Vulkan: 269 of 270. `counters_read_an_fma_kernel_as_issue_bound`, which samples the whole GPU's counters, failed in the suite
and passed alone after it; nothing it builds on changed here, and what disturbed it is not known.

Left of dots3-note: its vision tower (42 blocks with routed experts), its audio encoder and its draft layer. Images need its
loader moved to the multimodal table.

## Run 17 - 2026-12-24 18:59

Command: `scripts/dots3_note_tiny_reference.py --llama`, which writes a tiny checkpoint of the published layout, both
towers and the draft layer included, and Transformers 5.27.1's answers; `small_vlm_tiny::dots3_note` on the CPU and CUDA.

Question: does dots3-note see as published?

Finding: the first fixture was off by 4 in a chat without images. Its tokenizer had one name twice, so Transformers
numbered the special tokens otherwise; the model was right. Then the CPU is within 2.4e-5 of the log-probabilities and CUDA
within 0.029, from safetensors and from llama.cpp's pair, alone, batched, and with the prompt in chunks of 32 tokens. The
text loader could not read a GGUF that holds the draft layer: its head counts have an entry more than its layers.

| Taken out | Result |
| --- | --- |
| a patch's second expert | off by 0.69 |
| the norms of queries and keys | off by 0.94 |
| the image limits nested in the processor config | nothing failed at first, as the fixture had the default ones; now 193 prompt tokens for 174 |

Then `dots3_note_published::vision_tower`: the published tower (13.7 GB) in f32 on the CPU over a photo of 600x476, 357
tokens. Off by 4.4e-6 of the largest value, in 55 s.

Implication: the vision tower is done. A prompt takes no videos: they are refused.

## Run 18 - 2026-12-24 19:39

Command: `small_vlm_tiny::dots3_note` with a clip of 85 seconds (1063 tokens) among the chats.

Question: does a long clip answer as in Transformers?

Finding: eager and in a fresh prompt on the CPU yes; paged, behind a cached prefix of 32 tokens, off by 0.16 to 0.70 and by
another amount each run; on CUDA always, whatever the prompt chunk below the clip's length. `INFERENCE_RS_SLIDING_POOL=0`
mends it. The pool of the sliding-window layers keeps a sequence's window and one prompt chunk (512 tokens unless set), but
an image or a clip goes in whole: past a first chunk or a cached prefix, its first rows read and write blocks the pool had
already given up. No model with such layers was safe from it, with an image or a clip longer than a chunk.

Implication: `advance_sliding_over` borrows the blocks such a chunk reads from what the pool has to spare and gives them back
at the next step.

That alone was not enough. In prompt chunks of 32 tokens the clip was still off by 0.39 on CUDA, by the same amount each run,
0.35 at 64, 0.25 at 128 and 0.018 from 512 on; with the pool off 0.018 at every length. It looked like rounding (this tiny
model has close calls among its experts) and was not: the pool was sized by the chunk, 13 blocks or 416 tokens for all four
sequences, so one clip did not fit in all of it. CPU runs of a CUDA build do not page, so they did not show it. The pool now
keeps the size of the default chunk when chunks are shorter.

What stays: a pool with too little to spare still loses the start of the window, with a warning in the log and a wrong
answer. With dots3-note's window of 513 tokens and the default four sequences it holds about 4200 tokens, which a clip of
five to six minutes behind an earlier turn exceeds; `--max-seqs` or `--max-prefill-chunk-tokens` enlarge it, and
`INFERENCE_RS_SLIDING_POOL=0` turns it off. A whole mend is for attention to take the chunk's own rows from the chunk and
not from the pool, in the paged kernels of every backend.

## Run 19 - 2026-12-24 20:24

Commands: `scripts/dots3_note_tiny_reference.py --llama DIR`, `small_vlm_tiny::dots3_note` on the CPU and on CUDA,
`dots3_note_published::audio_tower` on the published encoder (1.77 GB).

Question: does dots3-note hear as in Transformers 5.27.1?

Finding: yes. Six chats (text, one image, two images over turns, several images, images with a clip, a clip of 85 s that is
heard a minute at a time) from safetensors and from the GGUF pair, alone, at once and in prompt chunks of 32 tokens: within
2.2e-5 on the CPU and 0.014 on CUDA. The published encoder over a public recording of 9.4 s of speech gives 117 tokens,
off by 5.0e-5 of the largest value, in 6.5 s on the CPU. Broken on purpose, the logits move by 1.49 with the gate and the
values swapped, 0.43 without the norm before the adapter, 0.17 with the padding not zeroed, and the long clip answers with
another token when two minutes are heard at once.

Dead end: random weights put some seeds next to a tie between two experts, where a relative error of 1e-4 in a layer moves
the logits by 0.3. The script now refuses such seeds: it nudges every layer and wants the answer to stay. A stricter nudge
(3e-4) found no seed in 4000.

## Run 20 - 2026-12-24 20:45

Commands: `scripts/published_tiny_reference.py ... --only dots3`, `published_tiny::{mtp_heads,uqff_reloads}` and
`small_vlm_tiny::dots3_note_drafts_change_no_answer` on CUDA.

Question: does the draft layer draft as trained, and leave the answers alone?

Finding: yes. The layer is a sliding one with a dense MLP, token embeddings of its own and the stack's head. Neither
Transformers nor llama.cpp runs it (both skip its tensors), so the reference is a loop over Transformers' own decoder layer,
wired as vLLM wires it, that trains the layer on one answer. From safetensors and from GGUF 16 of 16 drafts are taken; with
the stack's embeddings in place of its own 4 of 38. With two drafts a step the six chats with images and clips answer as
without, alone and at once, and a UQFF reload drafts the same.

Not covered: vLLM zeroes the embedding of the first position. With and without that, all 16 drafts are taken, so no test
holds it.

## Run 21 - 2026-12-24 21:02

Commands: `small_vlm_tiny::dots3_note_refuses_a_clip_past_the_sliding_pool` on the CPU and on CUDA,
`a_long_image_is_refused_or_waits_for_the_sliding_pool`, `a_long_sliding_chunk_has_every_block_it_reads_or_fails`.

Question: can a pool too small for an image or a clip (what Run 18 left open) still give a wrong answer?

Finding: not for a prompt read in chunks. Where such an item starts and ends does not depend on the other chunks, so its
blocks are known when the prompt is admitted. They are reserved there: a prompt whose blocks others hold waits as it does
for ordinary ones, and one that never fits is refused with its length, the limit and the two flags. With 32-token chunks and
two sequences (1152 tokens) a clip of 1329 tokens is refused, the six chats sent with it answer within 2.2e-5 on the CPU and
0.014 on CUDA, the clip of 1063 tokens among them after a wait, and the engine answers on. Each part undone fails a test: no
refusal, no reservation, nothing given back after the prompt, and all as in Run 18.

The first version of the scheduler test passed without the reservation: its scheduler kept text and images apart, so the
image waited for that. It mixes them now.

What stays: a prompt that goes in whole, without the chunk plan, has nothing reserved. Short of blocks its step fails with
an error, which takes the other prompts of that step with it.

## Run 22 - 2026-12-24 21:15

The sliding pool now holds the longest image the processor allows, for one request: MiMo V2 (8192 tokens) goes from 85 to 262 blocks, dots3-note (1296 tokens) keeps 137 at 4 sequences and goes from 35 to 59 when serving 1.
Sizing, planner and tuner take the size from one function, and a memory set too small for it keeps the usual pool. Lib tests 1332 passed, dots3-note, MiMo and Gemma on the CPU and the first two on CUDA pass; the long clip is still refused.

## Run 23 - 2026-12-24 23:21

Question: which other models with a sliding window refuse their largest image when serving one sequence?

Command: the published configs of each, and `names_its_longest_image` in the model crates, which holds what a loader says
to the tokens the model's own processor makes of its largest image.

| model | longest image, tokens | sliding window |
|---|---|---|
| Muse Glimmer 1.5 | 4096 | 2048 |
| Muse Spark | 4096 | 2048 |
| EXAONE 4.5 | 4096 | 4096 |
| Command A Plus, Command A Vision | 3340 (13 tiles of 256, line breaks between) | 4096 |
| Step 3.7 | 8148 (a 32 x 3024 strip in 95 crops) | 512 |

Finding: all of them, Muse Spark and Command A Vision too. Their loaders now say. The configs of these two are gated and
were read from open copies. Step's longest is a strip, not a square: 3024 x 3024 makes 36 crops. The value holds for images
Step's processor does not shrink; a thinner strip than 32 pixels could give more and is still refused.

Implication: the pool grows only where one sequence is served and there is memory for it. Not covered: Gemma 4 with a
raised `max_soft_tokens`.

## Run 24 - 2026-12-25 00:24

Question: does Gemma 4 with a raised image budget fit its sliding pool when serving one sequence, and which other models
with a sliding pool do not say their longest image?

Command: `gemma4_names_its_longest_image` and `gemma4_sliding_pool_holds_a_raised_image_budget`, on the published E2B
config; then every image model's loader read for windows by layer, which alone make a sliding pool.

Finding: a fault. E2B (window 512) at 1120 tokens an image kept 34 blocks of 32 for one sequence and needs 53. The loader
now says the budget, which a strip fills. At the published 280 the pool stays as it was, as it does for 4 sequences.
The budget is the vision config's `default_output_length` (`num_soft_tokens`); `max_soft_tokens` in a processor config is
not read at all. 12B, 26B and 31B let an image's tokens see each other, so one of more than their window of 1024 is
refused whatever the pool holds.

| model with windows by layer | needs it |
|---|---|
| Gemma 3 | no: 256 tokens an image or crop, below the 512-token chunk every pool holds |
| Qwen2-VL, Qwen2.5-VL, MiniCPM-o, InternVL, dots.ocr, LightOnOCR | no: the published configs have `use_sliding_window` false, so no pool |
| Muse Glimmer, Muse Spark, EXAONE 4.5, Command A, Step 3.7, MiMo V2, dots3-note | say it since Runs 22 and 23 |

DiffusionGemma, Gemma 3n, Mistral 3, Phi and LLaVA name one window for all layers and have no pool of windows.

Implication: not covered: clips. Gemma 4 allows 750 tokens a clip and MERaLiON-2 has windows too; neither is in the size.

## Run 25 - 2026-12-25 01:21

Question: do the longest clips of Gemma 4 and MERaLiON-2 fit their sliding pools when serving one sequence?

Command: `gemma4_sliding_pool_holds_the_longest_clip` (a 400 s clip through the audio processor, E2B's published config) and
`meralion2_sliding_pool_holds_the_longest_clip` (the published window and speech settings).

Finding: no, a fault for both. A clip goes in whole as an image does.

| model | longest clip, tokens | window | blocks of 32 it had | needs |
|---|---|---|---|---|
| Gemma 4 E2B, E4B | 750 (30 s) | 512 | 34 | 42 |
| Gemma 4 12B | 750 (30 s, a token a frame) | 1024 | 50 | 58 |
| MERaLiON-2 3B, 10B | 1000 (10 chunks of 100) | 4096 | 146 | 162 |

It takes a clip behind a window full of other text, so at the published settings with `--max-seqs 1` alone; the default four
sequences have room.

Change: the loaders say their longest image, video frame or clip (`longest_media_tokens`, which was the image only). Without
the clips the pool test fails at 280 for 750 tokens, and at 146 blocks for 162.

Not covered: MiMo V2, dots3-note and Muse Spark set no limit to a clip, so nothing can be said for them; one too long is still
refused with the flags that help. Muse Spark's and MiMo's pools hold their images, of 4096 and 8192 tokens.

## Run 26 - 2026-12-25 08:08

Question: what does a client get for `<co>Oslo</co: 0:[1,2]>`, the citations of a grounded Cohere reply?

Command: `cohere_melody` 0.15.3 over replies with citations (`scripts/reply_format_reference.py --command-3 --command-4`, five new
cases); vLLM's `cohere_command` parser and llama.cpp's chat code, read.

Finding: a fault. Ours left the tags in the reasoning and the answer.

- melody takes them out of both and returns the citations apart. An opener goes as soon as it is there, so one never closed is lost
  too; a closer without an opener, `<co: 1>` and `</co>` stay text.
- vLLM passes on melody's text. The citations go to a message class for Cohere's own v2 endpoint; its OpenAI routes drop them.
- llama.cpp knows nothing of them: the tags stay in the content.
- No OpenAI-compatible server was found with a settled field for them, so the API gets none.

Two things melody does that ours does not, left out of the goldens: a stray closer ahead of the first opener makes it leave every
later tag in, and a `<` as the last character of an answer is lost.

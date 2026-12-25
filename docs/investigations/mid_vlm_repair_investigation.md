# InternVL, Phi-4 Vision, MiniCPM-V and dots.ocr against their published checkpoints

These were written from papers and configs, tested on synthetic checkpoints in the layout the code expected, and merged
without a run of their published weights. This log follows making each one answer as published, with an outside reference
for every claim. It builds on `small_vlm_repair_investigation.md`.

## Run 1 - 2026-12-23 22:20

**Question**: which of the faults reported for InternVL and InternLM are real, and what do the published files hold?

**Commands**: reads of the models, loaders and factories; the configs, remote code, tokenizers and `safetensors` headers
of ten InternVL and InternLM repositories.

**Finding**:

- The processor factory returns the text-only one, so every request panics. Confirmed.
- The text model was always InternLM 2. The published ones are Qwen 2.5 (2.5 1B, 3 1B and up), InternLM 2.5 (2.5 2B to
  26B), InternLM 3 (3 9B), Qwen 3 and Qwen 3 MoE (3.5). The Transformers layout (`-HF`) was not read at all.
- The 6B tower has RMS norms, norms on its queries and keys, and no bias on them. The code read none of these settings.
- The activation in the tower and the projector was the tanh approximation. The published one is the exact GELU.
- The config of the published repositories does not name the image token. Its id differs by text model (92546, 151667,
  151671), so it has to come from the tokenizer.
- InternLM 2 and 3 had layers of their own that took the first sequence's position for a whole batch, and no paged
  attention.
- InternLM repositories ship SentencePiece's `tokenizer.model` alone, a BPE one. The loader took unigram files only. New,
  not in the audit.
- The published `chat()` always adds a system prompt in Chinese. The chat templates of InternVL 2.5 (Qwen) and 3 write it
  too; those of 3.5 and of the InternLM-based 2.5 do not. The engine follows the checkpoint's template.

**Implication**: InternLM becomes a `DecoderSpec` over the shared decoder with a second set of module names, InternVL a
tower and a processor over `ImageTextModel`, and an image's tokens may be named by text.

## Run 2 - 2026-12-23 22:58

**Question**: do the tiny checkpoints answer as the published code does, and do they show the plausible mistakes?

**Commands**: `scripts/small_vlm_tiny_reference.py --only NAME` for `internvl` (repository layout, Qwen 3),
`internvl_internlm2` (InternLM 2, the 6B tower's settings) and `internvl_hf` (Transformers layout, Qwen 2);
`scripts/published_tiny_reference.py --only internlm2` and `internlm3`; then the tests on CPU and CUDA.

**Finding**: how far each mistake moves the largest logit difference:

| mistake | internvl | internvl_internlm2 | internvl_hf |
|---|---|---|---|
| images before the text | 3.1 | 10.9 | 6.6 |
| the first release's transposed shuffle | 0.84 | 1.4 | |
| rows read as columns | 6.4 | 6.4 | 6.4 |
| a causal tower | 6.3 | 7.7 | |
| no layer scale | 2.9 | 9.2 | |
| no thumbnail | 2.3 | 8.9 | |
| the thumbnail first | 1.4 | 4.0 | |
| one tile | 10.1 | 10.3 | |
| bare image tokens, no `<img>` around them | 2.4 | 5.7 | |
| CLIP's normalization | 0.38 | 0.48 | 1.3 |
| a bilinear resize | 2.8 | 2.3 | 4.0 |
| no norms on the tower's queries and keys | | 10.2 | |
| those norms a head at a time | | 3.8 | |
| centered norms | | 3.4 | |
| queries, keys and values one after another | | 10.8 | |
| adjacent rotary pairs | | 11.1 | 8.3 |

- Prompt ids and pixels match for every chat; logits are within 1.2e-4 on the CPU.
- llama.cpp's own InternLM 2 and 3 graphs agree with the published code within 2.1e-6 on the converted fixtures.
- llama.cpp cannot convert InternVL 2.5 over InternLM 2 as published: it asks SentencePiece for ids the file does not have,
  then for an end token the config does not name. The fixture gives it a tokenizer file and a config that do.
- The first `internvl_hf` fixture was off by 0.11 on CUDA, over the 0.06 allowed, and ten times the others on the CPU. Its
  biases on queries and keys were large enough to amplify the 16-bit rounding of the attention kernel; smaller ones keep
  every mistake visible.
- CUDA is within 0.004 to 0.024 of the published logits, paged and not. The converted GGUF pairs answer the same.

## Run 3 - 2026-12-23 23:26

**Question**: does our reading of `tokenizer.model` give SentencePiece's ids for InternLM 2.5 and 3?

**Command**: the tokenizers of `internlm2_5-1_8b-chat` and `internlm3-8b-instruct` over 207 texts (268,360 characters:
code, several scripts, runs of spaces, control characters), ours against SentencePiece 0.2.3.

**Finding**: every text gives the same ids, except texts that spell out `<unk>`, `<s>` or `</s>`: those become the special
tokens here, as they do in transformers. SentencePiece 0.2.2 refuses InternLM 2.5's file outright. Loading takes 0.28 s
and 0.85 s.

**Implication**: the tokenizer can stand; the same reader now also serves PLaMo 1.

## Run 4 - 2026-12-23 23:28

**Question**: does InternVL answer as published on published weights?

**Commands**: `scripts/small_vlm_parity.py`, reference in f32 on the CPU, ours in f32 on CUDA, 48 tokens for each of six
chats (text; a photo; a page; a wide and a tall picture; two pictures with text between; all of them), alone, repeated and
together. `InternVL3_5-1B` (Qwen 3) at 23:28 and `InternVL2_5-2B` (InternLM 2.5) at 23:39.

**Finding**:

| model | prompt lengths | tokens that differ | largest log-prob difference |
|---|---|---|---|
| InternVL3_5-1B | 14 / 1807 / 3343 / 1551 / 1295 / 5159 | none | 0.0494 |
| InternVL2_5-2B | 16 / 1810 / 3346 / 1554 / 1298 / 5163 | none | 0.0449 |

A repeated chat takes 5152 tokens from the prefix cache and answers the same. The script first reported a difference on
the page: it dropped token 1 as a stop, which is `"` in Qwen's vocabulary. The script was wrong, not the model.

## Run 5 - 2026-12-23 23:32

**Question**: does the GGUF pair llama.cpp converts answer the same?

**Command**: `InternVL3_5-1B` converted to a BF16 text file and an F16 projector, against the published code in f32.

**Finding**: prompts equal, log-probs off by 0.18 to 0.34. Three of six chats keep all 48 tokens; the others part at tokens
9, 14 and 16, where the top two are close. BF16 weights and activations explain this size.

## Run 6 - 2026-12-23 23:47

**Question**: does InternLM alone answer as published?

**Command**: `scripts/causal_lm_parity.py internlm2_5-1_8b-chat --remote-code legacy_cache_model`, f32 on the CPU.

**Finding**: 183 tokens, mean KL 2.9e-07 (worst 7.2e-06), top-1 agreement 1.000, largest logit difference 0.0104, and the
24 greedy tokens are the same. The script said they differ: it read the token's text where it meant its id.

**Implication**: InternVL goes on the supported list. InternLM 3 8B (17.6 GB) was not run: it is covered by its tiny
checkpoint and its tokenizer.

## Run 7 - 2026-12-23 23:46

**Question**: does Phi-4-reasoning-vision answer as its published code does, on a tiny checkpoint?

**Commands**: `scripts/small_vlm_tiny_reference.py --only phi4_vision --remote <its code>` (transformers 4.57.6) at 23:42, then
the `phi4_vision` test on the CPU and CUDA, paged and not, from safetensors and from llama.cpp's converted pair.

**Finding**: all pass. How far each mistake moves a logit: images before the text 11.2; the last layer read instead of the
one before 11.8; positions resized corner to corner 6.9, or without antialiasing 5.1; patches a plane at a time 9.5; small
images left small 9.8; every image scaled up to the most patches 11.0; the line break after an image dropped 11.9; a
bicubic resize 6.2; CLIP's normalization 6.3; adjacent rotary pairs 13.5. llama.cpp searches for the image size in its own
way, so its size can differ from the published one on some images.

**Implication**: the published 15B weights still have to be run before the model is listed.

## Run 8 - 2026-12-23 23:53

**Question**: what kept the MiniCPM text models from answering as published?

**Commands**: `scripts/published_tiny_reference.py --remote-code <their code> --only minicpm` and `--only minicpm3`, then
`published_tiny`.

**Findings**:
- MiniCPM ties its embeddings unless told otherwise; ours did not, so checkpoints without `lm_head` could not load.
- A batch used its first sequence's position for all of them, and paged attention was not wired up.
- MiniCPM 3's attention is DeepSeek's MLA with halves rotated instead of neighbours, and norms at 1e-6 inside it.
- MiniCPM 4.1's 8B has no `sparse_config`, so its InfLLM v2 attention is dense.
- MiniCPM scales embeddings, residuals and logits. The residual scale now folds into the embedding scale and the norms'
  eps, so MiniCPM runs in the shared decoder; MiniCPM 3 runs in the MLA family.
- llama.cpp is within 2.9e-06 (`minicpm`) and 4.7e-05 (`minicpm3`) of the published code on the fixtures. Both GGUF
  architectures load here and answer the same.

## Run 9 - 2026-12-24 00:01

**Question**: do the published MiniCPM weights answer as published?

**Command**: `scripts/causal_lm_parity.py <checkpoint> --remote-code minicpm_model`, f32 on the CPU.

**Finding**:

| model | tokens | mean KL | worst KL | top-1 | largest logit difference | 24 greedy tokens |
|---|---|---|---|---|---|---|
| MiniCPM4-0.5B | 187 | 3.96e-07 | 3.97e-06 | 1.000 | 0.0101 | same |
| MiniCPM-1B | 187 | 1.36e-07 | 1.79e-06 | 1.000 | 0.1371 | same |

**Implication**: MiniCPM 3 4B was not run on its weights (an 8.2 GB pickle); its tiny checkpoint covers it.

## Run 10 - 2026-12-24 00:37

**Question**: do MiniCPM-V 4.6 and 4.7 and MiniCPM-OCR answer as Transformers does, on tiny checkpoints?

**Commands**: `scripts/small_vlm_tiny_reference.py --only minicpmv4_6` and `minicpmv4_7` (Transformers 5.19), `minicpm_ocr`
(5.25, which first has it), then the three tests on the CPU and CUDA, paged and not, from safetensors and GGUF pairs.

**Findings**, what was wrong here:
- The processor was the text-only one, so no image ever reached the model.
- The old tiny test had tensor names and shapes no published file has.
- Images were not sliced. An overview comes first, then the slices row by row with a line break between rows, each between
  its markers, after the image's number.
- 4.7 lays tokens out on a canvas of time, height and width. 4.6 and OCR count them in a row.
- 4.6 and OCR publish no `mrope_section`, which the config parser required.
- Paged attention and GGUF were not wired up.

Two faults of the new code showed only on CUDA, paged. A prompt taken in chunks lost its images' grids in the chunks past
the image, and the positions were those of plain text (off by 2.6 to 4.6). A later chunk also saw only its own tokens.

How far each mistake moves a logit:

| mistake | 4.6 | 4.7 | OCR |
|---|---|---|---|
| images before the text | 2.157 | 3.958 | 2.903 |
| the tower's merger a layer late | 1.684 | 2.615 | |
| no attention in the tower's merger | 1.903 | 2.072 | |
| image sizes for the tower's merger | | | 2.608 |
| no slices | 1.11 | 1.966 | 1.475 |
| no numbers before the images | 2.381 | 5.58 | 2.168 |
| no line break between rows of slices | 0.424 | 1.625 | 1.943 |
| tower positions from the table's corner | 2.559 | 2.15 | 1.012 |
| a bilinear resize | 2.77 | 1.354 | 0.53 |
| CLIP's normalization | 1.824 | 2.965 | 1.31 |
| adjacent rotary pairs | 2.539 | 5.183 | 3.563 |
| positions in a row | | 3.267 | |
| slices at the canvas's corner | | 0.814 | |

CUDA was off by up to 0.27 at first: the towers' random queries and keys were large enough to amplify the attention
kernel's 16-bit rounding. With smaller ones (0.6 of them for 4.7, 0.4 for OCR) all three are within the 0.06 allowed.

## Run 11 - 2026-12-24 01:05

**Question**: do the published MiniCPM-V weights answer as Transformers does?

**Commands**: `scripts/small_vlm_parity.py`, with the six chats of run 4, 48 tokens each, thinking off on both sides. The
reference is f32 on the CPU; ours is f32 on CUDA, whose attention kernel rounds to 16 bits, and once on the CPU.

**Findings**:

| model | prompt lengths | tokens | largest log-prob difference |
|---|---|---|---|
| MiniCPM-V-4.7-1B, CUDA | 18 / 222 / 477 / 90 / 82 / 708 | all equal | 0.0737 |
| MiniCPM-V-4.6, CUDA | 18 / 222 / 477 / 90 / 82 / 704 | one chat parts at token 14, a near tie | 0.1293 |
| MiniCPM-V-4.6, CPU | the same | all equal | 0.0116 |
| MiniCPM-OCR-1.0, CUDA | 18 / 790 / 1818 / 260 / 262 / 2617 | all equal | 0.0566 |
| MiniCPM-V-4.7-1B as a GGUF pair, f32, CUDA | as above | all equal | 0.0584 |
| MiniCPM-V-4.7-1B as a GGUF pair, bf16, CUDA | as above | 4 of 13 answers part | 0.9481 |

- The first run of 4.7 failed everywhere: two tokens were missing. The engine asks every template to think unless told
  not to, while 4.7's template and Transformers do not think by default. The script now turns thinking off on both sides.
- 4.6's difference on CUDA is the 16-bit attention: on the CPU all six chats are the same.
- bf16 parts from the reference by more, from the same GGUF files that agree in f32, so the files are read correctly.

**Implication**: MiniCPM-V goes on the supported list. The 35B mixture of experts of 4.7 was not run; its text model is
Qwen3.5 MoE's.

## Run 12 - 2026-12-24 00:56

**Question**: does dots.ocr answer as its published code does, on a tiny checkpoint?

**Commands**: `scripts/small_vlm_tiny_reference.py --only dots_ocr` with the repository's own code and Transformers 4.57.6;
then `dots_ocr_answers_as_published` on the CPU and CUDA, paged and not, from safetensors and a GGUF pair.

**Findings**, what was wrong here:
- The processor was the text-only one.
- No published file would load: the tensor names and the config's keys were made up, and biases were expected where there
  are none.
- The tower had no rotary positions, no norm on the patches and none after its layers.
- Patches were not taken in the order of the merger's blocks, and the merger used the tanh approximation of GELU.
- Paged attention and GGUF were not wired up.

How far each mistake moves a logit, of at most 8.39: images before the text 12.431; adjacent rotary pairs in the text
13.599; no rotary in the tower 2.873; rows read as columns 2.784; positions row by row 2.015; no norm on the patches
10.571; no norm before the merger 2.4; gate and up projections swapped 11.259; SigLIP's normalization 2.358; a bilinear
resize 2.16.

The first fixture was off by 0.136 on CUDA in one chat, again the 16-bit attention over a sharp random tower; with 0.4 of
its queries and keys everything is within 0.06.

The published template leaves out the `<|user|>` markers when a message's content is a list. The engine follows it.

## Run 13 - 2026-12-24 01:00

**Question**: the merger dots.ocr shares with Qwen2-VL used tanh GELU, and its tower rounded rotary angles to bf16. Are the
others wrong too?

**Command**: `a_half_precision_tower_keeps_far_columns_apart` and `the_merger_takes_the_exact_gelu` with and without the fix.

**Findings**: yes. Transformers uses `nn.GELU()` in the merger of Qwen2-VL and Qwen2.5-VL. Their towers rounded the angles
before the sine and cosine: past position 256 bf16 cannot tell two neighbours apart, and features of a wide image moved
by 0.52 of at most 13.6. Both are fixed at the source. The change reaches Qwen2-VL, Qwen2.5-VL and EXAONE 4.5, and the
merger also Sarashina2-Vision and Youtu-VL. Their own tests still pass.

## Run 14 - 2026-12-24 01:14

**Question**: does the published dots.ocr answer as its own code does?

**Commands**: `scripts/small_vlm_parity.py dots_ocr ... --question "Extract the text content from this image."`, the
reference in f32 on the CPU, ours in bf16 on CUDA, from safetensors and from a bf16 GGUF pair.

**Findings**:
- The first run failed on every image, with an error in the chat template. The repository publishes two: one in
  `tokenizer_config.json` for text alone, one in `chat_template.json` for images. The engine took the first. Transformers
  and llama.cpp take the second. This was wrong for any model with a processor; it is fixed where the template is read,
  and the tiny checkpoint now publishes both.
- Prompts are the same length: 9 / 357 / 1182 / 127 / 72 / 1543 tokens.
- The page is read the same for all 48 tokens, alone, after another image and beside other requests.
- Photos have no text, and both answer with nothing. Their first step's log-probabilities are within 0.251.
- The chat without an image parts at token 15, a near tie.
- The largest log-probability difference is 0.253 from safetensors, 0.304 from the GGUF pair.

## Run 15 - 2026-12-24 01:21

**Question**: how far is dots3-note from its published checkpoint?

**Command**: our model read against the published config and tensor list of the 288B preview, and llama.cpp's converter and
graph. Nothing was run.

**Findings**, in the text model:
- The gate is `g_proj` and the norm of the rotary keys `k_rope_only_layernorm`; ours looks for `o_gate_proj` and
  `k_rope_layernorm`, so no published file loads.
- The sliding layers' settings are `swa_*` and `sliding_window_size`; ours reads other names, so those layers would take the
  full layers' geometry. Ours has no field for their own head sizes (192 + 64 of query, 128 of value, 64 heads).
- `apply_mla_qkv_lora_rescale` multiplies the low-rank queries and keys by `sqrt(hidden size / rank)`. Ours does not.
- The sparse attention's indexer has `wq_b` over the low-rank queries, `wk` with a LayerNorm, and `weights_proj`, with
  rotary positions. Ours has two projections of its own, is off as `use_dsa` is not published, and stops at the prompt.
- Experts run one token at a time, there is no paged attention, and a batch takes the first sequence's position.

The encoders are missing: a vision tower of 42 layers of which 17 route among 4 to 64 experts, and an audio encoder of 32
layers. So is the draft layer.

**Implication**: this is a rewrite over the shared multi-head latent attention, plus two encoders, and belongs in a task of
its own. The model is off the supported list until then.

## Run 16 - 2026-12-24 02:08

**Question**: does the published Phi-4-reasoning-vision-15B answer as its own code does?

**Commands**: the reference in bf16 with its layers passed over the GPU one at a time, 24 tokens for each of the six chats
(on the CPU in bf16 one image took over ten minutes). Ours, never at the same time: a Q8_0 GGUF pair split over GPU and CPU,
the same cut to Q3_K_S and all on the GPU, and the safetensors quantized to Q8_0 on load, split over both.

**Findings**:
- The first image crashed the GPU with an illegal memory access. The placeholder for an image was `<|dummy_84|>`, which the
  published tokenizer does not have: `<nothink>` took its place. It was added past the end of the vocabulary, and the
  embedding was read outside its table. The placeholder is now `<|dummy_83|>`, and the tiny tokenizer has no 84 either. No
  tiny test could show this, as its tokenizer had been written to hold the token.
- An unquantized Phi-3 GGUF split over GPU and CPU failed at its first product. Replicated layers kept the model's dtype on
  a CPU layer, which runs in F32. Fixed in the loader, with a test.
- llama.cpp's converter writes the wrong `tokenizer.ggml.pre` (`granite-docling`) for this model under Transformers 5.19,
  which reads the tokenizer as another class: 440 tokens for 431. Under 4.57 it writes `dbrx`.
- From a GGUF each prompt is 3 tokens longer. A GGUF does not say that `<nothink>`, `<think>` and `</think>` take the space
  before them. llama.cpp makes the same three more tokens.
- Q3_K_S on the GPU describes every image correctly. Its answers part from bf16's at tokens 4, 24 (none), 5, 17, 15 and 1, and
  log-probabilities are off by 1.35 to 3.17, as 3 bits would do.
- Q8_0 from the safetensors, four chats: prompts of 431 / 726 / 662 / 1444 tokens, as the reference's. All tokens are the
  same but for the last two of one answer. The largest log-probability differences are 0.189, 0.317, 0.259 and 0.385.
- The Q8_0 GGUF pair, split, was stopped after 22 minutes with five of six chats answered: too slow to finish.
- The Q3_K_S run took up to 11.1 GB of the GPU for some seconds, over the 10 GB meant for it.

**Implication**: Phi-4-reasoning-vision goes on the supported list. Its answers begin with `<nothink>` or `<think>`, which the
published code drops as special tokens.

## Run 17 - 2026-12-24 02:35

**Question**: does everything pass together, and does dots.ocr agree in f32?

**Commands**: `scripts/small_vlm_parity.py dots_ocr` as in run 14 in f32 on the CPU; `scripts/local_ci.sh --lint`; `--tests --cuda`
without `a_full_device_evicts_the_idle_model`; `--vulkan`.

**Findings**:
- dots.ocr in f32 gives the published code's tokens in all 13 answers. The largest log-probability difference is 0.0232.
- The suite passes: 3972 tests on the CPU, 4229 on CUDA.
- Vulkan passed 269 of 270. The other was a list of known gaps, one of which is closed: Qwen2.5-VL in bf16 was off by more than
  its bound and no longer is, now that its tower does not round the rotary angles. The list is updated for NVIDIA. AMD's was
  not run here.

## Run 18 - 2026-12-24 18:41

**Question**: how much is missing for InternVL 3.5 with the GPT-OSS text model?

**Command**: read the configs and tensor headers of `OpenGVLab/InternVL3_5-GPT-OSS-20B-A4B-Preview` and its `-HF` copy
(42 GB in BF16) beside our `internvl` and `gpt_oss`. No weights were fetched.

**Finding**: the tower and projector are the ones we run. The text half is not:

- GPT-OSS has a model of its own, not the shared decoder: it embeds its tokens itself, has no way in for embeddings, and
  writes its tensors under a fixed `model` prefix. It lives in another crate than InternVL's tower, and neither depends on
  the other.
- The published experts are one BF16 `gate_up_proj` of [32, 2880, 5760], transposed, with gate and up in alternating
  columns, and biases beside it. We read MXFP4 blocks or separate projections; the stacked layout we split is halves.
- The loader needs the sizes, ISQ names and sliding windows of that text model behind an image prompt, and Harmony's
  template and parser with images. GGUF pairs exist and would need bindings.

**Implication**: more than a tower over our stack, so it stays refused. The refusal now comes from the config, in both
layouts, before the weights are fetched. The wrapper would be a `MultimodalModel` over `gpt_oss::Model` with a forward from
embeddings, after the expert layout.

## Run 19 - 2026-12-24 20:04

**Question**: do MiniCPM3-4B and InternLM3-8B answer as published on their real weights?

**Commands**: `scripts/causal_lm_parity.py <checkpoint> --remote-code minicpm_model` and `internlm3_model`, f32 on the CPU, with
the script's prompt and with `--prompt` on a longer text (part of this repository's documentation), then two greedy chat
questions. The script now takes `--prompt` and `--steps`, and compares tensors in place of nested lists. The published code
runs without a cache, so each decoded token is a pass over the whole prompt: 6 steps on the long one were stopped after 12
minutes, and 2 took 13 with everything else.

**Findings**:

| model | prompt | mean KL | worst KL | top-1 | max logit difference | greedy |
|---|---|---|---|---|---|---|
| MiniCPM3-4B | 187 | 9.87e-09 | 3.51e-07 | 1.000 | 0.0001 | 24 the same |
| MiniCPM3-4B | 2486 | 2.05e-09 | 4.59e-07 | 1.000 | 0.0012 | 2 the same |
| InternLM3-8B | 205 | -1.07e-08 | 3.93e-07 | 1.000 | 0.0001 | 8 the same |
| InternLM3-8B | 1929 | 2.17e-09 | 6.37e-07 | 1.000 | 0.0006 | 2 the same |
- Transformers 5.19's own MiniCPM3 class cannot read the published config: it looks for `factor`, which this `longrope` block
  does not have. The reference is the repository's code, its CUDA pickle mapped onto the CPU.
- InternLM3 publishes SentencePiece's model file alone. Our tokens equal its tokenizer's on the long text, on a line of odd
  spaces, Chinese and an emoji, and on a rendered chat.
- Both answer the chat questions sensibly (MiniCPM3 in bf16 on CUDA, InternLM3 in bf16 on the CPU). InternLM3's second
  answer was cut by the 120 token limit, correct as far as it went.

**Implication**: nothing to fix; both stay listed.

## Run 20 - 2026-12-24 20:28

**Question**: does MiniCPM-V 4.7 take video, and does its 35B answer as published?

**Commands**: `scripts/small_vlm_tiny_reference.py --only minicpmv4_7_moe` (Transformers 5.19) and the test of that name;
`scripts/small_vlm_parity.py minicpmv4_7` on the published IQ3_XS and projector GGUFs (15.6 GB) in bf16 on CUDA, llama.cpp on
the CPU as the reference; a script over the same functions for llama.cpp on the GPU, and for the 1B's weights with a video.

**Findings**:
- The 35B has the 1B's tower, merger, preprocessor, template and token ids. Its text half is `qwen3_5_moe_text`: 256 experts, 8 a
  token, 32 linear value heads to 16 key heads.
- The published processor reads a video as one frame a second, up to 128, each cut into slices as an image is and laid out on
  its own canvas. `ImagePrompt` models can now take videos; 4.7 does. 4.6 and MiniCPM-OCR number their frames differently and
  still take none. Stacked frames (`stack_frames` over 1, not the default) are not supported either.
- The tiny 35B, with images and videos, is within 1.4e-4 on the CPU (safetensors, GGUF, UQFF) and 4.6e-2 on CUDA. The mistakes
  tried move a logit by 0.73 to 19.5. Videos were off by up to 0.15 at first: torchvision's bicubic on bytes is up to 2 levels
  from Pillow's. The reference resizes frames with Pillow, as it does for the omni models, so that gap to the published video
  processor stays. Transformers cannot batch two videos of different lengths, so both have 3 frames.
- The 1B on a 5 second test pattern, alone and behind an image: Transformers' 48 tokens both times, prompts of 342 and 617,
  largest log-probability difference 0.0587 and 0.0941 (f32 on CUDA). Both are over the script's 0.05,
  as run 11's were on CUDA, whose attention rounds to 16 bits.
- The 35B on a rendered page of text, its top, and both in one chat:

| against llama.cpp on the CPU | text | page top | both |
|---|---|---|---|
| ours, bf16, CUDA | 0.93, parts at 21 | 1.94, same 32 tokens | 1.68, parts at 3 |
| ours, f32, CPU | 0.81, same | 1.68, same | 1.84, parts at 3 |
| llama.cpp on the GPU | 0.66, same | 1.09, parts at 0 | 2.43, same |

- So we are as far from llama.cpp as it is from itself on 3-bit experts. The page is transcribed correctly.
- llama.cpp leaves out the line break behind an image, one token each. Transformers' processor gives our 481, 286 and 772. The
  table's runs give llama.cpp that line break in the text.
- GPU memory peaked at 15.6 GiB for a context of 8192.

**Implication**: 4.7's video goes in the docs. The 35B's published BF16 weights (70 GB) were not run.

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

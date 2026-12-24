# Tencent Hy3, Hy4 and HunyuanVL, and StepFun Step 3.5, 3.7 and Step3-VL against their published checkpoints

These were written from papers and configs, tested on synthetic checkpoints in the layout the code expected, and merged
without a run of their published weights. This log follows making each one answer as published, with an outside reference
for every claim. It continues `mistral4_cohere_dots3_repair_investigation.md`.

## Run 1 - 2026-12-24 04:59

**Question**: what do the published checkpoints hold that our ports do not read?

**Commands**: the published configs, processors, templates, remote code and `safetensors` headers (range reads, no weights) of
every model named above, beside Transformers 5.19 and 5.22, llama.cpp and vLLM.

**Findings**:
- Hy3: no expert capacity limit. The router is `mlp.router.gate`, the bias `mlp.expert_bias`, the shared expert
  `mlp.shared_mlp`, experts one by one, and `layers.80` is a draft layer with experts of its own.
- Hy4: every name differs from ours: `linear_gate`, `learnable_sink_param`, `hc_attn_layer.hc_pre.*`, `hc_head`, stacked experts
  without a `.weight`, and an indexer of four tensors. Ours also has no rotary embedding, and no selection bias in its router.
- HunyuanVL: the tower is `vit.*` with a bias on every projection and a class row in front of its position table. Text
  positions have four axes, rotated before the q and k norms.
- Step 3.5: `moe_layers_enum` is a string, experts are stacked, `router_bias` is outside the gate, every text norm is
  `1 + weight`, and 48 entries a list cover 45 layers and 3 draft layers, each with an lm_head.
- Step vision, for 3.7 and Step3-VL: a fused `in_proj`, 2-D rotary positions, no last norm, two strided convolutions.
- Hy4-flash is another architecture (`HYV4FlashForConditionalGeneration`), not covered here.

**Implication**: none of the ports can load what was published. They move to the shared decoder and the DeepSeek family.

## Run 2 - 2026-12-24 05:00

**Question**: Transformers rotates Hy4's halves, llama.cpp its neighbours. Which one do the published weights want?

**Command**: a scratch script over range reads of published rows. A rotary pair's two rows are learned as one plane, so their
norms are closer than those of unrelated rows. The number is the mean relative difference of the norms of paired rows.

**Findings**:

| Rows | neighbours | halves | random pairs |
|---|---|---|---|
| Hy4 `kv_a_proj_with_mqa`, rotary part | 0.05-0.10 | 0.17-0.26 | 0.14-0.17 |
| Hy4 indexer `wk`, dims 64..128 | 0.07-0.11 | 0.64-1.16 | |
| Hy4 indexer `wk`, dims 0..64 | no pattern | no pattern | |

Hy3, Step 3.5 and Step3-VL keys are close both ways, so there the test says nothing against their references' halves.

**Implication**: llama.cpp is right and Transformers 5.19 and 5.22 are wrong for Hy4. Its golden needs Transformers with the
pairs patched, checked against llama.cpp. The indexer rotates its last 64 dims, not its first.

## Run 3 - 2026-12-24 05:27

**Question**: do Hy3 and Step 3.5 match their references with the published names, dtypes and config keys?

**Command**: `python3 -P scripts/published_tiny_reference.py <llama.cpp> <build> --remote-code <dir> --only hy3` (and `step3p5`),
then `scripts/local_ci.sh --tests --cuda --filter='test(/published_tiny::/)'`.

**Findings**:
- The references agree with each other: llama.cpp is within 4.41e-06 of Transformers for Hy3 and 3.43e-06 of the repo's own
  code for Step 3.5, same tokens. Step's first golden was 4.5 off: in Transformers 5 its code clears `rope_scaling` when it sets
  `rope_parameters` to none for its sliding layers, so the full layers lost it too. Its code also returns no cache.
- Step clamps its MLP after the activation, `min(silu(gate) * up)` per factor; Hy4, GLM and DeepSeek V4 clamp before it. One
  shared clamp had stood for both.
- Our first run, from GGUF: Hy3's converter writes no count of leading dense layers, so the count comes from the tensors. Step's
  converter stores its norms with the 1 added, which has to be taken off again when the published config is beside the file.
- llama.cpp pads Step's `rope_freqs` to the full head; only the rotated half counts.
- After that every variant is within 2e-4 on the CPU and 2e-2 on CUDA: safetensors, GGUF alone and beside `config.json`, paged
  and not, and prompts of three lengths in a batch.

**Implication**: the text models work. The draft layers are still untested, since a random head's drafts are never taken.

## Run 4 - 2026-12-24 05:51

**Question**: do Step 3.7 and Step3-VL read pictures as their own code does?

**Command**: `python3 -P scripts/small_vlm_tiny_reference.py --only step3p7 --remote <dir>` (and `step3_vl`), then
`scripts/local_ci.sh --tests --cuda --filter='test(/small_vlm_tiny::step3/)'`.

**Findings**:
- The published `Step3p7ForConditionalGeneration.forward` accepts `pixel_values` and does not pass them on, so a picture has
  no effect there. The golden calls the inner model, which takes them.
- The published GGUF converter hard-codes the full tower's size. The script converts with a changed copy in memory.
- Step 3.7's GGUF did not load: llama.cpp writes the DeepSeek-style BOS name with spaces, and our tokenizer built its BOS rule from
  the name in a syntax that splits at spaces. This reaches every GGUF with such a BOS name.
- Then our prompts were longer than the golden's. Ours were right: Transformers 5 gives a `LlamaTokenizerFast` SentencePiece's
  splitting in place of the byte-level one its `tokenizer.json` asks for, which drops spaces and newlines. The golden now reads
  `tokenizer.json` as it is.
- Both pass: pixels, token runs, chats alone and together, safetensors and GGUF pair, CPU and CUDA, paged and not.

**Implication**: the tower, crops and prompt are right. A real checkpoint of Step3-VL is small enough to check too.

## Run 5 - 2026-12-24 06:16

**Question**: do the published draft layers draft what they should?

**Command**: `scripts/published_tiny_mtp.py`, called by the reference script, then
`scripts/local_ci.sh --tests --cuda --filter='test(/published_tiny::mtp/)'`.

**Method**: with the decoder block of the reference code, fit the heads' projection and norms (and Step's own output layer) until
their chained drafts are the model's greedy answer. An engine that computes the heads the same way has every draft taken.

**Findings**: llama.cpp's server took 16 of 16 drafts for Hy3 (one head, two drafts a step) and 18 of 18 for Step 3.5 (three
heads). So did ours, from safetensors and GGUF, on the CPU and CUDA. Drafting needs paged attention, as for every model here.
Step's greedy answers rarely lead by 0.1, so the golden takes one that leads by 0.04, twice the CUDA tolerance.

**Implication**: Hy3 and Step 3.5 are done. HunyuanVL and Hy4 are next.

## Run 6 - 2026-12-24 06:55

**Question**: does HunyuanVL read pictures as published?

**Command**: `python3 -P scripts/small_vlm_tiny_reference.py --only hunyuan_vl`, then
`scripts/local_ci.sh --tests --cuda --filter='test(/small_vlm_tiny::hunyuan/)'`.

**Findings**:
- The port could not load a published file: the config nests its text fields (version 1.0 has them flat), the tensors have other
  names, and the prompt never held a picture, since the model ran on the text-only processor.
- Text chats agreed at once and every picture chat was 4 to 8 off, from safetensors and GGUF alike. Transformers 5.19 joins the
  rotary table's two halves and splits the whole by twice each section, so the two features of one rotated pair turn by two
  different position planes. llama.cpp and vLLM split each half, so a pair turns by one plane.
- The published HunyuanOCR settles it, run by Transformers on two made pages of printed text. With its own split it answered a prompt
  with both pages by "the text in the picture is" and stopped; with split halves it read the page. The mean loss of the true text
  over eight prompts was lower with split halves in seven (two pages: 0.307 against 0.440).
- The golden is Transformers with the halves split; its own split is one of the mistakes the fixture has to see (8.4).
- llama.cpp writes the sections as signed integers and leaves out the position table's class row.
- After that both formats pass: alone and together, CPU and CUDA, paged and not, and a UQFF reload.

**Implication**: the port follows the published weights. The real checkpoint should answer as Transformers with split halves does.

## Run 7 - 2026-12-24 07:20

**Question**: does Hy4 run as published, its MTP layer included?

**Command**: `python3 -P scripts/published_tiny_reference.py <llama.cpp> <build> --remote-code <dir> --only hy4`, then
`scripts/local_ci.sh --tests --cuda --filter='test(/published_tiny::(hy4|mtp|answers|uqff)/)'`.

**Findings**:
- The old port shared nothing with the published model but its name: no residual streams, no attention gate or sinks, no indexer, and
  other tensor names. It is now a DeepSeek family model; the streams are a part of the shared stack.
- Transformers rotates the two halves of a head's rotary features. llama.cpp and vLLM rotate neighbours, and vLLM's code says why: the
  checkpoint was trained so. Transformers also leaves the two latent norms at its default epsilon. The golden is Transformers with
  both changed, and llama.cpp is within 9.95e-07 of it.
- A search for a seed whose selections are clear ran for 900 seeds in vain: the causal mask is the type's lowest value and not
  -inf, so every short row looked tied. Fixed in the script.
- A batch failed on both devices, since the indexer's keys that ride in the K cache leave the batch's stride broken, and paged
  attention failed since the logits with a sink were not contiguous.
- The MTP layer's reference is vLLM's code: it has the block without streams, its own indexer, and a zeroed first embedding. The
  fitted head has every draft taken. llama.cpp's converter leaves the layer out, so there is no GGUF check.
- Reloading what an ISQ load wrote failed for Hy3 on CUDA before Hy4 was reached: experts whose rows fit no Q8_0 block stay a plain
  tensor, which the CPU's expert kernel took and CUDA's refused. CUDA now takes the CPU's way for those.
- Correction to Run 5: a CUDA build has paged attention on the GPU alone, so the drafts are checked there and not on the CPU.

**Implication**: Hy4 passes. All it lacks is a run on real weights, which this machine cannot hold.

## Run 8 - 2026-12-24 07:28

**Question**: does HunyuanOCR answer on its real weights as its references do?

**Command**: `scripts/small_vlm_parity.py hunyuan_vl <checkpoint> <image> <image> --question "Extract the text in the image."`, the
reference being Transformers with split rotary halves in f32 on the CPU; then `--gguf` with a pair, and `--gguf-reference` with
llama.cpp on the CPU. The images are two made pages of printed text, one with a table.

**Findings**:
- Safetensors in f32: all nine answers (text, each page, both pages; alone, again, together) have the reference's tokens and prompt
  lengths (8, 299, 593, 896). Log-probabilities are off by 0.064 at most, over the 0.05 the script allows for f32: the prompt's
  attention kernel takes 16-bit operands. The engine took 6.0 GB of the GPU.
- A GGUF pair converted from the same checkpoint gives the same: every token, off by at most 0.064.
- The published GGUF pairs hold other weights (the text chat alone answers differently), so they compare with llama.cpp only. Text is
  off by 0.08 in bf16 and 0.41 in Q8_0, pictures by 0.9 to 1.8, and some answers part after 4 to 33 tokens.
- That is llama.cpp's part: on the pair converted from the checkpoint it is as far from us (0.41 to 1.0 on pictures, 0.06 on text),
  where we are within 0.064 of Transformers. It resizes with Lanczos where Transformers has bicubic, and has a quick GELU. Pages
  that need no resizing were still 0.9 to 1.1 off, so the filter is not all of it.

**Implication**: HunyuanOCR works and goes on the supported list.

## Run 9 - 2026-12-24 09:42

**Question**: does each test fail when one of the fixes is undone?

**Command**: a script that edits one place a model, runs the tiny tests, and restores it; 21 rounds.

**Findings**:
- These fail the test of their model: Hy3 without the router's renormalisation; Step's clamp before `silu`, its norms without the
  added one, its sliding layers with the full layers' RoPE; the tower without rotation; no `<patch_newline>`; HunyuanVL's q/k norm
  before the rotation, rows for columns, every image the first, the position table read from its class row, no newline, no last norm;
  Hy4 with halves rotated, the indexer's rotated part first, no sinks, `silu` before the clamp, no gate, wrong streams; a BOS name
  with spaces; the two sides that have to be contiguous; plain-tensor experts on CUDA.
- Of the draft layers: the block without its window, one head for three, no output layer of their own, and Hy4's without an indexer.
- Five passed at first. Step's crop rule (a rest under a fifth of a window makes no crop) was met by no image, so the
  thin one is now 1100 long. The other four were in the draft layers: which side of a final norm a head reads (two of them), and
  the zeroed first position of Hy3 and Hy4.
- The norms were so even that both sides gave the same drafts. The heads are now trained to miss a draft on the wrong side, with
  uneven norms. The first try trained a miss for drafts counted from the prompt's end, and our engine starts one token later, so
  the misses are now asked for from every start. All fail as they should since.
- The first position: vLLM zeroes its embedding, llama.cpp does not. Trained to need the zero, Hy3 lost a draft in llama.cpp (15
  of 16). No published code settles it, so the heads are trained to give the same drafts either way, and no test pins it. Ours zeroes.
- All 57 tests of the published tiny models, the small vision models and the encoders pass on the CPU and CUDA.

**Implication**: the tests hold the fixes in place. What is left is Step3-VL on its real weights.

## Run 10 - 2026-12-24 09:58

**Question**: does Step3-VL-10B answer on its real weights as llama.cpp does, and do the models beside these still pass?

**Command**: `scripts/small_vlm_parity.py step3_vl <dir> <image> <image> --dtype bf16 --gguf <Q4_K_M text>,<F16 projector>
--gguf-reference <llama-server>`, llama.cpp on the CPU, ours with 14 of 36 layers and the tower on the GPU, the images those of Run 8.
Then the tests of the shared decoder, the DeepSeek family and the expert kernels, and of the models built on them, with CUDA.

**Findings**:
- The prompts have llama.cpp's lengths (16, 437, 521, 962). Eight of the nine answers have its tokens for all 48 asked for, those over
  a cached prefix and the four at once too. The text question parts at token 34, and not when it is asked again.
- Log-probabilities are off by 0.59 to 1.14, over the 0.75 the script allows in six answers. Both sides round a 4-bit model in their
  own way: ours computes the tower in bf16 and splits the layers over two devices, llama.cpp runs on the CPU alone.
- The engine took 7.9 GB of the GPU at most.
- A first start failed, since `--device-layers` takes no CPU entry: the layers left over go there.
- 792 of 792 tests pass.

**Implication**: Step3-VL is right. Hy3, Hy4, Step-3.5-Flash and Step-3.7-Flash stay marked as never run on their published weights.

## Run 11 - 2026-12-24 10:03

**Question**: do these ports still answer as published on top of the Trinity, Laguna, Kolibri-1, K2 Horizon, SmallThinker, GroveMoE
and Spark 2.5 repairs, with one implementation of what both sets of repairs added to the shared decoder?

**Commands**: the branch moved onto the new master, then the published-name, small-vision and shared-decoder tests with CUDA, the
reference script again for Hy3, Hy4 and Step-3.5, and undo-one-fix rounds for the code that moved.

**Findings**:
- One output gate (`OutputGate`) for the shared decoder and DeepSeek's latent attention, one count of heads for sliding layers
  (`local_heads`), one router spec, one place for a selection bias, one reading of `rope_parameters`, one sizing module. Hy3, Step-3.5
  and K-EXAONE have the loader every spec-only model has; image models take the same sizes and patterns.
- A new test holds the sizes and quantization patterns against the published names and shapes of seven models, draft layers
  included. Its first run found 120 bytes too many for SmallThinker: a selection bias was counted for a router without one.
- The reference script writes the same bytes as before for all three models, with llama.cpp within 1.3e-05 and all its drafts taken.
- 62 of 62 published-name and small-vision tests pass; 1722 of 1723 of the decoder, DeepSeek, GGUF and quantization tests and
  the models built on them. The one failure
  (a full device evicting an idle model) reads the GPU's free memory, which others were using, and passed when run again.

**Implication**: the two sets of repairs share their code, and neither lost a fixture.

## Run 12 - 2026-12-24 10:14

**Question**: what is Step3-VL's 0.59 to 1.14 of Run 10: is it there without a picture, and how far is llama.cpp from itself?

**Command**: five text prompts, 48 greedy tokens each, on the same Q4_K_M text file: llama.cpp on the GPU (flash attention on and
off) and on the CPU (repacked weights and not), ours whole on the GPU (bf16 and f32) and whole on the CPU (f32). Every pair is
compared up to the first token they differ in, over the shared entries of the top 20 above -10.

**Findings**, worst difference, and the mean over all entries:

| | llama.cpp GPU | llama.cpp CPU |
|---|---|---|
| ours, GPU f32 | 0.57, 0.071 | 1.10, 0.193 |
| ours, GPU bf16 | 0.47, 0.085 | 1.29, 0.195 |
| ours, CPU f32 | 1.09, 0.183 | 0.97, 0.179 |

| llama.cpp against itself | worst | mean |
|---|---|---|
| GPU, flash attention on or off | 0.49 | 0.068 |
| CPU against GPU | 1.17 | 0.188 |
| CPU, repacked weights or not | 1.14 | 0.172 |

- Ours is the build of Run 10, from before Run 11.
- Text alone has the gap. On the GPU both engines are as close to each other as llama.cpp is to itself with another attention
  kernel, and ours in f32 has llama.cpp's tokens in all five answers.
- Any CPU run is about 1 from every other run, llama.cpp's two CPU kernels from each other too. A CPU 4-bit product rounds its inputs
  to 8 bits, which is likely the whole of it, though no run without that rounding was made. The mean over the chosen tokens is 0.024 at most.
- Run 10 compared a CPU reference with 22 of our 36 layers on the CPU. With pictures it was no further off than text is here.

**Implication**: the gap is the CPU kernels' rounding, not the port. Real-weight checks of a 4-bit file belong on the GPU on both
sides, one after the other.

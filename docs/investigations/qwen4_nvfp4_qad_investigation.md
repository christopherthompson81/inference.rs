# Qwen4-35B-A3B: NVIDIA's NVFP4 checkpoint against recipe R5

Question: does `nvidia/Qwen4-35B-A3B-NVFP4` (ModelOpt, probably quantization-aware distilled like the Qwen3.8 27B
QAD checkpoint, see `qwen38_qad_investigation.md`) give a lower KLD vs BF16 than R5 (0.03798 wiki, 47.0 GB) at a
size that keeps R5's context and decode speed on the 3090? And, once measured as stored: a hybrid that keeps its NVFP4
experts and quantizes the BF16 rest by our own rules.

Checkpoint layout (hf_quant_config.json, MIXED_PRECISION): NVFP4 (group 16, FP8 group scales, F32 global scale,
static F32 input scale) for every routed expert, stored per expert (`experts.N.{gate,up,down}_proj`); FP8 for the PLE
n-gram table (128 row shards, one `weight_scale` for the table); BF16 for everything else: attention, GDN, shared
experts, router, hyper-connections, embedding, lm_head, MTP (fused BF16 experts), vision. No KV format hint. 46.9 GB.
The model card's evaluation ran vLLM on GB300 with NVFP4 activations; we run q8_1 activations (input_scale unused).

Measure as Run 116 of `qwen4exp_investigation.md`: `inference quantize kld` streamed, 40 x 512 WikiText tokens,
bases `Qwen4-35B-A3B-recipe/llama-bf16-wikib-c512-ch40.kld` (llama.cpp BF16, full vocabulary) and the held-out rust
base (`q8exps-rustb-c512-ch40.kld`).

## Run 1 - 2026-12-15 19:22

Question: does our loader read NVIDIA's layout as stored? Tested on the tiny Qwen4 fixture rewritten into it
(`qwen4_modelopt_checkpoint_scores_as_its_values` in `qwen4exp_text_tiny.rs`): experts as per-expert NVFP4
(`experts.N.{gate,up,down}_proj.{weight,weight_scale,weight_scale_2}`), the n-gram table as 2 E4M3 shards under one
`ngram_embedding.weight_scale`, the release's `quantization_config` shape (modelopt, MIXED_PRECISION), against a
twin checkpoint holding the decoded values (CPU, F32).

Headers (range requests; the download runs at ~3 MB/s over Wi-Fi, the wired link has no address): experts U8
`[rows, cols/2]`, F8_E4M3 `[rows, cols/16]`, F32 scalars `weight_scale_2` and `input_scale`; table shards F8_E4M3
`[1250028, 128]` x 128 (20.5 GB), one F32 `[1]` scale; MTP experts fused BF16 `gate_up_proj [256, 1024, 2048]`.

Raw findings:
- As first written the ModelOpt checkpoint loaded without error and scored 5.52 off its values. Bisected: the table
  alone (experts left BF16) is the 5.5; the experts alone 0.0119.
- Table: the shards each matched the table's FP8 rule (ModelOpt targets match by substring) and loaded without their
  scale. Fix: `NgramTable` reads E4M3 shards under one table scale as raw E4M3 on the host (20.5 GB of RAM for the
  real one, half the BF16 table) and scales the rows each gather reads. After it the table contributes nothing (the
  error equals the experts-alone 0.0119 to every digit).
- Experts: ModelOpt `NVFP4` means W4A4 here: the CPU quantizes activations to NVFP4 by the static input scale. The
  error follows the scale (input_scale 0.01: 0.025, 1: 0.012, 100: 0.18), so the weights decode right and the 0.012 is
  activation rounding. With `W4A16_NVFP4` (no input scales) the checkpoint scores as its values within 1e-3; the test
  uses that, the W4A4 arithmetic has its own tests (`nvfp4_checkpoint_tests.rs`).
- Parity question for the real model: per `qwen38_qad_investigation.md` Run 1, sm86 CUDA runs ModelOpt NVFP4 as
  GGUF NVFP4 blocks with q8_1 activations and ignores the input scale, where the CPU emulates W4A4. NVIDIA trained
  (QAD) for W4A4; q8_1 is more precise. Which is closer to BF16 is a measurement, not a given.
- Side finding: with a ModelOpt config present, experts the config doesn't quantize are still looked up per expert
  (`experts.0.gate_proj.weight`), so a fused BF16 stack beside a ModelOpt config fails to load. The release doesn't hit
  it (every layer's experts are NVFP4; the MTP head's fused BF16 experts sit under `mtp*`, to check on the real load).

Next: when the download lands, load it on CUDA (resident or planner offload), score KLD vs the BF16 base and the rust
base, then the same on the CPU path for the W4A4 vs q8_1 question.

## Run 2 - 2026-12-16 06:17

Question: is this checkpoint a post-training quantization of Qwen's BF16 release, or a distillation (QAD) that moved
the model? If it moved, KLD against BF16 cannot rank it (`qwen38_qad_investigation.md` Run 2). The card says "Post
Training Quantization", but it is vague, and NVFP4 beats BF16 on 5 of its 6 evals.

Method: range requests against `Qwen/Qwen4-35B-A3B` (BF16, by revision) compared with the local download; scripts
kept in the scratchpad, not committed.

Raw findings:
- Experts, gate_proj of experts 0, 7, 200 in layers 0 and 20: under the stored scales, 99.81-99.96% of the FP4 codes
  are the nearest grid value to the BF16 weight (the rest near ties); cosine to BF16 0.99668-0.99670 in all six. Block
  scale over amax/6: median 1.03, p5 0.91, p95 1.57, so scales were searched (calibrated PTQ), weights rounded to nearest.
- BF16-kept tensors (shared experts, router, hyper-connection norms, attention o_proj, q/k norms, indexer norms in
  layers 0, 20, 39; 21 tensors): byte-identical to Qwen's current main.
- MTP head: differs from Qwen's main (Dec 8 update) and the Dec 7 update, and is byte-identical to revision
  849378c8db (Dec 4), Qwen's original head.

Implication: a PTQ of the original release; the main model is Qwen's weights rounded, so KLD against the BF16 base
ranks it with the recipes. Its MTP head is the original one, which predates the update that gave Qwen4 MTP +31%
(`--mtp-checkpoint`); speed runs with MTP should load the updated head.

Next: the KLD run of Run 1's plan.

## Run 3 - 2026-12-16 06:29

Command: `inference quantize kld -m Qwen4-35B-A3B-NVFP4 --kld-base Qwen4-35B-A3B-recipe/llama-bf16-wikib-c512-ch40.kld`
(streamed, CUDA), then R5 and R4 with the same binary.

Engine fixes needed first, each found by the run failing:
- "imatrix quantization requires an ISQ type": the release's text `model_type` is `qwen4_moe_text`, the loader table
  knew only the preview's `qwen4_exp_text`, so a streamed load could not take the text model and fell to the
  multimodal pipeline (which has no streamed path). The table rows take model-type aliases now. Every earlier Qwen4
  score was a GGUF, so nothing had loaded a release safetensors checkpoint this way.
- "PendingIsqLayer is in an invalid transitional state": a failed background layer job left the layer in a state that
  hid its error. It keeps the error now: "NVFP4 CUDA inference requires the cuda and cutile features".
- That one: a host ModelOpt NVFP4 expert stack moved to the GPU only became GGUF NVFP4 blocks when 2-D (Qwen3.8's
  dense layers); stacks fell to the cuTile path. Stacks convert now, each expert's tensor scale its own (tensor scales
  are per row, `[experts, rows]`, constant within an expert). Break probe: the conversion skipped fails the new test with
  the run's error.

Raw findings (same session, base PPL 7.5550; R5 and R4 equal Run 116 of `qwen4exp_investigation.md` to every digit):
```
model                  bytes      KLD mean   median    p99      same top   PPL
NVFP4 (NVIDIA PTQ)     46.88 GB   0.06377    0.02274   0.7490   90.35%     7.6161
R5                     47.00 GB   0.03798    0.01302   0.4146   92.30%     7.5137
R4                     43.24 GB   0.04753    0.01684   0.5097   91.35%     7.5803
```
Streamed scoring took 44 s, 48 GB of RAM.

Implication: at R5's size NVIDIA's checkpoint is 68% further from BF16, and further than the smaller R4. It spends its
bytes on 4.5-bit experts with no importance weighting and an FP8 n-gram table; the recipes give the bytes to the
tensors that measure as sensitive. Activations here are q8_1 with the input scale ignored; the W4A4 arithmetic NVIDIA
calibrated for rounds activations further, so it can only add error on a PTQ checkpoint (Run 2: not trained for it),
and is not worth a CPU run. Nothing here beats R5 for the 3090.

Next: none for this checkpoint; the loader fixes go in with the ModelOpt n-gram table work.

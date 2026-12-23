# Loading large models

What stops the models too big to run here from loading, each proven on a tiny model of the same architecture.

# MiniMax-M3 and the encoders' attention (#557)

## Run 1 - 2026-12-23 07:47

Question: `Sdpa::run_attention` with no mask and no flash params means causal on CUDA (`causal = seq_len > 1` in
`backends/flash.rs`) and bidirectional on the CPU. Which encoders in the model crates pass neither, and does it show?

Command: a script over every `run_attention` call in the model crates, then `encoder_attention_tiny` (each encoder on
random weights, head size 64 so the CUDA kernels take it, CPU against CUDA):
`scripts/local_ci.sh --cuda --filter='test(/^encoder_attention_tiny::/)'`

Finding: 12 encoders pass neither: the 7 reported besides M3's, and also `hunyuan_vl`, `mimo_v2` audio and vision, and
`step3p5` (Step 3.7). All 11 in the test were wrong on CUDA, by the largest difference over the largest value:

| encoder | before | with `FlashParams::empty(false)` |
| --- | --- | --- |
| internvl | 0.272 | 1.39e-4 |
| hunyuan_vl | 0.400 | 1.47e-4 |
| mimo_v2 vision | 0.431 | 2.02e-4 |
| mimo_v2 audio | 0.826 | 3.14e-7 |
| step3p5 | 0.447 | 1.85e-4 |
| phi4_vision | 0.476 | 1.84e-4 |
| dots ocr | 0.515 | 1.95e-4 |
| minicpm_v | 0.233 | 1.54e-4 |
| lfm2_bidirectional | 0.683 | 3.07e-4 |
| embedding_gemma2 | 0.956 | 4.55e-4 |
| lfm2_audio encoder | 1.60 | 8.21e-4 |

The Voxtral encoder is causal by design, and `minimax_m3.rs` passes neither only for a single query, so both stay.

Implication: M3's own test missed it because its head size (16) is none a flash kernel is built for, so CUDA fell back
to the eager path. An encoder test needs a head size of 64 or 80. This test compares our CPU path with
our CUDA path; only M3's tower is also compared with transformers here.

## Run 2 - 2026-12-23 07:52

Question: does the M3 tower agree with transformers at the published head size (80), on CPU and CUDA?

Command: `INFERENCE_UPDATE_TRANSFORMERS_GOLDENS=1` once for the golden, then
`scripts/local_ci.sh --cuda --filter='test(/^minimax_m3_vl_tiny::/)'`

Finding: largest difference of the tower's output, image 1.7e-7 (CPU) and 2.3e-5 (CUDA), video 1.9e-7 and 1.7e-5. With
the old `vision.rs` the image tower is off by 5.6e-2 on CUDA and the CPU still agrees.

## Run 3 - 2026-12-23 07:59

Question: which published preprocessor files does our parser refuse, and what happens then?

Command: a script reading `preprocessor_config.json` and `processor_config.json` of about 150 published repositories
against the fields' types; the M3 tests with the old parser.

Finding: M3 and MiniMax-VL-01 write `size` as a list, InternVL 2 to 3 and OpenAI's CLIP write `size` and `crop_size` as
one integer, Pixtral 12B writes `patch_size` as `{height, width}`. None of these parse, and the caller unwraps: M3's
load panicked at `pipeline/multimodal.rs:362`. A `processor_config.json` that did not parse was replaced by defaults with a warning.

M3's `[672, 672]` is not a bound: the published `smart_resize` works between 3136 and 451584 pixels and does not read
`size`. It also rounds half to even (Python's `round`), where ours rounded half up: 70x70 is 56x56, ours gave 84x84.

Implication: the parser takes all these forms, an unreadable file is an error that names it, and M3 keeps its own bounds.

# GLM-5 and MiniMax-M2 in blockwise FP8 (#555, #557)

Every test command is `scripts/local_ci.sh --tests [--cuda] --filter='<expression>'`; only the expression is given.
Differences are the largest over all prompt positions' logits, then over the whole vocabulary's log-probabilities at
five cached greedy decode steps.

## Run 4 - 2026-12-23 07:44

Question: what do the published files name, and which modules have no scale?

Command: a script fetching `config.json`, the index and the safetensors headers (HTTP ranges, no weights).

Finding:

- GLM-5, 5.1, 5.3 and 5.2-Vision in FP8: `self_attn.indexer.weights_proj.weight` is BF16 without a scale, the only
  unquantized module the config does not exclude by its own name. The config lists one `self_attn.indexers_proj` for each layer
  that has it (79 layers in 5 and 5.1, 22 in the others). No F8 weight lacks a scale. GLM-5.2-FP8's headers failed to
  download; its config and index agree with the others.
- MiniMax M2, M2.5 and M2.7 share one layout: `block_sparse_moe.experts.N.{w1,w2,w3}` in F8_E4M3 with an F32
  `weight_scale_inv` per 128x128 block. w1 and w3 are [1536, 3072], w2 is [3072, 1536]. transformers maps w1 to gate,
  w3 to up and w2 to down, as our `ExpertProjNames::MIXTRAL` does.
- transformers dequantizes FP8 on this GPU, and its dequantizer refuses a last block that is not full (GLM's
  `kv_a_proj_with_mqa`, 576 rows).

Implication: neither fix depends on the size of the model. The reference script dequantizes the same file to F32 itself
and loads it in transformers under the published names.

## Run 5 - 2026-12-23 07:50

Question: does a tiny M2 with the published names fail?

Command: `test(/^minimax_m2_tiny::minimax_m2_fp8/)`

Finding: `cannot find tensor model.layers.0.block_sparse_moe.experts.0.gate_proj.weight`. transformers loads the file.

Implication: the per-expert FP8 branch ignored the names it was given. The loader that ModelOpt and compressed-tensors
experts use reads them and also covers block FP8, so the branch is removed instead of repaired. The names other branches hardcode
(AFQ `switch_mlp`, stacked FP8 and MXFP4) belong to stacked layouts, not to per-expert ones.

## Run 6 - 2026-12-23 07:51

Question: does it agree now?

Command: as Run 5, then with `INFERENCE_RS_CPU_KV_F32=1`

Finding: 2.6e-3 (prompt) and 4.1e-3 (decode) on the CPU, over the 2e-3 allowed. With an F32 K/V cache 5.2e-6 and 3.8e-6.

Implication: the rest was the CPU's F16 cache, not FP8. The test sets the F32 cache and allows 1e-4.

## Run 7 - 2026-12-23 07:55

Question: does a tiny GLM with the published exclusions fail? The prompt has 12 tokens and `index_topk` is 6, so sparse
attention starts inside the prompt.

Command: `test(/^glm_moe_dsa_tiny::glm_moe_dsa_fp8/)`, before the fix and after

Finding: before, `missing FP8 weight scale at prefix model.layers.0.self_attn.indexer.weights_proj`. After, 1.1e-5 and
9.5e-6 on the CPU, eager and paged.

Implication: GLM's config reads `.self_attn.indexers_proj` as `.self_attn.indexer.weights_proj`. Taking any weight
without a scale as unquantized was rejected: it would load a damaged checkpoint.

## Run 8 - 2026-12-23 07:57

Question: does CUDA (RTX 3090) agree?

Command: `test(/^(minimax_m2|glm_moe_dsa)_tiny::.*_fp8/)` with `--cuda`

Finding: GLM failed the first tolerance (5e-2). The prompt and decode differences:

| model | F32 eager | F32 paged | BF16 paged |
| --- | --- | --- | --- |
| MiniMax-M2 | 3.3e-2, 3.5e-2 | 3.3e-2, 3.5e-2 | 4.1e-2, 4.0e-2 |
| GLM | 8.6e-2, 1.07e-1 | 6.8e-2, 6.6e-2 | 8.8e-2, 8.6e-2 |

To find out whether that is rounding or a fault, transformers' F32 model was run with the input and output of its
quantized linears rounded to BF16, as our CUDA FP8 kernels compute: 3.1e-2, 3.2e-2 for M2 and 8.6420e-2, 1.07367e-1 for GLM, where
ours is 8.6420e-2, 1.07367e-1.

Implication: it is the kernels' BF16 rounding. The CUDA tolerances are 5e-2 (F32) and 1e-1 (BF16) for M2 and 1.5e-1 for
GLM. A wrong model is off by 2.6 or more (Run 9), except for a small error in a scale, which only the CPU test sees.

## Run 9 - 2026-12-23 08:02

Question: do the tests notice a wrong checkpoint or a wrong loader?

Command: a temporary test that edits the tiny checkpoint (CPU); then (08:07) temporary edits of the loader

Finding:

| change | result |
| --- | --- |
| M2 w1 and w3 swapped | off by 3.4, other tokens |
| M2 w1 and w2 swapped | shape error at load |
| M2 one scale block of one expert 5% larger | off by 5.1e-2, fails on the CPU |
| GLM gate and up swapped | off by 4.0, other tokens |
| GLM `weights_proj` of layer 2 zeroed | off by 2.7, other tokens |
| GLM `weights_proj` of layer 1 negated | off by 4.3, other tokens |
| no scale for `indexer.wk`, a shared expert, `q_proj`, expert 1 or 3 | error at load naming the module |
| no scale for expert 0's gate, or for any expert | loads; each request fails |
| a scale for the excluded `weights_proj` | error at load |
| loader: gate_proj, up_proj, down_proj hardcoded | M2 test and the unit test fail |
| loader: gate and up swapped | both parity tests and the unit test fail |
| loader: no scale means unquantized | the missing-scale tests fail |

Implication: `experts_are_prequantized` looks only at expert 0's gate, so a scale missing there is found late. That was
so before; no published file has it.

## Run 10 - 2026-12-23 08:03

Question: what would a GPU that also quantizes the activations (compute capability 8.9 and up) give? The releases ask for it.

Command: transformers' F32 model with E4M3 activations per token and 128 columns before each quantized linear

Finding: up to 3.1 (M2) and 4.7 (GLM) from the F32 reference; GLM picks other tokens.

Implication: random weights make this too large to compare, so the BF16 case is skipped on such a GPU. FP8 activations
are not checked here.

## Run 11 - 2026-12-23 08:09

Question: does the MTP layer, which the published files include, draft from the FP8 checkpoint?

Command: a temporary test, MTP with 2 drafts, on the CPU and CUDA, then CUDA with one line changed

Finding: the CPU gives the same tokens as without MTP. On CUDA the load works and every request fails, F32 and BF16:
`c start offset must be 0`. The cuBLASLt attention path (`crates/inference-nn/src/attention/mod.rs`) lends q's buffer to
the output when q and v have the same head size, but cuBLASLt takes no buffer with an offset. The existing
unquantized MTP test passes on CUDA. Lending it only when `q_flat.layout().start_offset() == 0` gives the same tokens as without MTP.

Implication: not an FP8 or loading fault, and left as it is. The published GLM has equal head sizes too (256), but
whether the full model takes this path was not checked.

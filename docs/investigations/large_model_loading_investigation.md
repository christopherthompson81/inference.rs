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

## Run 78 - 2026-12-24 17:05

Question: are the sparse indexer's cache slots, its host-built masks and a quantized K/V cache past 2,048 tokens really
wrong?

Command: `cargo nextest run -p inference --test integration -E 'test(/minimax_m3/)'` on the code as it was: four prompts
at once past a small sparsity threshold, and a 2,600-token prompt with the published 16 blocks of 128 against transformers

Finding:

- Slots: wrong without paged attention only. Four sequences at once all failed there, and gave the right answers paged.
- Masks: right, but built on the host as one F32 score per head, query and key. An 8,000-token prompt with 4 heads peaked
  at 1.95 GB; the published 64 heads would need about 17 GB.
- Quantized K/V: refused past 2,048 tokens.

## Run 79 - 2026-12-24 17:31

Question: the same with the indexer's keys kept in the K cache as extra heads, the masks made on the device in slices, and
the sparse gather reading quantized rows?

Command: Run 78's, with and without `--features cuda`

Finding: all pass, on the CPU and CUDA. The 8,000-token prompt peaks at 0.91 GB with the same logits.
Largest difference from transformers at 2,600 tokens, last prompt position:

| K/V | CPU | CUDA |
| --- | --- | --- |
| not paged | 2.6e-6 | 1.8e-3 |
| paged, F32 | 2.6e-6 | 2.8e-4 |
| paged, 8 bits | 2.6e-6 | 1.1e-2 |

The CPU runs a scored prompt in one step, so only its decoded tokens read the 8-bit rows; they agree within 0.1.

On CUDA the 2,600-token prompt with an F32 cache failed at first in the dense layer: "prompt KV gather requires 31981568
bytes, exceeding its preflight workspace limit of 0". A prompt scored whole is split inside its step, and the memory
check counted it as one chunk with no cached prefix. The check now counts the last chunk over the whole prefix. This is
not M3's: any model with a cache the flash kernels do not read (F32) had it.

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

# DeepSeek V3.2, V4 and GLM-5 GGUFs (#549, #550)

`scripts/llama_cpp_tiny_reference.py` builds a tiny checkpoint per architecture with the published config fields, tensor
names and dtypes, converts it with llama.cpp's converter and records llama.cpp's CPU logits (llama.cpp at 6e5718293). The
test is `crates/inference/tests/integration/llama_cpp_gguf_tiny.rs`.

## Run 12 - 2026-12-23 07:56

Question: which names do published files use?

Command: the headers of a DeepSeek V3.2, a GLM-5, a GLM-5.2 and a DeepSeek V4 Flash GGUF, by HTTP range

Finding: `blk.N.indexer.{k_norm,proj,attn_k,attn_q_b}` and `blk.N.exp_probs_b.bias` in all of them; V4 has
`tokenizer.ggml.pre = joyai-llm` and `expert_gating_func = 4`. The metadata keys are those we read.

Implication: our tables and converter are wrong, the metadata keys are right.

## Run 13 - 2026-12-23 08:09

Question: do we load what llama.cpp's converter writes?

Command: `scripts/local_ci.sh --tests --cuda --filter='test(/^llama_cpp_gguf_tiny::/)'`

Finding: no. V3.2 and GLM: `missing a tensor matching .indexer_k_norm.`; V4: ``pre-tokenizer `joyai-llm` is not
supported``. With only the pre-tokenizer fixed V4 stops at `cannot find tensor ...mlp.gate.e_score_correction_bias`.
With all names fixed the files load, but the prompt logits are off by 2.2 (V3.2), 1.1 (GLM) and 0.10 (V4).

Implication: names fixed; the logits need a third engine.

## Run 14 - 2026-12-23 08:12

Question: who is wrong in V3.2 and GLM, llama.cpp or us?

Command: the same checkpoint in transformers and llama.cpp, then the tokens each one's indexer picked

Finding: transformers and llama.cpp differ too, by up to 2.9 and 4.8, and only when the top-k drops tokens. Two causes,
both of the tiny model:
- llama.cpp rounds the activations a BF16 weight multiplies to BF16 (1e-2 on every row; 1e-3 with F32 weights).
- With 2 indexer heads the ReLU leaves many tokens with a score of exactly 0, and the engines break the tie differently.
  With 8 heads V3.2 agrees to 2.5e-3; with 16 V3.2 agrees to 3.5e-3 and GLM to 2.9e-3.

Suspected and ruled out: llama.cpp's shared `get_rope_params_indexer` is half-split where GLM's config asks for interleaved,
but `src/models/glm-dsa.cpp` overrides it.

Implication: neither engine is wrong. 8 heads, and the reference logits come from F32 weights. Ours then agrees: V3.2
2.2e-3, GLM 3.2e-3 at most, on the CPU and CUDA, with and without paged attention.

## Run 15 - 2026-12-23 08:13

Question: V4 is off by 2.1 with the same settings. Is that our model?

Command: transformers, llama.cpp and ours (from the GGUF and from the checkpoint) on 146 rows

Finding: first read as a fault of ours, which was wrong. llama.cpp also quantizes the activations of MXFP4 experts to
int8. With those experts widened to F32 all four agree on every row, to 4e-3. Dead end: widening the finished GGUF with
`llama-quantize ... F32` leaves the routers (`ffn_gate_inp`) in BF16, enough to be off by 2.1 again, and the file has
4 dimensions on every tensor, which our loader refuses (`expected: [32], got: [1, 1, 1, 32]`).

Implication: the script widens the tensors itself. On the CPU V4 agrees to 2.8e-3.

## Run 16 - 2026-12-23 08:17

Question: V4 is still off by 2.1 on CUDA only. A fault, or our MXFP4 kernel, which quantizes activations to int8 too?

Command: the same GGUF with the experts stored as BF16, which holds their values exactly

Finding: 2.8e-3 on CUDA, with and without paged attention.

Implication: it is the kernel's rounding. The MXFP4 file is compared on the CPU, the BF16 one on both. V4 with MXFP4
experts on CUDA is therefore not checked against another engine.

## Run 17 - 2026-12-23 08:20

Question: does llama.cpp run what our converter writes, and does the sparse attention matter to these logits?

Command: `scripts/llama_cpp_tiny_reference.py ... --cli target/debug/inference`; llama.cpp with top-k 256

Finding: V3.2 and GLM run, with logits identical to those of llama.cpp's own file. V4 was refused: `loader currently expects
sqrtsoftplus MoE scoring`. We wrote `expert_gating_func` 5; llama.cpp's value is 4. Our reader takes any unknown value as
sqrtsoftplus, so our own round trip did not see it. With 4, V4's logits are identical too. Keeping every token moves the
prompt logits by 2.9 to 4.0 (V3.2), 2.2 to 3.9 (GLM) and 0.9 to 2.7 (V4).

Left out of our files: V3.2's MTP block, which llama.cpp's converter writes. Our converter does not read V4's published
MXFP4 experts (`layers.0.ffn.experts.0.w1.scale`), so V4 was converted from a checkpoint with them decoded.

Implication: fixed; a test compares our converter's tensor names and score function with llama.cpp's files.

## Run 18 - 2026-12-23 08:29

Question: is the `c start offset must be 0` failure the attention call that lends q's buffer to cuBLASLt, and is lending
safe when the offset is 0?

Command: `scripts/local_ci.sh --tests --cuda --filter=...` over a new attention case (one head, queries narrowed to
positions 2-4 of a buffer of 5) and the tiny FP8 GLM checkpoint with MTP, both before any fix

Finding: the attention case fails with "`c` start offset must be 0". The MTP test failed for a reason of its own (MTP needs
paged attention); with that corrected it still fails before the fix, with "The model failed to process the request".
Lending never aliased q: `batch_matmul` clones the slice it is given, and cudarc's `CudaSlice::clone` allocates and copies,
so the call copied q into a new buffer and then overwrote the copy. No other caller outside the tests passes an output.

Implication: lending saved nothing and cost a copy, so the call passes no output, which lifts the offset condition too.

## Run 19 - 2026-12-23 08:41

Question: with the fix, does the drafted decode match the model without drafts?

Command: the same filter with the fix, then the MTP decode and the plain one scored by the CPU model

Finding: requests succeed, but the fourth token differs, 58 with MTP and 108 without. The CPU scores them -3.3435 and
-3.3513, so it is a near tie that BF16 linears flip, and the CPU's own choice is the MTP one. Every drafted token's logprob
is within 0.03 of the CPU's.

Implication: the test scores the drafted tokens on the CPU instead of comparing two greedy decodes. Both
tests fail with the old argument put back and pass without it.

# GGUFs with four dimensions for every tensor

## Run 20 - 2026-12-23 08:44

Question: what does the current llama-quantize write that we refuse, and which shapes can we still tell apart?

Command: `llama-quantize <file> <out> COPY` (llama.cpp at 6e5718293) on the tiny GLM GGUF, on the tiny Kimi-VL
projector and on a published OCR projector, then `test(/llama_quantize|unit_dims|written_in_full|round_trip/)`; a
script over the tensor tables of the GGUFs kept here.

Finding: every tensor has four dims, a vector `[1, 1, 1, 32]`. Without the fix all four new tests fail; with it the
rewritten GLM file agrees with llama.cpp's logits as the original does, and the rewritten projector gives the same
tokens and log-probabilities, bit for bit.

Dead end: dropping leading ones from any tensor of four dims. Existing files hold real ones: Gemma 3n's
`v.conv_stem.conv.bias` is `[1, 8, 1, 1]` in the tiny file, the parakeet encoder's depthwise kernels are `[1, 1, c,
k]`, a SAM position table is `[1, 64, 64, 768]`. `gemma3n_mmproj_round_trips` caught it, and it was no matter of the
test's expectation: the Gemma 3n binding refuses `[8, 1, 1]`, so a projector with the shape our writer gives it would
have stopped loading. The ones are now dropped only when every tensor of the file has four dims.

In a rewritten file a real size of 1 in front is lost for good. The loader gives a tensor back in the shape a layer
asks for when the two differ by sizes of 1 only, a linear takes a bare vector as one row, and the Gemma 3n and
parakeet bindings, which match on the shape, know the short forms.

Implication: `llama-quantize` output loads for text and projector files. The rewritten Gemma 3n and parakeet shapes
are tested on the bindings only, not by running those models.

# Chat prompt formats against the models' own encoders

## Run 60 - 2026-12-23 08:49

Question: what do the encoders write, and how far are the templates we have, and those in published GGUFs, from it?

Command: `scripts/prompt_format_reference.py` with the small files of each repository (it runs Kimi K3's and DeepSeek
V3.2's and V4's encoders and renders MiniMax-M1's template), then every template rendered over the same conversations
in jinja2 with the engine's settings and variables.

Finding: the encoders reproduce DeepSeek's own published test prompts (V3.2's test, V4's first two). Every marker is one
token in each published tokenizer. K3 had K2's markers in our template, and V3.2 and V4 had no template. Templates that
published GGUFs embed match plain chats and fail elsewhere:

| template | cases that differ |
| --- | --- |
| DeepSeek V4, llama.cpp's and unsloth's | 25 to 26 of 34 |
| DeepSeek V3.2, unsloth's | 11 of 27 |
| DeepSeek V3.2, llama.cpp's | 18 of 27 |
| Kimi K3, unsloth's | 7 of 33 |
| Kimi K3, llama.cpp's | 14 of 33 |

The usual causes: tool results in the order sent and not in the order of the calls, the blank line before the tools
missing without a system message, an effort ignored that the encoder refuses or writes, arguments spelled anew.

Implication: our templates replace those too, where the embedded one is recognizably of the same format.

## Run 61 - 2026-12-23 08:50

Question: DeepSeek V4's encoders read the reasoning effort in two ways. What tells the releases apart?

Command: the encoders, configs, tokenizer configs and generation configs of the V4 repositories compared by md5 and by
key; the templates in the headers of three published V4 GGUFs, fetched by range.

Finding: V4-Flash, V4-Pro and their DSpark repositories ship one encoder: only `max` changes the prompt, with the
"Absolute maximum" text. V4-Flash-0731, V4-Pro-0813 and Flash-Vision-Exp write that text for `high` and a "Beyond
maximum" one for `max`. No config field differs with it: V4-Flash-DSpark's config is identical to V4-Flash-0731's. The
embedded GGUF templates carry the same texts as the encoder of their release.

Implication: the rule is a text search, in `encoding/encoding_dsv4.py` or in the GGUF's template: "Beyond maximum" is
the later form, else "Absolute maximum" the first, else unknown. Unknown refuses an explicit effort and renders
everything else, which is the same in all releases. The Python file is read as text and never run.

## Run 62 - 2026-12-23 08:54

Question: K3's encoder tokenizes control tokens and text separately. Does encoding the whole prompt at once, as the
engine does for every model, give the same ids?

Command: K3's vocabulary in `tiktoken`, the encoder's segments one by one against their concatenation, over the recorded
conversations and over texts and names chosen to break it.

Finding: the 28 recorded conversations at the default effort give the same ids. Two things do not. User text that spells
a marker, such as `<|end_of_msg|>`, becomes the control token. An argument or tool name that starts with punctuation, or
ends with a space, merges with the quotes around it: `_id` is `="` `_id` in the encoder and `="_` `id` in the engine.

Implication: not expressible in a template, whose output is one string. Reported, not changed.

Later: both are fixed, see `prompt_text_spans_investigation.md`, Run 6.

## Run 63 - 2026-12-23 09:04

Question: do prompts rendered by the engine have the ids of the recorded ones, from Hugging Face files and from GGUFs?

Command: `scripts/local_ci.sh --tests --filter='test(/^prompt_formats_tiny::/)'`

Finding: yes for all 132 cases (K3 33, V3.2 27, V4 34 for each of its two forms, MiniMax-M1 4), K3 and V4 also through a
GGUF that embeds another template. On the way, a GGUF with markers past the vocabulary did not load, so the test's
markers take the ids of control bytes.

Each part was then broken by hand. All K3 cases fail with the old template or with the embedded one kept, 19 with
`tojson` deaf to `separators` and arguments spelled anew; all V3.2 cases without the template; V4's effort cases when
the encoder file is ignored or every release is taken for the first; all M1 cases without the content rule ("Internal
server error", as reported).

User text with `<|end_of_msg|>` or `</think>` comes out of the engine as the one control token, for K3 and V4 alike:
every model's prompt is encoded as one string, in which added tokens match anywhere.
(Fixed since for every model: `prompt_text_spans_investigation.md`.)

The tiny K3 vision model refused the longer prompt, 524 byte tokens, so its window went from 512 to 1024.

Implication: the formats are right for text that spells no marker. The refusals are request errors with the reason.

## Run 64 - 2026-12-23 09:12

Question: MiniMax-Text-01 and M1 read `message['content'][0]['text']`. Which rule tells such templates apart, without
changing what others get?

Command: the templates kept here and in llama.cpp (132 files) rendered in jinja2 with a user's text as a
string and as one part.

Finding: transformers passes on what the client sent, and vLLM decides by the template's syntax tree: a loop over
`message.content` means parts. Many templates loop over it only when it is not a string, so that rule would change
their input. Rendering tells directly: three templates lose or refuse the string and render the parts, M1's, the
Idefics 3 one in `chat_templates/`, which dropped every text-only message, and a test's own. The 122 that render the
string keep it, and 7 render neither.

Implication: a template that mentions a part's text is tried with a string, and gets lists only when the string is lost
and the list is not.

# Packed int4 experts (Kimi K2.5 and K2.6)

## Run 40 - 2026-12-23 09:19

Question: does the published layout fail on a tiny copy, and how? The copy has the published config keys, tensor names,
types and `quantization_config` (`pack-quantized`: `weight_packed` I32, `weight_scale` BF16, `weight_shape`).

Command: `scripts/local_ci.sh --tests --filter='test(/kimi_k25_int4_experts_match/)'` with the new branch disabled

Finding: `Failed to parse Kimi-K2.5 config: ... compressed-tensors config contains no supported FP8, NVFP4, MXFP4, or
int4 groups`: refused before any weight is read.

Which of our formats holds the values? The code is `q + 8` in four bits, first value in the low nibble, one scale to 32
values, value `q * scale`. MXFP4 and NVFP4 have no 5, 7 or -8. GGUF's Q4_0 has the same codes and groups and a scale in
F16, so a BF16 scale has to be exact in F16. Read by range, 24 random expert scale tensors of each repo (11,010,048
values each): 0.0021 to 0.0356, none negative or zero, all exact in F16.

Implication: Q4_0, whose kernels every backend has, holds the sampled weights without loss. The other scales are not
read; the loader checks each and refuses one that is not exact.

## Run 41 - 2026-12-23 09:29

Question: do the experts as Q4_0 match transformers, and what is left of the difference?

Command: `scripts/local_ci.sh --tests --cuda --filter='test(/kimi_k25_int4|packed_int4/)'`, 12 prompt positions and 6
cached steps against transformers' DeepSeek V3 on the weights decoded to F32. The script's decoder gives what
compressed-tensors 0.17 gives on random codes, bit for bit.

Finding, largest differences:

| | same values unpacked | packed |
| --- | --- | --- |
| CPU | 5.7e-5 | 1.8e-2 |
| CUDA | 7.0e-4 | 7.0e-2 |
| CUDA, 3 of 4 experts cached | | 1.8e-2 |

Swapped nibbles: 2.96. Inverted scale: 3.40. Gate and up swapped: 0.79. All fail.

Implication: the packed experts cost far more than the engines' other differences. Run 42 looks for the cause.

## Run 42 - 2026-12-23 09:41

Question: is that the int8 activations of the Q4_0 kernels, or a fault? DeepSeek V4's MXFP4 experts raised the same
question in Run 16.

Command: `four_bit_kernels_differ_from_exact_products_by_int8_activations_alone`: the kernels against exact products,
once with the activations as they are and once rounded to int8 by groups of 32

Finding, relative errors:

| kernel | int8 activations | exact activations |
| --- | --- | --- |
| Q4_0, one row / 33 rows / experts | 1.7e-7 / 3.9e-7 / 1.0e-7 | 5.7e-3 / 5.4e-3 / 1.2e-2 |
| MXFP4, one row / 33 rows / experts | 7.6e-8 / 3.7e-7 / 7.7e-8 | 4.8e-3 / 5.5e-3 / 1.1e-2 |

Dead ends: with the step in full precision the errors are 2e-4, and 3e-3 to 6e-3 for the experts, whose hidden values
are rounded a second time; that is the F16 the blocks keep the step in, not BF16 hidden values as first guessed.
MXFP4's prompt kernel alone keeps a full step.

On the CPU, Q4_0 over one row is at 1.5e-7 from the int8 product, but MXFP4 and Q4_0 over 33 rows are 5.4e-3 away, as
far as exact products are: they do not round.

Implication: both formats' kernels are right, and int8 activations are the whole difference on CUDA.

# DeepSeek V4's published layout

## Run 43 - 2026-12-23 10:06

Question: do both layouts match transformers, with sparse attention, the last 8 of 134 prompt positions and 6 cached
steps?

Command: `scripts/local_ci.sh --tests --filter='test(/deepseek_v4/)'`; the reference decodes the weights with a script
that follows llama.cpp's converter

Finding, largest differences on the CPU: FP4 5.8e-6, FP8 7.2e-6, the same through our GGUFs (6.7e-6 and 7.2e-6). The
MTP layer has no reference in transformers: its logits are within 1.4e-6 of the same values unpacked.

Dead end: FP8 experts were first off by 3.0, by no fault of the layout. `BlockwiseFP8Linear::dequantize_w` read a stack
of experts as one matrix, which is right only when each has whole blocks of 128 rows; the tiny ones have 64, the
published ones 2048 and 4096. It now reads each expert apart.

Faults put in on purpose, all caught: nibbles swapped (MTP logits off by 2.2), E8M0 inverted (7.4), gate and up swapped
(3.3), `wo_a`'s groups reversed (4.5).

llama.cpp's converter on the FP4 checkpoint writes the 12 expert tensors byte for byte as ours does. It stores the FP8
weights as Q8_0, with loss; ours keeps their values. It refuses the FP8 experts.

## Run 44 - 2026-12-23 10:11

Question: FP4 is off by 0.84 on CUDA. The kernels, or the tiny model making much of little, as asked since Run 16?

Command: the same checkpoints packed and unpacked, with the sparse attention keeping 4 entries or all of them, on CUDA

Finding, largest differences from transformers:

| | FP4 | FP8 |
| --- | --- | --- |
| unpacked, 4 kept | 7.6e-6 | 6.2e-6 |
| packed, 4 kept | 0.84 | 1.12 |
| unpacked, all kept | 7.2e-6 | 7.5e-6 |
| packed, all kept | 7.3e-2 | 5.4e-2 |

The same in llama.cpp on the file of Run 16, against its own F32 logits: off by up to 2.2 with the MXFP4 experts on the
CPU and on CUDA, and also with BF16 ones. With every entry kept its four runs are within 0.1 of each other.

Implication: the 2.1 of Run 16 is no fault of the kernel. Run 42 shows the MXFP4 kernels exact up to int8 activations;
a rounding of 1e-2 changes which entries the sparse attention keeps, and in a model of 4 kept entries one is a
quarter of them. CUDA is held to the references with all entries kept, and unpacked with 4.

## Run 45 - 2026-12-23 10:16

Question: what do tiny checkpoints in the published layouts do before the fix? Two were built from the headers of
V4-Flash, V4-Pro, V4-Flash-0731, Vision-Exp and V4-Flash-Base: FP8 E4M3 weights in 128x128 blocks with E8M0 `.scale` and
MXFP4 experts packed in I8 (`expert_dtype` fp4), or FP8 for every weight and expert with F32 `.scale` (fp8, Flash-Base).

Command: the tests of `deepseek_v4_published_tiny` and the vision one against the sources of the previous commit

Finding: all seven fail. FP4: `unsupported safetensor dtype I8`. FP8: the model loads with every scale ignored, and
stops at the first request with `dtype mismatch in matmul, lhs: F32, rhs: F8E4M3`; taking a scale out of the file
raises no error. Our converter: `layers.0.attn.wkv.scale`, a type it does not know.

Causes: only `weight_scale` and `weight_scale_inv` were known as scale names, and a config with nothing in
`modules_to_not_convert` lets a module without one load plainly; `wo_a` never looked at the quantization config;
`expert_dtype` was not read.

From llama.cpp's converter: the first value of a pair is in the low nibble, E8M0 is `2^(code - 127)`, and both formats
multiply by the scale.

## Run 46 - 2026-12-23 10:20

Question: do the `mtp.` tensors that are no MTP layer get in the way?

Command: `test(/dspark_drafter|published/)`, and a comparison by range of V4-Flash-Base's
`mtp.0.emb.tok_emb` and `mtp.0.head` with the model's own `embed` and `head`

Finding: V4-Flash-0731 and Vision-Exp hold a DSpark drafter there (`mtp.0.main_proj`, `mtp.2.markov_head`,
`confidence_head`). A tiny model with those tensors loads, runs and converts as without them, and asking for MTP is
refused with a message that names DSpark. V4-Flash-Base's two extra tensors equal the model's own in the 32 rows read
of each, so using the model's own is right.

## Run 76 - 2026-12-24 17:27

Question: does a UQFF of the published layouts hold the whole model, MTP layer and vision tower included?

Command: `cargo nextest run -p inference --features cuda --test integration -E 'test(/deepseek_v4/) & test(/uqff/)'`,
each tensor of the checkpoint looked up in the written files, then the reloaded model against the one that wrote them

Finding: no. The residual lacked the norms, the hyper-connections, `wo_a`, the compressors' `ape`, the MTP layer's own
tensors and the vision tower. With those added the reload still stopped at `layers.2.ffn.gate.bias`: the residual drops
the bias of every module the UQFF holds, but this one is the router's score correction and not the linear's bias. It now
drops a bias only when the linear has one. This reaches every model that writes a UQFF.

On CUDA the model that writes a UQFF is served by a reload that takes the residual from the checkpoint, under a config
stripped of its packing, so `wo_a` came back as raw FP8 codes (a dtype error in the matmul). `wo_a` is now decoded there
too. Reload against writer: 0 on the CPU and CUDA for FP4 and FP8, all layers or experts only. Against transformers with
Q8_0 on the CPU: FP4 0.154, FP8 0.167, experts only 0.060 and 0.072.

With MTP on the CPU one decoded token of the experts-only model moves by 1.7e-4, the same in every run: the
others move by 1e-6, as FP8 weights come back as F32, and the Q8_0 kernel rounds activations to 8 bits.

## Run 77 - 2026-12-24 17:31

Question: can FP4 experts live in host memory, and do they answer as resident ones?

Command: `cargo nextest run -p inference --features cuda --test integration -E 'test(/offloaded_fp4/)'`, 2 experts of
each layer cached on the GPU

Finding: they had no CPU kernel and loaded resident. The checkpoint's codes and scales are the GGUF MXFP4 block in
another order, so they go to host memory as such blocks, with an int8 dot product for them. Largest difference from
transformers, prompt and decode:

| experts | K/V | prompt | decode |
| --- | --- | --- | --- |
| resident | F32 | 7.0e-2 | |
| offloaded | not paged | 8.6e-2 | 7.9e-2 |
| offloaded | F32 | 8.6e-2 | 8.6e-2 |
| offloaded | 8 bits | 8.8e-2 | 1.3e-1 |

With each block's scale doubled the test is off by 11.3, so the CPU does run them.

Negative result: giving the CPU's resident MXFP4 experts the int8 kernel too put them 0.08 from transformers, where
the exact path is at 6e-6, since the rounding moves what V4's sparse attention picks. Resident ones stay exact.

An offloaded model stores its K/V at 8 bits by default, and V4 reads its window from the cache by itself, as floats: it
failed with a shape error at the first cached step. It now reads quantized rows through the shared gather.

## Run 70 - 2026-12-23 10:13

Question: how do the models that ship an encoder instead of a template write reasoning, text and calls, and does anything
published read their replies?

Command: the encoders, guides and templates of the model repositories read by hand;
`scripts/reply_format_reference.py` writes one set of 18 replies in each format and lets the reference read them.

Finding:

| model | calls | read by |
|---|---|---|
| Kimi K3 | XTML sections, `type` on each argument | vLLM's parser; the encoder has none |
| DeepSeek V3.2 | DSML in `function_calls`, `string="true"` or JSON | its own `parse_message_from_completion_text` |
| DeepSeek V4 | the same in `tool_calls` | its own |
| MiniMax-Text-01 | `<function_call>` and a TypeScript block | nothing; the guide shows one call |
| MiniMax-M1 | `<tool_calls>`, one JSON object a line | the parser in its guide |
| MiniMax-M2 | `<invoke>` with `<parameter name=...>`, untyped text | vLLM's parser |
| MiniMax-M3 | nested tags after a namespace token, untyped text | vLLM's parser |

None of the seven is parsed here. Text-01 does not use M1's `<tool_calls>`, as was assumed. M2 and M3 fell to the search
for Qwen's calls. DeepSeek's decoder is strict: it raises on any reply that is cut off, so replies cut by hand are
given to it closed, and the open part must be missing from ours.

Implication: seven formats of one shape: markers that switch between reasoning, text and calls. One reader over a table
of markers, chosen by the template, instead of seven parsers; the formats found by searching text stay as they are.

## Run 71 - 2026-12-23 10:22

Question: does the reader split K3's replies as the reference does, in one piece and in every split, and can the
grammar force K3's own calls?

Command: `scripts/local_ci.sh --tests --filter='package(inference-protocol) | test(/^reply_formats_tiny::/)'`

Finding: all 31 replies agree, at every split point and every chunk size. vLLM shows the piece of a marker that a reply
was cut off in; ours drops it, and the script strips it from the golden. All 16 encoder-written replies come back
from K3's template as they were written. The grammars take every written call, with the markers as text and as special
tokens, with and without `strict`.

A dead end: the tiny engine test stopped with "forced bytes: got ' '". The test tokenizer turns spaces into a character
that none of its tokens holds, so the test drops that normalizer.

Special tokens in required-call grammars were referenced by name. That only works for `<...>`: Mistral's
`[TOOL_CALLS]` read as an optional rule nobody defined, so the grammar did not compile. Such tokens now go in by id.

Broken by hand, tests fail each time: K3 not detected (4 tests), partial markers not held back (6), a cut marker shown
(4), a call not due after the response (1), the schema not held through the reasoning (1), a read call not counted as
the required one (1), `[TOOL_CALLS]` by name (1).

Implication: the reader is ready for the other formats.

## Run 72 - 2026-12-23 10:48

Question: does the reader split DeepSeek V3.2 and V4 replies as DeepSeek's own decoders do?

Command: `scripts/local_ci.sh --tests --filter='package(inference-protocol) | test(/^reply_formats_tiny::/)'`

Finding: all 27 replies of each version agree, in every split, and the 18 written by the encoders come back from our
templates as written, numbers and spacing included, since JSON arguments are kept as the model spelled them. Closing
tags of the call inside a string survive: a value ends at `</DSML parameter` alone.

The tiny V3.2 engine failed at first on "forced bytes: got '<'": its tokenizer had `</think>` as a special token, which
a grammar cannot match as text. The published V3.2 and V4 tokenizers have it as a plain token and only V3.2's DSML
token is special, but converted files may differ, so `</think>` is referenced by id too when it is special.

Broken by hand, tests fail each time: each version not detected (3 tests), `string="true"` read as JSON (4), one newline
ahead of the calls left in the text (4), the DSML token (2) or `</think>` (1) not referenced as a special token.

Implication: the format is told by the template, `function_calls` or `tool_calls` beside DSML. V4.1's tags have a space
inside and match neither, so its replies are still not read; no official encoder for it was at hand.

## Run 73 - 2026-12-23 11:02

Question: are the replies of the four MiniMax formats split as their references split them, and can each be forced?

Command: `scripts/local_ci.sh --tests --filter='package(inference-protocol) | test(/^reply_formats_tiny::/)'`

Finding: M1's 19, M2's 24, M3's 27 and Text-01's 18 replies agree in every split. Text-01's are only checked against the
guide's one example of a call, since nothing published reads them. M2 and M3 replies come back from the templates as
written. The tests use short templates of our own for that, which the script compares with the published ones on every
reply: M3's license is not one to copy its template under. M1's and Text-01's templates drop past calls, so they have no
round trip.

vLLM departs from what M2's template wrote in two of them: a bare `<invoke name=` in the text becomes a call, and
`</parameter>` inside a string ends it, so a file would be written cut short. Ours needs the calls opener, and ends a value
only where the call goes on; the goldens hold what was written.

Two limits of the grammars, both skipped by name in the tests. M2's ends a string at the first `</parameter>`. M3's takes
nested tags without a strict schema only while the namespace token is a plain one, as M3 publishes it.

Dead ends in the engine tests: a random model fills `arguments` with keys and blanks without end where only JSON is asked
for, so the tools are strict and closed and blanks are biased away. M1's call object also took other keys beside
`name` and `arguments`, which its grammar now rules out.

Broken by hand, tests fail each time: each format not detected (3, 3, 2, 2 tests), `</parameter>` always the end (3), types not
read from the schema (3), `<function_call>` (2), M2's (2) and M3's (2) markers and `</mm:think>` (2) not referenced as special
tokens.

Implication: all seven formats are read and can be forced in the model's own format.

## Run 74 - 2026-12-23 11:07

Question: do other models keep their parsers, and are the two leftovers of the prompt work small?

Command: the new template checks replayed over 132 templates (llama.cpp's and those kept here); the tests of the
protocol, core, API, server and MCP crates and of the tiny models of these families.

Finding: the checks catch 12 templates, all of K3, V3.2, V4, M1, M2 and M3. 1272 tests pass.

`date_string` was only a stale line in the docs; a test already holds that templates do not get it. Keeping unknown
function fields and the key order of `parameters` is not small: both need a change to the public `Function` struct,
which about 40 places build by hand, macros and examples among them, and it changes the tool prompts of every model.

Implication: left as it is, for a decision of its own.

## Run 75 - 2026-12-23 11:24

Question: does a real Kimi-VL-Thinking reply come apart into reasoning and answer? Its tags, `think` and `/think` between
U+25C1 and U+25B7, are plain text of several tokens, and all of it came back as content.

Command: `scripts/local_ci.sh --tests --cuda --filter='test(/^kimi_vl_thinking::/)'` with
`INFERENCE_TEST_KIMI_VL_THINKING_GGUF` set to a folder with the Q4_K_M GGUF and its mmproj; a sum as the question, greedy.

Finding: yes, both the whole reply and one cut off after 24 tokens, which is all reasoning with no content. The first try
did not load: without the mmproj a `deepseek2` GGUF does not say which of two loaders it wants.

The template of the Thinking and the Instruct model is the same and names no tags, so the parser goes by the template's
turns and media markers, as Gemma's does, and passes through what never writes the tags. The K2 templates in
llama.cpp's folder have both markers too, so a template with K2's tool-call section is ruled out: a parser makes special
tokens visible in the text, which K2 should not start to show. A tag of several tokens can be cut in half by the token limit, even
inside a character, and that half is dropped.

Broken by hand, tests fail each time: the template not detected (1 test), a cut tag shown (2), another tag (3).

Implication: done. The model's prompt opens no reasoning and its tags are no single tokens, so a thinking budget is
ignored with a warning, and a response schema holds from the first token, without reasoning.

# Dense experts on the CPU

## Run 76 - 2026-12-24 21:44

Question: the load's trial request on a dense mixture-of-experts model copies every routed expert's weights, one token at a
time. A change that groups the tokens by expert was dropped because "jamba f16" then failed in the CUDA model matrix. Is
CUDA wrong?

Command: `cuda_extras_matrix_matches_its_gap_list` with and without the change, printing the CPU's errors, and the CPU's
matrix with each token's gap between the last expert it takes and the first it leaves.

Finding: CUDA is not wrong and did not change, 2.3e-2 both times. Its limit is twice the CPU's own F16 error, and that went
from 2.3e-2 to 3.2e-3. Token 8 of the tiny Jamba prefers its second expert to its third by 0.0009 in the logits, one step of
F16 (its F16 gap is 0.0003), so rounding can pick the expert. That fits the CPU having picked the wrong one as CUDA does,
and the right one now; the picks themselves were not compared. Of 30 other seeds, those with an F16 error over 1e-2 (3, 4, 11 and 29) have such a gap too, 0.00004 to 0.006.

Implication: the test's checkpoint is at fault. Seed 8 has no gap under 0.036.

## Run 77 - 2026-12-24 21:50

Question: what does the grouping gain?

Change: dense experts on the CPU take the shape CUDA uses, and are grouped from the first token, not from 65 token-expert
pairs: a CPU product reads the expert in place, where the ungrouped path copies it even for one token of decoding.

Command: a random OLMoE of 4 layers, 32 experts of 1024 x 1024 and 8 a token (840 MB in BF16), built and scored on the CPU
by a small program, deleted since.

| | before | after |
|---|---|---|
| load, trial request included, BF16 | 1.61 s | 0.72 s |
| 512-token prompt, BF16 | 121 to 138 s | 1.2 s |
| 512-token prompt, F32 | 87 s | 0.8 s |
| 8 tokens and 32 decode steps, BF16 | 6.6 s | 0.5 s |

The prompt and decode times before are from a machine busy with other builds, as were a repeat's (129 s and 13 s), so read them as
"minutes against a second", not as a ratio. With grouping only past 64 pairs, on a busy machine too, the prompt took 6 to
8 s in BF16 and 1.1 to 1.4 s in F32, but the decode steps took 21 s: they still copied, so the threshold went for the CPU.

Finding: 250 tests of the mixture-of-experts models, the model matrix and the expert kernels pass with `cuda`,
and 106 of 107 with `vulkan`: the Vulkan multimodal matrix reports its `qwen3_vl_moe bf16` gap closed, with and without this
change.

# Plain tensors of a packed checkpoint beside its UQFF

## Run 78 - 2026-12-24 23:21

Question: a load that writes a UQFF for a GPU serves the written file, and takes the tensors that file leaves plain from
the original checkpoint, by a config without its quantization. Which models does that give packed weights read as plain ones?

Commands: `published_tiny` and `deepseek_v4_published_tiny` on the CPU, where the same reading is had by naming the
checkpoint beside a UQFF written from it.

Finding: six FP8 models (Qwen3-MoE as compressed-tensors and ModelOpt, Kolibri, Laguna, Spark 2.5, MiMo V2), experts alone
or all linears quantized, answer as from the written folder within 2e-4, with and without a fix: FP8 checkpoints pack only
linears, and those are all in the UQFF. The residual can differ from the checkpoint only where a loader decodes packed
weights itself. That is DeepSeek V4's grouped output projection, which guessed the published block size when the config
named none. Without that guess the V4 test fails to load. EXL3 embeddings stored as a trellis are decoded too; not tried.

Change: where the checkpoint's config names a quantization, a UQFF's load reads `residual.safetensors` beside it, as the
format's page already said. V4's guess is gone. A MatFormer slice keeps the checkpoint's files, as its residual counts
layers anew. The six-model test passed without the fix, so it was not kept; V4's now reads both ways.

With the change 54 tests of the UQFF reloads, DeepSeek V4 and the vision models pass with `cuda`, the load that serves what
it wrote among them.

Implication: one model reached, and its answers stay, unless its blocks are not 128 x 128.

## Run 80 - 2026-12-25 00:34

Question: does a UQFF written from a MatFormer slice of Gemma 3n load without the checkpoint, and answer the same?

Command: `a_uqff_of_a_slice_loads_alone` (24 layers, 20 and 21 left out, half the layers with half the feed-forward, Q8_0),
then once, not kept, the same through the engine and the files (ISQ and UQFF write, reload from the folder alone, 6 greedy
tokens) for no slice, narrow layers only, fewer layers only and both. That one takes 20 s, for the vision tower has one size.

Finding: no, by three faults.

- The plain tensors were numbered as the slice counts its layers, so the last ones were missing
  (`layers.22.self_attn.q_norm.weight`). The load failed.
- The per-layer embedding is written with the slice's layers only, and the load asked for all of them (64 x 88 for
  64 x 96). It failed there too.
- With those two repaired it loaded and answered differently: every feed-forward of a slice and `per_layer_model_projection`
  were made F32 on the way in, though the file had them at the slice's size. That lost the memory quantizing saves, and
  the rounding of activations that Q8_0 does. The projection was made F32 without a slice as well, so a reload of any
  Gemma 3n UQFF was off (first token's logprob -0.42164 for -0.42136, 0.05 by the fourth).
- A first version of the test missed the third fault: captured layers are not quantized until the file is written, so it
  compared F32 with F32. It quantizes them now, and the old code moves its logits by 1.1.

Change: the plain tensors keep the checkpoint's layer numbers, the narrow embedding is accepted, and a layer that has the
slice's shape already stays as the file quantizes it. All four cases then give the same logprobs to the last digit.
The exception for slices of 2026-12-24 23:21 is gone: it was for the old numbers. The slice's name and file are still needed to load the
UQFF. Slice UQFFs written before with layers left out cannot be loaded alone and have to be written again.

Implication: a slice taken from the UQFF of the whole model still has its narrowed layers in F32, as quantized rows cannot
be cut to any width; the layers it leaves whole now stay quantized.

## Run 81 - 2026-12-25 01:25

Question: under a MatFormer slice of Gemma 3n, is each layer placed by its place in the slice, and what do the F32 layers cut
from the UQFF of the whole model cost?

Command: `a_slices_layers_are_placed_by_their_place_in_it` (a mapper that notes the layers it is asked for) and
`a_matformer_slice_keeps_the_blocks_of_a_whole_uqff` (Q8_0, 8 x 64, cut by rows and by columns).

Finding, placement: a fault. The weights went by the place in the slice, but the device of the rotary embeddings and of the
paged attention, and the communicator, by the checkpoint's number (0 to 23 asked for in a slice of 22 layers). With layers
left out, a later layer near the boundary of two devices would have its weights on one and its rotary embedding on the other.
One device hides it.

Finding, memory, by arithmetic: E4B cut to E2B narrows 30 layers x 3 matrices of 2048 x 8192, 1.51 G elements. They took the
load's dtype, not always F32: 3.0 GB in BF16 and 6.0 GB in F32, for 1.6 GB in Q8_0 and 0.85 GB in a 4.5-bit type.

Run 80 said quantized rows cannot be cut to any width. True, but whole rows can always be cut, and a row at a block boundary;
8192 is one for every GGUF type. The UQFF reader does both already, for tensor parallelism.

Change: the slice's index for all three, and the feed-forwards are cut as the file quantizes them. A width inside a block, a
bias, HQQ and several ranks still go the dense way. Taking the narrowing out, or the block check, fails the test.

Left: `per_layer_model_projection` (15.7 M elements, 31 MB in BF16) stays dense, as its rows are picked layer by layer. So
does the per-layer embedding of any slice, whatever the source: 2.0 G elements, 4.0 GB in BF16, and the loader's estimate
counts it so.

## Run 82 - 2026-12-25 01:43

Question: does the load count a MatFormer slice's own layers when it maps them and sizes the K/V cache?

Command: `a_matformer_slice_is_mapped_and_cached_by_its_own_layers` (24 layers, two left out), before and after the change.

Finding: a fault. The layers' sizes were the slice's (22), but the device map, the layer count the mapper is made for and the
K/V of one context came from the config (24). E4B cut to E2B counts 35 layers for 30: a sixth more cache reserved than used, and
five layers mapped that nothing loads.

Change: the loader gives the model config of a slice (`sliced_model_config`); the map, the cache sizes and the mapper read it.
Only Gemma 3n overrides it, and without a slice nothing moves.

Left: a tensor-parallel load still makes its mapper for the whole count, where every layer has the same device. The tuner takes
no slice at all.

## Run 83 - 2026-12-25 03:44

Question: should the MTP layer of the GLM-5 family select its keys through the sparse-attention indexer its checkpoint has?

Command: reading the published configs and weight indexes of GLM-5, 5.1, 5.2, 5.3 and 5.3-Flash and vLLM's
`deepseek_v32` and `glm5next` models; then `*_mtp_selects_keys_through_its_indexer` in `glm_moe_dsa_tiny` and `glm5_next_tiny`.

Finding: yes.
- Every index has `self_attn.indexer.*` for the MTP layer (78; 45 in Flash), though `indexer_types` lists the stack only.
- 5.2, 5.3 and Flash set `index_share_for_mtp_iteration`: the first draft selects and the ones chained to it reuse its keys.
  That has no meaning for a layer that reads all keys. vLLM gives the MTP layer an indexer of its own.
- llama.cpp disagrees: its GLM-5 head "runs dense MLA (no DSA indexer)". It leaves the tensors unread, as we did.

Change: the MTP layer is in the schedule as a layer with its own indexer, as Hy4's was, and the stack's code runs it. A
file without that indexer (a conversion may leave it out) loads and drafts over all keys as before.

Test: with two possible tokens a draft is taken about every other time; turning the indexer's scores round changes how many,
answers stay, and a GGUF drafts as its checkpoint. GLM-5.3-Flash's first version showed nothing (20 of 38 with every variant)
because random attention hardly moved a draft; its output is scaled up in the test.

Implication: drafts change only past `index_topk` (2048) keys, answers never. The extra keys take paged memory of one more
indexer layer while `--mtp` is on.

Not done: chained drafts select anew instead of reusing the first draft's keys (Hy4 the same). DeepSeek-V3.2 has no MTP
support here. Nothing was measured on published weights.

## Run 84 - 2026-12-25 03:57

Question: how does DeepSeek V4.1 write its calls, and does the DSML reader split them once it knows the tags?

Command: `encoding/encoding.py` and `chat_template.jinja` of V4.1-Flash, Flash-1017 and Flash-1214 read by hand;
`scripts/reply_format_reference.py --deepseek-v41 <Flash-1214>`; the reply and template tests of inference-protocol;
`reply_formats_tiny`.

Finding: V4's format with a space before every tag name and `calls` for the wrapper (`<|DSML| calls>`, `<|DSML| invoke
name=...>`, with fullwidth bars), in all three releases. Nothing else about a call differs. All 27 replies agree with DeepSeek's decoder, in
every split, and the published template, rendered as it is, gives the 18 written ones back as they were written. A vLLM report
(62051) has the model falling back to V4's names, spaced and not, so the reader takes those too; the grammar writes only V4.1's.

Broken by hand, tests fail each time: V4.1 not detected (2 tests), the grammar without the space (4), the reader without
it (7), V4's names not taken (1).

Not covered: no release loads, as their architecture (`DeepseekV41ForCausalLM`, with n-gram memory and grouped
output projections) is not implemented. The format reaches a model only through a chat template that writes it. A tool's `namespace`, which
V4.1 writes as `ns::name`, is not a field that requests have here.

## Run 85 - 2026-12-25 04:06

Question: what do a thinking budget and a response schema do on Kimi-VL-Thinking, and what can they do?

Command: the templates and tokenizers of Kimi-VL-A3B (all three), K2-Thinking, K2.5, K2.6 and K3 read by hand; then
`kimi_vl_keeps_a_budget_and_a_schema_beside_its_reasoning` and `a_thinking_budget_ends_kimi_k3s_reasoning`, tiny models that a
logits processor makes think without end.

| model | budget, before | schema, before | now |
|---|---|---|---|
| Kimi-VL-Thinking | ignored, with a warning | held from the first token: no reasoning | both, alone and together |
| Kimi K3 | ignored without a word | held after the reasoning | both |
| K2-Thinking, K2.5, K2.6 | worked: `<think>` and `</think>` are one token each | held after the reasoning | same |

Finding, budget: Kimi-VL's end tag is six tokens or so (none of its odd characters is one token), K3's three. The push now
goes to the first of them, and the rest follow at the full bias. Where the block begins is told by the reply's
parser, not by tokens, as a tag in plain text may be cut into tokens in more than one way.

Finding, schema: the prompt neither opens the reasoning nor tells the Thinking model from Instruct, so the grammar cannot
wait for a marker. It now takes a reasoning block of the model's choice ahead of the answer. Instruct never opens one.
With thinking turned off the grammar holds from the first token, as before.

A dead end: the first script counted from the length of its first context, and went wrong on the second request. The step after a
prefix cache hit gives the sampler only the part of the prompt that was not cached (`Sequence::get_toks`), so penalties see
only that part too for one token. Left alone.

Broken by hand, tests fail each time: the grammar without the block (1 test), thinking off not honored (2), no budget for tags of
several tokens (2), the tag not written to its end (2).

Left: other models that open their reasoning themselves (Qwen3, MiMo: `<think>` is theirs to write) still answer a schema
without reasoning. The same change would serve them, but their answers would then change.

Real weights: `kimi_vl_thinking` with the Q4_K_M GGUF, on the CPU as the GPU was taken. With a budget of 24 and a schema, the sum
thinks for about 80 tokens, stops where a sentence begins, and answers `{"sum": 42}`; 100 tokens in all. The push needs that long
as this model is sure of its words: it grows by 0.5 a token, and that is the same for every model.

## Run 86 - 2026-12-25 04:52

Question: with thinking on, which formats answer a response schema without the reasoning they would write otherwise?

Command: the generation prompts of 80 published templates that name reasoning tags, rendered with thinking unset, on and off,
and their tokenizers read for the tags; then `a_schema_leaves_every_format_its_reasoning`, one tiny model given ten formats,
which a logits processor makes recite a reply with reasoning.

| who opens the reasoning | tags | example | schema, before | now |
|---|---|---|---|---|
| the prompt | one token each | Qwen3.5 and later, GLM-4.7 and 5, Nemotron 3 | after the reasoning | same |
| the prompt | spelled in several | none seen published | held in the reasoning, no answer | after it |
| the model | one token each | Qwen3, MiMo-V2.5, GLM-4.xV, SmolLM3, Seed-OSS, Gemma 4, MiniMax-M3 | at once, no reasoning | after it |
| the model | spelled in several | MiniMax-M1, MiniCPM4.1, Granite 3.3 | at once, no reasoning | after it |
| the model, in messages | a header | gpt-oss, Muse Glimmer | in place of a header: an empty answer | in the answer's message |

Finding: the last row is worse than was thought. The JSON took the place of the message's header, so the reader never saw a
message and the reply came back with neither content nor reasoning.

The change: a grammar takes the opening marker as the reply's first token where the prompt leaves the choice to the model, and once it
is written waits for the closing one, so nothing is masked inside the block. Spelled tags use the grammar of Run 84. For gpt-oss and
Muse the grammar waits for the `final` channel and the message to the user. A prompt that already ends the reasoning
(Gemma 4 26B and 31B, MiMo-V2-Flash, EXAONE 4.0 by default) and a request with thinking off keep the schema at once. gpt-oss
cannot turn its reasoning off, so there the schema waits in every case.

Real weights: Qwen3-0.6B from safetensors on the CPU, "What is 17 + 25? Answer as JSON." with a schema: thinks and answers
`{"sum": 42}`; with a budget of 40 the thinking stops at the end of a sentence soon after, same answer; with thinking off it answers at once.

Broken by hand, tests fail each time: no wait after the opening marker, thinking off not honored, a closed prompt
not honored.

Dead end: the test's reply `no` starts with a character the schema refuses, and the masked draw then fell on the opening marker by
the random weights. It is `"no` now, whose first character fits.

## Run 87 - 2026-12-25 05:21

Question: why does a Gemma 3n slice keep its per-layer embedding dense under ISQ (Run 81), and must it?

Command: reading `load_per_layer_token_embedding`; then `a_slice_quantizes_the_rows_it_keeps` and
`a_slices_per_layer_embedding_is_quantized`, with and without the change.

Finding: only because the slice had a load path of its own, which cut the columns out of a dense tensor and never asked for ISQ.
Rows quantized whole cannot be cut in general, as a layer's columns need not end on a block, but dense ones can be cut first.

Change: the kept columns are cut in host memory and then take the path of the whole table. A UQFF written from a slice holds the
narrow table quantized and loads it so; one written before, with the table plain, still loads. The loader's estimate follows. By
size, E2B out of E4B goes from 4.0 GB in BF16 to 1.6 GB with Q4K (which makes this table Q6_K) or 2.1 GB with Q8_0.

Left: a slice of a GGUF or of a whole model's UQFF is still made dense and counted so, unless ISQ is asked for on top.
Nothing was measured on published weights.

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

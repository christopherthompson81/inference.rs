# LFM3 support (#1706)

Liquid AI's LFM3 family beside our LFM2 code. References: llama.cpp at 525dba565 (`src/models/lfm3.cpp`,
`tools/mtmd/models/lfm3*.cpp`, `conversion/lfm3.py`), and the Python each repository ships, run with `python3 -P` from
another directory after reading it. Weights are under `/mnt/data/models/quant-campaign/lfm3`.

## Run 1 - 2026-12-26 12:06

**Command:** `hf download` of the configs, Python, templates and licences of the fourteen LFM3 and d1 repositories.

**Question:** what differs from LFM2, and may we use it?

**Finding:**

- Text (`Lfm3ForCausalLM`): LFM2's short convolutions (`conv_L_cache` 7), full-attention layers whose heads rotate their
  first half only (`partial_rotary_factor` 0.5, theta 1e6, frequencies spaced over the whole head), sliding-window layers
  (256 tokens, itself included, theta 1e4), a sigmoid gate for each head read from the layer's normed input
  (`gate_proj`), and norms on what the operator and the feed-forward give (`post_operator_norm`, `post_ffn_norm`).
  `out_proj` and `{q,k}_layernorm` are now `o_proj` and `{q,k}_norm`; `intermediate_size` is used as it stands.
- Vision: LFM2-VL's SigLIP2 is gone. The tower is LFM2-shaped (gated 3x3 depthwise convolutions and attention over the
  patch grid) behind Qwen3-VL's preprocessing: patches of 16, cells of 2x2, frames in pairs, captions `<1.5 seconds>`.
- Audio: a downsampling front end and an LFM2 stack as the encoder; replies come from a masked-token depthformer
  (12 codebooks in 3 passes of 4) and the publisher's own codec, neither of which LFM2-Audio has.
- d1: LFM3-VL and LFM3-Omni with the full-attention layers reading both ways, the sliding ones still causal.
- Licence: "LFM Open License v1.0" everywhere, the same text (one copy lacks the final newline). It lets anyone use and
  pass on the weights with the licence and notices kept and changes marked, but commercial use is licensed only to legal
  entities under 10 million US dollars of annual revenue. The modeling files carry Apache-2.0 headers. Nothing is gated.

**Implies:** the text model is LFM2's file with options. The vision tower and the audio encoder are new but small. The
reply side is the large part.

## Run 2 - 2026-12-26 12:15

**Command:** `published_tiny_reference.py <llama.cpp> <build> --remote-code DIR --only lfm3` (and `lfm3_no_sandwich`)

**Question:** do the publisher's Python and llama.cpp agree on a tiny checkpoint of every new part?

**Finding:** within 3.7e-7 and 1.2e-7 on the prompt's and the decode steps' logits, same tokens.

**Implies:** either is a reference. The Python's logits are the goldens.

## Run 3 - 2026-12-26 12:20

**Command:** `local_ci.sh --cuda --filter='test(/lfm/)'`

**Question:** does the text model answer the goldens on both devices, and do the LFM2 models still pass?

**Finding:** 33 of 41 passed. The logits agree within 6.7e-7 (prompt) and 1.4e-6 (decode) on the CPU and 3.2e-4 and
6.0e-5 on CUDA, the same from safetensors, from the GGUF alone and beside the config, paged or not. Failures:

- six LFM2-Audio tests: sliding layers had become a layer type of their own, which the detokenizer's trunk did not
  take for attention. Fixed in `lfm2_bidirectional.rs`.
- both LFM3 tests: some config changes that must show moved the logits by less than the test asks (rope parameters by
  0.003, the window by 0.05). The fixture's logits were too flat.

**Implies:** the arithmetic is right. The fixture has to be more sensitive before it guards anything.

## Run 4 - 2026-12-26 12:54

**Command:** `small_vlm_tiny_reference.py --only lfm3_vl`, then the CUDA tests of LFM, the video and resize code, the
registries and the converter

**Question:** is there a tiny LFM3-VL whose answers show each mistake, and what is still wrong?

**Finding:** the generator took four tries. Placeholder ids came out as answers (their tied rows are now zero); no seed
in 600 gave leads wide enough (the final norm is now scaled by 12); "gate and values swapped" changed nothing because
reversing the three thirds leaves a product of two alike (now a rotation). With those, every mistake moves the logits by
0.30 or more. Then 208 of 213 tests passed. The five failures:

- both text fixtures: the config probes were still under the limit (0.013 to 0.054, limit 0.1); the text fixture gets
  the same factor on its norm.
- LFM3-VL's goldens hold one row of patches rather than the whole image: the script's fault.
- the projector writer put `clip.projector_type` where llama.cpp writes `clip.vision.projector_type`.
- LFM2-Audio's test of preempted replies: convolution layers no longer take paged K/V they never use, so the smallest
  cache holds three times the replies and none is preempted. The test now sends more of them.

## Run 5 - 2026-12-26 13:03

**Command:** `local_ci.sh --cuda` over the LFM3 tests and the sweeps of tiny models (GGUF, kept prefixes, image sizes)

**Question:** with the fixtures fixed, does everything that reads every tiny model pass?

**Finding:** 16 of 18, the goldens and their probes included. Both kept-prefix sweeps failed on LFM3 without paged
attention: "one token more" after 75 kept tokens moved log-probabilities by up to 0.4. The convolutions ask
`is_first_prompt_chunk()` whether to go on from a kept state, and without paged attention that is always true, so
they began again from nothing.

**Implies:** an old fault of LFM2 too, whose tiny models no sweep ran. `starts_sequences()` is the right question.

## Run 6 - 2026-12-26 13:07

**Command:** `local_ci.sh --cuda` over the same tests plus reloads, chunks, batches, device splits, ISQ and measurements,
then once for each of ten deliberate faults behind a temporary environment switch

**Question:** do the kept prefixes hold now, and does each part of the model have a test that notices when it is wrong?

**Finding:** 50 of 52. Both kept-prefix sweeps pass. The two streamed measurements fail: the LFM models could not build
one layer at a time. Every fault fails at least one test (log-probability moved, or first token changed):

| Fault | Text golden | Without sandwich norms | Vision golden |
| --- | --- | --- | --- |
| no window on the sliding layers | fails | fails | fails |
| sliding and full layers swapped | 7.7 | 0.97 | other token |
| post norms skipped | 7.6 | - | other token |
| no head gate | 0.35 | 1.58 | 0.40 |
| whole head rotated | 0.15 | 0.15 | 0.38 |
| kept convolution state dropped | - | - | other token, and the kept-prefix sweep |
| vision convolutions over the wrong cells | - | - | other token |
| row and column frequencies swapped | - | - | 0.16 |
| vision attention causal | - | - | 0.64 |
| patch halves swapped | - | - | 1.97 |

**Implies:** the tests guard what is new. The switches are gone again. Next: build the layers one at a time.

## Run 7 - 2026-12-26 13:14

**Command:** `local_ci.sh` with `--cuda` over the measurements and every LFM2 test, `--tests` over the LFM tests and the
sweeps, `--vulkan` over the sweeps

**Question:** with layers that build one at a time, do the measurements pass, and is LFM2 as it was on every backend?

**Finding:** CUDA 39 of 41: both failures say only that LFM2 is no longer the gap that the list of unmeasured models calls
it, so it is off the list. CPU 44 of 44. Vulkan 3 of 3: kept prefixes, chunks and batches over every tiny model.

**Implies:** the tiny models agree everywhere. Next: the real checkpoint.

## Run 8 - 2026-12-26 13:50

**Command:** `inference quantize gguf` and llama.cpp's converter over `LFM3-1.7B`, compared by `scripts/hf_gguf_compare.py`;
then `local_ci.sh --cuda` over `measure_tiny`

**Question:** does our converter write the file llama.cpp's does for the real checkpoint, its tokenizer hash included, and
are the measurements whole again?

**Finding:** 33 metadata keys and 287 tensors, 0 differences, bytes included. (The first try compared nothing: the reference
converter needs its own directory on `PYTHONPATH` under `python3 -P`.) `measure_tiny`: 6 of 6.

**Implies:** conversion is done. Next: the real weights against the published code and the published GGUFs against
llama.cpp.

## Run 9 - 2026-12-26 14:22

**Command:** `scripts/causal_lm_parity.py` over `LFM3-1.7B` (f32, CPU) with the published code; a perplexity run of the
published GGUFs on CUDA beside llama.cpp's

**Question:** do the real weights read as the publisher's code and llama.cpp read them, past the 256-token window?

**Finding:** 2154 tokens: mean KL 4.35e-7, worst 7.5e-5, the same first choice everywhere. 1014 tokens: mean KL 3.9e-7. The
greedy text differed at first because the server applies the checkpoint's `repetition_penalty` of 1.1 and the reference did
not; the script now turns it off, and 24 tokens are the same.

| GGUF | llama.cpp | ours |
| --- | --- | --- |
| Q8_0 | 2.4546 | 2.4592 |
| NVFP4, first try | 2.5685 | 409610 |
| NVFP4 | 2.5685 | 2.5659 |

The NVFP4 file holds a `blk.N.ffn_*.scale` beside each NVFP4 matrix, to multiply its product by. Only the Nemotron-H and
Inkling bindings asked for it; every other architecture dropped it and read noise. The bindings now take it for any NVFP4
matrix. A test writes a tiny model's NVFP4 matrices both with a scale and without.

**Implies:** the text model is right in every format. Left: the GGUFs alone through the CLI, on each backend.

## Run 10 - 2026-12-26 14:41

**Command:** the two published GGUFs alone, served on CUDA, Vulkan and the CPU: a sum to work out, a question with thinking
off, a tool call, and a 706-token prompt

**Question:** do the files load with nothing beside them, and do the chat template, thinking and tool calls work?

**Finding:** all six do. The sum is right and its thinking comes apart from the answer; the plain question gets one word;
the tool call has the right name, city and number. The UQFF test now covers the tiny model, and passes.

## Run 11 - 2026-12-26 15:03

**Command:** `scripts/small_vlm_parity.py lfm3_vl` over `LFM3-VL-2B` (f32): a text question, a photograph, a table, both in
one chat, and a ten-second video

**Question:** does the vision model read real media as the published code does?

**Finding:** the same 40 tokens and prompt lengths on all five, alone, on a kept prefix and all at once. The log-probabilities
are within 0.0083 for the table, 0.049 for the video, and 0.40 for the photograph, a JPEG, which the two decode to
slightly different pixels: as a PNG it is within 0.020. The first try
seemed to differ after 2 to 23 tokens: the published `generate` applies the checkpoint's repetition penalty. The script
turns it off now.

llama.cpp's converter writes the same 139 projector tensors to the byte. It also puts the checkpoint's sampling defaults in
the projector file, for every family, which ours left out; it writes them now.

## Run 12 - 2026-12-26 15:15

**Command:** our GGUF of `LFM3-VL-2B` with the published BF16 projector (CUDA, bf16) against the published code's answers of
Run 11, then against llama.cpp serving the same two files

**Question:** does the GGUF pair answer as the checkpoint does, and as llama.cpp does?

**Finding:** the images and the video get the published code's 40 tokens. The text question leaves them at token 22, where
bf16 rounding (0.15) turns a near tie, and llama.cpp takes the published side of it. The images get llama.cpp's 40 tokens
too. Its video prompt is 3075 tokens for our 2525: that build samples more frames than the published processor, whose
count is ours.

**Implies:** vision is done. Next: the decision models.

## Run 13 - 2026-12-26 16:20

**Command:** `scripts/lfm3_d1_tiny_reference.py`, then the test that reads its golden, whole and with the code broken on
purpose

**Question:** does the full attention read the prompt both ways, and only it?

**Finding:** the test passes from safetensors and from a GGUF with `lfm3.attention.causal` false, on the CPU and CUDA, paged
and not. Read causally the logits are off by 2.18, and with the sliding layers reading ahead too by 5.75: both fail it. On
CUDA, telling the flash kernels that the prompt is causal changes nothing here, since an f32 model does not use them; the
real model does.

The first real run refused images: the processor did not say how the template writes one. It does now.

## Run 14 - 2026-12-26 16:39

**Command:** `scripts/decision_parity.py` over the published `d1-2B` Q8_0 pair, against llama.cpp: four states, three
questions each, and two images, first as they come and then with `--alone`

**Question:** does the real model answer as the reference does?

**Finding:** llama.cpp puts the questions of a request into one prompt for this family, which moves the answers a little. One
question a request, the prompts are as long as ours and every probability is within 0.012, 0.0053 with images. Only the score
differed: this family answers its median level where we gave the expected one. It does now.

**Implies:** the decision model is done but for the packed prompt and its new kinds of question, which would add to the API.

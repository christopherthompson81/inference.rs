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

## Run 15 - 2026-12-26 17:02

**Command:** `local_ci.sh --lint` over the audio part, and `scripts/lfm3_speech_tiny_reference.py` with codebook orders made up
for the trial, its output kept out of the tree

**Question:** does the audio part compile, and does the script that records its speech run?

**Finding:** the libraries compile; the last lint stopped at three errors in the tests, since edited and not compiled again. The
script runs through. LFM3-Omni's speech is moved by every mistake (0.15 to 0.68). LFM3-Audio's read-aloud reply had two
frames, too few to show three of them (0.014, 0 and 0), so the script now looks at the chats' replies as well. That change
has not been run. The orders have to come from the engine's own draws, which the test prints.

**Implies:** nothing of the audio part is verified: no test of it has run, no fixture is committed and no real checkpoint
has spoken. The op matrix covers only models built in `tests/support`, so its gap lists stay as they are.

## Run 16 - 2026-12-26 21:46

**Command:** after a rebase onto 5687a23b3, `scripts/lfm3_speech_tiny_reference.py` with the engine's own codebook orders,
then `local_ci.sh --tests` narrowed to the LFM3 and LFM2-Audio tests

**Question:** does the audio part do what the published code does, on tiny checkpoints on the CPU?

**Finding:** 22 of 28 pass, LFM3-Omni reading aloud among them, frame for frame. Two of the failures are ours. The control
tokens of a spoken reply (`<|audio_start|>`, the frames' placeholder) stood in its transcript, because the template thinks
and a thinking reply keeps its special tokens. And a UQFF took the depth decoder's and the encoder's layers for modules of
the text model, so it did not have them where a reload looks. The rest was the harness: the script zeroed the rows that end the audio in
every codebook but recorded only the first, so the test's copy ended early; an LFM3-Audio golden has no image token; and a
ruled-out token reads as the least f32 probability, not as minus infinity.

## Run 17 - 2026-12-26 22:03

**Command:** the same, after those fixes

**Question:** what is left?

**Finding:** 24 of 28. LFM3-Audio read aloud past `<|text_end|>`, which ends a turn of LFM3 as `<|im_end|>` does; only the
second one ended ours. The script counted the opening marker of an interleaved reply twice, and the test limited LFM3-Audio
to as many steps as it has frames, though text between them counts too.

## Run 18 - 2026-12-26 22:25

**Command:** the same tests once more on the CPU, then `local_ci.sh --cuda` with the same filter

**Question:** does the CPU agree in full, and does CUDA agree with it?

**Finding:** 28 of 28 on the CPU. 23 of 28 on CUDA. Four of the five failures are one fault of ours: the codec multiplies by a
transposed view that is not contiguous, which the CUDA matmul refuses. The fifth is LFM3-Omni's chats: their logits are
within 0.003 of the reference (0.0005 with paged attention), but of eight chats sent alone and then together, only the first
was served from the prefix cache, and the test wants one of the others served. LFM3-VL (six chats) and LFM3-Audio (four)
pass that check.

**Implies:** the codec needs a contiguous copy. The prefix cache needs a count of what it keeps before any change to the
test: fewer chats would pass whether the pool is too small or the engine loses the states.

## Run 19 - 2026-12-26 22:49

**Command:** the LFM3-Audio and LFM3-Omni tests on the CPU with one part broken at a time

**Question:** does each part have a test that fails without it?

**Finding:** nine of ten do: the encoder's window, the order codebooks are spelled in, the penalty for repeats and its
window, the depth decoder reading both ways, the codec's window, the clip's least length, text going on after audio, and the
markers kept out of transcripts. The tenth passed: with `<|text_end|>` no longer ending a turn read aloud, every test still
passes, since the test compares only as many frames as the reference has.

**Implies:** the fixture needs a turn that ends there and would speak if it went on.

## Run 20 - 2026-12-26 22:51

**Command:** the LFM3-Omni chats on CUDA with every slot of the recurrent pool logged as it is taken, stored, evicted or
looked up; the same on the CPU

**Question:** why are seven of eight repeated chats not served from the prefix cache?

**Finding:** the pool has 7 slots: four sequences, the graph pad's and two for snapshots. The builder asks for only two
because a prefix store on the host stands behind them. The first pass stores 12 snapshots, evicts 6 of them and leaves 6.
Then the eight chats arrive together:

- Chat 0's snapshot had gone, but it is plain text, which is all the host store takes, so it came back and was served. The
  other chats hold media, so what the pool evicts of theirs is lost.
- Chats 1, 4 and 6 had lost their last snapshot before the second pass. Those of 2 and 3 went to the slots of the requests
  that arrived just before them, and those of 7 to states stored before it arrived.
- Chat 5's snapshot (384 tokens, the most of all) was still held when its request arrived. It was evicted for another
  request's state while chat 5 waited for the scheduler, which then found `snapshot_reclaimed`.

The last is a fault of the engine. Without paged attention a request renews the snapshot it matched as it arrives, before
any slot is taken; with paged attention nothing did.

The CPU served none of these chats either; the test asks for reuse only on CUDA. Its cache keeps one state a chat, at the
end of the reply (127 tokens, say), and serves it only to a prompt that matches all of it. The same prompt again matches
at most all but its last token (123), so a repeated prompt never hits there, for this model or LFM3-VL.

**Implies:** a paged request now renews its match on arrival too, with a test of its own on the pool, where the order is
fixed. The eight chats stay, but which of them are served depends on the order they arrive in, so the test compares their
scores and asks for reuse of one chat sent twice in a row.

Left as it is: the host store takes only plain text, while the pool is sized as if it held every prompt. With four sequences
that is two spare slots of 7, where the pool without a store has four spare of 9. The eight chats store 12 states, up to
three each, so seven of them could at best find two when four others run.

## Run 21 - 2026-12-26 23:05

**Command:** the narrowed tests on the CPU, CUDA and Vulkan with the renewal and with a turn that `<|text_end|>` ends before
it speaks; then with each of the two taken out

**Question:** does each have a test that needs it, and does anything else move?

**Finding:** 31 of 31 pass on the CPU and 12 of 12 on Vulkan. Without the renewal the pool's own test fails; without the
end of the turn both read-aloud tests do. On CUDA 69 of 70 pass, every model of the harness among them. The failure is
LFM2-Audio's 26 replies sent at once into a cache that cannot hold them: seed 22 said something else than alone.

It did not come back: 12 more runs with the renewal and 5 without all passed, 7 of the 12 beside the same tests as the
first time. Nor did one of 1040 replies differ, with the renewal or without, in 40 rounds on a quiet machine.

**Implies:** not yet known whether the renewal has a part in it. The next try staggers the replies and loads the GPU.

## Run 22 - 2026-12-26 23:43

**Command:** the published LFM3-Audio and LFM3-Omni served on CUDA, from safetensors and from the GGUF pair

**Question:** do they hear, answer and speak?

**Finding:** neither did. Both name `architectures: null` in the encoder's config, which ours took for a list, so the
safetensors did not load. From GGUF, a prompt with a clip failed: the mask that keeps speech out of a text reply was
made once, in the type of the first logits it met, and some steps' logits are F32 where others' are BF16. The tiny
checkpoints run in F32 and their configs left the key out. Reading aloud was not tried: the script passed its port where the
command does not take it.

**Implies:** the fixtures now have the key, and one test runs LFM3-Audio in BF16. A text question to the GGUF was answered
with `<|mixed_end|>` and a run of colons, which has to be explained.

## Run 23 - 2026-12-27 00:03

**Command:** LFM2-Audio's 26 crowded replies again: four processes at once beside the harness's GPU tests, 40 rounds each, the
replies sent up to 70 ms apart and otherwise each round, with the renewal and without

**Question:** does the renewal make a crowded reply go wrong?

**Finding:** no reply of 4160 differed with it, and none of 4160 without.

**Implies:** the one failure of Run 21 stays unexplained. Nothing ties it to the renewal, and nothing clears it but these
counts.

## Run 24 - 2026-12-27 00:22

**Command:** LFM3-Audio on CUDA with its head quantized, with the mask fixed and as it was; then the renewal's commit checked
out alone on master, with lint and the pool, prefix cache, LFM2-Audio and Qwen3.5 tests

**Question:** does a test need the mask's fix, and does the renewal stand without LFM3?

**Finding:** a plain BF16 load passes either way, so it showed nothing; with the head in Q8_0 the test fails as the real
model did and passes with the fix. The renewal alone passes lint and 89 of 89 tests on the CPU and on CUDA.

## Run 25 - 2026-12-27 00:39

**Command:** the published LFM3-Audio on CUDA again, from safetensors and from the GGUF pair (Q8_0, projector BF16): two
voices read a sentence aloud, the model hears a clip and its own voices, and answers a question in text and speech; the
written question that got colons, put to the published code

**Question:** does LFM3-Audio work, and is the odd answer ours?

**Finding:** it does, from both. The male voice reads at 106 Hz and the female at 195 Hz, and `robot` is refused. Hearing
either, it writes the sentence back but for `9` for "nine" and, for the female voice, one "then" for "and". An interleaved
reply writes two sentences on the tides, and its audio, heard by the same model, says those words. The odd
question was "Hello" under the system prompt "Be brief.", greedy, from the Q8_0 GGUF. The published code in f32 answers it
with the same `<|mixed_end|>` and 19 colons. Without the system prompt, or with `<think></think>` opening the reply as the
model card has it, it greets back. That is the model.

## Run 26 - 2026-12-27 00:52

**Command:** the same with the published LFM3-Omni, from safetensors

**Question:** does it speak and hear as well?

**Finding:** yes: male at 133 Hz and female at 191 Hz, `robot` refused, both voices heard back in the sentence's own words
(`9` for "nine"), and an interleaved reply whose audio says what its text does but for one plural.

## Run 27 - 2026-12-27 00:58

**Question:** does our converter write the real LFM3-Audio-2B as llama.cpp's does?
**Command:** `inference quantize mmproj` and `inference quantize gguf` against `convert_hf_to_gguf.py`, then
`scripts/hf_gguf_compare.py`.

**Finding:** neither file was written.
- Projector: ``no projector tensor for the checkpoint's `depth_embeddings.0.to_logits.weight` ``. LFM3-Audio stores
  each codebook's head a second time beside the table it is tied to (twelve pairs, byte for byte equal); LFM3-Omni does
  not. The tiny fixture left them out, so its test could not see this.
- Text: ``can not map tensor `lfm.model.embed_tokens.weight` ``. LFM2-Audio has `lfm.embed_tokens`, LFM3-Audio
  `lfm.model.embed_tokens`. The tiny fixture has the same names, and `hf_convert::reference_tests` lists it, but none of
  my filters since had matched that module: the earlier "conversion matches" held for the text and VL models only.
- llama.cpp's text file also carries the prompts of its command line tools (`tokenizer.chat_template.asr` and `.tts`),
  which ours left out.

**Implies:** a repeated head is accepted when it equals its table and refused otherwise, the prefix is read either way, the
two templates are written, and the fixture stores the repeated heads. From here on the filter is
`package(inference-gguf)` whole.

The publisher comparison stopped too: the reference class looked for the special tokens inside the tiny vocabulary's
272 ids. It now looks through the tokenizer.

## Run 28 - 2026-12-27 01:06

**Command:** LFM3-Omni from a GGUF pair (our BF16 conversion of the text, the published BF16 projector) through the checks of Run 26

**Question:** does Omni speak and hear from GGUF too?

**Finding:** it does: the clip and both of its own voices are heard back in the sentence's words, and the interleaved
reply's audio says what its text does but for one plural.

## Run 29 - 2026-12-27 01:10

**Command:** the conversions of Run 27 again with the fixes, for LFM3-Audio-2B and LFM3-Omni-2B, and
`package(inference-gguf)` with the LFM3 tests on the CPU

**Question:** are the files now llama.cpp's?

**Finding:** text: 36 and 35 keys and 287 tensors each, equal, but that the names in `tokenizer.chat_templates` come in
another order for Audio; llama.cpp lists them from a Python set, so its own two runs differ in that as well. Projectors: 319
and 458 tensors, every one equal to the byte. We write the codec's tensors in another order, and one key more,
`clip.chat_template`, as for every projector. 280 of 281 tests passed; the one that failed wanted the UQFF to hold the repeated
heads the fixture now stores. We read the tables they are tied to, so the test now leaves them out.

## Run 30 - 2026-12-27 01:08

**Command:** `scripts/decision_parity.py` with d1-2B and d1-Omni-2B in Q8_0 against llama.cpp, one question a request;
for Omni also a clip, and a clip with an image

**Question:** do the decisions agree?

**Finding:** d1-2B: every answer, probabilities within 0.0119 (text) and 0.0053 (images). d1-Omni-2B: within 0.0061 on
text, 0.0246 on images and 0.0016 on a clip. A clip and an image together do not agree: 0.33 off, and `text` where
llama.cpp answers `photo`.

**Implies:** a fault of ours. I had taken llama.cpp to put images ahead of clips. It does so for `clef`, not here, and the
publisher's `media.py` has the media ahead of the state "in order". We sorted them. The prompt now keeps the request's
order, and the comparison asks in both orders.

## Run 31 - 2026-12-27 01:56

**Command:** the d1-Omni comparison of Run 30 with the request's order kept, and the CPU tests of Run 29 again

**Question:** was the order the fault?

**Finding:** yes. A clip then an image is within 0.0177 of llama.cpp and an image then a clip within 0.0241, with the same
answers. 302 of 302 tests pass.

## Run 32 - 2026-12-27 02:15

**Command:** `scripts/small_vlm_parity.py` in f32 against the published code of LFM3-Audio and LFM3-Omni: text, pages, a clip,
a video, and a page with a clip in a later turn; up to 40 greedy tokens each, on CUDA and, for Omni, on the CPU. The published
`generate` gives no logits, so the script steps the published forward pass itself.

**Question:** do the real models answer as published?

**Finding:** every chat gives the same tokens, asked alone and together. The largest difference of a log-probability above
-10:

| | CUDA | CPU |
|---|---|---|
| Audio: text, clip | 0.0040, 0.0001 | not run |
| Omni: text, clip | 0.0071, 0.0001 | 0.0044, 0.0053 |
| Omni: pages | 0.030 to 0.213 | 0.0080 to 0.0119 |
| Omni: video | 0.107 | 0.0049 |
| Omni: page, then clip | 0.048 | 0.0065 |

**Implies:** the CPU is within the script's f32 bound of 0.05 throughout, so the code is the published one. CUDA is past it on
pages and the video; the gap follows the vision tower on CUDA. Run 34 finds the kernel.

## Run 33 - 2026-12-27 02:05

**Command:** the published chat templates of the models that take images and audio, each rendered with a turn of text, a clip, an
image and more text; and a reading of how a request's parts reach them

**Question:** was the media order of Run 30 only the decisions' fault?

**Finding:** that code was: only `lfm3-d1-omni` has a place for clips there, and master refuses clips for every other label
model. A chat is another path with the same habit. `engine_chat.rs` hands every multimodal model its images, then clips, then
videos, then all of the turn's text joined by spaces, whatever order the request had. LFM3-Omni, Qwen2.5-Omni, Qwen3-Omni,
MiMo-V2, dots3-note, Muse Spark and Gemma 3n have templates that keep the order given.

**Implies:** a chat turn that mixes kinds, or puts text before its media, is not read as published by any of them. That is on
master and not changed here.

## Run 34 - 2026-12-27 02:54

**Command:** LFM3-Omni in f32 with temporary probes (since removed) that save the vision tower's state after every layer on
the CPU and on CUDA, and switch the tower between its usual attention and an exact f32 one; the chats of Run 32 each way. The
divergences are estimated from the reference's top 20 tokens.

**Question:** where does CUDA leave the published f32 on images: patch embedding, convolutions, attention, projector or text
model?

**Finding:** in the tower's attention, and nowhere else. Relative error of CUDA against the CPU on the page (1200 patches):

| After | Usual | Exact attention |
|---|---|---|
| patch embedding | 8.7e-7 | same |
| layers 0 and 1 (convolutions) | up to 1.7e-6 | same |
| layer 2 (the first attention) | 1.5e-3 | about 1e-4 |
| projector | 6.4e-3 | 6.1e-4 |

By itself every attention layer adds 1.2e-3 to 1.6e-3 and every convolution layer about 1e-6. The tower has rotary positions
only, so there is no position table to interpolate. `Sdpa::run_attention` rounds f32 prompts to f16 for fattn on purpose, and
fattn also sums the values in f16.

Largest log-probability difference and mean divergence from the published f32; the tokens are the same in every cell:

| | Usual | Exact attention | Tower on the CPU, text on CUDA |
|---|---|---|---|
| page | 0.2134, 1.5e-4 | 0.0113, 2.9e-7 | 0.0012, 6.7e-8 |
| table | 0.0297, 1.1e-6 | 0.0001, 3.3e-8 | 0.0001, 3.2e-8 |
| page and table | 0.0845, 1.3e-5 | 0.0046, 7.2e-8 | 0.0006, 3.3e-8 |
| video | 0.1068, 4.2e-5 | 0.0082, 2.6e-7 | 0.0002, 6.0e-8 |
| page, then clip | 0.0478, 1.6e-5 | 0.0017, 2.0e-8 | 0.0002, 1.7e-8 |

LFM3-VL has the same tower and the same cause: at most 0.0492 and 4.3e-6 (video), and 0.0030 and 1.2e-7 with exact attention.
What the exact attention still differs by on large images (about 1e-4 a layer, 7e-7 on the small table) is probably cuBLASLt's
`FAST_TF32`, which its chunked path asks for; that was read in the code, not isolated.

**Implies:** the f16 path is a deliberate choice and costs a mean divergence of 1.5e-4 at worst, so nothing changes in the
kernel or its defaults. A bound on the largest log-probability difference measures this rounding, not the port:
`small_vlm_parity.py` judges f32 off the CPU by divergence (1e-3) and equal tokens, and keeps 0.05 on the CPU.

## Run 35 - 2026-12-27 03:26

**Command:** the same chats with only the inputs rounded to f16 (exact sums), and with fattn's `f32_values` over K/V repeated to
one per query head; then all of it in bf16; and the tower's time per image (one run, dev build)

**Question:** which part of the f16 path makes the error, and is the existing f32-sum option worth turning on for this tower?

**Finding:** the value sums make most of it. The page's layer 2, by itself: 1.46e-3 as is, 1.6e-4 with rounded inputs and exact
sums, 2.3e-4 with f32 sums.

| f32 | Rounded inputs, exact sums | f32 sums |
|---|---|---|
| page | 0.0385, 2.3e-6 | 0.0269, 1.4e-6 |
| table | 0.0044, 7.9e-8 | 0.0114, 2.9e-7 |
| page and table | 0.0163, 9.1e-7 | 0.0221, 2.0e-6 |
| video | 0.0235, 7.2e-7 | 0.0160, 1.1e-6 |
| page, then clip | 0.0037, 1.1e-7 | 0.0030, 5.3e-8 |

In bf16, the default, the choice makes no consistent difference (mean divergence from the f32 reference):

| bf16 | Usual | Exact | f32 sums |
|---|---|---|---|
| page | 5.1e-4 | 9.2e-4 | 6.8e-4 |
| table | 6.0e-4 | 1.4e-4 | 2.6e-4 |
| page and table | 1.3e-3 | 5.4e-4 | 1.8e-3 |
| video | 8.7e-4 | 1.9e-3 | 4.4e-4 |
| page, then clip | 2.2e-4 | 2.9e-4 | 2.1e-4 |

Milliseconds in the tower, usual / exact / f32 sums: page 41.3 / 39.5 / 44.3 in f32 and 30.7 / 61.1 / 29.2 in bf16; a pair of
video frames about 25 / 29 / 26 and 9.8 / 15.0 / 10.6.

**Implies:** left off. `f32_values` has no kernel for grouped K/V, so this tower (16 query heads, 8 K/V) would need them
repeated, and in bf16 it buys nothing measurable. A possible follow-up for f32 runs is an `f32_values` kernel for grouped heads
of 64: about 100 times less divergence on the page for a few percent of the tower's time.

## Run 36 - 2026-12-27 04:01

**Command:** lint and the narrow CPU, CUDA and Vulkan tests; the null `architectures`, and the three converter faults of Run 27, put
back together; `scripts/small_vlm_parity.py` in f32 on LFM3-Audio and LFM3-Omni with its new bound

**Question:** do the tests catch what the real checkpoints broke, and does the parity script pass as it now judges?

**Finding:** 434 CPU, 437 CUDA and 25 Vulkan tests pass, and the script passes on CUDA for both models and on the CPU for Omni.
Of the four faults put back, three failed a test: the null `architectures`, the `lfm.model.` prefix and the speech templates.
The repeated codebook heads failed none. The converter writes the speech half only for the published codec's sizes, and no tiny
checkpoint has them, so only the comparison of the real checkpoint (Run 29) had been through that code.

`a_projector_takes_a_repeated_head_only_where_it_is_tied` now claims those sizes over the tiny weights. It fails when the rule is
taken out ("no projector tensor for ... to_logits.weight") and when any head is taken without comparing it.

**Implies:** all four are guarded. That the speech half is written byte for byte as llama.cpp writes it still rests on Run 29.

## Run 37 - 2026-12-27 05:50

**Command:** a temporary test (since removed) that answers the tiny LFM3-Omni's and LFM3-VL's picture with the tower in f32 and
in bf16, on the CPU and on Vulkan, and saves the tower's state after every layer

**Question:** `batches_tiny` has LFM3-Omni on Vulkan 2.1e-2 off the CPU on a picture, past its 2e-2. Which kernel is it?

**Finding:** none. `compute_dtype` runs a tower in bf16 on Vulkan beside an f32 text model, to save memory. Relative error
against the CPU in f32, and the largest log-probability difference of the answer, with f32 K/V on the CPU:

| LFM3-Omni | Embedding | Layer 0 | Layer 1 | Layer 2 | Layer 3 | Projector | Answer |
|---|---|---|---|---|---|---|---|
| Vulkan, f32 tower | 4.0e-7 | 7.6e-7 | 8.6e-7 | 1.5e-6 | 1.6e-6 | 1.9e-6 | 3.6e-6, paged 1.3e-3 |
| Vulkan, bf16 tower | 2.5e-3 | 7.2e-3 | 8.5e-3 | 1.4e-2 | 1.5e-2 | 1.9e-2 | 2.1e-2 |
| CPU, bf16 tower | 2.5e-3 | 7.2e-3 | 8.5e-3 | 1.4e-2 | 1.5e-2 | 1.9e-2 | 2.0e-2 |

LFM3-VL is the same: 5.7e-6 with an f32 tower, 9.7e-3 with a bf16 one, 9.4e-3 on the CPU in bf16. Two earlier tries of this
run measured nothing: `--vulkan` takes only tests with `vulkan` in their names.

**Implies:** the kernels are right. `batches_tiny` allows LFM3-Omni 3e-2 against the CPU, with this as the reason.

## Run 38 - 2026-12-27 05:53

**Command:** lint, and every sweep over the tiny checkpoints on the CPU, CUDA and Vulkan, after giving LFM3-Audio's fixture a
clip where the others get a picture; then `image_sizes_tiny` on CUDA four times more

**Question:** did refusing the picture hide faults of LFM3-Audio?

**Finding:** no: 179 CPU and 8 Vulkan tests pass, and 187 of 188 on CUDA. Around that:
- The layer count of LFM3-Audio, under `lfm`, was missed by the sweeps' helper. Sizing and device mapping read it from the typed
  config. The model inventory missed the context length there, which is fixed.
- LFM3-Omni refuses 1x4000, 4000x1 and 2x3000 for images and video, as the published processors do ("absolute aspect ratio must
  be smaller than 200"); they take the other sizes of the sweep.
- The CUDA failure is `a_kept_prefix_changes_no_built_models_answer` on `nemochonk_vl`, after "CUDA error at
  mxfp4_gemm_wmma.cu:611: invalid argument". No LFM3 model is in that test, and it passed in the four further runs. The launch
  there sets the kernel's shared-memory limit for the whole process just before it, by the number of tokens, so another engine
  could lower it in between. That is read from the code, not reproduced. The error is only printed, and the answer goes on wrong.

**Implies:** LFM3 passes every sweep. The MXFP4 kernel's limit is a matter of its own.

## Run 39 - 2026-12-29 05:34

**Command:** `scripts/decision_parity.py d1-2B-Q8_0.gguf mmproj-d1-2B-Q8_0.gguf --alone --multiple --image shapes.png` (a drawn
picture), on an RTX 3090 and an RTX 5080, against llama.cpp build 13041 (56354d960)

**Question:** does a `choice` with `multiple` answer as llama.cpp's does?

**Finding:** yes. Five states, four options each, one with quotes in its name, one without a description and one with an empty
one. The same options are chosen everywhere. Largest probability difference for each state:

| State | 3090 | 5080 |
|---|---|---|
| short | 0.0004 | 0.0002 |
| chat | 0.0142 | 0.0049 |
| object | 0.0013 | 0.0012 |
| long | 0.0006 | 0.0008 |
| picture | 0.0003 | 0.0001 |

The other question types are within 0.012 on the 3090 and 0.018 on the 5080. The first two tries on the 5080 stopped with
"inference serve exited with -6". That was llama.cpp's server: its build has no kernels for that card. The script named the
wrong program, which is fixed, and the 5080's column is compared with llama.cpp on the 3090. The script also only printed a
difference in the chosen options; now it fails.

**Implies:** the prompt, the row each option is read at and the calibration are right. Audio clips and d1-Omni's own weights
were not run.

## Run 40 - 2026-12-29 05:53

**Command:** a probe that asks d1-2B Q8_0 which numbers a sentence mentions ("We saw 7 birds and 12 cats."), one option a
number, three times each on an RTX 5080 (dev build); the last time is given

**Question:** what does `multiple` cost with many options? Each one's line is tokenized by its own call.

**Finding:**

| Options | `multiple` | One of them |
|---|---|---|
| 1 | 10 ms, 55 tokens | |
| 2 | 11 ms, 73 tokens | 11 ms, 53 tokens |
| 20 | 29 ms, 397 tokens | 24 ms, 215 tokens |
| 255 | 418 ms, 4627 tokens | 194 ms, 2330 tokens |

It chose 7 and 12 and nothing else, among 20 options and among 255. Two earlier tries timed out: `make docs-regen` had
replaced the `inference` binary with one built without CUDA, so they ran on the CPU.

**Implies:** the time follows the prompt's length, and the calls per option need no work of their own.

## Run 41 - 2026-12-29 07:33

**Command:** a scratch script asking the publisher's code (d1-2B, bf16, `set_size=1`, RTX 5080) and llama.cpp (build 13041, BF16
and Q8_0 GGUFs, RTX 3090) five `number` questions with a `range` about four states and two about a drawn picture, one a request

**Question:** do the two references for a ranged `number` agree, and what do they cover?

**Finding:** they agree: the same prompt lengths, and medians and interval ends within 0.020 of the range. The largest
differences are in "Which year is it?" about states that do not say. llama.cpp answers a `number` only with a `range` and has
no `text` or `date`, so for those the publisher's code is the only reference. Both name the options past Z `AA`, `AB`, ...;
our `lfm3-d1` used `00`, `01`, ..., which are the codes of `lfm2-d1`.

**Implies:** either can check the estimates. The option codes are fixed with this change. A question whose options are nearly
tied ("closest to the count of words", 40 options, best 0.14) flips between the two, so the parity script asks for the
language instead.

## Run 42 - 2026-12-29 08:52

**Command:** `scripts/decision_parity.py d1-2B-Q8_0.gguf mmproj-d1-2B-Q8_0.gguf --llama-server ... --alone --multiple --number
--image shapes.png`, ours on an RTX 5080, llama.cpp on an RTX 3090

**Question:** do our estimates, and a choice of 40 options, answer as llama.cpp's do?

**Finding:** yes, all 45 answers. The estimates (whole numbers read as such, 9 values and 21 and 128 read as codes, two of them
about a picture) are within 0.020 of their range, and the choice of 40 is within 0.012.

**Implies:** done for ranged numbers and the option codes. d1-Omni's own weights were not run.

## Run 43 - 2026-12-29 09:09

**Command:** a scratch script asking the publisher's code (d1-2B, bf16, `set_size=1`, RTX 5080) and llama.cpp (build 13041, BF16
and Q8_0 GGUFs, Q8_0 projector, RTX 3090) seven `box` and `boxes` questions about each of four drawn pictures (shapes, a page of
text, a grid of dots, a scene), and one with a state, one a request

**Question:** do the two references for boxes agree?

**Finding:** they agree on what is there: the same prompt lengths, the same 31 boxes, the same nulls, presences within 0.017. The 23
boxes both are sure of (confidence 0.8 or more) have edges within 0.002, `found` within 0.014 and a confidence within 0.017. The
rest differ in two ways:

- An edge is a median, and jumps where the model wavers between two places. "Where is the largest thing?" about a circle and a
  larger rectangle has a confidence of 0.21, and its bottom edge is 0.48 apart.
- `boxes` are sorted by left edge, and the lines of a page start at the same one. Two of them are 0.001 apart in one reference and
  level in the other, so they swap.

**Implies:** either can check ours. The parity script pairs boxes by place, and reports the edges and the confidence of a box the
reference is not sure of without failing on them; it asks for the largest circle.

## Run 44 - 2026-12-29 09:38

**Command:** `scripts/decision_parity.py ... --alone --box` over the four pictures of Run 43, ours on an RTX 5080: the BF16 GGUF with
`--published d1-2B` (bf16, same GPU), then the Q8_0 GGUF with `--llama-server` (RTX 3090)

**Question:** do our boxes answer as theirs do?

**Finding:** the first passes. The second has every box, null, count and prompt length, but fails on one confidence, 0.081 off: a dot
of the grid, whose edges are within 0.002. That confidence is 0.755 from the publisher and 0.807 from llama.cpp's BF16, and ours is
0.768 (BF16) and 0.729 (Q8_0): the calibration map is steep there, so the references are 0.052 apart themselves.

**Implies:** no mistake of ours. The script now calls a box sure from a confidence of 0.85.

## Run 45 - 2026-12-29 09:51

**Command:** as Run 44, on the final code

**Question:** does the committed code pass, and what does a box cost?

**Finding:** both pass, 48 requests each. Of the boxes the reference is sure of:

| Ours | Reference | Edges | `found` and presence | Confidence |
|---|---|---|---|---|
| BF16 | publisher, bf16 | 0.001 | 0.013 | 0.017 |
| Q8_0 | llama.cpp, Q8_0 | 0.001 | 0.027 | 0.006 |

Of the six it is not sure of, an edge is up to 0.09 and 0.23 off and a confidence up to 0.051 and 0.081. A question about the page takes 105 ms
for a `box`, 110 ms for `boxes` with a `max` of 3 and 135 ms for 16, against 93 ms for a `noul` (Q8_0, RTX 5080, dev build).

**Implies:** done for d1-2B. d1-Omni's own weights were not run, nor were 128-code edges on real weights: d1-2B has the numbers to 999
as tokens.

## Run 46 - 2026-12-29 11:27

**Command:** `cargo nextest run -p inference-models-decision -p inference-nn -E 'package(inference-models-decision) or
(package(inference-nn) and test(/^decision::/))'`

**Question:** d1's calibration map, its Halton draws and the box helpers were written again from their description, without the
publisher's Python (its license limits commercial use) or our earlier version. Do the tests of the earlier version pass?

**Finding:** 50 of 50.

**Implies:** parity with the published model is still to be run (below), as the tests only pin invented values.

## Run 47 - 2026-12-29 11:27

**Command:** 194 states with one question each, to the published d1-2B through `system_one_batch`, as a black box

**Question:** which shapes do its answers to `number`, `date` and `text` have, and what does it make of the ways to write a number?

**Finding:** a value has `text`, `span` (characters of the state as the prompt writes it, a JSON string's escapes counted as written),
`found` and, within one string of a JSON state, `path`. Under 0.5 all but `found` are null; an empty state has a `found` of 0. For
numbers, `1,250` and `1.250` alone are null, and so are ranges, ordinals, fractions, exponents, words for numbers and any unknown
word after the number (`12 kg`). A letter counts beside a currency only (`$2bn`, not `2bn`). A currency settles the separator, also
to three decimals (`$1.250` is 1.25), but EUR and CHF do not. `0.125`, `.5` and `(5` with its bracket cut off are null.

**Implies:** ours reads the first two of those last three, which mean one number, and leaves the third alone too. It does not read
`$1.250` as 1.25 without more to go by: a dollar has two decimals (ISO 4217), so the currency speaks against that.

## Run 48 - 2026-12-29 12:01

**Command:** 275 states about numbers (units, letters, evidence for a separator, approximations, scale words), then 232 about dates,
to the same black box

**Question:** what settles `1,250` or `03/04/2026` for it, and which words does it know?

**Finding:** a separator is settled by the number's own currency, then the state's other numbers (3.20 beside 12.50 settles nothing),
then its currencies, then a tag as `de-DE` or `lang: de`. Dates, times, versions and addresses are no evidence. Scale words of
Polish, Indonesian, Vietnamese, Thai, Hindi and Arabic are mostly null, and so are the months of the last five. A date is settled by
a format, a tag, then other dates; years of two digits take the century the full dates agree on. A format that contradicts the only
real reading (`13/04/2026` under `mm/dd/yyyy`) gives null.

**Implies:** the same order for ours, with the words of every language the README names (CLDR). The first part of this run overlapped
another suite's start on the GPU by some seconds, which can have changed its speed only.

## Run 49 - 2026-12-29 12:29

**Command:** 90000 generated states, half with a number and half with a date, in 44 contexts with some 40 kinds of evidence beside them, to
the black box (4 minutes per 45000 at a batch of 128); then our readers on its own spans. For the second half, made after the first
was looked at, the generator also kept the value it meant.

**Question:** where do our readers differ, and who is right?

**Finding:** over all 90000 (those it found, plus the probes above):

| | Same | Ours only | Theirs only | Both, but different |
|---|---|---|---|---|
| Dates | 72.5% | 27.1% | 0.4% | 2 |
| Numbers (value) | 68.9% | 26.7% | 2.5% | 1.9% |

Against what the generator meant, in the second half (null where a writing is open; a wrong one is mostly a separator or an order
that the evidence beside it, drawn at random, settles the other way):

| | Right | Null | Other |
|---|---|---|---|
| Dates, ours | 14910 | 6032 | 620 |
| Dates, theirs | 9098 | 12019 | 445 |
| Numbers, ours | 16775 | 2128 | 592 |
| Numbers, theirs | 11183 | 7130 | 1182 |

What the comparison changed in ours: a scale word after the span counts (`519` before ` mil`), and an uncertain one (`Billion`,
`dozen`) gives null; a minus sign ahead of a currency counts, and one set apart after a colon gives null; a span that cuts a grouped
number gives null; a detached `bn` or `k` gives null; two currencies give null; a currency without cents groups with either separator;
`26-04-13` gives null, as the year may come first; `JJ/MM/AAAA` is a format.

What stays different, on purpose:

- Ours only: months and scale words of all the README's languages, `20260403`, `2026 April 3`, `3-Apr-2026`, `2026. 4. 3`, a Thai year
  of the Buddhist era, a year of two digits after a month's name, numbers with four decimals, `0.125`, currencies it does not know
  (THB, AED, ...).
- Theirs only: `$1.250` as 1.25, an amount in brackets given in passing or as a loss, `$1,250` with a dash set apart, `742b` where
  money is named elsewhere, `Trillion`, `en-CA` as day first (CLDR has the year first), `de-CH` with a decimal comma.
- Different: it leaves out a scale word after its span (693), or a minus sign ahead of a currency or of other digits (65), reads
  `0,270` as 270 beside a currency (which cannot be a group), and gives a time of day when the span holds one.
- Units: ours names the currency when the span leaves it out, and `HK$` rather than `$`.

**Implies:** no difference is left where ours guesses more. Dead ends: a state's zero-decimal currency was first taken as evidence for a
decimal point, and a bracket just outside of the span as a sign; both gave wrong values here.

## Run 50 - 2026-12-29 12:48

**Command:** `scripts/decision_parity.py d1-2B-BF16.gguf mmproj-d1-2B-Q8_0.gguf --published d1-2B --alone --multiple --number --box
--value` with the four pictures of Run 43, RTX 5080

**Question:** do whole answers agree on real weights, the rewritten calibration, draws and boxes among them?

**Finding:** passes. Of the 13 values every span, text, number, date and `path` agrees and `found` is within 0.0124. The edges of the
boxes it is sure of are within 0.001, `found` and presence within 0.013 and confidences within 0.017, as in Run 45.

**Implies:** the rewrite of Run 46 is as good as what it replaces.

## Run 51 - 2026-12-29 12:49

**Command:** 520 requests to both, over HTTP for ours: 500 of Run 49's states, and long ones (9000 words), null, empty, with control
tokens, emoji, escapes in JSON, a chat, a picture beside the state

**Question:** do rows, offsets and spans agree beyond the script's states?

**Finding:** `found` is 0.0022 off on average, 0.0143 at worst. The 20 written by hand agree in every field; the prompt's length differs for the two
that spell control tokens, as for the other question types. 13 of the 500 differ: 2 by a neighbouring token, and 11 numbers with a
`found` of 0.51 to 0.62 where it gives no answer. Over the 90000 the line is sharp: no number is answered under a `found` of 0.6312,
which is what its calibration makes of 0.5, and no date under 0.5, though its calibration makes 0.454 of 0.5.

**Implies:** an answer needs 0.5 both before and after the calibration. A `box` does not: over 168 of them the line is at 0.5 after
it. Ours follows both.

## Run 52 - 2026-12-29 13:09

**Command:** Runs 49 to 51 again, on the final code

**Question:** does an answer now need 0.5 on both sides of the calibration, and did the last changes (a span that is one side of a
range, a time or a fraction gives null) move anything?

**Finding:** the counts of Run 49 and the parity of Run 50 are the same. Of the 520 requests 3 differ, each by a rounding: 2 spans
start a token apart, and one number is at the line.

**Implies:** done for d1-2B. d1-Omni's weights were not run, nor values beside an audio clip.

## Run 53 - 2026-12-29 13:16

**Command:** 60 requests to the published d1-2B as a black box (bf16, RTX 5080), with and without `score_readout`, `abstain_below` and
`set_size`, beside llama.cpp's `server-decision.cpp` (MIT, 6e5718293) and its README

**Question:** what does each option of a request mean, and which questions take it?

**Finding:**

- `score_readout` is `median` (the default), `mean` or `argmax`, exactly in lower case; it moves the `score` and nothing else.
- `set_size` is a whole number from 1 (`1.0` and `true` are refused), 16 by default. The state is counted once per set: 5 questions
  take 362 tokens alone, 290 by twos and 218 together. The last set may be smaller, and 100 is fine.
- The published `system_one` has no `abstain_below` (a `TypeError`), and the model card does not name it. llama.cpp's server has it, with
  a test: a `choice` picks its "I don't know" option when the best other one has less than this share of the others' probability.
- The confidence of a choice or a score is the probability of the most probable option, in both. Ours was TypeSafe's formula.

**Implies:** no meaning is open. `abstain_below` follows llama.cpp, the only reference there is. Our confidence was wrong for d1 and
is fixed. The parity script did not show it, as it leaves the confidence of a choice and a score out.

## Run 54 - 2026-12-29 13:58

**Command:** `scripts/decision_parity.py d1-2B-BF16.gguf mmproj-d1-2B-Q8_0.gguf --published d1-2B --multiple --number --box --value` with
four pictures (RTX 5080), three times: `--alone`; `--set-size 16 --score-readout mean`; `--set-size 3 --score-readout argmax`

**Question:** is a set laid out and masked as the published one is? Each question sees the state and itself, the state sees all, and
the sliding layers and the convolutions know of no sets.

**Finding:** `--alone` passes with the numbers of Run 50. In sets the prompts have the same length, no choice, score, text, number, date or
span differs, probabilities are 0.0001 to 0.006 off on average, and the `found` of a value or a `box` is within 0.012. Two things fail the script:

- An end of a number's interval is one value of its grid further on (0.1 of the range) in two pictures at 16, and in one text at 3 (0.125).
- At 3, picture 0 (the dense dot grid) has 12 circles for 9. The presences are within 0.036, so the last three are just over 0.5 in ours and just under in theirs.

Questions whose instructions start with a line break or blanks, an empty state and none also agree in length, and within 0.022.

**Implies:** the layout and the mask are right. Whether the intervals are rounding is the next run.

## Run 55 - 2026-12-29 14:03

**Command:** the same script with `--llama-server`, on texts, `--multiple --number`: `--alone --abstain-below 0.6 --score-readout mean`,
then `--set-size 4 --abstain-below 0.95 --score-readout argmax`

**Question:** does llama.cpp abstain where ours does?

**Finding:** the first passes, within 0.017. In the second every choice and score agrees and all probabilities are within 0.014, but two
interval ends are one value of their grid apart (0.125 and 0.05), which fails it. Dead end before that: the installed llama.cpp has no kernels for the
RTX 5080 and aborts there, so its side ran on the CPU.

**Implies:** `abstain_below` and `set_size` do what llama.cpp's do.

## Run 56 - 2026-12-29 14:08

**Command:** 60 requests of 10 questions in random order, in sets of 1, 2, 3, 5 or 16: the published model in bf16, the same in f32, and ours

**Question:** are the interval ends of Runs 54 and 55 rounding?

**Finding:** the quantiles that differ, of 690 in sets, and how far other probabilities are off:

| Pair | Quantiles | Over one step | Mean | Worst |
|---|---|---|---|---|
| published bf16, published f32 | 82 | 6 | 0.00046 | 0.0197 |
| published bf16, ours | 109 | 12 | 0.00051 | 0.0206 |
| published f32, ours | 80 | 3 | 0.00041 | 0.0151 |

**Implies:** yes. Ours is as near to the published f32 as the published bf16 is.

## Run 57 - 2026-12-29 14:10

**Command:** requests of 16 yes or no questions over HTTP (RTX 5080), against the build before this work, both alternating

**Question:** what does a set save, and did the default get slower?

**Finding:** the machine was shared, and a short request takes either 65 ms or about 155 ms from any build, so only the fastest of each
counts. Over a state of 3000 tokens 16 questions take 1.85 s alone (1.87 s before), 0.61 s in fours
and 0.21 s together. Over a short state it is 66 ms alone (65 ms before) and 47 ms together. A first version read every question from kept
rows, as a set is; for 16 lone questions that took 126 ms at best against 66 ms, since those prompts do not batch.

**Implies:** a lone question that is read at its prompt's end keeps the sampled path. The default is then as fast as before.
`set_size` stays opt-in: it moves the answers.

## Run 58 - 2026-12-29 15:19

**Command:** `--alone` and `--set-size 16` of Run 54 again, on the final code; and the tiny tests with one option broken at a time

**Question:** did the last changes move anything, and does a test fail when an option is ignored?

**Finding:** the numbers are those of Run 54: `--alone` passes, and at 16 only the two interval ends fail. With `set_size` ignored, or
the questions of a set not hidden from each other, the test of a set fails; with `score_readout` or `abstain_below` ignored, the test of
the scores and choices does.

**Implies:** done for d1-2B. d1-Omni's weights were not run with the options, nor a set beside an audio clip.

## Run 59 - 2026-12-29 23:04

**Command:** `inference serve -m <d1-2B, the safetensors directory>`; its `config.json`, `calibration.json` and tokenizer against the
metadata of its GGUF

**Question:** what does the directory do today, and does it hold all that the GGUF does?

**Finding:** it stops at `cannot find tensor model.embed_tokens.weight`: the class `D1Model` is unknown, so the config's text model is loaded
alone, and that does not know the names. The temperatures, the nine calibration tables (rounded to f32), the vocabulary and the chat
template are the GGUF's. The `systemone` template is not in the repository as a file, only built by its code.

**Implies:** the engine has to bring the template. llama.cpp's converter (MIT) has the text; the repository's Python stays unread.

## Run 60 - 2026-12-30 00:01

**Command:** the profile built from the directory against the one read from the BF16 GGUF, field by field (a test on the real files, not
committed)

**Question:** is it the same decision model?

**Finding:** every field is equal, the template to the byte, but one: the GGUF's list of control spellings has 2969 more, all of them the
`[PAD125031]` and so on that the converter invents for ids without a token.

**Implies:** the same, since those names stand for nothing.

## Run 61 - 2026-12-30 00:02

**Command:** eight requests over HTTP to the directory and to the BF16 GGUF on the RTX 5080: all eight types and `multiple`, over text, an
object, a chat and two drawings (640 by 480, and 2400 by 1600, past d1's bound of 1638400 pixels). With the published Q8_0 projector,
then with one converted to BF16

**Question:** are the answers the same?

**Finding:** all 366 values of the six text requests are identical. Of the 128 of the two pictures, 21 differ by up to 0.033 with the Q8_0
projector, and none with the BF16 one.

**Implies:** the difference is the projector's quantization. On the way: the GGUF names that bound (`clip.vision.image_input_max_pixels`)
and nothing read it, so a larger picture went in at up to 16.7 million pixels. Both formats now scale it down first, as llama.cpp does.

## Run 62 - 2026-12-30 00:15

**Command:** Run 61 with the BF16 projector on the CPU, `INFERENCE_CPU_EXACT=1` and f32 K/V; and directories with `d1_codes` 3, over
`lfm2_vl`, and of an unknown class

**Question:** the same where the arithmetic is exact, and does what cannot load say so?

**Finding:** the text is identical again. The pictures' values are within 5.1e-7, 24 of 128 not to the bit. The first two directories
are refused by the setting that is wrong; the third warns that its class is unknown and that its text model is loaded, before the missing tensor.

**Implies:** done for d1-2B. d1-Omni-2B's safetensors take the same path, and their weights were not run.

# Speech recognition ports: Cohere Transcribe 2, Higgs Audio v3 STT, Fish Realtime

Three recognition models released after the last round of speech ports. The first Cohere Transcribe has its own log,
`cohere_transcribe_investigation.md`.

## Run 1 - 2026-12-26 03:02

**Question.** What is Cohere Transcribe 2 made of, what does it share with the first, and which files does it come in?

**Read.** transformers 5.27.1's `cohere_asr_v2` (Apache-2.0), the published safetensors headers of both sizes, the headers
of two GGUF conversions, llama.cpp at 525dba565 (MIT) and transcribe.cpp's converter at fcdf11ce3 (MIT, read for its tensor
names and keys; its C++ was not read).

**Finding.**

- The features and the chunking (35 s, cut at the quietest point of the last 5 s) are the first version's. Everything
  after them is new: no relative positions but RoPE, RMS norms, SwiGLU, per-head query and key norms, SiLU in the
  subsampling, no norm at the end of a block; a decoder with grouped-query attention, RoPE and a tied head.
- What is the same as Parakeet's encoder is its convolutional subsampling (bar the activation) and the depthwise
  convolution with its batch norm folded in.
- Two sizes differ only in widths, depths and which block the boundary head reads (18 of 24, 24 of 48).
- The prompt is five fixed-order tokens after the marker: context, transcript, punctuation, mode (`verbatim` or `clean`),
  language, or `<|unklang|>` for the model to tell it. The model never says which language it heard.
- Two heads time the words: a CTC classifier (14964 labels and a blank) on block 8, and a small dilated conv net over
  a later block and the spectrogram that scores starts and ends every 10 ms. The transcript is aligned to the first by
  Viterbi, then a dynamic program moves each boundary within 480 ms to where the second puts it.
- GGUF, transcribe.cpp's layout (the conversion with millions of downloads): one file, `cohere_v2`, all config in it, the
  heads kept in f32. The alignment tokenizer is not stored but follows from the main one: the merges whose three pieces
  are all in the label vocabulary, in order (21107 of 23069, equal to the release's list).
- GGUF, llama.cpp's layout: a `cohere_asr_v2` text model and an mmproj, without the timing heads or the chunk settings.
  Its text file stores every shape with four dimensions, ones in front.
- A third layout (CrispASR) exists and is not covered.
- The release ships its own answers: 28 public clips (two per language) with the transcripts and word times
  transformers gives in float32, in both modes.

**Implies.** A module of its own over Parakeet's subsampling and depthwise conv, both GGUF layouts read into the release's
names, and the release's own samples as the reference.

## Run 2 - 2026-12-26 03:41

**Question.** Does the port compute what transformers does, on a checkpoint small enough to commit?

**Command.** `scripts/cohere_asr_v2_tiny_reference.py <llama.cpp at 525dba565> --published <nano checkpoint>`, then
`scripts/local_ci.sh --tests --filter='test(/cohere_asr|the_form|segments_/)'`.

**Finding.**

- The 83 distinct tensor names and ranks of the tiny checkpoint equal the published header's.
- 27 of 29 tests pass at the first run: every greedy transcript and every word time from safetensors and transcribe.cpp's
  layout, and llama.cpp's own conversion of the checkpoint on the clip that fits one chunk.
- The two failures were in the tests: transformers returns one masked spectrogram frame past the clip (231 against 230),
  which the golden now leaves out, and an empty clip is refused as "too short", as the first version does.
- With three encoder blocks llama.cpp's converter fails (`Can not map tensor 'encoder.pre_encode.conv.3.bias'`): it
  numbers the subsampling's layers by the block count. The tiny model has seven.

**Implies.** On to the real weights.

## Run 3 - 2026-12-26 04:12

**Question.** Do the real weights transcribe and time as transformers does, and what do dtype and quantization cost?

**Command.** `scripts/cohere_asr_v2_reference.py <checkpoint> <dir>` in transformers 5.27.1 at f32, then
`scripts/cohere_asr_v2_parity.sh <checkpoint or gguf> <dir> [--dtype ..]` on an RTX 3090. The clips are the release's own 28,
two a language, in both modes (56 transcripts), and the human transcripts aligned. "Long" joins 4 copies of a language's clips to
about 140 s (4-5 chunks) for en, ja and ar. Memory is the GPU's use above what the desktop held.

| Weights | Transcripts that differ | With a word moved | Largest move | Speed | Memory |
|---|---|---|---|---|---|
| nano f32 | 0 of 56 | 0 | 0 | 137x | 2.4 GiB |
| nano f32, long | 0 of 6 | 0 | 0 | 150x | |
| nano f16 (the default) | 0 | 4 | 0.01 s | 218x | 1.7 GiB |
| nano bf16 | 2 | 14 | 0.09 s | 235x | 1.3 GiB |
| nano Q8_0, transcribe.cpp's file | 0 | 22 | 1.94 s | 152x | 1.0 GiB |
| nano Q8_0, llama.cpp's pair | 1 (a French word) | no word times | | 156x | 0.9 GiB |
| 2.1B f32 | 0 | 2 | 0.01 s | 63x | 9.5 GiB |
| 2.1B f32, long | 0 of 6 | 0 | 0 | 67x | |
| 2.1B f16 (the default, measured at 04:46) | 3 | 4 | 0.01 s | 110x | 5.7 GiB |
| 2.1B bf16 | 9 | 24 | 0.16 s | 118x | 4.5 GiB |

**Finding.**

- The first comparison was against the answers the release ships (`tests/samples.json`), and 1 of 56 (nano) and 2 of 56
  (2.1B) differed, with words up to 0.08 s off. Those were made with the feature extractor's dither, 1e-5 of noise from a
  torch generator, which we leave out as for the first version. References made without it match exactly.
- The CPU (nano, f32, 9 times real time) was compared with the release's answers: the same single transcript differs as on
  CUDA.
- With no language given, 2 of nano's 56 transcripts differ from the ones made with the language given. The model does
  not say which language it heard.
- Q8_0 moves word times more than any float dtype: a few words by a tenth of a second and more, the worst 1.94 s.

**bf16 on the CPU.** `scripts/bf16_check.sh` reports nothing to measure: this CPU has no AVX-512 BF16. The model stays f32
there (`bf16_matmuls` off) until a machine that has it measures it.

## Run 4 - 2026-12-26 04:31

**Question.** Does the HTTP route give the same, with the options the model adds?

**Command.** `inference serve -m <nano>`, then `/v1/audio/transcriptions` with the 143 s joined English clip.

**Finding.** `transcript_mode=clean` with `verbose_json` gives 22 segments and 248 timed words in under 0.7 s, and `language`
is null; `srt` cues follow the word times. `language=xx` and `transcript_mode=loud` come back as 400 errors listing what the
model takes.

## Run 5 - 2026-12-26 04:40

**Question.** Vulkan: the same weights, on the same GPU.

**Command.** `cohere_asr_v2_parity --vulkan --dtype f32|bf16`, and `scripts/local_ci.sh --vulkan` narrowed to the speech matrix.

**Finding.** f32: 0 of 56 differ, no word moves, 175x. bf16: 6 differ, 16 with a word moved (at most 0.37 s), 178x, no
faster than f32. The matrix runs every kernel on the GPU, with only the first version's widened conversions. An AMD GPU was not
tried: its gap list has the NVIDIA lines, unmeasured.

## Run 6 - 2026-12-26 04:44

**Question.** Why are the tiny model's CPU logits 4.7e-4 from transformers when its encoder is at 2.5e-7, and do the tests catch a
wrong port?

**Command.** Prints of the first token through the decoder's blocks beside hooks on transformers' modules, then the tests with one
line changed at a time.

**Finding.**

- transformers agrees with itself to 5e-7 between SDPA, eager and f64, so the difference is ours. It starts in the first
  self-attention, where the first token reads only itself, so neither the softmax nor RoPE can be the cause: the CPU's key-value cache
  is f16 by default. With `INFERENCE_RS_CPU_KV_F32=1` the logits are within 1e-5 too. The tolerance is now 1e-5 on the CPU for all but the logits, which keep 1e-3, as does CUDA.
- At the old tolerance (1e-3 everywhere) a rotary base 2% off was caught by the logits alone, by half. Now the encoder
  catches it (1.8e-4). Leaving out the cross-attention's query norm puts the logits off by 0.079.
- Both faults left every tiny transcript and word time as they were: it is the tensors that prove the port, not the texts.

**Implies.** Cohere Transcribe 2 is done.

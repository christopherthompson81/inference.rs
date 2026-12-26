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

## Run 7 - 2026-12-26 04:52

**Question.** What is Higgs Audio v3 STT made of, and does the port compute what the release's code does on a tiny checkpoint?

**Read.** The code the release ships (Apache-2.0; no transformers release has the model), its safetensors headers, llama.cpp's
converter at 525dba565 (MIT) and the headers of the ggml-org GGUF pair.

**Command.** `scripts/higgs_audio_reference.py <release> tiny <fixture>` under transformers 4.51, which that code is written for, then
`scripts/local_ci.sh --tests --filter='test(/higgs/)'`.

**Finding.**

- The tiny checkpoint's 44 distinct tensor names and ranks equal the published headers'.
- It is Whisper large-v3's encoder over 4 s chunks, pooled by two before the final norm as Qwen2-Audio's, a projector whose
  stride-2 depthwise convolution halves the positions again, and a Qwen3 decoder at the root of the checkpoint. The config calls the
  head tied, but the checkpoint holds one of its own, and that is the one the release uses.
- In eager attention the release adds its padding mask to the scores as 0 and 1 instead of masking. The reference runs SDPA, which
  masks.
- Every greedy token matched at the first run, with log-probabilities up to 0.008 off. The f16 key-value cache was not the cause: in
  f32 0.0055 remained. The log-mel, the convolutions and the masked positions (66 of 72) agreed, and the release's own encoder gave our
  numbers when called by itself. Its forward rounds the log-mel to bf16 first, whatever dtype the model runs in.
- With goldens made from the exact log-mel, every log-probability is within 1e-5 at f32. The tests allow 3e-3 for the f16 cache.
- Letting the encoder attend to the padding fails the test from the third token on.
- We leave the bf16 rounding out, as it only loses precision.
- The release's clean-up says it keeps three of a repeated word but keeps two. Ours keeps three.

## Run 8 - 2026-12-26 05:05

**Question.** Do the real weights transcribe as the release's code does?

**Command.** `scripts/higgs_audio_reference.py <release> transcribe ref.json <clips>` in f32, then `inference serve --max-seq-len 8192
--pa-context-len 8192` with the script's `compare` mode against the HTTP route. The clips: the 28 public ones of Run 3 (two in English;
the others are outside what the release claims, but any clip shows whether the numbers agree), the two English ones joined (36 s),
four copies of that (143 s), and 11 s, 17 s and 64 s of other public English speech.

| Weights | Clips that differ | Of the English ones | Time | Memory |
|---|---|---|---|---|
| safetensors, bf16 (the default), RTX 3090 | 2 of 33 | 0 of 7 | 0.6 s a clip | 6.5 GiB |
| ggml-org Q8_0 pair, RTX 3090 | 5 of 30 | 0 of 4 | 0.5 s a clip | 4.5 GiB |
| safetensors, f32, CPU | 0 of 2 | 0 of 2 | 18 s a clip | |
| safetensors, bf16, Vulkan on the 3090 | 6 of 30 | 1 of 4 | 0.7 s a clip | 6.9 GiB |

**Finding.**

- The differences are a capital letter and a comma in bf16 on CUDA, and mostly punctuation in Q8_0. Only one of them all is in English.
- Both of those write the 143 s recording as its first sentence alone: the model ends there, and so does the release's code. The 64 s one of
  different sentences comes out whole. The early end is a near tie: Vulkan in bf16 writes the recording's first 36 s, then ends.
- Vulkan picks f32 by default, and there the load failed with an 8192-token context: 896 MB of keys and values against "616 MB safely
  available", with 11 of the card's 24 GB in use. That is the shared sizing for Vulkan, not this model's code, and was not looked into.
  `--dtype bf16` loads.
- In f32 the model takes more than 10 GB on a GPU, so f32 was compared on the CPU only.
- `language=fr` is refused. With no language given the model wrote every other language it was played, one Japanese clip in English.

## Run 9 - 2026-12-26 05:18

**Question.** What would Fish Audio Realtime 1 mini take?

**Read.** The config, model card and licence of the thinker, llama.cpp's converter and audio graph at 525dba565 (MIT), and the headers of its
GGUFs. No weights were downloaded.

**Finding.** It is not a transcription model but the reasoning half of a voice agent: speech in, thinking and then text or a tool call out,
with 35 billion parameters (3 billion active).

- The decoder is Qwen3.5-35B-A3B's (hybrid linear attention, 256 experts, one MTP layer) with a vocabulary of 252,288. It exists here;
  what is missing is the `fish_omni` config and names, and the GGUF pairing with a `fish_rt_a` projector.
- The audio tower has the shape of Qwen3-Omni's (32 layers of 1280, the convolution stem over 100-frame chunks) but none of its attention:
  RoPE in place of the position table, and each position reads itself and the 255 before it. A streaming session carries those keys and
  values from one second of audio to the next. The log-mel is not centred and is padded to 640 samples.
- The projector is two linears to 2048, with 13 tokens a second of audio.
- BF16 takes about 70 GB; llama.cpp's Q4_K_M is 20.6 GB, so a check on real weights needs most of a 24 GB GPU or experts in host memory,
  and there is no BF16 reference that fits one.
- The weights are under the Fish Audio Community License 1.1: free for research and non-commercial use, commercial use only below a
  yearly revenue of USD 500,000, and a separate agreement for hosted services.

**Implies.** A port of its own, larger than either of the two above, and it belongs with the chat models: stopped here.

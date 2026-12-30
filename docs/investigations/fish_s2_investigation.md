# Fish Audio S2 Pro, text to speech with voice cloning

`fishaudio/s2-pro` (revision 1de9996b). Reference: llama.cpp at 6e5718293 (MIT), which speaks it from a GGUF pair of its
own. Fish Audio's Python code is under their research license and was not opened: what is here comes from llama.cpp, the
config, the tensor names and the model card. Runs on an i7-10700K (AVX2) and an RTX 3090.

## Run 1 - 2026-12-30 08:22

Question: what is the model, what do we have already, and what do its files hold?

```
license   weights: Fish Audio Research License, research and non-commercial use; products show "Built with Fish Audio"
files     two safetensors shards (bf16, 9.1 GB), codec.pth 1.87 GB (f32), tokenizer.json 12 MB, config.json
speaks    44.1 kHz mono, frames of 2048 samples (21.5 Hz) of 10 codes: one of 4096, nine of 1024
```

| part | what it is | here already |
|---|---|---|
| `text_model` | Qwen3 of 36 layers by 2560, says the first code | `DecoderStack` with one q/k/v matrix and adjacent RoPE |
| `audio_decoder` | 4 layers of the same width, says the other nine, greedily, from the first model's hidden state | the same |
| `quantizer.post_module`, `pre_module` | 8 causal layers each, window 128 | Mimi's transformer, once it takes RMS norms and gated MLPs |
| `quantizer.upsample`, `downsample` | strided convolution and a ConvNeXt block, twice | Qwen3-TTS's block |
| `decoder` | causal Descript decoder, strides 8 8 4 2 | VoxCPM2's residual units, Snake |
| `encoder` | its mirror, with 4 layers of window 512 after the last block | the same |

- `codec.pth` is not wrapped in a `state_dict`. Beside its weights it holds a causal mask of 16384 x 16384 flags for each
  transformer (most of the 578 MB under `encoder.block`) and rotary tables rounded to bf16. We skip both and compute the
  rotations in f32, as llama.cpp does.
- The published names load as they are: our decoder already splits fused q/k/v matrices and rotates adjacent pairs.
- llama.cpp's converter permutes q and k for its half-split rotation, folds the weight norms, folds each codebook's
  output projection into a table, and stores the encoder's kernels tap by tap. The GGUF loader undoes the last two.
- `<|speaker:0|>` is ordinary text to the tokenizer, so a request may name speakers itself.

## Run 2 - 2026-12-30 08:30

Question: can llama.cpp give goldens for a tiny checkpoint?

`python3 scripts/fish_s2_reference.py ~/Programming/llama.cpp ~/Programming/llama.cpp/build_cuda --published <checkpoint>`

It converts and speaks at the first attempt. The tiny codec has the published file's names, all of them and no others.
Three things had to be shaped:

- random logits never repeat a code, so neither the repetition penalty nor the bolder draw after a repeat would be
  tested. Thirteen rows of the embedding are three times longer, the end's among them: the draws fall on a few codes, and
  the third text ends by itself after 23 of 90 frames;
- the last tanh saturated (peaks of 1.0), which hides errors. The last kernel's norm is a tenth of the others';
- the converter forces the encoder's transformers to F16, whose products llama.cpp rounds; the script keeps them F32. The
  decoder's kernels must stay F16 (`ggml_conv_1d`), so samples can only agree to about 1e-3.

## Run 3 - 2026-12-30 08:41

Question: does our model match llama.cpp on the tiny checkpoint, as published and as GGUFs?

`scripts/local_ci.sh --tests --filter='test(/^fish_s2_tiny::/)'`

- First attempt: the GGUF pair does not load, `audio_decoder.output.weight` has 1024 rows where 4096 are expected. The
  converter cuts the head to the residual codebooks; the published table is cut on loading instead.
- 08:44: both forms pass. The clip's codes, each frame's codes and the drawn speech are llama.cpp's; states, logits and
  rows within 2e-5; samples within 3e-3 (its F16 convolutions). The Mersenne Twister and C++'s way of making a double
  from it are in the test, so a whole utterance follows llama.cpp's seed.
- 08:57: the same on CUDA, with the tiny Qwen3-TTS, VoxCPM2, ZONOS3 and Pocket TTS tests, whose code this work shares.
- The language models run in bf16, but both heads multiply in f32: in bf16 logits near 20 are an eighth apart.

## Run 4 - 2026-12-30 08:58

Question: and the published weights, on the CPU?

llama.cpp speaks three texts in F32 (`fish_s2_reference.py ... --published`; English, whispered German, English in a
cloned voice; 24, 16 and 24 frames). The clip is a voice VoxCPM2 invented. Then, with `INFERENCE_CPU_EXACT=1`, the deep
test `fish_s2_speaks_as_llama_cpp_does` (381 s, both forms):

| of the largest value | published files | F32 GGUF pair |
|---|---|---|
| the clip's codes, all frames' codes | equal | equal |
| states | 3.8e-6 | 3.9e-6 |
| logits | 4.0e-6 | 4.1e-6 |
| samples | 0.9 to 2.4e-3 | 0.7 to 1.7e-3 |

The samples' difference is llama.cpp's rounding of the decoder's kernels and activations to F16: with the kernels in F16
here too it falls by 20 to 40 %. The F32 pair (19 GB) was deleted afterwards; the deep test compares it only when kept.

## Run 5 - 2026-12-30 09:03

Question: does it speak on CUDA, how fast, and in whose voice?

A server (dev build, bf16, RTX 3090) speaks a sentence in each of eight languages at seed 7, alone and in the clip's
voice, through `/v1/audio/speech`. Whisper large-v3-turbo wrote each down: English, Chinese, Japanese, French, Spanish,
Korean and Russian word for word both ways, German too but for one "Die" said "Dei" in the cloned voice (at BF16 and Q4 as
well). `[whisper]` and two `<|speaker:N|>` turns are followed and not read out; 38 s of a longer text came out whole.

| | s per second of audio | peak MiB |
|---|---|---|
| published files | 0.52 | 11396 alone, 12324 with a clip |
| BF16 pair | 0.54 | 11588 with a clip |
| Q4_K_M text model, BF16 mmproj | 0.40 to 0.50 | 6246 with a clip |
| llama.cpp, BF16 pair | 0.55 (3.55 s for 149 frames, codec 0.23 s) | |
| llama.cpp, Q4_K_M | 0.43 (2.43 s for 135 frames, codec 0.26 s) | |

Later requests of the first server took 0.66 to 0.92 with nothing changed; the longer text, 0.82 there, took 0.54 with the
BF16 pair. Not explained (the card also draws the desktop).

ZONOS3's speaker embedding, cosine to the clip: 0.54 to 0.82 for the cloned sentences (0.75 without the clip's text), 0.02
to 0.30 for the others. Each seed without a clip speaks in another voice.

A slip worth keeping: a CPU `--tests` run replaces `target/debug/inference`, and the next "CUDA" server ran on the CPU: 26
seconds for each second of audio in bf16. Runs now use a copy of the CUDA binary.

## Run 6 - 2026-12-30 09:24

Question: does the tiny test see the codec's windows and the end of the context?

No: its clip was 0.2 s and its longest speech 23 frames, while the windows span 6 s (512 steps of the encoder, 128
frames). The clip is now 10 s, one text speaks until the context is full (155 frames, over two decoded pieces), and
another ends by itself after 24. llama.cpp's codes and samples are still matched. Then the code was broken on purpose:

| break | tiny test |
|---|---|
| repeats looked for among 5 codes, not 4 | fails |
| repetition penalty over 15 codes, not 16 | fails |
| the code that crosses top-p kept | fails |
| rows scaled by the root of 10, not 11 | fails |
| frame window 127, not 128 | fails (19 of 2180 codes of the clip, and the speech) |
| encoder window 511, not 512 | passes: one key in 512 moves no code |
| encoder window 500, or 1024 | fails |
| the GGUF's rows left in llama.cpp's order | fails, the GGUF form alone |

## Run 7 - 2026-12-30 09:39

Question: does the longer tiny speech hold on CUDA too?

No: 1057 of its codes differ, states by 1.3. Every shorter text still matches.

- First try, wrong: feed the fixture's `codes` back in. They are the frames that would begin with the likeliest code, not
  the ones drawn, so everything differed. The drawn frames are the CPU's, which llama.cpp's samples confirm.
- 10:03: following the CPU's frames, CUDA matches at all 155 positions (states 9e-5, logits 2.2e-4, codes equal). By
  itself it leaves at frame 35. Not at the sampled code, which stays the same for a random number 1e-3 away, but at the
  seventh code of the frame, an argmax.
- 10:05: there the CPU has 966 at 5.6490946 and 68 at 5.6489916; CUDA has 68 at 5.648971 and 966 at 5.6489663. A gap of
  1e-4, and CUDA moves each by about that much: rounding, not a fault of long contexts.

The test now holds a GPU's own frames for the first 24 and compares the rest along the CPU's.

10:30: passes on the CPU and on CUDA. The deep test on the published files passes again after the change to its loop (191 s).

## bf16 on the CPU

Not measured: `scripts/bf16_check.sh` needs AVX-512 BF16, which this CPU lacks. The loader does not opt in.

# VoxCPM2, text to speech with voice cloning

`openbmb/VoxCPM2` (2.3B), the first model of the text-to-speech list. Reference: the publisher's `voxcpm` package
(github.com/OpenBMB/VoxCPM at 300e426), read before it was run, in a venv of its own with torch 2.11 and Transformers
5.19. Runs on an i7-10700K (AVX2) and an RTX 3090.

## Run 1 - 2026-12-29 06:25

Question: may we port it, how large is it, can the reference be run, and what do we have already?

```
license   weights Apache-2.0 (model card, not gated, sha 7936080b), code Apache-2.0 (LICENSE)
download  model.safetensors 4.58 GB (bf16), audiovae.pth 377 MB (f32), tokenizer 3.7 MB
claims    30 languages without a language tag, 16 kHz clips in, 48 kHz speech out, ~8 GB of VRAM, RTF ~0.3 on a 4090
```

The card asks that generated speech be labelled as such and forbids impersonation; neither is a license term.

| part | what it is | here already |
|---|---|---|
| `base_lm` | MiniCPM4, 28 layers of 2048, LongRoPE | `DecoderStack` |
| `residual_lm` | the same, 8 layers, no positions | `DecoderStack` with `no_rope_layers` |
| `feat_encoder` | 12 bidirectional layers over the 4 latents of a patch and a token of its own | `DecoderStack` |
| `feat_decoder` | flow over 2 states, the time, the patch before, this patch: 12 bidirectional layers | stack yes, flow new |
| `fsq_layer`, `fusion_concat_proj`, `stop_*` | rounding to a grid of ninths, joining, the end | new, linear layers |
| `audiovae.pth` | causal depthwise Descript codec, a latent of 64 at 25 Hz, scaled by output rate | Snake, weight norm, Mimi's causal convolutions |

There is no speaker encoder: a clip is cloned from its codec latents, read as patches. Without its text they stand
before the text between two tokens; with it the model also continues the clip.

GGUF pairs are published: ggml-org/VoxCPM2-GGUF (llama.cpp's layout: text model BF16 2.95 GB or Q8_0 1.57 GB, and the
rest BF16 2.01 GB) and one in another project's layout. Not built here.

Found while reading the reference:

- It computes the flow's times in the model's dtype, so in bf16 they are rounded. Here they are f64, and the reference
  is compared in f32.
- The audio tokens (101 to 104) are special only in `tokenizer_config.json`. The package's tokenizer turns
  `<|audio_start|>` spelled in a text into token 101; `tokenizer.json` alone does not, and neither does the port.
- `tokenizer.json` keeps a leading space as a piece of its own where its Transformers tokenizer does not; the port trims
  texts first, so both read the same.
- Tokens of several Chinese characters are split into single ones, which drops the word-start mark.

Implication: nothing blocks the port. New code is the flow, the loop and the codec's layout.

## Run 2 - 2026-12-29 06:35

Question: does the reference run in f32, and does a shrunk checkpoint exercise each part?

```
/mnt/data/voxcpm2-venv/bin/python -I scripts/voxcpm2_reference.py --package <checkout>
```

It runs. First try: leaving out the projection of the free velocity changed the drawn patch by only 0.043 of its largest
value at guidance 2, too little to see, so that golden is drawn at guidance 3 (0.17). The other mistakes change 0.056
(states not rounded) to 1.4 (states not passed through the grid at all).

## Run 3 - 2026-12-29 07:13

Question: does each part of the tiny checkpoint match the package on the CPU?

```
scripts/local_ci.sh --lint --tests --filter='test(/^voxcpm2_tiny::/)'      # 2 passed, tolerance 1e-3 of the largest value
```

Yes, at the first try: the prompt's ids, a clip's latents, patches as the language models read them, a drawn patch, the
decoder in three pieces, and six utterances (two of them drawn again, once and twice). Whole utterances agree to the
last sample, so the loop, the end and the clip's context are right.

A side finding: the run then deleted every artifact in this target dir (21 GiB, the kernel libraries among them), the
ones it had just built too. `sweep_target.py` keeps `build/<pkg>/<hash>/out`, the parent of an artifact in the build
dir's newer layout, and compares it with `build/<pkg>/<hash>`, so past its grace of a day nothing there counts as live.

## Run 4 - 2026-12-29 08:01

Question: does the tiny checkpoint match on the RTX 3090, and the published one on the CPU, both in f32?

```
scripts/local_ci.sh --cuda --filter='test(/^(voxcpm2|pocket_tts|omnivoice|qwen3_tts)_tiny::/)'     # 15 of 16 passed
INFERENCE_TEST_VOXCPM2=<checkpoint> <test binary> voxcpm2_speaks --nocapture
```

- The tiny failure was the test's: where the package drew a text again, the golden is the last drawing, and the test
  compared it with the first. Everything else on CUDA is within 1.7e-3 of the largest value.
- Published, CPU: the clip's latents were off by 2.6e-3, the states by 1e-6. The package on CUDA was the cause: its
  encoder differs from itself in f64 by 2.8e-3 there and by 7.8e-6 on the CPU. Goldens drawn on the CPU: ours is off by
  1.3e-5.
- Published, CPU, whole utterances: the Chinese one agrees to 1e-5, the first English one is off by 0.04, and the
  described voice ends a patch later (18 for 17).

Is that a mistake here? The package was run twice on the first English text, the second time with the noise scaled by
1 + 3e-6. Its patches part by 1e-5, 1e-4, ... 9e-3 at the eleventh, and by 0.3 at the twelfth, where one of the 512
numbers of a state was 2e-5 from a rounding edge: the grid turns a tiny difference into a ninth, and the loop feeds it
back. So a whole utterance is no measure on a real checkpoint. The same trial on the described voice parted by at most
6e-5, so that one is not explained by it.

Next: compare each patch after the package's own patches, which leaves no error to build up, on both devices.

## Run 5 - 2026-12-29 08:15

Question: is the speech right to the ear of a recognizer, does it clone, and how fast is it on the 3090?

`inference serve -m <checkpoint>` (dev build, bf16 as picked), each text through `/v1/audio/speech` at seed 7, then
through Qwen3-ASR-1.7B on `/v1/audio/transcriptions`. The clip is the repository's 9 s sample.

| request | audio | RTF | transcript against the text |
|---|---|---|---|
| English, first request | 5.8 s | 0.30 | same (harbor for harbour) |
| Chinese | 6.4 s | 0.28 | same |
| French | 5.3 s | 0.25 | same |
| German | 7.0 s | 0.20 | same |
| Spanish | 5.6 s | 0.17 | same |
| Japanese | 5.3 s | 0.16 | same but for a homophone |
| Korean | 5.0 s | 0.16 | same |
| Russian | 6.1 s | 0.16 | same |
| Hindi | 8.2 s | 0.16 | one word of eleven differs |
| Arabic | 8.3 s | 0.16 | same |
| described voice, English | 5.3 s | 0.16 | same |
| clip | 4.6 s | 0.18 | same |
| clip and its text | 3.0 s | 0.22 | same |
| clip, Chinese text | 2.4 s | 0.20 | same |

Peak memory on the card: 6.1 GB over the desktop's (5.4 GB after loading). The package, uncompiled, on the same card:
RTF 1.6 to 2.0 and 5.7 to 6.2 GB allocated, the machine being busy with builds in both cases.

Voices, by cosine similarity to the clip under WeSpeaker's ResNet34 (unrelated speakers: -0.06 to 0.07): with the clip
0.61, with its text too 0.66, the clip in Chinese 0.39, without a clip 0.04 to 0.28. The package at two seeds: 0.54 and
0.55, with the text 0.58 and 0.65. Cloning works, as well as the package's.

## Run 6 - 2026-12-29 08:29

Question: with the package's own patches fed back, does every patch match?

```
INFERENCE_TEST_VOXCPM2=<checkpoint> <test binary> voxcpm2_speaks --nocapture       # 7 min, both devices, f32
```

Largest difference over all patches of an utterance, as a part of its largest value:

| utterance | patches | CPU states | CPU patches | CPU stops | CUDA states | CUDA patches | CUDA stops |
|---|---|---|---|---|---|---|---|
| English | 20 | 1.1e-6 | 5.8e-5 | 1.9e-6 | 2.7e-4 | 0.58 | 4.7e-3 |
| Chinese | 20 | 1.3e-6 | 6.7e-6 | 2.0e-6 | 3.0e-4 | 2.7e-2 | 2.8e-3 |
| described voice | 17 | 1.6e-6 | 2.0e-5 | 1.0e-6 | 1.7e-4 | 7.7e-3 | 1.3e-3 |
| clip | 19 | 2.8e-6 | 1.3e-5 | 7.2e-7 | 1.2e-3 | 1.7e-2 | 1.1e-3 |
| clip and its text | 15 | 2.0e-6 | 1.3e-5 | 4.6e-7 | 5.9e-3 | 1.2e-2 | 7.9e-4 |

On the CPU all 91 match. On CUDA the attention rounds f32 operands to f16 (1e-3), known and shared by every model
here. Is 0.58 explained by that? The package was run with its own patches fed back and noise of 3e-4 of the largest
value added to the states before the grid: its patches move by 7e-4 to 5e-2, and the seventh by 0.4. The tiny
checkpoint the same way: at 2e-3 a number crosses an edge now and then and moves the next patch by 3e-2, which is what
CUDA shows there. So on CUDA both tests hold the first patch, before anything has been fed back.

The described voice's extra patch in Run 4 was the test's mistake: it put the description before the text twice. The
tiny checkpoint had not shown that, because its codec said nearly the same whatever it was given (0.02 of the largest
sample between two noises). The codec's weights are now drawn larger and its biases smaller, and that difference is
0.72; the script fails when it falls under 0.05.

## Run 7 - 2026-12-29 08:45

Question: do the tests see mistakes in the port, and which published utterances match when it speaks on its own?

Breaks, one at a time in a scratch build, each failing the tiny test on the CPU: states not rounded (patches off by
0.043), the caches not cut before a second drawing (another length), no clip before the decoder's speech (speech off by
0.31), the clip's silence on the other side (latents off by 1.5).

Published, CPU, no patches fed back: Chinese 1.0e-5, described voice 1.7e-5, clip 2.1e-4, clip with its text 0.11 (the
same length); English was 0.04 in Run 4. The last two part somewhere on a rounding edge, as the package does from
itself; the clip with its text was not traced to its patch.

## Run 8 - 2026-12-29 08:56

Question: how does it do on the CPU?

The dev-build server with `--cpu` (f32 as picked, f16 K/V), i7-10700K, other builds running: 6.6 s of English in 70 s
(RTF 10.7), 4.6 s from the clip in 72 s (15.5), peak resident memory 14.5 GB. Whisper large-v3-turbo hears both texts as
written. Not a clean timing: the dev build's checks and the other builds both slow it.

bf16 was not tried: `scripts/bf16_check.sh` needs AVX-512 BF16, which this CPU lacks, so the model stays f32.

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

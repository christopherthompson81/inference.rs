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

# ZONOS3-Mini, text to speech with voice cloning

`Zyphra/ZONOS3-Mini` (0.9B) with its codec, `Zyphra/ZAC-1`, the second model of the text-to-speech list. Reference:
Hugging Face Transformers' `zonos3_mini` and `zac` (at 2b00dfa1), read before they were run, in a venv of their own with
torch 2.11 and torchaudio. Runs on an i7-10700K (AVX2) and an RTX 3090.

## Run 1 - 2026-12-29 09:09

Question: may we port it, how large is it, and what do we have already?

```
license   weights and codec Apache-2.0 (model cards, not gated, sha 8843977b and 3acf2d66); the publisher's code MIT
          (github.com/Zyphra/ZONOS3-Mini at 9d9dfaae), Transformers' own implementation Apache-2.0
download  model 1.82 GB (bf16), codec 5.33 GB (f32), 27 voices of 10 KB
claims    43 languages, 44.1 kHz, up to ten minutes at once
```

Only Transformers' implementation was read. Of the publisher's repo: README, NOTICE, license and `.gitmodules`.

| part | what it is | here already |
|---|---|---|
| mixers | 11 layers: 9 gated DeltaNet, 2 attention with a gate and a temperature for each head | `gdn::GatedDeltaNet`, `Sdpa` |
| feed-forward | one dense, ten of 64 experts (2 a token) in a space of 256 | `MoEExperts`, router new |
| residuals | none: each sublayer reads a softmax-weighed mix of all outputs before it | new |
| tokens | 10 codebooks of 4096, each a frame later than the one before, 15 frames a second | new |
| speaker encoder | 2-D residual convolutions, a small transformer after each few (45 MB) | parts of ECAPA |
| codec, decoder | 10 codebooks, 5 stages of causal transformers, spectra at two FFT sizes (575 MB) | Mimi's transformer, Kokoro's iSTFT |
| codec, encoder | 80 transformer layers, and 16 of Wav2Vec2-BERT for the first codebook (4.75 GB) | Mimi's transformer, the rest new |

A voice is one token of the speaker encoder's embedding, or the clip's own codes before the text. The published voices
hold both. Feasible: most is a new arrangement of what is here. Published GGUFs exist (ggml-org's, BF16 and Q8_0); not
looked into.

## Run 2 - 2026-12-29 09:20

Question: does the reference run, and does it clone?

It does. A git install of Transformers failed on the clone, the archive of the same commit installed. On the CPU in f32,
the machine busy: 5 s of speech in about 6 s, 30 s to encode a 9 s clip. Whisper large-v3-turbo hears all five as
written. The reference's text normalisation was off; the sentence has nothing to normalise.

## Run 3 - 2026-12-29 09:24

Question: which of the two ways of giving a voice is the better default?

The reference, six clips (five published voices' own clips and a speech sample of the repo), two sentences each, one seed
a sentence. Cosine similarity to the clip under WeSpeaker's ResNet34:

| prompt | mean of 12 | lowest clip | needs |
|---|---|---|---|
| embedding | 0.789 | 0.631 | 45 MB |
| codes | 0.750 | 0.491 | 4.75 GB |
| codes, guidance 1.5 (the model card's example) | 0.771 | 0.562 | 4.75 GB, two passes a frame |

Five of the clips are of voices the publisher ships, which the model may have been tuned on; the sixth is not one of
them. The embedding is level or ahead and a hundredth of the size, so it is the default. The codes stay as an option.

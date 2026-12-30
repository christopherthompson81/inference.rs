# Speech models from llama.cpp's GGUF pairs

llama.cpp's converters rename, fold, join and permute a speech model's tensors. `gguf_layout.rs` describes each layout as
a table that gives the published tensors back; each run below checks one against the original model.

## Run 1 - 2026-12-30 16:53 (Chatterbox: do the files hold the published tensors?)

Question: which published tensors do `ggml-org/chatterbox-GGUF` and `chatterbox-turbo-GGUF` hold, and what was done to
them? Command: a script that reads the originals' safetensors headers and single tensors by HTTP byte range (14 MB of
headers and small files, against 6.2 GB of weights).

- Every name and shape of the flow, vocoder, speech tokenizer, speaker encoder and voice encoder is the published one.
  Missing: `num_batches_tracked`, and in Turbo the speech tokenizer's window and mel filters.
- 21 sampled tensors of each mmproj match to F16 rounding (relative error 2e-4), the vocoder's folded weight norm too.
- Multilingual T3: q and k match once their rows are un-permuted (1.7e-3, BF16 rounding; 1.39 as stored). The joined
  embedding is the text's rows, then the speech's. The text rows of 142 capital letters differ (the converter puts the
  lowercase rows there); our text step lowercases first, so they are never read.
- Turbo T3: matrices are the published ones transposed (6e-3, Q8_0 rounding).

Implication: names and values are settled without downloading the originals.

## Run 2 - 2026-12-30 16:53 (Kokoro: the same speech as the original?)

Question: does `ggml-org/Kokoro-82M-GGUF` (text model F32, mmproj F16) speak as `hexgrad/Kokoro-82M`? Command: both
served on the CPU, four requests (three voices, one at speed 1.3, one by phonemes), seed 7.

- Same length for all four (so the same durations); correlation 0.996 to 0.999, relative error 5 to 9%.
- Is that F16 rounding? All 422 mmproj tensors match the original's to at most 2.2e-4, and none is missing. With the
  original rounded to F16 in the same tensors: correlation 0.99997 to 0.99999, relative error 0.5 to 0.8%.

Implication: the layout is right; the first difference is the file's F16 rounding.

## Run 3 - 2026-12-30 17:12 (Chatterbox and Turbo: do the real pairs speak?)

Question: do the converted token tables, heads, rebuilt tokenizer and ready-made voice give speech? Command: `serve` on
each pair, a sentence per language, transcribed by Whisper small.

| Files | Device | Voice | Heard |
|---|---|---|---|
| multilingual BF16 | 5080 | built in | en, fr, de, zh; one word off in fr and in de |
| multilingual Q8_0 | 5080 | clip | en, de, zh; two words off in fr |
| multilingual Q8_0 | 3090 | built in | en, fr, de, zh exactly |
| multilingual Q8_0 | CPU | clip | en |
| Turbo BF16, Q8_0 | 5080 | built in | en, exactly |
| Turbo BF16 | 5080 | clip | en, exactly |

About 0.6 s for 3 s of speech on either GPU, 15 s on the CPU. Kokoro on the 3090 is as far from the original as on the CPU
(correlation 0.996 to 0.999). Not run on Vulkan with the real files. The authors' own Chatterbox was not run beside these:
its weights were not downloaded, so the evidence is Run 1's tensors, the tiny pairs (the same bytes as their checkpoints)
and this.

The multilingual pair was converted with an older tokenizer file of the authors'. After our text step (lowercase, NFKD)
only three characters differ, the signs of the rupee and the euro and the flat: they are put back at their published ids.
With that, twelve texts in as many languages give the same ids as the published tokenizers, Turbo's too.

Dead ends: the speech tables were first cut at a fixed 8,194 or 6,563 rows, which the tiny models do not have; the file's own
vocabulary says where the speech begins. Kokoro's tiny pair is off by 2 of 32,767 at most: the converter adds the token type
into the positions, so the three embeddings add in another order.

## Run 4 - 2026-12-30 17:18 (Cohere Transcribe 2: does the shared type read the published files?)

Question: the shared type refuses a tensor that no rule reads, where the old loader left it out. Does a published file have
any? Command: the first 12 MB of six files of `ggml-org` and `handy-computer`, their tensors' names against the rules.

- llama.cpp's four files: every tensor is read.
- transcribe.cpp's two: `frontend.mel_filterbank` and `frontend.window` were not, so both would have been refused. The fixture
  has neither. They are set aside now, with a test.

Implication: a fixture does not show what a real file has beside the weights; check a published header for each layout.

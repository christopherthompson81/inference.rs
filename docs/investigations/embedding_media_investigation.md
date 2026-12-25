# Images and audio in embeddings (EmbeddingGemma 2)

EmbeddingGemma 2 has Gemma 4's vision and audio towers, which an embeddings request could not reach. Questions: what does
the published processor do with an item that mixes texts, images and clips, and do our embeddings of such items match
Transformers' ones? Times are when a run ended; Runs 1 to 3 were written up from their logs.

## Run 1 - 2026-12-24 21:26

Question: how does the published processor prepare an image, and does its backend matter?

Command: a throwaway script over `EmbeddingGemma2Processor` 5.19 with four random images, on the torchvision backend and
on the Pillow one; one more image whose pixels are red and fully transparent.

Finding:

- The backends differ by up to 2 of 255 levels, on 0.5 to 0.7% of the values.
- Both drop the alpha channel: the transparent red stays (200, 0, 0). Our Gemma 4 chat path lays such an image over white.
- The chat template joins an item's parts with nothing between them. bos and eos go around the whole item, not each part.

Implies: the reference uses the Pillow backend, and our processor for this model drops alpha instead of blending it.

## Run 2 - 2026-12-24 21:32

Question: can one tiny checkpoint with the published names hold every kind of item, as safetensors and as a GGUF pair?

Command: `scripts/embedding_gemma2_reference.py tiny <llama.cpp> <chat template>`

Finding: llama.cpp's projector conversion first stopped on `KeyError: 'image_mean'`; it reads the mean and deviation from
`preprocessor_config.json`, so the script writes them there. Then ten items: three texts, one image (three of them, two
of equal length so that they share a batch), two images with text between, one clip, two clips after a text, and an image,
a text and a clip.

## Run 3 - 2026-12-24 21:48

Question: do the towers, reached through the engine, give the reference's embeddings?

Command: `embedding_gemma2_tiny`, on the CPU and on CUDA. Largest difference of any component:

| | CPU | CUDA |
|---|---|---|
| texts | 3.8e-7 | 2.2e-4 |
| images, one or two | 1.6e-6 | 6.8e-4 |
| clips | 3.1e-6 | 7.9e-5 |
| image, text and clip | 1.0e-6 | 2.0e-4 |
| four copies of every item at once | 3.1e-6 | 6.8e-4 |

The GGUF pair gives the same. CUDA is looser because its attention takes the states as f16, as before this change.

Then the code was broken on purpose, on the CPU. Every break shows:

| Break | Worst difference | Where |
|---|---|---|
| alpha blended over white | 5.3e-1 | the image with alpha, alone and mixed |
| bilinear resize instead of Pillow's bicubic | 8.9e-2 | every item with an image |
| features one token late | 1.6e-1 | every item with media |
| the first row's media for the whole batch | 4.8e-1 | only the items sent together |
| the clip's padding mask ignored | 1.6e-2 | only the items with the longer clip |
| no bos and eos | 9.5e-2 | every item with media |

Implies: the items see each part of the path, and the batched run is needed.

## Run 4 - 2026-12-24 21:57

Question: do the published weights agree, with larger media too?

Command: `scripts/embedding_gemma2_reference.py published <checkpoint>`, then `embedding_gemma2_tiny::published*` with
`INFERENCE_TEST_EMBEDDING_GEMMA2` and `INFERENCE_TEST_EMBEDDING_GEMMA2_GGUF` set. F32 on the CPU, against Transformers in
F32 on the CPU. The media are generated patterns; the added items hold an image of 1900x1100 and a clip of 37 seconds.

| Item | Tokens | safetensors | GGUF pair (BF16) |
|---|---|---|---|
| three texts | 3 to 20 | 1.4e-7 | 1.4e-7 |
| one image (three of them) | 264 to 270 | 2.1e-7 | 2.1e-7 |
| two images with text between | 541 | 1.6e-7 | 1.6e-7 |
| one clip | 15 | 2.5e-7 | 2.5e-7 |
| text and two clips | 43 | 9.8e-7 | 1.0e-6 |
| image, text and clip | 298 | 3.0e-7 | 2.9e-7 |
| large image | 256 | 1.9e-7 | 1.9e-7 |
| long clip, text and large image | 1010 | 9.6e-6 | 9.3e-6 |

Both tests were stopped by hand during their last step, 48 items at once, which took minutes on the CPU. It now sends each
item once.

Implies: the towers, the resize, the mel features and the cut at 30 seconds all agree. No further work on the model.

## Run 5 - 2026-12-24 22:08

Question: the same on CUDA, and with the twelve items sent together?

Command: as Run 4, built with `cuda`, F32.

Finding: safetensors and the GGUF pair both pass. Together on the CPU 9.3e-6, the same as alone. On CUDA 2.4e-4 at worst,
alone or together: an image 2.4e-4, a clip 1.9e-5, a text 3.2e-5. On the CPU a test takes about 7 minutes for its 24
items with two of them side by side, in a build with debug assertions.

## Run 6 - 2026-12-24 22:25

Question: does `/v1/embeddings` give the same numbers for the JSON forms, and does it refuse what is not a list of items?

Command: `embeddings_route` in inference-server-core, over the ten golden items in one request (images as data URLs, clips
as `input_audio`), on the CPU.

Finding: each item is within 2e-5 of Transformers, and the usage is the sum of its token counts. A string, a list of
strings and an item of one text part agree. Every refusal is a 400 with the item's index or the model's name. Broken on
purpose, each of these fails a test: parts read in reverse, the index left out, a bare part let through, no check that the
model has the encoder.

The C ABI needed nothing: `inference_embeddings` parses the same JSON. It has no attachments beside the request and no
fetcher, so its media are data URLs.

## Run 7 - 2026-12-24 22:49

Question: did text embedding get slower?

Command: a throwaway test over the published safetensors, default dtype, CUDA: the test binary of the commit before this
work and of the finished request path, run by turns, 30 requests of 64 texts and 30 of one text a run.

| Pair | 64 texts, before / after, median ms | One text, before / after, median ms |
|---|---|---|
| 1 | 109.5 / 109.5 | 6.64 / 6.48 |
| 2 | 111.5 / 111.8 | 6.75 / 7.09 |
| 3 | 112.4 / 112.1 | 7.33 / 7.16 |
| 4 | 111.4 / 113.2 | 7.24 / 7.31 |
| 5 | 111.9 / 118.0 | 7.07 / 6.85 |
| 6 | 124.7 / 127.4 | 6.69 / 6.84 |

The fastest request of a run is 108.4 to 111.5 ms before and 108.7 to 112.3 ms after.

Implies: no change that shows above the spread between runs. The towers do take memory a text-only user does not need:
the safetensors file is 1.49 GB and the GGUF of the text model alone 0.56 GB. Leaving the projector out of a GGUF load
avoids it.

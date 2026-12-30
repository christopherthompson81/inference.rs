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

## Run 8 - 2026-12-25 07:23

Question: do images and audio embed on Vulkan as on the CPU, and does any of it run on the host?

Command: `embedding_gemma2_tiny::items_embed_as_the_reference_on_vulkan` (new, both formats in F32 against Transformers) and
the new case `embedding_gemma2_media` of the embedding op matrix, on an RTX 3090, on the CPU, and on CUDA.

| Largest difference | F32 | BF16 | F16 |
|---|---|---|---|
| Vulkan, from Transformers | 8.6e-4 | not run | not run |
| CUDA, from Transformers | 6.8e-4 | not run | not run |
| Vulkan, matrix, from the CPU in F32 | 2.6e-3 | 5.9e-2 | 4.8e-3 |
| CUDA, matrix | 1.7e-3 | 6.4e-2 | 2.6e-3 |
| CPU, matrix | 0 | 6.2e-2 | 3.2e-3 |

Finding: the embeddings are right, alone and together. In every dtype one op ran on the host, `cpu:mul`: the audio tower's
attention multiplies two byte masks, and Vulkan multiplies no bytes. Gemma 4's and Gemma 3n's audio towers share that code.

Implies: multiply the masks in F32.

## Run 9 - 2026-12-25 07:25

Question: does the F32 mask keep everything on the GPU, with the same numbers?

Command: as Run 8, then the Gemma tests of audio attention and `embedding_gemma2_tiny` on the CPU, CUDA and Vulkan.

Finding: `cpu:mul` is gone and the matrix differences are the same. What is left are the kernels that convert BF16 and F16,
which every other embedding model lists too; they are in `vulkan-nvidia-embeddings.gaps`. The pinned attention over a padded
clip did not move.

Implies: nothing open on NVIDIA. No AMD device was at hand, so `vulkan-amd-embeddings.gaps` has no entries for the case and
its matrix test will ask for them there (`INFERENCE_OP_MATRIX_UPDATE=1`).

## Run 10 - 2026-12-30 05:22

Question: do the published EmbeddingGemma 2 weights rank texts, pictures and clips sensibly, through `/v1/embeddings` and
the web UI's Search tab? So far both were only tried on the tiny random model.

Command: `inference serve -m <checkpoint>` on an RTX 5080 (BF16, the default there), a script that ranks through the
route, and the tab in a headless browser that records what it posts. Invented inputs: 16 texts with 18 queries (two in
other languages); 5 drawn pictures (house, bar chart, traffic light, chessboard, shop sign); 5 clips (two synthetic
voices, a siren, ticks, a plucked tune); 10 media queries.

| Query first finds its own item | With the prompts | Without |
|---|---|---|
| Texts | 16 of 18, worst rank 4 | 16 of 18, worst rank 4 |
| Pictures | 5 of 5, by 0.13 or more | 5 of 5 |
| Clips | 4 of 5, worst rank 2 | 4 of 5 |
| Media queries, all 26 items in one list | 8 of 10, worst rank 4 | not run |
| Text queries, all 26 items in one list | 16 of 18 | not run |

Finding: it loads, vectors have 768 dimensions and length 1. The clip missed is the ticking (0.631, behind the plucked tune at
0.646). In the tab "How do I get my money back?" puts the return label (0.742) before the refund (0.703).
The tab chose the model's own search prompts by itself and posted `task: search result | query: ...` and
`title: none | text: ...`, as the README writes them; a picture or clip alone went without a prompt.

A bug in the tab: it said "From the model's own files: BitextMining, Document". The checkpoint lists 20 names for 8
prompts, and the tab showed the first name with the same text, so picking one name could also show another.

Dead end: the CPU server never started (`--cpu` goes after `serve`), so there was no parity in this run.

Implies: find out whether the misses are the model's or ours.

## Run 11 - 2026-12-30 05:25

Question: are the vectors the reference's?

Command: `scripts/embedding_gemma2_parity.py` (new) with Run 10's pictures and clips, against Transformers 5.19 in F32 on
the CPU. 31 items, each alone and then all in one request.

| Server | Typical | Worst |
|---|---|---|
| CPU, `INFERENCE_CPU_EXACT=1`, F32 | 1e-7 to 4e-7 | 6.1e-5 (the siren) |
| CUDA, BF16 | 1e-3 | 2.1e-3 (the ticks) |

Finding: the same, with the same token counts. Three items are above 1e-6 on the CPU: the siren, the plucked tune (3.4e-5) and
the script's item with a clip past 30 s (1.1e-5). All three hold tones, but so do two clips below 1e-6;
the cause was not looked for.

Implies: the misses of Run 10 are the model's own.

## Run 12 - 2026-12-30 05:58

Question: does the tab name the prompts right now that names with the same text are one choice, do all its EmbeddingGemma
formats match the README, and does CUDA in F32 come closer? Also how a caption joins its picture, and long texts.

Command: the tab in the browser as in Run 10, loading the model from the tab's own list too; the parity script with a
1,268-token text added, past the sliding window; a script for the captions and limits.

Finding:

- The tab shows `Retrieval-query (also query, BitextMining, Reranking, Retrieval, SearchQuery)` and `Document (also ...)`:
  8 choices in place of 20. Its seven EmbeddingGemma formats are the README's, character for character.
- Parity: CPU worst 6.1e-5 as before, the long text 1.9e-7. CUDA in F32 2.1e-4, so Run 11's 2.1e-3 was BF16.
- A text of 9,003 tokens is refused with the limit named, and cut to 8,192 with `truncate_sequence`.
- A caption goes straight before its picture. With a space between, as in the README's example, the vector has cosine
  0.977 to 0.984 to that one for two pictures and 0.9997 for a clip.
- `dimensions: 256` is refused, though the README offers 512, 256 and 128.

Implies: the tab's items always say `title: none`; a real title has to be written into the item prompt, for all items.
Per-item titles and shorter vectors are features to decide on, not faults.

## Run 13 - 2026-12-30 06:24

Question: with a title field for each item in the tab, is the posted text exact, and does a title move the vector as in the
reference? And should a caption join its picture with a space?

Command: the tab in the browser on the published weights (CPU, `INFERENCE_CPU_EXACT=1`, F32), comparing every posted text;
then the vectors it downloads against Transformers. Again at 06:26, with two expected lists of the check corrected: they
missed that the tab reuses the vector of a picture it already sent.

| Item | Posted |
|---|---|
| Titled | `title: {title} \| text: ...` |
| Untitled, or a title of spaces | `title: none \| text: ...` |
| Title `Returns \| text: and $& refunds` | as typed, nothing escaped (the README names no escape) |
| Caption with a picture | `title: none \| text: {caption}`, then the picture |
| The same items with the Nomic, BGE and Gemma similarity prompts | prefix and text as before, no titles |

Finding: all exact. The titled vector is within 2.5e-7 of the reference, the untitled one within 1.3e-7; their cosine is
0.8769 in both. A search saved before titles opens and runs as it did; a new one keeps them.

The space before a picture is an accident of one example. The README's rule is only that the placeholder marks the position,
and the checkpoint's chat template, which writes mixed items, puts nothing between a text and the next part.

Implies: titles stay, captions stay as they are.

## Run 14 - 2026-12-30 06:55

Question: are the shorter vectors of `dimensions` the reference's on the published weights, and are real files recognized?

Command: `scripts/embedding_gemma2_parity.py` with its own items (CPU, `INFERENCE_CPU_EXACT=1`, F32), the reference cut and
normalized by torch; then a few requests to a Q8_0 GGUF of Qwen3-Embedding-0.6B given by its file in a plain directory.

| EmbeddingGemma 2 | Worst difference |
|---|---|
| 512 | 1.2e-5 |
| 256 | 1.5e-5 |
| 128 | 1.8e-5 |

Finding: as the reference. Shorter vectors are off by a little more, since scaling to length 1 enlarges what is left. 300 is
refused with "128, 256, 512, 768". The checkpoint was known from its cache path, the GGUF from its name: 32, 100 and 1024 give vectors of length 1, 31 and 1025 are refused with "32 to 1024".

A mistake on the way: the width was first taken from the hidden size, and every cut on EmbeddingGemma 2 failed, because its
vectors (768) are wider than its layers (512). The tiny fixture has that shape and its test caught it.

Implies: nothing open for this model. No weights of a model from the table that leaves its vectors unscaled were at hand, so
nomic-embed-text-v1.5's layer norm before the cut is tested on its arithmetic only.

## Run 15 - 2026-12-30 07:37

Question: does the Search tab ask for the size it says, and is the order it shows the one of vectors cut by hand?

Command: `inference serve --cpu` (F32, `INFERENCE_CPU_EXACT=1`) with EmbeddingGemma 2, then with the same files under a name
that says nothing, then with the Q8_0 GGUF of Qwen3-Embedding-0.6B; Chromium on the Search tab, reading what it posts. The
check asks for the full vectors itself, cuts them and compares order and scores, over 12 sentences and a query. Again at
07:41 with the check and the page corrected, and at 07:44 for the GGUF with a reranker.

| Model | `embedding.dimensions` | Sizes checked |
|---|---|---|
| EmbeddingGemma 2 | `{"type": "list", "sizes": [128, 256, 512, 768]}` | 768, 256, 128 |
| The same, renamed | absent | no size control, no `dimensions` sent |
| Qwen3-Embedding-0.6B | `{"type": "range", "min": 32, "max": 1024}` | 1024, 100, 32 |

Finding: every order as cut by hand, scores within the four decimals shown. At the full size the requests have no
`dimensions`. At a shorter one the same inputs go again with it, and the full vectors already made are reused.

Two faults on the way. The first check compared too few items, since the tab does not send texts again that an earlier search
embedded. The history cut the size off behind a long model path, so the size now goes before the model.

Sentences that move, on this one query: 9 of 12 at 128 and 2 at 256 for EmbeddingGemma 2, all 12 at 32 and 8 at 100 for Qwen3.
One query says nothing about quality.

Implies: nothing open.

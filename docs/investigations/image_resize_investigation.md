# Resizing images as Pillow does

Whether every image processor resizes as its published one, and what it costs. The published ones use Pillow, or
Torchvision's antialiased resize of 8-bit tensors, which is within two levels of Pillow's.

## Run 1 - 2026-12-24 20:41

`tmp_resize_speed`, a release example deleted since: a photo-sized 4000 x 3000 RGB image to 1000 x 750, the median of 15,
on 16 threads with other builds running. Old: `fast_image_resize` behind `resize_exact`. New: the loops of `pil.rs` with
i32 sums, rows in parallel.

| filter | old, 16 threads | new, 16 threads | old, 1 thread | new, 1 thread | Pillow 10.2 |
|---|---|---|---|---|---|
| bilinear | 7.0 ms | 4.5 ms | 11.3 ms | 35.5 ms | 48 ms |
| bicubic | 8.6 ms | 7.3 ms | 10.1 ms | 43.6 ms | 76 ms |
| Lanczos | 12.4 ms | 10.8 ms | 13.7 ms | 60.2 ms | 102 ms |

The `image` crate takes 123 ms for bicubic. The new path is faster on the pool, 3 to 4 times slower on one thread. One
implementation is enough: `resize.rs` and the `fast_image_resize` dependency go.

## Run 2 - 2026-12-24 21:01

`scripts/image_processors_reference.py` writes the pixel values of 14 published processors for a 1250 x 730 and a
301 x 347 picture, both resized; `image_processor_tests` of inference-core compares ours. Pillow-backed ones have to
agree to 2e-4, BF16 and Torchvision ones to their rounding. First on the code before the change (largest difference among
40 samples, in normalized units; one level of 255 is 0.004 to 0.015):

| processor | 1250 x 730 | 301 x 347 | cause |
|---|---|---|---|
| Gemma 3, 3n, Idefics 2, Mllama | 0.008 | 0.008 | one level of rounding in `fast_image_resize` |
| Gemma 4 | 0.004 | 0.024 | the same, up to 6 levels |
| Mistral 3 | - | 0.015 | the same |
| PaddleOCR-VL | 0.008 | 0.031 | the same |
| Idefics 3 | 0.024 | 0.118 | the same, and f32 aspect ratios rounded where Python truncates |
| LLaVA 1.5 | 0.016 | 0.088 | the same, and `ceil` where Python truncates |
| LLaVA-NeXT | 1.20 | 0.10 | the picture pasted a pixel off: the offset rounded up |
| Llama 4 | 0.81 | 0.59 | nearest instead of bilinear |
| Phi-3-V | 3.72 | 3.72 | nearest, and the picture pasted at the top of its white padding, not in the middle |
| Phi-4-MM | 0.64 | 0.56 | nearest, and the global view nearest instead of plain bicubic |

LFM2-VL was within Torchvision's rounding. After the change all 28 pass.

A 101 x 167 picture still differed for LLaVA-NeXT: two resolutions tie, and the published processor reads
`image_grid_pinpoints` as (height, width) where ours reads (width, height), so each takes another. Not a resize; left as
is, and the picture replaced.

`smart_resize` now follows Transformers 5.19: sides below one factor are enlarged to it, and shrinking stops at one
factor.

## Run 3 - 2026-12-24 21:10

`cargo nextest run --profile cuda -p inference -p inference-core --features cuda` over the vision modules of the
integration tests (Gemma 3, LLaVA, Granite 4 Vision, PaddleOCR-VL, the small VLMs, Qwen-VL, Muse-Glimmer, the model
matrix and others): 153 pass, and no recorded value moved. Those pins
do not see the change (which of their images are resized at all was not checked one by one), so the pixel test of run 2 is
what holds it. With the changes undone by hand
that test, DeepSeek V4's padding, MiniCPM-o's and LFM2-VL's sides and `smart_resize` fail.

## Run 4 - 2026-12-24 22:36

Question: do the four faults seen while the resize was replaced exist against Transformers 5.19, and are they gone?

Command: `scripts/image_processors_reference.py`, now with four pictures (1250 x 730, 301 x 347, 101 x 167, 1380 x 1400)
for each processor, and one with an alpha gradient (640 x 410) for Idefics 2, LLaVA 1.5, LLaVA-NeXT and Mllama. Then
`image_processor_tests` on the old code and on the new.

Finding, on the old code:

| processor | what fails | by |
|---|---|---|
| LLaVA-NeXT | 101 x 167: `image_grid_pinpoints` read as (width, height), so a tie takes another tiling | 3.18 |
| LLaVA-NeXT | alpha: blended onto black, where the published processor drops it | 3.12 |
| LLaVA 1.5 | every picture: padded to a square, where the published one resizes and crops the center | 1.90 to 3.46 |
| Mllama, Idefics 2 | alpha: dropped, where the published ones composite on white | 2.0 |
| Llama 4 | 1380 x 1400: 12 tiles, as no canvas had 16; the published one takes 4 x 4 | 13 images for 17 |

- LLaVA: the `preprocessor_config.json` of llava-1.5-7b, 13b, BakLLaVA, ViP-LLaVA and the Llama 3, Phi 3 and Gemma 2
  builds all say `do_center_crop: true` and none names `do_pad`, so none asks for the padding. A config with `do_pad: true`
  still gets it (case `llava_padded`).
- Pillow's `alpha_composite` over white is the nearest rounding for all 65,536 pairs of a value and an alpha, so the
  function SenseNova-U1 had is enough for all three (`inference_vision::over_white`).
- After the change every picture of every processor passes. The first two pictures' values did not move for any other
  processor.

Implication: the tiny VLM tests and their recorded values do not see any of this; the pixel test does.
Checks: 69 image processing unit tests and the 38 tests of the tiny LLaVA, Granite 4 Vision and small VLM checkpoints pass on
the CPU; those 38 and the pixel test pass on CUDA.

## Run 5 - 2026-12-24 23:21

Question: what do Gemma's published processors make of transparent images? Ours blended them over white for Gemma 4.

Command: Transformers 5.19 with Gemma 4's published config, on an RGBA picture, a grey one with alpha, and palette pictures
with a transparent entry and with an alpha for each; then `images_lose_their_alpha_and_keep_their_colors`.

Finding: the alpha is dropped and the colors under it stay, palettes included: the published pixels equal those of the
opaque picture exactly, and miss the blended one by up to 1.0 of a range of 1. Gemma 3 and 3n drop it too, in the image
loading of the chat path (their configs leave `do_convert_rgb` unset), and ours already did.

Change: Gemma 4 keeps the colors. The test failed before, for both of its patch layouts.

## Run 6 - 2026-12-25 00:24

Question: does unpadding in f32 give LLaVA-NeXT another number of image tokens than Transformers for any size, and what
does a llava-interleave checkpoint do?

Command: a script over every size up to 2000 x 2000 for the five published grids, with `_get_unpadded_features` of
Transformers 5.19 as the reference; `unpadding_matches_transformers`; `llava_interleave_is_refused_by_name`.

Finding:

- 68 to 127 of the 4 million sizes of a grid differ, always by two rows or columns: 656 x 205, 592 x 333 (tiles 2 x 2),
  333 x 296 (tiles 3 x 1). f64 without the reference's rounding to 7 places still misses 32 to 67. The scaled edge is a
  whole number there and falls just short of it. Placeholder and features agreed with each other, so nothing failed: the
  model was shown an image without its outer rows.
- Granite 4 Vision had the right function already; LLaVA uses it now, and both copies of its own are gone.
- The three published interleave checkpoints put a SigLIP tower before Qwen2, and their text config has no `rms_norm_eps`.
  Making the processor panicked on that, before `shortest_edge` was ever read. A CLIP checkpoint whose processor config
  gives `size` as height and width did panic there, at its first image.
- Supporting them needs a SigLIP tower and a Qwen2 decoder in this model, their sizing and their weights' names. Not small,
  so not done: the load now says that `siglip_vision_model` is not supported, and a size without a shortest edge is an error.

Implication: LLaVA-NeXT's answers change for those sizes alone.

## Run 7 - 2026-12-25 01:08

Question: what does Transformers 5.19 do with `max_soft_tokens` in Gemma 4's published processor config, and do we?

Command: a script that loads `Gemma4ImageProcessor` and `Gemma4VideoProcessor` from E2B's `processor_config.json`, as
published and changed, and gives them a 3000 x 2000 image; then `a_processor_configs_soft_tokens_go_before_the_models`.

Finding: a fault. Transformers reads the processor config alone, and never the model config's value; we read the model
config alone.

| processor config | image budget | tokens made | a video frame's budget |
|---|---|---|---|
| published (280, 70) | 280 | 260 | 70 |
| 1120, 140 | 1120 | 1080 | 140 |
| no image value, 140 | 280 | 260 | 140 |
| a `preprocessor_config.json` with 1120 beside a nested 560 | 560 | 532 | 70 |
| 300 | refused: one of 70, 140, 280, 560, 1120 | | |

- A frame's budget was read from a key no published file has (`video_max_soft_tokens`), so it was always 70.
- Published E2B, E4B, 12B, 26B, 31B and DiffusionGemma name 280 and 70 in both places: nothing moves for them.

Change: the processor config's values go first, for Gemma 4 and DiffusionGemma, and the ones Transformers refuses fail the
load. The loader's longest image comes from the same function. Without the key the model config's value stays, where
Transformers takes 280. The tuner read image settings from `preprocessor_config.json` only, which these models do not have; it
falls back to `processor_config.json` as the load does.

Not covered: the activation estimate of the device map still sizes the vision tower by the model config's value, and
EmbeddingGemma 2 takes its budget from the model config (published: 280 in both).

## Run 8 - 2026-12-25 01:17

Question: which models crash on a config their input processor cannot parse, as llava-interleave did in Run 6?

Command: `a_config_no_processor_can_read_is_an_error_that_names_the_model`: every multimodal model's processor is made from
`{}` and from a config whose text, vision and audio parts are numbers.

Finding: all that parse the config, more than 45 of them (55 places that panicked), and by missing settings Idefics 2,
Mistral 3 and Phi-4 multimodal.

Change: the factories return an error, and the one place that picks a model's factory adds the model's name. The LLaVA
loaders no longer parse the config early for this; `llava_interleave_is_refused_by_name` still passes. Making one factory
panic again, or leaving the name out, fails the test. Tiny LLaVA, Gemma 3 and MERaLiON-2 pass on the CPU.

## Run 9 - 2026-12-25 01:43

Question: when `processor_config.json` and `preprocessor_config.json` set the same key, which one counts, and for which models
does it matter?

Command: `get_image_processor_dict` and `get_feature_extractor_dict` of Transformers 5.19, read; a script that compares both files
of the 125 multimodal and audio checkpoints in the supported models list;
`a_processor_configs_sections_go_before_a_preprocessor_config`.

Finding: a fault, with no wrong value in a published model. Transformers takes the `image_processor` section, and the
`feature_extractor` or `audio_processor` one, instead of the file; keys outside a section do not count for images. We read the
file alone whenever it exists.

- 26 checkpoints have both files, 6 of them with sections. No key has two values in any of them.
- EXAONE 4.5 and Nemotron 3.5 Bolt: the same settings in both.
- EmbeddingGemma 2 (the file has the audio settings only), LightOnOCR 3, GLM-OCR and Nemotron 3.5 Super VL: the section has keys
  the file lacks (`resample`, `rescale_factor`, `do_*`, mean and std), which we did not see. They are the published settings.
- Not seen, as they are gated: Llama 3.2 Vision, Llama 4, Gemma 3 and 3n, Command A Vision, Muse Spark.

Change: the sections go before the file, in the load and in the tuner. Where Transformers drops the rest of the file we keep it, as
one struct holds the image and the audio settings; no published checkpoint has a key there that its section lacks.

## Run 10 - 2026-12-25 01:43

Question: does Gemma 4 12B cut a clip at 30 s?

Command: `Gemma4UnifiedAudioFeatureExtractor` with the published settings on clips of 30, 45 and 600 s;
`gemma4_sliding_pool_holds_the_longest_clip` (400 s).

Finding: a fault. It gives 750, 1125 and 15001 tokens, and the prompt gets one placeholder for each; the `audio_seq_length` of
750 in the published file is read by nothing. We gave 750 for all three. The other Gemma 4 models do cut at 480000 samples.

Change: the 12B takes the whole clip. The sliding cache pool is still made for a clip of `audio_seq_length` tokens, as room for any
clip would take 0.3 MB a token. A longer one runs where the pool holds it, about 5000 tokens (200 s) with the default four
sequences, and is refused otherwise by the message that names its tokens, the room and the flags that enlarge it.

## Run 11 - 2026-12-25 05:21

Question: does DeepSeek V4 VL paste the picture a pixel off where `ImageOps.pad` rounds otherwise?

Command: Pillow's sizes and offsets against ours, both as formulas in Python, for 3 million random picture and target sizes;
then `scripts/image_pad_reference.py`, which runs the published processor on 121 sizes, against
`deepseek_v4_pads_as_its_processor`.

Finding: no. Not one differs. The rounding was corrected before, with the resize: half to even, for the side and the offset.
Rounding the offset half up instead fails the test. DeepSeek-OCR's `pad_square` has the same formula. By reading, Janus centers
with floor division as its own code does, and Kimi and GLM pad on the right and below, so none of them needs it.

Change: none but the test, which only the resize had before.

Left: a picture so thin that its short side rounds to 0 (1 x 4000) panics in `pil.rs`. Pillow raises an error there.

## Run 12 - 2026-12-25 06:06

Question: which image and video inputs panic, or answer with a server error, on 1x1, 1x4000, 4000x1, 2x3000, 3000x2, 3x7, 1x200 and
200x1, and what does a panic do to the engine?

Command: a sweep of the 24 tiny checkpoints the tests build, every `small_vlm_tiny` fixture and EmbeddingGemma 2, each size as an
image and as a two-frame video, on the CPU; the processors of `image_processor_tests.json` alone, as they have no tiny checkpoint;
Transformers 5.19's processors on the same sizes. The other inputs (layout, 3D, HiDream) by reading, then unit tests.

Finding, the engine: a panic in a processor ends the engine's thread. The bad request and a good one in flight both get a 500, the
next one a 503, and the one after that starts the engine again. DeepSeek-OCR then answers as before. A model with a hybrid cache
(DeepSeek V4) does not: after one more answer every request fails with "recurrent slot owner Sequence(1) already has an
allocation", until the process is restarted. The restarted engine numbers its sequences from the start over the old cache.

Finding, the sizes, before the change:

| what | sizes | was | now |
|---|---|---|---|
| DeepSeek-OCR, DeepSeek V4 VL | 1x4000, 2x3000 | panic, a resize to a width of 0 | 400 |
| Nemotron-H Omni | the four thin ones | panic, a grid of 0 patches scaled up | 400 |
| Phi-3-V | the four thin ones | panic, a resize to a height of 0 | 400 |
| Idefics2, splitting | 1x1, 1x200, 1x4000 | panic, a left half without pixels | 400 |
| Phi-4-MM | the thin ones, 1x200, 200x1 | 500 | 400 |
| PaddleOCR-VL, GLM-4V, GLM-OCR, MiniMax M3 VL, MiMo V2 | the four thin ones, images and videos | 500, a ratio past 200 | 400 |
| Qwen2-VL to 3.5 and EXAONE 4.5 | videos of 1x200, 200x1 | 500, the second frame resized from the first one's result | answered |
| Qwen2-VL, 2.5-VL, EXAONE 4.5, Youtu-VL | images of one merged token | 500, the merger squeezed the token's axis away | answered |
| DocLayout-YOLO | 1x4000, 4000x1 | panic (1x4000) | 400 |
| JoVox, TRELLIS.2 | 1x4000 | panic in the shrink to 1024 | the job fails with the size |
| TRELLIS.2 | an object of one or two pixels | panic, an empty crop | the job fails with the size |
| WorldMirror frames | thin | panic, a resize to a side of 0 | the job fails with the size |
| Qwen with `max_edge` | thin | panic, a side cut to 0 | one pixel is kept |

Every refusal names the picture's size now, which the ratio messages of the Qwen family, the omni models, dots.ocr and Sarashina2
did not. The other models answer all eight sizes, or refused them properly before (SenseNova U1, Ling 3.0 VL, HunyuanVL, LightOnOCR).

Left as they are, since these sizes work: Idefics2 answers 200x1 and 4000x1, whose upper halves have no pixels, and DeepSeek-OCR
4000x1, whose overview is all padding; the published processors refuse them. Pixtral's published processor refuses 1x4000 too.

Not size faults, found on the way: MiniMax M3 VL fails every second image request with "The number of ... tokens (4) must match the
number of images (1)" when the prompt's start comes from the prefix cache, as it counts placeholders again in the expanded prompt (the
test turns the prefix cache off). An image whose tokens go past the model's context is a 500, "RoPE position 256 exceeds cache rows
256", not a 400. A video sent to Kimi-VL is a 500. IDOL enlarges an image to a short side of 1024, so 1x4000 would take 16 GB.

Change: `unusable_image` and `validate_media_dimensions` at each of these places. `image_sizes_tiny` asks every tiny model all the
sizes and a plain picture after them, with the refusals in one table; `a_picture_of_any_shape_is_read_or_refused` does it for the
processors without a tiny model. With the changes undone, 11 of the tests fail.

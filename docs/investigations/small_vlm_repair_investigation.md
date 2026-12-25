# Small vision-language models against their published checkpoints

LightOnOCR, Sarashina2-Vision, Janus Pro, Youtu-VL, SenseNova U1, CogVLM and Chameleon were written from their papers and
configs and tested on synthetic checkpoints in the layout the code expected. None ran its published weights. This log
follows making each one do so, with an outside reference for every claim.

## Run 1 - 2026-12-23 16:52

**Question**: which of the reported faults are real, and what do the published files hold?

**Commands**: reads of the seven models, their loaders and processor factories; `safetensors` and `gguf` header listings
of LightOnOCR-2-1B and its GGUF pair; the configs, processors and templates of the seven repositories.

**Finding**:

- All six image models' factories return the text-only processor, so the first request, text or not, panics on the
  downcast of the model arguments. Confirmed.
- LightOnOCR has three more faults behind that: its text weights are at `model.language_model.layers.N`, where the code
  asked for `language_model.model.layers.N`; the config's key is `image_token_id`, where the code read
  `image_token_index`; and the text model's rotary pairs were taken as adjacent, where Hugging Face weights are half-split.
- Its GGUF pair is a plain `qwen3` text file and a Pixtral projector; the bindings mapped every tensor to its own name.
- Every model spliced image features row by row over one mask, and left the tower out of the tensors a UQFF keeps.
- `sbintuitions/sarashina2.2-vision-3b` is gated and refuses the cached token; a public GGUF pair of it exists.
- `tencent/Youtu-VL-4B-Instruct-GGUF` holds no GGUF, so that pair has to be converted.

**Implication**: the input side (placeholder expansion, caching, chunk ranges) and the model side (encode, place, decode)
are the same for the first four, so they get one shared implementation each and keep only a preprocessor and a tower.

## Run 2 - 2026-12-23 17:04

**Question**: does the shared input and tower code, with LightOnOCR on it, answer as Transformers does?

**Command**: `scripts/small_vlm_tiny_reference.py --only lighton_ocr`, then the `small_vlm_tiny` tests on CPU and CUDA.

**Finding**:

- Pixels were off by up to 10 of 256 levels. The engine's SIMD resizer is not Pillow's; `pil_resize` matches to the bit.
- Transformers' fast (Torchvision) processor is itself up to two levels from its Pillow one, so the reference uses the
  Pillow one.
- A client may send a turn's content as a string or as a list of parts, and LightOnOCR's template writes a different
  newline for each. The reference sends what the engine's client sends: a string where a turn has no image.
- Requests sent together without paged attention gave wrong tokens, each alone was right. Not the model: the default
  scheduler moved a request it had passed over for another length bucket back as a prompt once the running ones ended,
  though it was mid-decode, and prefilled its last token at position 0.

**Implication**: the scheduler bug hits every model without paged attention, so it gets its own fix and test.

## Run 3 - 2026-12-23 17:44

**Question**: why does paged CUDA answer wrongly when a prompt has two or more images?

**Command**: the LightOnOCR test with the forward pass's ids and image list printed.

**Finding**: a long prompt is prefilled in chunks, and the chunk holding the second image got no image: its placeholder
tokens stayed plain embeddings. A chunk's view of a sequence returns the hashes of that chunk's images only, and the new
processor paired them with all images before skipping to the active ones. The sequence's full list is
`seq.multimodal().image_hashes()`. No engine fault.

**Implication**: two images of different sizes on paged CUDA stay in every fixture.

## Run 4 - 2026-12-23 18:00

**Question**: do Janus Pro and Sarashina2-Vision answer as published, and would the test see the reported mistakes?

**Commands**: the reference script for each (Sarashina's published code under Transformers 4.47), then the tests.

**Finding**: how far each mistake moves the largest logit difference:

| Janus Pro | | Sarashina2-Vision | |
|---|---|---|---|
| images before the text | 13.3 | images before the text | 8.2 |
| adjacent rotary pairs | 13.6 | adjacent rotary pairs | 11.6 |
| rows read as columns | 10.6 | rows read as columns | 8.6 |
| CLIP's normalization | 10.9 | SigLIP's normalization | 7.3 |
| a bilinear resize | 5.3 | an antialiased resize | 8.8 |
| black borders | 10.4 | no norm after the merger | 6.9 |
| no default system prompt | 11.9 | | |

- The engine is within 1e-4 on CPU for both. On CUDA it is within 0.02 for LightOnOCR and Sarashina2-Vision and 0.044 for
  Janus Pro, whose first fixture gave less; the tolerance is 0.06 and the script refuses a mistake under 0.3.
- A golden whose answer ends early is drawn again with the next seed: the engine stops at the end token, the script did not.
- Sarashina normalizes first and then resizes the floats bicubically without antialiasing, unlike every other model here.
- llama.cpp's conversion of Sarashina2-Vision drops the layer norm after the merger and the pixel limit. The converted
  pair is therefore compared with the reference without that norm: its answers differ from the published weights'.
- `qwen2vl_merger` GGUFs record the text model's feed-forward width as the tower's; the real one is read off the tensor.

**Implication**: all three stand on fixtures; next are the published weights.

## Run 5 - 2026-12-23 18:33

**Question**: do LightOnOCR and Janus Pro answer as published on their real weights?

**Command**: `scripts/small_vlm_parity.py MODEL CHECKPOINT IMAGES`: a text prompt, a photo, a document page, a wide and
a tall image, and a two-image chat; one at a time, the last again on a warm prefix cache, then all six at once.

**Finding**:

| run | texts | largest log-probability difference |
|---|---|---|
| LightOnOCR-2 1B, f32 | all as Transformers | 0.021 |
| LightOnOCR-2 1B f16 GGUF pair, f32 | all as Transformers | 0.014 |
| LightOnOCR-2 1B, bf16 | two answers part at near ties | 0.25 |
| Janus Pro 1B, f32 | all as Transformers | 0.026 |
| Janus Pro 1B, bf16 | some answers part at near ties | 0.51 |

- llama.cpp gives LightOnOCR's images more tokens (386 for 361 on the photo): its Pixtral graph writes a row-break token
  after each row, which the published processor does not. The text prompt agrees within 0.076. The engine follows
  Transformers.
- Sarashina2-Vision's GGUF answered the text prompt and three images, then failed on a page of 850x1100 with
  CUDA's "invalid argument".

**Implication**: the first two are done. The third is a kernel limit, below.

## Run 6 - 2026-12-23 18:33

**Question**: why does a large image fail on CUDA?

**Finding**: the softmax kernel for rows over 4,096 long runs one block per row, and CUDA allows 65,535 blocks in a
grid's y and z. A Qwen2-VL tower with 16 heads and over 4,096 patches has more rows. Any model on that tower fails the
same way, before this work too.

**Implication**: the launch is split into batches of rows, with a case of 65,538 rows in the tensor crate's tests.

## Run 7 - 2026-12-23 18:33

**Question**: does Youtu-VL (SigLIP2 tower, latent-attention text) answer as its published code does?

**Commands**: `scripts/small_vlm_tiny_reference.py --only youtu_vl --remote CODE` under Transformers 4.56, then the tests.

**Finding**:

- Within 0.0035 on CPU and 0.048 on CUDA; each mistake the script tries moves a logit by 8.2 to 12.0.
- A dense deepseek2 GGUF has no expert keys, which the registry demanded, and llama.cpp names a `youtu` split that the
  GGUF tokenizer did not know. Both are added; the split is the published tokenizer.json's.

**Implication**: next are its published weights.

## Run 8 - 2026-12-23 18:59

**Question**: do Youtu-VL, and the GGUF pairs of Sarashina2-Vision and Janus Pro, answer as their references?

**Commands**: `scripts/small_vlm_parity.py youtu_vl CHECKPOINT IMAGES --remote CODE`, bf16 on CUDA and f32 on the CPU; the
GGUF pairs with `--gguf TEXT,MMPROJ --gguf-reference llama-server`.

**Finding**:

- Youtu-VL 4B in f32 gives the published code's text, two images and two-image chat exactly (12 tokens each), within
  0.0078, alone, on a warm cache and at once. Before that, one long f32 answer on the CPU took the reference ten
  minutes and was given up.
- In bf16 the prompts all have the published length, and three of six answers keep their 48 tokens; the others part at
  token 11, 15 and 43 between wordings that both make sense. The largest difference is 1.24, in a step both answer alike.
  F32 agrees within 0.008, so this is bf16's rounding in a model of 32 layers with a tower of 27.
- Sarashina2.2-Vision 3B Q8_0: the text prompt agrees for 48 of 48 tokens within 0.24. On images llama.cpp writes
  `<|vision_start|>` and `<|vision_end|>`, which this tokenizer spells out as text, for the model's own `<|prefix|>` and
  `<|suffix|>`, so its prompts are 12 tokens longer and the answers part. Its conversion also drops the norm after the
  merger. No parity on images can be had there; the engine's answers describe the images.
- Janus Pro 7B Q4_K_M: the text prompt agrees within 0.20. llama.cpp's image prompt is one token short of
  Transformers' (627 for 628) and the answers part. The engine reads the page and describes the photos.

**Implication**: safetensors rest on real parity, those two GGUF pairs on the tiny pairs' parity with the published code.

## Run 9 - 2026-12-23 18:59

**Question**: does SenseNova U1's understanding side answer as its published code does?

**Command**: `scripts/small_vlm_tiny_reference.py --only sensenova_u1 --remote CODE`, then the tests.

**Finding**:

- An image takes one step of the text's count, its cells carry rows and columns in the other half of each head, and
  they see each other in both directions. With that written, the first run was within 2.3e-5 of the published code on
  the CPU, paged or not, alone, together and over cached prefixes.
- The first fixture hid two mistakes (a causal image and CLIP's normalization moved logits by 0.27 and 0.28); smaller
  cell weights and larger patch weights show every one, from 0.31 to 12.3.
- The model publishes no `tokenizer.json`, only the slow tokenizer's files, and no processor config. The fixture does
  the same, and the engine builds both.
- llama.cpp's projector conversion fails on the published config (it looks for `vision_config` inside
  `vision_config`); the script hands it a config that has one.

**Implication**: next is a real GGUF against llama.cpp; the safetensors are 35 GB with the generation side.

## Run 10 - 2026-12-23 19:26

**Question**: do both CogVLM generations answer as their published code does?

**Command**: `scripts/small_vlm_tiny_reference.py --only cogvlm --remote CODE` (and `cogvlm2`), then the tests.

**Finding**:

- The published configs leave the key heads, the rotary base and the biases to the code, and the two generations' files
  differ in no field that says which one it is. CogVLM2 is told by its vocabulary or its `num_multi_query_heads`.
- An image is one start embedding, the patches and one end embedding at the head of the prompt, whichever turn it was
  attached to; its patches all take one position, so the whole image takes three. The patches go through a second set of
  attention and MLP weights, its two edges through the text's.
- The first CPU run agreed within 1.6e-3, but CUDA was off by up to 0.45 on images and 0.017 on text. The tower norms
  after its weights, so nothing bounds what its first attention scores are taken of; random weights of the usual size
  made every softmax one-hot, and rounding picked another key. With the tower's q, k and v weights a quarter of that,
  CUDA is within 0.06 and every mistake still moves a logit by 10 or more.
- llama.cpp's converter fails on the published config (no key heads, no processor config) and drops the vision
  experts' weights, and its loader expects q, k and v in one tensor, which the published GGUF pair does not have. Its
  graph also closes the image with the class token's position. The fixture's GGUF pair is written in the published
  pair's layout, and is compared with the published code.
- The CogVLM2 tokenizer carries Llama 3's chat template, which the model's own code does not use. A loader can now say
  that its template replaces the checkpoint's; one the user names still wins.

**Implication**: the published weights are 35 GB as F16 GGUFs, so a real run needs a smaller file.

## Run 11 - 2026-12-23 19:23

**Question**: does SenseNova U1.5 8B's Q6_K GGUF answer as llama.cpp does?

**Command**: `scripts/small_vlm_parity.py sensenova_u1 DIR IMAGES --gguf TEXT,MMPROJ --gguf-reference llama-server`

**Finding**:

- The text prompt is the same for 32 of 48 tokens, off by 0.51 where they part.
- Images cannot be compared: llama.cpp resizes to another grid (274 prompt tokens for 275, 489 for 933, 66 for 95).

**Implication**: this proves little. The published weights without the generation side are 17.5 GB, so run the published
code on those.

## Run 12 - 2026-12-23 19:31

**Question**: does Sarashina2-Vision 8B answer as its published code does?

**Command**: `scripts/small_vlm_parity.py sarashina2_vision DIR IMAGES --remote CODE --dtype bf16 --max-tokens 48`, the
reference and the engine each partly on the GPU.

**Finding**:

- Every prompt has the reference's length. Text, the page and the wide image are the same for 48 of 48 tokens; the
  photo parts at token 31 and the tall image at 32 (at 13 over a cached prefix), off by at most 0.69 anywhere. The
  model takes one image a chat.
- The published answers degenerate after the first sentences on some images, and so do the engine's.
- The run was wrong in another way: the script kept the reference on the GPU while the engine served, 22 GB together,
  which made another suite on the shared card fail. The reference now runs in a process of its own, on the CPU unless
  told otherwise, and has exited before the engine starts.

**Implication**: bf16 rounding, as with the other models; F32 parity rests on the tiny checkpoint.

## Run 13 - 2026-12-23 19:54

**Question**: does Chameleon answer text as Transformers does, from safetensors and from a GGUF?

**Command**: `scripts/published_tiny_reference.py LLAMA_CPP BUILD --remote-code CODE --only chameleon` (and
`chameleon_swin`, the layers of the 30B), then the tests.

**Finding**:

- The old model had decoder layers of its own: every sequence of a batch took the first one's position, there was no
  paged attention, and the GGUF's q and k, which llama.cpp stores as adjacent pairs with the q/k norms to match, were
  rotated as halves. It is now a spec of the shared decoder, with a LayerNorm for each head as the one new part. The
  first run was within 2.2e-6 of Transformers.
- Transformers and llama.cpp both give the image tokens the lowest logit there is, since only the image side may write
  them. The engine did not, so sampling could write them.
- The GGUF did not load without the published tokenizer: its pre-tokenizer, `chameleon`, was missing.
- llama.cpp cannot run the tiny file: it writes over logits 4 to 8196 whatever the vocabulary. By its source it also
  feeds a `swin_norm` layer's MLP the normed attention output without the residual, which Transformers does not.

**Implication**: next, a public GGUF against llama.cpp.

## Run 14 - 2026-12-23 20:21

**Question**: does a published Chameleon GGUF answer as llama.cpp does?

**Command**: a public Q4_K_M of a 7B fine-tune (the original weights are gated), served in turn by llama-server and the
engine, over raw completions: the first token after 23 prefixes of a text that mixes prose, code, digits and accents.

**Finding**:

- All 23 prefixes have llama.cpp's token count, the same first token and its top 20 within 0.095, alone and together.
- This fine-tune writes no text: after any of them it opens an image and stops. Longer answers could only be compared
  past the end token, where llama.cpp's cached steps disagree with its own prompt processing of the same tokens (its
  prompt pass gives -0.18 and -6.54 for the first two tokens, its decode 0 and -15.3); the engine gives its prompt
  pass's numbers both ways.

**Implication**: the text side is right as far as public weights show. The original stays gated, so the model leaves the
supported page.

## Run 15 - 2026-12-23 21:05

**Question**: Run 11 left SenseNova U1's images open, since llama.cpp sizes them otherwise. Do the published weights
answer as the published code does?

**Command**: the understanding half of the published 8B weights, bf16, on the CPU: first the engine (a text prompt, a
photo, a document page, a wide and a tall picture, a two-image chat, the last again on a warm cache, four at once), then
the repository's own code over the engine's 24 tokens a chat.

**Finding**:

- Every prompt has the published length: 14, 275, 933, 95, 95 and 1217 tokens.
- The published code's likeliest token is the engine's in 143 of 144 steps; the other is an exact tie. Log-probabilities
  are within 0.44, both sides in bf16.
- The warm repeat (1216 of 1217 tokens cached) and the four at once give the same tokens, within 0.50.
- The answers name what is in the pictures (the page's title, for one).

**Implication**: it works as published and goes on the supported page. The differences with llama.cpp in Run 11 are its
own image sizes.

## Run 16 - 2026-12-23 22:18

**Question**: do published CogVLM weights answer as the published code does?

**Command**: a public F16 GGUF pair of the 17B chat model, its text half stored again as Q4_0 (Q8_0 took 31.6 GiB of
private memory on the CPU, over the limit set for these runs); the engine on the CPU first, then the repository's code
in f32 with the same weights read a layer at a time, over the engine's own tokens.

**Finding**:

- Four pictures (photo, document page, wide, tall): 1237 prompt tokens on both sides, the published code's likeliest
  token is the engine's in 95 of 96 steps (the other is 0.036 behind), log-probabilities within 0.43. The answers are
  right, down to the page's title.
- The repeat with 1236 tokens cached, and the four at once, give the same text.
- Without a picture this checkpoint writes nonsense, in the published code and in llama.cpp too: every token is near
  -4, so rounding decides. The two agree on 9 of 13 tokens there, within 0.80. Q4_0 rounds activations to int8 here and
  the published code does not; how much of the 0.80 that explains was not measured.
- llama.cpp could only be asked for text, with q, k and v joined. Its first token's distribution was the same for every
  prompt, so it says nothing about the numbers.
- CogVLM's repository has no tokenizer, and CogVLM2's weights (39 GB) were not tried.

**Implication**: the images are right on published weights. It stays off the supported page: the page's command would
not run for the first generation, and the second rests on its tiny checkpoint alone.

## Run 17 - 2026-12-23 22:19

**Question**: why did a repeated image prompt show 0 or 32 cached tokens under paged attention (Youtu-VL, Janus Pro)?

**Command**: read `clamp_prefix_cache_len_for_mm_features` and its callers in the paged scheduler.

**Finding**: a hit that ends inside an image is moved back to the image's start, and these prompts end less than a
block after theirs.

**Implication**: intended, not a fault of these models.

## Run 18 - 2026-12-24 16:37

**Question**: does GLM-5V see images as its published code does? Until now its paths were only compared with each other.

**Command**: `small_vlm_tiny_reference.py --only glm5v --remote <dir>`, then
`cargo nextest run -p inference --test integration -E 'test(glm5v_answers)'` with no GPU visible.

**Reference**: the repository publishes a processor and an SGLang plugin that puts Kimi K2.5's tower and projector on
GLM-5.2's text model. So: its processor, Moonshot's `modeling_kimi_k25.py` for the tower and projector, and Transformers
5.19's `GlmMoeDsaForCausalLM`. FP8 text and BF16 vision, an MTP layer, shared and full indexers, as published.

**Finding**: one fault. Text and images within the limits agree to 3e-5 in the log-probabilities; an image past the
512 patches a side may have, which is the only case that resizes, was off by 2.25. The engine resized with the `image`
crate, the processor with Pillow, which rounds to 8 bits between its two passes. With `pil_resize_bicubic` it agrees to
6e-5 (7e-5 from llama.cpp's converted pair). Kimi-VL and Kimi K2.5 share this code and name the same Pillow call.

The references disagree in two places:

- Moonshot's eager attention adds its boolean mask to the scores, so the images of a chat see one another. Its
  FlashAttention path, SGLang and Transformers' Kimi K2.5 keep them apart, and so does the engine. The reference takes
  that; the eager code would move the logits by 8.0.
- llama.cpp converts the vision half as published, but the text half stops with `KeyError: 'num_hidden_layers'`: its
  GLM MoE DSA class counts the layers before it looks into `text_config`. The fixture gives it the text config alone.

**Implication**: GLM-5V's images have an outside reference. The published template refuses videos, so those have none.

## Run 19 - 2026-12-24 16:48

**Question**: does the GPU answer the same, paged and not?

**Command**: the same test on the 3090; then the reference with the inputs and outputs of its FP8 linears rounded to BF16.

**Finding**:

- With an indexer that keeps 12 tokens the FP8 checkpoint was off by up to 4.5 and the converted pair by 0.28, without an
  image too: rounding swaps which tokens a random indexer keeps. With `index_topk` past every prompt the pair is within
  0.01, so the fixture has that; `glm_moe_dsa_tiny` covers an indexer that leaves tokens out.
- The FP8 checkpoint is then within 0.21, paged or not. Its kernels read and write BF16, and rounding the reference's
  linears alike moves it by 0.05 to 0.15 on the same chats. The test allows 0.25 there, under the 0.3 a mistake must
  move; the least visible one, a bilinear position embedding, moves 0.84.

**Implication**: no fault on the GPU. All 440 tests of the families that share this code pass with `cuda`.

## Run 20 - 2026-12-24 17:41

**Question**: the other models that resized with the `image` crate's `CatmullRom`: what do their processors do?

**Command**: read the published processors; `scripts/resize_pixels_reference.py` prints the pixels they make of one
picture; `small_vlm_tiny_reference.py --only kimi_k3` with images past its limits; then the tests with the new resize and
with the old one put back.

**Finding**:

| Model | its processor's resize |
|---|---|
| Kimi K3 | Pillow bicubic; with transparency, colors weighed by it |
| MiniCPM-o | Pillow bicubic |
| DeepSeek V4 | Pillow, its default for RGB (bicubic) |
| GLM-4V, GLM-5 Next | Torchvision bicubic, or Pillow in their second processor |
| MiniMax M3 | Torchvision bicubic |
| Inkling 2 | none published: the engine's own limit on huge images |

- Transformers hands Torchvision 8-bit tensors, and its 8-bit antialiased path is within two levels of Pillow's, on under 1%
  of the values. On float tensors it is another function: up to 22 levels away, on a fifth of them.
- So all seven take Pillow's bicubic. The pixels are then those of each processor, MiniMax M3's Torchvision ones too.
- With the old resize every new test fails: colors a level or two off, and Kimi K3's resized image off by 0.19 in
  log-probabilities (GLM-5V's by 0.09 with today's images).

**Implication**: one function for all. The tests of these models pass (36 with `cuda`, 31 without). Still on
`CatmullRom`, not checked: `qwen_vl_inputs.rs` (when the config names no filter), `llava_tiling.rs`, PaddleOCR-VL and the
`resample: 3` of `preprocessor_config.rs`. DeepSeek V4's padding is `ImageOps.pad`, which may round the picture's side or
offset a pixel away from ours.

## Run 21 - 2026-12-24 18:08

**Question**: the tiny EXAONE 4.5 VL model answered "Internal server error" in F16 on Vulkan when its random weights were
drawn in another order. Overflow, or our F16 path there?

**Command**: `PatchMerger::with_linear` loading `ln_q` first, for the time of the run; the one checkpoint it records, on the
CPU, CUDA and Vulkan, printing the largest value after each part of a layer.

**Finding**: overflow. In F32 the first text layer's MLP puts out up to 75237 for the image prompt and the second's up to
92283; F16 ends at 65504. In F16 the same two values of the first layer are infinite on the CPU, CUDA and Vulkan alike, the
next attention makes NaN of them, and all three refuse with "argmax received invalid logits". Vulkan's F32 and BF16 are right
(first log-probability 0.2264 and 0.2339, the CPU's F32 0.2266).

**Implication**: nothing to fix. The model norms after its layers, not before, so random weights reach the MLP's product
unscaled. The change that reordered the load is undone.

## Run 22 - 2026-12-24 18:15

**Question**: is LightOnOCR-3-4B laid out as LightOnOCR-2, and does it read images as Transformers does?

**Command**: its config, tensor names and processor beside those of LightOnOCR-2-1B; then
`small_vlm_tiny_reference.py --only lighton_ocr3` and `cargo nextest run -p inference --test integration -E 'test(lighton_ocr3)'`.

**Finding**:

- It is another model: `Qwen3_5ForConditionalGeneration`, a dense Qwen3.5 with a tied head and no draft layer, Qwen3-VL's
  tower without its deep layers, and `Qwen3VLProcessor`. LightOnOCR-3-1B has the layout of LightOnOCR-2.
- Text agreed to 7e-5, images were off by 0.38 to 1.19. The shared Qwen-VL path resized with the `image` crate, where the
  published processor uses Pillow. With `pil_resize` every answer is within 1.5e-4 on the CPU, from safetensors and from
  llama.cpp's converted pair.
- `smart_resize` rounded a side halfway between two multiples away from zero, Python rounds it to the even one. A picture
  of 144x124 gave 70 prompt tokens for 66. Undoing either fix fails the test.
- With CUDA the test passes within its 6e-2, and so do 59 tests of models beside and on this path. No recorded trace moved
  past its bound.

**Implication**: the path had no outside reference with images for the dense Qwen3.5. The two faults reached Qwen2-VL,
Qwen2.5-VL, Qwen3-VL, Qwen3.5 to 3.8, Qwen4 and EXAONE 4.5, images and videos.

## Run 23 - 2026-12-24 18:37

**Question**: does the published LightOnOCR-3-4B read a page as Transformers does?

**Command**: `scripts/small_vlm_parity.py lighton_ocr3 <checkpoint> <page> <its top> --question grounding`, with a rendered
page of text, against Transformers in f32 on the CPU. The engine in bf16 on the 3090, in f32 with 18 of 32 layers on it, and
in f32 on the CPU for the top of the page.

**Finding**:

- f32 on the CPU: every token the same, log-probabilities within 1e-4. All chats at 48 tokens did not finish in 20 minutes,
  so this run had the smaller picture and 12 tokens.
- f32 split over GPU and CPU: every token the same in all nine answers, off by at most 0.18. The script calls that a
  failure at its bound of 0.05. The CPU run says it is the GPU's 16-bit K/V cache and kernels, not the model.
- bf16: the same text, off by at most 0.62; two answers name a box corner one unit away.

**Implication**: checked. It is listed as an example of Qwen3.5.

## Run 24 - 2026-12-24 18:40

**Question**: can Janus-Pro-7B load from DeepSeek's own repository?

**Command**: read its config, the 1B's, and the names in the `.bin` index.

**Finding**: `.bin` files only. The 7B's config names no architecture, just `model_type: multi_modality`, and leaves the text
model's sizes to defaults in DeepSeek's code. The tower has timm's names with q, k and v joined, the projector numbered
`aligner.layers`, and there is no chat template.

**Implication**: refused at detection, naming `deepseek-community/Janus-Pro-7B` and `-1B`, the same weights converted. With
an explicit `--arch` the config still fails on its missing `text_config`.

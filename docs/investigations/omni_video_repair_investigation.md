# Qwen2.5-Omni, Qwen3-Omni and GLM video repair

Questions: do the Qwen2.5-Omni and Qwen3-Omni thinkers answer as published (#559), and do GLM-4.xV and GLM-5.3-Flash
sample and size videos as published (#1618)?

References: transformers 5.19 (its Qwen2.5-Omni and Qwen3-Omni processors and thinkers), the authors'
`qwen_omni_utils` 0.0.9, llama.cpp (`build_cuda`), and the config and tokenizer files of the published repositories.

## Run 1 - 2026-12-24 10:38

Command: read our loaders, processors and models beside transformers' and the published configs.

Question: what differs, before running anything?

Finding, Qwen2.5-Omni:

- The published config names its media tokens `audio_token_index`, `image_token_index`, `video_token_index`. Ours
  requires `*_token_id`, so the published checkpoint does not load at all.
- Its media tokens are `<|IMAGE|>` and `<|VIDEO|>` between `<|vision_bos|>` and `<|vision_eos|>`. Our processor looks for
  Qwen2.5-VL's `<|image_pad|>`, so no image or video prompt can work.
- Its vision tower has `attn.q`, `attn.k`, `attn.v`; ours reads a fused `attn.qkv`.
- The audio tower convolves and numbers positions over the whole clip; the reference does both per 200 mel frames.
- The token count rounds up where the reference drops an odd last frame.
- Mel: the reference pads the clip with zeros to 300 s, so a clip has `ceil(samples / 160)` frames and its last frames
  see zeros. Ours floors and reflects the clip at its end.
- Videos take the image limits (3136 to 12845056 pixels) instead of 128 to 768 tokens a frame, 32 uniform frames instead
  of 2 a second, and Qwen2.5-VL's positions instead of time ones.

Finding, Qwen3-Omni:

- Videos go through Qwen3-VL's processor, which writes `<T seconds>` before each frame and shares one pixel budget over
  the video. The published processor writes one run and sizes each frame alone.
- Video positions are not time ones.

Both:

- `tmrope_position_ids` only runs when the processor gives no positions, and it always gives them. The function itself
  steps by one second per grid whatever the grid's length, restarts from the largest position rather than from the last
  piece's, and does not interleave a video with its sound.
- A prompt with images or videos and audio records no audio features, so the prefix cache can serve one clip's K/V for
  another's, and every clip is encoded whatever part of the prompt the step holds.

References against each other: Qwen3-Omni's processor assumes 1 frame a second when the caller gives no rate, so a grid
is 2 s. The authors' README calls it that way with frames `qwen_omni_utils` sampled at 2 a second. We follow the
README's call.

Implies: one shared omni processor (runs, positions, features) for both models, in place of the wrapped VL ones.

## Run 2 - 2026-12-24 11:09

Command: `scripts/small_vlm_tiny_reference.py --only qwen2_5_omni` (and `qwen3_omni`), then `cargo nextest run -p inference
--test integration -E 'test(/omni_answers|qwen3_asr_tiny/)'`. Fixtures: published tensor names, dtypes, config, chat
template; six chats of text, images, clips and videos, one video heard; GGUF pairs from llama.cpp's converter.

Question: does the shared omni processor and model answer as transformers does?

Findings, in the order they came:

- Qwen2.5-Omni from safetensors: all six chats within 2.5e-4 of the reference's logits (tolerance 5e-3), paged and not,
  one at a time and together.
- Qwen2.5-Omni from GGUF: "multimodal GGUF requires its original `config.json`". The published pair names no base model,
  so the config has to come from the metadata. The published metadata is wrong in one place: `clip.vision.feed_forward_length`
  is 1280 where the tensors are 3420 wide. Widths now come from the tensors.
- Qwen3-Omni: the chats with a clip under one second were off by 0.68 and 0.075. The reference pads a clip to a whole
  100-frame chunk only when it has more than one chunk; Qwen3-ASR's processor always pads, and we had taken that over.
  The convolutions see the zeros. Fixed for the omni model only; Qwen3-ASR's six tests still pass.
- Qwen3-Omni from GGUF: one prompt token too many, from the fixture's tokenizer config asking for a start token. Fixture
  error, fixed there.
- The projector of a converted Qwen3-Omni names two types, `qwen3vl_merger` for sight and `qwen3a` for sound, which our
  reader rejected as a conflict.

After these both models pass from both formats on the CPU, with the UQFF reload.

## Run 3 - 2026-12-24 11:17

Command: the same tests with `--features cuda` (`omni_answers`, `qwen_vl_tiny`), and `qwen_omni_tiny`, new: a video file
made by ffmpeg, through the chat request, alone and with `mm_processor_kwargs: {"use_audio_in_video": true}`.

Question: does the CUDA path agree, and does a request's video reach the interleaved prompt?

Finding: 3 of 3 pass on CUDA; `qwen_omni_tiny` passes (434 tokens for 3 s of 112x112 video, 77 and 41 more for its sound).
A video without sound is refused when its sound is asked for, and so is the option on a model that cannot hear.

## Run 4 - 2026-12-24 11:21

Command: the three tests over 13 deliberate breaks, one at a time (temporary switches, removed afterwards).

Question: does a test fail without each fix?

| break | qwen2_5_omni | qwen3_omni | qwen_omni_tiny |
| --- | --- | --- | --- |
| the image's pixel limits for a video | fails | fails | fails |
| half the time between grids | fails | fails | passes |
| the other model's interleaving | fails | fails | passes |
| clips not told apart by the prefix cache | fails | fails | passes |
| videos not told apart by the prefix cache | fails | fails | passes |
| no deepstack | n/a | fails | passes |
| the clip not padded with silence | fails | n/a | passes |
| an audio token for an odd last frame | fails | n/a | passes |
| no positions per chunk | fails | n/a | passes |
| a short clip padded to a chunk | n/a | fails | passes |
| a wider audio attention window | n/a | fails | passes |
| 32 uniform frames | passes | passes | fails |
| the odd frame's grid filled from its first frame | passes | passes | passes |

The last break changes nothing (a grid of one frame has only a first frame), so it says nothing. The names (media token
keys, separate q/k/v, special tokens, projector types) need no break: the checkpoint does not load without them.

## Run 5 - 2026-12-24 11:35

Command: `scripts/small_vlm_parity.py qwen3_omni` on the published Qwen3-Omni-30B-A3B Q4_K_M and its Q8_0 projector, on the
GPU with `--moe-expert-cache 32 --pa-cache-type none`, against llama-server (`--n-cpu-moe 34`). Two images, two spoken clips.

Question: do real weights answer as llama.cpp does?

Finding:

- The file did not load: its projector marks deepstack layers 8, 16 and 24 but holds no tensors for them, and the text file
  says 0 deepstack layers. The marks are now dropped with a warning; llama.cpp runs the file the same way.
- With the default K/V type under expert offload (q3) log probabilities are off by 1.2 to 6. Without K/V quantization by
  0.57 to 1.29, both clips transcribe the same, every prompt is as long (14 to 294 tokens), and 5 of 7 answers are equal;
  the other two part at near ties.

## Run 6 - 2026-12-24 11:48

Command: as Run 5, with a projector converted here (F16, deepstack tensors included) and
`--override-kv qwen3vlmoe.n_deepstack_layers=int:3` for llama-server.

Question: is deepstack right on real weights, where the published pair has none?

Finding: 5 of 7 answers equal, off by 0.50 to 1.17; the two image descriptions part after 40 and 10 tokens. As close as
without deepstack, so the difference is the 4-bit experts' kernels, not deepstack.

## Run 7 - 2026-12-24 11:49

Command: `scripts/small_vlm_parity.py qwen2_5_omni` on the published Qwen2.5-Omni-3B, f32 on the CPU, against Transformers
(f32, CPU): text, images, two clips, a video, the video heard, two turns.

Finding: all 19 answers equal token for token, alone, repeated and together; log probabilities within 0.042; prompts equal
(25 to 952 tokens).

## Run 8 - 2026-12-24 11:57

Command: the same on the published Q8_0 GGUF pair, bf16 on the GPU (6.4 GiB).

Finding, two failures that no tiny test had:

- The projector stores one half of the patch embedding in F16 and the other in F32, and stacking the two failed. The
  fallback to MLX's layout hid that error behind a shape mismatch. Parts of unequal types now meet in F32.
- Prompts of unequal length batched after prefix cache hits failed: a padded batch (one not packed) was given positions
  without padding. `ImagePromptArgs` had the same fault, so HunyuanVL, MiniCPM-V, SenseNova-U1 and CogVLM too.

After both: prompts equal, 12 of 19 answers equal, off by at most 1.13, which is what Q8_0 against f32 gives. llama-server is
no reference for this model: it pads a clip to 30 s (778 tokens for our and Transformers' 204) and enlarges the images.

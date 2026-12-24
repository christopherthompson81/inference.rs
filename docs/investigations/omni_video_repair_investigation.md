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

## Run 9 - 2026-12-24 11:49

Command: `scripts/glm_video_reference.py`, which asks Transformers' processors (and the code GLM-5V publishes) for the frames
they take from 13 videos (1 to 80000 frames, 1 to 30 fps) and the patch grids of 6 sizes, with each model's published files;
then `videos_are_sampled_and_sized_as_published` against it, and once more for each of five breaks.

Question: which of the suspected GLM differences are real?

Finding, all of them, and one more:

- GLM-4.1V and 4.5V take 2 frames a second (600 past 5 minutes), GLM-4.6V, 4.6V-Flash and GLM-OCR 6, 2 or 1 a second by
  length up to 640, GLM-5.3-Flash 2 a second up to 2048, GLM-5V 2 a second from first frame to last. We took 32 of any video.
- GLM-5.3-Flash's video limit is 240000 tokens; the image's 8000 replaced it. Its size also depends on the frame count with
  the repeated last frame, where we used the count without.
- GLM-5V allows a frame 16384 patches, we 4096. GLM-4.6V-Flash allows a video 100352000 pixels, twice its siblings; a GGUF,
  which has no processor files, now gets that too.
- GLM-4.6V and 4.5V share a `model_type`; without a processor class (a GGUF) the text window tells them apart (131072 or
  65536), and with it `12.0 seconds` or `12`.
- The references fail on a video shorter than one sampling period; we take its first frame.

Every break fails the test: GLM-5V's limit, Flash's limit, the window rule, merged sections, and the stepping rule.

## Run 10 - 2026-12-24 12:03

Command: `a_video_file_follows_its_own_processor_section` (a video file through the chat request, a `processor_config.json` with
a video section beside a `video_preprocessor_config.json`), whole and with each of three breaks.

Finding: passes; fails with the nested section ignored, with 4.1V's sampling for 4.6V, and with 32 frames taken by ffmpeg.

## Run 11 - 2026-12-24 12:08

Command: `scripts/glm_video_parity.py` on a 6 s video (320x240, 10 fps) and two images.

| model | reference | finding |
| --- | --- | --- |
| GLM-OCR, f32, CPU | Transformers f32, CPU | 3 of 3 answers equal, off by at most 0.013; prompts 1913, 183, 210 |
| GLM-4.6V-Flash Q4_K_M, GPU | Transformers' processor | prompts equal (1913, 183, 210), the video described correctly |
| GLM-4.6V-Flash Q4_K_M, GPU | llama-server, images only | 2 of 3 equal, off by 0.40 and 0.63; the third parts at a near tie after 32 tokens, off by up to 3.0 in tokens under 0.2 % |
| GLM-OCR Q8_0, GPU | Transformers' processor | every prompt 5 tokens short: the GGUF carries a shorter template, without the empty thinking block |

## Run 12 - 2026-12-24 12:10

Command: ffmpeg's `select` with 256 to 4096 `eq(n,i)` terms on a 7 minute clip.

Question: does frame selection bear the counts the GLM samplers ask for?

Finding: every count comes back whole, 0.1 s at 640 and 1.6 s at 4096. The frames are held in memory at the file's own size,
so a long 1080p video costs about 6 MB a frame: 4 GB at GLM-4.6V's 640, more at GLM-5.3-Flash's 2048 and GLM-5V's 4096.

## Run 13 - 2026-12-24 12:15

Command: our decoding steps by hand on a made 30 minute 1080p30 clip (54000 frames, 3.5 GB).

Question: is a `select` of thousands of `eq(n,i)` terms accepted and quick enough, and what does the probe cost?

| Step | Time |
|---|---|
| counting frames with `ffprobe`, one thread | 91.4 s |
| the same with `-threads 0` | 28.5 s |
| decoding alone, no selection | 22.1 s |
| flat selection, 640 terms | 22.2 s |
| flat selection, 4096 terms (52403 characters) | 20.6 s |
| 640 terms as a search tree | 20.9 s |

Finding: the selection is free beside the decoding, so it stays flat; a tree was written and dropped. The probe was the slow
part. 4096 frame numbers of ten digits fit Linux's 128 KiB for one argument. Windows allows a command line 32767 characters,
which about 2500 terms fill.

## Run 14 - 2026-12-24 12:33

Command: `decode_video_ffmpeg` on that clip at 2 frames a second, budget 2 GiB, peak memory from `/proc/self/status`.

Question: does a budget in bytes bound a long video?

| Frames | Size | Time | Peak memory |
|---|---|---|---|
| 640, writing the input with `fs::write` | 1409x793 | 47.6 s | 6.8 GB |
| 3600, all the clip has at that rate | 593x334 | 51.8 s | 5.5 GB |

The process holds the 3.5 GB input itself. `fs::write` held a second copy of it for a while, so the input is now written from
the borrowed bytes. Before the budget these frames were 4 and 22 GB. The scaling is in ffmpeg's filter, so nothing larger is
written to disk either, and the temporary folder is empty afterwards, on errors too (it is a `TempDir`).

What the budget means by model. 2 GiB are 715 M pixels, 345 frames of 1080p, and up to there nothing changes:

| Model | Most pixels its processor keeps of a video | Budget |
|---|---|---|
| GLM-4.6V-Flash (GLM-4.6V, 4.5V, 4.1V, GLM-OCR: less) | 100 M | 2 GiB |
| GLM-5.3-Flash | 376 M | 2 GiB |
| Qwen3-VL family | 25 M | 2 GiB |
| Nemotron, 256 frames | 67 M | 2 GiB |
| Qwen2.5-Omni, Qwen3-Omni | each frame alone; a prompt their context holds is at most 134 M | 2 GiB |
| Kimi-K2.5 | each frame alone; its context of 262144 tokens holds 822 M | 2.30 GiB |
| GLM-5V | each frame alone; its context of 1048576 tokens holds 3.3 G | 9.19 GiB |

So a scaled frame is never smaller than what the processor resizes it to, for a prompt that fits the model. The last two limit
no whole video, so their budget is what fills their context. The budget is for one video, not a request. A GIF was bounded
already, at 1 GiB of raw frames; its chosen frames are now moved, not copied. Sound is refused past 2 hours: Qwen3-Omni's
context holds about 87 minutes, Qwen2.5-Omni's 22.

## Run 15 - 2026-12-24 12:35

Command: `scripts/glm_video_reference.py ... --kimi DIR`, then the tests with one fix undone at a time.

Question: does Kimi-K2.5 sample as GLM-5V does, and does each fix have a test that notices?

Finding: Kimi-K2.5 publishes the same video code: 2 frames a second from the first frame to the last, 4096 patches a frame. We
took 32 of any video. It now shares GLM-5V's sampling and answers as its processor on all 13 videos and 6 sizes.

| Undone | Test that fails |
|---|---|
| padding of a ragged batch's positions | `shorter_prompts_of_a_padded_batch_get_positions_at_their_ends` |
| the scale in the filter | `a_clip_past_the_budget_decodes_small_and_whole` |
| Kimi's sampling | `videos_are_sampled_and_sized_as_published` |
| Qwen3-MoE's head width (Run 17) | `the_cache_is_planned_at_the_configs_own_head_dim` |

## Run 16 - 2026-12-24 12:22

Command: Qwen3 0.6B in bf16. 6 texts of the docs, a 256 token prefix and then 64 positions each asked as a completion of one
token, so that all but the last few tokens are read back from the cache (93%). KLD of the top 20 against `none`.

| Cache | KLD mean | median | same top token | PPL |
|---|---|---|---|---|
| none | | | | 17.55 |
| none, f16 | 0.0002 | 0.0000 | 97.9% | 17.55 |
| q8 | 0.0014 | 0.0006 | 97.9% | 17.50 |
| q4 in every layer | 0.136 | 0.065 | 81.2% | 17.89 |
| q4 simulated | 0.145 | 0.076 | 82.0% | 18.76 |
| q3 in every layer | 0.602 | 0.338 | 62.0% | 25.79 |
| q3 simulated | 0.563 | 0.321 | 62.8% | 24.12 |
| q3, first layer at q8 (what `q3` means) | 0.232 | 0.133 | 72.9% | 18.56 |
| q3, prefix cache off, so prompts never read the cache | 0.0007 | 0.0002 | 97.9% | 17.55 |

Finding: the kernels are not at fault; rounding alone does it. Tokens at 1.00 fall to 0.00 in the simulation too. Real against
simulated q3 (0.26) is as far as real q3 in bf16 against f16 (0.26).

The kernel tests had no case at the widths offload picks (K and V at 3, or 8 and 3). Added: decoding there matches attention
over the same cache's dequantized values.

## Run 17 - 2026-12-24 12:31

Command: tiny Qwen3-Omni and Qwen3-MoE checkpoints widened to 128-wide heads (random weights, normed q and k), greedy chats of
24 tokens with the top 20 log probabilities, for each cache type. For "simulated" a temporary switch rounded K and V to the
format's values before an unquantized cache stored them: the same loss without the quantized kernels.

Question: Run 6 had Qwen3-Omni's log probabilities off by 1.2 to 6 with the default cache under expert offload, q3. Is that q3,
or a fault around it?

Finding: random weights are no measure of size: at q4 and q3 the first or second token already differs, simulated or not. What
they do show:

- q3 in one chunk or chunks of 64, and resident or with 2 cached experts: the same bits, one request at a time.
- Requests that run together differ a little more, as they do for any type.
- A prompt served from the prefix cache reads rounded rows where a cold one does not, so the same request can answer in two
  ways.
- Images, sound and video behave as text does.
- Qwen3-MoE's loader planned the cache at `hidden_size / heads` where the model uses `head_dim`: half of what Qwen3-30B-A3B
  takes, and a refusal here. Fixed, with a test.

## Run 18 - 2026-12-24 12:51

Command: the same on Ling-mini-2.0 IQ4_XS (half-rotary, normed q and k, 4 K/V heads), 64 experts cached, 4 texts of 48
positions, with the code of the branch that repairs that model.

| Cache | KLD mean | median | same top token | worst fall of a token above 0.5 |
|---|---|---|---|---|
| none, again | 0 | 0 | 100% | |
| none, 160 experts cached (the noise of moving experts) | 0.012 | 0.003 | 92.7% | 0.59 to 0.39 |
| q8 | 0.011 | 0.002 | 94.8% | 0.73 to 0.60 |
| q8 K, q4 V | 0.018 | 0.006 | 94.3% | 0.69 to 0.48 |
| q6 | 0.024 | 0.006 | 91.7% | 0.90 to 0.60 |
| q5 | 0.035 | 0.012 | 89.1% | 0.73 to 0.46 |
| q8 K, q3 V | 0.035 | 0.016 | 93.2% | 0.90 to 0.61 |
| q4 | 0.078 | 0.031 | 85.9% | 0.60 to 0.24 |
| nvfp4 | 0.162 | 0.065 | 85.9% | 0.80 to 0.02 |
| q3 K, q8 V | 0.245 | 0.088 | 81.2% | 1.00 to 0.00 |
| q3 (offload's default) | 0.264 | 0.090 | 80.7% | 1.00 to 0.00 |
| q3, 160 experts cached | 0.278 | 0.092 | 82.3% | 1.00 to 0.00 |
| q3 simulated, every layer | 0.253 | 0.124 | 80.7% | 0.81 to 0.00 |

Finding: q3's own loss again, not a fault. It falls steadily with the bits, and nearly all of it is K's. Repeats are the same to
the bit. Perplexity over 192 tokens is too coarse to show any of this.

## Run 19 - 2026-12-24 13:36

Command: every K/V cache measurement in `docs/investigations`, for the types an offloaded model's `auto` cache may take.

Question: which models may keep q3 now that the default is q8?

| Model | On record | Offload default |
|---|---|---|
| Qwen3.8-Flash-Next | PPL +0.7% at q3, q4 +1.4%, q8 +0.1%, noise near 1% (qwen4exp Run 35) | q3 |
| Qwen4 35B | nvfp4, wider than q3: KLD 0.038 on the near-BF16 model (qwen4_nvfp4_kv Run 5); one window's PPL at q3 -0.1%, noise 0.4% (vulkan_qwen4_speed Run 37) | q8 |
| Inkling 2 Mini | KLD 0.0038, 0.0040 at q8, 0.025 at q3 (inkling2_speed Run 51) | q8 |
| Nemotron Cascade 3 | KLD 0.036, 0.038 at q8, 0.41 at q3 (nemotron_cascade3 Run 11) | q8 |
| Ling-mini-2.0 | KLD 0.011 at q8, 0.26 at q3 (Run 18) | q8 |
| K-EXAONE | greedy text parts after 14 tokens at q3, 119 without (exaone Run 12) | q8 |
| Maple | KLD 0.10, 0.25 at q3 (its loader) | the model's dtype |
| Qwen3.6 35B, Nemotron Super and the rest | speed only, or nothing | q8 |

Qwen3.8 27B (no loss at q3) and Qwen3.5 0.8B (+2.6%) are not mixtures of experts, so offload never touches them.

Flash-Next's is the weakest evidence that passes: perplexity over 288 positions. The same measure did not see q3 on Ling-mini
(6.16 against 6.27, where the KLD is 0.26), nor much of nvfp4 on Qwen4 35B, its sibling. Its KLD should be measured before
this is called settled. Its loader shares code with Qwen3.5, 3.6 and Qwen4, so the rule asks for hyper-connections and its
number of layers and experts.

Sizing: the planner, the prompt chunk, the map and the pool all read the cache type from the config the choice is written
to. Two did not follow it: a cache sized to the model's context kept the unquantized size, and so did the floor of a cache
beside an expert cache that was asked for. Both are now computed after the choice. `tune` and `doctor` do not plan expert
offload.

Heads that are not a multiple of 64 wide cannot be quantized; such a model refused to load offloaded under `auto`. It now
keeps its dtype.

## Run 20 - 2026-12-24 14:57

Command: Qwen3-Omni-30B-A3B Q4_K_M served at each cache type with 24 experts a layer cached; 4 texts, 48 positions each,
one-token completions after a 256-token prefix (93% read back from the cache), against `--pa-cache-type none`.

Question: does q3 cost Qwen3-Omni what it cost Ling-mini (Run 18), and does q8 cost anything?

| Cache | KLD mean | median | p99 | same top token | worst fall of a token above 0.5 | PPL |
|---|---|---|---|---|---|---|
| none, 40 experts cached (the noise) | 0.0042 | 0.0017 | 0.041 | 95.8% | 0.64 to 0.51 | 9.083 |
| q8 | 0.0032 | 0.0010 | 0.040 | 95.8% | 0.53 to 0.43 | 9.009 |
| q6 | 0.0052 | 0.0020 | 0.047 | 97.4% | 0.76 to 0.62 | 9.046 |
| q8/q4 | 0.0079 | 0.0041 | 0.061 | 95.3% | 0.76 to 0.70 | 9.022 |
| q8/q3 | 0.0164 | 0.0099 | 0.098 | 94.3% | 0.73 to 0.56 | 9.067 |
| q4 | 0.0287 | 0.0108 | 0.572 | 94.3% | 0.84 to 0.36 | 9.238 |
| q3 | 0.0781 | 0.0336 | 0.503 | 84.9% | 0.93 to 0.27 | 9.798 |
| q3, rounded in software over a BF16 cache | 0.0677 | 0.0404 | 0.491 | 84.9% | 0.76 to 0.29 | 9.748 |

`none`'s own PPL is 9.009. q8 is within the noise; q3 is about 20 times it, and the software rounding loses as much, so
the loss is the format's and not the kernels'.

## Run 21 - 2026-12-24 14:57

Command: the same measurement on Qwen3.8-Flash-Next (UD-IQ4_XS), 48 experts cached, after 256 and 2,560 tokens of prefix
(the second is past where its sparse attention starts); the noise is `none` with 64 cached.

Question: is its q3 loss near noise, as its perplexity said (Run 19)?

| Prefix | Cache | KLD mean | median | p99 | same top token | worst fall of a token above 0.5 | PPL (none) |
|---|---|---|---|---|---|---|---|
| 256 | none, 64 cached | 0.0473 | 0.0095 | 1.190 | 88.5% | 0.72 to 0.19 | 6.094 (5.929) |
| 256 | q8 | 0.0444 | 0.0084 | 0.750 | 89.6% | 0.55 to 0.02 | 6.061 |
| 256 | q3 | 0.0827 | 0.0321 | 0.682 | 88.0% | 0.72 to 0.22 | 5.946 |
| 2,560 | none, 64 cached | 0.0176 | 0.0043 | 0.192 | 95.8% | 0.67 to 0.39 | 3.302 (3.469) |
| 2,560 | q8 | 0.0162 | 0.0049 | 0.162 | 95.8% | 0.67 to 0.39 | 3.458 |
| 2,560 | q3 | 0.0673 | 0.0188 | 0.772 | 90.1% | 0.72 to 0.09 | 3.613 |

No: q3 is about 4 times the noise at 2,560 tokens (median too), q8 is at it. Perplexity missed this as it missed
Ling-mini's. Its exception is removed, so no model takes q3 by itself, which replaces Run 19's table: q8 for every
model but Maple and latent caches. The loader's hook goes back to whether the cache is quantized at all.

## Run 22 - 2026-12-24 14:57

Command: load only, Qwen3-Omni under an emulated 19,000 MB card, at contexts and types either side of the failure.

Question: why did q8 at 131,072 tokens fail to load ("requires 6528 MB but only 6461 MB is safely available")?

The plan had 6 MB to spare and the load took about 70 MB beyond its weights (inkling2_speed and qwen4exp logs saw about
100 MB on other models). A cache sized to its context does not shrink, so the load stops. Slots come in steps of about
270 MB here, so roughly one plan in four lands that close. It is not q8's: q3 failed the same way at 120,000.

| Cache, context | Before | With 128 MiB kept |
|---|---|---|
| q8, 131072 | fails | loads, 50 cached |
| q3, 120000 | fails | loads, 80 cached |
| q8, 120000 | fails | loads, 54 cached |
| none, 65536 | loads | loads, 54 cached |

Fix: an offload plan counts 128 MiB for the load, one step of cached experts at most. A resident plan does not.

## Run 23 - 2026-12-24 15:28

Command: Qwen3-Omni decode with the reply forced to one text by a grammar, 3 texts of 200 tokens, each read while other
processes used at most one core; a planner on an emulated 19,000 MB card, or a fixed number of cached experts.

Question: is q8 slower than q3 for a reason beyond the experts it leaves room for?

| Context, prompt | Cache | Cached a layer | Decode tok/s |
|---|---|---|---|
| 32K, 1,000 | q3 | 90 (planned) | 107, 106, 111 |
| 32K, 1,000 | q8 | 84 (planned) | 91, 89, 95 |
| 131072, 8,000 | q3 | 78 (planned) | 77, 86, 79 |
| 131072, 8,000 | q8 | 50 (planned) | 52, 50, 51 |
| 16K, 8,000 | q3 | 78 | 80, 86, 79 |
| 16K, 8,000 | q8 | 78 | 73, 79, 74 |
| 16K, 8,000 | none | 78 | 83, 91, 84 |
| 16K, 8,000 | q3 | 50 | 54, 51, 52 |
| 16K, 8,000 | q8 | 50 | 52, 51, 51 |

Mostly no: at equal cached experts q8 is within 1% (50) to 8% (78) of q3, so the gap is mostly the experts. One round each; the
repeats were stopped. Earlier readings let each type write its own text beside other work, and are not used.

Flash-Next by default printed "cache type is auto (BF16)": the check that a cache can be quantized counted the sparse
attention's indexer keys, whose rows are too narrow but are never quantized, so Qwen4 and Flash-Next kept BF16. It now
counts only the layers a quantized cache covers. The comparison of its K/V in VRAM and on the host was stopped before the
host half, so no cost is stated.

## Run 24 - 2026-12-24 15:30

Decision, no run: Maple's exception goes too. It rested on q3 (KLD 0.10 to 0.25), and q8 was at the noise on every model
measured, so the loader hook that carried it is removed. Maple's own q8 loss was not measured.

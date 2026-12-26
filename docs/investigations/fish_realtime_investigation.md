# Fish Audio Realtime 1 mini (the thinker)

Streamed speech in, text out: a causal audio tower in front of a Qwen3.5-MoE text model. Its two siblings released the
same day, Cohere Transcribe 2 and Higgs Audio v3 STT, are in `speech_recognition_ports_investigation.md`, whose last
run sized this one.

## Run 1 - 2026-12-26 09:42

**Question.** What is the model made of, what of it do we have, and what does its licence ask of a program that runs it?

**Read.** `config.json`, the chat template, the safetensors headers and the licence of
fishaudio/realtime1-mini-thinker at 1c9938023; llama.cpp at 525dba565 (MIT): `tools/mtmd/models/fish-rt-a.cpp`,
`conversion/fish_realtime.py`, the mel front end and the realtime endpoint. The implementation here follows llama.cpp;
Fish's own audio code, published with the turn detector, is used only as an outside reference to run against.

**Finding.**

- Text: a Qwen3.5-MoE decoder in the usual transformers names (`model.language_model`, `lm_head`, `mtp`), the 35B-A3B
  shape with one MTP block. The class is `FishOmniModel`, which Fish's text-to-speech model shares: that one has an
  `audio_decoder_config`, this one's is null.
- Audio tower: Qwen3-ASR's and Qwen3-Omni's (three stride-2 conv2d over 100 frames, Whisper layers, two-layer projector)
  with other attention. No sinusoids but RoPE over whole heads, adjacent pairs, base 10000, the position running on over
  the whole clip; each token attends to itself and the 255 before it, so the K/V of the last 255 carry from piece to
  piece.
- Features: Whisper's log-mel, but the STFT is not centred, the samples are zero-padded to a multiple of 640 and the floor
  is fixed (-6.558402478694916), so a frame never depends on what comes after its 25 ms. One second gives 98 frames and 13
  tokens when it is the last, 100 frames and 13 tokens when 15 ms more follow.
- Prompt: every second of audio is its own `<|audio_start|>`, 13 `<|audio_pad|>`, `<|audio_end|>`. The chat template raises
  on an audio item, so the audio has to reach it as text.
- Published quants: Q4_K_M 20.6 GB with a 0.7 GB Q8_0 projector (`fish_rt_a`) from ggml-org, the MTP head in a file of
  its own.
- Licence (Fish Audio Community License 1.1): research and non-commercial use are free; commercial use only below USD
  500,000 of yearly revenue; offering the model to third parties as a hosted service needs a separate agreement whatever
  the revenue; passing on the weights or a quantization of them needs the licence text, a notice file and "Built with
  Fish Audio". It counts Fish's modeling code, configs and tokenizer as its materials, so none of them are copied here:
  the test fixtures' config, tokenizer and template are our own.

**Implies.** The port is Qwen3.5's text model as it is, Qwen3-ASR's tower with a second kind of attention, and a prompt
expansion that writes markers between seconds. What is new is the state carried from block to block.

## Run 2 - 2026-12-26 10:07

**Command.** `scripts/fish_realtime_reference.py <atd code> tiny crates/inference/tests/fixtures/fish_realtime_tiny`, then
`scripts/local_ci.sh --tests --filter='test(/fish_realtime/)'`.

**Question.** Do the log-mel, the tower and the answers match Fish's own audio code and transformers' Qwen3.5-MoE, on a
random checkpoint whose window is 21 tokens?

**Finding.** The log-mel, the block counts, the refusal of a speaking model and streamed against whole passed at the first
run. Two failures taught something:

- The last token of the clip shorter than a second was off (-0.4899 against -0.5426), nothing else. The release pads each
  block to the clip's longest, so a lone short block is not padded at all, while the short end of a longer clip is padded
  to 100 frames. We padded always, as llama.cpp's `build_conv_stem` still does. Fixed (`clip_start`); the answers then
  match too. A clip under a second therefore differs from llama.cpp in its last token.
- The UQFF round trip failed with "moe experts forward": the fixture's experts were 16 wide and the quantized kernels take
  multiples of 64. A fault of the fixture, which now has them 64 wide. A second try with two text layers failed to load:
  Qwen3.5's config wants a full-attention layer every fourth.

**Implies.** The tower follows the release, not llama.cpp, where the two differ. Next: CUDA, and breaking the stream on
purpose.

## Run 3 - 2026-12-26 10:21

**Command.** `scripts/local_ci.sh --cuda --filter='test(/fish_realtime/)'` and
`scripts/local_ci.sh --tests --filter='test(/fish_realtime/) | test(/gguf_sweep/) | test(/^model_matrix::multimodal/)'`.

**Question.** Does CUDA agree with the reference, and does the GGUF pair our converter and projector writer make answer as
the safetensors it came from?

**Finding.**

- CUDA passes: the tower, streamed against whole, and eight greedy steps for each of the four clips, within 3e-3.
- Streamed against whole on the CPU was off by 1.9e-4 with a tolerance of 1e-4. The CPU keeps K/V in f16, so a block reads
  the earlier ones rounded where a whole clip reads them exact. The tolerance is 1e-3 on both devices now.
- The recorded random checkpoint failed in the experts ("dummy does not support `gather_forward`"): the recorder answers
  yes to every name asked for, so the text model took it for an mlx export. The test support says that name is absent.
- The sweep refused the GGUF first (`rope.dimension_sections` spans 64 dimensions, expected 8): the release's config
  names no sections, and the converter then writes llama.cpp's default, which fits the released width only. The fixture
  names its own.
- The sweep also caught a fault of the change itself: asking the family table whether it knows a pair made Qwen2-VL's
  `qwen2vl_merger` an error, since another family's projector has that name. The question now compares both names.
- After the fixture was made again, the CPU's answers for one clip left the reference at the first step by 0.04. The same
  binary agrees with `INFERENCE_RS_CPU_KV_F32=1`: rounded K/V moved a random router across a tie. The test runs with f32
  K/V. The script also drew some biases without a seed, so each run made another checkpoint; it is seeded now.

All 11 tests pass.

## Run 4 - 2026-12-26 10:31

**Command.** The sweep with `INFERENCE_GGUF_SWEEP_KEEP=<dir>`, then `scripts/gguf_sweep_parity.py <dir> <llama.cpp> <build>`
and `scripts/hf_gguf_compare.py <theirs> <ours>`, with llama.cpp at 525dba565.

**Question.** Are the files ours writes the ones llama.cpp's converter writes?

**Finding.**

- llama.cpp runs our text GGUF within 1.4e-4 of our log-probabilities.
- The projector: 45 tensors, names, types, shapes and bytes equal, and the metadata equal but for `clip.chat_template`,
  which our writer adds for every family. llama.cpp's name table is as long as the tower has layers, so the two-layer toy
  needed it lengthened to map the third convolution.
- llama.cpp's text converter refuses the toy, which has no MTP layer. The text model is Qwen3.5-MoE under the converter
  already held to llama.cpp's for that class, so this was not taken further.
- The published projector's keys are the same set.

**Implies.** The pair can be trusted both ways. Next: break the stream on purpose, then the real weights.

## Run 5 - 2026-12-26 10:34

**Command.** The tower tests after each of these edits to `WhisperCausalState`, one at a time, put back after each.

**Question.** Do the tests notice a wrong K/V or a wrong window?

**Finding.**

| Break | Tower against the release | Streamed against whole |
|---|---|---|
| K/V of earlier blocks dropped, position kept | passes | fails, off by 1.23 |
| window one token too long | fails from row 21, the window's length | passes |
| state keeps one position fewer than the window | passes | passes |

A window wrong everywhere is equally wrong in both halves of the streamed test, so that test now also holds the streamed
rows to the release's. The third is no fault: with itself, a token reads one position fewer from the state than the window
has, so the state keeps one more than it needs.

Run again at 11:01 with the streamed test changed so and the third break made two positions fewer:

| Break | Tower against the release | Streamed | Answers |
|---|---|---|---|
| window one token too long | fails | fails, row 21: -0.6946 against -0.6995 | fail |
| state keeps two positions fewer | passes | fails, off by 0.014 | pass |

**Implies.** Each of the three faults (state lost, state short, window wrong) fails the streamed test by at least five
times its tolerance or against the release's own rows.

## Run 6 - 2026-12-26 10:40

**Read.** `inference_api::transcription_session`, core's `TranscriptionStreamOp`, the server's `/v1/realtime`, the C ABI's
speech streams, and llama-server's realtime conversation (`tools/server/server-realtime.cpp`).

**Question.** Does an interface we have fit audio that is fed to a chat model in blocks?

**Finding.** None does. A transcription session is owned by the transcription pipeline: it opens with a language and a
prompt, each push gives back text, and it ends in a transcript. Here a push gives nothing back; the tower's state and the
decoder's K/V grow, and an answer (thinking, text, tool calls) starts when the client asks, with sampling settings, inside a
conversation. `/v1/realtime` refuses any intent but transcription. A chat request with ever longer audio does not stand in
for it: a longer clip is another clip to the prefix cache, so every request encodes and prefills all of it again. Neither
does a clip per second: the tower's state and positions start anew with each clip.

The state itself is done, at the model's level: `AudioBlocks` cuts samples into blocks and `AudioEncoder::forward_causal`
encodes one from what the ones before it left. What it takes to reach it from outside is a public interface, to be chosen:

1. An audio turn in the engine: open one for a conversation, push PCM, then answer with a chat request's settings. Pushes
   encode and prefill as they come, so the answer starts after the last block. It holds a sequence open between requests,
   which the scheduler does not do today. The C ABI, the SDKs and a WebSocket would all build on it.
2. A realtime conversation at `/v1/realtime` (OpenAI's `session.type` "realtime"), as llama-server has. It is what clients
   of such models speak, but it is server work over option 1, not instead of it.
3. A pushed clip: push PCM into a named buffer that keeps the encoded rows, and refer to it from an ordinary chat request.
   Much smaller, and it saves the encoder's time but not the prefill's.

**Implies.** Stopped here for step 3; option 1, with 2 on top of it, is what the model is made for.

## Run 7 - 2026-12-26 11:10

**Command.** The published pair (`Realtime1-Mini-Thinker-Q4_K_M.gguf`, 20.6 GB, with the Q8_0 projector) in
`inference serve --pa-context-len 4096 --moe-expert-cache 48` on an RTX 3090 and on the CPU, and in llama.cpp's
`llama-server` on the CPU (525dba565, 8 threads), each asked for a transcript of four public English clips without
thinking: `scripts/fish_realtime_reference.py <url> ask <out> <clips>`, then `... <ours> compare <llama.cpp's>`.

**Question.** Do real weights hear speech, and as llama.cpp does?

**Finding.** Yes. The pair loaded at the first try with nothing beside it. The prompts are as long to the token in both
programs, and all three write the 11 s and the 17 s clip in the same words. Case and punctuation left aside:

| Clip | Prompt tokens, both | Words | CUDA and llama.cpp | CPU and llama.cpp | CUDA and our CPU | Same first tokens, CUDA | Their mean log-probability gap |
|---|---|---|---|---|---|---|---|
| 11 s | 190 | 22 | 1.000 | 1.000 | 1.000 | all 26 | 0.011 |
| 17 s | 288 | 69 | 1.000 | 1.000 | 1.000 | 40 of 83 | 0.020 |
| 36 s, noisy | 561 | 64 | 0.976 | 0.984 | 0.976 | 43 of 82 | 0.029 |
| 64 s, all of them | 989 | 159 | 0.972 | 0.984 | 0.969 | 86 of 199 | 0.015 |

- Greedy answers part for good at the first token two programs rank differently: a comma, "The" or "the", a full stop. Two
  of the three partings are between tokens within 0.05 of each other. The words that differ are ones the noisy clips
  leave open (a name at the end is "Perak", "Proactive" or "Parachute"), and our CPU and GPU differ from each other as
  much as from llama.cpp.
- The transcripts are a chat model's: numbers are spelled out in one clip and not in another. It is not a transcriber.
- CUDA took 7.5 GiB, 7.8 at its peak, and answered the 64 s clip in 6.3 s; our CPU took 62 s, llama.cpp's 35 s on 8
  threads. A dev build, so not a speed comparison.
- The first full run was meant for the GPU and ran on the CPU: regenerating the docs had replaced the CUDA binary. It is
  the CPU column.

## Run 8 - 2026-12-26 11:24

**Command.** `scripts/local_ci.sh --vulkan --filter='test(/^model_matrix::multimodal/)'`, then the pair with `--vulkan` and
the settings of run 7 on two of the clips, on the same card.

**Question.** Do the Vulkan kernels cover the model?

**Finding.** Yes. The matrix runs speech and text natively in f32 (off the CPU by at most 1.7e-3). In bf16 and f16 some
conversions go through the wider kernel, as for every other audio model; the gap lists of both vendors name them, AMD's
by analogy, as it was not run there. The real pair wrote the 11 s and 36 s clips in llama.cpp's very words, with the
first tokens apart by 0.006 and 0.011, in 2.7 s and 4.2 s and 9.9 GiB at its peak, 2 GiB more than CUDA for the same
settings.

**Implies.** CPU, CUDA and Vulkan are done from GGUF, and the tiny checkpoint stands for the safetensors, whose real
weights (70 GB) were not downloaded.

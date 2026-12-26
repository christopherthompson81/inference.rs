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

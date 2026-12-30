# Fish Audio Drama 3, scenes of several speakers

`fishaudio/drama-3` (revision 9718202c) as `ggml-org/drama-3-GGUF` (revision 58d8e0ba). Reference: llama.cpp at 6e5718293
(MIT). Fish Audio's Python code was not opened: what is here comes from llama.cpp, the configs, the tensor names, the model
card and the licence. Runs on an i7-10700K (AVX2) and an RTX 3090.

## Run 1 - 2026-12-30 10:36 (approximate)

Question: what is the model, and what of it do we have?

```
license   Fish Audio Community License: commercial use free below USD 500,000 of yearly revenue, no hosted speech service,
          "Built with Fish Audio" shown, no training of generative models on its speech
files     release 39.6 GB (FP8 experts), GGUF Q4_K_M 20.6 GB, mmproj BF16 3.4 GB (tower, codebooks, S2 Pro's codec)
speaks    44.1 kHz mono, 21.5 frames a second of 10 codes
```

| part | what it is | here already |
|---|---|---|
| text model | Qwen3.5-MoE of 40 layers by 2048, 256 experts, says the first code | the Qwen3.5 loader; it needed a way to read embeddings and give hidden states |
| tower | 4 + 9 layers of 2048, each mixing a code of the next frame into the state before it; the last nine say the others | `DecoderStack` a layer: partial adjacent rotation, q/k norms, a sigmoid gate on the heads' output |
| codec | S2 Pro's | `fish_s2` |

- The class `FishOmniModel` is Fish Audio Realtime's too. Realtime has an `audio_encoder_config`, Drama an
  `audio_decoder_config`; both text GGUFs are `qwen35moe` and the mmproj's projector tells them apart.
- The tower attends over the whole sequence, prompt included, with its own K/V, 4096 rows at most.
- The tower says 4096 codes for each codebook, the codec knows 1024 of nine of them: llama.cpp clamps, so do we.
- The published safetensors are not supported: they are 39.6 GB and the GGUF is the form that fits a consumer GPU.
- With the text model at 20.6 GB, the tower at 2.1, its tables at 0.3 and the codec, a 24 GB GPU needs some experts in
  host memory.

## Run 2 - 2026-12-30 10:47

Question: can llama.cpp give goldens for a tiny checkpoint?

`python3 scripts/fish_drama3_reference.py ~/Programming/llama.cpp ~/Programming/llama.cpp/build_cuda`

Yes, through `cb_eval` for the tower's layers and its own sampler. With the eos row of the head at twice its size the first
text ended after one frame; every 331st semantic row at 2.5 and eos at 1.3 make repeats (so the redraw is tested), one
utterance that ends by itself after 74 frames, and two that run to their limit. llama.cpp's tower draws nine numbers for each
row of the prompt that no frame follows, and throws the codes away, so a test has to skip as many.

## Run 3 - 2026-12-30 11:34

Question: does our model match llama.cpp on the tiny pair, on the CPU? (The ordinary CPU path with f32 K/V, not the CPU-exact one: see Run 6.)

`scripts/local_ci.sh --tests --filter='test(/^fish_drama3_tiny::/)'`

- First run: "Hybrid recurrent metadata is required". Resetting the text model's cache clears which recurrent slot the
  sequence uses; the reader installs it again after each reset.
- 11:46: states, logits, the shared layers and the rows are within 2e-5 of llama.cpp's, the last layer of the tower
  within 5e-5, speech within 3e-3 (its F16 convolutions). Two utterances of three draw other codes from some frame on.
- 11:57: with each code drawn from llama.cpp's own frames, the first utterance differs at one draw of 540: two codes with
  logits 10.40528 and 10.40527 change places. Rounding, so the text has another seed now (4). The third, with a clip,
  differs almost everywhere, though its shared layers agree: a bug of ours. The layers after the shared ones read a frame's
  codes one off where the frame is given (the clip's) and rightly where it is drawn. No plain text could have shown it.
- 11:59: with that fixed all 74 frames of the clip's speech are llama.cpp's to the last code, repeats included.
- The model loaded through the engine speaks what the one built in the test does.

## Run 4 - 2026-12-30 13:03

Question: does the tiny pair run on CUDA as on the CPU, and does the full Q4_K_M load and speak on a 24 GB GPU?

`scripts/local_ci.sh --tests --cuda --filter='test(/^fish_drama3_tiny::/)'`, then `inference serve -m <pair>` with a sentence of
19 words, and the same with a clip of 5 s.

- Tiny on CUDA: every part within 6e-3, but two utterances leave llama.cpp's at frames 2 and 8, where two codes swap. One draw
  that rounding tips makes every later frame another, so on a GPU the test judges each draw from llama.cpp's own frames, and
  allows 2 % of them to differ.
- Full, planned with a guess of 1.5 GiB beside the text model: 220 of 256 experts a layer cached, 20,998 MiB at rest. The
  sentence came at 0.47 s per second of audio. With the clip: out of memory.
- Listening check by the user of the plain sentence: works fine.
- The tiny pair used the same memory with `--moe-expert-cache` 99 and 1: its experts are F32, which the CPU has no kernel for,
  and the log says "they load resident". It proved nothing about offloading.

## Run 5 - 2026-12-30 13:08

Question: how much does a request take beside the loaded model? 96 experts cached, so that nothing runs short; a server each.

| request | process at rest | peak | over rest |
|---|---|---|---|
| a sentence | 12,614 MiB | 13,548 | 934 |
| with a clip of 5 s | 12,614 | 14,284 | 1,670 |
| with a clip of 30 s | 12,614 | 17,804 | 5,190 |
| 30 s clip and text up to the 4096 positions | 12,614 | 17,964 | 5,350 |
| 154 s of speech | 12,614 | 13,740 | 1,126 |

- The clip is what costs: the codec's encoder ran its 44.1 kHz convolutions over all 30 s at once. The prompt's length adds
  160 MiB. The encoder is causal, so it can hear in pieces of three seconds, as the decoder already speaks.
- After an out-of-memory error (503) at the automatic plan, the next two requests were answered in full and memory went back
  to 22.9 GB on the card.
- The tiny pair with Q8_0 experts gave other speech with a cache of 1 than of 99 (13.0 s and 7.7 s), so there experts do run
  on the CPU. A test compares the two.

## Run 6 - 2026-12-30 14:10

Question: does the largest request fit the automatic plan, does the real model clone a voice, and do our codes match
llama.cpp's on the CPU-exact path?

The tiny tests on the CPU and CUDA; then `inference serve` with the pair on an RTX 5080 (automatic) and on an RTX 3090 with
180 experts cached, and the speech back through Parakeet.

| request | 5080, 112 cached: peak, s a second | 3090, 180 cached: peak, s a second |
|---|---|---|
| a sentence | 14,760 MiB, 0.66 | 19,210 MiB, 0.48 |
| with a clip of 5 s | 15,624, 0.67 | 19,916, 0.52 |
| 30 s clip and text up to the 4096 positions | 15,690, 0.89 | 20,494, 0.78 |

- With the encoder hearing in pieces and 1,792 MiB kept free, nothing runs out: the 5080 ends 0.5 GiB below its size.
- Transcripts of a sentence, clones in English and French, a whisper and two speakers have no wrong word (one spelling).
  The Chinese clone was made but not transcribed.
- S2 Pro hears in pieces too: a sentence 11,396 MiB, clips of 5 s and of 30 s both 12,100.
- Parity ran on the ordinary CPU path until here, not on the CPU-exact one, and one draw of 720 differed. It still does
  there: codes 570 and 3570 both have the logit 9.471644, so they have no order. The exact test now excuses a draw between
  two codes within 2e-5 of each other and no other. The ordinary CPU and the GPUs may differ in 2 % of draws.
- Listening check by the user of the English clone, two speakers and the clip cloned: all fine.

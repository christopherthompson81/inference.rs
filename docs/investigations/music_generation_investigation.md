# Music generation: YuE2-3B and MiniMax-Music3

Songs from lyrics and a description (#1713). YuE2-3B came first, behind `/v1/audio/music`, then MiniMax-Music3 on the same
route. Runs 1 to 5 chose between them (licenses, architecture, fit, API and order) without weights, with sizes from configs,
file lists and safetensors headers read by range request. Runs 6 to 17 are YuE2, the later ones MiniMax-Music3.

## Run 1 - 2026-12-29 15:27

Question: what do the publishers' own licenses allow, for the weights and for the code?

Read: `LICENSE` and the card of `MiniMaxAI/MiniMax-Music3` (sha 1b525ccb), `LICENSE`, the card and the notices of
`m-a-p/YuE2-3B` (sha 8f24312f), and `LICENSE`, `MODEL_LICENSE`, `THIRD_PARTY_NOTICES.md` and the README of
github.com/multimodal-art-projection/YuE (1116bea7).

### MiniMax-Music3: "MiniMax-Music3 Community License", weights and code together

It is not Apache-2.0 and not CC BY-NC: conversions that say so are wrong (`chainlabs`, `Abiray`: apache-2.0; `molbal`:
creativeml-openrail-m). The official repo's metadata names no license, which is probably where the disagreement starts.

- Scope: "including the model weights, parameters, configuration files, inference code and associated documentation".
- Grant: "to use, copy, modify, merge, publish, distribute, sublicense, and/or provide copies", with the notice kept.
- Naming: "You shall prominently display "MiniMax-Music3" on the user interface of commercial product or service that
  uses the Software."
- Revenue: "separate, prior written authorization" once "the aggregate yearly revenue generated from such products and
  services [...] exceeds 20 million US dollars".
- Hosting (clause 4): whoever offers a service to third parties must "implement, maintain, test, and periodically review
  reasonable and proportionate technical and organizational safeguards" against infringing and other violating outputs.
- Use limits (Exhibit A, which MiniMax may update): among others no military use, no impersonation, and no publishing
  "without clearly and prominently disclosing that such information and/or content is machine-generated".
- Outputs: no claim of ownership and no grant either; the user carries the risk and indemnifies MiniMax.

Code: the GitHub repo (`MiniMax-AI/MiniMax-Music3`) holds a README, figures and a caption-rewriting skill, with no
license file, so nothing is taken from it. The model code is in diffusers (merged 2026-08-13, "Copyright 2026 The
MiniMax Team and The HuggingFace Team", Apache-2.0). SGLang-Omni (Apache-2.0) has another, and llama.cpp (MIT) a third.

### YuE2-3B and YuE2-Vae: weights CC BY-NC 4.0 plus a permission for individuals, code Apache-2.0

- Weights: CC BY-NC 4.0, attribution naming YuE2, the model and its repo.
- `MODEL_LICENSE` on GitHub (2026-09-16) adds what the Hugging Face copy lacks: "personal users, content creators and
  musicians acting in an individual capacity" may "generate outputs, and [...] publish, distribute, sell, license or
  otherwise monetize those outputs", and "the model licensors waive the NonCommercial restriction to the extent
  necessary".
- Companies: "does not authorize commercial use of the model weights by companies", who must ask for a license.
- Outputs: "not subject to the model weights' NonCommercial restriction solely because they were generated with YuE2".
  Credit is "optional". No "illegal, harmful, deceptive or otherwise unethical purposes" under the added permission.
- Code: Apache-2.0 (GitHub `LICENSE`). Its VAE derives from stable-audio-tools (MIT) and BigVGAN's SnakeBeta (MIT).

Implication: both can be ported from permissively licensed code, and we ship neither's weights. The docs must state both
licenses, as they do for Fish Audio and OmniVoice. MiniMax is the one a company can use; YuE2 is not. This is a reading of
the texts, not legal advice.

## Run 2 - 2026-12-29 15:29

Question: what are the stages, and which do we have?

Read: llama.cpp at 525dba565 (`tools/mtmd/models/{music3-gen,yue2-gen,snake-vae}.cpp`,
`conversion/{minimax_music3,yue2}.py`, `docs/multimodal/tts.md`), diffusers' `minimax_music3` modules, and YuE's
`nar.py`, `protocol.py`, `sampling.py`. Shapes are from the safetensors headers.

Both run at 25 frames a second, at most 9000 frames (6 minutes), and end the song themselves. Neither takes a target
length, only a cap.

### YuE2-3B (3.63 B parameters, bf16; VAE decoder 66 M, f32)

| stage | what it is | here already | new |
|---|---|---|---|
| prompt | an instruction, `[Tags]`, the style, `[Lyrics]`, the lyrics | tiktoken vocabulary reading in core and `inference-gguf` | the protocol, `qwen.tiktoken` for this crate |
| score | Qwen3 (28 layers of 2048, 16/8 heads) writes ABC notation, up to 4096 tokens; optional or supplied | `stack.rs` `Qwen3Stack`, `DecoderStack::forward_cached` | - |
| codes | the same stack, one of 32,768 codes a frame; temperature 1, top-p 0.95, top-k 100 | as above, `utils.rs` `sample_token` | penalty by count over the last 50 tokens |
| guidance | 1.0 with a score, 1.01 without; a second row only when not 1 | batched `forward_cached` | the loop |
| flow | a second set of 28 layers over noise, each reading the first set's keys and values and its own; 32 midpoint steps, two passes each, no guidance | `DecoderStack::forward_block` over the filled `StackCache`, cut back each pass as VoxCPM2 does | time embedding, solver, weight names |
| waveform | Oobleck decoder, 64 latents to 48 kHz stereo, strides 6 5 4 4 2 2, SnakeBeta | `dac.rs` `Decoder`, `weight_norm.rs`, the SnakeBeta in `qwen3_tts/codec.rs` | a layout, a SnakeBeta option, two output channels, tiles |

The flow's fixed table `latent_pos_embed.pe` is in the checkpoint. Context is 24,576 positions; a song that does not fit
is cut into chunks that do not see each other.

### MiniMax-Music3 (8.6 B + 0.65 B + 2.43 B + 79 M)

| stage | what it is | here already | new |
|---|---|---|---|
| prompt | cleaned caption and lyrics between special tokens, at most 5000 tokens | `tokenizer.json` | the cleaning rules |
| semantic code | Qwen3-8B (36 layers of 4096), 16,384 codes; guidance 1.5 over two rows, top-k 50 of the conditioned row | `Qwen3Stack`, batched `forward_cached` | the loop |
| 7 residual codes | 4 layers of 4096, learned positions, no rotation, 7 passes a frame, guidance 1.5 | `DecoderStack` with `learned_positions`; `qwen3_tts/talker.rs` `CodePredictor` is the same idea | weight names, the frame loop |
| condition | the 8 hidden states of a frame mixed by learned weights, a convolution, nearest resampling 25 to 86.13 Hz | plain layers | small |
| flow | 36 bidirectional layers of 2048, LayerNorm, gated SiLU, half of each head rotated; 30 Euler steps, guidance 1.7 | `RopeKind::Partial`, `forward_bidirectional`, or the pieces in `bidirectional.rs` | windows of 200 frames every 100, blended over 172 latents |
| waveform | DAC decoder over 2 x 64 latents, strides 8 8 4 2, 44.1 kHz stereo | `dac.rs` `Decoder` (same widths as Dia's) | a third naming layout, the 64 to 1024 projection |

The card says 32 kHz. The decoder makes 44.1 kHz (`vocoder/config.json`); the publisher's recommended server resamples
to 32, while diffusers and llama.cpp return 44.1. We should return 44.1.

Not checked: that `DecoderSpec` can express the MiniMax flow's biased MLP beside unbiased attention with its fused
`ff_in`, and that YuE2's second layer set loads by renaming alone. Both are the first thing to try in stage 2.

## Run 3 - 2026-12-29 15:30

Question: what is the smallest published form that proves each port, and does it fit?

K/V in bf16: YuE2 114,688 bytes a position, 2.63 GiB at 24,576. MiniMax 147,456, 2.81 GiB for two rows of 10,240.
"Total" adds K/V at the longest song to the weights, without activations or the CUDA context.

| form | download | weights | total | 16 GB (15.9 GiB) | 24 GB less 2 |
|---|---|---|---|---|---|
| YuE2, publisher's bf16 + VAE | 7.79 GB | 7.0 GiB | 9.6 GiB | yes | yes |
| YuE2, audio.cpp q8_0 + VAE f32 | 4.79 GB | 4.5 GiB | 7.1 GiB | yes | yes |
| MiniMax, publisher's (diffusers layout) | 28.51 GB | 22.0 GiB at bf16 | 24.8 GiB | no | no, all loaded at once |
| MiniMax, audio.cpp q8_0 parts | 13.5 GB | 12.6 GiB | 15.4 GiB | no at full length, too tight | yes |
| MiniMax, audio.cpp q4_k parts | 9.3 GB | 8.7 GiB | 11.5 GiB | yes, by estimate | yes |

The publisher measures YuE2 at 11.0 to 11.2 GiB peak on a 24 GB card and 14.08 GiB at the maximum context, so bf16 should
fit the 16 GB card, closely at the maximum. MiniMax's bf16 could run on 24 GB by loading the language model and the flow
in turn, which we do not do for speech models today.

We read audio.cpp's container already (#747), but these MiniMax files are one per part and their headers were not opened.
/mnt/data has 192 GB free. MiniMax's reference needs the 28.5 GB form, just under the 30 GB limit.

Implication: YuE2 is proven at full precision against its own code on either card. MiniMax needs quantized parts from the
start, or a CPU run for parity.

## Run 4 - 2026-12-29 15:30

Question: how should a request carry lyrics, a style and a length?

### What exists

`/v1/audio/speech` takes `SpeechGenerationRequest` (`inference-protocol/src/openai.rs`): `input`, `voice`,
`instructions`, `language`, `reference_audio`, `reference_text`, `speed`, `phonemes`, `seed`, `response_format` (WAV or
16-bit PCM), `timestamps`. The server, C ABI (`inference_speech_generation`) and SDKs all call
`Engine::speech_generation`, and the pipeline makes the whole clip in one engine step.

| server | route | lyrics | style | length |
|---|---|---|---|---|
| SGLang-Omni (both models; MiniMax's card recommends it) | `/v1/audio/speech` | `input` | `instructions` | `max_new_tokens`, in frames |
| llama.cpp | `/tts`, `/v1/audio/speech` | `[Lyrics]` inside `input` | `[Tags]` inside `input` | `n_predict` |
| LocalAI | `/v1/sound-generation` | `lyrics` | `caption` | `duration_seconds` |
| ElevenLabs | `/v1/music` | in `prompt` or a plan | `prompt` | `music_length_ms` |
| MiniMax hosted | `/v1/music_generation` | `lyrics` | `prompt` | none |
| ACE-Step | `/release_task`, polled | `lyrics` | `prompt` | `audio_duration` |
| vLLM-Omni (no lyrics) | `/v1/audio/generate` | - | `input` | `audio_length` |

There is no common standard and OpenAI has no music route. `prompt` for the style beside `lyrics` is the commonest pair
(MiniMax's own API, ACE-Step, diffusers).

### Recommendation: a new route, `POST /v1/audio/music`

```
curl http://localhost:1234/v1/audio/music -H 'Content-Type: application/json' -o song.wav -d '{
  "model": "m-a-p/YuE2-3B",
  "prompt": "Gentle acoustic pop, warm female vocals, piano and guitar",
  "lyrics": "[Verse]\nMorning light is shining through\n[Chorus]\nEvery road leads back to you",
  "max_duration": 120,
  "seed": 7
}'
```

```
HTTP/1.1 200 OK
Content-Type: audio/wav; rate=48000; channels=2
X-Finish-Reason: stop

<WAV bytes>
```

| field | meaning |
|---|---|
| `prompt` | the style: genre, mood, voice, instruments; required |
| `lyrics` | the words, with `[Verse]`-style tags on lines of their own; MiniMax refuses a request without them |
| `max_duration` | a cap in seconds, up to 360; unset, the model's own limit. The song may end sooner, and one that hits the cap is cut off there (`X-Finish-Reason: length`) |
| `seed`, `response_format` | as for speech: `wav` or `pcm` |
| `guidance_scale`, `steps` | the names the image routes use; unset, the model's own |
| `score_mode`, `score` | YuE2 only: `full`, `melody` or `off`, and an ABC score to follow in place of the model's own |
| `details` | answers with JSON instead: `{"audio": "<base64>", "content_type", "duration", "finish_reason", "score"}`, as `timestamps` does for speech |

A field the loaded model has no use for is an error, not ignored: a wait of a minute is too long to learn it was dropped.
A speech model on this route, or a music model on the speech route, is an error naming the right route.

The other surfaces take the same body: `Engine::music_generation(MusicGenerationRequest)`; C ABI
`inference_music_generation(engine, request, request_len, &blob)`, as for speech; Python
`engine.music_generation({...})`; C# and Rust likewise. Models would report the category `music`.

### Rejected

- Fields on `/v1/audio/speech` (SGLang-Omni's way). It works with no new route, but `input` would mean lyrics for two
  models and text for the rest, seven speech fields would mean nothing, and the length needs a new field anyway. Its
  merit is that MiniMax's published example would nearly work; accepting that form as well is an open decision.
- `[Tags]` and `[Lyrics]` inside `input` (llama.cpp's way): a format to learn, and text that must be escaped.
- `/v1/music` with ElevenLabs' names: their request has no lyrics field, so it would look compatible and not be.
- `/v1/jobs`: made for work that takes the GPU to itself with its own models. It fits batches of songs and progress
  later, over the same engine call, but it is not in the C ABI.

## Run 5 - 2026-12-29 15:30

Question: which first, in what steps, and what can go wrong?

YuE2 first: a quarter of the download, full precision fits both cards, its reference is Apache-2.0 and its flow is a call
the shared stack already has. The API is the same for both, so MiniMax then adds a model and no surface. The argument for
the other order is the license: MiniMax is the one a company may use.

1. YuE2 on a tiny checkpoint against the publisher's code: prompt, both decoding loops, flow, VAE; then the real weights.
2. The route, engine call, C ABI, SDKs, CLI, docs with both licenses, and stopping when the client leaves.
3. YuE2 speed and the audio.cpp GGUFs.
4. MiniMax on a tiny checkpoint against diffusers, then its q4_k parts on the GPU.
5. Later: progress, streaming by window, a web UI form.

Size, from VoxCPM2's 1170 lines of model code: about as much for YuE2, somewhat more for MiniMax. A guess.

Risks:

- One request holds its engine for the whole song. The publisher's 71 s for a 215 s song on a 4090 is with CUDA graphs,
  and nothing in our speech crate or pipeline uses them, so expect ours to be slower at first. The speech pipeline has no
  cancellation, so a dropped client would leave the GPU busy; step 2 needs one.
- YuE2's samplers differ from ours in small ways (a penalty raised to the count, guidance subtracted in bf16 before the
  softmax). They change the song, not only its last bits.
- Whole-song equality with a reference is not testable beyond the first differing draw. Parity has to be by stage with the
  codes and the noise given, and quality by ear.
- A 6-minute WAV is 63 to 69 MB, a third more as base64. We encode neither MP3 nor FLAC.
- MiniMax makes up to 8 language model passes a frame and 60 flow passes a window; its speed here is unknown.

## Run 6 - 2026-12-29 15:50

Run 4's route and Run 5's order are approved, YuE2 first; MiniMax waits, its weights too.

Command: `hf download` of `m-a-p/YuE2-3B` (7,261,441,640 bytes of weights) and `m-a-p/YuE2-Vae` (530,512,720 bytes).

Question: are these the weights the publisher lists?

Finding: the model's sha256 is the `weights_manifest.json` one (`1d55c42c...1e59e9`). The audio decoder has no manifest and
was not checked against one.

## Run 7 - 2026-12-29 15:56

Command: `scripts/yue2_reference.py --package YuE` (their package at 1116bea7, torch 2.11, transformers 5.19).

Question: does a tiny checkpoint show the mistakes a port can make?

Finding: only after tuning. With one scale for every weight the songs never ended, or all ended at once, and the places
drowned the time, so a wrong time moved the velocity by under 1%. The scales by name, a `timestep_shift` of 4, ends whose
rows of the head follow a late token's, and one song of a single step fixed it: four songs of 19, 140 (cut), 19 and 23 codes,
and every mistake tried moves a value by 3.8% (steps without their middles) to 84% of the largest.

Implication: the fixture is committed with those, and the script fails when a mistake would move less than 3%.

## Run 8 - 2026-12-29 16:03

Command: `INFERENCE_CPU_EXACT=1 cargo nextest run ... -E 'test(/^yue2_tiny::/)'`.

Question: does the port agree?

Finding: it does not load: `shape mismatch for decoder.layers.0.weight_g, expected: [256, 1, 1], got: [128, 1, 1]`. The
audio decoder's width multipliers get a 1 put before them, so its last block keeps its width where DAC's halves it.

Implication: `Layout::Oobleck` in the shared `dac.rs` says so.

## Run 9 - 2026-12-29 16:07

Command: `scripts/yue2_reference.py --package YuE --published YuE2-3B YuE2-Vae`, f32 on the CPU, 75 s.

Question: goldens of the real weights, and how much does the publisher's own dtype (bf16 on CUDA) move them?

Finding, as a part of each part's largest value: score logits 0.084, code logits 0.011, velocities 0.010 at time 1, 0.015
at 0.984 and 0.026 at 0.4, latents after 32 steps 0.026, samples of the same latents 0.0003 (the audio decoder stays f32).

Implication: the real weights in f32 do not fit the 5080, so CUDA there runs bf16 and is held to about these numbers, not to
the tiny test's.

## Run 10 - 2026-12-29 16:12

Command: Run 8's, with the fix.

Question: does the port agree, on the CPU and on the 5080?

Finding, off by a part of the largest value:

| | CPU | RTX 5080, f32 weights |
|---|---|---|
| logits | 5.5e-7 | 9.0e-5 |
| chances | 1.9e-7 | 1.3e-5 |
| velocities | 4.2e-7 | 1.9e-4 |
| audio of fixed latents | 1.8e-5 | 1.8e-5 |
| latents of whole songs | 3.0e-7 | 1.2e-4 |
| audio of whole songs | 3.2e-5 | 3.4e-3 |

Every token of the four songs is the package's, on both.

Implication: the test holds the CPU to 1e-4 and the GPU to 1e-2; the script asks each mistake to move 3e-2.

## Run 11 - 2026-12-29 16:14

Command: `INFERENCE_CPU_EXACT=1 INFERENCE_TEST_YUE2=... cargo nextest run ... --profile deep -E 'test(/^speech_published::yue2/)'`
(101 s, most of it the CPU).

Question: the same on the real weights: a given score, 50 codes, fixed noise, 32 steps.

Finding: the ids of every text agree, among them Chinese, Japanese, Korean, Russian, a combining accent and an ABC tune.

| | CPU, f32 | RTX 5080, bf16 | their code in bf16 (Run 9) |
|---|---|---|---|
| score logits | 4.9e-6 | 0.015 | 0.084 |
| code logits | 7.5e-7 | 0.008 | 0.011 |
| velocity at 1, 0.984, 0.4 | 2.5e-6 | 0.006, 0.006, 0.012 | 0.010, 0.015, 0.026 |
| latents | 1.8e-6 | 0.031 | 0.026 |
| samples of the same latents | 1.4e-6 | 1.8e-6 | 3.3e-4 |

Implication: the port is theirs, and in bf16 it strays from f32 about as far as theirs does. The deep test allows 0.05 there.
The other speech models whose shared code moved still pass: 226 tests (`_tiny` speech models, `inference-models-speech`, the
tokenizer tests of nn and core).

## Run 12 - 2026-12-29 16:27

Command: Run 10's, now with a request through the engine, on the CPU.

Question: does a song obey its request, and does a stop reach it?

Finding: passes. A tiny model set to 100 million steps, which would take hours, answers the next request within the
minute allowed after its caller is gone, and again after a cancel, whose stream ends in `canceled`.

## Run 13 - 2026-12-29 16:42

Command: Run 12's four tests, each time with one line broken.

Question: can they fail?

Finding, all as they should:

| Broken | Tests that fail |
|---|---|
| the middle of a step read at a wrong time | the comparison with the package |
| the flow never asks whether to stop | both tests of stopping |
| a request never counts as gone | the engine's test of stopping |
| only a cancel is missed, a dropped caller is not | the engine's test of stopping |

## Run 14 - 2026-12-29 17:12

Command: a CUDA build of the server on the RTX 5080, bf16, `POST /v1/audio/music` with 56 words of invented lyrics (a verse
and a chorus), two styles.

Question: does the real model write a song, in what time and memory, and does a dropped request stop?

Finding:

| Song | Length | Took | Per second of audio | Peak memory | RMS | Samples at full scale | Half seconds under -50 dB |
|---|---|---|---|---|---|---|---|
| folk, 92 bpm | 56.3 s | 15.4 s | 0.27 s | 11,062 MiB | -16.5 dB | 35 of 5.4 million | none |
| pop, 118 bpm | 37.7 s | 9.7 s | 0.26 s | 11,670 MiB | -16.4 dB | 8 of 3.6 million | 2.7% |

Loaded, the model takes 8,210 MiB. Both songs ended themselves; one asked for at most 10 s ended with `length`. The two
channels differ (side level about -21 dB). The folk song's score asks for 92 quarter notes a minute, as its style does.
After a client left 3 s and 12 s into a song, a one-second song was answered in 0.29 s and 0.24 s.

## Run 15 - 2026-12-29 17:21

Command: Qwen3-ASR-1.7B and Parakeet TDT 0.6B v3 over both songs, through `/v1/audio/transcriptions`; then the publisher's
example song, uncut.

Question: are the lyrics sung, and what does a whole song take?

Finding: both recognizers are 2 words of 56 off on the folk song and 1 on the pop song. The example ran 213.4 s, took
76.3 s and peaked at 11,382 MiB; the publisher gives 71 s and 11.0 to 11.2 GiB for one of 215 s on an RTX 4090.

Implication: it sings what it is asked, near the publisher's speed and memory. Nobody has listened: how it sounds is not
known. Songs near the 360 s limit and guidance on the real weights were not run.

## Run 16 - 2026-12-29 17:26

Command: `scripts/local_ci.sh --bindings`, then the Python package over its CPU library and the real weights.

Question: do the bindings write and cancel a song?

Finding: the binding tests pass (59, 2 skipped; the C# checks too). In Python a 5 s song came as `audio/wav; rate=48000;
channels=2`, a stream canceled after 2 s ended with `canceled` at 2.08 s, one left alone ended with `done`, and
`max_duration` 500 was refused. The 5 s song took 370 s: this model is not for a CPU (a dev build, 8 cores' worth of load).

## Run 17 - 2026-12-29 17:53

Command: `yue2_tiny` with prompts that all but fill the context, with and without the check for them.

Question: what do the longest prompts do, and the shortest song?

Finding: two panics. A prompt that leaves under 5 positions panicked the engine (`chunk size must be non-zero`), and so did
any song of one code in a dev build: a transposed convolution of one step computed its length through a negative number,
which a release build wraps around and gets right. With both fixed, the longest prompt that fits sings one code and five,
each of 1 to 6 tokens more is refused as the request's error, and the engine answers after each.

The places of the latents hold for the published config: a part has at most (24576 - 3) / 2 latents, and there are 24576.

## Run 18 - 2026-12-29 18:46

Command: `scripts/minimax_music3_reference.py --diffusers DIR` (diffusers `a3159a156`, Apache-2.0), then `minimax_music3_tiny`
with `INFERENCE_CPU_EXACT=1` on the CPU and the RTX 5080.

Question: does each stage of our MiniMax-Music3 give what diffusers gives, on a tiny checkpoint of random weights?

Read: diffusers' `minimax_music3` pipeline, transformer and autoencoder, and llama.cpp's `music3-gen.cpp` (MIT) beside it.
Nothing of the publisher's repository, which has no license.

Finding, as a part of the largest value:

| Stage | CPU | CUDA |
|---|---|---|
| texts, prompt ids, the row that asks nothing | equal | equal |
| logits of both decoders, three given frames | 1.3e-6 | 5.7e-4 |
| states | 4.9e-7 | 2.6e-4 |
| condition of the flow | 3.2e-7 | 2.2e-7 |
| one evaluation of the flow, three times | 7.9e-7 | 2.9e-4 |
| decoder of the latents | 4.1e-6 | 4.2e-6 |
| latents of four songs, up to three windows | 9.5e-7 | 8.1e-4 |
| sound of the four songs | 2.8e-6 | 2.3e-4 |

The songs' codes are equal on the CPU. On CUDA one song of 205 frames parted from it: two codes all but tie there (1.5e-6 of
the logit). So the CUDA check gives it the reference's codes and asks that each is the likeliest, within the tolerance.
The smallest mistake the script tried moves a value by 9.4e-2, and the CUDA tolerance is 5e-3.

A prompt of 115 tokens with 330 frames asked for was refused by ours (the tiny context has 400 positions) where diffusers
goes past it, as it checks no such thing; the fixture asks for 280.

audio.cpp's package of the same weights loads from its five GGUFs. In F32 its song is 2.3e-4 off the checkpoint's in 16 bits
(another matrix product), in Q8_0 0.64: with random weights the rounding changes the codes.

## Run 19 - 2026-12-29 19:06

Command: `scripts/minimax_music3_reference.py --diffusers DIR --published DIR`, then
`speech_published::minimax_music3_sings_as_in_diffusers`, one after the other, both in f32 on the CPU.

Question: do the published weights give the same in both, in full precision?

Finding: the prompts of five texts are equal, by our tokenizer, by the `tokenizers` package and by diffusers' own. For nine
frames that diffusers drew from an invented verse and chorus, as a part of the largest value:

| Stage | Off by |
|---|---|
| logits of the Qwen3, and which codes guidance leaves | 8.2e-6, equal |
| logits of the small decoder, seven a frame | 2.1e-5 |
| states | 8.9e-7 |
| condition of the flow | 3.5e-6 |
| one evaluation of the flow, three times | 2.0e-6 |
| latents after two steps | 1.6e-6 |
| sound | 1.1e-5 |

The reference took 100 s and 51 GB (its parts loaded in turn), ours 105 s and 74 GB (all at once).

Implication: whatever a song sounds like is the weights' and the sampling's doing, not the port's. Eight frames are a third
of a second in one window; the joins of windows are checked on the tiny checkpoint only.

## Run 20 - 2026-12-29 19:25 and 19:41

Command: a CUDA build of the server on the RTX 5080 with audio.cpp's `q4_k` package (revision `46fe77f8`, checksums as
published; the condition encoder and the vocoder are F32), `POST /v1/audio/music` with the lyrics and styles of run 14, then
YuE2's example lyrics with no limit given.

Question: does our reader take the package, and does it write songs, in what time and memory?

Finding: it loads as it is, in 9,554 MiB.

| Song | Length | Took | Per second of audio | Peak memory | RMS | Samples at full scale | Half seconds under -50 dB |
|---|---|---|---|---|---|---|---|
| folk | 73.7 s | 65.8 s | 0.89 s | 13,464 MiB | -16.3 dB | none | 1.4% |
| pop | 35.0 s | 29.8 s | 0.85 s | 13,656 MiB | -15.6 dB | 6 | none |
| the example | 211.3 s | 196.9 s | 0.93 s | 13,336 MiB | -16.9 dB | 11 | none |

All three ended themselves; one asked for at most 10 s ended with `length`. The channels differ (side level -15 to -20 dB).
The pop song in one step instead of 30 took 14.1 s, so writing it is 47% of its time. After a client left 3 s and 12 s into a
song, the next, of a second, was answered in 0.39 s and 0.36 s.

audio.cpp's README gives 1.35 times real time on an RTX 5090; ours is 1.07 to 1.17 times on the 5080. Not the same card,
and theirs was not run.

## Run 21 - 2026-12-29 19:57

Command: Qwen3-ASR-1.7B and Parakeet TDT 0.6B v3 over the three songs.

Question: are the lyrics sung?

Finding, in words off of 56:

| Song | Qwen3-ASR | Parakeet |
|---|---|---|
| folk | 3 | 17 (it stops before the last two lines, which Qwen3-ASR hears) |
| pop | 1 | 3 |

The example is in Chinese, which Parakeet does not read; Qwen3-ASR is 55 characters off of 391, and heard 424: the
chorus seven times where six are written. Nobody has listened: how it sounds is not known.

## Run 22 - 2026-12-29 20:01

Command: `minimax_music3_tiny` on the CPU and CUDA, with the code broken one way at a time.

Question: do the tests see it?

| Broken | Tests that fail |
|---|---|
| the room is one frame too many | the longest prompts |
| the flow never asks whether to stop | both tests of stopping |
| the gate and the values are the same half | the comparison with diffusers |
| a window's first latents are not led to the last one's | the comparison with diffusers |
| the leading frame is sung | the comparison, and stopping anywhere |
| both halves of a package's tensor are the first | the package against the checkpoint |

## Run 23 - 2026-12-29 22:44

Command: YuE2-3B and the 4-bit MiniMax-Music3 GGUFs served on the RTX 5080, one song of at most 40 s each from
`/v1/audio/music/stream`; then a client that leaves two seconds or two steps in, and the next song of 1 s.

Question: what does a listener see of a real song, how long is the stream silent, and does leaving stop it?

Finding:

| | YuE2 | MiniMax-Music3 |
|---|---|---|
| song | 40.0 s, cut | 20.1 s |
| written | by 8.5 s, 41 events | by 6.2 s, 22 events |
| rendered | by 11.7 s, all 36 steps | by 17.2 s, all 155 steps |
| longest silence | 3.95 s (its score) | 0.38 s |
| next song of 1 s, left while written | 4.16 s | 0.79 s |
| next song of 1 s, left while rendered | 4.18 s | 0.84 s |

YuE2's next song writes a score of its own first, which is most of its 4 s.

A first try seemed to hang for 300 s: the script read the socket past the end of the answer. The server had sent it all.

## Run 24 - 2026-12-29 22:52

Command: the tiny models' tests and the route's, with the code broken one way at a time.

Question: do the tests see it?

| Broken | Tests that fail |
|---|---|
| seconds are told of every code | both models' progress, the route |
| a step of YuE2's flow is not told | YuE2's progress, the route |
| a window of MiniMax-Music3's sound is not told | its progress |
| MiniMax-Music3's card has a guidance of 1 | its card against its songs |
| YuE2's card has another first score mode | its card against its songs, the route |
| MiniMax-Music3's card says it sings no words | its card against its songs |
| a song goes on when its listener leaves | both models' cancel, the route |

## Run 25 - 2026-12-29 22:56

Command: YuE2-3B on the CPU, the first 50 s of its stream, in which it writes its score.

Question: does something reach the client while the model has nothing to tell?

Finding: the first event at 0.0 s, then a keep-alive comment at 15, 30 and 45 s.

## Run 26 - 2026-12-30 01:27

Command: the web UI's Music tab in a muted Chromium, over YuE2-3B and the 4-bit MiniMax-Music3 GGUFs on the RTX 5080,
songs of at most 30 s.

Question: does the tab show what the models tell, and does its Cancel reach the server?

Finding:

- The GPU goes from 80-95% busy to 0% after Cancel, while either model writes and while MiniMax-Music3 renders, and also
  when the tab is left.
- The seed the page picked repeats YuE2's song byte for byte. An edited score is sung without a score being written.
- `/v1/audio/music/stream` does not tell the seed it used, so the page picks one for every song.
- A first try listed no models: the scan of a model folder does not follow a link to a directory.

## Run 27 - 2026-12-30 01:30

Command: the page's reader of server-sent events over one event of 92 MB in pieces of 64 KB, which is a song of six
minutes, in Node.

Question: does the last event of a long song hold the page up?

Finding: 27.8 s as it was, searching all it had read again after every piece; 0.08 s when the pieces are joined once, at
the event's end.

In the browser after it, a YuE2 song of 204 s (39 MB of WAV) took 67.6 s, was playable 1.8 s after its last step, and
reopened from the history byte for byte.

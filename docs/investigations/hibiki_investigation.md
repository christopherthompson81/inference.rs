# Hibiki: French speech into English text and speech

Kyutai's Hibiki 1B from llama.cpp's pair of GGUFs. The references are llama.cpp's library (525dba565) and the protocol for a
file in Kyutai's own MIT-licensed runner. The clips are synthetic French speech made with Kokoro: a weather report (9.4 s) and
a market scene (14.3 s).

## Run 1 - 2026-12-30 20:23 (does it translate?)

Question: does the backbone with the codec's encoder give the English of a clip? Command: `inference serve` on the pair,
RTX 5080, `/v1/audio/translations`.

- Both clips are translated correctly, in 2.4 and 3.2 s. `/v1/audio/transcriptions` refuses.
- The text began with `<s>`: control tokens were written out. They are skipped now.
- The first clip's opening "Hello everyone" was missing. A bug, or sampling? See runs 2 to 4.

llama.cpp only streams live. Kyutai's runner has a protocol for a file, used here: the first frame is read twice, one frame of
the "no code" entry follows the clip, then silence until the model ends.

## Run 2 - 2026-12-30 20:25 (greedy, against llama.cpp)

Question: with sampling off, are the tokens the same? Command: a small program over llama.cpp's library, and ours with the
file protocol turned off (llama.cpp has none), 180 steps.

- The text is the same at every step. But greedy text is "Hello" and then pauses, so the audio is near silence: it agrees
  (correlation 0.999, 16-bit rounding), and proves little about speech.

## Run 3 - 2026-12-30 20:28 (how often is the greeting lost?)

Question: is the missing greeting the seed's? Command: 12 seeds, for each of three ways to begin a clip.

| Beginning | Greeting | The other three sentences |
|---|---|---|
| Kyutai's (first frame twice) | 9 of 12 | 12 of 12 |
| first frame once | 11 of 12 | 12 of 12 |
| a second of silence first | 11 of 12 | 12 of 12 |

It is sampling. llama.cpp's sampled runs (two seeds) both had it. 9 against 11 of 12 on one clip does not tell the ways
apart, so Kyutai's stays.

## Run 4 - 2026-12-30 20:45 (the speech itself, against llama.cpp)

Question: are the codes and the audio the same while it really talks? Command: both programs given the text tokens of one
sampled run, the codes greedy; 170 steps.

- The likeliest text token agrees at 169 steps on the GPU in bf16, 168 in f32, 167 on the CPU.
- The audio was the same to frame 54 and then parted. In f32 our CPU and GPU agree with each other up to frame 116.
- Near the parting two codes led their runner-up by 0.0022 and 0.0111. Taking the runner-up of the second, the audio followed the
  reference to frame 63, where another near-tie waited. Seven such swaps (leads of 0.0206 at most, of 1,344 codes) give all 168
  frames of the reference's speech.
- Dead end: swapping the smallest lead first and keeping it. It was the wrong one of the two.

So the differences are ties broken by rounding, and the port is right.

## Run 5 - 2026-12-30 20:50 to 20:54 (devices, and a clip past 90 s)

Command: text and `wav` on each device; the speech transcribed back with Parakeet.

| Device | Clip | Time | Heard back |
|---|---|---|---|
| RTX 5080 | 9.4 s | 2.4 s | the text |
| RTX 3090 | 9.4 s | 2.2 s | the text |
| Vulkan (5080) | 9.4 s | 2.3 s | the text |
| CPU (i7-10700K, dev build) | 9.4 s | 38 s | the text |
| RTX 5080 | 128 s, two pieces | 23 s | all but two sentences |

- The first "Vulkan" run took the CPU's 38 s: it was on the CPU, as Vulkan is only used with `--vulkan`.
- The two sentences missing from the long clip are in the speech: the same 14 s cut out and transcribed alone has them.
  Parakeet skipped them, not Hibiki.
- The wording differs between devices: the draws are the same, the rounding is not.

Not run: the 2B, whose files were not downloaded.

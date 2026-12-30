# Does a made-up voice last from one paragraph to the next?

The web UI's Text to speech tab speaks each paragraph with a request of its own. A model asked without a voice or a clip
makes a voice up, so the question is whether it makes up the same one each time, whether a fixed seed helps, and what
does if not.

Measured, not listened to:

- the cosine between the speaker embeddings (WeSpeaker ResNet34-LM, on 16 kHz audio with the silence trimmed) of two
  paragraphs read in one reading, averaged over the pairs;
- the spread of the paragraphs' median pitch (pYIN), in semitones.

The text is six invented paragraphs: a heading of 22 characters, four paragraphs of 122 to 170, and one of 13. The figures are over
the four long ones, since an embedding of a second of speech is mostly noise: a preset Kokoro voice agrees with itself at
0.90 over the long paragraphs, and at 0.68 to 0.76 once the two short ones count. Each condition ran three times, seeds
11, 22 and 33 where one is fixed. All on an RTX 3090 through `/v1/audio/speech` with the weights as released, but for
Qwen3-TTS, a Q8_0 GGUF.

## Run 1 - 2026-12-29 17:11

Command: a script that loads each model into `inference serve` and asks for the six paragraphs under each condition, for
Kokoro (preset voices, the ceiling), ZONOS3-Mini and Qwen3-TTS 1.7B VoiceDesign.

Question: does the voice hold with no seed, with one seed for every paragraph, and when the other paragraphs are cloned
from one of them?

| Model | Condition | Cosine, three readings | Lowest pair | Pitch spread, st |
| --- | --- | --- | --- | --- |
| Kokoro | a preset voice | 0.90 0.91 0.92 | 0.88 | 0.5 to 0.6 |
| ZONOS3-Mini | no seed | 0.35 0.20 0.25 | 0.09 | 4.8 to 11.5 |
| ZONOS3-Mini | one seed | 0.24 0.51 0.21 | 0.10 | 5.2 to 12.0 |
| ZONOS3-Mini | cloned from the heading | 0.78 0.32 0.74 | 0.10 | 1.4, none, 1.9 |
| ZONOS3-Mini | cloned from the first long paragraph | 0.87 0.85 0.89 | 0.82 | 0.4 to 1.4 |
| Qwen3-TTS VoiceDesign | one description, no seed | 0.38 0.26 0.30 | 0.13 | 2.1 to 4.6 |
| Qwen3-TTS VoiceDesign | one description, one seed | 0.41 0.47 0.41 | 0.23 | 0.5 to 3.7 |

Cloning from the heading failed outright in the second reading: a paragraph of 122 characters came out 0.4 s long and one of
164 characters 1.5 s, with no pitch found in either.

What it implies: a made-up voice does not last, and a fixed seed does not keep it. The seed fixes the noise, but another
text takes it elsewhere. Cloning the others from one long paragraph holds the voice about as well as a preset. A heading
is too short to clone from. A description alone does not hold Qwen3-TTS's voice, and that checkpoint takes no clip.

## Run 2 - 2026-12-29 17:18

Command: the same script for VoxCPM2, with two conditions more: the clip's words sent beside the clip, and a description
with one seed.

Question: does another model that makes voices up behave the same, and are the clip's words worth sending?

| Condition | Cosine, three readings | Lowest pair | Pitch spread, st |
| --- | --- | --- | --- |
| no seed | 0.08 0.05 0.16 | -0.07 | 11.4 to 17.6 |
| one seed | 0.19 0.18 0.30 | 0.01 | 2.7 to 3.7 |
| one description, one seed | 0.77 0.76 0.71 | 0.62 | 4.7 to 7.1 |
| cloned from the heading | 0.71 0.70 0.72 | 0.61 | 0.5 to 3.9 |
| cloned from the first long paragraph | 0.89 0.91 0.91 | 0.88 | 1.1 to 4.4 |
| the same, with its words | 0.89 0.92 0.92 | 0.89 | 1.2 to 4.0 |

What it implies: the same. The words add nothing the measure can see here, and VoxCPM2 refuses `instructions` beside them,
so they are not sent. The pitch still moves by up to 4 semitones in a cloned reading while the embeddings agree; that is
within how one voice reads different sentences for this model, or a drift the embeddings miss, and this does not say which.

## What the tab does

- A model that makes voices up and can clone speaks first the paragraph nearest 150 characters, then the others from its
  audio. The clip is kept with the reading, so a paragraph edited later gets the same voice.
- A paragraph that comes out shorter than a second is not cloned from.
- A model that makes voices up and cannot clone (Qwen3-TTS VoiceDesign, Dia) gets a line saying that the voice may change
  between paragraphs. Nothing tried here holds its voice.

Not tried: one request for the whole reading, cut at its paragraphs afterwards; Dia, which is not on this machine.

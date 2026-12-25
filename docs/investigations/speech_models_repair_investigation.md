# Speech model repair: OmniVoice, Pocket TTS, Chatterbox, WavTokenizer with OuteTTS

The four were merged against synthetic tests alone. Question for each: does it speak from its published checkpoint, and
does it speak what the authors' code speaks?

## Run 1 - 2026-12-23 16:55

Question: what do the published checkpoints hold, and what does our code read?

Command: safetensors headers fetched by range (`k2-fsa/OmniVoice`, `kyutai/pocket-tts-without-voice-cloning`), the
authors' code at its current head, transformers 5.19's `HiggsAudioV2TokenizerModel`.

Finding (OmniVoice):

- `audio_embeddings.weight` and `audio_heads.weight` are one `[8200, 1024]` table each; ours asked for eight of each.
  Config keys are `num_audio_codebook` and `rope_parameters.rope_theta`; ours read others.
- Text was fed as raw bytes. The reference tokenizes with the Qwen2 tokenizer, the style tags apart from the text and
  every nonverbal tag alone.
- Guidance: reference `log_softmax(c + g (c - u))`, ours `u + g (c - u)`, one step of guidance weaker. Schedule: shifted
  linear time in the reference, a power law here. No penalty for the finer codebooks here. The unguided pass is the
  target frames alone; ours put a text id before them.
- The codec's weights are a second file in `audio_tokenizer/` that the loader never fetched, and ours had no HuBERT, no
  semantic encoder and no DAC encoder, so a clip could not be read either.
- The duration estimator's weights were invented.

Implication: nothing of the module but the Qwen3 shape is worth keeping. Rewrite over `DecoderStack`, with Dia's DAC
decoder generalized to transformers' names.

Finding (Pocket TTS): the repo with the voice cloning weights is gated and the token here has not accepted its terms.
The ungated one has the same model without the speaker encoder's projection, plus voices already encoded.

Implication: cloning from a clip can only be checked on a tiny checkpoint.

## Run 2 - 2026-12-23 18:01

Question: does the rewritten OmniVoice match its authors' code on a tiny checkpoint, part by part?

Command: `scripts/omnivoice_tiny_reference.py --package <checkout>`, then
`scripts/local_ci.sh --tests --cuda --filter='test(/^omnivoice_tiny::/)'`.

Finding:

- The first run was wrong by 0.2 of a log-probability. Layer by layer against a replica of the forward pass: the inputs to
  layer 0 were equal, what its attention gave was not. `DecoderStack`'s attention chose whether to swap heads and tokens
  back by whether there was a mask, not by whether there was more than one token, so a pass with no mask over many tokens
  scrambled the heads. Only `forward_bidirectional` makes such a pass: OmniVoice, and the masked diffusion models
  on the shared stack (Dream, LLaDA-MoE, RND1; LLaDA has its own attention). Their tiny tests only run a forward pass, and
  passed before and after.
- After it: log-probabilities within 5e-7 (CPU) and 6e-5 (CUDA) of the largest, the codec within 6e-7, speech within 7e-5.
- Codes: equal on the CPU but for the long text, 0.4% of whose codes differ. The reference's own margins, printed for every
  code it commits, explain it. In the first piece the one code that differs (codebook 3, frame 242) was chosen by 2.4e-6
  over the code ours took (634, 923). The other two pieces are read after the first, so their scores move too: they differ
  first where the reference's margins are smallest (736 over 699 by 5e-4, 815 over 574 by 1e-5, 736 over 482 by 4e-5), and
  a code committed early changes others in its frame. CUDA adds 830 over 881 by 2.5e-5 in the first text and 877 over 970
  by 9.5e-5 in the long one.
- Mistakes tried in the reference change 19% to 100% of the codes, ids or samples; the test allows 2%.

Implication: near ties, not a fault. On to the published weights.

## Run 3 - 2026-12-23 18:22

Question: does the published OmniVoice say what its authors' code says, and does its default sampling speak clearly?

Commands: `scripts/omnivoice_tiny_reference.py --package <checkout> --published <checkpoint> --clip <wav> <text>`;
`INFERENCE_TEST_OMNIVOICE=<checkpoint> scripts/local_ci.sh --tests --cuda --filter='test(/^speech_published::/)'`;
`inference serve` with `/v1/audio/speech`, transcribed back by `inference serve -m nvidia/parakeet-tdt-0.6b-v3`.

Finding, six utterances (short, numbers with a voice design, German, Chinese, 340 characters in three pieces, cloned), F32,
32 passes, the same noise:

- CPU: four of the five short ones have every code equal, the fifth 98%. Decoded from the reference's codes, the largest
  difference of a sample is 1e-3 of the largest (2e-3 for the long one). The clip's codes: 98.3% equal; the authors' code
  gives itself 98.5% between CPU and CUDA.
- CUDA: every code equal in one, 3% to 22% differ in the other short ones, up to 81% in the long one. Not a fault of the
  port: with its attention in f16, as our CUDA kernel's is, the authors' code differs from its own F32 run by the same parts
  (0, 21%, 27%, 0, 3%, and 32% to 79% in the long one). Each pass picks the codes the next one reads, so a rounding grows.
  The test holds one pass of the CUDA run to the CPU's instead of the codes.
- Default sampling, BF16 on CUDA: English, numbers, French, German, a cloned voice and 31 s of speech in three pieces all
  transcribe back word for word (numbers as words). "Hello there." with no language or voice was noise or silence for
  every seed; so it is in the authors' code (4 seeds, F32 and F16: never the words), while "Good morning." works in 6 of 8.
  With a voice design it is right for 3 of 3 seeds.
- Speed (dev profile): RTF 0.09 to 0.16 on an RTX 3090 (cloning 0.27, a short clip), 10.6 on a desktop CPU (30 cloning).

Implication: OmniVoice is listed. An utterance of only silence is an error, not an empty file.

## Run 4 - 2026-12-23 18:41

Question: does the attention fix of Run 2 leave every other model alone?

Command: `scripts/local_ci.sh --tests --cuda` over the speech, decoder, drafter and Gemma tests.

Finding: no. The fix swapped heads and tokens back for every pass of more than one token, and
`gemma3_tiny::gemma3_paged_prompt_past_the_window_matches_the_non_paged_one` failed on CUDA, each time by the same amount
(log-probabilities off by up to 0.013). The paged cache already gives its output tokens first when there is no mask, which
is what a later piece of a long prompt has, so that prompt was swapped twice.

Implication: the swap belongs to the pass with neither a mask nor a cache, the only one that lacked it. Moved there; the
old condition is back for all others.

Rerun after moving it: 964 tests pass on the CPU and 1011 in the CUDA suite (every decoder, drafter, paged-cache and speech
test), the Gemma one among them.

## Run 5 - 2026-12-23 18:57

Question: does the rewritten Pocket TTS match its authors' code on tiny checkpoints of two releases, part by part?

Command: `scripts/pocket_tts_tiny_reference.py --package <checkout>`, then
`scripts/local_ci.sh --tests --cuda --filter='test(/^pocket_tts_tiny::/)'`.

Finding:

- The old module took a count of frames and never saw the text; it neither fed a frame back nor drew noise, and its codec
  was one transposed convolution. Nothing of it was kept. The Mimi codec is now one module that Qwen3-TTS runs on too;
  Qwen3-TTS's own goldens hold unchanged.
- First run: the second sentence of a text was wrong by 1.0 while the first was right to 1e-6. The authors' code draws a
  frame's noise before it checks for the end, so each sentence uses one draw more than it has frames.
- The latents were off by 0.08 with the default f16 key/value cache on the CPU and by 1e-5 with an f32 one. The tests use
  the f32 cache; the engine keeps the default.
- After both: CPU latents within 1.8e-4, samples within 6.3e-4, the cloned voice's state within 2.5e-6, the codec within
  5e-6. CUDA: codec 5e-6, the clip 1.5e-4, the first frames within 5e-3; over a whole sentence of the tiny model the f16
  attention grows to 0.04, since each frame is fed back. Mistakes tried in the reference change 0.2 to 1.5.

Implication: on CUDA the tests hold the codec, the clip and each sentence's opening, on the CPU everything.

## Run 6 - 2026-12-23 19:11

Question: do the published checkpoints speak as their authors' code does?

Command: `scripts/pocket_tts_tiny_reference.py --package <checkout> --published <folder>`;
`INFERENCE_TEST_POCKET_TTS=<folder> scripts/local_ci.sh --tests --cuda --filter='test(pocket_tts_speaks)'`.

Finding, the largest difference over the largest value, same noise:

| text | CPU latents | CPU samples | CUDA opening | CUDA latents |
|---|---|---|---|---|
| english, short | 3.7e-6 | 1.9e-5 | 3.3e-4 | 3.3e-4 |
| english, numbers and punctuation | 1.5e-5 | 6.6e-5 | 3.5e-4 | 5.1e-3 |
| english, long, 4 chunks | 6.2e-4 | 7.7e-3 | see below | see below |
| english_2m_2026-10 | 5.2e-6 | 6.5e-5 | 8.6e-4 | 9.6e-4 |
| french | 1.5e-3 | 8.3e-3 | 1.5e-3 | 0.14 |

The CPU has every count of frames right. On CUDA the third chunk of the long text ends one frame early (115, not 116), and
the last then takes other draws. With its attention in f16 the authors' code drifts from its own f32 run as far: 0.12 to
0.20 in the last three chunks of the long text (samples by 1.2), 0.03 in the French one (samples by 0.87).

Implication: rounding, as with OmniVoice. The CUDA test stops at a chunk of another length.

## Run 7 - 2026-12-23 19:19

Question: does default sampling speak clearly in each language and size, and how fast?

Command: `inference serve -m <folder>` with `/v1/audio/speech`, transcribed by `inference serve -m nvidia/parakeet-tdt-0.6b-v3`.

Finding:

- English, numbers, 28 s of speech, French: word for word on the CPU and CUDA but for one word on CUDA ("year" for "or").
  One sentence each of German, Italian, Portuguese, Spanish and Dutch is right too (one Dutch word heard as a
  homophone), and of french_24l, english_2026-01 and the 18m, 7m and 2m sizes, both heads.
- `english_drifting_26-09` cannot be loaded: the repository has no tokenizer for it.
- Speed (dev profile): RTF 0.055 to 0.08 on an RTX 3090 and 0.26 on a desktop CPU for english; 0.04 on both for
  english_2m_2026-10. The first CPU timing gave 1.2 to 4: other builds were running.
- Cloning from a clip is checked on the tiny checkpoint alone: the ungated repository has no voice encoder and rejects a
  clip, and the gated one's terms were not accepted here.

Implication: Pocket TTS is listed. Chatterbox and WavTokenizer with OuteTTS are not started; both stay unlisted.

## Run 8 - 2026-12-23 20:42

Question: do Chatterbox's parts, rewritten to the published layout, match Resemble AI's code on tiny drawn checkpoints?

Command: `scripts/chatterbox_tiny_reference.py` with checkouts of `chatterbox`, `s3tokenizer` and `perth`, then
`scripts/local_ci.sh --tests --cuda --filter='test(/^chatterbox_tiny::/)'`.

Finding:

- The old module read text as bytes, gave T3 a zero speaker, ran it without a cache, and had stand-ins for S3Gen, the S3
  tokenizer and CAMPPlus. No tensor name of them is in the checkpoint. All of it is replaced.
- What existed and now serves: the shared decoder for T3 (its cached forward takes a batch now, for guidance), HuBERT's
  attention, Parakeet's relative-position attention, Kokoro's STFT, inverse STFT and LSTM, ECAPA's batch norm, Whisper's
  log-mel, the Snake and weight-norm code. No CAMPPlus or Kaldi filterbank existed. The WeSpeaker and WavLM under
  `diarization/diarizen` are stand-ins themselves (fed zeros) and could not serve. Mimi and DAC are other codecs.
- Dead ends of the fixture: the upsampling encoder has 512 written into it, so shrinking the model needs a patch; T3 may
  say ids the speech table does not hold and the authors' code then crashes, so the tiny table is cut; both T3s need
  conditions of their own, since the authors' code keeps the prompt's embedding in them; loud samples saturate and hide
  mistakes.
- The authors resample clips with soxr. The script replaces it by a polyphase filter on both sides, so a real clip's
  voice differs from theirs by the resampler.
- CPU: ids and greedy tokens equal, speaker 3e-7, x-vector 2e-6, mels 1e-6, logits 2e-6, samples 1.4e-3. Mistakes tried
  in the reference move a value by 0.086 or more.
- CUDA: speaker 3e-7, x-vector 3e-6, logits 3.6e-3, mels 2.8e-4, but samples by 0.07 to 0.23. The vocoder sums the pitch
  into a phase, so a pitch off by 1e-4 is a turn off after enough samples. Given the CPU's mels the CUDA vocoder is
  within 5e-3.

Implication: on CUDA the vocoder is compared from the CPU's mels, everything before it by itself.

## Run 9 - 2026-12-23 21:38

Question: does Chatterbox say what Resemble AI's code says with the published weights, and is the speech intelligible?

Command: `scripts/chatterbox_tiny_reference.py --published DIR --clip examples/assets/sample_speech.wav`, then the deep
test `speech_published::chatterbox_speaks_as_its_code` with `--cuda` (greedy choices, fixed noise; three English texts,
French and Korean, in the built-in and in a cloned voice). Then requests to the server at the default
sampling, read back by Parakeet, and Perth's own detector on the result.

Finding:

- CPU and CUDA: the clip's tokens and the 41 to 248 greedy tokens of each text are identical. CUDA's largest differences:
  logits 1.0e-3, mels 1.8e-4, samples 1.4e-4 (from the CPU's mels), watermarked samples 1.4e-4, x-vector 1.5e-5.
- Default sampling: five English clips (one cloned, one with numbers, one of 13 s) come back word for word; Spanish
  exactly; French, German and Russian each with one or two words misheard. Perth's detector gives 1.0 on all nine.
- With downloads off and no `perth_net_250000.pth.tar` the model does not load and says why. The download works; a first
  try failed when the network stalled for two minutes.
- CUDA: a real-time factor of 0.24 to 0.36 for more than 3 s of speech, 0.65 for shorter ones.
- CPU: 40 to 90 times slower than real time while other jobs held the load average between 20 and 60, against 6 to 11
  for the authors' code. T3 lost most of it to one cause: a guided step has two rows, and the shared F32 matmul packs the
  whole weight on one thread unless there is one row. Each row now has a pass and a cache of its own on the CPU. The rest
  is spread over every kernel, as threads that wait on each other lose their cores to other jobs.

Implication: parity holds. The CPU speed needs a quiet machine to be measured. Widening the matmul's one-row path to a
few rows would help every guided model but changes their rounding, so it is left as a proposal.

## Run 10 - 2026-12-23 21:55

Question: does Pocket TTS clone a voice as Kyutai's code does with the weights of the gated repository, which so far was
only checked on drawn ones?

Command: `scripts/pocket_tts_tiny_reference.py --published DIR --clip examples/assets/sample_speech.wav` on the English,
French and 2M English folders of `kyutai/pocket-tts`, then `speech_published::pocket_tts_speaks_as_its_code` with
`--cuda`, then cloned speech from the server read back by Parakeet.

Finding:

| | CPU | CUDA |
|---|---|---|
| encoder's latents of the clip | 1.6e-6 | 1.8e-6 |
| last layer's keys and values after it | 3.4e-6 | 8.3e-4 |
| latents, English / French / 2M | 1.2e-4 / 2.1e-4 / 1.5e-6 | 1.8e-3 / 7.5e-3 / 1.9e-4 |
| samples | 7.8e-4 / 2.0e-3 / 1.1e-4 | not compared |

Each cloned utterance has the reference's number of frames. The texts in named voices stay within the same
limits on these weights (CPU: latents 1.5e-3, samples 8.3e-3 at most).
Default sampling, cloned: the short, the long and the French text come back word for word, the one with a price and a
time with the price misheard, more so from the 2M model. CUDA's real-time factor is 0.03 to 0.07 past 5 s of speech.

Implication: no difference to fix. The deep test now reads its checkpoints from the gated repository's layout, which holds
all that the open one does.

## Run 11 - 2026-12-23 23:04

Question: do WavTokenizer and OuteTTS, written to the published layout, match the authors' code on tiny drawn checkpoints?

Command: `scripts/outetts_tiny_reference.py` with the `outetts` 0.3.3 package (0.2.3's prompt code is in it too) and the
codec's decoder code, then `scripts/local_ci.sh --tests --cuda --filter='test(/^outetts_tiny::/)'`.

Finding:

- The old codec could load no checkpoint: invented tensor names, two of the four ResNet blocks before the ConvNeXt ones,
  no closing group norm, plain norms where the checkpoint has one row per bandwidth, the tanh GELU, no cap on the
  magnitudes, and Kokoro's inverse STFT, which takes the sine of the phase alone and pads the center. Nothing used it.
- The `...large_speech_320_v2` checkpoint of the codec's authors holds another codebook and other weights than the
  `wavtokenizer-large-75token-interface` that OuteTTS decodes with. The latter is the one to load.
- Dead ends: a rule that made a square-ish convolution depthwise fitted the published widths and not the tiny ones; the
  engine test spoke to the 4096th token, as drawn weights do not end; added tokens written in hash order got other ids.
- 0.3 runs text through MeCab, a Japanese tokenizer, even for English. What that does to letters, digits and signs is
  reproduced as rules: 1 of 4000 random strings of words, numbers and signs differs from the authors' processor (a run of
  an ellipsis, a semicolon and a question mark after a space).
- CPU: words, chunks, prompts and greedy tokens equal, logits 4e-6, samples 2.5e-6. CUDA: logits 1.8e-3, samples 1.1e-3.
  Mistakes tried in the reference move a value by 0.95 or more; the tanh GELU only by 4e-4, which the CPU's tolerance
  of 1e-4 still shows.

Implication: ready for the published weights.

## Run 12 - 2026-12-23 23:36

Question: does OuteTTS say what the authors' code says with the published 0.2 and 0.3 500M weights, and is it intelligible?

Command: `scripts/outetts_tiny_reference.py --published DIR`, `speech_published::outetts_speaks_as_its_code` with
`--cuda` (greedy with the repetition penalty; a short, a numeric and a four-part text for each version, French and
German for 0.3), then server requests at the default sampling read back by Parakeet.

Finding:

- CPU: prompts and all greedy tokens (112 to 820 for each part) are identical, logits 5.0e-6, samples 9.6e-6.
- CUDA: logits 2.4e-3, samples 1.7e-4. The tokens are identical in 12 of 14 parts; the other two take another token at a
  near tie (their scores differ by 4e-7 and 2e-5 of the largest logit) and go their own way from there.
- Default sampling: the short, long and German texts come back right or with a word misheard, the French one with its
  end misheard in two runs of two, the numeric one with "Platform" misheard by 0.2 and the price read as in the other
  models. 0.2 reads no punctuation and adds a word after the short text. The authors' greedy speech has the same
  tokens as ours, so this is the models' level.
- CUDA first took 0.9 to 1.2 s for each second of audio: the shared sampler sorts all 160,000 logits. OuteTTS now drops
  what is below the 50th first; 0.49 to 0.54 for more than 3 s of speech.
- CPU: 30 to 37 times slower than real time with a load average of 20 from other jobs, F32 and BF16 alike.

Implication: OuteTTS 0.2 and 0.3 500M can be listed. The CPU speed needs a quiet machine to be judged.

## Run 13 - 2026-12-24 00:00

Question: does Chatterbox still match on the CPU now that T3 gives each guided row its own pass, and what are the CPU
speeds of Chatterbox and OuteTTS on a quiet machine?

Command: `speech_published::chatterbox_speaks_as_its_code` on the CPU, then the server with `--cpu` and the authors' code
one after the other.

Finding:

- The published weights still give the reference's tokens for all five texts; logits 1.2e-5, mels 2.6e-6, samples 1.4e-3,
  marked samples 1.3e-3.
- No quiet moment came. With a load average of 20 to 30 the authors' code took 58 times real time for the sentence it
  spoke at 11 times before; ours did not finish two sentences in 150 s, nor OuteTTS one in 70 s.

Implication: parity is settled. The CPU real-time factors of both models are not known, only that they are far from real
time; time them against the authors' code on an idle machine before tuning anything.

## Run 14 - 2026-12-24 22:56

Question: what do Chatterbox Turbo and Nano need beyond the first Chatterbox, and does a tiny Turbo match the authors' code?

Command: `scripts/chatterbox_tiny_reference.py` (now also writes `chatterbox_turbo_tiny`), then
`scripts/local_ci.sh --tests --cuda --filter='test(/^chatterbox_tiny::/)'`.

Finding:

- Turbo and Nano are one layout: only the GPT-2 T3's depth and width differ. The voice encoder, S3 tokenizer, x-vector, flow
  encoder and vocoder are the first one's. New are the GPT-2 (learned positions, a biased head, no guidance), GPT-2's
  byte-level BPE with 19 added tags, a flow without guidance that is told both ends of each of its two steps, clips set to
  -27 LUFS, a 15 s prompt of 375 tokens, and three tokens of silence at the end.
- Sampling order differs: temperature, top-k and top-p come before the repetition penalty, and the penalty's first token
  is the start of speech alone.
- The authors' code always draws; a temperature of 0 only leaves its logits unscaled. The reference takes the likeliest
  after their filters.
- CPU: ids and greedy tokens equal, logits 6e-7, mels 1.3e-6, samples 2.3e-3. CUDA passes. Samples first failed at the
  first Chatterbox's 2e-3: the harmonics' phase sums the pitch's rounding. The authors' own samples move by 9e-4 with
  their thread count, so samples now have a tolerance of their own.
- Eight mistakes tried in the reference move a value by 0.106 or more.

Implication: ready for the published weights.

## Run 15 - 2026-12-24 23:22

Question: does Turbo say what the authors' code says with its published weights, and is it intelligible?

Command: `scripts/chatterbox_tiny_reference.py --published DIR --clip WAV`, `speech_published::chatterbox_turbo_speaks_as_its_code`
(four texts, two of them in the voice of a clip), then server requests at the default sampling read back by Parakeet.

Finding:

- CPU: all greedy tokens (40, 184, 785 and 119) are the authors'; logits 1.3e-5, mels 1.1e-6, samples 2.2e-4, marked samples
  2.7e-4. CUDA: the same tokens; logits 7.8e-4, mels 1.2e-3, samples 2.2e-4.
- Default sampling on CUDA: every word of the short, long, numeric and tagged texts comes back; the tags are not read
  out. Perth's detector reads the watermark of each (1.0).
- 0.09 to 0.13 seconds for each second of audio on an RTX 3090.

Implication: Turbo can be listed.

## Run 16 - 2026-12-24 23:38

Question: the same for Nano.

Command: as Run 15, with the repository of Nano.

Finding:

- CPU: all greedy tokens (36, 217, 782 and 436) are the authors'; logits 7.5e-6, mels 2.0e-6, samples 6.5e-4. CUDA: the same
  tokens; logits 4.9e-4, mels 7.2e-4, samples 6.5e-4.
- Default sampling on CUDA: every word of the four texts comes back, and the watermark is read.
- 0.07 to 0.11 seconds for each second of audio on an RTX 3090.

Implication: Nano can be listed.

## Run 17 - 2026-12-24 23:33

Question: how much does Chatterbox Flash need beyond Turbo, and does a tiny one match the authors' code?

Command: the wheel of `chatterbox-flash` read, its text cleaner run over 60,000 random texts beside ours, then
`scripts/chatterbox_tiny_reference.py` (now also writes `chatterbox_flash_tiny`) and
`scripts/local_ci.sh --tests --cuda --filter='test(/^chatterbox_tiny::/)'`.

Finding:

- Everything but the way T3 is run was there: T3 is the first one with an embedding more (the mask), S3Gen is Turbo's under
  the first one's file name. New are the loop over blocks of 16 masks and the text cleaner, so it was added, not refused.
- What the loop does that its paper summary does not say: each block counts its speech positions from 0 again; the prior
  is read causally and the blocks are not; the noise on the ranking has a scale of 1 whatever `position_temperature` is
  (above 0), as only the zeros it is added to are divided by it; with 10 steps and blocks of 16 the quantile rule never
  unmasks more than the schedule, only in a last block cut short.
- The model card gives a temperature of 0.2 and a tau of 0.5; the package's defaults are 0.6 and 0.1. Ours are the package's.
- The cleaner's slips are kept, as the model was trained on its output ("17:45 in" becomes "seventeen forty fivein"). 1 of
  60,000 texts differs: a dollar amount of 22 digits, past what we count in.
- First run: only the first place of each block matched. The shared decoder, given several tokens, a K/V cache of its own and
  no mask, read the attention's heads as tokens. No model had used that combination.
- CPU after that: ids, tokens (40 in three blocks, with and without guidance) and the prior match; logits 1.4e-6, mels
  1.6e-6, samples 1.2e-2 for 40 tokens, growing with length as the phase sums the pitch's rounding, so the samples'
  tolerance is now per token (5e-4 each). Seven mistakes tried in the reference move the logits by 0.55 or more, or half
  of the tokens.

Implication: ready for the published weights.

## Run 18 - 2026-12-24 23:59

Question: does Flash say what the authors' code says with its published weights, and is it intelligible?

Command: as Run 15, with the repository of Flash, every text in the voice of a clip, and
`speech_published::chatterbox_flash_speaks_as_its_code`; then once more with every ranking score printed on both devices.

Finding:

- The first run of the test stopped on its own reader: a last block may end at once, and nothing cannot be kept.
- CPU: all greedy tokens (46, 160 and 252) are the authors'; logits 1.1e-5, mels 4.8e-6, samples 9.7e-5. CUDA: logits 1.0e-3, mels
  1.7e-4, samples 9.7e-5, and the tokens of the first two texts.
- On CUDA 35% of the third text's tokens differ, and the test passes all the same: as for the first Chatterbox it bounds no
  tokens there. The scores show a near tie: in the sixth block places 5 and 11 rank at 12.2342 and 12.2339, and CUDA's
  rounding had moved scores by up to 0.008, so the other one is unmasked first and all after it differs.
- Default sampling on CUDA: every word of the four texts comes back. The package itself marks nothing; ours does, as for the
  other Chatterboxes, and Perth's detector reads it (1.0).
- 0.17 to 0.35 seconds for each second of audio of a sentence or more on an RTX 3090.

Implication: Flash can be listed.

## Run 19 - 2026-12-24 23:55

Question: does WavTokenizer from a GGUF decode what the authors' checkpoint does?

Command: both files of `ggml-org/WavTokenizer` compared tensor by tensor with `decoder_model.pt`; the tiny OuteTTS test with its
codec written as a GGUF; `speech_published::wavtokenizer_ggufs_say_what_its_checkpoint_does` on the codes of the kept
OuteTTS goldens; then OuteTTS 0.3 served from a folder that holds the Q5_1 file and no `decoder_model.pt`.

Finding:

- All 161 tensors are there, in the checkpoint's own numbering and without llama.cpp's reordering of anything. Beyond names they
  differ in: vectors beside a convolution stored as columns, only the first of each adaptive norm's four bandwidth rows (the
  one OuteTTS uses), and type. The window of the inverse transform is left out; it is a Hann window.
- F16 weights are within 4.6e-4 of the checkpoint's largest value, Q5_1 within 3.2e-2.
- Samples for the same codes, five texts, CPU and CUDA alike: F16 within 4.2e-3 of the largest, Q5_1 within 0.19. The latter
  is the file's own rounding.
- Speech with the Q5_1 codec comes back word for word from Parakeet.

Implication: bindings were enough. A codec read from a GGUF is held as F32, so the smaller file saves disk and not memory.

## Run 20 - 2026-12-25 00:56

Question: what may the tokens of the deep Chatterbox test differ by on CUDA? It had no limit there, so a pass said nothing.

Command: `speech_published::chatterbox_speaks_as_its_code` on the original model, on the CPU and on CUDA.

Finding:

- The limit is OuteTTS's: where our greedy tokens first leave the reference's, the two tokens' scores, read with the
  reference's tokens fed and the repetition penalty applied, may be 5e-3 of the largest logit apart. An end that comes
  early or late counts as a token. The CPU's tokens still have to be equal.
- Flash cannot be held to its first other token, as it also ranks the places of a block by near ties (Run 18). Each token
  the reference unmasks in the steps the golden keeps has to be the likeliest of ours, within the same 5e-3.
- CPU: passes in 872 s. CUDA: all 631 tokens of the five texts are equal, the logits within 1.0e-3. The whole test with both devices
  passes in 531 s.
- Broken on purpose, with the penalty left out of the choice: four of the five texts fail at 0.028 to 0.147. The fifth leaves
  the reference at a near tie of 2e-4 and passes, so one text alone would not do.
- On CUDA with the CPU left out, three of the five texts go over the limit of the samples, at 0.013 to 0.086: the vocoder's
  phases sum the small differences of the mels. The test gives CUDA the CPU's mels for that reason and needs both.

Implication: Turbo, Nano and Flash have no recorded reference on this machine any more, so the new limit has not met their
published weights. Flash's ran on the tiny checkpoint, where a token shifted by one fails it.

## Run 21 - 2026-12-25 01:20

Question: can the multilingual Chatterbox read Chinese and Japanese as the authors' code does, with the checkpoint's Cangjie
table and the phonemizer's kanji readings, and how do those readings compare with pykakasi's?

Command: `scripts/chatterbox_tiny_reference.py --cangjie Cangjie5_TC.json` (pykakasi 2.3.0, no pkuseg), then
`cargo nextest run -p inference --test integration -E 'test(/^chatterbox_tiny::/)'`; besides, a throwaway comparison of the
ids of every character of the table and of 124 sentences written for it.

Finding:

- Chinese: ids equal the authors' for all 97,095 characters of the table that survive NFKD, and for 12 sentences.
- Japanese: the readings of 36 of 502 kanji words (7.2%) differ from pykakasi's on composed text. Judged by hand: ours is right in
  24, pykakasi in 8, neither in 2, either will do in 2. pykakasi errs on common words (four times on `入って`, `開ける`,
  and on "this year", "today is", "April 1st"); ours on a kanji numeral with a counter that changes sound ("third cup",
  "tenth floor"), "under", "imported goods", "first of the month". Both misread "his" (`彼の`).
- The authors apply NFKD first, which takes a kana's mark apart, so their pykakasi misreads words such as "learn" (`学び` as
  `がくび`). That touched 11 of the 124 sentences. Ours reads composed text; the test gives pykakasi the same for three sentences.
- Dead end: readings applied to unsegmented text turned "big ship" into `おおきなぶね`, voicing a kanji after any word with a
  kanji in it. The text is first divided where the phonemizer divides it.
- Broken on purpose, each caught by the test: no number after a shared code, no space before `は`/`へ`, no counter
  readings, text not composed.

Implication: parity where the readings agree, and otherwise ours is more often right. Wrong readings belong in the phonemizer's data.

## Run 22 - 2026-12-25 01:36

Question: does splitting Chinese into words help, and is Japanese with our readings understood as well as the authors'?

Command: the authors' package on CUDA with the published multilingual T3, default sampling, three seeds, the token ids being all
that differs; Qwen3-ASR-1.7B on our server reads the speech back. 12 Chinese sentences without and with spacy-pkuseg's
split; 11 Japanese ones with the authors' and with our readings, compared as kana (MeCab reads both texts).

Finding:

| | error rate | exact |
|---|---|---|
| Chinese, no split | 1.3% (8 of 600) | 32 of 36 |
| Chinese, split | 1.8% (11 of 600) | 33 of 36 |
| Japanese, the authors' readings | 5.9% (52 of 876) | 23 of 33 |
| Japanese, ours | 3.0% (26 of 876) | 26 of 33 |

- All but one Chinese error is in a telephone number written in digits, split or not.
- Japanese: "April 1st" is lost with the authors' readings in all three seeds and right with ours; "under the bridge" is
  "at the foot of the bridge" with ours. A time in digits fails with both.
- Six sentences (four Japanese, two Chinese) with their numbers in digits and in words: the numbers come back right in 4 of 18
  clips from digits and 17 of 18 from words. (`くじにじゅっぷん`, 9:20, came back as "9 and 10 minutes", which sounds the same.)

Implication: no split. Digits are kept, as the authors' code keeps them, and the guide says to write numbers in words.
Reading them out with the phonemizer's number rules is a possible next step.

## Run 23 - 2026-12-25 01:39

Question: do both languages say the same as the authors' code with the published weights?

Command: `scripts/chatterbox_tiny_reference.py --published DIR --clip WAV` with a Chinese and a Japanese sentence added, then
`speech_published::chatterbox_speaks_as_its_code` on the CPU over those two (greedy tokens, fixed noise).

Finding: all 72 and 102 tokens are identical; logits within 7.4e-6, mels 4.5e-7, samples 2.8e-5. The same test over all seven
texts was stopped after the first two, which matched: a dev build on a busy CPU needs more than 20 minutes for them.
CUDA was not run on the real weights.

Implication: parity holds.

## Run 24 - 2026-12-25 07:23

Question: does the multilingual Chatterbox read Chinese and Japanese on CUDA with the published weights as on the CPU?

Command: `speech_published::chatterbox_speaks_as_its_code` with `--features cuda` over the golden's Chinese and Japanese
sentences (greedy tokens, fixed noise); then a throwaway test that speaks both on each device, greedily and with the default
sampling at one seed, and Qwen3-ASR-1.7B (Q8_0, on the CPU) over the eight clips.

Finding: the 72 and 102 greedy tokens are the authors' on both devices.

| Largest difference from the authors' code | CPU | CUDA |
|---|---|---|
| logits | 7.4e-6 | 1.2e-3 |
| mels | 4.5e-7 | 1.8e-4 |
| samples | 2.8e-5 | 2.0e-5 |

| Clip | CPU | CUDA |
|---|---|---|
| Chinese, greedy | 2.80 s, rms 0.142 | 2.80 s, rms 0.142 |
| Chinese, sampled | 3.08 s, rms 0.128 | 3.08 s, rms 0.128 |
| Japanese, greedy | 4.00 s, rms 0.134 | 4.00 s, rms 0.134 |
| Japanese, sampled | 3.40 s, rms 0.143 | 3.60 s, rms 0.144 |

- The three clips of equal length differ by at most 2.4% of the largest sample. The sampled Japanese one took other tokens
  from some point on, which was not traced; f16 attention moves the logits by 1e-3, enough to change a draw near a boundary.
- No clip is silent for more than 0.5 s or clips (peaks 0.80 to 0.99). The recognizer returns every sentence, all eight clips
  without a wrong character; in Japanese the mark between its two sentences is a comma or missing.

Implication: no fault, nothing changed.

## Run 25 - 2026-12-25 08:09

Question: are the numbers of Chinese and Japanese texts said right once the phonemizer's rules put them in words?

Command: the published multilingual T3 on CUDA through `Chatterbox::generate`, default sampling, seeds 0 to 2; the six sentences
of Run 22 written in digits and four more; Qwen3-ASR-1.7B on our server reads the clips back.

Finding:

- The six sentences: 16 of 18 clips right, against 4 of 18 from digits and 17 of 18 from words typed by hand (the authors' code).
  One miss is the `くじにじゅっぷん` that sounds like "9 and 10 minutes"; the other said the 5th as the 1st and 14 as 15.
- Two telephone numbers, a clock time, two decimals, two percentages and a price in four other sentences: 12 of 12 right.
- The authors' code, given the numbers in words, makes the same ids as ours from digits on all 50 texts of the fixture.
- The phonemizer's number functions read every run of digits as a quantity, so telephone numbers and codes are told apart
  here first, and so are clock times in Chinese.
- Dead ends: the hyphens of a Japanese telephone number were read as zeros, and the counter after a decimal got its reading as
  a word (`25.5度` as "tabi").

Implication: digits are read out. Text without any is given to the model as before.

## Run 26 - 2026-12-25 08:08

Question: which Chatterbox GGUFs are published, and is one layout worth reading?

Command: the Hub's search by downloads, and the headers of the most downloaded, fetched by range.

Finding: no layout leads, and no two of those read are alike.

| Repository | Downloads a month | T3 | Codec |
|---|---|---|---|
| BricksDisplay | 14.8k | architecture `llama` | `chatterbox_s3g` |
| ggml-org (and -turbo) | 10.3k, 6.3k | `llama`, `gpt2` | in an `mmproj` with projector `chatterbox` |
| cstr | 7.8k | `chatterbox` | `chatterbox-s3gen` |
| calcuis | 7.1k | `pig`, tensors `tfmr.layers.N` | also `pig` |

Of these the headers were read; mazrba's (7.5k) were not. Two call their T3 a Llama, the architecture of a text model, so nothing would
have said what the file is.

Implication: none is supported. A GGUF that is a Chatterbox by its architecture, by its name and the T3's width, or by its tensors is
refused, naming the four original repositories.

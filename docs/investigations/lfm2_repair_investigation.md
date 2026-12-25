# Repairing LiquidAI's LFM2 variants

LFM2.5-Embedding, -ColBERT and -Encoder 350M, LFM2-Audio and LFM2.5-Audio 1.5B, and the d1 decision models were merged
without a run of their published checkpoints. Each needs a tiny checkpoint in the published layout that matches the
publisher's own code, with the likely mistakes shown to be caught, and a run of the real weights against a reference.

## Run 1 - 2026-12-23 14:14

**Question:** what do the published files hold, and what does our code do with them?

**Command:** read the configs, safetensors headers, `modules.json` and remote code of the three bidirectional repositories
beside `lfm2_bidirectional.rs`; the same for LFM2-Audio against the `liquid_audio` 1.3.0 wheel and `lfm2_audio/mod.rs`.

**Finding, bidirectional:**
- The depthwise kernel is `[1024, 1, 3]`; we asked for `(1024, 3)`, so nothing published loaded.
- Embedding and ColBERT have unprefixed names, Encoder an `lfm2.` prefix; only the prefixed names were read.
- The q and k norms of the attention were missing.
- `intermediate_size` is 6656 and the matrices are 4608 wide: LFM2 takes two thirds, rounded up to 256.
- A `dense_2` projection was looked for inside the model; ColBERT's projection is the `1_Dense` module beside it.
- The audit's doubt about causal attention on CUDA is unfounded: the code passed `FlashParams::empty(false)`.
- d1-omni has a second copy of the same trunk, a correct one, under its GGUF names.

**Finding, audio:** nothing in the model matches the checkpoint. The config keys (`audio_config`, `text_config`,
`audio_token_id`) are invented (published: `encoder`, `lfm`, `preprocessor`); the encoder is two plain convs and simplified
blocks; the text half has no q/k norms and no convolution state; the depthformer is loaded and never called; the
processor is the text-only one, whose inputs the decoder cannot downcast.

**Implies:** delete both. One bidirectional trunk serves d1-omni and the encoders; LFM2-Audio is `lfm2::Model` behind our
Parakeet encoder, which d1-omni's audio already runs on.

## Run 2 - 2026-12-23 14:23

**Question:** does a tiny checkpoint in each published bidirectional layout show the likely mistakes?

**Command:** `scripts/lfm2_tiny_reference.py --remote-code <dir>`

**Finding:** at first no: with attention weights of the usual size, dropping the q/k norms moved ColBERT's unit vectors by
0.048 and causal attention by 0.166. With the attention matrices at a standard deviation of 0.4 the least visible
mistake moves a value by 0.55 (ColBERT, largest value 0.77), 2.1 (embedding, 3.6) and 32 (masked-LM logits, 47).

**Implies:** the fixtures can see causal attention, a causal or flipped convolution, missing q/k norms and the wrong RoPE
pairing, each at least 50 times past the CUDA tolerance.

## Run 3 - 2026-12-23 14:45

**Question:** the same for LFM2-Audio, against `liquid_audio`, with llama.cpp's converter writing the GGUF pair.

**Command:** `scripts/lfm2_audio_tiny_reference.py --package <dir> --llama <dir>`

**Finding:** two encoder layers do not convert: llama.cpp maps numbered modules (`pre_encode.conv.6`, `audio_adapter.model.3`)
only below the layer count, so the fixture has seven. The least visible mistake, a periodic Hann window, moves a
logit by 0.75; the features' last frame (which NeMo masks and the reference feeds as zeros) by 1.5; a convolution state
that is forgotten between decode steps by 20.

**Implies:** the fixture sees the front end as well as the model.

## Run 4 - 2026-12-23 14:57

**Question:** do the tiny checkpoints match on the CPU and CUDA?

**Command:** `scripts/local_ci.sh --tests --cuda --filter='test(/^(lfm2_bidirectional_tiny|lfm2_audio_tiny|...)::/) | ...'`

**Finding:**
- The bidirectional tests pass: masked-LM logits, ColBERT vectors, embeddings alone and batched, a Q8_0 load and its UQFF.
- A first round failed on the fixtures alone: prompts used ids the tiny tokenizer lacks, and a chat template must be a
  file beside the checkpoint.
- LFM2-Audio, safetensors and GGUF, is within 1.2e-3 on the CPU and 3.1e-3 on CUDA. The 1.2e-3 is not ours: moving the
  clip's samples by one f32 rounding moves the reference's own log-probabilities by 2.7e-3 to 3.4e-3, since a tiny
  clip's silent bins are normalised rounding noise.
- With paged attention, chats sent together sometimes fail: "The model failed to process the request".
- No request reports cached prompt tokens on a second round.

**Implies:** the CPU tolerance is 5e-3; the batched failure needs the engine's log.

## Run 5 - 2026-12-23 15:14

**Question:** do the published LFM2.5-Embedding and LFM2.5-Encoder embed as their code does?

**Command:** `scripts/lfm2_embedding_parity.py <checkpoint> --dtype f32|bf16 [--cpu]`: 22 texts in ten languages, code, JSON,
emoji and prose, 2 to 1202 tokens, alone and as one batch.

**Finding:** token counts agree on every text. Lowest cosine, and the largest difference of the raw vectors as a part of
the largest value:

| model | CPU F32 | CUDA F32 | CUDA BF16 |
| --- | --- | --- | --- |
| Embedding | 0.9999999, 2.4e-6 | 0.9999982, 1.5e-3 | 0.9998907, 1.4e-2 |
| Encoder (mean) | 0.9999999, 5.6e-7 | 0.9999939, 1.5e-3 | 0.9997907, 1.8e-2 |

A batch gives the same figures as single requests. The Embedding model takes 512 tokens and refuses more unless
`truncate_sequence` is set, which cuts as its tokenizer does. CUDA's difference in F32 is the flash kernels' half
precision, as in other models.

**Implies:** both work. The first try of the script compared Encoder with a reference of random weights: `AutoModel` does not
read its `lfm2.` names, only `AutoModelForMaskedLM` does; the script checks for missing keys now.

## Run 6 - 2026-12-23 15:18

**Question:** why do paged LFM2-Audio chats fail when they are sent together?

**Command:** the tiny test with the engine's log.

**Finding:** `shape mismatch in mul, lhs: [2, 64, 3], rhs: [1, 64, 3]`, in the causal LFM2 every variant uses: `decode_conv`
multiplied the batch's convolution state by a one-row kernel without broadcasting. Any two requests that decoded in one
step failed, for LFM2, LFM2 MoE and LFM2-VL as well. Nothing tested a batch of them. With `broadcast_mul` the chats
answer together as alone. The last tiny chat, whose text runs past its clip's last block, gets 96 of 105 tokens from the
prefix cache on CUDA, with the same log-probabilities.

**Implies:** the tiny audio test guards the text model's batched decoding too.

## Run 7 - 2026-12-23 15:19

**Question:** do the published ColBERT and masked LM match beyond their pooled output?

**Command:** `scripts/lfm2_tiny_reference.py --published <dir>`, then `lfm2_encoders` with `INFERENCE_TEST_LFM2_ENCODERS` set:
the first, middle and last row of the 22 texts.

**Finding:** the masked LM's logits (largest 50.1) are within 1.7e-4 on the CPU and 0.18 on CUDA; ColBERT's vectors pass the
same bounds, 1e-5 of the largest value on the CPU and 1e-2 on CUDA.

**Implies:** both encoders compute what their code does. ColBERT stays unlisted: an embeddings response has room for one
vector an input, so the load refuses it and says so.

## Run 8 - 2026-12-23 15:32

**Question:** do LFM2.5-Audio and LFM2-Audio transcribe and answer as `liquid_audio` does?

**Command:** `scripts/lfm2_audio_parity.py <checkpoint> <clips> --package <dir>`: five conversational clips of 2 to 28 s, one of
them with added noise, a read clip, each transcribed and asked about, a chat of two clips, a text chat; greedy, 64
tokens, the 20 highest log-probabilities of each step; alone, then all at once.

**Finding:** in F32 on CUDA every token of every answer agrees, and every prompt length. The largest difference of a
log-probability is 0.008 for LFM2.5-Audio and 0.006 for LFM2-Audio. In BF16 it is 0.21 and 0.45, and for LFM2.5-Audio's
Q8_0 text with the F16 projector 0.41, all against the F32 reference; a few answers part at a near tie.

The one difference was a 44.1 kHz clip: the reference resamples with torchaudio's default filter. Given the same clip
through three sharper resamplers (a 64-tap window, a Kaiser window, soxr) the reference writes what we write.

**Implies:** both releases work, from safetensors and GGUF. The script now gives both sides the same 16 kHz file.

## Run 9 - 2026-12-23 15:47

**Question:** does LFM2.5-Audio hold on the CPU, on a long clip and on a warm prefix cache?

**Command:** `scripts/lfm2_audio_parity.py` again with a 75 s clip added (957 prompt tokens, 160 answer tokens), then with `--cpu`
and 24 tokens; a chat sent twice to a running server.

**Finding:** F32 on CUDA: the long answer agrees token for token, off by at most 0.008. F32 on the CPU: all 32 answers agree,
alone and together, off by at most 0.011. A repeated chat gets 128 of 160 prompt tokens (text) and 192 of 223 (a clip and a long
text) from the prefix cache, with the same answers. Sent all at once, the script's chats show no cached tokens: its server
keeps 8192 tokens of K/V, which they evict.

**Implies:** done. The script sends one chat twice in a row now, so the warm cache is part of it.

## Run 10 - 2026-12-23 16:00

**Question:** do d1-omni-600M and d1-3B still answer from their published GGUF pairs?

**Command:** `scripts/decision_parity.py <model> <mmproj>` on both Q8_0 pairs, F32 for d1-omni: four states, two images, for d1-omni
two clips; then text states of 12 to 29 repeats of a passage on both engines, each on the CPU and on CUDA.

**Finding:** both load and answer, and every prompt's token count agrees. d1-3B is within 0.014 of llama.cpp. d1-omni is within
0.054, against 0.018 recorded when it was added, so the sweep measured what the Q8_0 file's own noise is. Mean and largest
difference over the 18 texts, mostly in the severity score, which runs from 0 to 2:

| pair | mean | largest |
| --- | --- | --- |
| llama.cpp CUDA, llama.cpp CPU | 0.030 | 0.055 |
| llama.cpp CUDA, ours CUDA | 0.036 | 0.097 |
| llama.cpp CPU, ours CPU | 0.042 | 0.139 |
| ours CUDA, ours CPU | 0.053 | 0.131 |

**Implies:** llama.cpp's two backends are nearly as far apart as the engines are, but our CPU is the furthest of the four, so Q8_0
cannot say whether more than noise is left. The BF16 pair can. Confidences jump where two options tie, so the script leaves them
out.

## Run 11 - 2026-12-23 16:05

**Question:** do the engines agree on d1-omni without Q8_0's rounding?

**Command:** the eight requests of Run 10 on the published BF16 pair, both engines on the CPU and on CUDA, ours in F32.

**Finding:** ours on CUDA and on the CPU are within 0.0016 of each other, and both within 0.010 of llama.cpp on CUDA and 0.019 of it on
the CPU; llama.cpp's two backends are 0.025 apart. With `--dtype auto` (BF16) ours moves by up to 0.063.

**Implies:** Run 10's spread is Q8_0's rounding, which this small model feels. Nothing to fix; both d1 models stay as they were.

## Run 12 - 2026-12-23 16:20

**Question:** can LFM2.5-Audio speak through `/v1/audio/speech`, on the layers the encoders already use?

**Command:** `scripts/lfm2_audio_speech_reference.py` on the tiny checkpoint, then `speech_is_what_the_published_code_says`; the same
script with `--published <checkpoint>`, then `lfm2_published` with `INFERENCE_TEST_LFM2_AUDIO` set.

**Finding:** the depthformer is LFM2's attention layer with q, k and v fused and RoPE over adjacent pairs, and the detokenizer is an
LFM2 whose attention reads 30 positions back, so the bidirectional trunk with a causal mode runs both. On the tiny checkpoint 10
greedy frames and the samples of 10 and 100 frames agree, on the CPU and on CUDA. A rotation left out changes 0.31 of the codes, a
norm left out 0.26; attention past the window moves a sample by 0.77 of the largest, a centred spectrogram by 1.33.

On the published weights, four sentences in the four voices (25, 65, 150 and 10 frames): in F32 every greedy code agrees on the CPU
and on CUDA, and the samples stay within 1e-2 of the largest.

**Implies:** the port is exact. LFM2-Audio's own codes need Mimi, which is not here, so it only chats.

## Run 13 - 2026-12-23 16:32

**Question:** is sampled speech from the server intelligible, and how fast is it?

**Command:** `inference serve speech -m <checkpoint>`, one sentence in each voice at the default sampling, then each clip transcribed by the
same checkpoint loaded to chat.

**Finding:** all four transcripts are the sentence, but for British spelling. On an RTX 3090 (BF16) about 5 s of audio takes 0.9 s.
On an i7-10700K, with other work running, 20 to 38 s: the time is in F32 dot products over the weights, about 6.7 GB a frame.

**Implies:** usable on a GPU. An unknown voice is refused with the four names.

## Run 14 - 2026-12-24 23:40

**Question:** can LFM2.5-Audio answer a chat with text and audio in turn, and what would that change in the shared engine?

**Command:** none run; `liquid_audio` 1.3.0's `generate_interleaved` and `generate_sequential` read beside the engine's step, sampler,
scheduler and prefix cache, and OpenAI's audio reply read from its guide and its Python types.

**Finding:** the published loops are one decode loop with a mode. A text step samples a token; an audio step runs the depthformer on the
same hidden state and feeds back the sum of the frame's eight embeddings. Interleaved takes 6 tokens and 12 frames in turn until
`<|text_end|>`, then frames until one whose first code is 2048. Sequential turns to audio at `<|audio_start|>`. Tokens and frames count
alike against the limit.

**Design:**
- *Frames in a sequence:* each is one placeholder token, `<|reserved_116|>`. The codes sit in one new per-sequence object, by position.
- *Fed back:* the model puts the frame's embedding over the placeholder's, as it does for clips, on a decode step and when a preempted
  sequence is read again.
- *The depthformer* runs inside the model's forward on the row's last hidden state, row by row. That row's logits then allow only the
  placeholder, and a text row's forbid it. So the sampler, the batch and the decode loop stay as they are, and text chats share steps.
- *The detokenizer* takes 12 frames at a time with its attention and convolution state carried, streaming or not, and holds back the
  480 samples a later frame still adds to. The tail goes out when the reply ends for any reason, so a reply cut short keeps its audio.
- *Prefix cache:* the sequence's blocks are salted with the reply's id, and it is not stored, warmed up or written to disk. A
  placeholder does not say which frame it stood for.
- *Decode graphs and lookahead:* this model has none, so nothing to turn off.
- *Shared files:* the reply's trait and a slot in `MultimodalData`; two defaulted methods on `MultimodalModel` and one on `Pipeline`;
  admission, the cache keys and the final response in core; the request and response types; the parser in inference-api.

**Implies:** one new per-sequence state and no hook at sampling or embedding, so it can be built as planned.

## Run 15 - 2026-12-25 00:15

Command: `scripts/lfm2_audio_reply_reference.py --package <liquid_audio>`, then
`cargo nextest run -p inference --test integration -E 'test(/^lfm2_audio/)'` with and without `cuda`.
Question: does the design of Run 14 give the published replies?

- The script runs `generate_interleaved` and `generate_sequential` themselves, with the token ids in their code constants
  swapped for the tiny tokenizer's. Random weights never end a run of text or audio where it helps, so two tied rows are solved
  for (least squares against the hidden states of the steps before), which end both orders' parts on known steps.
- Seven chats (both orders; text, audio and two-turn prompts), 60 steps each: every token and frame count equal, samples within
  4.1e-4 of the largest (16-bit rounding is 4e-4 of it), alone, together beside a text chat, streamed, plain and paged cache, CPU
  and CUDA. One wrong code moves the samples by 0.42.
- The published loops can pick the placeholder's id as text, as they have no placeholder; ours masks it. The script zeroes that row.
- The byte 0xff (token `ÿ`) is missing from our transcripts: the engine's token trie marks special tokens with it. No valid UTF-8
  has it; the script zeroes that row too.
- Broken on purpose, each failing the tests: frames not embedded; frames not embedded on a prompt read again; the placeholder not
  masked; the detokenizer's state dropped between parts; every row speaking from row 0; the 2048 frame sent to the detokenizer; a
  run of audio that ends early not leaving its steps to the text.
- At first the re-read test passed with frames missing: a cache of 320 positions is rounded up to a MiB (1344 positions) and the
  CPU serves 4 sequences, so nothing was dropped. It now counts preemptions. A CUDA build has no paged cache on the CPU, so there it
  runs on the GPU.
- Taking the reply's own key out of the cached blocks' hashes breaks no such test: the model's short convolutions keep no state
  inside a reply, so no block there is ever reused. The key stays (another model could reuse them) with a unit test.
- A guard for a step run twice never fired: removed.

## Run 16 - 2026-12-25 00:44

Command: `scripts/lfm2_audio_reply_reference.py --published <checkpoint> --question <16 kHz wav>` on the CPU, then
`INFERENCE_TEST_LFM2_AUDIO=<checkpoint> cargo nextest run -P deep -p inference --features cuda --test integration -E
'test(/published_audio_model_answers/)'`. The question is a sentence the published code's own text to speech made.
Question: do the real weights reply as the published code, greedily in F32?

- A written and a spoken question interleaved (162 and 200 steps), a sentence to read in sequence (29 steps): transcripts, frame
  counts and samples equal (off by at most 1.8e-4 of the largest) on CPU and CUDA, streamed the same.
- The sequential reply is a frame-only answer: the transcript is empty, which is what its prompt asks for.

## Run 17 - 2026-12-25 00:46

Command: `inference serve -m <checkpoint>`, chats with `modalities: ["text", "audio"]` at the default sampling, the wavs through
Nemotron streaming ASR.
Question: is a sampled reply what its transcript says, and how fast is it?

- RTX 3090, default dtype: 6.9 s of audio in 1.8 s, 30.4 s in 8.0 s (RTF 0.26). Streamed: first audio after 0.3 s, the same bytes.
  i7-10700K, with other builds running: 7.9 s of audio in 48 s (RTF 6).
- The recognizer hears the 6.9 s reply word for word but for "Tienes" and "pole" (tides, pull). Of the 30.4 s one, cut off by
  `max_tokens`, it misses one clause in the middle; the audio trails the text, so the last sentences are only in the transcript.
- Tools and an unknown voice are refused with 400.

## Run 18 - 2026-12-25 03:04

Command: none, reading `SpeculativeTargetMixin` and `DecoderPipeline::attach_speculative_with_runtime`.
Question: can a drafter be attached to LFM2-Audio, whose spoken replies make their frames inside the forward pass?

No. `Lfm2AudioModel` takes the trait's defaults, so `--mtp` with or without a drafter model stops the load with "This model
does not support speculative decoding." Every drafter goes through that attach. Implication: spoken replies need no refusal
of their own; whoever adds a drafter to this model has to add one, or draft in text only.

## Run 19 - 2026-12-25 01:52

Command: `scripts/lfm2_audio_mimi_reference.py --package <liquid_audio>`, then
`cargo nextest run -p inference --test integration -E 'test(/^lfm2_audio/)'`.
Question: what does LFM2-Audio's first release need to speak, and does the workspace's Mimi give its samples?

- The releases' `config.json`, tokenizer and chat template are equal. The first has no `audio_detokenizer/`; its card decodes with
  `processor.mimi`, the file `tokenizer-e351c8d8-checkpoint125.safetensors`. LFM2.5-Audio ships the same file and its card does not
  use it. So the folder goes first, and the file is read (and downloaded) only where there is no folder.
- Pocket TTS and Qwen3-TTS already share Mimi's SEANet, transformer and convolutions, whole sequences only and under two other sets
  of tensor names. Added there: the names of Kyutai's own file, the split quantizer (moved from Qwen3-TTS's codec) and a `step` for
  each part that carries its past. No second decoder.
- Tiny checkpoint, the fixture's frames through a small Mimi: samples within 1.1e-6 of the largest on the CPU, fed 1, 5, 12 or all of
  170 frames at a time. The seven replies of Run 15 agree within 1.3e-4 (16-bit rounding), alone, together, streamed.
- First attempt at the fixture held the package's own names for the attention matrices (`in_projs.0.weight`), which it renames on
  loading; the published file has `in_proj_weight`. The names and ranks are now checked against the published file.
- The package's streamed decode is not its whole decode past 125 frames (0.04 of the largest here): its ring holds 250 steps and two
  go in at once, so a frame's first step has lost one. We give the whole decode, the card's, however the frames are split.
- Broken on purpose, each failing the tests: the tanh GELU (2.5e-5); a window one step short; transposed convolutions, or the frame
  upsampler, forgetting; the wrong codebook as the semantic one; Mimi taken before LFM2.5-Audio's folder.

## Run 20 - 2026-12-25 02:33

Command: `scripts/lfm2_audio_speech_reference.py --published <checkpoint>` and `lfm2_audio_reply_reference.py` likewise on the RTX 3090,
then `INFERENCE_TEST_LFM2_AUDIO=<checkpoint> cargo nextest run -P deep -p inference --features cuda --test integration -E
'test(/^lfm2_published::the_published_audio/)'`.
Question: does LiquidAI/LFM2-Audio-1.5B speak and reply as the published code, greedily in F32?

- Four sentences (252 frames) and three replies (321 frames): every code, transcript and count equal on CPU and CUDA, streamed alike.
- Samples were off by up to 4.5e-3 of the largest, by the same amount on both devices. The published code run on the CPU over the same
  frames differs from its own GPU run by that much: torch convolves in TF32 there unless told not to. With that off the two agree within
  9e-6; the script now turns it off.

## Run 21 - 2026-12-25 03:42

Command: the tests of Run 20 again over goldens recorded without TF32, and the speech one over LFM2.5-Audio's own.
Question: how close are the real weights now, how fast is a reply, and is LFM2.5-Audio as it was?

- LFM2-Audio: speech within 4.6e-6 of the largest sample, replies within 2.0e-4 (16-bit rounding), CPU and CUDA.
- RTX 3090, F32: 13.5 s of audio in 2.6 s (RTF 0.19). i7-10700K, other builds running: in 57 s (RTF 4).
- LFM2.5-Audio, whose directory holds Mimi's file too: every code equal, samples within 4.3e-5.

## Run 22 - 2026-12-25 08:08

Question: which files does a spoken reply need, and which of them does a UQFF or a published GGUF hold?

Command: a tiny speaking checkpoint written as a UQFF and read again (`a_uqff_keeps_what_speaks`, `a_uqff_keeps_mimi`), before any
change; headers of LiquidAI's GGUFs, fetched by range; llama.cpp's converter, `mtmd` and pull request 18641, read.

Finding: a fault for UQFF. Both tests fail: neither the depthformer and the audio tables nor the codec were in the files.

- LFM2.5-Audio-1.5B-GGUF and its Japanese sibling (about half a million downloads a month each) hold everything, in four files for
  each quantization: the text model, `mmproj-` (the encoder), `vocoder-` (the depthformer, the audio tables and the detokenizer's
  embedding, under the checkpoint's names but `attention` for `bounded_attention`) and `tokenizer-` (the detokenizer as an `lfm2`
  GGUF, its output layer as `dense_2`). `depthformer_n_layer` and `depthformer_n_embd` are the only keys of the vocoder's own; how text
  and audio interleave is in no file, so the published configs' 6 and 12 are used.
- LFM2-Audio-1.5B-GGUF (about a thousand) has `audiodecoder-` files instead, with Mimi under Transformers' names. That is a second
  mapping for few users, so it is refused with the files that do speak.
- llama.cpp's main branch writes text only for `lfm2a`; speech is in the unmerged pull request and in LiquidAI's own runner.

Change: a UQFF keeps the depthformer and the tables among its residual tensors and the codec's files beside them; a GGUF load takes
the two companions of its quantization, or the only pair there is. Files made before this must be written again to speak.

Not covered: the published GGUFs' values. Only their headers were read; the tests write the same names and shapes from the tiny
checkpoint, where every reply is the published code's.

## Run 23 - 2026-12-25 08:27

Question: does the published LFM2.5-Audio-1.5B speak from a UQFF we write?

Command: the tiny test's check (`assert_a_uqff_speaks`) pointed at the checkpoint, text model in Q8_0, F32, on the CPU: a spoken question
answered greedily by the model that writes the file, then by one that reads it.

Finding: yes. Both say "Hi there! What can I help you with today?" with the same 172800 bytes of audio, and the depthformer and the
tables that are read are bit for bit the checkpoint's.

A first try failed for want of `depth_embeddings.N.to_logits` in the file. Those eight are copies of the embeddings they are tied to.
`audio_embedding.to_logits` is no copy, and is left out too: the published code never reads it.

Not covered: the text model without quantization, since a UQFF always quantizes it, and the GPU.

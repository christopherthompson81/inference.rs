# Audio buffers

A buffer a client pushes PCM into while its user talks, encoded block by block, that an ordinary chat request then names
in place of a clip. It saves the audio encoder's time, not the prefill's. Builds on the causal tower and its streaming
state (`fish_realtime_investigation.md`).

## Run 1 - 2026-12-29 09:56

**Read.** `AudioBlocks` and `AudioEncoder::forward_causal`; `inference_api::transcription_session` and core's
`TranscriptionStreamOp`; `/v1/realtime`; the file store (owner, expiry); how a chat's clip reaches a model
(`parse_audio_url`, `SequenceAudios`, `expand_audio_blocks`, `step_audio_clips`); the encoder cache; `WordTimestamps`, a
request the engine answers between steps without a sequence.

**Question.** What holds the encoded blocks, how does a request name them, and what does the prefix cache see?

**Design.**

- **Two halves.** `inference-api` keeps the buffer: id, owner, model, all samples so far, expiry. The model's engine keeps
  what it heard: the encoder's streaming state and the embeddings of the blocks so far, under a number of its own. Device
  memory so goes with the model when it is unloaded, and no tensor leaves the engine.
- **The samples are the truth, the embeddings a saving.** Each message says how many samples came before its own. An
  engine that holds another count (it was reloaded, or a push was abandoned halfway) does nothing but say how many it
  has, and the rest is sent again. An engine that lost everything costs one more encode, never a wrong answer.
- **How a request names it.** `{"type": "audio_url", "audio_url": {"url": "buffer://<id>"}}`, beside `media://<n>` for
  attachments. It resolves to the buffer's samples as a clip, so everything after it (placeholders, token counts, the
  prefix cache's hash) is what the same clip sent whole goes through, and a buffer and its clip share cached prefixes both
  ways.
- **How the embeddings reach the forward.** By the clip's content hash, the one the prefix cache uses: at admission the
  engine looks its finished clips up by the hashes of the sequence's. A step then takes the embeddings of a clip that has
  them and features for the rest. The request type does not change, agent loops that build requests again included.
- **Not the encoder cache.** It evicts by count or bytes, its entries come from forwards, and the audio models do not use
  it. A buffer's life is known: until it is deleted or expires.
- **Still being pushed to.** The first request that names a buffer ends it: the last block, shorter than a second, is
  encoded with its padding, and later pushes are refused (409). A conversation sends its history again with every turn, so
  a name must keep meaning the same clip. The alternative, a copy of the state per request, would let an earlier turn
  change under the conversation.
- **Used twice.** The same clip, nothing encoded again.
- **Evicted, dropped or expired.** A name that is gone, or another owner's, is not found. A request already admitted has
  its samples, and its embeddings if the engine had them; one still queued encodes the clip as if sent whole.
- **Another model's request.** The clip, without its embeddings.
- **Models.** `CausalAudio` (start, hear samples, end) is what a model whose encoder is causal implements; it returns the
  embeddings of each push, which is what a live turn that prefills as it hears needs too. A model without it refuses to
  open a buffer, by name: keeping samples for it would promise a saving it cannot give.
- **Rate.** The model's own, stated when the buffer opens; another is refused. A stream resampled in pieces is not sample
  for sample the clip resampled whole, so its answer could differ from the clip's.
- **Limits.** Ten minutes of audio a buffer, 16 buffers an owner, 64 in all, and an expiry of ten minutes after the last
  use, up to an hour on request.

**Implies.** Engine first: the trait and Fish's implementation, the store beside the engine, then `inference-api`.

## Run 2 - 2026-12-29 10:20

**Command.** `scripts/local_ci.sh --tests --filter='test(/^audio_buffers_tiny::/) | ...'` on the tiny Fish checkpoint:
clips of 9001, 16000 and 70001 samples pushed in pieces of 1, 1237, 0, 37003, 399 and 7001 samples, against the clip in
one request.

**Question.** Is the answer the clip's, and does a buffer live through its model being unloaded?

**Finding.** The pushed clips answer as the whole ones (ids equal, log-probabilities within 3e-3), used twice, and the
engine's counter shows the request took its embeddings from the buffer. The unload test failed first, and not for the
buffer: `The number of <|audio_pad|> tokens (0) must match the number of audio clips (1)`. A chat reads the
placeholders' text from the model's category, which an unloaded model does not have, so any clip or image sent to an
unloaded model failed. The same line read the default model's category whatever model the request named.

**Implies.** A chat with media loads the model it names first and asks that model for the placeholders. Its own test: an
audio model behind a default that hears nothing, asked before and after an unload.

## Run 3 - 2026-12-29 10:33

**Command.** The same tests with `--cuda` on the RTX 5080.

**Question.** The same answer on CUDA, and does the clip sent whole reuse the prefix its buffer left?

**Finding.** The same answers. The prefix test failed first, with 0 cached tokens, on the CPU too: only paged attention
keeps the recurrent state a repeated prompt starts from, and a hit never ends inside a clip, which a prompt of one clip
and two letters always does. With text longer than a block after the clip, on CUDA with paged attention, the whole clip
reuses the buffer's prefix.

**Implies.** The hash is the clip's, as designed.

## Run 4 - 2026-12-29 10:34

**Command.** The CPU tests with the code broken: a fresh encoder state for each block, no owner check, no expiry.

**Question.** Can the tests fail?

**Finding.** The multi-block clip moves by 0.05 in log-probability and fails, as do the owner, expiry and unload tests.
The clips of one block pass, as they should: they have no earlier block to hear.

## Run 5 - 2026-12-29 11:15

**Command.** `inference serve --prefix-cache-n 0 --pa-context-len 4096 --moe-expert-cache 100` on the Q4_K_M GGUF of the
35B text model and its Q8_0 projector, RTX 5080, 11.4 GiB. Generated speech (espeak-ng) of four lengths, sent whole as a
WAV data URL and pushed in 200 ms pieces, alternating, 7 times each after one warm-up. The buffer's time counts the last
push, which comes after the user stops talking. Greedy, no thinking. Dev-profile build; other builds shared the CPU.

**Question.** How much sooner does the first token come?

**Finding.** Medians of the time to the first token:

| Clip | Whole | Buffer | Saved |
|---|---|---|---|
| 5 s | 1238 ms | 1229 ms | 9 ms |
| 20 s | 1749 ms | 1713 ms | 36 ms |
| 60 s | 2177 ms | 2025 ms | 152 ms |
| 180 s | 2819 ms | 2340 ms | 479 ms |

A push takes 3 to 6 ms, and at most 37 ms when it completes a block. The rest of the wait is the prompt, read here with
part of the experts in host memory. The texts were not always equal (5, 5, 1 and 7 of 7).

**Implies.** The saving is the encoder's time and grows with the clip; for the short turns of a conversation it is
nothing much, and part 1 (prefill as the user talks) is where the wait is. Why the texts differ has to be known.

## Run 6 - 2026-12-29 11:18

**Command.** The same server: the first token's log-probability, 8 times each, for the clip whole, in one push and in
200 ms pushes; then for the whole clip with 1% of its samples moved by one 16-bit step, 8 seeds.

**Question.** Is the difference rounding, or does a buffer hear something else?

**Finding.** Right after other lengths, the whole clip's own answers differ from run to run (0.40 to 0.46 at 20 s, and
its texts too), which I put down to the expert cache changing which experts run on the CPU; I did not test that. Once
one length is repeated they repeat exactly at 5 and 20 s:

| Clip | Whole | One push | 1 s pieces | 200 ms pieces | Whole, samples moved |
|---|---|---|---|---|---|
| 5 s | -0.1138 | -0.1124 | -0.1329 | -0.1329 | -0.0967 to -0.1274 |
| 20 s | -0.4008 | -0.4018 | -0.3919 | -0.3919 | -0.3447 to -0.4329 |

How the samples are cut does not matter beyond how many blocks go through the tower at once (up to 30 in a whole clip, one
in a stream), which rounds differently in BF16. The shift is about that of an inaudible change to the clip: within its
range at 20 s, 0.006 past it at 5 s.

**Implies.** On the f32 tiny model a buffer answers as its clip within 3e-3. On real BF16 weights it answers as the clip
up to rounding, so a greedy text can differ where two tokens are nearly tied. Encoding a whole clip a block at a time
would make the two exact, and cost whole clips the batching.

# A live audio turn

Whether the engine should read a turn's prompt while its user still talks, on top of audio buffers, which already encode
it (`audio_buffers_investigation.md`). A design study: no code was written.

## Run 1 - 2026-12-29 21:05

**Read.** The audio buffer runs; `heard_audio.rs`, `CausalAudio`, Fish's `AudioBlocks`; the paged scheduler, prompt chunk
plans, block hashes and recurrent checkpoints; `reply_warmup.rs`; the expert offload; prefill figures in the logs.

**Question.** With a buffer only the prefill is left when the request arrives. What does it cost, and what would remain of
it if the engine had read the audio as it came?

**Finding: the prompt.** A second of audio is 15 tokens (13 and two markers), so 5 s are 75, 30 s 450 and 180 s 2,700,
beside some 25 of template and question. What cannot be read ahead is the last block, the text after the clip and the
start of the reply: 25 to 45 tokens, more by up to a block (32) if the rest is reused from the prefix cache.

**Finding: all experts on the GPU.** Never measured for this model. Qwen3.6-35B-A3B, the same shape, reads 512 tokens at
about 4,230 tok/s on the 3090 (`exl3_investigation.md` Run 29) and 1K to 8K at 3,900 to 4,600
(`moe_offload_reservations_investigation.md`). From those rates:

| Clip | Prompt | Prefill left with a buffer, estimated |
|---|---|---|
| 5 s | 100 tokens | under 50 ms |
| 30 s | 475 | about 110 ms |
| 180 s | 2,725 | about 0.6 s |
| 300 s | 4,525 | about 1.1 s |

A live turn still runs a last step, so it saves less than these. Nobody notices it in a conversation's short turns.

**Finding: experts in host memory.** On the 5080 a buffer's first token takes 1,229 ms at 5 s, 1,713 at 20, 2,025 at 60 and
2,340 at 180 (audio buffers, Run 5). It grows far slower than the prompt: a step of more than 8 tokens (`SPLIT_MAX_TOKENS`)
copies each uncached expert it routes to over the bus, and 100 tokens already reach most of them. So the last short step
of a live turn is not cheap either. What it costs is in no log, and it decides the matter on this card.

**Implies.** One short run on the 5080: clips of 1, 2, 5, 30 and 180 s, and 30 words more on a cached prefix. It is queued
behind two suites; its numbers go in the next run.

## Run 2 - 2026-12-29 21:37

**Command.** The 4-bit GGUF served on the RTX 5080 with an expert cache of 100 per layer and a context of 4,096, as in Run 5
of the audio buffers; seven requests each, of one token. Whole clips without a prefix cache, then text of 30 words added
to a prompt whose start is cached.

**Question.** With the experts in host memory, what does the short last step of a live turn cost?

**Finding.** Median, and the range:

| Whole clip | First token |
|---|---|
| 1 s | 605 ms (598 to 617) |
| 2 s | 786 ms (777 to 801) |
| 5 s | 1,144 ms (1,136 to 1,160) |
| 30 s | 1,800 ms (1,778 to 1,808) |
| 180 s | 2,533 ms (2,526 to 2,650) |

| Tokens left after the cached ones | First token |
|---|---|
| 58 (of 154) | 1,198 ms (1,188 to 1,277) |
| 35 (of 547) | 527 ms (420 to 683) |
| 3 to 10 (of 2,570) | 44 ms (17 to 219) |

The last step of a live turn is 25 to 45 tokens, and up to 32 more for the block: 0.5 to 1.2 s here. That leaves:

| Clip | Prefill | A live turn would save, offloaded | All experts on the GPU, from Run 1 |
|---|---|---|---|
| 5 s | 1.1 s | nothing to 0.6 s | under 50 ms |
| 30 s | 1.8 s | 0.6 to 1.3 s | about 0.1 s |
| 180 s | 2.5 s | 1.3 to 2.0 s | about 0.6 s |

The savings are differences of medians, not a live turn measured. The added words repeat ones of the prompt, whose
experts may still be cached, so real ones may cost more. The third row is of steps too short to copy experts for
(8 tokens at most, but for the first tries), so it says nothing of a turn's end.

**Finding: the cost.** Reading a second or two of new audio takes 0.6 to 0.8 s on this card. Following a talker second by
second would keep it busy for over half of the time, and hold up other requests by as much each time.

**Implies.** The gain is in clips of half a minute and more on a card that cannot hold the experts, the one place where
following along costs the most. The step of a few dozen tokens is slow by itself, for every short follow-up in any chat.

## Conclusion: do not build it now

- Where the model fits on the GPU, a live turn saves what nobody notices in conversation: under 50 ms at 5 s, about 0.1 s
  at 30 s. On clips of minutes it is half a second to a second, but those are dictation rather than turns.
- Where it does not, prefill is nearly all of the wait: the buffers save 9 ms of 1,238 at 5 s and 479 of 2,819 at 180 s
  (audio buffers, Run 5). Yet a live turn would keep its slow last step. Of a 5 s turn it saves 0.6 s at best and maybe
  nothing; of 30 s, 0.6 to 1.3 s. For that it keeps the card busy while the user talks.

The better target on the offloaded card is that last step, which also ends every short follow-up in any chat: 35 tokens
take 0.5 s and 58 take 1.2 s. Up to 8 tokens the missing experts run on the CPU; past that they are all copied. Whether
the limit of 8 is right is a measurement of its own, and was not made here. If the step gets much cheaper, a live turn
would save more on that card, and this conclusion should be looked at again.

So it should if clips of minutes become ordinary turns, or a model that reads several times slower
comes to use the buffers.

## If it is built

Two ways to read ahead:

1. **A sequence held open.** A new scheduler state, which keeps a slot of `max_num_seqs`, a recurrent slot and its K/V
   while the user talks or walks away. It needs its own time limit and preemption, and a preempted turn is read again.
2. **Warm-ups over the growing clip.** The engine already prefills a finished reply for the next turn as a request of one
   token whose K/V and recurrent state stay in the prefix cache (`queue_reply_warmup`). The same can follow a buffer:
   after a push, prefill the conversation up to the last whole second. An idle turn then holds only prefix-cache entries,
   which give way under pressure, and the answer is an ordinary chat request. It loses up to one block to alignment.

The second is the smaller and leaves the scheduler alone. What stands in its way:

- A clip is one item to the prefix cache, hashed whole, and a hit never ends inside it. Each second has to be a span of its
  own, hashed by the samples up to its end (and the 15 ms after it that its block reads). A step then takes the blocks it
  holds, sliced from the buffer's embeddings. Long clips could also be read in chunks, where today one is one step.
- Each warm-up leaves a recurrent state in a small pool. A longer one has to replace the one before it, or a turn would
  push out other conversations' states.
- One warm-up at a time, the next taking all that has arrived, and none while another request waits.

Public surface: opening a buffer would take one optional field, the conversation the clip will be sent in. The answer stays
a chat request that names the buffer, so the C ABI needs no new function. If the request differs from what was announced,
its prompt is read as today.

Size and order, estimated from the code read, not from a trial:

| Step | Lines, without tests and docs | Useful alone |
|---|---|---|
| 1. Each second of a buffer's clip a span of its own to the prefix cache, its embeddings sliced for a step | 250 to 350 | Yes: a clip asked about again after it grew reads only the new part, and long clips could be read in chunks |
| 2. Warm-ups that follow a buffer, each replacing the last one's recurrent state | 200 to 300 | No |
| 3. The conversation as a field on opening a buffer, through HTTP, the C ABI and the SDKs | about 100 | No |

A sequence held open instead would take 1,500 to 2,500 lines, most of them in the scheduler and its preemption.

An idle turn costs others no slot and no time limit is needed: its K/V are prefix-cache entries and go first under
pressure, and the buffer ends by its own limit. It belongs to the buffer's owner, as the cache entries do. Without paged
attention there is no gain, since a recurrent model's state is then not kept at a prefix. Only one model encodes a clip
as it comes (`CausalAudio`), so only it would have live turns.

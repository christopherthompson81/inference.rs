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

## Design so far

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

Open: the run above, then whether to build any of it, its size and its steps.

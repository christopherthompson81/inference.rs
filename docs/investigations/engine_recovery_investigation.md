# Engine recovery after a panic

What a panic on the engine thread leaves behind, and what a restarted engine must not inherit.

## Run 1 - 2026-12-25 06:46

Command: `cargo nextest run -p inference --test integration -E 'test(/^engine_recovery_tiny::/)'` on the CPU, with the
new tests and no change to the engine. Each test takes a tiny checkpoint's greedy replies to four prompts, ends the engine
three times by a logits processor that panics while another request decodes beside it, and asks for the four again.

Question: does the reported fault reproduce through the SDK, and on which models?

Finding: 8 of 8 fail. Seven fail at the first request after the first crash with `The service is temporarily
unavailable`: the panic drops the request channel before the thread has ended, so the engine is not yet seen as ended and
the send fails. The eighth, Gemma 4 with a sliding pool, fails before any crash with an internal error.

Implies: the request that meets the ending engine has to wait for it and restart it before the state left in the pipeline
can be seen at all. Gemma 4 first needs its own error read.

## State that outlives an engine

Read from the code before the change, with what a restart does to each since.

| state | on a restart before | on a restart now |
| --- | --- | --- |
| recurrent slots, prefix snapshots' slots, the graphs' pad slot, DeepSeek V4's compressor pool | kept with their old owners | freed, whoever owns them |
| sequence ids | from 0 again, equal to the old owners' | go on |
| K/V block manager with its sliding pool, scheduler, prefix cache | built anew | the same |
| normal and full K/V caches of a model without paged attention | the last step's tensors kept | emptied |
| drafter state (external, built-in heads) | kept by the old ids | released for every id ever drawn |
| a model's own per-sequence state (audio towers) | kept by the old ids | reset |
| captured CUDA graphs | left by a panic, then freed by whichever thread dropped the old engine's handle | freed on the ending engine's thread |
| encoder caches, keyed by the media's content | kept | the same, still valid |
| sessions and files of the API | lost | carried over |
| a streamed transcription whose push panicked | kept half pushed | dropped |
| locks a panic poisoned: the caches, the decoder's graphs, DFlash, the MTP graphs | poisoned, so every later step panics | cleared |

## Run 2 - 2026-12-25 06:59

Command: the same tests with the release in place, and two more (an operation after a crash, a panic in a picture's
preprocessing).

Finding: 4 of 10 pass. The metrics recorder of the tests sets a gauge to 0 when it is read, so a second look saw nothing;
the tests now read a Prometheus recorder. Tokenizing took another field than the test sent. Gemma 4 fails with `argmax
received invalid logits`.

## Runs 3 to 5 - 2026-12-25 07:02

Command: the tests again, then Gemma 4 alone with its prompts in several orders, prefix cache on and off, on the CPU.

Finding: a prompt that hits the prefix cache of the tiny Gemma 4 with a sliding pool gets NaN logits on the CPU, in F32 and
BF16, on a freshly loaded engine. Without a prefix cache every order passes. This is no matter of recovery: the sliding pool's
test runs without the prefix cache on the CPU, and the fault is left open here (on CUDA the hits are right, Run 9).

The recurrent slots of a model without paged attention were one short after a crash: the load's trial run leaves a snapshot
that a restarted engine has no reason to hold. On a single-threaded runtime no trial run happens, so that test uses one.

## Run 6 - 2026-12-25 07:08

Command: the ten tests, whole and with one fault put in at a time.

| fault | fails |
| --- | --- |
| nothing released at a restart | the 5 with recurrent state: slots still held |
| the cache's slots not released | the same 5 |
| ids start over (which also skips the release) | the same 5 |
| ids start over at 1, the release still done | none |
| drafter state not released | none |
| a refused request is not sent again | 9, all with `The service is temporarily unavailable` |
| a panic in the inputs processor not contained | the picture test |

Implies: the release alone makes a restarted engine right. Ids that go on are a second guard, for what a model keys by id and
the release might miss, and the drafter's release only gives memory back; neither is seen by a test on the CPU.

## Run 7 - 2026-12-25 07:22

Command: the picture test, whose first form did not panic at all (a patch size of 0 is refused), with a LLaVA whose
preprocessor config lacks its crop size, beside a text request that is decoding.

Finding: the contained panic failed its request alone, but the text request beside it went on with other tokens. A failed
prompt step empties the pipeline's cache, and the engine still believed that the decoding rows were in it. Any error of a
prompt step did this in a model without paged attention, not a panic only.

Implies: the engine forgets which rows the pipeline holds before a prompt step rather than after one that succeeded. The text
request then matches its undisturbed trace, with paged attention and without.

## Run 8 - 2026-12-25 07:28

Command: the ten tests with `--features cuda`, one of them drawn out over three crashes with the slot counts printed.

Finding: 7 of 10 pass; the three hybrid paged ones hold 5 slots after a crash and 4 before, no more after the second and third.
In F32 the tiny model's graph capture fails, which turns graphs off and frees their pad slot. The restarted engine took the
pad slot before it looked whether graphs were off, and nothing gives it back then.

Implies: look first. The tests use BF16 on CUDA, so that they decode through captured graphs.

## Run 9 - 2026-12-25 07:31

Command: the ten tests on CUDA again, then with nothing released at a restart; beside them Gemma 4's repeated prompts.

Finding: 10 of 10 pass. Without the release the 5 with recurrent state fail, as on the CPU. Gemma 4's prefix hits (128 and 96
tokens) answer as without one, in F32 and BF16, so the NaN of Run 5 is the CPU's alone.

## Run 10 - 2026-12-25 07:50

Command: `image_sizes_tiny::a_kept_prefix_changes_no_built_models_answer` and the same for the fixtures: six chat requests
whose prompts share a prefix ahead of, behind and through their pictures, with a prefix cache and without, on the CPU with
paged attention and without; 53 tiny checkpoints that read pictures.

Question: which models fail when a prompt with a new picture hits the prefix cache?

Finding: MiniMax M3 VL without paged attention (it counts the placeholders of the expanded prompt again), and LLaVA 1.5 and
LLaVA-NeXT with paged attention (a hit behind one of two pictures: "2 image placeholders but 1 images"). GLM-5.3-Flash reads
its clips off the prompt as MiniMax does, but its short prompts never hit here. The others answer as without a cache.

With replies of one token more prompts hit, and other faults show, all of them with plain text too:

- EXAONE 4.5, Muse Spark and dots3-note without paged attention: the second turn of a chat fails with `argmax received
  invalid logits`.
- Inkling 2: the second turn answers with other tokens than without a cache (-3.08 for the first against -3.14, another id).

Implies: the first two are fixed with the pictures; those two faults are of the prefix cache itself and stay open.

## Run 11 - 2026-12-25 08:19

Command: the second turn of a chat for EXAONE 4.5, Muse Spark, dots3-note and Inkling 2 on CUDA in F32, with text and with
pictures, with a prefix cache and without, paged and not. The recovery tests ran again on CUDA too: 10 of 10 pass.

Question: are the open faults of Run 10 the CPU's alone?

Finding: EXAONE 4.5, Muse Spark and dots3-note answer as without a cache, so their NaN is the CPU's, as Gemma 4's in Run 5.
Inkling 2 is right with paged attention and wrong without: -3.150 against -3.055 with text, another token with pictures.

Implies: two separate faults. A prompt behind a kept prefix gives NaN on the CPU without paged attention for some models
(cause not looked for), and Inkling 2 restores a non-paged prefix wrongly on both devices.

## Run 12 - 2026-12-25 08:26

Command: the kept-prefix sweep of Run 10 on the CPU, each chat with replies of one token as well as three.

Question: which models answer otherwise behind a kept prefix once the prompt itself is kept to its end?

Finding: EXAONE 4.5, Muse Spark and dots3-note fail without paged attention, and Inkling 2 answers with token 84 (-3.363)
instead of 59 (-3.232), with paged attention asked for or not: on the CPU it runs without either way.

Implies: the faults of Run 10 reproduce in the sweep. A greedy token hides small differences, so the sweep needs scores.

## Run 13 - 2026-12-25 08:29

Command: the sweep with token prompts added (75 tokens, one more, 20 more, the same again, another end), comparing the
eight best log probabilities; attention masks cut to the newest keys in `Sdpa::run_attention`; Inkling 2's convolution
states zeroed only when a sequence starts at token 0.

Question: is the NaN a causal mask wider than a window's cache, and Inkling 2's fault its restored states being zeroed?

Finding: Inkling 2 agrees with the uncached prefill. The NaN stays, and shows in seven models: a dead end as far as it
goes. The cut mask is a view of the wide one, and the CPU kernel finds a row by the mask's dims, not its strides, so it
read other rows, some of them all -inf. New: Qwen2-VL and Qwen2.5-VL score wrongly, paged or not.

Implies: the CPU kernel has to read a contiguous mask.

## Run 14 - 2026-12-25 08:35

Command: Run 13's sweep with the CPU kernel's mask made contiguous.

Finding: every model agrees but Qwen2-VL and Qwen2.5-VL (0.1 to 1 off in log probability). Their `forward` computes the
rope index over the tokens it is given, from 0, whenever there are several: a text tail behind a kept prefix takes the
positions of the prompt's start. On the paged path too.

Implies: another cause, left open. The sweep passes over the token prompts of these two.

## Run 15 - 2026-12-25 08:39

Command: the token prompts through some 70 text checkpoints (the built ones and `published_tiny`), CPU, paged and not.

Finding: Gemma 4 agrees, over its sliding pool too, so its NaN had the same cause. Three others stand out:

- Beam and Maple differ by up to 0.0025 one token past the prefix. With `INFERENCE_RS_CPU_KV_F32=1` they agree, so it is
  the f16 of the keys and values kept on the CPU. The tolerance is 0.01.
- Qwen4's tiny Flash-Next without paged attention refuses the request: `token window 75..76 is outside a 1-token sequence`.
  The window is cut from the sequence's tokens, which after such a hit are the tail alone. Left open.
- DeepSeek V3.2's checkpoint has a context of 64 tokens, too few for these prompts, and is not covered.

RWKV and Llama 4 keep no such prefix.

## Run 16 - 2026-12-25 08:44

Command: the sweeps, `engine_recovery_tiny` with the CPU's prefix cache back on for Gemma 4, and a new test of an AnyMoE
model over tiny Llamas that trains its gate, saves it and loads it.

Finding: 14 of 14 pass. The AnyMoE model loads, trains and answers now that its pipeline lends the target's cache.

Command: the same with three changes undone at once (the contiguous mask, the start-of-sequence check, the AnyMoE cache).

Finding: every test that covers them fails. The mask reaches 24 of the models here without paged attention, Gemma 4 with
it, and the start check Inkling 2. AnyMoE panics with `entered unreachable code` at load: no AnyMoE model could be served.

## Run 17 - 2026-12-25 09:05

Command: `kept_prefix_tiny`, `anymoe_tiny`, `engine_recovery_tiny` and the graph tests of inference-nn, inference-core and
inference-drafters on CUDA, with one guard owning a capture (its event tracking, process lock and the discard).

Finding: 66 of 67 pass, with them a panic inside a capture and an ordinary operation after it. The score sweep fails:

- gpt-oss is 0.02 off and the FP8 checkpoints up to 0.11, Ling 3's before any prefix is kept: the rounding of kernels that
  read 16-bit operands. The tolerance on CUDA is 0.03, and 0.15 for FP8 as in `published_tiny`.
- MiMo V2 Flash without paged attention fails a 20-token tail: `got buffer of size 40960 which is compatible with shape
  [1, 20, 16, 192]`. `try_fattn` gives a packed output the queries' shape, and its values are 128 wide. Left open.
- Inkling 2 agrees with the uncached prefill, paged and not.

## Run 18 - 2026-12-25 09:22

Command: the final state on the CPU (98 tests of the models concerned, 553 of inference-nn) and on CUDA (262); then the
capture test with the discard skipped while panicking.

Finding: all pass; the broken guard fails its test, the stream still capturing.

Open: the rope positions of Qwen2-VL and Qwen2.5-VL behind a kept prefix (every backend, paged too), Flash-Next's token
window and MiMo V2 Flash's values without paged attention. The sweeps name and pass over them. A Vulkan capture has the
same gap on a panic as the CUDA one had.

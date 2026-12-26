# Newer models: HunyuanOCR's and DeepSeek V4's drafters, DeepSeek V4.1, Hy4-flash

What each differs in from the relative that already runs, what its license allows, and what the ports were measured
against. Code under a license with field-of-use or territorial terms was not read for porting.

## Run 1 - 2026-12-26 00:15 (survey)

Question: how much work is each, in which order, and from which source may it be ported?

Read: public configs, licenses, `model.safetensors.index.json`, the headers of the safetensors files (ranged requests),
and the model code where its license allows.

| Model | License | Files | Differs from | How |
|---|---|---|---|---|
| HunyuanOCR `dflash/` | Tencent Hunyuan Community (excludes the EU, UK and South Korea; its use restrictions propagate) | 0.36 GB beside 2.24 GB | our DFlash | nothing: 5 full-attention layers, blocks of 16, taps [1, 8, 15, 22] of 24 |
| DeepSeek-V4-Flash-DSpark | MIT | 166.9 GB | our DeepSeek V4 and DSpark | the drafter's stages are whole V4 layers with hyper-connections and experts |
| DeepSeek-V4.1-Flash | MIT | 510.3 GB | our DeepSeek V4 | compressed keys, picks and candidates shared between layers, carried hyper-connection weights, n-gram tables (two of 384M rows), other image layout |
| Hy4-flash | Tencent Hy 1.0 (Apache-derived, with commercial terms for hosted use that propagate) | 440.5 GB | our Hy4 | see below |

HunyuanOCR's `dflash.py` was left alone: the weights are a plain DFlash drafter, which the implementation here already
runs once a model can offer its hidden states to it.

Hy4-flash against Hy4: 42 layers that alternate sparse (12) and sliding-window (512) latent attention with attention
sinks and a gated output, sandwich norms, 512 experts in a latent of 1536 with 16 to a token, an indexer over keys
pooled by 4 (512 groups kept of 2048 candidates), n-gram tables at layers 2, 12, 22 and 32, interleaved M-RoPE for
vision, and a 5-layer block drafter of its own. transformers has `hy_v4` but no `hy_v4_flash`. The only permissive
implementation is llama.cpp's (`src/models/hy-v4-flash.cpp`, 1,133 lines, MIT).

Implication: that order. Hy4-flash is a port of its own, with no Python reference that may be used for goldens.

## Run 2 - 2026-12-26 00:45

`cargo nextest run ... -E 'test(/deepseek_v4_(published_)?tiny::/)'` with the goldens written anew.

Question: does the DSpark drafter draft as the published `inference/model.py`?

Raw: everything compiled; `dspark_drafts_as_published` failed in the reference script, `assert not left.missing_keys`:
the published model has its embedding and head under every `mtp.N` as well, which the checkpoint does not store.

Implication: the script allows those names alone. Nothing learned about the drafter yet.

## Run 3 - 2026-12-26 00:50

The `mtp.*` part of the published headers, listed and compared with what the loader and the tiny checkpoint name.

Raw: all names and shapes agree (`main_proj` 4096 x 12288, `markov_w1` and `markov_w2` 129280 x 256, FP8 scales for
128 x 128 blocks, experts in MXFP4). `compress_ratios` has 46 entries for 43 layers and 3 stages.

## Run 4 - 2026-12-26 01:00

The headers of all 48 files of DeepSeek-V4.1-Flash (96,085 tensors), and the token map of its n-gram tables rebuilt from
its `tokenizer.json` by the published `inference/engram.py`.

Raw: every FP8 scale covers 32 x 32 weights where V4's cover 128 x 128, and an n-gram table's covers 32 values of one
row. 99,092 distinct normalized tokens, as `engram_compressed_vocab_size` says. No `image_pad`, no `hc_head`.

Implication: names and shapes are kept as `crates/inference/tests/fixtures/deepseek_v41_flash_tensors.txt`, which the
tensors of the tiny checkpoint are held to at the released model's sizes.

## Run 5 - 2026-12-26 01:06

The DSpark goldens written anew, then the drafter tests on the CPU and an RTX 3090.

Question: does the drafter draft as published, from its own checkpoint, from llama.cpp's GGUF and from another
checkpoint beside the model, and does it leave the answer alone?

Raw: its own checkpoint and the GGUF within 1.1e-5 of the published logits. From another checkpoint up to 0.31 off, past
the bound of 0.3 guessed for its Q8_0 projections. Drafting changed no answer; 0 of 110 random drafts were taken, and of
a drafter told the answer's successors 15 of 20 and 15 of 40, the second below the half the test asked for.

Implication: both bounds were guesses, and neither says what it should. The first must be shown to be rounding, the
second must follow from what the drafter was told.

## Run 6 - 2026-12-26 01:21

The same, with the model's own drafter quantized to the same type and held to the one from the other checkpoint.

Raw: the two agree to the bit at every step, while each is 0.14 to 1.9 off the unquantized logits. So the difference is
all rounding, and 1.9 on logits of about 6 is what Q8_0 does to a model this small: no bound on it would have meant much.
The taken drafts were 15 where the successors foresaw 19.

Implication: the first bound goes. The count is still to be explained.

## Run 7 - 2026-12-26 01:25

HunyuanOCR itself on an RTX 3090, a page of drawn text read with and without its DFlash drafter, greedy.

Raw: the same 64 tokens both times, which are the text drawn. 39 of 175 drafts taken, 627 against 325 tokens/s, 4.6
against 4.4 GB of VRAM.

## Run 8 - 2026-12-26 01:41

The DSpark drafter that knows the answer again, with the tokens printed and the statistics read twice, half a second
apart.

Raw: 4 rounds and 15 drafts taken, then 5 rounds and 18. The last round's statistics are added after the answer is sent.
18 is what the successors foresee when the step after the prompt drafts nothing, which 22 rounds for 24 random tokens
say as well.

Implication: the test foresees the rounds from the second step on, without the last, and holds the drafter to that count.

## Run 9 - 2026-12-26 02:10

`cargo nextest run ... -E 'test(/^deepseek_v41_tiny::/)'` with the goldens written anew, after three runs from 01:50 on
that ended in the reference script (its n-gram rows come out in bf16; its gate skips a norm when one expert is taken,
which no released config asks for).

Question: does DeepSeek V4.1 run as its published `inference/model.py`?

Raw: the drafter drafts as published (8.1e-6), from its checkpoint and from llama.cpp's GGUF, and a UQFF reads back to
the bit, once E8M0 scales could be saved at all: that panicked. The model itself is 1.2 off on the CPU, 7.1 on CUDA and
4.4 with images. The GGUF does not load.

## Run 10 - 2026-12-26 02:12

The same prompt with the inputs, keys and scores of the three indexers written out on both sides, then those of the
first Engram layer.

Raw: layer 1's inputs differ by up to 7e-4 everywhere, and at one row the sixth and seventh best keys are 6e-5 apart, so
that row picks another key and everything after goes its own way. The difference starts in the n-gram rows read, 1e-3
off: the script had handed the published code the table's decoded values, which it rounded to bf16 once more.

Implication: the script hands over the table as stored. The CPU is then within 5.8e-6, with sparse picks.

## Run 11 - 2026-12-26 02:17

CUDA with the same values unpacked: dense picks, then sparse ones, and the picks of both devices side by side.

Raw: dense within 5.7e-6, sparse 1.2 off by the third token. The scores agree in the first indexer and nowhere after. A
row that can reach fewer keys than it may pick is filled up by CUDA's top-k with key 0 and a score of 0, not minus
infinity, so such rows saw a key that lies ahead of them.

Implication: what a row reaches is read from the scores. The same kernel holds a row of scores in a block's shared
memory, 5 bytes to a key, with nothing that stops a row too long for it.

With the images it was the test: its chat template printed the message's parts as a list. The reference also rounds
pixels to bf16, which is undone there, as it is 1.4e-2 of the answer.

## Run 12 - 2026-12-26 02:25

`cuda_topk_ranks_every_row` with rows of 20,000 scores.

Raw: all values 0, no error: the kernel did not run. DeepSeek V4 picks its compressed keys with the same call, so beyond
about 9,800 of them (39,000 tokens at 4 to a key) its picks on CUDA must be whatever the buffer held. Not run on V4.

Implication: rows longer than 8,192 are sorted. The case passes.

## Run 13 - 2026-12-26 02:26

All of it again with the goldens as written, then without writing them.

Raw: 5.8e-6 on the CPU, paged and not, and from the GGUF, with the published config beside it and without; 6.9e-6 on CUDA
with the values unpacked, 1.6e-2 from the packed files, whose kernels round activations. Drafting changes no answer.

## Run 14 - 2026-12-26 02:36

The images from llama.cpp's pair of GGUF files as well.

Raw: within 1.5e-6 of the published logits from either source, over 6 tokens and two images, one of them shrunk.

Not measured: the released weights (510 GB). Their names and shapes are those of Run 4. Hy4-flash was not started: it is
the port of its own that Run 1 describes.

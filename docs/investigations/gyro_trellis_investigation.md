# AgentionAI's trellis types (Gyro files)

`TQ2_T`, `TQK6`, `TQK7`, `TQP5`, `TQP6` and `TQP7`, ids 144 to 149 of files with an `agention.trellis.state_bits` key.
Reference: ik_llama.cpp `e311981`. Decoding only; no encoder is wanted.

## Run 1 - 2026-12-25 22:22

**Question:** what does a published file hold, and how are its weights rotated?

**Command:** a range request for the header of the Gyro-M-fast file of a Qwen4 35B MoE, and the reference's loader and decoders.

**Finding:** 120 tensors of `TQ2_T`, the gate, up and down expert stacks of 40 layers, each its own tensor; the MTP layer's
are Q5_K and Q4_K. The rest are ordinary types. The rotation is written in the `prism.hadamard.*` keys Ternary-Bonsai files use:
version 1, blocks of 128, explicit signs for widths 512 and 2048, and the 120 names. So the gate and up stacks read
rotated token states and the down stacks rotated hidden rows. The n-gram table is not in the file.

A block is 128 values: an f16 scale `d`, then a circular bit stream. A state is 15 bits of it; `x = state * 0x9e3779b1` and
the values are `d` times points of one table of 2048 pairs, `x >> 21` and (all but the TQP types) `(x >> 10) & 2047`.
`TQ2_T` is a TQK of 8 bits a step whose bytes are stored in reverse.

| | TQ2_T | TQK6 | TQK7 | TQP5 | TQP6 | TQP7 |
|---|---|---|---|---|---|---|
| bytes a block | 34 | 26 | 30 | 42 | 50 | 58 |
| bits a value | 2.125 | 1.625 | 1.875 | 2.625 | 3.125 | 3.625 |

**Implies:** a block's size names its type, so one kernel can read all six from data. The rotation needs no new keys, only a
place in the expert paths.

## Run 2 - 2026-12-25 22:35

**Question:** are the decoded values the reference's?

**Command:** `make_agention_codebook.py` and `make_agention_goldens.py` (the reference's own decoders, 4 rows of 512 random
bytes' values a type), then `cargo nextest run -p inference-quant -E 'test(/agention_trellises/)'`.

**Finding:** yes, bit for bit, for all six. The int8 form of the table (scale 3.984375 / 127) equals the reference's `tq-lut-i8.h`.

## Run 3 - 2026-12-25 23:36

**Question:** do one matvec, one tile loader and one expert kernel for all six types agree with the decoded rows, and what do they weigh?

**Command:** `cargo nextest run -p inference-quant -p inference-nn --features cuda --profile cuda`, filtered to the GGUF kernels, the
expert paths and the op matrix (59 tests); the sizes of the built `.so`s before and after.

**Finding:** all pass, in the first build. The kernels take a block's bytes as data (in the plain matvec's spare
argument; the expert kernels derive it from the stride). Folded stacks match dense experts resident, offloaded and in host memory,
with gate, up and down of one type or of two, at 1, 5 and 80 tokens. The new library, `agention`, is 671,328 bytes, about one type's;
passing the row layout as an argument adds 13,128 bytes over 16 other libraries, for 51,704,112 in all.

**Implies:** no need of an instance a type unless reading the type at run time costs decode speed; the end-to-end run tells.

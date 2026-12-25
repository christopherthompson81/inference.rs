# Encoder attention without a mask

`Sdpa::run_attention` with `AttentionMask::None` and no `FlashParams` is causal on CUDA's flash path for more than one
query and bidirectional on every other path. An encoder has to pass `FlashParams::empty(false)` to be right.

## Run 1 - 2026-12-25 00:34

Question: how far would a variant such as `AttentionMask::Bidirectional` reach, and does any encoder fall into the trap now?

Command: a script over every file outside the tests that calls `run_attention` or names `FlashParams::empty(false)`; the
callers without either parameter then read by hand.

Finding:

- 61 files do one or the other. 46 hold `FlashParams::empty(false)`, about 38 of them encoders, in 11 crates (nn, recon,
  speech, diffusion and seven model families). 94 files and 176 places name `AttentionMask::None`, tests included.
- The enum is matched in `attention/mod.rs`, its mirror `device_map/mask.rs`, `decoder/alibi.rs`, `paged_attention.rs`,
  `mla/forward.rs` and several models.
- No caller found in the trap. `mllama/text.rs` and `minimax_m3.rs` pass a custom mask wherever there is more than one
  query, `voxtral/encoder.rs` is causal by its mask, `quantized_llama.rs` is a decoder.

Implication: wider than the 30 files set as the limit, so nothing is changed. The design, should it be wanted:

1. `AttentionMask::Bidirectional`: `run_attention` sets `causal = false` on the flash path whatever the parameters say, and
   treats it as no mask on the others. Paged attention refuses it. `None` keeps its meaning, so decoding does no more work.
   About 6 files, with a test that a sequence attended with it matches a full mask of zeros on the CPU and CUDA, and that
   `None` does not on CUDA.
2. The encoders then move from `None` with `empty(false)` to it, a crate at a time: the same kernel with the same arguments,
   so no recorded value should move.
3. `FlashParams::empty(false)` goes once nothing calls it, and pitfall 7 of CLAUDE.md with it.

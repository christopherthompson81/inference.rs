# CUDA tests that fail on a Blackwell card only

Two tests of the CUDA suite fail on master with an RTX 5080 (sm_120) beside an RTX 3090 (sm_86):
`inference-nn attention::tests::cuda_cases` (`eager_queries_past_their_buffers_start_on_cuda_match_the_cpu`, off by
~3e-4 against a tolerance of 1e-4) and eight cases of `qwen3_5_text_tiny::concurrent_cases` (a restored prefix decodes
logprobs up to 0.03 from a cold run's, tolerance 1e-3).

## Run 1 - 2026-12-28 19:34

**Question:** which card fails?

**Command:** both tests with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES` 0 (3090), then 1 (5080), master
e3071c823.

**Raw finding:** the 3090 passes both. The 5080 fails both, with the same eight cases and the same logprobs as with both
cards visible.

**Implies:** a precision or kernel choice that differs by architecture. `cublaslt/matmul.rs` asks for
`CUBLAS_COMPUTE_32F_FAST_TF32` for every F32 product, where inference-tensor's own gemm defaults to full F32. The prefix
cases run in BF16, which that setting does not touch, so they may have another cause.

## Run 2 - 2026-12-28 19:35

**Question:** does TF32 cause either failure, and is a row's product the same alone as among other rows?

**Command:** a temporary switch from `CUBLAS_COMPUTE_32F_FAST_TF32` to `CUBLAS_COMPUTE_32F` in `cublaslt/matmul.rs`, and a
temporary probe multiplying 420 random rows, then their last 1 to 384 rows alone, on each card.

**Raw finding:** with full F32 the attention case passes on the 5080; the eight prefix cases still fail with the same
logprobs. The probe's F32 products were within 2e-5 of the CPU's at widths to 256 with TF32 asked for, on both cards, so
only some shapes get a TF32 kernel. In BF16 the 3090 gave bitwise equal rows at every width to 256; the 5080 did not at
64x256 (up to 1.6e-2, one BF16 step) and once at 128x64. At 1024x1024 rows differ on both cards.

**Toolchain:** nvcc and cuBLAS are 13.5 (`CUDA_HOME` of `~/.cargo/config.toml`), cudarc's bindings 13.4's.

**Implies:** the attention case is TF32. For the prefix cases: cuBLAS picks a BF16 kernel by row count, and a cold run
prefills more rows at once than a restored one. Test it in the model with a fixed row count per product.

## Run 3 - 2026-12-28 19:36

**Question:** is the prefix failure only the row count of BF16 products?

**Command:** a temporary `UnquantLinear` path that multiplies rows in fixed blocks of 32, logging where the whole
product differs.

**Raw finding:** every prefix case passes on both cards. On the 5080 the whole products differed at most shapes of this
model (384, 416, 64, 16 and 9 rows, widths 64 to 384), by up to 0.25; on the 3090 almost only at 64 rows of 128x64.

**Implies:** the restore is right. A cold run prefills 416 rows, then 4; a resumed one 32, then 4 on a state computed
from 384. The 3090 passed because its kernels agree at these sizes.

## Run 4 - 2026-12-28 19:37

**Question:** what does full F32 cost against TF32?

**Command:** temporary timing of `CublasLtWrapper::batch_matmul` on F32 attention shapes (values times weights), median
of 15 batches of 20, and the largest error against the CPU.

| heads, queries, keys, head dim | 3090 TF32 | 3090 F32 | 5080 TF32 | 5080 F32 | TF32 error | F32 error |
|---|---|---|---|---|---|---|
| 16, 1, 4096, 64 | 24.0 us | 23.5 | 8.7 | 8.5 | 3.8e-4 | 3.8e-4 |
| 16, 256, 256, 64 | 9.9 | 33.3 | 11.4 | 12.4 | 2.4e-2 | 0 |
| 16, 1024, 1024, 64 | 102 | 263 | 97 | 171 | 4.6e-2 | 1.9e-4 |
| 16, 1024, 4096, 64 | 395 | 1000 | 333 | 606 | 8.8e-2 | 8.2e-4 |
| 32, 1024, 4096, 128 | 1185 | 2097 | 702 | 2377 | 1.0e-1 | 8.9e-4 |

At 2 heads, 3 queries, 5 keys, head dim 8 (the failing test's shape) TF32 is off by 1.1e-3 on the 5080 only: the 3090
gets a full F32 kernel there.

**Implies:** full F32. Only F32 models on eager CUDA attention take this path; the scores beside it already ran in full
F32, half types ask for `CUBLAS_COMPUTE_32F` anyway, and a decode step costs the same.

## Run 5 - 2026-12-28 19:39

**Question:** do the fixes hold on both cards, and do the tests still catch a real fault?

**Change:** the wrapper asks for `CUBLAS_COMPUTE_32F` for every type, with a test of F32 products against the CPU. The
cold runs of the prefix cases take a progressive checkpoint where the resumed run starts (384), so both prefill the same
chunks; the tolerance stays 1e-3 and each case checks where it resumed.

**Raw finding:** the check showed that `a_dflash_agent_turn_resumes_at_the_previous_prompt_snapshot` resumed at 416: since
reply warm-ups (#501) it repeated `a_finished_reply_is_prefilled_with_a_dflash_drafter`. It now cuts the reply short, so
the blocks match past the prompt's snapshot and the warm-up's snapshot does not apply. All pass on both cards, three
rounds each.

With the restore's state copy skipped, every prefix case fails on both cards, by 0.002 to 0.03: a tolerance loosened to
the batched cases' 0.06 would have passed them. With TF32 back, the new F32 test fails on both (1.8e-3 on the 5080,
2.3e-2 on the 3090).

## Run 6 - 2026-12-28 19:42

**Question:** does the whole suite pass with both cards visible?

**Command:** `scripts/local_ci.sh --lint --tests --cuda`

**Raw finding:** exit 0. nextest summaries: 4542 tests run: 4542 passed (3 slow), 128 skipped; 4342 tests run: 4342 passed (13 slow), 247 skipped; 4 tests run: 4 passed, 767 skipped.

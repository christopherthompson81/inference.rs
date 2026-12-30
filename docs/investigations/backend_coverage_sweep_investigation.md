# Backend coverage sweep (#1304)

Gap finding: the same ops, weights and inputs through the CPU, CUDA and Vulkan, in F32, BF16 and F16, against the CPU's
F32 result. A gap is a missing kernel (error), a host round trip (Vulkan's `on_cpu!` and custom ops without a Vulkan
build), a conversion to F32 around a kernel, or a result out of tolerance. Each gap found gets its own issue; this log
tracks the harness and the table.

Slices, in order: (1) the op matrix over inference-tensor's ops, (2) the quantized matmuls by weight type and row count,
(3) attention and caches, (4) the loaders by format, (5) the tiny models end to end, then the speed column.

## Run 1 - 2026-12-15 16:02

Starting slice 1. What exists: Vulkan's backend falls back to the CPU in 22 `on_cpu!` sites plus `scatter_set`,
`scatter_add_set`, `copy_strided_src`, `copy2d` and `const_set` (each copies to the host by hand) and any custom op
whose `vulkan_fwd` returns `None` (`storage.rs` `apply_op1/2/3`). None of them is counted or reported. `cmp` has no
Vulkan kernel at all (always `on_cpu!`). 16-bit reductions over a non-last dim and 16-bit matmuls without a 16-bit
kernel widen to F32 (`widened()`), which only the kit's dispatch counts show (`convert_*` pipelines).

Plan: count each fallback by op and input dtype (`inference_tensor::vulkan::cpu_fallbacks`), and a harness
(`inference_tensor::op_matrix`) that runs each case on a backend in each dtype, classifies it (native / widened /
cpu / error / off), and compares the non-native entries against a committed gap list per backend, so a new gap and a
closed one both fail the test until the list is updated.

## Run 2 - 2026-12-15 16:18

Slice 1 built: `note_cpu_fallback` at every Vulkan host round trip (the 22 `on_cpu!` sites, the five hand-written ones,
custom ops without a Vulkan build in `apply_op1/2/3` and every in-place custom op), `inference_tensor::op_matrix` with
96 cases over inference-tensor's ops (elementwise and strided, broadcasts, compares, reductions and the long row,
softmax/norms, sorts, conversions, matmuls at 1/7/130 rows and odd widths, cat/select/gather/scatter/index_add,
convs and transposed convs, pools, upsampling), each in F32/BF16/F16 against the CPU's F32 result over the same
rounded inputs. Tolerance: the largest error over the reference's RMS, F32 5e-3, BF16 3e-2, F16 5e-3; indices exact.

`INFERENCE_OP_MATRIX_UPDATE=1 scripts/local_ci.sh --tests|--vulkan|--cuda --filter='test(op_matrix)'` wrote the
lists (`crates/inference-tensor/src/op_matrix/{cpu,cuda,vulkan-nvidia}.gaps`). Times: CPU 0.06 s, CUDA 0.8 s,
Vulkan 0.6 s.

CPU (5):
- `conv2d`, `conv2d_stride`, `conv2d_1x1` BF16: error `unsupported dtype BF16 for op matmul` (the im2col product).
  `conv1d` and the plain BF16 matmuls pass.
- `matmul_1_row` F16 off, 2.0e-2: a one-row F16 product (7 and 130 rows pass).
- `softmax_first` BF16 off, 4.1e-2: softmax over dim 0 is composed of ops, each rounding to bf16 (`softmax_last`,
  one fused op, passes). CUDA and Vulkan both pass it in BF16.

CUDA (12): inference-tensor's own `rms_norm` (`no cuda implementation for rms-norm`) and `arg_sort_last_dim` /
`sort_last_dim` (`no cuda implementation for argsort`) in every dtype. Models don't reach them: inference-nn's
`ops::rms_norm` and `ArgSortOp` route CUDA to inference-nn's kernels. Two implementations per op, the lower one
failing on CUDA.

Vulkan (69), all host round trips, no error and nothing off:
- every dtype: `cmp` (eq/lt/ge, and `cumsum` through it), `where_cond`, `erf`, `argsort` (both sorts), `scatter_set`,
  `scatter_add_set`, `index_add`, `conv_transpose1d/2d`, `avg_pool2d`, `max_pool2d`, `upsample_nearest2d`,
  `upsample_bilinear2d` (both corner modes), `to_dtype` from U8 and to U32;
- BF16/F16 only: `index_select` (rows and columns), `gather`;
- `cumsum` BF16/F16 also widens (`convert_bf16`, `convert_half_f16`).

Native everywhere on Vulkan: the unary set but erf, binaries and broadcasts, strided inputs, reductions both ways,
softmax/norms, F32/BF16/F16 matmuls at every shape, conv1d (depthwise too), conv2d (1x1, stride, depthwise), cat,
F32 index_select/gather.

Break probe: Vulkan `affine` adding 0.01 fails the test (`new: affine f32 off ... ceil/floor/round off` through their
`* 4.0`, and `eq` moving from `cpu:cmp` to `off cpu:cmp`); reverted. `--lint --vulkan` 189/189.

Filed: Vulkan compares/where_cond/erf/conversions #1310, sorting #1311, scatter/index_add/16-bit selects #1312,
transposed convs/pools/upsampling #1313; CUDA's tensor-level rms_norm and sorts #1314; CPU BF16 conv2d and one-row
F16 matmul #1315.

## Run 3 - 2026-12-15 16:39

Slice 2, dense quantized matmuls: `crates/inference-nn/src/op_matrix/` builds each type `requantize::writable_types()`
writes (33: F32/F16/BF16, the legacy and K types but Q8_1/Q8_K, IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS and
ik's IQ2-4_K/KS/KSS/KL/KT) at 256 x 2816 (flat imatrix), through `gguf_linear` (new: the loader's own `quant_linear`,
multi-row decode on as decoders load), at 1, 3, 8, 70 and 200 rows. Reference: the CPU F32 product with the layer's
`dequantize_w`. Tolerance 5e-2 (int8 activation blocks). Not covered, no writer: IQ4_KT, IQ5_K, IQ6_K, IQ5_KS,
MXFP4, NVFP4.

Harness change first: the BF16 run of a cm2 prompt matmul dispatched `convert_f16_bf16` (its f16 operand), which the
F32 run does too as `convert_f16`, and it read as widening. A 16-bit run now counts as widened only when it dispatches
more conversion kernels than the case's F32 run, and lists the ones the F32 run lacks.

CPU 6.3 s, Vulkan 6.8 s, CUDA 8.2 s.

CPU: no gaps. CUDA: no gaps (errors and results only: CUDA has no fallback or conversion count).

Vulkan (386 entries):
- 16 types fail at load in every dtype and row count (`<type> weights are not supported on Vulkan`): IQ1_S, IQ1_M,
  IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ2_K, IQ3_K, IQ4_K, IQ2_KS, IQ3_KS, IQ4_KSS, IQ2_KL, IQ1_KT, IQ2_KT, IQ3_KT.
- F32, F16 and BF16 GGUF weights and Q2_K run the whole product on the CPU (`cpu:qmatmul`): their QTensor stays in
  host storage and `QTensor::vulkan_fwd` declines anything but `QStorage::Vulkan`. The loader builds exactly this for
  a GGUF linear stored unquantized.
- BF16 activations: the 8-row multi-row matvec writes f32 and narrows (`convert_bf16`) for every type, where 3 rows
  writes bf16; the `mul_mmc_*` prompt kernels (Q3_K, IQ4_NL, IQ3_S, IQ4_KS at 70 and 200 rows) have no bf16 output.
  The cm2 and int8 matrix-core kernels take bf16 natively.
- F16 activations: every type widens (`widen_f16` in, `convert_f16` out); there are no f16 activation builds.

Kernels by rows (F32, NVIDIA): 1 row `mat_vecs_<t>`, 3 and 8 `mat_vecs_multi_<t>`, 70 and 200 `mul_mm_cm2_<t>` (Q8_0
at 200 `mul_mmq_cm_q8_0`, Q5_K too), `mul_mmc_<t>` for Q3_K, IQ4_NL, IQ3_S, IQ4_KS.

Break probe: Vulkan's quantized forward scaling Q4_K's output by 1.1 fails all 15 Q4_K entries (`off`); reverted.
`--lint --vulkan` 190/190.

Filed: Vulkan's 16 unsupported types #1317, F32/F16/BF16 GGUF linears and Q2_K on the CPU #1318, BF16/F16 activation
conversions #1319; the six types no writer produces (IQ4_KT, IQ5_K, IQ6_K, IQ5_KS, MXFP4, NVFP4) #1320.

## Run 4 - 2026-12-15 17:12

Slice 2b, MoE experts: each writable type's gated stacks (4 experts, hidden 512, intermediate 256, top 2) written to a
temporary GGUF (`gguf_file::write_header`), opened through `GgufWeightSource` and built by `MoEExperts::new` as Qwen's
layers build them, at 1, 3, 8, 70 and 200 tokens. Reference: the routed SwiGLU over the dequantized stacks in F32.

Three harness mistakes on the way, each found by a probe rather than assumed:
- First CPU run: every quantized type "off" growing with tokens (1 token fine, 200 tokens 0.3). Per-token probe on
  Q8_0: each token 3% of its own RMS, batch-independent (a token's output identical in batches of 3 to 8). The
  metric was the fault: the worst value over the whole output's RMS punishes tokens whose outputs are large. Then
  still 7-11% on the 256-block types at 8+ tokens: the CPU quantizes the down projection's input (silu(gate) * up,
  heavy-tailed) to Q8_K, one scale per 256, and the worst value of a long row lands several times its RMS error out.
  The metric is now each row's RMS error over the row's RMS (floored at a quarter of the output's), worst row.
- Unquantized stacks erred in BF16/F16 (`dtype mismatch in mul, lhs: F32, rhs: BF16`): the harness opened the
  weight source in F32 and passed routing weights in the activation dtype. Models open the source in their dtype and
  the router's top-k returns F32 weights (`moe_router_topk`). Fixed both; then the BF16 runs showed `convert_bf16` on
  every type: the harness converting its own weights on the device. `Inputs::held_in` builds them in F32 directly.
- Error messages kept only their first line (`moe experts forward`); the table now joins the chain.

Expert stacks of a type with no Vulkan expert kernel run on the host from the mapped blocks (`MappedCpuExperts`),
dispatching nothing and counted nowhere; it now counts as `cpu:moe_experts_mapped_cpu`
(`inference_tensor::vulkan::note_cpu_fallback` is public for crates above inference-tensor).

Tolerances set from measured worst cases, each with ~2x margin to the next: F32 2e-3, BF16 1.5e-2, F16 2e-3; dense
quantized 1e-2 (CPU and Vulkan worst 5.1e-3); experts 8e-2 (worst 5.0e-2). The table prints each entry's error.

Measured:
- Dense quantized: CPU and Vulkan <= 5.1e-3 every type. CUDA 4-5e-3 except the types with a per-block minimum or
  delta at 70 and 200 rows, in every dtype: Q4_1, Q5_1, Q2_K, Q4_K, Q5_K, IQ1_S 1.6-2.0e-2 (8 rows 3.9-6.4e-3).
- Experts at 200 tokens: Vulkan 0.6-5e-3 (cm2 and grouped kernels); CPU up to 2.8e-2 (Q8_K on the down input);
  CUDA 1.4-2.0e-2, and the same minimum-term types 3.1-4.6e-2 (Q2_K 4.6e-2, Q5_K 4.1e-2, Q4_K 3.8e-2, Q5_1 3.5e-2,
  IQ1_S 3.4e-2, Q4_1 3.1e-2). CUDA's IQ1_M experts 5e-7 (an exact path).
- Tensor ops: CUDA `sum_last` F16 4.4e-3 (sum_long_row 8.1e-4, so the short-row reduction sums in f16), new on the
  list; CPU `softmax_first` BF16 8.2e-3, off the list (four bf16 roundings, within 1.5e-2); CPU `matmul_1_row` F16
  3.5e-3, still on.

Lists: CPU none (dense and experts). CUDA: the six minimum-term types at 70/200 rows, 36 entries. Vulkan experts: 17
types on the host in every dtype (Q2_K and #1317's 16), unquantized stacks converting in BF16, F16 widening
everywhere (#1319).

Break probes: Vulkan's expert combine scaling its routing weights by 1.1 fails 195 expert entries (the host-path
types and float stacks don't pass through it); reverted. `--lint --tests` 3566/3566, `--lint --vulkan` 190/190.

## Run 5 - 2026-12-15 17:58

Slice 3a, attention: `Sdpa::run_attention` as decoders call it, 8 query heads, against softmax(scale QK^T + mask)V
written out in F32 (`crates/inference-nn/src/op_matrix/attention.rs`). Shapes: head 64/128/256/512 at GQA 4 as a
70-token prompt (causal), decode and a 4-token verify against a 300-token cache, and a bidirectional prompt; GQA 1
and 8 at head 128; window 32 (prompt, decode), softcap (prompt, decode), sinks (prompt, decode, windowed prompt) and a
two-block custom mask (a vision encoder's two images). q and k are scaled by 2 (exact) so scores reach a few units.

Causal masks come from `CausalMasker::make_causal_mask`, as decoders get them: `CausalFlash` on CUDA (flash) and
Vulkan, a rank-2 tensor elsewhere. The first CPU run passed `CausalFlash` everywhere and showed BF16 1.6e-2 on CPU
prompts: that's the eager fallback a CPU-mapped layer of a CUDA model takes (`run_attention` builds the mask and
runs `run_attention_noflash`), not the CPU decoder's path, which at 2e-3 matches decode. Noted, not listed.

Measured (each row's RMS error over its RMS):
- Fused paths: F32 <= 3e-6 (Vulkan's flash_attn_cm 8e-4, its f16 matrix-core products), F16 <= 1e-3, BF16 <= 2.3e-3.
- Eager paths in 16 bits: BF16 0.77-1.7e-2, F16 1.1-2.2e-3. The probabilities are rounded to the dtype before P.V.
  Where: every 16-bit Vulkan shape (no BF16/F16 flash kernel: `matmul_bf16_cm64`/`_dot` + `rows_f32` softmax, and
  widened), CUDA head 512 (prompt 1.4e-2, decode 8.4e-3, verify 1.7e-2, bidirectional 1.5e-2; heads 64-256 at
  ~2e-3), CPU windowed decode (8.3e-3; unwindowed decode 1.8e-3) and CPU sinks (8.6e-3, unfused). Softcap cases sit
  lower (3.9-4.6e-3) as the cap flattens the scores.
- Vulkan's F32 flash kernels (`flash_attn_cm`, `flash_decode`) take heads 64 and 128 only; 256 and 512 run eager in
  F32 (exact, slower).
- Vulkan sinks error in every dtype: `softmax_with_sinks cpu_fwd: sinks must be on CPU`. The op has no Vulkan kernel;
  the custom-op host fallback moves the logits but the op carries its sinks tensor inside, still on the device.
  gpt-oss doesn't hit it by default (paged attention on Vulkan), only with paging off.
- CPU sinks decode F16 3.9e-3 against 1.3e-3 for the sinks prompt; within the attention tolerance.

Tolerance for every attention case and dtype: 5e-3, between the fused paths' worst (2.3e-3) and the eager BF16
paths' best (7.7e-3). Lists: CPU 4 (windowed decode, sinks x3, BF16), CUDA 4 (head 512, BF16), Vulkan 59 (23 BF16 off,
all 16-bit widened, sinks erroring).

Break probe: softmax scale x1.02 at the top of `run_attention` fails all 80 attention entries not already listed on
CPU and on CUDA; reverted. `--lint --tests` 3566/3566, `--lint --vulkan` 190/190, CUDA op matrix filter passes.

## Run 6 - 2026-12-15 18:24

Slice 3b, the paged KV cache (`crates/inference-nn/src/op_matrix/paged.rs`): per storage type (dense, F8E4M3, q8, q8/q4,
q4, q3, NVFP4), heads 128 and 256 at GQA 4, caches allocated by `CacheEngine::new` as the loader allocates them, a
300-token prompt written through `PagedAttention::forward` (a first chunk, the masker's mask), then a decode step or
a 4-token verify step over it (`DecodePagedRows::build_materialized`, Standard or FlashInfer metadata as
`AttentionBackendKind::from_cache` picks), against F32 attention over the unrounded K/V.

Harness mistakes found on the way:
- `build()` stages decode tensors on the host for graphs; CUDA rejected them (`slot_mapping must be a cuda tensor`).
  The tests use `build_materialized()`, and so does this.
- Verify passed the masker's 4-token mask. Decoders pass `AttentionMask::None` on every step after a first prompt
  chunk (`DecoderModel::masks`), the metadata's per-row lengths doing the masking. With a mask, a step takes another
  route: GPU through the prompt path (error ~8, garbage), CPU through the custom-mask decode where every row saw
  row 0's 301 keys (probe: each row equal to attention over the first 301 keys to 4e-8). No decoder passes that, so
  not listed; noted in case a model ever does.
- `decode_window` is the step's width (core passes the input width), not 1.
- A GPU build has no paged backend on the CPU (`reshape_and_cache` sends non-Vulkan caches to CUDA: `key must be a
  cuda tensor`), and the loader turns paging off there (`paged_attn_supported_on`). The paged cases now run on
  their own lists (`{backend}-paged.gaps`) where that rule allows, so the CPU list doesn't depend on the build.

Measured (row RMS error over row RMS; decode and verify alike):

| cache | CUDA | Vulkan | CPU |
|---|---|---|---|
| dense | <= 1.8e-3 | <= 1.7e-3 | <= 1.7e-3 |
| F8E4M3 | 3.8-4.8e-2 | refused | refused |
| q8 | 0.9-1.1e-2 | 0.9-1.1e-2 | refused |
| q8/q4 | 8.6-9.5e-2 | same | refused |
| q4 | 0.14-0.15 | same | refused |
| q3 | 0.28-0.31 | same | refused |
| NVFP4 | 0.15-0.19 | same | refused |

CUDA and Vulkan agree to two digits on every quantized type: the cost is the cache's own rounding, amplified by the
sharpened scores (q and k x2). V at 4 bits is most of q8/q4's cost (10x q8). Refusals come at allocation: FP8 "only
supported on CUDA or Metal" (Vulkan, CPU), quantized "requires the CUDA or Vulkan paged-attention backend" (CPU).
Vulkan's 16-bit entries widen (the prompt's eager attention and the cache write's conversions, #1319/#1322).

Tolerances per type, ~1.6x its measured cost: dense 5e-3, F8 5e-2, q8 1.5e-2, q8/q4 0.15, q4 0.25, q3 0.45,
NVFP4 0.3. Break probe (softmax scale x1.05 in `forward_impl`, CUDA) fails all 36 dense, F8 and q8 entries and none
of the 4-bit and lower ones: their tolerance absorbs a 5% scale error. Tightening them needs a reference over the
dequantized cache (a host q-bit quantizer, which `kv_quant` lacks; it has NVFP4's), left as a follow-up.

Lists: CPU paged 72 (every non-dense type refused), CUDA paged none, Vulkan paged 60 (F8 refused, 16-bit widening).
`--lint --tests` 3566/3566, `--lint --vulkan` 190/190, CUDA op matrix 4/4.

## Run 7 - 2026-12-15 18:46

Slice 4, whole models (`crates/inference/tests/integration/model_matrix.rs`): each architecture's tiny random-weight
checkpoint (Llama, Gemma 3, Qwen3.5, Qwen3.8-Flash-Next dense, Nemotron-H, Kimi Linear, Falcon-H1, ERNIE 4.5 MoE),
loaded through the SDK on a backend in F32, BF16 and F16, eager and paged, scoring a 40-token prompt through one
prefill (row 0) and through decode steps from token 32 (row 1); log-probs centred (the shared -ln V dropped).
Reference: the CPU, F32, eager. The sparse Flash-Next fixture accepts 11 tokens, left out.

Tolerance: a random tiny model amplifies rounding by its own measure (CPU BF16 alone: Gemma 3 7.8e-3, Llama 1.8e-2,
Kimi 0.16, Flash-Next 0.30), so no per-dtype constant fits. Each case is held to 2x the CPU's eager error for its model
and dtype, F32 to 2x the CPU's F16 error (Vulkan's F32 multiplies f16 operands on matrix cores). The harness gained
`Case::with_dtype_tolerance`. The CPU column is then the baseline (its eager list holds only errors); CPU paged stays
within 2x eager everywhere. Paged lists apart, by `paged_attn_supported_on` as in the nn matrix.

Errors hide behind "The model failed to process the request."; loads use `with_logging()` so the engine logs the
cause (`error response: ...`). Findings:

CUDA
- Qwen3.5 and Flash-Next in F32: `prepare_recurrence_inputs_cuda only supports f16/bf16, got F32` (eager and paged).
- F16 Flash-Next, Kimi Linear, ERNIE 4.5 MoE: `the model's logits are not finite` (eager and paged). CPU and Vulkan
  F16 run them (CPU F16 errors 2.0e-2, 4.5e-3, 6.1e-3).
- Paged, every hybrid model (Qwen3.5, Nemotron-H, Falcon-H1) in every dtype it otherwise runs: `prompt KV gather
  requires 17792-33024 bytes, exceeding its preflight workspace limit of 0 bytes`, on the first request after load.
  Eager runs them. Unknown yet whether a real-size load sets the limit; first suspect the SDK path's planning.

Vulkan
- Nemotron-H and Falcon-H1 in BF16/F16 (eager and paged): `copy_rows takes 1 rows of a F32 [1, 544, 4] into BF16
  [9, 544, 4]`: an F32 conv-state row into a 16-bit state pool.
- Kimi Linear paged, every dtype: `paged decode of 2 heads over 2 kv heads, head size 80, context 512 (8 chunks)`
  (the paged decode refuses head 80).
- Host round trips a real model takes: Gemma 3 `cmp, where_cond` (every dtype), Flash-Next `index_select` (16-bit;
  paged adds `add, affine, try_clone` in every dtype), Nemotron-H `index_add`, Kimi Linear `argsort,
  rwkv7-state-write, scatter_add_set`, Falcon-H1 `selective-scan-cpu-slots` (F32; its 16-bit runs fail first).
- 16-bit widening on every model (#1319).
- Errors within 2x the CPU's elsewhere: Vulkan F32 1.6e-3 to 6.5e-3 (f16 matrix-core products), BF16 and F16 at the
  CPU's level.

CPU: no gaps, eager or paged.

Break probe: Vulkan's `rms_norm` output x1.01 fails 11 F32/F16 entries over seven models; BF16 slips through (2x a
BF16 error of up to 0.3 is wide). Reverted.

Suites: `--lint --tests` 3567/3567; CUDA op and model matrices 6/6; `--lint --vulkan` failed one test once (190/191)
and passed in six reruns; the failing run's output wasn't kept, so the test is unidentified. The Vulkan model matrix
alone passed five of five.

Follow-up on CUDA's paged hybrid failure: the tiny fixtures' heads are 32 (Qwen3.5) and 16 (Nemotron-H, Falcon-H1),
sizes fattn lacks. With Qwen3.5 at head 64 (its graph fixture's) the paged runs score natively (BF16 2.7e-2, F16
3.8e-3, the eager level). So a hybrid model whose head size fattn lacks gathers its prompt's KV, which the CUDA prompt
admission's preflight never budgets (limit 0). Real hybrids at 64-256 don't reach it.

## Run 8 - 2026-12-15 19:56

Slice 5, the speed column (`inference_tensor::op_matrix::speed`, cases in `inference-nn/src/op_matrix/speed.rs`):
real-width cases timed on each GPU backend against the least time their work can take at the device's measured
peaks. Reported, not asserted (3090 timings drift); `#[ignore]`d, run on request with `--run-ignored only`, the
table printed and written to `INFERENCE_OP_MATRIX_SPEED_TABLE`.

Cases: 4096x4096 dense and GGUF linears (Vulkan's 15 types) at 1, 8, 512 rows; Qwen4's expert stacks (256 x 2048 x
512, top 8) at 1, 8, 512 tokens (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ4_KS, MXFP4, NVFP4; one expert quantized and
repeated); attention decode at 4K and 32K and a 2048 causal prompt, heads 256 (16q/2kv) and 128 (32q/8kv); RMS norm
512 x 2048; softmax over 8 rows of Qwen4's 248,320 vocabulary. Each in F32, BF16, F16. MXFP4 and NVFP4 blocks are a
fixed byte pattern (the quantizer writes neither, which also keeps them out of the correctness matrix).

Timing: 3 warm-up calls, 7 samples of 10, the median; CUDA by events, Vulkan by the kit's per-kernel GPU times
(`VULKAN_KIT_PROFILE`, so a row names its kernels). Bounds: Vulkan the kit's roofline (read 911 GB/s, F16 and BF16
matrix into F32 78.8 / 78.9 TFLOPS); CUDA a 1 GiB device copy and 8192^3 cuBLAS matmuls (803 GB/s, 80.0 / 81.0). A
first CUDA probe read by `sum_all` measured 51 GB/s (the reduction kernel, not memory): replaced by the copy. The
compute bound is the half-precision matrix rate, so int8 prompt kernels can pass 100% (CUDA's reach 112%).
Runtime: CUDA 31 s, Vulkan 52 s.

Findings (Vulkan / CUDA, us; share of own bound):
1. Vulkan F32 dense matvec at 1 row: 2,227 vs 81 (3% vs 103%), `matmul_f32_dot_vec4`; the same kernel at 8 rows takes
   122 (60%), BF16/F16 at 1 row 46 (81%). A one-row F32 dispatch bug.
2. Vulkan BF16/F16 attention (the eager path, #1323): decode 20-33x CUDA (head 128, 32K: 9,720 vs 297; 1-2% of
   bound), 2048 prompt 6-18x (`map`, `convert`, `matmul_*_cm`). F32 takes the flash kernels and beats CUDA.
3. CUDA F32 attention (eager; fattn takes 16-bit): head 128 decode 32K 4,854 vs Vulkan 1,666, 2048 prompt 12,084 vs
   3,178 (4-7% of bound).
4. Softmax over vocabulary rows: CUDA 5,181-5,561 (0% of bound) in every dtype, Vulkan 362-476 (2-4%).
5. CUDA RMS norm (inference-nn's, what models call) in F32: 89 (12%); BF16/F16 5.4 (96%). (inference-tensor's
   `rms_norm` errors on CUDA: #1314.)
6. Vulkan prompt matmuls on `mul_mmcl` (no cm2/mmq_cm kernel): Q3_K, IQ4_NL, IQ3_S, IQ4_KS, MXFP4, NVFP4 at 512 rows
   409-540 (41-53%) vs CUDA 191-244 (88-112%), 2.1-2.7x; the cm2 and mmq_cm types 300-384 (55-72%), 1.3-1.8x.
7. Vulkan Q6_K expert prompt (512 tokens): 4,059-4,080 vs 2,316-2,341 (18% vs 36%); every other expert type's prompt
   is level with CUDA or ahead (Q4_K 1,539 vs 1,970, Q8_0 2,040 vs 2,677).
8. Vulkan 8-row matvecs (verify): Q4_K, IQ4_KS 1.8-2.1x CUDA (31% vs 72%), IQ3_S 1-row 1.7-1.9x; NVFP4 level.
9. CUDA: a GGUF MXFP4 tensor bound as plain blocks has no kernel (`fast_mmvq: unsupported quant dtype Mxfp4`, `no
   CUDA dequantizer for Mxfp4`), linear and experts. Only gpt-oss's bindings turn MXFP4 into its own layer, so any
   other architecture's MXFP4 tensors (llama.cpp's MXFP4_MOE) fail on CUDA; Vulkan runs them (prompt at 20-44%).
10. FP4 expert prompts are the slowest expert type on both: NVFP4 2,393-2,614 (CUDA 24%, Vulkan 19%), MXFP4 Vulkan
    2,326-2,388 (20%).
11. Vulkan F16 activations cost conversions where BF16/F32 don't (IQ4_KS experts at 512 tokens: F16 2,595 vs 1,476).
12. CUDA F32 dense GEMM at 512 rows: 934 (23%; no TF32), Vulkan 598 (36%, f16 matrix cores): a precision choice.

Side note: `llama_tiny::a_removed_cuda_model_frees_its_memory_before_returning` failed once in `--lint --cuda --vulkan`
(162,922,496 of 337,707,008 bytes returned) and passed three of three alone: it reads the device's free memory while
other GPU tests run.

## Run 9 - 2026-12-15 20:34

Part 3, the loader matrix (`inference-nn/src/op_matrix/loaders.rs`, lists `{backend}-loaders.gaps`): one 2816 -> 256
linear per pre-quantized method, written to a safetensors file as that method's checkpoints hold it and loaded through
`linear_no_bias` with its config, at 1, 8 and 70 rows in F32, BF16, F16. Methods: FP8 (native 128x128 blocks,
compressed-tensors per tensor and per channel, ModelOpt static), NVFP4 (ModelOpt W4A16 and W4A4, compressed-tensors),
bitsandbytes (NF4, FP4, nested NF4), AFQ 4/8, MXFP4 (`blocks`/`scales`), GPTQ and AWQ 4-bit, EXL3 2 and 4 bits; then
each of the 22 ISQ types applied on the device, and the same layer written to a UQFF file and read back. References:
the CPU's dequantized weight; for MXFP4 and GPTQ/AWQ (the CPU loads neither) a decode written in the test; for NVFP4
W4A4 the CPU's forward (it emulates the activation rounding); for ISQ the CPU's ISQ of the weight rounded to the
dtype under test (without that rounding, BF16 rows read 1-7e-2 off: weights rounded differently quantize
differently).

Two bugs fixed on the way:
1. **bitsandbytes 4-bit on the CPU read the wrong absmax** for half (NF4) or most (FP4) of the blocks: the loop stepped
   `blocksize` packed bytes (two blocks of values) and took one absmax for the step (`absmax[2k]` NF4, `absmax[k]`
   FP4). CUDA indexed per byte and read 0.27 (NF4) and 0.42 (FP4) off the CPU; after the fix they agree to 3e-7 in
   F32. Every bnb 4-bit model on the CPU, or on Vulkan (which dequantizes bnb on the CPU), ran with wrong weights. The
   Metal kernel had the same loop; fixed by inspection (not built here).
2. **A CUDA build refused Q8_1 and Q8K ISQ on any device**, CPU layers included: the type check was compiled in by
   feature. Now it applies to CUDA placements only.

Gaps (CPU / CUDA / Vulkan on the 3090):
- MXFP4 checkpoints load only on CUDA (and Metal): CPU and Vulkan bail, though both run MXFP4 GGUF blocks and MXFP4 ISQ.
- GPTQ/AWQ load only on CUDA (where they match the written decode, 7.4e-4 to 2.1e-3).
- CUDA: FP8 block and MXFP4 (checkpoint and ISQ) error in F32 (`Unsupported input dtype for FP8 matmul: F32`).
- CUDA: ISQ Q8_1/Q8K have no kernels; F8Q8 is CPU-only on both GPUs.
- CUDA: ISQ Q4_1, Q5_1, Q2_K, Q4_K, Q5_K at 70 rows 1.3-1.6e-2 (the op matrix's known q8_1 prompt rounding).
- UQFF cannot hold Q8_1 or Q8K (`quantized type Q8_1 is not supported yet`) on any backend.
- NVFP4 W4A4: CUDA and Vulkan skip the activation rounding the CPU emulates: 0.11 apart (the method's own rounding
  error, not a kernel's). Which is the reference for a QAD checkpoint is the NVFP4 investigation's question.
- Vulkan runs on the CPU: bitsandbytes dequant, HQQ dequant (4 and 8), ISQ F8E4M3's conversions, ISQ Q2_K/Q8_1/Q8K
  matmuls. Elsewhere it widens 16-bit activations around F32-in kernels (FP8, NVFP4, AFQ, GGUF types), as the op matrix.
- EXL3: native on all three.

## Run 11 - 2026-12-15 21:52

Question: what does gpt-oss (#1303, #1324) need to run on Vulkan, the top item of the triage of the sweep's open issues?

Commands: `inference serve --vulkan` over gpt-oss-20b-MXFP4.gguf, one short chat request (a one-word answer, 79 prompt tokens,
38 generated), with `nvidia-smi` sampling the GPU; then the Vulkan, CPU and CUDA op matrices with the new cases.

Raw findings, in order:

- Before: the request failed after 119 s, `paged_attention: Vulkan's kernel takes no ALiBi, sinks or softcap`. The eager path's
  `softmax_with_sinks` had no Vulkan kernel either (the `attn_sinks_*` rows errored).
- Eager sinks: on Vulkan the sink is one more logit a row (cat, softmax, narrow). `attn_sinks_*` rows now native in F32 and
  F16; BF16 is off at 8.2e-3 to 8.7e-3, the #1322 class.
- Paged sinks: `paged_decode_reduce.comp` takes a sink score a head (binding 2, `sinks`/`sink_off`/`heads` push constants),
  folded into the chunks' max and denominator; every paged decode build ends in that reduce. New `kv_dense_sinks_{decode,
  verify}_d64` cases: Vulkan native 3.2e-4 (the F16 cache's rounding), CPU and CUDA native.
- With sinks fixed the request completed, but took 325 s: prompt 0.66 tok/s, decode 0.19 tok/s, GPU at 0% for most samples
  and the server at ~70% of one core. gpt-oss's MXFP4 experts load from GGUF as `MXFP4Layer` (the checkpoint's packed
  blocks), whose gather dequantizes every routed expert on the host off a Vulkan device.
- Fix: on Vulkan, `packed_gptoss_linear` repacks the blocks into GGUF's MXFP4 layout (scale byte, then values j and j + 16 a
  byte) and loads a raw GGUF expert stack with its bias; the raw stack's gather gained a Vulkan branch through
  `BlockWeight::expert_mat_vec`. After: 0.55 s for the same request, prompt 246 tok/s, decode 167 tok/s, same answer.
- New `gptoss_mxfp4_experts_{1,8,70}_rows` loader cases (4 experts, top 2, bias): Vulkan native 3.7e-3 to 5.2e-3 over
  `moe_mat_vecs_mxfp4` / `moe_mm_mxfp4` (q8_1 activations); CPU native; CUDA F32 errors (`Unsupported dtype for MXFP4 indexed
  MoE GEMM: F32`, #1344's class), BF16/F16 native.

- `local_attention_tiny::gpt_oss_decodes_alike_on_cpu_and_vulkan`: the tiny gpt-oss checkpoint's eager, paged and
  paged-repeat decodes on Vulkan against the CPU trace; passes. Break probe (the reduce told no sinks): fails at `Paged`.
- The full `--vulkan` run aborted one test after its body passed (`corrupted double-linked list` at exit), #1218's
  signature; 6 of 6 isolated reruns pass.

Next: the remaining sweep issues continue from the triage (#1327 CUDA F16 NaNs next); #1218's teardown race separately.

## Run 12 - 2026-12-15 22:36

Question: why are Flash-Next, Kimi Linear and ERNIE 4.5 MoE's logits not finite in F16 on CUDA (#1327) when CPU and Vulkan
F16 are fine?

Commands: the CUDA model matrix as is and with `INFERENCE_RS_MOE_BACKEND=fast`; new `experts_dense_{1,3,8,70,200}_tokens`
op-matrix cases (unquantized expert stacks loaded from a checkpoint in the dtype under test, through `MoEExperts::new`);
a probe printing each stage's max |value| in `FusedExpertsWeights::forward_impl`.

Raw findings:

- All three share MoE experts; the models that pass in F16 are dense. CUDA resolves unquantized F16 experts to the
  `Fused` backend (wmma prompt kernel, gemv/gemm decode); BF16 to CUTLASS where supported, else `Fused` too.
- `INFERENCE_RS_MOE_BACKEND=fast` (gather path): the three eager rows turn finite, 1.2e-2, 5.4e-3, 5.1e-3, as the CPU's F16.
- The dense expert cases reproduce it on one layer: CUDA F16 `off (inf)` at every token count, F32 and BF16 native. The op
  matrix had no dense expert case; its expert cases are GGUF-quantized only, which take other kernels.
- Probe on the same inputs and weights: BF16 `gate_up` max 172, F16 `gate_up` 52640, then `inf` after the activation.
  The first matmul is already wrong, in all three kernels, so the shared code: `moe_utils.h`.
- Cause: `vllm::from_float(half&, float)` did `static_cast<half>(float_to_half(src))`. `float_to_half` returns the half's
  bit pattern as a `uint16_t`, and the cast converts that integer's value (1.0, bits 0x3C00, stored as 15360.0).
  `to_float(half)` mirrored it (`static_cast<uint16_t>(u)` takes the value, not the bits). BF16 used the intrinsics.
  No other copy of the helper in the tree.
- Fix: `__float2half_rn` / `__half2float`. After: dense experts F16 native 4.8e-4 to 7.4e-4 on CUDA; the model matrix's
  six F16 rows native (eager and paged: Flash-Next 1.3e-2 / 1.4e-2, Kimi Linear 5.3e-3, ERNIE 5.2e-3). CPU dense rows
  native; Vulkan's widened (per-expert dot matmuls, no grouped kernel for dense F16/BF16 experts).
- Any unquantized MoE checkpoint run in F16 on CUDA was affected (F16 is the dtype where BF16 is unavailable, pre-Ampere).

Next: #1339 (CUDA MXFP4 GGUF outside gpt-oss) from the triage.

## Run 13 - 2026-12-15 23:00

Question: can CUDA run GGUF MXFP4 tensors outside gpt-oss (#1339), and what do MXFP4 and NVFP4 score in the correctness
matrix, which never covered them?

Commands: the CUDA, CPU and Vulkan op matrices with MXFP4 and NVFP4 added (`mxfp4_*_rows`, `nvfp4_*_rows`,
`experts_{mxfp4,nvfp4}_*_tokens`); `scripts/local_ci.sh --cuda --filter='package(inference-quant) & test(/gguf::raw::/)'`
with MXFP4 no longer excluded, and once with a deliberately broken MXFP4 dot product.

Raw findings:

- Our MMQ header already carried llama.cpp's MXFP4 tile loader and `vec_dot_mxfp4_q8_1`, but MXFP4 had no instance file
  or library; the MMVQ header had neither. Added after NVFP4's pattern (#790): `block_mxfp4`, `get_int_b1`,
  `ggml_cuda_e8m0_to_fp32`, `vec_dot_mxfp4_q8_1` (reusing `kvalues_fp4`, E2M1 doubled, so the 0.5), a 16-thread
  dequantizer, `mmvq_instance_mxfp4.cu`, `mmq_instance_mxfp4.cu`, and MXFP4 beside IQ4_NL in the Rust dispatch
  (q8_1 layout D4 as llama.cpp's MMQ).
- raw.rs's CUDA cases (MMVQ, MMQ, dequantize, the indexed MoE matvec against the CPU's dequantization) now include MXFP4
  and pass. Probe: the dot product's scale doubled fails `cuda_cases` (`Mxfp4 x256 1 tokens: cosine 0.987532`).
- Matrix cases for the two types the quantizer does not write: blocks from a byte pattern with each block's scale set to
  a moderate value (MXFP4 E8M0 2^-6 to 2^-3; NVFP4 UE4M3 around 2^-4), against the CPU's dequantization of the same
  bytes. A first NVFP4 range (UE4M3 0.5-0.94, weights to ~5.6) overflowed F16 in the expert stacks on CUDA and Vulkan
  alike (`off (inf)` at 3+ tokens: two chained products ~8e4); real NVFP4 weights are far smaller, so the range moved
  down to MXFP4's.
- After: CUDA native in every MXFP4 and NVFP4 row, linear and experts, all dtypes (`cuda.gaps` unchanged); CPU native;
  Vulkan widened in F16/BF16 (26 lines, its usual conversions), no `off` or errors.
- No GGUF of another architecture with MXFP4 tensors is on disk, so no end-to-end model run.

Next: the remaining triage items (#1329 Vulkan Mamba BF16/F16).

## Run 14 - 2026-12-16 06:44

Question: why do Nemotron-H and Falcon-H1 fail in BF16/F16 on Vulkan (#1329: `copy_rows takes 1 rows of a F32 [1, 544, 4]
into BF16 [9, 544, 4]`)?

Finding: the Mamba conv step's Vulkan branch (granite.rs) converts the layer's conv state to F32 for `ssm_conv_step`
and left it F32, so the pool scatter wrote an F32 row into the activation-dtype pool. The state now goes back to its own
dtype after the kernel (the GDN path never converted, which is why Qwen3.5 ran).

Command: the Vulkan model matrix with `INFERENCE_OP_MATRIX_UPDATE=1`. Before: the 8 BF16/F16 rows of the two models
(eager and paged) `error`. After: all 8 run within tolerance (BF16 1.3e-2 to 2.3e-2, F16 1.8e-3 to 2.4e-3), widened as
Vulkan's other 16-bit rows; Nemotron-H's `cpu:index_add` gap stays (F32 too, a separate item).

## Run 15 - 2026-12-16 07:04

Question: the CUDA model matrix's GDN and hybrid errors: F32 GDN models (#1326), residual activations on GDN (#1309),
paged hybrids at head sizes fattn lacks (#1328).

Commands: the CUDA model matrix with `INFERENCE_OP_MATRIX_UPDATE=1` after each change; temporary prints at the paged
prompt preflight and the gather check (removed); `inference quantize kld --resident` on Qwen3.5-0.8B Q8_0 against a base
it wrote itself (10 chunks of 512), residual off and on, prompt and `--decode`.

Raw findings, in the order the rows failed:
- `prepare_recurrence_inputs_cuda only supports f16/bf16`, then `fused_decode_recurrence_cuda`: both kernels are
  templates over the activation type; F32 instantiations (dtype code 2) close both eager F32 rows (Qwen3.5 3.6e-5,
  Flash-Next 2.0e-4).
- Every paged hybrid row (Qwen3.5, Nemotron-H, Falcon-H1, in all three dtypes, not only F32) then failed on `prompt KV
  gather requires N bytes, exceeding its preflight workspace limit of 0 bytes`. Prints: admission saw the whole 40-token
  prompt (query 40 of 40, no prefix attention, limit 0), and the layer gathered for query 8 over 40 keys. The step splits
  a hybrid's prompt at its recurrent checkpoints (block boundaries, 32 here) after admission, so the second piece attends
  over the first; where fattn can't take the layer (heads 16/32, or F32 at 64) that is a gather the preflight never
  budgeted. Admission now counts a hybrid prompt longer than a block as needing prefix attention.
- Flash-Next F32 paged: `fattn's paged kernels do not run this gathered attention`: QSA's gathered cells on CUDA ran only
  through fattn, which takes no F32. A float cache now falls back to reading each row's kept cells out and SDPA over
  them (quantized caches still need fattn).
- After: both CUDA model-matrix gap lists empty (12 rows closed).
- Residual activations, Qwen3.5-0.8B: before, the first step failed (issue); now prompt KLD 0.00106 and decode 0.00106
  against the residual-off base (residual off: prompt 0.00000, decode 0.00135).
- Not covered: the speculative GDN kernels (verify recurrence, commit, transition, gated RMSNorm) stay 16-bit; F32 or
  residual activations with a drafter still refuse there.
- Size: +0.06 MiB in libinferencenn; the baseline also gains the MXFP4 per-type library from #1351 (0.66 MiB), which
  together passed the gate.

## Run 16 - 2026-12-16 07:37

Question: the loader matrix's MXFP4 checkpoint and FP8 block errors (#1343, #1344).

Findings and changes:
- An MXFP4 checkpoint linear bailed "requires CUDA or Metal" on CPU and Vulkan, every dtype. Where the layer's own
  kernels don't run, its blocks now become GGUF MXFP4 blocks (the repack the gpt-oss experts took on Vulkan, now one
  path for plain, packed and gpt-oss layers) on the raw kernels. A side effect: gpt-oss on the CPU runs the raw
  MXFP4 kernels instead of dequantizing every weight each forward (its CPU/Vulkan tiny test still passes).
- On CUDA the MXFP4 (checkpoint, ISQ, UQFF, gpt-oss experts) and FP8 128x128 block kernels took only 16-bit
  activations; F32 ones now go through them as BF16 and come back F32.

Command: the CPU, CUDA and Vulkan quantized op matrices with `INFERENCE_OP_MATRIX_UPDATE=1`. 33 loader error rows
closed: CPU 9 (MXFP4 x3 dtypes), CUDA 15 (F32 of MXFP4 checkpoint/ISQ/UQFF/gpt-oss and FP8 block), Vulkan 9 (now widened
in 16-bit, as its other rows). Errors: CPU F32 0, BF16 1.7e-3; CUDA F32 3.7e-3 to 4.4e-3 (MXFP4), 2.3e-3 (FP8 block);
Vulkan F32 3.7e-3. CUDA's loader list keeps Q8_1/Q8K/F8Q8 ISQ errors and the min-term precision rows, other issues.

## Run 17 - 2026-12-16 07:49

Question: UQFF with Q8_1 or Q8K ISQ layers (#1345).

Finding: writing worked; reading back failed in `qtensor_from_ggml`, which had no arm for either type although both block
types exist with CPU matmuls (and CUDA/Metal storage). With the two arms every `GgmlDType` is matched, so the
catch-all bail went too.

Command: CPU and Vulkan quantized op matrices with `INFERENCE_OP_MATRIX_UPDATE=1`. CPU: 18 UQFF rows from error to
native (3.8e-3 to 4.8e-3, level with the ISQ rows). Vulkan: the same 18 rows now run as their ISQ rows do, on the CPU
qmatmul fallback (#1346). CUDA's Q8_1/Q8K/F8Q8 rows stay errors by design: ISQ refuses them there (no weight kernels;
Q8_1 and Q8K are llama.cpp's activation formats, F8Q8 is CPU-only).

## Run 18 - 2026-12-16 08:21

Question: the CPU op matrix's last gaps (#1315): BF16 conv2d errors, one-row F16 matmul 2.0e-2 off.

Findings:
- conv2d's im2col calls the generic matmul body, which takes no BF16; the storage-level matmul widens BF16 to F32
  first, and conv1d goes through it. conv2d now widens BF16 the same way (grouped included): 2.5e-3 to 3.0e-3.
- One-row F16 went to the gemm crate's f16 kernel, which sums in f16. A few F16 rows (4 or fewer) now take the BF16
  gemv (made generic over both 16-bit types) or widen to F32: 2.1e-4, level with 7 and 130 rows.
- Timing (scratch example, 1x4096 by 4096x4096, removed after): the gemv's per-element f16 widening was 3.8x slower
  than gemm's f16 kernel in a build without host codegen (x86-64-v2: 7421 vs 1928 us); widening a 256-element block at
  a time through half's slice conversion (runtime F16C) left 4648 us, which was the f32 dot itself: `mul_add` without
  target FMA is a libm call. BF16 one-row was already 4357 us there (native 833). An AVX2+FMA copy of the dot chosen
  at run time:

| build | f16 before | f16 after | bf16 before | bf16 after |
|---|---|---|---|---|
| native | 1863 us | 736 | 833 | 826 |
| x86-64-v2 | 1928 | 849 | 4357 | 866 |
| x86-64 (wheels) | - | 879 | - | 820 |

  The wheels build with `RUSTFLAGS=""` (no host codegen), so their one-row F32/BF16 matmuls gain ~5x too.
- CPU op-matrix gap list now empty. Full `--lint --tests --cuda --vulkan`: one failure, #1218's
  `flash_next_vulkan_kv_on_host_decodes_as_in_vram` (passed, then `malloc(): unsorted double linked list corrupted`
  at exit); 3 of 3 passes on rerun.

## Run 19 - 2026-12-16 10:42

Question (#1321): why do CUDA's min-term types (Q4_1, Q5_1, Q2_K, Q4_K, Q5_K, IQ1_S) lose precision in the prompt and
expert kernels? Command: `NEXTEST_SUCCESS_OUTPUT=immediate scripts/local_ci.sh --tests --cuda --filter=...op_matrix...`.

Cause: `quantize_store_mmq_q8_1` stored each activation block's min-term sum from the unquantized values, while
the main term multiplies the int8 quants. Their errors then do not cancel: the result's error is
`sum(d_w q_w (x_q - x))`, over the weight's uncentered codes, rather than `sum(w (x_q - x))`. The matvec kernels
already take the min term from the quants (`sumu`, a dp4a over them), which is why decode rows were clean. A numpy
model of Q4_1 against int8 activations (scratch `minterm.py`): original sum 1.4e-2 (normal) / 6.6e-3 (uniform),
quantized sum 5.2e-3 / 3.8e-3; storing the sum as f16 changes neither, so the issue's guess (f16 `ds` sums) was
wrong. Upstream llama.cpp's quantizer already sums the quants (`sum = d * float(sum_q)`); our copy predates it.

Change: the sum of the stored quants times the scale the dot reads (DS4's half), except with a residual pass
(Q4_0/Q5_0/Q8_0's ~15-bit activations), where the values' own sum is the consistent one.

| 200 rows (f32 / bf16 / f16) | before | after |
|---|---|---|
| dense Q4_1, Q5_1, Q4_K, Q5_K | 1.6-2.0e-2 | 4.4-5.0e-3 |
| dense Q2_K | 1.3-1.7e-2 | 4.5-5.1e-3 |
| dense IQ1_S | 1.4-1.6e-2 | 4.4-5.0e-3 |
| experts, min-term types | 3.1-5.0e-2 | 1.2-1.8e-2 (Q4_0 1.3-1.4e-2, Q6_K 1.3-1.6e-2) |
| dense Q4_0, Q6_K (unchanged) | 4.4-5.0e-3 | 4.4-5.0e-3 |

36 dense gaps and 32 loader gaps (ISQ and UQFF in the same types) closed; nothing new.

Second item: `fast_sum` accumulated in the element type, so F16 sums ran in f16. Now f32 for `__half` (BF16 already
had its own f32 path). `sum_last` F16 4.4e-3 -> 4.0e-4, `sum_long_row` F16 8.1e-4 -> 1.9e-4.

## Run 20 - 2026-12-16 11:07

Question (#1322): does keeping the softmax probabilities in ~16 bits into P.V bring eager 16-bit attention level
with the fused kernels? CPU and CUDA op matrices, 3 variants.

1. P split into its 16-bit rounding plus the remainder, two P.V products (`naive_sdpa` and the cuBLASLt path): barely
   moves. BF16 head-512 prompt 1.4e-2 -> 1.3e-2, decode 8.4e-3 -> 8.1e-3, CPU window decode 8.3e-3 -> 6.8e-3.
   Reverted: P's rounding is not the main error.
2. Scores `QK^T` in f32 (Q and K widened, throwaway), P still rounded to 16 bits: every eager case level with fused.

| case | BF16 before | BF16 f32 scores | F16 before | F16 f32 scores |
|---|---|---|---|---|
| prompt d512 | 1.4e-2 | 3.6e-3 | 1.8e-3 | 4.6e-4 |
| decode d512 | 8.4e-3 | 2.8e-3 | 1.5e-3 | 3.5e-4 |
| verify d512 | 1.7e-2 | 2.7e-3 | 2.1e-3 | 3.7e-4 |
| bidirectional d512 | 1.5e-2 | 3.4e-3 | 2.2e-3 | 4.5e-4 |
| window decode d256 (CPU) | 8.3e-3 | 3.0e-3 | 6.0e-4 | 4.6e-4 |

Reading: the matmul writes the scores in the activation dtype before the f32 softmax; at logits of a few units BF16's
8 bits put ~1% into each exp. The issue's attribution (P's rounding) was wrong. Next: a 16-bit matmul with f32 output
(cuBLAS takes R_32F C at full tensor-core rate), which also drops the eager path's widening pass over the scores.

## Run 21 - 2026-12-16 11:39

Fix for #1322: `Tensor::matmul_f32` (16-bit operands, f32 product; cuBLAS `gemm_ex` with R_32F C and 32F compute on
CUDA, widen-then-f32 on CPU, the trait default (widen) on Vulkan and Metal). `naive_sdpa`, `sinks_attn_unfused` and
the cuBLASLt eager path take their scores from it; the mask adds in f32, P narrows to Q's dtype before P.V.

- Op matrices: every eager `off` row closed (CPU 4, CUDA 4, Vulkan all 16-bit attention rows); values as Run 20.
  First Vulkan run failed the model matrix (`gemma3_eager` F32: dtype mismatch F16 vs F32): P had been narrowed to
  V's dtype, but a mixed-dtype cache wants the product in Q's, as before. Fixed.
- Speed, head 512, 16 q / 4 kv heads, BF16, `run_attention_noflash` on the 3090 (throwaway timing test, old code twice):

| case | old us | new us |
|---|---|---|
| prompt 2048x2048 causal | 7326 / 7170 | 6247 / 6149 |
| prompt 2048x2048 mask | 7598 / 7343 | 7025 / 6978 |
| decode 1x16384 | 3316 / 3322 | 3297 / 3278 |
| verify 8x16384 mask | 3791 / 3786 | 3761 / 3874 |

  The f32 GEMM output replaces the widening pass, so the prompt is ~15% faster; decode and verify level.
- `local_ci --lint --tests --cuda --vulkan --docs`: CPU 3565/3565, Vulkan 192/192, CUDA 3810/3812. Failures:
  `llama_tiny::a_decode_riding_a_prompt_step_decodes_as_alone` (known load flake) and
  `qwen_vl_tiny::concurrent_cases` case `qwen3_5_moe_builtin_mtp_keeps_greedy_output`, deterministic: MTP and plain
  greedy part at step 4 of the image request, the plain run's top two 0.125 apart (tie margin 0.1).
- Only 4 calls reach the new scores in that case: the two full-attention layers' 16-token prefill, shared by both runs.
  Decode and verify take fused kernels. Printing both traces with master's attention: verify already moves logprobs by
  up to 0.074 (image request, step 3: -0.609 vs -0.535), past the test comment's "up to 0.035". The swap is that
  pre-existing verify/decode divergence on a trajectory the more accurate prefill moved.

## Run 22 - 2026-12-16 12:16

Question: where do the tiny Qwen3.5-MoE's MTP verify rows part from decode (Run 21's 0.074 logprob moves)?

- Temporary per-layer dumps of each forward's rows, keyed by position, plain model vs MTP model, comparing each verify
  call's first row (always an accepted token) with the decode row at that position: every layer input bitwise
  equal; the last layer (the one full-attention layer) parts at its output by 3e-3 to 1e-2 relative.
- Inside that layer: the output gate and V bitwise, Q and K after the norm+RoPE 1-4e-3 apart, cos/sin bitwise.
- `try_cuda_qk_rms_norm_rope` returned None for one contiguous row, so decode ran the unfused norm (rounded to BF16)
  then RoPE, while verify rows (3) took the fused kernel. Its comment said the fused launch was slower for one row.
- nsys, one decode row (16/2 heads d 256, 32/4 d 128, 2/1 d 64): unfused 2 x `rms_norm_rows_vec8` (1.95 us) +
  2 x `rotary_embedding_kernel` (1.6 us) ~7.1 us of GPU time; fused `qk_rms_norm_rope_kernel` 2.3 us. Host wall per
  call 17.5 vs 7.8 us. The fused kernel wins on both counts, so the bypass went: decode now runs the fused kernel.
- Dead end on the way: fattn paged, 3-row causal block vs 1-row decode, is bitwise at the tiny model's shape (2/1
  heads, d 64, block 32) across table widths 2-64 (decode passes graph-padded 64-block tables, verify 16). Not
  bitwise at GQA 4 past 64 keys (d 64, 8/2 heads): 1 row takes the 2-column tile, 3 rows the 4-column one, ~1e-3.
  Left as is; noted for drafter tests on GQA-4 shapes.
- New case `cuda_decode_qk_norm_rope_matches_its_verify_rows` (ops gpu_cases): passes; with the bypass put back it
  fails (break probe). The MTP cases all pass, `qwen3_5_moe_builtin_mtp_keeps_greedy_output` included.
- `local_ci --lint --tests --cuda --vulkan --docs`: CPU 3565/3565, Vulkan 192/192, CUDA 3811/3812; the one failure
  is `llama_tiny::a_decode_riding_a_prompt_step_decodes_as_alone` ("no decode rode a prompt step"), a scheduling
  check that fails under full-suite load only (3/3 alone; also seen before this work).

## Run 23 - 2026-12-16 12:33

#1330: Vulkan paged decode refused Kimi Linear's head size 80 (the check wanted it to divide the 256 threads).

- The kernel's value stage maps thread t to dimension t % head and head t / head; at 80, threads 240-255 form a
  partial fourth group repeating group 0's heads with identical sums, so the shader was already right. Those threads
  now sit out (`g0` past `heads_step`), and the host check asks only for a multiple of 4.
- `every_decode_attention_build_matches_its_reference` with head 80 added: f32 and f16 caches run at every group
  (1-16), window and chunk override within tolerance (checked by logging each head-80 run, as refused runs are skipped
  silently). Quantized caches still refuse it: `QUANT_HEAD_MULTIPLE`, the KV format's own limit.
- Model matrix: `kimi_linear_paged` f32/bf16/f16 lose their `error`; what remains is the CPU fallbacks it shares
  with the eager rows (#1311, #1312). `local_ci --lint --vulkan`: 193/193.

## Run 24 - 2026-12-16 13:05

#1336 (CUDA F32 RMS norm 89 us in the speed column, 12% of bound) and #1314 (inference-tensor's `rms_norm`,
`arg_sort_last_dim`, `sort_last_dim` erroring on CUDA; inference-nn had its own copies).

- Called directly (CUDA events around 10 calls, median of 20), 512 x 2048: F32 15.0 us, BF16 8.7 us. The speed column
  reproduced 89.1 / 5.3 us; nsys over it: `rms_norm_rows_vec8_kernel<float>` 12.3 us a call (73 calls), so the kernel
  was never slow.
- The GPU sat idle between F32 calls: host launch gaps 7 us, but each sample's first `cuMemAllocAsync` took 743-747
  us (14 in the F32 window, none in BF16's, which had one 414 us H2D copy). A pool at its default release threshold
  hands memory back at every event sync, and the next sample maps the 4 MiB output again. Engines retain the pool
  (`retain_cuda_memory_pool`, threshold u64::MAX); the speed test didn't.
- Speed test now retains the pool for its run. Whole column before/after, rows moving past 1.3x: rms_norm F32 89.1 ->
  13.7 (12% -> 73%), attention decode head 128 32K BF16 300.9 -> 230.4. Nothing else moved.
- One implementation per op: the strided-4D and vec8 RMS norm kernels move from inference-nn's `sort.cu` (host
  launchers) into inference-tensor-kernels' `reduce.cu` (`rmsnorm_strided_*`, `rmsnorm_rows_vec8_*`), behind
  `inference_tensor::nn::ops::rms_norm` and a new `rms_norm_cast_then_scale` (transformers' rounding order; CUDA by
  the kernel, elsewhere composed). inference-nn's `ops::rms_norm` and `rms_norm_cast_then_scale` re-export them.
- The argsort kernels move the same way: the shared-memory row sort (padded row up to 8192 columns), and for longer
  rows a global bitonic sort over every row in one launch a step (the old path looped launches row by row, with a
  `cudaMallocAsync` per call). `ArgSortOp` is gone; its callers use `arg_sort_last_dim` / `sort_last_dim`, and its
  two CUDA tests (both kernels, 13 shape/dtype cases incl. 8193-20000 columns, offset views; padding with
  negatives) now run in inference-tensor's `sort::cuda_tests` and pass.
- Speed column after the move: rms_norm F32 13.7 us (83% of that run's bound), F16 5.4, BF16 5.3: unchanged.
- `cuda.gaps` (inference-tensor op matrix) loses all 12 rows (rms_norm, arg_sort asc/desc, sort_values, each dtype):
  the CUDA column has no gaps left.

## Run 25 - 2026-12-16 13:47

#1335, CUDA half: softmax over 8 rows of 248,320 (the speed column's `softmax_logits`) at 5,259-5,843 us, 0% of bound.

- The kernel ran one warp a row (`block_dim (1, 32, 1)`): 8 rows, 8 warps for the whole GPU. It also took exp in the
  storage dtype and stored the 16-bit exps before scaling them.
- Rewritten (`reduce.cu`): online softmax, each thread a running max and sum of exp(x - max) in f32 (f64 for f64),
  combined across the block; then exp(x - max) / sum written. Rows up to `SOFTMAX_CHUNK` columns take one block
  (threads = columns rounded to a warp, up to 1024); longer rows split into chunks across blocks: a stats kernel
  leaves a (max, sum) a chunk, a write kernel combines its row's and writes its chunk.
- Speed column, chunk/split block sweep (us, F32 / 16-bit): 8192/1024 49 / 37; 2048/256 42 / 28.5; 4096/512 42 /
  28. nsys at 4096/512: 16-bit stats 13.7 us against F32's 9.4, though half the bytes: instruction bound (a scalar
  load and an online update an element).
- 16-byte vector loads with a max over the vector before one rescale: 4096/512 38 / 21; 8192/1024 41 / 27;
  2048/256 38 / 21. Kept 4096/512. Reading the row twice puts the design's floor near 1.5x the column's bound
  (one read, one write): ~30 / 15 us, so this sits at 70-80% of it.
- Whole column against Run 24's: softmax_logits F32 5,259 -> 38.3, F16 5,842 -> 21.7, BF16 5,843 -> 21.3; the F32
  eager attention rows, which run this softmax, decode head 128 32K 4,892 -> 4,356 and 2048 prompt 12,568 ->
  11,076. Nothing else moved past 10%.
- `local_ci --lint --tests --cuda --vulkan`: CUDA 3810/3811 (`llama_tiny` #1365), Vulkan 193/193, CPU 3564/3565:
  `gguf::weight_source::tests::a_raw_linear_applies_its_tensor_wide_scale` (max diff 0.0036 over its 0.003; its
  input is an unseeded `randn`; passes alone). Not touched by this change.

## Run 26 - 2026-12-16 14:11

#1335, Vulkan half: the same 8 x 248,320 softmax at 361-543 us (Run 8: 362-476).

- `rows_main.glsl` ran softmax a workgroup a row (256 threads), reading the row three times (max, sum, write); Vulkan's
  split path (`rows_split`) took only f32 reductions.
- New `softmax_split_{f32,bf16}.comp` (f16 by the HALF_F16 constant): a workgroup a (4096-column chunk, row); stage 0
  an online (max, sum) a chunk into a stats buffer, stage 1 combines the row's and writes its chunk. Taken past 4096
  columns (`Rows::softmax_split_words`). The one-workgroup softmax turned online too, two reads of the row.
- Speed column, master's rows shader vs this (same build otherwise): softmax_logits F32 543 -> 35.0, BF16 361 ->
  18.5, F16 362 -> 18.4 (47-50% of bound, level with Run 25's CUDA 21 / 38). Other rows past 10%: IQ4_KS experts at
  512 tokens (F32 2,582 -> 1,505, F16 2,665 -> 2,321) and Q5_0 512 rows BF16 (360 -> 427), none of which run a
  softmax: the 3090's run-to-run drift.
- New test `softmax_long_rows_match_the_cpu` (CUDA gpu case, Vulkan test): rows of 4096, 4097, 10,000, 33,000 and
  248,320, one row half masked to -inf, F32/BF16/F16, against the CPU. The CPU's 16-bit softmax computes in 16 bits
  (2-3 bf16 ulps from either GPU), so the reference is f32's softmax of the same input rounded once; its exp leaves
  a masked -inf at ~1e-38 where both GPUs give 0 (the floor). Both pass within 1e-4 (F32), 1/128 (BF16), 1/1024
  (F16). Break probe: stage 1 combining only its own chunk fails it (2x4097 F32 at 4096: 1 vs 4.1e-5).
- `local_ci --lint --tests --cuda --vulkan`: CPU 3565/3565, Vulkan 194/194, CUDA 3811/3812 (`llama_tiny` #1365).

## Run 27 - 2026-12-16 14:52

#1333: Vulkan F32 dense matvec at one row, 2,227-2,848 us (3%) in `matmul_f32_dot_vec4`, against 103-133 at 8 rows.

- F32 and BF16 compile the same `matmul_f32_dot_main.glsl` and dispatch the same grid at one row, so the kernel was
  not the suspect. The case's weight buffer is in device memory (`in_host_memory` false for every dense case).
- The dense cases timed again at the end of the sweep: `again_dense_1_rows` F32 76.6 us (96%). Rows order swapped (8
  first): `dense_8_rows` F32 3,297, `dense_1_rows` 77.1. The slow row is whichever case runs first.
- Per-sample times of the first case over 60 samples of 10: 2,358-3,125 us a call for the first ~370 ms, one sample
  at 338, then 76.7-77.6 to the end. An abrupt step after ~370 ms of work: the GPU's clocks (the 3090's idle memory
  clock is ~1/24 of its full one) dropped while the case's 64 MiB of weights were generated on the host, and three
  warm-up calls (~8 ms) never brought them back.
- Fix (`inference_tensor::op_matrix::speed`): warm up for at least 500 ms (and 3 calls), synchronizing each call so
  the time is the GPU's work. Vulkan column: dense_1 F32 2,825 -> 76.7 (96%); the IQ4_KS expert prompts I put down
  to drift in Run 26 settle at 1,523-1,549 (BF16/F16, from 2,321-2,438) and Q5_0 512 rows BF16 at 365: they were
  partly timed at low clocks too. CUDA column: three near-bound rows 15-25% slower (decode head 128 32K F16 232 ->
  274, NVFP4 512 rows BF16 214 -> 266, Q8_0 512 rows F32 247 -> 287): timed after 500 ms of load at the 370 W cap
  rather than cold. Runtime: Vulkan ~52 -> 174 s, CUDA ~40 -> 154 s.
- No kernel change: the issue's dispatch bug was the harness. `local_ci --lint --cuda --vulkan`: Vulkan 194/194,
  CUDA 3811/3812 (`llama_tiny` #1365).

## Run 28 - 2026-12-16 15:17

#1334 (Vulkan half): 16-bit attention ran eager because `vulkan_backend::flash_attn` took F32 only. Warmed speed column
(Run 27) before: head 128 decode 32K BF16 22,166 us vs CUDA 257; 4K 1,844 vs 39; 2048 prompt 11,590 vs 651.

- Step 1, 16-bit Q/K/V (and mask) widened to F32 around the existing kernels, output rounded back once (exact; the op
  matrix's F16 attention rows pass, 5.3e-4): decode 32K 2,228 (`flash_decode` 78%, conversions 22%), 4K 276, prompt
  3,414 (`flash_attn_cm` 54%, `copy` 40%). F32 prompt also showed `copy` 42%.
- The prompt's `copy`: on Vulkan the masker gives `CausalFlash`, and `run_attention` then builds a dense
  (positions, keys) f32 mask on the host and uploads it each call (16 MiB at 2048). Both flash shaders hide keys past
  each row's diagonal themselves (`key < row_end`), so a purely causal mask is redundant. Step 2: a causal call with
  no window tries Vulkan flash with no mask first. Prompt head 128: F32 3,230 -> 1,847, BF16 3,414 -> 1,981, F16
  3,452 -> 1,995 (`flash_attn_cm` 92-100%).
- Left: head 256 everywhere (kernels stop at 128, #1323): decode 32K 22,149-22,359 us, `copy_b16` 47% (GQA expansion
  of the cache) plus two matmuls; F32 decode at 17-18% of bound with one workgroup a head (32 at head 128).

## Run 29 - 2026-12-16 15:48

Eager attention's GQA: every eager path (`run_attention_noflash` tail: cuBLASLt on CUDA, `naive_sdpa` elsewhere)
`repeat_kv`s K and V to every query head first, a copy of the cache `group` times (Vulkan head 256 decode 32K:
`copy_b16` 47%). `grouped_sdpa` (`attention/backends/naive.rs`) reshapes Q `(b, heads, s, d)` to
`(b, kv_heads, group * s, d)` instead (query head h reads kv head h / group, as `repeat_kv` lays them out) and
multiplies against K/V as stored, a mask of one `(s, keys)` matrix added through a 5-d view. Taken when
`group * s <= ATTENTION_CHUNK_SIZE`, the mask is shared by batch and head, and the call isn't causal-without-a-mask
(the cuBLASLt path masks that itself). Op matrix on CPU, CUDA and Vulkan: passes, gap lists unchanged.

Speed column (Run 27 warmed baseline -> now), decode:

| case | before | after |
|---|---|---|
| CUDA F32 head 128 32K | 4,316 | 695 (46%) |
| CUDA F32 head 128 4K | 564 | 95 |
| CUDA F32 head 256 32K | 4,391 | 616 |
| CUDA F32 head 256 4K | 607 | 87 |
| Vulkan F32 head 256 32K | 7,281 | 755 (20%) |
| Vulkan BF16/F16 head 256 32K | 22,390-22,493 | 2,625 (3%) |
| Vulkan BF16/F16 head 256 4K | 1,606-1,646 | 170 |

- Negative: the same grouped form chunked over positions (`ATTENTION_CHUNK_SIZE / group` a chunk) for prompts is
  slower than the paths it replaced: CUDA F32 head 256 2048 prompt 8,747 -> 12,871, head 128 11,367 -> 12,272;
  Vulkan F32 head 256 6,836 -> 7,884 (`map_f32` 33%, the 5-d mask add). Reverted; prompts keep the old paths.
- Note: Vulkan F32 head 128 decode 32K on `flash_decode` (1,672, one workgroup a head) is now slower than CUDA's
  eager F32 (695): a split-key decode kernel would help both it and head 256.
- Left for #1334: CUDA F32 prompts (11.4 ms head 128, 8.7 ms head 256); for #1323: Vulkan head 256/512 prompts
  (6.8-7.8 ms) and 16-bit head 256 decode still eager.

## Run 30 - 2026-12-16 16:45

Vulkan decode attention split over the keys (`flash_decode_split`, replacing `flash_decode`'s one workgroup a query
head). Partials of `head_size + 2` floats a (batch, head, chunk), combined by `paged_decode_reduce`. Decode µs at
32K (master after #1370 -> each step):

| case | master | per-head split | + native 16-bit | kv-head workgroups |
|---|---|---|---|---|
| F32 head 128 | 1,672 | 511 (58%) | 515 | 445 (66%) |
| 16-bit head 128 | 2,170 | 975 (conversions 50%) | 415 | 426 |
| F32 head 256 | 755 (grouped eager) | 940 | 961 | 389 (38%) |
| 16-bit head 256 | 2,625 (grouped eager) | 1,183 | 1,114 | 385 |

- Per-head split (a workgroup a query head and chunk, subgroups splitting the chunk's keys): chunk 64 / 128 / 256
  keys: head 128 F32 538 / 511 / 509, head 256 F32 997 / 940 / 931. Head 256 F32 lost to the grouped eager path
  (755): each of a kv head's 8 query heads read its keys, through L2.
- Native 16-bit: the bf16 build (f16 under `HALF_F16`) reads Q/K/V as packed pairs instead of their F32 widening;
  the widening's `convert_*`/`widen_*` had been ~50% of 16-bit decode.
- KV-head workgroups: a workgroup a (slice of a kv head's query heads, chunk, batch), the slice the largest divisor
  of the group whose queries fit 512 vec4s; it stages a tile of keys (1024 vec4s), scores every head of the slice
  against it, then stages the values over the same memory. Chunks sized for ~1,024 workgroups. One build a dtype
  for heads up to 512 (the per-head split needed a wide build). At 4K: 67-76 µs everywhere (head 128 16-bit 69 -> 74,
  head 256 16-bit 190 -> 67).
- Op matrix decode rows (g1/g4/g8, heads 64-512, window masks): pass; the 16-bit decode rows no longer list `widen_*`.
- CUDA (fattn, 16-bit) for reference: head 128 257, head 256 244; Vulkan's 16-bit decode is 1.6x behind at head 128
  (35% of bound: the score loop, a thread a (head, key) over the head's vec4s in shared memory).

## Run 31 - 2026-12-16 17:24

#1323, Vulkan prompts past head 128 (and windowed ones) ran eager: head 256 2048 prompt 6.8-7.8 ms against CUDA 1.0.

- The paged prompt kernels already take heads to 512 and windows. `vulkan::paged_prompt_attn` writes the call's K/V
  into a cache of its own (identity block table, `paged_cache_write` with i64 slots built on the host: a u32 slot
  tensor's conversion round trips through the host, #1310) and runs `paged_prefill`, Q and the output transposed
  between `(heads, positions)` and `(positions, heads)`. `run_attention` tries it for a causal Vulkan call the
  flash kernels decline. Its shape check is `Context::takes_paged_prefill`, which the recorder's own check now calls.
- F32 cache: head 256 prompt 6,542-6,821 us, `paged_prefill_cm_wide` 92-94% (7% of bound).
- F16 cache on matrix-core devices (their kernels stage K/V as f16 whatever the cache; an f16 cache takes cm2):
  1,587 (F32) / 1,646 (BF16) / 1,674 (F16) us, `paged_prefill_cm2` 70-77%. F32 cache kept where the device has none.
- Negative: the paged route first for head 128 too (32q/8kv): 2,750-2,823 us on `paged_prefill_cm_f16` (group 4 is
  not a cm2 shape there) against `flash_attn_cm`'s 1,876-2,049. Kept flash first. Paged head-128 prompts in real
  models run that same kernel: a cm2 build for group 4 would speed them.
- Op matrix: head 256/512 prompt, verify and window-prompt rows move to the paged kernels and pass. Full local CI:
  CPU 3565/3565, CUDA 3812/3812, Vulkan 194/194.

## Run 32 - 2026-12-16 17:43

#1334's CUDA half: F32 prompts ran unfused (fattn takes 16-bit). Experiment: `run_attention` rounding F32 Q/K/V to
a 16-bit type for a multi-query CUDA call without a custom mask, the output back to F32.

- Op matrix error against exact F32 (prompt, verify, bidirectional, window, softcap and sinks rows, heads 64-512):
  native ~2-20e-7; f16 6.5e-4 to 1.2e-3 (passes the matrix); bf16 4.6e-3 to 7.2e-3 (fails it: the F32 rows go
  `off`). Decode rows unchanged (one query keeps the exact grouped path).
- Speed (f16): 2048 prompt head 128 11,367 -> 1,155 us, head 256 8,747 -> 1,497 us.
- Decision (user, 2026-12-16): f16 fattn by default, as Vulkan's F32 prompt kernels already round to f16. Full local
  CI: CPU 3565/3565, CUDA 3812/3812, Vulkan 194/194.

## Run 33 - 2026-12-16 18:50

Run 31's open end: paged head-128 prompts ran `paged_prefill_cm_f16` (2.8 ms at 2048, 32q/8kv) since cm2 had builds
for heads 256 and 512 only. The head size is `CM2_HS` in `paged_prefill_cm2_main.glsl`; no head-128 build had been
tried (nothing in the investigation docs).

- Added `paged_prefill_cm2_h128{,_quant}.comp` (64 rows a workgroup, as head 256). `every_prompt_attention_build_
  matches_its_reference` covers them over every cache (f32, f16, 2..8-bit, NVFP4) and group (1..16), windows too.
- 2048 prompt, head 128, through the paged route (temporary cache): 1,474 (F32) / 1,545 (BF16) / 1,592 (F16) us,
  `paged_prefill_cm2_h128` 65-71%, against `flash_attn_cm` 1,864-2,027. Paged now goes first for causal Vulkan
  prompts; `paged_prompt_attn` declines a shape the flash kernels take unless cm2 runs it (KHR-only devices keep flash).
- Head 64 has no cm2 build and stays on flash.
- Op matrix: only conversion kernel names move. Full local CI: CPU 3565/3565, Vulkan 194/194, CUDA 3811/3812
  (`llama_tiny::a_decode_riding_a_prompt_step_decodes_as_alone`, #1365's flake; 3/3 on rerun).
- Master's metal job for #1372/#1373 passed (#1372's own was cancelled before a runner took it).

## Run 34 - 2026-12-16 19:17

Vulkan 16-bit decode at 32K sat at 424 us (head 128) / 383 (head 256) against CUDA 257 / 244. The bound for head 128
is ~143 us (134 MB of 16-bit K/V), and the F32 build read twice the bytes in about the same time, so the kernel was
issue/latency bound, not bandwidth bound. Two suspects in `flash_decode_split_main.glsl`:

- Score pass bank conflicts: lane `p` read `tile[p * h4 + d]`, a 512-byte stride at head 128, so a warp's 32 lanes hit
  one bank. Rows padded a vec4: head 128 16-bit 424 -> 258, head 256 383 -> 208, F32 head 128 441 -> 347 (85% of
  bound).
- Serial softmax: `n_heads` threads (4 of 128 at group 4) walked a tile's scores one at a time. A subgroup a head with
  `subgroupMax`/`subgroupAdd`: head 128 16-bit 258 -> 215, head 256 unchanged (208-210), F32 head 128 338.
- Negative/mixed: fewer, larger chunks (`FLASH_SPLIT_WORKGROUPS` 1024 -> 512) cut head 256's reduce (209 -> 198)
  but slowed head 128 at 32K (215 -> 234); 256 workgroups worse everywhere (head 128 285). Kept 1024.
- Now: 32K 16-bit 215 (head 128) / 209 (head 256) vs CUDA 257 / 244; 4K 39-44 us. Full local CI: CPU 3565/3565,
  CUDA 3812/3812, Vulkan 194/194.

## Run 35 - 2026-12-16 19:34

#1338 (8-row verify matvecs) first: the Vulkan backend log's Runs 73-75 already took it to KHR matrix cores
(`mul_mvc_iq4_ks`, ~375 GB/s ceiling, gated to weights of 40 Mi values or more) and left NV coopmat2 decode-in-load as
the open route. Too large for this round; #1341 instead.

#1341: IQ4_KS, IQ4_NL, IQ3_S and MXFP4 512-row prompt matmuls ran `mul_mmcl_*` (KHR f16 tiles) though each has a
dense int8 build (`mul_mmq_cm_*`). On NVIDIA beside cm2 the int8 table was cut to Q8_0 and Q5_K (where int8 beats
cm2's f16, Runs 88/112 of the backend log), which also dropped the types cm2 has no build for; the expert int8 table
was dropped entirely beside cm2, the same way. Both now keep a type cm2 lacks.

- 512 rows, 4096x4096, F32: IQ4_KS 413 -> 311 us (CUDA 220), IQ4_NL 503 -> 327 (223), IQ3_S 514 -> 338 (240),
  MXFP4 504 -> 342 (229). Experts at 512 tokens: MXFP4 2,354 -> 1,644, IQ4_KS 1,490 -> 1,416.
- Q3_K and NVFP4 have no int8 build: unchanged (507 / 510).
- Gap list: the four types' 200-row BF16 rows leave it (the int8 build reads and writes bf16).
- Full local CI: CPU 3565/3565, Vulkan 194/194, CUDA 3811/3812 (#1365's `llama_tiny` flake again).

## Run 36 - 2026-12-16 20:01

#1341's rest: Q3_K and NVFP4 have no int8 build (16-value sub-blocks, two scales a 32-value block, which
`mul_mmq_cm_main.glsl`'s one scale a block doesn't take), so they ran `mul_mmcl_*` (507 / 510 us at 512 rows).
cm2 decodes per element, as for Q6_K's 16-value scales.

- `cm2_q3_k.glsl` (superblock, from `q3_k_int8.glsl`'s layout): 512 rows 507 -> 362 us F32 (CUDA 267).
- `cm2_nvfp4.glsl`, a 64-value block (`BLOCK64` in `moe_mm_cm2_head.glsl`): per-element decode with the UE4M3 scale
  and FP4 value computed each load: 701 us, slower than `mul_mmcl`'s 509. With the tile rows' four scales and the
  FP4 table staged in shared memory once a K step (`TILE_SCALES_FN`, as IQ4_XS): 358 us (CUDA 239).
  `ue4m3_half` moves to `ue4m3.glsl`, shared with `nvfp4_int8.glsl`.
- Gap lists: the Q3_K and NVFP4 BF16 prompt rows close (GGUF, ISQ, UQFF, compressed-tensors and ModelOpt W4A16);
  ModelOpt W4A4 BF16 stays `off` but no longer widens.
- Full local CI: CPU 3565/3565, CUDA 3812/3812, Vulkan 194/194.
- #1341 now: every type it lists runs a matrix-core build, 311-362 us against CUDA's 220-267 (1.3-1.5x, the cm2/int8
  types' own ratio).

## Run 37 - 2026-12-16 20:21

#1337: Qwen4-sized expert prompts (256 experts, 2048 x 512, top 8, 512 tokens). Q6_K on `moe_mm_cm2_q6_k_n16`
4,065 us vs CUDA 2,351, every other cm2 expert type level or ahead. At ~16 routes an expert tile the decode weighs
more than the products, and `cm2_q6_k.glsl` read, sign-extended and scaled its int8 scale on every element (the
pattern that cost NVFP4's first cm2 build 2x in Run 36).

- Q6_K's sixteen scales a superblock, times d, staged for the tile's rows once a K step (`TILE_SCALES_FN`): experts
  4,065 -> 2,698 us (1.75x -> 1.15x CUDA); the dense 512-row prompt 367 -> 344.
- NVFP4 experts ran the scalar `moe_mm_nvfp4` (2,607 us): `moe_mm_cm2_nvfp4_n{16,32,64,128}` over Run 36's decode,
  1,785 us (CUDA 2,510). Q3_K experts (KHR tiles before) take `moe_mm_cm2_q3_k_n*` the same way (no speed row).
- MXFP4 experts stay on int8 (1,644 us, Run 35; CUDA 2,364).
- Full local CI: CPU 3565/3565, CUDA 3812/3812, Vulkan 194/194.
- #1377's metal job was cancelled before a runner took it (as #1372's); master's run checks the code.

## Run 38 - 2026-12-16 21:02

#1318's float half: on Vulkan, a GGUF linear stored as F32, F16 or BF16 ran `cpu:qmatmul` (a `GgufMatMul` over a
host-resident `QTensor`). The op matrix's speed column counts GPU time only, so those rows read 5-60 us: the product
ran on the host, outside it.

- `quant_linear` now builds a 2D float linear on Vulkan as `QMatMul::Tensor` over the weight as stored (from its
  bytes: a 16-bit weight stays 16-bit). `QMatMul::Tensor`'s forward takes another activation dtype in f32, and
  `GgufMatMul::quantized_act_type` is `None` for it on Vulkan.
- First cut: 16-bit weights under F32 activations widened the whole weight every call: 1 row 200 us
  (`convert_bf16`/`widen_f16` 60%), 8 rows 250, 512 rows 685-696.
- `matmul_f32_dot_main.glsl` gains `B_HALF` (f32 a and c, a 16-bit b, f32 sums): `matmul_f32_{bf16,f16}_b_dot{,_vec4}`.
  `linear_half_weight`, which ran f16 weights on the matrix cores' tiles only, takes few rows on these, either half.
  4096x4096 under F32: 1 row 44 us (84% of bound), 8 rows 83; F16 512 rows 463 (`matmul_f32_cm64_bh`); BF16 512 rows
  still widens (697: no bf16-weight tiled build). F32 weights 76 / 122 / 555.
- Speed column gains F32, F16 and BF16 linears. Gap list: their `cpu:qmatmul` rows close; mixed weight/activation
  dtypes show the activation conversions only.
- Full local CI: CPU 3565/3565, Vulkan 194/194, CUDA 3811/3812 (#1365's flake; `llama_tiny` 3/3 alone).
- Left on #1318: Q2_K (needs block kernels).

## Run 39 - 2026-12-16 21:39

#1318's last item: Q2_K weights on Vulkan ran `cpu:qmatmul` (no block kernels; the ISQ and UQFF Q2K rows too).

- `q2_k_int8.glsl` (`SPLIT_HALVES`: a 32-value sub-block's halves have their own 4-bit scale and min) gives the int8
  family: matvecs (single, multi, wide, GLU), prompt matmuls (mm, mmc, mmcl), expert matvecs (plain, split) and
  matmuls, embedding gather. `cm2_q2_k.glsl` stages a tile row's sixteen scales and mins once a superblock (as Q6_K's
  cm2) for the dense and expert cm2 builds. `BlockType::Q2K` is last, so the arrays indexed by type only grow.
- Break probe: the min term's sign flipped on the low half: `vulkan_quantized_matmuls_match_the_dequantized_weight` and
  the op matrix fail (q2k rows off 0.44-1.4). Restored.
- Gap list: every q2k `cpu:qmatmul` row closes.
- 4096x4096 Q2_K, F32 activations, Vulkan vs CUDA (same op-matrix speed test): 1 row 10.1 vs 15.4 us, 8 rows 23.9 vs
  47.9, 512 rows 337 (`mul_mm_cm2_q2_k`) vs 395.
- Aside, CUDA's speed column: its F32/F16/BF16 linear rows read 53-84 ms at every row count (0% of bound): a float
  GGUF linear on CUDA is far off its bound. Not this change; next triage.
- Full local CI: CPU 3565/3565, Vulkan 194/194, CUDA 3811/3812 (#1365's flake again).

## Run 40 - 2026-12-16 22:21

CUDA's speed column put its F32/F16/BF16 GGUF linears at 53-84 ms whatever the row count (Run 39's aside). A float
`QTensor` on CUDA has no block kernel: its forward is `dequantize_matmul`, and `CudaQStorage::dequantize` for a float
type copies the weight to the host, converts it there and uploads it again, every call.

- The loader's dense route for 2D float linears (#1379's, on Vulkan) now covers CUDA too: `QMatMul::Tensor` over the
  weight as stored. 4096x4096: 53-84 ms -> 80 us (F32 weight, 1 row) and 220-380 us (16-bit, 1-8 rows).
- Those 16-bit numbers were the weight widened to F32 each call: `qmatmul_forward` widened every activation to F32
  ("candle's QMatMul only takes F32"), and `QMatMul::Tensor` then widened the weight to match. A float weight now
  meets the activations' own dtype: BF16/BF16 and F16/F16 go to cuBLAS, 1 and 8 rows 48 us (83% of bound), 512 rows
  285-290. On Vulkan the same change drops the matched pairs' conversions: 512 rows BF16 721 -> 397 us, F16 509 -> 388,
  8 rows 82 -> 64.
- Another activation dtype over a 16-bit weight: the batched gemv (`kernels/cuda/gemv/gemv.cu`, the unquantized
  linears' 1-8 row path) takes its weight type apart from its activations'; two launches with f32 rows over a bf16 or
  f16 weight. `qmatmul_forward` sends 1-8 rows of any other dtype there as f32 rows (with no 4096-output cap: the
  other way widens the weight). F32 rows: 1 row 41.5 us (96%), 8 rows 87-89; cross 16-bit pairs 45-48 / 89-95. The
  three typed launch bodies in `gemv/mod.rs` became one; the bf16 conversion helpers lost their sm_80 guards
  (`cuda_bf16.h` emulates them below).
- Vulkan's `QMatMul::Tensor` branch takes any other activation dtype to its dot kernels as f32 rows (else a cross pair
  would now widen the weight).
- Left: 8 mixed rows (~88 us) trail matched cuBLAS (48): the row-per-block kernel re-reads the eight f32 rows per
  output; the row-tile kernel that fixes that takes one element type. 512 mixed rows stay an f32 GEMM (~1 ms, the F32
  weight's cost).
- `--size`: +0.24 MiB (quant library +0.10). Full local CI: CPU 3565/3565, Vulkan 194/194, CUDA 3812/3813 (#1365's
  flake; `llama_tiny` 3/3 alone).

## Run 41 - 2026-12-16 23:05

#1346's matmul half: ISQ/UQFF Q8_1 and Q8K weights ran `cpu:qmatmul` on Vulkan (Q2_K's closed in #1380).

- Q8_1: a block is Q8_0's (f16 d, 32 int8 values) plus a sum that serves only activations. `gpu_copy` uploads Q8_1
  blocks as Q8_0 (`vulkan_upload`, exact), and the kernels take them as Q8_0. `to_mapped_host` declines Q8_1 (the
  host's mapped blocks would be read as stored). Speed column: Q8_1 = Q8_0 (1 / 8 / 512 rows 23.2 / 39.2 / 290 us).
- Q8K (f32 d over 256 int8 values, then i16 sums): `q8_k_int8.glsl` gives the int8 family as Q2_K's did (matvecs,
  prompt and expert matmuls, embedding gather). 512 rows on the int8 tiles (`mul_mmcl_q8_k`) took 506 us against Q8_0's
  290, so `cm2_q8_k.glsl` adds the dense and expert cm2 builds: 347. 1 / 8 rows 25 / 39.5.
- Break probe: Q8K's scale negated: `vulkan_quantized_matmuls_match_the_dequantized_weight` and the op matrix fail
  (isq_q8k rows off 2.0). Restored.
- Gap list: the q8_1 and q8k `cpu:qmatmul` rows close; what's left of them is Q8_0's own activation conversions (#1319).
- CUDA's speed column with the two added: Q8_1 and Q8K `error` at 1, 8 and 512 rows (`cuda-loaders.gaps` lists the
  ISQ rows as errors too): CUDA runs these only through the packed affine backend, past its minimum batch.
- Full local CI: CPU 3565/3565, Vulkan 194/194, CUDA 3812/3812.
- Left on #1346: bitsandbytes, HQQ and F8E4M3 dequantization.

## Run 42 - 2026-12-17 05:42

#1346's dequantization half: bitsandbytes NF4/FP4 (plain and nested), HQQ 4/8 and ISQ F8E4M3 ran their weight
dequantization (and HQQ's quantizer) on the CPU every forward on Vulkan. CUDA filed as #1383 (Q8_1/Q8K errors).

- F8E4M3: `FP8Linear` takes the FP8 checkpoint linears' route (`vulkan_fp8_linear`, shared with
  `PerTensorFP8Linear`): the W8A16 matvec to 8 rows, an f16 dequantization and the matrix cores past that, its one
  scale as a 1x1 grid. `to_dtype` to and from F8E4M3 on Vulkan (`convert_bf16.comp`'s TO_E4M3 / FROM_E4M3 modes, a
  word a thread) for the quantizer and `dequantize_w`. The narrowing ports the float8 crate's routine (cuda_fp8.hpp's
  round to nearest even, saturating past 464 to 448). `vulkan_e4m3_conversions_match_the_cpu`: bytes equal the CPU's
  from f32, bf16 and f16 (normals, subnormals, ties both ways, the saturation edge). Break probe: ties rounded up;
  the test fails. Restored.
- bitsandbytes: `bnb_dequant` (int8 codes, FP4, NF4; f32 or a 16-bit output), the nested absmax's int8 pass on the
  same kernel. NF4/FP4 levels as the CPU's trees give them. `vulkan_bnb_dequantization_matches_the_cpu`: every value
  bit-equal for NF4, FP4 and nested NF4 into f32, bf16 and f16. Break probe: nibble order swapped; fails. Restored.
- HQQ: `hqq_dequant` (8-bit codes, or 4-bit in two row planes), each step rounded in the scales' dtype as the CPU's
  half arithmetic rounds it. First run: f16 scales 1720 of 6144 values 1 ulp off; the intermediate rounding
  `unpackHalf2x16(packHalf2x16(x))` was folded away by the compiler despite `precise` (19.484375 against the CPU's
  19.46875 for code 255, the unrounded product). Widening the f16 bits by hand keeps the rounding: bit-equal.
  The quantizer's ops: `reduce_op` over several dims (the optimizer's error `mean_all`) now reduces one dim at a
  time on the device; f32 to u8 `to_dtype` (`as u8`: truncating, saturating, NaN to 0) and the 4-bit nibble packing
  are TO_U8 / TO_NIBBLES modes of the same conversion kernel. `vulkan_hqq_codes_match_the_cpu`: cast, packing, and
  dequantization in f32/bf16/f16 bit-equal. Break probe: nibble planes swapped; fails. Restored.
- Gap list: `vulkan-nvidia-loaders.gaps` has no `cpu:` row left. What remains on these rows is f16/bf16 activations
  widened, as the FP8 checkpoint types already were.
- Speed column (4096x4096, new `dequantized_cases`), before (routes off: CPU) and after, f32 / bf16 activations:

  | case | 1 row | 8 rows | 512 rows |
  | --- | --- | --- | --- |
  | isq_f8e4m3 bf16 | 5,252 -> 31 us | 19,279 -> 131 | 20,897 -> 545 |
  | isq_hqq4 f32 | 6,382 -> 186 | 6,483 -> 235 | 7,881 -> 705 |
  | isq_hqq8 f32 | 7,024 -> 196 | 7,206 -> 244 | 8,831 -> 703 |
  | bnb_nf4 f32 | 25,609 -> 184 | 26,068 -> 235 | 28,006 -> 676 |
  | bnb_nf4 bf16 | 28,324 -> 269 | 28,435 -> 288 | 30,185 -> 618 |

- bnb with 16-bit activations first read 1,460 us at every row count, 60% `copy_b32`: the forward transposed the
  dequantized weight before converting it, so the conversion copied a strided tensor. Converting first (same values
  on every backend) gives the 269 above.
- isq_f8e4m3 f32 1 row read 268 us against bf16's 31, the same kernel and weight. The f32 input is the uploaded
  activation itself (the bf16 one a device conversion): with `x * 1.0` it reads 28.7. The speed column's uploaded
  activations slow a kernel that reads them directly; other f32 rows whose kernel reads x as uploaded may carry the
  same skew. Not changed here.
- Left: HQQ and bnb decode is a full dequantization per forward plus an f32 matvec (~185-270 us at 1 row against
  FP8's matvec at 31); a fused matvec would read 4-8 bits a weight. CUDA dequantizes per forward too. The FP8 matvec
  at 8 rows (130 us) is 4x its 1-row time.
- Full local CI: CPU 3567/3567, CUDA 3815/3815; Vulkan 196/197 at first (the gap list written before the bnb
  conversion fix named `convert_half_f16` where the rows now widen through `convert_f16`); rewritten: 197/197.

## Run 43 - 2026-12-17 09:31

#1383: CUDA refused ISQ/UQFF Q8_1 and Q8K (36 `error` rows in `cuda-loaders.gaps`, `error` in the speed column).

- The error was not a batch minimum. `unquantized/mod.rs` bailed "ISQ to Q8_1 has no CUDA kernels"; past it,
  `qmatmul_forward` bailed "require the packed GGUF affine backend". That backend (Marlin repack) takes both types from
  1 row, but it is off unless `INFERENCE_RS_GGUF_AFFINE_BACKEND=on` (a second full copy of the weights), so the types
  never ran on CUDA. A probe in `packed_affine_for` printed nothing: it returned at `enabled()`.
- Fix: both types run Q8_0's dot products. MMVQ: `vec_dot_q8_1_q8_1` (Q8_0's with the half scale from `ds`) and
  `vec_dot_q8_K_q8_1` (one f32 scale per 256, activation block `iqs / 8`). MMQ: `load_tiles_q8_0` takes the block type
  (Q8_1's scale from `ds`), and `load_tiles_q8_K` fills the same Q8_0 tile: a 256-value tile is one Q8_K block, its
  scale written to all 8 sub-block slots. Libraries `inferencequant_q8_1` and `inferencequant_q8_k`.
- Op matrix: all 36 rows native, errors equal Q8_0's to the digit (1 row f32 3.8e-3, 70 rows bf16 4.7e-3): the same
  values under the same int8 activation rounding.
- Break probes, each caught at every size it touches: Q8_K MMQ loader reading the first half twice (70 rows off 1.1),
  Q8_K MMVQ reading activation block 0 (1 and 8 rows off 1.2-1.5), Q8_1 scale from the sum half in MMVQ and MMQ (off
  4.5e2-5.1e2).
- Speed (CUDA column, bf16, 4096x4096): 1 row Q8_1 27.1 / Q8K 27.0 us (Q8_0 25.9); 512 rows 229 / 228 (Q8_0 244).
  At 8 rows they first read 45.6 / 46.6 against Q8_0's 38.6: Q8_0 hands 8 rows to MMQ (`dp4a_max_rows` 7), the new
  types took the default 8. Given Q8_0's crossover (same dot product): 35.6 / 35.4.
- The packed-affine test that pinned the refusal now checks Q8_1 at K 32 against the dequantized weight through the
  canonical kernels. A Q8K case failed it: unit tests turn the packed backend on, and every Q8K K (a multiple of 256)
  fits the packed tiles, so Q8K took the packed path there. The op matrix covers Q8K's canonical kernels.
- Full local CI: CPU 3567/3567, CUDA 3814/3815 (that Q8K case), then the case alone passes. `--size`: .nv_fatbin
  +0.72 MiB (the two libraries, opened only for a layer of their type), FFI .text +0.43 MiB of drift from PRs since
  the baseline (#1354); baseline rewritten.

## Run 44 - 2026-12-17 10:36

#1317, llama.cpp's half: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S and IQ3_XXS failed at load on Vulkan (180 `error` rows in
`vulkan-nvidia.gaps`, 30 a type).

- Each type is a `<type>_int8.glsl` whose `unpack_sub` gives a 32-value sub-block as int8 words and its scales, plus
  IQ3_S's wrappers. IQ2_XXS, IQ3_XXS and IQ1_S take one scale a sub-block; IQ2_XS, IQ2_S and IQ1_M one per 16
  (`SPLIT_HALVES`), so like Q2_K/Q3_K/Q6_K no int8 matrix-core build (`mul_mmq_cm` asserts a scale and offset a block).
- IQ1's +-1/8 delta: values written as 8 q +- 1, the scale / 8; exact in int8, no offset term.
- Grids generated from `iq_tables.rs`. `mul_mmq_cm_iq1_s` needed 50176 bytes of shared memory past 49152 (IQ1's 4 KiB
  grid over the tiles); dropped, IQ1_S prompts take the f16 matrix-core build.
- Op matrix: all 180 rows native; errors as IQ3_S's at each path (1 row ~3.6e-3, int8 tiles 4.4e-3, f16 matrix cores
  3e-4, experts 1 token ~9e-3). New gap entries only the 16-bit conversions every type lists (#1319). MoE expert and
  raw-weight tests against ggml's dequantization pass for the six.
- Break probes: IQ1_M's delta sign flipped and IQ2_S's high index bits shifted: both off at every size in the op matrix
  (1.1-1.5 relative), and the MoE/raw tests fail on IQ2_S.
- Speed (Vulkan kit per-kernel times, 4096 x 4096 bf16, 1 row; CUDA in parentheses): first build IQ3_XXS 19.2 (17.3),
  IQ2_XXS 24.8 (14.8), IQ1_S 42.4 (14.8), IQ1_M 43.5 (16.0), IQ2_XS 41.3 (17.1), IQ2_S 85.1 (17.1). Time followed the
  grid each workgroup copies to shared memory (1, 2, 4, 4, 4, 8 KiB) over 2048 workgroups of 2 rows.
  - Grid read from the constant array instead (no shared copy): 2-5x slower (IQ2_S 197, IQ1_S 108), as IQ3_S's comment
    warns. Reverted.
  - IQ2 grids as 2-bit codes into {8, 25, 43} (4x smaller), expanded branchless (8 + 17 c + c / 2 a byte; IQ1's
    8 c + 8 + delta less 16 a byte with borrows kept in-byte, checked over every code byte): IQ2_S 85 -> 29, IQ2_XS
    41 -> 20, IQ2_XXS 25 -> 17. A first per-value loop cost the 512-row tiles ~8%; branchless, 512 rows move within
    run noise (untouched IQ3_XXS moved 4% between runs).
  - 8 rows a single-row matvec workgroup (one grid copy for 8): IQ1_S 41 -> 24, IQ1_M 41 -> 26, IQ2_S 29 -> 25, and the
    existing IQ3_S 28 -> 24; IQ2_XXS/IQ2_XS/IQ3_XXS gained nothing (17 -> 19, 20 -> 21, 20 -> 18). Kept for grids of
    2 KiB or more.

## Run 45 - 2026-12-17 11:50

#1317, ik's half: IQ2_K, IQ3_K, IQ4_K, IQ2_KS, IQ3_KS, IQ4_KSS, IQ2_KL, IQ1_KT, IQ2_KT, IQ3_KT failed at load on Vulkan
(150 `error` rows), and as expert stacks ran on the host (`cpu:moe_experts_mapped_cpu`).

- Three shapes. IQ2_K/IQ3_K/IQ4_K: an f16 d a block and a scale per 16 (`SPLIT_HALVES`, so no int8 matrix-core
  build). The `_KS`, `_KL` and `_KT` types: a scale ahead of each row, per-32 scales. They keep the file's layout (no
  regrouping, no extra bytes): `row_scaled.glsl` is their `TYPE_UNPACK`, finding the row (scale u16s plus its blocks)
  and multiplying in its scale; `BlockType::row_scale_bytes` sizes the rows for the Rust side.
- Trellis values are byte sums of `start * 0xcbac1fed^(k+1)` masked to 0x3f3f3f3f, less 126: int8 exact, so the KT
  types run on the int8 kernels like the rest. The 8 powers are constants, so a group's values don't chain.
- First run: seven types matched; IQ3_K, IQ3_KS, IQ3_KT off at every size (relative 0.6-0.9). A Python emulation of
  the IQ3_KS decoder against the CPU port disagreed on 67 of 256 values, all in each sub-block's second 16: the second
  16 bytes of the 32-byte high-bit (and IQ3_KT's sign) array were read at +4 u16s, not +8 (`words4` is 16 bytes).
- Op matrix: all 150 rows native; no `error` rows remain in `vulkan-nvidia.gaps`, and no expert stack runs on the host.
  The MoE expert and raw-weight tests pass for the ten against ik's dequantization. Break probes (IQ4_KSS's scale bit
  order, IQ2_KT's trellis start + 1): every row of the type off, both MoE tests fail on IQ4_KSS.
- Speed (Vulkan kit per-kernel times / CUDA, 4096 x 4096 bf16, 1, 8 and 512 rows, us):

  | type | 1 | 8 | 512 |
  |---|---|---|---|
  | IQ2_K | 19.2 / 11.6 | 33.9 / 65.5 | 458 / 238 |
  | IQ3_K | 35.4 / 16.9 | 51.0 / 26.9 | 521 / 233 |
  | IQ4_K | 18.0 / 17.3 | 33.7 / 91.6 | 502 / 259 |
  | IQ2_KS | 18.5 / 12.3 | 32.7 / 71.8 | 414 / 199 |
  | IQ3_KS | 34.0 / 16.3 | 49.9 / 97.0 | 468 / 220 |
  | IQ4_KSS | 17.5 / 16.1 | 33.4 / 29.4 | 362 / 221 |
  | IQ2_KL | 16.9 / 15.5 | 31.1 / 101.9 | 395 / 219 |
  | IQ1_KT | 15.0 / 13.9 | 29.2 / 87.4 | 346 / 212 |
  | IQ2_KT | 13.6 / 12.6 | 27.6 / 70.7 | 356 / 206 |
  | IQ3_KT | 31.9 / 19.8 | 45.1 / 29.9 | 456 / 241 |

  - The IQ3 types trail at 1 row. IQ3_KS with its high-bit reads zeroed (timing probe): 36 -> 25 us; the rest over
    IQ2_KS's 19 is the 8-entry table select. Open.
  - IQ3_K's and IQ3_KS's blocks are an odd u16 count, so `words4` fell to `word()`'s 16-bit loads (16 for 32 bytes).
    Now 4 aligned 32-bit loads plus the odd index's last u16 (nothing read past the 8 u16s): IQ3 types -2 us at 1 row,
    IQ2_K/IQ2_KL -1, aligned types unchanged (512 rows within the +-5% run noise).
  - One suite run after that change timed out 9 kernels tests at 120 s (attention builds among them, which the change
    doesn't touch); alone the test took 0.5 s and the same set rerun passed in 38 s. Not reproduced.

## Run 46 - 2026-12-17 13:02

#1338: 8-row verify matvecs on Vulkan, Q4_K 4096 x 4096 at 32-34 us against CUDA's 16.7 (IQ4_KS 33-36 vs 17.7). CUDA's
Q4_K and IQ4_KS cost the same at 8 rows as at 1: its tensor-core matvec (`mmvq_tc_k.cuh`, `mmvq_tc.cuh`) decodes each
weight block once into mma fragments for every input row. Vulkan's multi-row matvec decodes once per 4 weight rows and
re-reads all 8 rows' activations per workgroup (1024 workgroups, ~32 MB through L2 for 9.4 MB of weights).

- 8 rows sent to the prompt matmuls (`MATVEC_MAX_ROWS` 7, by hand): Q4_K 87, IQ4_KS 258, Q8_0 85 us. Their 128-token
  tiles (cm2's on this device) waste the 8 tokens. Ruled out.
- 8 weight rows a multi-row workgroup (`MATVEC_WIDE_ROWS` 8): Q4_K 34 -> 47 us, every type slower. Register-bound.
  Ruled out.
- A narrow `mul_mmq_cm` build (`mul_mvq_cm_q4_k`: 32 weight rows by 16 tokens, 2 subgroups; `BM`, `MMQ_THREADS`, `BK`
  made overridable) for 2-8 rows: 60 us with 128 workgroups. With `K_SPLIT` (grid z takes a K range in whole 16-block
  spans, f32 slices summed by `split_k_sum`, splits from the device's workgroup slots, 8 here): 28.2 us (26.5 kernel,
  2 the sum). Tile sweeps at 8 splits: 64 rows x 4 subgroups 29.3, 16 rows x 1 subgroup 34.6, 8 blocks a step 38.8.
- Stall sampling (`diagnose_verify_mat_vecs`, `VULKAN_KIT_COUNTERS`), Q4_K 4096 x 4096 8 rows:
  - multi-row matvec: 33.1 us, warps active 26%, issue 21%, DRAM 30%; stalls per issue long scoreboard 5.0, wait 1.9;
    no weights -29%, no activations -27%.
  - `mul_mvq_cm_q4_k`: 28.0 us, warps active 27%, DRAM 40%; long scoreboard 5.8, wait 1.5, mio throttle 0.9, barrier
    0.8; one workgroup alone 40 us (the kit's "chain" verdict).
  - Barrier and mio stalls are small (~1.7 of ~9 an issue); both kernels mostly wait on global loads with a quarter
    of the warps resident.
- Finer K splits (a split may start mid min-product round: its earlier slots zeroed first; op matrix passes at 13 and
  32 splits), Q4_K 4096 x 4096 8 rows: 8 splits 30.8 us, 16 33.3, 32 40.7 (`split_k_sum` 7%, 10%, 15%). More
  workgroups each pay their setup and the sum grows: not the lever. One workgroup alone over all of K (32 steps) took
  40 us, ~1.25 us a 4-block step: about two memory round trips, so the one-step-ahead prefetch does not hide the loads.
- Driver statistics (`VULKAN_KIT_STATISTICS`, `Pipeline::statistics`): `mul_mvq_cm_q4_k` 115 registers, 11.8 KB
  shared, no stack; multi-row matvec 110; 1-row `mat_vecs_q4_k` 66. Q4_K takes the raw-words path: a thread holds 72
  words of the next step, the registers that cap residency at ~8 workgroups an SM. 128 threads over the same 32 x 16
  tile would halve that but the subgroup tiling needs WM >= 16 (no idle subgroups): not tried.
- Reading: the shared-memory staging costs little as stalls but is what caps the pipeline. Each step needs its loads
  stored to shared and a barrier before the matrix ops, so prefetch reaches one step ahead and a deeper one costs 72
  registers a step; Vulkan has no asynchronous global-to-shared copy. CUDA's `mmvq_tc` loads into mma fragments in
  registers with no barriers, so the compiler overlaps loads across iterations. A Vulkan equivalent needs the int8
  A/B operand element layout (which lane holds which row and k), which the kit pins only for accumulators: kit work
  after all, revising the line above.

## Run 47 - 2026-12-17 13:19

Question: what a register-fed int8 matrix-core matvec needs from the kit. `Bench::matrix_layout` already reads any
listed shape's A/B layouts; `kit_matrix_layout.glsl` pins only NVIDIA's accumulator. A scratch test printed the 3090's
i8 > i32 16 x 16 fragments:
- k 32, A (16 x 32), 16 elements a lane: lane l holds rows l / 4 and l / 4 + 8, columns 4 (l % 4) + 0..3 and + 16;
  B (32 x 16) the transpose (k 4 (l % 4) + 0..3 and + 16, columns l / 4 and + 8). k 16: the same without the + 16.
- That is mma.m16n8k32's fragment layout (two n8 halves for B): a lane's 4 consecutive k bytes of a row are one
  packed int8 word, so a lane can fill A from its own decoded weight words with no shared staging, as `mmvq_tc` does.
- Kit work: pin these (A and B row/col functions beside `kit_nv_acc16_*`) with the coverage test checking them.
  Kernel work: a register-fed matvec over 16 weight rows a subgroup, 8-16 tokens, K split across subgroups.

## Run 48 - 2026-12-17 14:29

#1338: a register-fed int8 matrix-core matvec (`mul_mvq_tc_q4_k`, `mul_mvq_tc_main.glsl`), `mmvq_tc_k.cuh`'s design on
the pinned layouts: a subgroup takes 16 weight rows, lane (g, t) loads rows g and g + 8 and fills its A elements from
its own words, one 16 x 16 x 32 product a 32-value block scaled at once by accumulator position; KSPLIT subgroups split
K and add through shared memory at the end. Q4_K 4096 x 4096, 8 rows (shipped multi-row matvec 33, CUDA 16.7 us):
- Generic `unpack` per lane and block (whole block decoded, 2 of 8 words kept), one block a loop: 55.2 us. Loads of
  8 blocks gathered before the products: 79.8 (240 registers). Fragment fill probe (A and B from one scalar): 51.2.
- A Q4_K lane loader (`lane_sub`, only the lane's two words and the scales by 16-bit reads): 64.7. Counters: warps
  active 13%, one workgroup alone 22.6 us (5.6 us an 8-block group).
- A per-superblock lane loader (`lane_load`: 4 header words + 8 qs words a row, scales from registers with
  `scale_min_words`, as `TckQ4K::load`): 28.8 us. Fill probe now 28.2 (fill costs ~0.6). Counters: warps active 28%,
  issue 43%, stalls per issue long scoreboard 1.9, wait 1.4, not selected 1.2, math pipe throttle 1.0.
- Activations as 32-bit words instead of `uvec4[t]`: 28.6 (no change). KSPLIT 4 28.5, 8 28.8, 16 34.8.
- Activations in mma fragment order (`quantize_q8_1`'s `MODE` bit 1, `tc_layout.glsl`, as `mmvq_tc_quantize`): a
  lane's B words in one 8-byte load and its two tokens' f32 d and int16 sums in one 16-byte load, where it took 2
  strided words and 4 `vec2` scales a block: 24.1 us (kernel 22, quantize 2). Uncached: the row-order blocks other
  matvecs share stay as they are.
- Next superblock's words prefetched (CUDA's PREFETCH): KSPLIT 8 25.5 (vs 24.1), KSPLIT 4 23.0 with and without.
  Kept KSPLIT 4 without.
- Rows (`diagnose_verify_mat_vecs`, kernel alone): multi-row matvec 2 rows 17.3, 4 23.7, 8 34.3 us; `mul_mvq_tc` 23.1,
  23.6, 25.1, flat as CUDA's is but with a higher floor (the 1-row matvec is 15). With its own 2 us quantize it takes
  6-8 rows (`MVQ_TC_MIN_ROWS`); 2-5 stay on the multi-row matvec.
- IQ4_KS (its Vulkan upload is already 16-row groups, a block's rows side by side): a lane loads one nibble word, the
  scale byte and the row's d a row and block. Speed column, 8 rows: Q4_K 33 -> 23.3 us, IQ4_KS 33.4 -> 26.1 (CUDA 16.7,
  17.7). bf16 y now stored by the build itself: `q4k_8_rows`, `iq4ks_8_rows` and the ISQ/UQFF Q4_K rows lose
  `widened:convert_bf16` in the gap lists.
- Break probes (op matrix): Q4_K scale + 1 caught at 5.3e-2 on every dtype. IQ4_KS row scale -126 for -127 got through
  on f32 (9.9e-3 vs 3.7e-3 clean; tolerance ~1e-2), caught on bf16; the table half flipped caught at 6.1e-2 on all.
- Builds only where the int8 depth is 32 (NVIDIA, the layouts the kit pins); the shared-staged `mul_mvq_cm` build and
  its K split in `mul_mmq_cm_main.glsl` are dropped. Left: ~1.4x CUDA (Q4_K 23.3 vs 16.7); other types need their
  own `lane_load` (the generic whole-block unpack per lane ran 55-80 us).

## Run 49 - 2026-12-17 15:15

#1338 continued: `lane_load`/`lane_sub` for Q5_K, IQ4_XS, Q4_0, Q8_0 and Q6_K, so their 6-8 row matvecs take
`mul_mvq_tc`. Q4_0, Q8_0 and Q6_K blocks sit at odd u16s and are read by 16-bit pairs; the others by word, so the
build needs 4-byte weights there and rows in whole 8-block groups (`mvq_tc_takes`, apart from `mmq_cm_takes`, whose
Q4_K would have taken a 2-byte offset the word loads misread).
- Q6_K's halves have their own scales: two 16 x 16 x 32 products a block, A holding only word t (first 16 values) or
  4 + t (second), and q - 32 made signed in the words (offset binary XOR 0x20, sign-extended) so no half sums are
  needed (`LANE_SPLIT`).
- Speed column, 8 rows, 4096 x 4096 (before -> after): Q5_K 33.9 -> 25.5, IQ4_XS 31.1 -> 25.3, Q4_0 28.3 -> 23.7,
  Q8_0 39.4 -> 36.1, Q6_K 36.1 -> 28.9. Q8_0 gains least: 17 u16 blocks, 16-bit loads.
- Break probes caught on every dtype: Q5_K fifth bit of the wrong sub-block 1.3, IQ4_XS scale - 31 3.5e-2, Q4_0
  offset -7 2.4e-1, Q8_0 words swapped 1.5, Q6_K neighbouring scale 1.4.
- Gap lists: the bf16 rows of all five at 8 rows, and their ISQ/UQFF loader rows (Q8_1 uploads as Q8_0), lose
  `widened:convert_bf16`.
- #1338's other item, IQ3_S at one row (33-38 vs CUDA 19-20 when filed): 23.3 us in today's speed column
  (`mat_vecs_iq3_s`), ~1.2x CUDA, from the decoder work since. Left on #1338: the verify build's ~23 us floor (Q4_K
  23.3 vs 16.7; its time is flat in rows while the 1-row matvec takes 15).

## Run 50 - 2026-12-17 15:39

#1338: the verify build's ~23 us floor (Q4_K 4096 x 4096, 8 rows; CUDA 16.7). Nothing kept.
- Statistics: `mul_mvq_tc` Q4_K, Q6_K, Q8_0 96 registers, IQ4_KS 80; 5 workgroups of 128 fit an SM, so the 256-workgroup
  grid runs as one wave of ~12 warps an SM. Not register-bound.
- Counters (`diagnose_verify_mat_vecs`): 23.8 us, warps active 24%, issue 30%, DRAM 42% of peak, stalls per issue long
  scoreboard 3.4, wait 1.0; one workgroup alone 9.0 us (4 superblocks a subgroup, ~2 us each). The kit's no-weights and
  no-activations probes read no change, but they only patch `words4`, which these loads do not use: no evidence.
- KSPLIT with fragment-order activations: 2 28.0, 4 23.0, 8 24.2.
- The next group's weights, B words and scales all loaded while the current one multiplies: Q4_K 23.3 (level), Q5_K
  24.5 (-1.0), IQ4_XS 25.4 (level), IQ4_KS 27.7 (+1.6), Q4_0 31.3 (+7.6), Q6_K 33.3 (+4.4), Q8_0 39.5 (+3.4). Dropped.
- Still open: what keeps one workgroup at ~2 us a superblock (two round trips' worth) under one wave. Next would be the
  shader's SASS (no NVIDIA Vulkan disassembly here) or a cut-down kernel per stage to time each piece.

## Run 51 - 2026-12-17 17:02

#1331: the model matrix's remaining host round trips (Flash-Next paged, Kimi Linear, Falcon-H1).
- `INFERENCE_VULKAN_TRACE_FALLBACKS=1` (new) prints each (op, input dtype)'s first fallback with its callers. On the
  tiny Flash-Next paged: `affine U32` and `add U32` from `qsa.rs` `cells` (block table times cells a block plus the
  offset), `try_clone U8` from decode replay's capture copying a byte input. So integer arithmetic and a byte copy, not
  a host-resident tensor as the issue guessed.
- Fixes: `map_u32` (u32 add, sub, mul, max, min, affine with whole factors, as integers), byte tensors cloned as the
  whole words their buffer holds. Flash-Next paged F32 has no host ops left; BF16/F16 keep `index_select` (op matrix).
- Kimi Linear: `rwkv7-state-write` was only the tail of KDA's whole recurrence on the host (its reads are `to_vec1`,
  which the fallback count never sees). `kda.comp` ports `kda.cu` (a workgroup a (sequence, head), a thread a value
  column, S[:, j] in registers); `vulkan_kda_matches_the_composite` passes at heads 64 and 128 with pool slots; with
  beta dropped it fails (0.83 at scale 1.7). The RWKV 6/7 and QRWKV6 ops write their state the same way and have no
  Vulkan kernel either; no tiny model of theirs is in the matrix, so nothing counts them.
- Falcon-H1: the scan step took only 128-state rows (32 lanes x 4); the tiny model has 16. Generalized to 1-256:
  - lanes striding the row (state l + 32 j) and a runtime bound: correct at 16/128/256 but the unchunked
    `prompt_scan_time` doubled at 128 states (seq 4096 7.84 -> 16.7-17.1 ms; seq 128 0.40 -> 0.45-0.51), unrolled
    or not. Dropped.
  - the consecutive layout kept, VEC (states a lane) a specialization constant, pipelines for 1, 2, 4 and 8, each
    width taking the fewest that cover it: seq 4096 7.07 ms, seq 128 0.28 (faster than before at 128 states).
  The chunked prompt scan stays 128-state only; other widths step through the prompt on the device instead of
  `selective_scan_cpu`.

## Run 52 - 2026-12-18 08:24

#1393: the RWKV-7 (and ARWKV), RWKV-6 and QRWKV6 time-mixes on Vulkan, the matrix's last host recurrences.
- `rwkv7_time_mix.comp`, `rwkv6_time_mix.comp` and `qrwkv6_time_mix.comp` port `rwkv.cu`'s fused kernels (a
  workgroup a (sequence, head); RWKV-7 a thread a value row, the others a value column), sharing
  `rwkv_time_mix.glsl`'s bindings. Each takes f32, bf16 and f16 activations; RWKV-7 and RWKV-6 heads of 64, QRWKV6
  64 or 128, as on CUDA.
- The CUDA tests now run on either device: the `vulkan_*_fused_time_mix_matches_the_composite` tests pass in all three
  dtypes and assert no `rwkv7-state-write` round trip (with the kernel switched off they fail on it).
- The four tiny RWKV stacks are in the model matrix: on the 780M every layer runs its kernel, no host ops; their
  bf16/f16 rows widen as llama's do (logits).
- 780M, bf16, 32 heads of 64 (a 2048-wide layer), one time-mix with its output read back, kernel vs the host path:
  RWKV-7 decode 0.13 vs 0.76 ms, 512-token prompt 3.7 vs 50.1 ms; RWKV-6 0.11 vs 0.63 ms, 1.5 vs 30.8 ms.

## Run 53 - 2026-12-20 05:00

#1304 continued: non-text model categories, specialized ops, speculative drafters, LoRA, control vectors, quantized
whole models, and remaining unswept text/omni architectures across CPU, CUDA, and Vulkan in F32, BF16, and F16
(`crates/inference/tests/integration/model_matrix/{embeddings,multimodal,speech,diffusion,layout,recon,extras}.rs`;
92 new cases across 8 new gap-list pairs, AMD lists synced from this machine's RTX 3090 NVIDIA lists).

Coverage added:
- Embeddings, rerankers, and decision (14): BERT embed/rerank, Jina v3, Nomic BERT dense/MoE, ModernBERT, NeoBERT,
  Llama embed, Qwen3 embed, Laya decision, and GGUF BERT/ModernBERT/Nomic-MoE/Qwen3 embed.
- Vision-language, OCR, and Audio LLMs (22): Gemma 3 VL, Qwen2/2.5/3/3-MoE/3.5-MoE VL, EXAONE 4.5 VL, PaddleOCR-VL,
  DeepSeek-OCR, Granite 4 Vision, LLaVA 1.5/NeXT, Muse Glimmer; Voxtral, Qwen2-Audio, Audio Flamingo 3, GLM-ASR,
  Ultravox, MERaLiON-2, Granite Speech, Qwen3-ASR, VibeVoice-ASR.
- Speech (13): Parakeet CTC, Parakeet TDT `.nemo`, Parakeet GGUF, Whisper, Cohere ASR, VibeVoice Streaming,
  Sortformer `.nemo`, Nemotron-3 Diarization, Silero VAD (GGUF/LSTM), VoxLingua16k LID (ECAPA-TDNN), Kokoro TTS
  (safetensors + GGUF), Qwen3-TTS.
- Diffusion (6): HiDream-O1 generation, edit, and F32 GGUF; FLUX AutoEncoder; Wan CLIP image encoder; WorldStereo
  Wan transformer + ControlNet.
- Document layout (3): DocLayout-YOLO, PP-DocLayoutV3 (MSDA + masks), PP-DocLayoutV4 (MSDA + quads + reading order).
- 3D reconstruction / generation (8): TRELLIS.2 SparseConv, StructureDecoder, ShapeFlow DiT, ShapeDecoder,
  ShapeEncoder; LATO.2 full 3D-RoPE+cross and shifted-window sparse transformers; Gaussian splatting SSIM.
- Quantized whole models, LoRA, control vectors, and remaining architectures (20): GGUF Llama (Q8_0, Q4_K, Q6_K,
  IQ4_XS, IQ4_KT, MXFP4, NVFP4), ISQ Llama (Q8_0, Q4_K), runtime LoRA (safetensors + adjacent-RoPE GGUF), control
  vector steering, Mamba-2, Falcon-Mamba, Jamba, GraniteMoE-Shared, OLMoE, Inkling 2, Nemotron Omni, Voxtral Realtime.
- Speculative drafters (6, paged-gated): EAGLE-3 (safetensors + GGUF), Qwen3.5 built-in MTP, DFlash, DSpine, DFlash 2
  on Muse Glimmer.

Clean categories (0 errors, 0 off, 0 Vulkan host round trips; only 16-bit widening on Vulkan):
- All 14 embeddings/rerankers/decision models across CPU, CUDA, Vulkan (BERT embed/rerank 100% native even in 16-bit).
- 8 of 9 audio LLMs (all except `glm_asr` `cpu:reduce_op` in F32).
- All 8 TRELLIS.2 / LATO.2 / SSIM 3D recon cases across CPU, CUDA, Vulkan (once `lato2_stack_swin` spans 2 windows).
- All 6 speculative drafter families on CUDA (`cuda-drafters.gaps` empty).
- Runtime LoRA (safetensors + GGUF), control vectors, Mamba-2, GraniteMoE, OLMoE, Voxtral Realtime, ISQ Q8_0/Q4_K,
  and GGUF Q8_0/Q4_K/Q6_K/IQ4_XS/MXFP4/NVFP4 on Vulkan (0 errors, 0 host round trips).

Real gaps uncovered (diagnosed with `INFERENCE_VULKAN_TRACE_FALLBACKS=1` and per-entry error/RMS tables):
1. EAGLE-3 panics out-of-bounds on Vulkan and CPU-paged builds (`index out of bounds: the len is 4 but the index is 4`
   at `crates/inference-nn/src/model/forward.rs:63:57`): `crates/inference-core/src/speculative/config.rs:185` guards
   `cache_config.with_auxiliary_layers(eagle3.auxiliary_layers())` behind `cfg(all(feature = "cuda", unix))` and
   `device.is_cuda()`, so Vulkan and CPU-paged builds attach EAGLE-3 without allocating its KV cache layer.
2. Vulkan speculative drafting/verification errors on BF16 and F16 logits (`a Vulkan kernel takes F32, got BF16/F16`):
   `crates/inference-nn/src/sampler.rs` (`vulkan_ranked_support:1855`, `ranked_speculative_rows:1947`) and
   `crates/inference-drafters/src/dflash.rs:1602` pass 16-bit logits straight to `vulkan::ranked_top_k`, which requires
   `DType::F32`. Breaks `qwen3_5_builtin_mtp` and `dflash2_glimmer` in BF16/F16 on Vulkan.
3. CUDA Inkling 2 errors in F16 (`Inkling 2: the pool convolution does not take this layout`):
   `crates/inference-nn/src/cuda/inkling.rs:41` (`takes`) accepts only `F32 | BF16`, returning `None` for `F16`, which
   bails at `crates/inference-models-other/src/inkling2.rs:654`. CPU and Vulkan succeed in F16.
4. CPU 16-bit Conformer/NeMo errors (`rel-shift-softmax takes f32 scores`):
   `crates/inference-models-speech/src/parakeet/encoder.rs:515` (`RelShiftSoftmax::cpu_fwd`) rejects non-F32 scores
   without casting. Breaks 6 models in BF16 and F16 on CPU: `parakeet_ctc`, `parakeet_tdt_nemo`, `parakeet_gguf`,
   `cohere_asr`, `sortformer_nemo`, and `nemotron_omni`.
5. `inference-recon` `lato2::transformer::varlen` errors on single-window batches (`index-select only supports
   contiguous tensors`) off CUDA 16-bit flash attention: when `cu.len() == 2`, `Tensor::cat(&parts, 0)` at
   `crates/inference-recon/src/lato2/transformer.rs:124` returns the lone transposed slice non-contiguous, failing
   `.index_select(back, 0)` at line 211 on CPU, Vulkan, and CUDA F32.
6. Vulkan Mamba-1 (`falcon_mamba`, `jamba`) has no Vulkan selective-scan kernel:
   `crates/inference-models-other/src/granite.rs:1862` gates `vulkan::ssm_scan_step` on `self.selection.is_none()`
   (Mamba-2 only), routing all Mamba-1 decode steps through `selective_scan_cpu_slots` / `selective_scan_cpu`.
7. Vulkan vision-language, HiDream-O1, Wan CLIP, and DSpine silent host round trips on integer/byte/strided/index ops:
   `const_set U8` (`siglip.rs:521`), `copy2d U8` (`qwen2vl/mod.rs:466`), `copy_strided_src U8/F32`
   (`pipeline/diffusion.rs:364`, `qwen_vl_inputs.rs:1306`), `cmp/maximum/minimum I64` (`llava/model.rs:52,412`),
   `gather I64` (`mrope.rs:50`), `index_select F32/BF16/F16` (`qwen3_vl.rs:624,704`, `wan_image_encoder`),
   `nonzero U8/U32` (`llava/model.rs:52`, `gemma3/mod.rs:152`), `reduce_op U8/U32` (`siglip.rs:180`,
   `granite4_vision/mod.rs:286`), and `to_dtype U8/I64/U32/F32` (`inference-vision/src/utils.rs:16`,
   `layers/mod.rs:1352`, `qwen3_vl/mod.rs:762`, `dspine.rs:221,571`).
8. Vulkan non-last-dim / multi-dim `reduce_op F32` host round trips in `kokoro_tts`, `kokoro_gguf`
   (`kokoro/prosody.rs:181`), `qwen3_tts`, `deepseek_ocr` (`vision/sam.rs:92` `layer_norm_2d`), `glm_asr`, and
   `llava_next`.
9. `inference-layout` has no Vulkan custom ops (`msda`, `im2col`, `mask_box`, `depthwise`; `has_kernels` is CPU/CUDA
   only), and the generic MSDA fallback (`pp_doclayout_v3/decoder.rs:160`) triggers `cpu:mul U8` host round trips on
   every level of every decoder layer in `pp_doclayout_v3` and `pp_doclayout_v4`. (`PPDocLayoutV3`/`V4` are F32-only
   on all backends; `DocLayoutYolo` rejects 16-bit on CPU/CUDA while succeeding via generic ops on Vulkan.)
10. Vulkan `gguf_llama_iq4_kt` errors on load (`Iq4Kt weights are not supported on Vulkan`, already tracked in #1463).

Non-bug `off` rows verified by measurement:
- CUDA `gguf_llama_{q4_k,iq4_xs,iq4_kt,mxfp4,nvfp4}` (5.6e-2 to 1.7e-1 vs CPU F32): expected MMQ `Q8_1` activation
  quantization / NVFP4 pair-scale folding amplified through 2 random-weight layers (Vulkan `q4_k` shows 1.6e-1 for the
  same reason, while Vulkan `mxfp4`/`nvfp4` dequantize to F32 and score 1.8e-3 / 3.5e-3).
- Vulkan `silero_vad` F32/F16 (5.0e-3 vs CUDA 3.9e-5): `matmul_f32_cm64` f16 matrix-core rounding over ~60 sequential
  LSTM steps (Silero ignores `with_dtype`, so its CPU F16 baseline is 0.0).
- `wan_transformer` CUDA (7.1e-3) / Vulkan (4.1e-3): `WorldStereoTransformer` hardcodes `ACT_DTYPE = BF16`, so its CPU
  F16 baseline is 0.0 while BF16 rounding passes the 2e-2 BF16 floor.
- `qwen3_vl` (5.3e-3), `qwen3_vl_moe` (3.4e-3), `qwen2_5_vl` BF16 (6.1e-2), and `inkling2` BF16 (6.3e-1 CUDA, 6.1e-1
  Vulkan vs 2.8e-1 CPU): 2.2-2.6x CPU baseline on random weights (just past the 2.0x factor).
- `pp_doclayout_v3` Vulkan F32 (3.2e-2 vs CUDA 5.2e-7): `matmul_f32_cm64` f16 rounding perturbs near-tied random
  encoder top-K query selection (`pp_doclayout_v4` dropped `off` once aligned by `query_sources`).

## Run 54 - 2026-12-20 05:25

#1304 closing sweep: added the remaining standalone attention op cases, `.pth` loader cases, and standalone `msda`
case, plus filed #1474 for CUDA-only 3D Gaussian splatting (`gsplat` / `splatting::train`).

Cases added:
- `inference-nn/src/op_matrix/attention.rs`: `attn_f32_values_d128_g1` (large-value `f32_values: true` flash attention
  on CUDA 16-bit, F32 SDPA fallback off CUDA 16-bit), `attn_qsa_scores_d64` (split-key QSA indexer scores),
  `attn_qsa_select_cells` (QSA cell selection over distinct F32 scores), and `attn_rel_pos_d64` (Parakeet relative-
  position attention, `vulkan::rel_pos_attn` on Vulkan vs composite `rel_shift` + softmax on CPU/CUDA).
- `inference-nn/src/op_matrix/loaders.rs`: `pth_f32_{1,8,70}_rows` (writes a `.pth` archive via `pickle::write_pth`
  and loads via `PthTensors::new` onto each backend).
- `inference/tests/integration/model_matrix/layout.rs`: standalone `msda` (via `pp_doclayout_v3::ms_deform_attn_for_device`).

Results:
- CPU and CUDA: 0 gaps on all 4 new attention cases and all 3 `.pth` loader cases; `msda` native in F32, errors in
  BF16/F16 (F32-only custom op).
- Vulkan: 0 errors, 0 off, 0 host round trips on all 4 new attention cases and all 3 `.pth` loader cases
  (`attn_qsa_select_cells` and `pth_f32_*_rows` 100% native even in 16-bit; the others widen 16-bit to F32).
  Standalone `msda` matches CPU accurately in F32 (0 off, confirming `pp_doclayout_v3` F32 `off` is query-order tie
  perturbation) while isolating `cpu:mul` (`U8`, #1473).

## Run 55 - 2026-12-20 14:10

#1338: breaking the ~23 us floor on Vulkan's 8-row verify matvecs (`mul_mvq_tc_*`, 4096 x 4096, RTX 3090).

**Stage-isolation diagnosis (`diagnose_verify_mat_vecs`, Q4_K 4096 x 4096, 8 rows):**
- Baseline (`mul_mvq_tc_q4_k`, `KSPLIT = 4`, `16x16x32`, element-by-element `bitfieldExtract` fill): `23.71 us`
  (`one alone 9.73 us`, `warps active 26%`, `DRAM 42%`, `long scoreboard (l1tex) 5.7`).
- Wiring `PROBE_NO_W` and `PROBE_NO_X` into `mul_mvq_tc_main.glsl` exposed the smoking gun:
  - `no weights`: `15.92 us` (`-7.53 us`), `no activations`: `19.20 us` (`-4.25 us`), **`no weights + no activations`
    (pure compute): `13.93 us`**!
  - Bisecting pure compute showed scalar `coopmat` construction + `coopMatMulAdd` took `8.09 us`, while the
    element-by-element `a[e] = int8_t(bitfieldExtract(...))` / `bm[e] = ...` fragment fill alone cost `5.5-7.0 us`!
  - Replacing element fills with per-subgroup conflict-free shared staging (`SH_PITCH = 12` uints = 48 B, 16-byte
    aligned for `coopMatLoad` and 0 bank conflicts across `(g, t)`) + native `16x8x32` `coopMatMulAdd` (half the B
    elements and half the accumulator registers, guarded by `cooperative_matrix_shapes()` and pinned in
    `vulkan-kernel-kit/src/bench.rs`) dropped `Q4_K` `23.71 -> 20.12 us` (`no weights 15.92 -> 10.29 us`,
    `one alone 9.73 -> 7.42 us`).

**Zero-array scalar batching, `KSPLIT = 8`, and single-slot `LANE_SPLIT`:**
- Removing the dynamically-indexed `uint lw[2][LANE_WORDS]` array (which spilled into local memory in rolled loops)
  in favor of per-type `TC_ACCUM_RANGE` scalar `uvec4`/`uvec2` loops dropped `Q4_K` `20.12 -> 18.64 us` (`KSPLIT = 4`)
  and `18.43 us` (`KSPLIT = 8`, `no weights 9.37 us`, `DRAM 61%`, `warps active 50%`, 63 regs, 0 stack).
- Updating `mvq_tc_splits` to account for `KSPLIT` (`8` for 6 types, `4` for `Q6_K`) stopped `4096 x 4096` from
  launching bogus `splits = 3` + `split_k_sum` (`~1.8 us`), bringing `iq4ks_8_rows` straight to CUDA parity (`17.4 us`).
- For `Q6_K` (`LANE_SPLIT`), laying out each 12-uint row of `sh_a` as `[aw.x (cols 0..3) | permanent 0 (cols 4..7) |
  aw.y (cols 8..11)]` lets `coopMatLoad` read `[aw.x | 0]` at offset `0` and `[0 | aw.y]` at offset `+4` in the same
  stride with one barrier and zero extra shared memory (`6.1 KB` at `KSPLIT = 4`); batching the whole superblock in
  scalar `uvec4`s (`Q6K_LOAD_SB`, 32-bit `w32` loads on even superblocks) cut `Q6_K` from `43.4 -> 26.3-26.8 us`
  (vs CUDA `25.9 us`).
- Unrolling `iq4_nl_words` (4 parallel `IQ4_PAIRS` reads) and batching 4 blocks in scalar `uvec4`s with 32-bit `w32`
  loads on `Q4_0` and `Q8_0` improved `Q4_0`, `Q5_K`, `IQ4_KS` 1-row, and kept `Q8_0` ahead of CUDA.

**Tested and discarded:**
- `SH_PITCH = 8` on `sh_a`/`sh_b`: 2-way bank conflicts slowed `Q4_K` `+1.90 us` (`20.12 -> 22.02 us`).
- Direct `coopMatLoad(bm, xf32)` from global memory (no `sh_b`): `+1.08 us` slower (`20.12 -> 21.20 us`).
- `[[unroll]]` on `j = 0..7` or `p = 0..3`: bloated code/registers and slowed `Q4_K` (`20.12 -> 22.32 us`) and `Q6_K`
  (`34.00 -> 44.65 us`).
- `6x LDG.E.128` (`w128`) superblock loads + 2-slot `sh_a4`/`sh_b` on `Q4_K`: `22 KB` smem + `mio/lg throttle` slowed
  `Q4_K` (`18.28 -> 20.12-25.50 us`).
- Aliasing `red` over `sh_a`: extra workgroup `barrier()` cost `+0.36 us` (`18.28 -> 18.64 us`).
- Unrolling `iq3_s_int8.glsl` `words[8]` + word loads: flat on `iq3s_1_rows` (`23.3 -> 23.4 us`); reverted.

**Same-session RTX 3090 op-matrix speed (4096 x 4096, 8 rows, us, bf16 / f16 / f32):**

| Case | `#1338` start | Before Run 55 (bf16 / f16 / f32) | Vulkan now (bf16 / f16 / f32) | CUDA (bf16 / f16 / f32) | Vulkan / CUDA |
|---|---:|---:|---:|---:|---:|
| `iq4ks_8_rows` | 33.4 | 25.9 / 24.9 / 24.3 | **17.6 / 19.0 / 17.4** | 17.5 / 17.6 / 17.6 | **1.01x / 1.08x / 0.99x** |
| `q4k_8_rows` | 33.0 | 23.3 / 24.0 / 22.3 | **18.7 / 19.2 / 18.1** | 16.5 / 16.5 / 16.6 | **1.13x / 1.16x / 1.09x** |
| `q6k_8_rows` | 36.1 | 28.9 / 29.1 / 29.0 | **26.8 / 26.3 / 26.7** | 25.9 / 25.9 / 26.0 | **1.03x / 1.02x / 1.03x** |
| `q5k_8_rows` | 33.9 | 24.9 / 24.9 / 25.1 | **23.8 / 23.8 / 24.1** | 30.0 / 29.7 / 29.7 | **0.79x / 0.80x / 0.81x** |
| `q4_0_8_rows` | 28.3 | 22.9 / 22.8 / 22.8 | **21.8 / 22.0 / 22.0** | 32.9 / 32.6 / 32.7 | **0.66x / 0.67x / 0.67x** |
| `q8_0_8_rows` | 39.4 | 34.1 / 33.7 / 35.1 | **35.4 / 35.4 / 34.6** | 37.6 / 37.7 / 37.9 | **0.94x / 0.94x / 0.91x** |
| `iq4xs_8_rows` | 31.1 | 24.7 / 24.8 / 24.9 | **27.4 / 27.3 / 27.5** | 26.3 / 26.3 / 26.4 | **1.04x / 1.04x / 1.04x** |
| `iq3s_1_rows` | 33-38 | 23.3 / 23.1 / 23.0 | **23.5 / 23.4 / 23.4** | 19.5 / 19.5 / 19.7 | **1.21x / 1.20x / 1.19x** |

Remaining ~1.5-2.2 us on `Q4_K` (1.09-1.13x CUDA) is the residual cost of per-subgroup shared staging (`sh_a`/`sh_b` +
`coopMatLoad`, since SPIR-V cannot pass packed `uint32`s directly to `mma.m16n8k32` without element-wise `bitfieldExtract`).

## Run 56 - 2026-12-30: Metal's host work in the gap lists (#1896)

Metal has no fallback dispatch to count: an op without a kernel reads its inputs back, computes and uploads. Every such
read goes through `MetalStorage::to_cpu`, so that one place counts them, into the map Vulkan's fallbacks use
(`inference_tensor::cpu_fallback`, which `vulkan` re-exports). A gap line has the same form, `cpu:<module>::<function>`,
named after the function that asked for the read (from a backtrace, taken only while a matrix runs).

- A read counts while its thread is in a `ForwardScope`: an engine step (`InFlight` holds one), a drafter's proposal, an
  op case, or what a model case wraps in `Inputs::forward`. Loading, input processing, the sampler and the harness's own
  comparison are outside it.
- Speech, transcription and image models run their whole generation loop in one engine step. Where such a loop reads
  what its model answered (a token to sample, the samples of a clip), the read is wrapped in `ForwardScope::outside`.
- `sweep` takes a case's whole run as the op, `sweep_models` only the forwards in it.
- The table prints each function's reads (`x140`), and `INFERENCE_VULKAN_TRACE_FALLBACKS=1` the callers of the first.
- Not counted: reads on a thread a forward spawns (no Metal forward in the matrices makes any), a wait for the GPU
  without a read, and CUDA, whose lists stay as they are.

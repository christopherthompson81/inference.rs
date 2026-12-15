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

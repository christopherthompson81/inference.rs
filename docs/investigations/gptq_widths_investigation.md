# GPTQ and AWQ at every width

Do the widths, groups and orders a GPTQ or AWQ checkpoint may have multiply as the weights they hold, on CUDA and off it?

## Run 1 - 2026-12-24 17:16

**Question**: which layouts are wrong on CUDA?

**Command**: a new test, `gptq::tests::every_width_multiplies_as_its_dense_weight_*`: small layers of known codes against
the product of their dense weight, at 2, 4 and 8 bits, symmetric and with zero points, in group order and act-order
(`g_idx` shuffled), GPTQ v1 and v2, AWQ, five shapes. Before any change, on the 3090.

**Finding**, relative error of the products:

| | in group order | act-order |
|---|---|---|
| 2 bits | right (0.002) | right |
| 4 bits, symmetric, groups of 128 | right (0.0007) | 1.56 |
| 4 bits with zero points | 0.70 | 1.26 |
| 8 bits, any | 1.00 | 1.00 |
| AWQ, every zero point 8 | right | |
| AWQ with zero points | 0.97 | |

- Groups of 32 failed at the first request ("Marlin matmul failed with CUDA status -1"): the kernels are built for 64, 128
  and one a column. Outputs that are no multiple of 64 aborted the process in the repack's `assert`.
- A 2D input took the wrong number of rows, wrote past its output and hung the GPU until the process was killed.
- 3 bits asked for `32 / 3` codes a word and could not load. Published 3-bit files run their codes on across words.

Causes: every width ran Marlin's 4-bit kernel; GPTQ's zero points were read and then ignored; the weight's rows were put in
act-order and the activations were not; AWQ's zero points were not put in the order of the scales.

**Implication**: more is wrong than the 8 bits suspected, AWQ above all: published AWQ has zero points.

## Run 2 - 2026-12-24 17:22

**Question**: do published models show it?

**Command**: `inference run` of Qwen2.5-0.5B-Instruct's official GPTQ-Int8 and AWQ, before the change.

**Finding**: neither ran as loaded by default: "dtype mismatch in add, lhs: F16, rhs: BF16". The layer answered in F16 and
the parallel layer around it adds a bias of the model's dtype, so any model with biased projections failed. With
`--dtype f16` both answered in noise ("cincincin...").

**Implication**: 8-bit GPTQ is worth a compact path (it is Qwen's own release format).

## Run 3 - 2026-12-24 17:25

**Question**: the simplest path that is right for each?

**Change**: Marlin keeps what it is built for: AWQ, and symmetric 4-bit GPTQ, in groups of 64, 128 or one a column. The
activations go in the weight's order, AWQ's zero points in the scales'. All else takes the loader of the other devices, which
now makes Q4_1 blocks of 2 and 3 bits as well as 4, and Q8_0 blocks of symmetric 8 bits (exact: signed codes and the f16
scale). Act-order there, and 8 bits with zero points, stay dense. `q_gemm.cu` had one reachable function, the 2-bit expansion
to F16 at every call; with that on Q4_1 the file and its callers are gone.

**Finding**: the test passes on CUDA (BF16, 2D and 3D inputs, a bias) and on the CPU. Both published models answer in
sentences. AWQ decode is level (old 370 and 385 tok/s, new 354 and 370, within the spread). `libinferencequant.so` went from
4.50 to 4.28 MB, the 8-bit and unordered repacks nobody can reach gone with it. All 524 tests of inference-quant and
inference-nn's op matrix pass with `cuda`, 451 without.

**Costs**: 2-bit layers take 5 bits a weight instead of 2, and 2-bit act-order 16. Act-order at 8 bits, and at 4 bits outside Marlin, is
dense.

**Not covered**: `group_size` -1 (one group a column) is refused by the config's parser, as before. Groups over 128 or of 32
at 4 bits run as Q4_1, not Marlin.

## Run 4 - 2026-12-24 21:14

**Question**: does `group_size` -1, one group a column, load once the config's parser takes it?

**Command**: `every_width_multiplies_as_its_dense_weight_*`, whose configs now come from JSON, with -1 where the group is all
inputs, and a shape of 512 inputs in one group; CPU, and CUDA in BF16.

**Finding**: both pass at every width, in order, with zero points and as AWQ; the loaders already ran such groups. The
config holds no group size then, and each layer takes its own number of inputs. With the parser as before the test fails at
the config ("a quantization group of -1 inputs").

**Implication**: done. No published file of the kind was downloaded.

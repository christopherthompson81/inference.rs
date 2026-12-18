// Shared by the multi-row mul_mat_vecs_* shaders (mul_mat_vec_* take one row): y[m] = W x[m] for up to MAX_M
// activation rows against a quantized W (`rows x cols`), with the rows as quantize_q8_1's int8 blocks (8 packed words
// and (d, d * sum q) a block, row-major over the rows' blocks). A workgroup takes ROWS weight rows; its threads stride
// over the 32-value blocks, each weight block's values packed to int8 once and dotted four at a time with every row's,
// then sum by subgroup. The including shader includes a `*_int8.glsl` between this and mat_vec_main.glsl: its
// SUPER_VALUES (values a stored block holds, 32 or 256) and SUPER_U16 (its size), and `unpack_sub`, which turns 32
// values of a stored block into int8 halves q (values 0..15 and 16..31) and coefficients (s_lo, s_hi, o_lo, o_hi)
// with w = s q + o over each half. With GLU defined, a second weight of the same shape and type (`w2`, the GLU's up
// projection) is read beside `w` (its gate) and y[m] = act(W x[m]) * (W2 x[m]). With Q8_OUT, y is also written as
// quantize_q8_1's int8 blocks (rows a multiple of 32): the last of a block's workgroups to finish, by a self-resetting
// counter, quantizes it.
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_integer_dot_product : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_basic : require

// a long row's build takes 64 threads, halving each one's walk over the row's blocks; so does a GLU's, two weights a
// workgroup: at 32 threads an NVIDIA SM's workgroup limit (16) holds it to a third of its warps (Gemma 4 12B's 15360 x
// 3840 q4_0 GLU 92 -> 81 us on a 3090)
#ifndef MATVEC_THREADS
#if defined(GLU) && !defined(Q8_OUT)
#define MATVEC_THREADS 64
#else
#define MATVEC_THREADS 32
#endif
#endif
layout(local_size_x = MATVEC_THREADS) in;

layout(std430, binding = 0) readonly buffer W { uint16_t w[]; };
layout(std430, binding = 1) readonly buffer Q { uvec4 xq[]; };
#ifdef Q8_OUT
layout(std430, binding = 2) coherent buffer Y { float y[]; };
#else
layout(std430, binding = 2) writeonly buffer Y { float y[]; };
layout(std430, binding = 2) writeonly buffer Y16 { uint16_t y16[]; };
#endif
layout(std430, binding = 3) readonly buffer S { vec2 xs[]; };
#ifdef GLU
layout(std430, binding = 4) readonly buffer W2 { uint16_t w2[]; };
// which weight the type's reads take: set to a constant before each unpack, so it folds once inlined
uint wsel = 0;
#define W16(at) (wsel == 0u ? w[at] : w2[at])
#define W2_WIDE
#define W2_BINDING 4
#endif
// the kit's diagnose probes (timing only): weights and activations from their indices, outputs never written
#if defined(PROBE_NO_W) && !defined(GLU)
#define W16(at) uint16_t(uint(at) * 2654435761u >> 16)
#endif
#ifdef PROBE_NO_X
#define XQ(at) uvec4(uint(at) * 2654435761u)
#define XS(at) vec2(float(uint(at) & 7u))
#else
#define XQ(at) xq[at]
#define XS(at) xs[at]
#endif
#ifdef Q8_OUT
#extension GL_KHR_shader_subgroup_clustered : require
layout(std430, binding = 5) writeonly buffer OQ { uvec4 oq[]; };
layout(std430, binding = 6) writeonly buffer OS { vec2 os[]; };
// a 32-row block's workgroups done so far, back to 0 once all are
layout(std430, binding = 7) coherent buffer Done { uint done[]; };
#endif

layout(push_constant) uniform PushConstants {
    uint rows;
    uint cols;
    // element offsets into the bound buffers: `w` in u16s, `y` in floats
    uint w_base;
    uint y_base;
    // workgroups per grid row, the grid's second dimension carrying what one dimension's limit cannot
    uint groups_x;
    // activation rows; output row m is `rows` long; bit 16 marks residual blocks, bit 17 y as bf16, bit 18 y as f16
    uint m;
    // where the blocks' (d, d * sum q) start, in vec2s (the packed words come first in the same buffer)
    uint s_off;
#ifdef GLU
    // `w2` as `w_base`, the GLU's MapOp number, and each weight's tensor-wide scale (NVFP4's second level; else 1)
    uint w2_base;
    uint act;
    float gate_scale;
    float up_scale;
#endif
#ifdef Q8_OUT
    // where y's blocks' (d, d * sum q) start in their buffer, in vec2s
    uint out_s_off;
#endif
} pc;

const uint THREADS = MATVEC_THREADS;
const uint QK = 32;
#ifdef MATVEC_ROWS
const uint ROWS = MATVEC_ROWS;
#elif defined(UNROLL_M) && !defined(GLU) && MATVEC_THREADS == 32
// the plain multi-row builds' weight rows, set where the pipeline is made: 4 for a large matrix, so each activation
// block read serves more of them (kernels.rs' MATVEC_WIDE_ROWS)
layout(constant_id = 0) const uint ROWS = 2;
#else
const uint ROWS = 2;
#endif
const uint MAX_M = 8;
// a subgroup's sums, combined across the workgroup's subgroups by thread 0
const uint MAX_SUBGROUPS = THREADS / 8;
shared float partial[ROWS * MAX_M][MAX_SUBGROUPS];
#ifdef GLU
shared float partial2[ROWS * MAX_M][MAX_SUBGROUPS];
#endif
#include "int8_dot.glsl"
#ifdef GLU
#include "glu_act.glsl"
#endif

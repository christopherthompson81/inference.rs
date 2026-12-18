// Shared by the mul_mm_* and moe_mm_* shaders: y = W x for many activation rows (a prompt's tokens) against a
// quantized W (`rows x cols`), the rows as quantize_q8_1's int8 blocks. A workgroup takes a BN x BM tile (weight rows
// x tokens), stepping BK blocks at a time: its threads unpack one weight block and one token block each into shared
// memory as packed int8, then each takes TN x TM outputs with packed dot products. The including shader declares the
// push constants (with rows, cols, y_base and s_off) and, before mat_mul_q_main.glsl, a `*_int8.glsl` and the tile's
// hooks: `begin_tile` (false to leave), and the activation and output rows of its token j. It may define TN and TM (a
// thread's weight rows and tokens, so the tile's BN and BM) and BK (the blocks a step) first.
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_integer_dot_product : require

layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer W { uint16_t w[]; };
layout(std430, binding = 1) readonly buffer Q { uvec4 xq[]; };
layout(std430, binding = 2) writeonly buffer Y { float y[]; };
layout(std430, binding = 2) writeonly buffer Y16 { uint16_t y16[]; };
layout(std430, binding = 3) readonly buffer S { vec2 xs[]; };

// the bits of y_base that store y as bf16 or f16, the rest its offset in floats or halves (kernels.rs' MMC_Y_BF16,
// MMC_Y_F16, as the prompt matmuls take them)
const uint MM_Y_BF16 = 0x80000000u;
const uint MM_Y_F16 = 0x40000000u;
const uint MM_Y_FORMAT = MM_Y_BF16 | MM_Y_F16;

#include "int8_dot.glsl"
#include "bf16.glsl"
#include "y_half.glsl"


const uint THREADS = 256;
const uint QK = 32;

#ifndef BK
#define BK 4
#endif
#ifndef TN
#define TN 4
#endif
#ifndef TM
#define TM 4
#endif
// threads across the tile's weight rows; a thread's outputs sit THREADS_N weight rows and THREADS_M tokens apart
const uint THREADS_N = 16;
const uint THREADS_M = THREADS / THREADS_N;
const uint BN = TN * THREADS_N;
const uint BM = TM * THREADS_M;

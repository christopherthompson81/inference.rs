// The head of the moe_mm_cm2_* builds (extensions, bindings, push constants), before a cm2_<type>.glsl (the weights'
// block, BLOCK_U16 u16s of QK values, and its decode functions `decode_w` and `decode_w_v`) and moe_mm_cm2_main.glsl.
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_NV_cooperative_matrix2 : require
#extension GL_EXT_buffer_reference : require
#extension GL_NV_cooperative_matrix_decode_vector : require

// 4 subgroups: a 128 x 16 matrix needs no more (8 get it wrong on the 3090's driver), and a tile costs less
layout(local_size_x = 128) in;

layout(std430, binding = 0) readonly buffer W { uint16_t w[]; };
layout(std430, binding = 1) readonly buffer H { float16_t h[]; };
layout(std430, binding = 1) readonly buffer H4 { f16vec4 h4[]; };
layout(std430, binding = 2) writeonly buffer Y { float y[]; };
layout(std430, binding = 3) readonly buffer Routing { uint routing[]; };

layout(push_constant) uniform PushConstants {
    uint rows;
    uint cols;
    // element offsets: `w` in u16s, `h` in halves, `y` in floats
    uint w_base;
    uint h_base;
    uint y_base;
    // u16s from one expert's matrix to the next
    uint expert_u16;
    // where moe_sort's tile count and tiles start in `routing` (its `order` at 0)
    uint tiles_off;
    // the gathered rows, padding included
    uint h_rows;
#ifdef DENSE
    // the values of K a split takes (0: no split, the sums go to `y`), and the floats from one split's partial sums
    // to the next (each split's land in `y` at its own slice, split_k_sum's to add)
    uint k_split;
    uint part_floats;
#endif
} pc;

#ifndef TILE_ROWS
#define TILE_ROWS 128
#endif
const uint BM = TILE_ROWS;
const uint BN_QUARTER = 16;
#ifndef K_STEP
#define K_STEP 64
#endif
const uint BK = K_STEP;
// values a weight block holds: K-quant and IQ4_XS superblocks (SUPERBLOCK) 256, NVFP4's (BLOCK64) 64
#ifdef SUPERBLOCK
const uint QK = 256;
#elif defined(BLOCK64)
const uint QK = 64;
#else
const uint QK = 32;
#endif

uint first;
uint tokens;
// the tile's span of K: a split's, or the whole row
uint k_begin;
uint k_end;
// the tile's first row, and where its matrix starts in `w`
uint n0;
uint w_at;

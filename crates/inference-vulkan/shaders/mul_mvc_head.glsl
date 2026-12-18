// Shared by the mul_mvc_* shaders (see mul_mvc_main.glsl): extensions, bindings and push constants. A stub includes
// this, then int8_dot.glsl, its type's `*_int8.glsl`, block_at.glsl, glu_act.glsl under GLU, and mul_mvc_main.glsl.
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_integer_dot_product : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#include "bf16.glsl"
#include "y_half.glsl"

#ifndef SUBGROUPS
#define SUBGROUPS 8
#endif
// 32-wide subgroups
layout(local_size_x = 32 * SUBGROUPS) in;

layout(std430, binding = 0) readonly buffer W { uint16_t w[]; };
layout(std430, binding = 1) readonly buffer X { float16_t x[]; };
layout(std430, binding = 2) writeonly buffer Y { float y[]; };
layout(std430, binding = 2) writeonly buffer Y16 { uint16_t y16[]; };
#ifdef GLU
// the GLU's up projection, read beside `w` (its gate) through the type's reads
layout(std430, binding = 3) readonly buffer W2 { uint16_t w2[]; };
uint wsel = 0;
#define W16(at) (wsel == 0u ? w[at] : w2[at])
#define W2_WIDE
#define W2_BINDING 3
#endif

layout(push_constant) uniform PushConstants {
    uint rows;
    uint cols;
    // element offsets into the bound buffers: `w` in u16s, `x` in halves, `y` in floats
    uint w_base;
    uint x_base;
    uint y_base;
    // activation rows, at most 8 (`x` holds 8 from x_base); bit 17 stores y as bf16, bit 18 as f16 (kernels.rs' Y_BF16_ROWS, Y_F16_ROWS)
    uint m;
#ifdef GLU
    // `w2` as `w_base`, the GLU's MapOp number, and each weight's tensor-wide scale (NVFP4's second level; else 1)
    uint w2_base;
    uint act;
    float gate_scale;
    float up_scale;
#endif
} pc;

const uint MVC_Y_BF16 = 0x20000u;
const uint MVC_Y_F16 = 0x40000u;
const uint MVC_Y_FORMAT = MVC_Y_BF16 | MVC_Y_F16;


// Typed loads and stores for the spatial kernels: x at binding 0, the output at the last binding, f32 or a 16-bit
// float picked by TYPE (0 f32, 1 bf16, 2 f16), computed in f32.
#extension GL_EXT_shader_16bit_storage : require
#extension GL_GOOGLE_include_directive : require
#include "bf16.glsl"

layout(local_size_x = 256) in;

layout(constant_id = 0) const uint TYPE = 0;

layout(std430, binding = 0) readonly buffer X { float x[]; };
layout(std430, binding = 0) readonly buffer X16 { uint16_t x16[]; };
layout(std430, binding = OUT_BINDING) writeonly buffer Out { float o[]; };
layout(std430, binding = OUT_BINDING) writeonly buffer Out16 { uint16_t o16[]; };

float widen(uint h) {
    return TYPE == 1 ? bf16_bits_to_f32(h) : unpackHalf2x16(h).x;
}

float load_x(uint i) {
    return TYPE == 0 ? x[i] : widen(uint(x16[i]));
}

void store_out(uint i, float v) {
    if (TYPE == 0) {
        o[i] = v;
    } else {
        o16[i] = uint16_t(TYPE == 1 ? f32_to_bf16_bits(v) : packHalf2x16(vec2(v, 0.0)) & 0xffffu);
    }
}

// a thread an output over a 2D grid of workgroups
uint output_index() {
    return (gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x) * gl_WorkGroupSize.x + gl_LocalInvocationID.x;
}

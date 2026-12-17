// An HQQ weight's 8-bit codes (h x w bytes) or 4-bit codes (h x w bytes, row r's high nibbles row r and low nibbles row
// h + r) as (code - zero) * scale with a zero and scale a column, in f32 or (HALF_T) the scales' 16-bit float, each
// step rounded as the CPU's half arithmetic rounds it: a thread a word of codes.
#extension GL_EXT_shader_16bit_storage : require
#ifdef HALF_T
#include "half.glsl"
#endif

layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer W { uint wq[]; };
#ifdef HALF_T
layout(std430, binding = 1) readonly buffer S { uint16_t s[]; };
layout(std430, binding = 2) readonly buffer Z { uint16_t z[]; };
#else
layout(std430, binding = 1) readonly buffer S { float s[]; };
layout(std430, binding = 2) readonly buffer Z { float z[]; };
#endif
layout(std430, binding = 3) writeonly buffer Out { uint o[]; };

layout(push_constant) uniform PushConstants {
    uint h;
    uint w;
    uint bits;
    // the codes' start in words, the scales', zeros' and output's in elements (the output's even for 16 bits)
    uint w_base;
    uint s_base;
    uint z_base;
    uint o_base;
} pc;

#ifdef HALF_T
const uint F16_EXP_MASK = 0x7c00u;
const uint F16_MANT_MASK = 0x3ffu;
// f16 to f32 exponent rebias (127 - 15)
const uint F16_TO_F32_BIAS = 112u;
const float F16_SUBNORMAL_UNIT = 5.9604644775390625e-8; // 2^-24

// an f16's bits widened by hand: the compiler folds unpackHalf2x16(packHalf2x16(x)) to x, which drops a rounding
float f16_widened(uint h) {
    uint e = (h & F16_EXP_MASK) >> 10;
    uint m = h & F16_MANT_MASK;
    float sign = (h & 0x8000u) != 0u ? -1.0 : 1.0;
    if (e == 0u) {
        return sign * float(m) * F16_SUBNORMAL_UNIT;
    }
    return uintBitsToFloat(((h & 0x8000u) << 16) | ((e + F16_TO_F32_BIAS) << 23) | (m << 13));
}

float rounded(float v) {
    uint h = f32_to_half(v);
    return HALF_F16 ? f16_widened(h) : half_to_f32(h);
}

uint level(uint q, uint j) {
    precise float shifted = float(q) - half_to_f32(uint(z[pc.z_base + j]));
    precise float scaled = rounded(shifted) * half_to_f32(uint(s[pc.s_base + j]));
    return f32_to_half(scaled);
}

void put(uint at, uvec4 v) {
    o[(pc.o_base + at) / 2] = v.x | (v.y << 16);
    o[(pc.o_base + at) / 2 + 1] = v.z | (v.w << 16);
}
#else
uint level(uint q, uint j) {
    precise float shifted = float(q) - z[pc.z_base + j];
    precise float scaled = shifted * s[pc.s_base + j];
    return floatBitsToUint(scaled);
}

void put(uint at, uvec4 v) {
    o[pc.o_base + at] = v.x;
    o[pc.o_base + at + 1] = v.y;
    o[pc.o_base + at + 2] = v.z;
    o[pc.o_base + at + 3] = v.w;
}
#endif

void main() {
    uint i = (gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x) * 256 + gl_LocalInvocationID.x;
    uint plane = pc.h * pc.w;
    if (4 * i >= plane) {
        return;
    }
    uint word = wq[pc.w_base + i];
    uvec4 hi;
    uvec4 lo;
    for (uint b = 0; b < 4; b++) {
        uint code = (word >> (8 * b)) & 0xffu;
        uint j = (4 * i + b) % pc.w;
        if (pc.bits == 8) {
            hi[b] = level(code, j);
        } else {
            hi[b] = level(code >> 4, j);
            lo[b] = level(code & 0xfu, j);
        }
    }
    put(4 * i, hi);
    if (pc.bits == 4) {
        put(4 * i + plane, lo);
    }
}

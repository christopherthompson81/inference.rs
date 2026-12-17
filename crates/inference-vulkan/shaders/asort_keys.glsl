// Argsort's order-preserving u32 keys: a float's bits with the sign flipped (all bits below zero), so keys compare as
// the values do; bf16 and f16 widened first, u32 as it is. TYPE, a specialization constant: 0 f32, 1 bf16, 2 f16, 3 u32.
#extension GL_EXT_shader_16bit_storage : require
#include "bf16.glsl"
#include "asort_swap.glsl"

layout(constant_id = 0) const uint TYPE = 0;

layout(std430, binding = 0) readonly buffer Src { uint src[]; };
layout(std430, binding = 0) readonly buffer Src16 { uint16_t src16[]; };

uint sort_key(uint i) {
    if (TYPE == 3) {
        return src[i];
    }
    float v = TYPE == 0 ? uintBitsToFloat(src[i])
        : TYPE == 1 ? bf16_bits_to_f32(uint(src16[i]))
        : unpackHalf2x16(uint(src16[i])).x;
    uint bits = floatBitsToUint(v);
    return (bits & 0x80000000u) != 0u ? ~bits : bits | 0x80000000u;
}

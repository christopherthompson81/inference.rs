// Operands read four values at a time from f32, bf16 or f16 rows (types 0/1/2), the buffer bound as vec4s and again as
// uvec2s: a kernel takes the type from its offset word's top two bits (OFF_TYPE_SHIFT), the offset in vec4s below.
#include "bf16.glsl"

const uint OFF_TYPE_SHIFT = 30u;
const uint OFF_MASK = (1u << OFF_TYPE_SHIFT) - 1u;

// one 16-bit value's bits as bf16 (1) or f16 (2)
float half_bits_to_f32(uint bits, uint type) {
    return type == 2u ? unpackHalf2x16(bits).x : bf16_bits_to_f32(bits);
}

vec4 unpack_half4(uvec2 w, uint type) {
    if (type == 2u) {
        return vec4(unpackHalf2x16(w.x), unpackHalf2x16(w.y));
    }
    return vec4(bf16_bits_to_f32(w.x & 0xffffu), bf16_bits_to_f32(w.x >> 16), bf16_bits_to_f32(w.y & 0xffffu),
                bf16_bits_to_f32(w.y >> 16));
}

// the vec4 at `i` of `wide` (f32) or `narrow` (16-bit pairs of pairs), by `type`
#define LOAD4(wide, narrow, i, type) ((type) == 0u ? wide[i] : unpack_half4(narrow[i], type))

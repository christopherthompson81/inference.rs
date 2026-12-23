// A Q2_0 block (9 u16s, 64 values; ggml's dequantize_row_q2_0): an f16 d, then 16 bytes of 2-bit codes, value j bits
// 2 (j % 4) of byte j / 4; a value is d (code - 1).
#include "less_one.glsl"

const uint SUPER_VALUES = 64;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 9;

// the four codes of each word's low byte, a byte each
uvec4 q2_codes(uvec4 v) {
    return (v & 3u) | ((v & 0xcu) << 6) | ((v & 0x30u) << 12) | ((v & 0xc0u) << 18);
}

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    const uvec4 BYTES = uvec4(0, 8, 16, 24);
    uint at = base + 1 + 4 * sub;
    lo = less_one(q2_codes(uvec4(word(at)) >> BYTES));
    hi = less_one(q2_codes(uvec4(word(at + 2)) >> BYTES));
    float d = half_at(base);
    return vec4(d, d, 0.0, 0.0);
}

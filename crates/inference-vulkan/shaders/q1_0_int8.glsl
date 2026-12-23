// A Q1_0 block (9 u16s, 128 values; ggml's dequantize_row_q1_0): an f16 d, then 16 bytes of sign bits, value j bit
// j % 8 of byte j / 8; a value is d where its bit is set, else -d.

const uint SUPER_VALUES = 128;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 9;

// bits 0..3 of each word, a byte each, as int8 1 or -1
uvec4 q1_signs(uvec4 bits) {
    // 0xff - 0xfe a set bit is 1, and no byte borrows
    return 0xffffffffu - (((bits & 0xfu) * 0x00204081u) & 0x01010101u) * 0xfeu;
}

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint bits = word(base + 1 + 2 * sub);
    lo = q1_signs(uvec4(bits, bits >> 4, bits >> 8, bits >> 12));
    hi = q1_signs(uvec4(bits >> 16, bits >> 20, bits >> 24, bits >> 28));
    float d = half_at(base);
    return vec4(d, d, 0.0, 0.0);
}

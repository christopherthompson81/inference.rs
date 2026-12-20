// An IQ6_K block (106 u16s, 256 values; ik's dequantize_row_iq6_k): f16 d, extra u16 (table-shift bit per 16 values),
// 16 signed int8 scales, 128 bytes of low nibbles (qs), and 64 bytes of 2-bit high bits (qh).
#include "iq_grid_signs.glsl"
#include "iq6_nl_table.glsl"
#include "wide_words.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 1
#define NO_OFFSET
const uint SUPER_U16 = 106;

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint ib64 = sub >> 1, hi_nib = sub & 1u;
    uvec4 qa = words4(base + 10u + 16u * ib64), qb = words4(base + 18u + 16u * ib64);
    uvec4 ha = words4(base + 74u + 16u * (sub >> 2)), hb = words4(base + 82u + 16u * (sub >> 2));
    uint extra = uint(W16(base + 1u)) >> (2u * sub);
    uint shift_lo = (extra & 1u) << 6, shift_hi = ((extra >> 1) & 1u) << 6;
    uint q_shift = 4u * hi_nib, h_shift = 2u * (sub & 3u);
    for (uint i = 0u; i < 4u; i++) {
        uint ca = ((qa[i] >> q_shift) & 0x0f0f0f0fu) | (((ha[i] >> h_shift) & 0x03030303u) << 4);
        uint cb = ((qb[i] >> q_shift) & 0x0f0f0f0fu) | (((hb[i] >> h_shift) & 0x03030303u) << 4);
        lo[i] = iq6nl_bytes(ca, shift_lo);
        hi[i] = iq6nl_bytes(cb, shift_hi);
    }
    float d = half_at(base);
    float s_lo = float(bitfieldExtract(int(iq_byte(base, 4u + 2u * sub)), 0, 8));
    float s_hi = float(bitfieldExtract(int(iq_byte(base, 5u + 2u * sub)), 0, 8));
    return vec4(d * s_lo, d * s_hi, 0.0, 0.0);
}

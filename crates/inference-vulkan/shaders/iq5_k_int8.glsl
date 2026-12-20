// An IQ5_K block (88 u16s, 256 values; ik's dequantize_row_iq5_k): f16 d, extra u16 (table-shift bit per 16 values),
// 4 bytes of scales' high pairs, 8 bytes of low nibbles, 128 bytes of low nibbles (qs), 32 bytes of 5th bits (qh).
#include "iq_grid_signs.glsl"
#include "iq5_nl_table.glsl"
#include "wide_words.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 1
#define NO_OFFSET
const uint SUPER_U16 = 88;

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint ib64 = sub >> 1, hi_nib = sub & 1u;
    uvec4 qa = words4(base + 8u + 16u * ib64), qb = words4(base + 16u + 16u * ib64);
    uvec4 ha = words4(base + 72u), hb = words4(base + 80u);
    uint extra = uint(W16(base + 1u)) >> (2u * sub);
    uint shift_lo = (extra & 1u) << 5, shift_hi = ((extra >> 1) & 1u) << 5;
    uint q_shift = 4u * hi_nib;
    for (uint i = 0u; i < 4u; i++) {
        uint ca = ((qa[i] >> q_shift) & 0x0f0f0f0fu) | (((ha[i] >> sub) & 0x01010101u) << 4);
        uint cb = ((qb[i] >> q_shift) & 0x0f0f0f0fu) | (((hb[i] >> sub) & 0x01010101u) << 4);
        lo[i] = iq5nl_bytes(ca, shift_lo);
        hi[i] = iq5nl_bytes(cb, shift_hi);
    }
    uint sl = iq_byte(base, 8u + sub), sh = iq_byte(base, 4u + ib64) >> (4u * hi_nib);
    float d = half_at(base);
    float s_lo = float(int((sl & 0xfu) | ((sh << 4) & 0x30u)) - 32);
    float s_hi = float(int((sl >> 4) | ((sh << 2) & 0x30u)) - 32);
    return vec4(d * s_lo, d * s_hi, 0.0, 0.0);
}

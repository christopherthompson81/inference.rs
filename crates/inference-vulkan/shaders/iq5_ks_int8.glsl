// An IQ5_KS row (ik's dequantize_row_iq5_ks): an f32 row scale, then 84-u16 blocks of 256 values: 8 scale bytes
// (bit 0 selects iq5nl_values + 32, bits 1..7 encode odd scale (s & 254) - 127), 128 bytes of qs, 32 bytes of qh.
#include "iq_grid_signs.glsl"
#include "iq5_nl_table.glsl"
#include "wide_words.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 84;
#define ROW_SCALE_U16 2

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint ib64 = sub >> 1, hi_nib = sub & 1u;
    uvec4 qa = words4(base + 4u + 16u * ib64), qb = words4(base + 12u + 16u * ib64);
    uvec4 ha = words4(base + 68u), hb = words4(base + 76u);
    uint sc = iq_byte(base, sub);
    uint shift = (sc & 1u) << 5;
    uint q_shift = 4u * hi_nib;
    for (uint i = 0u; i < 4u; i++) {
        uint ca = ((qa[i] >> q_shift) & 0x0f0f0f0fu) | (((ha[i] >> sub) & 0x01010101u) << 4);
        uint cb = ((qb[i] >> q_shift) & 0x0f0f0f0fu) | (((hb[i] >> sub) & 0x01010101u) << 4);
        lo[i] = iq5nl_bytes(ca, shift);
        hi[i] = iq5nl_bytes(cb, shift);
    }
    float s = float(int(sc & 254u) - 127);
    return vec4(s, s, 0.0, 0.0);
}

#include "row_scaled.glsl"

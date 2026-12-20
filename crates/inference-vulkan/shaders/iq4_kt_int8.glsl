// An IQ4_KT row (ik's dequantize_iq4_kt): an f32 row scale, then 64-u16 blocks of 256 values: eight u32 sh words
// (bit 0 adds 32768 to the trellis offset, bits 1..7 encode scale - 64, bits 8..31 hold 8 3-bit index tops), 64 bytes
// of low index bytes (ql), and 32 bytes of 4-bit middle nibbles (qh), each of the 8 groups decoding 4 trellis int8s.
#include "ik_trellis.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 64;
#define ROW_SCALE_U16 2

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint sh = word(base + 2u * sub);
    uint offset = IK_TRELLIS_START + ((sh & 1u) != 0u ? 32768u : 0u);
    uint ql0 = word(base + 16u + 4u * sub);
    uint ql1 = word(base + 18u + 4u * sub);
    uint qh0 = word(base + 48u + 4u * (sub & 3u));
    uint qh1 = word(base + 50u + 4u * (sub & 3u));
    uint qh_shift = 4u * (sub >> 2);
    for (uint k = 0u; k < 4u; k++) {
        uint idx_lo = ((ql0 >> (8u * k)) & 0xffu)
            | (((qh0 >> (8u * k + qh_shift)) & 0xfu) << 8)
            | (((sh >> (8u + 3u * k)) & 7u) << 12);
        uint idx_hi = ((ql1 >> (8u * k)) & 0xffu)
            | (((qh1 >> (8u * k + qh_shift)) & 0xfu) << 8)
            | (((sh >> (20u + 3u * k)) & 7u) << 12);
        lo[k] = ik_word(idx_lo + offset, IK_POW_LO);
        hi[k] = ik_word(idx_hi + offset, IK_POW_LO);
    }
    float s = float(int((sh & 0xffu) >> 1) - 64);
    return vec4(s, s, 0.0, 0.0);
}

#include "row_scaled.glsl"

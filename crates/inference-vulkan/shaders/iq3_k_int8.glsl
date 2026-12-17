// An IQ3_K block (55 u16s, 256 values; ik's dequantize_row_iq3_k): f16 d, an extra u16 (a table-shift bit per 16
// values), a u16 of scale signs (one per 16), a byte of two 4-bit scales per 32-value sub-block, 64 bytes of indices'
// low 2 bits (sub-block i's at bits 2 (i % 4) of bytes 32 (i / 4)..+31), then 32 bytes of their high bits (bit i).
// A half's scale is d (2 n + 1), negated by its sign bit.
#include "iq_grid_signs.glsl"
#include "iqk_tables.glsl"
#include "wide_words.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 1
#define NO_OFFSET
const uint SUPER_U16 = 55;

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint at = base + 7 + 16 * (sub / 4), shift = 2 * (sub % 4);
    uvec4 a = words4(at), b = words4(at + 8), ha = words4(base + 39), hb = words4(base + 47);
    uint extra = uint(W16(base + 1)) >> (2 * sub);
    uint shift_lo = (extra & 1u) * IQ3NL_SHIFT, shift_hi = ((extra >> 1) & 1u) * IQ3NL_SHIFT;
    for (uint i = 0; i < 4; i++) {
        uint ca = ((a[i] >> shift) & 0x03030303u) | (((ha[i] >> sub) & 0x01010101u) << 2);
        uint cb = ((b[i] >> shift) & 0x03030303u) | (((hb[i] >> sub) & 0x01010101u) << 2);
        lo[i] = iq3nl_bytes(ca) + shift_lo;
        hi[i] = iq3nl_bytes(cb) + shift_hi;
    }
    uint sc = iq_byte(base, 6 + sub);
    uint signs = uint(W16(base + 2)) >> (2 * sub);
    float d = half_at(base);
    float s_lo = float(2 * int(sc & 0xfu) + 1) * ((signs & 1u) != 0u ? -1.0 : 1.0);
    float s_hi = float(2 * int(sc >> 4) + 1) * ((signs & 2u) != 0u ? -1.0 : 1.0);
    return vec4(d * s_lo, d * s_hi, 0.0, 0.0);
}

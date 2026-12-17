// An IQ2_K block (38 u16s, 256 values; ik's dequantize_row_iq2_k): f16 d, an extra u16 (a table-shift bit per 16
// values), a byte of two 4-bit scales (less 8) per 32-value sub-block, then 64 bytes of 2-bit indices: sub-block i's
// values at bits 2 (i % 4) of bytes 32 (i / 4)..+31.
#include "iq_grid_signs.glsl"
#include "iqk_tables.glsl"
#include "wide_words.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 1
#define NO_OFFSET
const uint SUPER_U16 = 38;

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint at = base + 6 + 16 * (sub / 4), shift = 2 * (sub % 4);
    uvec4 a = words4(at), b = words4(at + 8);
    uint extra = uint(W16(base + 1)) >> (2 * sub);
    uint shift_lo = (extra & 1u) * IQ2NL_SHIFT, shift_hi = ((extra >> 1) & 1u) * IQ2NL_SHIFT;
    for (uint i = 0; i < 4; i++) {
        lo[i] = iq2nl_bytes((a[i] >> shift) & 0x03030303u) + shift_lo;
        hi[i] = iq2nl_bytes((b[i] >> shift) & 0x03030303u) + shift_hi;
    }
    uint sc = iq_byte(base, 4 + sub);
    float d = half_at(base);
    return vec4(d * float(int(sc & 0xfu) - 8), d * float(int(sc >> 4) - 8), 0.0, 0.0);
}

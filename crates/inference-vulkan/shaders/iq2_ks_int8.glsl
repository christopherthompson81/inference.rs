// An IQ2_KS row (ik's dequantize_row_iq2_ks): an f16 scale, then 35-u16 blocks of 256 values: an extra u16 (bit i the
// table shift of 32-value sub-block i, bit 8 + i its scale's fifth bit), a byte of two 4-bit scales per 64 values, then
// IQ2_K's 64 bytes of 2-bit indices. Sub-block i's scale is ls - 16.
#include "iq_grid_signs.glsl"
#include "iqk_tables.glsl"
#include "wide_words.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 35;
#define ROW_SCALE_U16 1

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint at = base + 3 + 16 * (sub / 4), shift = 2 * (sub % 4);
    uvec4 a = words4(at), b = words4(at + 8);
    uint extra = uint(W16(base));
    uint table = ((extra >> sub) & 1u) * IQ2NL_SHIFT;
    for (uint i = 0; i < 4; i++) {
        lo[i] = iq2nl_bytes((a[i] >> shift) & 0x03030303u) + table;
        hi[i] = iq2nl_bytes((b[i] >> shift) & 0x03030303u) + table;
    }
    uint ls = ((iq_byte(base, 2 + sub / 2) >> (4 * (sub % 2))) & 0xfu) | (((extra >> (8 + sub)) & 1u) << 4);
    float s = float(int(ls) - 16);
    return vec4(s, s, 0.0, 0.0);
}

#include "row_scaled.glsl"

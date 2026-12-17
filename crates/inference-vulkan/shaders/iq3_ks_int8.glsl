// An IQ3_KS row (ik's dequantize_row_iq3_ks): an f16 scale, then 51-u16 blocks of 256 values: an extra u16 (bit i
// sub-block i's scale's fifth bit, bit 8 + i its table shift), 4 bytes of 4-bit scales (sub-block i's at nibble i / 4
// of byte i % 4), then IQ3_K's 64 bytes of indices' low bits and 32 of high bits. Sub-block i's scale is ls - 16.
#include "iq_grid_signs.glsl"
#include "iqk_tables.glsl"
#include "wide_words.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 51;
#define ROW_SCALE_U16 1

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint at = base + 3 + 16 * (sub / 4), shift = 2 * (sub % 4);
    uvec4 a = words4(at), b = words4(at + 8), ha = words4(base + 35), hb = words4(base + 43);
    uint extra = uint(W16(base));
    uint table = ((extra >> (8 + sub)) & 1u) * IQ3NL_SHIFT;
    for (uint i = 0; i < 4; i++) {
        uint ca = ((a[i] >> shift) & 0x03030303u) | (((ha[i] >> sub) & 0x01010101u) << 2);
        uint cb = ((b[i] >> shift) & 0x03030303u) | (((hb[i] >> sub) & 0x01010101u) << 2);
        lo[i] = iq3nl_bytes(ca) + table;
        hi[i] = iq3nl_bytes(cb) + table;
    }
    uint ls = ((iq_byte(base, 2 + sub % 4) >> (4 * (sub / 4))) & 0xfu) | (((extra >> sub) & 1u) << 4);
    float s = float(int(ls) - 16);
    return vec4(s, s, 0.0, 0.0);
}

#include "row_scaled.glsl"

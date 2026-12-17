// An IQ4_KSS row (ik's dequantize_row_iq4_kss): an f32 scale, then 64-u16 blocks of 256 values, 8 u16s per 32-value
// sub-block: each u16's low bit one of the sub-block's 8 scale bits, the rest (a ^= a >> 1 once the bit is cleared)
// four nibbles as IQ4_XS's. Scale bits ls: (ls & 254) - 127 over iq4k_values, half (ls & 1).
#include "iqk_tables.glsl"
#include "iq4_nl_table.glsl"
#include "wide_words.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 64;
#define ROW_SCALE_U16 2

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uvec4 q = words4(base + 8 * sub);
    uint ls = 0u;
    for (uint i = 0; i < 4; i++) {
        ls |= ((q[i] & 1u) << (2 * i)) | (((q[i] >> 16) & 1u) << (2 * i + 1));
    }
    uint table = (ls & 1u) * IQ4K_SHIFT;
    for (uint i = 0; i < 4; i++) {
        // the cleared bit 16 keeps the high u16's bits out of the low one
        uint a = q[i] & 0xfffefffeu;
        uint l, h;
        iq4_nl_words(a ^ (a >> 1), l, h);
        lo[i] = l + table;
        hi[i] = h + table;
    }
    float s = float(int(ls & 254u) - 127);
    return vec4(s, s, 0.0, 0.0);
}

#include "row_scaled.glsl"

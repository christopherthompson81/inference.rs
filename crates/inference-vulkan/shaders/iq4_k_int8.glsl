// An IQ4_K block (72 u16s, 256 values; ik's dequantize_row_iq4_k): f16 d, an extra u16 (a table-shift bit per 16
// values), 4 bytes of the scales' high pairs, a byte of two low nibbles per 32-value sub-block, then 128 bytes of
// nibbles as IQ4_XS's; a half's scale is d (ls - 32) over iq4k_values, whose second half is its first plus 4.
#include "iq_grid_signs.glsl"
#include "iqk_tables.glsl"
#include "iq4_nl_table.glsl"
#include "wide_words.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 1
#define NO_OFFSET
const uint SUPER_U16 = 72;

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uvec4 q = words4(base + 8 + 8 * sub);
    uint extra = uint(W16(base + 1)) >> (2 * sub);
    uint shift_lo = (extra & 1u) * IQ4K_SHIFT, shift_hi = ((extra >> 1) & 1u) * IQ4K_SHIFT;
    for (uint i = 0; i < 4; i++) {
        uint l, h;
        iq4_nl_words(q[i], l, h);
        lo[i] = l + shift_lo;
        hi[i] = h + shift_hi;
    }
    uint sl = iq_byte(base, 8 + sub), sh = iq_byte(base, 4 + sub / 2) >> (4 * (sub % 2));
    float d = half_at(base);
    float s_lo = float(int((sl & 0xfu) | ((sh << 4) & 0x30u)) - 32);
    float s_hi = float(int((sl >> 4) | ((sh << 2) & 0x30u)) - 32);
    return vec4(d * s_lo, d * s_hi, 0.0, 0.0);
}

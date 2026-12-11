// An IQ4_KS block as uploaded (70 u16s, 256 values): the row's f32 scale d (the file keeps one a row, copied into each
// block at upload), 8 scale bytes, then 128 bytes of nibbles as IQ4_XS lays them out; a value of sub-block i is
// d ((s_i & 254) - 127) iq4k_values[(s_i & 1) * 16 + q], and iq4k_values' second half is its first plus 4.

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 70;
// the second table's shift, a byte a value (no value reaches a carry: the first half's largest is 113)
const uint IQ4K_SHIFT = 0x04040404u;

#include "iq4_nl_table.glsl"

#include "wide_words.glsl"

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uvec4 q = words4_8(base + 6 + 8 * sub);
    uint s = (uint(W16(base + 2 + sub / 2)) >> (8 * (sub % 2))) & 0xffu;
    uint shift = (s & 1u) * IQ4K_SHIFT;
    for (uint i = 0; i < 4; i++) {
        uint l, h;
        iq4_nl_words(q[i], l, h);
        lo[i] = l + shift;
        hi[i] = h + shift;
    }
    float d = uintBitsToFloat(word(base)) * float(int(s & 254u) - 127);
    return vec4(d, d, 0.0, 0.0);
}

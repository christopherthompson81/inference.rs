// An IQ1_M block (28 u16s, 256 values; ggml's dequantize_row_iq1_m): 32 bytes of grid indices' low bits, 16 bytes of
// three high bits and a delta sign per index (a nibble each), then four u16s of 3-bit scales whose top nibbles make the
// f16 d. Sub-block i's halves scale d (2 n + 1) with n bits 6 (i % 2) and 6 (i % 2) + 3 of u16 i / 2; values as
// IQ1_S's, a delta per 8.
#include "iq1_grid_values.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 1
#define NO_OFFSET
const uint SUPER_U16 = 28;

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint qh = uint(W16(base + 16 + sub));
    uint words[8];
    for (uint l = 0; l < 4; l++) {
        uint q = (uint(W16(base + 2 * sub + l / 2)) >> (8 * (l % 2))) & 0xffu;
        uint high = qh >> (4 * l);
        int delta = (high & 8u) != 0u ? -1 : 1;
        iq1_words(q | ((high & 7u) << 8), delta, words[2 * l], words[2 * l + 1]);
    }
    lo = uvec4(words[0], words[1], words[2], words[3]);
    hi = uvec4(words[4], words[5], words[6], words[7]);
    uint sc0 = uint(W16(base + 24)), sc1 = uint(W16(base + 25)), sc2 = uint(W16(base + 26)), sc3 = uint(W16(base + 27));
    uint bits = (sc0 >> 12) | ((sc1 >> 8) & 0xf0u) | ((sc2 >> 4) & 0xf00u) | (sc3 & 0xf000u);
    float d = unpackHalf2x16(bits).x * 0.125;
    uint sc = uint(W16(base + 24 + sub / 2)) >> (6 * (sub % 2));
    return vec4(d * float(2 * (sc & 7u) + 1), d * float(2 * ((sc >> 3) & 7u) + 1), 0.0, 0.0);
}

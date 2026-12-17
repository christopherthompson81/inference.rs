// An IQ1_S block (25 u16s, 256 values; ggml's dequantize_row_iq1_s): f16 d, 32 bytes of grid indices' low bits, then a
// u16 per 32-value sub-block: three high bits per index, a 3-bit scale n and the delta's sign (top bit). A value is
// d (2 n + 1) (grid + delta), delta +-1/8: here (d (2 n + 1) / 8) (8 grid +- 1).
#include "iq1_grid_values.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 25;

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint qh = uint(W16(base + 17 + sub));
    int delta = (qh & 0x8000u) != 0u ? -1 : 1;
    uint words[8];
    for (uint l = 0; l < 4; l++) {
        uint q = (uint(W16(base + 1 + 2 * sub + l / 2)) >> (8 * (l % 2))) & 0xffu;
        iq1_words(q | (((qh >> (3 * l)) & 7u) << 8), delta, words[2 * l], words[2 * l + 1]);
    }
    lo = uvec4(words[0], words[1], words[2], words[3]);
    hi = uvec4(words[4], words[5], words[6], words[7]);
    float s = half_at(base) * float(2 * ((qh >> 12) & 7u) + 1) * 0.125;
    return vec4(s, s, 0.0, 0.0);
}

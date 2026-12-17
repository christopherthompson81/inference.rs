// An IQ1_KT row (ik's dequantize_block_iq1_kt): an f32 scale, then 28-u16 blocks of 256 values: 8 bytes s (sub-block
// i's: its scale's iq4k_values index in the low nibble, the 13th index bits of its four groups above), 32 bytes of
// group indices' low bytes, then 16 of their 4 middle bits (group g's at nibble g / 16 of byte g % 16).
#include "iq_grid_signs.glsl"
#define IQ4_NL_VALUES_ONLY
#include "iq4_nl_table.glsl"
#include "ik_trellis.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 28;
#define ROW_SCALE_U16 2

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint s = iq_byte(base, sub);
    uint words[8];
    for (uint l = 0; l < 4; l++) {
        uint g = 4 * sub + l;
        uint idx = iq_byte(base, 8 + g) | (((iq_byte(base, 40 + g % 16) >> (4 * (sub / 4))) & 0xfu) << 8)
            | (((s >> (4 + l)) & 1u) << 12);
        uint start = idx + IK_TRELLIS_START;
        words[2 * l] = ik_word(start, IK_POW_LO);
        words[2 * l + 1] = ik_word(start, IK_POW_HI);
    }
    lo = uvec4(words[0], words[1], words[2], words[3]);
    hi = uvec4(words[4], words[5], words[6], words[7]);
    float c = float(int(iq4_nl_value(s & 0xfu) << 24) >> 24);
    return vec4(c, c, 0.0, 0.0);
}

#include "row_scaled.glsl"

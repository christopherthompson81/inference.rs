// An IQ2_KT row (ik's dequantize_block_iq2_kt): an f32 scale (times 1.05, as ik's GPU and GEMM kernels read it), then
// 34-u16 blocks of 256 values: 4 bytes of scale nibbles (sub-block i's iq4k_values index at nibble i / 4 of byte
// i % 4), then a u16 group index per 8 values.
#include "iq_grid_signs.glsl"
#define IQ4_NL_VALUES_ONLY
#include "iq4_nl_table.glsl"
#include "ik_trellis.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 34;
#define ROW_SCALE_U16 2
const float IQ2_KT_SCALE = 1.05;

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint words[8];
    for (uint l = 0; l < 4; l++) {
        uint start = uint(W16(base + 2 + 4 * sub + l)) + IK_TRELLIS_START;
        words[2 * l] = ik_word(start, IK_POW_LO);
        words[2 * l + 1] = ik_word(start, IK_POW_HI);
    }
    lo = uvec4(words[0], words[1], words[2], words[3]);
    hi = uvec4(words[4], words[5], words[6], words[7]);
    uint nibble = (iq_byte(base, sub % 4) >> (4 * (sub / 4))) & 0xfu;
    float c = IQ2_KT_SCALE * float(int(iq4_nl_value(nibble) << 24) >> 24);
    return vec4(c, c, 0.0, 0.0);
}

#include "row_scaled.glsl"

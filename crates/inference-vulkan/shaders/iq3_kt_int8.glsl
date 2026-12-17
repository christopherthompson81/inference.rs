// An IQ3_KT row (ik's dequantize_block_iq3_kt): an f32 scale (times 1.01, as ik's GPU and GEMM kernels read it), then
// 50-u16 blocks of 256 values: IQ2_KT's scale nibbles (unsigned scales here) and group indices, then 32 bytes of signs:
// value j of sub-block i takes the magnitude of its trellis value, negated by bit i of byte j.
#include "iq_grid_signs.glsl"
#include "ik_trellis.glsl"
#include "wide_words.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 50;
#define ROW_SCALE_U16 2
const float IQ3_KT_SCALE = 1.01;

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uvec4 sa = words4(base + 34), sb = words4(base + 42);
    uint signs[8] = uint[8](sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w);
    uint words[8];
    for (uint l = 0; l < 4; l++) {
        uint start = uint(W16(base + 2 + 4 * sub + l)) + IK_TRELLIS_START;
        words[2 * l] = ik_word_abs(start, IK_POW_LO, signs[2 * l] >> sub);
        words[2 * l + 1] = ik_word_abs(start, IK_POW_HI, signs[2 * l + 1] >> sub);
    }
    lo = uvec4(words[0], words[1], words[2], words[3]);
    hi = uvec4(words[4], words[5], words[6], words[7]);
    uint nibble = (iq_byte(base, sub % 4) >> (4 * (sub / 4))) & 0xfu;
    float c = IQ3_KT_SCALE * float(nibble);
    return vec4(c, c, 0.0, 0.0);
}

#include "row_scaled.glsl"

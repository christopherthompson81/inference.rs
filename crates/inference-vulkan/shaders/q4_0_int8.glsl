// A Q4_0 block (9 u16s): an f16 scale, then 16 bytes, value j in byte j % 16's low (j < 16) or high half; a value is
// its 4 bits less 8.

const uint SUPER_VALUES = 32;
#define SPLIT_HALVES 0
#define OFFSET_RATIO -8.0
const uint SUPER_U16 = 9;

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uvec4 q = uvec4(word(base + 1), word(base + 3), word(base + 5), word(base + 7));
    lo = q & 0x0f0f0f0fu;
    hi = (q >> 4) & 0x0f0f0f0fu;
    float d = half_at(base);
    return vec4(d, d, -8.0 * d, -8.0 * d);
}

// the register-fed matvec's loads (mul_mvq_tc_main.glsl): of row `row`'s blocks from b0, lane t's nibble word t (values
// 4t.. low, 16 + 4t.. high), then each block's d
const uint LANE_BLOCKS = 8;
const uint LANE_WORDS = 2 * LANE_BLOCKS;
void lane_load(uint matrix, uint row, uint b0, uint blocks, uint t, out uint lw[LANE_WORDS]) {
    for (uint j = 0; j < LANE_BLOCKS; j++) {
        uint base = matrix + (row * blocks + b0 + j) * SUPER_U16;
        lw[j] = word(base + 1 + 2 * t);
        lw[LANE_BLOCKS + j] = uint(W16(base));
    }
}

vec2 lane_sub(uint lw[LANE_WORDS], uint sub, uint t, out uvec2 words) {
    words = uvec2(lw[sub] & 0x0f0f0f0fu, (lw[sub] >> 4) & 0x0f0f0f0fu);
    float d = unpackHalf2x16(lw[LANE_BLOCKS + sub]).x;
    return vec2(d, -8.0 * d);
}

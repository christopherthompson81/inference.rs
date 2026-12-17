// An IQ4_XS block (68 u16s, 256 values): f16 d, 16 bits of scales' high pairs, 4 bytes of their low nibbles, then
// 128 bytes of nibbles; sub-block i's 16 bytes 16i..16i + 15 hold its values 0..15 low and 16..31 high, each an index
// into kvalues_iq4nl; a value is d (ls - 32) kvalues_iq4nl[q], ls = scales_l nibble i | scales_h pair i << 4.

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 68;

#include "iq4_nl_table.glsl"

#include "wide_words.glsl"

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint at = base + 4 + 8 * sub;
    uvec4 q = words4_8(at);
    for (uint i = 0; i < 4; i++) {
        uint l, h;
        iq4_nl_words(q[i], l, h);
        lo[i] = l;
        hi[i] = h;
    }
    uint scale_byte = (uint(W16(base + 2 + sub / 4)) >> (8 * ((sub / 2) % 2))) & 0xffu;
    uint ls = ((scale_byte >> (4 * (sub % 2))) & 0xfu) | (((uint(W16(base + 1)) >> (2 * sub)) & 3u) << 4);
    float s = half_at(base) * float(int(ls) - 32);
    return vec4(s, s, 0.0, 0.0);
}

// the register-fed matvec's loads (mul_mvq_tc_main.glsl): lane t's words of row `row`'s superblock from block b0, d and
// the scales' high pairs, their low nibbles, then each sub-block's nibble word t (values 4t.. low, 16 + 4t.. high)
const uint LANE_BLOCKS = 8;
const uint LANE_WORDS = 2 + LANE_BLOCKS;
void lane_load(uint matrix, uint row, uint b0, uint blocks, uint t, out uint lw[LANE_WORDS]) {
    uint at = (matrix + (row * (blocks / LANE_BLOCKS) + b0 / LANE_BLOCKS) * SUPER_U16) / 2;
    lw[0] = w32a[at];
    lw[1] = w32a[at + 1];
    for (uint i = 0; i < LANE_BLOCKS; i++) {
        lw[2 + i] = w32a[at + 2 + 4 * i + t];
    }
}

vec2 lane_sub(uint lw[LANE_WORDS], uint sub, uint t, out uvec2 words) {
    uint l, h;
    iq4_nl_words(lw[2 + sub], l, h);
    words = uvec2(l, h);
    uint scale_byte = (lw[1] >> (8 * (sub / 2))) & 0xffu;
    uint ls = ((scale_byte >> (4 * (sub % 2))) & 0xfu) | (((lw[0] >> (16 + 2 * sub)) & 3u) << 4);
    return vec2(unpackHalf2x16(lw[0]).x * float(int(ls) - 32), 0.0);
}

// A Q4_K block (72 u16s, 256 values): f16 d and dmin, 12 bytes of 6-bit sub-block scales and mins, then 128 bytes
// of nibbles, sub-blocks 2i and 2i + 1 the low and high halves of bytes 32i..32i + 31; a value is d sc q - dmin m.
#include "k_scales.glsl"
#include "wide_words.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 0
const uint SUPER_U16 = 72;

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint at = base + 8 + 16 * (sub / 2);
    uint shift = 4 * (sub % 2);
    uvec4 a = words4(at), b = words4(at + 8);
    lo = (a >> shift) & 0x0f0f0f0fu;
    hi = (b >> shift) & 0x0f0f0f0fu;
    uvec2 sm = scale_min(base + 2, sub);
    float s = half_at(base) * float(sm.x), o = -half_at(base + 1) * float(sm.y);
    return vec4(s, s, o, o);
}

// the register-fed matvec's loads (mul_mvq_tc_main.glsl): lane t's words of row `row`'s superblock from block b0, its
// 16-byte header then words t and 4 + t of each 64-value chunk's 32 bytes (values 4t..4t + 3 and 16 + 4t.. of both its
// sub-blocks, as mma fragments take them)
const uint LANE_BLOCKS = 8;
const uint LANE_WORDS = 12;
void lane_load(uint matrix, uint row, uint b0, uint blocks, uint t, out uint lw[LANE_WORDS]) {
    uint at = (matrix + (row * (blocks / LANE_BLOCKS) + b0 / LANE_BLOCKS) * SUPER_U16) / 2;
    for (uint i = 0; i < 4; i++) {
        lw[i] = w32a[at + i];
    }
    for (uint c = 0; c < 4; c++) {
        lw[4 + 2 * c] = w32a[at + 4 + 8 * c + t];
        lw[5 + 2 * c] = w32a[at + 8 + 8 * c + t];
    }
}

vec2 lane_sub(uint lw[LANE_WORDS], uint sub, uint t, out uvec2 words) {
    uint shift = 4 * (sub % 2);
    words = (uvec2(lw[4 + 2 * (sub / 2)], lw[5 + 2 * (sub / 2)]) >> shift) & 0x0f0f0f0fu;
    uvec2 sm = scale_min_words(uvec3(lw[1], lw[2], lw[3]), sub);
    vec2 d = unpackHalf2x16(lw[0]);
    return vec2(d.x * float(sm.x), -d.y * float(sm.y));
}

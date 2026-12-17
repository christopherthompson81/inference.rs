// A Q5_K block (88 u16s, 256 values): Q4_K's d, dmin and scales, 32 bytes of fifth bits (value l of sub-block j at
// bit j of byte l), then Q4_K's 128 bytes of nibbles; a value is d sc q - dmin m.
#include "k_scales.glsl"
#include "nibbles.glsl"
#include "wide_words.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 0
// apart, the raw words and min tiles pass RDNA3's 64 KB; sharing is also ~2% faster on a 3090 (the Q8_0 matmul keeps
// them apart: 2% slower shared, and its 62 KB fits)
#define RAW_SHARES_TOKENS
const uint SUPER_U16 = 88;

#ifdef RAW_TILE_ROWS
// the prompt matmul's raw tile rows: a step of 4 sub-blocks is half a super-block (44 words), whose row reads the header
// and fifth bits (words 0-11) and that half's nibbles (16 words)
const uint SUPER_WORDS = SUPER_U16 / 2;
const uint HEAD_WORDS = 12;
const uint HALF_NIBBLE_WORDS = 16;
#define RAW_ROW_WORDS (HEAD_WORDS + HALF_NIBBLE_WORDS)
#define RAW_WORD_AT(w_matrix, row, k0, blocks, wi) \
    ((w_matrix) / 2u + ((row) * ((blocks) / 8u) + (k0) / 8u) * SUPER_WORDS \
        + (wi) + ((wi) < HEAD_WORDS ? 0u : HALF_NIBBLE_WORDS * ((k0) % 8u / 4u)))
#define UNPACK_RAW_ROW(WORDS, rb, kb, k0) \
    uint sub = (k0) % 8u + (kb); \
    uint shift = 4u * ((kb) % 2u); \
    uint q0 = (rb) + HEAD_WORDS + 8u * ((kb) / 2u); \
    uvec4 a = uvec4(WORDS[q0], WORDS[q0 + 1u], WORDS[q0 + 2u], WORDS[q0 + 3u]); \
    uvec4 b = uvec4(WORDS[q0 + 4u], WORDS[q0 + 5u], WORDS[q0 + 6u], WORDS[q0 + 7u]); \
    uvec4 ha = (uvec4(WORDS[(rb) + 4u], WORDS[(rb) + 5u], WORDS[(rb) + 6u], WORDS[(rb) + 7u]) >> sub) & 0x01010101u; \
    uvec4 hb = (uvec4(WORDS[(rb) + 8u], WORDS[(rb) + 9u], WORDS[(rb) + 10u], WORDS[(rb) + 11u]) >> sub) & 0x01010101u; \
    lo = ((a >> shift) & 0x0f0f0f0fu) | (ha << 4); \
    hi = ((b >> shift) & 0x0f0f0f0fu) | (hb << 4); \
    uvec2 sm = scale_min_words(uvec3(WORDS[(rb) + 1u], WORDS[(rb) + 2u], WORDS[(rb) + 3u]), sub); \
    vec2 dm = unpackHalf2x16(WORDS[rb]); \
    float s = dm.x * float(sm.x), o = -dm.y * float(sm.y); \
    return vec4(s, s, o, o);
#endif

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint at = base + 24 + 16 * (sub / 2);
    uint shift = 4 * (sub % 2);
    uvec4 a = words4(at), b = words4(at + 8);
    // the fifth bits of values 0..31, bit `sub` of each byte, gathered to the low bit
    uvec4 ha = (words4(base + 8) >> sub) & 0x01010101u;
    uvec4 hb = (words4(base + 16) >> sub) & 0x01010101u;
    lo = ((a >> shift) & 0x0f0f0f0fu) | (ha << 4);
    hi = ((b >> shift) & 0x0f0f0f0fu) | (hb << 4);
    uvec2 sm = scale_min(base + 2, sub);
    float s = half_at(base) * float(sm.x), o = -half_at(base + 1) * float(sm.y);
    return vec4(s, s, o, o);
}

// the register-fed matvec's loads (mul_mvq_tc_main.glsl): lane t's words of row `row`'s superblock from block b0, its
// 16-byte header, fifth-bit words t and 4 + t, then words t and 4 + t of each 64-value chunk's nibbles
const uint LANE_BLOCKS = 8;
const uint LANE_WORDS = 14;
void lane_load(uint matrix, uint row, uint b0, uint blocks, uint t, out uint lw[LANE_WORDS]) {
    uint at = (matrix + (row * (blocks / LANE_BLOCKS) + b0 / LANE_BLOCKS) * SUPER_U16) / 2;
    for (uint i = 0; i < 4; i++) {
        lw[i] = w32a[at + i];
    }
    lw[4] = w32a[at + 4 + t];
    lw[5] = w32a[at + 8 + t];
    for (uint c = 0; c < 4; c++) {
        lw[6 + 2 * c] = w32a[at + 12 + 8 * c + t];
        lw[7 + 2 * c] = w32a[at + 16 + 8 * c + t];
    }
}

vec2 lane_sub(uint lw[LANE_WORDS], uint sub, uint t, out uvec2 words) {
    uint shift = 4 * (sub % 2);
    uvec2 q = (uvec2(lw[6 + 2 * (sub / 2)], lw[7 + 2 * (sub / 2)]) >> shift) & 0x0f0f0f0fu;
    words = q | (((uvec2(lw[4], lw[5]) >> sub) & 0x01010101u) << 4);
    uvec2 sm = scale_min_words(uvec3(lw[1], lw[2], lw[3]), sub);
    vec2 d = unpackHalf2x16(lw[0]);
    return vec2(d.x * float(sm.x), -d.y * float(sm.y));
}

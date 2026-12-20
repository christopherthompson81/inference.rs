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

// the register-fed matvec's superblock loop (mul_mvq_tc_main.glsl): zero-array loads per chunk, w128 header when aligned
const uint LANE_BLOCKS = 8;
#define TC_ACCUM_RANGE \
    bool aligned16 = (pc.w_base & 7u) == 0u; \
    uint sb_stride = (blocks / LANE_BLOCKS) * (SUPER_U16 / 2u); \
    uint row0_w = pc.w_base / 2u + r0 * sb_stride; \
    uint row1_w = pc.w_base / 2u + r1 * sb_stride; \
    for (uint b0 = k_begin; b0 < k_end; b0 += LANE_BLOCKS) { \
        uint at0 = row0_w + (b0 / LANE_BLOCKS) * (SUPER_U16 / 2u); \
        uint at1 = row1_w + (b0 / LANE_BLOCKS) * (SUPER_U16 / 2u); \
        uvec4 h0 = aligned16 ? w128[at0 / 4u] : uvec4(w32a[at0], w32a[at0 + 1u], w32a[at0 + 2u], w32a[at0 + 3u]); \
        uvec4 h1 = aligned16 ? w128[at1 / 4u] : uvec4(w32a[at1], w32a[at1 + 1u], w32a[at1 + 2u], w32a[at1 + 3u]); \
        uvec2 qh0 = uvec2(w32a[at0 + 4u + t], w32a[at0 + 8u + t]); \
        uvec2 qh1 = uvec2(w32a[at1 + 4u + t], w32a[at1 + 8u + t]); \
        vec2 dm0 = unpackHalf2x16(h0.x); \
        vec2 dm1 = unpackHalf2x16(h1.x); \
        for (uint c = 0u; c < 4u; c++) { \
            uvec2 q0 = uvec2(w32a[at0 + 12u + 8u * c + t], w32a[at0 + 16u + 8u * c + t]); \
            uvec2 q1 = uvec2(w32a[at1 + 12u + 8u * c + t], w32a[at1 + 16u + 8u * c + t]); \
            [[unroll]] for (uint half_i = 0u; half_i < 2u; half_i++) { \
                uint j = c * 2u + half_i; \
                uint shift = half_i * 4u; \
                uvec2 aw0 = ((q0 >> shift) & 0x0f0f0f0fu) | (((qh0 >> j) & 0x01010101u) << 4u); \
                uvec2 aw1 = ((q1 >> shift) & 0x0f0f0f0fu) | (((qh1 >> j) & 0x01010101u) << 4u); \
                uvec2 sm0 = scale_min_words(h0.yzw, j); \
                uvec2 sm1 = scale_min_words(h1.yzw, j); \
                TC_MMA(b0 + j, aw0, aw1, \
                    vec2(dm0.x * float(sm0.x), -dm0.y * float(sm0.y)), \
                    vec2(dm1.x * float(sm1.x), -dm1.y * float(sm1.y))); \
            } \
        } \
    }

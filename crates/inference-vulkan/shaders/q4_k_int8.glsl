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

// the register-fed matvec's superblock loop (mul_mvq_tc_main.glsl): batch whole superblock in scalar uvec4s
const uint LANE_BLOCKS = 8;
#ifdef PROBE_NO_W
#define Q4K_LOAD_SB(at, salt, h, qa, qb) { \
    (h) = uvec4(b0 + t + (salt), b0 + 1u, b0 + 2u, b0 + 3u); \
    (qa) = uvec4((b0 + t + (salt)) * 2654435761u, b0 + 1u, b0 + 2u, b0 + 3u); \
    (qb) = uvec4((b0 + t + 31u + (salt)) * 2654435761u, b0 + 4u, b0 + 5u, b0 + 6u); \
}
#else
#define Q4K_LOAD_SB(at, salt, h, qa, qb) { \
    (h) = aligned16 ? w128[(at) / 4u] : uvec4(w32a[(at)], w32a[(at) + 1u], w32a[(at) + 2u], w32a[(at) + 3u]); \
    (qa) = uvec4(w32a[(at) + 4u + t], w32a[(at) + 8u + t], w32a[(at) + 12u + t], w32a[(at) + 16u + t]); \
    (qb) = uvec4(w32a[(at) + 20u + t], w32a[(at) + 24u + t], w32a[(at) + 28u + t], w32a[(at) + 32u + t]); \
}
#endif
#define TC_ACCUM_RANGE \
    bool aligned16 = (pc.w_base & 7u) == 0u; \
    uint sb_stride = (blocks / LANE_BLOCKS) * (SUPER_U16 / 2u); \
    uint row0_w = pc.w_base / 2u + r0 * sb_stride; \
    uint row1_w = pc.w_base / 2u + r1 * sb_stride; \
    for (uint b0 = k_begin; b0 < k_end; b0 += LANE_BLOCKS) { \
        uint at0 = row0_w + (b0 / LANE_BLOCKS) * (SUPER_U16 / 2u); \
        uint at1 = row1_w + (b0 / LANE_BLOCKS) * (SUPER_U16 / 2u); \
        uvec4 h0, q0a, q0b; \
        uvec4 h1, q1a, q1b; \
        Q4K_LOAD_SB(at0, 0u, h0, q0a, q0b) \
        Q4K_LOAD_SB(at1, 7u, h1, q1a, q1b) \
        vec2 dm0 = unpackHalf2x16(h0.x); \
        vec2 dm1 = unpackHalf2x16(h1.x); \
        for (uint j = 0u; j < LANE_BLOCKS; j++) { \
            uint c = j >> 1u; \
            uint shift = (j & 1u) * 4u; \
            uvec2 q0 = c < 2u ? ((c & 1u) == 0u ? q0a.xy : q0a.zw) : ((c & 1u) == 0u ? q0b.xy : q0b.zw); \
            uvec2 q1 = c < 2u ? ((c & 1u) == 0u ? q1a.xy : q1a.zw) : ((c & 1u) == 0u ? q1b.xy : q1b.zw); \
            uvec2 sm0 = scale_min_words(h0.yzw, j); \
            uvec2 sm1 = scale_min_words(h1.yzw, j); \
            TC_MMA(b0 + j, (q0 >> shift) & 0x0f0f0f0fu, (q1 >> shift) & 0x0f0f0f0fu, \
                vec2(dm0.x * float(sm0.x), -dm0.y * float(sm0.y)), \
                vec2(dm1.x * float(sm1.x), -dm1.y * float(sm1.y))); \
        } \
    }

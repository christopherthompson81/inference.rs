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

// the register-fed matvec's superblock loop (mul_mvq_tc_main.glsl): batch whole superblock in scalar uvec4s
const uint LANE_BLOCKS = 8;
#define IQ4XS_SEL4(v, k) ((k) == 0u ? (v).x : ((k) == 1u ? (v).y : ((k) == 2u ? (v).z : (v).w)))
#define TC_ACCUM_RANGE \
    bool aligned8 = (pc.w_base & 3u) == 0u; \
    uint sb_stride = (blocks / LANE_BLOCKS) * (SUPER_U16 / 2u); \
    uint row0_w = pc.w_base / 2u + r0 * sb_stride; \
    uint row1_w = pc.w_base / 2u + r1 * sb_stride; \
    for (uint b0 = k_begin; b0 < k_end; b0 += LANE_BLOCKS) { \
        uint at0 = row0_w + (b0 / LANE_BLOCKS) * (SUPER_U16 / 2u); \
        uint at1 = row1_w + (b0 / LANE_BLOCKS) * (SUPER_U16 / 2u); \
        uvec2 h0 = aligned8 ? w64[at0 / 2u] : uvec2(w32a[at0], w32a[at0 + 1u]); \
        uvec2 h1 = aligned8 ? w64[at1 / 2u] : uvec2(w32a[at1], w32a[at1 + 1u]); \
        uvec4 q0a = uvec4(w32a[at0 + 2u + t], w32a[at0 + 6u + t], w32a[at0 + 10u + t], w32a[at0 + 14u + t]); \
        uvec4 q0b = uvec4(w32a[at0 + 18u + t], w32a[at0 + 22u + t], w32a[at0 + 26u + t], w32a[at0 + 30u + t]); \
        uvec4 q1a = uvec4(w32a[at1 + 2u + t], w32a[at1 + 6u + t], w32a[at1 + 10u + t], w32a[at1 + 14u + t]); \
        uvec4 q1b = uvec4(w32a[at1 + 18u + t], w32a[at1 + 22u + t], w32a[at1 + 26u + t], w32a[at1 + 30u + t]); \
        float d0 = unpackHalf2x16(h0.x).x; \
        float d1 = unpackHalf2x16(h1.x).x; \
        for (uint j = 0u; j < LANE_BLOCKS; j++) { \
            uint k = j & 3u; \
            uint q0 = j < 4u ? IQ4XS_SEL4(q0a, k) : IQ4XS_SEL4(q0b, k); \
            uint q1 = j < 4u ? IQ4XS_SEL4(q1a, k) : IQ4XS_SEL4(q1b, k); \
            uint l0, hi0, l1, hi1; \
            iq4_nl_words(q0, l0, hi0); \
            iq4_nl_words(q1, l1, hi1); \
            uint sb0 = (h0.y >> (4u * j)) & 0xfu; \
            uint sb1 = (h1.y >> (4u * j)) & 0xfu; \
            uint ls0 = sb0 | (((h0.x >> (16u + 2u * j)) & 3u) << 4u); \
            uint ls1 = sb1 | (((h1.x >> (16u + 2u * j)) & 3u) << 4u); \
            TC_MMA(b0 + j, uvec2(l0, hi0), uvec2(l1, hi1), \
                vec2(d0 * float(int(ls0) - 32), 0.0), \
                vec2(d1 * float(int(ls1) - 32), 0.0)); \
        } \
    }

// A Q8_0 block (17 u16s): an f16 scale, then 32 int8 values.

const uint SUPER_VALUES = 32;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 17;

// for the prompt matmul's raw tile rows: the block's 17 u16s in the 9 aligned words of WORDS around it, shifted by a u16
// where the block starts mid-word
#define UNPACK_BLOCK_WORDS(WORDS, base) \
    uint at = base / 2; \
    uint shift = (base & 1u) * 16u; \
    uint v[9]; \
    [[unroll]] for (uint i = 0; i < 9; i++) { \
        v[i] = WORDS[at + i]; \
    } \
    uint q[8]; \
    [[unroll]] for (uint i = 0; i < 8; i++) { \
        q[i] = shift == 0u ? (v[i] >> 16) | (v[i + 1] << 16) : v[i + 1]; \
    } \
    lo = uvec4(q[0], q[1], q[2], q[3]); \
    hi = uvec4(q[4], q[5], q[6], q[7]); \
    float d = unpackHalf2x16(v[0] >> shift).x; \
    return vec4(d, d, 0.0, 0.0);

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    lo = uvec4(word(base + 1), word(base + 3), word(base + 5), word(base + 7));
    hi = uvec4(word(base + 9), word(base + 11), word(base + 13), word(base + 15));
    float d = half_at(base);
    return vec4(d, d, 0.0, 0.0);
}

// the register-fed matvec's block loop (mul_mvq_tc_main.glsl): batch 4 blocks in scalar uvec4s (32-bit when 4-aligned)
const uint LANE_BLOCKS = 8;
#define Q80_SEL4(v, k) ((k) == 0u ? (v).x : ((k) == 1u ? (v).y : ((k) == 2u ? (v).z : (v).w)))
#define TC_ACCUM_RANGE \
    uint row0_b = pc.w_base + r0 * blocks * SUPER_U16; \
    uint row1_b = pc.w_base + r1 * blocks * SUPER_U16; \
    bool aligned4 = (pc.w_base & 1u) == 0u; \
    for (uint b = k_begin; b < k_end; b += 4u) { \
        uvec4 lo0v, hi0v, lo1v, hi1v; \
        vec4 d0v, d1v; \
        if (aligned4) { \
            uint a0 = (row0_b + b * SUPER_U16) / 2u; \
            uint a1 = (row1_b + b * SUPER_U16) / 2u; \
            lo0v = uvec4((w32[a0 + t] >> 16u) | (w32[a0 + t + 1u] << 16u), w32[a0 + 9u + t], \
                (w32[a0 + 17u + t] >> 16u) | (w32[a0 + 18u + t] << 16u), w32[a0 + 26u + t]); \
            hi0v = uvec4((w32[a0 + 4u + t] >> 16u) | (w32[a0 + 5u + t] << 16u), w32[a0 + 13u + t], \
                (w32[a0 + 21u + t] >> 16u) | (w32[a0 + 22u + t] << 16u), w32[a0 + 30u + t]); \
            lo1v = uvec4((w32[a1 + t] >> 16u) | (w32[a1 + t + 1u] << 16u), w32[a1 + 9u + t], \
                (w32[a1 + 17u + t] >> 16u) | (w32[a1 + 18u + t] << 16u), w32[a1 + 26u + t]); \
            hi1v = uvec4((w32[a1 + 4u + t] >> 16u) | (w32[a1 + 5u + t] << 16u), w32[a1 + 13u + t], \
                (w32[a1 + 21u + t] >> 16u) | (w32[a1 + 22u + t] << 16u), w32[a1 + 30u + t]); \
            d0v = vec4(unpackHalf2x16(w32[a0]).x, unpackHalf2x16(w32[a0 + 8u]).y, \
                unpackHalf2x16(w32[a0 + 17u]).x, unpackHalf2x16(w32[a0 + 25u]).y); \
            d1v = vec4(unpackHalf2x16(w32[a1]).x, unpackHalf2x16(w32[a1 + 8u]).y, \
                unpackHalf2x16(w32[a1 + 17u]).x, unpackHalf2x16(w32[a1 + 25u]).y); \
        } else { \
            uint u0 = row0_b + b * SUPER_U16; \
            uint u1 = row1_b + b * SUPER_U16; \
            lo0v = uvec4(word(u0 + 1u + 2u * t), word(u0 + 18u + 2u * t), \
                word(u0 + 35u + 2u * t), word(u0 + 52u + 2u * t)); \
            hi0v = uvec4(word(u0 + 9u + 2u * t), word(u0 + 26u + 2u * t), \
                word(u0 + 43u + 2u * t), word(u0 + 60u + 2u * t)); \
            lo1v = uvec4(word(u1 + 1u + 2u * t), word(u1 + 18u + 2u * t), \
                word(u1 + 35u + 2u * t), word(u1 + 52u + 2u * t)); \
            hi1v = uvec4(word(u1 + 9u + 2u * t), word(u1 + 26u + 2u * t), \
                word(u1 + 43u + 2u * t), word(u1 + 60u + 2u * t)); \
            d0v = vec4(half_at(u0), half_at(u0 + 17u), half_at(u0 + 34u), half_at(u0 + 51u)); \
            d1v = vec4(half_at(u1), half_at(u1 + 17u), half_at(u1 + 34u), half_at(u1 + 51u)); \
        } \
        for (uint k = 0u; k < 4u; k++) { \
            TC_MMA(b + k, uvec2(Q80_SEL4(lo0v, k), Q80_SEL4(hi0v, k)), \
                uvec2(Q80_SEL4(lo1v, k), Q80_SEL4(hi1v, k)), \
                vec2(Q80_SEL4(d0v, k), 0.0), vec2(Q80_SEL4(d1v, k), 0.0)); \
        } \
    }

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

// the register-fed matvec's block loop (mul_mvq_tc_main.glsl): batch 4 blocks in scalar uvec4s (32-bit when 4-aligned)
const uint LANE_BLOCKS = 8;
#define Q40_SEL4(v, k) ((k) == 0u ? (v).x : ((k) == 1u ? (v).y : ((k) == 2u ? (v).z : (v).w)))
#define TC_ACCUM_RANGE \
    uint row0_b = pc.w_base + r0 * blocks * SUPER_U16; \
    uint row1_b = pc.w_base + r1 * blocks * SUPER_U16; \
    bool aligned4 = (pc.w_base & 1u) == 0u; \
    for (uint b = k_begin; b < k_end; b += 4u) { \
        uvec4 q0v, q1v; \
        vec4 d0v, d1v; \
        if (aligned4) { \
            uint a0 = (row0_b + b * SUPER_U16) / 2u; \
            uint a1 = (row1_b + b * SUPER_U16) / 2u; \
            q0v = uvec4((w32[a0 + t] >> 16u) | (w32[a0 + t + 1u] << 16u), w32[a0 + 5u + t], \
                (w32[a0 + 9u + t] >> 16u) | (w32[a0 + 10u + t] << 16u), w32[a0 + 14u + t]); \
            q1v = uvec4((w32[a1 + t] >> 16u) | (w32[a1 + t + 1u] << 16u), w32[a1 + 5u + t], \
                (w32[a1 + 9u + t] >> 16u) | (w32[a1 + 10u + t] << 16u), w32[a1 + 14u + t]); \
            d0v = vec4(unpackHalf2x16(w32[a0]).x, unpackHalf2x16(w32[a0 + 4u]).y, \
                unpackHalf2x16(w32[a0 + 9u]).x, unpackHalf2x16(w32[a0 + 13u]).y); \
            d1v = vec4(unpackHalf2x16(w32[a1]).x, unpackHalf2x16(w32[a1 + 4u]).y, \
                unpackHalf2x16(w32[a1 + 9u]).x, unpackHalf2x16(w32[a1 + 13u]).y); \
        } else { \
            uint u0 = row0_b + b * SUPER_U16; \
            uint u1 = row1_b + b * SUPER_U16; \
            q0v = uvec4(word(u0 + 1u + 2u * t), word(u0 + 10u + 2u * t), \
                word(u0 + 19u + 2u * t), word(u0 + 28u + 2u * t)); \
            q1v = uvec4(word(u1 + 1u + 2u * t), word(u1 + 10u + 2u * t), \
                word(u1 + 19u + 2u * t), word(u1 + 28u + 2u * t)); \
            d0v = vec4(half_at(u0), half_at(u0 + 9u), half_at(u0 + 18u), half_at(u0 + 27u)); \
            d1v = vec4(half_at(u1), half_at(u1 + 9u), half_at(u1 + 18u), half_at(u1 + 27u)); \
        } \
        for (uint k = 0u; k < 4u; k++) { \
            uint q0 = Q40_SEL4(q0v, k); \
            uint q1 = Q40_SEL4(q1v, k); \
            float d0 = Q40_SEL4(d0v, k); \
            float d1 = Q40_SEL4(d1v, k); \
            TC_MMA(b + k, uvec2(q0 & 0x0f0f0f0fu, (q0 >> 4u) & 0x0f0f0f0fu), \
                uvec2(q1 & 0x0f0f0f0fu, (q1 >> 4u) & 0x0f0f0f0fu), \
                vec2(d0, -8.0 * d0), vec2(d1, -8.0 * d1)); \
        } \
    }

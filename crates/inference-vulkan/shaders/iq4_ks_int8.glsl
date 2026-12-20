// IQ4_KS as uploaded: 16-row groups (rows padded to a multiple), each the 16 rows' f32 scales d, then per 32-value
// block its 16 rows' scale bytes and their 16 nibble bytes each (IQ4_XS's order), so a warp's lanes on a block's rows
// read 16-byte runs side by side. A value is d ((s & 254) - 127) iq4k_values[(s & 1) * 16 + q], and iq4k_values'
// second half is its first plus 4.

#define TYPE_UNPACK
#define NO_OFFSET
#define SPLIT_HALVES 0
const uint IQ4_KS_GROUP = 16;
#define ROW_GROUP IQ4_KS_GROUP
// a block's u16s in a group: the rows' scale bytes, then their nibbles
const uint IQ4_KS_BLOCK_U16 = IQ4_KS_GROUP / 2 + IQ4_KS_GROUP * 8;
// the second table's shift, a byte a value (no value reaches a carry: the first half's largest is 113)
const uint IQ4K_SHIFT = 0x04040404u;

#include "iq4_nl_table.glsl"

#include "wide_words.glsl"

vec4 unpack(uint matrix, uint row, uint b, uint blocks, out uvec4 lo, out uvec4 hi) {
    uint group = matrix + (row / IQ4_KS_GROUP) * (2 * IQ4_KS_GROUP + blocks * IQ4_KS_BLOCK_U16);
    uint r = row % IQ4_KS_GROUP;
    uint at = group + 2 * IQ4_KS_GROUP + b * IQ4_KS_BLOCK_U16;
    uvec4 q = words4(at + IQ4_KS_GROUP / 2 + 8 * r);
    uint s = (uint(W16(at + r / 2)) >> (8 * (r % 2))) & 0xffu;
    uint shift = (s & 1u) * IQ4K_SHIFT;
    for (uint i = 0; i < 4; i++) {
        uint l, h;
        iq4_nl_words(q[i], l, h);
        lo[i] = l + shift;
        hi[i] = h + shift;
    }
    float d = uintBitsToFloat(word(group + 2 * r)) * float(int(s & 254u) - 127);
    return vec4(d, d, 0.0, 0.0);
}

// the register-fed matvec's block loop (mul_mvq_tc_main.glsl): row scales hoisted outside the loop, zero-array per block
const uint LANE_BLOCKS = 8;
#define TC_ACCUM_RANGE \
    uint group = pc.w_base + gl_WorkGroupID.x * (2u * IQ4_KS_GROUP + blocks * IQ4_KS_BLOCK_U16); \
    uint rr0 = r0 % IQ4_KS_GROUP; \
    uint rr1 = r1 % IQ4_KS_GROUP; \
    float d0 = uintBitsToFloat(w32a[group / 2u + rr0]); \
    float d1 = uintBitsToFloat(w32a[group / 2u + rr1]); \
    uint s0_w = rr0 / 4u, s0_sh = 8u * (rr0 & 3u); \
    uint s1_w = rr1 / 4u, s1_sh = 8u * (rr1 & 3u); \
    uint q0_off = (IQ4_KS_GROUP / 2u + 8u * rr0) / 2u + t; \
    uint q1_off = (IQ4_KS_GROUP / 2u + 8u * rr1) / 2u + t; \
    uint base_w = (group + 2u * IQ4_KS_GROUP) / 2u; \
    for (uint b = k_begin; b < k_end; b++) { \
        uint at_w = base_w + b * (IQ4_KS_BLOCK_U16 / 2u); \
        uint q0 = w32a[at_w + q0_off]; \
        uint q1 = w32a[at_w + q1_off]; \
        uint s0 = (w32a[at_w + s0_w] >> s0_sh) & 0xffu; \
        uint s1 = (w32a[at_w + s1_w] >> s1_sh) & 0xffu; \
        uint l0, h0, l1, h1; \
        iq4_nl_words(q0, l0, h0); \
        iq4_nl_words(q1, l1, h1); \
        uint sh0 = (s0 & 1u) * IQ4K_SHIFT; \
        uint sh1 = (s1 & 1u) * IQ4K_SHIFT; \
        TC_MMA(b, uvec2(l0 + sh0, h0 + sh0), uvec2(l1 + sh1, h1 + sh1), \
            vec2(d0 * float(int(s0 & 254u) - 127), 0.0), \
            vec2(d1 * float(int(s1 & 254u) - 127), 0.0)); \
    }

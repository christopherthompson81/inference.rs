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

// the register-fed matvec's loads (mul_mvq_tc_main.glsl): of row `row`'s blocks from b0, lane t's nibble word t (values
// 4t..4t + 3 low, 16 + 4t.. high) and the row's scale byte, then the row's d
const uint LANE_BLOCKS = 8;
const uint LANE_WORDS = 2 * LANE_BLOCKS + 1;
void lane_load(uint matrix, uint row, uint b0, uint blocks, uint t, out uint lw[LANE_WORDS]) {
    uint group = matrix + (row / IQ4_KS_GROUP) * (2 * IQ4_KS_GROUP + blocks * IQ4_KS_BLOCK_U16);
    uint r = row % IQ4_KS_GROUP;
    for (uint j = 0; j < LANE_BLOCKS; j++) {
        uint at = group + 2 * IQ4_KS_GROUP + (b0 + j) * IQ4_KS_BLOCK_U16;
        lw[j] = w32a[(at + IQ4_KS_GROUP / 2 + 8 * r) / 2 + t];
        lw[LANE_BLOCKS + j] = (w32a[at / 2 + r / 4] >> (8 * (r % 4))) & 0xffu;
    }
    lw[2 * LANE_BLOCKS] = w32a[group / 2 + r];
}

vec2 lane_sub(uint lw[LANE_WORDS], uint sub, uint t, out uvec2 words) {
    uint s = lw[LANE_BLOCKS + sub];
    uint l, h;
    iq4_nl_words(lw[sub], l, h);
    uint shift = (s & 1u) * IQ4K_SHIFT;
    words = uvec2(l + shift, h + shift);
    return vec2(uintBitsToFloat(lw[2 * LANE_BLOCKS]) * float(int(s & 254u) - 127), 0.0);
}

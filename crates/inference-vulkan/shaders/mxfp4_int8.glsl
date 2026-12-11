// An MXFP4 block as uploaded (9 u16s, 32 values): the E8M0 scale byte and a zero byte, then the file's 16 bytes, value
// j in byte j % 16's low (j < 16) or high half, each an index into kvalues_fp4 (twice E2M1); a value is
// 2^(e - 128) kvalues_fp4[q].

const uint SUPER_VALUES = 32;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 9;

#include "fp4_table.glsl"

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uvec4 q = uvec4(word(base + 1), word(base + 3), word(base + 5), word(base + 7));
    for (uint i = 0; i < 4; i++) {
        uint l, h;
        fp4_words(q[i], l, h);
        lo[i] = l;
        hi[i] = h;
    }
    float d = ldexp(1.0, int(uint(W16(base)) & 0xffu) - 128);
    return vec4(d, d, 0.0, 0.0);
}

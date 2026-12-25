// A PTQ1_0 block (14 u16s, 128 values; ggml's dequantize_row_ptq1_0): 24 bytes of five base-3 digits, 2 bytes of four,
// then an f16 d; a value is d (digit - 1). Values 0..79 are digits 0..4 of bytes 0..15, 80..119 of bytes 16..23, and
// 120..127 digits 0..3 of bytes 24 and 25.
#include "less_one.glsl"
#include "trits.glsl"
#include "wide_words.glsl"

const uint SUPER_VALUES = 128;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 14;

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uvec4 a, b, pa, pb;
    if (sub < 2u) {
        a = b = words4(base);
        pa = uvec4(trit_pow3(2u * sub));
        pb = 3u * pa;
    } else {
        uvec4 run = uvec2(word(base + 8), word(base + 10)).xyxy;
        if (sub == 2u) {
            a = words4(base);
            pa = uvec4(81);
            b = run;
            pb = uvec4(1, 1, 3, 3);
        } else {
            a = run;
            pa = uvec4(9, 9, 27, 27);
            uint h = word(base + 12) & 0xffffu;
            // bytes 24 and 25, then 3 times each
            uint tail = h | (((h & 0x00ffu) * 3u) & 0x00ffu) << 16 | (((h >> 8) * 3u) & 0x00ffu) << 24;
            b = uvec4(run.xy, tail, tail);
            pb = uvec4(81, 81, 1, 9);
        }
    }
    lo = less_one(trit_digits(a, pa));
    hi = less_one(trit_digits(b, pb));
    float d = half_at(base + 13);
    return vec4(d, d, 0.0, 0.0);
}

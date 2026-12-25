// A TQ1_0 block (27 u16s, 256 values; ggml's dequantize_row_trit_0): 48 bytes of five base-3 digits, 4 bytes of four,
// then an f16 d; a value is d (digit - 1). Values 0..159 are digits 0..4 of bytes 0..31, 160..239 of bytes 32..47, and
// 240..255 digits 0..3 of bytes 48..51.
#include "less_one.glsl"
#include "trits.glsl"
#include "wide_words.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 27;

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uvec4 a, b, pa, pb;
    if (sub < 5u) {
        a = words4(base);
        b = words4(base + 8);
        pa = pb = uvec4(trit_pow3(sub));
    } else {
        a = b = words4(base + 16);
        pa = uvec4(trit_pow3(2u * (sub - 5u)));
        pb = 3u * pa;
        if (sub == 7u) {
            b = uvec4(word(base + 24));
            pb = uvec4(1, 3, 9, 27);
        }
    }
    lo = less_one(trit_digits(a, pa));
    hi = less_one(trit_digits(b, pb));
    float d = half_at(base + 26);
    return vec4(d, d, 0.0, 0.0);
}

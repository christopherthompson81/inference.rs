// A TQ1_0 block (27 u16s, 256 values; ggml's dequantize_row_tq1_0): 48 bytes of five base-3 digits, 4 bytes of four,
// then an f16 d; a value is d (digit - 1). Digit n of byte b is ((b 3^n) mod 256) 3 / 256. Values 0..159 are digits
// 0..4 of bytes 0..31, 160..239 of bytes 32..47, and 240..255 digits 0..3 of bytes 48..51.
#include "less_one.glsl"
#include "wide_words.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 27;

// 3^n for n of 0..4
uint tq1_pow3(uint n) {
    return n < 4u ? (0x1b090301u >> (8u * n)) & 0xffu : 81u;
}

// 3 times each 16-bit lane's low byte, over 256
uvec4 tq1_lanes(uvec4 v) {
    return (((v & 0x00ff00ffu) * 3u) >> 8) & 0x00030003u;
}

// a digit of each byte of `w`: each word's of 3^n in `p`
uvec4 tq1_digits(uvec4 w, uvec4 p) {
    return tq1_lanes((w & 0x00ff00ffu) * p) | (tq1_lanes(((w >> 8) & 0x00ff00ffu) * p) << 8);
}

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uvec4 a, b, pa, pb;
    if (sub < 5u) {
        a = words4(base);
        b = words4(base + 8);
        pa = pb = uvec4(tq1_pow3(sub));
    } else {
        a = b = words4(base + 16);
        pa = uvec4(tq1_pow3(2u * (sub - 5u)));
        pb = 3u * pa;
        if (sub == 7u) {
            b = uvec4(word(base + 24));
            pb = uvec4(1, 3, 9, 27);
        }
    }
    lo = less_one(tq1_digits(a, pa));
    hi = less_one(tq1_digits(b, pb));
    float d = half_at(base + 26);
    return vec4(d, d, 0.0, 0.0);
}

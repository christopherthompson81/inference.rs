// An NVFP4 block (18 u16s, 64 values, llama.cpp's): four UE4M3 scale bytes, one a 16-value sub-block, then the
// sub-blocks' 8 bytes each, value j of a sub-block in byte j % 8's low (j < 8) or high half, an index into
// kvalues_fp4 (twice E2M1); a value is ue4m3(d) / 2 kvalues_fp4[q]. A 32-value block is two sub-blocks (SPLIT_HALVES).

const uint SUPER_VALUES = 64;
#define SPLIT_HALVES 1
const uint SUPER_U16 = 18;

#include "fp4_table.glsl"

// ggml_ue4m3_to_fp32: the sign bit ignored, 0x7f (NaN) read as 0, halved for kvalues_fp4's doubling
float ue4m3_half(uint x) {
    if (x == 0u || x == 0x7fu) {
        return 0.0;
    }
    uint e = (x >> 3) & 0xfu, m = x & 7u;
    float raw = e == 0u ? ldexp(float(m), -9) : ldexp(1.0 + float(m) / 8.0, int(e) - 7);
    return 0.5 * raw;
}

// sub-block s's 16 values as four int8 words: the low nibbles of its bytes 0..7, then their high nibbles
uvec4 sub_block(uint base, uint s) {
    uint l0, h0, l1, h1;
    fp4_words(word(base + 2 + 4 * s), l0, h0);
    fp4_words(word(base + 4 + 4 * s), l1, h1);
    return uvec4(l0, l1, h0, h1);
}

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    lo = sub_block(base, 2 * sub);
    hi = sub_block(base, 2 * sub + 1);
    uint d = word(base) >> (16 * sub);
    return vec4(ue4m3_half(d & 0xffu), ue4m3_half((d >> 8) & 0xffu), 0.0, 0.0);
}

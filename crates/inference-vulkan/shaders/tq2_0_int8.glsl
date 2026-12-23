// A TQ2_0 block (33 u16s, 256 values; ggml's dequantize_row_tq2_0): 64 bytes of 2-bit codes, then an f16 d; a value is
// d (code - 1). Sub-block s (32 values) of half n = s / 4 takes bits 2 (s % 4) of bytes 32n..32n + 31.
#include "less_one.glsl"
#include "wide_words.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 33;

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint at = base + 16 * (sub / 4), shift = 2 * (sub % 4);
    lo = less_one((words4(at) >> shift) & 0x03030303u);
    hi = less_one((words4(at + 8) >> shift) & 0x03030303u);
    float d = half_at(base + 32);
    return vec4(d, d, 0.0, 0.0);
}

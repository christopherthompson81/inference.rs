// A Q8_K block (146 u16s, 256 values): an f32 scale, 256 int8 values, then 16 i16 sums of 16 (unused here).

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 146;

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint at = base + 2 + 16 * sub;
    lo = uvec4(word(at), word(at + 2), word(at + 4), word(at + 6));
    hi = uvec4(word(at + 8), word(at + 10), word(at + 12), word(at + 14));
    float d = uintBitsToFloat(word(base));
    return vec4(d, d, 0.0, 0.0);
}

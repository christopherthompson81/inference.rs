// A Q8_0 block (17 u16s): an f16 scale, then 32 int8 values.

const uint SUPER_VALUES = 32;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 17;

// for the prompt matmul's raw tile rows: the block's 17 u16s in the 9 aligned words of WORDS around it, shifted by a u16
// where the block starts mid-word
#define UNPACK_BLOCK_WORDS(WORDS, base) \
    uint at = base / 2; \
    uint shift = (base & 1u) * 16u; \
    uint v[9]; \
    [[unroll]] for (uint i = 0; i < 9; i++) { \
        v[i] = WORDS[at + i]; \
    } \
    uint q[8]; \
    [[unroll]] for (uint i = 0; i < 8; i++) { \
        q[i] = shift == 0u ? (v[i] >> 16) | (v[i + 1] << 16) : v[i + 1]; \
    } \
    lo = uvec4(q[0], q[1], q[2], q[3]); \
    hi = uvec4(q[4], q[5], q[6], q[7]); \
    float d = unpackHalf2x16(v[0] >> shift).x; \
    return vec4(d, d, 0.0, 0.0);

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    lo = uvec4(word(base + 1), word(base + 3), word(base + 5), word(base + 7));
    hi = uvec4(word(base + 9), word(base + 11), word(base + 13), word(base + 15));
    float d = half_at(base);
    return vec4(d, d, 0.0, 0.0);
}

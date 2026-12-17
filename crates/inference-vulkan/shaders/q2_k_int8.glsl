// A Q2_K block (42 u16s, 256 values; ggml's dequantize_row_q2_K): 16 bytes of scales (low nibble) and mins (high
// nibble), one a 16 values, 64 bytes of 2-bit values, then f16 d and dmin. Sub-block s (32 values) of half n = s / 4,
// part j = s % 4 takes bits 2j of bytes 32n..32n + 31; a value is d sc q - dmin m, its halves' scale bytes 2s and
// 2s + 1.

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 1
const uint SUPER_U16 = 42;

uint q2_byte(uint base, uint i) {
    return (uint(W16(base + i / 2)) >> (8 * (i % 2))) & 0xffu;
}

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint n = sub / 4, j = sub % 4;
    uint at = base + 8 + 16 * n;
    uvec4 a = uvec4(word(at), word(at + 2), word(at + 4), word(at + 6));
    uvec4 b = uvec4(word(at + 8), word(at + 10), word(at + 12), word(at + 14));
    lo = (a >> (2 * j)) & 0x03030303u;
    hi = (b >> (2 * j)) & 0x03030303u;
    float d = half_at(base + 40), dmin = half_at(base + 41);
    uint sc_lo = q2_byte(base, 2 * sub), sc_hi = q2_byte(base, 2 * sub + 1);
    return vec4(d * float(sc_lo & 0xfu), d * float(sc_hi & 0xfu), -dmin * float(sc_lo >> 4), -dmin * float(sc_hi >> 4));
}

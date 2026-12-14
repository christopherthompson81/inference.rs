// E4M3 (FP8, 1-4-3, no infinities) to float: a byte moved to the high half of an f16 with its exponent and mantissa
// shifted down one bit is the same value over 256 (f16's exponent bias is 8 more), subnormals included, so two
// shifts, a mask and one unpack decode a pair. CUDA's W8A16 GEMV decodes the same way.

const float E4M3_HALF_SCALE = 256.0;

// the four values of a word's bytes, lowest byte first
vec4 e4m3x4(uint u) {
    uint lo = ((u & 0xffu) << 8) | ((u & 0xff00u) << 16);
    uint hi = ((u & 0xff0000u) >> 8) | (u & 0xff000000u);
    lo = (lo & 0x80008000u) | ((lo >> 1) & 0x3f803f80u);
    hi = (hi & 0x80008000u) | ((hi >> 1) & 0x3f803f80u);
    return vec4(unpackHalf2x16(lo), unpackHalf2x16(hi)) * E4M3_HALF_SCALE;
}

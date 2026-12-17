// A Q6_K block (105 u16s, 256 values): 128 bytes of low nibbles, 64 bytes of high bit pairs, 16 int8 scales (one per
// 16 values), then an f16 d. Sub-block s of half n = s / 4, part p = s % 4 takes its low 4 bits from bytes
// 64n + 32 (p % 2)..+31 (high nibbles when p >= 2) and its top 2 from bits 2p of bytes 128 + 32n..+31; a value is
// d sc (q - 32).

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 1
const uint SUPER_U16 = 105;

int scale_at(uint base, uint i) {
    return int(((uint(W16(base + 96 + i / 2)) >> (8 * (i % 2))) & 0xffu) << 24) >> 24;
}

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uint n = sub / 4, p = sub % 4;
    uint at = base + 32 * n + 16 * (p % 2);
    uint shift = 4 * (p / 2);
    uint qh_at = base + 64 + 16 * n;
    uvec4 a = uvec4(word(at), word(at + 2), word(at + 4), word(at + 6));
    uvec4 b = uvec4(word(at + 8), word(at + 10), word(at + 12), word(at + 14));
    uvec4 ha = uvec4(word(qh_at), word(qh_at + 2), word(qh_at + 4), word(qh_at + 6));
    uvec4 hb = uvec4(word(qh_at + 8), word(qh_at + 10), word(qh_at + 12), word(qh_at + 14));
    lo = ((a >> shift) & 0x0f0f0f0fu) | (((ha >> (2 * p)) & 0x03030303u) << 4);
    hi = ((b >> shift) & 0x0f0f0f0fu) | (((hb >> (2 * p)) & 0x03030303u) << 4);
    float d = half_at(base + 104);
    uint si = 8 * n + 2 * p;
    float s_lo = d * float(scale_at(base, si)), s_hi = d * float(scale_at(base, si + 1));
    return vec4(s_lo, s_hi, -32.0 * s_lo, -32.0 * s_hi);
}

// the register-fed matvec's loads (mul_mvq_tc_main.glsl): lane t's words of row `row`'s superblock from block b0, its
// low-nibble words t and 4 + t per (half, part parity), high-pair words t and 4 + t per half, the 16 scales, then d
#define LANE_SPLIT
const uint LANE_BLOCKS = 8;
const uint LANE_WORDS = 17;
void lane_load(uint matrix, uint row, uint b0, uint blocks, uint t, out uint lw[LANE_WORDS]) {
    uint base = matrix + (row * (blocks / LANE_BLOCKS) + b0 / LANE_BLOCKS) * SUPER_U16;
    for (uint n = 0; n < 2; n++) {
        for (uint h = 0; h < 2; h++) {
            lw[4 * n + 2 * h] = word(base + 32 * n + 16 * h + 2 * t);
            lw[4 * n + 2 * h + 1] = word(base + 32 * n + 16 * h + 8 + 2 * t);
        }
        lw[8 + 2 * n] = word(base + 64 + 16 * n + 2 * t);
        lw[9 + 2 * n] = word(base + 64 + 16 * n + 8 + 2 * t);
    }
    for (uint i = 0; i < 4; i++) {
        lw[12 + i] = word(base + 96 + 2 * i);
    }
    lw[16] = uint(W16(base + 104));
}

// sub-block `sub`'s words as signed q - 32 (6-bit offset binary flipped to two's complement and sign-extended) and
// its halves' scales
vec2 lane_sub(uint lw[LANE_WORDS], uint sub, uint t, out uvec2 words) {
    uint n = sub / 4, p = sub % 4;
    uint shift = 4 * (p / 2);
    uvec2 q = (uvec2(lw[4 * n + 2 * (p % 2)], lw[4 * n + 2 * (p % 2) + 1]) >> shift) & 0x0f0f0f0fu;
    q |= ((uvec2(lw[8 + 2 * n], lw[9 + 2 * n]) >> (2 * p)) & 0x03030303u) << 4;
    q ^= 0x20202020u;
    uvec2 sign = q & 0x20202020u;
    words = q | (sign << 1) | (sign << 2);
    uint si = 8 * n + 2 * p;
    float d = unpackHalf2x16(lw[16]).x;
    float s_lo = d * float(bitfieldExtract(int(lw[12 + si / 4]), int(8 * (si % 4)), 8));
    float s_hi = d * float(bitfieldExtract(int(lw[12 + (si + 1) / 4]), int(8 * ((si + 1) % 4)), 8));
    return vec2(s_lo, s_hi);
}

// A Q3_K superblock (55 u16s): 32 bytes of high bits (hmask), 64 of low bit pairs, 12 of 6-bit scales, an f16 d.
// Value i, with n = i / 128, j = (i % 128) / 32, l = i % 32 and s = 4 n + j: pair j of byte 32 n + l, plus bit s of
// hmask byte l times 4, less 4, times d (scale 2 s + l / 16 - 32).
const uint BLOCK_U16 = 55;

struct BlockW {
    uint16_t hmask[16];
    uint16_t qs[32];
    uint16_t scales[6];
    float16_t d;
};

layout(buffer_reference, std430, buffer_reference_align = 2) buffer DecodeW {
    BlockW block;
};

uint scale_byte(const in DecodeW bl, uint i) {
    return (uint(bl.block.scales[i >> 1]) >> (8 * (i & 1))) & 0xFF;
}

// scale k of 16: its low four bits from bytes 0..7 (low nibble, then high), its top two from bytes 8..11
float scale_at(const in DecodeW bl, uint k) {
    uint low = k < 8 ? scale_byte(bl, k) & 0xF : scale_byte(bl, k - 8) >> 4;
    uint high = (scale_byte(bl, 8 + (k & 3)) >> (2 * (k >> 2))) & 3;
    return float(bl.block.d) * float(int(low | (high << 4)) - 32);
}

float16_t decode_w(const in DecodeW bl, const in uint block_coords[2], const in uint coord_in_block[2]) {
    uint idx = coord_in_block[1];
    uint n = idx >> 7, j = (idx & 127) >> 5, l = idx & 31, s = 4 * n + j;
    uint qb = 32 * n + l;
    uint lo = (uint(bl.block.qs[qb >> 1]) >> (8 * (qb & 1) + 2 * j)) & 3;
    uint hi = (uint(bl.block.hmask[l >> 1]) >> (8 * (l & 1) + s)) & 1;
    return float16_t(scale_at(bl, 2 * s + (l >> 4)) * float(int(lo | (hi << 2)) - 4));
}

// four values from coord_in_block[1] (a multiple of 4) on
f16vec4 decode_w_v(const in DecodeW bl, const in uint block_coords[2], const in uint coord_in_block[2]) {
    uint idx = coord_in_block[1];
    uint n = idx >> 7, j = (idx & 127) >> 5, l = idx & 31, s = 4 * n + j;
    uint i = (32 * n + l) >> 1;
    uint lo = ((uint(bl.block.qs[i]) | (uint(bl.block.qs[i + 1]) << 16)) >> (2 * j)) & 0x03030303u;
    uint h = l >> 1;
    uint hi = ((uint(bl.block.hmask[h]) | (uint(bl.block.hmask[h + 1]) << 16)) >> s) & 0x01010101u;
    return f16vec4((vec4(unpack8(lo | (hi << 2))) - 4.0) * scale_at(bl, 2 * s + (l >> 4)));
}

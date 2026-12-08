// A Q5_K superblock (88 u16s): Q4_K's f16 d, dmin and scales, then 32 bytes of high bits (value i's in bit i / 32 of
// byte i % 32), then Q4_K's 128 bytes of low halves.
const uint BLOCK_U16 = 88;

struct BlockW {
    float16_t d;
    float16_t dmin;
    uint16_t scales[6];
    uint16_t qh[16];
    uint16_t qs[64];
};

layout(buffer_reference, std430, buffer_reference_align = 2) buffer DecodeW {
    BlockW block;
};

uint byte_at(const in DecodeW bl, uint i) {
    return (uint(bl.block.scales[i >> 1]) >> (8 * (i & 1))) & 0xFF;
}

vec2 scale_min(const in DecodeW bl, uint is) {
    uint sc, m;
    if (is < 4) {
        sc = byte_at(bl, is) & 63;
        m = byte_at(bl, is + 4) & 63;
    } else {
        uint hi = byte_at(bl, is + 4);
        sc = (hi & 0xF) | ((byte_at(bl, is - 4) >> 6) << 4);
        m = (hi >> 4) | ((byte_at(bl, is) >> 6) << 4);
    }
    return vec2(float(bl.block.d) * float(sc), float(bl.block.dmin) * float(m));
}

float16_t decode_w(const in DecodeW bl, const in uint block_coords[2], const in uint coord_in_block[2]) {
    uint idx = coord_in_block[1];
    uint is = idx >> 5;
    vec2 sm = scale_min(bl, is);
    uint byte = 32 * (idx >> 6) + (idx & 31);
    uint q = (uint(bl.block.qs[byte >> 1]) >> (8 * (byte & 1) + ((idx & 32) >> 3))) & 0xF;
    uint l = idx & 31;
    q |= ((uint(bl.block.qh[l >> 1]) >> (8 * (l & 1) + is)) & 1) << 4;
    return float16_t(sm.x * float(q) - sm.y);
}

// four values from coord_in_block[1] (a multiple of 4) on
f16vec4 decode_w_v(const in DecodeW bl, const in uint block_coords[2], const in uint coord_in_block[2]) {
    uint idx = coord_in_block[1];
    uint is = idx >> 5;
    vec2 sm = scale_min(bl, is);
    uint i = (32 * (idx >> 6) + (idx & 31)) >> 1;
    uint q = ((uint(bl.block.qs[i]) | (uint(bl.block.qs[i + 1]) << 16)) >> ((idx & 32) >> 3)) & 0x0F0F0F0Fu;
    uint h = (idx & 31) >> 1;
    uint qh = ((uint(bl.block.qh[h]) | (uint(bl.block.qh[h + 1]) << 16)) >> is) & 0x01010101u;
    return f16vec4(vec4(unpack8(q | (qh << 4))) * sm.x - sm.y);
}

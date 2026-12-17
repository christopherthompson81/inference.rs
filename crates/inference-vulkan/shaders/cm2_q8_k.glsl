// A Q8_K superblock (146 u16s): an f32 scale, 256 int8 values, then 16 i16 sums of 16 (unused here).
const uint BLOCK_U16 = 146;

struct BlockW {
    uint16_t d[2];
    uint16_t qs[128];
    uint16_t bsums[16];
};

layout(buffer_reference, std430, buffer_reference_align = 2) buffer DecodeW {
    BlockW block;
};

float scale_of(const in DecodeW bl) {
    return uintBitsToFloat(uint(bl.block.d[0]) | (uint(bl.block.d[1]) << 16));
}

float16_t decode_w(const in DecodeW bl, const in uint block_coords[2], const in uint coord_in_block[2]) {
    uint idx = coord_in_block[1];
    int q = int(uint(bl.block.qs[idx >> 1]) << (24 - 8 * (idx & 1))) >> 24;
    return float16_t(float(q) * scale_of(bl));
}

// four values from coord_in_block[1] (a multiple of 4) on
f16vec4 decode_w_v(const in DecodeW bl, const in uint block_coords[2], const in uint coord_in_block[2]) {
    uint i = coord_in_block[1] >> 1;
    uint q = uint(bl.block.qs[i]) | (uint(bl.block.qs[i + 1]) << 16);
    return f16vec4(vec4(unpack8(int(q))) * scale_of(bl));
}

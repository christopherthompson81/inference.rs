// A Q4_K superblock (72 u16s): f16 d and dmin, 12 bytes of 6-bit scales and mins, then 128 bytes; value i is
// sub-block i / 32's scale times byte 32 (i / 64) + i % 32's low (i % 64 < 32) or high half, less its min.
const uint BLOCK_U16 = 72;

struct BlockW {
    float16_t d;
    float16_t dmin;
    uint16_t scales[6];
    uint16_t qs[64];
};

layout(buffer_reference, std430, buffer_reference_align = 2) buffer DecodeW {
    BlockW block;
};

#include "cm2_k4_scales.glsl"

float16_t decode_w(const in DecodeW bl, const in uint block_coords[2], const in uint coord_in_block[2]) {
    uint idx = coord_in_block[1];
    vec2 sm = scale_min_at(block_coords, idx >> 5);
    uint byte = 32 * (idx >> 6) + (idx & 31);
    uint q = (uint(bl.block.qs[byte >> 1]) >> (8 * (byte & 1) + ((idx & 32) >> 3))) & 0xF;
    return float16_t(sm.x * float(q) - sm.y);
}

// four values from coord_in_block[1] (a multiple of 4) on
f16vec4 decode_w_v(const in DecodeW bl, const in uint block_coords[2], const in uint coord_in_block[2]) {
    uint idx = coord_in_block[1];
    vec2 sm = scale_min_at(block_coords, idx >> 5);
    uint i = (32 * (idx >> 6) + (idx & 31)) >> 1;
    uint q = (uint(bl.block.qs[i]) | (uint(bl.block.qs[i + 1]) << 16)) >> ((idx & 32) >> 3);
    return f16vec4(vec4(unpack8(q & 0x0F0F0F0Fu)) * sm.x - sm.y);
}

// A Q6_K superblock (105 u16s): 128 bytes of low halves, 64 of high pairs, 16 int8 scales, an f16 d. Value i, with
// n = i / 128, g = (i % 128) / 32 and l = i % 32: byte 64 n + l + 32 (g & 1)'s low (g < 2) or high half, plus pair g
// of byte 32 n + l of the high bits, less 32, times scale 8 n + l / 16 + 2 g.
const uint BLOCK_U16 = 105;

struct BlockW {
    uint16_t ql[64];
    uint16_t qh[32];
    uint16_t scales[8];
    float16_t d;
};

layout(buffer_reference, std430, buffer_reference_align = 2) buffer DecodeW {
    BlockW block;
};

#define TILE_SCALES_FN load_tile_scales
const uint SC_STRIDE = BM + 2;
// the tile rows' sixteen scales of the superblock the K loop is in, d times each
shared float tile_s[16 * SC_STRIDE];

void load_tile_scales(uint kb) {
    uint row = gl_LocalInvocationID.x;
    uint at = w_at + ((n0 + row) * (pc.cols / QK) + kb) * BLOCK_U16;
    if (at + BLOCK_U16 > w.length()) {
        [[unroll]] for (uint s = 0; s < 16; s++) {
            tile_s[s * SC_STRIDE + row] = 0.0;
        }
        return;
    }
    float d = float(uint16BitsToFloat16(w[at + 104]));
    [[unroll]] for (uint s = 0; s < 16; s++) {
        int sc = int(uint(w[at + 96 + (s >> 1)]) << (24 - 8 * (s & 1))) >> 24;
        tile_s[s * SC_STRIDE + row] = d * float(sc);
    }
}

float scale_at(const in uint block_coords[2], uint idx) {
    uint s = 8 * (idx >> 7) + ((idx & 31) >> 4) + 2 * ((idx & 127) >> 5);
    return tile_s[s * SC_STRIDE + block_coords[0] % BM];
}

float16_t decode_w(const in DecodeW bl, const in uint block_coords[2], const in uint coord_in_block[2]) {
    uint idx = coord_in_block[1];
    uint n = idx >> 7, g = (idx & 127) >> 5, l = idx & 31;
    uint lo_byte = 64 * n + l + 32 * (g & 1);
    uint lo = (uint(bl.block.ql[lo_byte >> 1]) >> (8 * (lo_byte & 1) + 4 * (g >> 1))) & 0xF;
    uint hi_byte = 32 * n + l;
    uint hi = (uint(bl.block.qh[hi_byte >> 1]) >> (8 * (hi_byte & 1) + 2 * g)) & 3;
    return float16_t(scale_at(block_coords, idx) * float(int(lo | (hi << 4)) - 32));
}

// four values from coord_in_block[1] (a multiple of 4) on
f16vec4 decode_w_v(const in DecodeW bl, const in uint block_coords[2], const in uint coord_in_block[2]) {
    uint idx = coord_in_block[1];
    uint n = idx >> 7, g = (idx & 127) >> 5, l = idx & 31;
    uint i = (64 * n + l + 32 * (g & 1)) >> 1;
    uint lo = ((uint(bl.block.ql[i]) | (uint(bl.block.ql[i + 1]) << 16)) >> (4 * (g >> 1))) & 0x0F0F0F0Fu;
    uint h = (32 * n + l) >> 1;
    uint hi = ((uint(bl.block.qh[h]) | (uint(bl.block.qh[h + 1]) << 16)) >> (2 * g)) & 0x03030303u;
    return f16vec4((vec4(unpack8(lo | (hi << 4))) - 32.0) * scale_at(block_coords, idx));
}

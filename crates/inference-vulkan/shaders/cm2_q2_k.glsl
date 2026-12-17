// A Q2_K superblock (42 u16s): 16 bytes of scales (low nibble) and mins (high nibble), one a 16 values, 64 bytes of
// 2-bit values, then f16 d and dmin. Value i, with n = i / 128, j = (i % 128) / 32 and l = i % 32: pair j of byte
// 32 n + l, times d (scale 8 n + 2 j + l / 16), less dmin (its min).
const uint BLOCK_U16 = 42;

struct BlockW {
    uint16_t scales[8];
    uint16_t qs[32];
    float16_t d;
    float16_t dmin;
};

layout(buffer_reference, std430, buffer_reference_align = 2) buffer DecodeW {
    BlockW block;
};

#define TILE_SCALES_FN load_tile_scales
const uint SC_STRIDE = BM + 2;
// the tile rows' sixteen scales (d sc) and mins (dmin m) of the superblock the K loop is in
shared float tile_s[16 * SC_STRIDE];
shared float tile_m[16 * SC_STRIDE];

void load_tile_scales(uint kb) {
    uint row = gl_LocalInvocationID.x;
    uint at = w_at + ((n0 + row) * (pc.cols / QK) + kb) * BLOCK_U16;
    if (at + BLOCK_U16 > w.length()) {
        [[unroll]] for (uint k = 0; k < 16; k++) {
            tile_s[k * SC_STRIDE + row] = 0.0;
            tile_m[k * SC_STRIDE + row] = 0.0;
        }
        return;
    }
    float d = float(uint16BitsToFloat16(w[at + 40]));
    float dmin = float(uint16BitsToFloat16(w[at + 41]));
    [[unroll]] for (uint k = 0; k < 16; k++) {
        uint sc = (uint(w[at + (k >> 1)]) >> (8 * (k & 1))) & 0xFF;
        tile_s[k * SC_STRIDE + row] = d * float(sc & 0xF);
        tile_m[k * SC_STRIDE + row] = dmin * float(sc >> 4);
    }
}

uint sub16(uint idx) {
    return 8 * (idx >> 7) + 2 * ((idx & 127) >> 5) + ((idx & 31) >> 4);
}

float16_t decode_w(const in DecodeW bl, const in uint block_coords[2], const in uint coord_in_block[2]) {
    uint idx = coord_in_block[1];
    uint n = idx >> 7, j = (idx & 127) >> 5, l = idx & 31;
    uint qb = 32 * n + l;
    uint q = (uint(bl.block.qs[qb >> 1]) >> (8 * (qb & 1) + 2 * j)) & 3;
    uint at = sub16(idx) * SC_STRIDE + block_coords[0] % BM;
    return float16_t(tile_s[at] * float(q) - tile_m[at]);
}

// four values from coord_in_block[1] (a multiple of 4) on
f16vec4 decode_w_v(const in DecodeW bl, const in uint block_coords[2], const in uint coord_in_block[2]) {
    uint idx = coord_in_block[1];
    uint n = idx >> 7, j = (idx & 127) >> 5, l = idx & 31;
    uint i = (32 * n + l) >> 1;
    uint q = ((uint(bl.block.qs[i]) | (uint(bl.block.qs[i + 1]) << 16)) >> (2 * j)) & 0x03030303u;
    uint at = sub16(idx) * SC_STRIDE + block_coords[0] % BM;
    return f16vec4(vec4(unpack8(q)) * tile_s[at] - tile_m[at]);
}

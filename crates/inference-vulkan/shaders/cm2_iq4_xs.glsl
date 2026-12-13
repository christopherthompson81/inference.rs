// An IQ4_XS superblock (68 u16s): an f16 d, 16 bits of scale highs (2 a sub-block), 4 bytes of scale lows (a nibble
// a sub-block), then 128 bytes; value i is d (scale - 32) times the IQ4_NL value of byte 16 (i / 32) + i % 16's low
// (i % 32 < 16) or high half.
const uint BLOCK_U16 = 68;

struct BlockW {
    float16_t d;
    uint16_t scales_h;
    uint16_t scales_l[2];
    uint16_t qs[64];
};

layout(buffer_reference, std430, buffer_reference_align = 2) buffer DecodeW {
    BlockW block;
};

const float IQ4NL[16] = float[16](-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0,
    53.0, 69.0, 89.0, 113.0);
// the table in shared memory, filled with the tile's (or its K split's) first scales (llama.cpp's kvalues_iq4nl shmem)
shared float iq4nl_s[16];

float iq4nl(uint q) {
    return iq4nl_s[q];
}

#define TILE_SCALES_FN load_tile_scales
const uint SC_STRIDE = BM + 2;
// the tile rows' eight sub-block scales of the superblock the K loop is in, d (scale - 32) each
shared float tile_s[8 * SC_STRIDE];

void load_tile_scales(uint kb) {
    uint row = gl_LocalInvocationID.x;
    if (kb == k_begin / QK && row < 16) {
        iq4nl_s[row] = IQ4NL[row];
    }
    uint at = w_at + ((n0 + row) * (pc.cols / QK) + kb) * BLOCK_U16;
    if (at + 4 > w.length()) {
        [[unroll]] for (uint ib = 0; ib < 8; ib++) {
            tile_s[ib * SC_STRIDE + row] = 0.0;
        }
        return;
    }
    float d = float(uint16BitsToFloat16(w[at]));
    uint hi = uint(w[at + 1]);
    uint lo = uint(w[at + 2]) | (uint(w[at + 3]) << 16);
    [[unroll]] for (uint ib = 0; ib < 8; ib++) {
        uint ls = ((lo >> (4 * ib)) & 0xF) | (((hi >> (2 * ib)) & 3) << 4);
        tile_s[ib * SC_STRIDE + row] = d * float(int(ls) - 32);
    }
}

float scale_at(const in uint block_coords[2], uint ib) {
    return tile_s[ib * SC_STRIDE + block_coords[0] % BM];
}

float16_t decode_w(const in DecodeW bl, const in uint block_coords[2], const in uint coord_in_block[2]) {
    uint idx = coord_in_block[1];
    uint byte = 16 * (idx >> 5) + (idx & 15);
    uint q = (uint(bl.block.qs[byte >> 1]) >> (8 * (byte & 1) + ((idx & 16) >> 2))) & 0xF;
    return float16_t(scale_at(block_coords, idx >> 5) * iq4nl(q));
}

// four values from coord_in_block[1] (a multiple of 4) on
f16vec4 decode_w_v(const in DecodeW bl, const in uint block_coords[2], const in uint coord_in_block[2]) {
    uint idx = coord_in_block[1];
    uint i = (16 * (idx >> 5) + (idx & 15)) >> 1;
    uint q = (uint(bl.block.qs[i]) | (uint(bl.block.qs[i + 1]) << 16)) >> ((idx & 16) >> 2);
    float d = scale_at(block_coords, idx >> 5);
    return f16vec4(vec4(iq4nl(q & 0xF), iq4nl((q >> 8) & 0xF), iq4nl((q >> 16) & 0xF), iq4nl((q >> 24) & 0xF)) * d);
}

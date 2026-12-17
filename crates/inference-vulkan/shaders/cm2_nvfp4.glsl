// An NVFP4 block (18 u16s, 64 values, llama.cpp's): four UE4M3 scale bytes, one a 16-value sub-block, then the
// sub-blocks' 8 bytes each. Value i, sub-block b = i / 16 and j = i % 16: byte 8 b + j % 8's low (j < 8) or high
// half, an index into kvalues_fp4 (twice E2M1), times ue4m3(scale b) / 2.
const uint BLOCK_U16 = 18;

struct BlockW {
    uint16_t scales[2];
    uint16_t qs[16];
};

layout(buffer_reference, std430, buffer_reference_align = 2) buffer DecodeW {
    BlockW block;
};

#include "ue4m3.glsl"

// kvalues_fp4[q]: 0, 1, 2, 3, 4, 6, 8, 12 and their negatives
float fp4_value(uint q) {
    uint m = q & 7;
    float mag = m < 4 ? float(m) : float(1 << (m >> 1)) * (1.0 + 0.5 * float(m & 1));
    return (q & 8) != 0 ? -mag : mag;
}

// the table in shared memory, filled with the tile's (or its K split's) first scales
shared float fp4_s[16];

#define TILE_SCALES_FN load_tile_scales
const uint SC_STRIDE = BM + 2;
// the tile rows' four sub-block scales of the block the K loop is in, ue4m3 / 2 each
shared float tile_s[4 * SC_STRIDE];

void load_tile_scales(uint kb) {
    uint row = gl_LocalInvocationID.x;
    if (kb == k_begin / QK && row < 16) {
        fp4_s[row] = fp4_value(row);
    }
    uint at = w_at + ((n0 + row) * (pc.cols / QK) + kb) * BLOCK_U16;
    if (at + 2 > w.length()) {
        [[unroll]] for (uint b = 0; b < 4; b++) {
            tile_s[b * SC_STRIDE + row] = 0.0;
        }
        return;
    }
    uint scales = uint(w[at]) | (uint(w[at + 1]) << 16);
    [[unroll]] for (uint b = 0; b < 4; b++) {
        tile_s[b * SC_STRIDE + row] = ue4m3_half((scales >> (8 * b)) & 0xFF);
    }
}

float scale_at(const in uint block_coords[2], uint idx) {
    return tile_s[(idx >> 4) * SC_STRIDE + block_coords[0] % BM];
}

float16_t decode_w(const in DecodeW bl, const in uint block_coords[2], const in uint coord_in_block[2]) {
    uint idx = coord_in_block[1];
    uint j = idx & 15;
    uint byte = 8 * (idx >> 4) + (j & 7);
    uint q = (uint(bl.block.qs[byte >> 1]) >> (8 * (byte & 1) + 4 * (j >> 3))) & 0xF;
    return float16_t(scale_at(block_coords, idx) * fp4_s[q]);
}

// four values from coord_in_block[1] (a multiple of 4) on
f16vec4 decode_w_v(const in DecodeW bl, const in uint block_coords[2], const in uint coord_in_block[2]) {
    uint idx = coord_in_block[1];
    uint j = idx & 15;
    uint i = (8 * (idx >> 4) + (j & 7)) >> 1;
    uint q = (uint(bl.block.qs[i]) | (uint(bl.block.qs[i + 1]) << 16)) >> (4 * (j >> 3));
    float d = scale_at(block_coords, idx);
    return f16vec4(vec4(fp4_s[q & 0xF], fp4_s[(q >> 8) & 0xF], fp4_s[(q >> 16) & 0xF], fp4_s[(q >> 24) & 0xF]) * d);
}

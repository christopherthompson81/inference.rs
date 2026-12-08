// Q4_K's and Q5_K's per-tile scales (llama.cpp's mul_mm_cm2 shAscales): as the K loop enters a superblock, each thread
// decodes one tile row's eight (d scale, dmin min) pairs into shared memory, which the decode functions then read.
#define TILE_SCALES_FN load_tile_scales
// u16s ahead of the 12 bytes of scales and mins (f16 d and dmin)
const uint SCALES_AT = 2;
const uint SC_STRIDE = BM + 2;
shared vec2 tile_sm[8 * SC_STRIDE];

void load_tile_scales(uint kb) {
    uint row = gl_LocalInvocationID.x;
    uint at = w_at + ((n0 + row) * (pc.cols / QK) + kb) * BLOCK_U16;
    if (at + SCALES_AT + 6 > w.length()) {
        [[unroll]] for (uint is = 0; is < 8; is++) {
            tile_sm[is * SC_STRIDE + row] = vec2(0.0);
        }
        return;
    }
    float d = float(uint16BitsToFloat16(w[at]));
    float dmin = float(uint16BitsToFloat16(w[at + 1]));
    uint s0 = uint(w[at + 2]) | (uint(w[at + 3]) << 16);
    uint s4 = uint(w[at + 4]) | (uint(w[at + 5]) << 16);
    uint s8 = uint(w[at + 6]) | (uint(w[at + 7]) << 16);
    // get_scale_min_k4 over four sub-blocks at once: bytes 0-3 / 4-7 the low ones, 8-11 with the top bits the high
    uint sc_hi = (s8 & 0x0F0F0F0Fu) | ((s0 & 0xC0C0C0C0u) >> 2);
    uint m_hi = ((s8 & 0xF0F0F0F0u) >> 4) | ((s4 & 0xC0C0C0C0u) >> 2);
    [[unroll]] for (uint is = 0; is < 8; is++) {
        uint sc = ((is < 4 ? s0 : sc_hi) >> (8 * (is & 3))) & 63;
        uint m = ((is < 4 ? s4 : m_hi) >> (8 * (is & 3))) & 63;
        tile_sm[is * SC_STRIDE + row] = vec2(d * float(sc), dmin * float(m));
    }
}

vec2 scale_min_at(const in uint block_coords[2], uint is) {
    return tile_sm[is * SC_STRIDE + block_coords[0] % BM];
}

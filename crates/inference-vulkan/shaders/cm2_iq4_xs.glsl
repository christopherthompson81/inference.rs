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

// the IQ4_NL values as int8s packed four a word, picked by compares (an indexed array spills to local memory)
const uint IQ4NL0 = 0xbfad9881u;
const uint IQ4NL1 = 0xf6eaddcfu;
const uint IQ4NL2 = 0x26190d01u;
const uint IQ4NL3 = 0x71594535u;

float iq4nl(uint q) {
    uint word = q < 8 ? (q < 4 ? IQ4NL0 : IQ4NL1) : (q < 12 ? IQ4NL2 : IQ4NL3);
    return float(bitfieldExtract(int(word), int(8 * (q & 3)), 8));
}

float scale_at(const in DecodeW bl, uint ib) {
    uint lo = (uint(bl.block.scales_l[ib >> 2]) >> (4 * (ib & 3))) & 0xF;
    uint hi = (uint(bl.block.scales_h) >> (2 * ib)) & 3;
    return float(bl.block.d) * float(int(lo | (hi << 4)) - 32);
}

float16_t decode_w(const in DecodeW bl, const in uint block_coords[2], const in uint coord_in_block[2]) {
    uint idx = coord_in_block[1];
    uint byte = 16 * (idx >> 5) + (idx & 15);
    uint q = (uint(bl.block.qs[byte >> 1]) >> (8 * (byte & 1) + ((idx & 16) >> 2))) & 0xF;
    return float16_t(scale_at(bl, idx >> 5) * iq4nl(q));
}

// four values from coord_in_block[1] (a multiple of 4) on
f16vec4 decode_w_v(const in DecodeW bl, const in uint block_coords[2], const in uint coord_in_block[2]) {
    uint idx = coord_in_block[1];
    uint i = (16 * (idx >> 5) + (idx & 15)) >> 1;
    uint q = (uint(bl.block.qs[i]) | (uint(bl.block.qs[i + 1]) << 16)) >> ((idx & 16) >> 2);
    float d = scale_at(bl, idx >> 5);
    return f16vec4(vec4(iq4nl(q & 0xF), iq4nl((q >> 8) & 0xF), iq4nl((q >> 16) & 0xF), iq4nl((q >> 24) & 0xF)) * d);
}

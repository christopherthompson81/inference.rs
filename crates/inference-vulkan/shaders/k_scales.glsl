// Q4_K and Q5_K's 6-bit sub-block scales and mins, packed in 12 bytes from u16 index `at` (ggml's
// get_scale_min_k4).

uint scale_byte(uint at, uint i) {
    return (uint(W16(at + i / 2)) >> (8 * (i % 2))) & 0xffu;
}

// sub-block j's (scale, min) from the 12 bytes as three words, j unknown at compile time
uvec2 scale_min_words(uvec3 s, uint j) {
    uint sh = 8u * (j % 4u);
    uint b0 = (s.x >> sh) & 0xffu, b1 = (s.y >> sh) & 0xffu, b2 = (s.z >> sh) & 0xffu;
    return j < 4u ? uvec2(b0 & 63u, b1 & 63u) : uvec2((b2 & 0xfu) | ((b0 >> 6) << 4), (b2 >> 4) | ((b1 >> 6) << 4));
}

// sub-block j's (scale, min)
uvec2 scale_min(uint at, uint j) {
    if (j < 4) {
        return uvec2(scale_byte(at, j) & 63u, scale_byte(at, j + 4) & 63u);
    }
    uint s = scale_byte(at, j + 4);
    return uvec2((s & 0xfu) | ((scale_byte(at, j - 4) >> 6) << 4), (s >> 4) | ((scale_byte(at, j) >> 6) << 4));
}

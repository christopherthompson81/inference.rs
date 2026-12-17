// mma fragment order for a verify step's int8 activations (8 rows at most), per 32-value block: 32 lanes' B words
// (lane (g, t): row g's words t and 4 + t), then per t rows 2t and 2t + 1's f32 scales and their int16 sums, packed
// low then high, and a pad: a lane reads its fragment, and its accumulator columns' scales, in one load each.
const uint TC_BLOCK_WORDS = 80;
const uint TC_SCALES_AT = 64;

// where word `w` of row `row`'s block goes
uint tc_word(uint row, uint w) {
    return (row * 4 + w % 4) * 2 + w / 4;
}

uint tc_scale_word(uint row) {
    return TC_SCALES_AT + (row / 2) * 4 + row % 2;
}

uint tc_sums_word(uint row) {
    return TC_SCALES_AT + (row / 2) * 4 + 2;
}

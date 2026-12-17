// The IQ2 grids' entries as stored here: eight 2-bit indices into the values {8, 25, 43}, two entries a word.

// grid entry `e` of `grid` (its words in shared memory) as two words of four unsigned values
#define IQ2_ENTRY(grid, e, a, b) iq2_expand((grid[(e) >> 1] >> (16 * ((e) & 1u))) & 0xffffu, a, b)

// a byte each of 8 + 17 c + c / 2 (8, 25, 43); no byte carries
void iq2_expand(uint codes, out uint a, out uint b) {
    uint lo = iq_spread_codes(codes & 0xffu), hi = iq_spread_codes(codes >> 8);
    a = 0x08080808u + 17u * lo + ((lo >> 1) & 0x01010101u);
    b = 0x08080808u + 17u * hi + ((hi >> 1) & 0x01010101u);
}

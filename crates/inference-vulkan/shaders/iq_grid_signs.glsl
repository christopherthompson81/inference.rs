// Byte reads of a grid type's blocks, the sign tables its grid entries take, and the 2-bit packed grids' codes.

uint iq_byte(uint base, uint i) {
    return (uint(W16(base + i / 2)) >> (8 * (i % 2))) & 0xffu;
}

// a grid entry's four unsigned values as int8, negated where the low four bits of `signs` say (no entry value is 0,
// so a byte's negation never carries)
uint iq_signed(uint grid, uint signs) {
    uint m = ((signs & 1u) * 0xffu) | ((signs & 2u) * 0x7f80u) | ((signs & 4u) * 0x3fc000u)
        | ((signs & 8u) * 0x1fe00000u);
    return (grid ^ m) + (m & 0x01010101u);
}

// ggml's ksigns_iq2xs: seven sign bits and an eighth that makes the count even
uint iq_ksigns(uint i) {
    return i | ((uint(bitCount(i)) & 1u) << 7);
}

// four 2-bit codes (a byte) spread to the low bits of four bytes
uint iq_spread_codes(uint c) {
    return (c & 3u) | ((c & 0xcu) << 6) | ((c & 0x30u) << 12) | ((c & 0xc0u) << 18);
}

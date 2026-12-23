// Four codes of 0..3 a word, a byte each, less 1 as int8 (no byte borrows from the next).
uvec4 less_one(uvec4 codes) {
    return ((codes | 0x80808080u) - 0x01010101u) ^ 0x80808080u;
}

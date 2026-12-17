// ik's trellis (the IQ*_KT types): a group's 8 values from its 16-bit index plus 4096, value k the byte sum of the
// state stepped k + 1 times (times 0xcbac1fed, nothing added) and masked to 0x3f3f3f3f, less 126: int8 exact.

const uint IK_TRELLIS_START = 4096;
// the multiplier's powers 1..4 and 5..8, so a group's values don't wait on each other
const uvec4 IK_POW_LO = uvec4(0xcbac1fedu, 0xc8734169u, 0xbd2b4535u, 0xe50c7d11u);
const uvec4 IK_POW_HI = uvec4(0x1220d7bdu, 0x94839cf9u, 0x58267985u, 0x60b19b21u);

// the byte sums, 0..252 (partial sums stay under 256, so no byte carries into the top one)
uvec4 ik_sums(uint start, uvec4 powers) {
    return (((start * powers) & 0x3f3f3f3fu) * 0x01010101u) >> 24;
}

// four values of the group at `start` as int8 bytes (+130 is -126 mod 256)
uint ik_word(uint start, uvec4 powers) {
    uvec4 v = (ik_sums(start, powers) + 130u) & 0xffu;
    return v.x | (v.y << 8) | (v.z << 16) | (v.w << 24);
}

// as ik_word, the values' magnitudes, negated where bit 8 k of `signs` is set
uint ik_word_abs(uint start, uvec4 powers, uint signs) {
    ivec4 v = abs(ivec4(ik_sums(start, powers)) - 126);
    uvec4 neg = (uvec4(signs) >> uvec4(0, 8, 16, 24)) & 1u;
    uvec4 b = uvec4(mix(v, -v, bvec4(neg))) & 0xffu;
    return b.x | (b.y << 8) | (b.z << 16) | (b.w << 24);
}

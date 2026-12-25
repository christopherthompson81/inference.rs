// Base-3 digits packed five (or four) a byte, as TQ1_0 and PTQ1_0 hold them: digit n of byte b is ((b 3^n) mod 256) 3 / 256.

// 3^n for n of 0..4
uint trit_pow3(uint n) {
    return n < 4u ? (0x1b090301u >> (8u * n)) & 0xffu : 81u;
}

// 3 times each 16-bit lane's low byte, over 256
uvec4 trit_lanes(uvec4 v) {
    return (((v & 0x00ff00ffu) * 3u) >> 8) & 0x00030003u;
}

// a digit of each byte of `w`: each word's of 3^n in `p`
uvec4 trit_digits(uvec4 w, uvec4 p) {
    return trit_lanes((w & 0x00ff00ffu) * p) | (trit_lanes(((w >> 8) & 0x00ff00ffu) * p) << 8);
}

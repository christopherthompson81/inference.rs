// ik's IQ2_K/IQ3_K nonlinear tables (ggml-common.h's iq2nl_values, iq3nl_values) as int8 bytes, and the shifts their
// second halves are of the first (a table bit a 16 or 32 values; no byte carries).
const uint IQ2NL = 0x1101f3e1u;
const uint IQ2NL_SHIFT = 0x05050505u;
const uint IQ3NL_0 = 0xf6e9d8c1u;
const uint IQ3NL_1 = 0x2f1c0d01u;
const uint IQ3NL_SHIFT = 0x04040404u;
// iq4k_values' second half less its first, a byte each
const uint IQ4K_SHIFT = 0x04040404u;

// four 2-bit codes (a byte each) as the IQ2 table's bytes
uint iq2nl_bytes(uint codes) {
    uint r = 0u;
    for (uint k = 0; k < 4; k++) {
        r |= ((IQ2NL >> (8 * ((codes >> (8 * k)) & 3u))) & 0xffu) << (8 * k);
    }
    return r;
}

// four 3-bit codes (a byte each) as the IQ3 table's bytes
uint iq3nl_bytes(uint codes) {
    uint r = 0u;
    for (uint k = 0; k < 4; k++) {
        uint c = (codes >> (8 * k)) & 7u;
        uint table = c < 4u ? IQ3NL_0 : IQ3NL_1;
        r |= ((table >> (8 * (c & 3u))) & 0xffu) << (8 * k);
    }
    return r;
}

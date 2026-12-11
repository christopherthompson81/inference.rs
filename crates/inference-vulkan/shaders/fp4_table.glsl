// kvalues_fp4 (twice E2M1) as a shared table of byte pairs, MXFP4's and NVFP4's.

// kvalues_fp4's 16 int8 values, four a word (an indexed array goes to local memory on NVIDIA), for the shared table
const uint FP4_0 = 0x03020100u;
const uint FP4_1 = 0x0c080604u;
const uint FP4_2 = 0xfdfeff00u;
const uint FP4_3 = 0xf4f8fafcu;

uint fp4_value(uint idx) {
    uint quad = idx >> 2;
    uint table = quad == 0u ? FP4_0 : (quad == 1u ? FP4_1 : (quad == 2u ? FP4_2 : FP4_3));
    return (table >> (8 * (idx & 3u))) & 0xffu;
}

// byte b's two table values, b & 15's in bits 0..7 and b >> 4's in bits 16..23: a byte's nibbles in one read
shared uint FP4_PAIRS[256];

#define TYPE_SHARED_INIT
void type_shared_init() {
    uint threads = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
    for (uint i = gl_LocalInvocationIndex; i < 256; i += threads) {
        FP4_PAIRS[i] = fp4_value(i & 0xfu) | (fp4_value(i >> 4) << 16);
    }
    barrier();
}

// a word's four low nibbles' values (l) and four high nibbles' (h), int8 each
void fp4_words(uint q, out uint l, out uint h) {
    l = 0u;
    h = 0u;
    for (uint k = 0; k < 4; k++) {
        uint pair = FP4_PAIRS[(q >> (8 * k)) & 0xffu];
        l |= (pair & 0xffu) << (8 * k);
        h |= (pair >> 16) << (8 * k);
    }
}

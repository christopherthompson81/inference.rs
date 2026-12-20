// ik's IQ5_K/IQ5_KS 32-entry nonlinear table (ggml-common.h's iq5nl_values) and its +2 shifted second half in shared
// memory (64 int8 values, indexed by code | shift where shift is 0 or 32).

const uint IQ5_NL[8] = uint[8](
    0xa4998e82u, 0xc7bfb6adu, 0xe2dcd5ceu, 0xfaf4eee8u,
    0x110b05ffu, 0x2b241d17u, 0x4d443b33u, 0x796d6157u
);

shared uint IQ5_VALS[64];

#define TYPE_SHARED_INIT
void type_shared_init() {
    uint threads = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
    for (uint i = gl_LocalInvocationIndex; i < 64u; i += threads) {
        uint base = (IQ5_NL[(i & 31u) >> 2] >> (8u * (i & 3u))) & 0xffu;
        IQ5_VALS[i] = (base + ((i >> 5) * 2u)) & 0xffu;
    }
    barrier();
}

// four 5-bit codes packed one per byte in `codes`, plus `shift` (0 or 32)
uint iq5nl_bytes(uint codes, uint shift) {
    uint r = 0u;
    for (uint k = 0u; k < 4u; k++) {
        r |= IQ5_VALS[shift | ((codes >> (8u * k)) & 31u)] << (8u * k);
    }
    return r;
}

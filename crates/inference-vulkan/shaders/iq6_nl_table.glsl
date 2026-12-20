// ik's IQ6_K 64-entry nonlinear table (ggml-common.h's iq6nl_values) and its +1 shifted second half in shared memory
// (128 int8 values, indexed by code | shift where shift is 0 or 64).

const uint IQ6_NL[16] = uint[16](
    0x938d8781u, 0xa8a39e98u, 0xbab6b1acu, 0xcac6c2beu,
    0xd8d4d1cdu, 0xe4e1dedbu, 0xf0edeae7u, 0xfbf8f5f3u,
    0x060300feu, 0x110e0c09u, 0x1e1b1714u, 0x2c282421u,
    0x3b37332fu, 0x4d48443fu, 0x625c5752u, 0x79736d67u
);

shared uint IQ6_VALS[128];

#define TYPE_SHARED_INIT
void type_shared_init() {
    uint threads = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
    for (uint i = gl_LocalInvocationIndex; i < 128u; i += threads) {
        uint base = (IQ6_NL[(i & 63u) >> 2] >> (8u * (i & 3u))) & 0xffu;
        IQ6_VALS[i] = (base + (i >> 6)) & 0xffu;
    }
    barrier();
}

// four 6-bit codes packed one per byte in `codes`, plus `shift` (0 or 64)
uint iq6nl_bytes(uint codes, uint shift) {
    uint r = 0u;
    for (uint k = 0u; k < 4u; k++) {
        r |= IQ6_VALS[shift | ((codes >> (8u * k)) & 63u)] << (8u * k);
    }
    return r;
}

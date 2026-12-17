// An IQ2_KL row (ik's dequantize_row_iq2_kl): an f16 scale, then 43-u16 blocks of 256 values: a u16 of the scales'
// high pairs, 4 bytes of 4-bit low scales (sub-block i's at nibble i / 4 of byte i % 4), 64 bytes of code nibbles
// (sub-block i's 16 at nibble i % 2 of bytes 16 (i / 2)..+15), then 16 bytes of their fifth bits (bit i). A 5-bit code
// gives two adjacent values from iq2kl_values; sub-block i's scale is ls - 32.
#include "iq_grid_signs.glsl"
#include "wide_words.glsl"

const uint SUPER_VALUES = 256;
#define SPLIT_HALVES 0
#define NO_OFFSET
const uint SUPER_U16 = 43;
#define ROW_SCALE_U16 1

// iq2kl_values (ggml-common.h): a code's two int8 values, low byte first
const uint IQ2KL_VALUES[16] = uint[16](0x0dc1e9c1u, 0xf6d8c1d8u, 0x2fd80dd8u, 0xe9e9d8e9u, 0x0de901e9u, 0xc1f61ce9u,
    0x0df601f6u, 0xe9012ff6u, 0x0101f601u, 0x1c010d01u, 0xe90dd80du, 0x010df60du, 0xc11c0d0du, 0x011ce91cu,
    0x2f1c1c1cu, 0x0d2fe92fu);

// the table in shared memory, a code's pair a u16: a constant array indexed per lane serializes on NVIDIA
shared uint IQ2KL_SH[16];

#define TYPE_SHARED_INIT
void type_shared_init() {
    uint threads = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
    for (uint i = gl_LocalInvocationIndex; i < 16; i += threads) {
        IQ2KL_SH[i] = IQ2KL_VALUES[i];
    }
    barrier();
}

uint iq2kl_pair(uint code) {
    return (IQ2KL_SH[code >> 1] >> (16 * (code & 1u))) & 0xffffu;
}

vec4 unpack_sub(uint base, uint sub, out uvec4 lo, out uvec4 hi) {
    uvec4 q = words4(base + 3 + 8 * (sub / 2)), h = words4(base + 35);
    uint words[8];
    for (uint i = 0; i < 4; i++) {
        uint codes = ((q[i] >> (4 * (sub % 2))) & 0x0f0f0f0fu) | (((h[i] >> sub) & 0x01010101u) << 4);
        words[2 * i] = iq2kl_pair(codes & 0xffu) | (iq2kl_pair((codes >> 8) & 0xffu) << 16);
        words[2 * i + 1] = iq2kl_pair((codes >> 16) & 0xffu) | (iq2kl_pair(codes >> 24) << 16);
    }
    lo = uvec4(words[0], words[1], words[2], words[3]);
    hi = uvec4(words[4], words[5], words[6], words[7]);
    uint low = (iq_byte(base, 2 + sub % 4) >> (4 * (sub / 4))) & 0xfu;
    uint high = (uint(W16(base)) >> (2 * sub)) & 3u;
    float s = float(int(low | (high << 4)) - 32);
    return vec4(s, s, 0.0, 0.0);
}

#include "row_scaled.glsl"

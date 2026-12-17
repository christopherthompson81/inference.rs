// A bitsandbytes weight (`n` values: NF4 or FP4 nibbles, high nibble first, or int8 codes) times its f32 block absmax,
// written as f32 or (HALF_OUT) a 16-bit float: a thread a word of the weight, eight 4-bit values or four codes.
#ifdef HALF_OUT
#include "half.glsl"
#endif

const uint KIND_INT8 = 0;
const uint KIND_FP4 = 1;
const uint KIND_NF4 = 2;

// bitsandbytes' NF4 levels and FP4 magnitudes (sign in the nibble's high bit), as the CPU's trees give them
const float NF4[16] = float[16](-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
                                -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
                                0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
                                0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0);
const float FP4[8] = float[8](0.0, 5.208333333e-03, 0.66666667, 1.0, 0.33333333, 0.5, 0.16666667, 0.25);

layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer W { uint w[]; };
layout(std430, binding = 1) readonly buffer A { float absmax[]; };
layout(std430, binding = 2) readonly buffer C { float code[]; };
layout(std430, binding = 3) writeonly buffer Out { uint o[]; };

layout(push_constant) uniform PushConstants {
    uint n;
    uint blocksize;
    uint kind;
    // the weight's start in words, the absmax's and code's in floats, the output's in elements (even for 16 bits)
    uint w_base;
    uint a_base;
    uint c_base;
    uint o_base;
} pc;

float level(uint nibble, float scale) {
    if (pc.kind == KIND_NF4) {
        return NF4[nibble] * scale;
    }
    float v = FP4[nibble & 7u] * scale;
    return (nibble & 8u) != 0u ? -v : v;
}

void put(uint at, vec4 v) {
#ifdef HALF_OUT
    o[at / 2] = f32_to_half(v.x) | (f32_to_half(v.y) << 16);
    o[at / 2 + 1] = f32_to_half(v.z) | (f32_to_half(v.w) << 16);
#else
    o[at] = floatBitsToUint(v.x);
    o[at + 1] = floatBitsToUint(v.y);
    o[at + 2] = floatBitsToUint(v.z);
    o[at + 3] = floatBitsToUint(v.w);
#endif
}

void main() {
    uint i = (gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x) * 256 + gl_LocalInvocationID.x;
    uint per_word = pc.kind == KIND_INT8 ? 4 : 8;
    uint first = i * per_word;
    if (first >= pc.n) {
        return;
    }
    uint word = w[pc.w_base + i];
    // a block is a multiple of eight values, so a word's values share one absmax
    float scale = absmax[pc.a_base + first / pc.blocksize];
    if (pc.kind == KIND_INT8) {
        vec4 v;
        for (uint b = 0; b < 4; b++) {
            v[b] = code[pc.c_base + ((word >> (8 * b)) & 0xffu)] * scale;
        }
        put(pc.o_base + first, v);
        return;
    }
    for (uint half_word = 0; half_word < 2; half_word++) {
        vec4 v;
        for (uint b = 0; b < 2; b++) {
            uint byte = (word >> (16 * half_word + 8 * b)) & 0xffu;
            v[2 * b] = level(byte >> 4, scale);
            v[2 * b + 1] = level(byte & 0xfu, scale);
        }
        put(pc.o_base + first + 4 * half_word, v);
    }
}

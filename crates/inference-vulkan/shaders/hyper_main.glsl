// Qwen3.8-Flash-Next's hyper-connection reads and writes over f32, one op a dispatch by `mode` (as CUDA's hyper.cu):
// GROUP_NORM, a workgroup a (group, row): each `group`-wide slice of `width` RMS-normed times `b`, its scale;
// MIX, a thread an (h, row): the mean over `streams` of sigmoid(a) * b, a and b (rows, streams * hidden);
// SCALED_SILU: silu(a * scale); INJECT_WEIGHTS: 2 sigmoid(a * scale);
// INJECT_ADD: a + b[row, h] * c[row, s] for every (row, s, h), a (rows, streams * hidden), b (rows, hidden), c (rows, streams);
// GATED_ADD: a + sigmoid(c[row]) * b for a and b (rows, hidden), c (rows) (a MoE's gated shared expert).
// Under Q8 (an elementwise mode, n a multiple of 32) a thread a value, also written as quantize_q8_1's int8 blocks for
// the matvec that reads them (q8_lanes.glsl). With ACT_BF16 every float buffer holds bf16, the blocks quantizing the
// values as stored.
#extension GL_EXT_shader_16bit_storage : require
#extension GL_GOOGLE_include_directive : require
#include "bf16.glsl"

layout(local_size_x = 256) in;

layout(constant_id = 0) const bool ACT_BF16 = false;

layout(std430, binding = 0) readonly buffer A { float a[]; };
layout(std430, binding = 1) readonly buffer B { float b[]; };
layout(std430, binding = 2) readonly buffer C { float c[]; };
layout(std430, binding = 3) writeonly buffer O { float o[]; };
layout(std430, binding = 0) readonly buffer A16 { uint16_t a16[]; };
layout(std430, binding = 1) readonly buffer B16 { uint16_t b16[]; };
layout(std430, binding = 2) readonly buffer C16 { uint16_t c16[]; };
layout(std430, binding = 3) writeonly buffer O16 { uint16_t o16[]; };
#ifdef Q8
layout(std430, binding = 4) writeonly buffer Q { uint q[]; };
layout(std430, binding = 5) writeonly buffer S { vec2 s[]; };
#endif

layout(push_constant) uniform PushConstants {
    uint mode;
    uint n;
    uint streams;
    uint hidden;
    // GROUP_NORM's group, and the row's width
    uint group;
    uint width;
    float scale;
    uint a_off;
    uint b_off;
    uint c_off;
#ifdef Q8
    // where (d, d * sum q) start in their buffer, in vec2s
    uint s_off;
    // where each block's residual block goes, in blocks past it; 0 for none
    uint residual;
#endif
} pc;

const uint GROUP_NORM = 0;
const uint MIX = 1;
const uint SCALED_SILU = 2;
const uint INJECT_WEIGHTS = 3;
const uint INJECT_ADD = 4;
const uint GATED_ADD = 5;
const uint THREADS = 256;

shared float partial[THREADS];

float ra(uint i) {
    return ACT_BF16 ? bf16_bits_to_f32(uint(a16[i])) : a[i];
}

float rb(uint i) {
    return ACT_BF16 ? bf16_bits_to_f32(uint(b16[i])) : b[i];
}

float rc(uint i) {
    return ACT_BF16 ? bf16_bits_to_f32(uint(c16[i])) : c[i];
}

// the value as the output holds it
float stored(float v) {
    return ACT_BF16 ? bf16_bits_to_f32(f32_to_bf16_bits(v)) : v;
}

void store_o(uint i, float v) {
    if (ACT_BF16) {
        o16[i] = uint16_t(f32_to_bf16_bits(v));
    } else {
        o[i] = v;
    }
}

float sigmoid(float x) {
    return 1.0 / (1.0 + exp(-x));
}

// output i of an elementwise mode
float elem(uint i) {
    if (pc.mode == MIX) {
        uint row = i / pc.hidden;
        uint h = i - row * pc.hidden;
        uint at = row * pc.streams * pc.hidden + h;
        float acc = 0.0;
        for (uint s = 0; s < pc.streams; s++) {
            acc += sigmoid(ra(pc.a_off + at + s * pc.hidden)) * rb(pc.b_off + at + s * pc.hidden);
        }
        return acc / float(pc.streams);
    } else if (pc.mode == SCALED_SILU) {
        float v = ra(pc.a_off + i) * pc.scale;
        return v / (1.0 + exp(-v));
    } else if (pc.mode == INJECT_WEIGHTS) {
        return 2.0 * sigmoid(ra(pc.a_off + i) * pc.scale);
    } else if (pc.mode == GATED_ADD) {
        uint row = i / pc.hidden;
        return ra(pc.a_off + i) + sigmoid(rc(pc.c_off + row)) * rb(pc.b_off + i);
    }
    uint width = pc.streams * pc.hidden;
    uint row = i / width;
    uint col = i - row * width;
    uint s = col / pc.hidden;
    uint h = col - s * pc.hidden;
    return ra(pc.a_off + i) + rb(pc.b_off + row * pc.hidden + h) * rc(pc.c_off + row * pc.streams + s);
}

#ifdef Q8
#include "q8_lanes.glsl"

void main() {
    uint t = gl_GlobalInvocationID.x;
    bool live = t < pc.n;
    float v = live ? stored(elem(t)) : 0.0;
    if (live) {
        store_o(t, v);
    }
    store_q8(t, v, live);
}
#else
void main() {
    uint t = gl_LocalInvocationID.x;
    if (pc.mode == GROUP_NORM) {
        uint base = gl_WorkGroupID.y * pc.width + gl_WorkGroupID.x * pc.group;
        uint scale_base = gl_WorkGroupID.x * pc.group;
        float ss = 0.0;
        for (uint i = t; i < pc.group; i += THREADS) {
            float v = ra(pc.a_off + base + i);
            ss += v * v;
        }
        partial[t] = ss;
        barrier();
        for (uint s = THREADS / 2; s > 0; s >>= 1) {
            if (t < s) {
                partial[t] += partial[t + s];
            }
            barrier();
        }
        // `scale` carries eps here
        float inv = inversesqrt(partial[0] / float(pc.group) + pc.scale);
        for (uint i = t; i < pc.group; i += THREADS) {
            store_o(base + i, ra(pc.a_off + base + i) * inv * rb(pc.b_off + scale_base + i));
        }
        return;
    }
    uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * THREADS;
    if (i < pc.n) {
        store_o(i, elem(i));
    }
}
#endif

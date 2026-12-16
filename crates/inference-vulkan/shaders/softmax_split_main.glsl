// Softmax over few long rows across workgroups, a workgroup a (chunk, row): stage 0 leaves each `span`-long chunk's
// max and sum of exp(x - max) in `stats`; stage 1 combines its row's chunks and writes its own chunk's exp(x - max) /
// sum. Each thread keeps a running max and sum (online softmax), so a stage reads its chunk once. With BF16 the rows
// are bf16 (f16 under HALF_F16), computed in f32.
#ifdef BF16
#extension GL_EXT_shader_16bit_storage : require
#include "half.glsl"
#define ELEM uint16_t
#define LOAD(v) half_to_f32(uint(v))
#define STORE(v) uint16_t(f32_to_half(v))
#else
#define ELEM float
#define LOAD(v) (v)
#define STORE(v) (v)
#endif

layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer X { ELEM x[]; };
layout(std430, binding = 1) buffer Stats { float stats[]; };
layout(std430, binding = 2) writeonly buffer O { ELEM o[]; };

layout(push_constant) uniform PushConstants {
    uint cols;
    uint span;
    uint x_off;
    uint o_off;
    uint stage;
} pc;

const uint THREADS = 256;
const float NEG_INF = -1.0 / 0.0;

shared float red_m[THREADS];
shared float red_s[THREADS];

// (m, s) += (m2, s2): the larger max, the other sum rescaled to it; an empty side (max -inf) adds nothing
void combine(inout float m, inout float s, float m2, float s2) {
    if (m2 == NEG_INF) {
        return;
    }
    if (m == NEG_INF) {
        m = m2;
        s = s2;
    } else if (m2 > m) {
        s = s * exp(m - m2) + s2;
        m = m2;
    } else {
        s += s2 * exp(m2 - m);
    }
}

void reduce(inout float m, inout float s) {
    uint t = gl_LocalInvocationID.x;
    red_m[t] = m;
    red_s[t] = s;
    barrier();
    for (uint h = THREADS / 2; h > 0; h >>= 1) {
        if (t < h) {
            float a = red_m[t];
            float b = red_s[t];
            combine(a, b, red_m[t + h], red_s[t + h]);
            red_m[t] = a;
            red_s[t] = b;
        }
        barrier();
    }
    m = red_m[0];
    s = red_s[0];
}

void main() {
    uint t = gl_LocalInvocationID.x;
    uint g = gl_WorkGroupID.x, row = gl_WorkGroupID.y, groups = gl_NumWorkGroups.x;
    uint start = g * pc.span, end = min(pc.cols, start + pc.span);
    uint base = row * pc.cols;
    float m = NEG_INF;
    float s = 0.0;
    if (pc.stage == 0) {
        for (uint c = start + t; c < end; c += THREADS) {
            float v = LOAD(x[pc.x_off + base + c]);
            if (v > m) {
                s = s * exp(m - v) + 1.0;
                m = v;
            } else if (m != NEG_INF) {
                s += exp(v - m);
            }
        }
        reduce(m, s);
        if (t == 0) {
            stats[2 * (row * groups + g)] = m;
            stats[2 * (row * groups + g) + 1] = s;
        }
        return;
    }
    for (uint c = t; c < groups; c += THREADS) {
        combine(m, s, stats[2 * (row * groups + c)], stats[2 * (row * groups + c) + 1]);
    }
    reduce(m, s);
    float inv = 1.0 / s;
    for (uint c = start + t; c < end; c += THREADS) {
        o[pc.o_off + base + c] = STORE(exp(LOAD(x[pc.x_off + base + c]) - m) * inv);
    }
}

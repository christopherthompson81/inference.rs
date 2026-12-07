// Qwen3.8-Flash-Next's hyper-connection reads and writes over f32, one op a dispatch by `mode` (as CUDA's hyper.cu):
// GROUP_NORM, a workgroup a (group, row): each `group`-wide slice of `width` RMS-normed times `b`, its scale;
// MIX, a thread an (h, row): the mean over `streams` of sigmoid(a) * b, a and b (rows, streams * hidden);
// SCALED_SILU: silu(a * scale); INJECT_WEIGHTS: 2 sigmoid(a * scale);
// INJECT_ADD: a + b[row, h] * c[row, s] for every (row, s, h), a (rows, streams * hidden), b (rows, hidden), c (rows, streams);
// GATED_ADD: a + sigmoid(c[row]) * b for a and b (rows, hidden), c (rows) (a MoE's gated shared expert).
// Under Q8 (an elementwise mode, n a multiple of 32) a thread takes 4 values, also written as quantize_q8_1's int8
// blocks for the matvec that reads them, a block 8 lanes.

layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer A { float a[]; };
layout(std430, binding = 1) readonly buffer B { float b[]; };
layout(std430, binding = 2) readonly buffer C { float c[]; };
layout(std430, binding = 3) writeonly buffer O { float o[]; };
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
            acc += sigmoid(a[pc.a_off + at + s * pc.hidden]) * b[pc.b_off + at + s * pc.hidden];
        }
        return acc / float(pc.streams);
    } else if (pc.mode == SCALED_SILU) {
        float v = a[pc.a_off + i] * pc.scale;
        return v / (1.0 + exp(-v));
    } else if (pc.mode == INJECT_WEIGHTS) {
        return 2.0 * sigmoid(a[pc.a_off + i] * pc.scale);
    } else if (pc.mode == GATED_ADD) {
        uint row = i / pc.hidden;
        return a[pc.a_off + i] + sigmoid(c[pc.c_off + row]) * b[pc.b_off + i];
    }
    uint width = pc.streams * pc.hidden;
    uint row = i / width;
    uint col = i - row * width;
    uint s = col / pc.hidden;
    uint h = col - s * pc.hidden;
    return a[pc.a_off + i] + b[pc.b_off + row * pc.hidden + h] * c[pc.c_off + row * pc.streams + s];
}

#ifdef Q8
const uint LANE_VALUES = 4;
const uint BLOCK_LANES = 8;

void main() {
    uint t = gl_GlobalInvocationID.x;
    uint at = t * LANE_VALUES;
    // whole blocks of whole clusters, so a cluster is live or not as one
    bool live = at < pc.n;
    vec4 v = vec4(0.0);
    if (live) {
        for (uint j = 0; j < LANE_VALUES; j++) {
            v[j] = elem(at + j);
            o[at + j] = v[j];
        }
    }
    vec4 av = abs(v);
    float amax = subgroupClusteredMax(max(max(av.x, av.y), max(av.z, av.w)), BLOCK_LANES);
    float d = amax / 127.0;
    float rcp = d > 0.0 ? 1.0 / d : 0.0;
    ivec4 qv = ivec4(round(v * rcp));
    int sum = subgroupClusteredAdd(qv.x + qv.y + qv.z + qv.w, BLOCK_LANES);
    if (live) {
        q[t] = (uint(qv.x) & 0xffu) | ((uint(qv.y) & 0xffu) << 8) | ((uint(qv.z) & 0xffu) << 16)
            | ((uint(qv.w) & 0xffu) << 24);
        if (t % BLOCK_LANES == 0) {
            s[pc.s_off + t / BLOCK_LANES] = vec2(d, d * float(sum));
        }
    }
}
#else
void main() {
    uint t = gl_LocalInvocationID.x;
    if (pc.mode == GROUP_NORM) {
        uint base = gl_WorkGroupID.y * pc.width + gl_WorkGroupID.x * pc.group;
        uint scale_base = gl_WorkGroupID.x * pc.group;
        float ss = 0.0;
        for (uint i = t; i < pc.group; i += THREADS) {
            float v = a[pc.a_off + base + i];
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
            o[base + i] = a[pc.a_off + base + i] * inv * b[pc.b_off + scale_base + i];
        }
        return;
    }
    uint i = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * THREADS;
    if (i < pc.n) {
        o[i] = elem(i);
    }
}
#endif

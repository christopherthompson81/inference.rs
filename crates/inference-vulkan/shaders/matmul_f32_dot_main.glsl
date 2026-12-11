// c[b] = a[b] (m x k) times b[b] (k x n), every operand strided, c contiguous, as matmul_f32.comp: here a workgroup an
// output column of up to ROWS rows, its threads striding over k and summing by subgroups, then the subgroups' sums.
// A column's rows share each b read, and every row sums in the order a one-row product does.
// With BF16 every operand is bf16 (f16 under HALF_F16), the sums f32.
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_control_flow_attributes : require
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

layout(std430, binding = 0) readonly buffer A { ELEM a[]; };
layout(std430, binding = 1) readonly buffer B { ELEM bm[]; };
layout(std430, binding = 2) buffer C { ELEM c[]; };

layout(push_constant) uniform PushConstants {
    uint batch;
    uint m;
    uint n;
    uint k;
    uint a_off;
    uint a_bs;
    uint a_ms;
    uint a_ks;
    uint b_off;
    uint b_bs;
    uint b_ks;
    uint b_ns;
} pc;

const uint THREADS = 256;
// one sum a subgroup, for subgroups as narrow as 8
const uint MAX_SUBGROUPS = THREADS / 8;
const uint ROWS = 8;
shared float red[ROWS][MAX_SUBGROUPS];

void main() {
    uint blocks = (pc.m + ROWS - 1) / ROWS;
    uint e = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    if (e >= pc.batch * blocks * pc.n) {
        return;
    }
    uint t = gl_LocalInvocationID.x;
    uint col = e % pc.n;
    uint row0 = (e / pc.n) % blocks * ROWS;
    uint bat = e / (pc.n * blocks);
    uint rows = min(ROWS, pc.m - row0);
    uint ia = pc.a_off + bat * pc.a_bs + row0 * pc.a_ms;
    uint ib = pc.b_off + bat * pc.b_bs + col * pc.b_ns;
    float s[ROWS];
    for (uint r = 0; r < ROWS; r++) {
        s[r] = 0.0;
    }
    for (uint j = t; j < pc.k; j += THREADS) {
        float w = LOAD(bm[ib + j * pc.b_ks]);
        [[unroll]] for (uint r = 0; r < ROWS; r++) {
            if (r < rows) {
                s[r] += LOAD(a[ia + r * pc.a_ms + j * pc.a_ks]) * w;
            }
        }
    }
    [[unroll]] for (uint r = 0; r < ROWS; r++) {
        float sum = subgroupAdd(s[r]);
        if (subgroupElect()) {
            red[r][gl_SubgroupID] = sum;
        }
    }
    barrier();
    if (t < rows) {
        float total = 0.0;
        for (uint g = 0; g < gl_NumSubgroups; g++) {
            total += red[t][g];
        }
        c[((bat * pc.m) + row0 + t) * pc.n + col] = STORE(total);
    }
}

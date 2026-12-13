// c[b] = a[b] (m x k) times b[b] (k x n), every operand strided, c contiguous: a workgroup a BM x BN tile of c (grid x
// over n, y over m, z over the batch and k's splits), stepping k by BK through shared tiles; each thread a TM x TN block
// of it. A grid z of splits x batch writes split s's sums to c's s-th batch x m x n slice, for split_k_sum to add.

layout(std430, binding = 0) readonly buffer A { float a[]; };
layout(std430, binding = 1) readonly buffer B { float bm[]; };
layout(std430, binding = 2) buffer C { float c[]; };
#ifdef VEC4_K
// both operands contiguous along k, their bases, rows and k a multiple of 4 floats: a tile's loads four floats wide
layout(std430, binding = 0) readonly buffer A4 { vec4 a4[]; };
layout(std430, binding = 1) readonly buffer B4 { vec4 b4[]; };
#endif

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

// the tile and a thread's block of it; an includer may set a smaller one first
#ifndef TILE
#define TILE 64
#endif
#ifndef TILE_M
#define TILE_M TILE
#endif
#ifndef TILE_N
#define TILE_N TILE
#endif
#ifndef THREAD_M
#define THREAD_M (TILE / 16)
#endif
#ifndef THREAD_N
#define THREAD_N (TILE / 16)
#endif
#ifndef TILE_K
#define TILE_K 16
#endif
#define THREADS_DEF ((TILE_M / THREAD_M) * (TILE_N / THREAD_N))
layout(local_size_x = THREADS_DEF) in;

const uint THREADS = THREADS_DEF;
const uint BM = TILE_M;
const uint BN = TILE_N;
const uint BK = TILE_K;
const uint TM = THREAD_M;
const uint TN = THREAD_N;
// threads across a tile's columns; a thread's outputs sit THREADS_N columns and THREADS / THREADS_N rows apart
const uint THREADS_N = BN / TN;
const uint THREADS_M = THREADS / THREADS_N;
const uint A_LOADS = BM * BK / THREADS;
const uint B_LOADS = BN * BK / THREADS;

shared float as_[BK][BM + 1];
shared float bs_[BK][BN + 1];

void main() {
    uint t = gl_LocalInvocationID.x;
    uint col0 = gl_WorkGroupID.x * BN;
    uint row0 = gl_WorkGroupID.y * BM;
    uint batch = gl_WorkGroupID.z % pc.batch;
    uint split = gl_WorkGroupID.z / pc.batch;
    uint splits = gl_NumWorkGroups.z / pc.batch;
    uint k_len = (pc.k + splits * BK - 1) / (splits * BK) * BK;
    uint k_begin = split * k_len;
    uint k_end = min(pc.k, k_begin + k_len);
    uint a_base = pc.a_off + batch * pc.a_bs;
    uint b_base = pc.b_off + batch * pc.b_bs;
    // load along whichever of b's dimensions is unit-stride, so a tile's reads coalesce
    bool b_along_n = pc.b_ns == 1;
    uint tx = t % THREADS_N;
    uint ty = t / THREADS_N;
    float acc[TM][TN];
    for (uint i = 0; i < TM; i++) {
        for (uint j = 0; j < TN; j++) {
            acc[i][j] = 0.0;
        }
    }
    for (uint k0 = k_begin; k0 < k_end; k0 += BK) {
#ifdef VEC4_K
        for (uint l = 0; l < A_LOADS / 4; l++) {
            uint i = t + l * THREADS;
            uint kq = i % (BK / 4);
            uint r = i / (BK / 4);
            vec4 v = vec4(0.0);
            if (row0 + r < pc.m && k0 + 4 * kq < k_end) {
                v = a4[(a_base + (row0 + r) * pc.a_ms + k0) / 4 + kq];
            }
            for (uint e = 0; e < 4; e++) {
                as_[4 * kq + e][r] = v[e];
            }
        }
        for (uint l = 0; l < B_LOADS / 4; l++) {
            uint i = t + l * THREADS;
            uint kq = i % (BK / 4);
            uint bc = i / (BK / 4);
            vec4 w = vec4(0.0);
            if (col0 + bc < pc.n && k0 + 4 * kq < k_end) {
                w = b4[(b_base + (col0 + bc) * pc.b_ns + k0) / 4 + kq];
            }
            for (uint e = 0; e < 4; e++) {
                bs_[4 * kq + e][bc] = w[e];
            }
        }
#else
        for (uint l = 0; l < A_LOADS; l++) {
            uint i = t + l * THREADS;
            uint kk = i % BK;
            uint r = i / BK;
            float v = 0.0;
            if (row0 + r < pc.m && k0 + kk < k_end) {
                v = a[a_base + (row0 + r) * pc.a_ms + (k0 + kk) * pc.a_ks];
            }
            as_[kk][r] = v;
        }
        for (uint l = 0; l < B_LOADS; l++) {
            uint i = t + l * THREADS;
            uint bk = b_along_n ? i / BN : i % BK;
            uint bc = b_along_n ? i % BN : i / BK;
            float w = 0.0;
            if (col0 + bc < pc.n && k0 + bk < k_end) {
                w = bm[b_base + (k0 + bk) * pc.b_ks + (col0 + bc) * pc.b_ns];
            }
            bs_[bk][bc] = w;
        }
#endif
        barrier();
        for (uint kk = 0; kk < BK; kk++) {
            float av[TM];
            float bv[TN];
            for (uint i = 0; i < TM; i++) {
                av[i] = as_[kk][ty + i * THREADS_M];
            }
            for (uint j = 0; j < TN; j++) {
                bv[j] = bs_[kk][tx + j * THREADS_N];
            }
            for (uint i = 0; i < TM; i++) {
                for (uint j = 0; j < TN; j++) {
                    acc[i][j] += av[i] * bv[j];
                }
            }
        }
        barrier();
    }
    for (uint i = 0; i < TM; i++) {
        uint row = row0 + ty + i * THREADS_M;
        if (row >= pc.m) {
            continue;
        }
        for (uint j = 0; j < TN; j++) {
            uint col = col0 + tx + j * THREADS_N;
            if (col < pc.n) {
                c[((split * pc.batch + batch) * pc.m + row) * pc.n + col] = acc[i][j];
            }
        }
    }
}

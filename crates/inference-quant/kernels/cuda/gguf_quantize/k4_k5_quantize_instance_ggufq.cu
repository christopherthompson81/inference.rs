// Q4_K and Q5_K on the GPU, byte for byte the CPU's (`quantize_with` in k_quants.rs, ik_llama.cpp's build): each
// 32-value group's scale and min (make_qkx3_quants over imatrix weights, or make_qkx2_quants over |x| ones), the
// super-block's 6-bit scale and min codes (make_qp_quants, or the max's 63 steps), then the levels against them.
// Kernels: a thread per group (the search), a thread per 256-value super-block (codes, levels, packing).
#include "qkx_quants.cuh"

#define GROUPS (QK_K / BLOCK)
#define K_SCALE_BYTES 12
#define Q4_K_BYTES (2 + 2 + K_SCALE_BYTES + QK_K / 2)
#define Q5_K_BYTES (2 + 2 + K_SCALE_BYTES + QK_K / 8 + QK_K / 2)
#define CODE_MAX 63
// Q4K_SEARCH and Q5K_SEARCH (make_qkx2_quants without an imatrix)
#define Q4K_RMIN -1.0f
#define Q4K_NSTEP 20
#define Q5K_RMIN -0.5f
#define Q5K_NSTEP 15
#define QK_RDELTA 0.1f

static __device__ __forceinline__ float f16_value(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

// a thread per group: its scale and min (`mins` holds the CPU's negated second value) and the weights' sum
template <int NMAX>
static __global__ void kq_group(const float* x, const float* imatrix, int64_t rows_per_imatrix, int64_t groups,
                                int cols, uint8_t* levels, float* scales, float* mins, float* sw) {
    const int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    const int64_t sb = g / GROUPS;
    const int j = (int)(g % GROUPS);
    const int per_row = cols / QK_K;
    const int64_t row = sb / per_row;
    const float* xs = x + sb * QK_K;
    const float* xg = xs + j * BLOCK;
    float w[BLOCK];
    float m, s;
    if (imatrix) {
        float sum_x2 = 0.0f;
        for (int i = 0; i < QK_K; ++i) sum_x2 = __fadd_rn(sum_x2, __fmul_rn(xs[i], xs[i]));
        const float s2 = __fdiv_rn(__fmul_rn(2.0f, sum_x2), (float)QK_K);
        const float* qw = imatrix + (row / rows_per_imatrix) * cols + (sb % per_row) * QK_K + j * BLOCK;
        float sum_w = 0.0f;
        for (int i = 0; i < BLOCK; ++i) {
            w[i] = __fmul_rn(qw[i], __fsqrt_rn(__fmaf_rn(xg[i], xg[i], s2)));
            sum_w = __fadd_rn(sum_w, w[i]);
        }
        sw[g] = sum_w;
        s = qkx3<NMAX>(xg, w, levels + g * BLOCK, &m);
    } else {
        float sq = 0.0f;
        for (int i = 0; i < BLOCK; ++i) sq = __fadd_rn(sq, __fmul_rn(xg[i], xg[i]));
        const float av_x = __fsqrt_rn(__fdiv_rn(sq, (float)BLOCK));
        for (int i = 0; i < BLOCK; ++i) w[i] = __fadd_rn(av_x, fabsf(xg[i]));
        s = NMAX == 15 ? qkx2<NMAX>(xg, w, Q4K_RMIN, QK_RDELTA, Q4K_NSTEP, levels + g * BLOCK, &m)
                       : qkx2<NMAX>(xg, w, Q5K_RMIN, QK_RDELTA, Q5K_NSTEP, levels + g * BLOCK, &m);
    }
    scales[g] = s;
    mins[g] = -m;
}

// ggml's get_scale_min_k4
static __device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int* d, int* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// a thread per super-block: the group codes and the f16 scale and min, then each value's level against them
template <int NMAX>
static __global__ void kq_super(const float* x, const float* imatrix, int64_t supers, uint8_t* levels,
                                const float* scales, const float* mins, const float* sw, uint8_t* out) {
    const int64_t sb = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (sb >= supers) return;
    const float* xs = x + sb * QK_K;
    const float* sc = scales + sb * GROUPS;
    const float* mn = mins + sb * GROUPS;
    uint8_t* l = levels + sb * QK_K;
    uint8_t ls[GROUPS], lm[GROUPS];
    float d_block, m_block;
    if (imatrix) {
        d_block = qp_quants<GROUPS, CODE_MAX>(sc, sw + sb * GROUPS, ls);
        m_block = qp_quants<GROUPS, CODE_MAX>(mn, sw + sb * GROUPS, lm);
        // Q5_K clamps the codes; Q4_K stores them as they are
        if (NMAX == 31)
            for (int j = 0; j < GROUPS; ++j) {
                ls[j] = ls[j] < CODE_MAX ? ls[j] : CODE_MAX;
                lm[j] = lm[j] < CODE_MAX ? lm[j] : CODE_MAX;
            }
    } else {
        float max_scale = 0.0f, max_min = 0.0f;
        for (int j = 0; j < GROUPS; ++j) {
            max_scale = fmaxf(sc[j], max_scale);
            max_min = fmaxf(mn[j], max_min);
        }
        const float inv_scale = max_scale > 0.0f ? __fdiv_rn((float)CODE_MAX, max_scale) : 0.0f;
        const float inv_min = max_min > 0.0f ? __fdiv_rn((float)CODE_MAX, max_min) : 0.0f;
        for (int j = 0; j < GROUPS; ++j) {
            ls[j] = (uint8_t)min(nearest_int_fma(inv_scale, sc[j]), CODE_MAX);
            lm[j] = (uint8_t)min(nearest_int_fma(inv_min, mn[j]), CODE_MAX);
        }
        d_block = __fdiv_rn(max_scale, (float)CODE_MAX);
        m_block = __fdiv_rn(max_min, (float)CODE_MAX);
    }
    uint8_t* o = out + sb * (NMAX == 15 ? Q4_K_BYTES : Q5_K_BYTES);
    uint8_t* q = o + 4;
    for (int j = 0; j < K_SCALE_BYTES; ++j) q[j] = 0;
    for (int j = 0; j < GROUPS; ++j) {
        if (j < 4) {
            q[j] = ls[j];
            q[j + 4] = lm[j];
        } else {
            q[j + 4] = (uint8_t)((ls[j] & 0xf) | ((lm[j] & 0xf) << 4));
            q[j - 4] |= (uint8_t)((ls[j] >> 4) << 6);
            q[j] |= (uint8_t)((lm[j] >> 4) << 6);
        }
    }
    const uint16_t dh = to_f16_bits(d_block), mh = to_f16_bits(m_block);
    o[0] = (uint8_t)dh;
    o[1] = (uint8_t)(dh >> 8);
    o[2] = (uint8_t)mh;
    o[3] = (uint8_t)(mh >> 8);
    const float df = f16_value(dh), mf = f16_value(mh);
    for (int j = 0; j < GROUPS; ++j) {
        int s, m;
        scale_min_k4(j, q, &s, &m);
        const float d = __fmul_rn(df, (float)s);
        if (d == 0.0f) continue;
        const float dm = __fmul_rn(mf, (float)m);
        for (int i = 0; i < BLOCK; ++i) {
            const int v = nearest_int(__fdiv_rn(__fadd_rn(xs[BLOCK * j + i], dm), d));
            l[BLOCK * j + i] = (uint8_t)(v < 0 ? 0 : (v > NMAX ? NMAX : v));
        }
    }
    if (NMAX == 15) {
        uint8_t* qs = o + 4 + K_SCALE_BYTES;
        for (int j = 0; j < QK_K; j += 64)
            for (int i = 0; i < 32; ++i) qs[j / 2 + i] = (uint8_t)(l[j + i] | (l[j + i + 32] << 4));
    } else {
        uint8_t* qh = o + 4 + K_SCALE_BYTES;
        uint8_t* ql = qh + QK_K / 8;
        for (int i = 0; i < QK_K / 8; ++i) qh[i] = 0;
        uint8_t m1 = 1, m2 = 2;
        for (int n = 0; n < QK_K; n += 64) {
            for (int j = 0; j < 32; ++j) {
                uint8_t l1 = l[n + j], l2 = l[n + j + 32];
                if (l1 > 15) {
                    l1 -= 16;
                    qh[j] |= m1;
                }
                if (l2 > 15) {
                    l2 -= 16;
                    qh[j] |= m2;
                }
                ql[n / 2 + j] = (uint8_t)(l1 | (l2 << 4));
            }
            m1 <<= 2;
            m2 <<= 2;
        }
    }
}

template <int NMAX>
static int launch_kq(const void* source, int dtype, float* x, const float* imatrix, int64_t rows_per_imatrix,
                     int64_t rows, int cols, float* weights, float* terms, uint8_t* out, cudaStream_t stream) {
    const int64_t values = rows * cols;
    const int64_t groups = values / BLOCK;
    // scratch: the group scales, mins and weight sums in `weights`, a level a value in `terms`
    float* scales = weights;
    float* mins = weights + groups;
    float* sw = weights + 2 * groups;
    uint8_t* levels = (uint8_t*)terms;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    kq_group<NMAX><<<grid(groups), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, groups, cols, levels, scales,
                                                         mins, sw);
    kq_super<NMAX><<<grid(values / QK_K), THREADS, 0, stream>>>(x, imatrix, values / QK_K, levels, scales, mins, sw,
                                                                 out);
    return (int)cudaGetLastError();
}

// as launch_iq4_ks_quantize, for Q4_K (`weights` and `terms` scratch; `scales`, `shifted` and `row_d` unused)
extern "C" int launch_q4_k_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                    int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                    float* scales, uint8_t* shifted, float* row_d, uint8_t* out, cudaStream_t stream) {
    (void)scales;
    (void)shifted;
    (void)row_d;
    return launch_kq<15>(source, dtype, x, imatrix, rows_per_imatrix, rows, cols, weights, terms, out, stream);
}

// as launch_q4_k_quantize, for Q5_K
extern "C" int launch_q5_k_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                    int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                    float* scales, uint8_t* shifted, float* row_d, uint8_t* out, cudaStream_t stream) {
    (void)scales;
    (void)shifted;
    (void)row_d;
    return launch_kq<31>(source, dtype, x, imatrix, rows_per_imatrix, rows, cols, weights, terms, out, stream);
}

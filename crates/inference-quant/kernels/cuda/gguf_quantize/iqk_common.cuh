// Shared tables and helpers for ik_llama.cpp's table IQ*K / IQ*KS / IQ*KL quantizers on the GPU.
// Byte-for-byte port of the shared helpers in crates/inference-quant/src/gguf/iqk_quantize.rs.
#pragma once
#include "iq4k_common.cuh"

#define IQ2_K_EPS 1e-16f
#define IQ2_KS_EPS 1e-14f

static __constant__ int8_t kIQ2NL[8] = {-31, -13, 1, 17, -26, -8, 6, 22};

static __constant__ int8_t kIQ3NL[16] = {-63, -40, -23, -10, 1, 13, 28, 47, -59, -36, -19, -6, 5, 17, 32, 51};

static __constant__ int8_t kIQ3NLIndex[111] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 9,
    9, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 10, 10, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 11, 11, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 12, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 13, 13, 6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 14, 14, 7, 7, 7, 7, 7, 7, 7, 7, 7};

static __constant__ uint8_t kSimpleIQ3NL[128] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6};

static __constant__ int8_t kIQ5NL[64] = {
    -126, -114, -103, -92, -83, -74, -65, -57, -50, -43, -36, -30, -24, -18, -12, -6,
    -1,   5,    11,   17,  23,  29,  36,  43,  51,  59,  68,  77,  87,  97,  109, 121,
    -124, -112, -101, -90, -81, -72, -63, -55, -48, -41, -34, -28, -22, -16, -10, -4,
    1,    7,    13,   19,  25,  31,  38,  45,  53,  61,  70,  79,  89,  99,  111, 123};

static __constant__ uint8_t kIQ5NLIndex[247] = {
    0, 0, 0, 0, 0, 0, 32, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 33, 33, 2, 2, 2, 2, 2, 2, 2, 2, 2, 34, 34,
    3, 3, 3, 3, 3, 3, 3, 3, 35, 35, 4, 4, 4, 4, 4, 4, 4, 36, 36, 5, 5, 5, 5, 5, 5, 5, 37, 37, 6, 6,
    6, 6, 6, 6, 6, 38, 7, 7, 7, 7, 7, 7, 39, 39, 8, 8, 8, 8, 8, 40, 40, 9, 9, 9, 9, 9, 41, 41, 10,
    10, 10, 10, 10, 42, 11, 11, 11, 11, 11, 43, 12, 12, 12, 12, 12, 44, 13, 13, 13, 13, 13, 45, 14,
    14, 14, 14, 14, 46, 15, 15, 15, 15, 47, 47, 16, 16, 16, 16, 48, 17, 17, 17, 17, 17, 49, 18, 18,
    18, 18, 18, 50, 19, 19, 19, 19, 19, 51, 20, 20, 20, 20, 20, 52, 21, 21, 21, 21, 21, 53, 53, 22,
    22, 22, 22, 22, 54, 54, 23, 23, 23, 23, 23, 23, 55, 24, 24, 24, 24, 24, 24, 24, 56, 25, 25, 25,
    25, 25, 25, 25, 57, 57, 26, 26, 26, 26, 26, 26, 26, 58, 58, 27, 27, 27, 27, 27, 27, 27, 27, 59,
    28, 28, 28, 28, 28, 28, 28, 28, 28, 60, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 61, 30, 30, 30,
    30, 30, 30, 30, 30, 30, 30, 30, 62, 31, 31, 31, 31, 31};

static __constant__ uint8_t kSimpleIQ5NL[241] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6,
    6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10,
    10, 10, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14,
    14, 14, 15, 15, 15, 15, 15, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18,
    18, 19, 19, 19, 19, 19, 19, 20, 20, 20, 20, 20, 20, 21, 21, 21, 21, 21, 21, 21, 22, 22, 22, 22,
    22, 22, 22, 23, 23, 23, 23, 23, 23, 23, 23, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25,
    25, 25, 25, 25, 26, 26, 26, 26, 26, 26, 26, 26, 26, 27, 27, 27, 27, 27, 27, 27, 27, 27, 27, 28,
    28, 28, 28, 28, 28, 28, 28, 28, 28, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 29, 30, 30, 30,
    30, 30, 30};

static __constant__ int8_t kIQ6NL[128] = {
    -127, -121, -115, -109, -104, -98, -93, -88, -84, -79, -74, -70, -66, -62, -58, -54,
    -51,  -47,  -44,  -40,  -37,  -34, -31, -28, -25, -22, -19, -16, -13, -11, -8,  -5,
    -2,   0,    3,    6,    9,    12,  14,  17,  20,  23,  27,  30,  33,  36,  40,  44,
    47,   51,   55,   59,   63,   68,  72,  77,  82,  87,  92,  98,  103, 109, 115, 121,
    -126, -120, -114, -108, -103, -97, -92, -87, -83, -78, -73, -69, -65, -61, -57, -53,
    -50,  -46,  -43,  -39,  -36,  -33, -30, -27, -24, -21, -18, -15, -12, -10, -7,  -4,
    -1,   1,    4,    7,    10,   13,  15,  18,  21,  24,  28,  31,  34,  37,  41,  45,
    48,   52,   56,   60,   64,   69,  73,  78,  83,  88,  93,  99,  104, 110, 116, 122};

static __constant__ uint8_t kIQ6NLIndex[249] = {
    0, 0, 0, 64, 1, 1, 1, 1, 1, 65, 2, 2, 2, 2, 2, 66, 3, 3, 3, 3, 67, 67, 4, 4, 4, 4, 68, 5, 5, 5,
    5, 69, 69, 6, 6, 6, 70, 70, 7, 7, 7, 71, 8, 8, 8, 72, 72, 9, 9, 9, 73, 73, 10, 10, 10, 74, 11,
    11, 11, 75, 12, 12, 12, 76, 13, 13, 13, 77, 14, 14, 14, 78, 15, 15, 79, 79, 16, 16, 80, 17, 17,
    81, 81, 18, 18, 82, 19, 19, 83, 83, 20, 84, 84, 21, 85, 85, 22, 86, 86, 23, 87, 87, 24, 88, 88,
    25, 89, 89, 26, 90, 90, 27, 91, 91, 28, 92, 29, 93, 93, 30, 94, 94, 31, 95, 95, 32, 96, 33, 97,
    97, 34, 98, 98, 35, 99, 99, 36, 100, 100, 37, 101, 38, 102, 102, 39, 103, 103, 40, 104, 104,
    41, 41, 105, 42, 42, 106, 106, 43, 107, 107, 44, 108, 108, 45, 45, 109, 46, 46, 46, 110, 47,
    47, 111, 111, 48, 48, 112, 49, 49, 49, 113, 50, 50, 50, 114, 51, 51, 51, 115, 52, 52, 52, 116,
    116, 53, 53, 53, 117, 54, 54, 54, 118, 118, 55, 55, 55, 119, 119, 56, 56, 56, 120, 120, 57, 57,
    57, 121, 121, 58, 58, 58, 58, 122, 59, 59, 59, 59, 123, 123, 60, 60, 60, 60, 124, 61, 61, 61,
    61, 61, 125, 62, 62, 62, 62, 62, 126, 63, 63, 63};

static __constant__ uint8_t kSimpleIQ6NL[249] = {
    0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5, 5,
    5, 5, 6, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11,
    12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 16, 16, 16, 16, 17, 17, 17, 18, 18,
    18, 18, 19, 19, 19, 20, 20, 20, 21, 21, 21, 22, 22, 22, 23, 23, 23, 24, 24, 24, 25, 25, 25, 26,
    26, 26, 27, 27, 27, 28, 28, 29, 29, 29, 30, 30, 30, 31, 31, 31, 32, 32, 33, 33, 33, 34, 34, 34,
    35, 35, 35, 36, 36, 36, 37, 37, 38, 38, 38, 39, 39, 39, 40, 40, 40, 41, 41, 41, 41, 42, 42, 42,
    43, 43, 43, 44, 44, 44, 45, 45, 45, 45, 46, 46, 46, 46, 47, 47, 47, 48, 48, 48, 48, 49, 49, 49,
    49, 50, 50, 50, 50, 51, 51, 51, 51, 52, 52, 52, 52, 52, 53, 53, 53, 53, 54, 54, 54, 54, 54, 55,
    55, 55, 55, 55, 56, 56, 56, 56, 56, 57, 57, 57, 57, 57, 58, 58, 58, 58, 58, 58, 59, 59, 59, 59,
    59, 60, 60, 60, 60, 60, 60, 61, 61, 61, 61, 61, 61, 62, 62, 62, 62, 62, 62, 63};

static __device__ __forceinline__ int nearest_int_fused_dev(float a, float b) {
    return (__float_as_int(__fmaf_rn(a, b, ROUNDING_MAGIC)) & 0x007fffff) - 0x00400000;
}

static __device__ __forceinline__ float hsum8_f32(const float v[LANES]) {
    float r0 = __fadd_rn(v[0], v[4]);
    float r1 = __fadd_rn(v[1], v[5]);
    float r2 = __fadd_rn(v[2], v[6]);
    float r3 = __fadd_rn(v[3], v[7]);
    return __fadd_rn(__fadd_rn(r0, r2), __fadd_rn(r1, r3));
}

template <bool FUSED>
static __device__ __forceinline__ float iqk_sum_sq(const float* x, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s = FUSED ? __fmaf_rn(x[i], x[i], s) : __fadd_rn(s, __fmul_rn(x[i], x[i]));
    return s;
}

// `QHelper::row_weights` for a single block of `blk` values
static __device__ __forceinline__ bool iqk_keep_imatrix_block(const float* xb, const float* qw, int blk) {
    const float floor = __fmul_rn(__fmul_rn((float)blk, IMATRIX_EPS), IMATRIX_EPS);
    float sumw2 = 0.0f, sumx2 = 0.0f, sumwx = 0.0f;
    for (int j = 0; j < blk; ++j) {
        sumw2 = __fmaf_rn(qw[j], qw[j], sumw2);
        sumx2 = __fmaf_rn(xb[j], xb[j], sumx2);
        sumwx = __fmaf_rn(qw[j], fabsf(xb[j]), sumwx);
    }
    return sumw2 > floor && sumx2 > floor && sumwx > floor;
}

static __device__ __forceinline__ void iqk_fill_weights_q(const float* xb, const float* qw, int blk, float s2,
                                                          bool use_sigma2_quarter, float* w) {
    if (qw) {
        const bool keep = iqk_keep_imatrix_block(xb, qw, blk);
        for (int j = 0; j < blk; ++j) {
            w[j] = __fmul_rn(keep ? qw[j] : IMATRIX_EPS, __fsqrt_rn(__fmaf_rn(xb[j], xb[j], s2)));
        }
    } else if (use_sigma2_quarter) {
        const float q = __fmul_rn(0.25f, s2);
        for (int j = 0; j < blk; ++j) w[j] = __fmaf_rn(xb[j], xb[j], q);
    } else {
        for (int j = 0; j < blk; ++j) w[j] = __fmul_rn(xb[j], xb[j]);
    }
}

// ik's `make_qx_quants`: returns scale `d`, and writes `l + nmax` into `out_l` when non-null
static __device__ float iqk_make_qx_scale(int nmax, const float* x, const float* qw, int n, int8_t* out_l = nullptr) {
    float max = 0.0f, amax = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float av = fabsf(x[i]);
        if (av > amax) { amax = av; max = x[i]; }
    }
    if (amax == 0.0f) {
        if (out_l) for (int i = 0; i < n; ++i) out_l[i] = 0;
        return 0.0f;
    }
    float iscale = __fdiv_rn(-(float)nmax, max);
    float sumlx = 0.0f, suml2 = 0.0f;
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(__fmul_rn(iscale, x[i]));
        l = l < -nmax ? -nmax : (l > nmax - 1 ? nmax - 1 : l);
        if (out_l) out_l[i] = (int8_t)(l + nmax);
        const float lf = (float)l;
        sumlx = __fmaf_rn(__fmul_rn(qw[i], x[i]), lf, sumlx);
        suml2 = __fmaf_rn(__fmul_rn(qw[i], lf), lf, suml2);
    }
    float scale = suml2 != 0.0f ? __fdiv_rn(sumlx, suml2) : 0.0f;
    float best = __fmul_rn(scale, sumlx);
    for (int is = -9; is <= 9; ++is) {
        if (is == 0) continue;
        iscale = __fdiv_rn(-__fmaf_rn(0.1f, (float)is, (float)nmax), max);
        sumlx = 0.0f; suml2 = 0.0f;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(__fmul_rn(iscale, x[i]));
            l = l < -nmax ? -nmax : (l > nmax - 1 ? nmax - 1 : l);
            const float lf = (float)l;
            sumlx = __fmaf_rn(__fmul_rn(qw[i], x[i]), lf, sumlx);
            suml2 = __fmaf_rn(__fmul_rn(qw[i], lf), lf, suml2);
        }
        if (suml2 > 0.0f && __fmul_rn(sumlx, sumlx) > __fmul_rn(best, suml2)) {
            scale = __fdiv_rn(sumlx, suml2);
            best = __fmul_rn(scale, sumlx);
            if (out_l) {
                for (int i = 0; i < n; ++i) {
                    int l = nearest_int(__fmul_rn(iscale, x[i]));
                    l = l < -nmax ? -nmax : (l > nmax - 1 ? nmax - 1 : l);
                    out_l[i] = (int8_t)(l + nmax);
                }
            }
        }
    }
    return scale;
}

static __device__ __forceinline__ int iqk_best_index_iq2nl(const int8_t* values, float x) {
    int idx = x < (float)values[1] ? 0 : (x > (float)values[2] ? 2 : 1);
    return __fsub_rn(x, (float)values[idx]) < __fsub_rn((float)values[idx + 1], x) ? idx : idx + 1;
}

static __device__ __forceinline__ int iqk_best_index_iq3nl(const int8_t* values, float x) {
    int ix = (int)x - (int)values[0];
    if (ix < 0 || ix >= 111) return ix < 0 ? 0 : 7;
    ix = (int)kIQ3NLIndex[ix];
    if (ix < 8) return ix;
    float lo = (float)values[ix - 8], hi = (float)values[ix - 7];
    return __fsub_rn(x, lo) < __fsub_rn(hi, x) ? ix - 8 : ix - 7;
}

static __device__ __forceinline__ int iqk_best_index_iq5nl(const int8_t* values, float x) {
    int ix = (int)x - (int)values[0];
    if (ix < 0 || ix >= 247) return ix < 0 ? 0 : 31;
    ix = (int)kIQ5NLIndex[ix];
    if (ix < 32) return ix;
    float lo = (float)values[ix - 32], hi = (float)values[ix - 31];
    return __fsub_rn(x, lo) < __fsub_rn(hi, x) ? ix - 32 : ix - 31;
}

static __device__ __forceinline__ int iqk_best_index_iq6nl(const int8_t* values, float x) {
    int ix = (int)__fsub_rn(x, (float)values[0]);
    if (ix < 0 || ix >= 249) return ix < 0 ? 0 : 63;
    ix = (int)kIQ6NLIndex[ix];
    if (ix < 64) return ix;
    float lo = (float)values[ix - 64], hi = (float)values[ix - 63];
    return __fsub_rn(x, lo) < __fsub_rn(hi, x) ? ix - 64 : ix - 63;
}

// `simple_values` from iqk_quantize.rs: `values_len` is the number of valid entries including the extra slot
static __device__ __forceinline__ void iqk_simple_pair(float id, float x, const float* values, const uint8_t* table,
                                                       int table_len, float* qp, float* qm) {
    const float v = __fmul_rn(id, x);
    const int v0i = (int)values[0];
    int ixp = (int)v - v0i;
    ixp = ixp < 0 ? 0 : (ixp >= table_len ? table_len - 1 : ixp);
    int t0 = (int)table[ixp];
    float c0 = values[t0], c1 = values[t0 + 1];
    *qp = __fsub_rn(v, c0) < __fsub_rn(c1, v) ? c0 : c1;

    const float vn = -v;
    int ixn = (int)vn - v0i;
    ixn = ixn < 0 ? 0 : (ixn >= table_len ? table_len - 1 : ixn);
    t0 = (int)table[ixn];
    c0 = values[t0]; c1 = values[t0 + 1];
    *qm = __fsub_rn(vn, c0) < __fsub_rn(c1, vn) ? c0 : c1;
}

static __device__ bool iqk_eval_block(float id, const float* xb, const float* w, int n, const float* values,
                                      const uint8_t* table, int table_len, float* d, float* best) {
    float l0[LANES] = {0}, l1[LANES] = {0}, l2[LANES] = {0}, l3[LANES] = {0};
    for (int i = 0; i < n / LANES; ++i) {
        for (int l = 0; l < LANES; ++l) {
            const int j = LANES * i + l;
            float qp, qm;
            iqk_simple_pair(id, xb[j], values, table, table_len, &qp, &qm);
            const float wp = __fmul_rn(w[j], qp);
            const float wm = __fmul_rn(w[j], qm);
            l0[l] = __fmaf_rn(wp, xb[j], l0[l]);
            l1[l] = __fmaf_rn(wp, qp, l1[l]);
            l2[l] = __fmaf_rn(wm, xb[j], l2[l]);
            l3[l] = __fmaf_rn(wm, qm, l3[l]);
        }
    }
    const float sqx_p = hsum8_f32(l0), sq2_p = hsum8_f32(l1);
    const float sqx_m = hsum8_f32(l2), sq2_m = hsum8_f32(l3);
    bool updated = false;
    if (sq2_p > 0.0f && __fmul_rn(sqx_p, sqx_p) > __fmul_rn(sq2_p, *best)) {
        *d = __fdiv_rn(sqx_p, sq2_p);
        *best = __fmul_rn(*d, sqx_p);
        updated = true;
    }
    if (sq2_m > 0.0f && __fmul_rn(sqx_m, sqx_m) > __fmul_rn(sq2_m, *best)) {
        *d = __fdiv_rn(sqx_m, sq2_m);
        *best = __fmul_rn(*d, sqx_m);
        updated = true;
    }
    return updated;
}

static __device__ float iqk_find_best_scale(const float* values, const float* shifted, const uint8_t* table,
                                            int table_len, const float* xb, const float* w, int n, float max,
                                            int tries, float step, bool* is_shifted_out) {
    const float v0 = values[0];
    float d = __fdiv_rn(-max, v0);
    float best = 0.0f;
    bool is_shifted = false;
    iqk_eval_block(__fdiv_rn(1.0f, d), xb, w, n, values, table, table_len, &d, &best);
    for (int itry = -tries; itry <= tries; ++itry) {
        float id = __fdiv_rn(__fmaf_rn(step, (float)itry, v0), max);
        if (iqk_eval_block(id, xb, w, n, values, table, table_len, &d, &best)) is_shifted = false;
        id = __fdiv_rn(__fmaf_rn(step, (float)itry, shifted[0]), max);
        if (iqk_eval_block(id, xb, w, n, shifted, table, table_len, &d, &best)) is_shifted = true;
    }
    *is_shifted_out = is_shifted;
    return d;
}

static __device__ __forceinline__ void write_f16_le(uint8_t* dst, float v) {
    const uint16_t h = to_f16_bits(v);
    dst[0] = (uint8_t)h;
    dst[1] = (uint8_t)(h >> 8);
}

static __device__ __forceinline__ void write_u16_le(uint8_t* dst, uint16_t v) {
    dst[0] = (uint8_t)v;
    dst[1] = (uint8_t)(v >> 8);
}

static __device__ __forceinline__ void write_f32_le(uint8_t* dst, float v) {
    const uint32_t b = __float_as_uint(v);
    dst[0] = (uint8_t)b;
    dst[1] = (uint8_t)(b >> 8);
    dst[2] = (uint8_t)(b >> 16);
    dst[3] = (uint8_t)(b >> 24);
}

// 32-value block `b` of rows of `cols`: its values, its super-block's and its importances (null without an imatrix)
struct RowBlock {
    const float* xb;
    const float* xbl;
    const float* qw;
};

static __device__ __forceinline__ RowBlock row_block(const float* x, const float* imatrix, int64_t rows_per_imatrix,
                                                     int cols, int64_t b) {
    const int64_t row = b / (cols / BLOCK);
    const int ib = (int)(b % (cols / BLOCK));
    const float* xrow = x + row * cols;
    return {xrow + ib * BLOCK, xrow + ib / (QK_K / BLOCK) * QK_K,
            imatrix ? imatrix + row / rows_per_imatrix * cols + ib * BLOCK : nullptr};
}

// the largest magnitude of `n` values, and into `max` the first value that has it
static __device__ __forceinline__ float iqk_first_max(const float* xb, int n, float* max) {
    float amax = 0.0f;
    *max = 0.0f;
    for (int j = 0; j < n; ++j) {
        const float av = fabsf(xb[j]);
        if (av > amax) { amax = av; *max = xb[j]; }
    }
    return amax;
}

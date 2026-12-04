// ik_llama.cpp's make_qx_quants (rmse_type 1, with weights) on the GPU, byte for byte the CPU port in utils.rs, for
// the block quantizers that search a scale per block of N values over levels -NMAX..NMAX-1.
#pragma once
#include "iq4k_common.cuh"

#define QX_TRIES 9
#define GROUP_MAX_EPS 1e-15f
// the NaN x86's FMA returns for inf * 0 (the "indefinite"), whose bits the scale rounding reads
#define X86_NAN_BITS 0xffc00000u

// ggml's nearest_int(a * b), the product fused into the rounding add as ik_llama.cpp's build fuses it
static __device__ __forceinline__ int nearest_int_fma(float a, float b) {
    const float v = __fmaf_rn(a, b, ROUNDING_MAGIC);
    const unsigned bits = isnan(v) ? X86_NAN_BITS : __float_as_uint(v);
    return (int)(bits & 0x007fffffu) - 0x00400000;
}

template <int NMAX>
static __device__ __forceinline__ int qx_level(float iscale, float v) {
    const int l = nearest_int_fma(iscale, v);
    return l < -NMAX ? -NMAX : (l > NMAX - 1 ? NMAX - 1 : l);
}

// a scale's weighted sums of l * x and l^2: fused as the first pass's are, or each product rounded as the tries' are
template <int N, int NMAX, bool FUSED>
static __device__ void qx_sums(const float* x, const float* w, float iscale, float* sumlx, float* suml2) {
    float sx = 0.0f, s2 = 0.0f;
    for (int i = 0; i < N; ++i) {
        const float l = (float)qx_level<NMAX>(iscale, x[i]);
        if (FUSED) {
            sx = __fmaf_rn(__fmul_rn(w[i], x[i]), l, sx);
            s2 = __fmaf_rn(__fmul_rn(w[i], l), l, s2);
        } else {
            sx = __fadd_rn(__fmul_rn(__fmul_rn(w[i], x[i]), l), sx);
            s2 = __fadd_rn(__fmul_rn(__fmul_rn(w[i], l), l), s2);
        }
    }
    *sumlx = sx;
    *suml2 = s2;
}

// ik_llama.cpp's make_qx_quants(N, NMAX, x, L, 1, qw): the max scale and its nudges from both ends, then single levels
// moved a step along the largest weighted gradient while the fit improves
template <int N, int NMAX>
static __device__ float qx_scale(const float* x, const float* w, int8_t* ls) {
    float max = 0.0f, amax = 0.0f;
    for (int i = 0; i < N; ++i) {
        if (fabsf(x[i]) > amax) {
            amax = fabsf(x[i]);
            max = x[i];
        }
    }
    if (amax < GROUP_MAX_EPS) {
        for (int i = 0; i < N; ++i) ls[i] = 0;
        return 0.0f;
    }
    float iscale = __fdiv_rn(-(float)NMAX, max);
    float sumlx, suml2;
    qx_sums<N, NMAX, true>(x, w, iscale, &sumlx, &suml2);
    for (int i = 0; i < N; ++i) ls[i] = (int8_t)(NMAX + qx_level<NMAX>(iscale, x[i]));
    float scale = suml2 != 0.0f ? __fdiv_rn(sumlx, suml2) : 0.0f;
    float best = __fmul_rn(scale, sumlx);
    float best_sumlx = sumlx, best_suml2 = suml2;
    for (int is = -QX_TRIES; is <= QX_TRIES; ++is) {
        const float tenths = (float)is;
        const float tries[2] = {__fdiv_rn(-__fmaf_rn(0.1f, tenths, (float)NMAX), max),
                                __fdiv_rn(__fmaf_rn(0.1f, tenths, (float)(NMAX - 1)), max)};
        for (int c = 0; c < 2; ++c) {
            iscale = tries[c];
            qx_sums<N, NMAX, false>(x, w, iscale, &sumlx, &suml2);
            if (suml2 > 0.0f && __fmul_rn(sumlx, sumlx) > __fmul_rn(best, suml2)) {
                for (int i = 0; i < N; ++i) ls[i] = (int8_t)(NMAX + qx_level<NMAX>(iscale, x[i]));
                scale = __fdiv_rn(sumlx, suml2);
                best = __fmul_rn(scale, sumlx);
                best_sumlx = sumlx;
                best_suml2 = suml2;
            }
        }
    }
    sumlx = best_sumlx;
    suml2 = best_suml2;
    for (int step = 0; step < N * (2 * NMAX - 1); ++step) {
        float abs_gmax = 0.0f, gmax = 0.0f;
        int best_j = -1;
        for (int j = 0; j < N; ++j) {
            const int l = ls[j] - NMAX;
            const float g = __fmul_rn(__fmul_rn(scale, w[j]), __fmaf_rn(-scale, (float)l, x[j]));
            const bool movable = (g > 0.0f && l < NMAX - 1) || (g < 0.0f && l > -NMAX);
            if (movable && fabsf(g) > abs_gmax) {
                abs_gmax = fabsf(g);
                gmax = g;
                best_j = j;
            }
        }
        if (best_j < 0) break;
        const float wj = w[best_j];
        int l = ls[best_j] - NMAX;
        float new_sumlx, new_suml2;
        if (gmax > 0.0f) {
            ++l;
            new_sumlx = __fadd_rn(sumlx, __fmul_rn(wj, x[best_j]));
            new_suml2 = __fmaf_rn(wj, (float)(2 * l - 1), suml2);
        } else {
            --l;
            new_sumlx = __fsub_rn(sumlx, __fmul_rn(wj, x[best_j]));
            new_suml2 = __fmaf_rn(-wj, (float)(2 * l + 1), suml2);
        }
        if (new_suml2 > 0.0f && __fmul_rn(new_sumlx, new_sumlx) > __fmul_rn(best, new_suml2)) {
            sumlx = new_sumlx;
            suml2 = new_suml2;
            scale = __fdiv_rn(sumlx, suml2);
            best = __fmul_rn(scale, sumlx);
            ls[best_j] = (int8_t)(l + NMAX);
        } else {
            break;
        }
    }
    return scale;
}


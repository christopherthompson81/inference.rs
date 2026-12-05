// ik_llama.cpp's scale-and-min searches on the GPU, byte for byte the CPU ports in utils.rs: make_qkx3_quants (with
// weights, its sums in f64), shared by the 32-value types with a min (Q4_1, Q5_1) and the K-quants' groups.
#pragma once
#include "qx_quants.cuh"

#define QKX_FLAT_RANGE 1e-10f
// QKX3_SEARCH: scales from rmin in steps of rdelta past the min-max one, scored by squared error
#define QKX3_RMIN -0.9f
#define QKX3_RDELTA 0.05f
#define QKX3_NSTEP 36

// ik_llama.cpp's f64 `a * b - c * d`, the first product fused
static __device__ __forceinline__ double msub64(double a, double b, double c, double d) {
    return __fma_rn(a, b, -__dmul_rn(c, d));
}

// the weighted fit gain, 2 s sum_xl + 2 m sum_x - 2 s m sum_l - s^2 sum_l2 - m^2 sum_w
static __device__ __forceinline__ double qkx_gain(double s, double m, double sum_l, double sum_l2, double sum_xl,
                                                  double sum_x, double sum_w) {
    double g = __fma_rn(__dmul_rn(2.0, m), sum_x, __dmul_rn(__dmul_rn(2.0, s), sum_xl));
    g = __fma_rn(__dmul_rn(__dmul_rn(-2.0, s), m), sum_l, g);
    g = __fma_rn(__dmul_rn(-s, s), sum_l2, g);
    return __fma_rn(__dmul_rn(-m, m), sum_w, g);
}

// ik_llama.cpp's make_qkx3_quants(NMAX, x, w): a min and scale over levels 0..NMAX, searched over QKX3's scales, then
// single levels moved while the fit gains; returns the scale, the min into `min_out` (as the CPU's negated second)
template <int NMAX>
static __device__ float qkx3(const float* x, const float* w, uint8_t* l, float* min_out) {
    uint8_t laux[BLOCK];
    float min = x[0], max = x[0];
    double sum_w = (double)w[0];
    double sum_x = __dmul_rn(sum_w, (double)x[0]);
    double sum_x2 = __dmul_rn(__dmul_rn(sum_w, (double)x[0]), (double)x[0]);
    for (int i = 1; i < BLOCK; ++i) {
        min = fminf(min, x[i]);
        max = fmaxf(max, x[i]);
        const double wi = (double)w[i];
        const double wx = __dmul_rn(wi, (double)x[i]);
        sum_w = __dadd_rn(sum_w, wi);
        sum_x = __dadd_rn(sum_x, wx);
        sum_x2 = __fma_rn(wx, (double)x[i], sum_x2);
    }
    if (min > 0.0f) min = 0.0f;
    if (__fsub_rn(max, min) < QKX_FLAT_RANGE) {
        for (int i = 0; i < BLOCK; ++i) l[i] = 0;
        *min_out = min;
        return 0.0f;
    }
    float iscale = __fdiv_rn((float)NMAX, __fsub_rn(max, min));
    float scale = __fdiv_rn(1.0f, iscale);
    double best_mad = 0.0;
    for (int i = 0; i < BLOCK; ++i) {
        int li = nearest_int_fma(iscale, __fsub_rn(x[i], min));
        li = li < 0 ? 0 : (li > NMAX ? NMAX : li);
        l[i] = (uint8_t)li;
        const double diff = __dsub_rn(__fma_rn((double)scale, (double)li, (double)min), (double)x[i]);
        best_mad = __fma_rn((double)w[i], __dmul_rn(diff, diff), best_mad);
    }
    for (int is = 0; is <= QKX3_NSTEP; ++is) {
        iscale = __fdiv_rn(__fadd_rn(__fmaf_rn(QKX3_RDELTA, (float)is, QKX3_RMIN), (float)NMAX), __fsub_rn(max, min));
        double sum_l = 0.0, sum_l2 = 0.0, sum_xl = 0.0;
        for (int i = 0; i < BLOCK; ++i) {
            int li = nearest_int_fma(iscale, __fsub_rn(x[i], min));
            li = li < 0 ? 0 : (li > NMAX ? NMAX : li);
            laux[i] = (uint8_t)li;
            const double wl = __dmul_rn((double)w[i], (double)li);
            sum_l = __dadd_rn(sum_l, wl);
            sum_l2 = __fma_rn(wl, (double)li, sum_l2);
            sum_xl = __fma_rn(wl, (double)x[i], sum_xl);
        }
        const double d = msub64(sum_w, sum_l2, sum_l, sum_l);
        if (d > 0.0) {
            double this_scale = __ddiv_rn(-msub64(sum_x, sum_l, sum_w, sum_xl), d);
            double this_min = __ddiv_rn(msub64(sum_l2, sum_x, sum_l, sum_xl), d);
            if (this_min > 0.0) {
                this_min = 0.0;
                this_scale = __ddiv_rn(sum_xl, sum_l2);
            }
            double m = __fma_rn(__dmul_rn(-2.0, this_scale), sum_xl, sum_x2);
            m = __fma_rn(__dmul_rn(-2.0, this_min), sum_x, m);
            m = __fma_rn(__dmul_rn(__dmul_rn(2.0, this_scale), this_min), sum_l, m);
            m = __fma_rn(__dmul_rn(this_scale, this_scale), sum_l2, m);
            m = __fma_rn(__dmul_rn(this_min, this_min), sum_w, m);
            if (m < best_mad) {
                for (int i = 0; i < BLOCK; ++i) l[i] = laux[i];
                best_mad = m;
                scale = (float)this_scale;
                min = (float)this_min;
            }
        }
    }
    double sum_l = 0.0, sum_l2 = 0.0, sum_xl = 0.0;
    for (int i = 0; i < BLOCK; ++i) {
        const double li = (double)l[i];
        const double wl = __dmul_rn((double)w[i], li);
        sum_l = __dadd_rn(sum_l, wl);
        sum_l2 = __fma_rn(wl, li, sum_l2);
        sum_xl = __fma_rn(wl, (double)x[i], sum_xl);
    }
    double best = qkx_gain((double)scale, (double)min, sum_l, sum_l2, sum_xl, sum_x, sum_w);
    int last_j = -1, last_dir = 0;
    for (int step = 0; step < NMAX * BLOCK; ++step) {
        float gmax = 0.0f;
        int best_j = -1, dir = 0;
        for (int j = 0; j < BLOCK; ++j) {
            const float g = __fsub_rn(__fmaf_rn(-scale, (float)l[j], x[j]), min);
            if (g > 0.0f && (int)l[j] < NMAX && g > gmax) {
                gmax = g;
                best_j = j;
                dir = 1;
            } else if (g < 0.0f && l[j] > 0 && -g > gmax) {
                gmax = -g;
                best_j = j;
                dir = -1;
            }
        }
        if (best_j < 0) break;
        if (last_j == best_j && dir == -last_dir) break;
        const double wj = (double)w[best_j];
        const double dirf = (double)dir;
        sum_l = __fma_rn(wj, dirf, sum_l);
        sum_l2 = __fma_rn(wj, (double)(2 * (int)l[best_j] * dir + 1), sum_l2);
        sum_xl = __fma_rn(__dmul_rn(wj, (double)x[best_j]), dirf, sum_xl);
        const double d = msub64(sum_w, sum_l2, sum_l, sum_l);
        if (d <= 0.0) break;
        double this_scale = __ddiv_rn(-msub64(sum_x, sum_l, sum_w, sum_xl), d);
        double this_min = __ddiv_rn(msub64(sum_l2, sum_x, sum_l, sum_xl), d);
        if (this_min > 0.0) {
            this_min = 0.0;
            this_scale = __ddiv_rn(sum_xl, sum_l2);
        }
        if (this_scale < 0.0) break;
        const double score = qkx_gain(this_scale, this_min, sum_l, sum_l2, sum_xl, sum_x, sum_w);
        if (score <= best) break;
        best = score;
        scale = (float)this_scale;
        min = (float)this_min;
        l[best_j] = (uint8_t)((int)l[best_j] + dir);
        last_j = best_j;
        last_dir = dir;
    }
    *min_out = min;
    return scale;
}


// ik_llama.cpp's make_qkx2_quants(NMAX, x, w): a min and scale over levels 0..NMAX, the min-max one then `nstep` more
// from `rmin` in steps of `rdelta`, scored by weighted squared error, all in f32; the min into `min_out` as above
template <int NMAX>
static __device__ float qkx2(const float* x, const float* w, float rmin, float rdelta, int nstep, uint8_t* l,
                             float* min_out) {
    uint8_t laux[BLOCK];
    float min = x[0], max = x[0];
    float sum_w = w[0];
    float sum_x = __fmul_rn(sum_w, x[0]);
    for (int i = 1; i < BLOCK; ++i) {
        min = fminf(min, x[i]);
        max = fmaxf(max, x[i]);
        sum_w = __fadd_rn(sum_w, w[i]);
        sum_x = __fmaf_rn(w[i], x[i], sum_x);
    }
    if (min > 0.0f) min = 0.0f;
    if (__fsub_rn(max, min) < QKX_FLAT_RANGE) {
        for (int i = 0; i < BLOCK; ++i) l[i] = 0;
        *min_out = min;
        return 0.0f;
    }
    float iscale = __fdiv_rn((float)NMAX, __fsub_rn(max, min));
    float scale = __fdiv_rn(1.0f, iscale);
    float best_error = 0.0f;
    for (int i = 0; i < BLOCK; ++i) {
        int li = nearest_int_fma(iscale, __fsub_rn(x[i], min));
        li = li < 0 ? 0 : (li > NMAX ? NMAX : li);
        l[i] = (uint8_t)li;
        const float diff = __fsub_rn(__fmaf_rn(scale, (float)li, min), x[i]);
        best_error = __fmaf_rn(w[i], __fmul_rn(diff, diff), best_error);
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = __fdiv_rn(__fadd_rn(__fmaf_rn(rdelta, (float)is, rmin), (float)NMAX), __fsub_rn(max, min));
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
        for (int i = 0; i < BLOCK; ++i) {
            int li = nearest_int_fma(iscale, __fsub_rn(x[i], min));
            li = li < 0 ? 0 : (li > NMAX ? NMAX : li);
            laux[i] = (uint8_t)li;
            const float wl = __fmul_rn(w[i], (float)li);
            sum_l = __fadd_rn(sum_l, wl);
            sum_l2 = __fmaf_rn(wl, (float)li, sum_l2);
            sum_xl = __fmaf_rn(wl, x[i], sum_xl);
        }
        const float d = __fmaf_rn(sum_w, sum_l2, -__fmul_rn(sum_l, sum_l));
        if (d > 0.0f) {
            float this_scale = __fdiv_rn(-__fmaf_rn(sum_x, sum_l, -__fmul_rn(sum_w, sum_xl)), d);
            float this_min = __fdiv_rn(__fmaf_rn(sum_l2, sum_x, -__fmul_rn(sum_l, sum_xl)), d);
            if (this_min > 0.0f) {
                this_min = 0.0f;
                this_scale = __fdiv_rn(sum_xl, sum_l2);
            }
            float cur_error = 0.0f;
            for (int i = 0; i < BLOCK; ++i) {
                const float diff = __fsub_rn(__fmaf_rn(this_scale, (float)laux[i], this_min), x[i]);
                cur_error = __fmaf_rn(w[i], __fmul_rn(diff, diff), cur_error);
            }
            if (cur_error < best_error) {
                for (int i = 0; i < BLOCK; ++i) l[i] = laux[i];
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *min_out = min;
    return scale;
}

// ik_llama.cpp's make_qp_quants(N, NMAX, x, L, w): non-negative `x` (a super-block's group scales or mins) as levels
// 0..NMAX under one scale, nudged a tenth at a time from both sides, then single levels refit while the fit improves
template <int N, int NMAX>
static __device__ float qp_quants(const float* x, const float* w, uint8_t* l) {
    float max = 0.0f;
    for (int i = 0; i < N; ++i) max = fmaxf(x[i], max);
    if (max < 1e-16f) {
        for (int i = 0; i < N; ++i) l[i] = 0;
        return 0.0f;
    }
    float iscale = __fdiv_rn((float)NMAX, max);
    for (int i = 0; i < N; ++i) l[i] = (uint8_t)nearest_int_fma(iscale, x[i]);
    float best_mse = 0.0f;
    {
        const float scale = __fdiv_rn(1.0f, iscale);
        for (int i = 0; i < N; ++i) {
            const float diff = __fmaf_rn(-scale, (float)l[i], x[i]);
            best_mse = __fmaf_rn(__fmul_rn(w[i], diff), diff, best_mse);
        }
    }
    for (int is = -4; is <= 4; ++is) {
        if (is == 0) continue;
        const float iscale_is = __fdiv_rn(__fmaf_rn(0.1f, (float)is, (float)NMAX), max);
        const float scale = __fdiv_rn(1.0f, iscale_is);
        float mse = 0.0f;
        for (int i = 0; i < N; ++i) {
            const int li = min(nearest_int_fma(iscale_is, x[i]), NMAX);
            const float diff = __fmaf_rn(-scale, (float)li, x[i]);
            mse = __fmaf_rn(__fmul_rn(w[i], diff), diff, mse);
        }
        if (mse < best_mse) {
            best_mse = mse;
            iscale = iscale_is;
        }
    }
    float sumlx = 0.0f, suml2 = 0.0f;
    for (int i = 0; i < N; ++i) {
        const int li = min(nearest_int_fma(iscale, x[i]), NMAX);
        l[i] = (uint8_t)li;
        sumlx = __fmaf_rn(__fmul_rn(w[i], x[i]), (float)li, sumlx);
        suml2 = __fmaf_rn(__fmul_rn(w[i], (float)li), (float)li, suml2);
    }
    for (int it = 0; it < 5; ++it) {
        int changed = 0;
        for (int i = 0; i < N; ++i) {
            const float lf = (float)l[i];
            float slx = __fmaf_rn(-__fmul_rn(w[i], x[i]), lf, sumlx);
            float sl2 = __fmaf_rn(-__fmul_rn(w[i], lf), lf, suml2);
            if (slx > 0.0f && sl2 > 0.0f) {
                const int new_l = min(nearest_int(__fdiv_rn(__fmul_rn(x[i], sl2), slx)), NMAX);
                if (new_l != (int)l[i]) {
                    slx = __fmaf_rn(__fmul_rn(w[i], x[i]), (float)new_l, slx);
                    sl2 = __fmaf_rn(__fmul_rn(w[i], (float)new_l), (float)new_l, sl2);
                    if (__fmul_rn(__fmul_rn(slx, slx), suml2) > __fmul_rn(__fmul_rn(sumlx, sumlx), sl2)) {
                        l[i] = (uint8_t)new_l;
                        sumlx = slx;
                        suml2 = sl2;
                        ++changed;
                    }
                }
            }
        }
        if (!changed) break;
    }
    return __fdiv_rn(sumlx, suml2);
}

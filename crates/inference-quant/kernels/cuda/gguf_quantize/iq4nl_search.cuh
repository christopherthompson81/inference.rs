// ik_llama.cpp's IQ4_NL block search (`quantize_row_iq4_nl_impl` as its AVX2 build runs it), shared by the IQ4_XS and
// IQ4_NL quantizers: a 32-value block's scale from both codebook ends, then its levels moved a step at a time while
// the fit improves. Every product, sum and fused multiply-add is an explicit rounding intrinsic.
#pragma once
#include "iq4k_common.cuh"

#define GROUP_MAX_EPS 1e-15f
#define REFINE_STEPS (32 * BLOCK)

// the codebook index nearest `x` as the AVX2 search finds it: the lower entry around trunc(x) unless the upper is
// strictly closer
static __device__ __forceinline__ int simple_index(const uint8_t* simple, const int8_t* values, float x) {
    int ix = (int)x - values[0];
    ix = ix < 0 ? 0 : (ix > 240 ? 240 : ix);
    const int lo = simple[ix];
    return __fsub_rn((float)values[lo + 1], x) < __fsub_rn(x, (float)values[lo]) ? lo + 1 : lo;
}

// `hsum_float_8`'s order
static __device__ __forceinline__ float lanes_sum(const float* l) {
    return __fadd_rn(__fadd_rn(__fadd_rn(l[0], l[4]), __fadd_rn(l[2], l[6])),
                     __fadd_rn(__fadd_rn(l[1], l[5]), __fadd_rn(l[3], l[7])));
}

// one scale try (`evaluate_quant_block_avx2`): the fit sums kept per lane, the indices into `lb` when given
static __device__ void evaluate(const uint8_t* simple, const int8_t* values, float inverse, const float* xb,
                                const float* w, uint8_t* lb, float* sumqx, float* sumq2) {
    float sqx[LANES], sq2[LANES];
    for (int k = 0; k < LANES; ++k) sqx[k] = sq2[k] = 0.0f;
    for (int j = 0; j < BLOCK; ++j) {
        const int l = simple_index(simple, values, __fmul_rn(inverse, xb[j]));
        if (lb) lb[j] = (uint8_t)l;
        const float q = values[l];
        const float wq = __fmul_rn(w[j], q);
        sqx[j % LANES] = __fmaf_rn(wq, xb[j], sqx[j % LANES]);
        sq2[j % LANES] = __fmaf_rn(wq, q, sq2[j % LANES]);
    }
    *sumqx = lanes_sum(sqx);
    *sumq2 = lanes_sum(sq2);
}

// the block's scale over weights `w`, its levels into `lb` (0 for a block of zeros)
static __device__ float iq4nl_block_scale(const Tables& t, const float* xb, const float* w, uint8_t* lb) {
    float amax = 0.0f, max = 0.0f;
    for (int j = 0; j < BLOCK; ++j) {
        if (fabsf(xb[j]) > amax) {
            amax = fabsf(xb[j]);
            max = xb[j];
        }
    }
    if (amax < GROUP_MAX_EPS) return 0.0f;
    const int8_t* values = t.values;
    float sumqx, sumq2;
    const float id0 = __fdiv_rn(1.0f, __fdiv_rn(-max, (float)values[0]));
    evaluate(t.simple, values, id0, xb, w, lb, &sumqx, &sumq2);
    float d = __fdiv_rn(sumqx, sumq2);
    float best = __fmul_rn(d, sumqx);
    float best_sumqx = sumqx, best_sumq2 = sumq2, best_id = id0;
    const float imax = __fdiv_rn(1.0f, max);
    for (int itry = -TRIES; itry <= TRIES; ++itry) {
        for (int e = 0; e < 2; ++e) {
            const float id = __fmul_rn((float)(itry + values[e ? 15 : 0]), imax);
            evaluate(t.simple, values, id, xb, w, nullptr, &sumqx, &sumq2);
            if (sumq2 > 0.0f && __fmul_rn(sumqx, sumqx) > __fmul_rn(best, sumq2)) {
                d = __fdiv_rn(sumqx, sumq2);
                best = __fmul_rn(d, sumqx);
                best_sumqx = sumqx;
                best_sumq2 = sumq2;
                best_id = id;
            }
        }
    }
    evaluate(t.simple, values, best_id, xb, w, lb, &sumqx, &sumq2);
    sumqx = best_sumqx;
    sumq2 = best_sumq2;
    for (int step = 0; step < REFINE_STEPS; ++step) {
        float min_step = __int_as_float(0x7f800000);
        int best_j = -1, dir = 0;
        for (int j = 0; j < BLOCK; ++j) {
            const int l = lb[j];
            const float g = __fmul_rn(__fmul_rn(d, w[j]), __fmaf_rn(-d, (float)values[l], xb[j]));
            if (g > 0.0f && l < 15) {
                const float s = __fdiv_rn(__fsub_rn((float)values[l + 1], (float)values[l]), g);
                if (s < min_step) {
                    min_step = s;
                    best_j = j;
                    dir = 1;
                }
            } else if (g < 0.0f && l > 0) {
                const float s = __fdiv_rn(__fsub_rn((float)values[l - 1], (float)values[l]), g);
                if (s < min_step) {
                    min_step = s;
                    best_j = j;
                    dir = -1;
                }
            }
        }
        if (best_j < 0) break;
        const int l = lb[best_j], next = l + dir;
        const int a = values[next], c = values[l];
        const float new_sumqx = __fmaf_rn(__fmul_rn(w[best_j], xb[best_j]), (float)(a - c), sumqx);
        const float new_sumq2 = __fmaf_rn(w[best_j], (float)(a * a - c * c), sumq2);
        if (new_sumq2 > 0.0f && __fmul_rn(new_sumqx, new_sumqx) > __fmul_rn(best, new_sumq2)) {
            sumqx = new_sumqx;
            sumq2 = new_sumq2;
            d = __fdiv_rn(sumqx, sumq2);
            best = __fmul_rn(d, sumqx);
            lb[best_j] = (uint8_t)next;
        } else {
            break;
        }
    }
    return d;
}

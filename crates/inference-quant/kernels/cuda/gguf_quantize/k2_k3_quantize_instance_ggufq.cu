// Q2_K and Q3_K on the GPU, byte for byte the CPU's (`quantize_with` in k_quants.rs, ik_llama.cpp's build).
// Kernels: a thread per 16-value group (the search), a thread per 256-value super-block (codes, levels, packing).
#include "qkx_quants.cuh"

#define K23_GROUP 16
#define K23_GROUPS (QK_K / K23_GROUP)
#define Q2_K_BYTES (QK_K / 16 + QK_K / 4 + 4)
#define Q3_K_BYTES (QK_K / 8 + QK_K / 4 + 12 + 2)
#define Q2K_SIGMA_IK 0.75f
#define Q2K_TERNARY_FIT 0.1f
#define Q2K_RMIN -0.5f
#define Q2K_RDELTA 0.1f
#define Q2K_NSTEP 15

static __device__ __forceinline__ float f16_value(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

// ik_llama.cpp's make_qkx2_quants with use_mad=true on N=16 values (Q2_K without an imatrix)
static __device__ float qkx2_mad16(const float* x, const float* w, uint8_t* l, float* min_out) {
    const int nmax = 3;
    uint8_t laux[K23_GROUP];
    float min = x[0], max = x[0];
    float sum_w = w[0];
    float sum_x = __fmul_rn(sum_w, x[0]);
    for (int i = 1; i < K23_GROUP; ++i) {
        min = fminf(min, x[i]);
        max = fmaxf(max, x[i]);
        sum_w = __fadd_rn(sum_w, w[i]);
        sum_x = __fmaf_rn(w[i], x[i], sum_x);
    }
    if (min > 0.0f) min = 0.0f;
    if (__fsub_rn(max, min) < QKX_FLAT_RANGE) {
        for (int i = 0; i < K23_GROUP; ++i) l[i] = 0;
        *min_out = -min;
        return 0.0f;
    }
    float iscale = __fdiv_rn((float)nmax, __fsub_rn(max, min));
    float scale = __fdiv_rn(1.0f, iscale);
    float best_error = 0.0f;
    for (int i = 0; i < K23_GROUP; ++i) {
        int li = nearest_int_fma(iscale, __fsub_rn(x[i], min));
        li = li < 0 ? 0 : (li > nmax ? nmax : li);
        l[i] = (uint8_t)li;
        const float diff = fabsf(__fsub_rn(__fmaf_rn(scale, (float)li, min), x[i]));
        best_error = __fmaf_rn(w[i], diff, best_error);
    }
    for (int is = 0; is <= Q2K_NSTEP; ++is) {
        iscale = __fdiv_rn(__fadd_rn(__fmaf_rn(Q2K_RDELTA, (float)is, Q2K_RMIN), (float)nmax), __fsub_rn(max, min));
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
        for (int i = 0; i < K23_GROUP; ++i) {
            int li = nearest_int_fma(iscale, __fsub_rn(x[i], min));
            li = li < 0 ? 0 : (li > nmax ? nmax : li);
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
            for (int i = 0; i < K23_GROUP; ++i) {
                const float diff = fabsf(__fsub_rn(__fmaf_rn(this_scale, (float)laux[i], this_min), x[i]));
                cur_error = __fmaf_rn(w[i], diff, cur_error);
            }
            if (cur_error < best_error) {
                for (int i = 0; i < K23_GROUP; ++i) l[i] = laux[i];
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *min_out = -min;
    return scale;
}

// ik_llama.cpp's make_q3_quants(x, 4, true) on N=16 values (Q3_K without an imatrix)
static __device__ float q3_scale16(const float* x) {
    const int nmax = 4;
    float max = 0.0f, amax = 0.0f;
    for (int i = 0; i < K23_GROUP; ++i) {
        const float ax = fabsf(x[i]);
        if (ax > amax) {
            amax = ax;
            max = x[i];
        }
    }
    if (amax < GROUP_MAX_EPS) return 0.0f;
    const float iscale = __fdiv_rn(-(float)nmax, max);
    int8_t l[K23_GROUP];
    float sumlx = 0.0f, suml2 = 0.0f;
    for (int i = 0; i < K23_GROUP; ++i) {
        int li = nearest_int_fma(iscale, x[i]);
        li = li < -nmax ? -nmax : (li > nmax - 1 ? nmax - 1 : li);
        l[i] = (int8_t)li;
        const float w = __fmul_rn(x[i], x[i]);
        const float lf = (float)li;
        sumlx = __fmaf_rn(__fmul_rn(w, x[i]), lf, sumlx);
        suml2 = __fmaf_rn(__fmul_rn(w, lf), lf, suml2);
    }
    for (int it = 0; it < 5; ++it) {
        int changed = 0;
        for (int i = 0; i < K23_GROUP; ++i) {
            const float w = __fmul_rn(x[i], x[i]);
            const float li = (float)l[i];
            float slx = __fmaf_rn(-__fmul_rn(w, x[i]), li, sumlx);
            if (slx > 0.0f) {
                float sl2 = __fmaf_rn(-__fmul_rn(w, li), li, suml2);
                int new_l = nearest_int(__fdiv_rn(__fmul_rn(x[i], sl2), slx));
                new_l = new_l < -nmax ? -nmax : (new_l > nmax - 1 ? nmax - 1 : new_l);
                if (new_l != (int)l[i]) {
                    const float nf = (float)new_l;
                    slx = __fmaf_rn(__fmul_rn(w, x[i]), nf, slx);
                    sl2 = __fmaf_rn(__fmul_rn(w, nf), nf, sl2);
                    if (sl2 > 0.0f && __fmul_rn(__fmul_rn(slx, slx), suml2) > __fmul_rn(__fmul_rn(sumlx, sumlx), sl2)) {
                        l[i] = (int8_t)new_l;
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

// Q2_K per-group search (16 values per group)
static __global__ void q2k_group(const float* x, const float* imatrix, int64_t rows_per_imatrix, int64_t groups,
                                 int cols, uint8_t* levels, float* scales, float* mins, float* sw) {
    const int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    const int64_t sb = g / K23_GROUPS;
    const int j = (int)(g % K23_GROUPS);
    const int per_row = cols / QK_K;
    const int64_t row = sb / per_row;
    const float* xs = x + sb * QK_K;
    const float* xg = xs + j * K23_GROUP;
    float w[K23_GROUP];
    float m, s;
    if (imatrix) {
        float sum_x2 = 0.0f;
        for (int i = 0; i < QK_K; ++i) sum_x2 = __fadd_rn(sum_x2, __fmul_rn(xs[i], xs[i]));
        const float s2 = __fdiv_rn(__fmul_rn(Q2K_SIGMA_IK, sum_x2), (float)QK_K);
        const float* qw = imatrix + (row / rows_per_imatrix) * cols + (sb % per_row) * QK_K + j * K23_GROUP;
        float sum_w = 0.0f;
        for (int i = 0; i < K23_GROUP; ++i) {
            w[i] = __fmul_rn(qw[i], __fsqrt_rn(__fmaf_rn(xg[i], xg[i], s2)));
            sum_w = __fadd_rn(sum_w, w[i]);
        }
        sw[g] = sum_w;
        s = qkx3<3, K23_GROUP>(xg, w, levels + g * K23_GROUP, &m);
        m = -m;
    } else {
        for (int i = 0; i < K23_GROUP; ++i) w[i] = fabsf(xg[i]);
        s = qkx2_mad16(xg, w, levels + g * K23_GROUP, &m);
    }
    scales[g] = s;
    mins[g] = m;
}

// Q2_K per-super-block packing (256 values -> 84 bytes)
static __global__ void q2k_super(const float* x, const float* imatrix, int64_t supers, uint8_t* levels,
                                 const float* scales, const float* mins, const float* sw, uint8_t* out) {
    const int64_t sb = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (sb >= supers) return;
    const float* xs = x + sb * QK_K;
    const float* sc = scales + sb * K23_GROUPS;
    const float* mn = mins + sb * K23_GROUPS;
    uint8_t* l = levels + sb * QK_K;
    uint8_t* o = out + sb * Q2_K_BYTES;
    uint8_t* q_scales = o;
    uint8_t* qs = o + K23_GROUPS;
    uint16_t dh, mh;
    if (imatrix) {
        uint8_t ls[K23_GROUPS], lm[K23_GROUPS];
        const float d_block = qp_quants<K23_GROUPS, 15>(sc, sw + sb * K23_GROUPS, ls);
        const float m_block = qp_quants<K23_GROUPS, 15>(mn, sw + sb * K23_GROUPS, lm);
        dh = to_f16_bits(d_block);
        mh = to_f16_bits(m_block);
        for (int j = 0; j < K23_GROUPS; ++j) q_scales[j] = (uint8_t)(ls[j] | (lm[j] << 4));
        // ik_llama.cpp's levels follow the unrounded scales, times their inverse
        for (int j = 0; j < K23_GROUPS; ++j) {
            const float d = __fmul_rn(d_block, (float)ls[j]);
            const float m = __fmul_rn(m_block, (float)lm[j]);
            const float id = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
            for (int ii = 0; ii < K23_GROUP; ++ii) {
                int v = nearest_int_fma(__fadd_rn(xs[K23_GROUP * j + ii], m), id);
                l[K23_GROUP * j + ii] = (uint8_t)(v < 0 ? 0 : (v > 3 ? 3 : v));
            }
        }
    } else {
        float max_scale = 0.0f, max_min = 0.0f;
        for (int j = 0; j < K23_GROUPS; ++j) {
            max_scale = fmaxf(sc[j], max_scale);
            max_min = fmaxf(mn[j], max_min);
        }
        if (max_scale > 0.0f) {
            const float iscale = __fdiv_rn(15.0f, max_scale);
            for (int j = 0; j < K23_GROUPS; ++j) q_scales[j] = (uint8_t)nearest_int_fma(iscale, sc[j]);
            dh = to_f16_bits(__fdiv_rn(max_scale, 15.0f));
        } else {
            for (int j = 0; j < K23_GROUPS; ++j) q_scales[j] = 0;
            dh = 0;
        }
        if (max_min > 0.0f) {
            const float iscale = __fdiv_rn(15.0f, max_min);
            for (int j = 0; j < K23_GROUPS; ++j) {
                const uint8_t lv = (uint8_t)nearest_int_fma(iscale, mn[j]);
                q_scales[j] |= (uint8_t)(lv << 4);
            }
            mh = to_f16_bits(__fdiv_rn(max_min, 15.0f));
        } else {
            mh = 0;
        }
        const float df = f16_value(dh), mf = f16_value(mh);
        for (int j = 0; j < K23_GROUPS; ++j) {
            const float d = __fmul_rn(df, (float)(q_scales[j] & 0xF));
            if (d == 0.0f) continue;
            const float dm = __fmul_rn(mf, (float)(q_scales[j] >> 4));
            for (int ii = 0; ii < K23_GROUP; ++ii) {
                int v = nearest_int(__fdiv_rn(__fadd_rn(xs[K23_GROUP * j + ii], dm), d));
                l[K23_GROUP * j + ii] = (uint8_t)(v < 0 ? 0 : (v > 3 ? 3 : v));
            }
        }
    }
    o[K23_GROUPS + QK_K / 4 + 0] = (uint8_t)dh;
    o[K23_GROUPS + QK_K / 4 + 1] = (uint8_t)(dh >> 8);
    o[K23_GROUPS + QK_K / 4 + 2] = (uint8_t)mh;
    o[K23_GROUPS + QK_K / 4 + 3] = (uint8_t)(mh >> 8);
    for (int j = 0; j < QK_K; j += 128) {
        for (int ii = 0; ii < 32; ++ii) {
            qs[j / 4 + ii] = (uint8_t)(l[j + ii] | (l[j + ii + 32] << 2) | (l[j + ii + 64] << 4) |
                                       (l[j + ii + 96] << 6));
        }
    }
}

// Parallel grid-stride reduction checking ik_llama.cpp's ternary shortcut for Q2_K without an imatrix.
// Uses non-negative float bits for atomicMax (order-preserving for >= 0.0f).
static __global__ void q2k_ternary_max(const float* x, int64_t values, unsigned int* max_bits) {
    __shared__ float sdata[THREADS];
    float m = 0.0f;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < values; i += (int64_t)gridDim.x * blockDim.x) {
        m = fmaxf(m, fabsf(x[i]));
    }
    sdata[threadIdx.x] = m;
    __syncthreads();
    for (int s = THREADS / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] = fmaxf(sdata[threadIdx.x], sdata[threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0 && sdata[0] > 0.0f) {
        atomicMax(max_bits, __float_as_uint(sdata[0]));
    }
}

static __global__ void q2k_ternary_mse(const float* x, int64_t values, const float* max_ptr, double* mse_out) {
    __shared__ double smse0[THREADS];
    __shared__ double smse[THREADS];
    const float max_v = *max_ptr;
    const float half_m = __fmul_rn(0.5f, max_v);
    double local_mse0 = 0.0;
    double local_mse = 0.0;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < values; i += (int64_t)gridDim.x * blockDim.x) {
        const float v = x[i];
        local_mse0 = __fma_rn((double)v, (double)v, local_mse0);
        const int lv = v < -half_m ? -1 : (v < half_m ? 0 : 1);
        const float diff = __fmaf_rn(-max_v, (float)lv, v);
        local_mse = __fma_rn((double)diff, (double)diff, local_mse);
    }
    smse0[threadIdx.x] = local_mse0;
    smse[threadIdx.x] = local_mse;
    __syncthreads();
    for (int s = THREADS / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            smse0[threadIdx.x] += smse0[threadIdx.x + s];
            smse[threadIdx.x] += smse[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(&mse_out[0], smse0[0]);
        atomicAdd(&mse_out[1], smse[0]);
    }
}

static __global__ void q2k_ternary_flag(const double* mse_out, int* flag) {
    *flag = mse_out[1] < (double)Q2K_TERNARY_FIT * mse_out[0] ? 1 : 0;
}

static __global__ void q2k_ternary_pack(const float* x, int64_t supers, const float* max_ptr, uint8_t* out) {
    const int64_t sb = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (sb >= supers) return;
    const float max_v = *max_ptr;
    const float half_m = __fmul_rn(0.5f, max_v);
    const uint16_t dh = to_f16_bits(max_v);
    const float* xs = x + sb * QK_K;
    uint8_t* o = out + sb * Q2_K_BYTES;
    for (int j = 0; j < K23_GROUPS; ++j) o[j] = 1 | (1 << 4);
    uint8_t l[QK_K];
    for (int j = 0; j < QK_K; ++j) {
        const float v = xs[j];
        const int lv = v < -half_m ? -1 : (v < half_m ? 0 : 1);
        l[j] = (uint8_t)(lv + 1);
    }
    uint8_t* qs = o + K23_GROUPS;
    for (int j = 0; j < QK_K; j += 128) {
        for (int ii = 0; ii < 32; ++ii) {
            qs[j / 4 + ii] = (uint8_t)(l[j + ii] | (l[j + ii + 32] << 2) | (l[j + ii + 64] << 4) |
                                       (l[j + ii + 96] << 6));
        }
    }
    o[K23_GROUPS + QK_K / 4 + 0] = (uint8_t)dh;
    o[K23_GROUPS + QK_K / 4 + 1] = (uint8_t)(dh >> 8);
    o[K23_GROUPS + QK_K / 4 + 2] = (uint8_t)dh;
    o[K23_GROUPS + QK_K / 4 + 3] = (uint8_t)(dh >> 8);
}

// Q3_K per-group search (16 values per group), with an imatrix also each value's level (from 0)
static __global__ void q3k_group(const float* x, const float* imatrix, int64_t rows_per_imatrix, int64_t groups,
                                 int cols, int8_t* levels, float* scales, float* sw) {
    const int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    const int64_t sb = g / K23_GROUPS;
    const int j = (int)(g % K23_GROUPS);
    const int per_row = cols / QK_K;
    const int64_t row = sb / per_row;
    const float* xs = x + sb * QK_K;
    const float* xg = xs + j * K23_GROUP;
    if (imatrix) {
        float sum_x2 = 0.0f;
        for (int i = 0; i < QK_K; ++i) sum_x2 = __fadd_rn(sum_x2, __fmul_rn(xs[i], xs[i]));
        const float s2 = __fdiv_rn(__fmul_rn(2.0f, sum_x2), (float)QK_K);
        const float* qw = imatrix + (row / rows_per_imatrix) * cols + (sb % per_row) * QK_K + j * K23_GROUP;
        float w[K23_GROUP];
        float sum_w = 0.0f;
        for (int i = 0; i < K23_GROUP; ++i) {
            w[i] = __fmul_rn(qw[i], __fsqrt_rn(__fmaf_rn(xg[i], xg[i], s2)));
            sum_w = __fadd_rn(sum_w, w[i]);
        }
        sw[g] = sum_w;
        int8_t l[K23_GROUP];
        scales[g] = qx_scale<K23_GROUP, 4>(xg, w, l);
        for (int i = 0; i < K23_GROUP; ++i) levels[g * K23_GROUP + i] = l[i];
    } else {
        scales[g] = q3_scale16(xg);
    }
}

// Q3_K per-super-block packing (256 values -> 110 bytes)
static __global__ void q3k_super(const float* x, const float* imatrix, int64_t supers, const int8_t* levels,
                                 const float* scales, const float* sw, uint8_t* out) {
    const int64_t sb = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (sb >= supers) return;
    const float* xs = x + sb * QK_K;
    const float* sc = scales + sb * K23_GROUPS;
    uint8_t* o = out + sb * Q3_K_BYTES;
    uint8_t* hmask = o;
    uint8_t* qs = o + QK_K / 8;
    uint8_t* q_scales = qs + QK_K / 4;
    for (int j = 0; j < 12; ++j) q_scales[j] = 0;
    uint16_t dh = 0;
    if (imatrix) {
        int8_t ls[K23_GROUPS];
        const float d_block = qx_scale<K23_GROUPS, 32>(sc, sw + sb * K23_GROUPS, ls);
        dh = to_f16_bits(d_block);
        for (int j = 0; j < K23_GROUPS; ++j) {
            const uint8_t lv = (uint8_t)ls[j];
            if (j < 8) q_scales[j] = lv & 0xF;
            else q_scales[j - 8] |= (uint8_t)((lv & 0xF) << 4);
            q_scales[j % 4 + 8] |= (uint8_t)((lv >> 4) << (2 * (j / 4)));
        }
    } else {
        float max_scale = 0.0f;
        for (int j = 0; j < K23_GROUPS; ++j) {
            if (fabsf(sc[j]) > fabsf(max_scale)) max_scale = sc[j];
        }
        if (max_scale != 0.0f) {
            const float iscale = __fdiv_rn(-32.0f, max_scale);
            for (int j = 0; j < K23_GROUPS; ++j) {
                int lv = nearest_int_fma(iscale, sc[j]);
                lv = (lv < -32 ? -32 : (lv > 31 ? 31 : lv)) + 32;
                if (j < 8) q_scales[j] = (uint8_t)(lv & 0xF);
                else q_scales[j - 8] |= (uint8_t)((lv & 0xF) << 4);
                q_scales[j % 4 + 8] |= (uint8_t)((lv >> 4) << (2 * (j / 4)));
            }
            dh = to_f16_bits(__fdiv_rn(1.0f, iscale));
        }
    }
    o[QK_K / 8 + QK_K / 4 + 12 + 0] = (uint8_t)dh;
    o[QK_K / 8 + QK_K / 4 + 12 + 1] = (uint8_t)(dh >> 8);
    const float df = f16_value(dh);
    // a group whose scale rounds to 0 keeps its search's levels, as the CPU leaves them
    int8_t l[QK_K];
    for (int i = 0; i < QK_K; ++i) l[i] = imatrix ? levels[sb * QK_K + i] : 0;
    for (int j = 0; j < K23_GROUPS; ++j) {
        const uint8_t low = j < 8 ? (q_scales[j] & 0xF) : (q_scales[j - 8] >> 4);
        const int sc_i = (int)(low | (((q_scales[8 + j % 4] >> (2 * (j / 4))) & 3) << 4)) - 32;
        const float d = __fmul_rn(df, (float)sc_i);
        if (d != 0.0f) {
            for (int ii = 0; ii < K23_GROUP; ++ii) {
                int lv = nearest_int(__fdiv_rn(xs[K23_GROUP * j + ii], d));
                lv = (lv < -4 ? -4 : (lv > 3 ? 3 : lv)) + 4;
                l[K23_GROUP * j + ii] = (int8_t)lv;
            }
        }
    }
    for (int i = 0; i < QK_K / 8; ++i) hmask[i] = 0;
    int m = 0;
    uint8_t hm = 1;
    for (int i = 0; i < QK_K; ++i) {
        if (l[i] > 3) {
            hmask[m] |= hm;
            l[i] -= 4;
        }
        ++m;
        if (m == QK_K / 8) {
            m = 0;
            hm <<= 1;
        }
    }
    for (int j = 0; j < QK_K; j += 128) {
        for (int ii = 0; ii < 32; ++ii) {
            qs[j / 4 + ii] = (uint8_t)(l[j + ii] | (l[j + ii + 32] << 2) | (l[j + ii + 64] << 4) |
                                       (l[j + ii + 96] << 6));
        }
    }
}

extern "C" int launch_q2_k_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                    int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                    float* scales, uint8_t* shifted, float* row_d, uint8_t* out, cudaStream_t stream) {
    (void)shifted;
    const int64_t values = rows * cols;
    const int64_t groups = values / K23_GROUP;
    const int64_t supers = values / QK_K;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    if (!imatrix) {
        int flag = 0;
        const int rblocks = (int)min((int64_t)256, (values + THREADS - 1) / THREADS);
        // `weights` holds at least 256 floats: use its start for two zeroed double accumulators
        double* mse_buf = (double*)weights;
        cudaError_t err = cudaMemsetAsync(row_d, 0, sizeof(unsigned int), stream);
        if (err != cudaSuccess) return (int)err;
        err = cudaMemsetAsync(mse_buf, 0, 2 * sizeof(double), stream);
        if (err != cudaSuccess) return (int)err;
        q2k_ternary_max<<<rblocks, THREADS, 0, stream>>>(x, values, (unsigned int*)row_d);
        q2k_ternary_mse<<<rblocks, THREADS, 0, stream>>>(x, values, row_d, mse_buf);
        q2k_ternary_flag<<<1, 1, 0, stream>>>(mse_buf, (int*)scales);
        err = cudaMemcpyAsync(&flag, scales, sizeof(int), cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) return (int)err;
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) return (int)err;
        if (flag) {
            q2k_ternary_pack<<<grid(supers), THREADS, 0, stream>>>(x, supers, row_d, out);
            return (int)cudaGetLastError();
        }
    }
    float* g_scales = weights;
    float* g_mins = weights + groups;
    float* g_sw = weights + 2 * groups;
    uint8_t* levels = (uint8_t*)terms;
    q2k_group<<<grid(groups), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, groups, cols, levels, g_scales,
                                                    g_mins, g_sw);
    q2k_super<<<grid(supers), THREADS, 0, stream>>>(x, imatrix, supers, levels, g_scales, g_mins, g_sw, out);
    return (int)cudaGetLastError();
}

extern "C" int launch_q3_k_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                    int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                    float* scales, uint8_t* shifted, float* row_d, uint8_t* out, cudaStream_t stream) {
    (void)scales;
    (void)shifted;
    (void)row_d;
    const int64_t values = rows * cols;
    const int64_t groups = values / K23_GROUP;
    const int64_t supers = values / QK_K;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    float* g_scales = weights;
    float* g_sw = weights + groups;
    int8_t* levels = (int8_t*)terms;
    q3k_group<<<grid(groups), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, groups, cols, levels, g_scales,
                                                    g_sw);
    q3k_super<<<grid(supers), THREADS, 0, stream>>>(x, imatrix, supers, levels, g_scales, g_sw, out);
    return (int)cudaGetLastError();
}

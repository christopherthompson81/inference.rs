// ik_llama.cpp's 3-6 bit table quantizers on the GPU: IQ3_K, IQ4_K, IQ5_K, IQ6_K, IQ5_KS.
// Byte-for-byte port of crates/inference-quant/src/gguf/iqk_quantize.rs.
#include "iqk_common.cuh"

#define BLOCK_IQ3_K 110
#define BLOCK_IQ4_K 144
#define BLOCK_IQ5_K 176
#define BLOCK_IQ6_K 212
#define BLOCK_IQ5_KS 168
#define F32_ROW_SCALE 4
#define IQ3_K_FUDGE 1.01f
#define IQ3_K_TRIES 3
#define IQ3_K_STEP 2.0f
#define IQ4_K_SCALE_OFFSET 32
#define IQ5_SCALE_OFFSET 32
#define IQ6_SCALE_MAX 127
#define IQ5_KS_SCALE_MAX 127
#define IQ5_K_TRIES 5
#define IQ6_K_TRIES 5
#define IQ5_KS_TRIES 5

// IQ3_K: one thread per 256-value super-block (110 bytes)
static __global__ void iq3_k_super_kernel(const float* x, const float* imatrix, int64_t rows_per_imatrix,
                                          int64_t supers, int cols, uint8_t* out) {
    const int64_t sb = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (sb >= supers) return;
    float fvals[16];
    for (int i = 0; i < 16; ++i) fvals[i] = (float)kIQ3NL[i];
    const int per_row = cols / QK_K;
    const int64_t row = sb / per_row;
    const float* xbl = x + sb * QK_K;
    const float* qw_sb = imatrix ? imatrix + (row / rows_per_imatrix) * cols + (sb % per_row) * QK_K : nullptr;
    uint8_t* o = out + sb * BLOCK_IQ3_K;
    for (int i = 0; i < BLOCK_IQ3_K; ++i) o[i] = 0;

    const float s2 = __fdiv_rn(__fmul_rn(1.5f, iqk_sum_sq<true>(xbl, QK_K)), (float)QK_K);
    float scales[16] = {0};
    float weight[16];
    uint16_t extra = 0;
    float max_abs_scale = 0.0f;
    for (int ib = 0; ib < 16; ++ib) {
        const float* xb = xbl + 16 * ib;
        const float* qw = qw_sb ? qw_sb + 16 * ib : nullptr;
        iqk_fill_weights_q(xb, qw, 16, s2, true, weight);
        float amax = 0.0f, max = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const float av = fabsf(xb[j]);
            if (av > amax) { amax = av; max = xb[j]; }
        }
        if (amax < IQ2_K_EPS) continue;
        bool is_shifted = false;
        const float d = iqk_find_best_scale(fvals, fvals + 8, kSimpleIQ3NL, 128, xb, weight, 16, max,
                                            IQ3_K_TRIES, IQ3_K_STEP, &is_shifted);
        scales[ib] = d;
        if (is_shifted) extra |= (uint16_t)(1u << ib);
        max_abs_scale = fmaxf(max_abs_scale, fabsf(d));
    }
    if (max_abs_scale == 0.0f) return;
    const float d = __fdiv_rn(max_abs_scale, 31.0f);
    write_u16_le(o + 2, extra);
    const float id = __fdiv_rn(1.0f, d);
    float sumqx = 0.0f, sumq2 = 0.0f;
    uint16_t scales_h = 0;
    for (int ib = 0; ib < 16; ++ib) {
        int code = nearest_int(__fmul_rn(0.5f, __fmaf_rn(id, fabsf(scales[ib]), -1.0f)));
        code = code < 0 ? 0 : (code > 15 ? 15 : code);
        o[6 + ib / 2] |= (uint8_t)(code << (4 * (ib % 2)));
        const bool negative = scales[ib] < 0.0f;
        if (negative) scales_h |= (uint16_t)(1u << ib);
        const int ls = (2 * code + 1) * (negative ? -1 : 1);
        const float dl = __fmul_rn(d, (float)ls);
        if (dl == 0.0f) continue;
        const int8_t* cb = (extra & (1u << ib)) ? (kIQ3NL + 8) : kIQ3NL;
        const float* xb = xbl + 16 * ib;
        const float* qw = qw_sb ? qw_sb + 16 * ib : nullptr;
        iqk_fill_weights_q(xb, qw, 16, s2, true, weight);
        const float idl = __fdiv_rn(1.0f, dl);
        const int ib32 = ib / 2;
        const int offset = 16 * (ib % 2);
        for (int j = 0; j < 16; ++j) {
            const int ibest = iqk_best_index_iq3nl(cb, __fmul_rn(idl, xb[j]));
            o[14 + 32 * (ib32 / 4) + offset + j] |= (uint8_t)((ibest & 3) << (2 * (ib32 % 4)));
            o[78 + offset + j] |= (uint8_t)((ibest >> 2) << (ib32 % 8));
            const float q = (float)((int)cb[ibest] * ls);
            sumqx = __fmaf_rn(__fmul_rn(weight[j], q), xb[j], sumqx);
            sumq2 = __fmaf_rn(__fmul_rn(weight[j], q), q, sumq2);
        }
    }
    write_u16_le(o + 4, scales_h);
    const float scale = sumq2 > 0.0f ? __fdiv_rn(sumqx, sumq2) : d;
    write_f16_le(o, __fmul_rn(IQ3_K_FUDGE, scale));
}

// IQ4_K search helper matching `iq4_ks_search` on 16 values
static __device__ bool iq4k_eval16(const uint8_t* simple, float inverse, const int8_t* values, const float* x,
                                   const float* w, float* d, float* best) {
    float l0[LANES] = {0}, l1[LANES] = {0}, l2[LANES] = {0}, l3[LANES] = {0};
    for (int k = 0; k < 2; ++k) {
        for (int l = 0; l < LANES; ++l) {
            const int j = LANES * k + l;
            const float v = __fmul_rn(inverse, x[j]);
            const float qp = candidate(simple, values, v);
            const float qm = candidate(simple, values, -v);
            const float wp = __fmul_rn(w[j], qp);
            const float wm = __fmul_rn(w[j], qm);
            l0[l] = __fmaf_rn(wp, x[j], l0[l]);
            l1[l] = __fmaf_rn(wp, qp, l1[l]);
            l2[l] = __fmaf_rn(wm, x[j], l2[l]);
            l3[l] = __fmaf_rn(wm, qm, l3[l]);
        }
    }
    const float sqxp = hsum8_f32(l0), sq2p = hsum8_f32(l1);
    const float sqxm = hsum8_f32(l2), sq2m = hsum8_f32(l3);
    bool updated = false;
    if (sq2p > 0.0f && __fmul_rn(sqxp, sqxp) > __fmul_rn(sq2p, *best)) {
        *d = __fdiv_rn(sqxp, sq2p);
        *best = __fmul_rn(*d, sqxp);
        updated = true;
    }
    if (sq2m > 0.0f && __fmul_rn(sqxm, sqxm) > __fmul_rn(sq2m, *best)) {
        *d = __fdiv_rn(sqxm, sq2m);
        *best = __fmul_rn(*d, sqxm);
        updated = true;
    }
    return updated;
}

// IQ4_K: one thread per 256-value super-block (144 bytes)
static __global__ void iq4_k_super_kernel(const float* x, const float* imatrix, int64_t rows_per_imatrix,
                                          int64_t supers, int cols, uint8_t* out) {
    __shared__ Tables t;
    load_tables(&t);
    const int64_t sb = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (sb >= supers) return;
    const int per_row = cols / QK_K;
    const int64_t row = sb / per_row;
    const float* xbl = x + sb * QK_K;
    const float* qw_sb = imatrix ? imatrix + (row / rows_per_imatrix) * cols + (sb % per_row) * QK_K : nullptr;
    uint8_t* o = out + sb * BLOCK_IQ4_K;
    for (int i = 0; i < BLOCK_IQ4_K; ++i) o[i] = 0;

    const float s2 = __fmul_rn(iqk_sum_sq<true>(xbl, QK_K), 2.0f / (float)QK_K);
    float scales[16] = {0};
    float weight[16];
    uint16_t extra = 0;
    float max_scale = 0.0f, amax_scale = 0.0f;
    for (int ib = 0; ib < 16; ++ib) {
        const float* xb = xbl + 16 * ib;
        const float* qw = qw_sb ? qw_sb + 16 * ib : nullptr;
        iqk_fill_weights_q(xb, qw, 16, s2, false, weight);
        float amax = 0.0f, max = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const float av = fabsf(xb[j]);
            if (av > amax) { amax = av; max = xb[j]; }
        }
        if (amax < EPS) continue;
        float d = __fdiv_rn(-max, (float)t.values[0]);
        float best = 0.0f;
        bool is_shifted = false;
        iq4k_eval16(t.simple, __fdiv_rn(1.0f, d), t.values, xb, weight, &d, &best);
        for (int itry = -TRIES; itry <= TRIES; ++itry) {
            float id = __fdiv_rn(__fadd_rn((float)itry, (float)t.values[0]), max);
            if (iq4k_eval16(t.simple, id, t.values, xb, weight, &d, &best)) is_shifted = false;
            id = __fdiv_rn(__fadd_rn((float)itry, (float)t.values[16]), max);
            if (iq4k_eval16(t.simple, id, t.values + 16, xb, weight, &d, &best)) is_shifted = true;
        }
        if (is_shifted) extra |= (uint16_t)(1u << ib);
        scales[ib] = d;
        if (fabsf(d) > amax_scale) { amax_scale = fabsf(d); max_scale = d; }
    }
    const float d = __fdiv_rn(-max_scale, (float)IQ4_K_SCALE_OFFSET);
    write_f16_le(o, d);
    write_u16_le(o + 2, extra);
    const float id = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
    float sumqx = 0.0f, sumq2 = 0.0f;
    uint16_t scales_h[2] = {0, 0};
    uint8_t indices[QK_K];
    for (int ib = 0; ib < 16; ++ib) {
        const int8_t* cb = (extra & (1u << ib)) ? (t.values + 16) : t.values;
        int l = nearest_int(__fmul_rn(id, scales[ib]));
        l = l < -IQ4_K_SCALE_OFFSET ? -IQ4_K_SCALE_OFFSET : (l > IQ4_K_SCALE_OFFSET - 1 ? IQ4_K_SCALE_OFFSET - 1 : l);
        const float dl = __fmul_rn(d, (float)l);
        const float idl = dl != 0.0f ? __fdiv_rn(1.0f, dl) : 0.0f;
        const float* xb = xbl + 16 * ib;
        const float* qw = qw_sb ? qw_sb + 16 * ib : nullptr;
        iqk_fill_weights_q(xb, qw, 16, s2, false, weight);
        for (int j = 0; j < 16; ++j) {
            const int idx = best_index(t.index, cb, __fmul_rn(idl, xb[j]));
            indices[16 * ib + j] = (uint8_t)idx;
            const float q = (float)((int)cb[idx] * l);
            sumqx = __fmaf_rn(__fmul_rn(weight[j], q), xb[j], sumqx);
            sumq2 = __fmaf_rn(__fmul_rn(weight[j], q), q, sumq2);
        }
        const uint8_t u = (uint8_t)(l + IQ4_K_SCALE_OFFSET);
        o[8 + ib / 2] |= (uint8_t)((u & 0x0f) << (4 * (ib % 2)));
        scales_h[ib / 8] |= (uint16_t)(u >> 4) << (2 * (ib % 8));
    }
    write_u16_le(o + 4, scales_h[0]);
    write_u16_le(o + 6, scales_h[1]);
    if (sumq2 > 0.0f) write_f16_le(o, __fdiv_rn(sumqx, sumq2));
    for (int i = 0; i < QK_K / 32; ++i) {
        for (int j = 0; j < 16; ++j) {
            o[16 + 16 * i + j] = (uint8_t)(indices[32 * i + j] | (indices[32 * i + 16 + j] << 4));
        }
    }
}

// IQ5_K: one thread per 256-value super-block (176 bytes)
static __global__ void iq5_k_super_kernel(const float* x, const float* imatrix, int64_t rows_per_imatrix,
                                          int64_t supers, int cols, uint8_t* out) {
    const int64_t sb = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (sb >= supers) return;
    float fvals[64];
    for (int i = 0; i < 64; ++i) fvals[i] = (float)kIQ5NL[i];
    const int per_row = cols / QK_K;
    const int64_t row = sb / per_row;
    const float* xbl = x + sb * QK_K;
    const float* qw_sb = imatrix ? imatrix + (row / rows_per_imatrix) * cols + (sb % per_row) * QK_K : nullptr;
    uint8_t* o = out + sb * BLOCK_IQ5_K;
    for (int i = 0; i < BLOCK_IQ5_K; ++i) o[i] = 0;

    const float s2 = __fdiv_rn(__fmul_rn(2.0f, iqk_sum_sq<true>(xbl, QK_K)), (float)QK_K);
    float scales[16] = {0};
    float weight[16];
    uint16_t extra = 0;
    float max_scale = 0.0f, max_abs_scale = 0.0f;
    for (int ib = 0; ib < 16; ++ib) {
        const float* xb = xbl + 16 * ib;
        const float* qw = qw_sb ? qw_sb + 16 * ib : nullptr;
        iqk_fill_weights_q(xb, qw, 16, s2, false, weight);
        float amax = 0.0f, max = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const float av = fabsf(xb[j]);
            if (av > amax) { amax = av; max = xb[j]; }
        }
        if (amax < IQ2_K_EPS) continue;
        bool is_shifted = false;
        const float d = iqk_find_best_scale(fvals, fvals + 32, kSimpleIQ5NL, 241, xb, weight, 16, max,
                                            IQ5_K_TRIES, 1.0f, &is_shifted);
        scales[ib] = d;
        if (is_shifted) extra |= (uint16_t)(1u << ib);
        if (fabsf(d) > max_abs_scale) { max_abs_scale = fabsf(d); max_scale = d; }
    }
    if (max_abs_scale == 0.0f) return;
    const float d = __fdiv_rn(-max_scale, (float)IQ5_SCALE_OFFSET);
    write_f16_le(o, d);
    write_u16_le(o + 2, extra);
    const float id = __fdiv_rn(1.0f, d);
    float sumqx = 0.0f, sumq2 = 0.0f;
    for (int ib = 0; ib < 16; ++ib) {
        int ls = nearest_int(__fmul_rn(id, scales[ib]));
        ls = ls < -IQ5_SCALE_OFFSET ? -IQ5_SCALE_OFFSET : (ls > IQ5_SCALE_OFFSET - 1 ? IQ5_SCALE_OFFSET - 1 : ls);
        const uint8_t uls = (uint8_t)(ls + IQ5_SCALE_OFFSET);
        o[8 + ib / 2] |= (uint8_t)((uls & 0xf) << (4 * (ib % 2)));
        o[4 + ib / 4] |= (uint8_t)((uls >> 4) << (2 * (ib % 4)));
        const float dl = __fmul_rn(d, (float)ls);
        if (dl == 0.0f) continue;
        const int8_t* cb = (extra & (1u << ib)) ? (kIQ5NL + 32) : kIQ5NL;
        const float* xb = xbl + 16 * ib;
        const float* qw = qw_sb ? qw_sb + 16 * ib : nullptr;
        iqk_fill_weights_q(xb, qw, 16, s2, true, weight);
        const float idl = __fdiv_rn(1.0f, dl);
        const int ib32 = ib / 2;
        const int offset = 16 * (ib % 2);
        const int qs_base = 16 + 32 * (ib32 / 2) + offset;
        const int qh_base = 144 + offset;
        for (int j = 0; j < 16; ++j) {
            const int ibest = iqk_best_index_iq5nl(cb, __fmul_rn(idl, xb[j]));
            o[qs_base + j] |= (uint8_t)((ibest & 0xf) << (4 * (ib32 % 2)));
            o[qh_base + j] |= (uint8_t)((ibest >> 4) << (ib32 % 8));
            const float q = (float)((int)cb[ibest] * ls);
            sumqx = __fmaf_rn(__fmul_rn(weight[j], q), xb[j], sumqx);
            sumq2 = __fmaf_rn(__fmul_rn(weight[j], q), q, sumq2);
        }
    }
    if (sumq2 > 0.0f) write_f16_le(o, __fdiv_rn(sumqx, sumq2));
}

// IQ6_K: one thread per 256-value super-block (212 bytes)
static __global__ void iq6_k_super_kernel(const float* x, const float* imatrix, int64_t rows_per_imatrix,
                                          int64_t supers, int cols, uint8_t* out) {
    const int64_t sb = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (sb >= supers) return;
    float fvals[129];
    for (int i = 0; i < 128; ++i) fvals[i] = (float)kIQ6NL[i];
    fvals[128] = 0.0f;
    const int per_row = cols / QK_K;
    const int64_t row = sb / per_row;
    const float* xbl = x + sb * QK_K;
    const float* qw_sb = imatrix ? imatrix + (row / rows_per_imatrix) * cols + (sb % per_row) * QK_K : nullptr;
    uint8_t* o = out + sb * BLOCK_IQ6_K;
    for (int i = 0; i < BLOCK_IQ6_K; ++i) o[i] = 0;

    const float s2 = __fdiv_rn(__fmul_rn(2.0f, iqk_sum_sq<false>(xbl, QK_K)), (float)QK_K);
    float scales[16] = {0};
    float weight[16];
    uint16_t extra = 0;
    float max_scale = 0.0f, max_abs_scale = 0.0f;
    for (int ib = 0; ib < 16; ++ib) {
        const float* xb = xbl + 16 * ib;
        const float* qw = qw_sb ? qw_sb + 16 * ib : nullptr;
        iqk_fill_weights_q(xb, qw, 16, s2, false, weight);
        float amax = 0.0f, max = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const float av = fabsf(xb[j]);
            if (av > amax) { amax = av; max = xb[j]; }
        }
        if (amax < IQ2_K_EPS) continue;
        bool is_shifted = false;
        const float d = iqk_find_best_scale(fvals, fvals + 64, kSimpleIQ6NL, 249, xb, weight, 16, max,
                                            IQ6_K_TRIES, 1.0f, &is_shifted);
        scales[ib] = d;
        if (is_shifted) extra |= (uint16_t)(1u << ib);
        if (fabsf(d) > max_abs_scale) { max_abs_scale = fabsf(d); max_scale = d; }
    }
    if (max_abs_scale == 0.0f) return;
    const float d = __fdiv_rn(-max_scale, (float)IQ6_SCALE_MAX);
    write_f16_le(o, d);
    write_u16_le(o + 2, extra);
    const float id = __fdiv_rn(1.0f, d);
    float sumqx = 0.0f, sumq2 = 0.0f;
    for (int ib = 0; ib < 16; ++ib) {
        int ls = nearest_int(__fmul_rn(id, scales[ib]));
        ls = ls < -IQ6_SCALE_MAX ? -IQ6_SCALE_MAX : (ls > IQ6_SCALE_MAX ? IQ6_SCALE_MAX : ls);
        o[4 + ib] = (uint8_t)(int8_t)ls;
        const float dl = __fmul_rn(d, (float)ls);
        if (dl == 0.0f) continue;
        const int8_t* cb = (extra & (1u << ib)) ? (kIQ6NL + 64) : kIQ6NL;
        const float* xb = xbl + 16 * ib;
        const float* qw = qw_sb ? qw_sb + 16 * ib : nullptr;
        iqk_fill_weights_q(xb, qw, 16, s2, true, weight);
        const float idl = __fdiv_rn(1.0f, dl);
        const int ib32 = ib / 2;
        const int offset = 16 * (ib % 2);
        const int qs_base = 20 + 32 * (ib32 / 2) + offset;
        const int qh_base = 148 + 32 * (ib32 / 4) + offset;
        for (int j = 0; j < 16; ++j) {
            const int ibest = iqk_best_index_iq6nl(cb, __fmul_rn(idl, xb[j]));
            o[qs_base + j] |= (uint8_t)((ibest & 0xf) << (4 * (ib32 % 2)));
            o[qh_base + j] |= (uint8_t)((ibest >> 4) << (2 * (ib32 % 4)));
            const float q = __fmul_rn((float)cb[ibest], (float)ls);
            sumqx = __fmaf_rn(__fmul_rn(weight[j], q), xb[j], sumqx);
            sumq2 = __fmaf_rn(__fmul_rn(weight[j], q), q, sumq2);
        }
    }
    if (sumq2 > 0.0f) write_f16_le(o, __fdiv_rn(sumqx, sumq2));
}

static __device__ __forceinline__ float iq5_ks_sigma2(const float* xbl) {
    return __fmul_rn(iqk_sum_sq<false>(xbl, QK_K), 2.0f / (float)QK_K);
}

// IQ5_KS: a thread per 32-value block, its scale (0 for all but zeros) and its codebook
static __global__ void iq5_ks_search(const float* x, const float* imatrix, int64_t rows_per_imatrix, int64_t blocks,
                                     int cols, float* scales, uint8_t* shifted) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) return;
    const RowBlock at = row_block(x, imatrix, rows_per_imatrix, cols, b);
    scales[b] = 0.0f;
    shifted[b] = 0;
    float max;
    if (iqk_first_max(at.xb, BLOCK, &max) < IQ2_K_EPS) return;
    float fvals[64];
    for (int i = 0; i < 64; ++i) fvals[i] = (float)kIQ5NL[i];
    float weight[BLOCK];
    iqk_fill_weights_q(at.xb, at.qw, BLOCK, iq5_ks_sigma2(at.xbl), false, weight);
    bool is_shifted = false;
    scales[b] = iqk_find_best_scale(fvals, fvals + 32, kSimpleIQ5NL, 241, at.xb, weight, BLOCK, max, IQ5_KS_TRIES,
                                    1.0f, &is_shifted);
    shifted[b] = is_shifted;
}

// a thread per row, its super-blocks against `row_d`: an ordinary pass refits the header, GPTQ's (`sums` given, `cols`
// 256) chains its fit onto `sums` and writes each value's level
static __global__ void iq5_ks_encode(const float* x, const float* imatrix, int64_t rows_per_imatrix, int64_t rows,
                                     int cols, const float* scales, const uint8_t* shifted, const float* row_d,
                                     uint8_t* out, float* levels, float* sums) {
    const int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const int nsub = cols / BLOCK;
    const int64_t row_bytes = F32_ROW_SCALE + (int64_t)(cols / QK_K) * BLOCK_IQ5_KS;
    uint8_t* orow = out + row * row_bytes;
    for (int64_t i = 0; i < row_bytes; ++i) orow[i] = 0;
    const float d = row_d[row];
    write_f32_le(orow, d);
    const float id = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
    float sumqx = sums ? sums[2 * row] : 0.0f, sumq2 = sums ? sums[2 * row + 1] : 0.0f;
    float weight[BLOCK];
    for (int isub = 0; isub < nsub; ++isub) {
        const int64_t b = row * nsub + isub;
        const int ib = isub % 8;
        uint8_t* block = orow + F32_ROW_SCALE + isub / 8 * BLOCK_IQ5_KS;
        block[ib] = shifted[b];
        if (d == 0.0f) {
            if (levels) for (int j = 0; j < BLOCK; ++j) levels[b * BLOCK + j] = 0.0f;
            continue;
        }
        const int8_t* cb = shifted[b] ? (kIQ5NL + 32) : kIQ5NL;
        int l = nearest_int_fused_dev(0.5f, __fmaf_rn(id, scales[b], (float)IQ5_KS_SCALE_MAX));
        l = (l < 0 ? 0 : (l > IQ5_KS_SCALE_MAX ? IQ5_KS_SCALE_MAX : l)) << 1;
        block[ib] |= (uint8_t)l;
        l -= IQ5_KS_SCALE_MAX;
        const float dl = __fmul_rn(d, (float)l);
        const float idl = dl != 0.0f ? __fdiv_rn(1.0f, dl) : 0.0f;
        const RowBlock at = row_block(x, imatrix, rows_per_imatrix, cols, b);
        iqk_fill_weights_q(at.xb, at.qw, BLOCK, iq5_ks_sigma2(at.xbl), false, weight);
        for (int j = 0; j < BLOCK; ++j) {
            const int idx = iqk_best_index_iq5nl(cb, __fmul_rn(idl, at.xb[j]));
            block[8 + BLOCK * (ib / 2) + j] |= (uint8_t)((idx & 0xf) << (4 * (ib % 2)));
            block[136 + j] |= (uint8_t)((idx >> 4) << ib);
            const float q = (float)((int)cb[idx] * l);
            sumqx = __fmaf_rn(__fmul_rn(weight[j], q), at.xb[j], sumqx);
            sumq2 = __fmaf_rn(__fmul_rn(weight[j], q), q, sumq2);
            if (levels) levels[b * BLOCK + j] = q;
        }
    }
    if (sums) {
        sums[2 * row] = sumqx;
        sums[2 * row + 1] = sumq2;
    } else if (sumq2 > 0.0f) {
        write_f32_le(orow, __fdiv_rn(sumqx, sumq2));
    }
}

extern "C" int launch_iq3_k_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                     int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                     float* scales, uint8_t* shifted, float* row_d, uint8_t* out, cudaStream_t stream) {
    (void)weights; (void)terms; (void)scales; (void)shifted; (void)row_d;
    const int64_t values = rows * cols;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    iq3_k_super_kernel<<<grid(values / QK_K), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, values / QK_K, cols, out);
    return (int)cudaGetLastError();
}

extern "C" int launch_iq4_k_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                     int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                     float* scales, uint8_t* shifted, float* row_d, uint8_t* out, cudaStream_t stream) {
    (void)weights; (void)terms; (void)scales; (void)shifted; (void)row_d;
    const int64_t values = rows * cols;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    iq4_k_super_kernel<<<grid(values / QK_K), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, values / QK_K, cols, out);
    return (int)cudaGetLastError();
}

extern "C" int launch_iq5_k_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                     int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                     float* scales, uint8_t* shifted, float* row_d, uint8_t* out, cudaStream_t stream) {
    (void)weights; (void)terms; (void)scales; (void)shifted; (void)row_d;
    const int64_t values = rows * cols;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    iq5_k_super_kernel<<<grid(values / QK_K), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, values / QK_K, cols, out);
    return (int)cudaGetLastError();
}

extern "C" int launch_iq6_k_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                     int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                     float* scales, uint8_t* shifted, float* row_d, uint8_t* out, cudaStream_t stream) {
    (void)weights; (void)terms; (void)scales; (void)shifted; (void)row_d;
    const int64_t values = rows * cols;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    iq6_k_super_kernel<<<grid(values / QK_K), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, values / QK_K, cols, out);
    return (int)cudaGetLastError();
}

extern "C" int launch_iq5_ks_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                      int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                      float* scales, uint8_t* shifted, float* row_d, uint8_t* out, cudaStream_t stream) {
    (void)weights; (void)terms;
    const int64_t values = rows * cols;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    iq5_ks_search<<<grid(values / BLOCK), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, values / BLOCK, cols,
                                                                scales, shifted);
    iq4k_row_scale<<<grid(rows), THREADS, 0, stream>>>(scales, rows, cols, 0, 1.0f, row_d, nullptr);
    iq5_ks_encode<<<grid(rows), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, rows, cols, scales, shifted, row_d,
                                                      out, nullptr, nullptr);
    return (int)cudaGetLastError();
}

// GPTQ's pieces, as launch_iq4_ks_row_scale and launch_iq4_ks_super_fixed
extern "C" int launch_iq5_ks_row_scale(const float* x, const float* importance, int64_t rows,
                                       int64_t rows_per_importance, int cols, float* weights, float* scales,
                                       uint8_t* shifted, float* row_d, cudaStream_t stream) {
    (void)weights;
    const int64_t blocks = rows * (cols / BLOCK);
    iq5_ks_search<<<grid(blocks), THREADS, 0, stream>>>(x, importance, rows_per_importance, blocks, cols, scales,
                                                        shifted);
    iq4k_row_scale<<<grid(rows), THREADS, 0, stream>>>(scales, rows, cols, 0, 1.0f, row_d, nullptr);
    return (int)cudaGetLastError();
}

extern "C" int launch_iq5_ks_super_fixed(const float* x, const float* importance, int64_t rows,
                                         int64_t rows_per_importance, const float* row_d, float* weights,
                                         float* scales, uint8_t* shifted, uint8_t* out, float* terms, float* levels,
                                         float* sums, cudaStream_t stream) {
    (void)weights; (void)terms;
    const int64_t blocks = rows * (QK_K / BLOCK);
    iq5_ks_search<<<grid(blocks), THREADS, 0, stream>>>(x, importance, rows_per_importance, blocks, QK_K, scales,
                                                        shifted);
    iq5_ks_encode<<<grid(rows), THREADS, 0, stream>>>(x, importance, rows_per_importance, rows, QK_K, scales, shifted,
                                                      row_d, out, levels, sums);
    return (int)cudaGetLastError();
}

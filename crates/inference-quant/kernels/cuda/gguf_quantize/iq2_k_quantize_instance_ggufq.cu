// ik_llama.cpp's 2-bit table quantizers on the GPU: IQ2_K, IQ2_KS, IQ2_KL.
// Byte-for-byte port of crates/inference-quant/src/gguf/iqk_quantize.rs.
#include "iqk_common.cuh"

#define BLOCK_IQ2_K 76
#define BLOCK_IQ2_KS 70
#define BLOCK_IQ2_KL 86
#define F16_ROW_SCALE 2
#define IQ2_K_FUDGE 1.03f
#define IQ2_KL_FUDGE 1.025f
#define IQ2_KL_SIGMA_FACTOR 2.25f
#define IQ2_KS_TRIES 13
#define IQ2_KS_LEVELS 16
#define IQ2_KL_TRIES 5
#define IQ2_KL_LEVELS 32

static __constant__ int8_t kIQ2KLIndex[64] = {
    -1, -2, 0, -3, -4, 1, -5, -6, 2, -7, -8, 3, -9, 4, -10, 5, -11, 6, 7, -12, 8, 9, 10, -13, 11,
    -14, -15, -16, 12, 13, -17, 14, -18, -19, 15, 16, 17, 18, 19, -20, -21, 20, 21, 22, 23, 24,
    -22, -23, 25, -24, 26, -25, 27, -26, 28, 29, -27, -28, 30, -29, -30, 31, -31, -32};

static __constant__ uint8_t kIQ2KLNeighbours[32][8] = {
    {2, 0, 6, 11, 7, 3, 8, 15},     {0, 2, 3, 6, 7, 1, 8, 4},     {0, 1, 3, 4, 8, 7, 9, 6},
    {1, 0, 3, 4, 8, 9, 7, 10},      {1, 4, 5, 10, 9, 3, 8, 0},    {5, 1, 4, 10, 9, 14, 8, 3},
    {6, 2, 7, 0, 3, 11, 8, 15},     {3, 7, 0, 6, 8, 4, 12, 9},    {3, 4, 8, 9, 1, 7, 12, 10},
    {4, 10, 5, 9, 1, 8, 13, 14},    {11, 2, 6, 7, 20, 15, 25, 21},{8, 7, 3, 12, 9, 16, 17, 13},
    {14, 5, 10, 19, 9, 13, 4, 18},  {6, 15, 7, 11, 20, 21, 16, 2},{15, 7, 16, 6, 21, 12, 17, 22},
    {12, 16, 17, 8, 15, 7, 13, 22}, {19, 10, 13, 18, 14, 9, 12, 24},{11, 20, 25, 6, 15, 2, 21, 7},
    {20, 15, 21, 6, 11, 7, 16, 26}, {14, 19, 29, 10, 28, 18, 13, 24},{25, 11, 20, 21, 15, 6, 26, 30},
    {19, 24, 28, 18, 29, 23, 13, 17},{29, 19, 14, 28, 24, 18, 10, 13},{20, 26, 21, 25, 30, 15, 22, 16},
    {27, 26, 22, 23, 21, 30, 16, 24},{27, 24, 28, 31, 23, 18, 22, 17},{25, 30, 20, 26, 21, 11, 15, 22},
    {30, 26, 25, 20, 21, 27, 22, 15},{30, 27, 31, 26, 22, 23, 21, 24},{31, 27, 30, 26, 28, 23, 22, 24},
    {31, 28, 29, 27, 24, 23, 19, 18},{29, 28, 31, 24, 19, 27, 14, 18}};

static __device__ __forceinline__ float iq2k_four(const float s[4], const float v[4]) {
    return __fmaf_rn(s[3], v[3], __fmaf_rn(s[2], v[2], __fmaf_rn(s[0], v[0], __fmul_rn(s[1], v[1]))));
}

// IQ2_K: one thread per 256-value super-block (76 bytes)
static __global__ void iq2_k_super_kernel(const float* x, const float* imatrix, int64_t rows_per_imatrix,
                                          int64_t supers, int cols, uint8_t* out) {
    const int64_t sb = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (sb >= supers) return;
    const int per_row = cols / QK_K;
    const int64_t row = sb / per_row;
    const float* xbl = x + sb * QK_K;
    const float* qw_sb = imatrix ? imatrix + (row / rows_per_imatrix) * cols + (sb % per_row) * QK_K : nullptr;
    uint8_t* o = out + sb * BLOCK_IQ2_K;
    for (int i = 0; i < BLOCK_IQ2_K; ++i) o[i] = 0;

    const float s2 = __fdiv_rn(__fmul_rn(1.5f, iqk_sum_sq<true>(xbl, QK_K)), (float)QK_K);
    float scales[16] = {0};
    float sw[16] = {0};
    float weight[16];
    uint16_t extra = 0;
    float max_abs_scale = 0.0f;

    for (int ib = 0; ib < 16; ++ib) {
        const float* xb = xbl + 16 * ib;
        const float* qw = qw_sb ? qw_sb + 16 * ib : nullptr;
        iqk_fill_weights_q(xb, qw, 16, s2, true, weight);
        float wsum = 0.0f;
        for (int j = 0; j < 16; ++j) wsum = __fadd_rn(wsum, weight[j]);
        sw[ib] = wsum;
        float amax = 0.0f;
        for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(xb[j]));
        if (amax < IQ2_K_EPS) continue;

        int order[16];
        for (int j = 0; j < 16; ++j) order[j] = j;
        for (int j = 1; j < 16; ++j) {
            int key = order[j];
            float kv = xb[key];
            int k = j - 1;
            while (k >= 0 && (xb[order[k]] > kv || (xb[order[k]] == kv && order[k] > key))) {
                order[k + 1] = order[k];
                --k;
            }
            order[k + 1] = key;
        }
        float sumx[17], sumw[17];
        sumx[0] = 0.0f; sumw[0] = 0.0f;
        for (int j = 0; j < 16; ++j) {
            int jj = order[j];
            sumw[j + 1] = __fadd_rn(sumw[j], weight[jj]);
            sumx[j + 1] = __fmaf_rn(weight[jj], xb[jj], sumx[j]);
        }
        float best = 0.0f, d = 0.0f;
        bool is_shifted = false;
        for (int i1 = 0; i1 < 16; ++i1) {
            for (int i2 = i1; i2 < 16; ++i2) {
                for (int i3 = i2; i3 < 16; ++i3) {
                    const float gx[4] = {__fsub_rn(sumx[i1], sumx[0]), __fsub_rn(sumx[i2], sumx[i1]),
                                         __fsub_rn(sumx[i3], sumx[i2]), __fsub_rn(sumx[16], sumx[i3])};
                    const float gw[4] = {__fsub_rn(sumw[i1], sumw[0]), __fsub_rn(sumw[i2], sumw[i1]),
                                         __fsub_rn(sumw[i3], sumw[i2]), __fsub_rn(sumw[16], sumw[i3])};
                    for (int cfg = 0; cfg < 4; ++cfg) {
                        const bool shift = (cfg & 1) != 0;
                        const bool rev = (cfg & 2) != 0;
                        const int base = shift ? 4 : 0;
                        float v[4];
                        float gwv[4];
                        for (int k = 0; k < 4; ++k) {
                            v[k] = (float)kIQ2NL[base + (rev ? 3 - k : k)];
                            gwv[k] = __fmul_rn(gw[k], v[k]);
                        }
                        const float sumqx = iq2k_four(gx, v);
                        const float sumq2 = iq2k_four(gwv, v);
                        if (sumq2 > 0.0f && __fmul_rn(sumqx, sumqx) > __fmul_rn(best, sumq2)) {
                            d = __fdiv_rn(sumqx, sumq2);
                            best = __fmul_rn(d, sumqx);
                            is_shifted = shift;
                        }
                    }
                }
            }
        }
        scales[ib] = d;
        if (is_shifted) extra |= (uint16_t)(1u << ib);
        max_abs_scale = fmaxf(max_abs_scale, fabsf(d));
    }
    if (max_abs_scale == 0.0f) return;
    const float d = iqk_make_qx_scale(8, scales, sw, 16);
    if (d == 0.0f) return;
    write_u16_le(o + 2, extra);
    const float id = __fdiv_rn(1.0f, d);
    float sumqx = 0.0f, sumq2 = 0.0f;
    for (int ib = 0; ib < 16; ++ib) {
        int ls = nearest_int(__fmul_rn(id, scales[ib]));
        ls = ls < -8 ? -8 : (ls > 7 ? 7 : ls);
        o[4 + ib / 2] |= (uint8_t)((ls + 8) << (4 * (ib % 2)));
        const float dl = __fmul_rn(d, (float)ls);
        if (dl == 0.0f) continue;
        const int8_t* cb = (extra & (1u << ib)) ? (kIQ2NL + 4) : kIQ2NL;
        const float* xb = xbl + 16 * ib;
        const float* qw = qw_sb ? qw_sb + 16 * ib : nullptr;
        iqk_fill_weights_q(xb, qw, 16, s2, true, weight);
        const float idl = __fdiv_rn(1.0f, dl);
        const int ib32 = ib / 2;
        uint8_t* qs = o + 12 + 32 * (ib32 / 4) + 16 * (ib % 2);
        for (int j = 0; j < 16; ++j) {
            const int ibest = iqk_best_index_iq2nl(cb, __fmul_rn(idl, xb[j]));
            qs[j] |= (uint8_t)(ibest << (2 * (ib32 % 4)));
            const float q = (float)((int)cb[ibest] * ls);
            sumqx = __fmaf_rn(__fmul_rn(weight[j], q), xb[j], sumqx);
            sumq2 = __fmaf_rn(__fmul_rn(weight[j], q), q, sumq2);
        }
    }
    const float scale = sumq2 > 0.0f ? __fdiv_rn(sumqx, sumq2) : d;
    write_f16_le(o, __fmul_rn(IQ2_K_FUDGE, scale));
}

static __device__ void iq2ks_nearest_codes(const float* xb, float d, const int8_t* values, bool neg, uint8_t codes[32]) {
    for (int i = 0; i < 32; ++i) {
        float best = 0.0f;
        uint8_t code = 0;
        for (int j = 0; j < 4; ++j) {
            const float val = __fmul_rn(d, (float)values[j]);
            const float diff = neg ? __fadd_rn(xb[i], val) : __fsub_rn(xb[i], val);
            const float d2 = __fmul_rn(diff, diff);
            if (j == 0 || d2 < best) { best = d2; code = (uint8_t)j; }
        }
        codes[i] = code;
    }
}

static __device__ bool iq2ks_block_fit(float d, const float* xb, const float* w, const int8_t* values,
                                       float* out_d, float* out_score) {
    bool found = false;
    float best_d = 0.0f, best_score = 0.0f;
    uint8_t codes[32];
    for (int neg = 0; neg < 2; ++neg) {
        iq2ks_nearest_codes(xb, d, values, neg != 0, codes);
        float l0[LANES] = {0}, l1[LANES] = {0};
        for (int k = 0; k < 4; ++k) {
            for (int l = 0; l < LANES; ++l) {
                const int i = 8 * k + l;
                const float q = (float)values[codes[i]];
                const float wq = __fmul_rn(w[i], q);
                l0[l] = __fmaf_rn(wq, xb[i], l0[l]);
                l1[l] = __fmaf_rn(wq, q, l1[l]);
            }
        }
        const float sumqx = hsum8_f32(l0), sumq2 = hsum8_f32(l1);
        const bool better = !found ? (sumq2 > 0.0f) : (sumq2 > 0.0f && __fmul_rn(sumqx, sumqx) > __fmul_rn(best_score, sumq2));
        if (better) {
            found = true;
            best_d = __fdiv_rn(sumqx, sumq2);
            best_score = __fmul_rn(sumqx, best_d);
        }
    }
    if (found) { *out_d = best_d; *out_score = best_score; }
    return found;
}

static __device__ float iq2ks_rmse(float d, const float* xb, const float* w, const int8_t* values, uint8_t codes[32]) {
    iq2ks_nearest_codes(xb, d, values, false, codes);
    float lanes[LANES] = {0};
    for (int k = 0; k < 4; ++k) {
        for (int l = 0; l < LANES; ++l) {
            const int i = 8 * k + l;
            const float diff = __fmaf_rn(-d, (float)values[codes[i]], xb[i]);
            lanes[l] = __fmaf_rn(__fmul_rn(w[i], diff), diff, lanes[l]);
        }
    }
    return hsum8_f32(lanes);
}

static __device__ __forceinline__ float iq2_ks_sigma2(const float* xbl) {
    return __fdiv_rn(__fmul_rn(1.5f, iqk_sum_sq<true>(xbl, QK_K)), (float)QK_K);
}

// IQ2_KS: a thread per 32-value block, its scale (0 for all but zeros), its weights' sum and its codebook
static __global__ void iq2_ks_search(const float* x, const float* imatrix, int64_t rows_per_imatrix, int64_t blocks,
                                     int cols, float* scales, float* sw, uint8_t* shifted) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) return;
    const RowBlock at = row_block(x, imatrix, rows_per_imatrix, cols, b);
    float weight[BLOCK];
    iqk_fill_weights_q(at.xb, at.qw, BLOCK, iq2_ks_sigma2(at.xbl), true, weight);
    float sumw = 0.0f, max;
    for (int j = 0; j < BLOCK; ++j) sumw = __fadd_rn(sumw, weight[j]);
    sw[b] = sumw;
    scales[b] = 0.0f;
    shifted[b] = 0;
    if (iqk_first_max(at.xb, BLOCK, &max) < IQ2_KS_EPS) return;
    float d = __fdiv_rn(max, (float)kIQ2NL[7]);
    float best = 0.0f, td = 0.0f, ts = 0.0f;
    if (iq2ks_block_fit(d, at.xb, weight, kIQ2NL, &td, &ts)) { best = ts; d = td; }
    for (int s = 0; s < 2; ++s) {
        const int8_t* cb = s ? (kIQ2NL + 4) : kIQ2NL;
        for (int itry = -IQ2_KS_TRIES; itry <= IQ2_KS_TRIES; ++itry) {
            const float start = __fdiv_rn(max, __fmaf_rn(0.5f, (float)itry, (float)cb[0]));
            if (iq2ks_block_fit(start, at.xb, weight, cb, &td, &ts) && ts > best) {
                best = ts; d = td; shifted[b] = (uint8_t)s;
            }
        }
    }
    scales[b] = d;
}

// a thread per row: its scale from its blocks', and into `ls` (where given) each block's multiple of it plus 16
static __global__ void iq2_ks_row_scale(const float* scales, const float* sw, int64_t rows, int cols, int8_t* ls,
                                        float* row_d) {
    const int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const int nsub = cols / BLOCK;
    row_d[row] = iqk_make_qx_scale(IQ2_KS_LEVELS, scales + row * nsub, sw + row * nsub, nsub,
                                   ls ? ls + row * nsub : nullptr);
}

// a thread per row, its super-blocks against `row_d`: an ordinary pass starts from the row search's `all_ls` and refits
// the header; GPTQ's (`sums` given, `cols` 256) rounds each scale itself, adds its fit to `sums` and writes `levels`
static __global__ void iq2_ks_encode(const float* x, const float* imatrix, int64_t rows_per_imatrix, int64_t rows,
                                     int cols, const float* scales, const uint8_t* shifted, const int8_t* all_ls,
                                     const float* row_d, uint8_t* out, float* levels, float* sums) {
    const int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const int nsub = cols / BLOCK;
    const int64_t row_bytes = F16_ROW_SCALE + (int64_t)(cols / QK_K) * BLOCK_IQ2_KS;
    uint8_t* orow = out + row * row_bytes;
    for (int64_t i = 0; i < row_bytes; ++i) orow[i] = 0;
    const float d = row_d[row];
    float weight[BLOCK];
    float l0[LANES] = {0}, l1[LANES] = {0};
    for (int isub = 0; isub < nsub; ++isub) {
        const int64_t b = row * nsub + isub;
        const int ib = isub % 8;
        uint8_t* block = orow + F16_ROW_SCALE + isub / 8 * BLOCK_IQ2_KS;
        block[0] |= (uint8_t)(shifted[b] << ib);
        if (d == 0.0f) {
            if (levels) for (int j = 0; j < BLOCK; ++j) levels[b * BLOCK + j] = 0.0f;
            continue;
        }
        const RowBlock at = row_block(x, imatrix, rows_per_imatrix, cols, b);
        iqk_fill_weights_q(at.xb, at.qw, BLOCK, iq2_ks_sigma2(at.xbl), true, weight);
        const int8_t* cb = shifted[b] ? (kIQ2NL + 4) : kIQ2NL;
        const float scale = scales[b];
        int ls;
        if (all_ls) {
            ls = (int)all_ls[b];
        } else {
            ls = nearest_int(__fdiv_rn(scale, d));
            ls = (ls < -IQ2_KS_LEVELS ? -IQ2_KS_LEVELS : (ls > IQ2_KS_LEVELS - 1 ? IQ2_KS_LEVELS - 1 : ls)) +
                 IQ2_KS_LEVELS;
        }
        const float dl = __fmul_rn(d, (float)(ls - IQ2_KS_LEVELS));
        uint8_t c[BLOCK];
        const float rmse = iq2ks_rmse(dl, at.xb, weight, cb, c);
        const int step = ls > 0 && dl > scale ? -1 : (ls < 15 && dl < scale ? 1 : 0);
        if (step != 0) {
            uint8_t c2[BLOCK];
            if (iq2ks_rmse(__fmul_rn(d, (float)(ls + step - IQ2_KS_LEVELS)), at.xb, weight, cb, c2) < rmse) {
                ls += step;
                for (int j = 0; j < BLOCK; ++j) c[j] = c2[j];
            }
        }
        const float lsf = (float)(ls - IQ2_KS_LEVELS);
        uint8_t* qs = block + 6 + 32 * (ib / 4);
        for (int j = 0; j < BLOCK; ++j) {
            const float q = __fmul_rn(lsf, (float)cb[c[j]]);
            const float wq = __fmul_rn(weight[j], q);
            l0[j % LANES] = __fmaf_rn(wq, at.xb[j], l0[j % LANES]);
            l1[j % LANES] = __fmaf_rn(wq, q, l1[j % LANES]);
            qs[j] |= (uint8_t)(c[j] << (2 * (ib % 4)));
            if (levels) levels[b * BLOCK + j] = q;
        }
        block[1] |= (uint8_t)((ls >> 4) << ib);
        block[2 + ib / 2] |= (uint8_t)((ls & 0xf) << (4 * (ib % 2)));
    }
    if (d == 0.0f) return;
    const float sumqx = hsum8_f32(l0), sumq2 = hsum8_f32(l1);
    if (sums) {
        sums[2 * row] = __fadd_rn(sums[2 * row], sumqx);
        sums[2 * row + 1] = __fadd_rn(sums[2 * row + 1], sumq2);
        return;
    }
    write_f16_le(orow, sumq2 > 0.0f ? __fdiv_rn(sumqx, sumq2) : d);
}

static __device__ __forceinline__ int iq2_kl_index(const float g1_tbl[32], const float g2_tbl[32], float id,
                                                   float x0, float x1, float w0, float w1) {
    const float sx1 = __fmul_rn(id, x0), sx2 = __fmul_rn(id, x1);
    const int l1 = iqk_best_index_iq3nl(kIQ3NL, sx1);
    const int l2 = iqk_best_index_iq3nl(kIQ3NL, sx2);
    const int i = (int)kIQ2KLIndex[8 * l1 + l2];
    if (i >= 0) return i;
    float best = 3.402823466e+38f;
    int ibest = 0;
    const int row = -i - 1;
    for (int k = 0; k < 8; ++k) {
        const int n = (int)kIQ2KLNeighbours[row][k];
        const float d1 = __fsub_rn(g1_tbl[n], sx1);
        const float d2 = __fsub_rn(g2_tbl[n], sx2);
        const float score = __fmaf_rn(__fmul_rn(w0, d1), d1, __fmul_rn(__fmul_rn(w1, d2), d2));
        if (score < best) { best = score; ibest = n; }
    }
    return ibest;
}

static __device__ __forceinline__ float pair_sum(float sum, float a0, float a1, float b0, float b1) {
    return __fadd_rn(sum, __fmaf_rn(a0, b0, __fmul_rn(a1, b1)));
}

// each pair code's two values
struct PairGrid {
    float g1[32], g2[32];
};

static __device__ void load_pair_grid(PairGrid* g) {
    for (int j = 0; j < 64; ++j) {
        const int i = (int)kIQ2KLIndex[j];
        if (i >= 0) {
            g->g1[i] = (float)kIQ3NL[j / 8];
            g->g2[i] = (float)kIQ3NL[j % 8];
        }
    }
}

static __device__ void iq2_kl_weights(const RowBlock& at, float* weight) {
    if (at.qw) {
        const float s2 = __fmul_rn(iqk_sum_sq<true>(at.xbl, QK_K), IQ2_KL_SIGMA_FACTOR / (float)QK_K);
        iqk_fill_weights_q(at.xb, at.qw, BLOCK, s2, false, weight);
    } else {
        for (int j = 0; j < BLOCK; ++j) weight[j] = fabsf(at.xb[j]);
    }
}

// a block's fit (`sum w q x`, `sum w q q`) at the inverse scale `id`
static __device__ void iq2_kl_fit(const PairGrid& g, float id, const float* xb, const float* w, float sums[2]) {
    sums[0] = sums[1] = 0.0f;
    for (int j = 0; j < BLOCK; j += 2) {
        const int i = iq2_kl_index(g.g1, g.g2, id, xb[j], xb[j + 1], w[j], w[j + 1]);
        const float q1 = g.g1[i], q2 = g.g2[i];
        const float wq1 = __fmul_rn(w[j], q1), wq2 = __fmul_rn(w[j + 1], q2);
        sums[0] = pair_sum(sums[0], wq1, wq2, xb[j], xb[j + 1]);
        sums[1] = pair_sum(sums[1], wq1, wq2, q1, q2);
    }
}

// IQ2_KL: a thread per 32-value block, its scale (0 for all but zeros)
static __global__ void iq2_kl_search(const float* x, const float* imatrix, int64_t rows_per_imatrix, int64_t blocks,
                                     int cols, float* scales) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) return;
    const RowBlock at = row_block(x, imatrix, rows_per_imatrix, cols, b);
    scales[b] = 0.0f;
    float max;
    if (iqk_first_max(at.xb, BLOCK, &max) < IQ2_K_EPS) return;
    PairGrid g;
    load_pair_grid(&g);
    float weight[BLOCK];
    iq2_kl_weights(at, weight);
    const float values0 = (float)kIQ3NL[0];
    float d = __fdiv_rn(-max, values0), best = 0.0f;
    for (int itry = -IQ2_KL_TRIES - 1; itry <= IQ2_KL_TRIES; ++itry) {
        const bool first = itry == -IQ2_KL_TRIES - 1;
        const float id = first ? __fdiv_rn(1.0f, d) : __fdiv_rn(__fadd_rn((float)itry, values0), max);
        for (int sign = 0; sign < 2; ++sign) {
            float s[2];
            iq2_kl_fit(g, sign ? -id : id, at.xb, weight, s);
            if ((first && !sign) || (s[1] > 0.0f && __fmul_rn(s[0], s[0]) > __fmul_rn(best, s[1]))) {
                d = __fdiv_rn(s[0], s[1]);
                best = __fmul_rn(d, s[0]);
            }
        }
    }
    scales[b] = d;
}

// as iq2_ks_encode, for IQ2_KL
static __global__ void iq2_kl_encode(const float* x, const float* imatrix, int64_t rows_per_imatrix, int64_t rows,
                                     int cols, const float* scales, const float* row_d, uint8_t* out, float* levels,
                                     float* sums) {
    const int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const int nsub = cols / BLOCK;
    const int64_t row_bytes = F16_ROW_SCALE + (int64_t)(cols / QK_K) * BLOCK_IQ2_KL;
    uint8_t* orow = out + row * row_bytes;
    for (int64_t i = 0; i < row_bytes; ++i) orow[i] = 0;
    if (levels) for (int j = 0; j < cols; ++j) levels[row * cols + j] = 0.0f;
    const float d = row_d[row];
    if (d == 0.0f) return;
    PairGrid g;
    load_pair_grid(&g);
    const float id = __fdiv_rn(1.0f, d);
    float sumqx = sums ? sums[2 * row] : 0.0f, sumq2 = sums ? sums[2 * row + 1] : 0.0f;
    float weight[BLOCK];
    for (int isub = 0; isub < nsub; ++isub) {
        const int64_t b = row * nsub + isub;
        const int ib = isub % 8;
        uint8_t* block = orow + F16_ROW_SCALE + isub / 8 * BLOCK_IQ2_KL;
        const RowBlock at = row_block(x, imatrix, rows_per_imatrix, cols, b);
        const float* xb = at.xb;
        iq2_kl_weights(at, weight);
        int ls = nearest_int(__fmul_rn(id, scales[b]));
        ls = ls < -IQ2_KL_LEVELS ? -IQ2_KL_LEVELS : (ls > IQ2_KL_LEVELS - 1 ? IQ2_KL_LEVELS - 1 : ls);
        float best_score = 3.402823466e+38f;
        int best_ls = ls;
        const int lo = ls - 1 < -IQ2_KL_LEVELS ? -IQ2_KL_LEVELS : ls - 1;
        const int hi = ls + 1 > IQ2_KL_LEVELS - 1 ? IQ2_KL_LEVELS - 1 : ls + 1;
        for (int ils = lo; ils <= hi; ++ils) {
            const float dl = __fmul_rn(d, (float)ils);
            const float idl = dl != 0.0f ? __fdiv_rn(1.0f, dl) : 0.0f;
            float score = 0.0f;
            for (int j = 0; j < BLOCK; j += 2) {
                const int idx = iq2_kl_index(g.g1, g.g2, idl, xb[j], xb[j + 1], weight[j], weight[j + 1]);
                const float d1 = __fmaf_rn(dl, g.g1[idx], -xb[j]);
                const float d2 = __fmaf_rn(dl, g.g2[idx], -xb[j + 1]);
                score = __fadd_rn(score, __fmaf_rn(__fmul_rn(weight[j], d1), d1,
                                                   __fmul_rn(__fmul_rn(weight[j + 1], d2), d2)));
            }
            if (score < best_score) { best_score = score; best_ls = ils; }
        }
        ls = best_ls;
        const uint16_t uls = (uint16_t)(ls + IQ2_KL_LEVELS);
        block[2 + ib % 4] |= (uint8_t)((uls & 0xf) << (4 * (ib / 4)));
        block[ib / 4] |= (uint8_t)((uls >> 4) << (2 * (ib % 4)));
        if (ls == 0) continue;
        const float idl = __fdiv_rn(1.0f, __fmul_rn(d, (float)ls));
        for (int j = 0; j < BLOCK; j += 2) {
            const int idx = iq2_kl_index(g.g1, g.g2, idl, xb[j], xb[j + 1], weight[j], weight[j + 1]);
            block[6 + 16 * (ib / 2) + j / 2] |= (uint8_t)((idx & 0xf) << (4 * (ib % 2)));
            block[70 + j / 2] |= (uint8_t)((idx >> 4) << ib);
            const float q1 = __fmul_rn((float)ls, g.g1[idx]), q2 = __fmul_rn((float)ls, g.g2[idx]);
            const float wq1 = __fmul_rn(weight[j], q1), wq2 = __fmul_rn(weight[j + 1], q2);
            sumqx = pair_sum(sumqx, wq1, wq2, xb[j], xb[j + 1]);
            sumq2 = pair_sum(sumq2, wq1, wq2, q1, q2);
            if (levels) { levels[b * BLOCK + j] = q1; levels[b * BLOCK + j + 1] = q2; }
        }
    }
    if (sums) {
        sums[2 * row] = sumqx;
        sums[2 * row + 1] = sumq2;
        return;
    }
    write_f16_le(orow, __fmul_rn(IQ2_KL_FUDGE, sumq2 > 0.0f ? __fdiv_rn(sumqx, sumq2) : d));
}

extern "C" int launch_iq2_k_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                     int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                     float* scales, uint8_t* shifted, float* row_d, uint8_t* out, cudaStream_t stream) {
    (void)weights; (void)terms; (void)scales; (void)shifted; (void)row_d;
    const int64_t values = rows * cols;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    iq2_k_super_kernel<<<grid(values / QK_K), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, values / QK_K, cols, out);
    return (int)cudaGetLastError();
}

extern "C" int launch_iq2_ks_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                      int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                      float* scales, uint8_t* shifted, float* row_d, uint8_t* out, cudaStream_t stream) {
    const int64_t values = rows * cols;
    float* sw = weights;
    int8_t* ls = (int8_t*)terms;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    iq2_ks_search<<<grid(values / BLOCK), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, values / BLOCK, cols,
                                                                scales, sw, shifted);
    iq2_ks_row_scale<<<grid(rows), THREADS, 0, stream>>>(scales, sw, rows, cols, ls, row_d);
    iq2_ks_encode<<<grid(rows), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, rows, cols, scales, shifted, ls,
                                                      row_d, out, nullptr, nullptr);
    return (int)cudaGetLastError();
}

extern "C" int launch_iq2_kl_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                      int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                      float* scales, uint8_t* shifted, float* row_d, uint8_t* out, cudaStream_t stream) {
    (void)weights; (void)terms; (void)shifted;
    const int64_t values = rows * cols;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    iq2_kl_search<<<grid(values / BLOCK), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, values / BLOCK, cols,
                                                                scales);
    signed_row_scale<IQ2_KL_LEVELS><<<grid(rows), THREADS, 0, stream>>>(scales, rows, cols, 0, row_d, nullptr);
    iq2_kl_encode<<<grid(rows), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, rows, cols, scales, row_d, out,
                                                      nullptr, nullptr);
    return (int)cudaGetLastError();
}

// GPTQ's pieces, as launch_iq4_ks_row_scale and launch_iq4_ks_super_fixed: the kernels above over whole rows for their
// scales, then over a super-block of each row against them
extern "C" int launch_iq2_ks_row_scale(const float* x, const float* importance, int64_t rows,
                                       int64_t rows_per_importance, int cols, float* weights, float* scales,
                                       uint8_t* shifted, float* row_d, cudaStream_t stream) {
    const int64_t blocks = rows * (cols / BLOCK);
    float* sw = weights;
    iq2_ks_search<<<grid(blocks), THREADS, 0, stream>>>(x, importance, rows_per_importance, blocks, cols, scales, sw,
                                                        shifted);
    iq2_ks_row_scale<<<grid(rows), THREADS, 0, stream>>>(scales, sw, rows, cols, nullptr, row_d);
    return (int)cudaGetLastError();
}

extern "C" int launch_iq2_ks_super_fixed(const float* x, const float* importance, int64_t rows,
                                         int64_t rows_per_importance, const float* row_d, float* weights,
                                         float* scales, uint8_t* shifted, uint8_t* out, float* terms, float* levels,
                                         float* sums, cudaStream_t stream) {
    (void)terms;
    const int64_t blocks = rows * (QK_K / BLOCK);
    float* sw = weights;
    iq2_ks_search<<<grid(blocks), THREADS, 0, stream>>>(x, importance, rows_per_importance, blocks, QK_K, scales, sw,
                                                        shifted);
    iq2_ks_encode<<<grid(rows), THREADS, 0, stream>>>(x, importance, rows_per_importance, rows, QK_K, scales, shifted,
                                                      nullptr, row_d, out, levels, sums);
    return (int)cudaGetLastError();
}

extern "C" int launch_iq2_kl_row_scale(const float* x, const float* importance, int64_t rows,
                                       int64_t rows_per_importance, int cols, float* weights, float* scales,
                                       uint8_t* shifted, float* row_d, cudaStream_t stream) {
    (void)weights; (void)shifted;
    const int64_t blocks = rows * (cols / BLOCK);
    iq2_kl_search<<<grid(blocks), THREADS, 0, stream>>>(x, importance, rows_per_importance, blocks, cols, scales);
    signed_row_scale<IQ2_KL_LEVELS><<<grid(rows), THREADS, 0, stream>>>(scales, rows, cols, 0, row_d, nullptr);
    return (int)cudaGetLastError();
}

extern "C" int launch_iq2_kl_super_fixed(const float* x, const float* importance, int64_t rows,
                                         int64_t rows_per_importance, const float* row_d, float* weights,
                                         float* scales, uint8_t* shifted, uint8_t* out, float* terms, float* levels,
                                         float* sums, cudaStream_t stream) {
    (void)weights; (void)shifted; (void)terms;
    const int64_t blocks = rows * (QK_K / BLOCK);
    iq2_kl_search<<<grid(blocks), THREADS, 0, stream>>>(x, importance, rows_per_importance, blocks, QK_K, scales);
    iq2_kl_encode<<<grid(rows), THREADS, 0, stream>>>(x, importance, rows_per_importance, rows, QK_K, scales, row_d,
                                                      out, levels, sums);
    return (int)cudaGetLastError();
}

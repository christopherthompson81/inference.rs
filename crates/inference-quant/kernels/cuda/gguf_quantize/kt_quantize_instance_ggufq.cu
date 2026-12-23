// ik_llama.cpp's trellis quantizers on the GPU: IQ1_KT, IQ2_KT, IQ3_KT, IQ4_KT.
// Byte-for-byte port of crates/inference-quant/src/gguf/kt_quantize.rs.
// Precomputed cluster tables are uploaded once from CPU by quantize_cuda.rs.
// Each type splits into parallel per-block search/encode passes (one thread per 32-value block)
// and lightweight per-row scale/refit passes keeping exact CPU reduction order.
#include "iq4k_common.cuh"

#define KT_GROUP 8
#define KT_BLOCK 32
#define KT_NG 4
#define KT_NBLOCK 8
#define F32_ROW_SCALE 4
#define BLOCK_IQ1_KT 56
#define BLOCK_IQ2_KT 68
#define BLOCK_IQ3_KT 100
#define BLOCK_IQ4_KT 128

#define IQ4_KT_GROUP 4
#define IQ4_KT_NG 8
#define IQ4_KT_SCALE_OFFSET 64
#define IQ4_KT_TRIES 2
#define IQ4_KT_STEP 8.0f

#define IQ1_KT_FUDGE 1.07f
#define IQ1_KT_RETRY_STEP 8.0f
#define IQ3_KT_STEP 8.0f
#define IQ3_KT_TRIES 3
#define IQ2_KT_SIGMA_SCALE 2.0f
#define KT_EPS2 1e-14f
#define KT_WEIGHT 1e-4f
#define KT_EPS 1e-16f
#define KT_SCALE_TRIES 9

static __device__ __forceinline__ void kt_write_f32_le(uint8_t* dst, float v) {
    const uint32_t b = __float_as_uint(v);
    dst[0] = (uint8_t)b;
    dst[1] = (uint8_t)(b >> 8);
    dst[2] = (uint8_t)(b >> 16);
    dst[3] = (uint8_t)(b >> 24);
}

static __device__ __forceinline__ void kt_write_u32_le(uint8_t* dst, uint32_t v) {
    dst[0] = (uint8_t)v;
    dst[1] = (uint8_t)(v >> 8);
    dst[2] = (uint8_t)(v >> 16);
    dst[3] = (uint8_t)(v >> 24);
}

static __device__ __forceinline__ void kt_write_u16_le(uint8_t* dst, uint16_t v) {
    dst[0] = (uint8_t)v;
    dst[1] = (uint8_t)(v >> 8);
}

static __device__ __forceinline__ float kt_hsum8(const float v[8]) {
    const float r0 = __fadd_rn(v[0], v[4]);
    const float r1 = __fadd_rn(v[1], v[5]);
    const float r2 = __fadd_rn(v[2], v[6]);
    const float r3 = __fadd_rn(v[3], v[7]);
    return __fadd_rn(__fadd_rn(r0, r2), __fadd_rn(r1, r3));
}

// `best_index_iq4nl` over kValues[0..16] and kIndex[0..241]
static __device__ __forceinline__ int kt_best_index_iq4nl(float x) {
    int ix = (int)x - (int)kValues[0];
    if (ix < 0 || ix >= 241) return ix < 0 ? 0 : 15;
    ix = (int)kIndex[ix];
    if (ix < 16) return ix;
    return __fsub_rn(x, (float)kValues[ix - 16]) < __fsub_rn((float)kValues[ix - 15], x) ? ix - 16 : ix - 15;
}

static __device__ __forceinline__ int kt_bin5(float x) {
    if (x < -48.0f) return 0;
    if (x < -16.0f) return 1;
    if (x < 16.0f) return 2;
    if (x < 48.0f) return 3;
    return 4;
}

struct KtTableDev {
    const float* values;
    const float* mid;
    const uint32_t* in_cluster;
    const float* c_values;
    const uint32_t* cluster_off;
    const uint32_t* cluster_len;
    uint32_t ncodes;
};

struct Kt4TableDev {
    const float* values;
    const uint32_t* in_cluster;
    const float* c_values;
    const uint32_t* cluster_off;
};

// `hsum8x8` computes each candidate's sum as ((s0+s4)+(s2+s6))+((s1+s5)+(s3+s7)) independently,
// so evaluating one candidate at a time avoids a 64-float local array and register spills.
static __device__ void kt_find_best_match(const KtTableDev& t, float d, const float* xb, const float* w, uint32_t out[KT_NG]) {
    if (d == 0.0f) {
        for (int l = 0; l < KT_NG; ++l) out[l] = 0;
        return;
    }
    const float id = __fdiv_rn(1.0f, d);
    for (int l = 0; l < KT_NG; ++l) {
        float vx[8], vw[8];
        int u = 0;
        for (int k = 0; k < KT_GROUP; ++k) {
            vx[k] = __fmul_rn(id, xb[KT_GROUP * l + k]);
            vw[k] = w[KT_GROUP * l + k];
            if (vx[k] > t.mid[k]) u |= (1 << k);
        }
        const uint32_t cluster_n = t.cluster_len[u];
        const uint32_t coff = t.cluster_off[u];
        const bool empty = cluster_n == 0;
        const uint32_t count = empty ? t.ncodes : cluster_n;
        const float* vals = empty ? t.values : (t.c_values + (size_t)coff * KT_GROUP);
        const uint32_t* pts = t.in_cluster + coff;

        float best = 1e38f;
        uint32_t jbest = 0;
        for (uint32_t j = 0; j < count; ++j) {
            const float* q = vals + (size_t)j * KT_GROUP;
            float s[8];
            for (int k = 0; k < KT_GROUP; ++k) {
                const float diff = __fsub_rn(q[k], vx[k]);
                s[k] = __fmul_rn(vw[k], __fmul_rn(diff, diff));
            }
            const float score = kt_hsum8(s);
            if (score < best) { best = score; jbest = j; }
        }
        out[l] = empty ? jbest : pts[jbest];
    }
}

static __device__ void kt_find_best_scale(const KtTableDev& t, const float* xb, const float* w, const uint32_t idx[KT_NG],
                                          float* out_d, float* out_score) {
    float vqx[8] = {0}, vq2[8] = {0};
    for (int l = 0; l < KT_NG; ++l) {
        const float* q = t.values + (size_t)idx[l] * KT_GROUP;
        for (int k = 0; k < KT_GROUP; ++k) {
            const float vqw = __fmul_rn(q[k], w[KT_GROUP * l + k]);
            vqx[k] = __fmaf_rn(vqw, xb[KT_GROUP * l + k], vqx[k]);
            vq2[k] = __fmaf_rn(vqw, q[k], vq2[k]);
        }
    }
    const float sumqx = kt_hsum8(vqx), sumq2 = kt_hsum8(vq2);
    if (sumq2 > 0.0f) {
        *out_d = __fdiv_rn(sumqx, sumq2);
        *out_score = __fdiv_rn(__fmul_rn(sumqx, sumqx), sumq2);
    } else {
        *out_d = 0.0f;
        *out_score = 0.0f;
    }
}

static __device__ void kt4_find_best_match(const Kt4TableDev& t, float d, const float* xb, const float* w,
                                           uint32_t out[IQ4_KT_NG]) {
    if (d == 0.0f) {
        for (int l = 0; l < IQ4_KT_NG; ++l) out[l] = 0;
        return;
    }
    const int lane_order[8] = {0, 2, 4, 6, 1, 3, 5, 7};
    const float id = __fdiv_rn(1.0f, d);
    for (int l = 0; l < IQ4_KT_NG; ++l) {
        float vx[4], vw[4];
        for (int k = 0; k < 4; ++k) {
            vx[k] = __fmul_rn(id, xb[4 * l + k]);
            vw[k] = w[4 * l + k];
        }
        const int u = kt_bin5(vx[0]) + 5 * kt_bin5(vx[1]) + 25 * kt_bin5(vx[2]) + 125 * kt_bin5(vx[3]);
        const uint32_t coff = t.cluster_off[u];
        const uint32_t cluster_n = t.cluster_off[u + 1] - coff;
        const uint32_t* pts = t.in_cluster + coff;
        const float* vals = t.c_values + (size_t)coff * 4;
        float vbest[8];
        uint32_t vidx[8];
        for (int lane = 0; lane < 8; ++lane) { vbest[lane] = 1e38f; vidx[lane] = 0xffffffffu; }
        for (uint32_t j = 0; j < cluster_n; j += 8) {
            for (int lane = 0; lane < 8; ++lane) {
                const uint32_t off = j + lane_order[lane];
                const float* q = vals + (size_t)off * 4;
                float s[4];
                for (int k = 0; k < 4; ++k) {
                    const float diff = __fsub_rn(q[k], vx[k]);
                    s[k] = __fmul_rn(vw[k], __fmul_rn(diff, diff));
                }
                const float score = __fadd_rn(__fadd_rn(s[0], s[2]), __fadd_rn(s[1], s[3]));
                if (score < vbest[lane]) { vbest[lane] = score; vidx[lane] = off; }
            }
        }
        float best = 1e38f;
        uint32_t jbest = 0;
        for (int lane = 0; lane < 8; ++lane) {
            if (vbest[lane] < best) { best = vbest[lane]; jbest = vidx[lane]; }
        }
        out[l] = pts[jbest];
    }
}

static __device__ void kt4_find_best_scale(const Kt4TableDev& t, const float* xb, const float* w,
                                           const uint32_t idx[IQ4_KT_NG], float* out_d, float* out_score) {
    float vqx[8] = {0}, vq2[8] = {0};
    for (int l = 0; l < KT_BLOCK; l += 8) {
        const float* q0 = t.values + (size_t)idx[l / 4] * 4;
        const float* q1 = t.values + (size_t)idx[l / 4 + 1] * 4;
        for (int k = 0; k < 4; ++k) {
            const float vqw0 = __fmul_rn(q0[k], w[l + k]);
            vqx[k] = __fmaf_rn(vqw0, xb[l + k], vqx[k]);
            vq2[k] = __fmaf_rn(vqw0, q0[k], vq2[k]);
            const float vqw1 = __fmul_rn(q1[k], w[l + 4 + k]);
            vqx[k + 4] = __fmaf_rn(vqw1, xb[l + 4 + k], vqx[k + 4]);
            vq2[k + 4] = __fmaf_rn(vqw1, q1[k], vq2[k + 4]);
        }
    }
    const float sumqx = kt_hsum8(vqx), sumq2 = kt_hsum8(vq2);
    if (sumq2 > 0.0f) {
        *out_d = __fdiv_rn(sumqx, sumq2);
        *out_score = __fdiv_rn(__fmul_rn(sumqx, sumqx), sumq2);
    } else {
        *out_d = 0.0f;
        *out_score = 0.0f;
    }
}

// Compute weights and row amax: one thread per 32-value block (`row_amax` stored in `scales_buf` temporarily? No, recomputed in a fast row pass).
template <bool FUSED>
static __global__ void kt_weights_kernel(const float* x, const float* imatrix, int64_t rows_per_imatrix,
                                         int64_t total_blocks, int cols, float* weights_buf) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blocks) return;
    const int nsub = cols / KT_BLOCK;
    const int64_t row = b / nsub;
    const int ib_row = (int)(b % nsub);
    const int sb_row = ib_row / KT_NBLOCK;
    const float* xbl = x + row * cols + sb_row * QK_K;
    const float* xb = x + b * KT_BLOCK;
    float* wb = weights_buf + b * KT_BLOCK;

    float sumx2 = 0.0f;
    for (int i = 0; i < QK_K; ++i) {
        sumx2 = FUSED ? __fmaf_rn(xbl[i], xbl[i], sumx2) : __fadd_rn(sumx2, __fmul_rn(xbl[i], xbl[i]));
    }
    if (sumx2 < KT_EPS2 * (float)QK_K) {
        for (int j = 0; j < KT_BLOCK; ++j) wb[j] = KT_WEIGHT;
        return;
    }
    const float s2 = __fdiv_rn(__fmul_rn(IQ2_KT_SIGMA_SCALE, sumx2), (float)QK_K);
    if (imatrix) {
        const float* qw = imatrix + (row / rows_per_imatrix) * cols + ib_row * KT_BLOCK;
        float sumwx = 0.0f, sumw2 = 0.0f, sx2 = 0.0f;
        for (int j = 0; j < KT_BLOCK; ++j) {
            wb[j] = __fmul_rn(qw[j], __fsqrt_rn(__fmaf_rn(xb[j], xb[j], s2)));
            sumwx = __fmaf_rn(wb[j], fabsf(xb[j]), sumwx);
            sumw2 = __fmaf_rn(wb[j], wb[j], sumw2);
            sx2 = __fmaf_rn(xb[j], xb[j], sx2);
        }
        if (sx2 < KT_EPS2 || sumw2 < KT_EPS2 || sumwx < KT_EPS2) {
            for (int j = 0; j < KT_BLOCK; ++j) wb[j] = KT_WEIGHT;
        }
    } else {
        const float q = __fmul_rn(0.25f, s2);
        for (int j = 0; j < KT_BLOCK; ++j) wb[j] = __fmaf_rn(xb[j], xb[j], q);
    }
}

static __device__ __forceinline__ float kt_row_amax(const float* xrow, int cols) {
    float m = 0.0f;
    for (int i = 0; i < cols; ++i) m = fmaxf(m, fabsf(xrow[i]));
    return m;
}

// ---------- IQ1_KT / IQ2_KT (parallel per-block search + encode) ----------
template <bool IS_IQ2>
static __global__ void kt_signed_search_block(const float* x, const float* weights_buf, int64_t total_blocks,
                                              int cols, KtTableDev t, float* scales_buf, uint32_t* idx_buf) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blocks) return;
    const int nsub = cols / KT_BLOCK;
    const int64_t row = b / nsub;
    const float* xb = x + b * KT_BLOCK;
    const float* w = weights_buf + b * KT_BLOCK;
    float amax = 0.0f;
    for (int j = 0; j < KT_BLOCK; ++j) amax = fmaxf(amax, fabsf(xb[j]));
    if (amax < KT_EPS) {
        scales_buf[b] = 0.0f;
        for (int g = 0; g < KT_NG; ++g) idx_buf[b * KT_NG + g] = 0;
        return;
    }
    const float amax_row = kt_row_amax(x + row * cols, cols);
    const float scale_0 = fmaxf(90.0f, __fdiv_rn(__fmul_rn(124.0f, amax), amax_row));
    uint32_t idx_p[KT_NG], idx_m[KT_NG];
    float dp, score_p, dm, score_m;
    kt_find_best_match(t, __fdiv_rn(amax, scale_0), xb, w, idx_p);
    kt_find_best_scale(t, xb, w, idx_p, &dp, &score_p);
    kt_find_best_match(t, __fdiv_rn(-amax, scale_0), xb, w, idx_m);
    kt_find_best_scale(t, xb, w, idx_m, &dm, &score_m);
    float scale = score_p > score_m ? dp : dm;
    float score = score_p > score_m ? score_p : score_m;
    uint32_t idx[KT_NG];
    for (int g = 0; g < KT_NG; ++g) idx[g] = score_p > score_m ? idx_p[g] : idx_m[g];
    if (!IS_IQ2) {
        const float scale_1 = __fsub_rn(scale_0, IQ1_KT_RETRY_STEP);
        float dp1, score_p1, dm1, score_m1;
        kt_find_best_match(t, __fdiv_rn(amax, scale_1), xb, w, idx_p);
        kt_find_best_scale(t, xb, w, idx_p, &dp1, &score_p1);
        kt_find_best_match(t, __fdiv_rn(-amax, scale_1), xb, w, idx_m);
        kt_find_best_scale(t, xb, w, idx_m, &dm1, &score_m1);
        if (score_p1 > score || score_m1 > score) {
            scale = score_p1 > score_m1 ? dp1 : dm1;
            for (int g = 0; g < KT_NG; ++g) idx[g] = score_p1 > score_m1 ? idx_p[g] : idx_m[g];
        }
    }
    scales_buf[b] = scale;
    for (int g = 0; g < KT_NG; ++g) idx_buf[b * KT_NG + g] = idx[g];
}

template <bool IS_IQ2>
static __global__ void kt_signed_row_scale(const float* x, const float* weights_buf, int64_t rows, int cols,
                                           KtTableDev t, const float* scales_buf, const uint32_t* idx_buf,
                                           uint8_t* out) {
    const int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const int nblock = cols / QK_K;
    const int nsub = nblock * KT_NBLOCK;
    const int block_bytes = IS_IQ2 ? BLOCK_IQ2_KT : BLOCK_IQ1_KT;
    const float fudge = IS_IQ2 ? 1.0f : IQ1_KT_FUDGE;
    const int64_t row_bytes = F32_ROW_SCALE + (int64_t)nblock * block_bytes;
    uint8_t* orow = out + row * row_bytes;
    for (int64_t i = 0; i < row_bytes; ++i) orow[i] = 0;

    const float* scales = scales_buf + row * nsub;
    float amax_scale = 0.0f, max_scale = 0.0f;
    for (int ib = 0; ib < nsub; ++ib) {
        if (fabsf(scales[ib]) > amax_scale) { amax_scale = fabsf(scales[ib]); max_scale = scales[ib]; }
    }
    if (max_scale == 0.0f) return;

    const float* xrow = x + row * cols;
    const float* weights = weights_buf + row * cols;
    const uint32_t* all_idx = idx_buf + row * (cols / KT_GROUP);
    const float v0 = (float)kValues[0];
    float d = __fdiv_rn(max_scale, v0);
    float best = 0.0f;
    for (int itry = -KT_SCALE_TRIES; itry <= KT_SCALE_TRIES; ++itry) {
        const float id = __fdiv_rn((float)((int)kValues[0] + itry), max_scale);
        float sumqx = 0.0f, sumq2 = 0.0f;
        for (int ib = 0; ib < nsub; ++ib) {
            const float dl = (float)kValues[kt_best_index_iq4nl(__fmul_rn(id, scales[ib]))];
            for (int ig = 0; ig < KT_NG; ++ig) {
                const float* code = t.values + (size_t)all_idx[ib * KT_NG + ig] * KT_GROUP;
                for (int j = 0; j < KT_GROUP; ++j) {
                    const int jj = ib * KT_BLOCK + ig * KT_GROUP + j;
                    const float qv = __fmul_rn(dl, code[j]);
                    sumqx = __fmaf_rn(__fmul_rn(weights[jj], xrow[jj]), qv, sumqx);
                    sumq2 = __fmaf_rn(__fmul_rn(weights[jj], qv), qv, sumq2);
                }
            }
        }
        if (sumq2 > 0.0f && __fmul_rn(sumqx, sumqx) > __fmul_rn(best, sumq2)) {
            d = __fdiv_rn(sumqx, sumq2);
            best = __fmul_rn(d, sumqx);
        }
    }
    const float id = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
    uint8_t* blocks = orow + F32_ROW_SCALE;
    for (int ibl = 0; ibl < nblock; ++ibl) {
        uint8_t* block = blocks + ibl * block_bytes;
        for (int ib = 0; ib < KT_NBLOCK; ++ib) {
            const uint8_t code = (uint8_t)kt_best_index_iq4nl(__fmul_rn(id, scales[ibl * KT_NBLOCK + ib]));
            if (IS_IQ2) block[ib % 4] |= (uint8_t)(code << (4 * (ib / 4)));
            else block[ib] = code;
        }
    }
    // Temporarily store un-fudged `d` in header for the encode kernel; refit writes final fudged scale
    kt_write_f32_le(orow, d);
    (void)fudge;
}

template <bool IS_IQ2>
static __global__ void kt_signed_encode_block(const float* x, const float* weights_buf, int64_t total_blocks,
                                              int cols, KtTableDev t, uint32_t* idx_buf, uint8_t* out) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blocks) return;
    const int nblock = cols / QK_K;
    const int nsub = nblock * KT_NBLOCK;
    const int block_bytes = IS_IQ2 ? BLOCK_IQ2_KT : BLOCK_IQ1_KT;
    const int64_t row_bytes = F32_ROW_SCALE + (int64_t)nblock * block_bytes;
    const int64_t row = b / nsub;
    const int ib_row = (int)(b % nsub);
    const int ibl = ib_row / KT_NBLOCK;
    const int ib = ib_row % KT_NBLOCK;
    uint8_t* orow = out + row * row_bytes;
    uint32_t header_bits = (uint32_t)orow[0] | ((uint32_t)orow[1] << 8) | ((uint32_t)orow[2] << 16) | ((uint32_t)orow[3] << 24);
    const float d = __uint_as_float(header_bits);
    if (d == 0.0f) return;
    uint8_t* block = orow + F32_ROW_SCALE + ibl * block_bytes;
    const uint8_t sc = IS_IQ2 ? (uint8_t)((block[ib % 4] >> (4 * (ib / 4))) & 0xf) : (uint8_t)(block[ib] & 0xf);
    const float dl = __fmul_rn(d, (float)kValues[sc]);
    const float* xb = x + b * KT_BLOCK;
    const float* w = weights_buf + b * KT_BLOCK;
    uint32_t best_idx[KT_NG];
    kt_find_best_match(t, dl, xb, w, best_idx);
    uint32_t* prev = idx_buf + b * KT_NG;
    float mse1 = 0.0f, mse2 = 0.0f;
    for (int ig = 0; ig < KT_NG; ++ig) {
        const float* q1 = t.values + (size_t)prev[ig] * KT_GROUP;
        const float* q2 = t.values + (size_t)best_idx[ig] * KT_GROUP;
        for (int j = 0; j < KT_GROUP; ++j) {
            const int jj = ig * KT_GROUP + j;
            const float d1 = __fmaf_rn(-dl, q1[j], xb[jj]);
            const float d2 = __fmaf_rn(-dl, q2[j], xb[jj]);
            mse1 = __fmaf_rn(__fmul_rn(w[jj], d1), d1, mse1);
            mse2 = __fmaf_rn(__fmul_rn(w[jj], d2), d2, mse2);
        }
    }
    if (mse1 >= mse2) {
        for (int ig = 0; ig < KT_NG; ++ig) prev[ig] = best_idx[ig];
    }
}

template <bool IS_IQ2>
static __global__ void kt_signed_refit_row(const float* x, const float* weights_buf, int64_t rows, int cols,
                                           KtTableDev t, const uint32_t* idx_buf, uint8_t* out) {
    const int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const int nblock = cols / QK_K;
    const int block_bytes = IS_IQ2 ? BLOCK_IQ2_KT : BLOCK_IQ1_KT;
    const float fudge = IS_IQ2 ? 1.0f : IQ1_KT_FUDGE;
    const int64_t row_bytes = F32_ROW_SCALE + (int64_t)nblock * block_bytes;
    uint8_t* orow = out + row * row_bytes;
    uint32_t header_bits = (uint32_t)orow[0] | ((uint32_t)orow[1] << 8) | ((uint32_t)orow[2] << 16) | ((uint32_t)orow[3] << 24);
    const float d = __uint_as_float(header_bits);
    if (d == 0.0f) return;
    const float* xrow = x + row * cols;
    const float* weights = weights_buf + row * cols;
    const uint32_t* all_idx = idx_buf + row * (cols / KT_GROUP);
    uint8_t* blocks = orow + F32_ROW_SCALE;
    float sumqx = 0.0f, sumq2 = 0.0f;
    for (int ibl = 0; ibl < nblock; ++ibl) {
        uint8_t* block = blocks + ibl * block_bytes;
        for (int ib = 0; ib < KT_NBLOCK; ++ib) {
            const int at = ibl * QK_K + ib * KT_BLOCK;
            const uint8_t sc = IS_IQ2 ? (uint8_t)((block[ib % 4] >> (4 * (ib / 4))) & 0xf) : (uint8_t)(block[ib] & 0xf);
            const float ls = (float)kValues[sc];
            for (int j = 0; j < KT_NG; ++j) {
                const uint32_t index = all_idx[at / KT_GROUP + j];
                if (IS_IQ2) {
                    kt_write_u16_le(block + 4 + 2 * (ib * KT_NG + j), (uint16_t)index);
                } else {
                    block[8 + ib * KT_NG + j] = (uint8_t)(index & 0xff);
                    block[40 + (ib % 4) * KT_NG + j] |= (uint8_t)(((index >> 8) & 0xf) << (4 * (ib / 4)));
                    block[ib] |= (uint8_t)((index >> 12) << (4 + j));
                }
                const float* ql = t.values + (size_t)index * KT_GROUP;
                for (int k = 0; k < KT_GROUP; ++k) {
                    const float qv = __fmul_rn(ql[k], ls);
                    const float wl = weights[at + KT_GROUP * j + k], xl = xrow[at + KT_GROUP * j + k];
                    sumqx = __fmaf_rn(__fmul_rn(wl, xl), qv, sumqx);
                    sumq2 = __fmaf_rn(__fmul_rn(wl, qv), qv, sumq2);
                }
            }
        }
    }
    const float final_d = sumq2 > 0.0f ? __fdiv_rn(sumqx, sumq2) : d;
    kt_write_f32_le(orow, __fmul_rn(final_d, fudge));
}

// ---------- IQ3_KT (parallel per-block search + encode) ----------
static __global__ void kt_iq3_search_block(const float* x, const float* weights_buf, int64_t total_blocks,
                                           int cols, KtTableDev t, float* scales_buf, float* qtmp_buf) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blocks) return;
    const int nsub = cols / KT_BLOCK;
    const int64_t row = b / nsub;
    const float* xb = x + b * KT_BLOCK;
    float xaux[KT_BLOCK];
    float amax = 0.0f;
    for (int j = 0; j < KT_BLOCK; ++j) {
        xaux[j] = fabsf(xb[j]);
        amax = fmaxf(amax, xaux[j]);
    }
    if (amax < KT_EPS) {
        scales_buf[b] = 0.0f;
        for (int j = 0; j < KT_BLOCK; ++j) qtmp_buf[b * KT_BLOCK + j] = 0.0f;
        return;
    }
    const float amax_row = kt_row_amax(x + row * cols, cols);
    const float* w = weights_buf + b * KT_BLOCK;
    const float scale_0 = fmaxf(84.0f, __fdiv_rn(__fmul_rn(123.0f, amax), amax_row));
    float best = 0.0f, best_scale = 0.0f;
    uint32_t best_idx[KT_NG] = {0};
    for (int itry = -IQ3_KT_TRIES; itry <= IQ3_KT_TRIES; ++itry) {
        const float s = __fmaf_rn(IQ3_KT_STEP, (float)itry, scale_0);
        uint32_t idx[KT_NG];
        float d, score;
        kt_find_best_match(t, __fdiv_rn(amax, s), xaux, w, idx);
        kt_find_best_scale(t, xaux, w, idx, &d, &score);
        if (score > best) {
            best = score;
            best_scale = d;
            for (int g = 0; g < KT_NG; ++g) best_idx[g] = idx[g];
        }
    }
    scales_buf[b] = best_scale;
    for (int ig = 0; ig < KT_NG; ++ig) {
        const float* c = t.values + (size_t)best_idx[ig] * KT_GROUP;
        for (int j = 0; j < KT_GROUP; ++j) qtmp_buf[b * KT_BLOCK + ig * KT_GROUP + j] = c[j];
    }
}

static __global__ void kt_iq3_row_scale(const float* x, const float* weights_buf, int64_t rows, int cols,
                                        const float* scales_buf, const float* qtmp_buf, uint8_t* out) {
    const int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const int nblock = cols / QK_K;
    const int nsub = nblock * KT_NBLOCK;
    const int64_t row_bytes = F32_ROW_SCALE + (int64_t)nblock * BLOCK_IQ3_KT;
    uint8_t* orow = out + row * row_bytes;
    for (int64_t i = 0; i < row_bytes; ++i) orow[i] = 0;

    const float* xrow = x + row * cols;
    const float* scales = scales_buf + row * nsub;
    const float* qtmp = qtmp_buf + row * cols;
    const float* weights = weights_buf + row * cols;
    float amax_scale = 0.0f, max_scale = 0.0f;
    for (int ib = 0; ib < nsub; ++ib) {
        if (fabsf(scales[ib]) > amax_scale) { amax_scale = fabsf(scales[ib]); max_scale = scales[ib]; }
    }
    if (max_scale == 0.0f) return;

    float d = __fdiv_rn(max_scale, 15.0f);
    float best = 0.0f;
    for (int itry = -KT_SCALE_TRIES; itry <= KT_SCALE_TRIES; ++itry) {
        const float id = __fdiv_rn(__fmaf_rn((float)itry, 0.2f, 15.0f), max_scale);
        float sumqx = 0.0f, sumq2 = 0.0f;
        for (int ib = 0; ib < nsub; ++ib) {
            int l = nearest_int(__fmul_rn(id, scales[ib]));
            l = l < 0 ? 0 : (l > 15 ? 15 : l);
            const float dl = (float)l;
            for (int j = 0; j < KT_BLOCK; ++j) {
                const int jj = ib * KT_BLOCK + j;
                const float qv = __fmul_rn(dl, qtmp[jj]);
                sumqx = __fmaf_rn(__fmul_rn(weights[jj], fabsf(xrow[jj])), qv, sumqx);
                sumq2 = __fmaf_rn(__fmul_rn(weights[jj], qv), qv, sumq2);
            }
        }
        if (sumq2 > 0.0f && __fmul_rn(sumqx, sumqx) > __fmul_rn(best, sumq2)) {
            d = __fdiv_rn(sumqx, sumq2);
            best = __fmul_rn(d, sumqx);
        }
    }
    const float id = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
    uint8_t* blocks = orow + F32_ROW_SCALE;
    for (int ibl = 0; ibl < nblock; ++ibl) {
        for (int ib = 0; ib < 4; ++ib) {
            const float* s = scales + ibl * KT_NBLOCK;
            int c0 = nearest_int(__fmul_rn(id, s[ib]));
            int c1 = nearest_int(__fmul_rn(id, s[ib + 4]));
            c0 = c0 < 0 ? 0 : (c0 > 15 ? 15 : c0);
            c1 = c1 < 0 ? 0 : (c1 > 15 ? 15 : c1);
            blocks[ibl * BLOCK_IQ3_KT + ib] = (uint8_t)(c0 | (c1 << 4));
        }
    }
    kt_write_f32_le(orow, d);
}

static __global__ void kt_iq3_encode_block(const float* x, const float* weights_buf, int64_t total_blocks,
                                           int cols, KtTableDev t, uint32_t* idx_buf, uint8_t* out) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blocks) return;
    const int nblock = cols / QK_K;
    const int nsub = nblock * KT_NBLOCK;
    const int64_t row_bytes = F32_ROW_SCALE + (int64_t)nblock * BLOCK_IQ3_KT;
    const int64_t row = b / nsub;
    const int ib_row = (int)(b % nsub);
    const int ibl = ib_row / KT_NBLOCK;
    const int ib = ib_row % KT_NBLOCK;
    uint8_t* orow = out + row * row_bytes;
    uint32_t header_bits = (uint32_t)orow[0] | ((uint32_t)orow[1] << 8) | ((uint32_t)orow[2] << 16) | ((uint32_t)orow[3] << 24);
    const float d = __uint_as_float(header_bits);
    if (d == 0.0f) return;
    uint8_t* block = orow + F32_ROW_SCALE + ibl * BLOCK_IQ3_KT;
    const float* xb = x + b * KT_BLOCK;
    const float* w = weights_buf + b * KT_BLOCK;
    float xaux[KT_BLOCK];
    for (int j = 0; j < KT_BLOCK; ++j) xaux[j] = fabsf(xb[j]);
    const float ls = (float)((block[ib % 4] >> (4 * (ib / 4))) & 0xf);
    uint32_t idx[KT_NG];
    kt_find_best_match(t, __fmul_rn(d, ls), xaux, w, idx);
    for (int j = 0; j < KT_NG; ++j) {
        idx_buf[b * KT_NG + j] = idx[j];
        kt_write_u16_le(block + 4 + 2 * (ib * KT_NG + j), (uint16_t)idx[j]);
    }
}

static __global__ void kt_iq3_refit_row(const float* x, const float* weights_buf, int64_t rows, int cols,
                                        KtTableDev t, const uint32_t* idx_buf, uint8_t* out) {
    const int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const int nblock = cols / QK_K;
    const int64_t row_bytes = F32_ROW_SCALE + (int64_t)nblock * BLOCK_IQ3_KT;
    uint8_t* orow = out + row * row_bytes;
    uint32_t header_bits = (uint32_t)orow[0] | ((uint32_t)orow[1] << 8) | ((uint32_t)orow[2] << 16) | ((uint32_t)orow[3] << 24);
    if (__uint_as_float(header_bits) == 0.0f) return;
    const float* xrow = x + row * cols;
    const float* weights = weights_buf + row * cols;
    const uint32_t* all_idx = idx_buf + row * (cols / KT_GROUP);
    uint8_t* blocks = orow + F32_ROW_SCALE;
    float sumqx = 0.0f, sumq2 = 0.0f;
    for (int ibl = 0; ibl < nblock; ++ibl) {
        uint8_t* block = blocks + ibl * BLOCK_IQ3_KT;
        for (int ib = 0; ib < KT_NBLOCK; ++ib) {
            const int at = ibl * QK_K + ib * KT_BLOCK;
            for (int j = 0; j < KT_BLOCK; ++j) {
                if (xrow[at + j] < 0.0f) block[68 + j] |= (uint8_t)(1u << ib);
            }
            const float ls = (float)((block[ib % 4] >> (4 * (ib / 4))) & 0xf);
            for (int j = 0; j < KT_NG; ++j) {
                const uint32_t index = all_idx[at / KT_GROUP + j];
                const float* ql = t.values + (size_t)index * KT_GROUP;
                for (int k = 0; k < KT_GROUP; ++k) {
                    const float qv = __fmul_rn(ql[k], ls);
                    const float wl = weights[at + KT_GROUP * j + k];
                    const float xl = fabsf(xrow[at + KT_GROUP * j + k]);
                    sumqx = __fmaf_rn(__fmul_rn(wl, xl), qv, sumqx);
                    sumq2 = __fmaf_rn(__fmul_rn(wl, qv), qv, sumq2);
                }
            }
        }
    }
    if (sumq2 > 0.0f) kt_write_f32_le(orow, __fdiv_rn(sumqx, sumq2));
}

// ---------- IQ4_KT (parallel per-block search + encode) ----------
static __global__ void kt_iq4_search_block(const float* x, const float* weights_buf, int64_t total_blocks,
                                           int cols, Kt4TableDev q1, Kt4TableDev q2,
                                           float* scales_buf, uint32_t* bank_buf) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blocks) return;
    const int nsub = cols / KT_BLOCK;
    const int64_t row = b / nsub;
    const float* xb = x + b * KT_BLOCK;
    const float* w = weights_buf + b * KT_BLOCK;
    float amax = 0.0f;
    for (int j = 0; j < KT_BLOCK; ++j) amax = fmaxf(amax, fabsf(xb[j]));
    if (amax < KT_EPS) {
        scales_buf[b] = 0.0f;
        bank_buf[b] = 0;
        return;
    }
    const float amax_row = kt_row_amax(x + row * cols, cols);
    const float scale_0 = fmaxf(90.0f, __fdiv_rn(__fmul_rn(124.0f, amax), amax_row));
    float best = 0.0f, scale = 0.0f;
    for (int itry = -IQ4_KT_TRIES; itry <= IQ4_KT_TRIES; ++itry) {
        const float s = __fmaf_rn(IQ4_KT_STEP, (float)itry, scale_0);
        uint32_t idx[IQ4_KT_NG];
        float dp, sp, dm, sm;
        kt4_find_best_match(q1, __fdiv_rn(amax, s), xb, w, idx);
        kt4_find_best_scale(q1, xb, w, idx, &dp, &sp);
        if (sp > best) { best = sp; scale = dp; }
        kt4_find_best_match(q1, __fdiv_rn(-amax, s), xb, w, idx);
        kt4_find_best_scale(q1, xb, w, idx, &dm, &sm);
        if (sm > best) { best = sm; scale = dm; }
    }
    uint32_t with_offset = 0;
    uint32_t idx[IQ4_KT_NG];
    float d2, s2;
    kt4_find_best_match(q2, scale, xb, w, idx);
    kt4_find_best_scale(q2, xb, w, idx, &d2, &s2);
    if (s2 > best) { best = s2; scale = d2; with_offset = 1; }
    for (int itry = -IQ4_KT_TRIES; itry <= IQ4_KT_TRIES; ++itry) {
        const float s = __fmaf_rn(IQ4_KT_STEP, (float)itry, scale_0);
        float dp, sp, dm, sm;
        kt4_find_best_match(q2, __fdiv_rn(amax, s), xb, w, idx);
        kt4_find_best_scale(q2, xb, w, idx, &dp, &sp);
        if (sp > best) { best = sp; scale = dp; with_offset = 1; }
        kt4_find_best_match(q2, __fdiv_rn(-amax, s), xb, w, idx);
        kt4_find_best_scale(q2, xb, w, idx, &dm, &sm);
        if (sm > best) { best = sm; scale = dm; with_offset = 1; }
    }
    scales_buf[b] = scale;
    bank_buf[b] = with_offset;
}

static __global__ void kt_iq4_row_scale(int64_t rows, int cols, const float* scales_buf, uint8_t* out) {
    const int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const int nblock = cols / QK_K;
    const int nsub = nblock * KT_NBLOCK;
    const int64_t row_bytes = F32_ROW_SCALE + (int64_t)nblock * BLOCK_IQ4_KT;
    uint8_t* orow = out + row * row_bytes;
    for (int64_t i = 0; i < row_bytes; ++i) orow[i] = 0;
    const float* scales = scales_buf + row * nsub;
    float amax_scale = 0.0f, max_scale = 0.0f;
    for (int ib = 0; ib < nsub; ++ib) {
        if (fabsf(scales[ib]) > amax_scale) { amax_scale = fabsf(scales[ib]); max_scale = scales[ib]; }
    }
    if (max_scale == 0.0f) return;
    kt_write_f32_le(orow, __fdiv_rn(-max_scale, (float)IQ4_KT_SCALE_OFFSET));
}

static __global__ void kt_iq4_encode_block(const float* x, const float* weights_buf, int64_t total_blocks,
                                           int cols, Kt4TableDev q1, Kt4TableDev q2,
                                           const float* scales_buf, const uint32_t* bank_buf,
                                           uint32_t* idx_buf, uint8_t* out) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blocks) return;
    const int nblock = cols / QK_K;
    const int nsub = nblock * KT_NBLOCK;
    const int64_t row_bytes = F32_ROW_SCALE + (int64_t)nblock * BLOCK_IQ4_KT;
    const int64_t row = b / nsub;
    uint8_t* orow = out + row * row_bytes;
    uint32_t header_bits = (uint32_t)orow[0] | ((uint32_t)orow[1] << 8) | ((uint32_t)orow[2] << 16) | ((uint32_t)orow[3] << 24);
    const float d = __uint_as_float(header_bits);
    if (d == 0.0f) return;
    const float id = __fdiv_rn(1.0f, d);
    const uint32_t bank = bank_buf[b];
    const Kt4TableDev& q = bank ? q2 : q1;
    int ls = nearest_int(__fmul_rn(id, scales_buf[b]));
    ls = ls < -IQ4_KT_SCALE_OFFSET ? -IQ4_KT_SCALE_OFFSET : (ls > IQ4_KT_SCALE_OFFSET - 1 ? IQ4_KT_SCALE_OFFSET - 1 : ls);
    uint32_t best_idx[IQ4_KT_NG];
    kt4_find_best_match(q, __fmul_rn(d, (float)ls), x + b * KT_BLOCK, weights_buf + b * KT_BLOCK, best_idx);
    for (int j = 0; j < IQ4_KT_NG; ++j) idx_buf[b * IQ4_KT_NG + j] = best_idx[j];
}

static __global__ void kt_iq4_refit_row(const float* x, const float* weights_buf, int64_t rows, int cols,
                                        Kt4TableDev q1, Kt4TableDev q2, const float* scales_buf,
                                        const uint32_t* bank_buf, const uint32_t* idx_buf, uint8_t* out) {
    const int64_t row = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const int nblock = cols / QK_K;
    const int nsub = nblock * KT_NBLOCK;
    const int64_t row_bytes = F32_ROW_SCALE + (int64_t)nblock * BLOCK_IQ4_KT;
    uint8_t* orow = out + row * row_bytes;
    uint32_t header_bits = (uint32_t)orow[0] | ((uint32_t)orow[1] << 8) | ((uint32_t)orow[2] << 16) | ((uint32_t)orow[3] << 24);
    const float d = __uint_as_float(header_bits);
    if (d == 0.0f) return;
    const float id = __fdiv_rn(1.0f, d);
    const int num_groups = QK_K / IQ4_KT_GROUP;
    const float* xrow = x + row * cols;
    const float* weights = weights_buf + row * cols;
    uint8_t* blocks = orow + F32_ROW_SCALE;
    float sumqx = 0.0f, sumq2 = 0.0f;
    for (int ibl = 0; ibl < nblock; ++ibl) {
        uint8_t* block = blocks + ibl * BLOCK_IQ4_KT;
        for (int ib = 0; ib < KT_NBLOCK; ++ib) {
            const int64_t bidx = row * nsub + ibl * KT_NBLOCK + ib;
            const uint32_t bank = bank_buf[bidx];
            const Kt4TableDev& q = bank ? q2 : q1;
            const int at = ibl * QK_K + ib * KT_BLOCK;
            int ls = nearest_int(__fmul_rn(id, scales_buf[bidx]));
            ls = ls < -IQ4_KT_SCALE_OFFSET ? -IQ4_KT_SCALE_OFFSET : (ls > IQ4_KT_SCALE_OFFSET - 1 ? IQ4_KT_SCALE_OFFSET - 1 : ls);
            uint32_t sh = (((uint32_t)(ls + IQ4_KT_SCALE_OFFSET)) << 1) | bank;
            for (int j = 0; j < IQ4_KT_NG; ++j) {
                const uint32_t idx = idx_buf[bidx * IQ4_KT_NG + j];
                sh |= (idx >> 12) << (8 + 3 * j);
                const int jj = IQ4_KT_NG * ib + j;
                block[32 + jj] = (uint8_t)(idx & 0xff);
                block[96 + jj % (num_groups / 2)] |= (uint8_t)(((idx >> 8) & 0xf) << (4 * (jj / (num_groups / 2))));
                const float* ql = q.values + (size_t)idx * 4;
                for (int k = 0; k < 4; ++k) {
                    const float qv = __fmul_rn(ql[k], (float)ls);
                    const float wl = weights[at + 4 * j + k], xl = xrow[at + 4 * j + k];
                    sumqx = __fmaf_rn(__fmul_rn(wl, xl), qv, sumqx);
                    sumq2 = __fmaf_rn(__fmul_rn(wl, qv), qv, sumq2);
                }
            }
            kt_write_u32_le(block + 4 * ib, sh);
        }
    }
    if (sumq2 > 0.0f) kt_write_f32_le(orow, __fdiv_rn(sumqx, sumq2));
}

extern "C" int launch_iq1_kt_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                      int64_t rows_per_imatrix, int64_t rows, int cols,
                                      const float* values, const float* mid, const uint32_t* in_cluster,
                                      const float* c_values, const uint32_t* cluster_off, const uint32_t* cluster_len,
                                      uint32_t ncodes, float* weights, float* scales, uint32_t* idx_buf,
                                      uint8_t* out, cudaStream_t stream) {
    const int64_t n = rows * cols;
    const int64_t blocks = n / KT_BLOCK;
    KtTableDev t = {values, mid, in_cluster, c_values, cluster_off, cluster_len, ncodes};
    to_f32<<<grid(n), THREADS, 0, stream>>>(source, dtype, n, x);
    kt_weights_kernel<false><<<grid(blocks), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, blocks, cols, weights);
    kt_signed_search_block<false><<<grid(blocks), THREADS, 0, stream>>>(x, weights, blocks, cols, t, scales, idx_buf);
    kt_signed_row_scale<false><<<grid(rows), THREADS, 0, stream>>>(x, weights, rows, cols, t, scales, idx_buf, out);
    kt_signed_encode_block<false><<<grid(blocks), THREADS, 0, stream>>>(x, weights, blocks, cols, t, idx_buf, out);
    kt_signed_refit_row<false><<<grid(rows), THREADS, 0, stream>>>(x, weights, rows, cols, t, idx_buf, out);
    return (int)cudaGetLastError();
}

extern "C" int launch_iq2_kt_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                      int64_t rows_per_imatrix, int64_t rows, int cols,
                                      const float* values, const float* mid, const uint32_t* in_cluster,
                                      const float* c_values, const uint32_t* cluster_off, const uint32_t* cluster_len,
                                      uint32_t ncodes, float* weights, float* scales, uint32_t* idx_buf,
                                      uint8_t* out, cudaStream_t stream) {
    const int64_t n = rows * cols;
    const int64_t blocks = n / KT_BLOCK;
    KtTableDev t = {values, mid, in_cluster, c_values, cluster_off, cluster_len, ncodes};
    to_f32<<<grid(n), THREADS, 0, stream>>>(source, dtype, n, x);
    kt_weights_kernel<true><<<grid(blocks), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, blocks, cols, weights);
    kt_signed_search_block<true><<<grid(blocks), THREADS, 0, stream>>>(x, weights, blocks, cols, t, scales, idx_buf);
    kt_signed_row_scale<true><<<grid(rows), THREADS, 0, stream>>>(x, weights, rows, cols, t, scales, idx_buf, out);
    kt_signed_encode_block<true><<<grid(blocks), THREADS, 0, stream>>>(x, weights, blocks, cols, t, idx_buf, out);
    kt_signed_refit_row<true><<<grid(rows), THREADS, 0, stream>>>(x, weights, rows, cols, t, idx_buf, out);
    return (int)cudaGetLastError();
}

extern "C" int launch_iq3_kt_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                      int64_t rows_per_imatrix, int64_t rows, int cols,
                                      const float* values, const float* mid, const uint32_t* in_cluster,
                                      const float* c_values, const uint32_t* cluster_off, const uint32_t* cluster_len,
                                      uint32_t ncodes, float* weights, float* scales, float* qtmp_buf,
                                      uint8_t* out, cudaStream_t stream) {
    const int64_t n = rows * cols;
    const int64_t blocks = n / KT_BLOCK;
    KtTableDev t = {values, mid, in_cluster, c_values, cluster_off, cluster_len, ncodes};
    // `qtmp_buf` holds `n` floats (4 * n bytes); reuse it for `idx_buf` (blocks * 4 u32 = n / 2 bytes) after row_scale
    uint32_t* idx_buf = (uint32_t*)qtmp_buf;
    to_f32<<<grid(n), THREADS, 0, stream>>>(source, dtype, n, x);
    kt_weights_kernel<false><<<grid(blocks), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, blocks, cols, weights);
    kt_iq3_search_block<<<grid(blocks), THREADS, 0, stream>>>(x, weights, blocks, cols, t, scales, qtmp_buf);
    kt_iq3_row_scale<<<grid(rows), THREADS, 0, stream>>>(x, weights, rows, cols, scales, qtmp_buf, out);
    kt_iq3_encode_block<<<grid(blocks), THREADS, 0, stream>>>(x, weights, blocks, cols, t, idx_buf, out);
    kt_iq3_refit_row<<<grid(rows), THREADS, 0, stream>>>(x, weights, rows, cols, t, idx_buf, out);
    return (int)cudaGetLastError();
}

extern "C" int launch_iq4_kt_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                      int64_t rows_per_imatrix, int64_t rows, int cols,
                                      const float* v1, const uint32_t* ic1, const float* cv1, const uint32_t* off1,
                                      const float* v2, const uint32_t* ic2, const float* cv2, const uint32_t* off2,
                                      float* weights, float* scales, uint32_t* bank_buf, uint32_t* idx_buf,
                                      uint8_t* out, cudaStream_t stream) {
    const int64_t n = rows * cols;
    const int64_t blocks = n / KT_BLOCK;
    Kt4TableDev q1 = {v1, ic1, cv1, off1};
    Kt4TableDev q2 = {v2, ic2, cv2, off2};
    to_f32<<<grid(n), THREADS, 0, stream>>>(source, dtype, n, x);
    kt_weights_kernel<false><<<grid(blocks), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, blocks, cols, weights);
    kt_iq4_search_block<<<grid(blocks), THREADS, 0, stream>>>(x, weights, blocks, cols, q1, q2, scales, bank_buf);
    kt_iq4_row_scale<<<grid(rows), THREADS, 0, stream>>>(rows, cols, scales, out);
    kt_iq4_encode_block<<<grid(blocks), THREADS, 0, stream>>>(x, weights, blocks, cols, q1, q2, scales, bank_buf, idx_buf, out);
    kt_iq4_refit_row<<<grid(rows), THREADS, 0, stream>>>(x, weights, rows, cols, q1, q2, scales, bank_buf, idx_buf, out);
    return (int)cudaGetLastError();
}

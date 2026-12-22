// ggml / ik_llama.cpp 1-3 bit lattice/grid quantizers on the GPU:
// IQ2_XXS, IQ2_XS (ik), IQ2_S, IQ3_XXS, IQ3_S, IQ1_S, IQ1_M (ik).
// Byte-for-byte port of Quantizer::IkLlama paths in crates/inference-quant/src/gguf/iq_grid_quantize.rs.
// Precomputed GridTables (`grid`, `map`, `neighbours`) are uploaded once from CPU by quantize_cuda.rs.
#include "qkx_quants.cuh"

#define BLOCK_IQ2_XXS 66
#define BLOCK_IQ2_XS 74
#define BLOCK_IQ2_S 82
#define BLOCK_IQ3_XXS 98
#define BLOCK_IQ3_S 110
#define BLOCK_IQ1_S 50
#define BLOCK_IQ1_M 56

#define GRID_EPS 1e-15f
#define GRID_EPS_IQ2_S 1e-8f
#define GRID_EPS_IQ3_XXS 1e-8f
#define GRID_EPS_IQ1_S 1e-12f
#define GRID_EPS_IQ1_M 1e-7f
#define KMAX_Q 3
#define KMAX_Q3 8

#define IQ2_XS_FUDGE_IK 1.05f
#define IQ2_XS_GRID_STEP 0.125f
#define IQ2_S_SCALE_FUDGE 0.9875f
#define IQ3_XXS_SCALE_FUDGE 1.0125f
#define IQ3_S_SCALE_FUDGE 1.033f
#define IQ1_S_SCALE_FUDGE 1.125f
#define IQ1_M_FUDGE_IK 1.085f
#define IQ1_M_SIGMA_IK 1.5f
#define IQ1_DELTA 0.125f

static __device__ __forceinline__ int grid_half_level(float id, float x) {
    const float inner = __fmaf_rn(id, x, -1.0f);
    const float v = __fmaf_rn(0.5f, inner, ROUNDING_MAGIC);
    return (__float_as_int(v) & 0x007fffff) - 0x00400000;
}

static __device__ __forceinline__ int8_t grid_level_of(float id, float x, int kmax) {
    int l = grid_half_level(id, x);
    return (int8_t)(l < 0 ? 0 : (l > kmax - 1 ? kmax - 1 : l));
}

static __device__ __forceinline__ int grid_key(const int8_t* l, int dims, int bits) {
    int k = 0;
    for (int i = 0; i < dims; ++i) k += ((int)l[i]) << (bits * i);
    return k;
}

static __device__ int grid_index(const int8_t* grid, const int32_t* map, const uint16_t* neighbours,
                                 int dims, int bits, int8_t* l, const float* xval, const float* waux, float scale) {
    const int32_t entry = map[grid_key(l, dims, bits)];
    if (entry >= 0) return entry;
    int at = -entry - 1;
    const int count = (int)neighbours[at];
    float best_d2 = 3.402823466e+38f;
    int best = 0;
    for (int k = 1; k <= count; ++k) {
        const int j = (int)neighbours[at + k];
        const int8_t* pg = grid + j * 8;
        float d2 = 0.0f;
        for (int i = 0; i < dims; ++i) {
            const float diff = __fmaf_rn(scale, (float)pg[i], -xval[i]);
            d2 = __fmaf_rn(__fmul_rn(waux[i], diff), diff, d2);
        }
        if (d2 < best_d2) { best_d2 = d2; best = j; }
    }
    const int8_t* pg = grid + best * 8;
    for (int i = 0; i < dims; ++i) l[i] = (int8_t)((pg[i] - 1) / 2);
    return best;
}

static __device__ __forceinline__ int grid_on_grid(const int32_t* map, const int8_t* l, int dims, int bits) {
    return map[grid_key(l, dims, bits)];
}

static __device__ __forceinline__ void grid_fit(const float* xval, const float* weight, const int8_t* l, int n,
                                                float* sumqx_out, float* sumq2_out) {
    float sumqx = 0.0f, sumq2 = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float lv = (float)(2 * (int)l[i] + 1);
        sumqx = __fmaf_rn(__fmul_rn(weight[i], xval[i]), lv, sumqx);
        sumq2 = __fmaf_rn(__fmul_rn(weight[i], lv), lv, sumq2);
    }
    *sumqx_out = sumqx;
    *sumq2_out = sumq2;
}

static __device__ uint8_t grid_magnitudes(const float* xb, const float* weight, float* xval, bool even) {
    uint8_t s = 0;
    uint32_t nflip = 0;
    for (int i = 0; i < 8; ++i) {
        if (xb[i] >= 0.0f) {
            xval[i] = xb[i];
        } else {
            xval[i] = -xb[i];
            ++nflip;
            s |= (uint8_t)(1u << i);
        }
    }
    if (even && (nflip & 1u)) {
        int imin = 0;
        float min_v = __fmul_rn(__fmul_rn(weight[0], xb[0]), xb[0]);
        for (int i = 1; i < 8; ++i) {
            const float ax = __fmul_rn(__fmul_rn(weight[i], xb[i]), xb[i]);
            if (ax < min_v) { min_v = ax; imin = i; }
        }
        xval[imin] = -xval[imin];
        s ^= (uint8_t)(1u << imin);
    }
    return s;
}

static __device__ __forceinline__ float grid_sigma2_unfused(const float* xbl) {
    float s = 0.0f;
    for (int i = 0; i < QK_K; ++i) s = __fadd_rn(s, __fmul_rn(xbl[i], xbl[i]));
    return __fdiv_rn(s, (float)QK_K);
}

static __device__ __forceinline__ void grid_write_f16_le(uint8_t* dst, float v) {
    const uint16_t h = to_f16_bits(v);
    dst[0] = (uint8_t)h;
    dst[1] = (uint8_t)(h >> 8);
}

// IQ2_XXS: one thread per 256-value super-block (66 bytes)
static __global__ void iq2_xxs_kernel(const float* x, const float* imatrix, int64_t rows_per_imatrix,
                                      int64_t supers, int cols, const int8_t* grid, const int32_t* map,
                                      const uint16_t* neighbours, uint8_t* out) {
    const int64_t sb = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (sb >= supers) return;
    const int per_row = cols / QK_K;
    const int64_t row = sb / per_row;
    const float* xbl = x + sb * QK_K;
    const float* qw_sb = imatrix + (row / rows_per_imatrix) * cols + (sb % per_row) * QK_K;
    const float s2 = grid_sigma2_unfused(xbl);

    uint32_t q2[16] = {0};
    float scales[8] = {0};
    float max_scale = 0.0f;
    float weight[32], waux[32], xval[32];

    for (int ib = 0; ib < 8; ++ib) {
        const float* xb = xbl + 32 * ib;
        const float* qw = qw_sb + 32 * ib;
        for (int i = 0; i < 32; ++i) {
            weight[i] = __fmul_rn(qw[i], __fsqrt_rn(__fmaf_rn(xb[i], xb[i], s2)));
            waux[i] = __fsqrt_rn(weight[i]);
        }
        uint8_t signs[4];
        for (int k = 0; k < 4; ++k) {
            signs[k] = grid_magnitudes(xb + 8 * k, weight + 8 * k, xval + 8 * k, true) & 127;
        }
        float max_v = xval[0];
        for (int i = 1; i < 32; ++i) max_v = fmaxf(max_v, xval[i]);
        if (max_v < GRID_EPS) continue;

        uint8_t lu[32];
        float scale = qp_quants<32, KMAX_Q + 1>(xval, weight, lu);
        int8_t l[32];
        for (int i = 0; i < 32; ++i) l[i] = (int8_t)lu[i];
        const float eff_max = __fmul_rn(scale, (float)KMAX_Q);
        float best = 0.0f;
        for (int is = -6; is <= 6; ++is) {
            const float id = __fdiv_rn(__fmaf_rn((float)is, 0.1f, (float)(2 * KMAX_Q - 1)), eff_max);
            const float this_scale = __fdiv_rn(1.0f, id);
            int8_t laux[32];
            for (int k = 0; k < 4; ++k) {
                for (int i = 0; i < 8; ++i) laux[8 * k + i] = grid_level_of(id, xval[8 * k + i], KMAX_Q);
                grid_index(grid, map, neighbours, 8, 2, laux + 8 * k, xval + 8 * k, waux + 8 * k, this_scale);
            }
            float sumqx, sumq2;
            grid_fit(xval, weight, laux, 32, &sumqx, &sumq2);
            if (sumq2 > 0.0f && __fmul_rn(sumqx, sumqx) > __fmul_rn(best, sumq2)) {
                scale = __fdiv_rn(sumqx, sumq2);
                best = __fmul_rn(scale, sumqx);
                for (int i = 0; i < 32; ++i) l[i] = laux[i];
            }
        }
        if (scale > 0.0f) {
            const float id = __fdiv_rn(1.0f, scale);
            for (int k = 0; k < 4; ++k) {
                for (int i = 0; i < 8; ++i) l[8 * k + i] = grid_level_of(id, xval[8 * k + i], KMAX_Q);
                const int idx = grid_index(grid, map, neighbours, 8, 2, l + 8 * k, xval + 8 * k, waux + 8 * k, scale);
                const int8_t* pg = grid + idx * 8;
                for (int i = 0; i < 8; ++i) l[8 * k + i] = (int8_t)((pg[i] - 1) / 2);
            }
            float sumqx, sumq2;
            grid_fit(xval, weight, l, 32, &sumqx, &sumq2);
            if (sumq2 > 0.0f) scale = __fdiv_rn(sumqx, sumq2);
        }
        if (scale < 0.0f) {
            scale = -scale;
            for (int k = 0; k < 4; ++k) signs[k] = (uint8_t)((~signs[k]) & 127);
        }
        for (int k = 0; k < 4; ++k) {
            const int idx = grid_on_grid(map, l + 8 * k, 8, 2);
            q2[2 * ib] |= ((uint32_t)idx) << (8 * k);
            q2[2 * ib + 1] |= ((uint32_t)signs[k]) << (7 * k);
        }
        scales[ib] = scale;
        max_scale = fmaxf(max_scale, scale);
    }

    uint8_t* o = out + sb * BLOCK_IQ2_XXS;
    for (int i = 0; i < BLOCK_IQ2_XXS; ++i) o[i] = 0;
    if (max_scale == 0.0f) return;
    const float d = __fdiv_rn(max_scale, 31.0f);
    grid_write_f16_le(o, d);
    const float id = __fdiv_rn(1.0f, d);
    for (int ib = 0; ib < 8; ++ib) {
        int l = grid_half_level(id, scales[ib]);
        l = l < 0 ? 0 : (l > 15 ? 15 : l);
        q2[2 * ib + 1] |= ((uint32_t)l) << 28;
    }
    for (int i = 0; i < 16; ++i) {
        const uint32_t v = q2[i];
        o[2 + 4 * i + 0] = (uint8_t)v;
        o[2 + 4 * i + 1] = (uint8_t)(v >> 8);
        o[2 + 4 * i + 2] = (uint8_t)(v >> 16);
        o[2 + 4 * i + 3] = (uint8_t)(v >> 24);
    }
}

// IQ2_XS (ik_llama.cpp path): one thread per 256-value super-block (74 bytes)
static __global__ void iq2_xs_ik_kernel(const float* x, const float* imatrix, int64_t rows_per_imatrix,
                                        int64_t supers, int cols, const int8_t* grid, const int32_t* map,
                                        const uint16_t* neighbours, const uint8_t* iq2xs_dequant,
                                        const uint8_t* ksigns, uint8_t* out) {
    const int64_t sb = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (sb >= supers) return;
    const int per_row = cols / QK_K;
    const int64_t row = sb / per_row;
    const float* xbl = x + sb * QK_K;
    const float* qw_sb = imatrix + (row / rows_per_imatrix) * cols + (sb % per_row) * QK_K;
    const float s2 = grid_sigma2_unfused(xbl);

    uint16_t q2[32] = {0};
    float scales[16] = {0};
    float max_scale = 0.0f;
    float weight[16], waux[16], xval[16];

    for (int ib = 0; ib < 16; ++ib) {
        const float* xb = xbl + 16 * ib;
        const float* qw = qw_sb + 16 * ib;
        for (int i = 0; i < 16; ++i) {
            weight[i] = __fmul_rn(qw[i], __fsqrt_rn(__fmaf_rn(xb[i], xb[i], s2)));
            waux[i] = __fsqrt_rn(weight[i]);
        }
        uint8_t signs[2];
        for (int k = 0; k < 2; ++k) {
            signs[k] = grid_magnitudes(xb + 8 * k, weight + 8 * k, xval + 8 * k, true) & 127;
        }
        float max_v = xval[0];
        for (int i = 1; i < 16; ++i) max_v = fmaxf(max_v, xval[i]);
        if (max_v < GRID_EPS) continue;

        int idx_s[16];
        for (int i = 0; i < 16; ++i) idx_s[i] = i;
        for (int j = 1; j < 16; ++j) {
            int key = idx_s[j];
            float kv = xval[key];
            int k = j - 1;
            while (k >= 0 && xval[idx_s[k]] > kv) { idx_s[k + 1] = idx_s[k]; --k; }
            idx_s[k + 1] = key;
        }
        float sumx[17], sumw[17];
        sumx[0] = 0.0f; sumw[0] = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int i = idx_s[j];
            sumx[j + 1] = __fmaf_rn(weight[i], xval[i], sumx[j]);
            sumw[j + 1] = __fadd_rn(sumw[j], weight[i]);
        }
        float best = 0.0f, scale = 0.0f;
        for (int i1 = 0; i1 <= 16; ++i1) {
            for (int i2 = i1; i2 <= 16; ++i2) {
                const float sumqx = __fmaf_rn(__fsub_rn(sumx[16], sumx[i2]), 5.0f,
                                    __fmaf_rn(__fsub_rn(sumx[i2], sumx[i1]), 3.0f, __fsub_rn(sumx[i1], sumx[0])));
                const float sumq2 = __fmaf_rn(__fsub_rn(sumw[16], sumw[i2]), 25.0f,
                                    __fmaf_rn(__fsub_rn(sumw[i2], sumw[i1]), 9.0f, __fsub_rn(sumw[i1], sumw[0])));
                if (sumq2 > 0.0f && __fmul_rn(sumqx, sumqx) > __fmul_rn(best, sumq2)) {
                    scale = __fdiv_rn(sumqx, sumq2);
                    best = __fmul_rn(scale, sumqx);
                }
            }
        }
        best = 0.0f;
        const float eff_max = __fmul_rn(scale, (float)(2 * KMAX_Q - 1));
        int8_t l[16] = {0};
        int index[2] = {0, 0};
        for (int is = -7; is <= 7; ++is) {
            const float id = __fdiv_rn(__fmaf_rn((float)is, 0.1f, (float)(2 * KMAX_Q - 1)), eff_max);
            const float at_scale = __fdiv_rn(1.0f, id);
            int8_t laux[16];
            int aux[2];
            for (int k = 0; k < 2; ++k) {
                for (int i = 0; i < 8; ++i) laux[8 * k + i] = grid_level_of(id, xval[8 * k + i], KMAX_Q);
                aux[k] = grid_index(grid, map, neighbours, 8, 2, laux + 8 * k, xval + 8 * k, waux + 8 * k, at_scale);
            }
            float sumqx, sumq2;
            grid_fit(xval, weight, laux, 16, &sumqx, &sumq2);
            if (sumq2 > 0.0f && __fmul_rn(sumqx, sumqx) > __fmul_rn(best, sumq2)) {
                scale = __fdiv_rn(sumqx, sumq2);
                best = __fmul_rn(scale, sumqx);
                for (int i = 0; i < 16; ++i) l[i] = laux[i];
                index[0] = aux[0]; index[1] = aux[1];
            }
        }
        if (scale != 0.0f) {
            for (int it = 0; it < 3; ++it) {
                const float id = __fdiv_rn(1.0f, scale);
                int8_t laux[16];
                int aux[2];
                for (int k = 0; k < 2; ++k) {
                    for (int i = 0; i < 8; ++i) laux[8 * k + i] = grid_level_of(id, xval[8 * k + i], KMAX_Q);
                    aux[k] = grid_index(grid, map, neighbours, 8, 2, laux + 8 * k, xval + 8 * k, waux + 8 * k, scale);
                }
                if (aux[0] == index[0] && aux[1] == index[1]) break;
                float sumqx, sumq2;
                grid_fit(xval, weight, laux, 16, &sumqx, &sumq2);
                if (sumq2 > 0.0f && __fmul_rn(sumqx, sumqx) > __fmul_rn(best, sumq2)) {
                    scale = __fdiv_rn(sumqx, sumq2);
                    best = __fmul_rn(scale, sumqx);
                    for (int i = 0; i < 16; ++i) l[i] = laux[i];
                    index[0] = aux[0]; index[1] = aux[1];
                } else {
                    break;
                }
            }
        }
        if (scale < 0.0f) {
            scale = -scale;
            for (int k = 0; k < 2; ++k) signs[k] = (uint8_t)((~signs[k]) & 127);
        }
        for (int k = 0; k < 2; ++k) {
            q2[2 * ib + k] = (uint16_t)(grid_on_grid(map, l + 8 * k, 8, 2) | ((int)signs[k] << 9));
        }
        scales[ib] = scale;
        max_scale = fmaxf(max_scale, scale);
    }

    uint8_t* o = out + sb * BLOCK_IQ2_XS;
    for (int i = 0; i < BLOCK_IQ2_XS; ++i) o[i] = 0;
    if (max_scale == 0.0f) return;
    float d = __fdiv_rn(max_scale, 31.0f);
    const float id = __fdiv_rn(1.0f, d);
    float sumqx = 0.0f, sumq2 = 0.0f;
    for (int ib = 0; ib < 16; ++ib) {
        int l = grid_half_level(id, scales[ib]);
        l = l < 0 ? 0 : (l > 15 ? 15 : l);
        o[66 + ib / 2] |= (uint8_t)(l << (4 * (ib % 2)));
        const float lv = (float)(2 * l + 1);
        const float* xb = xbl + 16 * ib;
        const float* qw = qw_sb + 16 * ib;
        for (int i = 0; i < 16; ++i) weight[i] = __fmul_rn(qw[i], __fsqrt_rn(__fmaf_rn(xb[i], xb[i], s2)));
        for (int k = 0; k < 2; ++k) {
            const uint16_t code = q2[2 * ib + k];
            const uint8_t* dg = iq2xs_dequant + (code & 511) * 8;
            const uint8_t sgn = ksigns[code >> 9];
            for (int j = 0; j < 8; ++j) {
                const float sign = (sgn & (1u << j)) ? -1.0f : 1.0f;
                const float v = __fmul_rn(__fmul_rn(__fmul_rn(IQ2_XS_GRID_STEP, lv), (float)(int8_t)dg[j]), sign);
                const float w = weight[8 * k + j];
                sumqx = __fmaf_rn(__fmul_rn(w, v), xb[8 * k + j], sumqx);
                sumq2 = __fmaf_rn(__fmul_rn(w, v), v, sumq2);
            }
        }
    }
    d = sumq2 > 0.0f ? __fdiv_rn(__fmul_rn(IQ2_XS_FUDGE_IK, sumqx), sumq2) : __fmul_rn(d, IQ2_XS_FUDGE_IK);
    grid_write_f16_le(o, d);
    for (int i = 0; i < 32; ++i) {
        o[2 + 2 * i + 0] = (uint8_t)q2[i];
        o[2 + 2 * i + 1] = (uint8_t)(q2[i] >> 8);
    }
}

// IQ2_S: one thread per 256-value super-block (82 bytes)
static __global__ void iq2_s_kernel(const float* x, const float* imatrix, int64_t rows_per_imatrix,
                                    int64_t supers, int cols, const int8_t* grid, const int32_t* map,
                                    const uint16_t* neighbours, uint8_t* out) {
    const int64_t sb = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (sb >= supers) return;
    const int per_row = cols / QK_K;
    const int64_t row = sb / per_row;
    const float* xbl = x + sb * QK_K;
    const float* qw_sb = imatrix ? imatrix + (row / rows_per_imatrix) * cols + (sb % per_row) * QK_K : nullptr;
    const float s2 = __fdiv_rn(__fmul_rn(2.0f, __fmul_rn(grid_sigma2_unfused(xbl), (float)QK_K)), (float)QK_K);

    uint16_t indices[32] = {0};
    uint8_t signs_out[32] = {0};
    float scales[16] = {0};
    float max_scale = 0.0f;
    float weight[16], waux[16], xval[16];

    for (int ib = 0; ib < 16; ++ib) {
        const float* xb = xbl + 16 * ib;
        for (int i = 0; i < 16; ++i) {
            weight[i] = qw_sb ? __fmul_rn(qw_sb[16 * ib + i], __fsqrt_rn(__fmaf_rn(xb[i], xb[i], s2)))
                              : __fadd_rn(__fmul_rn(0.25f, s2), __fmul_rn(xb[i], xb[i]));
            waux[i] = __fsqrt_rn(weight[i]);
        }
        uint8_t signs[2];
        for (int k = 0; k < 2; ++k) signs[k] = grid_magnitudes(xb + 8 * k, weight + 8 * k, xval + 8 * k, false);
        float max_v = xval[0];
        for (int i = 1; i < 16; ++i) max_v = fmaxf(max_v, xval[i]);
        if (max_v < GRID_EPS_IQ2_S) continue;

        int8_t l[16] = {0};
        float best = 0.0f;
        float scale = __fdiv_rn(max_v, (float)(2 * KMAX_Q - 1));
        bool on_grid[2] = {true, true};
        for (int is = -9; is <= 9; ++is) {
            const float id = __fdiv_rn(__fmaf_rn((float)is, 0.1f, (float)(2 * KMAX_Q - 1)), max_v);
            const float this_scale = __fdiv_rn(1.0f, id);
            int8_t laux[16];
            bool og_aux[2];
            for (int k = 0; k < 2; ++k) {
                for (int i = 0; i < 8; ++i) laux[8 * k + i] = grid_level_of(id, xval[8 * k + i], KMAX_Q);
                og_aux[k] = map[grid_key(laux + 8 * k, 8, 2)] >= 0;
                if (!og_aux[k]) {
                    grid_index(grid, map, neighbours, 8, 2, laux + 8 * k, xval + 8 * k, waux + 8 * k, this_scale);
                }
            }
            float sumqx, sumq2;
            grid_fit(xval, weight, laux, 16, &sumqx, &sumq2);
            if (sumq2 > 0.0f && __fmul_rn(sumqx, sumqx) > __fmul_rn(best, sumq2)) {
                scale = __fdiv_rn(sumqx, sumq2);
                best = __fmul_rn(scale, sumqx);
                for (int i = 0; i < 16; ++i) l[i] = laux[i];
                on_grid[0] = og_aux[0]; on_grid[1] = og_aux[1];
            }
        }
        if ((!on_grid[0] || !on_grid[1]) && scale > 0.0f) {
            const float id = __fdiv_rn(1.0f, scale);
            for (int k = 0; k < 2; ++k) {
                if (on_grid[k]) continue;
                for (int i = 0; i < 8; ++i) l[8 * k + i] = grid_level_of(id, xval[8 * k + i], KMAX_Q);
                grid_index(grid, map, neighbours, 8, 2, l + 8 * k, xval + 8 * k, waux + 8 * k, scale);
            }
            float sumqx, sumq2;
            grid_fit(xval, weight, l, 16, &sumqx, &sumq2);
            if (sumq2 > 0.0f) scale = __fdiv_rn(sumqx, sumq2);
        }
        if (scale < 0.0f) {
            scale = -scale;
            signs[0] = (uint8_t)~signs[0];
            signs[1] = (uint8_t)~signs[1];
        }
        for (int k = 0; k < 2; ++k) {
            indices[2 * ib + k] = (uint16_t)grid_on_grid(map, l + 8 * k, 8, 2);
            signs_out[2 * ib + k] = signs[k];
        }
        scales[ib] = scale;
        max_scale = fmaxf(max_scale, scale);
    }

    uint8_t* o = out + sb * BLOCK_IQ2_S;
    for (int i = 0; i < BLOCK_IQ2_S; ++i) o[i] = 0;
    if (max_scale == 0.0f) return;
    const float d = __fdiv_rn(max_scale, 31.0f);
    grid_write_f16_le(o, __fmul_rn(d, IQ2_S_SCALE_FUDGE));
    const float id = __fdiv_rn(1.0f, d);
    for (int i = 0; i < 32; ++i) {
        o[2 + i] = (uint8_t)(indices[i] & 255);
        o[66 + i / 4] |= (uint8_t)((indices[i] >> 8) << (2 * (i % 4)));
        o[34 + i] = signs_out[i];
    }
    for (int ib = 0; ib < 16; ++ib) {
        int l = grid_half_level(id, scales[ib]);
        l = l < 0 ? 0 : (l > 15 ? 15 : l);
        o[74 + ib / 2] |= (uint8_t)(l << (4 * (ib % 2)));
    }
}

// IQ3_XXS (`S_VARIANT=false`, 98 bytes) and IQ3_S (`S_VARIANT=true`, 110 bytes)
template <bool S_VARIANT>
static __global__ void iq3_grid_kernel(const float* x, const float* imatrix, int64_t rows_per_imatrix,
                                       int64_t supers, int cols, const int8_t* grid, const int32_t* map,
                                       const uint16_t* neighbours, uint8_t* out) {
    const int64_t sb = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (sb >= supers) return;
    const int per_row = cols / QK_K;
    const int64_t row = sb / per_row;
    const float* xbl = x + sb * QK_K;
    const float* qw_sb = imatrix ? imatrix + (row / rows_per_imatrix) * cols + (sb % per_row) * QK_K : nullptr;
    const float s2 = __fdiv_rn(__fmul_rn(2.0f, __fmul_rn(grid_sigma2_unfused(xbl), (float)QK_K)), (float)QK_K);

    uint16_t indices[64] = {0};
    uint8_t signs_out[32] = {0};
    float scales[8] = {0};
    float max_scale = 0.0f;
    bool on_grid[8];
    for (int k = 0; k < 8; ++k) on_grid[k] = !S_VARIANT;
    float weight[32], waux[32], xval[32];

    for (int ib = 0; ib < 8; ++ib) {
        const float* xb = xbl + 32 * ib;
        for (int i = 0; i < 32; ++i) {
            weight[i] = qw_sb ? __fmul_rn(qw_sb[32 * ib + i], __fsqrt_rn(__fmaf_rn(xb[i], xb[i], s2)))
                              : __fmul_rn(xb[i], xb[i]);
            waux[i] = __fsqrt_rn(weight[i]);
        }
        uint8_t signs[4];
        for (int k = 0; k < 4; ++k) {
            const uint8_t s = grid_magnitudes(xb + 8 * k, weight + 8 * k, xval + 8 * k, !S_VARIANT);
            signs[k] = S_VARIANT ? s : (uint8_t)(s & 127);
        }
        float max_v = xval[0];
        for (int i = 1; i < 32; ++i) max_v = fmaxf(max_v, xval[i]);
        const bool empty = S_VARIANT ? (max_v == 0.0f) : (max_v < GRID_EPS_IQ3_XXS);
        if (empty) continue;

        int8_t l[32] = {0};
        float best = 0.0f;
        float scale = __fdiv_rn(max_v, (float)(2 * KMAX_Q3 - 1));
        if (S_VARIANT) {
            for (int k = 0; k < 8; ++k) on_grid[k] = false;
        }
        const int steps = S_VARIANT ? 9 : 15;
        for (int is = -steps; is <= steps; ++is) {
            const float id = __fdiv_rn(__fmaf_rn((float)is, 0.2f, (float)(2 * KMAX_Q3 - 1)), max_v);
            const float this_scale = __fdiv_rn(1.0f, id);
            int8_t laux[32];
            bool og_aux[8];
            for (int k = 0; k < 8; ++k) {
                for (int i = 0; i < 4; ++i) laux[4 * k + i] = grid_level_of(id, xval[4 * k + i], KMAX_Q3);
                og_aux[k] = map[grid_key(laux + 4 * k, 4, 3)] >= 0;
                if (!og_aux[k]) {
                    grid_index(grid, map, neighbours, 4, 3, laux + 4 * k, xval + 4 * k, waux + 4 * k, this_scale);
                }
            }
            float sumqx, sumq2;
            grid_fit(xval, weight, laux, 32, &sumqx, &sumq2);
            if (sumq2 > 0.0f && __fmul_rn(sumqx, sumqx) > __fmul_rn(best, sumq2)) {
                scale = __fdiv_rn(sumqx, sumq2);
                best = __fmul_rn(scale, sumqx);
                for (int i = 0; i < 32; ++i) l[i] = laux[i];
                for (int k = 0; k < 8; ++k) on_grid[k] = og_aux[k];
            }
        }
        bool any_off = false;
        for (int k = 0; k < 8; ++k) any_off |= !on_grid[k];
        if (any_off && scale > 0.0f) {
            const float id = __fdiv_rn(1.0f, scale);
            for (int k = 0; k < 8; ++k) {
                if (on_grid[k] && !S_VARIANT) continue;
                int8_t lk[4];
                for (int i = 0; i < 4; ++i) lk[i] = grid_level_of(id, xval[4 * k + i], KMAX_Q3);
                const int idx = grid_index(grid, map, neighbours, 4, 3, lk, xval + 4 * k, waux + 4 * k, scale);
                const int8_t* pg = grid + idx * 8;
                for (int i = 0; i < 4; ++i) l[4 * k + i] = (int8_t)((pg[i] - 1) / 2);
            }
            float sumqx, sumq2;
            grid_fit(xval, weight, l, 32, &sumqx, &sumq2);
            if (sumq2 > 0.0f) scale = __fdiv_rn(sumqx, sumq2);
        }
        if (scale < 0.0f) {
            scale = -scale;
            for (int k = 0; k < 4; ++k) signs[k] = S_VARIANT ? (uint8_t)~signs[k] : (uint8_t)((~signs[k]) & 127);
        }
        for (int k = 0; k < 8; ++k) indices[8 * ib + k] = (uint16_t)grid_on_grid(map, l + 4 * k, 4, 3);
        for (int k = 0; k < 4; ++k) signs_out[4 * ib + k] = signs[k];
        scales[ib] = scale;
        max_scale = fmaxf(max_scale, scale);
    }

    uint8_t* o = out + sb * (S_VARIANT ? BLOCK_IQ3_S : BLOCK_IQ3_XXS);
    const int nbytes = S_VARIANT ? BLOCK_IQ3_S : BLOCK_IQ3_XXS;
    for (int i = 0; i < nbytes; ++i) o[i] = 0;
    if (max_scale == 0.0f) return;
    const float d = __fdiv_rn(max_scale, 31.0f);
    grid_write_f16_le(o, __fmul_rn(d, S_VARIANT ? IQ3_S_SCALE_FUDGE : IQ3_XXS_SCALE_FUDGE));
    const float id = __fdiv_rn(1.0f, d);
    uint8_t codes[8];
    for (int ib = 0; ib < 8; ++ib) {
        int c = grid_half_level(id, scales[ib]);
        codes[ib] = (uint8_t)(c < 0 ? 0 : (c > 15 ? 15 : c));
    }
    if (!S_VARIANT) {
        for (int i = 0; i < 64; ++i) o[2 + i] = (uint8_t)indices[i];
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t word = (uint32_t)signs_out[4 * ib + 0]
                                | ((uint32_t)signs_out[4 * ib + 1] << 7)
                                | ((uint32_t)signs_out[4 * ib + 2] << 14)
                                | ((uint32_t)signs_out[4 * ib + 3] << 21)
                                | ((uint32_t)codes[ib] << 28);
            o[66 + 4 * ib + 0] = (uint8_t)word;
            o[66 + 4 * ib + 1] = (uint8_t)(word >> 8);
            o[66 + 4 * ib + 2] = (uint8_t)(word >> 16);
            o[66 + 4 * ib + 3] = (uint8_t)(word >> 24);
        }
    } else {
        for (int j = 0; j < 64; ++j) {
            o[2 + j] = (uint8_t)(indices[j] & 255);
            o[66 + j / 8] |= (uint8_t)((indices[j] >> 8) << (j % 8));
        }
        for (int i = 0; i < 32; ++i) o[74 + i] = signs_out[i];
        for (int ib = 0; ib < 8; ib += 2) o[106 + ib / 2] = (uint8_t)(codes[ib] | (codes[ib + 1] << 4));
    }
}

static __device__ int iq1_find_index(const int8_t* grid, const int32_t* map, const uint16_t* neighbours,
                                     int8_t* l, const float* xval, const float* weight, float scale,
                                     const float xx[3]) {
    const int32_t entry = map[grid_key(l, 8, 2)];
    if (entry >= 0) return entry;
    int at = -entry - 1;
    const int count = (int)neighbours[at];
    float best_d2 = 3.402823466e+38f;
    int best = 0;
    for (int k = 1; k <= count; ++k) {
        const int j = (int)neighbours[at + k];
        const int8_t* pg = grid + j * 8;
        float d2 = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const float diff = __fmaf_rn(scale, xx[(pg[i] - 1) / 2], -xval[i]);
            d2 = __fmaf_rn(__fmul_rn(weight[i], diff), diff, d2);
        }
        if (d2 < best_d2) { best_d2 = d2; best = j; }
    }
    const int8_t* pg = grid + best * 8;
    for (int i = 0; i < 8; ++i) l[i] = (int8_t)((pg[i] - 1) / 2);
    return best;
}

// IQ1_S: one thread per 256-value super-block (50 bytes)
static __global__ void iq1_s_kernel(const float* x, const float* imatrix, int64_t rows_per_imatrix,
                                    int64_t supers, int cols, const int8_t* grid, const int32_t* map,
                                    const uint16_t* neighbours, uint8_t* out) {
    const int64_t sb = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (sb >= supers) return;
    const float XP[3] = {-1.0f + IQ1_DELTA, IQ1_DELTA, 1.0f + IQ1_DELTA};
    const float XM[3] = {-1.0f - IQ1_DELTA, -IQ1_DELTA, 1.0f - IQ1_DELTA};
    const int per_row = cols / QK_K;
    const int64_t row = sb / per_row;
    const float* xbl = x + sb * QK_K;
    const float* qw_sb = imatrix + (row / rows_per_imatrix) * cols + (sb % per_row) * QK_K;
    const float s2 = __fdiv_rn(__fmul_rn(2.0f, __fmul_rn(grid_sigma2_unfused(xbl), (float)QK_K)), (float)QK_K);
    uint8_t* o = out + sb * BLOCK_IQ1_S;
    for (int i = 0; i < BLOCK_IQ1_S; ++i) o[i] = 0;

    float scales[8] = {0};
    int8_t shifts[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    uint16_t qh[8] = {0};
    float max_scale = 0.0f;
    float weight[32];

    for (int ib = 0; ib < 8; ++ib) {
        const float* xb = xbl + 32 * ib;
        const float* qw = qw_sb + 32 * ib;
        for (int i = 0; i < 32; ++i) weight[i] = __fmul_rn(qw[i], __fsqrt_rn(__fmaf_rn(xb[i], xb[i], s2)));
        float max_v = fabsf(xb[0]);
        for (int i = 1; i < 32; ++i) max_v = fmaxf(max_v, fabsf(xb[i]));
        if (max_v < GRID_EPS_IQ1_S) continue;

        int idx[32];
        for (int i = 0; i < 32; ++i) idx[i] = i;
        for (int j = 1; j < 32; ++j) {
            int key = idx[j];
            float kv = xb[key];
            int k = j - 1;
            while (k >= 0 && xb[idx[k]] > kv) { idx[k + 1] = idx[k]; --k; }
            idx[k + 1] = key;
        }
        float sumx[33], sumw[33];
        sumx[0] = 0.0f; sumw[0] = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const int i = idx[j];
            sumx[j + 1] = __fmaf_rn(weight[i], xb[i], sumx[j]);
            sumw[j + 1] = __fadd_rn(sumw[j], weight[i]);
        }
        float best_score = -3.402823466e+38f, scale = max_v;
        int besti1 = -1, besti2 = -1, best_shift = 0;
        for (int i1 = 0; i1 <= 32; ++i1) {
            for (int i2 = i1; i2 <= 32; ++i2) {
                const float ax = __fsub_rn(sumx[i1], sumx[0]);
                const float bx = __fsub_rn(sumx[i2], sumx[i1]);
                const float cx = __fsub_rn(sumx[32], sumx[i2]);
                const float aw = __fsub_rn(sumw[i1], sumw[0]);
                const float bw = __fsub_rn(sumw[i2], sumw[i1]);
                const float cw = __fsub_rn(sumw[32], sumw[i2]);
                for (int s = 0; s < 2; ++s) {
                    const float* xs = s == 0 ? XP : XM;
                    const float sumqx = __fmaf_rn(cx, xs[2], __fmaf_rn(bx, xs[1], __fmul_rn(ax, xs[0])));
                    const float sumq2 = __fmaf_rn(__fmul_rn(cw, xs[2]), xs[2],
                                        __fmaf_rn(__fmul_rn(bw, xs[1]), xs[1], __fmul_rn(__fmul_rn(aw, xs[0]), xs[0])));
                    if (sumq2 > 0.0f && __fmul_rn(sumqx, sumqx) > __fmul_rn(best_score, sumq2)) {
                        scale = __fdiv_rn(sumqx, sumq2);
                        best_score = __fmul_rn(scale, sumqx);
                        besti1 = i1; besti2 = i2; best_shift = s == 0 ? 1 : -1;
                    }
                }
            }
        }
        if (besti1 < 0 || best_shift == 0) continue;
        int8_t l[32];
        for (int j = 0; j < 32; ++j) l[idx[j]] = (int8_t)(j < besti1 ? 0 : (j < besti2 ? 1 : 2));
        if (scale < 0.0f) {
            for (int i = 0; i < 32; ++i) l[i] = (int8_t)(2 - l[i]);
            scale = -scale;
            best_shift = -best_shift;
        }
        const float* xx = best_shift == 1 ? XP : XM;
        int indices[4];
        bool all_on = true;
        for (int k = 0; k < 4; ++k) {
            all_on &= map[grid_key(l + 8 * k, 8, 2)] >= 0;
            indices[k] = iq1_find_index(grid, map, neighbours, l + 8 * k, xb + 8 * k, weight + 8 * k, scale, xx);
        }
        if (!all_on) {
            float sumqx = 0.0f, sumq2 = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const int8_t* pg = grid + indices[k] * 8;
                for (int j = 0; j < 8; ++j) {
                    const float w = weight[8 * k + j];
                    const float v = xx[(pg[j] - 1) / 2];
                    sumqx = __fmaf_rn(__fmul_rn(w, v), xb[8 * k + j], sumqx);
                    sumq2 = __fmaf_rn(__fmul_rn(w, v), v, sumq2);
                }
            }
            if (sumqx > 0.0f && sumq2 > 0.0f) scale = __fdiv_rn(sumqx, sumq2);
        }
        uint16_t h = 0;
        for (int k = 0; k < 4; ++k) {
            o[2 + 4 * ib + k] = (uint8_t)(indices[k] & 255);
            h |= (uint16_t)((indices[k] >> 8) << (3 * k));
        }
        qh[ib] = h;
        scales[ib] = scale;
        shifts[ib] = (int8_t)best_shift;
        max_scale = fmaxf(max_scale, scale);
    }

    if (max_scale > 0.0f) {
        const float d = __fdiv_rn(max_scale, 15.0f);
        grid_write_f16_le(o, __fmul_rn(d, IQ1_S_SCALE_FUDGE));
        const float id = __fdiv_rn(1.0f, d);
        for (int ib = 0; ib < 8; ++ib) {
            int l = grid_half_level(id, scales[ib]);
            l = l < 0 ? 0 : (l > 7 ? 7 : l);
            if (shifts[ib] == -1) l |= 8;
            qh[ib] |= (uint16_t)(l << 12);
        }
    }
    for (int ib = 0; ib < 8; ++ib) {
        o[34 + 2 * ib + 0] = (uint8_t)qh[ib];
        o[34 + 2 * ib + 1] = (uint8_t)(qh[ib] >> 8);
    }
}

// IQ1_M (ik_llama.cpp path): one thread per 256-value super-block (56 bytes)
static __global__ void iq1_m_ik_kernel(const float* x, const float* imatrix, int64_t rows_per_imatrix,
                                       int64_t supers, int cols, const int8_t* grid, const int32_t* map,
                                       const uint16_t* neighbours, uint8_t* out) {
    const int64_t sb = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (sb >= supers) return;
    const float XP[3] = {-1.0f + IQ1_DELTA, IQ1_DELTA, 1.0f + IQ1_DELTA};
    const float XM[3] = {-1.0f - IQ1_DELTA, -IQ1_DELTA, 1.0f - IQ1_DELTA};
    const uint8_t SHIFT_MASKS[4] = {0x00, 0x80, 0x08, 0x88};
    const int per_row = cols / QK_K;
    const int64_t row = sb / per_row;
    const float* xbl = x + sb * QK_K;
    const float* qw_sb = imatrix ? imatrix + (row / rows_per_imatrix) * cols + (sb % per_row) * QK_K : nullptr;

    uint8_t* o = out + sb * BLOCK_IQ1_M;
    for (int i = 0; i < BLOCK_IQ1_M; ++i) o[i] = 0;
    uint8_t* qs = o;
    uint8_t* qh = o + 32;
    uint8_t* sc_bytes = o + 48;

    float s2[8];
    for (int ib = 0; ib < 8; ++ib) {
        float ss = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float v = xbl[32 * ib + i];
            ss = __fadd_rn(ss, __fmul_rn(v, v));
        }
        s2[ib] = __fdiv_rn(__fmul_rn(IQ1_M_SIGMA_IK, ss), 32.0f);
    }

    float scales[16] = {0};
    int shifts[16] = {0};
    float max_scale = 0.0f;
    float weight[16];

    for (int ib = 0; ib < 16; ++ib) {
        const float* xb = xbl + 16 * ib;
        for (int i = 0; i < 16; ++i) {
            weight[i] = qw_sb ? __fmul_rn(qw_sb[16 * ib + i], __fsqrt_rn(__fmaf_rn(xb[i], xb[i], s2[ib / 2])))
                              : __fmul_rn(xb[i], xb[i]);
        }
        float max_v = fabsf(xb[0]);
        float sumwx = 0.0f;
        for (int i = 1; i < 16; ++i) {
            max_v = fmaxf(max_v, fabsf(xb[i]));
            sumwx = __fmaf_rn(weight[i], fabsf(xb[i]), sumwx);
        }
        if (max_v < GRID_EPS_IQ1_M) continue;
        if (sumwx == 0.0f) {
            for (int i = 0; i < 16; ++i) weight[i] = __fmul_rn(xb[i], xb[i]);
        }

        int idx[16];
        for (int i = 0; i < 16; ++i) idx[i] = i;
        for (int j = 1; j < 16; ++j) {
            int key = idx[j];
            float kv = xb[key];
            int k = j - 1;
            while (k >= 0 && xb[idx[k]] > kv) { idx[k + 1] = idx[k]; --k; }
            idx[k + 1] = key;
        }
        float sw[2][17], sx[2][17];
        sw[0][0] = 0.0f; sw[1][0] = 0.0f; sx[0][0] = 0.0f; sx[1][0] = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int i = idx[j];
            const int h = i >= 8 ? 1 : 0;
            sw[h][j + 1] = __fadd_rn(sw[h][j], weight[i]);
            sx[h][j + 1] = __fadd_rn(sx[h][j], __fmul_rn(weight[i], xb[i]));
            sw[1 - h][j + 1] = sw[1 - h][j];
            sx[1 - h][j + 1] = sx[1 - h][j];
        }
        float best_score = 0.0f, scale = 0.0f;
        int besti1 = 0, besti2 = 0, best_k = -1;
        for (int i1 = 0; i1 <= 16; ++i1) {
            for (int i2 = i1; i2 <= 16; ++i2) {
                for (int k = 0; k < 4; ++k) {
                    float sumqx = 0.0f, sumq2 = 0.0f;
                    for (int h = 0; h < 2; ++h) {
                        const bool plus = h == 0 ? (k < 2) : ((k & 1) == 0);
                        const float* xx = plus ? XP : XM;
                        const float px[3] = {__fsub_rn(sx[h][i1], sx[h][0]),
                                             __fsub_rn(sx[h][i2], sx[h][i1]),
                                             __fsub_rn(sx[h][16], sx[h][i2])};
                        const float pw[3] = {__fsub_rn(sw[h][i1], sw[h][0]),
                                             __fsub_rn(sw[h][i2], sw[h][i1]),
                                             __fsub_rn(sw[h][16], sw[h][i2])};
                        for (int n = 0; n < 3; ++n) {
                            const float tx = __fmul_rn(px[n], xx[n]);
                            const float t2 = __fmul_rn(__fmul_rn(pw[n], xx[n]), xx[n]);
                            if (h == 0 && n == 0) {
                                sumqx = tx; sumq2 = t2;
                            } else if (n == 0) {
                                sumqx = __fadd_rn(sumqx, tx);
                                sumq2 = __fadd_rn(sumq2, t2);
                            } else {
                                sumqx = h == 0 ? __fmaf_rn(px[n], xx[n], sumqx) : __fadd_rn(sumqx, tx);
                                sumq2 = __fmaf_rn(__fmul_rn(pw[n], xx[n]), xx[n], sumq2);
                            }
                        }
                    }
                    if (sumq2 > 0.0f && __fmul_rn(sumqx, sumqx) > __fmul_rn(best_score, sumq2)) {
                        scale = __fdiv_rn(sumqx, sumq2);
                        best_score = __fmul_rn(scale, sumqx);
                        besti1 = i1; besti2 = i2; best_k = k;
                    }
                }
            }
        }
        if (best_k < 0) continue;
        int8_t l[16];
        for (int j = 0; j < 16; ++j) l[idx[j]] = (int8_t)(j < besti1 ? 0 : (j < besti2 ? 1 : 2));
        if (scale < 0.0f) {
            for (int i = 0; i < 16; ++i) l[i] = (int8_t)(2 - l[i]);
            scale = -scale;
            best_k = 3 - best_k;
        }
        bool all_on = true;
        int indices[2];
        for (int h = 0; h < 2; ++h) {
            const bool plus = h == 0 ? (best_k < 2) : ((best_k & 1) == 0);
            const float* xx = plus ? XP : XM;
            all_on &= map[grid_key(l + 8 * h, 8, 2)] >= 0;
            indices[h] = iq1_find_index(grid, map, neighbours, l + 8 * h, xb + 8 * h, weight + 8 * h, scale, xx);
        }
        if (!all_on) {
            float sqx[4] = {0}, sq2[4] = {0};
            for (int j = 0; j < 16; ++j) {
                const float w = weight[j];
                const float qp = XP[l[j]], qm = XM[l[j]];
                const int kf = j < 8 ? 1 : 2;
                const int ks = j < 8 ? 2 : 1;
                const float wx = __fmul_rn(w, xb[j]);
                sqx[0] = __fmaf_rn(wx, qp, sqx[0]); sq2[0] = __fmaf_rn(__fmul_rn(w, qp), qp, sq2[0]);
                sqx[3] = __fmaf_rn(wx, qm, sqx[3]); sq2[3] = __fmaf_rn(__fmul_rn(w, qm), qm, sq2[3]);
                sqx[kf] = __fmaf_rn(wx, qp, sqx[kf]); sq2[kf] = __fmaf_rn(__fmul_rn(w, qp), qp, sq2[kf]);
                sqx[ks] = __fmaf_rn(wx, qm, sqx[ks]); sq2[ks] = __fmaf_rn(__fmul_rn(w, qm), qm, sq2[ks]);
            }
            float bs = 0.0f;
            for (int k = 0; k < 4; ++k) {
                if (sqx[k] > 0.0f && sq2[k] > 0.0f && __fmul_rn(sqx[k], sqx[k]) > __fmul_rn(bs, sq2[k])) {
                    scale = __fdiv_rn(sqx[k], sq2[k]);
                    bs = __fmul_rn(scale, sqx[k]);
                    best_k = k;
                }
            }
        }
        qs[2 * ib] = (uint8_t)(indices[0] & 255);
        qs[2 * ib + 1] = (uint8_t)(indices[1] & 255);
        qh[ib] = (uint8_t)((indices[0] >> 8) | ((indices[1] >> 8) << 4));
        scales[ib] = scale;
        shifts[ib] = best_k;
        max_scale = fmaxf(max_scale, scale);
    }

    if (max_scale == 0.0f) return;
    uint16_t sc[4] = {0};
    float d = __fdiv_rn(max_scale, 15.0f);
    const float id = __fdiv_rn(1.0f, d);
    float sumqx = 0.0f, sumq2 = 0.0f;
    for (int ib = 0; ib < 16; ++ib) {
        int l = grid_half_level(id, scales[ib]);
        l = l < 0 ? 0 : (l > 7 ? 7 : l);
        sc[ib / 4] |= (uint16_t)(l << (3 * (ib % 4)));
        qh[ib] |= SHIFT_MASKS[shifts[ib]];
        const float* xb = xbl + 16 * ib;
        for (int i = 0; i < 16; ++i) {
            weight[i] = qw_sb ? __fmul_rn(qw_sb[16 * ib + i], __fsqrt_rn(__fmaf_rn(xb[i], xb[i], s2[ib / 2])))
                              : __fmul_rn(xb[i], xb[i]);
        }
        for (int k = 0; k < 2; ++k) {
            const bool plus = k == 0 ? (shifts[ib] < 2) : ((shifts[ib] & 1) == 0);
            const float* xx = plus ? XP : XM;
            const int idx = (int)qs[2 * ib + k] | (((int)qh[ib] << (8 - 4 * k)) & 0x700);
            const int8_t* pg = grid + idx * 8;
            for (int j = 0; j < 8; ++j) {
                const float w = weight[8 * k + j];
                const float v = __fmul_rn(xx[(pg[j] - 1) / 2], (float)(2 * l + 1));
                sumqx = __fmaf_rn(__fmul_rn(w, v), xb[8 * k + j], sumqx);
                sumq2 = __fmaf_rn(__fmul_rn(w, v), v, sumq2);
            }
        }
    }
    if (sumq2 > 0.0f) d = __fdiv_rn(sumqx, sumq2);
    const uint16_t bits = to_f16_bits(__fmul_rn(d, IQ1_M_FUDGE_IK));
    sc[0] |= (uint16_t)((bits & 0x000fu) << 12);
    sc[1] |= (uint16_t)((bits & 0x00f0u) << 8);
    sc[2] |= (uint16_t)((bits & 0x0f00u) << 4);
    sc[3] |= (uint16_t)(bits & 0xf000u);
    for (int i = 0; i < 4; ++i) {
        sc_bytes[2 * i + 0] = (uint8_t)sc[i];
        sc_bytes[2 * i + 1] = (uint8_t)(sc[i] >> 8);
    }
}

extern "C" int launch_iq2_xxs_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                       int64_t rows_per_imatrix, int64_t rows, int cols,
                                       const int8_t* g, const int32_t* map, const uint16_t* neighbours,
                                       uint8_t* out, cudaStream_t stream) {
    const int64_t values = rows * cols;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    iq2_xxs_kernel<<<grid(values / QK_K), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, values / QK_K, cols, g, map, neighbours, out);
    return (int)cudaGetLastError();
}

extern "C" int launch_iq2_xs_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                      int64_t rows_per_imatrix, int64_t rows, int cols,
                                      const int8_t* g, const int32_t* map, const uint16_t* neighbours,
                                      const uint8_t* iq2xs_dequant, const uint8_t* ksigns,
                                      uint8_t* out, cudaStream_t stream) {
    const int64_t values = rows * cols;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    iq2_xs_ik_kernel<<<grid(values / QK_K), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, values / QK_K, cols, g, map, neighbours, iq2xs_dequant, ksigns, out);
    return (int)cudaGetLastError();
}

extern "C" int launch_iq2_s_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                     int64_t rows_per_imatrix, int64_t rows, int cols,
                                     const int8_t* g, const int32_t* map, const uint16_t* neighbours,
                                     uint8_t* out, cudaStream_t stream) {
    const int64_t values = rows * cols;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    iq2_s_kernel<<<grid(values / QK_K), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, values / QK_K, cols, g, map, neighbours, out);
    return (int)cudaGetLastError();
}

extern "C" int launch_iq3_xxs_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                       int64_t rows_per_imatrix, int64_t rows, int cols,
                                       const int8_t* g, const int32_t* map, const uint16_t* neighbours,
                                       uint8_t* out, cudaStream_t stream) {
    const int64_t values = rows * cols;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    iq3_grid_kernel<false><<<grid(values / QK_K), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, values / QK_K, cols, g, map, neighbours, out);
    return (int)cudaGetLastError();
}

extern "C" int launch_iq3_s_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                     int64_t rows_per_imatrix, int64_t rows, int cols,
                                     const int8_t* g, const int32_t* map, const uint16_t* neighbours,
                                     uint8_t* out, cudaStream_t stream) {
    const int64_t values = rows * cols;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    iq3_grid_kernel<true><<<grid(values / QK_K), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, values / QK_K, cols, g, map, neighbours, out);
    return (int)cudaGetLastError();
}

extern "C" int launch_iq1_s_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                     int64_t rows_per_imatrix, int64_t rows, int cols,
                                     const int8_t* g, const int32_t* map, const uint16_t* neighbours,
                                     uint8_t* out, cudaStream_t stream) {
    const int64_t values = rows * cols;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    iq1_s_kernel<<<grid(values / QK_K), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, values / QK_K, cols, g, map, neighbours, out);
    return (int)cudaGetLastError();
}

extern "C" int launch_iq1_m_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                     int64_t rows_per_imatrix, int64_t rows, int cols,
                                     const int8_t* g, const int32_t* map, const uint16_t* neighbours,
                                     uint8_t* out, cudaStream_t stream) {
    const int64_t values = rows * cols;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    iq1_m_ik_kernel<<<grid(values / QK_K), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, values / QK_K, cols, g, map, neighbours, out);
    return (int)cudaGetLastError();
}

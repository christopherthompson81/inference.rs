// Q4_0, Q5_0, Q4_1 and Q5_1 on the GPU, byte for byte the CPU's (`quantize_with` in k_quants.rs): with an imatrix,
// each 32-value block's search (make_qx_quants, or ik_llama.cpp's make_qkx3_quants for the types with a min) over
// weights from the row's sigma2; without one, ggml's reference rounding (`from_float`). Kernels: a thread per row
// (sigma2), a thread per block (search or rounding, then the packing).
#include "qx_quants.cuh"

#define Q4_0_BYTES (2 + BLOCK / 2)
#define Q5_0_BYTES (2 + 4 + BLOCK / 2)
#define Q4_1_BYTES (2 + 2 + BLOCK / 2)
#define Q5_1_BYTES (2 + 2 + 4 + BLOCK / 2)
#define QKX_FLAT_RANGE 1e-10f
// QKX3_SEARCH: scales from rmin in steps of rdelta past the min-max one, scored by squared error
#define QKX3_RMIN -0.9f
#define QKX3_RDELTA 0.05f
#define QKX3_NSTEP 36

// the row's sum of squares in order, unfused, over its length (`for_each_weighted_block32`)
static __global__ void row_sigma2(const float* x, int64_t rows, int cols, float* sigma2) {
    const int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* xr = x + r * cols;
    float s = 0.0f;
    for (int j = 0; j < cols; ++j) s = __fadd_rn(s, __fmul_rn(xr[j], xr[j]));
    sigma2[r] = __fdiv_rn(s, (float)cols);
}

// Rust's saturating float-to-integer cast: truncated toward zero, NaN to 0
static __device__ __forceinline__ int saturating_cast(float v, int lo, int hi) {
    if (isnan(v)) return 0;
    const float t = truncf(v);
    return t < (float)lo ? lo : (t > (float)hi ? hi : (int)t);
}

// `NMAX` 8 (Q4_0) or 16 (Q5_0): the block's levels 0..2*NMAX-1 and its f16 scale
template <int NMAX>
static __device__ uint16_t block_levels(const float* xb, const float* qw, float s2, uint8_t* l) {
    if (qw) {
        float w[BLOCK];
        for (int j = 0; j < BLOCK; ++j) w[j] = __fmul_rn(qw[j], __fsqrt_rn(__fmaf_rn(xb[j], xb[j], s2)));
        int8_t ls[BLOCK];
        const float d = qx_scale<BLOCK, NMAX>(xb, w, ls);
        for (int j = 0; j < BLOCK; ++j) l[j] = (uint8_t)ls[j];
        return to_f16_bits(d);
    }
    float amax = 0.0f, max = 0.0f;
    for (int j = 0; j < BLOCK; ++j) {
        if (amax < fabsf(xb[j])) {
            amax = fabsf(xb[j]);
            max = xb[j];
        }
    }
    const float d = __fdiv_rn(max, -(float)NMAX);
    const float id = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
    const float offset = (float)NMAX + 0.5f;
    for (int j = 0; j < BLOCK; ++j) {
        const float v = __fadd_rn(__fmul_rn(xb[j], id), offset);
        // Q4_0 casts to u8, Q5_0 to i8 and then to u8 past its min
        l[j] = NMAX == 8 ? (uint8_t)min(15, saturating_cast(v, 0, 255))
                         : (uint8_t)(int8_t)min(31, saturating_cast(v, -128, 127));
    }
    return to_f16_bits(d);
}

template <int NMAX>
static __global__ void legacy_block(const float* x, const float* imatrix, int64_t rows_per_imatrix, int64_t blocks,
                                    int cols, const float* sigma2, uint8_t* out) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) return;
    const int per_row = cols / BLOCK;
    const int64_t row = b / per_row;
    const float* xb = x + b * BLOCK;
    const float* qw = imatrix ? imatrix + (row / rows_per_imatrix) * cols + (b % per_row) * BLOCK : nullptr;
    uint8_t l[BLOCK];
    const uint16_t dh = block_levels<NMAX>(xb, qw, imatrix ? sigma2[row] : 0.0f, l);
    uint8_t* o = out + b * (NMAX == 8 ? Q4_0_BYTES : Q5_0_BYTES);
    o[0] = (uint8_t)dh;
    o[1] = (uint8_t)(dh >> 8);
    uint8_t* qs = o + (NMAX == 8 ? 2 : 6);
    uint32_t qh = 0;
    for (int j = 0; j < BLOCK / 2; ++j) {
        const uint8_t x0 = l[j], x1 = l[j + BLOCK / 2];
        qs[j] = (uint8_t)((x0 & 0x0f) | ((x1 & 0x0f) << 4));
        qh |= (uint32_t)((x0 & 0x10) >> 4) << j;
        qh |= (uint32_t)((x1 & 0x10) >> 4) << (j + BLOCK / 2);
    }
    if (NMAX == 16)
        for (int k = 0; k < 4; ++k) o[2 + k] = (uint8_t)(qh >> (8 * k));
}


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

// `NMAX` 15 (Q4_1) or 31 (Q5_1): the block's levels, f16 scale and f16 min
template <int NMAX>
static __global__ void min_block(const float* x, const float* imatrix, int64_t rows_per_imatrix, int64_t blocks,
                                 int cols, const float* sigma2, uint8_t* out) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) return;
    const int per_row = cols / BLOCK;
    const int64_t row = b / per_row;
    const float* xb = x + b * BLOCK;
    uint8_t l[BLOCK];
    float d, m;
    if (imatrix) {
        const float* qw = imatrix + (row / rows_per_imatrix) * cols + (b % per_row) * BLOCK;
        const float s2 = sigma2[row];
        float w[BLOCK];
        for (int j = 0; j < BLOCK; ++j) w[j] = __fmul_rn(qw[j], __fsqrt_rn(__fmaf_rn(xb[j], xb[j], s2)));
        d = qkx3<NMAX>(xb, w, l, &m);
    } else {
        float lo = __int_as_float(0x7f800000), hi = -lo;
        for (int j = 0; j < BLOCK; ++j) {
            lo = fminf(xb[j], lo);
            hi = fmaxf(xb[j], hi);
        }
        d = __fdiv_rn(__fsub_rn(hi, lo), (float)NMAX);
        const float id = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
        m = lo;
        for (int j = 0; j < BLOCK; ++j) {
            const int q = saturating_cast(__fadd_rn(__fmul_rn(__fsub_rn(xb[j], lo), id), 0.5f), 0, 255);
            // Q4_1 caps at 15; Q5_1 keeps the u8 and packs its low 5 bits
            l[j] = (uint8_t)(NMAX == 15 ? min(15, q) : q);
        }
    }
    uint8_t* o = out + b * (NMAX == 15 ? Q4_1_BYTES : Q5_1_BYTES);
    const uint16_t dh = to_f16_bits(d), mh = to_f16_bits(m);
    o[0] = (uint8_t)dh;
    o[1] = (uint8_t)(dh >> 8);
    o[2] = (uint8_t)mh;
    o[3] = (uint8_t)(mh >> 8);
    uint8_t* qs = o + (NMAX == 15 ? 4 : 8);
    uint32_t qh = 0;
    for (int j = 0; j < BLOCK / 2; ++j) {
        const uint8_t x0 = l[j], x1 = l[j + BLOCK / 2];
        qs[j] = (uint8_t)((x0 & 0x0f) | ((x1 & 0x0f) << 4));
        qh |= (uint32_t)((x0 & 0x10) >> 4) << j;
        qh |= (uint32_t)((x1 & 0x10) >> 4) << (j + BLOCK / 2);
    }
    if (NMAX == 31)
        for (int k = 0; k < 4; ++k) o[4 + k] = (uint8_t)(qh >> (8 * k));
}

template <int NMAX>
static int launch_legacy(const void* source, int dtype, float* x, const float* imatrix, int64_t rows_per_imatrix,
                         int64_t rows, int cols, float* row_d, uint8_t* out, cudaStream_t stream) {
    const int64_t blocks = rows * (cols / BLOCK);
    to_f32<<<grid(rows * cols), THREADS, 0, stream>>>(source, dtype, rows * cols, x);
    if (imatrix) row_sigma2<<<grid(rows), THREADS, 0, stream>>>(x, rows, cols, row_d);
    if (NMAX == 8 || NMAX == 16)
        legacy_block<NMAX><<<grid(blocks), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, blocks, cols, row_d, out);
    else
        min_block<NMAX><<<grid(blocks), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, blocks, cols, row_d, out);
    return (int)cudaGetLastError();
}

// as launch_iq4_ks_quantize, for Q4_0 (`cols` a multiple of 32; `row_d` holds each row's sigma2; `weights`, `terms`,
// `scales` and `shifted` unused)
extern "C" int launch_q4_0_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                    int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                    float* scales, uint8_t* shifted, float* row_d, uint8_t* out, cudaStream_t stream) {
    (void)weights;
    (void)terms;
    (void)scales;
    (void)shifted;
    return launch_legacy<8>(source, dtype, x, imatrix, rows_per_imatrix, rows, cols, row_d, out, stream);
}

// as launch_q4_0_quantize, for Q5_0
extern "C" int launch_q5_0_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                    int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                    float* scales, uint8_t* shifted, float* row_d, uint8_t* out, cudaStream_t stream) {
    (void)weights;
    (void)terms;
    (void)scales;
    (void)shifted;
    return launch_legacy<16>(source, dtype, x, imatrix, rows_per_imatrix, rows, cols, row_d, out, stream);
}

// as launch_q4_0_quantize, for Q4_1
extern "C" int launch_q4_1_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                    int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                    float* scales, uint8_t* shifted, float* row_d, uint8_t* out, cudaStream_t stream) {
    (void)weights;
    (void)terms;
    (void)scales;
    (void)shifted;
    return launch_legacy<15>(source, dtype, x, imatrix, rows_per_imatrix, rows, cols, row_d, out, stream);
}

// as launch_q4_0_quantize, for Q5_1
extern "C" int launch_q5_1_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                    int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                    float* scales, uint8_t* shifted, float* row_d, uint8_t* out, cudaStream_t stream) {
    (void)weights;
    (void)terms;
    (void)scales;
    (void)shifted;
    return launch_legacy<31>(source, dtype, x, imatrix, rows_per_imatrix, rows, cols, row_d, out, stream);
}

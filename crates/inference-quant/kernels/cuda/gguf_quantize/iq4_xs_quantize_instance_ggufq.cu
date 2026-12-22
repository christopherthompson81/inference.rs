// ik_llama.cpp's IQ4_XS quantizer (`quantize_row_iq4_nl_impl` as its AVX2 build runs it) on the GPU, byte for byte the
// CPU port in iq_quantize.rs (`quantize_super_block_ik`): every product, sum and fused multiply-add is an explicit
// rounding intrinsic. Kernels: a thread per 32-value block (its weights, scale search over both codebook ends and the
// step-by-step level refinement); a thread per 256-value super-block (the shared f16 scale, 6-bit block scales and the
// indices).
#include "iq4nl_search.cuh"

#define BLOCK_BYTES (2 + 2 + QK_K / 64 + QK_K / 2)
#define SCALE_OFFSET 32

// a thread per block: its scale, searched from both codebook ends, then its levels moved a step at a time while the
// fit improves
static __global__ void iq4_xs_search(const float* x, const float* imatrix, int64_t rows_per_imatrix, int64_t blocks,
                                     int cols, float* scales) {
    __shared__ Tables t;
    load_tables(&t);
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) return;
    const int per_row = cols / BLOCK;
    const int ib_row = (int)(b % per_row);
    const float* xb = x + b * BLOCK;
    // sigma2 over the super-block, its squares summed per lane as the AVX2 build does
    const float* xs = x + (b / per_row) * cols + (ib_row / (QK_K / BLOCK)) * QK_K;
    float lanes[LANES];
    for (int k = 0; k < LANES; ++k) lanes[k] = 0.0f;
    for (int j = 0; j < QK_K; ++j) lanes[j % LANES] = __fmaf_rn(xs[j], xs[j], lanes[j % LANES]);
    const float s2 = __fmul_rn(lanes_sum(lanes), 2.0f / QK_K);
    float w[BLOCK];
    const float* qw = imatrix ? imatrix + (b / per_row / rows_per_imatrix) * cols + ib_row * BLOCK : nullptr;
    for (int j = 0; j < BLOCK; ++j)
        w[j] = qw ? __fmul_rn(qw[j], __fsqrt_rn(__fmaf_rn(xb[j], xb[j], s2))) : __fmul_rn(xb[j], xb[j]);
    uint8_t lb[BLOCK];
    scales[b] = iq4nl_block_scale(t, xb, w, lb);
}

// a thread per super-block: the f16 scale from its largest block scale, the 6-bit block scales and the indices;
// writes decoded f32 values into `decoded` when non-null (GPTQ's error carry)
static __global__ void iq4_xs_super(const float* x, int64_t supers, const float* scales, uint8_t* out,
                                    float* decoded) {
    __shared__ Tables t;
    load_tables(&t);
    const int64_t sb = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (sb >= supers) return;
    const float* xs = x + sb * QK_K;
    const float* sc = scales + sb * (QK_K / BLOCK);
    uint8_t* o = out + sb * BLOCK_BYTES;
    float max_scale = 0.0f, amax_scale = 0.0f;
    for (int ib = 0; ib < QK_K / BLOCK; ++ib) {
        if (fabsf(sc[ib]) > amax_scale) {
            amax_scale = fabsf(sc[ib]);
            max_scale = sc[ib];
        }
    }
    const float d = __fdiv_rn(-max_scale, (float)SCALE_OFFSET);
    const uint16_t dh = to_f16_bits(d);
    const float dq = __half2float(__ushort_as_half(dh));
    const float inverse = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
    uint16_t scales_h = 0;
    uint8_t scales_l[QK_K / 64] = {0, 0, 0, 0};
    for (int ib = 0; ib < QK_K / BLOCK; ++ib) {
        int l = (__float_as_int(__fmaf_rn(inverse, sc[ib], ROUNDING_MAGIC)) & 0x007fffff) - 0x00400000;
        l = l < -SCALE_OFFSET ? -SCALE_OFFSET : (l > SCALE_OFFSET - 1 ? SCALE_OFFSET - 1 : l);
        const float dl = __fmul_rn(d, (float)l);
        const float idl = dl != 0.0f ? __fdiv_rn(1.0f, dl) : 0.0f;
        const float dl_q = __fmul_rn(dq, (float)l);
        const float* xb = xs + ib * BLOCK;
        uint8_t* qs = o + 8 + ib * (BLOCK / 2);
        for (int j = 0; j < BLOCK / 2; ++j) {
            const int lo = simple_index(t.simple, t.values, __fmul_rn(idl, xb[j]));
            const int hi = simple_index(t.simple, t.values, __fmul_rn(idl, xb[j + BLOCK / 2]));
            qs[j] = (uint8_t)(lo | (hi << 4));
            if (decoded) {
                decoded[sb * QK_K + ib * BLOCK + j] = __fmul_rn(dl_q, (float)t.values[lo]);
                decoded[sb * QK_K + ib * BLOCK + j + BLOCK / 2] = __fmul_rn(dl_q, (float)t.values[hi]);
            }
        }
        const uint8_t code = (uint8_t)(l + SCALE_OFFSET);
        scales_l[ib / 2] |= (code & 0x0f) << (4 * (ib % 2));
        scales_h |= (uint16_t)(code >> 4) << (2 * ib);
    }
    o[0] = (uint8_t)dh;
    o[1] = (uint8_t)(dh >> 8);
    o[2] = (uint8_t)scales_h;
    o[3] = (uint8_t)(scales_h >> 8);
    for (int k = 0; k < QK_K / 64; ++k) o[4 + k] = scales_l[k];
}

// as launch_iq4_ks_quantize, for IQ4_XS (no row scale; `weights`, `terms`, `shifted` and `row_d` unused)
extern "C" int launch_iq4_xs_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                      int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                      float* scales, uint8_t* shifted, float* row_d, uint8_t* out,
                                      cudaStream_t stream) {
    (void)weights;
    (void)terms;
    (void)shifted;
    (void)row_d;
    const int64_t blocks = rows * (cols / BLOCK);
    to_f32<<<grid(rows * cols), THREADS, 0, stream>>>(source, dtype, rows * cols, x);
    iq4_xs_search<<<grid(blocks), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, blocks, cols, scales);
    iq4_xs_super<<<grid(rows * (cols / QK_K)), THREADS, 0, stream>>>(x, rows * (cols / QK_K), scales, out, nullptr);
    return (int)cudaGetLastError();
}

// `rows` rows of `cols` f32 (a multiple of 256) as IQ4_XS into `out`, each `rows_per_importance` rows weighed by the
// next `cols` of `importance`, the decoded values into `decoded`
extern "C" int launch_iq4_xs_encode(const float* x, const float* importance, int64_t rows,
                                    int64_t rows_per_importance, int cols, float* scales, uint8_t* out,
                                    float* decoded, cudaStream_t stream) {
    const int64_t blocks = rows * (cols / BLOCK);
    const int64_t supers = rows * (cols / QK_K);
    iq4_xs_search<<<grid(blocks), THREADS, 0, stream>>>(x, importance, rows_per_importance, blocks, cols, scales);
    iq4_xs_super<<<grid(supers), THREADS, 0, stream>>>(x, supers, scales, out, decoded);
    return (int)cudaGetLastError();
}

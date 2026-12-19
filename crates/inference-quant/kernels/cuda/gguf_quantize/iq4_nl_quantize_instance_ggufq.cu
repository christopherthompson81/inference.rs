// ik_llama.cpp's IQ4_NL quantizer (`quantize_row_iq4_nl_impl` over one 32-value block, as its AVX2 build runs it) on
// the GPU, byte for byte the CPU port in iq_quantize.rs (`quantize_super_block_ik` with one block): a thread per block
// (its weights over its own sigma2, the scale search, the indices against the block's f16 scale).
#include "iq4nl_search.cuh"

#define BLOCK_BYTES (2 + BLOCK / 2)

// block `b`'s bytes into `out`, and its values as they decode into `decoded` when given (GPTQ's error carry)
static __device__ void iq4_nl_encode_block(const Tables& t, const float* x, const float* imatrix,
                                           int64_t rows_per_imatrix, int64_t b, int cols, uint8_t* out,
                                           float* decoded) {
    const int per_row = cols / BLOCK;
    const float* xb = x + b * BLOCK;
    float lanes[LANES];
    for (int k = 0; k < LANES; ++k) lanes[k] = 0.0f;
    for (int j = 0; j < BLOCK; ++j) lanes[j % LANES] = __fmaf_rn(xb[j], xb[j], lanes[j % LANES]);
    const float s2 = __fmul_rn(lanes_sum(lanes), 2.0f / BLOCK);
    float w[BLOCK];
    const float* qw = imatrix ? imatrix + (b / per_row / rows_per_imatrix) * cols + (b % per_row) * BLOCK : nullptr;
    for (int j = 0; j < BLOCK; ++j)
        w[j] = qw ? __fmul_rn(qw[j], __fsqrt_rn(__fmaf_rn(xb[j], xb[j], s2))) : __fmul_rn(xb[j], xb[j]);
    uint8_t lb[BLOCK];
    const float d = iq4nl_block_scale(t, xb, w, lb);
    const float inverse = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
    uint8_t* o = out + b * BLOCK_BYTES;
    const uint16_t dh = to_f16_bits(d);
    o[0] = (uint8_t)dh;
    o[1] = (uint8_t)(dh >> 8);
    const float dq = __half2float(__ushort_as_half(dh));
    for (int j = 0; j < BLOCK / 2; ++j) {
        const int lo = simple_index(t.simple, t.values, __fmul_rn(inverse, xb[j]));
        const int hi = simple_index(t.simple, t.values, __fmul_rn(inverse, xb[j + BLOCK / 2]));
        o[2 + j] = (uint8_t)(lo | (hi << 4));
        if (decoded) {
            decoded[b * BLOCK + j] = __fmul_rn(dq, (float)t.values[lo]);
            decoded[b * BLOCK + j + BLOCK / 2] = __fmul_rn(dq, (float)t.values[hi]);
        }
    }
}

static __global__ void iq4_nl_block(const float* x, const float* imatrix, int64_t rows_per_imatrix, int64_t blocks,
                                    int cols, uint8_t* out, float* decoded) {
    __shared__ Tables t;
    load_tables(&t);
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) return;
    iq4_nl_encode_block(t, x, imatrix, rows_per_imatrix, b, cols, out, decoded);
}

// as launch_iq4_ks_quantize, for IQ4_NL (`cols` a multiple of 32; `weights`, `terms`, `scales`, `shifted` and `row_d`
// unused)
extern "C" int launch_iq4_nl_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                      int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                      float* scales, uint8_t* shifted, float* row_d, uint8_t* out,
                                      cudaStream_t stream) {
    (void)weights;
    (void)terms;
    (void)scales;
    (void)shifted;
    (void)row_d;
    const int64_t blocks = rows * (cols / BLOCK);
    to_f32<<<grid(rows * cols), THREADS, 0, stream>>>(source, dtype, rows * cols, x);
    iq4_nl_block<<<grid(blocks), THREADS, 0, stream>>>(x, imatrix, rows_per_imatrix, blocks, cols, out, nullptr);
    return (int)cudaGetLastError();
}

// `rows` rows of `cols` f32 (a multiple of 32) as IQ4_NL into `out`, each `rows_per_importance` rows weighed by the
// next `cols` of `importance`, the decoded values into `decoded`
extern "C" int launch_iq4_nl_encode(const float* x, const float* importance, int64_t rows,
                                    int64_t rows_per_importance, int cols, uint8_t* out, float* decoded,
                                    cudaStream_t stream) {
    const int64_t blocks = rows * (cols / BLOCK);
    iq4_nl_block<<<grid(blocks), THREADS, 0, stream>>>(x, importance, rows_per_importance, blocks, cols, out,
                                                       decoded);
    return (int)cudaGetLastError();
}

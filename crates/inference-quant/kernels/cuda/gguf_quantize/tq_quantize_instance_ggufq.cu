// GGUF TQ1_0 (54 B / 256) and TQ2_0 (66 B / 256) ternary weight encoders on CUDA.
// Byte-for-byte port of crates/inference-tensor/src/quantized/tq.rs.
#include "iq4k_common.cuh"

#define TQ1_0_BYTES 54
#define TQ2_0_BYTES 66

static __device__ __forceinline__ uint16_t to_trit(float v, float inv_d) {
    const float q = fminf(fmaxf(roundf(__fmul_rn(v, inv_d)), -1.0f), 1.0f);
    return (uint16_t)((int)q + 1);
}

static __global__ void tq1_0_kernel(const float* x, int64_t blocks, uint8_t* out) {
    const int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= blocks) return;
    const float* xs = x + blk * QK_K;
    float amax = 0.0f;
    for (int i = 0; i < QK_K; ++i) amax = fmaxf(amax, fabsf(xs[i]));
    const uint16_t dh = to_f16_bits(amax);
    const float d = __half2float(__ushort_as_half(dh));
    const float inv_d = d > 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;

    uint8_t* o = out + blk * TQ1_0_BYTES;
    int off = 0;
    for (int m = 0; m < 32; ++m) {
        uint16_t q = 0;
        for (int n = 0; n < 5; ++n) q = q * 3 + to_trit(xs[off + m + n * 32], inv_d);
        o[m] = (uint8_t)((q * 256 + 242) / 243);
    }
    off += 160;
    for (int m = 0; m < 16; ++m) {
        uint16_t q = 0;
        for (int n = 0; n < 5; ++n) q = q * 3 + to_trit(xs[off + m + n * 16], inv_d);
        o[32 + m] = (uint8_t)((q * 256 + 242) / 243);
    }
    off += 80;
    for (int j = 0; j < 4; ++j) {
        uint16_t q = 0;
        for (int n = 0; n < 4; ++n) q = q * 3 + to_trit(xs[off + j + n * 4], inv_d);
        o[48 + j] = (uint8_t)((q * 256 + 80) / 81);
    }
    o[52] = (uint8_t)(dh & 0xffu);
    o[53] = (uint8_t)(dh >> 8u);
}

static __global__ void tq2_0_kernel(const float* x, int64_t blocks, uint8_t* out) {
    const int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= blocks) return;
    const float* xs = x + blk * QK_K;
    float amax = 0.0f;
    for (int i = 0; i < QK_K; ++i) amax = fmaxf(amax, fabsf(xs[i]));
    const uint16_t dh = to_f16_bits(amax);
    const float d = __half2float(__ushort_as_half(dh));
    const float inv_d = d > 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;

    uint8_t* o = out + blk * TQ2_0_BYTES;
    for (int j = 0; j < 64; j += 32) {
        const int base = j * 4;
        for (int m = 0; m < 32; ++m) {
            uint8_t b = 0;
            for (int l = 0; l < 4; ++l) b |= (uint8_t)(to_trit(xs[base + l * 32 + m], inv_d) << (l * 2));
            o[j + m] = b;
        }
    }
    o[64] = (uint8_t)(dh & 0xffu);
    o[65] = (uint8_t)(dh >> 8u);
}

extern "C" int launch_tq1_0_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                     int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                     float* scales, uint8_t* shifted, float* row_d, uint8_t* out, cudaStream_t stream) {
    (void)imatrix; (void)rows_per_imatrix; (void)weights; (void)terms; (void)scales; (void)shifted; (void)row_d;
    const int64_t values = rows * cols;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    tq1_0_kernel<<<grid(values / QK_K), THREADS, 0, stream>>>(x, values / QK_K, out);
    return (int)cudaGetLastError();
}

extern "C" int launch_tq2_0_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                     int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                     float* scales, uint8_t* shifted, float* row_d, uint8_t* out, cudaStream_t stream) {
    (void)imatrix; (void)rows_per_imatrix; (void)weights; (void)terms; (void)scales; (void)shifted; (void)row_d;
    const int64_t values = rows * cols;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    tq2_0_kernel<<<grid(values / QK_K), THREADS, 0, stream>>>(x, values / QK_K, out);
    return (int)cudaGetLastError();
}

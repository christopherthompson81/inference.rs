// GGUF TQ1_0 (54 B / 256), PTQ1_0 (28 B / 128) and TQ2_0 (66 B / 256) ternary weight encoders on CUDA.
// Byte-for-byte port of crates/inference-tensor/src/quantized/tq.rs.
#include "iq4k_common.cuh"

#define TQ2_0_BYTES 66
#define QK_PTQ1_0 128

static __device__ __forceinline__ uint16_t to_trit(float v, float inv_d) {
    const float q = fminf(fmaxf(roundf(__fmul_rn(v, inv_d)), -1.0f), 1.0f);
    return (uint16_t)((int)q + 1);
}

static __device__ __forceinline__ float abs_max(const float* xs, int n) {
    float amax = 0.0f;
    for (int i = 0; i < n; ++i) amax = fmaxf(amax, fabsf(xs[i]));
    return amax;
}

// The inverse of the f32 maximum, not of the f16 one the block holds
static __device__ __forceinline__ float inverse(float amax) { return amax > 0.0f ? __fdiv_rn(1.0f, amax) : 0.0f; }

// `run` bytes of `digits` ternary values each, `pow3` 3 to their count
static __device__ __forceinline__ void trit_run(const float* xs, float inv_d, int run, int digits, int pow3, uint8_t* o) {
    for (int m = 0; m < run; ++m) {
        int q = 0;
        for (int n = 0; n < digits; ++n) q = q * 3 + to_trit(xs[m + n * run], inv_d);
        o[m] = (uint8_t)((q * 256 + pow3 - 1) / pow3);
    }
}

// Blocks of 8 * `run` values: `run` bytes of five, half as many again, and an eighth as many of four, then the f16 scale
static __global__ void trits_kernel(const float* x, int64_t blocks, int run, uint8_t* out) {
    const int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= blocks) return;
    const int values = 8 * run, bytes = run + run / 2 + run / 8;
    const float* xs = x + blk * values;
    const float amax = abs_max(xs, values);
    const float inv_d = inverse(amax);
    const uint16_t dh = to_f16_bits(amax);
    uint8_t* o = out + blk * (bytes + 2);
    trit_run(xs, inv_d, run, 5, 243, o);
    trit_run(xs + 5 * run, inv_d, run / 2, 5, 243, o + run);
    trit_run(xs + 5 * run + 5 * run / 2, inv_d, run / 8, 4, 81, o + run + run / 2);
    o[bytes] = (uint8_t)(dh & 0xffu);
    o[bytes + 1] = (uint8_t)(dh >> 8u);
}

static __global__ void tq2_0_kernel(const float* x, int64_t blocks, uint8_t* out) {
    const int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= blocks) return;
    const float* xs = x + blk * QK_K;
    const float amax = abs_max(xs, QK_K);
    const uint16_t dh = to_f16_bits(amax);
    const float inv_d = inverse(amax);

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
    trits_kernel<<<grid(values / QK_K), THREADS, 0, stream>>>(x, values / QK_K, QK_K / 8, out);
    return (int)cudaGetLastError();
}

extern "C" int launch_ptq1_0_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                      int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                      float* scales, uint8_t* shifted, float* row_d, uint8_t* out, cudaStream_t stream) {
    (void)imatrix; (void)rows_per_imatrix; (void)weights; (void)terms; (void)scales; (void)shifted; (void)row_d;
    const int64_t values = rows * cols;
    to_f32<<<grid(values), THREADS, 0, stream>>>(source, dtype, values, x);
    trits_kernel<<<grid(values / QK_PTQ1_0), THREADS, 0, stream>>>(x, values / QK_PTQ1_0, QK_PTQ1_0 / 8, out);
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

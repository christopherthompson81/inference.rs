// The signed block Hadamard rotation of folded weights (src/gguf/hadamard.rs) in one pass: value heads regrouped, signs,
// and the normalized fast Walsh-Hadamard transform of each block in shared memory, in f32 whatever the values' type.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define THREADS 256
#define DTYPE_F32 0
#define DTYPE_F16 1
#define DTYPE_BF16 2

static __device__ __forceinline__ float to_float(float x) { return x; }
static __device__ __forceinline__ float to_float(__half x) { return __half2float(x); }
static __device__ __forceinline__ float to_float(__nv_bfloat16 x) { return __bfloat162float(x); }
static __device__ __forceinline__ void store(float *p, float x) { *p = x; }
static __device__ __forceinline__ void store(__half *p, float x) { *p = __float2half(x); }
static __device__ __forceinline__ void store(__nv_bfloat16 *p, float x) { *p = __float2bfloat16(x); }

struct Rotation {
    int64_t blocks;
    int width;
    int block;
    int block_log2;
    // value heads: `keys` groups of `per_key`, `head` columns each; one of each where the row keeps its order
    int keys;
    int per_key;
    int head;
    bool unfold;
};

// where the plain row holds what the folded row has at `at`
static __device__ __forceinline__ int plain_column(const Rotation &r, int at) {
    if (r.per_key == 1) return at;
    const int head = at / r.head;
    return (head % r.per_key * r.keys + head / r.per_key) * r.head + at % r.head;
}

// 2^LOG2 points a butterfly, `stride` = 2^done apart
template <int LOG2>
static __device__ __forceinline__ void butterflies(float *v, int block, int done) {
    constexpr int POINTS = 1 << LOG2;
    const int stride = 1 << done;
    for (int g = threadIdx.x; g < block >> LOG2; g += THREADS) {
        const int base = ((g >> done) << (done + LOG2)) + (g & (stride - 1));
        float a[POINTS];
#pragma unroll
        for (int p = 0; p < POINTS; p++) a[p] = v[base + p * stride];
#pragma unroll
        for (int bit = 0; bit < LOG2; bit++) {
#pragma unroll
            for (int p = 0; p < POINTS; p++) {
                if (p >> bit & 1) continue;
                const float lo = a[p], hi = a[p | 1 << bit];
                a[p] = lo + hi;
                a[p | 1 << bit] = lo - hi;
            }
        }
#pragma unroll
        for (int p = 0; p < POINTS; p++) v[base + p * stride] = a[p];
    }
}

template <typename T>
static __global__ void hadamard_kernel(const T *__restrict__ x, const float *__restrict__ signs, T *__restrict__ out,
                                       Rotation r) {
    extern __shared__ float v[];
    const int64_t first = (int64_t)blockIdx.x * r.block;
    const int column = (int)(first % r.width);
    const int64_t row = first - column;
    for (int i = threadIdx.x; i < r.block; i += THREADS) {
        const int at = column + i;
        float value = to_float(x[row + (r.unfold ? at : plain_column(r, at))]);
        if (signs && !r.unfold) value *= signs[at];
        v[i] = value;
    }
    for (int done = 0; done < r.block_log2; done += 3) {
        __syncthreads();
        switch (r.block_log2 - done) {
        case 1: butterflies<1>(v, r.block, done); break;
        case 2: butterflies<2>(v, r.block, done); break;
        default: butterflies<3>(v, r.block, done);
        }
    }
    __syncthreads();
    const float scale = rsqrtf((float)r.block);
    for (int i = threadIdx.x; i < r.block; i += THREADS) {
        const int at = column + i;
        float value = v[i] * scale;
        if (signs && r.unfold) value *= signs[at];
        store(out + row + (r.unfold ? plain_column(r, at) : at), value);
    }
}

template <typename T>
static void launch(const void *x, const float *signs, void *out, const Rotation &r, cudaStream_t stream) {
    hadamard_kernel<T><<<(unsigned)r.blocks, THREADS, r.block * sizeof(float), stream>>>((const T *)x, signs, (T *)out,
                                                                                        r);
}

/// `rows` rows of `width` values in `dtype`, in blocks of `block` (a power of two); `signs` (`width` of them) may be null.
extern "C" int launch_hadamard_rotation(const void *x, const float *signs, void *out, int64_t rows, int width, int block,
                                        int keys, int per_key, bool unfold, int dtype, cudaStream_t stream) {
    const Rotation r = {rows * (width / block), width,  block, __builtin_ctz(block), keys, per_key,
                        width / (keys * per_key), unfold};
    switch (dtype) {
    case DTYPE_F32: launch<float>(x, signs, out, r, stream); break;
    case DTYPE_F16: launch<__half>(x, signs, out, r, stream); break;
    case DTYPE_BF16: launch<__nv_bfloat16>(x, signs, out, r, stream); break;
    default: return (int)cudaErrorInvalidValue;
    }
    return (int)cudaGetLastError();
}

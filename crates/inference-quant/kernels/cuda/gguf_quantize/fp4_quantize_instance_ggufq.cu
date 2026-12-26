// MXFP4 (32 values -> 17 bytes) and NVFP4 (64 values -> 36 bytes) block encoders on the GPU,
// byte for byte the CPU ports in iq_quantize.rs (`quantize_mxfp4_block`, `quantize_nvfp4_block`).
#include "iq4k_common.cuh"

#define QK_MXFP4 32
#define BLOCK_MXFP4 17
#define QK_NVFP4 64
#define NVFP4_SCALES 4
#define NVFP4_SUB_BLOCK 16
#define BLOCK_NVFP4 36
#define UE4M3_MAX 448.0f
#define UE4M3_MAX_CODE 0x7Eu
#define E2M1_MAX 6.0f

static __device__ __forceinline__ int8_t kvalue_fp4(int idx) {
    const int8_t tbl[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    return tbl[idx];
}

// Matches `e8m0_to_f32_half` in iq_quantize.rs / raw.rs
static __device__ __forceinline__ float e8m0_to_f32_half_dev(uint8_t x) {
    uint32_t bits;
    if (x < 2) {
        bits = 0x00200000u << x;
    } else {
        bits = (uint32_t)(x - 1) << 23;
    }
    return __uint_as_float(bits);
}

// Matches `ue4m3_to_f32` in iq_quantize.rs / raw.rs (includes the 0.5x factor for doubled E2M1 values)
static __device__ __forceinline__ float ue4m3_to_f32_dev(uint8_t x) {
    const uint32_t code = x & 0x7Fu;
    if (code == 0 || code == 0x7Fu) return 0.0f;
    const int exp = (int)((code >> 3) & 0x0Fu);
    const int man = (int)(code & 0x07u);
    float v;
    if (exp == 0) {
        v = ldexpf((float)man, -9);
    } else {
        v = ldexpf(1.0f + (float)man * 0.125f, exp - 7);
    }
    return __fmul_rn(v, 0.5f);
}

// Matches `f32_to_ue4m3` in iq_quantize.rs
static __device__ __forceinline__ uint8_t f32_to_ue4m3_dev(float x) {
    if (x <= 0.0f || isnan(x)) return 0;
    if (x > UE4M3_MAX) x = UE4M3_MAX;
    const uint32_t bits = __float_as_uint(x);
    const int fp32_exp = (int)((bits >> 23) & 0xFFu) - 127;
    const int fp32_man = (int)((bits >> 20) & 0x7u);
    int ue4m3_exp = fp32_exp + 7;
    if (ue4m3_exp <= 0) {
        int man = (int)__fmaf_rn(x, 512.0f, 0.5f);
        if (man < 0) man = 0;
        if (man > 7) man = 7;
        return (uint8_t)man;
    }
    if (ue4m3_exp >= 15) return UE4M3_MAX_CODE;
    const int round_bit = (int)((bits >> 19) & 1u);
    int ue4m3_man = fp32_man + round_bit;
    if (ue4m3_man > 7) {
        ue4m3_man = 0;
        ue4m3_exp += 1;
        if (ue4m3_exp >= 15) return UE4M3_MAX_CODE;
    }
    return (uint8_t)((ue4m3_exp << 3) | ue4m3_man);
}

static __device__ __forceinline__ uint8_t best_index_mxfp4_dev(float x, float d) {
    uint8_t best_index = 0;
    float best_err = fabsf(__fmul_rn((float)kvalue_fp4(0), d) - x);
    for (int i = 1; i < 16; ++i) {
        float err = fabsf(__fmul_rn((float)kvalue_fp4(i), d) - x);
        if (err < best_err) {
            best_index = (uint8_t)i;
            best_err = err;
        }
    }
    return best_index;
}

// a block's E8M0 scale and its 32 codes in value order
static __device__ __forceinline__ uint8_t mxfp4_codes(const float* x, uint8_t* codes) {
    float amax = 0.0f;
    for (int j = 0; j < QK_MXFP4; ++j) {
        float av = fabsf(x[j]);
        if (amax < av) amax = av;
    }
    const uint8_t e = amax > 0.0f ? (uint8_t)(floorf(log2f(amax)) - 2.0f + 127.0f) : 0;
    const float d = e8m0_to_f32_half_dev(e);
    for (int j = 0; j < QK_MXFP4; ++j) codes[j] = best_index_mxfp4_dev(x[j], d);
    return e;
}

static __global__ void mxfp4_block_kernel(const float* x, int64_t blocks, uint8_t* out, float* decoded) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) return;
    uint8_t* o = out + b * BLOCK_MXFP4;
    uint8_t codes[QK_MXFP4];
    o[0] = mxfp4_codes(x + b * QK_MXFP4, codes);
    for (int j = 0; j < QK_MXFP4 / 2; ++j) o[1 + j] = (uint8_t)(codes[j] | (codes[QK_MXFP4 / 2 + j] << 4));
    if (!decoded) return;
    const float d = e8m0_to_f32_half_dev(o[0]);
    for (int j = 0; j < QK_MXFP4; ++j) decoded[b * QK_MXFP4 + j] = __fmul_rn(d, (float)kvalue_fp4(codes[j]));
}

static __global__ void nvfp4_block_kernel(const float* x, int64_t blocks, uint8_t* out, float* decoded) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) return;
    const float* xb_all = x + b * QK_NVFP4;
    uint8_t* o = out + b * BLOCK_NVFP4;
    for (int s = 0; s < NVFP4_SCALES; ++s) {
        const float* xb = xb_all + s * NVFP4_SUB_BLOCK;
        float amax = 0.0f;
        for (int j = 0; j < NVFP4_SUB_BLOCK; ++j) {
            float av = fabsf(xb[j]);
            if (amax < av) amax = av;
        }
        uint8_t scale = f32_to_ue4m3_dev(__fdiv_rn(amax, E2M1_MAX));
        o[s] = scale;
        float d = ue4m3_to_f32_dev(scale);
        const int half = NVFP4_SUB_BLOCK / 2;
        for (int j = 0; j < half; ++j) {
            uint8_t x0 = best_index_mxfp4_dev(xb[j], d);
            uint8_t x1 = best_index_mxfp4_dev(xb[half + j], d);
            o[NVFP4_SCALES + s * half + j] = (uint8_t)(x0 | (x1 << 4));
            if (decoded) {
                decoded[b * QK_NVFP4 + s * NVFP4_SUB_BLOCK + j] = __fmul_rn(d, (float)kvalue_fp4(x0));
                decoded[b * QK_NVFP4 + s * NVFP4_SUB_BLOCK + half + j] = __fmul_rn(d, (float)kvalue_fp4(x1));
            }
        }
    }
}

extern "C" int launch_mxfp4_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                     int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                     float* scales, uint8_t* shifted, float* row_d, uint8_t* out,
                                     cudaStream_t stream) {
    (void)imatrix; (void)rows_per_imatrix; (void)weights; (void)terms; (void)scales; (void)shifted; (void)row_d;
    const int64_t blocks = rows * (cols / QK_MXFP4);
    to_f32<<<grid(rows * cols), THREADS, 0, stream>>>(source, dtype, rows * cols, x);
    mxfp4_block_kernel<<<grid(blocks), THREADS, 0, stream>>>(x, blocks, out, nullptr);
    return (int)cudaGetLastError();
}

extern "C" int launch_mxfp4_encode(const float* x, int64_t rows, int cols, uint8_t* out, float* decoded,
                                   cudaStream_t stream) {
    const int64_t blocks = rows * (cols / QK_MXFP4);
    mxfp4_block_kernel<<<grid(blocks), THREADS, 0, stream>>>(x, blocks, out, decoded);
    return (int)cudaGetLastError();
}

extern "C" int launch_nvfp4_quantize(const void* source, int dtype, float* x, const float* imatrix,
                                     int64_t rows_per_imatrix, int64_t rows, int cols, float* weights, float* terms,
                                     float* scales, uint8_t* shifted, float* row_d, uint8_t* out,
                                     cudaStream_t stream) {
    (void)imatrix; (void)rows_per_imatrix; (void)weights; (void)terms; (void)scales; (void)shifted; (void)row_d;
    const int64_t blocks = rows * (cols / QK_NVFP4);
    to_f32<<<grid(rows * cols), THREADS, 0, stream>>>(source, dtype, rows * cols, x);
    nvfp4_block_kernel<<<grid(blocks), THREADS, 0, stream>>>(x, blocks, out, nullptr);
    return (int)cudaGetLastError();
}

extern "C" int launch_nvfp4_encode(const float* x, int64_t rows, int cols, uint8_t* out, float* decoded,
                                   cudaStream_t stream) {
    const int64_t blocks = rows * (cols / QK_NVFP4);
    nvfp4_block_kernel<<<grid(blocks), THREADS, 0, stream>>>(x, blocks, out, decoded);
    return (int)cudaGetLastError();
}

// the same codes as `MXFP4Layer` packs them: values 2j and 2j + 1 in a byte, the scales apart
static __global__ void mxfp4_layer_kernel(const float* x, int64_t blocks, uint8_t* packed, uint8_t* scales) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= blocks) return;
    uint8_t codes[QK_MXFP4];
    scales[b] = mxfp4_codes(x + b * QK_MXFP4, codes);
    uint8_t* o = packed + b * (QK_MXFP4 / 2);
    for (int j = 0; j < QK_MXFP4 / 2; ++j) o[j] = (uint8_t)(codes[2 * j] | (codes[2 * j + 1] << 4));
}

extern "C" int launch_mxfp4_layer_quantize(const float* x, int64_t rows, int cols, uint8_t* packed, uint8_t* scales,
                                           cudaStream_t stream) {
    const int64_t blocks = rows * (cols / QK_MXFP4);
    mxfp4_layer_kernel<<<grid(blocks), THREADS, 0, stream>>>(x, blocks, packed, scales);
    return (int)cudaGetLastError();
}

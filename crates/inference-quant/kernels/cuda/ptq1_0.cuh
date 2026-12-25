#pragma once
// PTQ1_0 (ggml type 143) for the matvec and matmul kernels: 128 base-3 digits packed as TQ1_0's are, under one f16 scale.
#include "cuda_fp16.h"
#include <stdint.h>

#define QK_PTQ1_0 128
#define QI_PTQ1_0 (QK_PTQ1_0 / 32)

typedef struct {
    uint8_t qs[24];
    uint8_t qh[2];
    half d;
} block_ptq1_0;
static_assert(sizeof(block_ptq1_0) == 28, "wrong ptq1_0 block size");

// The leading base-3 digit of each byte of `b4` times `p3n`, less 1.
static __device__ __forceinline__ int ptq1_0_values4(const int b4, const int p3n) {
    const int lo = (((b4     ) & 0x00FF00FF) * p3n & 0x00FF00FF) * 3;
    const int hi = (((b4 >> 8) & 0x00FF00FF) * p3n & 0x00FF00FF) * 3;
    return (int) ((__byte_perm(lo, hi, 0x7351) | 0x80808080) - 0x01010101) ^ 0x80808080;
}

// Values 32 * `chunk` and on as eight words of int8. The first 80 are digits 0..4 of bytes 0..15, the next 40 those of
// bytes 16..23, the last 8 digits 0..3 of the two bytes of `qh`.
static __device__ __forceinline__ void ptq1_0_chunk(const block_ptq1_0 * b, const int chunk, int * dst) {
    const int * w = (const int *) b;
    if (chunk < 2) {
        const int p3 = chunk == 0 ? 1 : 9;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dst[j    ] = ptq1_0_values4(w[j], p3);
            dst[j + 4] = ptq1_0_values4(w[j], 3 * p3);
        }
    } else if (chunk == 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dst[j    ] = ptq1_0_values4(w[j], 81);
            dst[j + 4] = ptq1_0_values4(w[4 + j % 2], j < 2 ? 1 : 3);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            dst[j    ] = ptq1_0_values4(w[4 + j], 9);
            dst[j + 2] = ptq1_0_values4(w[4 + j], 27);
            dst[j + 4] = ptq1_0_values4(w[4 + j], 81);
        }
        const int h0 = b->qh[0], h1 = b->qh[1];
        const int h = h0 | (h1 << 8) | ((3 * h0 & 0xff) << 16) | ((3 * h1 & 0xff) << 24);
        dst[6] = ptq1_0_values4(h, 1);
        dst[7] = ptq1_0_values4(h, 9);
    }
}

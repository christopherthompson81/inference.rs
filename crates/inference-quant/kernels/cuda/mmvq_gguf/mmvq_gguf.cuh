// GGUF matvec kernels with Q8_1-quantized activations.
// Adapted from llama.cpp's CUDA mmvq path for the GGUF types used here.
// Instantiated per type by mmvq_instance_<type>.cu, which links into that type's own kernel library.
#pragma once

#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include <stdint.h>
#include "../glu_activation.cuh"

// Constants, types, and helpers shared with the indexed MoE kernels.

#define WARP_SIZE 32
#define CUDA_QUANTIZE_BLOCK_SIZE 256
#define K_QUANTS_PER_ITERATION 2
#define QK_K 256
#define K_SCALE_SIZE 12
#define MMVQ_NWARPS_SINGLE_COL_PLAIN 8
#define MMVQ_ROWS_PER_BLOCK_SINGLE_COL_PLAIN 2
// Rows at most this wide leave most of a single-column block idle (a 320-wide Q8_0 row keeps 40 of its 256 threads
// busy), so one token takes the short-row kernel: one warp a block, each over several rows.
#define MMVQ_SHORT_ROW_MAX_COLS 512
#define MMVQ_ROWS_PER_BLOCK_SHORT_ROWS 4
#define MMVQ_NWARPS_SINGLE_COL_FUSED_GLU 4
#define MMVQ_ROWS_PER_BLOCK_SINGLE_COL_FUSED_GLU 2
#define MMVQ_NWARPS_SINGLE_COL_FUSED_QKV 8
#define MMVQ_ROWS_PER_BLOCK_SINGLE_COL_FUSED_QKV 2
#define MMVQ_FUSED_QKV_PACKED_MIN_ROW_RATIO 2
#define MMVQ_NWARPS_MOE 4
#define MMVQ_ROWS_PER_BLOCK_MOE 2
// the most experts `mmvq_moe_group_pairs` counts (one block, the counts in shared memory)
#define MMVQ_MOE_GROUP_MAX_EXPERTS 1024

// Matches candle's MATRIX_ROW_PADDING.
#define MATRIX_ROW_PADDING 512

typedef uint16_t ggml_fp16_t;

static __device__ __forceinline__ float warp_reduce_sum_f32(float x) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    x += __shfl_xor_sync(0xffffffff, x, mask, WARP_SIZE);
  }
  return x;
}

static __device__ __forceinline__ float warp_reduce_max_f32(float x) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, mask, WARP_SIZE));
  }
  return x;
}

static __device__ __forceinline__ int get_int_from_int8(const int8_t *x8,
                                                        const int &i32) {
  const uint16_t *x16 = (const uint16_t *)(x8 + sizeof(int) * i32);
  int x32 = 0;
  x32 |= x16[0] << 0;
  x32 |= x16[1] << 16;
  return x32;
}

static __device__ __forceinline__ int get_int_from_uint8(const uint8_t *x8,
                                                         const int &i32) {
  const uint16_t *x16 = (const uint16_t *)(x8 + sizeof(int) * i32);
  int x32 = 0;
  x32 |= x16[0] << 0;
  x32 |= x16[1] << 16;
  return x32;
}

static __device__ __forceinline__ int
get_int_from_int8_aligned(const int8_t *x8, const int &i32) {
  return *((const int *)(x8 + sizeof(int) * i32));
}

static __device__ __forceinline__ int
get_int_from_uint8_aligned(const uint8_t *x8, const int &i32) {
  return *((const int *)(x8 + sizeof(int) * i32));
}

#define MIN_CC_DP4A 610

static __device__ __forceinline__ int ggml_cuda_dp4a(const int a, const int b,
                                                     int c) {
#if __CUDA_ARCH__ >= MIN_CC_DP4A
  return __dp4a(a, b, c);
#else
  const int8_t *a8 = (const int8_t *)&a;
  const int8_t *b8 = (const int8_t *)&b;
  return c + a8[0] * b8[0] + a8[1] * b8[1] + a8[2] * b8[2] + a8[3] * b8[3];
#endif
}

// ---------------------------------------------------------------------------
// Block structs for each supported quantization type
// ---------------------------------------------------------------------------

#define QK8_0 32
#define QR8_0 1
#define QI8_0 (QK8_0 / (4 * QR8_0))
typedef struct {
  half d;
  int8_t qs[QK8_0];
} block_q8_0;

#define QK8_1 32
#define QR8_1 1
#define QI8_1 (QK8_1 / (4 * QR8_1))
typedef struct {
  half2 ds;
  int8_t qs[QK8_0];
} block_q8_1;

// ISQ's 8-bit k-quant: one f32 scale over 256 values; the sums serve CPU activations only
#define QI8_K (QK_K / 4)
typedef struct {
  float d;
  int8_t qs[QK_K];
  int16_t bsums[QK_K / 16];
} block_q8_K;

#define QR2_K 4
#define QI2_K (QK_K / (4 * QR2_K))
typedef struct {
  uint8_t scales[QK_K / 16];
  uint8_t qs[QK_K / 4];
  half2 dm;
} block_q2_K;

#define QR3_K 4
#define QI3_K (QK_K / (4 * QR3_K))
typedef struct {
  uint8_t hmask[QK_K / 8];
  uint8_t qs[QK_K / 4];
  uint8_t scales[K_SCALE_SIZE];
  half d;
} block_q3_K;

#define QR4_K 2
#define QI4_K (QK_K / (4 * QR4_K))
typedef struct {
  half2 dm;
  uint8_t scales[3 * QK_K / 64];
  uint8_t qs[QK_K / 2];
} block_q4_K;

#define QR5_K 2
#define QI5_K (QK_K / (4 * QR5_K))
typedef struct {
  half2 dm;
  uint8_t scales[K_SCALE_SIZE];
  uint8_t qh[QK_K / 8];
  uint8_t qs[QK_K / 2];
} block_q5_K;

#define QR6_K 2
#define QI6_K (QK_K / (4 * QR6_K))
typedef struct {
  uint8_t ql[QK_K / 2];
  uint8_t qh[QK_K / 4];
  int8_t scales[QK_K / 16];
  half d;
} block_q6_K;

#define QK4_0 32
#define QR4_0 2
#define QI4_0 (QK4_0 / (4 * QR4_0))
typedef struct {
  half d;
  uint8_t qs[QK4_0 / 2];
} block_q4_0;

#define QK4_1 32
#define QR4_1 2
#define QI4_1 (QK4_1 / (4 * QR4_1))
typedef struct {
  half2 dm;
  uint8_t qs[QK4_1 / 2];
} block_q4_1;

#define QK5_0 32
#define QR5_0 2
#define QI5_0 (QK5_0 / (4 * QR5_0))
typedef struct {
  half d;
  uint8_t qh[4];
  uint8_t qs[QK5_0 / 2];
} block_q5_0;

#define QK5_1 32
#define QR5_1 2
#define QI5_1 (QK5_1 / (4 * QR5_1))
typedef struct {
  half2 dm;
  uint8_t qh[4];
  uint8_t qs[QK5_1 / 2];
} block_q5_1;

// VDR = vec-dot unroll factor per type.
#define VDR_Q4_0_Q8_1_MMVQ 2
#define VDR_Q4_1_Q8_1_MMVQ 2
#define VDR_Q5_0_Q8_1_MMVQ 2
#define VDR_Q5_1_Q8_1_MMVQ 2
#define VDR_Q8_0_Q8_1_MMVQ 2
#define VDR_Q8_1_Q8_1_MMVQ 2
#define VDR_Q8_K_Q8_1_MMVQ 2
#define VDR_Q2_K_Q8_1_MMVQ 1
#define VDR_Q3_K_Q8_1_MMVQ 1
#define VDR_Q4_K_Q8_1_MMVQ 2
#define VDR_Q5_K_Q8_1_MMVQ 2
#define VDR_Q6_K_Q8_1_MMVQ 1

// ---------------------------------------------------------------------------
// vec_dot impl helpers (per-quant-type)
// ---------------------------------------------------------------------------

template <int vdr>
static __device__ __forceinline__ float
vec_dot_q4_0_q8_1_impl(const int *v, const int *u, const float &d4,
                       const half2 &ds8) {
  // offsets and mins take the activations' int8 sums, not the stored half sum (a half steps by 2-4 at thousands)
  int sumi = 0;
  int offset = 0;
#pragma unroll
  for (int i = 0; i < vdr; ++i) {
    const int vi0 = (v[i] >> 0) & 0x0F0F0F0F;
    const int vi1 = (v[i] >> 4) & 0x0F0F0F0F;
    sumi = ggml_cuda_dp4a(vi0, u[2 * i + 0], sumi);
    sumi = ggml_cuda_dp4a(vi1, u[2 * i + 1], sumi);
    offset = ggml_cuda_dp4a(0x08080808, u[2 * i + 0], offset);
    offset = ggml_cuda_dp4a(0x08080808, u[2 * i + 1], offset);
  }
  return d4 * (sumi - offset) * __low2float(ds8);
}

template <int vdr>
static __device__ __forceinline__ float
vec_dot_q4_1_q8_1_impl(const int *v, const int *u, const half2 &dm4,
                       const half2 &ds8) {
  int sumi = 0;
  int sumu = 0;
#pragma unroll
  for (int i = 0; i < vdr; ++i) {
    const int vi0 = (v[i] >> 0) & 0x0F0F0F0F;
    const int vi1 = (v[i] >> 4) & 0x0F0F0F0F;
    sumi = ggml_cuda_dp4a(vi0, u[2 * i + 0], sumi);
    sumi = ggml_cuda_dp4a(vi1, u[2 * i + 1], sumi);
    sumu = ggml_cuda_dp4a(0x01010101, u[2 * i + 0], sumu);
    sumu = ggml_cuda_dp4a(0x01010101, u[2 * i + 1], sumu);
  }
  const float2 dm4f = __half22float2(dm4);
  return __low2float(ds8) * (sumi * dm4f.x + sumu * dm4f.y);
}

template <int vdr>
static __device__ __forceinline__ float
vec_dot_q5_0_q8_1_impl(const int *vl, const int *vh, const int *u,
                       const float &d5, const half2 &ds8) {
  int sumi = 0;
  int offset = 0;
#pragma unroll
  for (int i = 0; i < vdr; ++i) {
    int vi0 = (vl[i] >> 0) & 0x0F0F0F0F;
    vi0 |= (vh[i] << 4) & 0x00000010;
    vi0 |= (vh[i] << 11) & 0x00001000;
    vi0 |= (vh[i] << 18) & 0x00100000;
    vi0 |= (vh[i] << 25) & 0x10000000;
    sumi = ggml_cuda_dp4a(vi0, u[2 * i + 0], sumi);

    int vi1 = (vl[i] >> 4) & 0x0F0F0F0F;
    vi1 |= (vh[i] >> 12) & 0x00000010;
    vi1 |= (vh[i] >> 5) & 0x00001000;
    vi1 |= (vh[i] << 2) & 0x00100000;
    vi1 |= (vh[i] << 9) & 0x10000000;
    sumi = ggml_cuda_dp4a(vi1, u[2 * i + 1], sumi);
    offset = ggml_cuda_dp4a(0x10101010, u[2 * i + 0], offset);
    offset = ggml_cuda_dp4a(0x10101010, u[2 * i + 1], offset);
  }
  return d5 * (sumi - offset) * __low2float(ds8);
}

template <int vdr>
static __device__ __forceinline__ float
vec_dot_q5_1_q8_1_impl(const int *vl, const int *vh, const int *u,
                       const half2 &dm5, const half2 &ds8) {
  int sumi = 0;
  int sumu = 0;
#pragma unroll
  for (int i = 0; i < vdr; ++i) {
    int vi0 = (vl[i] >> 0) & 0x0F0F0F0F;
    vi0 |= (vh[i] << 4) & 0x00000010;
    vi0 |= (vh[i] << 11) & 0x00001000;
    vi0 |= (vh[i] << 18) & 0x00100000;
    vi0 |= (vh[i] << 25) & 0x10000000;
    sumi = ggml_cuda_dp4a(vi0, u[2 * i + 0], sumi);

    int vi1 = (vl[i] >> 4) & 0x0F0F0F0F;
    vi1 |= (vh[i] >> 12) & 0x00000010;
    vi1 |= (vh[i] >> 5) & 0x00001000;
    vi1 |= (vh[i] << 2) & 0x00100000;
    vi1 |= (vh[i] << 9) & 0x10000000;
    sumi = ggml_cuda_dp4a(vi1, u[2 * i + 1], sumi);
    sumu = ggml_cuda_dp4a(0x01010101, u[2 * i + 0], sumu);
    sumu = ggml_cuda_dp4a(0x01010101, u[2 * i + 1], sumu);
  }
  const float2 dm5f = __half22float2(dm5);
  return __low2float(ds8) * (sumi * dm5f.x + sumu * dm5f.y);
}

template <int vdr>
static __device__ __forceinline__ float
vec_dot_q8_0_q8_1_impl(const int *v, const int *u, const half &d8_0,
                       const half &d8_1) {
  int sumi = 0;
#pragma unroll
  for (int i = 0; i < vdr; ++i) {
    sumi = ggml_cuda_dp4a(v[i], u[i], sumi);
  }
  return sumi * __half2float(d8_0) * __half2float(d8_1);
}

static __device__ __forceinline__ float
vec_dot_q2_K_q8_1_impl_mmvq(const int &v, const int *__restrict__ u,
                            const uint8_t *__restrict__ scales,
                            const half2 &dm2, const float *__restrict__ d8) {
  float sumf_d = 0.0f;
  float sumf_m = 0.0f;
#pragma unroll
  for (int i = 0; i < QR2_K; ++i) {
    const int sc = scales[2 * i];
    const int vi = (v >> (2 * i)) & 0x03030303;
    sumf_d += d8[i] * (ggml_cuda_dp4a(vi, u[i], 0) * (sc & 0xF));
    int m = sc >> 4;
    m |= m << 8;
    m |= m << 16;
    sumf_m += d8[i] * ggml_cuda_dp4a(m, u[i], 0);
  }
  const float2 dm2f = __half22float2(dm2);
  return dm2f.x * sumf_d - dm2f.y * sumf_m;
}

static __device__ __forceinline__ float vec_dot_q3_K_q8_1_impl_mmvq(
    const int &vl, const int &vh, const int *__restrict__ u,
    const uint8_t *__restrict__ scales, const int &scale_offset,
    const float &d3, const float *__restrict__ d8) {
  float sumf = 0.0f;
#pragma unroll
  for (int i = 0; i < QR3_K; ++i) {
    const int isc = scale_offset + 2 * i;
    const int isc_low = isc % (QK_K / 32);
    const int sc_shift_low = 4 * (isc / (QK_K / 32));
    const int sc_low = (scales[isc_low] >> sc_shift_low) & 0xF;
    const int isc_high = isc % (QK_K / 64);
    const int sc_shift_high = 2 * (isc / (QK_K / 64));
    const int sc_high = ((scales[(QK_K / 32) + isc_high] >> sc_shift_high) & 3)
                        << 4;
    const int sc = (sc_low | sc_high) - 32;
    const int vil = (vl >> (2 * i)) & 0x03030303;
    const int vih = ((vh >> i) << 2) & 0x04040404;
    const int vi = __vsub4(vil, vih);
    sumf += d8[i] * (ggml_cuda_dp4a(vi, u[i], 0) * sc);
  }
  return d3 * sumf;
}

static __device__ __forceinline__ float vec_dot_q4_K_q8_1_impl_vmmq(
    const int *__restrict__ v, const int *__restrict__ u,
    const uint8_t *__restrict__ sc, const uint8_t *__restrict__ m,
    const half2 &dm4, const float *__restrict__ d8) {
  float sumf_d = 0.0f;
  float sumf_m = 0.0f;
#pragma unroll
  for (int i = 0; i < QR4_K; ++i) {
    const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
    const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
    const int dot1 =
        ggml_cuda_dp4a(v1i, u[2 * i + 1], ggml_cuda_dp4a(v0i, u[2 * i + 0], 0));
    const int dot2 = ggml_cuda_dp4a(
        0x01010101, u[2 * i + 1], ggml_cuda_dp4a(0x01010101, u[2 * i + 0], 0));
    sumf_d += d8[i] * (dot1 * sc[i]);
    sumf_m += d8[i] * (dot2 * m[i]);
  }
  const float2 dm4f = __half22float2(dm4);
  return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

static __device__ __forceinline__ float vec_dot_q5_K_q8_1_impl_vmmq(
    const int *__restrict__ vl, const int *__restrict__ vh,
    const int *__restrict__ u, const uint8_t *__restrict__ sc,
    const uint8_t *__restrict__ m, const half2 &dm5,
    const float *__restrict__ d8) {
  float sumf_d = 0.0f;
  float sumf_m = 0.0f;
#pragma unroll
  for (int i = 0; i < QR5_K; ++i) {
    const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
    const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
    const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
    const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
    const int v0i = vl0i | vh0i;
    const int v1i = vl1i | vh1i;
    const int dot1 =
        ggml_cuda_dp4a(v0i, u[2 * i + 0], ggml_cuda_dp4a(v1i, u[2 * i + 1], 0));
    const int dot2 = ggml_cuda_dp4a(
        0x01010101, u[2 * i + 0], ggml_cuda_dp4a(0x01010101, u[2 * i + 1], 0));
    sumf_d += d8[i] * (dot1 * sc[i]);
    sumf_m += d8[i] * (dot2 * m[i]);
  }
  const float2 dm5f = __half22float2(dm5);
  return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

static __device__ __forceinline__ float
vec_dot_q6_K_q8_1_impl_mmvq(const int &vl, const int &vh,
                            const int *__restrict__ u,
                            const int8_t *__restrict__ scales, const float &d,
                            const float *__restrict__ d8) {
  float sumf = 0.0f;
#pragma unroll
  for (int i = 0; i < QR6_K; ++i) {
    const int sc = scales[4 * i];
    const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
    const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
    const int vi = __vsub4((vil | vih), 0x20202020);
    sumf += d8[i] * (ggml_cuda_dp4a(vi, u[i], 0) * sc);
  }
  return d * sumf;
}

// vec_dot wrappers for each quant type.

typedef float (*vec_dot_q_cuda_t)(const void *__restrict__ vbq,
                                  const block_q8_1 *__restrict__ bq8_1,
                                  const int &kbx, const int &iqs);

static __device__ __forceinline__ float
vec_dot_q4_0_q8_1(const void *__restrict__ vbq,
                  const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                  const int &iqs) {
  const block_q4_0 *bq4_0 = (const block_q4_0 *)vbq + kbx;
  int v[VDR_Q4_0_Q8_1_MMVQ];
  int u[2 * VDR_Q4_0_Q8_1_MMVQ];
#pragma unroll
  for (int i = 0; i < VDR_Q4_0_Q8_1_MMVQ; ++i) {
    v[i] = get_int_from_uint8(bq4_0->qs, iqs + i);
    u[2 * i + 0] = get_int_from_int8_aligned(bq8_1->qs, iqs + i);
    u[2 * i + 1] = get_int_from_int8_aligned(bq8_1->qs, iqs + i + QI4_0);
  }
  return vec_dot_q4_0_q8_1_impl<VDR_Q4_0_Q8_1_MMVQ>(v, u, bq4_0->d, bq8_1->ds);
}

static __device__ __forceinline__ float
vec_dot_q4_1_q8_1(const void *__restrict__ vbq,
                  const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                  const int &iqs) {
  const block_q4_1 *bq4_1 = (const block_q4_1 *)vbq + kbx;
  int v[VDR_Q4_1_Q8_1_MMVQ];
  int u[2 * VDR_Q4_1_Q8_1_MMVQ];
#pragma unroll
  for (int i = 0; i < VDR_Q4_1_Q8_1_MMVQ; ++i) {
    v[i] = get_int_from_uint8_aligned(bq4_1->qs, iqs + i);
    u[2 * i + 0] = get_int_from_int8_aligned(bq8_1->qs, iqs + i);
    u[2 * i + 1] = get_int_from_int8_aligned(bq8_1->qs, iqs + i + QI4_1);
  }
  return vec_dot_q4_1_q8_1_impl<VDR_Q4_1_Q8_1_MMVQ>(v, u, bq4_1->dm, bq8_1->ds);
}

static __device__ __forceinline__ float
vec_dot_q5_0_q8_1(const void *__restrict__ vbq,
                  const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                  const int &iqs) {
  const block_q5_0 *bq5_0 = (const block_q5_0 *)vbq + kbx;
  int vl[VDR_Q5_0_Q8_1_MMVQ];
  int vh[VDR_Q5_0_Q8_1_MMVQ];
  int u[2 * VDR_Q5_0_Q8_1_MMVQ];
#pragma unroll
  for (int i = 0; i < VDR_Q5_0_Q8_1_MMVQ; ++i) {
    vl[i] = get_int_from_uint8(bq5_0->qs, iqs + i);
    vh[i] = get_int_from_uint8(bq5_0->qh, 0) >> (4 * (iqs + i));
    u[2 * i + 0] = get_int_from_int8_aligned(bq8_1->qs, iqs + i);
    u[2 * i + 1] = get_int_from_int8_aligned(bq8_1->qs, iqs + i + QI5_0);
  }
  return vec_dot_q5_0_q8_1_impl<VDR_Q5_0_Q8_1_MMVQ>(vl, vh, u, bq5_0->d,
                                                    bq8_1->ds);
}

static __device__ __forceinline__ float
vec_dot_q5_1_q8_1(const void *__restrict__ vbq,
                  const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                  const int &iqs) {
  const block_q5_1 *bq5_1 = (const block_q5_1 *)vbq + kbx;
  int vl[VDR_Q5_1_Q8_1_MMVQ];
  int vh[VDR_Q5_1_Q8_1_MMVQ];
  int u[2 * VDR_Q5_1_Q8_1_MMVQ];
#pragma unroll
  for (int i = 0; i < VDR_Q5_1_Q8_1_MMVQ; ++i) {
    vl[i] = get_int_from_uint8_aligned(bq5_1->qs, iqs + i);
    vh[i] = get_int_from_uint8_aligned(bq5_1->qh, 0) >> (4 * (iqs + i));
    u[2 * i + 0] = get_int_from_int8_aligned(bq8_1->qs, iqs + i);
    u[2 * i + 1] = get_int_from_int8_aligned(bq8_1->qs, iqs + i + QI5_1);
  }
  return vec_dot_q5_1_q8_1_impl<VDR_Q5_1_Q8_1_MMVQ>(vl, vh, u, bq5_1->dm,
                                                    bq8_1->ds);
}

static __device__ __forceinline__ float
vec_dot_q8_0_q8_1(const void *__restrict__ vbq,
                  const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                  const int &iqs) {
  const block_q8_0 *bq8_0 = (const block_q8_0 *)vbq + kbx;
  int v[VDR_Q8_0_Q8_1_MMVQ];
  int u[VDR_Q8_0_Q8_1_MMVQ];
#pragma unroll
  for (int i = 0; i < VDR_Q8_0_Q8_1_MMVQ; ++i) {
    v[i] = get_int_from_int8(bq8_0->qs, iqs + i);
    u[i] = get_int_from_int8_aligned(bq8_1->qs, iqs + i);
  }
  return vec_dot_q8_0_q8_1_impl<VDR_Q8_0_Q8_1_MMVQ>(v, u, bq8_0->d,
                                                    __low2half(bq8_1->ds));
}

// Q8_1 weights: Q8_0's values, their sum unused
static __device__ __forceinline__ float
vec_dot_q8_1_q8_1(const void *__restrict__ vbq,
                  const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                  const int &iqs) {
  const block_q8_1 *bw = (const block_q8_1 *)vbq + kbx;
  int v[VDR_Q8_1_Q8_1_MMVQ];
  int u[VDR_Q8_1_Q8_1_MMVQ];
#pragma unroll
  for (int i = 0; i < VDR_Q8_1_Q8_1_MMVQ; ++i) {
    v[i] = get_int_from_int8_aligned(bw->qs, iqs + i);
    u[i] = get_int_from_int8_aligned(bq8_1->qs, iqs + i);
  }
  return vec_dot_q8_0_q8_1_impl<VDR_Q8_1_Q8_1_MMVQ>(v, u, __low2half(bw->ds),
                                                    __low2half(bq8_1->ds));
}

static __device__ __forceinline__ float
vec_dot_q8_K_q8_1(const void *__restrict__ vbq,
                  const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                  const int &iqs) {
  const block_q8_K *bq8_K = (const block_q8_K *)vbq + kbx;
  const block_q8_1 *by = bq8_1 + iqs / QI8_1;
  const int iy = iqs % QI8_1;
  int sumi = 0;
#pragma unroll
  for (int i = 0; i < VDR_Q8_K_Q8_1_MMVQ; ++i) {
    sumi = ggml_cuda_dp4a(get_int_from_int8_aligned(bq8_K->qs, iqs + i),
                          get_int_from_int8_aligned(by->qs, iy + i), sumi);
  }
  return sumi * bq8_K->d * __low2float(by->ds);
}

static __device__ __forceinline__ float
vec_dot_q2_K_q8_1(const void *__restrict__ vbq,
                  const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                  const int &iqs) {
  const block_q2_K *bq2_K = (const block_q2_K *)vbq + kbx;
  const int bq8_offset = QR2_K * (iqs / QI8_1);
  const int scale_offset = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1 / 2);
  const uint8_t *scales = bq2_K->scales + scale_offset;
  const int v = get_int_from_uint8_aligned(bq2_K->qs, iqs);
  int u[QR2_K];
  float d8[QR2_K];
#pragma unroll
  for (int i = 0; i < QR2_K; ++i) {
    u[i] = get_int_from_int8_aligned(bq8_1[bq8_offset + i].qs, iqs % QI8_1);
    d8[i] = __low2float(bq8_1[bq8_offset + i].ds);
  }
  return vec_dot_q2_K_q8_1_impl_mmvq(v, u, scales, bq2_K->dm, d8);
}

static __device__ __forceinline__ float
vec_dot_q3_K_q8_1(const void *__restrict__ vbq,
                  const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                  const int &iqs) {
  const block_q3_K *bq3_K = (const block_q3_K *)vbq + kbx;
  const int bq8_offset = QR3_K * (iqs / (QI3_K / 2));
  const int scale_offset = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1 / 2);
  const float d = bq3_K->d;
  const int vl = get_int_from_uint8(bq3_K->qs, iqs);
  const int vh =
      ~get_int_from_uint8(bq3_K->hmask, iqs % (QI3_K / 2)) >> bq8_offset;
  int u[QR3_K];
  float d8[QR3_K];
#pragma unroll
  for (int i = 0; i < QR3_K; ++i) {
    u[i] = get_int_from_int8_aligned(bq8_1[bq8_offset + i].qs, iqs % QI8_1);
    d8[i] = __low2float(bq8_1[bq8_offset + i].ds);
  }
  return vec_dot_q3_K_q8_1_impl_mmvq(vl, vh, u, bq3_K->scales, scale_offset, d,
                                     d8);
}

static __device__ __forceinline__ float
vec_dot_q4_K_q8_1(const void *__restrict__ vbq,
                  const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                  const int &iqs) {
  const block_q4_K *bq4_K = (const block_q4_K *)vbq + kbx;
  int v[2];
  int u[2 * QR4_K];
  float d8[QR4_K];
  const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
  const int *q4 =
      (const int *)(bq4_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
  v[0] = q4[0];
  v[1] = q4[4];
  const uint16_t *scales = (const uint16_t *)bq4_K->scales;
  uint16_t aux[2];
  const int j = bq8_offset / 2;
  if (j < 2) {
    aux[0] = scales[j + 0] & 0x3f3f;
    aux[1] = scales[j + 2] & 0x3f3f;
  } else {
    aux[0] = ((scales[j + 2] >> 0) & 0x0f0f) | ((scales[j - 2] & 0xc0c0) >> 2);
    aux[1] = ((scales[j + 2] >> 4) & 0x0f0f) | ((scales[j - 0] & 0xc0c0) >> 2);
  }
  const uint8_t *sc = (const uint8_t *)aux;
  const uint8_t *m = sc + 2;
  for (int i = 0; i < QR4_K; ++i) {
    const block_q8_1 *bq8i = bq8_1 + bq8_offset + i;
    d8[i] = __low2float(bq8i->ds);
    const int *q8 = (const int *)bq8i->qs + ((iqs / 2) % 4);
    u[2 * i + 0] = q8[0];
    u[2 * i + 1] = q8[4];
  }
  return vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, bq4_K->dm, d8);
}

static __device__ __forceinline__ float
vec_dot_q5_K_q8_1(const void *__restrict__ vbq,
                  const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                  const int &iqs) {
  const block_q5_K *bq5_K = (const block_q5_K *)vbq + kbx;
  int vl[2];
  int vh[2];
  int u[2 * QR5_K];
  float d8[QR5_K];
  const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
  const int *ql =
      (const int *)(bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
  const int *qh = (const int *)(bq5_K->qh + 4 * ((iqs / 2) % 4));
  vl[0] = ql[0];
  vl[1] = ql[4];
  vh[0] = qh[0] >> bq8_offset;
  vh[1] = qh[4] >> bq8_offset;
  const uint16_t *scales = (const uint16_t *)bq5_K->scales;
  uint16_t aux[2];
  const int j = bq8_offset / 2;
  if (j < 2) {
    aux[0] = scales[j + 0] & 0x3f3f;
    aux[1] = scales[j + 2] & 0x3f3f;
  } else {
    aux[0] = ((scales[j + 2] >> 0) & 0x0f0f) | ((scales[j - 2] & 0xc0c0) >> 2);
    aux[1] = ((scales[j + 2] >> 4) & 0x0f0f) | ((scales[j - 0] & 0xc0c0) >> 2);
  }
  const uint8_t *sc = (const uint8_t *)aux;
  const uint8_t *m = sc + 2;
#pragma unroll
  for (int i = 0; i < QR5_K; ++i) {
    const block_q8_1 *bq8i = bq8_1 + bq8_offset + i;
    d8[i] = __low2float(bq8i->ds);
    const int *q8 = (const int *)bq8i->qs + ((iqs / 2) % 4);
    u[2 * i + 0] = q8[0];
    u[2 * i + 1] = q8[4];
  }
  return vec_dot_q5_K_q8_1_impl_vmmq(vl, vh, u, sc, m, bq5_K->dm, d8);
}

static __device__ __forceinline__ float
vec_dot_q6_K_q8_1(const void *__restrict__ vbq,
                  const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                  const int &iqs) {
  const block_q6_K *bq6_K = (const block_q6_K *)vbq + kbx;
  const int bq8_offset =
      2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
  const int scale_offset =
      (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
  const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
  const int vl = get_int_from_uint8(bq6_K->ql, iqs);
  const int vh =
      get_int_from_uint8(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) +
                                        iqs % (QI6_K / 4)) >>
      vh_shift;
  const int8_t *scales = bq6_K->scales + scale_offset;
  int u[QR6_K];
  float d8[QR6_K];
#pragma unroll
  for (int i = 0; i < QR6_K; ++i) {
    u[i] = get_int_from_int8_aligned(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1);
    d8[i] = __low2float(bq8_1[bq8_offset + 2 * i].ds);
  }
  return vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, bq6_K->d, d8);
}

// Core mat-vec-q template.

static constexpr __device__ int mmvq_nwarps_plain_for(int ncols_dst) {
  if (ncols_dst == 1) {
    return MMVQ_NWARPS_SINGLE_COL_PLAIN;
  }
  return (ncols_dst <= 4) ? 4 : 2;
}

static constexpr __device__ int mmvq_rows_per_cuda_block_plain_for(int ncols_dst) {
  return (ncols_dst == 1) ? MMVQ_ROWS_PER_BLOCK_SINGLE_COL_PLAIN : 2;
}

static constexpr __device__ int mmvq_nwarps_fused_glu_for(int ncols_dst) {
  if (ncols_dst == 1) {
    return MMVQ_NWARPS_SINGLE_COL_FUSED_GLU;
  }
  return 2;
}

static constexpr __device__ int mmvq_rows_per_cuda_block_fused_glu_for(int ncols_dst) {
  if (ncols_dst == 1) {
    return MMVQ_ROWS_PER_BLOCK_SINGLE_COL_FUSED_GLU;
  }
  return (ncols_dst <= 4) ? 1 : 2;
}

static constexpr __device__ int mmvq_nwarps_fused_qkv_for(int ncols_dst) {
  if (ncols_dst == 1) {
    return MMVQ_NWARPS_SINGLE_COL_FUSED_QKV;
  }
  return (ncols_dst <= 4) ? 4 : 2;
}

static constexpr __device__ int mmvq_rows_per_cuda_block_fused_qkv_for(int ncols_dst) {
  return (ncols_dst == 1) ? MMVQ_ROWS_PER_BLOCK_SINGLE_COL_FUSED_QKV : 2;
}

template <typename dst_t, int qk, int qi, typename block_q_t, int vdr,
          vec_dot_q_cuda_t vec_dot_q_cuda, int ncols_dst,
          int nwarps = mmvq_nwarps_plain_for(ncols_dst),
          int rows_per_cuda_block = mmvq_rows_per_cuda_block_plain_for(ncols_dst)>
static __device__ void
mmvq_core_impl(const void *__restrict__ vx, const block_q8_1 *__restrict__ y,
               dst_t *__restrict__ dst, const int ncols_x, const int nrows_x,
               const int stride_col_y, const int stride_col_dst, const int residual) {

  const int tid = WARP_SIZE * threadIdx.y + threadIdx.x;
  const int row0 = rows_per_cuda_block * blockIdx.x;
  const int blocks_per_row_x = ncols_x / qk;
  constexpr int blocks_per_iter = vdr * nwarps * WARP_SIZE / qi;

  // Partial sums.
  float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};

  for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x;
       kbx += blocks_per_iter) {
    const int kby = kbx * (qk / QK8_1);
    const int kqs = vdr * (tid % (qi / vdr));

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
      for (int i = 0; i < rows_per_cuda_block; ++i) {
        const int row = row0 + i;
        // the last block's rows past the matrix read nothing
        if (rows_per_cuda_block > 2 && row >= nrows_x) {
          continue;
        }
        const int weight_kbx = row * blocks_per_row_x + kbx;
        tmp[j][i] +=
            vec_dot_q_cuda(vx, &y[j * stride_col_y + kby], weight_kbx, kqs);
        // the activations' residual columns follow theirs
        if (residual) {
          tmp[j][i] += vec_dot_q_cuda(
              vx, &y[(ncols_dst + j) * stride_col_y + kby], weight_kbx, kqs);
        }
      }
    }
  }

  __shared__ float tmp_shared[nwarps - 1 > 0 ? nwarps - 1 : 1][ncols_dst]
                             [rows_per_cuda_block][WARP_SIZE];

  if (threadIdx.y > 0) {
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
      for (int i = 0; i < rows_per_cuda_block; ++i) {
        tmp_shared[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
      }
    }
  }
  __syncthreads();
  if (threadIdx.y > 0) {
    return;
  }

#pragma unroll
  for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
    for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
      for (int l = 0; l < nwarps - 1; ++l) {
        tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
      }
      tmp[j][i] = warp_reduce_sum_f32(tmp[j][i]);
    }
    if (threadIdx.x < rows_per_cuda_block &&
        (rows_per_cuda_block == 1 ||
         uint32_t(row0 + threadIdx.x) < (uint32_t)nrows_x)) {
      dst[j * stride_col_dst + row0 + threadIdx.x] = (dst_t)tmp[j][threadIdx.x];
    }
  }
}

template <typename dst_t, int qk, int qi, typename block_q_t, int vdr,
          vec_dot_q_cuda_t vec_dot_q_cuda, int ncols_dst>
static __device__ void mmvq_core_fused_glu_impl(
    const void *__restrict__ vx_gate, const void *__restrict__ vx_up,
    const block_q8_1 *__restrict__ y, dst_t *__restrict__ dst,
    const int ncols_x, const int nrows_x, const int stride_col_y,
    const int stride_col_dst, const int activation, const int residual) {

  constexpr int nwarps = mmvq_nwarps_fused_glu_for(ncols_dst);
  constexpr int rows_per_cuda_block = mmvq_rows_per_cuda_block_fused_glu_for(ncols_dst);

  const int tid = WARP_SIZE * threadIdx.y + threadIdx.x;
  const int row0 = rows_per_cuda_block * blockIdx.x;
  const int blocks_per_row_x = ncols_x / qk;
  constexpr int blocks_per_iter = vdr * nwarps * WARP_SIZE / qi;

  float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};
  float tmp_up[ncols_dst][rows_per_cuda_block] = {{0.0f}};

  for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x;
       kbx += blocks_per_iter) {
    const int kby = kbx * (qk / QK8_1);
    const int kqs = vdr * (tid % (qi / vdr));

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
      for (int i = 0; i < rows_per_cuda_block; ++i) {
        const int row = row0 + i;
        const int weight_kbx = row * blocks_per_row_x + kbx;
        const block_q8_1 *yj = &y[j * stride_col_y + kby];
        tmp_gate[j][i] += vec_dot_q_cuda(vx_gate, yj, weight_kbx, kqs);
        tmp_up[j][i] += vec_dot_q_cuda(vx_up, yj, weight_kbx, kqs);
        if (residual) {
          const block_q8_1 *yj_lo = yj + ncols_dst * stride_col_y;
          tmp_gate[j][i] += vec_dot_q_cuda(vx_gate, yj_lo, weight_kbx, kqs);
          tmp_up[j][i] += vec_dot_q_cuda(vx_up, yj_lo, weight_kbx, kqs);
        }
      }
    }
  }

  __shared__ float tmp_shared_gate[nwarps - 1 > 0 ? nwarps - 1 : 1][ncols_dst]
                                  [rows_per_cuda_block][WARP_SIZE];
  __shared__ float tmp_shared_up[nwarps - 1 > 0 ? nwarps - 1 : 1][ncols_dst]
                                [rows_per_cuda_block][WARP_SIZE];

  if (threadIdx.y > 0) {
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
      for (int i = 0; i < rows_per_cuda_block; ++i) {
        tmp_shared_gate[threadIdx.y - 1][j][i][threadIdx.x] = tmp_gate[j][i];
        tmp_shared_up[threadIdx.y - 1][j][i][threadIdx.x] = tmp_up[j][i];
      }
    }
  }
  __syncthreads();
  if (threadIdx.y > 0) {
    return;
  }

#pragma unroll
  for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
    for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
      for (int l = 0; l < nwarps - 1; ++l) {
        tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
        tmp_up[j][i] += tmp_shared_up[l][j][i][threadIdx.x];
      }
      tmp_gate[j][i] = warp_reduce_sum_f32(tmp_gate[j][i]);
      tmp_up[j][i] = warp_reduce_sum_f32(tmp_up[j][i]);
    }
    if (threadIdx.x < rows_per_cuda_block &&
        (rows_per_cuda_block == 1 ||
         uint32_t(row0 + threadIdx.x) < (uint32_t)nrows_x)) {
      const dst_t gate_val = (dst_t)tmp_gate[j][threadIdx.x];
      const dst_t up_val = (dst_t)tmp_up[j][threadIdx.x];
      const dst_t activated =
          (dst_t)apply_glu_activation((float)gate_val, activation);
      dst[j * stride_col_dst + row0 + threadIdx.x] = activated * up_val;
    }
  }
}

template <typename dst_t, int qk, int qi, typename block_q_t, int vdr,
          vec_dot_q_cuda_t vec_dot_q_cuda, int ncols_dst>
static __device__ void mmvq_core_fused_qkv_impl(
    const void *__restrict__ vx_q, const void *__restrict__ vx_k,
    const void *__restrict__ vx_v, const block_q8_1 *__restrict__ y,
    dst_t *__restrict__ q_dst, dst_t *__restrict__ k_dst,
    dst_t *__restrict__ v_dst, const int ncols_x, const int nrows_q,
    const int nrows_k, const int nrows_v, const int stride_col_y,
    const int residual) {

  constexpr int nwarps = mmvq_nwarps_fused_qkv_for(ncols_dst);
  constexpr int rows_per_cuda_block = mmvq_rows_per_cuda_block_fused_qkv_for(ncols_dst);

  const void *vx;
  dst_t *dst;
  int nrows_x;
  int row_block;
  if (gridDim.y == 1) {
    const int q_blocks = (nrows_q + rows_per_cuda_block - 1) / rows_per_cuda_block;
    const int k_blocks = (nrows_k + rows_per_cuda_block - 1) / rows_per_cuda_block;
    const int block = blockIdx.x;
    if (block < q_blocks) {
      row_block = block;
      vx = vx_q;
      dst = q_dst;
      nrows_x = nrows_q;
    } else if (block < q_blocks + k_blocks) {
      row_block = block - q_blocks;
      vx = vx_k;
      dst = k_dst;
      nrows_x = nrows_k;
    } else {
      row_block = block - q_blocks - k_blocks;
      vx = vx_v;
      dst = v_dst;
      nrows_x = nrows_v;
    }
  } else {
    row_block = blockIdx.x;
    if (blockIdx.y == 0) {
      vx = vx_q;
      dst = q_dst;
      nrows_x = nrows_q;
    } else if (blockIdx.y == 1) {
      vx = vx_k;
      dst = k_dst;
      nrows_x = nrows_k;
    } else {
      vx = vx_v;
      dst = v_dst;
      nrows_x = nrows_v;
    }
  }

  const int tid = WARP_SIZE * threadIdx.y + threadIdx.x;
  const int row0 = rows_per_cuda_block * row_block;
  if (row0 >= nrows_x) {
    return;
  }

  const int blocks_per_row_x = ncols_x / qk;
  constexpr int blocks_per_iter = vdr * nwarps * WARP_SIZE / qi;

  float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};

  for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x;
       kbx += blocks_per_iter) {
    const int kby = kbx * (qk / QK8_1);
    const int kqs = vdr * (tid % (qi / vdr));

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
      for (int i = 0; i < rows_per_cuda_block; ++i) {
        const int row = row0 + i;
        if (row >= nrows_x) {
          continue;
        }
        const int weight_kbx = row * blocks_per_row_x + kbx;
        tmp[j][i] +=
            vec_dot_q_cuda(vx, &y[j * stride_col_y + kby], weight_kbx, kqs);
        // the activations' residual columns follow theirs
        if (residual) {
          tmp[j][i] += vec_dot_q_cuda(
              vx, &y[(ncols_dst + j) * stride_col_y + kby], weight_kbx, kqs);
        }
      }
    }
  }

  __shared__ float tmp_shared[nwarps - 1 > 0 ? nwarps - 1 : 1][ncols_dst]
                             [rows_per_cuda_block][WARP_SIZE];

  if (threadIdx.y > 0) {
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
      for (int i = 0; i < rows_per_cuda_block; ++i) {
        tmp_shared[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
      }
    }
  }
  __syncthreads();
  if (threadIdx.y > 0) {
    return;
  }

#pragma unroll
  for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
    for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
      for (int l = 0; l < nwarps - 1; ++l) {
        tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
      }
      tmp[j][i] = warp_reduce_sum_f32(tmp[j][i]);
    }
    if (threadIdx.x < rows_per_cuda_block &&
        (rows_per_cuda_block == 1 ||
         uint32_t(row0 + threadIdx.x) < (uint32_t)nrows_x)) {
      dst[j * nrows_x + row0 + threadIdx.x] = (dst_t)tmp[j][threadIdx.x];
    }
  }
}

// MoE decode: a block is a routed pair's rows, reading expert ids[pair] (expert_stride bytes each) and row pair / y_div.
// With `pairs_fast` the pairs are the grid's fast dimension, so the pairs sharing an expert read its rows together
// (from L2 after the first) instead of a pass over the expert apart
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda, bool glu, bool pairs_fast>
static __device__ void mmvq_moe_impl(const void *__restrict__ vx_gate, const void *__restrict__ vx_up,
                                     const int64_t expert_stride, const block_q8_1 *__restrict__ y,
                                     const uint32_t *__restrict__ ids, const float *__restrict__ scales,
                                     const float *__restrict__ scales_up, const int row_scales, float *__restrict__ dst, const int ncols_x,
                                     const int nrows_x, const int stride_col_y, const int y_div,
                                     const int activation, const float gate_cap, const float up_cap) {
  constexpr int nwarps = MMVQ_NWARPS_MOE;
  constexpr int rows_per_cuda_block = MMVQ_ROWS_PER_BLOCK_MOE;
  constexpr int nsums = glu ? 2 : 1;

  const int pair = pairs_fast ? blockIdx.x : blockIdx.y;
  const int64_t expert_offset = (int64_t)ids[pair] * expert_stride;
  const void *vx[nsums];
  vx[0] = (const char *)vx_gate + expert_offset;
  if constexpr (glu) {
    vx[1] = (const char *)vx_up + expert_offset;
  }
  y += (int64_t)(pair / y_div) * stride_col_y;
  dst += (int64_t)pair * nrows_x;

  const int tid = WARP_SIZE * threadIdx.y + threadIdx.x;
  const int row0 = rows_per_cuda_block * (pairs_fast ? blockIdx.y : blockIdx.x);
  const int blocks_per_row_x = ncols_x / qk;
  constexpr int blocks_per_iter = vdr * nwarps * WARP_SIZE / qi;

  float tmp[nsums][rows_per_cuda_block] = {{0.0f}};

  for (int kbx = tid / (qi / vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
    const int kby = kbx * (qk / QK8_1);
    const int kqs = vdr * (tid % (qi / vdr));
#pragma unroll
    for (int i = 0; i < rows_per_cuda_block; ++i) {
      if (row0 + i < nrows_x) {
#pragma unroll
        for (int s = 0; s < nsums; ++s) {
          tmp[s][i] += vec_dot_q_cuda(vx[s], &y[kby], (row0 + i) * blocks_per_row_x + kbx, kqs);
        }
      }
    }
  }

  __shared__ float tmp_shared[nwarps - 1 > 0 ? nwarps - 1 : 1][nsums][rows_per_cuda_block][WARP_SIZE];
  if (threadIdx.y > 0) {
#pragma unroll
    for (int s = 0; s < nsums; ++s) {
#pragma unroll
      for (int i = 0; i < rows_per_cuda_block; ++i) {
        tmp_shared[threadIdx.y - 1][s][i][threadIdx.x] = tmp[s][i];
      }
    }
  }
  __syncthreads();
  if (threadIdx.y > 0) {
    return;
  }

#pragma unroll
  for (int s = 0; s < nsums; ++s) {
#pragma unroll
    for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
      for (int l = 0; l < nwarps - 1; ++l) {
        tmp[s][i] += tmp_shared[l][s][i][threadIdx.x];
      }
      tmp[s][i] = warp_reduce_sum_f32(tmp[s][i]);
    }
  }
  if (threadIdx.x < rows_per_cuda_block && row0 + threadIdx.x < nrows_x) {
    // each expert's own scale or its rows' (an NVFP4 stack's second level), before the activation
    float out = tmp[0][threadIdx.x] * expert_scale(scales, ids[pair], row0 + threadIdx.x, nrows_x, row_scales);
    if constexpr (glu) {
      const float up = tmp[nsums - 1][threadIdx.x] * expert_scale(scales_up, ids[pair], row0 + threadIdx.x, nrows_x, row_scales);
      out = apply_glu(out, up, activation, gate_cap, up_cap);
    }
    dst[row0 + threadIdx.x] = out;
  }
}

// IQ1 / IQ2 / IQ3: grid codebooks with packed signs, from ggml-cuda's vecdotq.cuh and ggml-common.h.
#include "../gguf_iq_tables.cuh"
#define QR2_XXS 4
#define QI2_XXS (QK_K / (4 * QR2_XXS))
#define QR2_XS 4
#define QI2_XS (QK_K / (4 * QR2_XS))
#define QR2_S 4
#define QI2_S (QK_K / (4 * QR2_S))
#define QR3_XXS 4
#define QI3_XXS (QK_K / (4 * QR3_XXS))
#define QR3_S 4
#define QI3_S (QK_K / (4 * QR3_S))
#define QR1_S 8
#define QI1_S (QK_K / (4 * QR1_S))
#define QR1_M 8
#define QI1_M (QK_K / (4 * QR1_M))
#define IQ3S_N_SCALE (QK_K / 64)
#define IQ1S_DELTA 0.125f
#define IQ1M_DELTA 0.125f
typedef struct { half d; uint16_t qs[QK_K/8]; } block_iq2_xxs;
typedef struct { half d; uint16_t qs[QK_K/8]; uint8_t scales[QK_K/32]; } block_iq2_xs;
typedef struct { half d; uint8_t qs[QK_K/4]; uint8_t qh[QK_K/32]; uint8_t scales[QK_K/32]; } block_iq2_s;
typedef struct { half d; uint8_t qs[3*QK_K/8]; } block_iq3_xxs;
typedef struct { half d; uint8_t qs[QK_K/4]; uint8_t qh[QK_K/32]; uint8_t signs[QK_K/8]; uint8_t scales[IQ3S_N_SCALE]; } block_iq3_s;
typedef struct { half d; uint8_t qs[QK_K/8]; uint16_t qh[QK_K/32]; } block_iq1_s;
typedef struct { uint8_t qs[QK_K/8]; uint8_t qh[QK_K/16]; uint8_t scales[QK_K/32]; } block_iq1_m;
typedef union {
  half f16;
  uint16_t u16;
} iq1m_scale_t;

static __device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t v) {
    // the 8th sign is the parity of the other 7, restored with an xor
    const uint32_t p = __popc(v) & 1;
    const uint32_t s = v ^ p << 7;
    // broadcast over uint to allow for 0x08040201 / 0x80402010 as selectors
    return s * 0x01010101;
}

// IQ4_NL / IQ4_XS: 4-bit indices into a nonlinear 16-value codebook, from ggml-cuda's vecdotq.cuh.
#define QK4_NL 32
#define QR4_NL 2
#define QI4_NL (QK4_NL / (4 * QR4_NL))
typedef struct {
  half d;
  uint8_t qs[QK4_NL / 2];
} block_iq4_nl;

#define QR4_XS 2
#define QI4_XS (QK_K / (4 * QR4_XS))
typedef struct {
  half d;
  uint16_t scales_h;
  uint8_t scales_l[QK_K / 64];
  uint8_t qs[QK_K / 2];
} block_iq4_xs;

static const __device__ int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// NVFP4: 64 E2M1 values with a UE4M3 scale per 16, from ggml-cuda's vecdotq.cuh and convert.cu
#define QK_NVFP4 64
#define QK_NVFP4_SUB 16
#define QR_NVFP4 2
#define QI_NVFP4 (QK_NVFP4 / (4 * QR_NVFP4))
typedef struct {
  uint8_t d[QK_NVFP4 / QK_NVFP4_SUB];
  uint8_t qs[QK_NVFP4 / 2];
} block_nvfp4;

// ggml-common.h's kvalues_fp4: E2M1 doubled, which ggml_cuda_ue4m3_to_fp32 halves back
static const __device__ int8_t kvalues_fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

#include "../ue4m3.cuh"

static __device__ __forceinline__ int get_int_b2(const void *x, const int &i32) {
  const uint16_t *x16 = (const uint16_t *)x;
  int x32 = x16[2 * i32 + 0] << 0;
  x32 |= x16[2 * i32 + 1] << 16;
  return x32;
}

static __device__ __forceinline__ int get_int_b4(const void *x, const int &i32) {
  return ((const int *)x)[i32];
}

// The bytes of `table` at the eight 4-bit indices in q4: even indices in .x, odd in .y.
static __device__ __forceinline__ int2 get_int_from_table_16(const int &q4,
                                                             const int8_t *table) {
  const uint32_t *table32 = (const uint32_t *)table;
  uint32_t tmp[2];
  const uint32_t low_high_selection_indices =
      (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
  for (uint32_t i = 0; i < 2; ++i) {
    const uint32_t shift = 16 * i;
    const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
    const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
    tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
  }
  return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420),
                   __byte_perm(tmp[0], tmp[1], 0x7531));
}

#define VDR_IQ4_NL_Q8_1_MMVQ 2

static __device__ __forceinline__ float
vec_dot_iq4_nl_q8_1(const void *__restrict__ vbq,
                    const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                    const int &iqs) {
  const block_iq4_nl *bq4 = (const block_iq4_nl *)vbq + kbx;
  const int *q8 = (const int *)bq8_1->qs + iqs;
  int sumi = 0;
#pragma unroll
  for (int l = 0; l < VDR_IQ4_NL_Q8_1_MMVQ; ++l) {
    const int aux_q4 = get_int_b2(bq4->qs, iqs + l);
    const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
    sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
    sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
  }
  const float d = __half2float(bq4->d) * __low2float(bq8_1->ds);
  return d * sumi;
}

#define VDR_NVFP4_Q8_1_MMVQ 4

// two 16-value sub-blocks a call, each against its half of a q8_1 block
static __device__ __forceinline__ float
vec_dot_nvfp4_q8_1(const void *__restrict__ vbq,
                   const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                   const int &iqs) {
  const block_nvfp4 *bq4 = (const block_nvfp4 *)vbq + kbx;
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < VDR_NVFP4_Q8_1_MMVQ / 2; i++) {
    const int iqs0 = iqs + 2 * i;
    const int iqs1 = iqs0 + 1;
    const int is = iqs0 >> 1;
    const int2 v0 = get_int_from_table_16(get_int_b4(bq4->qs, iqs0), kvalues_fp4);
    const int2 v1 = get_int_from_table_16(get_int_b4(bq4->qs, iqs1), kvalues_fp4);
    const block_q8_1 *bq8 = bq8_1 + (is >> 1);
    const int i8 = (is & 1) << 2;
    int sumi = ggml_cuda_dp4a(v0.x, get_int_b4(bq8->qs, i8 + 0), 0);
    sumi = ggml_cuda_dp4a(v0.y, get_int_b4(bq8->qs, i8 + 2), sumi);
    sumi = ggml_cuda_dp4a(v1.x, get_int_b4(bq8->qs, i8 + 1), sumi);
    sumi = ggml_cuda_dp4a(v1.y, get_int_b4(bq8->qs, i8 + 3), sumi);
    sum += ggml_cuda_ue4m3_to_fp32(bq4->d[is]) * __low2float(bq8->ds) * float(sumi);
  }
  return sum;
}

// MXFP4: 32 E2M1 values with an E8M0 scale, from ggml-cuda's vecdotq.cuh and convert.cu
#define QK_MXFP4 32
#define QR_MXFP4 2
#define QI_MXFP4 (QK_MXFP4 / (4 * QR_MXFP4))
typedef struct {
  uint8_t e;
  uint8_t qs[QK_MXFP4 / 2];
} block_mxfp4;

// the 17-byte block leaves its nibbles unaligned
static __device__ __forceinline__ int get_int_b1(const void *x, const int &i32) {
  const uint8_t *x8 = (const uint8_t *)x;
  int x32 = x8[4 * i32 + 0] << 0;
  x32 |= x8[4 * i32 + 1] << 8;
  x32 |= x8[4 * i32 + 2] << 16;
  x32 |= x8[4 * i32 + 3] << 24;
  return x32;
}

// 2^(e - 127); e == 0 is 2^-127, a subnormal
static __device__ __forceinline__ float ggml_cuda_e8m0_to_fp32(uint8_t x) {
  const uint32_t bits = x == 0 ? 0x00400000u : (uint32_t)x << 23;
  return __uint_as_float(bits);
}

#define VDR_MXFP4_Q8_1_MMVQ 2

static __device__ __forceinline__ float
vec_dot_mxfp4_q8_1(const void *__restrict__ vbq,
                   const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                   const int &iqs) {
  const block_mxfp4 *bq4 = (const block_mxfp4 *)vbq + kbx;
  const int *q8 = (const int *)bq8_1->qs + iqs;
  int sumi = 0;
#pragma unroll
  for (int l = 0; l < VDR_MXFP4_Q8_1_MMVQ; ++l) {
    const int aux_q4 = get_int_b1(bq4->qs, iqs + l);
    const int2 v = get_int_from_table_16(aux_q4, kvalues_fp4);
    sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
    sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
  }
  // kvalues_fp4 holds E2M1 doubled
  const float d = ggml_cuda_e8m0_to_fp32(bq4->e) * 0.5f * __low2float(bq8_1->ds);
  return d * sumi;
}

// TQ1_0 (256 trits, five to a byte) and TQ2_0 (256 two-bit trits) under one f16 scale, from ggml-cuda's vecdotq.cuh
#define QI_TQ1_0 (QK_K / 32)
#define QI_TQ2_0 (QK_K / 32)
typedef struct {
  uint8_t qs[48];
  uint8_t qh[4];
  half d;
} block_tq1_0;
typedef struct {
  uint8_t qs[QK_K / 4];
  half d;
} block_tq2_0;

#define VDR_TQ1_0_Q8_1_MMVQ 1
#define VDR_TQ2_0_Q8_1_MMVQ 1

static __device__ __forceinline__ int ggml_cuda_tq1_0_pack_digits4(const int dlo, const int dhi) {
    return __byte_perm(dlo, dhi, 0x7351);
}

// Extract four TQ1_0 base-3 digits (0..2) as packed bytes.
static __device__ __forceinline__ int ggml_cuda_tq1_0_digits4(const int b4, const int p3n) {
    const int wlo = ((b4     ) & 0x00FF00FF) * p3n;
    const int whi = ((b4 >> 8) & 0x00FF00FF) * p3n;

    const int dlo = (wlo & 0x00FF00FF) * 3;
    const int dhi = (whi & 0x00FF00FF) * 3;

    return ggml_cuda_tq1_0_pack_digits4(dlo, dhi);
}

static __device__ __forceinline__ int ggml_cuda_tq2_0_unpack4(const uint32_t q, const int shift) {
    return __vsub4((q >> shift) & 0x03030303, 0x01010101);
}

// Load 4 bytes from a 2-byte-aligned TQ block via 4-byte-aligned reads.
static __device__ __forceinline__ int ggml_cuda_tq_load_u32(const uint32_t * p, const int idx, const int odd) {
    return (int) __funnelshift_r(p[idx], odd ? p[idx + 1] : 0u, 16 * odd);
}

static __device__ __forceinline__ float vec_dot_tq1_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_tq1_0 * bq = (const block_tq1_0 *) vbq + kbx;
    const int odd = ((uintptr_t) bq->qs >> 1) & 1;
    const uint32_t * p = (const uint32_t *)((const char *) bq->qs - 2 * odd);

    const int w_04 = ggml_cuda_tq_load_u32(p, iqs, odd);
    const int w_56 = ggml_cuda_tq_load_u32(p, 8 + (iqs & 3), odd);
    const int w_7  = (iqs < 4) ? w_56 : ggml_cuda_tq_load_u32(p, 12, odd);

    int v_lo = w_04 & 0x00FF00FF;
    int v_hi = (w_04 >> 8) & 0x00FF00FF;

    float sumf = 0.0f;

#pragma unroll
    for (int k = 0; k < 5; ++k) {
        const int u = get_int_b4(bq8_1[k].qs, iqs);
        const float d8 = __low2float(bq8_1[k].ds);

        const int dlo = v_lo * 3;
        const int dhi = v_hi * 3;
        if (k < 4) {
            v_lo = dlo & 0x00FF00FF;
            v_hi = dhi & 0x00FF00FF;
        }
        const int s4 = __vsub4(ggml_cuda_tq1_0_pack_digits4(dlo, dhi), 0x01010101);
        const int sumi = ggml_cuda_dp4a(s4, u, 0);
        sumf += d8 * sumi;
    }

    {
        const int p3_5 = (iqs < 4) ? 1 : 3;
        const int u5 = get_int_b4(bq8_1[5].qs, iqs);
        const float d8 = __low2float(bq8_1[5].ds);

        const int wlo5 = (w_56 & 0x00FF00FF) * p3_5;
        const int whi5 = ((w_56 >> 8) & 0x00FF00FF) * p3_5;
        const int dlo5 = (wlo5 & 0x00FF00FF) * 3;
        const int dhi5 = (whi5 & 0x00FF00FF) * 3;
        v_lo = dlo5 & 0x00FF00FF;
        v_hi = dhi5 & 0x00FF00FF;

        const int s4 = __vsub4(ggml_cuda_tq1_0_pack_digits4(dlo5, dhi5), 0x01010101);
        const int sumi = ggml_cuda_dp4a(s4, u5, 0);
        sumf += d8 * sumi;
    }

    {
        const int u6 = get_int_b4(bq8_1[6].qs, iqs);
        const float d8 = __low2float(bq8_1[6].ds);

        const int v_lo6 = v_lo * 3;
        const int v_hi6 = v_hi * 3;
        const int dlo6 = (v_lo6 & 0x00FF00FF) * 3;
        const int dhi6 = (v_hi6 & 0x00FF00FF) * 3;

        const int s4 = __vsub4(ggml_cuda_tq1_0_pack_digits4(dlo6, dhi6), 0x01010101);
        const int sumi = ggml_cuda_dp4a(s4, u6, 0);
        sumf += d8 * sumi;
    }

    {
        static constexpr int p3_7_table[8] = {81, 81, 81, 81, 1, 3, 9, 27};
        const int u7 = get_int_b4(bq8_1[7].qs, iqs);
        const float d8 = __low2float(bq8_1[7].ds);

        const int s4 = __vsub4(ggml_cuda_tq1_0_digits4(w_7, p3_7_table[iqs]), 0x01010101);
        const int sumi = ggml_cuda_dp4a(s4, u7, 0);
        sumf += d8 * sumi;
    }

    return (float) bq->d * sumf;
}

static __device__ __forceinline__ float vec_dot_tq2_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const int c    = iqs >> 2;
    const int lane = iqs & 3;
    const int j    = 2 * iqs;
    const block_q8_1 * bq8_half = bq8_1 + 4 * c;

    const block_tq2_0 * bq = (const block_tq2_0 *) vbq + kbx;
    const int odd = ((uintptr_t) bq->qs >> 1) & 1;
    const uint32_t * p = (const uint32_t *)((const char *) bq->qs - 2 * odd);

    const uint32_t p0 = p[j + 0];
    const uint32_t p1 = p[j + 1];
    const uint32_t p2 = odd ? p[j + 2] : 0u;

    const int my_w0 = (int) __funnelshift_r(p0, p1, 16 * odd);
    const int my_w1 = (int) __funnelshift_r(p1, p2, 16 * odd);

    float sumf = 0.0f;

#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int u0 = get_int_b4(bq8_half[l].qs, 2 * lane + 0);
        const int u1 = get_int_b4(bq8_half[l].qs, 2 * lane + 1);
        const float d8 = __low2float(bq8_half[l].ds);

        const int d4_a = ggml_cuda_tq2_0_unpack4(my_w0, 2 * l);
        const int d4_b = ggml_cuda_tq2_0_unpack4(my_w1, 2 * l);
        int sumi = ggml_cuda_dp4a(d4_a, u0, 0);
        sumi     = ggml_cuda_dp4a(d4_b, u1, sumi);
        sumf    += d8 * sumi;
    }

    return (float) bq->d * sumf;
}

// Q1_0 (128 signs) and Q2_0 (64 codes of -1 to 2) under one f16 scale, from ggml-cuda's vecdotq.cuh and convert.cu
#define QK1_0 128
#define QI1_0 (QK1_0 / 32)
#define QK2_0 64
#define QI2_0 (QK2_0 / 32)
typedef struct {
  half d;
  uint8_t qs[QK1_0 / 8];
} block_q1_0;
typedef struct {
  half d;
  uint8_t qs[QK2_0 / 4];
} block_q2_0;

#define VDR_Q1_0_Q8_1_MMVQ 1
#define VDR_Q2_0_Q8_1_MMVQ 1

static __device__ __forceinline__ float vec_dot_q1_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q1_0 * bq1_0 = (const block_q1_0 *) vbq + kbx;

    // Q1_0: 128 elements with ONE scale
    // Q8_1: 32 elements per block with individual scales
    // iqs selects which of the 4 chunks of 32 elements to process (0-3)

    const float     d1 = bq1_0->d;
    const int16_t * qs = (const int16_t *) bq1_0->qs + iqs * 2;

    // Process only the chunk specified by iqs
    const block_q8_1 * bq8_1_chunk = bq8_1 + iqs;

    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int q  = qs[j];

        const int u0 = get_int_b4(bq8_1_chunk->qs, j*4+0);
        const int u1 = get_int_b4(bq8_1_chunk->qs, j*4+1);
        const int u2 = get_int_b4(bq8_1_chunk->qs, j*4+2);
        const int u3 = get_int_b4(bq8_1_chunk->qs, j*4+3);

        // unpack crumbs into nibble indices
        const int n0 = __byte_perm(0x11100100, 0x11100100, q >> 0); // [0, 1, 4, 5] [ 8,  9, 12, 13]
        const int n1 = __byte_perm(0x11100100, 0x11100100, q >> 2); // [2, 3, 6, 7] [10, 11, 14, 15]
        // unpack nibbles into byte values
        const int s0 = __byte_perm(0x01FF, 0x01FF, n0 >>  0);
        const int s1 = __byte_perm(0x01FF, 0x01FF, n1 >>  0);
        const int s2 = __byte_perm(0x01FF, 0x01FF, n0 >> 16);
        const int s3 = __byte_perm(0x01FF, 0x01FF, n1 >> 16);
        // unshuffle values
        const int v0 = __byte_perm(s0, s1, 0x5410);
        const int v1 = __byte_perm(s0, s1, 0x7632);
        const int v2 = __byte_perm(s2, s3, 0x5410);
        const int v3 = __byte_perm(s2, s3, 0x7632);

        sumi = ggml_cuda_dp4a(v0, u0, sumi);
        sumi = ggml_cuda_dp4a(v1, u1, sumi);
        sumi = ggml_cuda_dp4a(v2, u2, sumi);
        sumi = ggml_cuda_dp4a(v3, u3, sumi);
    }

    // Apply Q1_0's single scale and this chunk's Q8_1 scale
    const float d8 = __low2float(bq8_1_chunk->ds);
    return d1 * d8 * sumi;
}

#include "../ptq1_0.cuh"
#define VDR_PTQ1_0_Q8_1_MMVQ 1

static __device__ __forceinline__ float vec_dot_ptq1_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    const block_ptq1_0 * bq = (const block_ptq1_0 *) vbq + kbx;
    const block_q8_1 * chunk = bq8_1 + iqs;
    int w[8];
    ptq1_0_chunk(bq, iqs, w);
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sumi = ggml_cuda_dp4a(w[j], get_int_b4(chunk->qs, j), sumi);
    }
    return (float) bq->d * __low2float(chunk->ds) * sumi;
}

static __device__ __forceinline__ float vec_dot_q2_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_q2_0 * bq2_0 = (const block_q2_0 *) vbq + kbx;

    // Q2_0 (group 64): 64 elements with ONE scale, 2 bits per element (4 elements per byte)
    // Q8_1: 32 elements per block with individual scales
    // iqs selects which of the 2 chunks of 32 elements to process (0-1)

    const float     d2 = bq2_0->d;
    const int16_t * qs = (const int16_t *) bq2_0->qs + iqs * 4;

    // Process only the chunk specified by iqs
    const block_q8_1 * bq8_1_chunk = bq8_1 + iqs;

    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q  = qs[j];
        const int u  = get_int_b4(bq8_1_chunk->qs, j*2+0);
        const int v  = get_int_b4(bq8_1_chunk->qs, j*2+1);

        // unpack even and odd crumbs into byte values
        const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
        const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
        // unshuffle values
        const int qx = __byte_perm(qe, qo, 0x5140);
        const int qy = __byte_perm(qe, qo, 0x7362);

        sumi = ggml_cuda_dp4a(u, qx, sumi);
        sumi = ggml_cuda_dp4a(v, qy, sumi);
    }

    // Apply Q2_0's single scale and this chunk's Q8_1 scale
    const float d8 = __low2float(bq8_1_chunk->ds);
    return d2 * d8 * sumi;
}

#define VDR_IQ4_XS_Q8_1_MMVQ 4

static __device__ __forceinline__ float
vec_dot_iq4_xs_q8_1(const void *__restrict__ vbq,
                    const block_q8_1 *__restrict__ bq8_1, const int &kbx,
                    const int &iqs) {
  const block_iq4_xs *bq4 = (const block_iq4_xs *)vbq + kbx;
  int sumi = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int aux_q4 = get_int_b4(bq4->qs, iqs + j);
    const int2 v = get_int_from_table_16(aux_q4, kvalues_iq4nl);
    const int u0 = get_int_b4(bq8_1[iqs / 4].qs, j + 0);
    const int u1 = get_int_b4(bq8_1[iqs / 4].qs, j + 4);
    sumi = ggml_cuda_dp4a(v.x, u0, sumi);
    sumi = ggml_cuda_dp4a(v.y, u1, sumi);
  }
  const int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) |
                 (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
  sumi *= ls - 32;
  const float d = __half2float(bq4->d) * __low2float(bq8_1[iqs / 4].ds);
  return d * sumi;
}

#define VDR_IQ2_XXS_Q8_1_MMVQ 2
#define VDR_IQ2_XXS_Q8_1_MMQ  2

static __device__ __forceinline__ float vec_dot_iq2_xxs_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq2_xxs * bq2 = (const block_iq2_xxs *) vbq + kbx;

    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t * aux8 = (const uint8_t *) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);

    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = ((const uint2*)iq2xxs_grid)[aux8[k0/2]];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));

        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid0 = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, k0 + 0);
        sumi = ggml_cuda_dp4a(grid0, u0, sumi);

        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, k0 + 1);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
    }

    const int ls = aux32 >> 27 | 1; // (scale * 2 + 1)
    sumi = sumi * ls / 8;           // (sumi * scale + sumi / 2) / 4
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

#define VDR_IQ2_XS_Q8_1_MMVQ 2
#define VDR_IQ2_XS_Q8_1_MMQ  2

static __device__ __forceinline__ float vec_dot_iq2_xs_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq2_xs * bq2 = (const block_iq2_xs *) vbq + kbx;

    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t * q2 = (const uint16_t *) &q2_packed;
    const int ls0 = bq2->scales[iqs/2] & 0x0F;
    const int ls1 = bq2->scales[iqs/2] >> 4;

    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = ((const uint2*)iq2xs_grid)[q2[l0/2] & 0x1FF];
        const uint32_t signs = unpack_ksigns(q2[l0/2] >> 9);

        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);

        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

#define VDR_IQ2_S_Q8_1_MMVQ 2
#define VDR_IQ2_S_Q8_1_MMQ  2

static __device__ __forceinline__ float vec_dot_iq2_s_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq2_s * bq2 = (const block_iq2_s *) vbq + kbx;

    const int       qs_packed = get_int_b2(bq2->qs, iqs/2);
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    const int qh = bq2->qh[iqs/2];

    const int       signs_packed_32 = get_int_b2(bq2->qs, QK_K/32 + iqs/2);
    const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;

    const int ls0 = bq2->scales[iqs/2] & 0x0F;
    const int ls1 = bq2->scales[iqs/2] >> 4;

    int sumi0 = 0;
    int sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int * grid_pos = (const int *)(iq2s_grid + (qs[l0/2] | ((qh << (8-l0)) & 0x300)));

        const int signs0 = __vcmpne4(((signs_packed_8[l0/2] & 0x03) << 7) | ((signs_packed_8[l0/2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0/2] & 0x30) << 3) | ((signs_packed_8[l0/2] & 0xC0) << 17), 0x00000000);

        const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);

        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        if (l0 < 4) {
            sumi0 = ggml_cuda_dp4a(grid_l, u0, sumi0);
            sumi0 = ggml_cuda_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = ggml_cuda_dp4a(grid_l, u0, sumi1);
            sumi1 = ggml_cuda_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0*ls0 + sumi1*ls1 + (sumi0 + sumi1)/2)/4;

    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

#define VDR_IQ3_XXS_Q8_1_MMVQ 2
#define VDR_IQ3_XXS_Q8_1_MMQ  2

static __device__ __forceinline__ float vec_dot_iq3_xxs_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq3_xxs * bq3 = (const block_iq3_xxs *) vbq + kbx;

    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs+1));
    const uint8_t * q3 = (const uint8_t *) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K/16 + iqs/2);

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7*l0/2));

        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);

        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);

        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);

        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }

    const int ls = aux32 >> 28;
    sumi = (ls*sumi + sumi/2)/2;
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

#define VDR_IQ3_S_Q8_1_MMVQ 2
#define VDR_IQ3_S_Q8_1_MMQ  2

static __device__ __forceinline__ float vec_dot_iq3_s_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq3_s * bq3 = (const block_iq3_s *) vbq + kbx;

    const int2      qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    const int qh = bq3->qh[iqs/2];

    const int       signs_packed_32 = get_int_b2(bq3->signs, iqs/2);
    const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(
            iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
            iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);

        const int signs0 = __vcmpne4(((signs_packed_8[l0/2] & 0x03) << 7) | ((signs_packed_8[l0/2] & 0x0C) << 21), 0x00000000);
        const int signs1 = __vcmpne4(((signs_packed_8[l0/2] & 0x30) << 3) | ((signs_packed_8[l0/2] & 0xC0) << 17), 0x00000000);

        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);

        const int u0 = get_int_b4(bq8_1[iqs/2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, l0 + 1);

        sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
        sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
    }

    sumi *= 1 + 2*((bq3->scales[iqs/4] >> ((iqs << 1) & 0x04)) & 0x0F);

    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs/2].ds);
    return d * sumi;
}

#define VDR_IQ1_S_Q8_1_MMVQ 1
#define VDR_IQ1_S_Q8_1_MMQ  1

static __device__ __forceinline__ float vec_dot_iq1_s_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {
    const block_iq1_s * bq1 = (const block_iq1_s *) vbq + kbx;

    const int       qs_packed = get_int_b2(bq1->qs, iqs);
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    const int qh = bq1->qh[iqs];

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int grid = iq1s_grid_gpu[qs[l0/2] | (((qh >> 3*(l0/2)) & 0x07) << 8)];

        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;

        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);

        sumi = ggml_cuda_dp4a(grid0, u0, sumi);
        sumi = ggml_cuda_dp4a(grid1, u1, sumi);
    }

    const float  d1q   = __half2float(bq1->d) * (((qh >> 11) & 0x0E) + 1);
    const float  delta = -1.0f + IQ1S_DELTA - (qh & 0x8000) * (2.0f*IQ1S_DELTA/0x8000);
    const float2 ds    = __half22float2(bq8_1[iqs].ds);
    return d1q * (ds.x*sumi + ds.y*delta);
}

#define VDR_IQ1_M_Q8_1_MMVQ 1
#define VDR_IQ1_M_Q8_1_MMQ  1

static __device__ __forceinline__ float vec_dot_iq1_m_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_iq1_m * bq1 = (const block_iq1_m *) vbq + kbx;

    const int       qs_packed = get_int_b4(bq1->qs, iqs);
    const uint8_t * qs        = (const uint8_t *) &qs_packed;

    int   sumi[2] = {0};
    float sumf[2] = {0.0f};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = bq1->qh[2*iqs + l0/4] >> (4 * ((l0/2) % 2));

        const int grid = iq1s_grid_gpu[qs[l0/2] | ((qhl & 0x07) << 8)];

        const int grid0 = (grid >> 0) & 0x0F0F0F0F;
        const int grid1 = (grid >> 4) & 0x0F0F0F0F;

        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);

        sumi[l0/4] = ggml_cuda_dp4a(grid0, u0, sumi[l0/4]);
        sumi[l0/4] = ggml_cuda_dp4a(grid1, u1, sumi[l0/4]);

        const float delta = -1.0f + IQ1M_DELTA - (qhl & 0x08) * (2.0f*IQ1M_DELTA/0x08);
        int sumy = 0;
        sumy = ggml_cuda_dp4a(u0, 0x01010101, sumy);
        sumy = ggml_cuda_dp4a(u1, 0x01010101, sumy);
        sumf[l0/4] += delta*sumy;
    }

    const uint16_t * sc = (const uint16_t *) bq1->scales;

    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    const float d = __half2float(scale.f16) * __low2float(bq8_1[iqs].ds);

    const int tmp = sc[iqs/2] >> (6*(iqs%2));
    const int sc0 = 2*((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2*((tmp >> 3) & 0x07) + 1;
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
}

// ---------------------------------------------------------------------------

// ggml-cuda dequantize.cuh `dequantize_iq1_m`: one 32-thread block per IQ1_M block, eight values per thread
template <typename dst_t>
static __global__ void dequantize_block_iq1_m(const void *__restrict__ vx, dst_t *__restrict__ yy) {
    const int64_t ibs = blockIdx.x;
    const int tid = threadIdx.x;
    const block_iq1_m *x = (const block_iq1_m *)vx;
    const int64_t il = tid / 8;
    const int64_t ib = tid % 8;
    dst_t *y = yy + ibs * QK_K + 32 * ib + 8 * il;
    const uint16_t *sc = (const uint16_t *)x[ibs].scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const int64_t ib16 = 2 * ib + il / 2;
    const float d = __half2float(scale.f16) * (2 * ((sc[ib16 / 4] >> 3 * (ib16 % 4)) & 0x7) + 1);
    const float delta = x[ibs].qh[2 * ib + il / 2] & (0x08 << 4 * (il % 2)) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
    uint32_t grid32[2];
    const int8_t *q = (const int8_t *)grid32;
    grid32[0] = iq1s_grid_gpu[x[ibs].qs[4 * ib + il] | (((x[ibs].qh[2 * ib + il / 2] >> 4 * (il % 2)) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    for (int j = 0; j < 8; ++j) {
        y[j] = dst_t(d * (q[j] + delta));
    }
}

// Extern-C kernel entry points
//
// Macro expands `MMVQ_PLAIN_ENTRY(tag, block_q_t, qk, qi, vdr, vec_dot,
// dst_tag, dst_c_type, ncols)` into one `__global__` function for batch
// size `ncols`. The Rust launcher switches on batch size 1..=8.
// ---------------------------------------------------------------------------

#define MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,     \
                         dst_tag, dst_c_type, ncols)                           \
  extern "C" __global__ void __launch_bounds__(                                \
      mmvq_nwarps_plain_for(ncols) * WARP_SIZE, 1)                             \
      mmvq_gguf_##tag##_##dst_tag##_plain_cuda##ncols(                         \
          const void *__restrict__ vx, const void *__restrict__ vy,            \
          dst_c_type *__restrict__ dst, const int ncols_x, const int nrows_x,  \
          const int stride_col_y, const int stride_col_dst,                    \
          const int residual) {                                                \
    mmvq_core_impl<dst_c_type, qk_val, qi_val, block_q_t, vdr_val, vec_dot,    \
                   ncols>(vx, (const block_q8_1 *)vy, dst, ncols_x, nrows_x,   \
                          stride_col_y, stride_col_dst, residual);             \
  }

#define MMVQ_PLAIN_SHORT_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, \
                               dst_tag, dst_c_type)                          \
  extern "C" __global__ void __launch_bounds__(WARP_SIZE, 1)                  \
      mmvq_gguf_##tag##_##dst_tag##_plain_short_cuda1(                       \
          const void *__restrict__ vx, const void *__restrict__ vy,            \
          dst_c_type *__restrict__ dst, const int ncols_x, const int nrows_x,  \
          const int stride_col_y, const int stride_col_dst,                    \
          const int residual) {                                                \
    mmvq_core_impl<dst_c_type, qk_val, qi_val, block_q_t, vdr_val, vec_dot, 1, \
                   1, MMVQ_ROWS_PER_BLOCK_SHORT_ROWS>(                        \
        vx, (const block_q8_1 *)vy, dst, ncols_x, nrows_x, stride_col_y,       \
        stride_col_dst, residual);                                             \
  }

#define MMVQ_FUSED_GLU_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, \
                             dst_tag, dst_c_type, ncols)                       \
  extern "C" __global__ void __launch_bounds__(                                \
      mmvq_nwarps_fused_glu_for(ncols) * WARP_SIZE, 1)                         \
      mmvq_gguf_##tag##_##dst_tag##_fused_glu_cuda##ncols(                     \
          const void *__restrict__ vx_gate, const void *__restrict__ vx_up,    \
          const void *__restrict__ vy, dst_c_type *__restrict__ dst,           \
          const int ncols_x, const int nrows_x, const int stride_col_y,        \
          const int stride_col_dst, const int activation,                      \
          const int residual) {                                                \
    mmvq_core_fused_glu_impl<dst_c_type, qk_val, qi_val, block_q_t, vdr_val,   \
                             vec_dot, ncols>(                                  \
        vx_gate, vx_up, (const block_q8_1 *)vy, dst, ncols_x, nrows_x,         \
        stride_col_y, stride_col_dst, activation, residual);                   \
  }

#define MMVQ_FUSED_QKV_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, \
                             dst_tag, dst_c_type, ncols)                       \
  extern "C" __global__ void __launch_bounds__(                                \
      mmvq_nwarps_fused_qkv_for(ncols) * WARP_SIZE, 1)                         \
      mmvq_gguf_##tag##_##dst_tag##_fused_qkv_cuda##ncols(                     \
          const void *__restrict__ vx_q, const void *__restrict__ vx_k,        \
          const void *__restrict__ vx_v, const void *__restrict__ vy,          \
          dst_c_type *__restrict__ q_dst, dst_c_type *__restrict__ k_dst,      \
          dst_c_type *__restrict__ v_dst, const int ncols_x,                   \
          const int nrows_q, const int nrows_k, const int nrows_v,             \
          const int stride_col_y, const int residual) {                        \
    mmvq_core_fused_qkv_impl<dst_c_type, qk_val, qi_val, block_q_t, vdr_val,   \
                             vec_dot, ncols>(                                  \
        vx_q, vx_k, vx_v, (const block_q8_1 *)vy, q_dst, k_dst, v_dst,         \
        ncols_x, nrows_q, nrows_k, nrows_v, stride_col_y, residual);           \
  }

// A null vx_up runs the plain projection; otherwise gate and up fuse with the activation. `grouped` (several tokens,
// whose pairs share experts) runs the pairs fast.
#define MMVQ_MOE_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot)                                         \
  template <bool glu, bool pairs_fast>                                                                         \
  static __global__ void __launch_bounds__(MMVQ_NWARPS_MOE *WARP_SIZE, 1) mmvq_gguf_##tag##_moe_cuda(         \
      const void *__restrict__ vx_gate, const void *__restrict__ vx_up, const int64_t expert_stride,            \
      const void *__restrict__ vy, const uint32_t *__restrict__ ids, const float *__restrict__ scales, \
                                     const float *__restrict__ scales_up, const int row_scales, float *__restrict__ dst, const int ncols_x, \
      const int nrows_x, const int stride_col_y, const int y_div, const int activation, const float gate_cap, const float up_cap) {                      \
    mmvq_moe_impl<qk_val, qi_val, block_q_t, vdr_val, vec_dot, glu, pairs_fast>(                              \
        vx_gate, vx_up, expert_stride, (const block_q8_1 *)vy, ids, scales, scales_up, row_scales, dst, ncols_x, nrows_x, stride_col_y, y_div, \
        activation, gate_cap, up_cap);                                                                                           \
  }                                                                                                            \
  extern "C" void launch_mmvq_gguf_##tag##_moe(const void *vx_gate, const void *vx_up, int64_t expert_stride,  \
                                               const void *vy, const void *ids, const float *scales,       \
                                               const float *scales_up, int row_scales, float *dst, int ncols_x,       \
                                               int nrows_x, int stride_col_y, int y_div, int n_pairs,          \
                                               int activation, float gate_cap, float up_cap, int grouped, \
                                               void *stream) {                    \
    const int row_blocks = (nrows_x + MMVQ_ROWS_PER_BLOCK_MOE - 1) / MMVQ_ROWS_PER_BLOCK_MOE;                  \
    const dim3 block(WARP_SIZE, MMVQ_NWARPS_MOE, 1);                                                           \
    cudaStream_t s = static_cast<cudaStream_t>(stream);                                                        \
    const uint32_t *id = (const uint32_t *)ids;                                                                \
    if (grouped) {                                                                                             \
      const dim3 grid(n_pairs, row_blocks, 1);                                                                 \
      if (vx_up) {                                                                                             \
        mmvq_gguf_##tag##_moe_cuda<true, true><<<grid, block, 0, s>>>(vx_gate, vx_up, expert_stride, vy, id, scales, scales_up, row_scales,    \
                                                                     dst, ncols_x, nrows_x, stride_col_y,     \
                                                                     y_div, activation, gate_cap, up_cap);                      \
      } else {                                                                                                 \
        mmvq_gguf_##tag##_moe_cuda<false, true><<<grid, block, 0, s>>>(vx_gate, vx_up, expert_stride, vy, id, scales, scales_up, row_scales,   \
                                                                      dst, ncols_x, nrows_x, stride_col_y,    \
                                                                      y_div, activation, gate_cap, up_cap);                     \
      }                                                                                                        \
    } else {                                                                                                   \
      const dim3 grid(row_blocks, n_pairs, 1);                                                                 \
      if (vx_up) {                                                                                             \
        mmvq_gguf_##tag##_moe_cuda<true, false><<<grid, block, 0, s>>>(vx_gate, vx_up, expert_stride, vy, id, scales, scales_up, row_scales,   \
                                                                      dst, ncols_x, nrows_x, stride_col_y,    \
                                                                      y_div, activation, gate_cap, up_cap);                     \
      } else {                                                                                                 \
        mmvq_gguf_##tag##_moe_cuda<false, false><<<grid, block, 0, s>>>(vx_gate, vx_up, expert_stride, vy, id, scales, scales_up, row_scales,  \
                                                                       dst, ncols_x, nrows_x, stride_col_y,   \
                                                                       y_div, activation, gate_cap, up_cap);                    \
      }                                                                                                        \
    }                                                                                                          \
  }

// A clustered head's logits (FlashHead): a block a cluster of MMVQ_CLUSTER_TOKENS head rows (their token ids in
// `tokens`), read once for each activation row whose bit `flags` sets for it; rows of clusters no row probed are left
// to the caller's fill.
#define MMVQ_CLUSTER_TOKENS 32
#define MMVQ_CLUSTER_NWARPS 16
#define MMVQ_CLUSTER_MAX_ROWS 16

template <typename dst_t, int qk, int qi, typename block_q_t, int vdr, vec_dot_q_cuda_t vec_dot_q_cuda>
static __device__ void mmvq_clusters_impl(const void *__restrict__ vx, const block_q8_1 *__restrict__ y,
                                          const uint32_t *__restrict__ tokens, const uint32_t *__restrict__ flags,
                                          dst_t *__restrict__ dst, const int ncols_x, const int vocab,
                                          const int stride_col_y, const int rows) {
  const uint32_t probed = flags[blockIdx.x];
  if (probed == 0) {
    return;
  }
  constexpr int lanes_per_block = qi / vdr;
  constexpr int blocks_per_iter = WARP_SIZE / lanes_per_block;
  const int blocks_per_row_x = ncols_x / qk;
  const int lane = threadIdx.x;
  const int kqs = vdr * (lane % lanes_per_block);
  for (int t = threadIdx.y; t < MMVQ_CLUSTER_TOKENS; t += MMVQ_CLUSTER_NWARPS) {
    const int tok = (int)tokens[blockIdx.x * MMVQ_CLUSTER_TOKENS + t];
    float tmp[MMVQ_CLUSTER_MAX_ROWS] = {0.0f};
    for (int kbx = lane / lanes_per_block; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
      const int kby = kbx * (qk / QK8_1);
      const int weight_kbx = tok * blocks_per_row_x + kbx;
#pragma unroll
      for (int j = 0; j < MMVQ_CLUSTER_MAX_ROWS; ++j) {
        if (j < rows && (probed >> j & 1u)) {
          tmp[j] += vec_dot_q_cuda(vx, &y[j * stride_col_y + kby], weight_kbx, kqs);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < MMVQ_CLUSTER_MAX_ROWS; ++j) {
      if (j < rows && (probed >> j & 1u)) {
        const float sum = warp_reduce_sum_f32(tmp[j]);
        if (lane == 0) {
          dst[(int64_t)j * vocab + tok] = (dst_t)sum;
        }
      }
    }
  }
}

// dst_type: 0 f32, 1 bf16, 2 f16
#define MMVQ_CLUSTERS_SET(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot)                                       \
  template <typename dst_t>                                                                                      \
  static __global__ void __launch_bounds__(MMVQ_CLUSTER_NWARPS *WARP_SIZE, 1) mmvq_gguf_##tag##_clusters_cuda(    \
      const void *__restrict__ vx, const void *__restrict__ vy, const uint32_t *__restrict__ tokens,              \
      const uint32_t *__restrict__ flags, dst_t *__restrict__ dst, const int ncols_x, const int vocab,            \
      const int stride_col_y, const int rows) {                                                                  \
    mmvq_clusters_impl<dst_t, qk_val, qi_val, block_q_t, vdr_val, vec_dot>(                                       \
        vx, (const block_q8_1 *)vy, tokens, flags, dst, ncols_x, vocab, stride_col_y, rows);                     \
  }                                                                                                              \
  extern "C" void launch_mmvq_gguf_##tag##_clusters(const void *vx, const void *vy, const void *tokens,          \
                                                    const void *flags, void *dst, int dst_type, int ncols_x,      \
                                                    int vocab, int stride_col_y, int rows, int clusters,          \
                                                    void *stream) {                                              \
    const dim3 grid(clusters, 1, 1);                                                                             \
    const dim3 block(WARP_SIZE, MMVQ_CLUSTER_NWARPS, 1);                                                         \
    cudaStream_t s = static_cast<cudaStream_t>(stream);                                                          \
    const uint32_t *t = (const uint32_t *)tokens;                                                                \
    const uint32_t *f = (const uint32_t *)flags;                                                                 \
    if (dst_type == 1) {                                                                                         \
      mmvq_gguf_##tag##_clusters_cuda<__nv_bfloat16><<<grid, block, 0, s>>>(                                     \
          vx, vy, t, f, (__nv_bfloat16 *)dst, ncols_x, vocab, stride_col_y, rows);                               \
    } else if (dst_type == 2) {                                                                                  \
      mmvq_gguf_##tag##_clusters_cuda<half><<<grid, block, 0, s>>>(vx, vy, t, f, (half *)dst, ncols_x, vocab,     \
                                                                   stride_col_y, rows);                          \
    } else {                                                                                                     \
      mmvq_gguf_##tag##_clusters_cuda<float><<<grid, block, 0, s>>>(vx, vy, t, f, (float *)dst, ncols_x, vocab,   \
                                                                    stride_col_y, rows);                         \
    }                                                                                                            \
  }

// -- plain entries for all 10 supported quant types, batch sizes 1..8, bf16 +
// f16 + f32 --
#define MMVQ_PLAIN_BATCH_SET(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot) \
  MMVQ_PLAIN_SHORT_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,     \
                         bf16, __nv_bfloat16)                                  \
  MMVQ_PLAIN_SHORT_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,     \
                         f16, half)                                            \
  MMVQ_PLAIN_SHORT_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,     \
                         f32, float)                                           \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, bf16,     \
                   __nv_bfloat16, 1)                                           \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, bf16,     \
                   __nv_bfloat16, 2)                                           \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, bf16,     \
                   __nv_bfloat16, 3)                                           \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, bf16,     \
                   __nv_bfloat16, 4)                                           \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, bf16,     \
                   __nv_bfloat16, 5)                                           \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, bf16,     \
                   __nv_bfloat16, 6)                                           \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, bf16,     \
                   __nv_bfloat16, 7)                                           \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, bf16,     \
                   __nv_bfloat16, 8)                                           \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, f16,      \
                   half, 1)                                                    \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, f16,      \
                   half, 2)                                                    \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, f16,      \
                   half, 3)                                                    \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, f16,      \
                   half, 4)                                                    \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, f16,      \
                   half, 5)                                                    \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, f16,      \
                   half, 6)                                                    \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, f16,      \
                   half, 7)                                                    \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, f16,      \
                   half, 8)                                                    \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, f32,      \
                   float, 1)                                                   \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, f32,      \
                   float, 2)                                                   \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, f32,      \
                   float, 3)                                                   \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, f32,      \
                   float, 4)                                                   \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, f32,      \
                   float, 5)                                                   \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, f32,      \
                   float, 6)                                                   \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, f32,      \
                   float, 7)                                                   \
  MMVQ_PLAIN_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot, f32,      \
                   float, 8)                                                   \
  MMVQ_MOE_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot)

#define MMVQ_FUSED_QKV_BATCH_SET(tag, block_q_t, qk_val, qi_val, vdr_val,      \
                                 vec_dot, dst_tag, dst_c_type)                 \
  MMVQ_FUSED_QKV_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,       \
                       dst_tag, dst_c_type, 1)                                 \
  MMVQ_FUSED_QKV_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,       \
                       dst_tag, dst_c_type, 2)                                 \
  MMVQ_FUSED_QKV_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,       \
                       dst_tag, dst_c_type, 3)                                 \
  MMVQ_FUSED_QKV_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,       \
                       dst_tag, dst_c_type, 4)                                 \
  MMVQ_FUSED_QKV_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,       \
                       dst_tag, dst_c_type, 5)                                 \
  MMVQ_FUSED_QKV_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,       \
                       dst_tag, dst_c_type, 6)                                 \
  MMVQ_FUSED_QKV_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,       \
                       dst_tag, dst_c_type, 7)                                 \
  MMVQ_FUSED_QKV_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,       \
                       dst_tag, dst_c_type, 8)

#define MMVQ_FUSED_GLU_BATCH_SET(tag, block_q_t, qk_val, qi_val, vdr_val,      \
                                 vec_dot, dst_tag, dst_c_type)                 \
  MMVQ_FUSED_GLU_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,       \
                       dst_tag, dst_c_type, 1)                                 \
  MMVQ_FUSED_GLU_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,       \
                       dst_tag, dst_c_type, 2)                                 \
  MMVQ_FUSED_GLU_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,       \
                       dst_tag, dst_c_type, 3)                                 \
  MMVQ_FUSED_GLU_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,       \
                       dst_tag, dst_c_type, 4)                                 \
  MMVQ_FUSED_GLU_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,       \
                       dst_tag, dst_c_type, 5)                                 \
  MMVQ_FUSED_GLU_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,       \
                       dst_tag, dst_c_type, 6)                                 \
  MMVQ_FUSED_GLU_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,       \
                       dst_tag, dst_c_type, 7)                                 \
  MMVQ_FUSED_GLU_ENTRY(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,       \
                       dst_tag, dst_c_type, 8)

#define MMVQ_FUSED_GLU_TYPE_SET(tag, block_q_t, qk_val, qi_val, vdr_val,       \
                                vec_dot)                                       \
  MMVQ_FUSED_GLU_BATCH_SET(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,   \
                           bf16, __nv_bfloat16)                                \
  MMVQ_FUSED_GLU_BATCH_SET(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,   \
                           f16, half)                                          \
  MMVQ_FUSED_GLU_BATCH_SET(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,   \
                           f32, float)

#define MMVQ_FUSED_QKV_TYPE_SET(tag, block_q_t, qk_val, qi_val, vdr_val,       \
                                vec_dot)                                       \
  MMVQ_FUSED_QKV_BATCH_SET(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,   \
                           bf16, __nv_bfloat16)                                \
  MMVQ_FUSED_QKV_BATCH_SET(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,   \
                           f16, half)                                          \
  MMVQ_FUSED_QKV_BATCH_SET(tag, block_q_t, qk_val, qi_val, vdr_val, vec_dot,   \
                           f32, float)

// Host-side launchers used by `inference-quant/src/gguf/ffi.rs`.

#define MMVQ_LAUNCHER_PLAIN(tag, dst_tag, dst_c_type)                          \
  extern "C" void launch_mmvq_gguf_##tag##_##dst_tag##_plain(                  \
      const void *vx, const void *vy, void *dst, int ncols_x, int nrows_x,     \
      int stride_col_y, int stride_col_dst, int b_size, int residual,        \
      void *stream) {                                                          \
    cudaStream_t s = static_cast<cudaStream_t>(stream);                        \
    if (b_size == 1 && ncols_x <= MMVQ_SHORT_ROW_MAX_COLS) {                   \
      dim3 grid((unsigned int)((nrows_x + MMVQ_ROWS_PER_BLOCK_SHORT_ROWS - 1) / \
                               MMVQ_ROWS_PER_BLOCK_SHORT_ROWS),                \
                1, 1);                                                         \
      mmvq_gguf_##tag##_##dst_tag##_plain_short_cuda1<<<grid, WARP_SIZE, 0, s>>>( \
          vx, vy, (dst_c_type *)dst, ncols_x, nrows_x, stride_col_y,           \
          stride_col_dst, residual);                                           \
      return;                                                                  \
    }                                                                          \
    const unsigned int rows_per_block =                                        \
        (b_size <= 1) ? MMVQ_ROWS_PER_BLOCK_SINGLE_COL_PLAIN : 2;             \
    const unsigned int nblocks =                                               \
        (unsigned int)((nrows_x + rows_per_block - 1) / rows_per_block);       \
    unsigned int nwarps;                                                       \
    if (b_size == 1) {                                                         \
      nwarps = MMVQ_NWARPS_SINGLE_COL_PLAIN;                                   \
    } else if (b_size <= 4) {                                                  \
      nwarps = 4;                                                              \
    } else {                                                                   \
      nwarps = 2;                                                              \
    }                                                                          \
    dim3 grid(nblocks, 1, 1);                                                  \
    dim3 block(WARP_SIZE, nwarps, 1);                                          \
    switch (b_size) {                                                          \
    case 1:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_plain_cuda1<<<grid, block, 0, s>>>(        \
          vx, vy, (dst_c_type *)dst, ncols_x, nrows_x, stride_col_y,           \
          stride_col_dst, residual);                                           \
      break;                                                                   \
    case 2:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_plain_cuda2<<<grid, block, 0, s>>>(        \
          vx, vy, (dst_c_type *)dst, ncols_x, nrows_x, stride_col_y,           \
          stride_col_dst, residual);                                           \
      break;                                                                   \
    case 3:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_plain_cuda3<<<grid, block, 0, s>>>(        \
          vx, vy, (dst_c_type *)dst, ncols_x, nrows_x, stride_col_y,           \
          stride_col_dst, residual);                                           \
      break;                                                                   \
    case 4:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_plain_cuda4<<<grid, block, 0, s>>>(        \
          vx, vy, (dst_c_type *)dst, ncols_x, nrows_x, stride_col_y,           \
          stride_col_dst, residual);                                           \
      break;                                                                   \
    case 5:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_plain_cuda5<<<grid, block, 0, s>>>(        \
          vx, vy, (dst_c_type *)dst, ncols_x, nrows_x, stride_col_y,           \
          stride_col_dst, residual);                                           \
      break;                                                                   \
    case 6:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_plain_cuda6<<<grid, block, 0, s>>>(        \
          vx, vy, (dst_c_type *)dst, ncols_x, nrows_x, stride_col_y,           \
          stride_col_dst, residual);                                           \
      break;                                                                   \
    case 7:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_plain_cuda7<<<grid, block, 0, s>>>(        \
          vx, vy, (dst_c_type *)dst, ncols_x, nrows_x, stride_col_y,           \
          stride_col_dst, residual);                                           \
      break;                                                                   \
    case 8:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_plain_cuda8<<<grid, block, 0, s>>>(        \
          vx, vy, (dst_c_type *)dst, ncols_x, nrows_x, stride_col_y,           \
          stride_col_dst, residual);                                           \
      break;                                                                   \
    default:                                                                   \
      break;                                                                   \
    }                                                                          \
  }

#define MMVQ_LAUNCHER_FUSED_GLU(tag, dst_tag, dst_c_type)                      \
  extern "C" void launch_mmvq_gguf_##tag##_##dst_tag##_fused_glu(              \
      const void *vx_gate, const void *vx_up, const void *vy, void *dst,       \
      int ncols_x, int nrows_x, int stride_col_y, int stride_col_dst,          \
      int b_size, int activation, int residual, void *stream) {                \
    const unsigned int rows_per_block =                                        \
        (b_size <= 1) ? MMVQ_ROWS_PER_BLOCK_SINGLE_COL_FUSED_GLU              \
                      : ((b_size <= 4) ? 1 : 2);                              \
    const unsigned int nblocks =                                               \
        (unsigned int)((nrows_x + rows_per_block - 1) / rows_per_block);       \
    unsigned int nwarps;                                                       \
    if (b_size == 1) {                                                         \
      nwarps = MMVQ_NWARPS_SINGLE_COL_FUSED_GLU;                               \
    } else {                                                                   \
      nwarps = 2;                                                              \
    }                                                                          \
    dim3 grid(nblocks, 1, 1);                                                  \
    dim3 block(WARP_SIZE, nwarps, 1);                                          \
    cudaStream_t s = static_cast<cudaStream_t>(stream);                        \
    switch (b_size) {                                                          \
    case 1:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_fused_glu_cuda1<<<grid, block, 0, s>>>(    \
          vx_gate, vx_up, vy, (dst_c_type *)dst, ncols_x, nrows_x,             \
          stride_col_y, stride_col_dst, activation, residual);                 \
      break;                                                                   \
    case 2:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_fused_glu_cuda2<<<grid, block, 0, s>>>(    \
          vx_gate, vx_up, vy, (dst_c_type *)dst, ncols_x, nrows_x,             \
          stride_col_y, stride_col_dst, activation, residual);                 \
      break;                                                                   \
    case 3:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_fused_glu_cuda3<<<grid, block, 0, s>>>(    \
          vx_gate, vx_up, vy, (dst_c_type *)dst, ncols_x, nrows_x,             \
          stride_col_y, stride_col_dst, activation, residual);                 \
      break;                                                                   \
    case 4:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_fused_glu_cuda4<<<grid, block, 0, s>>>(    \
          vx_gate, vx_up, vy, (dst_c_type *)dst, ncols_x, nrows_x,             \
          stride_col_y, stride_col_dst, activation, residual);                 \
      break;                                                                   \
    case 5:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_fused_glu_cuda5<<<grid, block, 0, s>>>(    \
          vx_gate, vx_up, vy, (dst_c_type *)dst, ncols_x, nrows_x,             \
          stride_col_y, stride_col_dst, activation, residual);                 \
      break;                                                                   \
    case 6:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_fused_glu_cuda6<<<grid, block, 0, s>>>(    \
          vx_gate, vx_up, vy, (dst_c_type *)dst, ncols_x, nrows_x,             \
          stride_col_y, stride_col_dst, activation, residual);                 \
      break;                                                                   \
    case 7:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_fused_glu_cuda7<<<grid, block, 0, s>>>(    \
          vx_gate, vx_up, vy, (dst_c_type *)dst, ncols_x, nrows_x,             \
          stride_col_y, stride_col_dst, activation, residual);                 \
      break;                                                                   \
    case 8:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_fused_glu_cuda8<<<grid, block, 0, s>>>(    \
          vx_gate, vx_up, vy, (dst_c_type *)dst, ncols_x, nrows_x,             \
          stride_col_y, stride_col_dst, activation, residual);                 \
      break;                                                                   \
    default:                                                                   \
      break;                                                                   \
    }                                                                          \
  }

#define MMVQ_LAUNCHER_FUSED_QKV(tag, dst_tag, dst_c_type)                      \
  extern "C" void launch_mmvq_gguf_##tag##_##dst_tag##_fused_qkv(              \
      const void *vx_q, const void *vx_k, const void *vx_v, const void *vy,    \
      void *q_dst, void *k_dst, void *v_dst, int ncols_x, int nrows_q,         \
      int nrows_k, int nrows_v, int stride_col_y, int b_size, int residual,  \
      void *stream) {                                                          \
    const unsigned int rows_per_block =                                        \
        (b_size <= 1) ? MMVQ_ROWS_PER_BLOCK_SINGLE_COL_FUSED_QKV : 2;         \
    int max_nrows = nrows_q > nrows_k ? nrows_q : nrows_k;                     \
    max_nrows = max_nrows > nrows_v ? max_nrows : nrows_v;                     \
    int min_nrows = nrows_q < nrows_k ? nrows_q : nrows_k;                     \
    min_nrows = min_nrows < nrows_v ? min_nrows : nrows_v;                     \
    const bool use_packed =                                                    \
        max_nrows >= MMVQ_FUSED_QKV_PACKED_MIN_ROW_RATIO * min_nrows;          \
    const unsigned int q_blocks =                                               \
        (unsigned int)((nrows_q + rows_per_block - 1) / rows_per_block);       \
    const unsigned int k_blocks =                                               \
        (unsigned int)((nrows_k + rows_per_block - 1) / rows_per_block);       \
    const unsigned int v_blocks =                                               \
        (unsigned int)((nrows_v + rows_per_block - 1) / rows_per_block);       \
    const unsigned int nblocks = use_packed                                    \
        ? q_blocks + k_blocks + v_blocks                                       \
        : (unsigned int)((max_nrows + rows_per_block - 1) / rows_per_block);   \
    unsigned int nwarps;                                                       \
    if (b_size == 1) {                                                         \
      nwarps = MMVQ_NWARPS_SINGLE_COL_FUSED_QKV;                               \
    } else if (b_size <= 4) {                                                  \
      nwarps = 4;                                                              \
    } else {                                                                   \
      nwarps = 2;                                                              \
    }                                                                          \
    dim3 grid(nblocks, use_packed ? 1 : 3, 1);                                 \
    dim3 block(WARP_SIZE, nwarps, 1);                                          \
    cudaStream_t s = static_cast<cudaStream_t>(stream);                        \
    switch (b_size) {                                                          \
    case 1:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_fused_qkv_cuda1<<<grid, block, 0, s>>>(    \
          vx_q, vx_k, vx_v, vy, (dst_c_type *)q_dst, (dst_c_type *)k_dst,      \
          (dst_c_type *)v_dst, ncols_x, nrows_q, nrows_k, nrows_v,             \
          stride_col_y, residual);                                             \
      break;                                                                   \
    case 2:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_fused_qkv_cuda2<<<grid, block, 0, s>>>(    \
          vx_q, vx_k, vx_v, vy, (dst_c_type *)q_dst, (dst_c_type *)k_dst,      \
          (dst_c_type *)v_dst, ncols_x, nrows_q, nrows_k, nrows_v,             \
          stride_col_y, residual);                                             \
      break;                                                                   \
    case 3:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_fused_qkv_cuda3<<<grid, block, 0, s>>>(    \
          vx_q, vx_k, vx_v, vy, (dst_c_type *)q_dst, (dst_c_type *)k_dst,      \
          (dst_c_type *)v_dst, ncols_x, nrows_q, nrows_k, nrows_v,             \
          stride_col_y, residual);                                             \
      break;                                                                   \
    case 4:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_fused_qkv_cuda4<<<grid, block, 0, s>>>(    \
          vx_q, vx_k, vx_v, vy, (dst_c_type *)q_dst, (dst_c_type *)k_dst,      \
          (dst_c_type *)v_dst, ncols_x, nrows_q, nrows_k, nrows_v,             \
          stride_col_y, residual);                                             \
      break;                                                                   \
    case 5:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_fused_qkv_cuda5<<<grid, block, 0, s>>>(    \
          vx_q, vx_k, vx_v, vy, (dst_c_type *)q_dst, (dst_c_type *)k_dst,      \
          (dst_c_type *)v_dst, ncols_x, nrows_q, nrows_k, nrows_v,             \
          stride_col_y, residual);                                             \
      break;                                                                   \
    case 6:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_fused_qkv_cuda6<<<grid, block, 0, s>>>(    \
          vx_q, vx_k, vx_v, vy, (dst_c_type *)q_dst, (dst_c_type *)k_dst,      \
          (dst_c_type *)v_dst, ncols_x, nrows_q, nrows_k, nrows_v,             \
          stride_col_y, residual);                                             \
      break;                                                                   \
    case 7:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_fused_qkv_cuda7<<<grid, block, 0, s>>>(    \
          vx_q, vx_k, vx_v, vy, (dst_c_type *)q_dst, (dst_c_type *)k_dst,      \
          (dst_c_type *)v_dst, ncols_x, nrows_q, nrows_k, nrows_v,             \
          stride_col_y, residual);                                             \
      break;                                                                   \
    case 8:                                                                    \
      mmvq_gguf_##tag##_##dst_tag##_fused_qkv_cuda8<<<grid, block, 0, s>>>(    \
          vx_q, vx_k, vx_v, vy, (dst_c_type *)q_dst, (dst_c_type *)k_dst,      \
          (dst_c_type *)v_dst, ncols_x, nrows_q, nrows_k, nrows_v,             \
          stride_col_y, residual);                                             \
      break;                                                                   \
    default:                                                                   \
      break;                                                                   \
    }                                                                          \
  }

#define MMVQ_LAUNCHER_FUSED_GLU_TYPE_SET(tag)                                  \
  MMVQ_LAUNCHER_FUSED_GLU(tag, bf16, __nv_bfloat16)                            \
  MMVQ_LAUNCHER_FUSED_GLU(tag, f16, half)                                      \
  MMVQ_LAUNCHER_FUSED_GLU(tag, f32, float)

#define MMVQ_LAUNCHER_FUSED_QKV_TYPE_SET(tag)                                  \
  MMVQ_LAUNCHER_FUSED_QKV(tag, bf16, __nv_bfloat16)                            \
  MMVQ_LAUNCHER_FUSED_QKV(tag, f16, half)                                      \
  MMVQ_LAUNCHER_FUSED_QKV(tag, f32, float)

// ggml-cuda dequantize.cuh `dequantize_iq*`, for embedding rows of these types gathered on the GPU
template <typename dst_t> static __device__ __forceinline__ dst_t ggml_cuda_cast(float x) { return dst_t(x); }

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq2_xxs(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq2_xxs * x = (const block_iq2_xxs  *) vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 8*il;
    const uint16_t * q2 = x[ibs].qs + 4*ib;
    const uint8_t  * aux8 = (const uint8_t *)q2;
    const uint8_t  * grid = (const uint8_t *)(iq2xxs_grid + aux8[il]);
    const uint32_t aux32 = q2[2] | (q2[3] << 16);
    const float d = (float)x[ibs].d * (0.5f + (aux32 >> 28)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7*il) & 127];
    for (int j = 0; j < 8; ++j) {
        y[j] = ggml_cuda_cast<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq2_xs(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq2_xs * x = (const block_iq2_xs *) vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 8*il;
    const uint16_t * q2 = x[ibs].qs + 4*ib;
    const uint8_t  * grid = (const uint8_t *)(iq2xs_grid + (q2[il] & 511));
    const float d = (float)x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4*(il/2)) & 0xf)) * 0.25f;
    const uint8_t signs = ksigns_iq2xs[q2[il] >> 9];
    for (int j = 0; j < 8; ++j) {
        y[j] = ggml_cuda_cast<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq2_s(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq2_s * x = (const block_iq2_s *) vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 8*il;
    const uint8_t * grid = (const uint8_t *)(iq2s_grid + (x[ibs].qs[4*ib+il] | ((x[ibs].qh[ib] << (8-2*il)) & 0x300)));
    const float d = (float)x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> 4*(il/2)) & 0xf)) * 0.25f;
    const uint8_t signs = x[ibs].qs[QK_K/8+4*ib+il];
    for (int j = 0; j < 8; ++j) {
        y[j] = ggml_cuda_cast<dst_t>(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq3_xxs(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq3_xxs * x = (const block_iq3_xxs  *) vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 8*il;
    const uint8_t  * q3 = x[ibs].qs + 8*ib;
    const uint16_t * gas = (const uint16_t *)(x[ibs].qs + QK_K/4) + 2*ib;
    const uint8_t  * grid1 = (const uint8_t *)(iq3xxs_grid + q3[2*il+0]);
    const uint8_t  * grid2 = (const uint8_t *)(iq3xxs_grid + q3[2*il+1]);
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float d = (float)x[ibs].d * (0.5f + (aux32 >> 28)) * 0.5f;
    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7*il) & 127];
    for (int j = 0; j < 4; ++j) {
        y[j+0] = ggml_cuda_cast<dst_t>(d * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f));
        y[j+4] = ggml_cuda_cast<dst_t>(d * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f));
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq3_s(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq3_s * x = (const block_iq3_s *) vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 8*il;
    const uint8_t * qs = x[ibs].qs + 8*ib;
    const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*il+0] | ((x[ibs].qh[ib] << (8-2*il)) & 256)));
    const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*il+1] | ((x[ibs].qh[ib] << (7-2*il)) & 256)));
    const float d = (float)x[ibs].d * (1 + 2*((x[ibs].scales[ib/2] >> 4*(ib%2)) & 0xf));
    const uint8_t signs = x[ibs].signs[4*ib + il];
    for (int j = 0; j < 4; ++j) {
        y[j+0] = ggml_cuda_cast<dst_t>(d * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f));
        y[j+4] = ggml_cuda_cast<dst_t>(d * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f));
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq1_s(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq1_s * x = (const block_iq1_s  *) vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 8*il;
    const float delta = x[ibs].qh[ib] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA;
    const float d = (float)x[ibs].d * (2*((x[ibs].qh[ib] >> 12) & 7) + 1);
    uint32_t grid32[2]; const int8_t * q = (const int8_t *)grid32;
    grid32[0] = iq1s_grid_gpu[x[ibs].qs[4*ib+il] | (((x[ibs].qh[ib] >> 3*il) & 7) << 8)];
    grid32[1] = (grid32[0] >> 4) & 0x0f0f0f0f;
    grid32[0] &= 0x0f0f0f0f;
    for (int j = 0; j < 8; ++j) {
        y[j] = ggml_cuda_cast<dst_t>(d * (q[j] + delta));
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq4_nl(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {

    const block_iq4_nl * x = (const block_iq4_nl *) vx + ibs*(QK_K/QK4_NL);

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 4*il;
    const uint8_t  * q4 = x[ib].qs + 4*il;
    const float d = (float)x[ib].d;
    for (int j = 0; j < 4; ++j) {
        y[j+ 0] = ggml_cuda_cast<dst_t>(d * kvalues_iq4nl[q4[j] & 0xf]);
        y[j+16] = ggml_cuda_cast<dst_t>(d * kvalues_iq4nl[q4[j] >>  4]);
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_iq4_xs(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {
    const block_iq4_xs * x = (const block_iq4_xs *)vx;

    const int64_t il = tid/8; // 0...3
    const int64_t ib = tid%8; // 0...7
    dst_t * y = yy + 32*ib + 4*il;
    const uint8_t  * q4 = x[ibs].qs + 16*ib + 4*il;
    const float d = (float)x[ibs].d * ((((x[ibs].scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((x[ibs].scales_h >> 2*ib) & 3) << 4)) - 32);
    for (int j = 0; j < 4; ++j) {
        y[j+ 0] = ggml_cuda_cast<dst_t>(d * kvalues_iq4nl[q4[j] & 0xf]);
        y[j+16] = ggml_cuda_cast<dst_t>(d * kvalues_iq4nl[q4[j] >>  4]);
    }
}

// one 64-value block per CUDA block of 32 threads, two values each: rows need only be whole blocks
template <typename dst_t>
static __global__ void dequantize_block_nvfp4(const void *__restrict__ vx, dst_t *__restrict__ yy) {
  const block_nvfp4 &xb = ((const block_nvfp4 *)vx)[blockIdx.x];
  const int sub = threadIdx.x / (QK_NVFP4_SUB / 2);
  const int j = threadIdx.x % (QK_NVFP4_SUB / 2);
  const float d = ggml_cuda_ue4m3_to_fp32(xb.d[sub]);
  const uint8_t q = xb.qs[sub * (QK_NVFP4_SUB / 2) + j];
  dst_t *y = yy + (int64_t)blockIdx.x * QK_NVFP4 + sub * QK_NVFP4_SUB + j;
  y[0] = ggml_cuda_cast<dst_t>(d * kvalues_fp4[q & 0x0F]);
  y[QK_NVFP4_SUB / 2] = ggml_cuda_cast<dst_t>(d * kvalues_fp4[q >> 4]);
}

// one 32-value block per CUDA block of 16 threads, each byte's two values (j and j + 16)
template <typename dst_t>
static __global__ void dequantize_block_mxfp4(const void *__restrict__ vx, dst_t *__restrict__ yy) {
  const block_mxfp4 &xb = ((const block_mxfp4 *)vx)[blockIdx.x];
  const float d = ggml_cuda_e8m0_to_fp32(xb.e) * 0.5f;
  const uint8_t q = xb.qs[threadIdx.x];
  dst_t *y = yy + (int64_t)blockIdx.x * QK_MXFP4 + threadIdx.x;
  y[0] = ggml_cuda_cast<dst_t>(d * kvalues_fp4[q & 0x0F]);
  y[QK_MXFP4 / 2] = ggml_cuda_cast<dst_t>(d * kvalues_fp4[q >> 4]);
}

// one block per CUDA block of 32 threads, each writing its share of the values
template <typename dst_t>
static __global__ void dequantize_block_q1_0(const void *__restrict__ vx, dst_t *__restrict__ yy) {
  const block_q1_0 &xb = ((const block_q1_0 *)vx)[blockIdx.x];
  const float d = xb.d;
  constexpr int n = QK1_0 / WARP_SIZE;
#pragma unroll
  for (int k = 0; k < n; ++k) {
    const int j = n * threadIdx.x + k;
    yy[(int64_t)blockIdx.x * QK1_0 + j] = ggml_cuda_cast<dst_t>((xb.qs[j / 8] >> (j % 8)) & 1 ? d : -d);
  }
}

template <typename dst_t>
static __global__ void dequantize_block_q2_0(const void *__restrict__ vx, dst_t *__restrict__ yy) {
  const block_q2_0 &xb = ((const block_q2_0 *)vx)[blockIdx.x];
  const float d = xb.d;
  constexpr int n = QK2_0 / WARP_SIZE;
#pragma unroll
  for (int k = 0; k < n; ++k) {
    const int j = n * threadIdx.x + k;
    yy[(int64_t)blockIdx.x * QK2_0 + j] = ggml_cuda_cast<dst_t>(d * (((xb.qs[j / 4] >> (2 * (j % 4))) & 3) - 1));
  }
}

template <typename dst_t>
static __global__ void dequantize_block_tq1_0(const void *__restrict__ vx, dst_t *__restrict__ yy) {
  static constexpr int pow3[5] = {1, 3, 9, 27, 81};
  const block_tq1_0 &xb = ((const block_tq1_0 *)vx)[blockIdx.x];
  const float d = xb.d;
  constexpr int n = QK_K / WARP_SIZE;
#pragma unroll
  for (int k = 0; k < n; ++k) {
    const int j = n * threadIdx.x + k;
    // five trits from each of 32 bytes, then of 16, then four from each of the last 4
    const uint8_t q = j < 160   ? xb.qs[j % 32] * pow3[j / 32]
                      : j < 240 ? xb.qs[32 + j % 16] * pow3[(j - 160) / 16]
                                : xb.qh[j % 4] * pow3[(j - 240) / 4];
    yy[(int64_t)blockIdx.x * QK_K + j] = ggml_cuda_cast<dst_t>(d * (((q * 3) >> 8) - 1));
  }
}

template <typename dst_t>
static __global__ void dequantize_block_tq2_0(const void *__restrict__ vx, dst_t *__restrict__ yy) {
  const block_tq2_0 &xb = ((const block_tq2_0 *)vx)[blockIdx.x];
  const float d = xb.d;
  constexpr int n = QK_K / WARP_SIZE;
#pragma unroll
  for (int k = 0; k < n; ++k) {
    const int j = n * threadIdx.x + k;
    const int q = (xb.qs[32 * (j / 128) + j % 32] >> (2 * (j % 128 / 32))) & 3;
    yy[(int64_t)blockIdx.x * QK_K + j] = ggml_cuda_cast<dst_t>(d * (q - 1));
  }
}

template <typename dst_t>
static __global__ void dequantize_block_ptq1_0(const void *__restrict__ vx, dst_t *__restrict__ yy) {
  static constexpr int pow3[5] = {1, 3, 9, 27, 81};
  const block_ptq1_0 &xb = ((const block_ptq1_0 *)vx)[blockIdx.x];
  const float d = xb.d;
  constexpr int n = QK_PTQ1_0 / WARP_SIZE;
#pragma unroll
  for (int k = 0; k < n; ++k) {
    const int j = n * threadIdx.x + k;
    const uint8_t q = j < 80    ? xb.qs[j % 16] * pow3[j / 16]
                      : j < 120 ? xb.qs[16 + j % 8] * pow3[(j - 80) / 8]
                                : xb.qh[j % 2] * pow3[(j - 120) / 2];
    yy[(int64_t)blockIdx.x * QK_PTQ1_0 + j] = ggml_cuda_cast<dst_t>(d * (((q * 3) >> 8) - 1));
  }
}

#define DEQUANTIZE_LOW_BIT_LAUNCHER(tag, qk, dst_tag, dst_c_type)                                         \
  extern "C" void launch_dequantize_##tag##_##dst_tag(const void *vx, void *dst, int64_t nrows, int64_t ncols, \
                                                     void *stream) {                                     \
    dequantize_block_##tag<dst_c_type><<<(unsigned int)(nrows * ncols / qk), WARP_SIZE, 0,                \
                                         static_cast<cudaStream_t>(stream)>>>(vx, (dst_c_type *)dst);    \
  }

#define DEQUANTIZE_MXFP4_LAUNCHER(dst_tag, dst_c_type)                                                  \
  extern "C" void launch_dequantize_mxfp4_##dst_tag(const void *vx, void *dst, int64_t nrows, int64_t ncols, \
                                                   void *stream) {                                     \
    dequantize_block_mxfp4<dst_c_type><<<(unsigned int)(nrows * ncols / QK_MXFP4), QK_MXFP4 / 2, 0,     \
                                         static_cast<cudaStream_t>(stream)>>>(vx, (dst_c_type *)dst);  \
  }

#define DEQUANTIZE_NVFP4_LAUNCHER(dst_tag, dst_c_type)                                                  \
  extern "C" void launch_dequantize_nvfp4_##dst_tag(const void *vx, void *dst, int64_t nrows, int64_t ncols, \
                                                   void *stream) {                                     \
    dequantize_block_nvfp4<dst_c_type><<<(unsigned int)(nrows * ncols / QK_NVFP4), WARP_SIZE, 0,        \
                                         static_cast<cudaStream_t>(stream)>>>(vx, (dst_c_type *)dst);  \
  }

template <typename dst_t, void (*dequantize)(const void *, const int64_t, dst_t *, const int)>
static __global__ void dequantize_superblocks(const void *__restrict__ vx, dst_t *__restrict__ yy) {
  dequantize(vx, blockIdx.x, yy + blockIdx.x * QK_K, threadIdx.x);
}

#define DEQUANTIZE_IQ_LAUNCHER(tag, dst_tag, dst_c_type)                                                         \
  extern "C" void launch_dequantize_##tag##_##dst_tag(const void *vx, void *dst, int64_t nrows, int64_t ncols,  \
                                                      void *stream) {                                          \
    dequantize_superblocks<dst_c_type, dequantize_##tag<dst_c_type>>                                           \
        <<<(unsigned int)(nrows * ncols / QK_K), WARP_SIZE, 0, static_cast<cudaStream_t>(stream)>>>(          \
            vx, (dst_c_type *)dst);                                                                           \
  }

#define DEQUANTIZE_IQ1_M_LAUNCHER(dst_tag, dst_c_type)                                                  \
  extern "C" void launch_dequantize_iq1_m_##dst_tag(const void *vx, void *dst, int64_t nrows, int64_t ncols, void *stream) { \
    const int64_t nblocks = nrows * ncols / QK_K;                                                      \
    dequantize_block_iq1_m<dst_c_type>                                                                 \
        <<<(unsigned int)nblocks, WARP_SIZE, 0, static_cast<cudaStream_t>(stream)>>>(vx, (dst_c_type *)dst); \
  }

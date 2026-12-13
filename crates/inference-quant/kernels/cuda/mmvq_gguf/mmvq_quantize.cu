#include "mmvq_gguf.cuh"
#include "mmvq_tc_act.cuh"

// Padding-aware BF16/F16/F32 -> Q8_1 quantize kernels.

// input rows mmvq_tc.cuh's activation layout holds (the mma's B columns)
#define MMVQ_TC_QUANTIZE_ROWS 8

extern "C" __global__ void
mmvq_gguf_quantize_q8_1_bf16(const __nv_bfloat16 *__restrict__ x,
                             void *__restrict__ vy, const int kx,
                             const int kx_padded) {
  const int ix = blockDim.x * blockIdx.x + threadIdx.x;
  if (ix >= kx_padded) {
    return;
  }
  const int iy = blockDim.y * blockIdx.y + threadIdx.y;
  const int i_padded = iy * kx_padded + ix;

  block_q8_1 *y = (block_q8_1 *)vy;
  const int ib = i_padded / QK8_1;
  const int iqs = i_padded % QK8_1;

  const float xi = (ix < kx) ? __bfloat162float(x[iy * kx + ix]) : 0.0f;
  float amax = fabsf(xi);
  float sum = xi;

  amax = warp_reduce_max_f32(amax);
  sum = warp_reduce_sum_f32(sum);

  const float d = amax / 127.0f;
  const int8_t q = (amax == 0.0f) ? 0 : (int8_t)roundf(xi / d);

  y[ib].qs[iqs] = q;

  if (iqs > 0) {
    return;
  }
  reinterpret_cast<half &>(y[ib].ds.x) = (half)d;
  reinterpret_cast<half &>(y[ib].ds.y) = (half)sum;
}

extern "C" __global__ void
mmvq_gguf_quantize_q8_1_f16(const half *__restrict__ x, void *__restrict__ vy,
                            const int kx, const int kx_padded) {
  const int ix = blockDim.x * blockIdx.x + threadIdx.x;
  if (ix >= kx_padded) {
    return;
  }
  const int iy = blockDim.y * blockIdx.y + threadIdx.y;
  const int i_padded = iy * kx_padded + ix;

  block_q8_1 *y = (block_q8_1 *)vy;
  const int ib = i_padded / QK8_1;
  const int iqs = i_padded % QK8_1;

  const float xi = (ix < kx) ? __half2float(x[iy * kx + ix]) : 0.0f;
  float amax = fabsf(xi);
  float sum = xi;

  amax = warp_reduce_max_f32(amax);
  sum = warp_reduce_sum_f32(sum);

  const float d = amax / 127.0f;
  const int8_t q = (amax == 0.0f) ? 0 : (int8_t)roundf(xi / d);

  y[ib].qs[iqs] = q;

  if (iqs > 0) {
    return;
  }
  reinterpret_cast<half &>(y[ib].ds.x) = (half)d;
  reinterpret_cast<half &>(y[ib].ds.y) = (half)sum;
}

extern "C" __global__ void
mmvq_gguf_quantize_q8_1_f32(const float *__restrict__ x, void *__restrict__ vy,
                            const int kx, const int kx_padded) {
  const int ix = blockDim.x * blockIdx.x + threadIdx.x;
  if (ix >= kx_padded) {
    return;
  }
  const int iy = blockDim.y * blockIdx.y + threadIdx.y;
  const int i_padded = iy * kx_padded + ix;

  block_q8_1 *y = (block_q8_1 *)vy;
  const int ib = i_padded / QK8_1;
  const int iqs = i_padded % QK8_1;

  const float xi = (ix < kx) ? x[iy * kx + ix] : 0.0f;
  float amax = fabsf(xi);
  float sum = xi;

  amax = warp_reduce_max_f32(amax);
  sum = warp_reduce_sum_f32(sum);

  const float d = amax / 127.0f;
  const int8_t q = (amax == 0.0f) ? 0 : (int8_t)roundf(xi / d);

  y[ib].qs[iqs] = q;

  if (iqs > 0) {
    return;
  }
  reinterpret_cast<half &>(y[ib].ds.x) = (half)d;
  reinterpret_cast<half &>(y[ib].ds.y) = (half)sum;
}

// Rows past num_rows take each row's residual: its own scale, a zero sum (the main block's sum is the exact one).
extern "C" __global__ void
mmvq_gguf_quantize_q8_1_res_f32(const float *__restrict__ x, void *__restrict__ vy,
                                const int kx, const int kx_padded, const int num_rows) {
  const int ix = blockDim.x * blockIdx.x + threadIdx.x;
  if (ix >= kx_padded) {
    return;
  }
  const int iy = blockDim.y * blockIdx.y + threadIdx.y;
  const int i_padded = iy * kx_padded + ix;
  const int i_lo = (iy + num_rows) * kx_padded + ix;

  block_q8_1 *y = (block_q8_1 *)vy;
  const int ib = i_padded / QK8_1;
  const int ib_lo = i_lo / QK8_1;
  const int iqs = i_padded % QK8_1;

  const float xi = (ix < kx) ? x[iy * kx + ix] : 0.0f;
  float amax = warp_reduce_max_f32(fabsf(xi));
  const float sum = warp_reduce_sum_f32(xi);

  const float d = amax / 127.0f;
  const int8_t q = (amax == 0.0f) ? 0 : (int8_t)roundf(xi / d);
  y[ib].qs[iqs] = q;

  const float r = xi - q * __half2float(__float2half(d));
  const float amax_r = warp_reduce_max_f32(fabsf(r));
  const float d_r = amax_r / 127.0f;
  y[ib_lo].qs[iqs] = (amax_r == 0.0f) ? 0 : (int8_t)roundf(r / d_r);

  if (iqs > 0) {
    return;
  }
  reinterpret_cast<half &>(y[ib].ds.x) = (half)d;
  reinterpret_cast<half &>(y[ib].ds.y) = (half)sum;
  reinterpret_cast<half &>(y[ib_lo].ds.x) = (half)d_r;
  reinterpret_cast<half &>(y[ib_lo].ds.y) = (half)0.0f;
}

// Quantize launchers.

extern "C" void launch_mmvq_gguf_quantize_q8_1_bf16(const void *x, void *vy,
                                                    int kx, int kx_padded,
                                                    int num_rows,
                                                    void *stream) {
  const int num_blocks_x =
      (kx_padded + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
  dim3 grid(num_blocks_x, num_rows, 1);
  dim3 block(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  mmvq_gguf_quantize_q8_1_bf16<<<grid, block, 0, s>>>((const __nv_bfloat16 *)x,
                                                      vy, kx, kx_padded);
}

extern "C" void launch_mmvq_gguf_quantize_q8_1_f16(const void *x, void *vy,
                                                   int kx, int kx_padded,
                                                   int num_rows, void *stream) {
  const int num_blocks_x =
      (kx_padded + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
  dim3 grid(num_blocks_x, num_rows, 1);
  dim3 block(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  mmvq_gguf_quantize_q8_1_f16<<<grid, block, 0, s>>>((const half *)x, vy, kx,
                                                     kx_padded);
}

extern "C" void launch_mmvq_gguf_quantize_q8_1_f32(const void *x, void *vy,
                                                   int kx, int kx_padded,
                                                   int num_rows, void *stream) {
  const int num_blocks_x =
      (kx_padded + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
  dim3 grid(num_blocks_x, num_rows, 1);
  dim3 block(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  mmvq_gguf_quantize_q8_1_f32<<<grid, block, 0, s>>>((const float *)x, vy, kx,
                                                     kx_padded);
}

extern "C" void launch_mmvq_gguf_quantize_q8_1_res_f32(const void *x, void *vy,
                                                       int kx, int kx_padded,
                                                       int num_rows, void *stream) {
  const int num_blocks_x =
      (kx_padded + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
  dim3 grid(num_blocks_x, num_rows, 1);
  dim3 block(CUDA_QUANTIZE_BLOCK_SIZE, 1, 1);
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  mmvq_gguf_quantize_q8_1_res_f32<<<grid, block, 0, s>>>((const float *)x, vy, kx,
                                                         kx_padded, num_rows);
}

// A grouped MoE matvec's plan from its pairs' expert ids: groups[0] distinct experts, then the experts (ascending),
// each one's start in the pair list and the end, then the pairs by expert (ascending within one).
extern "C" __global__ void mmvq_moe_group_pairs(const uint32_t *__restrict__ ids, const int n_pairs,
                                                const int n_experts, int *__restrict__ groups) {
  __shared__ int counts[MMVQ_MOE_GROUP_MAX_EXPERTS];
  __shared__ int start[MMVQ_MOE_GROUP_MAX_EXPERTS];
  for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
    counts[e] = 0;
  }
  __syncthreads();
  for (int p = threadIdx.x; p < n_pairs; p += blockDim.x) {
    atomicAdd(&counts[ids[p]], 1);
  }
  __syncthreads();
  int *experts = groups + 1;
  int *offsets = groups + 1 + n_pairs;
  int *pairs = groups + 2 + 2 * n_pairs;
  // the first warp scans the experts in order, each lane a contiguous run of them
  if (threadIdx.x < WARP_SIZE) {
    const int lane = threadIdx.x;
    const int per = (n_experts + WARP_SIZE - 1) / WARP_SIZE;
    const int e0 = min(n_experts, lane * per);
    const int e1 = min(n_experts, e0 + per);
    int used = 0;
    int rows = 0;
    for (int e = e0; e < e1; ++e) {
      used += counts[e] > 0;
      rows += counts[e];
    }
    int slot = used;
    int at = rows;
#pragma unroll
    for (int d = 1; d < WARP_SIZE; d <<= 1) {
      const int s = __shfl_up_sync(0xffffffffu, slot, d);
      const int a = __shfl_up_sync(0xffffffffu, at, d);
      if (lane >= d) {
        slot += s;
        at += a;
      }
    }
    slot -= used;
    at -= rows;
    for (int e = e0; e < e1; ++e) {
      if (counts[e] > 0) {
        experts[slot] = e;
        offsets[slot] = at;
        start[e] = at;
        ++slot;
        at += counts[e];
      }
    }
    if (lane == WARP_SIZE - 1) {
      offsets[slot] = at;
      groups[0] = slot;
    }
  }
  __syncthreads();
  // a pair's place among its expert's: the earlier pairs on that expert
  for (int p = threadIdx.x; p < n_pairs; p += blockDim.x) {
    const uint32_t e = ids[p];
    int rank = 0;
    for (int q = 0; q < p; ++q) {
      rank += ids[q] == e;
    }
    pairs[start[e] + rank] = p;
  }
}

extern "C" void launch_mmvq_moe_group_pairs(const void *ids, int n_pairs, int n_experts, int *groups,
                                            void *stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  mmvq_moe_group_pairs<<<1, CUDA_QUANTIZE_BLOCK_SIZE, 0, s>>>((const uint32_t *)ids, n_pairs, n_experts, groups);
}

// mmvq_tc.cuh's activation layout, the mma's B side ready to load: for each 32-value block, an int2 per lane (lane
// 4r + t holds input row r's values 4t..4t+3 and 16+4t..16+4t+3), then after every block the 8 rows' scales, so a
// warp reads a block's fragments as 256 contiguous bytes. Rows past num_rows are zero.
template <typename src_t> static __device__ __forceinline__ float tc_quantize_load(src_t v) { return (float)v; }
template <> __device__ __forceinline__ float tc_quantize_load<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}
template <> __device__ __forceinline__ float tc_quantize_load<half>(half v) { return __half2float(v); }

template <typename src_t>
static __global__ void mmvq_tc_quantize(const src_t *__restrict__ x, void *__restrict__ vy, const int kx,
                                        const int num_rows) {
  const int ib = blockIdx.x;
  const int row = threadIdx.y;
  const int k = threadIdx.x;
  const int nb = gridDim.x;
  const int col = ib * QK8_1 + k;
  // each 8-row half of the rows in its own layout, the second right after the first
  const int input_row = blockIdx.y * MMVQ_TC_QUANTIZE_ROWS + row;
  vy = (char *)vy + (int64_t)blockIdx.y * nb * MMVQ_TC_ACT_HALF_BLOCK_BYTES;
  const float xi =
      (input_row < num_rows && col < kx) ? tc_quantize_load(x[(int64_t)input_row * kx + col]) : 0.0f;
  const float amax = warp_reduce_max_f32(fabsf(xi));
  const float d = amax / 127.0f;
  __shared__ int8_t q[MMVQ_TC_QUANTIZE_ROWS][QK8_1];
  const int8_t qi = amax == 0.0f ? 0 : (int8_t)roundf(xi / d);
  q[row][k] = qi;
  // the block's row sums, which the matvec scales by a table offset (IQ4_KS's upper table half is the lower plus 4)
  const int sum = __reduce_add_sync(0xffffffffu, (int)qi);
  int2 *qs = (int2 *)vy;
  half *ds = (half *)(qs + (int64_t)nb * WARP_SIZE);
  int16_t *ss = (int16_t *)(ds + (int64_t)nb * MMVQ_TC_QUANTIZE_ROWS);
  if (k == 0) {
    ds[ib * MMVQ_TC_QUANTIZE_ROWS + row] = __float2half(d);
    ss[ib * MMVQ_TC_QUANTIZE_ROWS + row] = (int16_t)sum;
  }
  __syncthreads();
  if (row == 0) {
    const int r = k >> 2;
    const int t = k & 3;
    qs[(int64_t)ib * WARP_SIZE + k] = make_int2(*(const int *)&q[r][4 * t], *(const int *)&q[r][16 + 4 * t]);
  }
}

template <typename src_t>
static void launch_mmvq_tc_quantize(const void *x, void *vy, int kx, int num_rows, void *stream) {
  const dim3 grid((kx + QK8_1 - 1) / QK8_1, (num_rows + MMVQ_TC_QUANTIZE_ROWS - 1) / MMVQ_TC_QUANTIZE_ROWS, 1);
  const dim3 block(QK8_1, MMVQ_TC_QUANTIZE_ROWS, 1);
  mmvq_tc_quantize<src_t><<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>((const src_t *)x, vy, kx,
                                                                                 num_rows);
}

extern "C" void launch_mmvq_tc_quantize_bf16(const void *x, void *vy, int kx, int num_rows, void *stream) {
  launch_mmvq_tc_quantize<__nv_bfloat16>(x, vy, kx, num_rows, stream);
}
extern "C" void launch_mmvq_tc_quantize_f16(const void *x, void *vy, int kx, int num_rows, void *stream) {
  launch_mmvq_tc_quantize<half>(x, vy, kx, num_rows, stream);
}
extern "C" void launch_mmvq_tc_quantize_f32(const void *x, void *vy, int kx, int num_rows, void *stream) {
  launch_mmvq_tc_quantize<float>(x, vy, kx, num_rows, stream);
}

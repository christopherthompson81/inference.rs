// A clustered head's probes (FlashHead): each activation row's `probes` best clusters by centroid score, as one bit a
// row in `flags` (cleared first), by a 4-pass radix select of the p-th largest score (ties at it all probed); and the
// -inf fill of the logits the clusters' matvec then writes.
#include "cuda_bf16.h"
#include "cuda_fp16.h"
#include <math.h>
#include <stdint.h>

#define SELECT_THREADS 1024
#define FILL_THREADS 256

template <typename T> static __device__ __forceinline__ float to_f32(T v) { return (float)v; }
template <> __device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <> __device__ __forceinline__ float to_f32<half>(half v) { return __half2float(v); }

// larger float, larger key
static __device__ __forceinline__ uint32_t order_key(float f) {
  const uint32_t b = __float_as_uint(f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

template <typename T>
static __global__ void __launch_bounds__(SELECT_THREADS, 1)
    cluster_select(const T *__restrict__ scores, uint32_t *__restrict__ flags, const int clusters, const int probes) {
  __shared__ uint32_t hist[256];
  __shared__ uint32_t prefix, mask, remaining;
  const int row = blockIdx.x;
  const T *s = scores + (int64_t)row * clusters;
  if (threadIdx.x == 0) {
    prefix = 0;
    mask = 0;
    remaining = probes;
  }
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += SELECT_THREADS) {
      hist[i] = 0;
    }
    __syncthreads();
    const uint32_t p = prefix, m = mask;
    for (int c = threadIdx.x; c < clusters; c += SELECT_THREADS) {
      const uint32_t key = order_key(to_f32(s[c]));
      if ((key & m) == p) {
        atomicAdd(&hist[(key >> shift) & 255u], 1u);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      uint32_t above = 0;
      int bin = 255;
      for (; bin > 0; --bin) {
        if (above + hist[bin] >= remaining) {
          break;
        }
        above += hist[bin];
      }
      remaining -= above;
      prefix |= (uint32_t)bin << shift;
      mask |= 255u << shift;
    }
    __syncthreads();
  }
  const uint32_t threshold = prefix;
  for (int c = threadIdx.x; c < clusters; c += SELECT_THREADS) {
    if (order_key(to_f32(s[c])) >= threshold) {
      atomicOr(&flags[c], 1u << row);
    }
  }
}

// scores (rows, clusters) of dtype 0 f32, 1 bf16, 2 f16; rows at most 32
extern "C" void launch_cluster_select(const void *scores, int dtype, void *flags, int rows, int clusters, int probes,
                                      void *stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  cudaMemsetAsync(flags, 0, (size_t)clusters * sizeof(uint32_t), s);
  uint32_t *f = (uint32_t *)flags;
  if (dtype == 1) {
    cluster_select<__nv_bfloat16><<<rows, SELECT_THREADS, 0, s>>>((const __nv_bfloat16 *)scores, f, clusters, probes);
  } else if (dtype == 2) {
    cluster_select<half><<<rows, SELECT_THREADS, 0, s>>>((const half *)scores, f, clusters, probes);
  } else {
    cluster_select<float><<<rows, SELECT_THREADS, 0, s>>>((const float *)scores, f, clusters, probes);
  }
}

template <typename T> static __global__ void fill_neg_inf(T *__restrict__ dst, const int64_t n, const T value) {
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
    dst[i] = value;
  }
}

// dtype as launch_cluster_select's
extern "C" void launch_fill_neg_inf(void *dst, int dtype, int64_t n, void *stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  const int64_t want = (n + FILL_THREADS - 1) / FILL_THREADS;
  const unsigned int blocks = (unsigned int)(want < 4096 ? want : 4096);
  if (dtype == 1) {
    fill_neg_inf<__nv_bfloat16><<<blocks, FILL_THREADS, 0, s>>>((__nv_bfloat16 *)dst, n, __float2bfloat16(-INFINITY));
  } else if (dtype == 2) {
    fill_neg_inf<half><<<blocks, FILL_THREADS, 0, s>>>((half *)dst, n, __float2half(-INFINITY));
  } else {
    fill_neg_inf<float><<<blocks, FILL_THREADS, 0, s>>>((float *)dst, n, -INFINITY);
  }
}

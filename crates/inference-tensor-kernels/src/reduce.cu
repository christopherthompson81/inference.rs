#include "cuda_utils.cuh"
#include <cmath>
#include <stdint.h>
#include <cuda/std/limits>

#define WARP_SIZE 32
const int BLOCK_SIZE = 1024;

// Helpers to initialize reduction identities for both floating-point and
// integer types. For floats we keep using +/-INFINITY, while for integers
// we use well-defined numeric_limits values instead of relying on casting
// +/-INFINITY to an integer type (which is undefined behaviour and has been
// observed to break on newer GPU architectures such as Blackwell).
template <typename T>
__device__ __forceinline__ T reduce_init_lowest() {
  // Default implementation is used for floating-point types (__half,
  // __nv_bfloat16, float, double). The conversion from -INFINITY (double)
  // to these types is well-defined and produces -inf.
  return -INFINITY;
}

template <typename T>
__device__ __forceinline__ T reduce_init_highest() {
  // Default implementation is used for floating-point types (__half,
  // __nv_bfloat16, float, double). The conversion from INFINITY (double)
  // to these types is well-defined and produces +inf.
  return INFINITY;
}

// Integer specializations – use numeric_limits instead of +/-INFINITY.
template <>
__device__ __forceinline__ int64_t reduce_init_lowest<int64_t>() {
  return ::cuda::std::numeric_limits<int64_t>::lowest();
}

template <>
__device__ __forceinline__ uint32_t reduce_init_lowest<uint32_t>() {
  return ::cuda::std::numeric_limits<uint32_t>::lowest();
}

template <>
__device__ __forceinline__ uint8_t reduce_init_lowest<uint8_t>() {
  return ::cuda::std::numeric_limits<uint8_t>::lowest();
}

template <>
__device__ __forceinline__ int64_t reduce_init_highest<int64_t>() {
  return ::cuda::std::numeric_limits<int64_t>::max();
}

template <>
__device__ __forceinline__ uint32_t reduce_init_highest<uint32_t>() {
  return ::cuda::std::numeric_limits<uint32_t>::max();
}

template <>
__device__ __forceinline__ uint8_t reduce_init_highest<uint8_t>() {
  return ::cuda::std::numeric_limits<uint8_t>::max();
}

// TODO: Maybe add some fast_sum_f16_f32 variant that not only accumulate in f32
// but also expect a f32 output so that this can be used for normalization e.g.
// in softmax.

// the type a sum accumulates in: f32 for f16 (an f16 running sum loses digits within a few hundred values)
template <typename T> struct sum_acc { using type = T; };
template <> struct sum_acc<__half> { using type = float; };

// Fast reduce sum kernel, this assumes that the dimensions to loop over are at
// the end, each block is responsible for populating one value in the output
// array. There are at most 1024 threads per block.
template <typename T>
__device__ void
fast_sum(const size_t src_numel, const size_t el_to_sum_per_block,
         const size_t num_dims, const size_t *info, const T *src, T *dst) {
  using acc_t = typename sum_acc<T>::type;
  const size_t *dims = info;
  const size_t *strides = info + num_dims;

  __shared__ acc_t shr[BLOCK_SIZE];
  size_t tid = threadIdx.x;
  size_t dst_id = blockIdx.x;

  shr[tid] = 0;
  // Elements summed in this block range from dst_id * el_to_sum_per_block
  // to (dst_id + 1) * el_to_sum_per_block.
  size_t start_idx = dst_id * el_to_sum_per_block;
  size_t stop_idx = min(start_idx + el_to_sum_per_block, src_numel);
  size_t idx = start_idx + tid;

  while (idx < stop_idx) {
    // TODO: Fast version for the contiguous case.
    size_t strided_i = get_strided_index(idx, num_dims, dims, strides);
    shr[tid] += static_cast<acc_t>(src[strided_i]);
    idx += blockDim.x;
  }

  // Parallel reduction, see the slides:
  // https://www.olcf.ornl.gov/wp-content/uploads/2019/12/05_Atomics_Reductions_Warp_Shuffle.pdf
  // https://stackoverflow.com/questions/66078814/is-cuda-atomicadd-operation-faster-than-launch-another-kernel-when-we-do-reduce
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    __syncthreads();
    if (tid < s)
      shr[tid] += shr[tid + s];
  }

  if (tid == 0)
    dst[dst_id] = static_cast<T>(shr[0]);
}

// Specialized vectorized fast_sum for bf16: 8 elements per float4 load
#if __CUDA_ARCH__ >= 800
__device__ void
fast_sum_bf16_vec(const size_t src_numel, const size_t el_to_sum_per_block,
                  const size_t num_dims, const size_t *info,
                  const __nv_bfloat16 *src, __nv_bfloat16 *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;

  size_t tid = threadIdx.x;
  size_t dst_id = blockIdx.x;
  size_t start_idx = dst_id * el_to_sum_per_block;
  size_t stop_idx = min(start_idx + el_to_sum_per_block, src_numel);

  float local_sum = 0.0f;

  if (is_contiguous(num_dims, dims, strides)) {
    // Round start up and stop down to float4-aligned boundaries
    const size_t vec_start = (start_idx + 7) / 8;
    const size_t vec_stop = stop_idx / 8;

    // Scalar head: elements before the first aligned float4
    size_t head_end = min(vec_start * 8, stop_idx);
    for (size_t i = start_idx + tid; i < head_end; i += blockDim.x) {
      local_sum += __bfloat162float(src[i]);
    }

    if (vec_start < vec_stop && is_aligned_16(src)) {
      const float4 *src4 = reinterpret_cast<const float4*>(src);
      for (size_t vi = vec_start + tid; vi < vec_stop; vi += blockDim.x) {
        float4 v = src4[vi];
        const __nv_bfloat16 *bp = reinterpret_cast<const __nv_bfloat16*>(&v);
        #pragma unroll
        for (int j = 0; j < 8; j++) {
          local_sum += __bfloat162float(bp[j]);
        }
      }
    } else {
      for (size_t i = head_end + tid; i < vec_stop * 8; i += blockDim.x) {
        local_sum += __bfloat162float(src[i]);
      }
    }

    // Scalar tail: elements after the last aligned float4
    size_t tail_start = vec_stop * 8;
    for (size_t i = tail_start + tid; i < stop_idx; i += blockDim.x) {
      local_sum += __bfloat162float(src[i]);
    }
  } else {
    size_t idx = start_idx + tid;
    while (idx < stop_idx) {
      size_t strided_i = get_strided_index(idx, num_dims, dims, strides);
      local_sum += __bfloat162float(src[strided_i]);
      idx += blockDim.x;
    }
  }

  // Warp-level reduction
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
    local_sum += __shfl_xor_sync(0xffffffff, local_sum, offset);

  __shared__ float shr[32];
  int warp_id = tid / WARP_SIZE;
  int lane_id = tid % WARP_SIZE;
  if (lane_id == 0) shr[warp_id] = local_sum;
  __syncthreads();

  int num_warps = blockDim.x / WARP_SIZE;
  if (tid < WARP_SIZE) {
    local_sum = (tid < num_warps) ? shr[tid] : 0.0f;
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
      local_sum += __shfl_xor_sync(0xffffffff, local_sum, offset);
    if (tid == 0) dst[dst_id] = __float2bfloat16(local_sum);
  }
}
#endif

static __device__ __forceinline__ float2 warp_reduce_sum(float2 a) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        a.x += __shfl_xor_sync(0xffffffff, a.x, mask, 32);
        a.y += __shfl_xor_sync(0xffffffff, a.y, mask, 32);
    }
    return a;
}

static __device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, mask, 32);
    }
    return x;
}

// LayerNorm implementation adapted from ggml, accumulation is made using f32.
// https://github.com/ggerganov/llama.cpp/blob/d59bd97065cd7ded6c4ecab54b1d5e0b1b11e318/ggml-cuda.cu#L477
template <typename T>
__device__ void layernorm(const T * x, T * dst, const T * alpha, const T * beta, const int ncols, const int block_size, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    float2 mean_var = make_float2(0.f, 0.f);

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[row*ncols + col];
        mean_var.x += xi;
        mean_var.y += xi * xi;
    }

    // sum up partial sums
    mean_var = warp_reduce_sum(mean_var);
    if (block_size > WARP_SIZE) {
        __shared__ float2 s_sum[32];
        int warp_id = threadIdx.x / WARP_SIZE;
        int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = mean_var;
        }
        __syncthreads();
        mean_var = s_sum[lane_id];
        mean_var = warp_reduce_sum(mean_var);
    }

    const float mean = mean_var.x / ncols;
    const float var = mean_var.y / ncols - mean * mean;
    const float inv_std = rsqrtf(var + eps);

    if (alpha == nullptr && beta == nullptr) {
      for (int col = tid; col < ncols; col += block_size) {
          float lhs = (static_cast<float>(x[row*ncols + col]) - mean) * inv_std;
          dst[row*ncols + col] = static_cast<T>(lhs);
      }
    }
    else if (alpha == nullptr && beta != nullptr) {
      for (int col = tid; col < ncols; col += block_size) {
          float b = static_cast<float>(beta[col]);
          float lhs = (static_cast<float>(x[row*ncols + col]) - mean) * inv_std;
          dst[row*ncols + col] = static_cast<T>(lhs + b);
      }
    }
    else if (alpha != nullptr && beta == nullptr) {
      for (int col = tid; col < ncols; col += block_size) {
          float a = static_cast<float>(alpha[col]);
          float lhs = (static_cast<float>(x[row*ncols + col]) - mean) * inv_std;
          dst[row*ncols + col] = static_cast<T>(lhs * a);
      }
    }
    else {
      for (int col = tid; col < ncols; col += block_size) {
          float a = static_cast<float>(alpha[col]);
          float b = static_cast<float>(beta[col]);
          float lhs = (static_cast<float>(x[row*ncols + col]) - mean) * inv_std;
          dst[row*ncols + col] = static_cast<T>(lhs * a + b);
      }
    }
}

// Softmax over the last dim. Each thread keeps a running max and the sum of exp(x - max) in ACC (online softmax), the
// block combines them, then writes exp(x - max) / sum. A row past one block's chunk splits across blocks: the stats
// kernel leaves a (max, sum) a chunk, the write kernel combines its row's chunks and writes its own.
template <typename ACC> __device__ __forceinline__ ACC softmax_exp(ACC v);
template <> __device__ __forceinline__ float softmax_exp<float>(float v) { return expf(v); }
template <> __device__ __forceinline__ double softmax_exp<double>(double v) { return exp(v); }

template <typename ACC> __device__ __forceinline__ void softmax_combine(ACC &m, ACC &s, const ACC m2, const ACC s2) {
  if (m2 == -INFINITY) {
    return;
  }
  if (m == -INFINITY) {
    m = m2;
    s = s2;
  } else if (m2 > m) {
    s = s * softmax_exp(m - m2) + s2;
    m = m2;
  } else {
    s += s2 * softmax_exp(m2 - m);
  }
}

template <typename ACC> __device__ __forceinline__ void softmax_block_reduce(ACC &m, ACC &s) {
  __shared__ ACC shared_m[32];
  __shared__ ACC shared_s[32];
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    softmax_combine(m, s, __shfl_xor_sync(0xffffffff, m, mask, 32), __shfl_xor_sync(0xffffffff, s, mask, 32));
  }
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  if (lane == 0) {
    shared_m[warp] = m;
    shared_s[warp] = s;
  }
  __syncthreads();
  if (warp == 0) {
    const int warps = (blockDim.x + 31) / 32;
    m = lane < warps ? shared_m[lane] : static_cast<ACC>(-INFINITY);
    s = lane < warps ? shared_s[lane] : static_cast<ACC>(0);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      softmax_combine(m, s, __shfl_xor_sync(0xffffffff, m, mask, 32), __shfl_xor_sync(0xffffffff, s, mask, 32));
    }
    if (lane == 0) {
      shared_m[0] = m;
      shared_s[0] = s;
    }
  }
  __syncthreads();
  m = shared_m[0];
  s = shared_s[0];
}

// 16 bytes of T: rows whose span starts 16-byte aligned load whole vectors, the tail one element at a time
template <typename T> struct alignas(16) softmax_vec {
  static constexpr int N = 16 / sizeof(T);
  T v[N];
};

template <typename T> __device__ __forceinline__ bool softmax_aligned(const T *p) {
  return reinterpret_cast<uintptr_t>(p) % 16 == 0;
}

template <typename T, typename ACC>
__device__ __forceinline__ void softmax_stats(const T *x, const int64_t begin, const int64_t end, ACC &m, ACC &s) {
  using Vec = softmax_vec<T>;
  constexpr int N = Vec::N;
  m = -INFINITY;
  s = 0;
  int64_t tail = begin;
  if (softmax_aligned(x + begin)) {
    const int64_t vecs = (end - begin) / N;
    const Vec *xv = reinterpret_cast<const Vec *>(x + begin);
    for (int64_t i = threadIdx.x; i < vecs; i += blockDim.x) {
      const Vec v = xv[i];
      ACC vm = static_cast<ACC>(v.v[0]);
#pragma unroll
      for (int k = 1; k < N; ++k) {
        vm = max(vm, static_cast<ACC>(v.v[k]));
      }
      if (vm == -INFINITY) {
        continue;
      }
      ACC vs = 0;
#pragma unroll
      for (int k = 0; k < N; ++k) {
        vs += softmax_exp(static_cast<ACC>(v.v[k]) - vm);
      }
      softmax_combine(m, s, vm, vs);
    }
    tail = begin + vecs * N;
  }
  for (int64_t i = tail + threadIdx.x; i < end; i += blockDim.x) {
    const ACC v = static_cast<ACC>(x[i]);
    if (v > m) {
      s = s * softmax_exp(m - v) + 1;
      m = v;
    } else if (m != -INFINITY) {
      s += softmax_exp(v - m);
    }
  }
  softmax_block_reduce(m, s);
}

template <typename T, typename ACC>
__device__ __forceinline__ void softmax_write(const T *x, T *dst, const int64_t begin, const int64_t end, const ACC m,
                                              const ACC s) {
  using Vec = softmax_vec<T>;
  constexpr int N = Vec::N;
  const ACC inv = static_cast<ACC>(1) / s;
  int64_t tail = begin;
  if (softmax_aligned(x + begin) && softmax_aligned(dst + begin)) {
    const int64_t vecs = (end - begin) / N;
    const Vec *xv = reinterpret_cast<const Vec *>(x + begin);
    Vec *dv = reinterpret_cast<Vec *>(dst + begin);
    for (int64_t i = threadIdx.x; i < vecs; i += blockDim.x) {
      const Vec v = xv[i];
      Vec o;
#pragma unroll
      for (int k = 0; k < N; ++k) {
        o.v[k] = static_cast<T>(softmax_exp(static_cast<ACC>(v.v[k]) - m) * inv);
      }
      dv[i] = o;
    }
    tail = begin + vecs * N;
  }
  for (int64_t i = tail + threadIdx.x; i < end; i += blockDim.x) {
    dst[i] = static_cast<T>(softmax_exp(static_cast<ACC>(x[i]) - m) * inv);
  }
}

// a block a row
template <typename T, typename ACC> __device__ void softmax_rows(const T *x, T *dst, const int ncols) {
  const int64_t begin = static_cast<int64_t>(blockIdx.x) * ncols;
  ACC m, s;
  softmax_stats(x, begin, begin + ncols, m, s);
  softmax_write(x, dst, begin, begin + ncols, m, s);
}

// grid (chunks, rows): stats[row][chunk] = (max, sum)
template <typename T, typename ACC>
__device__ void softmax_chunk_stats(const T *x, ACC *stats, const int ncols, const int chunk) {
  const int64_t row = static_cast<int64_t>(blockIdx.y) * ncols;
  const int c0 = blockIdx.x * chunk;
  ACC m, s;
  softmax_stats(x, row + c0, row + min(c0 + chunk, ncols), m, s);
  if (threadIdx.x == 0) {
    const int64_t at = (static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x) * 2;
    stats[at] = m;
    stats[at + 1] = s;
  }
}

template <typename T, typename ACC>
__device__ void softmax_chunk_write(const T *x, const ACC *stats, T *dst, const int ncols, const int chunk) {
  const ACC *row_stats = stats + static_cast<int64_t>(blockIdx.y) * gridDim.x * 2;
  ACC m = -INFINITY;
  ACC s = 0;
  for (int c = threadIdx.x; c < gridDim.x; c += blockDim.x) {
    softmax_combine(m, s, row_stats[2 * c], row_stats[2 * c + 1]);
  }
  softmax_block_reduce(m, s);
  const int64_t row = static_cast<int64_t>(blockIdx.y) * ncols;
  const int c0 = blockIdx.x * chunk;
  softmax_write(x, dst, row + c0, row + min(c0 + chunk, ncols), m, s);
}

template <typename T>
__device__ void
fast_max(const size_t src_numel, const size_t el_to_sum_per_block,
         const size_t num_dims, const size_t *info, const T *src, T *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;

  __shared__ T shr[BLOCK_SIZE];
  size_t tid = threadIdx.x;
  size_t dst_id = blockIdx.x;

  // Initialize with the lowest representable value for T so that the first
  // comparison in the reduction always picks a real element.
  shr[tid] = reduce_init_lowest<T>();
  // Elements summed in this block range from dst_id * el_to_sum_per_block
  // to (dst_id + 1) * el_to_sum_per_block.
  size_t start_idx = dst_id * el_to_sum_per_block;
  size_t stop_idx = min(start_idx + el_to_sum_per_block, src_numel);
  size_t idx = start_idx + tid;

  // contiguous rows skip the per-element index divides (a 200K-wide row took ~10x the sum)
  T acc = shr[tid];
  if (is_contiguous(num_dims, dims, strides)) {
    for (; idx < stop_idx; idx += blockDim.x)
      acc = maxg(acc, src[idx]);
  } else {
    for (; idx < stop_idx; idx += blockDim.x)
      acc = maxg(acc, src[get_strided_index(idx, num_dims, dims, strides)]);
  }
  shr[tid] = acc;

  // Parallel reduction, see the slides:
  // https://www.olcf.ornl.gov/wp-content/uploads/2019/12/05_Atomics_Reductions_Warp_Shuffle.pdf
  // https://stackoverflow.com/questions/66078814/is-cuda-atomicadd-operation-faster-than-launch-another-kernel-when-we-do-reduce
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    __syncthreads();
    if (tid < s)
      shr[tid] = maxg(shr[tid], shr[tid + s]);
  }

  if (tid == 0)
    dst[dst_id] = shr[0];
}

template <typename T>
__device__ void
fast_min(const size_t src_numel, const size_t el_to_sum_per_block,
         const size_t num_dims, const size_t *info, const T *src, T *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;

  __shared__ T shr[BLOCK_SIZE];
  size_t tid = threadIdx.x;
  size_t dst_id = blockIdx.x;

  // Initialize with the highest representable value for T so that the first
  // comparison in the reduction always picks a real element.
  shr[tid] = reduce_init_highest<T>();
  // Elements summed in this block range from dst_id * el_to_sum_per_block
  // to (dst_id + 1) * el_to_sum_per_block.
  size_t start_idx = dst_id * el_to_sum_per_block;
  size_t stop_idx = min(start_idx + el_to_sum_per_block, src_numel);
  size_t idx = start_idx + tid;

  // contiguous rows skip the per-element index divides (a 200K-wide row took ~10x the sum)
  T acc = shr[tid];
  if (is_contiguous(num_dims, dims, strides)) {
    for (; idx < stop_idx; idx += blockDim.x)
      acc = ming(acc, src[idx]);
  } else {
    for (; idx < stop_idx; idx += blockDim.x)
      acc = ming(acc, src[get_strided_index(idx, num_dims, dims, strides)]);
  }
  shr[tid] = acc;

  // Parallel reduction, see the slides:
  // https://www.olcf.ornl.gov/wp-content/uploads/2019/12/05_Atomics_Reductions_Warp_Shuffle.pdf
  // https://stackoverflow.com/questions/66078814/is-cuda-atomicadd-operation-faster-than-launch-another-kernel-when-we-do-reduce
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    __syncthreads();
    if (tid < s)
      shr[tid] = ming(shr[tid], shr[tid + s]);
  }

  if (tid == 0)
    dst[dst_id] = shr[0];
}

template <typename T>
__device__ void
fast_argmax(const size_t src_numel, const size_t el_to_sum_per_block,
         const size_t num_dims, const size_t *info, const T *src, uint32_t *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;

  __shared__ T shr[BLOCK_SIZE];
  __shared__ uint32_t shr_index[BLOCK_SIZE];
  size_t tid = threadIdx.x;
  size_t dst_id = blockIdx.x;

  // For floating types this uses -inf; for integer types we use the lowest
  // representable value instead of casting -INFINITY to an integer.
  shr[tid] = reduce_init_lowest<T>();
  shr_index[tid] = 0xFFFFFFFF;
  bool not_set = true;
  // Elements summed in this block range from dst_id * el_to_sum_per_block
  // to (dst_id + 1) * el_to_sum_per_block.
  size_t start_idx = dst_id * el_to_sum_per_block;
  size_t stop_idx = min(start_idx + el_to_sum_per_block, src_numel);
  size_t idx = start_idx + tid;

  while (idx < stop_idx) {
    // TODO: Fast version for the contiguous case.
    size_t strided_i = get_strided_index(idx, num_dims, dims, strides);
    if (not_set || src[strided_i] > shr[tid]) {
      shr[tid] = src[strided_i];
      // Assume that the reduction takes place over the last dimension which is contiguous.
      shr_index[tid] = idx % dims[num_dims - 1];
      not_set = false;
    }
    idx += blockDim.x;
  }

  // Parallel reduction, see the slides:
  // https://www.olcf.ornl.gov/wp-content/uploads/2019/12/05_Atomics_Reductions_Warp_Shuffle.pdf
  // https://stackoverflow.com/questions/66078814/is-cuda-atomicadd-operation-faster-than-launch-another-kernel-when-we-do-reduce
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    __syncthreads();
    if (tid < s && shr[tid + s] > shr[tid]) {
      shr[tid] = shr[tid + s];
      shr_index[tid] = shr_index[tid + s];
    }
  }

  if (tid == 0)
    dst[dst_id] = shr_index[0];
}

#define FAST_OP(TYPENAME, MIN_NAME, MAX_NAME, ARGMAX_NAME, SUM_NAME) \
  extern "C" __global__ void ARGMAX_NAME(                                     \
      const size_t src_numel, const size_t el_to_sum_per_block,                \
      const size_t num_dims, const size_t *info, const TYPENAME *src,          \
      uint32_t *dst) {                                                         \
    fast_argmax(src_numel, el_to_sum_per_block, num_dims, info, src, dst);     \
  }                                                                            \
  extern "C" __global__ void MIN_NAME(                                         \
      const size_t src_numel, const size_t el_to_sum_per_block,                \
      const size_t num_dims, const size_t *info, const TYPENAME *src,          \
      TYPENAME *dst) {                                                         \
    fast_min(src_numel, el_to_sum_per_block, num_dims, info, src, dst);        \
  }                                                                            \
  extern "C" __global__ void MAX_NAME(                                         \
      const size_t src_numel, const size_t el_to_sum_per_block,                \
      const size_t num_dims, const size_t *info, const TYPENAME *src,          \
      TYPENAME *dst) {                                                         \
    fast_max(src_numel, el_to_sum_per_block, num_dims, info, src, dst);        \
  }                                                                            \
  extern "C" __global__ void SUM_NAME(                                         \
      const size_t src_numel, const size_t el_to_sum_per_block,                \
      const size_t num_dims, const size_t *info, const TYPENAME *src,          \
      TYPENAME *dst) {                                                         \
    fast_sum(src_numel, el_to_sum_per_block, num_dims, info, src, dst);        \
  }

#define SOFTMAX_OP(TYPENAME, ACC_TYPENAME, SUFFIX) \
  extern "C" __global__ void softmax_##SUFFIX(const TYPENAME *src, TYPENAME *dst, const int n_cols) {                 \
    softmax_rows<TYPENAME, ACC_TYPENAME>(src, dst, n_cols);                                                          \
  }                                                                                                                  \
  extern "C" __global__ void softmax_stats_##SUFFIX(const TYPENAME *src, ACC_TYPENAME *stats, const int n_cols,      \
                                                    const int chunk) {                                              \
    softmax_chunk_stats<TYPENAME, ACC_TYPENAME>(src, stats, n_cols, chunk);                                          \
  }                                                                                                                  \
  extern "C" __global__ void softmax_write_##SUFFIX(const TYPENAME *src, const ACC_TYPENAME *stats, TYPENAME *dst,   \
                                                    const int n_cols, const int chunk) {                            \
    softmax_chunk_write<TYPENAME, ACC_TYPENAME>(src, stats, dst, n_cols, chunk);                                     \
  }

// RMS norm over the last dim of a (batch, heads, seq, dim) view read through its strides, a row a block, sums in f32.
// `round_normed` follows transformers: the normalized value cast to the activation dtype before the weight scales it,
// with a correctly rounded 1 / sqrt (rsqrtf's approximation flips some of those casts).
template <typename T> __device__ __forceinline__ float rms_to_float(T v) { return static_cast<float>(v); }
template <> __device__ __forceinline__ float rms_to_float<__half>(__half v) { return __half2float(v); }
#if __CUDA_ARCH__ >= 800
template <> __device__ __forceinline__ float rms_to_float<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
#endif
template <typename T> __device__ __forceinline__ T rms_from_float(float v) { return static_cast<T>(v); }
template <> __device__ __forceinline__ __half rms_from_float<__half>(float v) { return __float2half(v); }
#if __CUDA_ARCH__ >= 800
template <> __device__ __forceinline__ __nv_bfloat16 rms_from_float<__nv_bfloat16>(float v) { return __float2bfloat16(v); }
#endif

template <typename T> struct alignas(16) rms_vec8 { T data[8]; };

__device__ __forceinline__ float rms_block_sum(float value, float *warp_sums) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  for (int offset = 16; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  if (lane == 0) {
    warp_sums[warp] = value;
  }
  __syncthreads();
  const int num_warps = (blockDim.x + 31) >> 5;
  value = threadIdx.x < num_warps ? warp_sums[lane] : 0.0f;
  if (warp == 0) {
    for (int offset = 16; offset > 0; offset >>= 1) {
      value += __shfl_down_sync(0xffffffffu, value, offset);
    }
  }
  if (threadIdx.x == 0) {
    warp_sums[0] = value;
  }
  __syncthreads();
  return warp_sums[0];
}

__device__ __forceinline__ float rms_inv(const bool round_normed, const float mean_square) {
  return round_normed ? __fdiv_rn(1.0f, __fsqrt_rn(mean_square)) : rsqrtf(mean_square);
}

template <typename T>
__device__ __forceinline__ float rms_scaled(const float x, const float inv_rms, const float weight,
                                            const bool round_normed) {
  if (!round_normed) {
    return x * inv_rms * weight;
  }
  const float normed = rms_to_float(rms_from_float<T>(x * inv_rms));
  return rms_to_float(rms_from_float<T>(normed * weight));
}

template <typename T>
__device__ void rmsnorm_strided(const T *__restrict__ x, const T *__restrict__ weight, T *__restrict__ dst,
                                const int64_t stride_b, const int64_t stride_h, const int64_t stride_s,
                                const int64_t stride_d, const int heads, const int seq_len, const int head_dim,
                                const float eps, const bool round_normed) {
  __shared__ float reduce[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int seq = row % seq_len;
  const int tmp = row / seq_len;
  const int64_t base = static_cast<int64_t>(tmp / heads) * stride_b + static_cast<int64_t>(tmp % heads) * stride_h +
                       static_cast<int64_t>(seq) * stride_s;
  const int64_t out = static_cast<int64_t>(row) * head_dim;
  float sum = 0.0f;
  for (int col = tid; col < head_dim; col += blockDim.x) {
    const float v = rms_to_float(x[base + col * stride_d]);
    sum += v * v;
  }
  const float inv_rms = rms_inv(round_normed, rms_block_sum(sum, reduce) / static_cast<float>(head_dim) + eps);
  for (int col = tid; col < head_dim; col += blockDim.x) {
    dst[out + col] = rms_from_float<T>(
        rms_scaled<T>(rms_to_float(x[base + col * stride_d]), inv_rms, rms_to_float(weight[col]), round_normed));
  }
}

// rows of unit stride whose bases and length are multiples of 8 elements: 16-byte loads, the strided kernel's math
template <typename T>
__device__ void rmsnorm_rows_vec8(const T *__restrict__ x, const T *__restrict__ weight, T *__restrict__ dst,
                                  const int64_t stride_b, const int64_t stride_h, const int64_t stride_s,
                                  const int heads, const int seq_len, const int head_dim, const float eps,
                                  const bool round_normed) {
  using Vec = rms_vec8<T>;
  __shared__ float reduce[32];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int seq = row % seq_len;
  const int tmp = row / seq_len;
  const int vec_cols = head_dim / 8;
  const Vec *__restrict__ x_vec = reinterpret_cast<const Vec *>(
      x + static_cast<int64_t>(tmp / heads) * stride_b + static_cast<int64_t>(tmp % heads) * stride_h +
      static_cast<int64_t>(seq) * stride_s);
  const Vec *__restrict__ weight_vec = reinterpret_cast<const Vec *>(weight);
  Vec *__restrict__ dst_vec = reinterpret_cast<Vec *>(dst + static_cast<int64_t>(row) * head_dim);
  float sum = 0.0f;
  for (int col = tid; col < vec_cols; col += blockDim.x) {
    const Vec v = x_vec[col];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float f = rms_to_float(v.data[i]);
      sum += f * f;
    }
  }
  const float inv_rms = rms_inv(round_normed, rms_block_sum(sum, reduce) / static_cast<float>(head_dim) + eps);
  for (int col = tid; col < vec_cols; col += blockDim.x) {
    const Vec xv = x_vec[col];
    const Vec wv = weight_vec[col];
    Vec o;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      o.data[i] = rms_from_float<T>(
          rms_scaled<T>(rms_to_float(xv.data[i]), inv_rms, rms_to_float(wv.data[i]), round_normed));
    }
    dst_vec[col] = o;
  }
}

#define RMSNORM_OP(TYPENAME, SUFFIX) \
  extern "C" __global__ void rmsnorm_strided_##SUFFIX(                                                    \
      const TYPENAME *x, const TYPENAME *weight, TYPENAME *dst, const int64_t stride_b,                   \
      const int64_t stride_h, const int64_t stride_s, const int64_t stride_d, const int heads,            \
      const int seq_len, const int head_dim, const float eps, const int round_normed) {                  \
    rmsnorm_strided<TYPENAME>(x, weight, dst, stride_b, stride_h, stride_s, stride_d, heads, seq_len,    \
                              head_dim, eps, round_normed != 0);                                          \
  }                                                                                                       \
  extern "C" __global__ void rmsnorm_rows_vec8_##SUFFIX(                                                  \
      const TYPENAME *x, const TYPENAME *weight, TYPENAME *dst, const int64_t stride_b,                   \
      const int64_t stride_h, const int64_t stride_s, const int heads, const int seq_len,                 \
      const int head_dim, const float eps, const int round_normed) {                                     \
    rmsnorm_rows_vec8<TYPENAME>(x, weight, dst, stride_b, stride_h, stride_s, heads, seq_len, head_dim,  \
                                eps, round_normed != 0);                                                  \
  }

// Argsort along rows. Rows padded to a power of two up to ASORT_SHARED_MAX_COLS sort their indices in shared memory,
// one block a row; padding slots compare past every real index (from llama.cpp's ggml-cuda/argsort.cu, MIT).
template <typename T, bool ASC>
__device__ void asort_rows(const T *__restrict__ x, uint32_t *__restrict__ dst, const int ncols, const int ncols_pad) {
  extern __shared__ int asort_rows_idx[];
  const T *x_row = x + static_cast<int64_t>(blockIdx.x) * ncols;
  for (int col = threadIdx.x; col < ncols_pad; col += blockDim.x) {
    asort_rows_idx[col] = col;
  }
  __syncthreads();
  for (int k = 2; k <= ncols_pad; k *= 2) {
    for (int j = k / 2; j > 0; j /= 2) {
      for (int col = threadIdx.x; col < ncols_pad; col += blockDim.x) {
        const int ixj = col ^ j;
        if (ixj > col) {
          const int a = asort_rows_idx[col];
          const int b = asort_rows_idx[ixj];
          const bool swap_pair =
              (col & k) == 0
                  ? a >= ncols || (b < ncols && (ASC ? x_row[a] > x_row[b] : x_row[a] < x_row[b]))
                  : b >= ncols || (a < ncols && (ASC ? x_row[a] < x_row[b] : x_row[a] > x_row[b]));
          if (swap_pair) {
            asort_rows_idx[col] = b;
            asort_rows_idx[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
  }
  uint32_t *dst_row = dst + static_cast<int64_t>(blockIdx.x) * ncols;
  for (int col = threadIdx.x; col < ncols; col += blockDim.x) {
    dst_row[col] = asort_rows_idx[col];
  }
}

// Longer rows: padded copies of values and indices in global memory, a launch per bitonic step over every row.
// The pad sorts past every value: +inf (or the max) ascending, -inf (or the lowest) descending.
template <typename T> __device__ __forceinline__ T asort_pad(bool asc) {
  if constexpr (cuda::std::numeric_limits<T>::has_infinity) {
    return asc ? cuda::std::numeric_limits<T>::infinity() : -cuda::std::numeric_limits<T>::infinity();
  } else {
    return asc ? cuda::std::numeric_limits<T>::max() : cuda::std::numeric_limits<T>::lowest();
  }
}
template <> __device__ __forceinline__ __half asort_pad<__half>(bool asc) {
  __half_raw raw;
  raw.x = asc ? 0x7c00 : 0xfc00;
  return __half(raw);
}
#if __CUDA_ARCH__ >= 800
template <> __device__ __forceinline__ __nv_bfloat16 asort_pad<__nv_bfloat16>(bool asc) {
  __nv_bfloat16_raw raw;
  raw.x = asc ? 0x7f80 : 0xff80;
  return __nv_bfloat16(raw);
}
#endif

template <typename T>
__device__ void asort_fill(const T *__restrict__ x, T *__restrict__ vals, uint32_t *__restrict__ idx, const int nrows,
                           const int ncols, const int ncols_pad, const bool asc) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<int64_t>(nrows) * ncols_pad) {
    return;
  }
  const int col = static_cast<int>(i & (ncols_pad - 1));
  const int64_t row = i / ncols_pad;
  vals[i] = col < ncols ? x[row * ncols + col] : asort_pad<T>(asc);
  idx[i] = col;
}

// rows start at multiples of the power-of-two `ncols_pad`, so i ^ j stays in the row and its column gives the direction
template <typename T, bool ASC>
__device__ void asort_step(T *__restrict__ vals, uint32_t *__restrict__ idx, const int nrows, const int ncols_pad,
                           const int j, const int k) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<int64_t>(nrows) * ncols_pad) {
    return;
  }
  const int64_t ij = i ^ j;
  if (ij <= i) {
    return;
  }
  const T a = vals[i];
  const T b = vals[ij];
  const bool first = (i & (ncols_pad - 1) & k) == 0;
  const bool swap_pair = ASC ? (first ? a > b : a < b) : (first ? a < b : a > b);
  if (swap_pair) {
    vals[i] = b;
    vals[ij] = a;
    const uint32_t t = idx[i];
    idx[i] = idx[ij];
    idx[ij] = t;
  }
}

extern "C" __global__ void asort_unpad(const uint32_t *__restrict__ idx, uint32_t *__restrict__ dst, const int nrows,
                                       const int ncols, const int ncols_pad) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<int64_t>(nrows) * ncols) {
    return;
  }
  dst[i] = idx[(i / ncols) * ncols_pad + i % ncols];
}

#define ASORT_OP(TYPENAME, SUFFIX) \
  extern "C" __global__ void asort_rows_asc_##SUFFIX(const TYPENAME *x, uint32_t *dst, const int ncols,              \
                                                     const int ncols_pad) {                                         \
    asort_rows<TYPENAME, true>(x, dst, ncols, ncols_pad);                                                            \
  }                                                                                                                  \
  extern "C" __global__ void asort_rows_desc_##SUFFIX(const TYPENAME *x, uint32_t *dst, const int ncols,             \
                                                      const int ncols_pad) {                                        \
    asort_rows<TYPENAME, false>(x, dst, ncols, ncols_pad);                                                           \
  }                                                                                                                  \
  extern "C" __global__ void asort_fill_##SUFFIX(const TYPENAME *x, TYPENAME *vals, uint32_t *idx, const int nrows,  \
                                                 const int ncols, const int ncols_pad, const int asc) {             \
    asort_fill<TYPENAME>(x, vals, idx, nrows, ncols, ncols_pad, asc != 0);                                           \
  }                                                                                                                  \
  extern "C" __global__ void asort_step_asc_##SUFFIX(TYPENAME *vals, uint32_t *idx, const int nrows,                 \
                                                     const int ncols_pad, const int j, const int k) {               \
    asort_step<TYPENAME, true>(vals, idx, nrows, ncols_pad, j, k);                                                   \
  }                                                                                                                  \
  extern "C" __global__ void asort_step_desc_##SUFFIX(TYPENAME *vals, uint32_t *idx, const int nrows,                \
                                                      const int ncols_pad, const int j, const int k) {              \
    asort_step<TYPENAME, false>(vals, idx, nrows, ncols_pad, j, k);                                                  \
  }

#define LAYERNORM_OP(TYPENAME, FN_NAME) \
  extern "C" __global__ void FN_NAME(                                          \
      const TYPENAME *src, TYPENAME *dst, const TYPENAME *alpha,               \
      const TYPENAME *beta, const int n_cols, const int block_size, const float eps) { \
    layernorm<TYPENAME>(src, dst, alpha, beta, n_cols, block_size, eps);       \
  }                                                                            \

// Small-reduce kernel: one thread per output element, for el_to_sum <= 32.
// Eliminates massive block-count overhead when reducing over tiny dimensions (e.g., MoE topk=8).
template <typename T>
__device__ void
fast_sum_small_impl(const size_t dst_el, const size_t el_to_sum_per_block,
                    const size_t num_dims, const size_t *info, const T *src, T *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= dst_el) return;

  T sum = 0;
  if (el_to_sum_per_block == 0) {
    dst[gid] = sum;
    return;
  }

  if (is_contiguous(num_dims, dims, strides)) {
    size_t start = gid * el_to_sum_per_block;
    for (size_t i = 0; i < el_to_sum_per_block; ++i) {
      sum += src[start + i];
    }
  } else {
    for (size_t i = 0; i < el_to_sum_per_block; ++i) {
      size_t strided_i = get_strided_index(gid * el_to_sum_per_block + i, num_dims, dims, strides);
      sum += src[strided_i];
    }
  }
  dst[gid] = sum;
}

#if __CUDA_ARCH__ >= 800
extern "C" __global__ void fast_sum_small_bf16(
    const size_t dst_el, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const __nv_bfloat16 *src,
    __nv_bfloat16 *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= dst_el) return;

  float sum = 0.0f;
  if (el_to_sum_per_block == 0) {
    dst[gid] = __float2bfloat16(sum);
    return;
  }

  if (is_contiguous(num_dims, dims, strides)) {
    size_t start = gid * el_to_sum_per_block;
    for (size_t i = 0; i < el_to_sum_per_block; ++i) {
      sum += __bfloat162float(src[start + i]);
    }
  } else {
    for (size_t i = 0; i < el_to_sum_per_block; ++i) {
      size_t strided_i = get_strided_index(gid * el_to_sum_per_block + i, num_dims, dims, strides);
      sum += __bfloat162float(src[strided_i]);
    }
  }

  dst[gid] = __float2bfloat16(sum);
}
#endif

extern "C" __global__ void fast_sum_small_f32(
    const size_t dst_el, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const float *src,
    float *dst) {
  fast_sum_small_impl(dst_el, el_to_sum_per_block, num_dims, info, src, dst);
}

extern "C" __global__ void fast_sum_small_f64(
    const size_t dst_el, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const double *src,
    double *dst) {
  fast_sum_small_impl(dst_el, el_to_sum_per_block, num_dims, info, src, dst);
}

extern "C" __global__ void fast_sum_small_u32(
    const size_t dst_el, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const uint32_t *src,
    uint32_t *dst) {
  fast_sum_small_impl(dst_el, el_to_sum_per_block, num_dims, info, src, dst);
}

extern "C" __global__ void fast_sum_small_i64(
    const size_t dst_el, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const int64_t *src,
    int64_t *dst) {
  fast_sum_small_impl(dst_el, el_to_sum_per_block, num_dims, info, src, dst);
}

extern "C" __global__ void fast_sum_small_u8(
    const size_t dst_el, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const uint8_t *src,
    uint8_t *dst) {
  fast_sum_small_impl(dst_el, el_to_sum_per_block, num_dims, info, src, dst);
}

#if __CUDA_ARCH__ >= 530
extern "C" __global__ void fast_sum_small_f16(
    const size_t dst_el, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const __half *src,
    __half *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  if (gid >= dst_el) return;

  float sum = 0.0f;
  if (el_to_sum_per_block == 0) {
    dst[gid] = __float2half(sum);
    return;
  }

  if (is_contiguous(num_dims, dims, strides)) {
    size_t start = gid * el_to_sum_per_block;
    for (size_t i = 0; i < el_to_sum_per_block; ++i) {
      sum += __half2float(src[start + i]);
    }
  } else {
    for (size_t i = 0; i < el_to_sum_per_block; ++i) {
      size_t strided_i = get_strided_index(gid * el_to_sum_per_block + i, num_dims, dims, strides);
      sum += __half2float(src[strided_i]);
    }
  }
  dst[gid] = __float2half(sum);
}
#endif

#if __CUDA_ARCH__ >= 800
SOFTMAX_OP(__nv_bfloat16, float, bf16)
LAYERNORM_OP(__nv_bfloat16, layernorm_bf16)
RMSNORM_OP(__nv_bfloat16, bf16)
ASORT_OP(__nv_bfloat16, bf16)

// Use vectorized fast_sum for bf16, original for other ops
extern "C" __global__ void fast_sum_bf16(
    const size_t src_numel, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const __nv_bfloat16 *src,
    __nv_bfloat16 *dst) {
  fast_sum_bf16_vec(src_numel, el_to_sum_per_block, num_dims, info, src, dst);
}
extern "C" __global__ void fast_min_bf16(
    const size_t src_numel, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const __nv_bfloat16 *src,
    __nv_bfloat16 *dst) {
  fast_min(src_numel, el_to_sum_per_block, num_dims, info, src, dst);
}
extern "C" __global__ void fast_max_bf16(
    const size_t src_numel, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const __nv_bfloat16 *src,
    __nv_bfloat16 *dst) {
  fast_max(src_numel, el_to_sum_per_block, num_dims, info, src, dst);
}
extern "C" __global__ void fast_argmax_bf16(
    const size_t src_numel, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const __nv_bfloat16 *src,
    uint32_t *dst) {
  fast_argmax(src_numel, el_to_sum_per_block, num_dims, info, src, dst);
}

// NOTE: No reduce ops for f8
// SOFTMAX_OP(__nv_fp8_e4m3, float, fp8_e4m3)
// LAYERNORM_OP(__nv_fp8_e4m3, layernorm_fp8_e4m3)
// FAST_OP(__nv_fp8_e4m3, fast_min_fp8_e4m3, fast_max_fp8_e4m3, fast_argmax_fp8_e4m3, fast_sum_fp8_e4m3)
#endif

#if __CUDA_ARCH__ >= 530
SOFTMAX_OP(__half, float, f16)
LAYERNORM_OP(__half, layernorm_f16)
RMSNORM_OP(__half, f16)
ASORT_OP(__half, f16)
FAST_OP(__half, fast_min_f16, fast_max_f16, fast_argmax_f16, fast_sum_f16)
#endif

SOFTMAX_OP(float, float, f32)
SOFTMAX_OP(double, double, f64)
LAYERNORM_OP(float, layernorm_f32)
RMSNORM_OP(float, f32)
ASORT_OP(float, f32)
ASORT_OP(double, f64)
ASORT_OP(uint8_t, u8)
ASORT_OP(uint32_t, u32)
ASORT_OP(int64_t, i64)
LAYERNORM_OP(double, layernorm_f64)

// Vectorized fast_sum for f32: 4 elements per float4 load
extern "C" __global__ void fast_sum_f32(
    const size_t src_numel, const size_t el_to_sum_per_block,
    const size_t num_dims, const size_t *info, const float *src, float *dst) {
  const size_t *dims = info;
  const size_t *strides = info + num_dims;
  size_t tid = threadIdx.x;
  size_t dst_id = blockIdx.x;
  size_t start_idx = dst_id * el_to_sum_per_block;
  size_t stop_idx = min(start_idx + el_to_sum_per_block, src_numel);
  float local_sum = 0.0f;
  if (is_contiguous(num_dims, dims, strides)) {
    const size_t vec_start = (start_idx + 3) / 4;
    const size_t vec_stop = stop_idx / 4;

    // Scalar head
    size_t head_end = min(vec_start * 4, stop_idx);
    for (size_t i = start_idx + tid; i < head_end; i += blockDim.x)
      local_sum += src[i];

    if (vec_start < vec_stop && is_aligned_16(src)) {
      const float4 *src4 = reinterpret_cast<const float4*>(src);
      for (size_t vi = vec_start + tid; vi < vec_stop; vi += blockDim.x) {
        float4 v = src4[vi];
        local_sum += v.x + v.y + v.z + v.w;
      }
    } else {
      for (size_t i = head_end + tid; i < vec_stop * 4; i += blockDim.x)
        local_sum += src[i];
    }

    // Scalar tail
    size_t tail_start = vec_stop * 4;
    for (size_t i = tail_start + tid; i < stop_idx; i += blockDim.x)
      local_sum += src[i];
  } else {
    size_t idx = start_idx + tid;
    while (idx < stop_idx) {
      size_t strided_i = get_strided_index(idx, num_dims, dims, strides);
      local_sum += src[strided_i];
      idx += blockDim.x;
    }
  }
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
    local_sum += __shfl_xor_sync(0xffffffff, local_sum, offset);
  __shared__ float shr[32];
  int warp_id = tid / WARP_SIZE;
  int lane_id = tid % WARP_SIZE;
  if (lane_id == 0) shr[warp_id] = local_sum;
  __syncthreads();
  int num_warps = blockDim.x / WARP_SIZE;
  if (tid < WARP_SIZE) {
    local_sum = (tid < num_warps) ? shr[tid] : 0.0f;
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
      local_sum += __shfl_xor_sync(0xffffffff, local_sum, offset);
    if (tid == 0) dst[dst_id] = local_sum;
  }
}
extern "C" __global__ void fast_min_f32(const size_t src_numel, const size_t el_to_sum_per_block, const size_t num_dims, const size_t *info, const float *src, float *dst) { fast_min(src_numel, el_to_sum_per_block, num_dims, info, src, dst); }
extern "C" __global__ void fast_max_f32(const size_t src_numel, const size_t el_to_sum_per_block, const size_t num_dims, const size_t *info, const float *src, float *dst) { fast_max(src_numel, el_to_sum_per_block, num_dims, info, src, dst); }
extern "C" __global__ void fast_argmax_f32(const size_t src_numel, const size_t el_to_sum_per_block, const size_t num_dims, const size_t *info, const float *src, uint32_t *dst) { fast_argmax(src_numel, el_to_sum_per_block, num_dims, info, src, dst); }
FAST_OP(double, fast_min_f64, fast_max_f64, fast_argmax_f64, fast_sum_f64)
FAST_OP(uint32_t, fast_min_u32, fast_max_u32, fast_argmax_u32, fast_sum_u32)
FAST_OP(int64_t, fast_min_i64, fast_max_i64, fast_argmax_i64, fast_sum_i64)
FAST_OP(uint8_t, fast_min_u8, fast_max_u8, fast_argmax_u8, fast_sum_u8)

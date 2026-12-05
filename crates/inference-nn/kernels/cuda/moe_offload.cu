// What an offloaded MoE layer's decode step hands the CPU, prepared in one launch: each pick's cache slot from the
// mapped slot table, written for the cached experts' kernel, and the picks, slots and f32 activations written straight
// into the mapped buffers the host function reads.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define PREPARE_THREADS 256
// the slot table's entry for an expert not in the cache
#define MISS_SLOT 0u

template <typename T>
__device__ __forceinline__ float to_f32(T v);
template <>
__device__ __forceinline__ float to_f32<float>(float v) {
  return v;
}
template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

// Also stamps each hit's slot with the layer's step (its LRU recency, which a step without misses never shows the
// host) and records whether any pick missed; only then do the activations go to the host and the doorbell ring: the
// next sequence number in `counter`, the token count and then the sequence in `bell` for the host thread.
template <typename T>
__global__ void moe_split_prepare_kernel(const uint32_t *__restrict__ ids, const float *__restrict__ weights,
                                         const T *__restrict__ xs, const uint32_t *table, uint32_t *__restrict__ slots,
                                         uint32_t *host_ids, float *host_weights, uint32_t *host_slots,
                                         float *host_xs, int picks, int values, uint32_t *missed,
                                         const uint32_t *step, uint32_t *stamps, uint32_t *counter,
                                         volatile uint32_t *bell, int tokens) {
  __shared__ int any_miss;
  if (threadIdx.x == 0) {
    any_miss = 0;
  }
  __syncthreads();
  const uint32_t now = *step;
  for (int i = threadIdx.x; i < picks; i += blockDim.x) {
    const uint32_t id = ids[i];
    const uint32_t slot = table[id];
    slots[i] = slot;
    host_ids[i] = id;
    host_weights[i] = weights[i];
    host_slots[i] = slot;
    if (slot == MISS_SLOT) {
      any_miss = 1;
    } else {
      stamps[slot] = now;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    *missed = static_cast<uint32_t>(any_miss);
  }
  if (!any_miss) {
    return;
  }
  for (int i = threadIdx.x; i < values; i += blockDim.x) {
    host_xs[i] = to_f32(xs[i]);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    const uint32_t seq = *counter + 1;
    *counter = seq;
    bell[1] = static_cast<uint32_t>(tokens);
    __threadfence_system();
    bell[0] = seq;
  }
}

extern "C" int moe_split_prepare(const void *ids, const void *weights, const void *xs, int xs_bf16,
                                 const void *table, void *slots, void *host_ids, void *host_weights,
                                 void *host_slots, void *host_xs, int picks, int values, void *missed,
                                 const void *step, void *stamps, void *counter, void *bell, int tokens,
                                 int64_t stream) {
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const uint32_t *i = static_cast<const uint32_t *>(ids);
  const float *w = static_cast<const float *>(weights);
  const uint32_t *t = static_cast<const uint32_t *>(table);
  uint32_t *out = static_cast<uint32_t *>(slots);
  uint32_t *hi = static_cast<uint32_t *>(host_ids);
  float *hw = static_cast<float *>(host_weights);
  uint32_t *hs = static_cast<uint32_t *>(host_slots);
  float *hx = static_cast<float *>(host_xs);
  uint32_t *m = static_cast<uint32_t *>(missed);
  const uint32_t *st = static_cast<const uint32_t *>(step);
  uint32_t *sp = static_cast<uint32_t *>(stamps);
  uint32_t *c = static_cast<uint32_t *>(counter);
  volatile uint32_t *b = static_cast<volatile uint32_t *>(bell);
  if (xs_bf16) {
    moe_split_prepare_kernel<__nv_bfloat16><<<1, PREPARE_THREADS, 0, s>>>(
        i, w, static_cast<const __nv_bfloat16 *>(xs), t, out, hi, hw, hs, hx, picks, values, m, st, sp, c, b, tokens);
  } else {
    moe_split_prepare_kernel<float>
        <<<1, PREPARE_THREADS, 0, s>>>(i, w, static_cast<const float *>(xs), t, out, hi, hw, hs, hx, picks, values, m,
                                       st, sp, c, b, tokens);
  }
  return static_cast<int>(cudaGetLastError());
}

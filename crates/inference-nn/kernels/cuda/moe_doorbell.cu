// The doorbell an offloaded MoE layer's decode step rings for the CPU: the routes and activations go to mapped host
// memory and a sequence number tells a spinning host thread they are there (the preparation kernel's); the stream later
// spins on the thread's reply. Both run in a captured graph, where a host function would cost a launch per layer.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define DOORBELL_THREADS 256
// a reply this late means the host thread is gone: the step adds nothing rather than spinning forever
#define DOORBELL_TIMEOUT_NS 2000000000ull

__device__ __forceinline__ uint64_t doorbell_clock() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Advances the layer's step; when it rang (`missed`), spins until the host thread has answered and adds its rows into
// the GPU's output in place. The ring itself is the preparation kernel's.
template <typename T>
__global__ void moe_doorbell_add_kernel(const uint32_t *__restrict__ counter, volatile const uint32_t *done,
                                        const float *host_ys, T *__restrict__ out, int values, uint32_t *timed_out,
                                        const uint32_t *missed, uint32_t *step) {
  __shared__ int ok;
  const bool rang = *missed != 0;
  if (threadIdx.x == 0) {
    *step = *step + 1;
  }
  if (!rang) {
    return;
  }
  if (threadIdx.x == 0) {
    const uint32_t seq = *counter;
    const uint64_t start = doorbell_clock();
    ok = 1;
    while (*done != seq) {
      if (doorbell_clock() - start > DOORBELL_TIMEOUT_NS) {
        ok = 0;
        *timed_out = 1;
        break;
      }
#if __CUDA_ARCH__ >= 700
      __nanosleep(200);
#endif
    }
    __threadfence_system();
  }
  __syncthreads();
  if (!ok) {
    return;
  }
  const volatile float *src = host_ys;
  for (int i = threadIdx.x; i < values; i += blockDim.x) {
    out[i] = static_cast<T>(static_cast<float>(out[i]) + src[i]);
  }
}

extern "C" int moe_doorbell_add(const void *counter, const void *done, const void *host_ys, void *out, int out_bf16,
                                int values, void *timed_out, const void *missed, void *step, int64_t stream) {
  const auto s = reinterpret_cast<cudaStream_t>(stream);
  const auto *c = static_cast<const uint32_t *>(counter);
  const auto *d = static_cast<volatile const uint32_t *>(done);
  const auto *h = static_cast<const float *>(host_ys);
  auto *t = static_cast<uint32_t *>(timed_out);
  const auto *m = static_cast<const uint32_t *>(missed);
  auto *st = static_cast<uint32_t *>(step);
  if (out_bf16) {
    moe_doorbell_add_kernel<__nv_bfloat16>
        <<<1, DOORBELL_THREADS, 0, s>>>(c, d, h, static_cast<__nv_bfloat16 *>(out), values, t, m, st);
  } else {
    moe_doorbell_add_kernel<float><<<1, DOORBELL_THREADS, 0, s>>>(c, d, h, static_cast<float *>(out), values, t, m, st);
  }
  return static_cast<int>(cudaGetLastError());
}

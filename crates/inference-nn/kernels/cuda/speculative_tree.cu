#include <cuda_fp16.h>
#include <stdint.h>

// A tree verify's attention mask, [batch, rows, n_kv] f16: 0 at the cells before a sequence's row 0 and at a row's
// ancestors and itself, -inf elsewhere. Rows follow their parents; parents is [batch, rows], -1 at row 0.
__global__ void speculative_tree_mask_kernel(const int32_t *__restrict__ parents,
                                             const uint32_t *__restrict__ base,
                                             __half *__restrict__ mask, int rows,
                                             int n_kv) {
  const int row = blockIdx.y;
  const int seq = blockIdx.z;
  const int cell = blockIdx.x * blockDim.x + threadIdx.x;
  if (cell >= n_kv) {
    return;
  }
  const int32_t *tree = parents + (size_t)seq * rows;
  const long relative = (long)cell - (long)base[seq];
  bool visible = relative < 0;
  if (!visible && relative < rows) {
    int node = row;
    for (int depth = 0; node >= 0 && depth < rows; depth++) {
      if (node == relative) {
        visible = true;
        break;
      }
      node = tree[node];
    }
  }
  mask[((size_t)seq * rows + row) * n_kv + cell] =
      visible ? __float2half(0.0f) : __float2half(-INFINITY);
}

extern "C" void speculative_tree_mask(const int32_t *parents,
                                      const uint32_t *base, void *mask,
                                      int batch, int rows, int n_kv,
                                      int64_t stream) {
  constexpr int threads = 256;
  dim3 grid((n_kv + threads - 1) / threads, rows, batch);
  speculative_tree_mask_kernel<<<grid, threads, 0, (cudaStream_t)stream>>>(
      parents, base, (__half *)mask, rows, n_kv);
}

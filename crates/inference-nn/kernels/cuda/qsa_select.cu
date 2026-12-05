#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kQsaThreads = 512;
constexpr int kQsaWarp = 32;
constexpr int kQsaRadix = 256;
constexpr int kQsaDigitBits = 8;
constexpr uint32_t kQsaPaddedRow = UINT32_MAX;

// monotonic in the float's order; NaN sorts below every number
__device__ __forceinline__ uint32_t qsa_ordered(float value) {
  if (value != value) {
    return 0u;
  }
  const uint32_t bits = __float_as_uint(value);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

constexpr int kQsaWarps = kQsaThreads / kQsaWarp;
// consecutive scores a thread takes per round of the walk over the chosen
constexpr int kQsaItems = 8;
constexpr int kQsaBinsPerLane = kQsaRadix / kQsaWarp;

// Exclusive prefix of `v` over the block in thread order, and the block total. Every thread calls it.
__device__ __forceinline__ int qsa_block_scan(int v, int *total) {
  __shared__ int warp_sums[kQsaWarps];
  const int lane = threadIdx.x % kQsaWarp, warp = threadIdx.x / kQsaWarp;
  int inclusive = v;
#pragma unroll
  for (int o = 1; o < kQsaWarp; o <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, inclusive, o);
    if (lane >= o) {
      inclusive += n;
    }
  }
  if (lane == kQsaWarp - 1) {
    warp_sums[warp] = inclusive;
  }
  __syncthreads();
  int before = 0, sum = 0;
  for (int w = 0; w < kQsaWarps; ++w) {
    const int x = warp_sums[w];
    before += w < warp ? x : 0;
    sum += x;
  }
  __syncthreads();
  *total = sum;
  return before + inclusive - v;
}

// The radix threshold of a row's top `k` visible block scores: blocks keyed
// above `*prefix` are chosen, and of those keyed equal, the first `*remaining`
// in block order. Every thread of the block calls it and gets the result.
// Scores share their top bits, so each warp counts into its own histogram, adding a digit once per warp.
__device__ void qsa_threshold(const float *__restrict__ row_scores, int visible,
                              int k, uint32_t *prefix_out, int *remaining_out) {
  __shared__ int histograms[kQsaWarps][kQsaRadix];
  __shared__ uint32_t digit;
  __shared__ int remaining;
  const int tid = threadIdx.x;
  const int lane = tid % kQsaWarp, warp = tid / kQsaWarp;
  uint32_t prefix = 0, prefix_mask = 0;
  if (tid == 0) {
    remaining = k;
  }
  for (int shift = 32 - kQsaDigitBits; shift >= 0; shift -= kQsaDigitBits) {
    for (int i = tid; i < kQsaWarps * kQsaRadix; i += blockDim.x) {
      (&histograms[0][0])[i] = 0;
    }
    __syncthreads();
    for (int start = 0; start < visible; start += blockDim.x) {
      const int i = start + tid;
      const uint32_t key = i < visible ? qsa_ordered(row_scores[i]) : 0u;
      const bool counted = i < visible && (key & prefix_mask) == prefix;
      const uint32_t bin = counted ? (key >> shift) & (kQsaRadix - 1) : kQsaRadix;
#if __CUDA_ARCH__ >= 700
      const uint32_t peers = __match_any_sync(0xffffffffu, bin);
      if (counted && lane == __ffs(peers) - 1) {
        histograms[warp][bin] += __popc(peers);
      }
#else
      if (counted) {
        atomicAdd(&histograms[warp][bin], 1);
      }
#endif
    }
    __syncthreads();
    // warp 0: lane l owns bins 8l..8l+7; the count above a lane's bins comes from the lanes above it
    if (warp == 0) {
      int counts[kQsaBinsPerLane];
      int own = 0;
#pragma unroll
      for (int j = 0; j < kQsaBinsPerLane; ++j) {
        int c = 0;
        for (int w = 0; w < kQsaWarps; ++w) {
          c += histograms[w][lane * kQsaBinsPerLane + j];
        }
        counts[j] = c;
        own += c;
      }
      int above = own;
#pragma unroll
      for (int o = 1; o < kQsaWarp; o <<= 1) {
        const int n = __shfl_down_sync(0xffffffffu, above, o);
        if (lane + o < kQsaWarp) {
          above += n;
        }
      }
      above -= own;
      const int want = remaining;
      const bool here = above < want && above + own >= want;
      if (here) {
        int acc = above;
        for (int j = kQsaBinsPerLane - 1; j >= 0; --j) {
          if (acc + counts[j] >= want) {
            digit = static_cast<uint32_t>(lane * kQsaBinsPerLane + j);
            remaining = want - acc;
            break;
          }
          acc += counts[j];
        }
      }
    }
    __syncthreads();
    prefix |= digit << shift;
    prefix_mask |= static_cast<uint32_t>(kQsaRadix - 1) << shift;
  }
  *prefix_out = prefix;
  *remaining_out = remaining;
  __syncthreads();
}

// Walks the visible blocks in order, `kQsaItems` consecutive ones a thread a round, calling
// `pick(block, slot)` for each chosen one with its rank among the chosen. Every
// thread of the block calls it.
template <typename Pick>
__device__ void qsa_for_chosen(const float *__restrict__ row_scores,
                               int visible, uint32_t prefix, int remaining,
                               Pick pick) {
  const int tid = threadIdx.x;
  int equal_before = 0, picked_before = 0;
  for (int start = 0; start < visible; start += blockDim.x * kQsaItems) {
    const int first = start + tid * kQsaItems;
    uint32_t keys[kQsaItems];
    int equal = 0;
#pragma unroll
    for (int j = 0; j < kQsaItems; ++j) {
      const int i = first + j;
      keys[j] = i < visible ? qsa_ordered(row_scores[i]) : 0u;
      equal += i < visible && keys[j] == prefix;
    }
    int equal_total;
    int before = equal_before + qsa_block_scan(equal, &equal_total);
    bool picked[kQsaItems];
    int count = 0;
#pragma unroll
    for (int j = 0; j < kQsaItems; ++j) {
      const int i = first + j;
      const bool eq = i < visible && keys[j] == prefix;
      picked[j] = i < visible && (keys[j] > prefix || (eq && before < remaining));
      before += eq;
      count += picked[j];
    }
    int picked_total;
    int slot = picked_before + qsa_block_scan(count, &picked_total);
#pragma unroll
    for (int j = 0; j < kQsaItems; ++j) {
      if (picked[j]) {
        pick(first + j, slot++);
      }
    }
    equal_before += equal_total;
    picked_before += picked_total;
  }
  __syncthreads();
}

// One CUDA block per query row: radix-select the top `k` of the row's visible
// block scores (ties to the lowest block), then write the row's additive mask
// over `n_kv` cells: causal, the chosen blocks and the incomplete tail block.
__global__ void qsa_select_mask_kernel(const float *__restrict__ scores,
                                       const uint32_t *__restrict__ positions,
                                       __half *__restrict__ mask, int n_pool,
                                       int n_kv, int k, int ratio) {
  extern __shared__ uint32_t chosen[];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float *row_scores = scores + static_cast<int64_t>(row) * n_pool;
  __half *row_mask = mask + static_cast<int64_t>(row) * n_kv;
  const __half keep = __float2half(0.f);
  const __half hide = __float2half(-INFINITY);
  const uint32_t position = positions[row];

  if (position == kQsaPaddedRow) {
    // a padding row reads one cell, so its output stays finite
    for (int t = tid; t < n_kv; t += blockDim.x) {
      row_mask[t] = t == 0 ? keep : hide;
    }
    return;
  }
  const int64_t seen = static_cast<int64_t>(position) + 1;
  const int complete = static_cast<int>(seen / ratio);
  const int64_t tail = static_cast<int64_t>(complete) * ratio;
  const int visible = min(complete, n_pool);
  if (visible <= k) {
    for (int t = tid; t < n_kv; t += blockDim.x) {
      row_mask[t] = t <= position ? keep : hide;
    }
    return;
  }

  uint32_t prefix;
  int remaining;
  qsa_threshold(row_scores, visible, k, &prefix, &remaining);
  const int words = (n_pool + 31) / 32;
  for (int w = tid; w < words; w += blockDim.x) {
    chosen[w] = 0u;
  }
  __syncthreads();
  qsa_for_chosen(row_scores, visible, prefix, remaining, [&](int i, int) {
    atomicOr(&chosen[i / 32], 1u << (i % 32));
  });

  for (int t = tid; t < n_kv; t += blockDim.x) {
    const int block = t / ratio;
    const bool picked =
        t >= tail || ((chosen[block / 32] >> (block % 32)) & 1u) != 0u;
    row_mask[t] = (t <= position && picked) ? keep : hide;
  }
}

// One CUDA block per (segment of `segment` pools, query row): the segment's top `k` visible scores (ties to the lower
// block, as the row's selection breaks them), written in block order as the row's candidates from slot segment * k,
// with their blocks; slots past a segment's visible pools hold -inf, below any score (a relu sum). Any block of the
// row's top k is in its segment's, and the candidates keep block order, so selecting over them picks the same blocks.
__global__ void qsa_select_segments_kernel(const float *__restrict__ scores,
                                           const uint32_t *__restrict__ positions,
                                           float *__restrict__ candidates,
                                           uint32_t *__restrict__ candidate_blocks,
                                           int n_pool, int segment, int k, int ratio) {
  const int g = blockIdx.x, row = blockIdx.y, tid = threadIdx.x;
  const int n_candidates = gridDim.x * k;
  float *out = candidates + static_cast<int64_t>(row) * n_candidates + static_cast<int64_t>(g) * k;
  uint32_t *out_blocks = candidate_blocks + static_cast<int64_t>(row) * n_candidates + static_cast<int64_t>(g) * k;
  const uint32_t position = positions[row];
  int visible = 0;
  if (position != kQsaPaddedRow) {
    visible = min(static_cast<int>((static_cast<int64_t>(position) + 1) / ratio), n_pool);
  }
  const int start = g * segment;
  const int len = max(0, min(visible - start, segment));
  const float *seg_scores = scores + static_cast<int64_t>(row) * n_pool + start;
  if (len <= k) {
    for (int t = tid; t < k; t += blockDim.x) {
      out[t] = t < len ? seg_scores[t] : -INFINITY;
      out_blocks[t] = static_cast<uint32_t>(start + t);
    }
    return;
  }
  uint32_t prefix;
  int remaining;
  qsa_threshold(seg_scores, len, k, &prefix, &remaining);
  qsa_for_chosen(seg_scores, len, prefix, remaining, [&](int i, int slot) {
    out[slot] = seg_scores[i];
    out_blocks[slot] = static_cast<uint32_t>(start + i);
  });
}

// One CUDA block per query row: the same selection as the mask, written as the
// row's kept positions in order into `width` slots (the chosen blocks' cells,
// then the tail), with every slot past the last kept one repeating the first.
// With `candidates` (the segment stage's), the selection reads `n_candidates` of them a row, and `candidate_blocks`
// names each one's block.
__global__ void qsa_select_cells_kernel(const float *__restrict__ scores,
                                        const uint32_t *__restrict__ positions,
                                        uint32_t *__restrict__ cells,
                                        int n_pool, int width, int k,
                                        int ratio,
                                        const float *__restrict__ candidates,
                                        const uint32_t *__restrict__ candidate_blocks,
                                        int n_candidates) {
  __shared__ int kept;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float *row_scores = scores + static_cast<int64_t>(row) * n_pool;
  const uint32_t *row_blocks = nullptr;
  if (candidates != nullptr) {
    row_scores = candidates + static_cast<int64_t>(row) * n_candidates;
    row_blocks = candidate_blocks + static_cast<int64_t>(row) * n_candidates;
  }
  uint32_t *row_cells = cells + static_cast<int64_t>(row) * width;
  const uint32_t position = positions[row];

  if (position == kQsaPaddedRow) {
    for (int t = tid; t < width; t += blockDim.x) {
      row_cells[t] = 0u;
    }
    return;
  }
  const int64_t seen = static_cast<int64_t>(position) + 1;
  const int complete = static_cast<int>(seen / ratio);
  const int visible = min(complete, n_pool);
  if (visible <= k) {
    for (int t = tid; t < width; t += blockDim.x) {
      row_cells[t] = t < seen ? static_cast<uint32_t>(t) : 0u;
    }
    return;
  }

  uint32_t prefix;
  int remaining;
  const int scanned = row_blocks != nullptr ? n_candidates : visible;
  qsa_threshold(row_scores, scanned, k, &prefix, &remaining);
  qsa_for_chosen(row_scores, scanned, prefix, remaining, [&](int i, int slot) {
    const uint32_t block = row_blocks != nullptr ? row_blocks[i] : static_cast<uint32_t>(i);
    for (int m = 0; m < ratio; ++m) {
      row_cells[slot * ratio + m] = block * static_cast<uint32_t>(ratio) + static_cast<uint32_t>(m);
    }
  });
  // the selection always keeps exactly k blocks past the budget
  const int tail = complete * ratio;
  const int tail_len = static_cast<int>(seen - tail);
  if (tid == 0) {
    kept = k * ratio + tail_len;
  }
  for (int m = tid; m < tail_len; m += blockDim.x) {
    row_cells[k * ratio + m] = static_cast<uint32_t>(tail + m);
  }
  __syncthreads();
  const uint32_t first = row_cells[0];
  for (int t = kept + tid; t < width; t += blockDim.x) {
    row_cells[t] = first;
  }
}

// Copies each row's `width` listed cells out of a paged HND cache into its own
// run of `blocks_per_row` pages of a compact cache, one warp per (row, slot,
// head); slots past `width` repeat the row's first cell.
template <typename Word>
__global__ void qsa_gather_cells_kernel(const Word *__restrict__ cache,
                                        const uint32_t *__restrict__ table,
                                        const uint32_t *__restrict__ cells,
                                        Word *__restrict__ out, int width,
                                        int table_width, int blocks_per_row,
                                        int heads, int block_size,
                                        int row_words) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / kQsaWarp;
  const int lane = threadIdx.x % kQsaWarp;
  const int slots = blocks_per_row * block_size;
  const int row = blockIdx.y;
  const int slot = warp / heads;
  const int head = warp % heads;
  if (slot >= slots) {
    return;
  }
  const uint32_t *row_cells = cells + static_cast<int64_t>(row) * width;
  const uint32_t position = row_cells[slot < width ? slot : 0];
  const int64_t page =
      table[static_cast<int64_t>(row) * table_width + position / block_size];
  const int64_t src =
      ((page * heads + head) * block_size + position % block_size) * row_words;
  const int64_t out_page =
      static_cast<int64_t>(row) * blocks_per_row + slot / block_size;
  const int64_t dst =
      ((out_page * heads + head) * block_size + slot % block_size) * row_words;
  for (int w = lane; w < row_words; w += kQsaWarp) {
    out[dst + w] = cache[src + w];
  }
}

template <typename Word>
int qsa_gather_cells_launch(const void *cache, const uint32_t *table,
                            const uint32_t *cells, void *out, int rows,
                            int width, int table_width, int blocks_per_row,
                            int heads, int block_size, int row_bytes,
                            cudaStream_t stream) {
  const int warps = blocks_per_row * block_size * heads;
  const int warps_per_block = kQsaThreads / kQsaWarp;
  const dim3 grid((warps + warps_per_block - 1) / warps_per_block, rows);
  qsa_gather_cells_kernel<Word><<<grid, kQsaThreads, 0, stream>>>(
      static_cast<const Word *>(cache), table, cells, static_cast<Word *>(out),
      width, table_width, blocks_per_row, heads, block_size,
      row_bytes / static_cast<int>(sizeof(Word)));
  return static_cast<int>(cudaGetLastError());
}

// One decode row's QSA plan (see qsa_decode_plan in qsa.rs): the cells of the
// block holding its position, the position, its kept count, then every pool's
// cell, any valid cell past the row's complete blocks.
__global__ void qsa_decode_plan_kernel(const uint32_t *__restrict__ table,
                                       const uint32_t *__restrict__ context_lens,
                                       uint32_t *__restrict__ plan,
                                       int table_width, int block_size,
                                       int ratio, int k, int pools) {
  const int row = blockIdx.x;
  const uint32_t *row_table = table + static_cast<int64_t>(row) * table_width;
  uint32_t *out = plan + static_cast<int64_t>(row) * (ratio + 2 + pools);
  const uint32_t seen = context_lens[row];
  const uint32_t position = seen - 1;
  auto cell = [&](uint32_t t) {
    return row_table[t / block_size] * static_cast<uint32_t>(block_size) +
           t % block_size;
  };
  const uint32_t first = position / ratio * ratio;
  for (int m = threadIdx.x; m < ratio; m += blockDim.x) {
    out[m] = cell(first + m);
  }
  if (threadIdx.x == 0) {
    out[ratio] = position;
    out[ratio + 1] = seen / ratio <= static_cast<uint32_t>(k)
                         ? seen
                         : static_cast<uint32_t>(k * ratio) + seen % ratio;
  }
  const int complete = static_cast<int>(seen / ratio);
  for (int j = threadIdx.x; j < pools; j += blockDim.x) {
    out[ratio + 2 + j] =
        cell(j < complete ? j * ratio + ratio - 1 : ratio - 1) / static_cast<uint32_t>(ratio);
  }
}

constexpr int kQsaScoreWarps = 8;
constexpr int kQsaMaxHeads = 16;

__device__ __forceinline__ float qsa_float(float v) { return v; }
__device__ __forceinline__ float qsa_float(__half v) { return __half2float(v); }
__device__ __forceinline__ float qsa_float(__nv_bfloat16 v) { return __bfloat162float(v); }

// the pools a warp scores together, for loads in flight
constexpr int kQsaScorePools = 2;
// key values a lane loads at once where the head dim allows
constexpr int kQsaScoreVec = 4;

__device__ __forceinline__ void qsa_load4(const float *p, float (&o)[4]) {
  const float4 v = *reinterpret_cast<const float4 *>(p);
  o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
}
__device__ __forceinline__ void qsa_load4(const __half *p, float (&o)[4]) {
  const uint2 u = *reinterpret_cast<const uint2 *>(p);
  const float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
  o[0] = a.x; o[1] = a.y; o[2] = b.x; o[3] = b.y;
}
__device__ __forceinline__ void qsa_load4(const __nv_bfloat16 *p, float (&o)[4]) {
  const uint2 u = *reinterpret_cast<const uint2 *>(p);
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.y));
  o[0] = a.x; o[1] = a.y; o[2] = b.x; o[3] = b.y;
}

// Each pool's indexer score for each query row, scale * sum over heads of relu(q_h . key), the key a cache row read
// through `cells`: a warp scores kQsaScorePools pools, the row's queries staged in shared memory as f32. With a head
// dim a multiple of 128 each lane reads 4 consecutive values per step.
// A key's first `split` values are row `cell` of `keys`, the rest the same row of `keys_hi` (a pooled cache's K and V).
template <typename Q, typename K>
__global__ void qsa_scores_kernel(const Q *__restrict__ q, const K *__restrict__ keys, const K *__restrict__ keys_hi,
                                  const uint32_t *__restrict__ cells, float *__restrict__ scores,
                                  int rows_per_seq, int heads, int d, int split, int pools, float scale) {
  extern __shared__ float qs[];
  const int row = blockIdx.y;
  const Q *row_q = q + static_cast<int64_t>(row) * heads * d;
  for (int i = threadIdx.x; i < heads * d; i += blockDim.x) {
    qs[i] = qsa_float(row_q[i]);
  }
  __syncthreads();
  const int lane = threadIdx.x % kQsaWarp;
  const int first = (blockIdx.x * kQsaScoreWarps + threadIdx.x / kQsaWarp) * kQsaScorePools;
  if (first >= pools) {
    return;
  }
  const int seq = row / rows_per_seq;
  const uint32_t *seq_cells = cells + static_cast<int64_t>(seq) * pools;
  const K *key[kQsaScorePools];
  const K *key_hi[kQsaScorePools];
#pragma unroll
  for (int p = 0; p < kQsaScorePools; ++p) {
    const int64_t cell = seq_cells[min(first + p, pools - 1)];
    key[p] = keys + cell * split;
    key_hi[p] = keys_hi + cell * (d - split) - split;
  }
  float acc[kQsaScorePools][kQsaMaxHeads];
#pragma unroll
  for (int p = 0; p < kQsaScorePools; ++p) {
#pragma unroll
    for (int h = 0; h < kQsaMaxHeads; ++h) {
      acc[p][h] = 0.0f;
    }
  }
  const bool vec = d % (kQsaWarp * kQsaScoreVec) == 0;
  const int step = vec ? kQsaWarp * kQsaScoreVec : kQsaWarp;
  for (int base = vec ? lane * kQsaScoreVec : lane; base < d; base += step) {
    float k[kQsaScorePools][kQsaScoreVec];
#pragma unroll
    for (int p = 0; p < kQsaScorePools; ++p) {
      const K *src = base < split ? key[p] : key_hi[p];
      if (vec) {
        qsa_load4(src + base, k[p]);
      } else {
        k[p][0] = qsa_float(src[base]);
      }
    }
    const int n = vec ? kQsaScoreVec : 1;
#pragma unroll
    for (int h = 0; h < kQsaMaxHeads; ++h) {
      if (h < heads) {
        for (int e = 0; e < n; ++e) {
          const float qv = qs[h * d + base + e];
#pragma unroll
          for (int p = 0; p < kQsaScorePools; ++p) {
            acc[p][h] = fmaf(qv, k[p][e], acc[p][h]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int p = 0; p < kQsaScorePools; ++p) {
    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < kQsaMaxHeads; ++h) {
      if (h < heads) {
        float v = acc[p][h];
#pragma unroll
        for (int o = kQsaWarp / 2; o > 0; o >>= 1) {
          v += __shfl_xor_sync(0xffffffffu, v, o);
        }
        total += fmaxf(v, 0.0f);
      }
    }
    if (lane == 0 && first + p < pools) {
      scores[static_cast<int64_t>(row) * pools + first + p] = total * scale;
    }
  }
}

template <typename Q, typename K>
int qsa_scores_launch(const void *q, const void *keys, const void *keys_hi, const uint32_t *cells, float *scores,
                      int rows, int rows_per_seq, int heads, int d, int split, int pools, float scale,
                      cudaStream_t stream) {
  const int per_block = kQsaScoreWarps * kQsaScorePools;
  const dim3 grid((pools + per_block - 1) / per_block, rows);
  const size_t smem = static_cast<size_t>(heads) * d * sizeof(float);
  qsa_scores_kernel<Q, K><<<grid, kQsaScoreWarps * kQsaWarp, smem, stream>>>(
      static_cast<const Q *>(q), static_cast<const K *>(keys), static_cast<const K *>(keys_hi), cells, scores,
      rows_per_seq, heads, d, split, pools, scale);
  return static_cast<int>(cudaGetLastError());
}

template <typename Q>
int qsa_scores_keys(int key_dtype, const void *q, const void *keys, const void *keys_hi, const uint32_t *cells,
                    float *scores, int rows, int rows_per_seq, int heads, int d, int split, int pools, float scale,
                    cudaStream_t stream) {
  switch (key_dtype) {
  case 0: return qsa_scores_launch<Q, __half>(q, keys, keys_hi, cells, scores, rows, rows_per_seq, heads, d, split, pools, scale, stream);
  case 1: return qsa_scores_launch<Q, __nv_bfloat16>(q, keys, keys_hi, cells, scores, rows, rows_per_seq, heads, d, split, pools, scale, stream);
  case 2: return qsa_scores_launch<Q, float>(q, keys, keys_hi, cells, scores, rows, rows_per_seq, heads, d, split, pools, scale, stream);
  default: return static_cast<int>(cudaErrorInvalidValue);
  }
}

// The indexer's queries as QSA scores them, f32: each head RMS-normed (times the f32 `weight`), then its first
// 2 * half dims rotated by the row's cos | sin (`rotation`, the row's first 2 * half values). One block a row.
template <typename T>
__global__ void qsa_index_queries_kernel(const T *__restrict__ q, int64_t row_stride, const float *__restrict__ weight,
                                         const T *__restrict__ rotation, float *__restrict__ out, int heads, int d,
                                         int half, float eps) {
  extern __shared__ float x[];
  __shared__ float inv[kQsaMaxHeads];
  const int row = blockIdx.x;
  const T *src = q + row * row_stride;
  for (int i = threadIdx.x; i < heads * d; i += blockDim.x) {
    x[i] = qsa_float(src[i]);
  }
  __syncthreads();
  const int lane = threadIdx.x % kQsaWarp, warp = threadIdx.x / kQsaWarp;
  for (int h = warp; h < heads; h += blockDim.x / kQsaWarp) {
    float ss = 0.0f;
    for (int i = lane; i < d; i += kQsaWarp) {
      ss = fmaf(x[h * d + i], x[h * d + i], ss);
    }
#pragma unroll
    for (int o = kQsaWarp / 2; o > 0; o >>= 1) {
      ss += __shfl_xor_sync(0xffffffffu, ss, o);
    }
    if (lane == 0) {
      inv[h] = rsqrtf(ss / static_cast<float>(d) + eps);
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < heads * d; i += blockDim.x) {
    x[i] *= inv[i / d] * weight[i % d];
  }
  __syncthreads();
  const T *rot = rotation + static_cast<int64_t>(row) * d;
  float *dst = out + static_cast<int64_t>(row) * heads * d;
  for (int idx = threadIdx.x; idx < heads * d; idx += blockDim.x) {
    const int h = idx / d, i = idx % d;
    const float *xh = x + h * d;
    float v = xh[i];
    if (i < half) {
      v = xh[i] * qsa_float(rot[i]) - xh[i + half] * qsa_float(rot[half + i]);
    } else if (i < 2 * half) {
      v = xh[i] * qsa_float(rot[i - half]) + xh[i - half] * qsa_float(rot[i]);
    }
    dst[idx] = v;
  }
}

template <typename T>
int qsa_index_queries_launch(const void *q, int64_t row_stride, const float *weight, const void *rotation, float *out,
                             int rows, int heads, int d, int half, float eps, cudaStream_t stream) {
  const size_t smem = static_cast<size_t>(heads) * d * sizeof(float);
  qsa_index_queries_kernel<T><<<rows, 128, smem, stream>>>(static_cast<const T *>(q), row_stride, weight,
                                                          static_cast<const T *>(rotation), out, heads, d, half, eps);
  return static_cast<int>(cudaGetLastError());
}

// A per-layer device cache of kept blocks for a K/V the GPU reads from host memory: `slots` of kQsaCacheCells cells
// each, set-associative (kQsaCacheWays ways a set), LRU by a step clock. `owner[slot]` is the physical block it holds
// (a block is kQsaCacheCells consecutive cells of a page), `stamp[slot]` the step it was last kept. A step's plan gives
// each group of kQsaCacheCells kept cells a state: a slot it reads (>= 0), a slot it fills from the host (<= -2, as
// -(slot + 2)), or kQsaUncached (read from the host only).
constexpr int kQsaCacheCells = 4;
constexpr int kQsaCacheWays = 16;
constexpr int kQsaUncached = -1;
constexpr uint32_t kQsaCacheEmpty = UINT32_MAX;

__global__ void qsa_cache_advance_kernel(uint32_t *__restrict__ clock) { clock[0] += 1; }

// One thread a (row, group): a group of four consecutive, block-aligned kept cells is looked up; a hit stamps its
// slot, a miss joins its set's list (past kQsaCacheWays misses a set, it reads the host uncached).
__global__ void qsa_cache_lookup_kernel(const uint32_t *__restrict__ table, const uint32_t *__restrict__ cells,
                                        const uint32_t *__restrict__ kept, const uint32_t *__restrict__ owner,
                                        uint32_t *__restrict__ stamp, const uint32_t *__restrict__ clock,
                                        int *__restrict__ slot_of, uint32_t *__restrict__ block_of,
                                        uint32_t *__restrict__ set_count, uint32_t *__restrict__ set_items, int rows,
                                        int width, int table_width, int block_size, int sets) {
  const int groups = (width + kQsaCacheCells - 1) / kQsaCacheCells;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * groups) {
    return;
  }
  const int row = idx / groups, group = idx % groups;
  const int first = group * kQsaCacheCells;
  const uint32_t *row_cells = cells + static_cast<int64_t>(row) * width;
  bool cacheable = first + kQsaCacheCells <= width &&
                   static_cast<uint32_t>(first + kQsaCacheCells) <= kept[row] &&
                   row_cells[first] % kQsaCacheCells == 0;
  for (int m = 1; cacheable && m < kQsaCacheCells; ++m) {
    cacheable = row_cells[first + m] == row_cells[first] + m;
  }
  slot_of[idx] = kQsaUncached;
  if (!cacheable) {
    return;
  }
  const uint32_t position = row_cells[first];
  const uint32_t page = table[static_cast<int64_t>(row) * table_width + position / block_size];
  const uint32_t block = (page * block_size + position % block_size) / kQsaCacheCells;
  block_of[idx] = block;
  const int set = static_cast<int>(block & static_cast<uint32_t>(sets - 1));
  for (int w = 0; w < kQsaCacheWays; ++w) {
    const int slot = set * kQsaCacheWays + w;
    if (owner[slot] == block) {
      stamp[slot] = clock[0];
      slot_of[idx] = slot;
      return;
    }
  }
  const uint32_t n = atomicAdd(&set_count[set], 1u);
  if (n < kQsaCacheWays) {
    set_items[set * kQsaCacheWays + n] = static_cast<uint32_t>(idx);
  }
}

// One thread a set: each listed miss takes the least recently kept way this step has not kept (a block two rows miss
// together takes one slot), or reads the host uncached when every way is in this step's use.
__global__ void qsa_cache_assign_kernel(uint32_t *__restrict__ owner, uint32_t *__restrict__ stamp,
                                        const uint32_t *__restrict__ clock, int *__restrict__ slot_of,
                                        const uint32_t *__restrict__ block_of, const uint32_t *__restrict__ set_count,
                                        const uint32_t *__restrict__ set_items, int sets) {
  const int set = blockIdx.x * blockDim.x + threadIdx.x;
  if (set >= sets) {
    return;
  }
  const uint32_t now = clock[0];
  const int n = min(static_cast<int>(set_count[set]), kQsaCacheWays);
  for (int i = 0; i < n; ++i) {
    const uint32_t idx = set_items[set * kQsaCacheWays + i];
    const uint32_t block = block_of[idx];
    int chosen = -1;
    for (int w = 0; w < kQsaCacheWays; ++w) {
      const int slot = set * kQsaCacheWays + w;
      if (owner[slot] == block && stamp[slot] == now) {
        chosen = slot;
      }
    }
    if (chosen < 0) {
      for (int w = 0; w < kQsaCacheWays; ++w) {
        const int slot = set * kQsaCacheWays + w;
        if (stamp[slot] != now && (chosen < 0 || stamp[slot] < stamp[chosen])) {
          chosen = slot;
        }
      }
      if (chosen < 0) {
        continue;
      }
      owner[chosen] = block;
      stamp[chosen] = now;
    }
    slot_of[idx] = -(chosen + 2);
  }
}

// As qsa_gather_cells_kernel, through the plan: a kept group's cells come from its slot, or from the host into the
// compact cache and its slot, or from the host alone.
template <typename Word>
__global__ void qsa_gather_cells_cached_kernel(const Word *__restrict__ cache, const uint32_t *__restrict__ table,
                                               const uint32_t *__restrict__ cells, Word *__restrict__ out,
                                               const int *__restrict__ slot_of, Word *__restrict__ cached, int width,
                                               int table_width, int blocks_per_row, int heads, int block_size,
                                               int row_words) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / kQsaWarp;
  const int lane = threadIdx.x % kQsaWarp;
  const int slots = blocks_per_row * block_size;
  const int row = blockIdx.y;
  const int slot = warp / heads;
  const int head = warp % heads;
  if (slot >= slots) {
    return;
  }
  const uint32_t *row_cells = cells + static_cast<int64_t>(row) * width;
  const int groups = (width + kQsaCacheCells - 1) / kQsaCacheCells;
  const int state = slot < width ? slot_of[static_cast<int64_t>(row) * groups + slot / kQsaCacheCells] : kQsaUncached;
  const int64_t out_page = static_cast<int64_t>(row) * blocks_per_row + slot / block_size;
  const int64_t dst = ((out_page * heads + head) * block_size + slot % block_size) * row_words;
  const auto cached_at = [&](int s) {
    return ((static_cast<int64_t>(s) * heads + head) * kQsaCacheCells + slot % kQsaCacheCells) * row_words;
  };
  if (state >= 0) {
    const int64_t src = cached_at(state);
    for (int w = lane; w < row_words; w += kQsaWarp) {
      out[dst + w] = cached[src + w];
    }
    return;
  }
  const uint32_t position = row_cells[slot < width ? slot : 0];
  const int64_t page = table[static_cast<int64_t>(row) * table_width + position / block_size];
  const int64_t src = ((page * heads + head) * block_size + position % block_size) * row_words;
  if (state == kQsaUncached) {
    for (int w = lane; w < row_words; w += kQsaWarp) {
      out[dst + w] = cache[src + w];
    }
    return;
  }
  const int64_t fill = cached_at(-state - 2);
  for (int w = lane; w < row_words; w += kQsaWarp) {
    const Word value = cache[src + w];
    out[dst + w] = value;
    cached[fill + w] = value;
  }
}

// One thread a written cell: a cached block holding it drops out (its contents changed).
__global__ void qsa_cache_invalidate_kernel(const int64_t *__restrict__ slot_mapping, int n,
                                            uint32_t *__restrict__ owner, int sets) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || slot_mapping[i] < 0) {
    return;
  }
  const uint32_t block = static_cast<uint32_t>(slot_mapping[i] / kQsaCacheCells);
  const int set = static_cast<int>(block & static_cast<uint32_t>(sets - 1));
  for (int w = 0; w < kQsaCacheWays; ++w) {
    const int slot = set * kQsaCacheWays + w;
    if (owner[slot] == block) {
      owner[slot] = kQsaCacheEmpty;
    }
  }
}

template <typename Word>
int qsa_gather_cells_cached_launch(const void *cache, const uint32_t *table, const uint32_t *cells, void *out,
                                   const int *slot_of, void *cached, int rows, int width, int table_width,
                                   int blocks_per_row, int heads, int block_size, int row_bytes, cudaStream_t stream) {
  const int warps = blocks_per_row * block_size * heads;
  const int warps_per_block = kQsaThreads / kQsaWarp;
  const dim3 grid((warps + warps_per_block - 1) / warps_per_block, rows);
  qsa_gather_cells_cached_kernel<Word><<<grid, kQsaThreads, 0, stream>>>(
      static_cast<const Word *>(cache), table, cells, static_cast<Word *>(out), slot_of, static_cast<Word *>(cached),
      width, table_width, blocks_per_row, heads, block_size, row_bytes / static_cast<int>(sizeof(Word)));
  return static_cast<int>(cudaGetLastError());
}

} // namespace

// Dtype codes: 0 f16, 1 bf16, 2 f32. `q` is (rows, heads, d), `keys` (cells, d), `cells` (rows / rows_per_seq, pools).
// `keys_hi` null: whole keys in `keys`, `split` == `d`.
extern "C" int qsa_scores(const void *q, int q_dtype, const void *keys, const void *keys_hi, int key_dtype,
                          const uint32_t *cells, float *scores, int rows, int rows_per_seq, int heads, int d, int split,
                          int pools, float scale, int64_t stream) {
  if (heads > kQsaMaxHeads || split % 4 != 0 || split > d || (keys_hi == nullptr && split != d)) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  switch (q_dtype) {
  case 0: return qsa_scores_keys<__half>(key_dtype, q, keys, keys_hi, cells, scores, rows, rows_per_seq, heads, d, split, pools, scale, s);
  case 1: return qsa_scores_keys<__nv_bfloat16>(key_dtype, q, keys, keys_hi, cells, scores, rows, rows_per_seq, heads, d, split, pools, scale, s);
  case 2: return qsa_scores_keys<float>(key_dtype, q, keys, keys_hi, cells, scores, rows, rows_per_seq, heads, d, split, pools, scale, s);
  default: return static_cast<int>(cudaErrorInvalidValue);
  }
}

extern "C" int qsa_decode_plan(const uint32_t *table,
                               const uint32_t *context_lens, uint32_t *plan,
                               int rows, int table_width, int block_size,
                               int ratio, int k, int pools, int64_t stream) {
  qsa_decode_plan_kernel<<<rows, 256, 0,
                           reinterpret_cast<cudaStream_t>(stream)>>>(
      table, context_lens, plan, table_width, block_size, ratio, k, pools);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int qsa_select_mask(const float *scores, const uint32_t *positions,
                               void *mask, int rows, int n_pool, int n_kv,
                               int k, int ratio, int64_t stream) {
  const size_t chosen_bytes = static_cast<size_t>((n_pool + 31) / 32) * 4;
  qsa_select_mask_kernel<<<rows, kQsaThreads, chosen_bytes,
                           reinterpret_cast<cudaStream_t>(stream)>>>(
      scores, positions, static_cast<__half *>(mask), n_pool, n_kv, k, ratio);
  return static_cast<int>(cudaGetLastError());
}

// `segments` above 1: a first pass narrows each row to its segments' top k (`candidates` and `candidate_blocks`,
// `rows * segments * k` each), and the row's selection reads those.
extern "C" int qsa_select_cells(const float *scores, const uint32_t *positions,
                                uint32_t *cells, int rows, int n_pool,
                                int width, int k, int ratio, int segments,
                                float *candidates, uint32_t *candidate_blocks,
                                int64_t stream) {
  const auto s = reinterpret_cast<cudaStream_t>(stream);
  if (segments > 1) {
    const int segment = (n_pool + segments - 1) / segments;
    qsa_select_segments_kernel<<<dim3(segments, rows), kQsaThreads, 0, s>>>(
        scores, positions, candidates, candidate_blocks, n_pool, segment, k, ratio);
  } else {
    candidates = nullptr;
    candidate_blocks = nullptr;
  }
  qsa_select_cells_kernel<<<rows, kQsaThreads, 0, s>>>(
      scores, positions, cells, n_pool, width, k, ratio, candidates, candidate_blocks, segments * k);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int qsa_gather_cells(const void *cache, const uint32_t *table,
                                const uint32_t *cells, void *out, int rows,
                                int width, int table_width, int blocks_per_row,
                                int heads, int block_size, int row_bytes,
                                int64_t stream) {
  const auto s = reinterpret_cast<cudaStream_t>(stream);
  if (row_bytes % 16 == 0) {
    return qsa_gather_cells_launch<uint4>(cache, table, cells, out, rows, width,
                                          table_width, blocks_per_row, heads,
                                          block_size, row_bytes, s);
  }
  if (row_bytes % 4 == 0) {
    return qsa_gather_cells_launch<uint32_t>(cache, table, cells, out, rows,
                                             width, table_width, blocks_per_row,
                                             heads, block_size, row_bytes, s);
  }
  return qsa_gather_cells_launch<uint8_t>(cache, table, cells, out, rows, width,
                                          table_width, blocks_per_row, heads,
                                          block_size, row_bytes, s);
}

// `q` rows `row_stride` elements apart, each `heads * d` contiguous; `rotation` (rows, d) of q's dtype; out f32
// (rows, heads, d).
extern "C" int qsa_index_queries(const void *q, int dtype, int64_t row_stride, const float *weight,
                                 const void *rotation, float *out, int rows, int heads, int d, int half, float eps,
                                 int64_t stream) {
  if (heads > kQsaMaxHeads) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  switch (dtype) {
  case 0: return qsa_index_queries_launch<__half>(q, row_stride, weight, rotation, out, rows, heads, d, half, eps, s);
  case 1: return qsa_index_queries_launch<__nv_bfloat16>(q, row_stride, weight, rotation, out, rows, heads, d, half, eps, s);
  case 2: return qsa_index_queries_launch<float>(q, row_stride, weight, rotation, out, rows, heads, d, half, eps, s);
  default: return static_cast<int>(cudaErrorInvalidValue);
  }
}

// A step's cache plan for `rows` rows of `width` kept cells (`kept` a row): `slot_of` and `block_of` take one entry a
// group of kQsaCacheCells cells, `set_count` (zeroed) one a set, `set_items` kQsaCacheWays a set.
extern "C" int qsa_cache_plan(const uint32_t *table, const uint32_t *cells, const uint32_t *kept, uint32_t *owner,
                              uint32_t *stamp, uint32_t *clock, int *slot_of, uint32_t *block_of, uint32_t *set_count,
                              uint32_t *set_items, int rows, int width, int table_width, int block_size, int sets,
                              int64_t stream) {
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  if (sets <= 0 || (sets & (sets - 1)) != 0 || block_size % kQsaCacheCells != 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  qsa_cache_advance_kernel<<<1, 1, 0, s>>>(clock);
  const int entries = rows * ((width + kQsaCacheCells - 1) / kQsaCacheCells);
  qsa_cache_lookup_kernel<<<(entries + 255) / 256, 256, 0, s>>>(table, cells, kept, owner, stamp, clock, slot_of,
                                                               block_of, set_count, set_items, rows, width,
                                                               table_width, block_size, sets);
  qsa_cache_assign_kernel<<<(sets + 255) / 256, 256, 0, s>>>(owner, stamp, clock, slot_of, block_of, set_count,
                                                             set_items, sets);
  return static_cast<int>(cudaGetLastError());
}

// As qsa_gather_cells, through a step's plan and the layer's cache of `row_bytes` rows (kQsaCacheCells a slot).
extern "C" int qsa_gather_cells_cached(const void *cache, const uint32_t *table, const uint32_t *cells, void *out,
                                       const int *slot_of, void *cached, int rows, int width, int table_width,
                                       int blocks_per_row, int heads, int block_size, int row_bytes, int64_t stream) {
  const auto s = reinterpret_cast<cudaStream_t>(stream);
  if (row_bytes % 16 == 0) {
    return qsa_gather_cells_cached_launch<uint4>(cache, table, cells, out, slot_of, cached, rows, width, table_width,
                                                 blocks_per_row, heads, block_size, row_bytes, s);
  }
  if (row_bytes % 4 == 0) {
    return qsa_gather_cells_cached_launch<uint32_t>(cache, table, cells, out, slot_of, cached, rows, width,
                                                    table_width, blocks_per_row, heads, block_size, row_bytes, s);
  }
  return qsa_gather_cells_cached_launch<uint8_t>(cache, table, cells, out, slot_of, cached, rows, width, table_width,
                                                 blocks_per_row, heads, block_size, row_bytes, s);
}

// Drops the cached blocks holding any of `n` written cells (`slot_mapping`, -1 for none).
extern "C" int qsa_cache_invalidate(const int64_t *slot_mapping, int n, uint32_t *owner, int sets, int64_t stream) {
  if (n == 0) {
    return 0;
  }
  qsa_cache_invalidate_kernel<<<(n + 255) / 256, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      slot_mapping, n, owner, sets);
  return static_cast<int>(cudaGetLastError());
}

// Empties every slot of a layer's cache (`slots` owners), after its K/V took whole pages another way (a prefix import).
extern "C" int qsa_cache_clear(uint32_t *owner, int slots, int64_t stream) {
  return static_cast<int>(cudaMemsetAsync(owner, 0xff, static_cast<size_t>(slots) * sizeof(uint32_t),
                                          reinterpret_cast<cudaStream_t>(stream)));
}

namespace {
// One block a staged page: page `pages[dst]` of the cache copied whole into page `dst` of `out`.
template <typename Word>
__global__ void stage_pages_kernel(const Word *__restrict__ cache, const uint32_t *__restrict__ pages,
                                   Word *__restrict__ out, int page_words) {
  const int64_t dst = blockIdx.x;
  const int64_t src = pages[dst];
  for (int w = threadIdx.x; w < page_words; w += blockDim.x) {
    out[dst * page_words + w] = cache[src * page_words + w];
  }
}

template <typename Word>
int stage_pages_launch(const void *cache, const uint32_t *pages, void *out, int n_pages, int page_bytes,
                       cudaStream_t stream) {
  if (n_pages == 0) {
    return 0;
  }
  stage_pages_kernel<Word><<<n_pages, 256, 0, stream>>>(static_cast<const Word *>(cache), pages,
                                                         static_cast<Word *>(out),
                                                         page_bytes / static_cast<int>(sizeof(Word)));
  return static_cast<int>(cudaGetLastError());
}
} // namespace

// Copies `n_pages` whole pages of `page_bytes` (`pages` the sources) into consecutive pages of `out`: a K/V in host
// memory read once a step in large runs, rather than tile by tile over the bus by attention.
extern "C" int stage_pages(const void *cache, const uint32_t *pages, void *out, int n_pages, int page_bytes,
                           int64_t stream) {
  const auto s = reinterpret_cast<cudaStream_t>(stream);
  if (page_bytes % 16 == 0) {
    return stage_pages_launch<uint4>(cache, pages, out, n_pages, page_bytes, s);
  }
  return stage_pages_launch<uint8_t>(cache, pages, out, n_pages, page_bytes, s);
}

namespace {
constexpr uint32_t kQsaUnionEmpty = 0xffffffffu;

__device__ __forceinline__ uint32_t qsa_union_hash(uint32_t block) { return block * 2654435761u; }

// A (row, group)'s block when its kQsaCacheCells cells are one whole kept block, else kQsaUnionEmpty.
__device__ __forceinline__ uint32_t qsa_union_block(const uint32_t *table, const uint32_t *cells,
                                                    const uint32_t *kept, int row, int group, int width,
                                                    int table_width, int block_size) {
  const int first = group * kQsaCacheCells;
  const uint32_t *row_cells = cells + static_cast<int64_t>(row) * width;
  bool whole = first + kQsaCacheCells <= width &&
               static_cast<uint32_t>(first + kQsaCacheCells) <= kept[row] &&
               row_cells[first] % kQsaCacheCells == 0;
  for (int m = 1; whole && m < kQsaCacheCells; ++m) {
    whole = row_cells[first + m] == row_cells[first] + m;
  }
  if (!whole) {
    return kQsaUnionEmpty;
  }
  const uint32_t position = row_cells[first];
  const uint32_t page = table[static_cast<int64_t>(row) * table_width + position / block_size];
  return (page * block_size + position % block_size) / kQsaCacheCells;
}

// One thread a (row, group): its block into the open-addressed set, the first to claim it giving it the next slot.
__global__ void qsa_union_insert_kernel(const uint32_t *__restrict__ table, const uint32_t *__restrict__ cells,
                                        const uint32_t *__restrict__ kept, uint32_t *__restrict__ keys,
                                        int *__restrict__ values, uint32_t *__restrict__ slot_blocks,
                                        uint32_t *__restrict__ count, int rows, int width, int table_width,
                                        int block_size, uint32_t mask) {
  const int groups = (width + kQsaCacheCells - 1) / kQsaCacheCells;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * groups) {
    return;
  }
  const uint32_t block =
      qsa_union_block(table, cells, kept, idx / groups, idx % groups, width, table_width, block_size);
  if (block == kQsaUnionEmpty) {
    return;
  }
  for (uint32_t h = qsa_union_hash(block) & mask;; h = (h + 1) & mask) {
    const uint32_t prev = atomicCAS(&keys[h], kQsaUnionEmpty, block);
    if (prev == kQsaUnionEmpty) {
      const uint32_t slot = atomicAdd(count, 1u);
      values[h] = static_cast<int>(slot);
      slot_blocks[slot] = block;
      return;
    }
    if (prev == block) {
      return;
    }
  }
}

// One thread a (row, group): the slot its block took, or kQsaUncached for a group that is not a whole block.
__global__ void qsa_union_lookup_kernel(const uint32_t *__restrict__ table, const uint32_t *__restrict__ cells,
                                        const uint32_t *__restrict__ kept, const uint32_t *__restrict__ keys,
                                        const int *__restrict__ values, int *__restrict__ slot_of, int rows,
                                        int width, int table_width, int block_size, uint32_t mask) {
  const int groups = (width + kQsaCacheCells - 1) / kQsaCacheCells;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * groups) {
    return;
  }
  const uint32_t block =
      qsa_union_block(table, cells, kept, idx / groups, idx % groups, width, table_width, block_size);
  slot_of[idx] = kQsaUncached;
  if (block == kQsaUnionEmpty) {
    return;
  }
  for (uint32_t h = qsa_union_hash(block) & mask;; h = (h + 1) & mask) {
    if (keys[h] == block) {
      slot_of[idx] = values[h];
      return;
    }
  }
}

// One warp a (slot, head): the slot's block copied out of the cache once, kQsaCacheCells rows.
template <typename Word>
__global__ void qsa_union_fill_kernel(const Word *__restrict__ cache, const uint32_t *__restrict__ slot_blocks,
                                      const uint32_t *__restrict__ count, Word *__restrict__ slots, int capacity,
                                      int heads, int block_size, int row_words) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / kQsaWarp;
  const int lane = threadIdx.x % kQsaWarp;
  const int slot = warp / heads, head = warp % heads;
  if (slot >= capacity || static_cast<uint32_t>(slot) >= *count) {
    return;
  }
  const int64_t cell = static_cast<int64_t>(slot_blocks[slot]) * kQsaCacheCells;
  const int64_t page = cell / block_size, offset = cell % block_size;
  for (int m = 0; m < kQsaCacheCells; ++m) {
    const int64_t src = ((page * heads + head) * block_size + offset + m) * row_words;
    const int64_t dst = ((static_cast<int64_t>(slot) * heads + head) * kQsaCacheCells + m) * row_words;
    for (int w = lane; w < row_words; w += kQsaWarp) {
      slots[dst + w] = cache[src + w];
    }
  }
}

template <typename Word>
int qsa_union_fill_launch(const void *cache, const uint32_t *slot_blocks, const uint32_t *count, void *slots,
                          int capacity, int heads, int block_size, int row_bytes, cudaStream_t stream) {
  const int warps = capacity * heads;
  const int warps_per_block = kQsaThreads / kQsaWarp;
  qsa_union_fill_kernel<Word><<<(warps + warps_per_block - 1) / warps_per_block, kQsaThreads, 0, stream>>>(
      static_cast<const Word *>(cache), slot_blocks, count, static_cast<Word *>(slots), capacity, heads, block_size,
      row_bytes / static_cast<int>(sizeof(Word)));
  return static_cast<int>(cudaGetLastError());
}
} // namespace

// The distinct whole blocks the rows keep, each given a slot (`slot_blocks`, `count` of them) and every (row, group)
// the slot of its block (`slot_of`, kQsaUncached past them): `keys` (filled with 0xff) and `values` are a set of
// `mask + 1` entries, at least twice the groups.
extern "C" int qsa_union_plan(const uint32_t *table, const uint32_t *cells, const uint32_t *kept, uint32_t *keys,
                              int *values, uint32_t *slot_blocks, uint32_t *count, int *slot_of, int rows, int width,
                              int table_width, int block_size, uint32_t mask, int64_t stream) {
  const auto s = reinterpret_cast<cudaStream_t>(stream);
  const int entries = rows * ((width + kQsaCacheCells - 1) / kQsaCacheCells);
  qsa_union_insert_kernel<<<(entries + 255) / 256, 256, 0, s>>>(table, cells, kept, keys, values, slot_blocks, count,
                                                                rows, width, table_width, block_size, mask);
  qsa_union_lookup_kernel<<<(entries + 255) / 256, 256, 0, s>>>(table, cells, kept, keys, values, slot_of, rows, width,
                                                                table_width, block_size, mask);
  return static_cast<int>(cudaGetLastError());
}

// Copies the plan's `count` slots' blocks out of a paged HND cache into `slots` (`capacity` of them).
extern "C" int qsa_union_fill(const void *cache, const uint32_t *slot_blocks, const uint32_t *count, void *slots,
                              int capacity, int heads, int block_size, int row_bytes, int64_t stream) {
  const auto s = reinterpret_cast<cudaStream_t>(stream);
  if (row_bytes % 16 == 0) {
    return qsa_union_fill_launch<uint4>(cache, slot_blocks, count, slots, capacity, heads, block_size, row_bytes, s);
  }
  if (row_bytes % 4 == 0) {
    return qsa_union_fill_launch<uint32_t>(cache, slot_blocks, count, slots, capacity, heads, block_size, row_bytes,
                                           s);
  }
  return qsa_union_fill_launch<uint8_t>(cache, slot_blocks, count, slots, capacity, heads, block_size, row_bytes, s);
}

#include "rows.metal"

#include <metal_simdgroup_matrix>

constant bool attention_masked [[function_constant(0)]];
// never with a mask, which hides the later keys itself
constant bool attention_causal [[function_constant(1)]];

struct AttentionParams {
  int heads;
  int groups; // query heads a key head serves
  int queries;
  int keys;
  float scale;
  // batch, head, row (and column, for the mask)
  ulong q_strides[3];
  ulong k_strides[3];
  ulong v_strides[3];
  ulong mask_strides[4];
};

// 16 bytes past a row keep a tile's rows out of step with the memory banks
constant constexpr int PAD = 8;
constant constexpr int RUNS = 4;
constant constexpr int SIZE = 8;
// a mask's bias from here down hides its key
constant constexpr float HIDDEN = -1e30f;

// a tile's rows, zeros past the last, a thread copying a quarter of one at once
template <typename T, int D, int ROWS, int THREADS>
inline void load_rows(threadgroup T *tile, const device T *src, ulong stride,
                      int rows, int thread_id) {
  struct Run {
    T values[D / RUNS];
  };
  const int at = thread_id % RUNS * (D / RUNS);
#pragma clang loop unroll(full)
  for (int row = thread_id / RUNS; row < ROWS; row += THREADS / RUNS) {
    threadgroup Run &run = *(threadgroup Run *)(tile + row * (D + PAD) + at);
    if (row < rows) {
      run = *(const device Run *)(src + ulong(row) * stride + at);
    } else {
#pragma clang loop unroll(full)
      for (int i = 0; i < D / RUNS; i++) {
        run.values[i] = T(0);
      }
    }
  }
}

// `reduce` over a row of 8 whose values pair up by lane
#define across_row(x, reduce)                                                  \
  x = reduce(x, simd_shuffle_xor(x, ushort(1)));                               \
  x = reduce(x, simd_shuffle_xor(x, ushort(8)))

inline float add(float a, float b) { return a + b; }

// After MLX's steel attention: a simdgroup per 8 queries over key tiles they
// share. The scores are scaled in f32, where MLX scales the queries in T.
template <typename T, int D, int Q, int K>
[[kernel, max_total_threads_per_threadgroup(Q *RUNS)]] void
attention(const device T *queries [[buffer(0)]],
          const device T *keys [[buffer(1)]],
          const device T *values [[buffer(2)]], device T *out [[buffer(3)]],
          constant AttentionParams &p [[buffer(4)]],
          const device T *mask
          [[buffer(5), function_constant(attention_masked)]],
          uint3 tile [[threadgroup_position_in_grid]],
          uint simd [[simdgroup_index_in_threadgroup]],
          uint lane [[thread_index_in_simdgroup]]) {
  constexpr int THREADS = Q * RUNS;
  constexpr int STRIDE = D + PAD;
  threadgroup T query_tile[Q * STRIDE];
  threadgroup T key_tile[K * STRIDE];

  const ulong batch = tile.z, head = tile.y, kv_head = head / uint(p.groups);
  const int first_query = int(tile.x) * Q;
  queries += batch * p.q_strides[0] + head * p.q_strides[1] +
             ulong(first_query) * p.q_strides[2];
  keys += batch * p.k_strides[0] + kv_head * p.k_strides[1];
  values += batch * p.v_strides[0] + kv_head * p.v_strides[1];

  const int thread_id = simd * 32 + lane;
  load_rows<T, D, Q, THREADS>(query_tile, queries, p.q_strides[2],
                              p.queries - first_query, thread_id);
  const threadgroup T *q_rows = query_tile + simd * SIZE * STRIDE;

  // where the lane's two values of an 8x8 matrix sit
  const int row = (lane >> 4) * 4 + ((lane >> 1) & 3);
  const int column = ((lane >> 3) & 1) * 4 + (lane & 1) * 2;
  const int query = first_query + simd * SIZE + row;
  // queries end with the keys
  const int last_seen = p.keys - p.queries + query;
  const int mask_step = int(p.mask_strides[3]);
  if (attention_masked) {
    mask += batch * p.mask_strides[0] + head * p.mask_strides[1] +
            ulong(query) * p.mask_strides[2];
  }

  simdgroup_float8x8 sums[D / SIZE];
#pragma clang loop unroll(full)
  for (int i = 0; i < D / SIZE; i++) {
    sums[i] = simdgroup_float8x8(0.0f);
  }
  float largest = LOWEST;
  float total = 0.0f;

  const int end = attention_causal
                      ? min(p.keys, p.keys - p.queries + first_query + Q)
                      : p.keys;
  for (int first = 0; first < end; first += K) {
    const int rows = p.keys - first;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    load_rows<T, D, K, THREADS>(key_tile, keys + ulong(first) * p.k_strides[2],
                                p.k_strides[2], rows, thread_id);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // what each score starts from, LOWEST for a hidden key
    float biases[K / SIZE][2];
    bool sees = false;
#pragma clang loop unroll(full)
    for (int i = 0; i < K / SIZE; i++) {
#pragma clang loop unroll(full)
      for (int j = 0; j < 2; j++) {
        const int key = first + i * SIZE + column + j;
        bool seen = query < p.queries && key < p.keys &&
                    !(attention_causal && key > last_seen);
        float bias = 0.0f;
        if (attention_masked && seen) {
          bias = float(mask[key * mask_step]);
          seen = bias > HIDDEN;
          bias *= M_LOG2E_F;
        }
        biases[i][j] = seen ? bias : LOWEST;
        sees |= seen;
      }
    }
    // a tile no query here sees, as half of a causal prompt's, costs only loads
    sees = simd_any(sees);

    simdgroup_float8x8 products[K / SIZE];
#pragma clang loop unroll(full)
    for (int i = 0; i < K / SIZE; i++) {
      products[i] = simdgroup_float8x8(0.0f);
    }
    if (sees) {
#pragma clang loop unroll(full)
      for (int d = 0; d < D; d += SIZE) {
        simdgroup_matrix<T, 8, 8> q;
        simdgroup_load(q, q_rows + d, STRIDE);
#pragma clang loop unroll(full)
        for (int i = 0; i < K / SIZE; i++) {
          simdgroup_matrix<T, 8, 8> k;
          // transposed, and faster than simdgroup_load's transpose
#pragma clang loop unroll(full)
          for (int j = 0; j < 2; j++) {
            k.thread_elements()[j] =
                key_tile[(i * SIZE + column + j) * STRIDE + d + row];
          }
          simdgroup_multiply_accumulate(products[i], q, k, products[i]);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    load_rows<T, D, K, THREADS>(key_tile,
                                values + ulong(first) * p.v_strides[2],
                                p.v_strides[2], rows, thread_id);

    // exponents of 2
    float scores[K / SIZE][2];
    float tile_largest = LOWEST;
#pragma clang loop unroll(full)
    for (int i = 0; i < K / SIZE; i++) {
#pragma clang loop unroll(full)
      for (int j = 0; j < 2; j++) {
        const float score = products[i].thread_elements()[j] * p.scale;
        scores[i][j] =
            biases[i][j] == LOWEST ? LOWEST : score + biases[i][j];
        tile_largest = max(tile_largest, scores[i][j]);
      }
    }
    across_row(tile_largest, max);

    const float new_largest = max(largest, tile_largest);
    const float decay = exp2(largest - new_largest);
    largest = new_largest;
    float tile_total = 0.0f;
    simdgroup_float8x8 weights[K / SIZE];
#pragma clang loop unroll(full)
    for (int i = 0; i < K / SIZE; i++) {
#pragma clang loop unroll(full)
      for (int j = 0; j < 2; j++) {
        const float weight =
            scores[i][j] == LOWEST ? 0.0f : exp2(scores[i][j] - largest);
        weights[i].thread_elements()[j] = weight;
        tile_total += weight;
      }
    }
    across_row(tile_total, add);
    total = total * decay + tile_total;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sees) {
      continue;
    }
#pragma clang loop unroll(full)
    for (int i = 0; i < D / SIZE; i++) {
#pragma clang loop unroll(full)
      for (int j = 0; j < 2; j++) {
        sums[i].thread_elements()[j] *= decay;
      }
#pragma clang loop unroll(full)
      for (int k = 0; k < K / SIZE; k++) {
        simdgroup_matrix<T, 8, 8> v;
        simdgroup_load(v, key_tile + k * SIZE * STRIDE + i * SIZE, STRIDE);
        simdgroup_multiply_accumulate(sums[i], weights[k], v, sums[i]);
      }
    }
  }

  if (query >= p.queries) {
    return;
  }
  out +=
      ((batch * ulong(p.heads) + head) * ulong(p.queries) + ulong(query)) * D +
      column;
  // a query that sees no key gets zeros
  const float norm = total > 0.0f ? 1.0f / total : 0.0f;
#pragma clang loop unroll(full)
  for (int i = 0; i < D / SIZE; i++) {
#pragma clang loop unroll(full)
    for (int j = 0; j < 2; j++) {
      out[i * SIZE + j] = T(sums[i].thread_elements()[j] * norm);
    }
  }
}

#define instantiate_attention(name, type, d, q, k)                             \
  template [[host_name("attention_" #name "_" #d)]] [[kernel]] void            \
  attention<type, d, q, k>(const device type *, const device type *,           \
                           const device type *, device type *,                 \
                           constant AttentionParams &, const device type *,    \
                           uint3, uint, uint);

// a tile of queries and one of keys fit 32 KB of threadgroup memory: `KERNELS`
// in metal_backend/attention.rs
#define instantiate_attention_dims(name, type)                                 \
  instantiate_attention(name, type, 32, 32, 32);                               \
  instantiate_attention(name, type, 64, 32, 64);                               \
  instantiate_attention(name, type, 72, 32, 32);                               \
  instantiate_attention(name, type, 80, 32, 32);                               \
  instantiate_attention(name, type, 96, 32, 32);                               \
  instantiate_attention(name, type, 128, 32, 16);                              \
  instantiate_attention(name, type, 256, 32, 16);                              \
  instantiate_attention(name, type, 512, 8, 8)

instantiate_attention_dims(f16, half);
instantiate_attention_dims(bf16, bfloat);

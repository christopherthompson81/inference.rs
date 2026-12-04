#include "gdn_common.cuh"

// Adapted from vLLM revision c8438a3d40168ce1d9eade0dc15ccbe5d27adb68.
// Copyright contributors to the vLLM project; Apache-2.0. See third_party/flashinfer_gdn.
// The fused verify's dynamic shared memory for up to MAX_TOKENS verify rows: per row its query, key, value and
// output, decay and beta, then the pending rows a direct-transition step applies first.
__host__ __device__ constexpr size_t gdn_align16(size_t bytes) {
  return (bytes + 15) & ~(size_t)15;
}

// A tree verify also keeps each node's products with the starting state, its delta, every node pair's key-key and
// key-query dots, and each node's decay weights over its ancestors.
template <int MAX_TOKENS>
__host__ __device__ constexpr size_t gdn_spec_tree_shared_bytes() {
  constexpr size_t V = GDN_DECODE_VALUE_MAJOR_V;
  return 3 * gdn_align16(sizeof(float) * MAX_TOKENS * V) +
         4 * gdn_align16(sizeof(float) * MAX_TOKENS * MAX_TOKENS) +
         3 * gdn_align16(sizeof(float) * MAX_TOKENS);
}

template <typename T, typename StateT, bool DIRECT_TRANSITIONS, int MAX_TOKENS,
          bool TREE = false>
__host__ __device__ constexpr size_t gdn_spec_fused_shared_bytes() {
  constexpr size_t K = GDN_DECODE_VALUE_MAJOR_K;
  constexpr size_t V = GDN_DECODE_VALUE_MAJOR_V;
  constexpr size_t PENDING = DIRECT_TRANSITIONS ? MAX_TOKENS : 1;
  return (TREE ? gdn_spec_tree_shared_bytes<MAX_TOKENS>() : 0) +
         2 * gdn_align16(sizeof(float) * MAX_TOKENS * K) +
         2 * gdn_align16(sizeof(T) * MAX_TOKENS * V) +
         2 * gdn_align16(sizeof(float) * MAX_TOKENS) +
         gdn_align16(sizeof(float) * PENDING * (DIRECT_TRANSITIONS ? K : 1)) +
         gdn_align16(sizeof(float) * PENDING * (DIRECT_TRANSITIONS ? V : 1)) +
         gdn_align16(sizeof(float) * PENDING);
}

template <typename T, typename StateT, bool PAIRED_REDUCTIONS,
          bool DIRECT_TRANSITIONS, int MAX_TOKENS, bool TREE>
__global__ __launch_bounds__(GDN_SPEC_FUSED_THREADS, 2)
    void gdn_speculative_recurrence_rmsnorm_gate_value_major_128_kernel(
        const T *__restrict__ mixed_qkv, const T *__restrict__ b,
        const T *__restrict__ a, const float *__restrict__ a_log,
        const float *__restrict__ dt_bias, StateT *__restrict__ state_pool,
        T *__restrict__ output, gdn_fp8_e4m3 *__restrict__ quantized_output,
        float *__restrict__ output_scales, int scale_stride_m,
        int scale_layout, const uint32_t *__restrict__ active_slots,
        const T *__restrict__ gate, const T *__restrict__ norm_weight,
        float *__restrict__ transition_key,
        float *__restrict__ transition_delta,
        float *__restrict__ transition_decay,
        float *pending_key_banks,
        const uint32_t *__restrict__ pending_key_bank, float *pending_delta,
        float *pending_decay,
        const uint32_t *__restrict__ pending_keep_rows,
        const uint32_t *__restrict__ pending_epochs,
        uint32_t *__restrict__ recurrent_applied_epochs,
        int max_pending_rows, int pending_capacity,
        int64_t b_stride_b, int64_t b_stride_s, int64_t b_stride_h,
        int64_t a_stride_b, int64_t a_stride_s, int64_t a_stride_h,
        int64_t gate_stride_b, int64_t gate_stride_s,
        int64_t gate_stride_h, int64_t gate_stride_v, int batch_size,
        int seq_len, int num_k_heads, int num_v_heads,
        int checkpoint_lanes, int tiled_v_heads, float norm_eps,
        int sigmoid_gate, const int32_t *__restrict__ parents) {
  constexpr int K = GDN_DECODE_VALUE_MAJOR_K;
  constexpr int V = GDN_DECODE_VALUE_MAJOR_V;
  const int batch_idx = blockIdx.x;
  const int value_head = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (batch_idx >= batch_size) {
    return;
  }

  const uint32_t active_slot = active_slots[batch_idx];
  if (active_slot == GDN_SPEC_CHECKPOINT_PAD_SLOT) {
    for (int linear = tid; linear < seq_len * V;
         linear += GDN_SPEC_FUSED_THREADS) {
      const int position = linear / V;
      const int value = linear - position * V;
      const size_t offset =
          (((size_t)batch_idx * seq_len + position) * num_v_heads +
           value_head) *
              V +
          value;
      if (quantized_output != nullptr) {
        quantized_output[offset] = gdn_fp8_e4m3(0.0f);
      } else {
        output[offset] = (T)0.0f;
      }
    }
    if (quantized_output != nullptr) {
      float quant_scale;
      float inverse_quant_scale;
      gdn_fp8_quant_params(0.0f, scale_layout, quant_scale,
                           inverse_quant_scale);
      (void)quant_scale;
      for (int position = tid; position < seq_len;
           position += GDN_SPEC_FUSED_THREADS) {
        const int normalized_row =
            ((batch_idx * seq_len + position) * num_v_heads) + value_head;
        output_scales[gdn_fp8_scale_offset(normalized_row, num_v_heads,
                                           scale_stride_m)] =
            inverse_quant_scale;
      }
    }
    if constexpr (!DIRECT_TRANSITIONS) {
      if (transition_delta == nullptr) {
        return;
      }
      for (int linear = tid; linear < seq_len * V;
           linear += GDN_SPEC_FUSED_THREADS) {
        const int position = linear / V;
        const int value = linear - position * V;
        transition_delta[(((size_t)batch_idx * seq_len + position) *
                              num_v_heads +
                          value_head) *
                             V +
                         value] = 0.0f;
      }
      for (int position = tid; position < seq_len;
           position += GDN_SPEC_FUSED_THREADS) {
        transition_decay[((size_t)batch_idx * seq_len + position) *
                             num_v_heads +
                         value_head] = 0.0f;
      }
      const bool key_leader =
          tiled_v_heads ? value_head < num_k_heads
                        : value_head % (num_v_heads / num_k_heads) == 0;
      if (key_leader) {
        const int key_head = tiled_v_heads
                                 ? value_head % num_k_heads
                                 : value_head / (num_v_heads / num_k_heads);
        for (int linear = tid; linear < seq_len * K;
             linear += GDN_SPEC_FUSED_THREADS) {
          const int position = linear / K;
          const int key = linear - position * K;
          transition_key[(((size_t)batch_idx * seq_len + position) *
                              num_k_heads +
                          key_head) *
                             K +
                         key] = 0.0f;
        }
      }
    }
    return;
  }

  const int values_per_group = num_v_heads / num_k_heads;
  const int key_head = tiled_v_heads
                           ? value_head % num_k_heads
                           : value_head / values_per_group;
  const int key_dim = num_k_heads * K;
  const int value_dim = num_v_heads * V;
  const int conv_dim = 2 * key_dim + value_dim;
  const size_t state_head_elements = (size_t)V * K;
  StateT *source =
      state_pool + ((size_t)active_slot * num_v_heads + value_head) *
                       state_head_elements;
  const size_t base_slot =
      gdn_spec_checkpoint_base(active_slot, checkpoint_lanes);
  const size_t transition_row_base = (size_t)batch_idx * seq_len;

  constexpr int PENDING = DIRECT_TRANSITIONS ? MAX_TOKENS : 1;
  constexpr int PENDING_K = DIRECT_TRANSITIONS ? K : 1;
  constexpr int PENDING_V = DIRECT_TRANSITIONS ? V : 1;
  extern __shared__ __align__(16) unsigned char gdn_spec_fused_shared[];
  unsigned char *cursor = gdn_spec_fused_shared;
  auto carve = [&cursor](size_t bytes) {
    unsigned char *start = cursor;
    cursor += gdn_align16(bytes);
    return start;
  };
  auto shared_query =
      reinterpret_cast<float(*)[K]>(carve(sizeof(float) * MAX_TOKENS * K));
  auto shared_key =
      reinterpret_cast<float(*)[K]>(carve(sizeof(float) * MAX_TOKENS * K));
  auto shared_value =
      reinterpret_cast<T(*)[V]>(carve(sizeof(T) * MAX_TOKENS * V));
  auto shared_output =
      reinterpret_cast<T(*)[V]>(carve(sizeof(T) * MAX_TOKENS * V));
  auto shared_decay =
      reinterpret_cast<float *>(carve(sizeof(float) * MAX_TOKENS));
  auto shared_beta =
      reinterpret_cast<float *>(carve(sizeof(float) * MAX_TOKENS));
  auto shared_pending_key = reinterpret_cast<float(*)[PENDING_K]>(
      carve(sizeof(float) * PENDING * PENDING_K));
  auto shared_pending_delta = reinterpret_cast<float(*)[PENDING_V]>(
      carve(sizeof(float) * PENDING * PENDING_V));
  auto shared_pending_decay =
      reinterpret_cast<float *>(carve(sizeof(float) * PENDING));
  constexpr int TREE_ROWS = TREE ? MAX_TOKENS : 1;
  auto tree_state_key = reinterpret_cast<float(*)[V]>(
      carve(TREE ? sizeof(float) * TREE_ROWS * V : 0));
  auto tree_state_query = reinterpret_cast<float(*)[V]>(
      carve(TREE ? sizeof(float) * TREE_ROWS * V : 0));
  auto tree_delta = reinterpret_cast<float(*)[V]>(
      carve(TREE ? sizeof(float) * TREE_ROWS * V : 0));
  auto tree_key_key = reinterpret_cast<float(*)[TREE_ROWS]>(
      carve(TREE ? sizeof(float) * TREE_ROWS * TREE_ROWS : 0));
  auto tree_key_query = reinterpret_cast<float(*)[TREE_ROWS]>(
      carve(TREE ? sizeof(float) * TREE_ROWS * TREE_ROWS : 0));
  auto tree_weight = reinterpret_cast<float(*)[TREE_ROWS]>(
      carve(TREE ? sizeof(float) * TREE_ROWS * TREE_ROWS : 0));
  auto tree_total =
      reinterpret_cast<float *>(carve(TREE ? sizeof(float) * TREE_ROWS : 0));
  auto tree_ancestor = reinterpret_cast<int(*)[TREE_ROWS]>(
      carve(TREE ? sizeof(int) * TREE_ROWS * TREE_ROWS : 0));
  auto tree_count =
      reinterpret_cast<int *>(carve(TREE ? sizeof(int) * TREE_ROWS : 0));
  auto tree_self_query =
      reinterpret_cast<float *>(carve(TREE ? sizeof(float) * TREE_ROWS : 0));

  uint32_t pending_epoch = 0;
  int pending_rows = 0;
  bool apply_pending = false;
  uint32_t published_key_bank = 0;
  float *published_key = nullptr;
  float *candidate_key = nullptr;
  if constexpr (DIRECT_TRANSITIONS) {
    if (active_slot < pending_capacity) {
      pending_epoch = pending_epochs[active_slot];
      pending_rows = (int)pending_keep_rows[active_slot];
      apply_pending =
          pending_epoch != 0 && pending_rows > 0 &&
          pending_rows <= max_pending_rows &&
          recurrent_applied_epochs[(size_t)active_slot * num_v_heads +
                                   value_head] != pending_epoch;
      published_key_bank =
          pending_key_bank[active_slot] & GDN_PENDING_KEY_BANK_MASK;
      const size_t key_bank_stride =
          (size_t)pending_capacity * max_pending_rows * num_k_heads * K;
      published_key = pending_key_banks + published_key_bank * key_bank_stride;
      candidate_key =
          pending_key_banks + (published_key_bank ^ 1u) * key_bank_stride;
    }
  }

  if constexpr (DIRECT_TRANSITIONS) {
    if (apply_pending) {
      for (int linear = tid; linear < pending_rows * K;
           linear += GDN_SPEC_FUSED_THREADS) {
        const int position = linear / K;
        const int key = linear - position * K;
        shared_pending_key[position][key] =
            published_key[(((size_t)active_slot * max_pending_rows + position) *
                               num_k_heads +
                           key_head) *
                              K +
                          key];
      }
      for (int linear = tid; linear < pending_rows * V;
           linear += GDN_SPEC_FUSED_THREADS) {
        const int position = linear / V;
        const int value = linear - position * V;
        shared_pending_delta[position][value] =
            pending_delta[(((size_t)active_slot * max_pending_rows + position) *
                               num_v_heads +
                           value_head) *
                              V +
                          value];
      }
      for (int position = tid; position < pending_rows;
           position += GDN_SPEC_FUSED_THREADS) {
        shared_pending_decay[position] =
            pending_decay[((size_t)active_slot * max_pending_rows + position) *
                              num_v_heads +
                          value_head];
      }
    }
  }

  for (int position = warp; position < seq_len;
       position += GDN_SPEC_FUSED_WARPS) {
    const T *row =
        mixed_qkv + ((size_t)batch_idx * seq_len + position) * conv_dim;
    float4 query =
        gdn_load_state_x4(row + key_head * K + lane * 4);
    float4 key =
        gdn_load_state_x4(row + key_dim + key_head * K + lane * 4);
    float query_norm = query.x * query.x + query.y * query.y +
                       query.z * query.z + query.w * query.w;
    float key_norm = key.x * key.x + key.y * key.y + key.z * key.z +
                     key.w * key.w;
    if constexpr (PAIRED_REDUCTIONS) {
      const float2 qk_norm = gdn_spec_warp_sum_pair(query_norm, key_norm);
      query_norm = qk_norm.x;
      key_norm = qk_norm.y;
    } else {
      query_norm = gdn_warp_sum<32>(query_norm);
      key_norm = gdn_warp_sum<32>(key_norm);
    }
    const float query_multiplier =
        rsqrtf(query_norm + 1.0e-6f) * rsqrtf((float)K);
    const float key_multiplier = rsqrtf(key_norm + 1.0e-6f);
    const float query_values[4] = {query.x, query.y, query.z, query.w};
    const float key_values[4] = {key.x, key.y, key.z, key.w};

#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int key = lane * 4 + i;
      const int value = lane + i * 32;
      shared_query[position][key] = query_values[i] * query_multiplier;
      shared_key[position][key] = key_values[i] * key_multiplier;
      shared_value[position][value] =
          row[2 * key_dim + value_head * V + value];
    }
    if (lane == 0) {
      const size_t b_offset = (size_t)batch_idx * b_stride_b +
                              (size_t)position * b_stride_s +
                              (size_t)value_head * b_stride_h;
      const size_t a_offset = (size_t)batch_idx * a_stride_b +
                              (size_t)position * a_stride_s +
                              (size_t)value_head * a_stride_h;
      shared_beta[position] =
          1.0f / (1.0f + expf(-(float)b[b_offset]));
      const float biased_a = (float)a[a_offset] + dt_bias[value_head];
      shared_decay[position] =
          expf(-expf(a_log[value_head]) * gdn_spec_softplus(biased_a));
    }
  }
  __syncthreads();

  if constexpr (DIRECT_TRANSITIONS) {
    const bool key_leader =
        tiled_v_heads ? value_head < num_k_heads
                      : value_head % values_per_group == 0;
    for (int position = warp; key_leader && position < seq_len;
         position += GDN_SPEC_FUSED_WARPS) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int key = lane * 4 + i;
        candidate_key[(((size_t)active_slot * max_pending_rows + position) *
                           num_k_heads +
                       key_head) *
                          K +
                      key] = shared_key[position][key];
      }
    }
    for (int position = warp; lane == 0 && position < seq_len;
         position += GDN_SPEC_FUSED_WARPS) {
      pending_decay[((size_t)active_slot * max_pending_rows + position) *
                        num_v_heads +
                    value_head] = shared_decay[position];
    }
  } else if (transition_key != nullptr) {
    const bool key_leader =
        tiled_v_heads ? value_head < num_k_heads
                      : value_head % values_per_group == 0;
    for (int position = warp; key_leader && position < seq_len;
         position += GDN_SPEC_FUSED_WARPS) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int key = lane * 4 + i;
        transition_key[((transition_row_base + position) * num_k_heads +
                        key_head) *
                           K +
                       key] = shared_key[position][key];
      }
    }
    for (int position = warp; lane == 0 && position < seq_len;
         position += GDN_SPEC_FUSED_WARPS) {
      transition_decay[(transition_row_base + position) * num_v_heads +
                       value_head] = shared_decay[position];
    }
  }

  // eight lanes split a value row's keys, so a dot product takes three shuffles and each shuffle serves the warp's
  // four row groups at once (a 32-lane split took five per row, which throttled the SM's shuffle pipe)
  const int key_slice = lane & (GDN_SPEC_ROW_LANES - 1);
  const int row_group = lane / GDN_SPEC_ROW_LANES;
  const int key_base = key_slice * GDN_SPEC_KEYS_PER_LANE;
  int values[GDN_SPEC_ROWS_PER_GROUP];
#pragma unroll
  for (int row = 0; row < GDN_SPEC_ROWS_PER_GROUP; row++) {
    values[row] = (warp * GDN_SPEC_GROUPS_PER_WARP + row_group) *
                      GDN_SPEC_ROWS_PER_GROUP +
                  row;
  }
  float4 state[GDN_SPEC_ROWS_PER_GROUP][GDN_SPEC_KEY_VECTORS];
#pragma unroll
  for (int row = 0; row < GDN_SPEC_ROWS_PER_GROUP; row++) {
#pragma unroll
    for (int c = 0; c < GDN_SPEC_KEY_VECTORS; c++) {
      state[row][c] = gdn_load_state_x4(source + (size_t)values[row] * K +
                                        key_base + c * 4);
    }
  }
  auto load_keys = [&](const float *keys, float4(&out)[GDN_SPEC_KEY_VECTORS]) {
#pragma unroll
    for (int c = 0; c < GDN_SPEC_KEY_VECTORS; c++) {
      out[c] = *reinterpret_cast<const float4 *>(keys + key_base + c * 4);
    }
  };
  auto row_dot = [&](const float4(&row_state)[GDN_SPEC_KEY_VECTORS],
                     const float4(&keys)[GDN_SPEC_KEY_VECTORS]) {
    float dot = 0.0f;
#pragma unroll
    for (int c = 0; c < GDN_SPEC_KEY_VECTORS; c++) {
      dot = __fmaf_rn(row_state[c].x, keys[c].x, dot);
      dot = __fmaf_rn(row_state[c].y, keys[c].y, dot);
      dot = __fmaf_rn(row_state[c].z, keys[c].z, dot);
      dot = __fmaf_rn(row_state[c].w, keys[c].w, dot);
    }
    return dot;
  };
  auto row_sums = [](float(&dots)[GDN_SPEC_ROWS_PER_GROUP]) {
#pragma unroll
    for (int offset = GDN_SPEC_ROW_LANES / 2; offset > 0; offset >>= 1) {
#pragma unroll
      for (int row = 0; row < GDN_SPEC_ROWS_PER_GROUP; row++) {
        dots[row] += __shfl_xor_sync(0xffffffff, dots[row], offset);
      }
    }
  };
  auto add_scaled = [](float4(&row_state)[GDN_SPEC_KEY_VECTORS],
                       const float4(&keys)[GDN_SPEC_KEY_VECTORS], float delta,
                       float decay) {
#pragma unroll
    for (int c = 0; c < GDN_SPEC_KEY_VECTORS; c++) {
      row_state[c].x = __fmaf_rn(keys[c].x, delta, row_state[c].x * decay);
      row_state[c].y = __fmaf_rn(keys[c].y, delta, row_state[c].y * decay);
      row_state[c].z = __fmaf_rn(keys[c].z, delta, row_state[c].z * decay);
      row_state[c].w = __fmaf_rn(keys[c].w, delta, row_state[c].w * decay);
    }
  };

  if constexpr (DIRECT_TRANSITIONS) {
    if (apply_pending) {
      for (int position = 0; position < pending_rows; position++) {
        float4 key[GDN_SPEC_KEY_VECTORS];
        load_keys(shared_pending_key[position], key);
        const float decay = shared_pending_decay[position];
#pragma unroll
        for (int row = 0; row < GDN_SPEC_ROWS_PER_GROUP; row++) {
          add_scaled(state[row], key,
                     shared_pending_delta[position][values[row]], decay);
        }
      }
#pragma unroll
      for (int row = 0; row < GDN_SPEC_ROWS_PER_GROUP; row++) {
#pragma unroll
        for (int c = 0; c < GDN_SPEC_KEY_VECTORS; c++) {
          gdn_store_state_x4(source + (size_t)values[row] * K + key_base +
                                 c * 4,
                             state[row][c]);
          if constexpr (sizeof(StateT) < sizeof(float)) {
            state[row][c].x = (float)(StateT)state[row][c].x;
            state[row][c].y = (float)(StateT)state[row][c].y;
            state[row][c].z = (float)(StateT)state[row][c].z;
            state[row][c].w = (float)(StateT)state[row][c].w;
          }
        }
      }
    }
  }

  if constexpr (TREE) {
    // S_i = W_i S0 + sum over i's ancestors m (and i) of w_{m,i} delta_m k_m^T, so every node's products with its
    // parent's state come from S0's products and the ancestors' deltas; S0 stays in registers, read once per node
    const int32_t *node_parents = parents + (size_t)batch_idx * seq_len;
    for (int position = 0; position < seq_len; position++) {
      float4 key[GDN_SPEC_KEY_VECTORS];
      float4 query[GDN_SPEC_KEY_VECTORS];
      load_keys(shared_key[position], key);
      load_keys(shared_query[position], query);
      float key_dots[GDN_SPEC_ROWS_PER_GROUP];
      float query_dots[GDN_SPEC_ROWS_PER_GROUP];
#pragma unroll
      for (int row = 0; row < GDN_SPEC_ROWS_PER_GROUP; row++) {
        key_dots[row] = row_dot(state[row], key);
        query_dots[row] = row_dot(state[row], query);
      }
      row_sums(key_dots);
      row_sums(query_dots);
      if (key_slice == 0) {
#pragma unroll
        for (int row = 0; row < GDN_SPEC_ROWS_PER_GROUP; row++) {
          tree_state_key[position][values[row]] = key_dots[row];
          tree_state_query[position][values[row]] = query_dots[row];
        }
      }
    }
    // each node's ancestors (slot j: the j-th nearest) and w_{m,i}, the decays after ancestor m down to and
    // including i; W_i: every decay on i's path
    for (int node = tid; node < seq_len; node += GDN_SPEC_FUSED_THREADS) {
      float product = shared_decay[node];
      int count = 0;
      for (int current = node_parents[node]; current >= 0 && count < MAX_TOKENS;
           current = node_parents[current]) {
        tree_ancestor[node][count] = current;
        tree_weight[node][count] = product;
        product *= shared_decay[current];
        count++;
      }
      tree_count[node] = count;
      tree_total[node] = product;
    }
    __syncthreads();
    // key-key and key-query dots of each node with its ancestors (slot `count`: its own key-query dot)
    for (int pair = warp; pair < seq_len * MAX_TOKENS;
         pair += GDN_SPEC_FUSED_WARPS) {
      const int node = pair / MAX_TOKENS;
      const int slot = pair - node * MAX_TOKENS;
      const int count = tree_count[node];
      if (slot > count) {
        continue;
      }
      const int ancestor = slot == count ? node : tree_ancestor[node][slot];
      float key_key = 0.0f;
      float key_query = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float ancestor_key = shared_key[ancestor][lane * 4 + i];
        key_key = __fmaf_rn(ancestor_key, shared_key[node][lane * 4 + i],
                            key_key);
        key_query = __fmaf_rn(ancestor_key,
                              shared_query[node][lane * 4 + i], key_query);
      }
      key_key = gdn_warp_sum<32>(key_key);
      key_query = gdn_warp_sum<32>(key_query);
      if (lane == 0) {
        if (slot == count) {
          tree_self_query[node] = key_query;
        } else {
          tree_key_key[node][slot] = key_key;
          tree_key_query[node][slot] = key_query;
        }
      }
    }
    __syncthreads();
    for (int value = tid; value < V; value += GDN_SPEC_FUSED_THREADS) {
      for (int position = 0; position < seq_len; position++) {
        float before = tree_total[position] * tree_state_key[position][value];
        float after = tree_total[position] * tree_state_query[position][value];
        const int count = tree_count[position];
        for (int slot = 0; slot < count; slot++) {
          const float weighted = tree_weight[position][slot] *
                                 tree_delta[tree_ancestor[position][slot]][value];
          before = __fmaf_rn(weighted, tree_key_key[position][slot], before);
          after = __fmaf_rn(weighted, tree_key_query[position][slot], after);
        }
        const float delta =
            ((float)shared_value[position][value] - before) *
            shared_beta[position];
        tree_delta[position][value] = delta;
        after = __fmaf_rn(delta, tree_self_query[position], after);
        shared_output[position][value] = (T)after;
        if constexpr (DIRECT_TRANSITIONS) {
          pending_delta[(((size_t)active_slot * max_pending_rows + position) *
                             num_v_heads +
                         value_head) *
                            V +
                        value] = delta;
        } else {
          transition_delta[((transition_row_base + position) * num_v_heads +
                            value_head) *
                               V +
                           value] = delta;
        }
      }
    }
  }
  for (int position = 0; !TREE && position < seq_len; position++) {
    const float decay = shared_decay[position];
    const float beta = shared_beta[position];
    float4 key[GDN_SPEC_KEY_VECTORS];
    load_keys(shared_key[position], key);
    float dots[GDN_SPEC_ROWS_PER_GROUP];
#pragma unroll
    for (int row = 0; row < GDN_SPEC_ROWS_PER_GROUP; row++) {
#pragma unroll
      for (int c = 0; c < GDN_SPEC_KEY_VECTORS; c++) {
        state[row][c].x *= decay;
        state[row][c].y *= decay;
        state[row][c].z *= decay;
        state[row][c].w *= decay;
      }
      dots[row] = row_dot(state[row], key);
    }
    row_sums(dots);
#pragma unroll
    for (int row = 0; row < GDN_SPEC_ROWS_PER_GROUP; row++) {
      const float delta =
          ((float)shared_value[position][values[row]] - dots[row]) * beta;
      add_scaled(state[row], key, delta, 1.0f);
      if (key_slice == 0) {
        if constexpr (DIRECT_TRANSITIONS) {
          pending_delta[(((size_t)active_slot * max_pending_rows + position) *
                             num_v_heads +
                         value_head) *
                            V +
                        values[row]] = delta;
        } else if (transition_delta != nullptr) {
          transition_delta[((transition_row_base + position) * num_v_heads +
                            value_head) *
                               V +
                           values[row]] = delta;
        }
      }
    }
    float4 query[GDN_SPEC_KEY_VECTORS];
    load_keys(shared_query[position], query);
#pragma unroll
    for (int row = 0; row < GDN_SPEC_ROWS_PER_GROUP; row++) {
      dots[row] = row_dot(state[row], query);
    }
    row_sums(dots);
    if (key_slice == 0) {
#pragma unroll
      for (int row = 0; row < GDN_SPEC_ROWS_PER_GROUP; row++) {
        shared_output[position][values[row]] = (T)dots[row];
      }
    }

    if constexpr (!DIRECT_TRANSITIONS) {
      if (transition_delta == nullptr) {
        StateT *destination =
            state_pool +
            (((base_slot + position) * num_v_heads + value_head) *
             state_head_elements);
#pragma unroll
        for (int row = 0; row < GDN_SPEC_ROWS_PER_GROUP; row++) {
#pragma unroll
          for (int c = 0; c < GDN_SPEC_KEY_VECTORS; c++) {
            gdn_store_state_x4(destination + (size_t)values[row] * K +
                                   key_base + c * 4,
                               state[row][c]);
          }
        }
      }
    }
  }
  __syncthreads();

  if constexpr (DIRECT_TRANSITIONS) {
    if (tid == 0 && apply_pending) {
      recurrent_applied_epochs[(size_t)active_slot * num_v_heads +
                               value_head] = pending_epoch;
    }
  }

  for (int position = warp; position < seq_len;
       position += GDN_SPEC_FUSED_WARPS) {
    float output_values[4];
    float sum_square = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int value = lane + i * 32;
      output_values[i] = (float)shared_output[position][value];
      sum_square =
          __fmaf_rn(output_values[i], output_values[i], sum_square);
    }
    sum_square = gdn_warp_sum<32>(sum_square);
    const float rstd = rsqrtf(sum_square / (float)V + norm_eps);
    T rounded[4];
    float maximum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int value = lane + i * 32;
      const size_t gate_offset =
          (size_t)batch_idx * gate_stride_b +
          (size_t)position * gate_stride_s +
          (size_t)value_head * gate_stride_h +
          (size_t)value * gate_stride_v;
      const float gate_value =
          gdn_output_gate((float)gate[gate_offset], sigmoid_gate);
      const size_t output_offset =
          (((size_t)batch_idx * seq_len + position) * num_v_heads +
           value_head) *
              V +
          value;
      rounded[i] = (T)(output_values[i] * rstd * (float)norm_weight[value] *
                       gate_value);
      maximum = fmaxf(maximum, fabsf((float)rounded[i]));
      if (quantized_output == nullptr) {
        output[output_offset] = rounded[i];
      }
    }
    if (quantized_output != nullptr) {
      maximum = gdn_warp_max(maximum);
      float quant_scale;
      float inverse_quant_scale;
      gdn_fp8_quant_params(maximum, scale_layout, quant_scale,
                           inverse_quant_scale);
      if (lane == 0) {
        const int normalized_row =
            ((batch_idx * seq_len + position) * num_v_heads) + value_head;
        output_scales[gdn_fp8_scale_offset(normalized_row, num_v_heads,
                                           scale_stride_m)] =
            inverse_quant_scale;
      }
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int value = lane + i * 32;
        const size_t output_offset =
            (((size_t)batch_idx * seq_len + position) * num_v_heads +
             value_head) *
                V +
            value;
        quantized_output[output_offset] =
            gdn_fp8_quantize((float)rounded[i], quant_scale,
                             inverse_quant_scale, scale_layout);
      }
    }
  }
}

__global__ __launch_bounds__(GDN_SPEC_FUSED_THREADS, 2)
    void gdn_deferred_recurrence_rmsnorm_gate_value_major_128_kernel(
        const __nv_bfloat16 *__restrict__ mixed_qkv,
        const __nv_bfloat16 *__restrict__ b,
        const __nv_bfloat16 *__restrict__ a,
        const float *__restrict__ a_log,
        const float *__restrict__ dt_bias, float *__restrict__ state_pool,
        __nv_bfloat16 *__restrict__ output,
        gdn_fp8_e4m3 *__restrict__ quantized_output,
        float *__restrict__ output_scales, int scale_stride_m,
        int scale_layout,
        const uint32_t *__restrict__ active_slots,
        float *__restrict__ deferred_key,
        float *__restrict__ deferred_delta,
        float *__restrict__ deferred_decay,
        const uint32_t *__restrict__ deferred_cursor,
        const __nv_bfloat16 *__restrict__ gate,
        const __nv_bfloat16 *__restrict__ norm_weight,
        int64_t b_stride_b, int64_t b_stride_h, int64_t a_stride_b,
        int64_t a_stride_h, int64_t gate_stride_b,
        int64_t gate_stride_h, int64_t gate_stride_v, int batch_size,
        int capacity, int num_k_heads, int num_v_heads,
        int tiled_v_heads, float norm_eps, int sigmoid_gate) {
  constexpr int K = GDN_DECODE_VALUE_MAJOR_K;
  constexpr int V = GDN_DECODE_VALUE_MAJOR_V;
  constexpr int VALUES_PER_WARP = GDN_SPEC_FUSED_VALUES_PER_WARP;
  const int batch_idx = blockIdx.x;
  const int value_head = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (batch_idx >= batch_size) {
    return;
  }

  const uint32_t active_slot = active_slots[batch_idx];
  if (active_slot == GDN_SPEC_CHECKPOINT_PAD_SLOT || active_slot >= capacity) {
    for (int value = tid; value < V; value += GDN_SPEC_FUSED_THREADS) {
      const size_t offset =
          ((size_t)batch_idx * num_v_heads + value_head) * V + value;
      if (quantized_output != nullptr) {
        quantized_output[offset] = gdn_fp8_e4m3(0.0f);
      } else {
        output[offset] = (__nv_bfloat16)0.0f;
      }
    }
    if (tid == 0 && quantized_output != nullptr) {
      float quant_scale;
      float inverse_quant_scale;
      gdn_fp8_quant_params(0.0f, scale_layout, quant_scale,
                           inverse_quant_scale);
      (void)quant_scale;
      output_scales[(size_t)value_head * scale_stride_m + batch_idx] =
          inverse_quant_scale;
    }
    return;
  }

  const uint32_t deferred_rows = deferred_cursor[active_slot];
  if (deferred_rows >= GDN_DEFERRED_STATE_DEPTH) {
    return;
  }
  const int values_per_group = num_v_heads / num_k_heads;
  const int key_head = tiled_v_heads
                           ? value_head % num_k_heads
                           : value_head / values_per_group;
  const bool key_leader = tiled_v_heads
                              ? value_head < num_k_heads
                              : value_head % values_per_group == 0;
  const int key_dim = num_k_heads * K;
  const int value_dim = num_v_heads * V;
  const int conv_dim = 2 * key_dim + value_dim;
  const __nv_bfloat16 *row = mixed_qkv + (size_t)batch_idx * conv_dim;
  float *source =
      state_pool + ((size_t)active_slot * num_v_heads + value_head) * V * K;

  __shared__ float shared_query[K];
  __shared__ float shared_key[K];
  __shared__ float shared_pending_key[GDN_DEFERRED_STATE_DEPTH][K];
  __shared__ float shared_pending_decay[GDN_DEFERRED_STATE_DEPTH];
  __shared__ __nv_bfloat16 shared_output[V];
  __shared__ float shared_beta;
  __shared__ float shared_decay;

  for (int linear = tid; linear < (int)deferred_rows * K;
       linear += GDN_SPEC_FUSED_THREADS) {
    const int position = linear / K;
    const int key = linear - position * K;
    shared_pending_key[position][key] =
        deferred_key[(((size_t)active_slot * GDN_DEFERRED_STATE_DEPTH +
                       position) *
                          num_k_heads +
                      key_head) *
                         K +
                     key];
  }
  for (int position = tid; position < (int)deferred_rows;
       position += GDN_SPEC_FUSED_THREADS) {
    shared_pending_decay[position] =
        deferred_decay[((size_t)active_slot * GDN_DEFERRED_STATE_DEPTH +
                        position) *
                           num_v_heads +
                       value_head];
  }

  if (warp == 0) {
    float4 query = gdn_load_state_x4(row + key_head * K + lane * 4);
    float4 key =
        gdn_load_state_x4(row + key_dim + key_head * K + lane * 4);
    float query_norm = query.x * query.x + query.y * query.y +
                       query.z * query.z + query.w * query.w;
    float key_norm =
        key.x * key.x + key.y * key.y + key.z * key.z + key.w * key.w;
    query_norm = gdn_warp_sum<32>(query_norm);
    key_norm = gdn_warp_sum<32>(key_norm);
    const float query_multiplier =
        rsqrtf(query_norm + 1.0e-6f) * rsqrtf((float)K);
    const float key_multiplier = rsqrtf(key_norm + 1.0e-6f);
    const float query_values[4] = {query.x, query.y, query.z, query.w};
    const float key_values[4] = {key.x, key.y, key.z, key.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int key_idx = lane * 4 + i;
      shared_query[key_idx] = query_values[i] * query_multiplier;
      shared_key[key_idx] = key_values[i] * key_multiplier;
    }
    if (lane == 0) {
      const float b_value =
          (float)b[(size_t)batch_idx * b_stride_b +
                   value_head * b_stride_h];
      const float a_value =
          (float)a[(size_t)batch_idx * a_stride_b +
                   value_head * a_stride_h] +
          dt_bias[value_head];
      shared_beta = 1.0f / (1.0f + expf(-b_value));
      shared_decay =
          expf(-expf(a_log[value_head]) * gdn_spec_softplus(a_value));
    }
  }
  __syncthreads();

  if (key_leader) {
    for (int key = tid; key < K; key += GDN_SPEC_FUSED_THREADS) {
      deferred_key[(((size_t)active_slot * GDN_DEFERRED_STATE_DEPTH +
                     deferred_rows) *
                        num_k_heads +
                    key_head) *
                       K +
                   key] = shared_key[key];
    }
  }
  if (tid == 0) {
    deferred_decay[((size_t)active_slot * GDN_DEFERRED_STATE_DEPTH +
                    deferred_rows) *
                       num_v_heads +
                   value_head] = shared_decay;
  }

  const int key_base = lane * 4;
  int value_rows[VALUES_PER_WARP];
#pragma unroll
  for (int row_idx = 0; row_idx < VALUES_PER_WARP; row_idx++) {
    value_rows[row_idx] = warp + row_idx * GDN_SPEC_FUSED_WARPS;
  }

#pragma unroll
  for (int chunk = 0; chunk < GDN_SPEC_FUSED_VALUE_CHUNKS; chunk++) {
    float4 state[VALUES_PER_WARP];
#pragma unroll
    for (int row_idx = 0; row_idx < VALUES_PER_WARP; row_idx++) {
      const int value =
          chunk * GDN_SPEC_FUSED_VALUE_CHUNK + value_rows[row_idx];
      state[row_idx] =
          gdn_load_state_x4(source + (size_t)value * K + key_base);
    }

#pragma unroll
    for (int position = 0; position < GDN_DEFERRED_STATE_DEPTH - 1;
         position++) {
      if (position < deferred_rows) {
        const float4 key = *reinterpret_cast<const float4 *>(
            &shared_pending_key[position][key_base]);
        const float decay = shared_pending_decay[position];
#pragma unroll
        for (int row_idx = 0; row_idx < VALUES_PER_WARP; row_idx++) {
          const int value = chunk * GDN_SPEC_FUSED_VALUE_CHUNK +
                            value_rows[row_idx];
          float delta = lane == 0
                            ? deferred_delta
                                  [(((size_t)active_slot *
                                         GDN_DEFERRED_STATE_DEPTH +
                                     position) *
                                        num_v_heads +
                                    value_head) *
                                       V +
                                   value]
                            : 0.0f;
          delta = __shfl_sync(0xffffffff, delta, 0);
          state[row_idx].x =
              __fmaf_rn(key.x, delta, state[row_idx].x * decay);
          state[row_idx].y =
              __fmaf_rn(key.y, delta, state[row_idx].y * decay);
          state[row_idx].z =
              __fmaf_rn(key.z, delta, state[row_idx].z * decay);
          state[row_idx].w =
              __fmaf_rn(key.w, delta, state[row_idx].w * decay);
        }
      }
    }

    const float4 query =
        *reinterpret_cast<const float4 *>(&shared_query[key_base]);
    const float4 key =
        *reinterpret_cast<const float4 *>(&shared_key[key_base]);
#pragma unroll
    for (int row_idx = 0; row_idx < VALUES_PER_WARP; row_idx++) {
      const int value =
          chunk * GDN_SPEC_FUSED_VALUE_CHUNK + value_rows[row_idx];
      state[row_idx].x *= shared_decay;
      state[row_idx].y *= shared_decay;
      state[row_idx].z *= shared_decay;
      state[row_idx].w *= shared_decay;
      float state_dot_key = state[row_idx].x * key.x;
      state_dot_key =
          __fmaf_rn(state[row_idx].y, key.y, state_dot_key);
      state_dot_key =
          __fmaf_rn(state[row_idx].z, key.z, state_dot_key);
      state_dot_key = gdn_warp_sum<32>(
          __fmaf_rn(state[row_idx].w, key.w, state_dot_key));
      float value_input =
          lane == 0
              ? (float)row[2 * key_dim + value_head * V + value]
              : 0.0f;
      value_input = __shfl_sync(0xffffffff, value_input, 0);
      const float delta = (value_input - state_dot_key) * shared_beta;
      state[row_idx].x = __fmaf_rn(key.x, delta, state[row_idx].x);
      state[row_idx].y = __fmaf_rn(key.y, delta, state[row_idx].y);
      state[row_idx].z = __fmaf_rn(key.z, delta, state[row_idx].z);
      state[row_idx].w = __fmaf_rn(key.w, delta, state[row_idx].w);
      if (lane == 0) {
        deferred_delta[(((size_t)active_slot * GDN_DEFERRED_STATE_DEPTH +
                         deferred_rows) *
                            num_v_heads +
                        value_head) *
                           V +
                       value] = delta;
      }
      float state_dot_query = state[row_idx].x * query.x;
      state_dot_query =
          __fmaf_rn(state[row_idx].y, query.y, state_dot_query);
      state_dot_query =
          __fmaf_rn(state[row_idx].z, query.z, state_dot_query);
      state_dot_query = gdn_warp_sum<32>(
          __fmaf_rn(state[row_idx].w, query.w, state_dot_query));
      if (lane == 0) {
        shared_output[value] = (__nv_bfloat16)state_dot_query;
      }
    }

    if (deferred_rows == GDN_DEFERRED_STATE_DEPTH - 1) {
#pragma unroll
      for (int row_idx = 0; row_idx < VALUES_PER_WARP; row_idx++) {
        const int value = chunk * GDN_SPEC_FUSED_VALUE_CHUNK +
                          value_rows[row_idx];
        gdn_store_state_x4(source + (size_t)value * K + key_base,
                           state[row_idx]);
      }
    }
  }
  __syncthreads();

  if (warp == 0) {
    float output_values[4];
    float sum_square = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int value = lane + i * 32;
      output_values[i] = (float)shared_output[value];
      sum_square =
          __fmaf_rn(output_values[i], output_values[i], sum_square);
    }
    sum_square = gdn_warp_sum<32>(sum_square);
    const float rstd = rsqrtf(sum_square / (float)V + norm_eps);
    __nv_bfloat16 rounded[4];
    float maximum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int value = lane + i * 32;
      const size_t gate_offset =
          (size_t)batch_idx * gate_stride_b +
          (size_t)value_head * gate_stride_h +
          (size_t)value * gate_stride_v;
      rounded[i] = __float2bfloat16_rn(
          output_values[i] * rstd * (float)norm_weight[value] *
          gdn_output_gate((float)gate[gate_offset], sigmoid_gate));
      maximum = fmaxf(maximum, fabsf((float)rounded[i]));
    }
    if (quantized_output != nullptr) {
      maximum = gdn_warp_max(maximum);
      float quant_scale;
      float inverse_quant_scale;
      gdn_fp8_quant_params(maximum, scale_layout, quant_scale,
                           inverse_quant_scale);
      if (lane == 0) {
        output_scales[(size_t)value_head * scale_stride_m + batch_idx] =
            inverse_quant_scale;
      }
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int value = lane + i * 32;
        quantized_output[((size_t)batch_idx * num_v_heads + value_head) * V +
                         value] =
            gdn_fp8_quantize((float)rounded[i], quant_scale,
                             inverse_quant_scale, scale_layout);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int value = lane + i * 32;
        output[((size_t)batch_idx * num_v_heads + value_head) * V + value] =
            rounded[i];
      }
    }
  }
}

__global__ void gdn_deferred_cursor_advance_kernel(
    uint32_t *__restrict__ deferred_cursor,
    const uint32_t *__restrict__ active_slots, int batch_size,
    int capacity) {
  const int batch_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (batch_idx >= batch_size) {
    return;
  }
  const uint32_t active_slot = active_slots[batch_idx];
  if (active_slot == GDN_SPEC_CHECKPOINT_PAD_SLOT || active_slot >= capacity) {
    return;
  }
  const uint32_t cursor = deferred_cursor[active_slot];
  deferred_cursor[active_slot] =
      cursor == GDN_DEFERRED_STATE_DEPTH - 1 ? 0 : cursor + 1;
}

__global__ __launch_bounds__(GDN_SPEC_FUSED_THREADS, 2)
    void gdn_flush_deferred_state_value_major_128_kernel(
        float *__restrict__ state_pool,
        const uint32_t *__restrict__ active_slots,
        const float *__restrict__ deferred_key,
        const float *__restrict__ deferred_delta,
        const float *__restrict__ deferred_decay,
        const uint32_t *__restrict__ deferred_cursor, int batch_size,
        int capacity, int num_k_heads, int num_v_heads,
        int tiled_v_heads) {
  constexpr int K = GDN_DECODE_VALUE_MAJOR_K;
  constexpr int V = GDN_DECODE_VALUE_MAJOR_V;
  constexpr int VALUES_PER_WARP = GDN_SPEC_FUSED_VALUES_PER_WARP;
  const int batch_idx = blockIdx.x;
  const int value_head = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (batch_idx >= batch_size) {
    return;
  }
  const uint32_t active_slot = active_slots[batch_idx];
  if (active_slot == GDN_SPEC_CHECKPOINT_PAD_SLOT || active_slot >= capacity) {
    return;
  }
  const uint32_t deferred_rows = deferred_cursor[active_slot];
  if (deferred_rows == 0 || deferred_rows > GDN_DEFERRED_STATE_DEPTH) {
    return;
  }
  const int values_per_group = num_v_heads / num_k_heads;
  const int key_head = tiled_v_heads
                           ? value_head % num_k_heads
                           : value_head / values_per_group;
  float *source =
      state_pool + ((size_t)active_slot * num_v_heads + value_head) * V * K;
  __shared__ __align__(16) float shared_state[GDN_SPEC_FUSED_VALUE_CHUNK][K];
  __shared__ float shared_pending_key[GDN_DEFERRED_STATE_DEPTH][K];
  __shared__ float shared_pending_decay[GDN_DEFERRED_STATE_DEPTH];

  gdn_spec_copy_state_chunk(&shared_state[0][0], source, 0, tid);
  for (int linear = tid; linear < (int)deferred_rows * K;
       linear += GDN_SPEC_FUSED_THREADS) {
    const int position = linear / K;
    const int key = linear - position * K;
    shared_pending_key[position][key] =
        deferred_key[(((size_t)active_slot * GDN_DEFERRED_STATE_DEPTH +
                       position) *
                          num_k_heads +
                      key_head) *
                         K +
                     key];
  }
  for (int position = tid; position < (int)deferred_rows;
       position += GDN_SPEC_FUSED_THREADS) {
    shared_pending_decay[position] =
        deferred_decay[((size_t)active_slot * GDN_DEFERRED_STATE_DEPTH +
                        position) *
                           num_v_heads +
                       value_head];
  }
  __syncthreads();

  const int key_base = lane * 4;
  int value_rows[VALUES_PER_WARP];
#pragma unroll
  for (int row_idx = 0; row_idx < VALUES_PER_WARP; row_idx++) {
    value_rows[row_idx] = warp + row_idx * GDN_SPEC_FUSED_WARPS;
  }
#pragma unroll
  for (int chunk = 0; chunk < GDN_SPEC_FUSED_VALUE_CHUNKS; chunk++) {
    gdn_cp_async_wait();
    __syncthreads();
    float4 state[VALUES_PER_WARP];
#pragma unroll
    for (int row_idx = 0; row_idx < VALUES_PER_WARP; row_idx++) {
      state[row_idx] =
          gdn_load_state_x4(&shared_state[value_rows[row_idx]][key_base]);
    }
    __syncthreads();
    if (chunk + 1 < GDN_SPEC_FUSED_VALUE_CHUNKS) {
      gdn_spec_copy_state_chunk(&shared_state[0][0], source, chunk + 1, tid);
    }
#pragma unroll
    for (int position = 0; position < GDN_DEFERRED_STATE_DEPTH; position++) {
      if (position < deferred_rows) {
        const float4 key = *reinterpret_cast<const float4 *>(
            &shared_pending_key[position][key_base]);
        const float decay = shared_pending_decay[position];
#pragma unroll
        for (int row_idx = 0; row_idx < VALUES_PER_WARP; row_idx++) {
          const int value = chunk * GDN_SPEC_FUSED_VALUE_CHUNK +
                            value_rows[row_idx];
          float delta = lane == 0
                            ? deferred_delta
                                  [(((size_t)active_slot *
                                         GDN_DEFERRED_STATE_DEPTH +
                                     position) *
                                        num_v_heads +
                                    value_head) *
                                       V +
                                   value]
                            : 0.0f;
          delta = __shfl_sync(0xffffffff, delta, 0);
          state[row_idx].x =
              __fmaf_rn(key.x, delta, state[row_idx].x * decay);
          state[row_idx].y =
              __fmaf_rn(key.y, delta, state[row_idx].y * decay);
          state[row_idx].z =
              __fmaf_rn(key.z, delta, state[row_idx].z * decay);
          state[row_idx].w =
              __fmaf_rn(key.w, delta, state[row_idx].w * decay);
        }
      }
    }
#pragma unroll
    for (int row_idx = 0; row_idx < VALUES_PER_WARP; row_idx++) {
      const int value =
          chunk * GDN_SPEC_FUSED_VALUE_CHUNK + value_rows[row_idx];
      gdn_store_state_x4(source + (size_t)value * K + key_base,
                         state[row_idx]);
    }
  }
}

__global__ void gdn_deferred_cursor_clear_kernel(
    uint32_t *__restrict__ deferred_cursor,
    const uint32_t *__restrict__ active_slots, int batch_size,
    int capacity) {
  const int batch_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (batch_idx >= batch_size) {
    return;
  }
  const uint32_t active_slot = active_slots[batch_idx];
  if (active_slot != GDN_SPEC_CHECKPOINT_PAD_SLOT && active_slot < capacity) {
    deferred_cursor[active_slot] = 0;
  }
}

extern "C" void gdn_deferred_recurrence_rmsnorm_gate_value_major_128(
    const void *mixed_qkv, const void *b, const void *a,
    const float *a_log, const float *dt_bias, float *state_pool, void *output,
    void *quantized_output, float *output_scales, int scale_stride_m,
    int scale_layout,
    const uint32_t *active_slots, float *deferred_key,
    float *deferred_delta, float *deferred_decay, uint32_t *deferred_cursor,
    const void *gate, const void *norm_weight, int64_t b_stride_b,
    int64_t b_stride_h, int64_t a_stride_b, int64_t a_stride_h,
    int64_t gate_stride_b, int64_t gate_stride_h, int64_t gate_stride_v,
    int batch_size, int capacity, int num_k_heads, int num_v_heads,
    int tiled_v_heads, float norm_eps, int sigmoid_gate, int64_t stream) {
  const cudaStream_t custream = (cudaStream_t)stream;
  dim3 recurrence_grid(batch_size, num_v_heads);
  gdn_deferred_recurrence_rmsnorm_gate_value_major_128_kernel
      <<<recurrence_grid, GDN_SPEC_FUSED_THREADS, 0, custream>>>(
          (const __nv_bfloat16 *)mixed_qkv, (const __nv_bfloat16 *)b,
          (const __nv_bfloat16 *)a, a_log, dt_bias, state_pool,
          (__nv_bfloat16 *)output, (gdn_fp8_e4m3 *)quantized_output,
          output_scales, scale_stride_m, scale_layout, active_slots,
          deferred_key, deferred_delta, deferred_decay, deferred_cursor,
          (const __nv_bfloat16 *)gate,
          (const __nv_bfloat16 *)norm_weight, b_stride_b, b_stride_h,
          a_stride_b, a_stride_h, gate_stride_b, gate_stride_h,
          gate_stride_v, batch_size, capacity, num_k_heads, num_v_heads,
          tiled_v_heads, norm_eps, sigmoid_gate);
  constexpr int FINALIZE_THREADS = 256;
  gdn_deferred_cursor_advance_kernel
      <<<(batch_size + FINALIZE_THREADS - 1) / FINALIZE_THREADS,
         FINALIZE_THREADS, 0, custream>>>(deferred_cursor, active_slots,
                                          batch_size, capacity);
}

extern "C" void gdn_flush_deferred_state_value_major_128(
    float *state_pool, const uint32_t *active_slots,
    const float *deferred_key, const float *deferred_delta,
    const float *deferred_decay, uint32_t *deferred_cursor, int batch_size,
    int capacity, int num_k_heads, int num_v_heads, int tiled_v_heads,
    int64_t stream) {
  const cudaStream_t custream = (cudaStream_t)stream;
  dim3 flush_grid(batch_size, num_v_heads);
  gdn_flush_deferred_state_value_major_128_kernel
      <<<flush_grid, GDN_SPEC_FUSED_THREADS, 0, custream>>>(
          state_pool, active_slots, deferred_key, deferred_delta,
          deferred_decay, deferred_cursor, batch_size, capacity, num_k_heads,
          num_v_heads, tiled_v_heads);
  constexpr int FINALIZE_THREADS = 256;
  gdn_deferred_cursor_clear_kernel
      <<<(batch_size + FINALIZE_THREADS - 1) / FINALIZE_THREADS,
         FINALIZE_THREADS, 0, custream>>>(deferred_cursor, active_slots,
                                          batch_size, capacity);
}

template <typename T, typename StateT>
__global__ __launch_bounds__(32 * GDN_SPEC_CHECKPOINT_WARPS)
    void gdn_speculative_recurrence_checkpoints_value_major_128_kernel(
        const T *__restrict__ mixed_qkv, const T *__restrict__ b,
        const T *__restrict__ a, const float *__restrict__ a_log,
        const float *__restrict__ dt_bias, StateT *__restrict__ state_pool,
        T *__restrict__ output, const uint32_t *__restrict__ active_slots,
        int64_t b_stride_b, int64_t b_stride_s, int64_t b_stride_h,
        int64_t a_stride_b, int64_t a_stride_s, int64_t a_stride_h,
        int batch_size, int seq_len, int num_k_heads, int num_v_heads,
        int checkpoint_lanes, int tiled_v_heads) {
  constexpr int K = GDN_DECODE_VALUE_MAJOR_K;
  constexpr int V = GDN_DECODE_VALUE_MAJOR_V;
  constexpr int VALUES_PER_WARP = GDN_SPEC_CHECKPOINT_VALUES_PER_WARP;
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int value_base = blockIdx.x * GDN_SPEC_CHECKPOINT_VALUE_TILE +
                         warp * VALUES_PER_WARP;
  const int batch_head = blockIdx.y;
  const int batch_idx = batch_head / num_v_heads;
  const int value_head = batch_head - batch_idx * num_v_heads;
  if (batch_idx >= batch_size) {
    return;
  }

  const uint32_t active_slot = active_slots[batch_idx];
  if (active_slot == GDN_SPEC_CHECKPOINT_PAD_SLOT) {
    if (lane < VALUES_PER_WARP) {
      const int value_idx = value_base + lane;
      for (int position = 0; position < seq_len; position++) {
        output[((size_t)batch_head * seq_len + position) * V + value_idx] =
            (T)0.0f;
      }
    }
    return;
  }

  const int values_per_group = num_v_heads / num_k_heads;
  const int key_head = tiled_v_heads
                           ? value_head % num_k_heads
                           : value_head / values_per_group;
  const int key_dim = num_k_heads * K;
  const int value_dim = num_v_heads * V;
  const int conv_dim = 2 * key_dim + value_dim;
  const size_t state_head_elements = (size_t)V * K;
  const StateT *source =
      state_pool + ((size_t)active_slot * num_v_heads + value_head) *
                       state_head_elements;
  const size_t base_slot =
      gdn_spec_checkpoint_base(active_slot, checkpoint_lanes);

  float4 state[VALUES_PER_WARP];
#pragma unroll
  for (int value = 0; value < VALUES_PER_WARP; value++) {
    state[value] = gdn_load_state_x4(
        source + (size_t)(value_base + value) * K + lane * 4);
  }

  for (int position = 0; position < seq_len; position++) {
    const T *row =
        mixed_qkv + ((size_t)batch_idx * seq_len + position) * conv_dim;
    float4 query =
        gdn_load_state_x4(row + key_head * K + lane * 4);
    float4 key =
        gdn_load_state_x4(row + key_dim + key_head * K + lane * 4);
    float query_norm = query.x * query.x + query.y * query.y +
                       query.z * query.z + query.w * query.w;
    float key_norm =
        key.x * key.x + key.y * key.y + key.z * key.z + key.w * key.w;
    query_norm = gdn_warp_sum<32>(query_norm);
    key_norm = gdn_warp_sum<32>(key_norm);
    const float query_multiplier =
        rsqrtf(query_norm + 1.0e-6f) * rsqrtf((float)K);
    const float key_multiplier = rsqrtf(key_norm + 1.0e-6f);
    query = make_float4(query.x * query_multiplier,
                        query.y * query_multiplier,
                        query.z * query_multiplier,
                        query.w * query_multiplier);
    key = make_float4(key.x * key_multiplier, key.y * key_multiplier,
                      key.z * key_multiplier, key.w * key_multiplier);

    float beta = 0.0f;
    float decay = 0.0f;
    if (lane == 0) {
      const size_t b_offset = (size_t)batch_idx * b_stride_b +
                              (size_t)position * b_stride_s +
                              (size_t)value_head * b_stride_h;
      const size_t a_offset = (size_t)batch_idx * a_stride_b +
                              (size_t)position * a_stride_s +
                              (size_t)value_head * a_stride_h;
      beta = 1.0f / (1.0f + expf(-(float)b[b_offset]));
      const float biased_a = (float)a[a_offset] + dt_bias[value_head];
      decay = expf(-expf(a_log[value_head]) * gdn_spec_softplus(biased_a));
    }
    beta = __shfl_sync(0xffffffff, beta, 0);
    decay = __shfl_sync(0xffffffff, decay, 0);

#pragma unroll
    for (int value = 0; value < VALUES_PER_WARP; value++) {
      float4 next = make_float4(state[value].x * decay,
                                state[value].y * decay,
                                state[value].z * decay,
                                state[value].w * decay);
      float state_dot_key = next.x * key.x;
      state_dot_key = __fmaf_rn(next.y, key.y, state_dot_key);
      state_dot_key = __fmaf_rn(next.z, key.z, state_dot_key);
      state_dot_key = __fmaf_rn(next.w, key.w, state_dot_key);
      state_dot_key = gdn_warp_sum<32>(state_dot_key);
      float value_input =
          lane == 0
              ? (float)row[2 * key_dim + value_head * V + value_base + value]
              : 0.0f;
      value_input = __shfl_sync(0xffffffff, value_input, 0);
      const float delta = (value_input - state_dot_key) * beta;
      next.x = __fmaf_rn(key.x, delta, next.x);
      next.y = __fmaf_rn(key.y, delta, next.y);
      next.z = __fmaf_rn(key.z, delta, next.z);
      next.w = __fmaf_rn(key.w, delta, next.w);
      state[value] = next;

      float state_dot_query = next.x * query.x;
      state_dot_query = __fmaf_rn(next.y, query.y, state_dot_query);
      state_dot_query = __fmaf_rn(next.z, query.z, state_dot_query);
      state_dot_query = __fmaf_rn(next.w, query.w, state_dot_query);
      state_dot_query = gdn_warp_sum<32>(state_dot_query);
      if (lane == 0) {
        output[((size_t)batch_head * seq_len + position) * V + value_base +
               value] = (T)state_dot_query;
      }
    }

    StateT *destination =
        state_pool +
        (((base_slot + position) * num_v_heads + value_head) *
         state_head_elements);
#pragma unroll
    for (int value = 0; value < VALUES_PER_WARP; value++) {
      gdn_store_state_x4(
          destination + (size_t)(value_base + value) * K + lane * 4,
          state[value]);
    }
  }
}

template <typename T, typename StateT, bool VALUE_MAJOR>
__global__ void gdn_speculative_recurrence_checkpoints_fallback_kernel(
    const T *__restrict__ mixed_qkv, const T *__restrict__ b,
    const T *__restrict__ a, const float *__restrict__ a_log,
    const float *__restrict__ dt_bias, StateT *__restrict__ state_pool,
    T *__restrict__ output, const uint32_t *__restrict__ active_slots,
    int64_t b_stride_b, int64_t b_stride_s, int64_t b_stride_h,
    int64_t a_stride_b, int64_t a_stride_s, int64_t a_stride_h,
    int batch_size, int seq_len, int num_k_heads, int num_v_heads,
    int head_k_dim, int head_v_dim, int checkpoint_lanes,
    int tiled_v_heads) {
  const int value_idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int batch_head = blockIdx.y;
  const int batch_idx = batch_head / num_v_heads;
  const int value_head = batch_head - batch_idx * num_v_heads;
  if (batch_idx >= batch_size || value_idx >= head_v_dim) {
    return;
  }

  const uint32_t active_slot = active_slots[batch_idx];
  if (active_slot == GDN_SPEC_CHECKPOINT_PAD_SLOT) {
    for (int position = 0; position < seq_len; position++) {
      output[((size_t)batch_head * seq_len + position) * head_v_dim +
             value_idx] = (T)0.0f;
    }
    return;
  }

  const int values_per_group = num_v_heads / num_k_heads;
  const int key_head = tiled_v_heads
                           ? value_head % num_k_heads
                           : value_head / values_per_group;
  const int key_dim = num_k_heads * head_k_dim;
  const int value_dim = num_v_heads * head_v_dim;
  const int conv_dim = 2 * key_dim + value_dim;
  const size_t state_head_elements = (size_t)head_k_dim * head_v_dim;
  const size_t source_head =
      ((size_t)active_slot * num_v_heads + value_head) * state_head_elements;
  const size_t base_slot =
      gdn_spec_checkpoint_base(active_slot, checkpoint_lanes);
  float state[GDN_SPEC_CHECKPOINT_MAX_K];
  for (int key_idx = 0; key_idx < head_k_dim; key_idx++) {
    const size_t offset = VALUE_MAJOR
                              ? (size_t)value_idx * head_k_dim + key_idx
                              : (size_t)key_idx * head_v_dim + value_idx;
    state[key_idx] = state_pool[source_head + offset];
  }

  for (int position = 0; position < seq_len; position++) {
    const T *row =
        mixed_qkv + ((size_t)batch_idx * seq_len + position) * conv_dim;
    float query_norm = 0.0f;
    float key_norm = 0.0f;
    for (int key_idx = 0; key_idx < head_k_dim; key_idx++) {
      const float query = (float)row[key_head * head_k_dim + key_idx];
      const float key =
          (float)row[key_dim + key_head * head_k_dim + key_idx];
      query_norm = __fmaf_rn(query, query, query_norm);
      key_norm = __fmaf_rn(key, key, key_norm);
    }
    const float query_multiplier =
        rsqrtf(query_norm + 1.0e-6f) * rsqrtf((float)head_k_dim);
    const float key_multiplier = rsqrtf(key_norm + 1.0e-6f);
    const size_t b_offset = (size_t)batch_idx * b_stride_b +
                            (size_t)position * b_stride_s +
                            (size_t)value_head * b_stride_h;
    const size_t a_offset = (size_t)batch_idx * a_stride_b +
                            (size_t)position * a_stride_s +
                            (size_t)value_head * a_stride_h;
    const float beta = 1.0f / (1.0f + expf(-(float)b[b_offset]));
    const float biased_a = (float)a[a_offset] + dt_bias[value_head];
    const float decay =
        expf(-expf(a_log[value_head]) * gdn_spec_softplus(biased_a));

    float state_dot_key = 0.0f;
    for (int key_idx = 0; key_idx < head_k_dim; key_idx++) {
      state[key_idx] *= decay;
      const float key =
          (float)row[key_dim + key_head * head_k_dim + key_idx] *
          key_multiplier;
      state_dot_key = __fmaf_rn(state[key_idx], key, state_dot_key);
    }
    const float value_input =
        (float)row[2 * key_dim + value_head * head_v_dim + value_idx];
    const float delta = (value_input - state_dot_key) * beta;
    float state_dot_query = 0.0f;
    const size_t destination_head =
        ((base_slot + position) * num_v_heads + value_head) *
        state_head_elements;
    for (int key_idx = 0; key_idx < head_k_dim; key_idx++) {
      const float key =
          (float)row[key_dim + key_head * head_k_dim + key_idx] *
          key_multiplier;
      state[key_idx] = __fmaf_rn(key, delta, state[key_idx]);
      const float query =
          (float)row[key_head * head_k_dim + key_idx] * query_multiplier;
      state_dot_query = __fmaf_rn(state[key_idx], query, state_dot_query);
      const size_t offset = VALUE_MAJOR
                                ? (size_t)value_idx * head_k_dim + key_idx
                                : (size_t)key_idx * head_v_dim + value_idx;
      state_pool[destination_head + offset] = state[key_idx];
    }
    output[((size_t)batch_head * seq_len + position) * head_v_dim +
           value_idx] = (T)state_dot_query;
  }
}

template <typename T, typename StateT>
void launch_gdn_speculative_recurrence_checkpoints(
    const T *mixed_qkv, const T *b, const T *a, const float *a_log,
    const float *dt_bias, StateT *state_pool, T *output,
    gdn_fp8_e4m3 *quantized_output, float *output_scales,
    int scale_stride_m, int scale_layout,
    const uint32_t *active_slots, const T *gate, const T *norm_weight,
    float *transition_key, float *transition_delta, float *transition_decay,
    float *pending_key_banks, const uint32_t *pending_key_bank,
    float *pending_delta, float *pending_decay,
    const uint32_t *pending_keep_rows, const uint32_t *pending_epochs,
    uint32_t *recurrent_applied_epochs,
    int max_pending_rows, int pending_capacity,
    int slot_indexed_transitions,
    int64_t b_stride_b, int64_t b_stride_s, int64_t b_stride_h,
    int64_t a_stride_b, int64_t a_stride_s, int64_t a_stride_h,
    int64_t gate_stride_b, int64_t gate_stride_s, int64_t gate_stride_h,
    int64_t gate_stride_v, int batch_size, int seq_len, int num_k_heads,
    int num_v_heads, int head_k_dim, int head_v_dim, int checkpoint_lanes,
    int tiled_v_heads, int value_major, float norm_eps, int sigmoid_gate,
    const int32_t *parents,
    cudaStream_t stream) {
  const bool batch_transitions = transition_delta != nullptr;
  const bool direct_transitions = slot_indexed_transitions != 0;
  if ((transition_key != nullptr) != batch_transitions ||
      (transition_decay != nullptr) != batch_transitions) {
    return;
  }
  if ((quantized_output != nullptr) != (output_scales != nullptr)) {
    return;
  }
  const bool has_pending =
      pending_key_banks != nullptr || pending_key_bank != nullptr ||
      pending_delta != nullptr || pending_decay != nullptr ||
      pending_keep_rows != nullptr || pending_epochs != nullptr ||
      recurrent_applied_epochs != nullptr;
  if (direct_transitions &&
      (batch_transitions || !has_pending || pending_key_banks == nullptr ||
       pending_key_bank == nullptr || pending_delta == nullptr ||
       pending_decay == nullptr || pending_keep_rows == nullptr ||
       pending_epochs == nullptr || recurrent_applied_epochs == nullptr ||
       max_pending_rows <= 0 ||
       max_pending_rows > GDN_SPEC_FUSED_MAX_TOKENS ||
       pending_capacity <= 0)) {
    return;
  }
  if (!direct_transitions && has_pending) {
    return;
  }
  if (gate != nullptr && norm_weight != nullptr) {
    dim3 fused_grid(batch_size, num_v_heads);
    const int grid_blocks = batch_size * num_v_heads;
    const bool paired_reductions =
        sizeof(StateT) < sizeof(float) ||
        grid_blocks <= GDN_SPEC_FUSED_PAIR_LOW_GRID_MAX ||
        grid_blocks >= GDN_SPEC_FUSED_PAIR_HIGH_GRID_MIN;
    // verifies past the short variant's rows (a 16-row DSpine block) take the wide one, past 48 KB of shared memory
    const int fused_rows =
        direct_transitions && max_pending_rows > seq_len ? max_pending_rows
                                                         : seq_len;
    if (fused_rows > GDN_SPEC_FUSED_MAX_TOKENS) {
      return;
    }
#define GDN_LAUNCH_SPEC_RECURRENCE_ROWS_TREE(PAIRED, DIRECT, ROWS, TREE)     \
  {                                                                         \
    auto kernel = gdn_speculative_recurrence_rmsnorm_gate_value_major_128_kernel< \
        T, StateT, PAIRED, DIRECT, ROWS, TREE>;                             \
    constexpr size_t shared_bytes =                                         \
        gdn_spec_fused_shared_bytes<T, StateT, DIRECT, ROWS, TREE>();       \
    if (shared_bytes > GDN_STATIC_SHARED_LIMIT) {                           \
      cudaFuncSetAttribute(kernel,                                          \
                           cudaFuncAttributeMaxDynamicSharedMemorySize,     \
                           (int)shared_bytes);                              \
    }                                                                       \
    kernel<<<fused_grid, GDN_SPEC_FUSED_THREADS, shared_bytes, stream>>>(   \
      mixed_qkv, b, a, a_log, dt_bias, state_pool, output,                 \
      quantized_output, output_scales, scale_stride_m, scale_layout,        \
      active_slots,                                                        \
      gate, norm_weight, transition_key, transition_delta, transition_decay, \
      pending_key_banks, pending_key_bank, pending_delta, pending_decay,     \
      pending_keep_rows, pending_epochs, recurrent_applied_epochs,           \
      max_pending_rows, pending_capacity, b_stride_b, b_stride_s,            \
      b_stride_h, a_stride_b, a_stride_s, a_stride_h, gate_stride_b,         \
      gate_stride_s, gate_stride_h, gate_stride_v, batch_size, seq_len,      \
      num_k_heads, num_v_heads, checkpoint_lanes, tiled_v_heads, norm_eps,   \
      sigmoid_gate, parents);                                                             \
  }
#define GDN_LAUNCH_SPEC_RECURRENCE_ROWS(PAIRED, DIRECT, ROWS)                \
  if (parents != nullptr) {                                                 \
    GDN_LAUNCH_SPEC_RECURRENCE_ROWS_TREE(PAIRED, DIRECT, ROWS, true)        \
  } else {                                                                  \
    GDN_LAUNCH_SPEC_RECURRENCE_ROWS_TREE(PAIRED, DIRECT, ROWS, false)       \
  }
#define GDN_LAUNCH_SPEC_RECURRENCE(PAIRED, DIRECT)                           \
  if (fused_rows <= GDN_SPEC_FUSED_SHORT_TOKENS) {                          \
    GDN_LAUNCH_SPEC_RECURRENCE_ROWS(PAIRED, DIRECT,                         \
                                    GDN_SPEC_FUSED_SHORT_TOKENS)            \
  } else {                                                                  \
    GDN_LAUNCH_SPEC_RECURRENCE_ROWS(PAIRED, DIRECT,                         \
                                    GDN_SPEC_FUSED_MAX_TOKENS)              \
  }
    if (direct_transitions) {
      if (paired_reductions) {
        GDN_LAUNCH_SPEC_RECURRENCE(true, true);
      } else {
        GDN_LAUNCH_SPEC_RECURRENCE(false, true);
      }
    } else if (paired_reductions) {
      GDN_LAUNCH_SPEC_RECURRENCE(true, false);
    } else {
      GDN_LAUNCH_SPEC_RECURRENCE(false, false);
    }
#undef GDN_LAUNCH_SPEC_RECURRENCE
#undef GDN_LAUNCH_SPEC_RECURRENCE_ROWS
#undef GDN_LAUNCH_SPEC_RECURRENCE_ROWS_TREE
    return;
  }
  // a tree verify runs only in the fused kernel, which logs each node's transition
  if (parents != nullptr) {
    return;
  }

  dim3 grid((head_v_dim + GDN_SPEC_CHECKPOINT_VALUE_TILE - 1) /
                GDN_SPEC_CHECKPOINT_VALUE_TILE,
            batch_size * num_v_heads);
  if (value_major && head_k_dim == GDN_DECODE_VALUE_MAJOR_K &&
      head_v_dim == GDN_DECODE_VALUE_MAJOR_V) {
    dim3 block(32, GDN_SPEC_CHECKPOINT_WARPS);
    gdn_speculative_recurrence_checkpoints_value_major_128_kernel<T, StateT>
        <<<grid, block, 0, stream>>>(
            mixed_qkv, b, a, a_log, dt_bias, state_pool, output, active_slots,
            b_stride_b, b_stride_s, b_stride_h, a_stride_b, a_stride_s,
            a_stride_h,
            batch_size, seq_len, num_k_heads, num_v_heads, checkpoint_lanes,
            tiled_v_heads);
    return;
  }

  dim3 fallback_block(GDN_SPEC_CHECKPOINT_VALUE_TILE);
  if (value_major) {
    gdn_speculative_recurrence_checkpoints_fallback_kernel<T, StateT, true>
        <<<grid, fallback_block, 0, stream>>>(
            mixed_qkv, b, a, a_log, dt_bias, state_pool, output, active_slots,
            b_stride_b, b_stride_s, b_stride_h, a_stride_b, a_stride_s,
            a_stride_h,
            batch_size, seq_len, num_k_heads, num_v_heads, head_k_dim,
            head_v_dim, checkpoint_lanes, tiled_v_heads);
  } else {
    gdn_speculative_recurrence_checkpoints_fallback_kernel<T, StateT, false>
        <<<grid, fallback_block, 0, stream>>>(
            mixed_qkv, b, a, a_log, dt_bias, state_pool, output, active_slots,
            b_stride_b, b_stride_s, b_stride_h, a_stride_b, a_stride_s,
            a_stride_h,
            batch_size, seq_len, num_k_heads, num_v_heads, head_k_dim,
            head_v_dim, checkpoint_lanes, tiled_v_heads);
  }
}

template <typename T>
void dispatch_gdn_speculative_recurrence_checkpoints(
    const T *mixed_qkv, const T *b, const T *a, const float *a_log,
    const float *dt_bias, void *state_pool, T *output,
    gdn_fp8_e4m3 *quantized_output, float *output_scales,
    int scale_stride_m, int scale_layout,
    const uint32_t *active_slots, const T *gate, const T *norm_weight,
    float *transition_key, float *transition_delta, float *transition_decay,
    float *pending_key_banks, const uint32_t *pending_key_bank,
    float *pending_delta, float *pending_decay,
    const uint32_t *pending_keep_rows, const uint32_t *pending_epochs,
    uint32_t *recurrent_applied_epochs,
    int max_pending_rows, int pending_capacity,
    int slot_indexed_transitions,
    int64_t b_stride_b, int64_t b_stride_s, int64_t b_stride_h,
    int64_t a_stride_b, int64_t a_stride_s, int64_t a_stride_h,
    int64_t gate_stride_b, int64_t gate_stride_s, int64_t gate_stride_h,
    int64_t gate_stride_v, int batch_size, int seq_len, int num_k_heads,
    int num_v_heads, int head_k_dim, int head_v_dim, int checkpoint_lanes,
    int tiled_v_heads, int value_major, float norm_eps, int sigmoid_gate,
    int state_dtype,
    const int32_t *parents,
    cudaStream_t stream) {
  if (state_dtype == GDN_STATE_DTYPE_F16) {
    launch_gdn_speculative_recurrence_checkpoints(
        mixed_qkv, b, a, a_log, dt_bias, (__half *)state_pool, output,
        quantized_output, output_scales, scale_stride_m, scale_layout,
        active_slots, gate, norm_weight, transition_key, transition_delta,
        transition_decay, pending_key_banks, pending_key_bank, pending_delta,
        pending_decay, pending_keep_rows, pending_epochs,
        recurrent_applied_epochs, max_pending_rows, pending_capacity,
        slot_indexed_transitions,
        b_stride_b, b_stride_s, b_stride_h, a_stride_b, a_stride_s,
        a_stride_h, gate_stride_b, gate_stride_s, gate_stride_h,
        gate_stride_v, batch_size, seq_len, num_k_heads, num_v_heads,
        head_k_dim, head_v_dim, checkpoint_lanes, tiled_v_heads, value_major,
        norm_eps, sigmoid_gate, parents, stream);
  } else if (state_dtype == GDN_STATE_DTYPE_BF16) {
    launch_gdn_speculative_recurrence_checkpoints(
        mixed_qkv, b, a, a_log, dt_bias, (__nv_bfloat16 *)state_pool, output,
        quantized_output, output_scales, scale_stride_m, scale_layout,
        active_slots, gate, norm_weight, transition_key, transition_delta,
        transition_decay, pending_key_banks, pending_key_bank, pending_delta,
        pending_decay, pending_keep_rows, pending_epochs,
        recurrent_applied_epochs, max_pending_rows, pending_capacity,
        slot_indexed_transitions,
        b_stride_b, b_stride_s, b_stride_h, a_stride_b, a_stride_s,
        a_stride_h, gate_stride_b, gate_stride_s, gate_stride_h,
        gate_stride_v, batch_size, seq_len, num_k_heads, num_v_heads,
        head_k_dim, head_v_dim, checkpoint_lanes, tiled_v_heads, value_major,
        norm_eps, sigmoid_gate, parents, stream);
  } else {
    launch_gdn_speculative_recurrence_checkpoints(
        mixed_qkv, b, a, a_log, dt_bias, (float *)state_pool, output,
        quantized_output, output_scales, scale_stride_m, scale_layout,
        active_slots, gate, norm_weight, transition_key, transition_delta,
        transition_decay, pending_key_banks, pending_key_bank, pending_delta,
        pending_decay, pending_keep_rows, pending_epochs,
        recurrent_applied_epochs, max_pending_rows, pending_capacity,
        slot_indexed_transitions,
        b_stride_b, b_stride_s, b_stride_h, a_stride_b, a_stride_s,
        a_stride_h, gate_stride_b, gate_stride_s, gate_stride_h,
        gate_stride_v, batch_size, seq_len, num_k_heads, num_v_heads,
        head_k_dim, head_v_dim, checkpoint_lanes, tiled_v_heads, value_major,
        norm_eps, sigmoid_gate, parents, stream);
  }
}

extern "C" void gdn_speculative_recurrence_checkpoints(
    const void *mixed_qkv, const void *b, const void *a,
    const float *a_log, const float *dt_bias, void *state_pool, void *output,
    void *quantized_output, float *output_scales, int scale_stride_m,
    int scale_layout,
    const uint32_t *active_slots, const void *gate, const void *norm_weight,
    float *transition_key, float *transition_delta, float *transition_decay,
    float *pending_key_banks, const uint32_t *pending_key_bank,
    float *pending_delta, float *pending_decay,
    const uint32_t *pending_keep_rows, const uint32_t *pending_epochs,
    uint32_t *recurrent_applied_epochs,
    int max_pending_rows, int pending_capacity,
    int slot_indexed_transitions,
    int64_t b_stride_b, int64_t b_stride_s, int64_t b_stride_h,
    int64_t a_stride_b, int64_t a_stride_s, int64_t a_stride_h,
    int64_t gate_stride_b, int64_t gate_stride_s, int64_t gate_stride_h,
    int64_t gate_stride_v, int batch_size, int seq_len, int num_k_heads,
    int num_v_heads, int head_k_dim, int head_v_dim, int checkpoint_lanes,
    int tiled_v_heads, int value_major, float norm_eps, int sigmoid_gate,
    int dtype,
    int state_dtype, const int32_t *parents, int64_t stream) {
  const cudaStream_t custream = (cudaStream_t)stream;
  if (dtype == 0) {
    dispatch_gdn_speculative_recurrence_checkpoints(
        (const __half *)mixed_qkv, (const __half *)b, (const __half *)a,
        a_log, dt_bias, state_pool, (__half *)output,
        (gdn_fp8_e4m3 *)quantized_output, output_scales, scale_stride_m,
        scale_layout, active_slots,
        (const __half *)gate, (const __half *)norm_weight, transition_key,
        transition_delta, transition_decay, pending_key_banks,
        pending_key_bank, pending_delta, pending_decay, pending_keep_rows,
        pending_epochs, recurrent_applied_epochs, max_pending_rows,
        pending_capacity, slot_indexed_transitions, b_stride_b, b_stride_s,
        b_stride_h, a_stride_b, a_stride_s, a_stride_h, gate_stride_b,
        gate_stride_s, gate_stride_h, gate_stride_v, batch_size, seq_len,
        num_k_heads, num_v_heads, head_k_dim, head_v_dim, checkpoint_lanes,
        tiled_v_heads, value_major, norm_eps, sigmoid_gate, state_dtype, parents,
        custream);
  } else {
    dispatch_gdn_speculative_recurrence_checkpoints(
        (const __nv_bfloat16 *)mixed_qkv, (const __nv_bfloat16 *)b,
        (const __nv_bfloat16 *)a, a_log, dt_bias, state_pool,
        (__nv_bfloat16 *)output, (gdn_fp8_e4m3 *)quantized_output,
        output_scales, scale_stride_m, scale_layout, active_slots,
        (const __nv_bfloat16 *)gate,
        (const __nv_bfloat16 *)norm_weight, transition_key, transition_delta,
        transition_decay, pending_key_banks, pending_key_bank, pending_delta,
        pending_decay, pending_keep_rows, pending_epochs,
        recurrent_applied_epochs, max_pending_rows, pending_capacity,
        slot_indexed_transitions,
        b_stride_b, b_stride_s, b_stride_h, a_stride_b, a_stride_s,
        a_stride_h, gate_stride_b, gate_stride_s, gate_stride_h,
        gate_stride_v, batch_size, seq_len, num_k_heads, num_v_heads,
        head_k_dim, head_v_dim, checkpoint_lanes, tiled_v_heads, value_major,
        norm_eps, sigmoid_gate, state_dtype, parents, custream);
  }
}

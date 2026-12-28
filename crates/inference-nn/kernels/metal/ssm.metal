// Selective SSM (Mamba) Metal kernel for inference.rs
// Ported from CUDA kernel in cuda/ssm.cu
//
// This kernel implements the selective scan operation:
//   state[t] = state[t-1] * exp(dt[t] * A) + dt[t] * B[t] * x[t]
//   y[t] = sum_d(state[t] * C[t]) + D * x[t]

#include <metal_stdlib>
using namespace metal;

struct ScanDims {
  int n_heads;
  int n_groups;
  int head_dim;
  int d_state;
  int seq_len;
  // Mamba 1's A, one per state item
  int a_per_state;
  float dt_min;
  float dt_max;
};

#define SIMD_SIZE 32

// One simdgroup scans one channel (head, head_offset) of one batch row, each lane `lane_items` of the d_state items.
// `whole` kernels take a d_state of SIMD_SIZE * lane_items and A by head; the others check each item and are slower.
template <int lane_items, bool whole>
[[kernel]] void ssm_scan_kernel(
    const device float *x [[buffer(0)]], // (batch, seq_len, n_heads, head_dim)
    const device float *dt [[buffer(1)]], // (batch, seq_len, n_heads)
    const device float *A [[buffer(2)]],  // (n_heads,) or (n_heads, d_state)
    const device float *B [[buffer(3)]],  // (batch, seq_len, n_groups, d_state)
    const device float *C [[buffer(4)]],  // (batch, seq_len, n_groups, d_state)
    const device float *D [[buffer(5)]],  // (n_heads,)
    const device float *dt_bias [[buffer(6)]], // (n_heads,)
    device float *state [[buffer(7)]], // (batch, n_heads, head_dim, d_state)
    device float *y [[buffer(8)]],     // (batch, seq_len, n_heads, head_dim)
    constant ScanDims &dims [[buffer(9)]],
    uint2 tgpig [[threadgroup_position_in_grid]], // (channel, batch row)
    uint lane [[thread_index_in_simdgroup]]) {
  const int d_state = dims.d_state;
  const int d_inner = dims.n_heads * dims.head_dim;
  const int channel = tgpig.x;
  const int head = channel / dims.head_dim;
  const int group = head / (dims.n_heads / dims.n_groups);
  const int first = lane * lane_items;
  const int items =
      whole ? lane_items : clamp(d_state - first, 0, lane_items);
  const bool a_per_state = !whole && dims.a_per_state;

  const float d_val = D[head];
  const float dt_bias_val = dt_bias[head];
  const float a_head = a_per_state ? 0.0f : A[head];
  const device float *a_items = A + head * d_state;
  device float *channel_state =
      state + ((long)tgpig.y * d_inner + channel) * d_state;

  const long first_step = (long)tgpig.y * dims.seq_len;
  const device float *x_t = x + first_step * d_inner + channel;
  const device float *dt_t = dt + first_step * dims.n_heads + head;
  const int bc_step = dims.n_groups * d_state;
  const long bc_first = first_step * bc_step + group * d_state + first;
  const device float *b = B + bc_first;
  const device float *c = C + bc_first;
  device float *y_t = y + first_step * d_inner + channel;

  float row[lane_items];
  for (int j = 0; j < items; j++) {
    row[j] = channel_state[first + j];
  }

  for (int t = 0; t < dims.seq_len; t++) {
    float dt_val = *dt_t + dt_bias_val;
    // softplus: log(1 + exp(x))
    dt_val = (dt_val > 20.0f) ? dt_val : log(1.0f + exp(dt_val));
    dt_val = min(max(dt_val, dims.dt_min), dims.dt_max);

    const float decay_head = exp(dt_val * a_head);
    const float x_val = *x_t;
    const float x_dt = x_val * dt_val;

    float carried = 0.0f;
    for (int j = 0; j < items; j++) {
      const float decay =
          a_per_state ? exp(dt_val * a_items[first + j]) : decay_head;
      const float s = row[j] * decay + b[j] * x_dt;
      row[j] = s;
      carried += s * c[j];
    }
    carried = simd_sum(carried);

    if (lane == 0) {
      *y_t = carried + d_val * x_val;
    }
    x_t += d_inner;
    dt_t += dims.n_heads;
    b += bc_step;
    c += bc_step;
    y_t += d_inner;
  }

  for (int j = 0; j < items; j++) {
    channel_state[first + j] = row[j];
  }
}

#define instantiate_ssm_scan(name, lane_items, whole)                          \
  template [[host_name(name)]] [[kernel]] void                                 \
  ssm_scan_kernel<lane_items, whole>(                                          \
      const device float *, const device float *, const device float *,         \
      const device float *, const device float *, const device float *,         \
      const device float *, device float *, device float *,                     \
      constant ScanDims &, uint2, uint);

instantiate_ssm_scan("ssm_scan_1", 1, true);
instantiate_ssm_scan("ssm_scan_2", 2, true);
instantiate_ssm_scan("ssm_scan_4", 4, true);
instantiate_ssm_scan("ssm_scan_8", 8, true);
instantiate_ssm_scan("ssm_scan_any_1", 1, false);
instantiate_ssm_scan("ssm_scan_any_2", 2, false);
instantiate_ssm_scan("ssm_scan_any_4", 4, false);
instantiate_ssm_scan("ssm_scan_any_8", 8, false);

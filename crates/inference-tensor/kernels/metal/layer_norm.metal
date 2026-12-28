#include <metal_stdlib>

using namespace metal;

struct LayerNormParams {
  uint dim;
  float eps;
};

constant constexpr uint READS = 8;

// A threadgroup per row, each thread on runs of READS values: f32 until the one rounding of the store
template <typename T, bool BIASED>
[[kernel]] void layer_norm(const device T *src [[buffer(0)]],
                           const device T *weight [[buffer(1)]],
                           device T *dst [[buffer(2)]],
                           constant LayerNormParams &p [[buffer(3)]],
                           const device T *bias [[buffer(4)]],
                           threadgroup float2 *sums [[threadgroup(0)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint threads [[threads_per_threadgroup]],
                           uint simd [[simdgroup_index_in_threadgroup]],
                           uint simds [[simdgroups_per_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint lanes [[threads_per_simdgroup]]) {
  src += size_t(row) * p.dim;
  dst += size_t(row) * p.dim;
  const uint first = tid * READS;
  const uint step = threads * READS;

  // near the row's mean, since one far from zero cancels the squares' digits
  const float near = simd_sum(float(src[lane % p.dim])) / float(lanes);
  float2 sum = float2(0.0f);
  for (uint run = first; run < p.dim; run += step) {
    const uint end = min(run + READS, p.dim);
    for (uint i = run; i < end; i++) {
      const float x = float(src[i]) - near;
      sum += float2(x, x * x);
    }
  }
  sum = simd_sum(sum);
  if (simds > 1) {
    sums[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = float2(0.0f);
    for (uint i = 0; i < simds; i++) {
      sum += sums[i];
    }
  }

  sum /= float(p.dim);
  const float mean = sum.x;
  const float inv_std = rsqrt(sum.y - mean * mean + p.eps);
  for (uint run = first; run < p.dim; run += step) {
    const uint end = min(run + READS, p.dim);
    for (uint i = run; i < end; i++) {
      const float x = float(src[i]) - near - mean;
      const float scaled = x * inv_std * float(weight[i]);
      dst[i] = T(BIASED ? scaled + float(bias[i]) : scaled);
    }
  }
}

#define instantiate_layer_norm(name, type, biased)                             \
  template [[host_name("layer_norm_" #name)]] [[kernel]] void                  \
  layer_norm<type, biased>(const device type *, const device type *,           \
                           device type *, constant LayerNormParams &,          \
                           const device type *, threadgroup float2 *, uint,    \
                           uint, uint, uint, uint, uint, uint);

instantiate_layer_norm(f32, float, true);
instantiate_layer_norm(f16, half, true);
instantiate_layer_norm(bf16, bfloat, true);
instantiate_layer_norm(no_bias_f32, float, false);
instantiate_layer_norm(no_bias_f16, half, false);
instantiate_layer_norm(no_bias_bf16, bfloat, false);

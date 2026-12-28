#include <metal_stdlib>

using namespace metal;

struct LayerNormParams {
  uint dim;
  float eps;
};

constant constexpr uint READS = 8;

// A threadgroup per row, each thread on runs of READS values: f32 until the one rounding of the store
template <typename T>
[[kernel]] void layer_norm(const device T *src [[buffer(0)]],
                           const device T *weight [[buffer(1)]],
                           const device T *bias [[buffer(2)]],
                           device T *dst [[buffer(3)]],
                           constant LayerNormParams &p [[buffer(4)]],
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
      dst[i] = T(x * inv_std * float(weight[i]) + float(bias[i]));
    }
  }
}

#define instantiate_layer_norm(name, type)                                     \
  template [[host_name("layer_norm_" #name)]] [[kernel]] void                  \
  layer_norm<type>(const device type *, const device type *,                   \
                   const device type *, device type *,                         \
                   constant LayerNormParams &, threadgroup float2 *, uint,     \
                   uint, uint, uint, uint, uint, uint);

instantiate_layer_norm(f32, float);
instantiate_layer_norm(f16, half);
instantiate_layer_norm(bf16, bfloat);

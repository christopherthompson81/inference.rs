#include <metal_stdlib>

using namespace metal;

struct RmsNormParams {
  uint dim;
  float eps;
};

constant constexpr uint READS = 8;

// A threadgroup per row, each thread on runs of READS values: f32 until the one rounding of the store
template <typename T>
[[kernel]] void rms_norm(const device T *src [[buffer(0)]],
                         const device T *weight [[buffer(1)]],
                         device T *dst [[buffer(2)]],
                         constant RmsNormParams &p [[buffer(3)]],
                         threadgroup float *sums [[threadgroup(0)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint threads [[threads_per_threadgroup]],
                         uint simd [[simdgroup_index_in_threadgroup]],
                         uint simds [[simdgroups_per_threadgroup]]) {
  src += size_t(row) * p.dim;
  dst += size_t(row) * p.dim;
  const uint first = tid * READS;
  const uint step = threads * READS;

  float sum = 0.0f;
  for (uint run = first; run < p.dim; run += step) {
    const uint end = min(run + READS, p.dim);
    for (uint i = run; i < end; i++) {
      const float x = float(src[i]);
      sum += x * x;
    }
  }
  sum = simd_sum(sum);
  if (simds > 1) {
    sums[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0.0f;
    for (uint i = 0; i < simds; i++) {
      sum += sums[i];
    }
  }

  const float inv_rms = rsqrt(sum / float(p.dim) + p.eps);
  for (uint run = first; run < p.dim; run += step) {
    const uint end = min(run + READS, p.dim);
    for (uint i = run; i < end; i++) {
      dst[i] = T(float(src[i]) * inv_rms * float(weight[i]));
    }
  }
}

#define instantiate_rms_norm(name, type)                                       \
  template [[host_name("rms_norm_" #name)]] [[kernel]] void rms_norm<type>(    \
      const device type *, const device type *, device type *,                 \
      constant RmsNormParams &, threadgroup float *, uint, uint, uint, uint,   \
      uint);

instantiate_rms_norm(f32, float);
instantiate_rms_norm(f16, half);
instantiate_rms_norm(bf16, bfloat);

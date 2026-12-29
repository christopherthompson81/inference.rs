#include "rows.metal"

// A threadgroup per row, each thread on runs of READS values: f32 until the one
// rounding of the store
template <typename T>
[[kernel]] void softmax(const device T *src [[buffer(0)]],
                        device T *dst [[buffer(1)]],
                        constant uint &dim [[buffer(2)]],
                        threadgroup float *parts [[threadgroup(0)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint threads [[threads_per_threadgroup]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint simds [[simdgroups_per_threadgroup]]) {
  src += size_t(row) * dim;
  dst += size_t(row) * dim;
  const uint first = tid * READS;
  const uint step = threads * READS;

  float largest = LOWEST;
  for (uint run = first; run < dim; run += step) {
    const uint end = min(run + READS, dim);
    for (uint i = run; i < end; i++) {
      largest = max(largest, float(src[i]));
    }
  }
  largest = simd_max(largest);
  if (simds > 1) {
    parts[simd] = largest;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < simds; i++) {
      largest = max(largest, parts[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float total = 0.0f;
  for (uint run = first; run < dim; run += step) {
    const uint end = min(run + READS, dim);
    for (uint i = run; i < end; i++) {
      total += exp(max(float(src[i]), LOWEST) - largest);
    }
  }
  total = sum_simdgroups(simd_sum(total), parts, simd, simds);

  const float norm = 1.0f / total;
  for (uint run = first; run < dim; run += step) {
    const uint end = min(run + READS, dim);
    for (uint i = run; i < end; i++) {
      dst[i] = T(exp(max(float(src[i]), LOWEST) - largest) * norm);
    }
  }
}

#define instantiate_softmax(name, type)                                        \
  template [[host_name("softmax_" #name)]] [[kernel]] void softmax<type>(      \
      const device type *, device type *, constant uint &,                     \
      threadgroup float *, uint, uint, uint, uint, uint);

instantiate_softmax(f16, half);
instantiate_softmax(bf16, bfloat);

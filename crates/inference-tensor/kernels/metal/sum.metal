#include "rows.metal"

struct SumParams {
  uint count; // values an output sums
  uint outer_rank;
  uint inner_rank;
};

// where the `i`th of these dimensions' values is
inline ulong locate(uint i, uint rank, constant uint *dims,
                    constant uint *strides) {
  ulong at = 0;
  while (rank > 1) {
    rank -= 1;
    at += ulong(i % dims[rank]) * strides[rank];
    i /= dims[rank];
  }
  return at + ulong(i) * strides[0];
}

// A thread per output, for the few values each sums
template <typename T>
[[kernel]] void short_sum(const device T *src [[buffer(0)]],
                          device T *dst [[buffer(1)]],
                          constant SumParams &p [[buffer(2)]],
                          constant uint *outer_dims [[buffer(3)]],
                          constant uint *outer_strides [[buffer(4)]],
                          constant uint *inner_dims [[buffer(5)]],
                          constant uint *inner_strides [[buffer(6)]],
                          uint output [[thread_position_in_grid]]) {
  src += locate(output, p.outer_rank, outer_dims, outer_strides);
  float total = 0.0f;
  if (p.inner_rank == 1) {
    const ulong stride = inner_strides[0];
    for (uint i = 0; i < p.count; i++) {
      total += float(src[i * stride]);
    }
  } else {
    for (uint i = 0; i < p.count; i++) {
      total += float(src[locate(i, p.inner_rank, inner_dims, inner_strides)]);
    }
  }
  dst[output] = T(total);
}

// A threadgroup per output, each thread on runs of READS values: f32 until the
// one rounding of the store
template <typename T>
[[kernel]] void sum(const device T *src [[buffer(0)]],
                    device T *dst [[buffer(1)]],
                    constant SumParams &p [[buffer(2)]],
                    constant uint *outer_dims [[buffer(3)]],
                    constant uint *outer_strides [[buffer(4)]],
                    constant uint *inner_dims [[buffer(5)]],
                    constant uint *inner_strides [[buffer(6)]],
                    threadgroup float *sums [[threadgroup(0)]],
                    uint output [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint threads [[threads_per_threadgroup]],
                    uint simd [[simdgroup_index_in_threadgroup]],
                    uint simds [[simdgroups_per_threadgroup]]) {
  src += locate(output, p.outer_rank, outer_dims, outer_strides);
  float total = 0.0f;
  const ulong stride = inner_strides[p.inner_rank - 1];
  const uint inner = inner_dims[p.inner_rank - 1];
  for (uint run = tid * READS; run < p.count; run += threads * READS) {
    const uint end = min(run + READS, p.count);
    if (p.inner_rank == 1 || run % inner + (end - run) <= inner) {
      const device T *from =
          src + locate(run, p.inner_rank, inner_dims, inner_strides);
      for (uint i = 0; i < end - run; i++) {
        total += float(from[i * stride]);
      }
      continue;
    }
    for (uint i = run; i < end; i++) {
      total += float(src[locate(i, p.inner_rank, inner_dims, inner_strides)]);
    }
  }
  total = sum_simdgroups(simd_sum(total), sums, simd, simds);
  if (tid == 0) {
    dst[output] = T(total);
  }
}

#define instantiate_sum(name, type)                                            \
  template [[host_name("sum_" #name)]] [[kernel]] void sum<type>(              \
      const device type *, device type *, constant SumParams &,                \
      constant uint *, constant uint *, constant uint *, constant uint *,      \
      threadgroup float *, uint, uint, uint, uint, uint);                      \
  template [[host_name("short_sum_" #name)]] [[kernel]] void short_sum<type>(  \
      const device type *, device type *, constant SumParams &,                \
      constant uint *, constant uint *, constant uint *, constant uint *,      \
      uint);

instantiate_sum(f16, half);
instantiate_sum(bf16, bfloat);

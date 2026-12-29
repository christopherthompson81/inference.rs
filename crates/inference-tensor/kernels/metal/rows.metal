#pragma once

#include <metal_stdlib>

using namespace metal;

// the values a thread takes at a time from a row its threadgroup shares:
// `ROW_READS` in metal_backend
constant constexpr uint READS = 8;
// below any score, whose weight is 0, and finite as fast math assumes
constant constexpr float LOWEST = -FLT_MAX / 4;

// a value per simdgroup, summed over the threadgroup
inline float sum_simdgroups(float value, threadgroup float *parts, uint simd,
                            uint simds) {
  if (simds == 1) {
    return value;
  }
  parts[simd] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = 0.0f;
  for (uint i = 0; i < simds; i++) {
    sum += parts[i];
  }
  return sum;
}

#pragma once

#include <cstdint>
#include <cuda_fp16.h>

// four E4M3 bytes as floats: each byte moved into a half's
// sign/exponent/mantissa, then rescaled by 2^8 (exact, subnormals included)
__device__ __forceinline__ void e4m3x4_to_float(uint32_t w, float *out) {
  const __half2 bias = __float2half2_rn(256.0f);
#pragma unroll
  for (int pair = 0; pair < 2; pair++) {
    uint32_t t = __byte_perm(w, 0, pair == 0 ? 0x1404 : 0x3424);
    uint32_t bits = (t & 0x80008000u) | ((t >> 1) & 0x3F803F80u);
    __half2 h = __hmul2(*reinterpret_cast<__half2 *>(&bits), bias);
    float2 f = __half22float2(h);
    out[pair * 2] = f.x;
    out[pair * 2 + 1] = f.y;
  }
}

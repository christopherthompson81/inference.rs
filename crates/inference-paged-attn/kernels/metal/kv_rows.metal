#include "function_constants.metal"
#include "utils.metal"
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

// The quantized cache rows of src/kv_quant.rs, [blocks, kv_heads, block_size,
// row bytes]. Every kernel runs simdgroups of 32 lanes, a group's values.
#define KV_GROUP 32
#define KV_CHUNK 16
#define KV_NVFP4 16
// the float caches' formats, beside the quantized ones' widths
#define KV_E4M3 100
#define KV_F16 101
#define KV_BF16 102
#define KV_F32 103
#define KV_ABS 0x7fffffffu
#define KV_INF 0x7f800000u
#define KV_NAN 0x7fc00000u
// f32's exponent bias over E4M3's, in E4M3's lowest mantissa bit
#define KV_E4M3_REBIAS 960u
// an E2M1 code placed in a half's exponent and mantissa reads this much small
#define KV_E2M1_SCALE 16384.f

// NaN and infinite inputs, and exact quotients, must survive fast math
#define KV_SAFE_FP _Pragma("METAL fp math_mode(safe)")

inline int kv_data_bytes(int bits) {
  return bits == KV_NVFP4 ? kv_head_size / 2 : kv_head_size * bits / 8;
}

inline int kv_row_bytes(int bits) {
  return kv_data_bytes(bits) + kv_head_size / 16;
}

inline long kv_row_at(long block, int kv_heads, int head, int slot, int bits) {
  return ((block * kv_heads + head) * kv_block_size + slot) *
         kv_row_bytes(bits);
}

// The normalized Hadamard transform over a simdgroup's lanes, its own inverse;
// the stages' order is the CPU's, whose sums it must match bit for bit.
template <typename V> inline V kv_hadamard(V v, uint lane) {
  KV_SAFE_FP
#pragma unroll
  for (uint s = 1; s < KV_GROUP; s <<= 1) {
    const V o = simd_shuffle_xor(v, ushort(s));
    v = (lane & s) ? o - v : v + o;
  }
  return v * 0.17677669529663687f;
}

inline float kv_e4m3_value(uint code) {
  KV_SAFE_FP
  const uint bits =
      code == 0x7f ? KV_NAN : (code + KV_E4M3_REBIAS) << 20;
  return code < 8 ? float(code) * (1.f / 512.f) : as_type<float>(bits);
}

// A row's values are (code + offset) * step, `step` shared by a chunk of 16.
inline float kv_offset(int bits) {
  KV_SAFE_FP
  return bits == KV_NVFP4 ? 0.f : bits == 8 ? 0.5f : 0.5f - (1 << (bits - 1));
}

inline float kv_step(const device uchar *row, int chunk, int bits) {
  KV_SAFE_FP
  const device uchar *scales = row + kv_data_bytes(bits);
  if (bits == KV_NVFP4) {
    return kv_e4m3_value(scales[chunk]) * KV_E2M1_SCALE;
  }
  return float(reinterpret_cast<const device half *>(scales)[chunk / 2]) *
         (1.f / float(1 << (bits - 1)));
}

inline float4 kv_e2m1(uint4 codes) {
  return float4(as_type<half4>(
      ushort4(((codes & 7) << 9) | ((codes & 8) << 12))));
}

inline void kv_codes(const device uchar *row, int chunk, int bits,
                     thread float4 (&codes)[4]) {
  if (bits == 8) {
    const uint4 words =
        *reinterpret_cast<const device packed_uint4 *>(row + chunk * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      codes[i] = float4(as_type<char4>(words[i] ^ 0x80808080u));
    }
  } else if (bits == 4 || bits == KV_NVFP4) {
    const uint2 words =
        *reinterpret_cast<const device packed_uint2 *>(row + chunk * 8);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 nibbles =
          (uint4(words[i / 2]) >> (uint4(0, 4, 8, 12) + 16 * (i % 2))) & 15;
      codes[i] = bits == 4 ? float4(nibbles) : kv_e2m1(nibbles);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int first = i * 4 * bits;
      const device uchar *src = row + chunk * 2 * bits + first / 8;
      uint word = 0;
#pragma unroll
      for (int b = 0; b < (first % 8 + 4 * bits + 7) / 8; ++b) {
        word |= uint(src[b]) << (8 * b);
      }
      word >>= first % 8;
      codes[i] = float4((uint4(word) >> (uint4(0, 1, 2, 3) * bits)) &
                        ((1u << bits) - 1));
    }
  }
}

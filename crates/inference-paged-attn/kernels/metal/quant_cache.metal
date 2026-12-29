#include "kv_rows.metal"

struct KvRowsArgs {
  int kv_heads;
  int src_stride;
  int num_seqs;
  int table_stride;
};

inline void kv_quantize_group(float x, device uchar *row, int group, int bits,
                              uint lane) {
  KV_SAFE_FP
  const uint magnitude = as_type<uint>(x) & KV_ABS;
  const uint largest = simd_max(magnitude > KV_INF ? 0u : magnitude);
  // keeps an all-zero group's scale positive
  float scale = as_type<float>(largest);
  scale = scale > 1e-10f ? scale : 1e-10f;
  const float mid = float(1 << (bits - 1));
  const float level = fma(x / scale, mid, mid);
  const bool is_nan = (as_type<uint>(level) & KV_ABS) > KV_INF;
  const int q = is_nan ? 0 : clamp(int(floor(level)), 0, (1 << bits) - 1);
  const uint at = lane % 8;
  uint2 packed = as_type<uint2>(ulong(q) << (at * bits));
#pragma unroll
  for (ushort s = 1; s < 8; s <<= 1) {
    packed |= simd_shuffle_xor(packed, s);
  }
  if (at < uint(bits)) {
    row[(group * 4 + lane / 8) * bits + at] =
        uchar(packed[at / 4] >> (8 * (at % 4)));
  }
  if (lane == 0) {
    device half *scales =
        reinterpret_cast<device half *>(row + kv_data_bytes(bits));
    scales[group] = half(scale);
  }
}

// `v`, in [2^-9, 448], as E4M3 rounded to nearest even.
inline uint kv_e4m3(float v) {
  KV_SAFE_FP
  if (v < 0.015625f) {
    return uint(rint(v * 512.f));
  }
  const uint bits = as_type<uint>(v);
  const uint rest = bits & 0xfffffu;
  uint code = bits >> 20;
  code += rest > 0x80000u || (rest == 0x80000u && (code & 1));
  return code - KV_E4M3_REBIAS;
}

inline void kv_nvfp4_group(float x, device uchar *row, int group, uint lane) {
  KV_SAFE_FP
  uint bits = as_type<uint>(x);
  if ((bits & KV_ABS) <= KV_INF) {
    // to bf16, ties to even
    bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000u;
  }
  const uint magnitude = bits & KV_ABS;
  uint largest = min(magnitude, KV_INF);
#pragma unroll
  for (ushort s = 1; s < KV_CHUNK; s <<= 1) {
    largest = max(largest, simd_shuffle_xor(largest, s));
  }
  const float sixth = as_type<float>(largest) * (1.f / 6.f);
  const uint scale_code =
      largest == KV_INF ? kv_e4m3(448.f)
                        : kv_e4m3(clamp(sixth, 1.f / 512.f, 448.f));
  const float s = kv_e4m3_value(scale_code);
  const float a = as_type<float>(magnitude);
  uint code = 0;
  if (magnitude <= KV_INF) {
    code = uint(a > 0.25f * s) + uint(a >= 0.75f * s) + uint(a > 1.25f * s) +
           uint(a >= 1.75f * s) + uint(a > 2.5f * s) + uint(a >= 3.5f * s) +
           uint(a > 5.f * s);
  }
  code = (code | ((bits >> 31) << 3)) << (4 * (lane & 1));
  code |= simd_shuffle_xor(code, ushort(1));
  if ((lane & 1) == 0) {
    row[group * 16 + lane / 2] = uchar(code);
  }
  if (lane % KV_CHUNK == 0) {
    row[kv_head_size / 2 + group * 2 + lane / KV_CHUNK] =
        largest == KV_INF ? uchar(0x7f) : uchar(scale_code);
  }
}

template <typename T>
[[kernel]] void kv_quant_write(
    const device T *rows [[buffer(0)]], // [tokens, kv_heads, head_size]
    device uchar *cache [[buffer(1)]],
    const device int64_t *slots [[buffer(2)]], // [tokens]
    constant KvRowsArgs &args [[buffer(3)]],
    uint3 at [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int head = at.x;
  const long slot = slots[at.y];
  if (slot < 0) {
    return;
  }
  const device T *values =
      rows + long(at.y) * args.src_stride + head * kv_head_size;
  device uchar *row = cache + kv_row_at(slot / kv_block_size, args.kv_heads,
                                        head, slot % kv_block_size, kv_bits);
  for (int g = simd_id; g < kv_head_size / KV_GROUP; g += simds) {
    const float x = float(values[g * KV_GROUP + lane]);
    if (kv_bits == KV_NVFP4) {
      kv_nvfp4_group(x, row, g, lane);
    } else {
      kv_quantize_group(kv_hadamard(x, lane), row, g, kv_bits, lane);
    }
  }
}

// Every sequence's rows end to end, rotated back.
template <typename T>
[[kernel]] void kv_quant_gather(
    const device uchar *cache [[buffer(0)]],
    device T *out [[buffer(1)]], // [tokens, kv_heads, head_size]
    const device int *block_table [[buffer(2)]], // [seqs, table_stride]
    const device int *cu_seq_lens [[buffer(3)]], // [seqs + 1]
    constant KvRowsArgs &args [[buffer(4)]],
    uint3 at [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  KV_SAFE_FP
  const int head = at.x;
  const int token = at.y;
  int seq = 0, last = args.num_seqs - 1;
  while (seq < last) {
    const int mid = (seq + last + 1) / 2;
    if (cu_seq_lens[mid] <= token) {
      seq = mid;
    } else {
      last = mid - 1;
    }
  }
  const int offset = token - cu_seq_lens[seq];
  const int block =
      block_table[seq * args.table_stride + offset / kv_block_size];
  const device uchar *row = cache + kv_row_at(block, args.kv_heads, head,
                                              offset % kv_block_size, kv_bits);
  device T *dst =
      out + (long(token) * args.kv_heads + head) * kv_head_size;
  for (int g = simd_id; g < kv_head_size / KV_GROUP; g += simds) {
    const int chunk = 2 * g + lane / KV_CHUNK;
    float4 codes[4];
    kv_codes(row, chunk, kv_bits, codes);
    const int i = lane % KV_CHUNK;
    float x = (codes[i / 4][i % 4] + kv_offset(kv_bits)) *
              kv_step(row, chunk, kv_bits);
    if (kv_bits != KV_NVFP4) {
      x = kv_hadamard(x, lane);
    }
    dst[g * KV_GROUP + lane] = T(x);
  }
}

#define instantiate_kv_quant(type)                                             \
  template [[host_name("kv_quant_write_" #type)]] [[kernel]] decltype(         \
      kv_quant_write<type>) kv_quant_write<type>;                              \
  template [[host_name("kv_quant_gather_" #type)]] [[kernel]] decltype(        \
      kv_quant_gather<type>) kv_quant_gather<type>;

instantiate_kv_quant(float);
instantiate_kv_quant(bfloat16_t);
instantiate_kv_quant(half);

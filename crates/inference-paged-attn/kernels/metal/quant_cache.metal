#include "function_constants.metal"
#include "utils.metal"
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

// The quantized cache rows of src/kv_quant.rs, [blocks, kv_heads, block_size,
// row bytes]. Every kernel runs simdgroups of 32 lanes, a group's values.
#define KV_GROUP 32
#define KV_CHUNK 16
#define KV_PARTITION 512
#define KV_MAX_SIMDGROUPS 8
#define KV_MAX_HEAD_SIZE 512
#define KV_NVFP4 16
#define KV_ABS 0x7fffffffu
#define KV_INF 0x7f800000u
#define KV_NAN 0x7fc00000u
// f32's exponent bias over E4M3's, in E4M3's lowest mantissa bit
#define KV_E4M3_REBIAS 960u
// an E2M1 code placed in a half's exponent and mantissa reads this much small
#define KV_E2M1_SCALE 16384.f
// tanh is 1 in f32 from here on, and overflows further out
#define KV_TANH_LIMIT 10.f
#define KV_SOFTMAX_EPS 1e-6f

// NaN and infinite inputs, and exact quotients, must survive fast math
#define KV_SAFE_FP _Pragma("METAL fp math_mode(safe)")

struct KvRowsArgs {
  int kv_heads;
  int src_stride;
  int num_seqs;
  int table_stride;
};

struct KvAttentionArgs {
  int kv_heads;
  int heads;
  int table_stride;
  int partitions;
  float scale;
  float softcap;
};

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

inline float kv_e4m3_value(uint code) {
  KV_SAFE_FP
  const uint bits =
      code == 0x7f ? KV_NAN : (code + KV_E4M3_REBIAS) << 20;
  return code < 8 ? float(code) * (1.f / 512.f) : as_type<float>(bits);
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

// One partition of one kv head's rows for up to HEADS of its query heads at
// once, so a row is unpacked once for all of them: `H` holds a value a head.
template <typename T, typename H, int HEADS>
[[kernel]] void kv_quant_attention(
    device float *partials [[buffer(0)]], // [seqs, heads, partitions, head_size]
    device float2 *stats [[buffer(1)]],   // [seqs, heads, partitions]: max, sum
    const device T *q [[buffer(2)]],      // [seqs, heads, head_size]
    const device uchar *k_cache [[buffer(3)]],
    const device uchar *v_cache [[buffer(4)]],
    const device uint *block_tables [[buffer(5)]], // [seqs, table_stride]
    const device uint *context_lens [[buffer(6)]], // [seqs]
    constant KvAttentionArgs &args [[buffer(7)]],
    const device float *alibi_slopes
    [[buffer(8), function_constant(use_alibi)]], // [heads]
    threadgroup H *queries [[threadgroup(0)]],   // [head_size]
    uint3 at [[threadgroup_position_in_grid]],
    uint thread_id [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  KV_SAFE_FP
  const int context = context_lens[at.y];
  const int start = at.z * KV_PARTITION;
  if (start >= context) {
    return;
  }
  const int tokens = min(KV_PARTITION, context - start);
  const int group = args.heads / args.kv_heads;
  const int splits = (group + HEADS - 1) / HEADS;
  const int kv_head = at.x / splits;
  const int first = (at.x % splits) * HEADS;
  // the last split's spare places repeat its last head
  const int taken = min(HEADS, group - first);
  const int first_head = kv_head * group + first;
  const int chunks = kv_head_size / KV_CHUNK;
  const device uint *table = block_tables + at.y * args.table_stride;

  threadgroup H query_sums[KV_MAX_HEAD_SIZE / KV_CHUNK];
  threadgroup H weights[KV_PARTITION];
  threadgroup H reduced[2 * KV_MAX_SIMDGROUPS];

  const device T *q_row =
      q + (long(at.y) * args.heads + first_head) * kv_head_size;
  for (int g = simd_id; g < chunks / 2; g += simds) {
    H x;
    thread float *lanes = reinterpret_cast<thread float *>(&x);
#pragma unroll
    for (int h = 0; h < HEADS; ++h) {
      lanes[h] = float(q_row[min(h, taken - 1) * kv_head_size +
                             g * KV_GROUP + lane]);
    }
    x *= args.scale;
    if (kv_k_bits != KV_NVFP4) {
      x = kv_hadamard(x, lane);
    }
    queries[g * KV_GROUP + lane] = x;
    query_sums[2 * g] = simd_sum(lane < KV_CHUNK ? x : H(0.f));
    query_sums[2 * g + 1] = simd_sum(lane < KV_CHUNK ? H(0.f) : x);
  }
  H slopes = H(0.f);
  if (use_alibi) {
    thread float *lanes = reinterpret_cast<thread float *>(&slopes);
#pragma unroll
    for (int h = 0; h < HEADS; ++h) {
      lanes[h] = alibi_slopes[first_head + min(h, taken - 1)];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  H largest = H(-FLT_MAX);
  const int threads = simds * KV_GROUP;
  for (int i = thread_id; i < tokens; i += threads) {
    const int t = start + i;
    const device uchar *row =
        k_cache + kv_row_at(table[t / kv_block_size], args.kv_heads, kv_head,
                            t % kv_block_size, kv_k_bits);
    H score = H(0.f);
#pragma unroll
    for (int c = 0; c < chunks; ++c) {
      float4 codes[4];
      kv_codes(row, c, kv_k_bits, codes);
      H sum = kv_offset(kv_k_bits) * query_sums[c];
#pragma unroll
      for (int j = 0; j < KV_CHUNK; ++j) {
        sum = fma(H(codes[j / 4][j % 4]), queries[c * KV_CHUNK + j], sum);
      }
      score = fma(H(kv_step(row, c, kv_k_bits)), sum, score);
    }
    if (use_softcap) {
      score = args.softcap *
              tanh(clamp(score / args.softcap, H(-KV_TANH_LIMIT),
                         H(KV_TANH_LIMIT)));
    }
    if (use_alibi) {
      score += slopes * float(t - context + 1);
    }
    weights[i] = score;
    largest = max(largest, score);
  }
  reduced[simd_id] = simd_max(largest);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 0; s < simds; ++s) {
    largest = max(largest, reduced[s]);
  }

  H sum = H(0.f);
  for (int i = thread_id; i < tokens; i += threads) {
    const H weight = exp(weights[i] - largest);
    weights[i] = weight;
    sum += weight;
  }
  reduced[KV_MAX_SIMDGROUPS + simd_id] = simd_sum(sum);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (thread_id == 0) {
    for (uint s = 1; s < simds; ++s) {
      reduced[KV_MAX_SIMDGROUPS] += reduced[KV_MAX_SIMDGROUPS + s];
    }
    const H total = reduced[KV_MAX_SIMDGROUPS];
    const thread float *maxima = reinterpret_cast<const thread float *>(&largest);
    const thread float *sums = reinterpret_cast<const thread float *>(&total);
    for (int h = 0; h < taken; ++h) {
      stats[(long(at.y) * args.heads + first_head + h) * args.partitions +
            at.z] = float2(maxima[h], sums[h]);
    }
  }

  // a simdgroup sums whole chunks of the value rows, a token a lane
  device float *out =
      partials +
      ((long(at.y) * args.heads + first_head) * args.partitions + at.z) *
          kv_head_size;
  for (int c = simd_id; c < chunks; c += simds) {
    H sums[KV_CHUNK];
#pragma unroll
    for (int j = 0; j < KV_CHUNK; ++j) {
      sums[j] = H(0.f);
    }
    H steps = H(0.f);
    for (int i = lane; i < tokens; i += KV_GROUP) {
      const int t = start + i;
      const device uchar *row =
          v_cache + kv_row_at(table[t / kv_block_size], args.kv_heads, kv_head,
                              t % kv_block_size, kv_v_bits);
      float4 codes[4];
      kv_codes(row, c, kv_v_bits, codes);
      const H step = weights[i] * kv_step(row, c, kv_v_bits);
      steps += step;
#pragma unroll
      for (int j = 0; j < KV_CHUNK; ++j) {
        sums[j] = fma(H(codes[j / 4][j % 4]), step, sums[j]);
      }
    }
#pragma unroll
    for (int j = 0; j < KV_CHUNK; ++j) {
      sums[j] = simd_sum(sums[j] + steps * kv_offset(kv_v_bits));
    }
    if (lane == 0) {
      for (int h = 0; h < taken; ++h) {
        device float *dst =
            out + long(h) * args.partitions * kv_head_size + c * KV_CHUNK;
#pragma unroll
        for (int j = 0; j < KV_CHUNK; ++j) {
          dst[j] = reinterpret_cast<const thread float *>(&sums[j])[h];
        }
      }
    }
  }
}

template <typename T>
[[kernel]] void kv_quant_attention_reduce(
    const device float *partials [[buffer(0)]],
    const device float2 *stats [[buffer(1)]],
    device T *out [[buffer(2)]], // [seqs, heads, head_size]
    const device uint *context_lens [[buffer(3)]],
    constant KvAttentionArgs &args [[buffer(4)]],
    const device float *sinks
    [[buffer(5), function_constant(use_sinks)]], // [heads]
    uint3 at [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  KV_SAFE_FP
  const int partitions = min(
      args.partitions, int((context_lens[at.y] + KV_PARTITION - 1) / KV_PARTITION));
  const long head = long(at.y) * args.heads + at.x;
  const device float2 *stat = stats + head * args.partitions;
  float largest = use_sinks ? sinks[at.x] : -FLT_MAX;
  for (int p = 0; p < partitions; ++p) {
    largest = max(largest, stat[p].x);
  }
  float total = use_sinks ? exp(sinks[at.x] - largest) : 0.f;
  for (int p = 0; p < partitions; ++p) {
    total += stat[p].y * exp(stat[p].x - largest);
  }
  const device float *partial =
      partials + head * args.partitions * kv_head_size;
  for (int g = simd_id; g < kv_head_size / KV_GROUP; g += simds) {
    const int d = g * KV_GROUP + lane;
    float x = 0.f;
    for (int p = 0; p < partitions; ++p) {
      x += partial[p * kv_head_size + d] * exp(stat[p].x - largest);
    }
    x /= total + KV_SOFTMAX_EPS;
    if (kv_v_bits != KV_NVFP4) {
      x = kv_hadamard(x, lane);
    }
    out[head * kv_head_size + d] = T(x);
  }
}

#define instantiate_kv_quant_attention(type, heads_type, heads)                \
  template [[host_name("kv_quant_attention_" #type "_h" #heads)]] [[kernel]]   \
  decltype(kv_quant_attention<type, heads_type, heads>)                        \
      kv_quant_attention<type, heads_type, heads>;

#define instantiate_kv_quant(type)                                             \
  template [[host_name("kv_quant_write_" #type)]] [[kernel]] decltype(         \
      kv_quant_write<type>) kv_quant_write<type>;                              \
  template [[host_name("kv_quant_gather_" #type)]] [[kernel]] decltype(        \
      kv_quant_gather<type>) kv_quant_gather<type>;                            \
  template [[host_name("kv_quant_attention_reduce_" #type)]] [[kernel]]        \
  decltype(kv_quant_attention_reduce<type>) kv_quant_attention_reduce<type>;   \
  instantiate_kv_quant_attention(type, float, 1);                              \
  instantiate_kv_quant_attention(type, float2, 2);                             \
  instantiate_kv_quant_attention(type, float3, 3);                             \
  instantiate_kv_quant_attention(type, float4, 4);

instantiate_kv_quant(float);
instantiate_kv_quant(bfloat16_t);
instantiate_kv_quant(half);

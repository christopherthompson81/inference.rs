#include "kv_rows.metal"

#define KV_PARTITION 512
#define KV_MAX_SIMDGROUPS 8
#define KV_MAX_HEAD_SIZE 512
// tanh is 1 in f32 from here on, and overflows further out
#define KV_TANH_LIMIT 10.f
#define KV_SOFTMAX_EPS 1e-6f
// vLLM's key layout holds this many bytes of a row, then of the block's next
#define KV_VECTOR_BYTES 16
// the most values of a dimension a lane reads at a time
#define KV_MAX_RUN 8

struct PagedAttentionArgs {
  int kv_heads;
  int heads;
  int table_stride;
  int partitions;
  float scale;
  float softcap;
};

constant bool one_partition = !use_partitioning;

inline bool kv_rotated(int format) {
  return format != KV_NVFP4 && format < KV_E4M3;
}

inline bool kv_is_float(int format) { return format >= KV_E4M3; }

inline int kv_value_bytes(int format) {
  return format == KV_F32 ? 4 : format == KV_E4M3 ? 1 : 2;
}

// codes 1 to 0x7e are a half's exponent and mantissa at 2^-8 of their value
inline float4 kv_e4m3_values(uint4 codes) {
  const float4 x = float4(as_type<half4>(ushort4(((codes & 0x7f) << 7) |
                                                 ((codes & 0x80) << 8)))) *
                   256.f;
  return select(x, float4(NAN), (codes & 0x7f) == 0x7f);
}

// 16 bytes of values
inline void kv_values(uint4 words, int format, thread float4 (&values)[4]) {
  if (format == KV_F32) {
    values[0] = as_type<float4>(words);
  } else if (format == KV_BF16) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint2 w = i == 0 ? words.xy : words.zw;
      values[i] = as_type<float4>(
          uint4(w.x << 16, w.x & 0xffff0000u, w.y << 16, w.y & 0xffff0000u));
    }
  } else if (format == KV_F16) {
    values[0] = float4(as_type<half4>(words.xy));
    values[1] = float4(as_type<half4>(words.zw));
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      values[i] = kv_e4m3_values(uint4(as_type<uchar4>(words[i])));
    }
  }
}

// Four values a head, and a sum of products with them: vectors over the heads,
// or for one head over the four.
template <typename H> struct KvFour {
  H at[4];
  static KvFour load(const threadgroup H *from) {
    KvFour four;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      four.at[i] = from[i];
    }
    return four;
  }
};

template <typename H> struct KvSum {
  H sum = H(0.f);
  void add(float4 x, KvFour<H> y) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sum = fma(H(x[i]), y.at[i], sum);
    }
  }
  H total() const { return sum; }
};

template <> struct KvFour<float> {
  float4 at;
  static KvFour load(const threadgroup float *from) {
    return {*reinterpret_cast<const threadgroup float4 *>(from)};
  }
};

template <> struct KvSum<float> {
  float4 sum = float4(0.f);
  void add(float4 x, KvFour<float> y) { sum = fma(x, y.at, sum); }
  float total() const { return (sum.x + sum.y) + (sum.z + sum.w); }
};

// A row's products with the queries, from vLLM's key layout.
template <typename H, int HEADS>
inline H kv_float_score(const device uchar *key, const threadgroup H *queries) {
  KV_SAFE_FP
  const int fours = KV_VECTOR_BYTES / kv_value_bytes(kv_k_format) / 4;
  const int vectors = 4 / fours;
  H score = H(0.f);
  KvSum<H> sum;
#pragma unroll
  for (int c = 0; c < kv_head_size / KV_CHUNK; ++c) {
#pragma unroll
    for (int v = 0; v < vectors; ++v) {
      float4 values[4];
      kv_values(*reinterpret_cast<const device uint4 *>(
                    key + (c * vectors + v) * kv_block_size * KV_VECTOR_BYTES),
                kv_k_format, values);
#pragma unroll
      for (int j = 0; j < fours; ++j) {
        sum.add(values[j],
                KvFour<H>::load(queries + c * KV_CHUNK + (v * fours + j) * 4));
      }
    }
    // chunks summed apart, against rounding; one head's lanes already are
    if (HEADS > 1) {
      score += sum.total();
      sum = KvSum<H>();
    }
  }
  return HEADS > 1 ? score : sum.total();
}

template <typename H>
inline H kv_quant_score(const device uchar *row, const threadgroup H *queries,
                        const threadgroup H *query_sums) {
  KV_SAFE_FP
  H score = H(0.f);
#pragma unroll
  for (int c = 0; c < kv_head_size / KV_CHUNK; ++c) {
    float4 codes[4];
    kv_codes(row, c, kv_k_format, codes);
    H sum = kv_offset(kv_k_format) * query_sums[c];
#pragma unroll
    for (int j = 0; j < KV_CHUNK; ++j) {
      sum = fma(H(codes[j / 4][j % 4]), queries[c * KV_CHUNK + j], sum);
    }
    score = fma(H(kv_step(row, c, kv_k_format)), sum, score);
  }
  return score;
}

// One partition of one kv head's rows for up to HEADS of its query heads at
// once, so a row is read once for all of them: `H` holds a value a head. A
// context of one partition is finished here, others in the reduction.
template <typename T, typename H, int HEADS>
[[kernel]] void paged_attention(
    device float *partials
    [[buffer(0),
      function_constant(
          use_partitioning)]], // [seqs, heads, partitions, head_size]
    device float2 *stats
    [[buffer(1), function_constant(
                     use_partitioning)]], // [seqs, heads, partitions]: max, sum
    device T *out
    [[buffer(2), function_constant(one_partition)]], // [seqs, heads, head_size]
    const device T *q [[buffer(3)]],                 // [seqs, heads, head_size]
    const device uchar *k_cache [[buffer(4)]],
    const device uchar *v_cache [[buffer(5)]],
    const device uint *block_tables [[buffer(6)]], // [seqs, table_stride]
    const device uint *context_lens [[buffer(7)]], // [seqs]
    constant PagedAttentionArgs &args [[buffer(8)]],
    const device float *k_scale
    [[buffer(9), function_constant(use_fp8_scales)]],
    const device float *v_scale
    [[buffer(10), function_constant(use_fp8_scales)]],
    const device float *alibi_slopes
    [[buffer(11), function_constant(use_alibi)]], // [heads]
    const device float *sinks
    [[buffer(12), function_constant(use_sinks)]], // [heads]
    threadgroup H *queries [[threadgroup(0)]],    // [head_size]
    uint3 at [[threadgroup_position_in_grid]],
    uint thread_id [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simds [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  KV_SAFE_FP
  const int context = context_lens[at.y];
  const int start = at.z * KV_PARTITION;
  if (use_partitioning && start >= context) {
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
  const int threads = simds * KV_GROUP;
  const device uint *table = block_tables + at.y * args.table_stride;

  threadgroup H query_sums[KV_MAX_HEAD_SIZE / KV_CHUNK];
  threadgroup H weights[KV_PARTITION];
  threadgroup H reduced[2 * KV_MAX_SIMDGROUPS];

  const device T *q_row =
      q + (long(at.y) * args.heads + first_head) * kv_head_size;
  const float q_scale = use_fp8_scales ? args.scale * *k_scale : args.scale;
  for (int d = thread_id; d < kv_head_size; d += threads) {
    H x;
    thread float *lanes = reinterpret_cast<thread float *>(&x);
#pragma unroll
    for (int h = 0; h < HEADS; ++h) {
      lanes[h] = float(q_row[min(h, taken - 1) * kv_head_size + d]);
    }
    x *= q_scale;
    if (kv_rotated(kv_k_format)) {
      x = kv_hadamard(x, lane);
    }
    queries[d] = x;
    if (!kv_is_float(kv_k_format)) {
      const int g = d / KV_GROUP;
      query_sums[2 * g] = simd_sum(lane < KV_CHUNK ? x : H(0.f));
      query_sums[2 * g + 1] = simd_sum(lane < KV_CHUNK ? H(0.f) : x);
    }
  }
  H slopes = H(0.f);
  H sink = H(-FLT_MAX);
#pragma unroll
  for (int h = 0; h < HEADS; ++h) {
    const int head = first_head + min(h, taken - 1);
    if (use_alibi) {
      reinterpret_cast<thread float *>(&slopes)[h] = alibi_slopes[head];
    }
    if (use_sinks) {
      reinterpret_cast<thread float *>(&sink)[h] = sinks[head];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  H largest = use_partitioning ? H(-FLT_MAX) : sink;
  for (int i = thread_id; i < tokens; i += threads) {
    const int t = start + i;
    const long block = long(table[t / kv_block_size]) * args.kv_heads + kv_head;
    const int slot = t % kv_block_size;
    H score;
    if (kv_is_float(kv_k_format)) {
      score =
          kv_float_score<H, HEADS>(k_cache +
                                       block * kv_block_size * kv_head_size *
                                           kv_value_bytes(kv_k_format) +
                                       slot * KV_VECTOR_BYTES,
                                   queries);
    } else {
      score = kv_quant_score(k_cache + (block * kv_block_size + slot) *
                                           kv_row_bytes(kv_k_format),
                             queries, query_sums);
    }
    if (use_softcap) {
      const H x = score / args.softcap;
      const H capped = tanh(clamp(x, H(-KV_TANH_LIMIT), H(KV_TANH_LIMIT)));
      // clamp hides a NaN
      score = args.softcap * select(capped, x, isnan(x));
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
  // up to the end of the last run, whose spare weights are read too
  const int padded = (tokens + KV_MAX_RUN - 1) / KV_MAX_RUN * KV_MAX_RUN;
  for (int i = thread_id; i < padded; i += threads) {
    const H weight = i < tokens ? exp(weights[i] - largest) : H(0.f);
    weights[i] = weight;
    sum += weight;
  }
  reduced[KV_MAX_SIMDGROUPS + simd_id] = simd_sum(sum);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  H total = use_sinks && !use_partitioning ? exp(sink - largest) : H(0.f);
  for (uint s = 0; s < simds; ++s) {
    total += reduced[KV_MAX_SIMDGROUPS + s];
  }

  // the outputs take the queries' place, in parts that sum to them
  int parts = 1;
  if (kv_is_float(kv_v_format)) {
    // A dimension's values lie together, so a lane sums runs of them. Each
    // simdgroup takes a span of dimensions, and any left over share its tokens.
    const bool wide = HEADS == 1 && kv_head_size % (2 * KV_CHUNK) == 0;
    const int span = wide ? 2 * KV_CHUNK : KV_CHUNK;
    const int bytes = kv_value_bytes(kv_v_format);
    const int run = min(KV_MAX_RUN, KV_VECTOR_BYTES / bytes);
    const int runs = KV_GROUP / run;
    const int spans = kv_head_size / span;
    const int part = int(simd_id) / spans;
    parts = max(1, int(simds) / spans);
    for (int s = simd_id % spans; s < spans && part < parts; s += simds) {
      const int d = s * span + lane / runs;
      KvSum<H> sums[2 * KV_CHUNK / 4];
      for (int i = part * KV_GROUP + lane % runs * run; i < tokens;
           i += parts * KV_GROUP) {
        const int t = start + i;
        const long block =
            long(table[t / kv_block_size]) * args.kv_heads + kv_head;
        const device uchar *value =
            v_cache +
            ((block * kv_head_size + d) * kv_block_size + t % kv_block_size) *
                bytes;
        KvFour<H> four_weights[KV_MAX_RUN / 4];
#pragma unroll
        for (int j = 0; j < run / 4; ++j) {
          four_weights[j] = KvFour<H>::load(weights + i + 4 * j);
        }
#pragma unroll
        for (int r = 0; r < span / run; ++r) {
          const device uchar *from = value + r * run * kv_block_size * bytes;
          float4 values[4];
          kv_values(
              bytes == 1
                  ? uint4(*reinterpret_cast<const device uint2 *>(from), 0, 0)
                  : *reinterpret_cast<const device uint4 *>(from),
              kv_v_format, values);
#pragma unroll
          for (int j = 0; j < run / 4; ++j) {
            // slots past the context may hold anything
            const bool4 held = int4(0, 1, 2, 3) + i + 4 * j < tokens;
            sums[r].add(select(float4(0.f), values[j], held), four_weights[j]);
          }
        }
      }
#pragma unroll
      for (int r = 0; r < span / run; ++r) {
        H sum = sums[r].total();
#pragma unroll
        for (int s = 1; s < runs; s <<= 1) {
          sum += simd_shuffle_xor(sum, ushort(s));
        }
        if (lane % runs == 0) {
          queries[part * kv_head_size + d + r * run] = sum;
        }
      }
    }
  } else {
    // a token a lane
    for (int c = simd_id; c < chunks; c += simds) {
      H sums[KV_CHUNK];
#pragma unroll
      for (int j = 0; j < KV_CHUNK; ++j) {
        sums[j] = H(0.f);
      }
      H steps = H(0.f);
      for (int i = lane; i < tokens; i += KV_GROUP) {
        const int t = start + i;
        const long block =
            long(table[t / kv_block_size]) * args.kv_heads + kv_head;
        const device uchar *row =
            v_cache + (block * kv_block_size + t % kv_block_size) *
                          kv_row_bytes(kv_v_format);
        float4 codes[4];
        kv_codes(row, c, kv_v_format, codes);
        const H step = weights[i] * kv_step(row, c, kv_v_format);
        steps += step;
#pragma unroll
        for (int j = 0; j < KV_CHUNK; ++j) {
          sums[j] = fma(H(codes[j / 4][j % 4]), step, sums[j]);
        }
      }
#pragma unroll
      for (int j = 0; j < KV_CHUNK; ++j) {
        const H x = simd_sum(sums[j] + steps * kv_offset(kv_v_format));
        if (lane == 0) {
          queries[c * KV_CHUNK + j] = x;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const long row = long(at.y) * args.heads + first_head;
  const float out_scale = use_fp8_scales ? *v_scale : 1.f;
  for (int d = thread_id; d < kv_head_size; d += threads) {
    H x = queries[d];
    for (int p = 1; p < parts; ++p) {
      x += queries[p * kv_head_size + d];
    }
    x *= out_scale;
    if (!use_partitioning) {
      x /= total + KV_SOFTMAX_EPS;
      if (kv_rotated(kv_v_format)) {
        x = kv_hadamard(x, lane);
      }
    }
    const thread float *lanes = reinterpret_cast<const thread float *>(&x);
#pragma unroll
    for (int h = 0; h < HEADS; ++h) {
      if (h >= taken) {
        break;
      }
      if (use_partitioning) {
        partials[((row + h) * args.partitions + at.z) * kv_head_size + d] =
            lanes[h];
      } else {
        out[(row + h) * kv_head_size + d] = T(lanes[h]);
      }
    }
  }
  if (use_partitioning && thread_id == 0) {
    const thread float *maxima =
        reinterpret_cast<const thread float *>(&largest);
    const thread float *sums = reinterpret_cast<const thread float *>(&total);
    for (int h = 0; h < taken; ++h) {
      stats[(row + h) * args.partitions + at.z] = float2(maxima[h], sums[h]);
    }
  }
}

template <typename T>
[[kernel]] void
paged_attention_reduce(const device float *partials [[buffer(0)]],
                       const device float2 *stats [[buffer(1)]],
                       device T *out [[buffer(2)]], // [seqs, heads, head_size]
                       const device uint *context_lens [[buffer(3)]],
                       constant PagedAttentionArgs &args [[buffer(4)]],
                       const device float *sinks
                       [[buffer(5), function_constant(use_sinks)]], // [heads]
                       uint3 at [[threadgroup_position_in_grid]],
                       uint thread_id [[thread_index_in_threadgroup]],
                       uint3 threads [[threads_per_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  KV_SAFE_FP
  const int partitions =
      min(args.partitions,
          int((context_lens[at.y] + KV_PARTITION - 1) / KV_PARTITION));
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
  for (int d = thread_id; d < kv_head_size; d += threads.x) {
    float x = 0.f;
    for (int p = 0; p < partitions; ++p) {
      x += partial[p * kv_head_size + d] * exp(stat[p].x - largest);
    }
    x /= total + KV_SOFTMAX_EPS;
    if (kv_rotated(kv_v_format)) {
      x = kv_hadamard(x, lane);
    }
    out[head * kv_head_size + d] = T(x);
  }
}

#define instantiate_paged_attention_heads(type, heads_type, heads)             \
  template [[host_name("paged_attention_" #type "_h" #heads)]] [[kernel]]      \
  decltype(paged_attention<type, heads_type, heads>)                           \
      paged_attention<type, heads_type, heads>;

#define instantiate_paged_attention(type)                                      \
  template [[host_name(                                                        \
      "paged_attention_"                                                       \
      "reduce_" #type)]] [[kernel]] decltype(paged_attention_reduce<type>)     \
      paged_attention_reduce<type>;                                            \
  instantiate_paged_attention_heads(type, float, 1);                           \
  instantiate_paged_attention_heads(type, float2, 2);                          \
  instantiate_paged_attention_heads(type, float3, 3);                          \
  instantiate_paged_attention_heads(type, float4, 4);

instantiate_paged_attention(float);
instantiate_paged_attention(bfloat16_t);
instantiate_paged_attention(half);

// Products of a stack's experts read from their GGUF blocks, routes grouped by expert; after llama.cpp ggml-metal's
// kernel_mul_mm_id_map0 and kernel_mul_mm_id and its dequantize_q* decoders (MIT).
#include <metal_stdlib>
#include "utils.metal"

using namespace metal;

// Routes a tile takes (TILE_ROUTES in gguf_experts.rs), weight rows a threadgroup covers and columns a step reads
#define GE_ROUTES 32
#define GE_ROWS 64
#define GE_COLS 32
#define GE_TILE_WORDS 3

// `at(block, il, w)` decodes the 16 values from 16 * il of a block of `PARTS` such runs
struct ge_q4_0 {
  half d;
  uchar qs[16];
  enum { PARTS = 2 };
  static void at(device const ge_q4_0 &b, ushort il, thread half *w) {
    const float d = b.d;
    for (ushort i = 0; i < 16; ++i) w[i] = half(d * (float((b.qs[i] >> (4 * il)) & 15) - 8.f));
  }
};

struct ge_q4_1 {
  half d, m;
  uchar qs[16];
  enum { PARTS = 2 };
  static void at(device const ge_q4_1 &b, ushort il, thread half *w) {
    const float d = b.d, m = b.m;
    for (ushort i = 0; i < 16; ++i) w[i] = half(d * float((b.qs[i] >> (4 * il)) & 15) + m);
  }
};

struct ge_q5_0 {
  half d;
  uchar qh[4];
  uchar qs[16];
  enum { PARTS = 2 };
  static void at(device const ge_q5_0 &b, ushort il, thread half *w) {
    const float d = b.d;
    const ushort high = ushort(b.qh[2 * il]) | (ushort(b.qh[2 * il + 1]) << 8);
    for (ushort i = 0; i < 16; ++i) {
      const ushort q = ((b.qs[i] >> (4 * il)) & 15) | (((high >> i) & 1) << 4);
      w[i] = half(d * (float(q) - 16.f));
    }
  }
};

struct ge_q5_1 {
  half d, m;
  uchar qh[4];
  uchar qs[16];
  enum { PARTS = 2 };
  static void at(device const ge_q5_1 &b, ushort il, thread half *w) {
    const float d = b.d, m = b.m;
    const ushort high = ushort(b.qh[2 * il]) | (ushort(b.qh[2 * il + 1]) << 8);
    for (ushort i = 0; i < 16; ++i) {
      const ushort q = ((b.qs[i] >> (4 * il)) & 15) | (((high >> i) & 1) << 4);
      w[i] = half(d * float(q) + m);
    }
  }
};

struct ge_q8_0 {
  half d;
  char qs[32];
  enum { PARTS = 2 };
  static void at(device const ge_q8_0 &b, ushort il, thread half *w) {
    const float d = b.d;
    for (ushort i = 0; i < 16; ++i) w[i] = half(d * float(b.qs[16 * il + i]));
  }
};

struct ge_q2_k {
  uchar scales[16];
  uchar qs[64];
  half d, dmin;
  enum { PARTS = 16 };
  static void at(device const ge_q2_k &b, ushort il, thread half *w) {
    device const uchar *q = b.qs + 32 * (il / 8) + 16 * (il & 1);
    const ushort shift = 2 * ((il / 2) & 3);
    const float dl = float(b.d) * float(b.scales[il] & 15);
    const float ml = float(b.dmin) * float(b.scales[il] >> 4);
    for (ushort i = 0; i < 16; ++i) w[i] = half(dl * float((q[i] >> shift) & 3) - ml);
  }
};

struct ge_q3_k {
  uchar hmask[32];
  uchar qs[64];
  uchar scales[12];
  half d;
  enum { PARTS = 16 };
  static void at(device const ge_q3_k &b, ushort il, thread half *w) {
    device const uchar *q = b.qs + 32 * (il / 8) + 16 * (il & 1);
    device const uchar *h = b.hmask + 16 * (il & 1);
    const ushort shift = 2 * ((il / 2) & 3), bit = il / 2;
    const ushort low = (b.scales[il % 8] >> (4 * (il / 8))) & 15;
    const ushort high = (b.scales[8 + il % 4] >> (2 * (il / 4))) & 3;
    const float dl = float(b.d) * (float(low | (high << 4)) - 32.f);
    for (ushort i = 0; i < 16; ++i) {
      const ushort v = ((q[i] >> shift) & 3) | (((h[i] >> bit) & 1) << 2);
      w[i] = half(dl * (float(v) - 4.f));
    }
  }
};

// The 6-bit scale and min of sub-block `j` of Q4_K and Q5_K
static inline float2 ge_scale_min(device const uchar *q, ushort j) {
  if (j < 4) return float2(q[j] & 63, q[j + 4] & 63);
  return float2((q[j + 4] & 15) | ((q[j - 4] & 0xc0) >> 2), (q[j + 4] >> 4) | ((q[j] & 0xc0) >> 2));
}

struct ge_q4_k {
  half d, dmin;
  uchar scales[12];
  uchar qs[128];
  enum { PARTS = 16 };
  static void at(device const ge_q4_k &b, ushort il, thread half *w) {
    device const uchar *q = b.qs + 32 * (il / 4) + 16 * (il & 1);
    const float2 s = ge_scale_min(b.scales, il / 2) * float2(b.d, b.dmin);
    const ushort shift = 4 * ((il / 2) & 1);
    for (ushort i = 0; i < 16; ++i) w[i] = half(s.x * float((q[i] >> shift) & 15) - s.y);
  }
};

struct ge_q5_k {
  half d, dmin;
  uchar scales[12];
  uchar qh[32];
  uchar qs[128];
  enum { PARTS = 16 };
  static void at(device const ge_q5_k &b, ushort il, thread half *w) {
    device const uchar *q = b.qs + 32 * (il / 4) + 16 * (il & 1);
    device const uchar *h = b.qh + 16 * (il & 1);
    const float2 s = ge_scale_min(b.scales, il / 2) * float2(b.d, b.dmin);
    const ushort shift = 4 * ((il / 2) & 1), bit = il / 2;
    for (ushort i = 0; i < 16; ++i) {
      const ushort v = ((q[i] >> shift) & 15) | (((h[i] >> bit) & 1) << 4);
      w[i] = half(s.x * float(v) - s.y);
    }
  }
};

struct ge_q6_k {
  uchar ql[128];
  uchar qh[64];
  char scales[16];
  half d;
  enum { PARTS = 16 };
  static void at(device const ge_q6_k &b, ushort il, thread half *w) {
    device const uchar *l = b.ql + 64 * (il / 8) + 32 * ((il / 2) & 1) + 16 * (il & 1);
    device const uchar *h = b.qh + 32 * (il / 8) + 16 * (il & 1);
    const ushort low = 4 * ((il / 4) & 1), high = 2 * ((il / 2) & 3);
    const float dl = float(b.d) * float(b.scales[il]);
    for (ushort i = 0; i < 16; ++i) {
      const ushort v = ((l[i] >> low) & 15) | (((h[i] >> high) & 3) << 4);
      w[i] = half(dl * (float(v) - 32.f));
    }
  }
};

// The routes sorted by expert, and tiles of up to GE_ROUTES of one expert's: `tiles` holds their count, then
// (expert, first sorted route, routes) for each. One threadgroup, a thread per expert.
kernel void gguf_experts_tiles(device const uint *ids [[buffer(0)]], device uint *routes [[buffer(1)]],
                               device uint *tiles [[buffer(2)]], constant uint &nroutes [[buffer(3)]],
                               constant uint &nexperts [[buffer(4)]], threadgroup uint *first [[threadgroup(0)]],
                               uint expert [[thread_index_in_threadgroup]]) {
  uint count = 0;
  for (uint r = 0; r < nroutes; ++r) count += ids[r] == expert;
  first[expert] = count;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (expert == 0) {
    uint start = 0, tile = 0;
    for (uint e = 0; e < nexperts; ++e) {
      const uint n = first[e];
      for (uint done = 0; done < n; done += GE_ROUTES, ++tile) {
        device uint *t = tiles + 1 + GE_TILE_WORDS * tile;
        t[0] = e;
        t[1] = start + done;
        t[2] = min(n - done, uint(GE_ROUTES));
      }
      first[e] = start;
      start += n;
    }
    tiles[0] = tile;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint at = first[expert];
  for (uint r = 0; r < nroutes; ++r) {
    if (ids[r] == expert) routes[at++] = r;
  }
}

struct ExpertDims {
  uint rows;
  uint cols;
  uint row_bytes;
  uint routes_per_x;
};

// dst[route] = W[expert] x[route / routes_per_x] over a tile's routes and GE_ROWS weight rows: (tile, rows) over the grid,
// four simdgroups each taking 32 rows by 16 routes
template <typename Q>
kernel void gguf_experts_mm(device const uchar *src [[buffer(0)]], device const float *x [[buffer(1)]],
                            device float *dst [[buffer(2)]], device const uint *routes [[buffer(3)]],
                            device const uint *tiles [[buffer(4)]], constant ExpertDims &dims [[buffer(5)]],
                            threadgroup uchar *shared [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]]) {
  if (tg.x >= tiles[0]) return;
  device const uint *tile = tiles + 1 + GE_TILE_WORDS * tg.x;
  device const uint *tile_routes = routes + tile[1];
  const ushort nroutes = tile[2];
  const uint row0 = tg.y * GE_ROWS;
  const ushort nrows = min(dims.rows - row0, uint(GE_ROWS));

  threadgroup half *sw = (threadgroup half *)shared;
  threadgroup float *sx = (threadgroup float *)(shared + GE_ROWS * GE_COLS * sizeof(half));

  // two threads a weight row, four an activation row; rows past the end repeat the last
  const ushort wrow = min(ushort(tid / 2), ushort(nrows - 1)), whalf = tid % 2;
  const ushort xrow = min(ushort(tid / 4), ushort(nroutes - 1)), xpart = tid % 4;
  device const Q *w = (device const Q *)(src + (ulong(tile[0]) * dims.rows + row0 + wrow) * dims.row_bytes);
  device const float *xr = x + ulong(tile_routes[xrow] / dims.routes_per_x) * dims.cols + 8 * xpart;

  simdgroup_half8x8 mw[4];
  simdgroup_float8x8 mx[2];
  simdgroup_float8x8 acc[8];
  for (ushort i = 0; i < 8; ++i) acc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
  const bool active = sg < 2 || nroutes > GE_ROUTES / 2;

  for (uint col = 0; col < dims.cols; col += GE_COLS) {
    const uint part = col / 16 + whalf;
    half v[16];
    Q::at(w[part / Q::PARTS], part % Q::PARTS, v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 8x8 tiles in the order the products below load them, the weight's transposed
    for (ushort i = 0; i < 16; ++i) {
      sw[64 * (8 * (2 * whalf + i / 8) + tid / 16) + 8 * (i % 8) + (tid / 2) % 8] = v[i];
    }
    for (ushort i = 0; i < 8; ++i) sx[64 * (4 * xpart + tid / 32) + 8 * ((tid / 4) % 8) + i] = xr[col + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active) continue;
    threadgroup const half *lw = sw + 4 * 64 * (sg % 2);
    threadgroup const float *lx = sx + 2 * 64 * (sg / 2);
    for (ushort k = 0; k < GE_COLS / 8; ++k) {
      for (ushort i = 0; i < 4; ++i) simdgroup_load(mw[i], lw + 64 * i);
      for (ushort i = 0; i < 2; ++i) simdgroup_load(mx[i], lx + 64 * i);
      simdgroup_barrier(mem_flags::mem_none);
      for (ushort i = 0; i < 8; ++i) simdgroup_multiply_accumulate(acc[i], mx[i / 4], mw[i % 4], acc[i]);
      lw += 8 * 64;
      lx += 4 * 64;
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float *out = (threadgroup float *)shared;
  if (active) {
    threadgroup float *mine = out + 32 * (sg % 2) + 16 * GE_ROWS * (sg / 2);
    for (ushort i = 0; i < 8; ++i) simdgroup_store(acc[i], mine + 8 * (i % 4) + 8 * GE_ROWS * (i / 4), GE_ROWS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (ushort j = sg; j < nroutes; j += 4) {
    device float *y = dst + ulong(tile_routes[j]) * dims.rows + row0;
    for (ushort i = lane; i < nrows; i += 32) y[i] = out[GE_ROWS * j + i];
  }
}

#define instantiate_gguf_experts(name)                                                                               \
  template [[host_name("gguf_experts_mm_" #name)]] [[kernel]] void gguf_experts_mm<ge_##name>(                         \
      device const uchar *, device const float *, device float *, device const uint *, device const uint *,            \
      constant ExpertDims &, threadgroup uchar *, uint2, ushort, ushort, ushort);

instantiate_gguf_experts(q4_0);
instantiate_gguf_experts(q4_1);
instantiate_gguf_experts(q5_0);
instantiate_gguf_experts(q5_1);
instantiate_gguf_experts(q8_0);
instantiate_gguf_experts(q2_k);
instantiate_gguf_experts(q3_k);
instantiate_gguf_experts(q4_k);
instantiate_gguf_experts(q5_k);
instantiate_gguf_experts(q6_k);

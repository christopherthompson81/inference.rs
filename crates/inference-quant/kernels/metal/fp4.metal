// Products by FP4 weights read from their blocks: E2M1 values under an E4M3 scale for every 16 (NVFP4) or a power of
// two for every 32 (MXFP4), and an F32 scale a row. The tiled product follows llama.cpp ggml-metal's kernel_mul_mm and
// kernel_mul_mm_id (MIT), as gguf_experts.metal does.
#include <metal_stdlib>
#include "utils.metal"

using namespace metal;

// The tile sizes, Fp4Dims and the flags match metal_kernels/fp4.rs
#define FP4_GROUP 16
#define FP4_LANES 32
#define FP4_MV_ROWS 4
#define FP4_MM_XS 32
#define FP4_MM_ROWS 64
#define FP4_MM_COLS 32
#define FP4_MM_TILE_WORDS 3
#define FP4_HAS_SCALES 1
#define FP4_HAS_BIAS 2
#define FP4_ROUTED 4
#define FP4_E4M3_NAN 0x7f
#define FP4_E8M0_NAN 0xff
#define FP4_MX_BLOCK 32
#define FP4_MX_BLOCK_BYTES 17

struct Fp4Dims {
  uint rows;
  uint cols;
  uint xs;             // products a row: inputs, or routes
  uint xs_per_input;   // routes that share an input
  uint expert_stride;  // of the row scales
  uint row_stride;
  uint flags;
  float scale;
};

// Codes and scales become halves by their bits, leaving E2M1 2^-14 and E4M3 2^-8 of its value; the scale makes up both
constant float nv_scale_unit = 0x1p22f;

static inline half4 fp4_codes(ushort4 q) { return as_type<half4>(((q & 8) << 12) | ((q & 7) << 9)); }

// llama.cpp's block: four scales, then four groups of 8 bytes, byte j holding a group's values j and j + 8
struct nvfp4_gguf {
  typedef half tile;
  static float at(device const uchar *codes, device const uchar *, uint cols, ulong row, uint group,
                  thread half4x4 &w) {
    device const uchar *block = codes + (row * (cols / 64) + group / 4) * 36;
    device const uint *q = (device const uint *)(block + 4) + 2 * (group % 4);
    const uint q0 = q[0], q1 = q[1];
    w[0] = fp4_codes(ushort4(uint4(q0) >> uint4(0, 8, 16, 24)) & 15);
    w[1] = fp4_codes(ushort4(uint4(q1) >> uint4(0, 8, 16, 24)) & 15);
    w[2] = fp4_codes(ushort4(uint4(q0) >> uint4(4, 12, 20, 28)) & 15);
    w[3] = fp4_codes(ushort4(uint4(q1) >> uint4(4, 12, 20, 28)) & 15);
    // ggml ignores the scale's sign and reads 0x7f as zero
    const uchar bits = block[group % 4];
    return bits == FP4_E4M3_NAN ? 0.f : float(as_type<half>(ushort((bits & 0x7f) << 7))) * nv_scale_unit;
  }
};

// A checkpoint's 16 values from 16 * group of a row, adjacent ones sharing a byte
static inline void fp4_pairs(device const uchar *row, uint group, thread half4x4 &w) {
  device const uint *q = (device const uint *)row + 2 * group;
  const uint q0 = q[0], q1 = q[1];
  w[0] = fp4_codes(ushort4(uint4(q0) >> uint4(0, 4, 8, 12)) & 15);
  w[1] = fp4_codes(ushort4(uint4(q0) >> uint4(16, 20, 24, 28)) & 15);
  w[2] = fp4_codes(ushort4(uint4(q1) >> uint4(0, 4, 8, 12)) & 15);
  w[3] = fp4_codes(ushort4(uint4(q1) >> uint4(16, 20, 24, 28)) & 15);
}

// a checkpoint's tensors, the scales apart
struct nvfp4_parts {
  typedef half tile;
  static float at(device const uchar *codes, device const uchar *scales, uint cols, ulong row, uint group,
                  thread half4x4 &w) {
    fp4_pairs(codes + row * (cols / 2), group, w);
    const uchar bits = scales[row * (cols / FP4_GROUP) + group];
    const half scale = as_type<half>(ushort(((bits & 0x80) << 8) | ((bits & 0x7f) << 7)));
    return (bits & 0x7f) == FP4_E4M3_NAN ? NAN : float(scale) * nv_scale_unit;
  }
};

// 2^(e - 127), less the 2^-14 `w` has: together they span more than F32, so from 128 up `w` takes 2^15 first. Codes
// past F32's largest become the infinity they are on the CPU here, before a sum could hide it.
static inline float mxfp4_scale(uint e, thread half4x4 &w) {
  if (e < 128) return as_type<float>((e + 14) << 23);
  const float scale = as_type<float>((e - 1) << 23);
  for (ushort i = 0; i < 4; ++i) {
    w[i] *= 0x1p15h;
    const float4 value = float4(w[i]) * scale;
    w[i] = select(w[i], half4(value), (as_type<uint4>(value) & 0x7f800000) == 0x7f800000);
  }
  return scale;
}

// ggml's block: the scale, then 16 bytes, byte j holding values j and j + 16
struct mxfp4_gguf {
  typedef float tile;
  static float at(device const uchar *codes, device const uchar *, uint cols, ulong row, uint group,
                  thread half4x4 &w) {
    device const uchar *block = codes + (row * (cols / FP4_MX_BLOCK) + group / 2) * FP4_MX_BLOCK_BYTES;
    device const packed_uchar4 *q = (device const packed_uchar4 *)(block + 1);
    const ushort shift = 4 * (group % 2);
    for (ushort i = 0; i < 4; ++i) w[i] = fp4_codes((ushort4(uchar4(q[i])) >> shift) & 15);
    return mxfp4_scale(block[0], w);
  }
};

// a checkpoint's tensors, scaled as MXFP4Layer's table is: 0 for a zero byte, infinity for E8M0's NaN
struct mxfp4_parts {
  typedef float tile;
  static float at(device const uchar *codes, device const uchar *scales, uint cols, ulong row, uint group,
                  thread half4x4 &w) {
    fp4_pairs(codes + row * (cols / 2), group, w);
    const uint e = scales[row * (cols / FP4_MX_BLOCK) + group / 2];
    if (e < 128) return as_type<float>(e << 23) * 0x1p14f;
    if (e == FP4_E8M0_NAN) {
      // by their bits, as fast math drops a product with infinity
      for (ushort i = 0; i < 4; ++i) {
        const ushort4 q = as_type<ushort4>(w[i]);
        w[i] = as_type<half4>((q & 0x8000) | select(ushort4(0x7c00), ushort4(0x7e00), (q & 0x7fff) == 0));
      }
      return 1.f;
    }
    return mxfp4_scale(e, w);
  }
};

// A row's sum as its output: scaled and biased in f32, then rounded to T once
template <typename T>
static inline T fp4_output(float sum, uint expert, uint row, constant Fp4Dims &dims, device const float *row_scales,
                          device const float *bias) {
  float y = sum * dims.scale;
  if (dims.flags & FP4_HAS_SCALES) y *= row_scales[ulong(expert) * dims.expert_stride + row * dims.row_stride];
  if (dims.flags & FP4_HAS_BIAS) y += bias[ulong(expert) * dims.rows + row];
  return T(y);
}

// dst[j] = W[ids[j]] x[j / xs_per_input], a simdgroup to FP4_MV_ROWS rows and XS inputs: (rows, inputs) over the grid.
// Routes take XS = 1, as each may name another expert.
template <typename Q, typename T, ushort XS>
kernel void fp4_mv(device const uchar *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                   device const T *x [[buffer(2)]], device T *dst [[buffer(3)]],
                   device const float *row_scales [[buffer(4)]], device const float *bias [[buffer(5)]],
                   constant Fp4Dims &dims [[buffer(6)]], device const uint *ids [[buffer(7)]],
                   uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort sgs [[simdgroups_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  const uint row0 = (tg.x * sgs + sg) * FP4_MV_ROWS;
  if (row0 >= dims.rows) return;
  const ushort nrows = min(dims.rows - row0, uint(FP4_MV_ROWS));
  const uint expert = dims.flags & FP4_ROUTED ? ids[tg.y] : 0;
  const uint first = XS * tg.y;
  const ushort nxs = min(dims.xs - first, uint(XS));
  const ulong row = ulong(expert) * dims.rows + row0;

  // inputs past the end repeat the last
  device const T *xs[XS];
  float4 acc[XS];
  for (ushort j = 0; j < XS; ++j) {
    xs[j] = x + ulong((first + min(j, ushort(nxs - 1))) / dims.xs_per_input) * dims.cols;
    acc[j] = 0.f;
  }
  for (uint group = lane; group < dims.cols / FP4_GROUP; group += FP4_LANES) {
    float4x4 v[XS];
#pragma unroll
    for (ushort j = 0; j < XS; ++j) {
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        device const T *at = xs[j] + FP4_GROUP * group + 4 * i;
        v[j][i] = float4(at[0], at[1], at[2], at[3]);
      }
    }
#pragma unroll
    for (ushort r = 0; r < FP4_MV_ROWS; ++r) {
      if (r >= nrows) break;
      half4x4 w;
      const float scale = Q::at(codes, scales, dims.cols, row + r, group, w);
#pragma unroll
      for (ushort j = 0; j < XS; ++j) {
        // four `dot`s, or a loop of these, take twice as long
        const float4 p = v[j][0] * float4(w[0]) + v[j][1] * float4(w[1]) + v[j][2] * float4(w[2]) +
                         v[j][3] * float4(w[3]);
        acc[j][r] += scale * (p.x + p.y + p.z + p.w);
      }
    }
  }
  for (ushort j = 0; j < nxs; ++j) {
    const float4 sums = simd_sum(acc[j]);
    if (lane < nrows) {
      dst[ulong(first + j) * dims.rows + row0 + lane] =
          fp4_output<T>(sums[lane], expert, row0 + lane, dims, row_scales, bias);
    }
  }
}

// As fp4_mv, up to FP4_MM_XS products sharing a decoded weight: (tile, rows) over the grid, four simdgroups each taking
// 32 rows by 16 products. A tile is that many inputs in order, or gguf_experts_tiles' routes to one expert. A decoded
// weight is exact in Q::tile: NVFP4's have at most 6 significant bits between 2^-10 and 2688, so half holds them.
template <typename Q, typename T>
kernel void fp4_mm(device const uchar *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]],
                   device const T *x [[buffer(2)]], device T *dst [[buffer(3)]],
                   device const float *row_scales [[buffer(4)]], device const float *bias [[buffer(5)]],
                   constant Fp4Dims &dims [[buffer(6)]], device const uint *routes [[buffer(7)]],
                   device const uint *tiles [[buffer(8)]], threadgroup uchar *shared [[threadgroup(0)]],
                   uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                   ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  const bool routed = dims.flags & FP4_ROUTED;
  if (routed && tg.x >= tiles[0]) return;
  uint expert = 0, first = FP4_MM_XS * tg.x;
  ushort nxs = min(dims.xs - min(first, dims.xs), uint(FP4_MM_XS));
  if (routed) {
    device const uint *tile = tiles + 1 + FP4_MM_TILE_WORDS * tg.x;
    expert = tile[0];
    first = tile[1];
    nxs = tile[2];
  }
  const uint row0 = tg.y * FP4_MM_ROWS;
  const ushort nrows = min(dims.rows - row0, uint(FP4_MM_ROWS));

  typedef typename Q::tile W;
  threadgroup W *sw = (threadgroup W *)shared;
  threadgroup float *sx = (threadgroup float *)(shared + FP4_MM_ROWS * FP4_MM_COLS * sizeof(W));

  // two threads a weight row, four an input; rows past the end repeat the last
  const ushort wrow = min(ushort(tid / 2), ushort(nrows - 1)), whalf = tid % 2;
  const ushort xrow = min(ushort(tid / 4), ushort(nxs - 1)), xpart = tid % 4;
  const ulong row = ulong(expert) * dims.rows + row0 + wrow;
  const uint product = routed ? routes[first + xrow] : first + xrow;
  device const T *xr = x + ulong(product / dims.xs_per_input) * dims.cols + 8 * xpart;

  simdgroup_matrix<W, 8, 8> mw[4];
  simdgroup_float8x8 mx[2];
  simdgroup_float8x8 acc[8];
  for (ushort i = 0; i < 8; ++i) acc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
  const bool active = sg < 2 || nxs > FP4_MM_XS / 2;

  for (uint col = 0; col < dims.cols; col += FP4_MM_COLS) {
    // a width of an odd count of groups ends half way through a step
    const bool whole = col + FP4_MM_COLS <= dims.cols;
    half4x4 w(0.h);
    float scale = 0.f;
    if (whole || whalf == 0) scale = Q::at(codes, scales, dims.cols, row, col / FP4_GROUP + whalf, w);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 8x8 tiles in the order the products below load them, the weight's transposed
    for (ushort i = 0; i < 16; ++i) {
      sw[64 * (8 * (2 * whalf + i / 8) + tid / 16) + 8 * (i % 8) + (tid / 2) % 8] = W(float(w[i / 4][i % 4]) * scale);
    }
    const bool has_x = whole || xpart < 2;
    for (ushort i = 0; i < 8; ++i) {
      sx[64 * (4 * xpart + tid / 32) + 8 * ((tid / 4) % 8) + i] = has_x ? float(xr[col + i]) : 0.f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active) continue;
    threadgroup const W *lw = sw + 4 * 64 * (sg % 2);
    threadgroup const float *lx = sx + 2 * 64 * (sg / 2);
    for (ushort k = 0; k < FP4_MM_COLS / 8; ++k) {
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
    threadgroup float *mine = out + 32 * (sg % 2) + 16 * FP4_MM_ROWS * (sg / 2);
    for (ushort i = 0; i < 8; ++i) simdgroup_store(acc[i], mine + 8 * (i % 4) + 8 * FP4_MM_ROWS * (i / 4), FP4_MM_ROWS);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (ushort j = sg; j < nxs; j += 4) {
    const uint to = routed ? routes[first + j] : first + j;
    device T *y = dst + ulong(to) * dims.rows + row0;
    for (ushort i = lane; i < nrows; i += FP4_LANES) {
      y[i] = fp4_output<T>(out[FP4_MM_ROWS * j + i], expert, row0 + i, dims, row_scales, bias);
    }
  }
}

// `v` (not negative, at most 448) as the nearest E4M3 value, ties to even
static inline float nv_to_e4m3(float v) {
  const int exponent = max(int(as_type<uint>(v) >> 23) - 127, -6);
  const float unit = as_type<float>(uint(exponent - 3 + 127) << 23);
  return rint(v / unit) * unit;
}

// W4A4's inputs: each group of 16 of x / global as E2M1 codes under an E4M3 scale, then those values times global in
// f32. `x` holds a row for every `xs_per_input` of the output's; `ids` names a routed row's global.
template <typename T>
kernel void nvfp4_round_inputs(device const T *x [[buffer(0)]], device float *dst [[buffer(1)]],
                               device const float *globals [[buffer(2)]], constant Fp4Dims &dims [[buffer(3)]],
                               device const uint *ids [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
  const float global = globals[dims.flags & FP4_ROUTED ? ids[at.y] : 0];
  device const T *xs = x + ulong(at.y / dims.xs_per_input) * dims.cols + FP4_GROUP * at.x;
  device float *y = dst + ulong(at.y) * dims.cols + FP4_GROUP * at.x;
  float v[FP4_GROUP];
  float most = 0.f;
  for (ushort i = 0; i < FP4_GROUP; ++i) {
    v[i] = precise::divide(float(xs[i]), global);
    most = max(most, fabs(v[i]));
  }
  const float scale = nv_to_e4m3(min(precise::divide(most, 6.f), 448.f));
  for (ushort i = 0; i < FP4_GROUP; ++i) {
    const float q = scale == 0.f ? 0.f : min(precise::divide(fabs(v[i]), scale), 6.f);
    const float unit = q < 2.f ? 0.5f : q < 4.f ? 1.f : 2.f;
    y[i] = copysign(rint(q / unit) * unit * scale, v[i]) * global;
  }
}

#define instantiate_fp4_layout(layout, tname, T)                                                                       \
  instantiate_kernel("fp4_mv1_" #layout "_" #tname, fp4_mv, layout, T, 1)                                              \
  instantiate_kernel("fp4_mv2_" #layout "_" #tname, fp4_mv, layout, T, 2)                                              \
  instantiate_kernel("fp4_mv4_" #layout "_" #tname, fp4_mv, layout, T, 4)                                              \
  instantiate_kernel("fp4_mm_" #layout "_" #tname, fp4_mm, layout, T)

#define instantiate_fp4(tname, T)                                                                                      \
  instantiate_fp4_layout(nvfp4_gguf, tname, T) instantiate_fp4_layout(nvfp4_parts, tname, T)                           \
  instantiate_fp4_layout(mxfp4_gguf, tname, T) instantiate_fp4_layout(mxfp4_parts, tname, T)                           \
  instantiate_kernel("nvfp4_round_inputs_" #tname, nvfp4_round_inputs, T)

instantiate_fp4(f32, float);
instantiate_fp4(f16, half);
instantiate_fp4(bf16, bfloat16_t);

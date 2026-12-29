// QSA (Qwen3.8-Flash-Next): each query row's kept cells, and the copies in and out of the paged caches they name.
// The CPU versions in cuda/qsa.rs are the reference.

#include <metal_stdlib>
using namespace metal;

// QSA_PADDED_ROW in cuda/qsa.rs
constant uint PADDED_ROW = 0xffffffff;
// the bits of a rank a pass over the scores settles
constant int DIGIT_BITS = 2;

struct Threads {
  uint lane, lanes, simdgroup, simdgroups;
};

// A score's place in the reference's order, NaN with -inf. From its bits: fast math may drop a test for NaN.
static inline uint rank_of(uint bits) {
  const uint number = (bits & 0x7fffffff) > 0x7f800000 ? 0xff800000 : bits;
  return number >> 31 ? ~number : number | 0x80000000;
}

// `v` summed over the threadgroup, and over each simdgroup in `sums`; every thread calls it.
static uint3 threadgroup_sum(uint3 v, threadgroup uint3 *sums, Threads at) {
  const uint3 own = simd_sum(v);
  if (at.lane == 0) {
    sums[at.simdgroup] = own;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint3 sum = 0;
  for (uint s = 0; s < at.simdgroups; ++s) {
    sum += sums[s];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return sum;
}

struct SelectDims {
  uint pools;
  uint width;
  uint k;
  uint ratio;
};

// A threadgroup a query row: the k blocks with the highest scores among the row's complete ones, ties to the earlier,
// written as their cells in order, then the tail's, then the first cell again up to `width`.
[[kernel]] void qsa_select_cells(
    const device uint *scores [[buffer(0)]],    // (rows, pools), f32
    const device uint *positions [[buffer(1)]], // (rows,)
    device uint *cells [[buffer(2)]],           // (rows, width)
    constant SelectDims &dims [[buffer(3)]],
    threadgroup uint3 *sums [[threadgroup(0)]], // (simdgroups,)
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint lanes [[threads_per_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]]) {
  threadgroup uint first_cell;
  const Threads at = {lane, lanes, simdgroup, simdgroups};
  const uint tid = at.simdgroup * at.lanes + at.lane;
  const uint threads = at.simdgroups * at.lanes;
  const device uint *row_scores = scores + (ulong)row * dims.pools;
  device uint *row_cells = cells + (ulong)row * dims.width;
  const uint position = positions[row];
  const uint seen = position == PADDED_ROW ? 0 : position + 1;
  const uint complete = seen / dims.ratio;
  const uint visible = min(complete, dims.pools);
  if (visible <= dims.k) {
    for (uint t = tid; t < dims.width; t += threads) {
      row_cells[t] = t < seen ? t : 0;
    }
    return;
  }

  // the k-th highest rank, two bits at a time: the highest value that at least k ranks reach
  uint kth = 0;
  for (int shift = 32 - DIGIT_BITS; shift >= 0; shift -= DIGIT_BITS) {
    const uint3 digits = kth | (uint3(1, 2, 3) << shift);
    uint3 reach = 0;
    for (uint i = tid; i < visible; i += threads) {
      reach += uint3(rank_of(row_scores[i]) >= digits);
    }
    reach = threadgroup_sum(reach, sums, at);
    const uint3 enough = uint3(reach >= dims.k);
    kth |= (enough.x + enough.y + enough.z) << shift;
  }

  // a run of blocks a thread, so what the threads before it chose is a prefix sum
  const uint run = (visible + threads - 1) / threads;
  const uint begin = min(tid * run, visible), end = min(begin + run, visible);
  uint3 own = 0; // above the k-th, and equal to it
  for (uint i = begin; i < end; ++i) {
    const uint rank = rank_of(row_scores[i]);
    own += uint3(rank > kth, rank == kth, 0);
  }
  uint3 before = simd_prefix_exclusive_sum(own);
  const uint3 total = threadgroup_sum(own, sums, at);
  for (uint s = 0; s < at.simdgroup; ++s) {
    before += sums[s];
  }
  const uint ties = dims.k - total.x;
  uint slot = before.x + min(before.y, ties);
  uint tied = before.y;
  for (uint i = begin; i < end; ++i) {
    const uint rank = rank_of(row_scores[i]);
    const bool tie = rank == kth;
    if (rank > kth || (tie && tied < ties)) {
      for (uint c = 0; c < dims.ratio; ++c) {
        row_cells[slot * dims.ratio + c] = i * dims.ratio + c;
      }
      if (slot == 0) {
        first_cell = i * dims.ratio;
      }
      ++slot;
    }
    tied += tie;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint chosen = dims.k * dims.ratio, tail = complete * dims.ratio;
  for (uint t = tid; t < dims.width - chosen; t += threads) {
    row_cells[chosen + t] = tail + t < seen ? tail + t : first_cell;
  }
}

struct PlanDims {
  uint table_width;
  uint block_size;
  uint ratio;
  uint k;
  uint width;
};

// A thread a value of a row's plan, laid out as qsa_decode_plan says.
[[kernel]] void qsa_decode_plan(
    const device uint *table [[buffer(0)]],        // (rows, table_width)
    const device uint *context_lens [[buffer(1)]], // (rows,)
    device uint *plan [[buffer(2)]],               // (rows, width)
    constant PlanDims &dims [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]) { // (column, row)
  const uint ratio = dims.ratio;
  const uint seen = context_lens[at.y];
  const uint complete = seen / ratio;
  uint value, per = 1;
  if (at.x < ratio) {
    value = (seen - 1) / ratio * ratio + at.x;
  } else if (at.x == ratio) {
    plan[(ulong)at.y * dims.width + at.x] = seen - 1;
    return;
  } else if (at.x == ratio + 1) {
    plan[(ulong)at.y * dims.width + at.x] =
        complete <= dims.k ? seen : dims.k * ratio + seen % ratio;
    return;
  } else {
    const uint pool = at.x - ratio - 2;
    value = (pool < complete ? pool * ratio : 0) + ratio - 1;
    per = ratio;
  }
  const uint page =
      table[(ulong)at.y * dims.table_width + value / dims.block_size];
  plan[(ulong)at.y * dims.width + at.x] =
      (page * dims.block_size + value % dims.block_size) / per;
}

struct GatherDims {
  uint width;
  uint table_width;
  uint heads;
  uint parts;
  uint block_size;
  uint run;
  uint slots;
};

// Where a unit of a cell lies in a cache of (pages, heads, parts, block_size, run) units.
static inline ulong unit_at(ulong page, uint head, uint part, uint cell,
                            uint unit, constant GatherDims &dims) {
  const ulong column = (page * dims.heads + head) * dims.parts + part;
  return (column * dims.block_size + cell) * dims.run + unit;
}

// A thread a unit of an output cell.
template <typename T>
[[kernel]] void qsa_gather_cells(
    const device T *cache [[buffer(0)]],
    const device uint *table [[buffer(1)]], // (rows, table_width)
    const device uint *cells [[buffer(2)]], // (rows, width)
    device T *out [[buffer(3)]],
    constant GatherDims &dims [[buffer(4)]],
    uint3 at [[thread_position_in_grid]]) { // (unit, head and slot, row)
  const uint slot = at.y / dims.heads, head = at.y % dims.heads;
  const uint part = at.x / dims.run, unit = at.x % dims.run;
  const uint cell =
      cells[(ulong)at.z * dims.width + (slot < dims.width ? slot : 0)];
  const uint page =
      table[(ulong)at.z * dims.table_width + cell / dims.block_size];
  const uint out_page = (at.z * dims.slots + slot) / dims.block_size;
  out[unit_at(out_page, head, part, slot % dims.block_size, unit, dims)] =
      cache[unit_at(page, head, part, cell % dims.block_size, unit, dims)];
}

struct WriteDims {
  uint heads;
  uint block_size;
  uint head_size;
};

// A thread a value of a token's rows, into a cache of (pages, heads, block_size, head_size).
template <typename T>
[[kernel]] void qsa_write_rows(
    const device T *rows [[buffer(0)]],     // (tokens, heads, head_size)
    const device long *slots [[buffer(1)]], // (tokens,)
    device T *cache [[buffer(2)]],
    constant WriteDims &dims [[buffer(3)]],
    uint2 at [[thread_position_in_grid]]) { // (value, token)
  const long slot = slots[at.y];
  // padding
  if (slot < 0) {
    return;
  }
  const ulong head = at.x / dims.head_size, value = at.x % dims.head_size;
  const ulong page = slot / dims.block_size, cell = slot % dims.block_size;
  const ulong row = (page * dims.heads + head) * dims.block_size + cell;
  cache[row * dims.head_size + value] =
      rows[(ulong)at.y * dims.heads * dims.head_size + at.x];
}

#define instantiate_copies(type, bytes)                                        \
  template [[host_name("qsa_gather_cells_" #bytes)]] [[kernel]]                \
  decltype(qsa_gather_cells<type>) qsa_gather_cells<type>;                     \
  template [[host_name("qsa_write_rows_" #bytes)]] [[kernel]]                  \
  decltype(qsa_write_rows<type>) qsa_write_rows<type>;

instantiate_copies(uchar, 1)
instantiate_copies(ushort, 2)
instantiate_copies(uint, 4)
instantiate_copies(uint4, 16)

// mmq tile loader for AgentionAI's trellis types: Q8_0-style int8 tiles, two 128-value blocks a tile row.
// Adapted from ik_llama.cpp (MIT, Iwan Kawrakow): ggml-cuda/mmq.cuh load_tiles_tq.
#pragma once

#include "../agention.cuh"
#include "mmq_common.cuh"
#include "mmq_gguf.cuh"

template <int mmq_y, bool need_check>
static __device__ __forceinline__ void load_tiles_agention(const char *__restrict__ x, int *__restrict__ x_tile,
                                                           const int kbx0, const int i_max, const int packed_stride) {
  constexpr int nwarps = mmq_get_nwarps_device();
  constexpr int lanes = QK_K / AGENTION_LANE_VALUES;
  constexpr int rows_per_warp = WARP_SIZE / lanes;
  constexpr int ints = AGENTION_LANE_VALUES / 4;
  const int stride = packed_stride & ((1 << MMQ_AGENTION_STRIDE_BITS) - 1);
  const int block_bytes = packed_stride >> MMQ_AGENTION_STRIDE_BITS;
  const int lane = threadIdx.x % lanes;
  int *x_qs = x_tile;
#if defined(TURING_MMA_AVAILABLE)
  float *x_df = (float *)(x_qs + QK_K / 4);
#else
  constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q8_0, mmq_y);
  float *x_df = (float *)(x_qs + txs.qs);
#endif

#pragma unroll
  for (int i0 = 0; i0 < mmq_y; i0 += nwarps * rows_per_warp) {
    const int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / lanes;
    const int row = need_check ? min(i, i_max) : i;
    const char *block = x + (int64_t)row * stride + (int64_t)(2 * kbx0 + lane / AGENTION_LANES) * block_bytes;
    int values[ints];
    agention_lane_i8(block, block_bytes, lane % AGENTION_LANES, values);
#if defined(TURING_MMA_AVAILABLE)
    int *out = x_qs + i * MMQ_MMA_TILE_X_K_Q8_0 + lane * ints;
    float *scale = x_df + i * MMQ_MMA_TILE_X_K_Q8_0 + lane / 2;
#else
    int *out = x_qs + i * (QK_K / 4 + 1) + lane * ints;
    float *scale = x_df + i * (QK_K / 32) + i / 4 + lane / 2;
#endif
#pragma unroll
    for (int j = 0; j < ints; ++j) {
      out[j] = values[j];
    }
    if (lane % 2 == 0) {
      *scale = agention_scale(block);
    }
  }
}

template <int mmq_x, int mmq_y, bool need_check>
struct mmq_type_traits<mmq_x, mmq_y, need_check, GGML_TYPE_AGENTION> {
  static constexpr load_tiles_mmq_t load_tiles = load_tiles_agention<mmq_y, need_check>;
  static constexpr vec_dot_mmq_t vec_dot_mma = vec_dot_q8_0_q8_1_mma<mmq_x, mmq_y, MMQ_Q8_1_DS_LAYOUT_D4>;
  static constexpr vec_dot_mmq_t vec_dot_dp4a = vec_dot_q8_0_q8_1_dp4a<mmq_x, mmq_y>;
};

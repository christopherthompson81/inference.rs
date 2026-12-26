// AgentionAI's trellis blocks (TQ2_T, TQK6, TQK7, TQP5, TQP6, TQP7): 128 values, an f16 scale then a stream of
// trellis states. A block's size names its type. Adapted from ik_llama.cpp (MIT, Iwan Kawrakow): ggml-cuda/tq.cuh.
#pragma once
#include "cuda_fp16.h"
#include "agention_codebook.cuh"
#include <stdint.h>

#define AGENTION_BLOCK 128
// a lane is 16 values: eight codebook points
#define AGENTION_LANES 8
#define AGENTION_LANE_VALUES (AGENTION_BLOCK / AGENTION_LANES)
#define AGENTION_LANE_POINTS (AGENTION_LANE_VALUES / 2)
#define AGENTION_STATE_MASK 0x7fffu
#define AGENTION_HASH 0x9e3779b1u
#define AGENTION_TQ2_T_BYTES 34

// two points a state, the last state in the low bits
static __device__ __forceinline__ void agention_pairs(const uint64_t window, const int k,
                                                      uint32_t points[AGENTION_LANE_POINTS]) {
#pragma unroll
  for (int i = 0; i < AGENTION_LANE_POINTS / 2; ++i) {
    const uint32_t x = ((uint32_t)(window >> (3 - i) * k) & AGENTION_STATE_MASK) * AGENTION_HASH;
    points[2 * i] = x >> 21;
    points[2 * i + 1] = (x >> 10) & 2047;
  }
}

// eight consecutive points of a block's `lane`
static __device__ __forceinline__ void agention_points(const char *block, const int block_bytes, const int lane,
                                                       uint32_t points[AGENTION_LANE_POINTS]) {
  const uint8_t *qs = (const uint8_t *)block + sizeof(half);
  if (block_bytes == AGENTION_TQ2_T_BYTES) {
    // the stream of an 8-bit TQK, its bytes in reverse; constant shifts, for speed
    const uint64_t window = ((uint64_t)qs[(4 * lane + 31) & 31] << 32) | ((uint32_t)qs[4 * lane] << 24) |
                            ((uint32_t)qs[4 * lane + 1] << 16) | ((uint32_t)qs[4 * lane + 2] << 8) | qs[4 * lane + 3];
    agention_pairs(window, 8, points);
    return;
  }
  const uint16_t *qs16 = (const uint16_t *)qs;
  // a TQP state gives one point, a TQK's two
  const bool single = block_bytes > AGENTION_TQ2_T_BYTES;
  const int steps = single ? 8 : 4;
  const int stream_bytes = block_bytes - (int)sizeof(half);
  const int k = stream_bytes / steps;
  const int words = stream_bytes / 2;
  const int bit = (AGENTION_LANES - 1 - lane) * steps * k;
  const int shift = bit & 15;
  int at = bit >> 4;
  uint64_t window = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    window |= (uint64_t)qs16[at] << (16 * i);
    at = at + 1 == words ? 0 : at + 1;
  }
  window >>= shift;
  if (shift) {
    window |= (uint64_t)qs16[at] << (64 - shift);
  }
  if (single) {
#pragma unroll
    for (int i = 0; i < AGENTION_LANE_POINTS; ++i) {
      points[i] = (((uint32_t)(window >> (7 - i) * k) & AGENTION_STATE_MASK) * AGENTION_HASH) >> 21;
    }
  } else {
    agention_pairs(window, k, points);
  }
}

// a lane's 16 values as int8, to be scaled by agention_scale
static __device__ __forceinline__ void agention_lane_i8(const char *block, const int block_bytes, const int lane,
                                                        int values[AGENTION_LANE_VALUES / 4]) {
  uint32_t points[AGENTION_LANE_POINTS];
  agention_points(block, block_bytes, lane, points);
#pragma unroll
  for (int i = 0; i < AGENTION_LANE_VALUES / 4; ++i) {
    values[i] = (int)((uint32_t)agention_codebook_i8[points[2 * i]] |
                      ((uint32_t)agention_codebook_i8[points[2 * i + 1]] << 16));
  }
}

static __device__ __forceinline__ float agention_scale(const char *block) {
  return __half2float(*(const half *)block) * AGENTION_INT8_SCALE;
}

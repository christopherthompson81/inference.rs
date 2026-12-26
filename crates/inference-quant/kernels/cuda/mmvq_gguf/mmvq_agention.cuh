// Matvec and dequantize kernels for AgentionAI's trellis GGUF types, Q8_1 activations: one kernel for the six types.
// Adapted from ik_llama.cpp (MIT, Iwan Kawrakow): ggml-cuda/tq.cuh.
#pragma once
#include "../agention.cuh"
#include "mmvq_rows.cuh"

struct agention_rows {
  static constexpr bool has_tail = false;
  int block_bytes;

  __host__ __device__ int64_t row_size(int ncols) const { return (int64_t)(ncols / AGENTION_BLOCK) * block_bytes; }
  __device__ __forceinline__ void vec_dot(const void *vbq, const block_q8_1 *bq8_1, int kbx, int iqs,
                                          float *result) const {
    const char *block = (const char *)vbq + (int64_t)kbx * block_bytes;
    const int lane = iqs / MMVQ_ROWS_VDR;
    const block_q8_1 *y = bq8_1 + lane / 2;
    const int *q8 = (const int *)y->qs + (lane % 2) * MMVQ_ROWS_VDR;
    int values[MMVQ_ROWS_VDR];
    agention_lane_i8(block, block_bytes, lane, values);
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < MMVQ_ROWS_VDR; ++i) {
      sumi = ggml_cuda_dp4a(values[i], q8[i], sumi);
    }
    *result += agention_scale(block) * __low2float(y->ds) * sumi;
  }
};

template <> inline constexpr int mmvq_rows_qk<agention_rows> = AGENTION_BLOCK;

extern "C" void launch_mmvq_gguf_agention_moe(const void *vx_gate, const void *vx_up, int64_t expert_stride,
                                              const void *vy, const void *ids, const float *scales,
                                              const float *scales_up, int row_scales, float *dst, int ncols_x,
                                              int nrows_x, int stride_col_y, int y_div, int n_pairs, int activation,
                                              float gate_cap, float up_cap, int grouped, void *stream) {
  const agention_rows kt = {(int)(expert_stride / nrows_x / (ncols_x / AGENTION_BLOCK))};
  launch_mmvq_rows_moe(kt, vx_gate, vx_up, expert_stride, vy, ids, scales, scales_up, row_scales, dst, ncols_x,
                       nrows_x, stride_col_y, y_div, n_pairs, activation, gate_cap, up_cap, grouped, stream);
}

template <typename dst_t>
static __global__ void dequantize_agention(const char *__restrict__ vx, dst_t *__restrict__ y, const int64_t blocks,
                                           const int block_bytes) {
  const int64_t kbx = 4 * (int64_t)blockIdx.x + threadIdx.x / AGENTION_LANES;
  if (kbx >= blocks) {
    return;
  }
  const int lane = threadIdx.x % AGENTION_LANES;
  const char *block = vx + kbx * block_bytes;
  const float d = __half2float(*(const half *)block);
  uint32_t points[AGENTION_LANE_POINTS];
  agention_points(block, block_bytes, lane, points);
  y += kbx * AGENTION_BLOCK + lane * AGENTION_LANE_VALUES;
#pragma unroll
  for (int i = 0; i < AGENTION_LANE_POINTS; ++i) {
    const uint32_t pair = agention_codebook_f16[points[i]];
    y[2 * i] = from_float<dst_t>(d * __half2float(__ushort_as_half((unsigned short)(pair & 0xffff))));
    y[2 * i + 1] = from_float<dst_t>(d * __half2float(__ushort_as_half((unsigned short)(pair >> 16))));
  }
}

// a block's bytes, which name its type, take the place of the other types' `residual` and the dequantizers' `ncols`
#define AGENTION_LAUNCHERS(dst_tag, dst_c_type)                                                                  \
  extern "C" void launch_mmvq_gguf_agention_##dst_tag##_plain(                                                   \
      const void *vx, const void *vy, void *dst, int ncols_x, int nrows_x, int stride_col_y, int stride_col_dst, \
      int b_size, int block_bytes, void *stream) {                                                               \
    launch_mmvq_rows<agention_rows, dst_c_type>(vx, vy, dst, ncols_x, nrows_x, stride_col_y, stride_col_dst,     \
                                                b_size, stream, agention_rows{block_bytes});                     \
  }                                                                                                              \
  extern "C" void launch_dequantize_agention_##dst_tag(const void *vx, void *dst, int64_t blocks,                \
                                                       int64_t block_bytes, void *stream) {                      \
    dequantize_agention<dst_c_type><<<(unsigned int)((blocks + 3) / 4), WARP_SIZE, 0,                            \
                                      static_cast<cudaStream_t>(stream)>>>((const char *)vx, (dst_c_type *)dst,  \
                                                                           blocks, (int)block_bytes);            \
  }

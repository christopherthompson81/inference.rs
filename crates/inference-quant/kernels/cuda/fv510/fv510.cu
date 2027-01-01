// Native CUDA kernels for FV510 tail-biting trellis quantization and Neutrino-2 packed NF/TB GGUFs:
//   - fv510_rotate_f32:       R = diag(s) (Q^T kron H) input rotation in shared memory
//   - fv510_tb_gemv_f32:      2D FV510 / Neutrino tail trellis GEMV (rates 4..=8)
//   - fv510_tb_gather_gemv_f32: 3D stacked MoE expert gather trellis GEMV
//   - neutrino_nf_gemv_f32:   Neutrino-2 3/4/5-bit normal-float GEMV
//   - neutrino_head_gather_f32: Tiered Neutrino-2 lm_head permutation gather

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>

static constexpr int FV510_TILE = 576;
static constexpr int FV510_STEPS = 144;
static constexpr float FV510_INV_CB_SCALE = 1.0f / 36.0f;
static constexpr int NF_TABLE_LEN = 1347;
static constexpr int NF_FACTORS_OFF = 1344;
static constexpr int WARPS_PER_BLOCK = 4;
static constexpr int BLOCK_THREADS = WARPS_PER_BLOCK * 32;

__device__ __forceinline__ uint16_t fv510_scramble_state(uint16_t state) {
    uint32_t m = state;
    m ^= m >> 8;
    m = (m * 0x88B5u) & 0xFFFFu;
    m ^= m >> 7;
    m = (m * 0xDB2Du) & 0xFFFFu;
    m ^= m >> 9;
    return static_cast<uint16_t>(m & 0xFFFFu);
}

__device__ __forceinline__ uint16_t fv510_tile_step_state(
    const uint8_t *__restrict__ tile,
    int rate,
    int nb,
    int nbits,
    int t
) {
    int off = t * rate + rate + nbits - 16;
    if (off >= nbits) off -= nbits;
    int b = off >> 3;
    int sh = off & 7;
    int b1 = b + 1;
    if (b1 >= nb) b1 -= nb;
    int b2 = b1 + 1;
    if (b2 >= nb) b2 -= nb;
    uint32_t word = (static_cast<uint32_t>(tile[b]) << 16) |
                    (static_cast<uint32_t>(tile[b1]) << 8) |
                    static_cast<uint32_t>(tile[b2]);
    return static_cast<uint16_t>((word >> (8 - sh)) & 0xFFFFu);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

// ---------------------------------------------------------------------------
// 1. Input rotation: src [M, in_features] -> dst [M, had_size * q_size]
// ---------------------------------------------------------------------------
__global__ void fv510_rotate_f32_kernel(
    const float *__restrict__ src,
    float *__restrict__ dst,
    const float *__restrict__ signs,
    const float *__restrict__ q_mat,
    int in_features,
    int had_size,
    int q_size
) {
    extern __shared__ float smem[];
    const int m = blockIdx.x;
    const int n = had_size * q_size;
    const float *src_row = src + static_cast<size_t>(m) * in_features;
    float *dst_row = dst + static_cast<size_t>(m) * n;

    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = (i < in_features) ? src_row[i] : 0.0f;
        smem[i] = v * signs[i];
    }
    __syncthreads();

    // Sylvester-Hadamard transform on each of the q_size blocks of length had_size
    const int half_n = n >> 1;
    for (int h = 1; h < had_size; h <<= 1) {
        for (int idx = threadIdx.x; idx < half_n; idx += blockDim.x) {
            int blk = idx / (had_size >> 1);
            int local = idx - blk * (had_size >> 1);
            int group = local / h;
            int rem = local - group * h;
            int i0 = blk * had_size + group * (h << 1) + rem;
            int i1 = i0 + h;
            float a = smem[i0];
            float b = smem[i1];
            smem[i0] = a + b;
            smem[i1] = a - b;
        }
        __syncthreads();
    }

    const float inv_sqrt_h = rsqrtf(static_cast<float>(had_size));
    for (int idx = threadIdx.x; idx < n; idx += blockDim.x) {
        int j = idx / had_size;
        int k = idx - j * had_size;
        const float *q_row = q_mat + j * q_size;
        float acc = 0.0f;
        for (int i = 0; i < q_size; ++i) {
            acc += q_row[i] * smem[i * had_size + k];
        }
        dst_row[idx] = acc * inv_sqrt_h;
    }
}

// ---------------------------------------------------------------------------
// 2. 2D FV510 / Neutrino tail trellis GEMV/GEMM (BM=8 register tiling for prefill)
// ---------------------------------------------------------------------------
template <int BM>
__global__ void fv510_tb_gemm_f32_kernel(
    const float *__restrict__ x_rot,
    const uint8_t *__restrict__ tiles,
    const float *__restrict__ alphas,
    const int8_t *__restrict__ lut_i8,
    float *__restrict__ out,
    int num_rows,
    int rows,
    int in_padded,
    int rate
) {
    __shared__ int8_t s_lut[4096];
    __shared__ uint8_t s_tile[WARPS_PER_BLOCK][148];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        s_lut[i] = lut_i8[i];
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int m0 = blockIdx.y * BM;
    if (r >= rows || m0 >= num_rows) return;

    const int m_cnt = (m0 + BM <= num_rows) ? BM : (num_rows - m0);
    const int tiles_per_row = in_padded / FV510_TILE;
    const int nb = 18 * rate;
    const int nbits = nb * 8;
    const uint8_t *row_tiles = tiles + static_cast<size_t>(r) * tiles_per_row * nb;
    uint8_t *my_tile = s_tile[warp_id];

    float acc[BM];
#pragma unroll
    for (int bm = 0; bm < BM; ++bm) acc[bm] = 0.0f;

    for (int ti = 0; ti < tiles_per_row; ++ti) {
        const uint8_t *g_tile = row_tiles + ti * nb;
        for (int i = lane; i < nb; i += 32) {
            my_tile[i] = g_tile[i];
        }
        __syncwarp();
        for (int step = lane; step < FV510_STEPS; step += 32) {
            uint16_t st = fv510_tile_step_state(my_tile, rate, nb, nbits, step);
            uint16_t sc = fv510_scramble_state(st);
            const int8_t *base = s_lut + ((sc & 0x3FFu) << 2);
            const int rot = (sc >> 14) & 3;
            const uint32_t sg = (sc >> 10) & 0xFu;

            float v0 = static_cast<float>(base[rot & 3]);
            float v1 = static_cast<float>(base[(rot + 1) & 3]);
            float v2 = static_cast<float>(base[(rot + 2) & 3]);
            float v3 = static_cast<float>(base[(rot + 3) & 3]);
            if (sg & 1u) v0 = -v0;
            if (sg & 2u) v1 = -v1;
            if (sg & 4u) v2 = -v2;
            if (sg & 8u) v3 = -v3;

            const size_t col_off = static_cast<size_t>(ti) * FV510_TILE + (step << 2);
#pragma unroll
            for (int bm = 0; bm < BM; ++bm) {
                if (bm < m_cnt) {
                    const float4 xv = *reinterpret_cast<const float4 *>(
                        x_rot + static_cast<size_t>(m0 + bm) * in_padded + col_off
                    );
                    acc[bm] += v0 * xv.x + v1 * xv.y + v2 * xv.z + v3 * xv.w;
                }
            }
        }
    }

    const float scale = alphas[r] * FV510_INV_CB_SCALE;
#pragma unroll
    for (int bm = 0; bm < BM; ++bm) {
        if (bm < m_cnt) {
            float sum = warp_reduce_sum(acc[bm]);
            if (lane == 0) {
                out[static_cast<size_t>(m0 + bm) * rows + r] = sum * scale;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. 3D MoE gather FV510 trellis GEMV: x_rot [num_x, in_padded], indices [total_pairs]
// ---------------------------------------------------------------------------
__global__ void fv510_tb_gather_gemv_f32_kernel(
    const float *__restrict__ x_rot,
    const uint32_t *__restrict__ indices,
    const uint8_t *__restrict__ tiles,
    const uint8_t *__restrict__ rates,
    const uint32_t *__restrict__ expert_offsets,
    const float *__restrict__ alphas,
    const int8_t *__restrict__ lut_i8,
    const float *__restrict__ bias,
    float *__restrict__ out,
    int out_features,
    int in_padded,
    int topk,
    int x_has_topk
) {
    __shared__ int8_t s_lut[4096];
    __shared__ uint8_t s_tile[WARPS_PER_BLOCK][148];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        s_lut[i] = lut_i8[i];
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int pair_idx = blockIdx.y;
    if (r >= out_features) return;

    const uint32_t expert = indices[pair_idx];
    const int x_idx = x_has_topk ? pair_idx : (pair_idx / topk);
    const int rate = static_cast<int>(rates[expert]);
    const int tiles_per_row = in_padded / FV510_TILE;
    const int nb = 18 * rate;
    const int nbits = nb * 8;
    const size_t base_off = static_cast<size_t>(expert_offsets[expert]);
    const uint8_t *row_tiles = tiles + base_off + static_cast<size_t>(r) * tiles_per_row * nb;
    const float *x_row = x_rot + static_cast<size_t>(x_idx) * in_padded;
    uint8_t *my_tile = s_tile[warp_id];

    float acc = 0.0f;
    for (int ti = 0; ti < tiles_per_row; ++ti) {
        const uint8_t *g_tile = row_tiles + ti * nb;
        for (int i = lane; i < nb; i += 32) {
            my_tile[i] = g_tile[i];
        }
        __syncwarp();
        const float *x_tile = x_row + ti * FV510_TILE;
        for (int step = lane; step < FV510_STEPS; step += 32) {
            uint16_t st = fv510_tile_step_state(my_tile, rate, nb, nbits, step);
            uint16_t sc = fv510_scramble_state(st);
            const int8_t *base = s_lut + ((sc & 0x3FFu) << 2);
            const int rot = (sc >> 14) & 3;
            const uint32_t sg = (sc >> 10) & 0xFu;
            const float4 xv = *reinterpret_cast<const float4 *>(x_tile + (step << 2));

            float v0 = static_cast<float>(base[rot & 3]);
            float v1 = static_cast<float>(base[(rot + 1) & 3]);
            float v2 = static_cast<float>(base[(rot + 2) & 3]);
            float v3 = static_cast<float>(base[(rot + 3) & 3]);
            if (sg & 1u) v0 = -v0;
            if (sg & 2u) v1 = -v1;
            if (sg & 4u) v2 = -v2;
            if (sg & 8u) v3 = -v3;

            acc += v0 * xv.x + v1 * xv.y + v2 * xv.z + v3 * xv.w;
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        size_t e_row = static_cast<size_t>(expert) * out_features + r;
        float val = acc * (alphas[e_row] * FV510_INV_CB_SCALE);
        if (bias != nullptr) {
            val += bias[e_row];
        }
        out[static_cast<size_t>(pair_idx) * out_features + r] = val;
    }
}

// ---------------------------------------------------------------------------
// 3b. Expert-grouped MoE prefill: group pairs by expert on GPU, decode each
//     expert once per BM=8 routed-token tile.
// ---------------------------------------------------------------------------
__global__ void fv510_count_experts_kernel(
    const uint32_t *__restrict__ indices,
    uint32_t *__restrict__ counts,
    int total_pairs
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < total_pairs) {
        atomicAdd(&counts[indices[p]], 1u);
    }
}

__global__ void fv510_prefix_sum_experts_kernel(
    uint32_t *__restrict__ counts,
    uint32_t *__restrict__ offsets,
    int num_experts
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint32_t sum = 0;
        for (int e = 0; e < num_experts; ++e) {
            offsets[e] = sum;
            uint32_t c = counts[e];
            counts[e] = sum;
            sum += c;
        }
        offsets[num_experts] = sum;
    }
}

__global__ void fv510_scatter_experts_kernel(
    const uint32_t *__restrict__ indices,
    uint32_t *__restrict__ cursors,
    uint32_t *__restrict__ sorted_pairs,
    int total_pairs
) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < total_pairs) {
        uint32_t pos = atomicAdd(&cursors[indices[p]], 1u);
        sorted_pairs[pos] = static_cast<uint32_t>(p);
    }
}

__global__ void fv510_tb_grouped_gemm_f32_kernel(
    const float *__restrict__ x_rot,
    const uint32_t *__restrict__ offsets,
    const uint32_t *__restrict__ sorted_pairs,
    const uint8_t *__restrict__ tiles,
    const uint8_t *__restrict__ rates,
    const uint32_t *__restrict__ expert_offsets,
    const float *__restrict__ alphas,
    const int8_t *__restrict__ lut_i8,
    const float *__restrict__ bias,
    float *__restrict__ out,
    int out_features,
    int in_padded,
    int topk,
    int x_has_topk
) {
    constexpr int BM = 8;
    const int expert = blockIdx.y;
    const uint32_t start = offsets[expert];
    const uint32_t end = offsets[expert + 1];
    if (start >= end) return;

    __shared__ int8_t s_lut[4096];
    __shared__ uint8_t s_tile[WARPS_PER_BLOCK][148];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        s_lut[i] = lut_i8[i];
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (r >= out_features) return;

    const int rate = static_cast<int>(rates[expert]);
    const int tiles_per_row = in_padded / FV510_TILE;
    const int nb = 18 * rate;
    const int nbits = nb * 8;
    const size_t base_off = static_cast<size_t>(expert_offsets[expert]);
    const uint8_t *row_tiles = tiles + base_off + static_cast<size_t>(r) * tiles_per_row * nb;
    const size_t e_row = static_cast<size_t>(expert) * out_features + r;
    const float scale = alphas[e_row] * FV510_INV_CB_SCALE;
    const float b_val = (bias != nullptr) ? bias[e_row] : 0.0f;
    uint8_t *my_tile = s_tile[warp_id];

    for (uint32_t c0 = start; c0 < end; c0 += BM) {
        const int cnt = (c0 + BM <= end) ? BM : static_cast<int>(end - c0);
        uint32_t p_ids[BM];
        int x_ids[BM];
        float acc[BM];
#pragma unroll
        for (int bm = 0; bm < BM; ++bm) {
            acc[bm] = 0.0f;
            if (bm < cnt) {
                uint32_t p = sorted_pairs[c0 + bm];
                p_ids[bm] = p;
                x_ids[bm] = x_has_topk ? static_cast<int>(p) : static_cast<int>(p / topk);
            } else {
                p_ids[bm] = 0;
                x_ids[bm] = 0;
            }
        }

        for (int ti = 0; ti < tiles_per_row; ++ti) {
            const uint8_t *g_tile = row_tiles + ti * nb;
            for (int i = lane; i < nb; i += 32) {
                my_tile[i] = g_tile[i];
            }
            __syncwarp();
            for (int step = lane; step < FV510_STEPS; step += 32) {
                uint16_t st = fv510_tile_step_state(my_tile, rate, nb, nbits, step);
                uint16_t sc = fv510_scramble_state(st);
                const int8_t *base = s_lut + ((sc & 0x3FFu) << 2);
                const int rot = (sc >> 14) & 3;
                const uint32_t sg = (sc >> 10) & 0xFu;

                float v0 = static_cast<float>(base[rot & 3]);
                float v1 = static_cast<float>(base[(rot + 1) & 3]);
                float v2 = static_cast<float>(base[(rot + 2) & 3]);
                float v3 = static_cast<float>(base[(rot + 3) & 3]);
                if (sg & 1u) v0 = -v0;
                if (sg & 2u) v1 = -v1;
                if (sg & 4u) v2 = -v2;
                if (sg & 8u) v3 = -v3;

                const size_t col_off = static_cast<size_t>(ti) * FV510_TILE + (step << 2);
#pragma unroll
                for (int bm = 0; bm < BM; ++bm) {
                    if (bm < cnt) {
                        const float4 xv = *reinterpret_cast<const float4 *>(
                            x_rot + static_cast<size_t>(x_ids[bm]) * in_padded + col_off
                        );
                        acc[bm] += v0 * xv.x + v1 * xv.y + v2 * xv.z + v3 * xv.w;
                    }
                }
            }
        }

#pragma unroll
        for (int bm = 0; bm < BM; ++bm) {
            if (bm < cnt) {
                float sum = warp_reduce_sum(acc[bm]);
                if (lane == 0) {
                    out[static_cast<size_t>(p_ids[bm]) * out_features + r] = sum * scale + b_val;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3d. Tensor-Core (SM70+ FP16 WMMA 16x16x16) grouped MoE prefill kernel:
//     1 warp computes a 16-row x 16-token output tile per active expert,
//     zero extra VRAM, zero host syncs, 1 single kernel launch!
// ---------------------------------------------------------------------------
__global__ void fv510_tb_grouped_wmma_f16_kernel(
    const float *__restrict__ x_rot,
    const uint32_t *__restrict__ offsets,
    const uint32_t *__restrict__ sorted_pairs,
    const uint8_t *__restrict__ tiles,
    const uint8_t *__restrict__ rates,
    const uint32_t *__restrict__ expert_offsets,
    const float *__restrict__ alphas,
    const int8_t *__restrict__ lut_i8,
    const float *__restrict__ bias,
    float *__restrict__ out,
    int out_features,
    int in_padded,
    int topk,
    int x_has_topk
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    const int expert = blockIdx.y;
    const uint32_t start = offsets[expert];
    const uint32_t end = offsets[expert + 1];
    if (start >= end) return;

    __shared__ int8_t s_lut[4096];
    __shared__ __half s_x[2][256];
    __shared__ __half s_w[WARPS_PER_BLOCK][256];
    __shared__ float s_c[WARPS_PER_BLOCK][256];
    __shared__ uint8_t s_tile[WARPS_PER_BLOCK][16 * 144];

    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        s_lut[i] = lut_i8[i];
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * 16;

    const int rate = static_cast<int>(rates[expert]);
    const int tiles_per_row = in_padded / FV510_TILE;
    const int nb = 18 * rate;
    const int nbits = nb * 8;
    const size_t row_bytes = static_cast<size_t>(tiles_per_row) * nb;
    const size_t base_off = static_cast<size_t>(expert_offsets[expert]);
    __half *my_w = s_w[warp_id];
    float *my_c = s_c[warp_id];
    uint8_t *my_tile = s_tile[warp_id];

    // Tile M by 32 (2 WMMA 16x16x16 M-tiles) so each weight tile is dequantized
    // once and reused across up to 32 tokens, and share s_x across all 4 warps.
    for (uint32_t c0 = start; c0 < end; c0 += 32) {
        const int cnt = (c0 + 32 <= end) ? 32 : static_cast<int>(end - c0);
        const int cnt0 = (cnt > 16) ? 16 : cnt;
        const int cnt1 = (cnt > 16) ? (cnt - 16) : 0;

        uint32_t p_ids[32];
        int x_ids[32];
#pragma unroll
        for (int mm = 0; mm < 32; ++mm) {
            if (mm < cnt) {
                uint32_t p = sorted_pairs[c0 + mm];
                p_ids[mm] = p;
                x_ids[mm] = x_has_topk ? static_cast<int>(p) : static_cast<int>(p / topk);
            } else {
                p_ids[mm] = 0;
                x_ids[mm] = 0;
            }
        }

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag0;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag1;
        wmma::fill_fragment(c_frag0, 0.0f);
        if (cnt1 > 0) {
            wmma::fill_fragment(c_frag1, 0.0f);
        }

        for (int ti = 0; ti < tiles_per_row; ++ti) {
            const size_t ti_byte_off = static_cast<size_t>(ti) * nb;
            const size_t ti_col_off = static_cast<size_t>(ti) * FV510_TILE;

            // Cooperatively stage this warp's 16 rows x nb tile bytes into smem (coalesced per row).
            if (r0 < out_features && nb <= 144) {
                for (int rr = 0; rr < 16; ++rr) {
                    const int abs_r = r0 + rr;
                    if (abs_r < out_features) {
                        const uint8_t *g_tile =
                            tiles + base_off + static_cast<size_t>(abs_r) * row_bytes + ti_byte_off;
                        uint8_t *dst_t = my_tile + rr * 144;
                        for (int bi = lane; bi < nb; bi += 32) {
                            dst_t[bi] = g_tile[bi];
                        }
                    }
                }
            }
            __syncwarp();

            for (int k_blk = 0; k_blk < 36; ++k_blk) {
                const int step_base = k_blk << 2;
                const size_t col_base = ti_col_off + (static_cast<size_t>(k_blk) << 4);

                // All 4 warps cooperatively load up to 32 tokens x 16 cols into shared s_x[2][256]
                const int n_x_vec = (cnt1 > 0) ? 128 : 64;
                for (int idx = threadIdx.x; idx < n_x_vec; idx += blockDim.x) {
                    const int mm = idx >> 2;
                    const int ff = idx & 3;
                    __half *xp = s_x[mm >> 4] + ((mm & 15) << 4) + (ff << 2);
                    if (mm < cnt) {
                        const float4 xv = *reinterpret_cast<const float4 *>(
                            x_rot + static_cast<size_t>(x_ids[mm]) * in_padded + col_base + (ff << 2)
                        );
                        xp[0] = __float2half(xv.x);
                        xp[1] = __float2half(xv.y);
                        xp[2] = __float2half(xv.z);
                        xp[3] = __float2half(xv.w);
                    } else {
                        xp[0] = __float2half(0.0f);
                        xp[1] = __float2half(0.0f);
                        xp[2] = __float2half(0.0f);
                        xp[3] = __float2half(0.0f);
                    }
                }

                // Decode 16 rows x 4 steps (= 64 steps = 256 FP16 weights) from smem into my_w [16, 16]
                if (r0 < out_features) {
                    for (int idx = lane; idx < 64; idx += 32) {
                        const int rr = idx >> 2;
                        const int ss = idx & 3;
                        const int abs_r = r0 + rr;
                        __half *wp = my_w + (rr << 4) + (ss << 2);
                        if (abs_r < out_features) {
                            const uint8_t *tile = (nb <= 144)
                                ? (my_tile + rr * 144)
                                : (tiles + base_off + static_cast<size_t>(abs_r) * row_bytes + ti_byte_off);
                            uint16_t st = fv510_tile_step_state(tile, rate, nb, nbits, step_base + ss);
                            uint16_t sc = fv510_scramble_state(st);
                            const int8_t *base = s_lut + ((sc & 0x3FFu) << 2);
                            const int rot = (sc >> 14) & 3;
                            const uint32_t sg = (sc >> 10) & 0xFu;

                            float v0 = static_cast<float>(base[rot & 3]);
                            float v1 = static_cast<float>(base[(rot + 1) & 3]);
                            float v2 = static_cast<float>(base[(rot + 2) & 3]);
                            float v3 = static_cast<float>(base[(rot + 3) & 3]);
                            if (sg & 1u) v0 = -v0;
                            if (sg & 2u) v1 = -v1;
                            if (sg & 4u) v2 = -v2;
                            if (sg & 8u) v3 = -v3;

                            wp[0] = __float2half(v0);
                            wp[1] = __float2half(v1);
                            wp[2] = __float2half(v2);
                            wp[3] = __float2half(v3);
                        } else {
                            wp[0] = __float2half(0.0f);
                            wp[1] = __float2half(0.0f);
                            wp[2] = __float2half(0.0f);
                            wp[3] = __float2half(0.0f);
                        }
                    }
                }
                __syncthreads();

                if (r0 < out_features) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
                    wmma::load_matrix_sync(b_frag, my_w, 16);

                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag0;
                    wmma::load_matrix_sync(a_frag0, s_x[0], 16);
                    wmma::mma_sync(c_frag0, a_frag0, b_frag, c_frag0);

                    if (cnt1 > 0) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag1;
                        wmma::load_matrix_sync(a_frag1, s_x[1], 16);
                        wmma::mma_sync(c_frag1, a_frag1, b_frag, c_frag1);
                    }
                }
                __syncthreads();
            }
        }

        if (r0 < out_features) {
            wmma::store_matrix_sync(my_c, c_frag0, 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < cnt0 * 16; idx += 32) {
                const int mm = idx >> 4;
                const int rr = idx & 15;
                const int abs_r = r0 + rr;
                if (abs_r < out_features) {
                    const size_t e_row = static_cast<size_t>(expert) * out_features + abs_r;
                    float val = my_c[(mm << 4) + rr] * (alphas[e_row] * FV510_INV_CB_SCALE);
                    if (bias != nullptr) {
                        val += bias[e_row];
                    }
                    out[static_cast<size_t>(p_ids[mm]) * out_features + abs_r] = val;
                }
            }
            __syncwarp();

            if (cnt1 > 0) {
                wmma::store_matrix_sync(my_c, c_frag1, 16, wmma::mem_row_major);
                __syncwarp();
                for (int idx = lane; idx < cnt1 * 16; idx += 32) {
                    const int mm = idx >> 4;
                    const int rr = idx & 15;
                    const int abs_r = r0 + rr;
                    if (abs_r < out_features) {
                        const size_t e_row = static_cast<size_t>(expert) * out_features + abs_r;
                        float val = my_c[(mm << 4) + rr] * (alphas[e_row] * FV510_INV_CB_SCALE);
                        if (bias != nullptr) {
                            val += bias[e_row];
                        }
                        out[static_cast<size_t>(p_ids[16 + mm]) * out_features + abs_r] = val;
                    }
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }
#endif
}

// ---------------------------------------------------------------------------
// 4. Coalesced split-group Neutrino-2 3/4/5-bit NF GEMV (1 block = 32 rows,
//    4 warps split `groups` and reduce in smem -> 100% coalesced + 4x occupancy!)
// ---------------------------------------------------------------------------
template <int BM>
__global__ void neutrino_nf_gemm_f32_kernel(
    const float *__restrict__ x_rot,
    const uint32_t *__restrict__ nf_data,
    const int32_t *__restrict__ nf_table,
    float *__restrict__ out,
    int num_rows,
    int rows,
    int cols,
    int groups,
    int stride,
    int group_size,
    int bits
) {
    __shared__ int32_t s_table[NF_TABLE_LEN];
    __shared__ float s_partial[WARPS_PER_BLOCK][32 * BM];
    for (int i = threadIdx.x; i < NF_TABLE_LEN; i += blockDim.x) {
        s_table[i] = nf_table[i];
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int r = threadIdx.x & 31;
    const int b = blockIdx.x;
    const int row = (b << 5) + r;
    const int m0 = blockIdx.y * BM;
    if (m0 >= num_rows) return;

    const int m_cnt = (m0 + BM <= num_rows) ? BM : (num_rows - m0);
    const int pair_off = (bits == 3) ? 0 : ((bits == 4) ? 64 : 320);
    const float inv_f = __int_as_float(s_table[NF_FACTORS_OFF + (bits - 3)]);
    const uint64_t mask = (1ULL << (2 * bits)) - 1ULL;
    const int chunks_per_group = group_size >> 5;

    float acc[BM];
#pragma unroll
    for (int bm = 0; bm < BM; ++bm) acc[bm] = 0.0f;

    if (row < rows) {
        for (int g = warp_id; g < groups; g += WARPS_PER_BLOCK) {
            const size_t base = (static_cast<size_t>(b) * groups + g) * stride;
            const uint32_t sc_word = nf_data[base + (r >> 1)];
            const uint16_t sc_bits = (r & 1) ? static_cast<uint16_t>(sc_word >> 16)
                                             : static_cast<uint16_t>(sc_word & 0xFFFFu);
            const float scale = __half2float(__ushort_as_half(sc_bits)) * inv_f;

            float grp_acc[BM];
#pragma unroll
            for (int bm = 0; bm < BM; ++bm) grp_acc[bm] = 0.0f;

            for (int c = 0; c < chunks_per_group; ++c) {
                uint32_t w[5];
                const size_t c_base = base + 16 + static_cast<size_t>(c) * bits * 32;
                for (int k = 0; k < bits; ++k) {
                    w[k] = nf_data[c_base + static_cast<size_t>(k) * 32 + r];
                }
                const size_t col_off =
                    static_cast<size_t>(g) * group_size + (static_cast<size_t>(c) << 5);
#pragma unroll
                for (int p = 0; p < 16; ++p) {
                    int bit_pos = p * 2 * bits;
                    int wi = bit_pos >> 5;
                    int sh = bit_pos & 31;
                    uint64_t lo = w[wi];
                    uint64_t hi = w[(wi + 1 < bits) ? (wi + 1) : (bits - 1)];
                    uint32_t code = static_cast<uint32_t>((((hi << 32) | lo) >> sh) & mask);
                    int32_t pair = s_table[pair_off + code];
                    float v0 = static_cast<float>(static_cast<int8_t>(pair & 0xFF));
                    float v1 = static_cast<float>(static_cast<int8_t>((pair >> 8) & 0xFF));
#pragma unroll
                    for (int bm = 0; bm < BM; ++bm) {
                        if (bm < m_cnt) {
                            const float *xp = x_rot + static_cast<size_t>(m0 + bm) * cols + col_off;
                            grp_acc[bm] += v0 * xp[2 * p] + v1 * xp[2 * p + 1];
                        }
                    }
                }
            }
#pragma unroll
            for (int bm = 0; bm < BM; ++bm) {
                if (bm < m_cnt) {
                    acc[bm] += grp_acc[bm] * scale;
                }
            }
        }
    }

#pragma unroll
    for (int bm = 0; bm < BM; ++bm) {
        s_partial[warp_id][bm * 32 + r] = acc[bm];
    }
    __syncthreads();

    if (warp_id == 0 && row < rows) {
#pragma unroll
        for (int bm = 0; bm < BM; ++bm) {
            if (bm < m_cnt) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS_PER_BLOCK; ++w) {
                    sum += s_partial[w][bm * 32 + r];
                }
                out[static_cast<size_t>(m0 + bm) * rows + row] = sum;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4b. Coalesced NF -> BF16 weight dequantization for cuBLAS Tensor Core prefill
//     Output: W_rot [rows, cols] in BF16 (row-major).
// ---------------------------------------------------------------------------
__global__ void neutrino_nf_dequant_bf16_kernel(
    const uint32_t *__restrict__ nf_data,
    const int32_t *__restrict__ nf_table,
    __nv_bfloat16 *__restrict__ out_w,
    int rows,
    int cols,
    int groups,
    int stride,
    int group_size,
    int bits
) {
    __shared__ int32_t s_table[NF_TABLE_LEN];
    __shared__ __nv_bfloat16 s_out[WARPS_PER_BLOCK][32][33];
    for (int i = threadIdx.x; i < NF_TABLE_LEN; i += blockDim.x) {
        s_table[i] = nf_table[i];
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int r = threadIdx.x & 31;
    const int b = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int g = blockIdx.y;
    const int row0 = b << 5;
    const int row = row0 + r;
    if (row0 >= rows || g >= groups) return;

    const int pair_off = (bits == 3) ? 0 : ((bits == 4) ? 64 : 320);
    const float inv_f = __int_as_float(s_table[NF_FACTORS_OFF + (bits - 3)]);
    const uint64_t mask = (1ULL << (2 * bits)) - 1ULL;
    const int chunks_per_group = group_size >> 5;

    const size_t base = (static_cast<size_t>(b) * groups + g) * stride;
    float scale = 0.0f;
    if (row < rows) {
        const uint32_t sc_word = nf_data[base + (r >> 1)];
        const uint16_t sc_bits = (r & 1) ? static_cast<uint16_t>(sc_word >> 16)
                                         : static_cast<uint16_t>(sc_word & 0xFFFFu);
        scale = __half2float(__ushort_as_half(sc_bits)) * inv_f;
    }

    for (int c = 0; c < chunks_per_group; ++c) {
        if (row < rows) {
            uint32_t w[5];
            const size_t c_base = base + 16 + static_cast<size_t>(c) * bits * 32;
            for (int k = 0; k < bits; ++k) {
                w[k] = nf_data[c_base + static_cast<size_t>(k) * 32 + r];
            }
            __nv_bfloat16 *dst = s_out[warp_id][r];
#pragma unroll
            for (int p = 0; p < 16; ++p) {
                int bit_pos = p * 2 * bits;
                int wi = bit_pos >> 5;
                int sh = bit_pos & 31;
                uint64_t lo = w[wi];
                uint64_t hi = w[(wi + 1 < bits) ? (wi + 1) : (bits - 1)];
                uint32_t code = static_cast<uint32_t>((((hi << 32) | lo) >> sh) & mask);
                int32_t pair = s_table[pair_off + code];
                float v0 = static_cast<float>(static_cast<int8_t>(pair & 0xFF)) * scale;
                float v1 = static_cast<float>(static_cast<int8_t>((pair >> 8) & 0xFF)) * scale;
                dst[2 * p] = __float2bfloat16(v0);
                dst[2 * p + 1] = __float2bfloat16(v1);
            }
        }
        __syncwarp();
        // Write 32 rows x 32 cols coalesced: lane r writes column r of each row rr.
        const size_t col_off = static_cast<size_t>(g) * group_size + (c << 5) + r;
        const int max_rr = (row0 + 32 <= rows) ? 32 : (rows - row0);
        for (int rr = 0; rr < max_rr; ++rr) {
            out_w[static_cast<size_t>(row0 + rr) * cols + col_off] = s_out[warp_id][rr][r];
        }
        __syncwarp();
    }
}

// ---------------------------------------------------------------------------
// 2b. FV510 TB -> BF16 weight dequantization for cuBLAS Tensor Core prefill
//     Output: W_rot [rows, in_padded] in BF16 (row-major).
// ---------------------------------------------------------------------------
__global__ void fv510_tb_dequant_bf16_kernel(
    const uint8_t *__restrict__ tiles,
    const float *__restrict__ alphas,
    const int8_t *__restrict__ lut_i8,
    __nv_bfloat16 *__restrict__ out_w,
    int rows,
    int in_padded,
    int rate
) {
    __shared__ int8_t s_lut[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        s_lut[i] = lut_i8[i];
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (r >= rows) return;

    const int tiles_per_row = in_padded / FV510_TILE;
    const int nb = 18 * rate;
    const int nbits = nb * 8;
    const uint8_t *row_tiles = tiles + static_cast<size_t>(r) * tiles_per_row * nb;
    const float scale = alphas[r] * FV510_INV_CB_SCALE;
    __nv_bfloat16 *dst_row = out_w + static_cast<size_t>(r) * in_padded;

    for (int ti = 0; ti < tiles_per_row; ++ti) {
        const uint8_t *tile = row_tiles + ti * nb;
        __nv_bfloat16 *dst_tile = dst_row + ti * FV510_TILE;
        for (int step = lane; step < FV510_STEPS; step += 32) {
            uint16_t st = fv510_tile_step_state(tile, rate, nb, nbits, step);
            uint16_t sc = fv510_scramble_state(st);
            const int8_t *base = s_lut + ((sc & 0x3FFu) << 2);
            const int rot = (sc >> 14) & 3;
            const uint32_t sg = (sc >> 10) & 0xFu;

            float v0 = static_cast<float>(base[rot & 3]) * scale;
            float v1 = static_cast<float>(base[(rot + 1) & 3]) * scale;
            float v2 = static_cast<float>(base[(rot + 2) & 3]) * scale;
            float v3 = static_cast<float>(base[(rot + 3) & 3]) * scale;
            if (sg & 1u) v0 = -v0;
            if (sg & 2u) v1 = -v1;
            if (sg & 4u) v2 = -v2;
            if (sg & 8u) v3 = -v3;

            __nv_bfloat16 *dp = dst_tile + (step << 2);
            dp[0] = __float2bfloat16(v0);
            dp[1] = __float2bfloat16(v1);
            dp[2] = __float2bfloat16(v2);
            dp[3] = __float2bfloat16(v3);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Neutrino-2 tiered head gather: [y4 | y3 | y_tail | y_rest] -> out [M, vocab]
// ---------------------------------------------------------------------------
__global__ void neutrino_head_gather_f32_kernel(
    const float *__restrict__ y4,
    const float *__restrict__ y3,
    const float *__restrict__ y_tail,
    const float *__restrict__ y_rest,
    const uint32_t *__restrict__ nf_pos,
    float *__restrict__ out,
    int num_rows,
    int vocab,
    int n4,
    int n3,
    int n_tail,
    int n_rest
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_rows * vocab;
    if (idx >= total) return;
    const int m = idx / vocab;
    const int v = idx - m * vocab;
    const int p = static_cast<int>(nf_pos[v]);
    float val;
    if (p < n4) {
        val = y4[static_cast<size_t>(m) * n4 + p];
    } else if (p < n4 + n3) {
        val = y3[static_cast<size_t>(m) * n3 + (p - n4)];
    } else if (p < n4 + n3 + n_tail) {
        val = y_tail[static_cast<size_t>(m) * n_tail + (p - n4 - n3)];
    } else {
        val = y_rest[static_cast<size_t>(m) * n_rest + (p - n4 - n3 - n_tail)];
    }
    out[idx] = val;
}

// ---------------------------------------------------------------------------
// 6. GPU-accelerated two-pass tail-biting beam-Viterbi FV510 tile encoder
//    - fv510_row_rms_f32_kernel: 1 warp per row -> row_rms[r], zeros dot_wq/dot_qq
//    - fv510_viterbi_encode_tiles_kernel: 1 warp per 576-weight tile (beam_width <= 8)
// ---------------------------------------------------------------------------
__global__ void fv510_row_rms_f32_kernel(
    const float *__restrict__ w_rot,
    float *__restrict__ row_rms,
    float *__restrict__ row_dot_wq,
    float *__restrict__ row_dot_qq,
    int rows,
    int in_padded
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (r >= rows) return;

    const float *row = w_rot + static_cast<size_t>(r) * in_padded;
    float sum_sq = 0.0f;
    const int vec_n = in_padded >> 2;
    const float4 *row4 = reinterpret_cast<const float4 *>(row);
    for (int i = lane; i < vec_n; i += 32) {
        float4 v = row4[i];
        sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) {
        row_rms[r] = sqrtf(sum_sq / static_cast<float>(in_padded));
        row_dot_wq[r] = 0.0f;
        row_dot_qq[r] = 0.0f;
    }
}

__device__ __forceinline__ uint16_t fv510_run_beam_pass_warp(
    const float *__restrict__ w_tile,
    float inv_rms,
    int rate,
    int beam_width,
    uint16_t init_state,
    bool constrain_tail,
    const int8_t *__restrict__ s_lut,
    uint16_t *__restrict__ my_back
) {
    const int lane = threadIdx.x & 31;
    const int n_sym = 1 << rate;
    const uint16_t sym_mask = static_cast<uint16_t>(n_sym - 1);

    float beam_cost[8];
    uint16_t beam_state[8];
    beam_cost[0] = 0.0f;
    beam_state[0] = init_state;
    int beam_len = 1;

    for (int t = 0; t < FV510_STEPS; ++t) {
        const float4 tv = *reinterpret_cast<const float4 *>(w_tile + (t << 2));
        const float t0 = tv.x * inv_rms;
        const float t1 = tv.y * inv_rms;
        const float t2 = tv.z * inv_rms;
        const float t3 = tv.w * inv_rms;

        const int bits_after = (FV510_STEPS - 1 - t) * rate;
        int fixed_bits = 0;
        if (constrain_tail && bits_after < 16) {
            fixed_bits = 16 - bits_after;
            if (fixed_bits > rate) fixed_bits = rate;
        }
        const int free_count = 1 << (rate - fixed_bits);
        const uint16_t fixed_mask = static_cast<uint16_t>((1 << fixed_bits) - 1);
        const uint16_t fixed_low = (fixed_bits > 0)
            ? static_cast<uint16_t>((init_state >> bits_after) & fixed_mask)
            : 0u;
        const uint8_t forced_sym = (fixed_bits == rate)
            ? static_cast<uint8_t>((init_state >> bits_after) & sym_mask)
            : 0u;

        // Each lane tracks its local top-4 candidates across its slice of (p_idx, sym).
        float c[4] = {1e38f, 1e38f, 1e38f, 1e38f};
        uint16_t st[4] = {0, 0, 0, 0};
        uint16_t meta[4] = {0, 0, 0, 0};

        const int total_cands = beam_len * free_count;
        for (int idx = lane; idx < total_cands; idx += 32) {
            const int p_idx = idx / free_count;
            const int hi = idx - p_idx * free_count;
            const uint8_t sym = (fixed_bits == rate)
                ? forced_sym
                : static_cast<uint8_t>((hi << fixed_bits) | fixed_low);
            const uint16_t next_state =
                static_cast<uint16_t>((beam_state[p_idx] << rate) | static_cast<uint16_t>(sym));
            const uint16_t sc = fv510_scramble_state(next_state);
            const int8_t *base = s_lut + ((sc & 0x3FFu) << 2);
            const int rot = (sc >> 14) & 3;
            const uint32_t sg = (sc >> 10) & 0xFu;

            float v0 = static_cast<float>(base[rot & 3]) * FV510_INV_CB_SCALE;
            float v1 = static_cast<float>(base[(rot + 1) & 3]) * FV510_INV_CB_SCALE;
            float v2 = static_cast<float>(base[(rot + 2) & 3]) * FV510_INV_CB_SCALE;
            float v3 = static_cast<float>(base[(rot + 3) & 3]) * FV510_INV_CB_SCALE;
            if (sg & 1u) v0 = -v0;
            if (sg & 2u) v1 = -v1;
            if (sg & 4u) v2 = -v2;
            if (sg & 8u) v3 = -v3;

            const float d0 = v0 - t0;
            const float d1 = v1 - t1;
            const float d2 = v2 - t2;
            const float d3 = v3 - t3;
            const float cost = beam_cost[p_idx] + (d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3);

            if (cost < c[3]) {
                const uint16_t m = static_cast<uint16_t>((p_idx << 8) | sym);
                int pos = 3;
                while (pos > 0 && cost < c[pos - 1]) {
                    c[pos] = c[pos - 1];
                    st[pos] = st[pos - 1];
                    meta[pos] = meta[pos - 1];
                    --pos;
                }
                c[pos] = cost;
                st[pos] = next_state;
                meta[pos] = m;
            }
        }

        // Extract top `beam_width` unique states across all 32 lanes.
        float next_cost[8];
        uint16_t next_state_arr[8];
        int new_len = 0;
        const int row_base = t * 8;

        for (int slot = 0; slot < beam_width; ++slot) {
            float best_c = c[0];
            int best_l = lane;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float oc = __shfl_xor_sync(0xFFFFFFFFu, best_c, off);
                int ol = __shfl_xor_sync(0xFFFFFFFFu, best_l, off);
                if (oc < best_c || (oc == best_c && ol < best_l)) {
                    best_c = oc;
                    best_l = ol;
                }
            }
            if (best_c >= 1e30f) break;
            const uint16_t win_st = static_cast<uint16_t>(
                __shfl_sync(0xFFFFFFFFu, static_cast<unsigned>(st[0]), best_l)
            );
            const uint16_t win_meta = static_cast<uint16_t>(
                __shfl_sync(0xFFFFFFFFu, static_cast<unsigned>(meta[0]), best_l)
            );
            next_cost[new_len] = best_c;
            next_state_arr[new_len] = win_st;
            if (lane == 0) {
                my_back[row_base + new_len] = win_meta;
            }
            ++new_len;

            // Remove any duplicate state == win_st from each lane's local top-4.
            int dst = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (c[j] < 1e30f && st[j] != win_st) {
                    c[dst] = c[j];
                    st[dst] = st[j];
                    meta[dst] = meta[j];
                    ++dst;
                }
            }
            for (int j = dst; j < 4; ++j) {
                c[j] = 1e38f;
                st[j] = 0;
                meta[j] = 0;
            }
        }

        beam_len = new_len;
        for (int s = 0; s < new_len; ++s) {
            beam_cost[s] = next_cost[s];
            beam_state[s] = next_state_arr[s];
        }
    }
    return beam_state[0];
}

__global__ void fv510_viterbi_encode_tiles_kernel(
    const float *__restrict__ w_rot,
    const float *__restrict__ row_rms,
    const int8_t *__restrict__ lut_i8,
    uint8_t *__restrict__ out_tiles,
    float *__restrict__ row_dot_wq,
    float *__restrict__ row_dot_qq,
    int rows,
    int tiles_per_row,
    int in_padded,
    int rate,
    int beam_width
) {
    __shared__ int8_t s_lut[4096];
    __shared__ uint16_t s_back[WARPS_PER_BLOCK][FV510_STEPS * 8];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        s_lut[i] = lut_i8[i];
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tile_idx = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int total_tiles = rows * tiles_per_row;
    if (tile_idx >= total_tiles) return;

    const int r = tile_idx / tiles_per_row;
    const int ti = tile_idx - r * tiles_per_row;
    const int nb = 18 * rate;
    const int nbits = nb * 8;
    uint8_t *tile_out = out_tiles + static_cast<size_t>(tile_idx) * nb;

    const float rms = row_rms[r];
    if (rms < 1e-12f) {
        for (int bi = lane; bi < nb; bi += 32) {
            tile_out[bi] = 0u;
        }
        return;
    }

    const float inv_rms = 1.0f / rms;
    const float *w_tile = w_rot + static_cast<size_t>(r) * in_padded + static_cast<size_t>(ti) * FV510_TILE;
    uint16_t *my_back = s_back[warp_id];

    // Pass 1: unconstrained to find tail-biting ring state
    const uint16_t tail_state = fv510_run_beam_pass_warp(
        w_tile, inv_rms, rate, beam_width, 0u, false, s_lut, my_back
    );
    // Pass 2: constrained to start & end at tail_state
    fv510_run_beam_pass_warp(
        w_tile, inv_rms, rate, beam_width, tail_state, true, s_lut, my_back
    );

    // Zero output tile bytes across all 32 lanes
    for (int bi = lane; bi < nb; bi += 32) {
        tile_out[bi] = 0u;
    }
    __syncwarp();

    // Lane 0 backtracks 144 steps and packs MSB-first circular bit string
    if (lane == 0) {
        uint8_t syms[FV510_STEPS];
        int cur = 0;
        for (int t = FV510_STEPS - 1; t >= 0; --t) {
            const uint16_t bp = my_back[t * 8 + cur];
            syms[t] = static_cast<uint8_t>(bp & 0xFFu);
            cur = static_cast<int>(bp >> 8);
        }
        int bit_pos = 0;
        for (int t = 0; t < FV510_STEPS; ++t) {
            const uint8_t sym = syms[t];
            for (int sh = rate - 1; sh >= 0; --sh) {
                if ((sym >> sh) & 1u) {
                    tile_out[bit_pos >> 3] |= static_cast<uint8_t>(1u << (7 - (bit_pos & 7)));
                }
                ++bit_pos;
            }
        }
    }
    __syncwarp();

    // All 32 lanes compute exact least-squares dot_wq & dot_qq for alpha refit
    float dot_wq = 0.0f;
    float dot_qq = 0.0f;
    for (int step = lane; step < FV510_STEPS; step += 32) {
        const uint16_t st = fv510_tile_step_state(tile_out, rate, nb, nbits, step);
        const uint16_t sc = fv510_scramble_state(st);
        const int8_t *base = s_lut + ((sc & 0x3FFu) << 2);
        const int rot = (sc >> 14) & 3;
        const uint32_t sg = (sc >> 10) & 0xFu;

        float v0 = static_cast<float>(base[rot & 3]) * FV510_INV_CB_SCALE;
        float v1 = static_cast<float>(base[(rot + 1) & 3]) * FV510_INV_CB_SCALE;
        float v2 = static_cast<float>(base[(rot + 2) & 3]) * FV510_INV_CB_SCALE;
        float v3 = static_cast<float>(base[(rot + 3) & 3]) * FV510_INV_CB_SCALE;
        if (sg & 1u) v0 = -v0;
        if (sg & 2u) v1 = -v1;
        if (sg & 4u) v2 = -v2;
        if (sg & 8u) v3 = -v3;

        const float4 wv = *reinterpret_cast<const float4 *>(w_tile + (step << 2));
        dot_wq += wv.x * v0 + wv.y * v1 + wv.z * v2 + wv.w * v3;
        dot_qq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    }
    dot_wq = warp_reduce_sum(dot_wq);
    dot_qq = warp_reduce_sum(dot_qq);
    if (lane == 0) {
        atomicAdd(row_dot_wq + r, dot_wq);
        atomicAdd(row_dot_qq + r, dot_qq);
    }
}

extern "C" {

void fv510_rotate_f32(
    const float *src,
    float *dst,
    const float *signs,
    const float *q_mat,
    int num_rows,
    int in_features,
    int had_size,
    int q_size,
    cudaStream_t stream
) {
    if (num_rows <= 0) return;
    const int n = had_size * q_size;
    const int threads = (n >= 256) ? 256 : 128;
    const size_t smem_bytes = static_cast<size_t>(n) * sizeof(float);
    fv510_rotate_f32_kernel<<<num_rows, threads, smem_bytes, stream>>>(
        src, dst, signs, q_mat, in_features, had_size, q_size
    );
}

void fv510_tb_gemv_f32(
    const float *x_rot,
    const uint8_t *tiles,
    const float *alphas,
    const int8_t *lut_i8,
    float *out,
    int num_rows,
    int rows,
    int in_padded,
    int rate,
    cudaStream_t stream
) {
    if (num_rows <= 0 || rows <= 0) return;
    if (num_rows == 1) {
        dim3 grid((rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, 1);
        fv510_tb_gemm_f32_kernel<1><<<grid, BLOCK_THREADS, 0, stream>>>(
            x_rot, tiles, alphas, lut_i8, out, num_rows, rows, in_padded, rate
        );
    } else {
        dim3 grid((rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, (num_rows + 7) / 8);
        fv510_tb_gemm_f32_kernel<8><<<grid, BLOCK_THREADS, 0, stream>>>(
            x_rot, tiles, alphas, lut_i8, out, num_rows, rows, in_padded, rate
        );
    }
}

void fv510_tb_gather_gemv_f32(
    const float *x_rot,
    const uint32_t *indices,
    const uint8_t *tiles,
    const uint8_t *rates,
    const uint32_t *expert_offsets,
    const float *alphas,
    const int8_t *lut_i8,
    const float *bias,
    float *out,
    int total_pairs,
    int out_features,
    int in_padded,
    int topk,
    int x_has_topk,
    cudaStream_t stream
) {
    if (total_pairs <= 0 || out_features <= 0) return;
    dim3 grid((out_features + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, total_pairs);
    fv510_tb_gather_gemv_f32_kernel<<<grid, BLOCK_THREADS, 0, stream>>>(
        x_rot, indices, tiles, rates, expert_offsets, alphas, lut_i8, bias, out,
        out_features, in_padded, topk, x_has_topk
    );
}

void fv510_tb_grouped_gemm_f32(
    const float *x_rot,
    const uint32_t *indices,
    uint32_t *counts_scratch,
    uint32_t *offsets_scratch,
    uint32_t *sorted_pairs_scratch,
    const uint8_t *tiles,
    const uint8_t *rates,
    const uint32_t *expert_offsets,
    const float *alphas,
    const int8_t *lut_i8,
    const float *bias,
    float *out,
    int total_pairs,
    int num_experts,
    int out_features,
    int in_padded,
    int topk,
    int x_has_topk,
    cudaStream_t stream
) {
    if (total_pairs <= 0 || out_features <= 0 || num_experts <= 0) return;
    cudaMemsetAsync(counts_scratch, 0, static_cast<size_t>(num_experts) * sizeof(uint32_t), stream);
    const int threads = 256;
    const int blocks = (total_pairs + threads - 1) / threads;
    fv510_count_experts_kernel<<<blocks, threads, 0, stream>>>(indices, counts_scratch, total_pairs);
    fv510_prefix_sum_experts_kernel<<<1, 1, 0, stream>>>(counts_scratch, offsets_scratch, num_experts);
    fv510_scatter_experts_kernel<<<blocks, threads, 0, stream>>>(
        indices, counts_scratch, sorted_pairs_scratch, total_pairs
    );
#if defined(__CUDA_ARCH__)
    // Host-side dispatch below uses SM80+ WMMA when compiled for >= sm_80;
#endif
    if (total_pairs >= num_experts * 4) {
        dim3 grid((out_features + 16 * WARPS_PER_BLOCK - 1) / (16 * WARPS_PER_BLOCK), num_experts);
        fv510_tb_grouped_wmma_f16_kernel<<<grid, BLOCK_THREADS, 0, stream>>>(
            x_rot, offsets_scratch, sorted_pairs_scratch, tiles, rates, expert_offsets,
            alphas, lut_i8, bias, out, out_features, in_padded, topk, x_has_topk
        );
    } else {
        dim3 grid((out_features + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, num_experts);
        fv510_tb_grouped_gemm_f32_kernel<<<grid, BLOCK_THREADS, 0, stream>>>(
            x_rot, offsets_scratch, sorted_pairs_scratch, tiles, rates, expert_offsets,
            alphas, lut_i8, bias, out, out_features, in_padded, topk, x_has_topk
        );
    }
}

void neutrino_nf_gemv_f32(
    const float *x_rot,
    const uint32_t *nf_data,
    const int32_t *nf_table,
    float *out,
    int num_rows,
    int rows,
    int cols,
    int groups,
    int stride,
    int group_size,
    int bits,
    cudaStream_t stream
) {
    if (num_rows <= 0 || rows <= 0) return;
    const int blocks_32 = (rows + 31) / 32;
    if (num_rows == 1) {
        dim3 grid(blocks_32, 1);
        neutrino_nf_gemm_f32_kernel<1><<<grid, BLOCK_THREADS, 0, stream>>>(
            x_rot, nf_data, nf_table, out, num_rows, rows, cols, groups, stride, group_size, bits
        );
    } else {
        dim3 grid(blocks_32, (num_rows + 7) / 8);
        neutrino_nf_gemm_f32_kernel<8><<<grid, BLOCK_THREADS, 0, stream>>>(
            x_rot, nf_data, nf_table, out, num_rows, rows, cols, groups, stride, group_size, bits
        );
    }
}

void neutrino_nf_dequant_bf16(
    const uint32_t *nf_data,
    const int32_t *nf_table,
    __nv_bfloat16 *out_w,
    int rows,
    int cols,
    int groups,
    int stride,
    int group_size,
    int bits,
    cudaStream_t stream
) {
    if (rows <= 0 || groups <= 0) return;
    const int blocks_32 = (rows + 31) / 32;
    const int grid_x = (blocks_32 + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    dim3 grid(grid_x, groups);
    neutrino_nf_dequant_bf16_kernel<<<grid, BLOCK_THREADS, 0, stream>>>(
        nf_data, nf_table, out_w, rows, cols, groups, stride, group_size, bits
    );
}

void fv510_tb_dequant_bf16(
    const uint8_t *tiles,
    const float *alphas,
    const int8_t *lut_i8,
    __nv_bfloat16 *out_w,
    int rows,
    int in_padded,
    int rate,
    cudaStream_t stream
) {
    if (rows <= 0) return;
    dim3 grid((rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    fv510_tb_dequant_bf16_kernel<<<grid, BLOCK_THREADS, 0, stream>>>(
        tiles, alphas, lut_i8, out_w, rows, in_padded, rate
    );
}

void neutrino_head_gather_f32(
    const float *y4,
    const float *y3,
    const float *y_tail,
    const float *y_rest,
    const uint32_t *nf_pos,
    float *out,
    int num_rows,
    int vocab,
    int n4,
    int n3,
    int n_tail,
    int n_rest,
    cudaStream_t stream
) {
    const int total = num_rows * vocab;
    if (total <= 0) return;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    neutrino_head_gather_f32_kernel<<<blocks, threads, 0, stream>>>(
        y4, y3, y_tail, y_rest, nf_pos, out, num_rows, vocab, n4, n3, n_tail, n_rest
    );
}

void fv510_viterbi_encode_f32(
    const float *w_rot,
    const int8_t *lut_i8,
    float *row_rms,
    float *row_dot_wq,
    float *row_dot_qq,
    uint8_t *out_tiles,
    int rows,
    int in_padded,
    int rate,
    int beam_width,
    cudaStream_t stream
) {
    if (rows <= 0 || in_padded <= 0) return;
    const int tiles_per_row = in_padded / FV510_TILE;
    const int total_tiles = rows * tiles_per_row;
    const int rms_blocks = (rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    fv510_row_rms_f32_kernel<<<rms_blocks, BLOCK_THREADS, 0, stream>>>(
        w_rot, row_rms, row_dot_wq, row_dot_qq, rows, in_padded
    );
    const int tile_blocks = (total_tiles + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    fv510_viterbi_encode_tiles_kernel<<<tile_blocks, BLOCK_THREADS, 0, stream>>>(
        w_rot, row_rms, lut_i8, out_tiles, row_dot_wq, row_dot_qq,
        rows, tiles_per_row, in_padded, rate, beam_width
    );
}

} // extern "C"

// Native CUDA kernels for FV510 tail-biting trellis quantization and Neutrino-2 packed NF/TB GGUFs:
//   - fv510_rotate_f32:       R = diag(s) (Q^T kron H) input rotation in shared memory
//   - fv510_tb_gemv_f32:      2D FV510 / Neutrino tail trellis GEMV (rates 4..=8)
//   - fv510_tb_gather_gemv_f32: 3D stacked MoE expert gather trellis GEMV
//   - neutrino_nf_gemv_f32:   Neutrino-2 3/4/5-bit normal-float GEMV
//   - neutrino_head_gather_f32: Tiered Neutrino-2 lm_head permutation gather

#include <cuda_fp16.h>
#include <cuda_runtime.h>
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

    float acc[BM];
#pragma unroll
    for (int bm = 0; bm < BM; ++bm) acc[bm] = 0.0f;

    for (int ti = 0; ti < tiles_per_row; ++ti) {
        const uint8_t *tile = row_tiles + ti * nb;
        for (int step = lane; step < FV510_STEPS; step += 32) {
            uint16_t st = fv510_tile_step_state(tile, rate, nb, nbits, step);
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
                    const float *xp = x_rot + static_cast<size_t>(m0 + bm) * in_padded + col_off;
                    acc[bm] += v0 * xp[0] + v1 * xp[1] + v2 * xp[2] + v3 * xp[3];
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

    float acc = 0.0f;
    for (int ti = 0; ti < tiles_per_row; ++ti) {
        const uint8_t *tile = row_tiles + ti * nb;
        const float *x_tile = x_row + ti * FV510_TILE;
        for (int step = lane; step < FV510_STEPS; step += 32) {
            uint16_t st = fv510_tile_step_state(tile, rate, nb, nbits, step);
            uint16_t sc = fv510_scramble_state(st);
            const int8_t *base = s_lut + ((sc & 0x3FFu) << 2);
            const int rot = (sc >> 14) & 3;
            const uint32_t sg = (sc >> 10) & 0xFu;
            const float *xp = x_tile + (step << 2);

            float v0 = static_cast<float>(base[rot & 3]);
            float v1 = static_cast<float>(base[(rot + 1) & 3]);
            float v2 = static_cast<float>(base[(rot + 2) & 3]);
            float v3 = static_cast<float>(base[(rot + 3) & 3]);
            if (sg & 1u) v0 = -v0;
            if (sg & 2u) v1 = -v1;
            if (sg & 4u) v2 = -v2;
            if (sg & 8u) v3 = -v3;

            acc += v0 * xp[0] + v1 * xp[1] + v2 * xp[2] + v3 * xp[3];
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
            const uint8_t *tile = row_tiles + ti * nb;
            for (int step = lane; step < FV510_STEPS; step += 32) {
                uint16_t st = fv510_tile_step_state(tile, rate, nb, nbits, step);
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
                        const float *xp = x_rot + static_cast<size_t>(x_ids[bm]) * in_padded + col_off;
                        acc[bm] += v0 * xp[0] + v1 * xp[1] + v2 * xp[2] + v3 * xp[3];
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
// 4. Neutrino-2 3/4/5-bit NF GEMV/GEMM (BM=8 register tiling for prefill)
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
    for (int i = threadIdx.x; i < NF_TABLE_LEN; i += blockDim.x) {
        s_table[i] = nf_table[i];
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int m0 = blockIdx.y * BM;
    if (row >= rows || m0 >= num_rows) return;

    const int m_cnt = (m0 + BM <= num_rows) ? BM : (num_rows - m0);
    const int b = row >> 5;
    const int r = row & 31;
    const int pair_off = (bits == 3) ? 0 : ((bits == 4) ? 64 : 320);
    const float inv_f = __int_as_float(s_table[NF_FACTORS_OFF + (bits - 3)]);
    const uint64_t mask = (1ULL << (2 * bits)) - 1ULL;
    const int chunks_per_group = group_size >> 5;
    const int total_chunks = groups * chunks_per_group;

    float acc[BM];
#pragma unroll
    for (int bm = 0; bm < BM; ++bm) acc[bm] = 0.0f;

    for (int ch = lane; ch < total_chunks; ch += 32) {
        const int g = ch / chunks_per_group;
        const int c = ch - g * chunks_per_group;
        const size_t base = (static_cast<size_t>(b) * groups + g) * stride;
        const uint32_t sc_word = nf_data[base + (r >> 1)];
        const uint16_t sc_bits = (r & 1) ? static_cast<uint16_t>(sc_word >> 16)
                                         : static_cast<uint16_t>(sc_word & 0xFFFFu);
        const float scale = __half2float(__ushort_as_half(sc_bits)) * inv_f;

        uint32_t w[5];
        const size_t c_base = base + 16 + static_cast<size_t>(c) * bits * 32;
        for (int k = 0; k < bits; ++k) {
            w[k] = nf_data[c_base + static_cast<size_t>(k) * 32 + r];
        }

        const size_t col_off = static_cast<size_t>(g) * group_size + (static_cast<size_t>(c) << 5);
        float chunk_acc[BM];
#pragma unroll
        for (int bm = 0; bm < BM; ++bm) chunk_acc[bm] = 0.0f;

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
                    chunk_acc[bm] += v0 * xp[2 * p] + v1 * xp[2 * p + 1];
                }
            }
        }
#pragma unroll
        for (int bm = 0; bm < BM; ++bm) {
            if (bm < m_cnt) {
                acc[bm] += chunk_acc[bm] * scale;
            }
        }
    }

#pragma unroll
    for (int bm = 0; bm < BM; ++bm) {
        if (bm < m_cnt) {
            float sum = warp_reduce_sum(acc[bm]);
            if (lane == 0) {
                out[static_cast<size_t>(m0 + bm) * rows + row] = sum;
            }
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
    dim3 grid((out_features + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, num_experts);
    fv510_tb_grouped_gemm_f32_kernel<<<grid, BLOCK_THREADS, 0, stream>>>(
        x_rot, offsets_scratch, sorted_pairs_scratch, tiles, rates, expert_offsets,
        alphas, lut_i8, bias, out, out_features, in_padded, topk, x_has_topk
    );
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
    if (num_rows == 1) {
        dim3 grid((rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, 1);
        neutrino_nf_gemm_f32_kernel<1><<<grid, BLOCK_THREADS, 0, stream>>>(
            x_rot, nf_data, nf_table, out, num_rows, rows, cols, groups, stride, group_size, bits
        );
    } else {
        dim3 grid((rows + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, (num_rows + 7) / 8);
        neutrino_nf_gemm_f32_kernel<8><<<grid, BLOCK_THREADS, 0, stream>>>(
            x_rot, nf_data, nf_table, out, num_rows, rows, cols, groups, stride, group_size, bits
        );
    }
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

} // extern "C"

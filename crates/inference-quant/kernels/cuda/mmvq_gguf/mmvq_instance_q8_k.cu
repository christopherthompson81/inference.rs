#include "mmvq_gguf.cuh"

MMVQ_PLAIN_BATCH_SET(q8_k, block_q8_K, QK_K, QI8_K, VDR_Q8_K_Q8_1_MMVQ,
                     vec_dot_q8_K_q8_1)
MMVQ_LAUNCHER_PLAIN(q8_k, bf16, __nv_bfloat16)
MMVQ_LAUNCHER_PLAIN(q8_k, f16, half)
MMVQ_LAUNCHER_PLAIN(q8_k, f32, float)

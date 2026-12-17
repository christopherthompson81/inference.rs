#include "mmvq_gguf.cuh"

MMVQ_PLAIN_BATCH_SET(q8_1, block_q8_1, QK8_1, QI8_1, VDR_Q8_1_Q8_1_MMVQ,
                     vec_dot_q8_1_q8_1)
MMVQ_LAUNCHER_PLAIN(q8_1, bf16, __nv_bfloat16)
MMVQ_LAUNCHER_PLAIN(q8_1, f16, half)
MMVQ_LAUNCHER_PLAIN(q8_1, f32, float)

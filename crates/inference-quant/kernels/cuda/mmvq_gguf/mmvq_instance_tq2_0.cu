#include "mmvq_gguf.cuh"

MMVQ_PLAIN_BATCH_SET(tq2_0, block_tq2_0, QK_K, QI_TQ2_0, VDR_TQ2_0_Q8_1_MMVQ, vec_dot_tq2_0_q8_1)
MMVQ_LAUNCHER_PLAIN(tq2_0, bf16, __nv_bfloat16)
MMVQ_LAUNCHER_PLAIN(tq2_0, f16, half)
MMVQ_LAUNCHER_PLAIN(tq2_0, f32, float)
DEQUANTIZE_LOW_BIT_LAUNCHER(tq2_0, QK_K, bf16, __nv_bfloat16)
DEQUANTIZE_LOW_BIT_LAUNCHER(tq2_0, QK_K, f16, half)
DEQUANTIZE_LOW_BIT_LAUNCHER(tq2_0, QK_K, f32, float)

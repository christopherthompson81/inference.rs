#include "mmvq_gguf.cuh"

MMVQ_PLAIN_BATCH_SET(mxfp4, block_mxfp4, QK_MXFP4, QI_MXFP4, VDR_MXFP4_Q8_1_MMVQ,
                     vec_dot_mxfp4_q8_1)
MMVQ_LAUNCHER_PLAIN(mxfp4, bf16, __nv_bfloat16)
MMVQ_LAUNCHER_PLAIN(mxfp4, f16, half)
MMVQ_LAUNCHER_PLAIN(mxfp4, f32, float)
DEQUANTIZE_MXFP4_LAUNCHER(bf16, __nv_bfloat16)
DEQUANTIZE_MXFP4_LAUNCHER(f16, half)
DEQUANTIZE_MXFP4_LAUNCHER(f32, float)

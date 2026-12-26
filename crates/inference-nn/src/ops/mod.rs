use std::sync::Arc;

use inference_tensor::{D, DType, Result, Tensor, shape::Dim};

#[cfg(feature = "cuda")]
use crate::cuda::ffi;
use crate::layers::Activation;
#[cfg(feature = "cuda")]
use inference_tensor::Shape;

#[cfg(feature = "cuda")]
const CUDA_TOPK_CHUNK_SIZE: usize = 2048;
#[cfg(feature = "cuda")]
pub const CUDA_TOPK_MAX_EXACT_PACKED_VOCAB: usize = (1 << 24) + 1;
#[cfg(feature = "cuda")]
const CUDA_TOPK_MAX_GRID_Y: usize = 65_535;
#[cfg(feature = "cuda")]
pub const CUDA_TOPK_MAX_K: usize = 128;
#[cfg(feature = "cuda")]
const CUDA_TOPK_MAX_STAGE2_CANDIDATES: usize = 47 * 1024;
#[cfg(feature = "cuda")]
pub const CUDA_CATEGORICAL_PACKED_WIDTH: usize = 2;
#[cfg(feature = "cuda")]
pub const CUDA_TOP1_PACKED_WIDTH: usize = 2;
#[cfg(feature = "cuda")]
pub const CUDA_TOP1_INVALID_TOKEN: u32 = u32::MAX;
#[cfg(feature = "cuda")]
const CUDA_ASYNC_TOKEN_RING_SLOTS: usize = 2;
#[cfg(feature = "cuda")]
pub const CUDA_TOPK_SAMPLING_PARAM_WIDTH: usize = 5;
#[cfg(feature = "cuda")]
pub const CUDA_DFLASH_SELECTOR_MAX_K: usize = 128;
#[cfg(all(feature = "cuda", test))]
const CUDA_DFLASH_SELECTOR_INVALID_TOKEN: u32 = u32::MAX;
#[cfg(feature = "cuda")]
const CUDA_DFLASH_SELECTOR_F32: i32 = 0;
#[cfg(feature = "cuda")]
const CUDA_DFLASH_SELECTOR_BF16: i32 = 1;

// the kernel keeps a row of scores in a block's shared memory, and a longer one fails without an error
#[cfg(feature = "cuda")]
const CUDA_TOPK_MAX_COLUMNS: usize = 8192;

#[cfg(feature = "cuda")]
pub fn cuda_topk_ranked_packed_max_k(vocab: usize) -> Option<usize> {
    if vocab == 0 || vocab > CUDA_TOPK_MAX_EXACT_PACKED_VOCAB {
        return None;
    }
    let chunks = vocab.div_ceil(CUDA_TOPK_CHUNK_SIZE);
    let workspace_bound = CUDA_TOPK_MAX_STAGE2_CANDIDATES.checked_div(chunks)?;
    let max_k = vocab.min(CUDA_TOPK_MAX_K).min(workspace_bound);
    (max_k > 0).then_some(max_k)
}

mod topk;
pub use topk::*;
mod moe_router;
pub use moe_router::*;
#[cfg(any(feature = "cuda", feature = "metal"))]
mod topk_logits;
#[cfg(any(feature = "cuda", feature = "metal"))]
pub use topk_logits::*;
#[cfg(feature = "cuda")]
mod dflash_select;
#[cfg(feature = "cuda")]
pub use dflash_select::*;
#[cfg(feature = "cuda")]
mod top1;
#[cfg(feature = "cuda")]
pub use top1::*;
#[cfg(feature = "cuda")]
mod topk_sampling;
#[cfg(feature = "cuda")]
pub use topk_sampling::*;
#[cfg(any(feature = "cuda", feature = "metal"))]
mod logit_processing;
#[cfg(any(feature = "cuda", feature = "metal"))]
pub use logit_processing::*;
mod norm;
pub use norm::*;
mod ssm_cpu;
pub use ssm_cpu::*;
mod rwkv;
pub use rwkv::*;
mod kda;
pub use kda::*;
#[cfg(feature = "cuda")]
mod rope;
#[cfg(feature = "cuda")]
pub use rope::*;
mod tensor_traits;
pub use tensor_traits::*;
mod projection;
pub use projection::*;

#[cfg(test)]
mod tests;

//! llama.cpp's FlashAttention kernels (`ggml-cuda/fattn*`): mma, tile and vector variants behind one entry point.

#[cfg(feature = "cuda")]
mod cuda;

#[cfg(feature = "cuda")]
pub use cuda::ensure_kernels_loaded;
#[cfg(feature = "cuda")]
pub use cuda::{
    causal_mask, flash_attn, flash_attn_paged, flash_attn_paged_varlen, flash_attn_varlen,
    mma_available, narrow_values_supported, paged_causal_mask, paged_kv_len, paged_shape_supported,
    supported, supported_paged, supported_paged_varlen, supported_varlen, varlen_causal_mask,
    varlen_kv_len,
};

/// Options for `flash_attn` beyond the operands.
#[derive(Debug, Clone, Default)]
pub struct FattnOptions {
    /// Applied to `q @ k^T` before the softmax.
    pub scale: f32,
    /// `softcap * tanh(x / softcap)` on the scores; 0 disables it.
    pub softcap: f32,
    /// Additive f16 mask `(batch | 1, seq_q, seq_kv)`; `-inf` hides a position. `causal` needs no tensor.
    pub mask: Option<inference_tensor::Tensor>,
    /// Per-head f32 attention sinks `(n_head,)`: an extra logit that takes softmax mass but contributes no value.
    pub sinks: Option<inference_tensor::Tensor>,
    /// Dequantization scales of fp8 e4m3 K and V (`x * scale`); `None` is 1.0.
    pub kv_scales: Option<KvScales>,
    /// Paged u8 K/V caches in the quantized row format (`inference_paged_attn::kv_quant`): groups of 32
    /// Hadamard-rotated values at these bits. The caller rotates Q by the same transform first, and the result after.
    pub kv_bits: Option<KvBits>,
    /// Causal masking without a mask tensor: each sequence's queries are its last positions, so every sequence needs
    /// at least as many keys as queries (a sequence with no visible key comes out NaN). Excludes `mask`. Runs on the
    /// mma kernel, except a single query with no window, which needs no mask at all.
    pub causal: bool,
    /// Each query sees only the `window_left` keys before it (FA2's `window_size_left`), and with `causal` none
    /// after; tiles wholly before the window are still computed. Excludes `mask`.
    pub window_left: Option<usize>,
    /// Sum the softmax-weighted values in f32 rather than f16, on the mma kernel's own instances: head dim 64 or 128, no GQA,
    /// an NVIDIA card from Turing on; `supported` is false elsewhere. f16 sums lose precision over a row spread across
    /// many keys and overflow (65504) once a row's values add up past it. f32 accumulation runs the P.V products at
    /// half the f16 rate on GeForce cards: about 1.25x the attention time at head dim 128.
    pub f32_values: bool,
    /// Each query sees only keys in its own chunk of this many absolute positions (Llama 4's chunked attention);
    /// positions count from 0 at a sequence's first row, or as `PagedKv::full_lens` places it. Excludes `mask`.
    pub chunk: Option<usize>,
    /// Excludes `mask`; without `causal` a key after the query is biased up as far as one before it is biased down.
    pub alibi: Option<Alibi>,
}

/// A bias of `-slope * scale * distance` on each head's scores, its slope llama.cpp's `get_alibi_slope`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Alibi {
    pub max_bias: f32,
    pub scale: f32,
    /// A sequence of more keys than this shrinks its distances to this many.
    pub trained: Option<usize>,
}

/// Per-tensor scales of an fp8 K/V cache, in (0, 146]: dequantized values must stay inside f16's range.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KvScales {
    pub k: f32,
    pub v: f32,
}

impl Default for KvScales {
    fn default() -> Self {
        Self { k: 1., v: 1. }
    }
}

/// Bits per value of quantized K and V caches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvBits {
    pub k: u32,
    pub v: u32,
}

/// A paged K/V cache read in place: `(num_blocks, n_head_kv, block_size, head_dim)` blocks, as FlashInfer's HND layout.
#[derive(Debug, Clone, Copy)]
pub struct PagedKv<'a> {
    pub k_cache: &'a inference_tensor::Tensor,
    pub v_cache: &'a inference_tensor::Tensor,
    /// `(batch, max_blocks)` u32: each sequence's blocks in order; entries covering its rows must be `< num_blocks`.
    pub block_table: &'a inference_tensor::Tensor,
    /// `(batch,)` u32: the rows each sequence holds, at least 1 (unused rows read the sequence's first row).
    pub seq_lens: &'a inference_tensor::Tensor,
    /// `(batch,)` u32: each sequence's full length when its table holds only its last `seq_lens` rows (a sliding
    /// window's), so `chunk` sees absolute positions; `None` when the table starts at position 0.
    pub full_lens: Option<&'a inference_tensor::Tensor>,
    /// `(batch,)` u32: keys before each sequence's length here stay visible outside `window_left` (a prompt the
    /// window keeps whole); `None` when the window drops every older key.
    pub keep_lens: Option<&'a inference_tensor::Tensor>,
}

/// Sequences packed along dim 0 of a `(total, heads, dim)` tensor.
#[derive(Debug, Clone, Copy)]
pub struct Packed<'a> {
    /// `(batch + 1,)` u32: sequence `i` holds rows `cu_seqlens[i]..cu_seqlens[i + 1]`, from 0 up to the total. For
    /// K/V every sequence holds at least one row (rows past a sequence's end read its first row).
    pub cu_seqlens: &'a inference_tensor::Tensor,
    /// The longest sequence, at least each sequence's length (it sizes the kernel's grid).
    pub max_len: usize,
}

//! Attention where every position reads every other, for the encoders and denoisers inside speech models.

use inference_nn::attention::{AttentionMask, FlashParams, SdpaParams};
use inference_nn::layers::Sdpa;
use inference_tensor::nn::{Linear, Module};
use inference_tensor::{Result, Tensor};

/// `(batch, steps, heads * head_dim)` as `(batch, heads, steps, head_dim)`.
pub fn split_heads(xs: &Tensor, heads: usize) -> Result<Tensor> {
    let (batch, steps, width) = xs.dims3()?;
    xs.reshape((batch, steps, heads, width / heads))?
        .transpose(1, 2)?
        .contiguous()
}

/// Attends over split heads and joins them again.
pub fn attend(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let (batch, heads, steps, head_dim) = q.dims4()?;
    #[allow(clippy::cast_precision_loss)]
    let params = SdpaParams {
        n_kv_groups: 1,
        sliding_window: None,
        softcap: None,
        softmax_scale: 1.0 / (head_dim as f32).sqrt(),
        sinks: None,
        chunk: None,
    };
    Sdpa.run_attention(
        q,
        k,
        v,
        &AttentionMask::None,
        Some(&FlashParams::empty(false)),
        &params,
    )?
    .transpose(1, 2)?
    .reshape((batch, steps, heads * head_dim))
}

pub struct Attention {
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub out: Linear,
    pub heads: usize,
}

impl Attention {
    /// `xs` reads `from`.
    pub fn forward(&self, xs: &Tensor, from: &Tensor) -> Result<Tensor> {
        let ys = attend(
            &split_heads(&self.q.forward(xs)?, self.heads)?,
            &split_heads(&self.k.forward(from)?, self.heads)?,
            &split_heads(&self.v.forward(from)?, self.heads)?,
        )?;
        self.out.forward(&ys)
    }
}

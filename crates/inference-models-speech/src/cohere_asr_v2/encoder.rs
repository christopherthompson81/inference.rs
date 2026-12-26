//! The encoder: NeMo's convolutional subsampling, then macaron conformer blocks with RMS norms, SwiGLU feed-forwards and
//! rotary attention.

use std::sync::Arc;

use inference_nn::layers::{Activation, Mlp, RmsNorm};
use inference_quant::{QuantMethod, ShardedVarBuilder, linear_b};
use inference_tensor::nn::{Module, VarBuilder, ops};
use inference_tensor::{D, Result, Tensor};

use super::EncoderConfig;
use super::layers::{QkNorm, Rope, swiglu};
use crate::bidirectional::{attend, split_heads};
use crate::parakeet::{self, Depthwise, Subsampling};

struct Attention {
    q: Arc<dyn QuantMethod>,
    k: Arc<dyn QuantMethod>,
    v: Arc<dyn QuantMethod>,
    out: Arc<dyn QuantMethod>,
    norm: QkNorm,
    heads: usize,
}

impl Attention {
    fn new(cfg: &EncoderConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        let linear = |name: &str, bias| linear_b(h, h, bias, &None, vb.pp(name));
        Ok(Self {
            q: linear("linear_q", false)?,
            k: linear("linear_k", false)?,
            v: linear("linear_v", false)?,
            out: linear("linear_out", true)?,
            norm: QkNorm::new(cfg.head_dim(), cfg.rms_norm_eps, &vb)?,
            heads: cfg.num_attention_heads,
        })
    }

    fn forward(&self, xs: &Tensor, rope: &Rope) -> Result<Tensor> {
        let q = split_heads(&self.q.forward(xs)?, self.heads)?;
        let k = split_heads(&self.k.forward(xs)?, self.heads)?;
        let v = split_heads(&self.v.forward(xs)?, self.heads)?;
        let (q, k) = self.norm.rotate(&q, &k, rope, 0)?;
        self.out.forward(&attend(&q, &k, &v)?)
    }
}

struct Convolution {
    expand: Arc<dyn QuantMethod>,
    depthwise: Depthwise,
    project: Arc<dyn QuantMethod>,
}

impl Convolution {
    fn new(cfg: &EncoderConfig, vb: ShardedVarBuilder, dense: VarBuilder) -> Result<Self> {
        let h = cfg.hidden_size;
        // folded in f32, where the checkpoint's 16-bit statistics lose nothing
        let full = dense.to_dtype(inference_tensor::DType::F32);
        let conv = full.pp("depthwise_conv");
        let depthwise = Depthwise::new(
            conv.get((h, 1, cfg.conv_kernel_size), "weight")?
                .squeeze(1)?,
            conv.get(h, "bias")?,
        );
        Ok(Self {
            expand: linear_b(h, 2 * h, true, &None, vb.pp("pointwise_conv1"))?,
            depthwise: depthwise
                .fold_batch_norm(&full.pp("batch_norm"))?
                .to_dtype(dense.dtype())?,
            project: linear_b(h, h, true, &None, vb.pp("pointwise_conv2"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self.expand.forward(xs)?;
        let c = xs.dim(D::Minus1)? / 2;
        let gate = ops::sigmoid(&xs.narrow(D::Minus1, c, c)?)?;
        let xs = self
            .depthwise
            .forward(&(xs.narrow(D::Minus1, 0, c)? * gate)?)?;
        self.project.forward(&ops::silu(&xs)?)
    }
}

struct Block {
    ff1_norm: RmsNorm,
    ff1: Mlp,
    attention_norm: RmsNorm,
    attention: Attention,
    conv_norm: RmsNorm,
    conv: Convolution,
    ff2_norm: RmsNorm,
    ff2: Mlp,
    ff_scale: f64,
}

impl Block {
    fn new(cfg: &EncoderConfig, vb: ShardedVarBuilder, dense: VarBuilder) -> Result<Self> {
        let norm = |name: &str| RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp(name));
        let ff = |name: &str| swiglu(vb.pp(name), cfg.hidden_size, cfg.intermediate_size, true);
        Ok(Self {
            ff1_norm: norm("norm_feed_forward1")?,
            ff1: ff("feed_forward1")?,
            attention_norm: norm("norm_self_att")?,
            attention: Attention::new(cfg, vb.pp("self_attn"))?,
            conv_norm: norm("norm_conv")?,
            conv: Convolution::new(cfg, vb.pp("conv"), dense.pp("conv"))?,
            ff2_norm: norm("norm_feed_forward2")?,
            ff2: ff("feed_forward2")?,
            ff_scale: cfg.feed_forward_residual_scale,
        })
    }

    fn forward(&self, xs: Tensor, rope: &Rope) -> Result<Tensor> {
        let mut xs = (&xs + (self.ff1.forward(&self.ff1_norm.forward(&xs)?)? * self.ff_scale)?)?;
        xs = (&xs
            + self
                .attention
                .forward(&self.attention_norm.forward(&xs)?, rope)?)?;
        xs = (&xs + self.conv.forward(&self.conv_norm.forward(&xs)?)?)?;
        &xs + (self.ff2.forward(&self.ff2_norm.forward(&xs)?)? * self.ff_scale)?
    }
}

pub struct Encoder {
    subsampling: Subsampling,
    blocks: Vec<Block>,
    norm: RmsNorm,
    rope: Rope,
}

/// The encoder's `(1, frames, hidden)` output, and the blocks' asked for ahead of the final norm.
pub struct Encoded {
    pub output: Tensor,
    pub blocks: Vec<Tensor>,
}

impl Encoder {
    /// `vb` reads the linears and norms and `dense` the convolutions, both at the encoder's prefix; `max_frames` is
    /// the longest input in encoder frames.
    pub fn new(
        cfg: &EncoderConfig,
        max_frames: usize,
        vb: ShardedVarBuilder,
        dense: VarBuilder,
    ) -> Result<Self> {
        let pre = dense.pp("pre_encode");
        let subsampling = Subsampling::offline(
            &parakeet::EncoderConfig::from(cfg),
            Activation::Silu,
            pre.pp("conv"),
            pre.pp("out"),
        )?;
        Ok(Self {
            subsampling,
            blocks: (0..cfg.num_hidden_layers)
                .map(|i| Block::new(cfg, vb.pp("layers").pp(i), dense.pp("layers").pp(i)))
                .collect::<Result<_>>()?,
            norm: RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("final_norm"))?,
            rope: Rope::new(cfg.rope_theta(), cfg.head_dim(), max_frames, &vb)?,
        })
    }

    /// `(1, spectrogram frames, mels)` features encoded, keeping the outputs of the blocks `keep` (in order).
    pub fn forward(&self, features: &Tensor, keep: &[usize]) -> Result<Encoded> {
        let mut xs = self.subsampling.forward(features)?;
        let frames = xs.dim(1)?;
        if frames > self.rope.max_positions() {
            inference_tensor::bail!(
                "the encoder takes {} frames at a time; this audio has {frames}",
                self.rope.max_positions()
            );
        }
        let mut blocks = Vec::with_capacity(keep.len());
        for (i, block) in self.blocks.iter().enumerate() {
            xs = block.forward(xs, &self.rope)?;
            if keep.contains(&i) {
                blocks.push(xs.clone());
            }
        }
        Ok(Encoded {
            output: self.norm.forward(&xs)?,
            blocks,
        })
    }
}

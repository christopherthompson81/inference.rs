//! What the encoder's and decoder's blocks share.

use std::sync::Arc;

use inference_nn::layers::{Activation, Mlp, RmsNorm, RotaryEmbedding};
use inference_quant::{Comm, Id, ShardedVarBuilder};
use inference_tensor::{Device, Result, Tensor};

/// A SwiGLU feed-forward under `gate_proj`, `up_proj` and `down_proj`.
pub fn swiglu(
    vb: ShardedVarBuilder,
    hidden: usize,
    intermediate: usize,
    bias: bool,
) -> Result<Mlp> {
    let comm = Arc::new(Comm::from_device(Id::new(), vb.device(), 0, 1)?);
    Mlp::new_with_bias(
        vb,
        hidden,
        intermediate,
        &None,
        Activation::Silu,
        bias,
        &comm,
    )
}

/// The RMS norms each head's queries and keys go through, ahead of any rotation.
pub struct QkNorm {
    pub q: RmsNorm,
    pub k: RmsNorm,
}

impl QkNorm {
    pub fn new(head_dim: usize, eps: f64, vb: &ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            q: RmsNorm::new(head_dim, eps, vb.pp("q_norm"))?,
            k: RmsNorm::new(head_dim, eps, vb.pp("k_norm"))?,
        })
    }

    pub fn rotate(
        &self,
        q: &Tensor,
        k: &Tensor,
        rope: &Rope,
        offset: usize,
    ) -> Result<(Tensor, Tensor)> {
        let positions = rope.positions.narrow(0, offset, q.dim(2)?)?;
        rope.table.forward_qk_norm(
            q,
            k,
            self.q.weight(),
            self.k.weight(),
            self.q.eps(),
            self.k.eps(),
            &positions,
        )
    }
}

pub struct Rope {
    table: RotaryEmbedding,
    positions: Tensor,
    max_positions: usize,
}

impl Rope {
    pub fn new(
        theta: f32,
        head_dim: usize,
        max_positions: usize,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        let device: &Device = vb.device();
        Ok(Self {
            table: RotaryEmbedding::new(theta, head_dim, max_positions, device, true, vb.dtype())?,
            positions: Tensor::arange(
                0u32,
                u32::try_from(max_positions).expect("a position count"),
                device,
            )?,
            max_positions,
        })
    }

    pub fn max_positions(&self) -> usize {
        self.max_positions
    }
}

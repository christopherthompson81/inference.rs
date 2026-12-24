//! The gate on what a layer's heads give, before the output projection.

use std::sync::Arc;

use inference_quant::{ColumnParallelLayer, Comm, QuantMethod, QuantizedConfig, ShardedVarBuilder};
use inference_tensor::{DType, Result, Tensor};

use crate::utils::unvarbuilder::UnVarBuilder;

/// The heads' output times `act(proj(x) + bias)`, `x` being what the attention reads.
#[derive(Clone, Copy, Debug)]
pub struct OutputGate {
    pub proj: &'static str,
    pub act: GateAct,
    /// One gate a head, in place of one a feature.
    pub per_head: bool,
    /// A bias for each head, under this name beside the projection (Beam).
    pub bias: Option<&'static str>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GateAct {
    Sigmoid,
    /// `ln(1 + exp(beta * x)) / beta`.
    Softplus {
        beta: f64,
    },
    Silu,
}

impl GateAct {
    fn apply(self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Sigmoid => inference_tensor::nn::ops::sigmoid(xs),
            Self::Silu => inference_tensor::nn::ops::silu(xs),
            // max(x, 0) + ln(1 + exp(-|x|)), which no input overflows
            Self::Softplus { beta } => {
                let xs = (xs * beta)?;
                let tail = ((xs.abs()?.neg()?.exp()? + 1.)?).log()?;
                (xs.relu()? + tail)? / beta
            }
        }
    }
}

/// The attention a gate stands in.
#[derive(Clone, Copy, Debug)]
pub struct GateShape {
    pub input: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// Every rank holds every head.
    pub replicated: bool,
}

pub struct LoadedGate {
    spec: OutputGate,
    proj: Arc<dyn QuantMethod>,
    // `[heads, 1]`
    bias: Option<Tensor>,
    heads: usize,
}

impl LoadedGate {
    /// `place` gives the attention's weights on its device, for ISQ when asked.
    pub fn new(
        gate: OutputGate,
        shape: GateShape,
        qc: &Option<QuantizedConfig>,
        comm: &Arc<Comm>,
        place: impl Fn(bool) -> ShardedVarBuilder,
    ) -> Result<Self> {
        let GateShape {
            input,
            heads: num_heads,
            head_dim,
            replicated,
        } = shape;
        let width = match gate.per_head {
            true => num_heads,
            false => num_heads * head_dim,
        };
        let proj = place(true).pp(gate.proj);
        let (proj, heads) = if replicated {
            (
                inference_quant::linear_no_bias(input, width, qc, proj)?,
                num_heads,
            )
        } else {
            (
                ColumnParallelLayer::new(input, width, qc, false, comm, proj)?,
                num_heads / comm.world_size(),
            )
        };
        let bias = gate
            .bias
            .map(|name| {
                let shard = crate::moe::shard(0, comm.rank(), comm.world_size());
                place(false)
                    .get_with_hints(num_heads, name, shard)?
                    .unsqueeze(1)
            })
            .transpose()?;
        Ok(Self {
            spec: gate,
            proj,
            bias,
            heads,
        })
    }

    /// `heads_out`, `(batch, tokens, heads * head_dim)`, gated by `xs`.
    pub fn forward(&self, xs: &Tensor, heads_out: &Tensor) -> Result<Tensor> {
        let gate = self.proj.forward(xs)?;
        let (b_sz, q_len, width) = heads_out.dims3()?;
        let gate = gate.reshape((b_sz, q_len, self.heads, ()))?;
        let gate = match &self.bias {
            Some(bias) => gate.to_dtype(bias.dtype())?.broadcast_add(bias)?,
            None => gate,
        };
        // f32 for the softplus, whose sum loses a small gate in half precision
        let gate = match self.spec.act {
            GateAct::Softplus { .. } => self.spec.act.apply(&gate.to_dtype(DType::F32)?)?,
            act => act.apply(&gate)?,
        }
        .to_dtype(heads_out.dtype())?;
        if !self.spec.per_head {
            return heads_out * gate.reshape((b_sz, q_len, width))?;
        }
        heads_out
            .reshape((b_sz, q_len, self.heads, width / self.heads))?
            .broadcast_mul(&gate)?
            .reshape((b_sz, q_len, width))
    }

    pub fn add_residual(&self, uvb: &UnVarBuilder) {
        if let (Some(bias), Some(name)) = (&self.bias, self.spec.bias) {
            uvb.add_tensor(name, bias.flatten_all().expect("a contiguous bias"));
        }
    }

    pub fn add_projection(&self, uvb: &UnVarBuilder) {
        uvb.pp(self.spec.proj).add(&self.proj);
    }
}

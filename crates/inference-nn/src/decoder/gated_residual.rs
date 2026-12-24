//! Residual adds that keep the length of the hidden states: each half of a layer gives a branch of unit RMS, and a
//! learned gate blends it with the stream (Muse Spark).

use inference_quant::ShardedVarBuilder;
use inference_tensor::{DType, Result, Tensor};

use crate::{ops::rms_norm, utils::unvarbuilder::UnVarBuilder};

const GATE: &str = "gate";
// what llama.cpp's converter resolves a gate into
const RESOLVED: [&str; 2] = ["alpha", "beta"];
// the authors' floor under the stream's squared share
const MIN_SHARE: f64 = 1e-3;
const WEIGHT: &str = "weight";

/// The gates of a layer's halves, in place of its plain residual adds and of the norms after them.
#[derive(Clone, Copy, Debug)]
pub struct GatedResiduals {
    pub attn: BranchNames,
    pub ffn: BranchNames,
    /// Divides a gate before its sigmoid.
    pub temperature: f64,
    /// The eps of the branches' norm.
    pub eps: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct BranchNames {
    pub gate: &'static str,
    /// Scales the branch by `1 + weight` before its norm.
    pub scale: Option<&'static str>,
}

pub struct GatedResidual {
    names: BranchNames,
    // the scale as the checkpoint has it, and that plus one
    scale: Option<(Tensor, Tensor)>,
    // the gate as the checkpoint has it
    stored: Vec<(&'static str, Tensor)>,
    // what the stream and the branch are multiplied by
    alpha: Tensor,
    beta: Tensor,
    ones: Tensor,
    eps: f32,
}

impl GatedResidual {
    /// `vb` holds the layer's weights on its device.
    pub(super) fn new(
        spec: &GatedResiduals,
        names: BranchNames,
        hidden_size: usize,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        let f32_of = |vb: ShardedVarBuilder, name: &str| {
            vb.get_with_hints_dtype(hidden_size, name, Default::default(), DType::F32)
        };
        let gate_vb = vb.pp(names.gate);
        let (stored, alpha, beta) =
            if crate::layers::contains_tensor_or_weight_source(&gate_vb, GATE) {
                let gate = f32_of(gate_vb, GATE)?;
                let (alpha, beta) = shares(&gate, spec.temperature)?;
                (vec![(GATE, gate)], alpha, beta)
            } else {
                let [alpha, beta] = RESOLVED;
                let (a, b) = (f32_of(gate_vb.clone(), alpha)?, f32_of(gate_vb, beta)?);
                (vec![(alpha, a.clone()), (beta, b.clone())], a, b)
            };
        let scale = names
            .scale
            .map(|name| -> Result<_> {
                let weight = f32_of(vb.pp(name), WEIGHT)?;
                let scale = (&weight + 1.)?;
                Ok((weight, scale))
            })
            .transpose()?;
        Ok(Self {
            names,
            scale,
            stored,
            ones: alpha.ones_like()?,
            alpha,
            beta,
            eps: spec.eps as f32,
        })
    }

    /// `branch` at unit RMS blended with `residual`.
    pub(super) fn forward(&self, branch: &Tensor, residual: &Tensor) -> Result<Tensor> {
        let branch = scaled_unit_rms(
            branch,
            self.scale.as_ref().map(|(_, scale)| scale),
            &self.ones,
            self.eps,
        )?;
        residual
            .to_dtype(DType::F32)?
            .broadcast_mul(&self.alpha)?
            .add(&branch.broadcast_mul(&self.beta)?)?
            .to_dtype(residual.dtype())
    }

    pub(super) fn add_residual(&self, uvb_l: &UnVarBuilder) {
        let gate = uvb_l.pp(self.names.gate);
        for (name, tensor) in &self.stored {
            gate.add_tensor(*name, tensor.clone());
        }
        if let (Some(name), Some((weight, _))) = (self.names.scale, &self.scale) {
            uvb_l.pp(name).add_tensor(WEIGHT, weight.clone());
        }
    }
}

/// `xs * scale` over its RMS, in f32: a norm that scales first.
pub(super) fn scaled_unit_rms(
    xs: &Tensor,
    scale: Option<&Tensor>,
    ones: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let xs = xs.to_dtype(DType::F32)?;
    let xs = match scale {
        Some(scale) => xs.broadcast_mul(scale)?,
        None => xs,
    };
    rms_norm(&xs.contiguous()?, ones, eps)
}

// the shares of the stream and the branch, whose squares add up to one
fn shares(gate: &Tensor, temperature: f64) -> Result<(Tensor, Tensor)> {
    let gate = (gate / temperature)?;
    let beta = inference_tensor::nn::ops::sigmoid(&gate)?;
    let rest = inference_tensor::nn::ops::sigmoid(&gate.neg()?)?;
    let alpha = (rest * (&beta + 1.)?)?
        .clamp(MIN_SHARE, f64::INFINITY)?
        .sqrt()?;
    Ok((alpha, beta))
}

#[cfg(test)]
mod tests {
    use inference_tensor::Device;

    use super::*;

    #[test]
    fn shares_keep_the_length() -> Result<()> {
        let gate = Tensor::new(&[-2f32, 0., 0.3, 9.], &Device::Cpu)?;
        let (alpha, beta) = shares(&gate, 0.3)?;
        let sum = (alpha.sqr()? + beta.sqr()?)?.to_vec1::<f32>()?;
        for squared in &sum[..3] {
            assert!((squared - 1.).abs() < 1e-6, "{sum:?}");
        }
        // the floor holds where the branch takes all
        assert!((alpha.to_vec1::<f32>()?[3] - 1e-3f32.sqrt()).abs() < 1e-6);
        Ok(())
    }
}

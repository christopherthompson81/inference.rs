//! Experts that run in a space narrower than the hidden states, between projections into it and out of it, each
//! expert's output normed before the router weighs it (Muse Spark).

use std::sync::Arc;

use inference_quant::{QuantMethod, ShardedVarBuilder};
use inference_tensor::{DType, Result, Tensor};

use crate::{moe::MoEExperts, utils::unvarbuilder::UnVarBuilder};

use super::{DecoderSpec, LayerLoad, Norm, gated_residual::scaled_unit_rms};

const WEIGHT: &str = "weight";

/// The names are the modules' in the feed-forward.
#[derive(Clone, Copy, Debug)]
pub struct LatentExpertsSpec {
    pub width: usize,
    /// Into the space, then this norm.
    pub down: &'static str,
    pub norm: &'static str,
    /// Scales an expert's output by `1 + weight` before its norm.
    pub expert_scale: &'static str,
    pub expert_eps: f64,
    /// Out of the space.
    pub up: &'static str,
}

impl LatentExpertsSpec {
    /// The weights around the experts: those ISQ may quantize, and the rest.
    pub(crate) fn elems(&self, hidden_size: usize) -> (usize, usize) {
        (2 * self.width * hidden_size, 2 * self.width)
    }
}

pub(super) struct LatentExperts {
    spec: LatentExpertsSpec,
    down: Arc<dyn QuantMethod>,
    norm: Norm,
    // one plus the scale the checkpoint has, and that scale
    expert_scale: (Tensor, Tensor),
    ones: Tensor,
    up: Arc<dyn QuantMethod>,
}

impl LatentExperts {
    /// `vb` holds the feed-forward's weights where its projections load.
    pub fn new(
        spec: LatentExpertsSpec,
        decoder: &DecoderSpec,
        load: &LayerLoad<'_>,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        let (hidden, width) = (decoder.hidden_size, spec.width);
        let proj = |name, input, output| {
            let qc = &decoder.quantization_config;
            inference_quant::linear_no_bias(input, output, qc, vb.pp(name))
        };
        let on_device = vb.clone().set_device(load.device.clone());
        let scale = on_device
            .pp(spec.expert_scale)
            .set_dtype(DType::F32)
            .get(width, WEIGHT)?;
        Ok(Self {
            spec,
            down: proj(spec.down, hidden, width)?,
            norm: Norm::new(
                decoder.norm,
                width,
                decoder.rms_norm_eps,
                on_device.pp(spec.norm),
            )?,
            ones: scale.ones_like()?,
            expert_scale: ((&scale + 1.)?, scale),
            up: proj(spec.up, width, hidden)?,
        })
    }

    /// `experts` load for one expert a token: each routed expert's output comes back on its own.
    pub fn forward(
        &self,
        experts: &MoEExperts,
        xs: &Tensor,
        weights: &Tensor,
        ids: &Tensor,
    ) -> Result<Tensor> {
        let (batch, tokens, _) = xs.dims3()?;
        let (rows, k) = ids.dims2()?;
        let latent = self.norm.forward(&self.down.forward(xs)?)?;
        let width = self.spec.width;
        let repeated = latent
            .reshape((rows, 1, width))?
            .broadcast_as((rows, k, width))?
            .contiguous()?
            .reshape((batch * k, tokens, width))?;
        let ones = weights.ones_like()?.reshape((rows * k, 1))?;
        let out = experts.forward(&repeated, ones, &ids.contiguous()?.reshape((rows * k, 1))?)?;
        let out = scaled_unit_rms(
            &out.reshape((rows, k, width))?,
            Some(&self.expert_scale.0),
            &self.ones,
            self.spec.expert_eps as f32,
        )?;
        let weights = weights.to_dtype(DType::F32)?.reshape((rows, 1, k))?;
        let mixed = weights
            .contiguous()?
            .matmul(&out)?
            .reshape((batch, tokens, width))?;
        self.up.forward(&mixed.to_dtype(xs.dtype())?)
    }

    pub fn add_residual(&self, uvb: &UnVarBuilder) {
        self.norm.add_residual(&uvb.pp(self.spec.norm));
        uvb.pp(self.spec.expert_scale)
            .add_tensor(WEIGHT, self.expert_scale.1.clone());
    }

    pub fn add_projections(&self, uvb: &UnVarBuilder) {
        uvb.pp(self.spec.down).add(&self.down);
        uvb.pp(self.spec.up).add(&self.up);
    }
}

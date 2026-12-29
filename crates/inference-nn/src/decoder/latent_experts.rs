//! Experts that run in a space narrower than the hidden states, between projections into it and out of it (MAI-Code),
//! Muse Spark's with each expert's output normed before the router weighs it.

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
    /// Into the space.
    pub down: &'static str,
    /// Out of the space.
    pub up: &'static str,
    pub norms: Option<LatentNormsSpec>,
}

#[derive(Clone, Copy, Debug)]
pub struct LatentNormsSpec {
    /// Of what the experts read.
    pub input: &'static str,
    /// Scales an expert's output by `1 + weight` before its norm.
    pub expert_scale: &'static str,
    pub expert_eps: f64,
}

impl LatentExpertsSpec {
    /// The weights around the experts: those ISQ may quantize, and the rest.
    pub(crate) fn elems(&self, hidden_size: usize) -> (usize, usize) {
        let norms = self.norms.map_or(0, |_| 2 * self.width);
        (2 * self.width * hidden_size, norms)
    }

    /// The experts a row of their input runs, of a token's `k`: a normed output has to come back on its own.
    pub(super) fn experts_per_row(&self, k: usize) -> usize {
        self.norms.map_or(k, |_| 1)
    }
}

pub(super) struct LatentExperts {
    spec: LatentExpertsSpec,
    down: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
    norms: Option<LatentNorms>,
}

struct LatentNorms {
    spec: LatentNormsSpec,
    input: Norm,
    // one plus the scale the checkpoint has, and that scale
    expert_scale: (Tensor, Tensor),
    ones: Tensor,
}

impl LatentNorms {
    fn new(
        spec: LatentNormsSpec,
        width: usize,
        decoder: &DecoderSpec,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        let scale = vb
            .pp(spec.expert_scale)
            .set_dtype(DType::F32)
            .get(width, WEIGHT)?;
        Ok(Self {
            spec,
            input: Norm::new(decoder.norm, width, decoder.rms_norm_eps, vb.pp(spec.input))?,
            ones: scale.ones_like()?,
            expert_scale: ((&scale + 1.)?, scale),
        })
    }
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
        Ok(Self {
            spec,
            down: proj(spec.down, hidden, width)?,
            up: proj(spec.up, width, hidden)?,
            norms: spec
                .norms
                .map(|norms| LatentNorms::new(norms, width, decoder, &on_device))
                .transpose()?,
        })
    }

    /// `experts` load for [`LatentExpertsSpec::experts_per_row`] of a token.
    pub fn forward(
        &self,
        experts: &MoEExperts,
        xs: &Tensor,
        weights: &Tensor,
        ids: &Tensor,
    ) -> Result<Tensor> {
        let (batch, tokens, _) = xs.dims3()?;
        let (rows, k) = ids.dims2()?;
        let latent = self.down.forward(xs)?;
        let width = self.spec.width;
        let Some(norms) = &self.norms else {
            let mixed = experts.forward(&latent, weights.clone(), ids)?;
            let mixed = mixed.reshape((batch, tokens, width))?;
            return self.up.forward(&mixed.to_dtype(xs.dtype())?);
        };
        let latent = norms.input.forward(&latent)?;
        let repeated = latent
            .reshape((rows, 1, width))?
            .broadcast_as((rows, k, width))?
            .contiguous()?
            .reshape((batch * k, tokens, width))?;
        let ones = weights.ones_like()?.reshape((rows * k, 1))?;
        let out = experts.forward(&repeated, ones, &ids.contiguous()?.reshape((rows * k, 1))?)?;
        let out = scaled_unit_rms(
            &out.reshape((rows, k, width))?,
            Some(&norms.expert_scale.0),
            &norms.ones,
            norms.spec.expert_eps as f32,
        )?;
        let weights = weights.to_dtype(DType::F32)?.reshape((rows, 1, k))?;
        let mixed = weights
            .contiguous()?
            .matmul(&out)?
            .reshape((batch, tokens, width))?;
        self.up.forward(&mixed.to_dtype(xs.dtype())?)
    }

    pub fn add_residual(&self, uvb: &UnVarBuilder) {
        let Some(norms) = &self.norms else {
            return;
        };
        norms.input.add_residual(&uvb.pp(norms.spec.input));
        uvb.pp(norms.spec.expert_scale)
            .add_tensor(WEIGHT, norms.expert_scale.1.clone());
    }

    pub fn add_projections(&self, uvb: &UnVarBuilder) {
        uvb.pp(self.spec.down).add(&self.down);
        uvb.pp(self.spec.up).add(&self.up);
    }
}

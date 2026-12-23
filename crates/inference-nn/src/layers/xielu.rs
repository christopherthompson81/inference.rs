//! Apertus's activation, xIELU (arXiv 2411.13010): quadratic above zero, exponential below, with learned slopes.

use inference_quant::ShardedVarBuilder;
use inference_tensor::{DType, Device, Result, Tensor};

use crate::utils::unvarbuilder::UnVarBuilder;

const MODULE: &str = "act_fn";

/// The parameters as checkpoints store them, the slopes before their softplus.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XIelu {
    pub alpha_p: f32,
    pub alpha_n: f32,
    pub beta: f32,
    pub eps: f32,
}

fn softplus(x: f32) -> f64 {
    f64::from(x).exp().ln_1p()
}

impl XIelu {
    /// An MLP's `act_fn`, or `None` where the checkpoint has none.
    pub fn stored(vb_mlp: &ShardedVarBuilder) -> Result<Option<Self>> {
        let vb = vb_mlp.pp(MODULE);
        if !vb.contains_tensor("alpha_p") {
            return Ok(None);
        }
        let scalar = |name| -> Result<f32> {
            vb.get_unchecked_dtype(name, DType::F32)?
                .flatten_all()?
                .get(0)?
                .to_scalar()
        };
        Ok(Some(Self {
            alpha_p: scalar("alpha_p")?,
            alpha_n: scalar("alpha_n")?,
            beta: scalar("beta")?,
            eps: scalar("eps")?,
        }))
    }

    pub fn add_residual(&self, uvb_mlp: &UnVarBuilder) {
        let uvb = uvb_mlp.pp(MODULE);
        for (name, value) in [
            ("alpha_p", self.alpha_p),
            ("alpha_n", self.alpha_n),
            ("beta", self.beta),
            ("eps", self.eps),
        ] {
            let value = Tensor::new(&[value], &Device::Cpu).expect("a CPU tensor of one number");
            uvb.add_tensor(name, value);
        }
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let dtype = xs.dtype();
        let xs = xs.to_dtype(DType::F32)?;
        let beta = f64::from(self.beta);
        let positive = (((&xs * softplus(self.alpha_p))? + beta)? * &xs)?;
        let below = (xs.clamp(f32::NEG_INFINITY, self.eps)?.exp()? - 1.0)?;
        let negative = (((below - &xs)? * (beta + softplus(self.alpha_n)))? + (&xs * beta)?)?;
        xs.gt(0.0)?
            .where_cond(&positive, &negative)?
            .to_dtype(dtype)
    }
}

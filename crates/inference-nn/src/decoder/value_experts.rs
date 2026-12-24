//! Attention whose values come from experts a router picks for each token (K2 Horizon's MoVA).

use std::sync::Arc;

use inference_quant::{
    QuantMethod, QuantMethodConfig, Shard, ShardedVarBuilder, UnquantLinear,
    apply_immediate_isq_with_key, should_apply_immediate_isq,
};
use inference_tensor::{D, DType, Device, Result, Tensor, nn::Linear};

use super::{
    LayerLoad,
    moe::{ScoredRouter, ScoredRouting},
};
use crate::{layers::Activation, utils::unvarbuilder::UnVarBuilder};

const ROUTER: &str = "v_router";
const EXPERTS: &str = "v_experts";

/// `v = sum(weight * act(expert(x)))` over the experts routed to a token, on the layers that route over experts.
#[derive(Clone, Copy, Debug)]
pub struct ValueExpertsSpec {
    pub num_experts: usize,
    pub routing: ScoredRouting,
    pub act: Activation,
}

pub(super) struct ValueExperts {
    router: ScoredRouter,
    // `[experts, kv, hidden]`
    experts: Arc<dyn QuantMethod>,
    act: Activation,
}

impl ValueExperts {
    pub fn new(
        spec: &ValueExpertsSpec,
        (input, kv_size): (usize, usize),
        load: &LayerLoad<'_>,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        if load.comm.world_size() > 1 {
            inference_tensor::bail!("routed value experts do not split across ranks");
        }
        let router = ScoredRouter::new(
            input,
            spec.num_experts,
            spec.routing,
            load.mapper.set_device(load.layer_idx, vb.pp(ROUTER), false),
        )?;
        let vb = load
            .mapper
            .set_device(load.layer_idx, vb.pp(EXPERTS), load.loading_isq);
        Ok(Self {
            router,
            experts: Self::load_experts(spec.num_experts, (kv_size, input), vb)?,
            act: spec.act,
        })
    }

    fn load_experts(
        num_experts: usize,
        shape: (usize, usize),
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        let key = vb.prefix();
        if let Some(source) = vb.weight_source()
            && source.contains(&format!("{key}.weight"))
        {
            let device = inference_quant::weight_source_load_device(&vb);
            let Some(layer) = source.load_linear(&key, &device, Shard::default())? else {
                inference_tensor::bail!("missing value experts `{key}`");
            };
            return apply_immediate_isq_with_key(layer, vb, Some(key), Some(Shard::default()));
        }
        // read on the host when ISQ quantizes the stack straight away
        let read = match should_apply_immediate_isq(&vb) {
            true => vb.clone().set_device(Device::Cpu),
            false => vb.clone(),
        };
        let experts = (0..num_experts)
            .map(|expert| read.pp(expert).get(shape, "weight"))
            .collect::<Result<Vec<_>>>()?;
        let layer = Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
            Linear::new(Tensor::stack(&experts, 0)?, None),
        ))?);
        apply_immediate_isq_with_key(layer, vb, Some(key), Some(Shard::default()))
    }

    /// The values `(batch, tokens, kv)` of `xs` `(batch, tokens, hidden)`.
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b_sz, q_len, hidden) = xs.dims3()?;
        let tokens = b_sz * q_len;
        let (weights, ids) = self.router.route(&xs.reshape((tokens, hidden))?)?;
        let k = ids.dim(D::Minus1)?;
        // the shapes each device's gather takes
        let values = if xs.device().is_cuda() {
            self.experts
                .gather_forward(&xs.reshape((tokens, 1, hidden))?, &ids)?
        } else {
            self.experts.gather_forward(
                &xs.reshape((b_sz, q_len, 1, 1, hidden))?,
                &ids.reshape((b_sz, q_len, k))?,
            )?
        };
        values
            .reshape((tokens, k, ()))?
            .apply(&self.act)?
            .to_dtype(DType::F32)?
            .broadcast_mul(&weights.to_dtype(DType::F32)?.unsqueeze(D::Minus1)?)?
            .sum(1)?
            .to_dtype(xs.dtype())?
            .reshape((b_sz, q_len, ()))
    }

    pub fn add_residual(&self, uvb: &UnVarBuilder) {
        self.router.add_residual(&uvb.pp(ROUTER));
    }

    pub fn add_projection(&self, uvb: &UnVarBuilder) {
        uvb.pp(EXPERTS).add(&self.experts);
    }
}

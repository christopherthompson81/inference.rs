//! NemoChonk's experts: ungated squared-ReLU ones in a latent space, beside one shared expert on the full width.

use std::sync::Arc;

use inference_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};
use inference_tensor::{DType, Module, Result, Tensor, nn::Linear};

use super::LayerLoad;
use crate::amoe::AnyMoeLoraTarget;
use crate::amoe::MlpLayer;
use crate::layers::{PlainMlp, RmsNorm};
use crate::moe::{ExpertProjNames, MoEExperts, MoEExpertsConfig};
use crate::ops::MoeRouterTopKConfig;
use crate::utils::unvarbuilder::UnVarBuilder;

const ROUTER: &str = "gate";
const ROUTER_BIAS: &str = "router_biases";
const LATENT_DOWN: &str = "routed_expert_down_proj";
const LATENT_NORM: &str = "routed_expert_norm";
const LATENT_UP: &str = "routed_expert_up_proj";
const SHARED_EXPERTS: &str = "shared_experts";

/// Up and down of a feed-forward with no gate.
pub(super) const UNGATED_MLP: [AnyMoeLoraTarget; 2] =
    [AnyMoeLoraTarget::up("w1"), AnyMoeLoraTarget::down("w2")];

pub(super) struct LatentMoe {
    router: Linear,
    bias: Tensor,
    routing: MoeRouterTopKConfig,
    down: Arc<dyn QuantMethod>,
    experts: MoEExperts,
    norm: RmsNorm,
    up: Arc<dyn QuantMethod>,
    shared: PlainMlp,
}

impl LatentMoe {
    pub(super) fn load(load: &LayerLoad<'_>, vb: ShardedVarBuilder) -> Result<Self> {
        let (cfg, moe) = (load.cfg, &load.cfg.moe);
        let (hidden, latent) = (cfg.dim, moe.expert_latent_dim);
        let vb_f32 = load.plain(vb.clone()).set_dtype(DType::F32);
        let vb_plain = load.plain(vb.clone());
        let vb = load.quantizable(vb);
        let quantization = &cfg.quantization_config;
        let projection = |size_in, size_out, name| {
            ReplicatedLayer::new(size_in, size_out, quantization, false, vb.pp(name))
        };
        let experts = MoEExperts::new(
            &MoEExpertsConfig {
                num_experts: moe.num_experts,
                num_experts_per_tok: moe.num_experts_per_tok,
                hidden_size: latent,
                moe_intermediate_size: moe.expert_hidden_dim,
                expert_proj_names: ExpertProjNames::UNGATED_MISTRAL,
                gated: false,
            },
            vb.clone(),
            load.device.clone(),
            load.comm,
            load.loading_isq,
            quantization,
            cfg.activation(),
        )?;
        let router = vb_f32.pp(ROUTER).get((moe.num_experts, hidden), "weight")?;
        Ok(Self {
            router: Linear::new(router, None),
            bias: vb_f32.get(moe.num_experts, ROUTER_BIAS)?,
            routing: moe.router(),
            down: projection(hidden, latent, LATENT_DOWN)?,
            experts,
            norm: RmsNorm::new(latent, cfg.norm_eps, vb_plain.pp(LATENT_NORM))?,
            up: projection(latent, hidden, LATENT_UP)?,
            shared: PlainMlp::new(
                vb.pp(SHARED_EXPERTS),
                &[hidden, moe.shared_hidden_dim()],
                &UNGATED_MLP,
                false,
                quantization,
                cfg.activation(),
                load.comm,
            )?,
        })
    }

    /// The shared expert reads `xs`; the router and the routed experts read `shortcut`.
    pub(super) fn forward(&self, xs: &Tensor, shortcut: &Tensor) -> Result<Tensor> {
        let (batch, tokens, hidden) = xs.dims3()?;
        let flat = shortcut.reshape((batch * tokens, hidden))?;
        let logits = self.router.forward(&flat.to_dtype(DType::F32)?)?;
        let routes = crate::ops::moe_router_topk(&logits, self.routing, Some(&self.bias), None)?;
        // the shared expert runs while offloaded experts' misses are on the CPU
        let latent = self.down.forward(shortcut)?;
        let (routed, shared) = self.experts.forward_overlapping(
            &latent,
            routes.values,
            &routes.indices,
            &mut || MlpLayer::forward(&self.shared, xs),
        )?;
        let routed = routed.reshape(latent.shape())?.to_dtype(xs.dtype())?;
        self.up.forward(&self.norm.forward(&routed)?)? + shared
    }

    pub(super) fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.pp(ROUTER).add(&self.router);
        uvb.add_tensor(ROUTER_BIAS, self.bias.clone());
        uvb.pp(LATENT_NORM).add(&self.norm);
    }
}

use std::sync::Arc;

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::Linear;
use inference_tensor::{Device, Module, Result, Tensor};

use super::config::TextConfig;
use crate::{
    layers::{self, GemmaRmsNorm, Mlp},
    moe::{MoEExperts, MoEExpertsConfig},
    utils::unvarbuilder::UnVarBuilder,
};

/// A decoder layer's feed-forward: the dense MLP, or the routed experts plus a gated shared expert.
pub(super) enum FeedForward {
    Dense(Mlp),
    Sparse(Box<SparseMoeBlock>),
}

impl FeedForward {
    /// `vb` is the layer's `mlp` prefix, already placed for ISQ; `layer_device` is where the router lives.
    pub(super) fn load(
        cfg: &TextConfig,
        vb: ShardedVarBuilder,
        layer_device: Device,
        loading_isq: bool,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        if cfg.is_moe() {
            return Ok(Self::Sparse(Box::new(SparseMoeBlock::new(
                cfg,
                vb,
                layer_device,
                loading_isq,
                comm,
            )?)));
        }
        Ok(Self::Dense(Self::dense_mlp(cfg, vb, comm)?))
    }

    pub(super) fn dense_mlp(
        cfg: &TextConfig,
        vb: ShardedVarBuilder,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Mlp> {
        Mlp::new(
            vb,
            cfg.hidden_size,
            cfg.dense_intermediate_size()?,
            &cfg.quantization_config,
            cfg.hidden_act,
            comm,
        )
    }

    /// Adds `branch` to `residual`, normalizes, and returns the new residual with the feed-forward output.
    pub(super) fn forward_with_add_rms_norm(
        &self,
        branch: &Tensor,
        residual: &Tensor,
        norm: &GemmaRmsNorm,
    ) -> Result<(Tensor, Tensor)> {
        match self {
            Self::Dense(mlp) => mlp.forward_with_add_rms_norm(branch, residual, norm),
            Self::Sparse(moe) => {
                let (residual, normalized) = norm.forward_add_rms_norm(branch, residual)?;
                Ok((residual, moe.forward(&normalized)?))
            }
        }
    }

    /// Whether a sparse block's experts live in host memory.
    pub(super) fn is_offloaded(&self) -> bool {
        matches!(self, Self::Sparse(moe) if moe.experts.is_offloaded())
    }

    /// See `NormalModel::before_vulkan_replay`.
    pub(super) fn before_vulkan_replay(&self) -> Result<()> {
        match self {
            Self::Sparse(moe) => moe.experts.before_vulkan_replay(),
            _ => Ok(()),
        }
    }

    /// See `NormalModel::after_vulkan_replay`.
    pub(super) fn after_vulkan_replay(&self, capture: u64) -> Result<()> {
        match self {
            Self::Sparse(moe) => moe.experts.after_vulkan_replay(capture),
            _ => Ok(()),
        }
    }

    /// The feed-forward over an already normalized input.
    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(mlp) => mlp.forward(x),
            Self::Sparse(moe) => moe.forward(x),
        }
    }

    pub(super) fn residual_tensors(&self, uvb_mlp: &UnVarBuilder) {
        if let Self::Sparse(moe) = self {
            uvb_mlp
                .pp("gate")
                .add_tensor("weight", moe.gate.weight().clone());
            if let Some(shared_expert_gate) = &moe.shared_expert_gate {
                uvb_mlp
                    .pp("shared_expert_gate")
                    .add_tensor("weight", shared_expert_gate.weight().clone());
            }
        }
    }
}

pub(super) struct SparseMoeBlock {
    gate: Linear,
    gate_lora: Option<Arc<inference_quant::LoraSiteHandle>>,
    experts: MoEExperts,
    shared_expert: Option<Mlp>,
    shared_expert_gate: Option<Linear>,
    shared_expert_gate_lora: Option<Arc<inference_quant::LoraSiteHandle>>,
    // on Vulkan, the router's rows and the shared-expert gate's as one weight (`gate` and `shared_expert_gate` are
    // views of it): a decode step takes both from one product, a dispatch and a barrier fewer a layer
    router_and_gate: Option<Box<Linear>>,
    num_experts_per_tok: usize,
    norm_topk_prob: bool,
}

impl SparseMoeBlock {
    fn new(
        cfg: &TextConfig,
        vb: ShardedVarBuilder,
        layer_device: Device,
        loading_isq: bool,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Self> {
        let gate_vb = vb.pp("gate").set_device(layer_device.clone());
        let gate = layers::linear_no_bias(cfg.hidden_size, cfg.num_experts, gate_vb.clone())?;
        let gate_lora = inference_quant::register_dynamic_lora_site(
            &gate_vb,
            inference_quant::LoraLinearSpec::replicated(cfg.hidden_size, cfg.num_experts),
        )?;

        let moe_cfg = MoEExpertsConfig {
            num_experts: cfg.num_experts,
            num_experts_per_tok: cfg.num_experts_per_tok,
            hidden_size: cfg.hidden_size,
            moe_intermediate_size: cfg.moe_intermediate_size,
            expert_proj_names: crate::moe::ExpertProjNames::DEFAULT,
            gated: true,
        };
        let experts = MoEExperts::new(
            &moe_cfg,
            vb.clone(),
            layer_device.clone(),
            comm,
            loading_isq,
            &cfg.quantization_config,
            cfg.hidden_act,
        )?;

        let (gate, shared_expert, shared_expert_gate, shared_expert_gate_lora, router_and_gate) =
            if cfg.has_shared_expert() {
                let shared_expert = Mlp::new(
                    vb.pp("shared_expert"),
                    cfg.hidden_size,
                    cfg.shared_expert_intermediate_size,
                    &cfg.quantization_config,
                    cfg.hidden_act,
                    comm,
                )?;

                let shared_expert_gate_vb = vb.pp("shared_expert_gate");
                let mut seg_w = shared_expert_gate_vb.get((1, cfg.hidden_size), "weight")?;
                if loading_isq {
                    seg_w = seg_w.to_device(&layer_device)?;
                }
                let shared_expert_gate_lora = inference_quant::register_dynamic_lora_site(
                    &shared_expert_gate_vb.set_device(layer_device.clone()),
                    inference_quant::LoraLinearSpec::replicated(cfg.hidden_size, 1),
                )?;
                let router_weight = gate.weight();
                let joinable = layer_device.is_vulkan()
                    && router_weight.device().same_device(seg_w.device())
                    && router_weight.dtype() == seg_w.dtype()
                    && gate.bias().is_none()
                    && gate_lora.is_none()
                    && shared_expert_gate_lora.is_none();
                let (gate, shared_expert_gate, router_and_gate) = if joinable {
                    let joined = Tensor::cat(&[router_weight, &seg_w], 0)?;
                    (
                        Linear::new(joined.narrow(0, 0, cfg.num_experts)?, None),
                        Linear::new(joined.narrow(0, cfg.num_experts, 1)?, None),
                        Some(Box::new(Linear::new(joined, None))),
                    )
                } else {
                    (gate, Linear::new(seg_w, None), None)
                };
                (
                    gate,
                    Some(shared_expert),
                    Some(shared_expert_gate),
                    shared_expert_gate_lora,
                    router_and_gate,
                )
            } else {
                (gate, None, None, None, None)
            };

        Ok(Self {
            gate,
            gate_lora,
            experts,
            shared_expert,
            shared_expert_gate,
            shared_expert_gate_lora,
            router_and_gate,
            num_experts_per_tok: cfg.num_experts_per_tok,
            norm_topk_prob: cfg.norm_topk_prob,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b_size, seq_len, hidden_dim) = xs.dims3()?;
        let xs_flat = xs.reshape(((), hidden_dim))?;

        // Vulkan sums the experts and the gated shared expert in one op, so the closure leaves the gate to it
        let fused = xs.device().is_vulkan()
            && matches!(
                xs.dtype(),
                inference_tensor::DType::F32 | inference_tensor::DType::BF16
            );
        // one token's router logits and shared-expert gate from one product (its row contiguous, so both are views)
        let joined = match &self.router_and_gate {
            Some(joined) if fused && xs_flat.dim(0)? == 1 => {
                Some(inference_tensor::vulkan::exact_f32_products(|| {
                    small_rows(joined, &xs_flat)
                })?)
            }
            _ => None,
        };
        let experts = self.gate.weight().dim(0)?;
        let router_logits = match &joined {
            Some(joined) => joined.narrow(1, 0, experts)?,
            None => {
                inference_tensor::vulkan::exact_f32_products(|| small_rows(&self.gate, &xs_flat))?
            }
        };
        let router_logits = match &self.gate_lora {
            Some(site) => inference_quant::apply_dynamic_lora_delta(site, &xs_flat, router_logits)?,
            None => router_logits,
        };
        let topk = crate::ops::moe_router_topk(
            &router_logits,
            crate::ops::MoeRouterTopKConfig {
                top_k: self.num_experts_per_tok,
                score_function: crate::ops::MoeRouterScoreFunction::Softmax,
                selected_weight: crate::ops::MoeRouterSelectedWeight::Score,
                renormalize: self.norm_topk_prob,
                norm_min: 0.0,
                output_scale: 1.0,
                logit_clip: None,
            },
            None,
            None,
        )?;

        let (Some(shared_expert), Some(shared_expert_gate)) =
            (&self.shared_expert, &self.shared_expert_gate)
        else {
            let y = self.experts.forward(xs, topk.values, &topk.indices)?;
            return y.reshape((b_size, seq_len, hidden_dim));
        };

        let mut gate_logits = None;
        // the shared expert runs while offloaded experts' misses are on the CPU
        let mut shared = || -> Result<Tensor> {
            let shared_out = shared_expert.forward(xs)?;
            let shared_gate = match &joined {
                Some(joined) => joined.narrow(1, experts, 1)?,
                None => small_rows(shared_expert_gate, &xs_flat)?,
            };
            let shared_gate = match &self.shared_expert_gate_lora {
                Some(site) => {
                    inference_quant::apply_dynamic_lora_delta(site, &xs_flat, shared_gate)?
                }
                None => shared_gate,
            };
            if fused {
                gate_logits = Some(shared_gate);
                return Ok(shared_out);
            }
            let shared_gate = inference_tensor::nn::ops::sigmoid(&shared_gate)?;
            let shared_gate = shared_gate.reshape((b_size, seq_len, 1))?;
            shared_out.broadcast_mul(&shared_gate)
        };
        let (y, shared_out) =
            self.experts
                .forward_overlapping(xs, topk.values, &topk.indices, &mut shared)?;
        let y = y.reshape((b_size, seq_len, hidden_dim))?;
        if let Some(gate) = gate_logits {
            let op = inference_tensor::vulkan::HyperOp::GatedAdd { hidden: hidden_dim };
            return inference_tensor::vulkan::hyper(
                op,
                &y,
                &shared_out.to_dtype(y.dtype())?,
                &gate.to_dtype(y.dtype())?,
            );
        }
        y + shared_out
    }
}

// A few rows (a speculative verify's) take the small-batch matvec: cuBLAS runs a split-K GEMM for them, ~5x the
// one-row dot on Qwen3.8-Flash-Next's one-output shared-expert gate
fn small_rows(linear: &Linear, x: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if inference_quant::should_use_gemv(x, linear.weight()) {
        return inference_quant::gemv(x, linear.weight(), linear.bias());
    }
    linear.forward(x)
}

//! The sparse-MoE feed-forward: a router over experts, in place of a layer's dense MLP.

use std::sync::Arc;

use inference_quant::{LoraSiteHandle, QuantMethod, ShardedVarBuilder};
use inference_tensor::{D, DType, Module, Result, Tensor, nn::Linear};

use crate::{
    layers::{self, masker::masked_fill},
    moe::{ExpertPlace, ExpertProjNames, MoEExperts, MoEExpertsConfig},
    ops::{ExpertGroups, MoeRouterScoreFunction, MoeRouterSelectedWeight, MoeRouterTopKConfig},
    utils::unvarbuilder::UnVarBuilder,
};

use super::{DecoderSpec, LayerLoad, latent_experts::LatentExperts};

/// Mixtral's and Phi-3.5-MoE's name for a layer's experts and router.
pub const BLOCK_SPARSE_MOE: &str = "block_sparse_moe";
const ROUTER: &str = "gate";
/// The routed experts' module in the feed-forward, where a spec names no other.
pub(crate) const EXPERTS: &str = "experts";
const SHARED_EXPERT_GATE: &str = "shared_expert_gate";
const SELECTION_BIAS: (&str, &str) = ("moe_statics", "e_score_correction_bias");
// DeepSeek V3's selection bias, a flat `[experts]` vector
const MLP_SELECTION_BIAS: &str = "e_score_correction_bias";
const ROUTER_SELECTION_BIAS: &str = "gate.e_score_correction_bias";
// DeepSeek V3 divides by the weights' sum plus this
const SIGMOID_NORM_MIN: f32 = 1e-20;
// sparsemixer routes each token to two experts by construction
const SPARSE_MIXER_EXPERTS: usize = 2;

/// How a layer's router picks its experts and weighs them.
#[derive(Clone, Copy, Debug)]
pub enum MoeRouting {
    /// Softmax over the router logits, then the top `k`, renormalized to sum to one when asked.
    TopK { k: usize, renormalize: bool },
    /// The top `k` of the router's logits, weighed by their sigmoids, renormalized to sum to one when asked (Cohere2 MoE).
    SigmoidTopK { k: usize, renormalize: bool },
    /// Phi-3.5-MoE's sparsemixer: the top two experts, each weighed by a softmax masked at the jitter threshold.
    SparseMixer { jitter_eps: f64 },
    /// ERNIE 4.5: the router and a per-expert selection bias (`moe_statics.e_score_correction_bias`) in f32; the top
    /// `k` of softmax plus bias, weighed by their softmax renormalized over a sum clamped at `norm_min`.
    BiasedTopK { k: usize, norm_min: f32 },
    /// DeepSeek V3's (K-EXAONE's): the f32 router's sigmoid scores, the top `k` of scores plus a flat
    /// `e_score_correction_bias`, weighed by their scores, renormalized when asked, times `scale`.
    SigmoidBiasedTopK {
        k: usize,
        renormalize: bool,
        scale: f32,
        groups: Option<ExpertGroups>,
        bias: SelectionBias,
    },
    /// The f32 router's top `k` of scores plus a bias, where there is one, weighed as [`ScoredRouting`] says.
    Scored(ScoredRouting),
}

/// What a router's logits become before the selection bias is added.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterScore {
    Sigmoid,
    Softmax,
    /// The logits themselves, their choices weighed by their sigmoids (Kolibri-1).
    Logit,
}

/// The top `k` of scores plus a selection bias, weighed by the unbiased scores.
#[derive(Clone, Copy, Debug)]
pub struct ScoredRouting {
    pub k: usize,
    pub score: RouterScore,
    pub renormalize: bool,
    pub scale: f32,
    /// `tanh(logits / cap) * cap` before the scores (Laguna).
    pub softcap: Option<f32>,
    pub bias: Option<SelectionBias>,
}

impl ScoredRouting {
    /// (weights, experts), each `[tokens, k]`, for f32 `logits` and a `[1, experts]` bias.
    fn route(&self, logits: &Tensor, bias: Option<&Tensor>) -> Result<(Tensor, Tensor)> {
        let logits = match self.softcap {
            Some(cap) => inference_quant::softcap(logits, cap)?,
            None => logits.clone(),
        };
        let (score_function, selected_weight) = match self.score {
            RouterScore::Sigmoid => (
                MoeRouterScoreFunction::Sigmoid,
                MoeRouterSelectedWeight::Score,
            ),
            RouterScore::Softmax => (
                MoeRouterScoreFunction::Softmax,
                MoeRouterSelectedWeight::Score,
            ),
            RouterScore::Logit => (
                MoeRouterScoreFunction::Raw,
                MoeRouterSelectedWeight::Sigmoid,
            ),
        };
        let topk = crate::ops::moe_router_topk(
            &logits,
            MoeRouterTopKConfig {
                top_k: self.k,
                score_function,
                selected_weight,
                renormalize: self.renormalize,
                norm_min: SIGMOID_NORM_MIN,
                output_scale: self.scale,
                logit_clip: None,
            },
            bias,
            None,
        )?;
        Ok((topk.values, topk.indices))
    }
}

/// A router kept in f32 and its selection bias, under one module (K2 Horizon's value experts).
pub(super) struct ScoredRouter {
    gate: Linear,
    bias: Option<Tensor>,
    routing: ScoredRouting,
}

impl ScoredRouter {
    pub fn new(
        hidden_size: usize,
        num_experts: usize,
        routing: ScoredRouting,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let gate =
            layers::linear_no_bias(hidden_size, num_experts, vb.clone().set_dtype(DType::F32))?;
        let bias = routing
            .bias
            .map(|at| load_bias(&vb, at.path(), num_experts))
            .transpose()?;
        Ok(Self {
            gate,
            bias,
            routing,
        })
    }

    /// (weights, experts) of `[tokens, hidden]` rows.
    pub fn route(&self, xs: &Tensor) -> Result<(Tensor, Tensor)> {
        let logits = inference_tensor::vulkan::exact_f32_products(|| {
            self.gate.forward(&xs.to_dtype(DType::F32)?)
        })?;
        self.routing.route(&logits, self.bias.as_ref())
    }

    pub fn add_residual(&self, uvb: &UnVarBuilder) {
        uvb.add(&self.gate);
        if let (Some(bias), Some(at)) = (&self.bias, self.routing.bias) {
            uvb.add_tensor(at.path(), bias.flatten_all().expect("a contiguous bias"));
        }
    }
}

// a flat `[experts]` bias as the router kernels take it, `[1, experts]` in f32
fn load_bias(vb: &ShardedVarBuilder, name: &str, num_experts: usize) -> Result<Tensor> {
    vb.get_with_hints_dtype(num_experts, name, Default::default(), DType::F32)?
        .reshape((1, num_experts))
}

/// Where a layer's router is and what it reads.
#[derive(Clone, Copy, Debug)]
pub struct RouterSpec {
    /// The router's module in the feed-forward.
    pub name: &'static str,
    /// It reads the layer's own input, before any norm, not the feed-forward's (SmallThinker).
    pub reads_layer_input: bool,
    /// Multiplies the router's logits (Muse Spark).
    pub logit_scale: Option<f64>,
}

impl Default for RouterSpec {
    fn default() -> Self {
        Self {
            name: ROUTER,
            reads_layer_input: false,
            logit_scale: None,
        }
    }
}

/// Small experts shared by `group` neighbouring experts: a token routed to one also runs the group's, by the same
/// weight times `scale` (GroveMoE).
#[derive(Clone, Copy, Debug)]
pub struct GroupExpertsSpec {
    pub name: &'static str,
    pub group: usize,
    pub intermediate_size: usize,
    pub scale: f64,
}

/// Where the checkpoint keeps DeepSeek V3's selection bias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionBias {
    /// Beside the router, in the feed-forward (K-EXAONE, MiniMax M2).
    InFeedForward,
    /// In the router's module, as DeepSeek V3 has it.
    InRouter,
    /// Under this path in the feed-forward (AFMoE's `expert_bias`).
    At(&'static str),
    /// Under this path in the layer, outside the feed-forward (Kolibri-1).
    InLayer(&'static str),
}

impl SelectionBias {
    fn path(self) -> &'static str {
        match self {
            Self::InFeedForward => MLP_SELECTION_BIAS,
            Self::InRouter => ROUTER_SELECTION_BIAS,
            Self::At(path) | Self::InLayer(path) => path,
        }
    }
}

impl MoeRouting {
    pub fn experts_per_token(self) -> usize {
        match self {
            Self::TopK { k, .. }
            | Self::SigmoidTopK { k, .. }
            | Self::BiasedTopK { k, .. }
            | Self::SigmoidBiasedTopK { k, .. }
            | Self::Scored(ScoredRouting { k, .. }) => k,
            Self::SparseMixer { .. } => SPARSE_MIXER_EXPERTS,
        }
    }

    /// Whether a bias, one an expert, moves the choice.
    pub(crate) fn is_biased(self) -> bool {
        matches!(self, Self::BiasedTopK { .. }) || self.selection_bias().is_some()
    }

    // the flat bias of the kinds that name where it is
    fn selection_bias(self) -> Option<SelectionBias> {
        match self {
            Self::SigmoidBiasedTopK { bias, .. } => Some(bias),
            Self::Scored(routing) => routing.bias,
            _ => None,
        }
    }
}

/// The experts a stack's MoE layers route over.
#[derive(Clone, Debug)]
pub struct MoeSpec {
    pub num_experts: usize,
    pub intermediate_size: usize,
    pub routing: MoeRouting,
    /// The router is quantized like a projection; otherwise it stays a plain linear with a LoRA site.
    pub quantized_router: bool,
    pub expert_names: ExpertProjNames,
    /// The feed-forward's name in the layer: `mlp`, Mixtral's `block_sparse_moe`, or none for one kept in the layer
    /// itself (Step-3.5).
    pub name: &'static str,
    /// Layers that keep a dense MLP instead.
    pub dense_layers: Vec<usize>,
    /// Whether a captured CUDA decode graph has been trusted with these experts.
    pub cuda_decode_graphs: bool,
    pub shared_expert: Option<SharedExpertSpec>,
}

/// An MLP every token runs beside the routed experts.
#[derive(Clone, Copy, Debug)]
pub struct SharedExpertSpec {
    pub intermediate_size: usize,
    /// `shared_expert` (Qwen2-MoE) or `shared_experts` (ERNIE 4.5, its experts fused into one MLP).
    pub name: &'static str,
    /// Scaled by `sigmoid(shared_expert_gate(x))`, as Qwen2-MoE's is.
    pub gated: bool,
    /// The layer gives the mean of the routed and shared outputs rather than their sum (Command A Plus).
    pub averaged: bool,
}

enum Router {
    Quantized(Arc<dyn QuantMethod>),
    Plain {
        gate: Linear,
        lora: Option<Arc<LoraSiteHandle>>,
    },
    /// An f32 router and its selection bias (`[1, experts]`), if it has one.
    F32 {
        gate: Linear,
        bias: Option<Tensor>,
    },
}

struct GroupExperts {
    experts: MoEExperts,
    // the group of each expert
    groups: Tensor,
    scale: f64,
}

impl GroupExperts {
    fn forward(&self, xs: &Tensor, weights: &Tensor, experts: &Tensor) -> Result<Tensor> {
        let ids = self
            .groups
            .index_select(&experts.to_dtype(DType::U32)?.flatten_all()?, 0)?
            .reshape(experts.shape())?;
        self.experts.forward(xs, (weights * self.scale)?, &ids)
    }
}

/// A router and its experts, as [`MoeSpec`] describes them.
pub struct SparseMoe {
    router: Router,
    experts: MoEExperts,
    routing: MoeRouting,
    name: &'static str,
    cuda_decode_graphs: bool,
    shared_expert: Option<Box<SharedExpert>>,
    group_experts: Option<Box<GroupExperts>>,
    latent: Option<Box<LatentExperts>>,
    router_spec: RouterSpec,
}

struct SharedExpert {
    mlp: layers::Mlp,
    name: &'static str,
    averaged: bool,
    gate: Option<(Linear, Option<Arc<LoraSiteHandle>>)>,
}

impl SharedExpert {
    fn forward(&self, xs: &Tensor, xs_flat: &Tensor) -> Result<Tensor> {
        let out = self.mlp.forward(xs)?;
        let Some((gate, lora)) = &self.gate else {
            return Ok(out);
        };
        let (b_size, seq_len, _) = xs.dims3()?;
        let gate_logits = gate.forward(xs_flat)?;
        let gate_logits = match lora {
            Some(site) => inference_quant::apply_dynamic_lora_delta(site, xs_flat, gate_logits)?,
            None => gate_logits,
        };
        let gate =
            inference_tensor::nn::ops::sigmoid(&gate_logits)?.reshape((b_size, seq_len, 1))?;
        out.broadcast_mul(&gate)
    }
}

impl SparseMoe {
    pub(super) fn new(
        decoder: &DecoderSpec,
        spec: &MoeSpec,
        load: &LayerLoad<'_>,
        vb: ShardedVarBuilder,
        // the layer's own weights, for a bias outside the feed-forward
        layer_vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let (hidden_size, quantization_config) =
            (decoder.hidden_size, &decoder.quantization_config);
        let router_name = decoder.router.name;
        let acts = decoder.layer_acts(load.layer_idx);
        let router = if let MoeRouting::BiasedTopK { .. }
        | MoeRouting::SigmoidBiasedTopK { .. }
        | MoeRouting::Scored(_) = spec.routing
        {
            let router_vb = vb
                .pp(router_name)
                .set_device(load.device.clone())
                .set_dtype(DType::F32);
            let gate = layers::linear_no_bias(hidden_size, spec.num_experts, router_vb)?;
            let bias_vb = vb.clone().set_device(load.device.clone());
            let bias = match (spec.routing, spec.routing.selection_bias()) {
                (_, Some(SelectionBias::InLayer(path))) => Some(load_bias(
                    &layer_vb.set_device(load.device.clone()),
                    path,
                    spec.num_experts,
                )?),
                (_, Some(bias)) => Some(load_bias(&bias_vb, bias.path(), spec.num_experts)?),
                (MoeRouting::BiasedTopK { .. }, None) => {
                    Some(bias_vb.pp(SELECTION_BIAS.0).get_with_hints_dtype(
                        (1, spec.num_experts),
                        SELECTION_BIAS.1,
                        Default::default(),
                        DType::F32,
                    )?)
                }
                _ => None,
            };
            Router::F32 { gate, bias }
        } else if spec.quantized_router {
            Router::Quantized(inference_quant::linear_no_bias(
                hidden_size,
                spec.num_experts,
                quantization_config,
                vb.pp(router_name),
            )?)
        } else {
            let gate_vb = vb.pp(router_name).set_device(load.device.clone());
            Router::Plain {
                gate: layers::linear_no_bias(hidden_size, spec.num_experts, gate_vb.clone())?,
                lora: inference_quant::register_dynamic_lora_site(
                    &gate_vb,
                    inference_quant::LoraLinearSpec::replicated(hidden_size, spec.num_experts),
                )?,
            }
        };
        let latent = decoder
            .latent_experts
            .map(|latent| {
                if spec.shared_expert.is_some() || decoder.group_experts.is_some() {
                    inference_tensor::bail!("latent experts run with no others beside them");
                }
                LatentExperts::new(latent, decoder, load, &vb).map(Box::new)
            })
            .transpose()?;
        let k = spec.routing.experts_per_token();
        let (experts_width, experts_per_row) = match decoder.latent_experts {
            Some(latent) => (latent.width, latent.experts_per_row(k)),
            None => (hidden_size, k),
        };
        let experts = MoEExperts::new_in(
            &MoEExpertsConfig {
                num_experts: spec.num_experts,
                num_experts_per_tok: experts_per_row,
                hidden_size: experts_width,
                moe_intermediate_size: spec.intermediate_size,
                expert_proj_names: spec.expert_names,
                gated: true,
            },
            ExpertPlace {
                vb: vb.clone(),
                dir: decoder.experts_name.unwrap_or(EXPERTS),
                layer_device: load.device.clone(),
                loading_isq: load.loading_isq,
            },
            load.comm,
            quantization_config,
            acts.experts,
        )?;
        let shared_expert = spec
            .shared_expert
            .map(|shared| -> Result<Box<SharedExpert>> {
                let gate = shared
                    .gated
                    .then(|| -> Result<_> {
                        let gate_vb = vb.pp(SHARED_EXPERT_GATE).set_device(load.device.clone());
                        Ok((
                            layers::linear_no_bias(hidden_size, 1, gate_vb.clone())?,
                            inference_quant::register_dynamic_lora_site(
                                &gate_vb,
                                inference_quant::LoraLinearSpec::replicated(hidden_size, 1),
                            )?,
                        ))
                    })
                    .transpose()?;
                Ok(Box::new(SharedExpert {
                    mlp: layers::Mlp::new(
                        vb.pp(shared.name),
                        hidden_size,
                        shared.intermediate_size,
                        quantization_config,
                        acts.mlp,
                        load.comm,
                    )?,
                    name: shared.name,
                    averaged: shared.averaged,
                    gate,
                }))
            })
            .transpose()?;
        let group_experts = decoder
            .group_experts
            .map(|group| -> Result<_> {
                if group.group == 0 || !spec.num_experts.is_multiple_of(group.group) {
                    inference_tensor::bail!(
                        "{} experts do not split into groups of {}",
                        spec.num_experts,
                        group.group
                    );
                }
                let groups = (0..spec.num_experts)
                    .map(|expert| (expert / group.group) as u32)
                    .collect::<Vec<_>>();
                Ok(Box::new(GroupExperts {
                    experts: MoEExperts::new_direct(
                        &MoEExpertsConfig {
                            num_experts: spec.num_experts / group.group,
                            num_experts_per_tok: spec.routing.experts_per_token(),
                            hidden_size,
                            moe_intermediate_size: group.intermediate_size,
                            expert_proj_names: spec.expert_names,
                            gated: true,
                        },
                        vb.pp(group.name).set_device(load.device.clone()),
                        load.comm,
                        load.loading_isq,
                        quantization_config,
                        acts.experts,
                    )?,
                    groups: Tensor::from_vec(groups, spec.num_experts, load.device)?,
                    scale: group.scale,
                }))
            })
            .transpose()?;
        Ok(Self {
            router,
            experts,
            group_experts,
            latent,
            router_spec: decoder.router,
            routing: spec.routing,
            name: spec.name,
            cuda_decode_graphs: spec.cuda_decode_graphs,
            shared_expert,
        })
    }

    pub(super) fn reads_layer_input(&self) -> bool {
        self.router_spec.reads_layer_input
    }

    /// The experts over `xs`, routed by `router_input`: `xs` itself unless the router reads something else.
    pub(super) fn forward(&self, xs: &Tensor, router_input: &Tensor) -> Result<Tensor> {
        let (b_size, seq_len, hidden) = xs.dims3()?;
        let xs_flat = xs.reshape(((), hidden))?;
        let routed_by = router_input.reshape(((), hidden))?;
        let logits = inference_tensor::vulkan::exact_f32_products(|| {
            let logits = match &self.router {
                Router::Quantized(gate) => gate.forward(&routed_by)?,
                Router::Plain { gate, lora } => {
                    let logits = gate.forward(&routed_by)?;
                    match lora {
                        Some(site) => {
                            inference_quant::apply_dynamic_lora_delta(site, &routed_by, logits)?
                        }
                        None => logits,
                    }
                }
                Router::F32 { gate, .. } => gate.forward(&routed_by.to_dtype(DType::F32)?)?,
            };
            match self.router_spec.logit_scale {
                Some(scale) => logits * scale,
                None => Ok(logits),
            }
        })?;
        let (weights, experts) = match self.routing {
            MoeRouting::TopK { k, renormalize } | MoeRouting::SigmoidTopK { k, renormalize } => {
                let score_function = match self.routing {
                    MoeRouting::SigmoidTopK { .. } => MoeRouterScoreFunction::Sigmoid,
                    _ => MoeRouterScoreFunction::Softmax,
                };
                let topk = crate::ops::moe_router_topk(
                    &logits,
                    MoeRouterTopKConfig {
                        top_k: k,
                        score_function,
                        selected_weight: MoeRouterSelectedWeight::Score,
                        renormalize,
                        norm_min: 0.0,
                        output_scale: 1.0,
                        logit_clip: None,
                    },
                    None,
                    None,
                )?;
                (topk.values, topk.indices)
            }
            MoeRouting::SparseMixer { jitter_eps } => {
                let (weights, experts) = sparsemixer(&logits, jitter_eps)?;
                (weights.to_dtype(DType::F32)?, experts)
            }
            MoeRouting::BiasedTopK { k, norm_min } => {
                let Router::F32 {
                    bias: Some(bias), ..
                } = &self.router
                else {
                    inference_tensor::bail!("biased top-k routing without its f32 router");
                };
                let topk = crate::ops::moe_router_topk(
                    &logits,
                    MoeRouterTopKConfig {
                        top_k: k,
                        score_function: MoeRouterScoreFunction::Softmax,
                        selected_weight: MoeRouterSelectedWeight::Score,
                        renormalize: true,
                        norm_min,
                        output_scale: 1.0,
                        logit_clip: None,
                    },
                    Some(bias),
                    None,
                )?;
                (topk.values, topk.indices)
            }
            MoeRouting::SigmoidBiasedTopK {
                k,
                renormalize,
                scale,
                groups,
                ..
            } => {
                let Router::F32 {
                    bias: Some(bias), ..
                } = &self.router
                else {
                    inference_tensor::bail!("sigmoid biased top-k routing without its f32 router");
                };
                let config = MoeRouterTopKConfig {
                    top_k: k,
                    score_function: MoeRouterScoreFunction::Sigmoid,
                    selected_weight: MoeRouterSelectedWeight::Score,
                    renormalize,
                    norm_min: SIGMOID_NORM_MIN,
                    output_scale: scale,
                    logit_clip: None,
                };
                let topk = match groups {
                    Some(groups) => {
                        crate::ops::moe_router_grouped_topk(&logits, config, bias, groups)?
                    }
                    None => crate::ops::moe_router_topk(&logits, config, Some(bias), None)?,
                };
                (topk.values, topk.indices)
            }
            MoeRouting::Scored(routing) => {
                let bias = match &self.router {
                    Router::F32 { bias, .. } => bias.as_ref(),
                    _ => None,
                };
                routing.route(&logits, bias)?
            }
        };
        let grouped = self
            .group_experts
            .as_ref()
            .map(|group| group.forward(xs, &weights, &experts))
            .transpose()?;
        let Some(shared_expert) = &self.shared_expert else {
            let routed = match &self.latent {
                Some(latent) => latent.forward(&self.experts, xs, &weights, &experts)?,
                None => self.experts.forward(xs, weights, &experts)?,
            };
            let routed = match grouped {
                Some(grouped) => (routed + grouped)?,
                None => routed,
            };
            return routed
                .reshape((b_size, seq_len, hidden))?
                .to_dtype(xs.dtype());
        };
        // the shared expert runs while offloaded experts' misses are on the CPU
        let (routed, shared) =
            self.experts
                .forward_overlapping(xs, weights, &experts, &mut || {
                    shared_expert.forward(xs, &xs_flat)
                })?;
        let routed = match grouped {
            Some(grouped) => (routed + grouped)?,
            None => routed,
        };
        let routed = routed
            .reshape((b_size, seq_len, hidden))?
            .to_dtype(xs.dtype())?;
        let sum = (routed + shared)?;
        match shared_expert.averaged {
            true => sum / 2.,
            false => Ok(sum),
        }
    }

    pub(super) fn name(&self) -> &'static str {
        self.name
    }

    pub(super) fn cuda_decode_graphs(&self) -> bool {
        self.cuda_decode_graphs
    }

    /// A plain router, which ISQ leaves alone.
    pub(super) fn add_residual(&self, uvb: &UnVarBuilder) {
        match &self.router {
            Router::Plain { gate, .. } => uvb.pp(self.router_spec.name).add(gate),
            Router::F32 { gate, bias } => {
                uvb.pp(self.router_spec.name).add(gate);
                match (bias, self.routing.selection_bias()) {
                    (None, _) | (_, Some(SelectionBias::InLayer(_))) => {}
                    (Some(bias), Some(at)) => {
                        uvb.add_tensor(at.path(), bias.flatten_all().expect("a contiguous bias"));
                    }
                    (Some(bias), None) => uvb
                        .pp(SELECTION_BIAS.0)
                        .add_tensor(SELECTION_BIAS.1, bias.clone()),
                }
            }
            Router::Quantized(_) => {}
        }
        if let Some(latent) = &self.latent {
            latent.add_residual(uvb);
        }
        if let Some((gate, _)) = self
            .shared_expert
            .as_ref()
            .and_then(|shared| shared.gate.as_ref())
        {
            uvb.pp(SHARED_EXPERT_GATE).add(gate);
        }
    }

    /// The selection bias a checkpoint keeps in the layer, outside the feed-forward.
    pub(super) fn add_layer_residual(&self, uvb_l: &UnVarBuilder) {
        if let (
            Router::F32 {
                bias: Some(bias), ..
            },
            Some(SelectionBias::InLayer(path)),
        ) = (&self.router, self.routing.selection_bias())
        {
            uvb_l.add_tensor(path, bias.flatten_all().expect("a contiguous bias"));
        }
    }

    /// A quantized router, which a MoE-experts-only ISQ leaves alone too.
    pub(super) fn add_projections(&self, uvb: &UnVarBuilder) {
        if let Router::Quantized(gate) = &self.router {
            uvb.pp(self.router_spec.name).add(gate);
        }
        if let Some(latent) = &self.latent {
            latent.add_projections(uvb);
        }
        if let Some(shared_expert) = &self.shared_expert {
            let uvb = uvb.pp(shared_expert.name);
            uvb.pp("gate_proj").add(&shared_expert.mlp.gate);
            uvb.pp("up_proj").add(&shared_expert.mlp.up);
            uvb.pp("down_proj").add(&shared_expert.mlp.down);
        }
    }
}

/// Phi-3.5-MoE's top-2 routing: (weights, experts), each `[tokens, 2]`.
fn sparsemixer(scores: &Tensor, jitter_eps: f64) -> Result<(Tensor, Tensor)> {
    let top1 = scores.argmax_keepdim(D::Minus1)?;
    let weight1 = masked_softmax_at(scores, scores, &top1, jitter_eps)?;
    let masked_scores = scores.scatter_add(
        &top1.broadcast_as(scores.shape())?.contiguous()?,
        &(scores.ones_like()? * f64::NEG_INFINITY)?,
        D::Minus1,
    )?;
    let top2 = masked_scores.argmax_keepdim(D::Minus1)?;
    let weight2 = masked_softmax_at(scores, &masked_scores, &top2, jitter_eps)?;
    Ok((
        Tensor::cat(&[weight1, weight2], D::Minus1)?,
        Tensor::cat(&[top1, top2], D::Minus1)?,
    ))
}

/// The softmax weight of `selected` over `candidates`, masking those further than `2 * jitter_eps` below it.
fn masked_softmax_at(
    scores: &Tensor,
    candidates: &Tensor,
    selected: &Tensor,
    jitter_eps: f64,
) -> Result<Tensor> {
    let threshold = candidates.gather(selected, D::Minus1)?;
    let factor = scores.abs()?.broadcast_minimum(&threshold)?;
    let mask = threshold
        .broadcast_sub(scores)?
        .broadcast_div(&factor)?
        .gt(2. * jitter_eps)?;
    let gates = inference_tensor::nn::ops::softmax_last_dim(&masked_fill(
        candidates,
        &mask,
        f64::NEG_INFINITY,
    )?)?;
    gates.gather(selected, D::Minus1)
}

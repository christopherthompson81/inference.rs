//! Unified MoE experts layer supporting multiple backends and weight formats.
//!
//! `MoEExperts` does NOT carry the gate (router); the caller computes routing. Three orthogonal
//! axes, each in one place: [`config`] (which backend to run), [`checkpoint`] (what's on disk ->
//! canonical ENK), and [`backends`] (materialize + forward). [`forward`] holds the per-call shapes.

mod backends;
mod checkpoint;
pub use checkpoint::{expert_stack_available, rebuild_expert_projection};
mod config;
mod expert_cache;
mod forward;
#[cfg(test)]
mod gguf_tests;
#[cfg(feature = "cuda")]
mod offload;
mod ungated;
mod vulkan_offload;
#[cfg(feature = "cuda")]
pub use offload::{SPLIT_MAX_TOKENS as OFFLOADED_GRAPH_MAX_TOKENS, offload_activity};

/// Experts an offloaded layer's prompt stages on the device at once: its uncached experts run in groups of this many,
/// so the staging takes a group's room rather than a whole layer's.
pub const OFFLOAD_STAGING_EXPERTS: usize = 64;

use inference_quant::{
    IsqType, LoraExpertExecution, LoraExpertProjectionNames, LoraExpertSiteHandle,
    LoraExpertSiteSpec, LoraSiteKey, QuantizedConfig, Shard, ShardedVarBuilder, SumAllReduce,
};
use inference_tensor::{Device, Result, Tensor};
use std::sync::Arc;

use crate::layers::Activation;

pub use config::{ExpertProj, ExpertProjNames, MoEExpertsConfig, prelog_moe_backend};

#[cfg(feature = "cutile")]
use backends::CutileExpertsWeights;
#[cfg(feature = "cutile")]
use backends::CutileFp8ExpertsWeights;
#[cfg(feature = "cuda")]
use backends::CutlassExpertsWeights;
use backends::{
    FastExpertsWeights, FusedExpertsWeights, StackedExpertWeights, experts_are_prequantized,
};
use checkpoint::ExpertCheckpoint;
use config::{BackendChoice, MoEExpertsBackend};
use forward::{ExpertRotations, MoEForward, MoEForwardConfig, MoEForwardShape};

/// MoE experts layer without the gate; the caller computes routing weights + topk indices.
pub struct MoEExperts {
    backend: MoEExpertsBackendImpl,
    lora_site: Option<Arc<LoraExpertSiteHandle>>,
    act: Activation,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    num_experts: usize,
    num_experts_per_tok: usize,
    all_reduce: SumAllReduce,
    world_size: usize,
    // for a backend that reads folded blocks as stored; `Fast` layers hold their own
    rotations: ExpertRotations,
}

enum MoEExpertsBackendImpl {
    Fused(FusedExpertsWeights),
    #[cfg(feature = "cutile")]
    Cutile(CutileExpertsWeights),
    #[cfg(feature = "cutile")]
    CutileFp8(CutileFp8ExpertsWeights),
    #[cfg(feature = "cuda")]
    Cutlass(CutlassExpertsWeights),
    Fast(FastExpertsWeights),
    MappedCpu(Box<MappedCpuExperts>),
    Vulkan(Box<VulkanExperts>),
    VulkanOffloaded(Box<vulkan_offload::VulkanOffloadedExperts>),
    #[cfg(feature = "cuda")]
    Offloaded(Box<offload::OffloadedExperts>),
    Ungated(ungated::UngatedExpertsWeights),
}

/// Resident CPU experts read in place from a GGUF mapping: the block kernels over the file's own bytes, so loading
/// copies nothing and the pages stay reclaimable.
struct MappedCpuExperts {
    // gate, up, down; each `[experts, rows, cols]`
    stacks: [inference_quant::MappedBlocks; 3],
    act: inference_quant::MoeGlu,
}

impl MappedCpuExperts {
    fn forward(&self, forward: &MoEForward, config: MoEForwardConfig) -> Result<Tensor> {
        // a Vulkan layer's experts with no Vulkan kernel for their type run here, on the host
        if forward.xs.device().is_vulkan() {
            inference_tensor::vulkan::note_cpu_fallback(
                "moe_experts_mapped_cpu",
                forward.xs.dtype(),
            );
        }
        let [gate, up, down] = self.stacks.each_ref().map(|blocks| {
            inference_quant::cpu_experts::CpuExpertProjection {
                ty: blocks.ty,
                bytes: blocks.bytes(),
                rows: blocks.dims[1],
                cols: blocks.dims[2],
                scales: None,
            }
        });
        let experts = inference_quant::cpu_experts::CpuExperts {
            gate: inference_quant::cpu_experts::CpuExpertGate::Glu {
                gate,
                act: self.act,
            },
            up,
            down,
            down_rotation: forward.down_rotation,
        };
        backends::run_cpu_experts(&experts, forward, config, None)
    }
}

/// GGUF experts in a Vulkan device's memory, their blocks copied once: gate and up through the expert matvec, the
/// activation, then down.
struct VulkanExperts {
    gate_up: VulkanGateUp,
    // `(experts, rows, cols)`
    down: inference_tensor::vulkan::BlockWeight,
    act: inference_tensor::vulkan::GluAct,
    // whether routes may be SKIP_ROUTE (an offloaded layer's), zero for this stack
    skips: bool,
    // gate's, up's and down's output scales (F32), one an expert (`[experts]`, checkpoint NVFP4's second level) or one a
    // row of each (`[experts, rows]`, NVFP4_KS)
    scales: [Option<Tensor>; 3],
}

// ids' experts' scales, a scale a row undoing `row_scaled_input`
fn route_scales(scales: &Tensor, ids: &Tensor) -> Result<Tensor> {
    let routed = scales.index_select(&ids.flatten_all()?, 0)?;
    if scales.rank() == 1 {
        return Ok(routed);
    }
    routed / inference_tensor::vulkan::ROW_SCALED_INPUT
}

fn row_scaled_input(x: &Tensor, scales: &Option<Tensor>) -> Result<Tensor> {
    if scales.as_ref().is_none_or(|scales| scales.rank() == 1) {
        return Ok(x.clone());
    }
    x.to_dtype(inference_tensor::DType::F32)? * inference_tensor::vulkan::ROW_SCALED_INPUT
}

enum VulkanGateUp {
    Separate([inference_tensor::vulkan::BlockWeight; 2]),
    // one stack of each expert's gate rows then its up rows (a GGUF's `ffn_gate_up_exps`), one matvec for both
    Fused(inference_tensor::vulkan::BlockWeight),
}

impl VulkanExperts {
    fn forward(&self, forward: &MoEForward, config: MoEForwardConfig) -> Result<Tensor> {
        self.forward_with(None, forward, config, None)
    }

    /// As `forward`, routes at or past `base` reading `host`'s experts (an offloaded layer's, the same shapes), copied
    /// into this stack's slots a route of `dst` names as they are read.
    fn forward_with(
        &self,
        host: Option<(&VulkanExperts, usize, Option<&Tensor>)>,
        forward: &MoEForward,
        config: MoEForwardConfig,
        scale_ids: Option<&Tensor>,
    ) -> Result<Tensor> {
        let ys = self.route_outputs(host, forward, config, scale_ids, None)?;
        self.combine(&ys, forward, config, scale_ids)
    }

    /// Each route's output before its routing weight, `(tokens * k, hidden)`: zeros where this stack skips the route,
    /// or with `into` (another stack's route outputs, past SPLIT_MAX_ROUTES routes) its rows there, this stack's routes
    /// written into it.
    fn route_outputs(
        &self,
        host: Option<(&VulkanExperts, usize, Option<&Tensor>)>,
        forward: &MoEForward,
        config: MoEForwardConfig,
        scale_ids: Option<&Tensor>,
        into: Option<&Tensor>,
    ) -> Result<Tensor> {
        let down = &self.down;
        let (tokens, k) = (forward.shape.num_tokens, config.num_experts_per_tok);
        // the matvecs quantize f32 and 16-bit activations themselves
        let xs = match forward.xs_flat.dtype() {
            inference_tensor::DType::BF16 | inference_tensor::DType::F16 => {
                forward.xs_flat.contiguous()?
            }
            _ => forward
                .xs_flat
                .to_dtype(inference_tensor::DType::F32)?
                .contiguous()?,
        };
        let ids = forward
            .topk_ids
            .to_dtype(inference_tensor::DType::U32)?
            .reshape((tokens, k))?
            .contiguous()?;
        let mat_vec = |w: &inference_tensor::vulkan::BlockWeight,
                       w_host: Option<&inference_tensor::vulkan::BlockWeight>,
                       x: &Tensor,
                       x_div: usize,
                       scales: &Option<Tensor>| {
            let x = &row_scaled_input(x, scales)?;
            match (w_host, host) {
                (Some(w_host), Some((_, base, dst))) => {
                    w.expert_mat_vec_split(w_host, base, x, &ids, x_div, dst)
                }
                _ if self.skips => w.expert_mat_vec_skipping(x, &ids, x_div),
                _ => w.expert_mat_vec(x, &ids, x_div),
            }
        };
        // scales follow each route's expert, not the slot an offloaded layer's tables route it to
        let scales_of =
            |scales: &Tensor| -> Result<Tensor> { route_scales(scales, scale_ids.unwrap_or(&ids)) };
        let scaled = |y: Tensor, scales: &Option<Tensor>| match scales {
            Some(scales) => y.broadcast_mul(&scales_of(scales)?.reshape((tokens * k, ()))?),
            None => Ok(y),
        };
        let host_gate_up = host.map(|(host, _, _)| &host.gate_up);
        let [gate_scales, up_scales, down_scales] = &self.scales;
        let (g, u) = match (&self.gate_up, host_gate_up) {
            (VulkanGateUp::Separate([gate, up]), Some(VulkanGateUp::Separate([hg, hu]))) => (
                mat_vec(gate, Some(hg), &xs, k, gate_scales)?,
                mat_vec(up, Some(hu), &xs, k, up_scales)?,
            ),
            (VulkanGateUp::Separate([gate, up]), _) => (
                mat_vec(gate, None, &xs, k, gate_scales)?,
                mat_vec(up, None, &xs, k, up_scales)?,
            ),
            (VulkanGateUp::Fused(gate_up), host_gate_up) => {
                let w_host = match host_gate_up {
                    Some(VulkanGateUp::Fused(h)) => Some(h),
                    _ => None,
                };
                let both = mat_vec(gate_up, w_host, &xs, k, gate_scales)?;
                let rows = both.dim(1)? / 2;
                (both.narrow(1, 0, rows)?, both.narrow(1, rows, rows)?)
            }
        };
        let (g, u) = (scaled(g, gate_scales)?, scaled(u, up_scales)?);
        let hidden = match inference_tensor::vulkan::glu(&g, &u, self.act)? {
            Some(hidden) => hidden,
            None => {
                let g = g.contiguous()?;
                match self.act {
                    inference_tensor::vulkan::GluAct::Gelu => (g.gelu()? * u.contiguous()?)?,
                    inference_tensor::vulkan::GluAct::SoftcapSilu { gate, up } => {
                        crate::ops::softcap_silu_mul(&g, &u, gate, up)?
                    }
                    inference_tensor::vulkan::GluAct::ClampedSilu { gate, up } => {
                        crate::ops::clamped_silu_mul(&g, &u.contiguous()?, gate, up)?
                    }
                    _ => (inference_tensor::nn::ops::silu(&g)? * u.contiguous()?)?,
                }
            }
        };
        let hidden = match forward.down_rotation {
            Some(rotation) => rotation.rotate(&hidden)?,
            None => hidden,
        };
        match into {
            Some(into) => down.expert_mat_vec_skipping_into(
                &row_scaled_input(&hidden, down_scales)?,
                &ids,
                1,
                into,
            ),
            None => mat_vec(
                down,
                host.map(|(host, _, _)| &host.down),
                &hidden,
                1,
                down_scales,
            ),
        }
    }

    /// Route outputs summed by their routing weights (and the down projection's scales), a token's routes in order.
    fn combine(
        &self,
        ys: &Tensor,
        forward: &MoEForward,
        config: MoEForwardConfig,
        scale_ids: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (tokens, k) = (forward.shape.num_tokens, config.num_experts_per_tok);
        let scales_of = |scales: &Tensor| -> Result<Tensor> {
            let ids = forward
                .topk_ids
                .to_dtype(inference_tensor::DType::U32)?
                .flatten_all()?;
            route_scales(scales, scale_ids.unwrap_or(&ids))
        };
        let down_scales = &self.scales[2];
        let weights = forward
            .topk_weights
            .to_dtype(inference_tensor::DType::F32)?
            .reshape((tokens, 1, k))?;
        // one an expert folds into the routing weights, one a row scales the outputs
        let (weights, ys) = match down_scales {
            Some(scales) if scales.rank() == 1 => (
                (weights * scales_of(scales)?.reshape((tokens, 1, k))?)?,
                ys.clone(),
            ),
            Some(scales) => (weights, ys.broadcast_mul(&scales_of(scales)?)?),
            None => (weights, ys.clone()),
        };
        if matches!(
            forward.original_dtype,
            inference_tensor::DType::F32
                | inference_tensor::DType::BF16
                | inference_tensor::DType::F16
        ) {
            let weights = weights.reshape((tokens, k))?.contiguous()?;
            return inference_tensor::vulkan::moe_combine(
                &ys.contiguous()?,
                &weights,
                forward.original_dtype,
            )?
            .reshape(forward.shape.flat());
        }
        weights
            .matmul(&ys.reshape((tokens, k, ys.dim(1)?))?)?
            .reshape(forward.shape.flat())?
            .to_dtype(forward.original_dtype)
    }
}

impl MoEExpertsBackendImpl {
    fn forward(&self, forward: &MoEForward, config: MoEForwardConfig) -> Result<Tensor> {
        match self {
            Self::Fused(w) => w.forward_impl(forward, config),
            #[cfg(feature = "cutile")]
            Self::Cutile(w) => w
                .forward_impl(forward, config)
                .map_err(|err| err.context("moe experts cutile")),
            #[cfg(feature = "cutile")]
            Self::CutileFp8(w) => w
                .forward_impl(forward, config)
                .map_err(|err| err.context("moe experts cutile fp8")),
            #[cfg(feature = "cuda")]
            Self::Cutlass(w) => w
                .forward_impl(forward, config)
                .map_err(|err| err.context("moe experts cutlass")),
            Self::Fast(w) => w.forward_impl(forward, config),
            Self::MappedCpu(w) => w
                .forward(forward, config)
                .map_err(|err| err.context("moe experts mapped cpu")),
            Self::Vulkan(w) => w
                .forward(forward, config)
                .map_err(|err| err.context("moe experts vulkan")),
            Self::VulkanOffloaded(w) => w
                .forward(forward, config)
                .map_err(|err| err.context("moe experts vulkan offloaded")),
            #[cfg(feature = "cuda")]
            Self::Offloaded(w) => w
                .forward(forward, config, None)
                .map(|(ys, _)| ys)
                .map_err(|err| err.context("moe experts offloaded")),
            Self::Ungated(w) => w
                .forward_impl(forward, config)
                .map_err(|err| err.context("moe experts ungated")),
        }
    }
}

// The gather-based forward requires `gather_forward` support from the quantized layer.
fn check_isq_gather_support() -> Result<()> {
    let Some(params) = inference_quant::get_immediate_isq() else {
        return Ok(());
    };
    if let Some(ty) = params.ty
        && matches!(
            ty,
            IsqType::HQQ4 | IsqType::HQQ8 | IsqType::F8E4M3 | IsqType::F8Q8
        )
    {
        inference_tensor::bail!("ISQ type {ty} is not supported for MoE experts.");
    }
    Ok(())
}

fn vulkan_glu_act(act: Activation) -> Option<inference_tensor::vulkan::GluAct> {
    Some(match (act, backends::glu_activation(act)) {
        (_, Some(inference_quant::GluActivationType::Silu)) => {
            inference_tensor::vulkan::GluAct::Silu
        }
        (_, Some(inference_quant::GluActivationType::Gelu)) => {
            inference_tensor::vulkan::GluAct::Gelu
        }
        (Activation::SoftcapSilu(gate, up), _) => {
            inference_tensor::vulkan::GluAct::SoftcapSilu { gate, up }
        }
        (Activation::ClampedSilu(gate, up), _) => {
            inference_tensor::vulkan::GluAct::ClampedSilu { gate, up }
        }
        _ => return None,
    })
}

const EXPERTS: &str = "experts";

/// Where a layer's experts are: `dir` under the feed-forward's `vb`, and the device they go to.
pub struct ExpertPlace {
    pub vb: ShardedVarBuilder,
    pub dir: &'static str,
    pub layer_device: Device,
    pub loading_isq: bool,
}

impl MoEExperts {
    /// Create MoEExperts for a standard model: experts live under `vb.pp("experts")`.
    pub fn new(
        cfg: &MoEExpertsConfig,
        vb: ShardedVarBuilder,
        layer_device: Device,
        comm: &Arc<inference_quant::Comm>,
        loading_isq: bool,
        quantization_config: &Option<QuantizedConfig>,
        act: Activation,
    ) -> Result<Self> {
        let place = ExpertPlace {
            vb,
            dir: EXPERTS,
            layer_device,
            loading_isq,
        };
        Self::new_in(cfg, place, comm, quantization_config, act)
    }

    /// As [`MoEExperts::new`] with the experts in another directory of the feed-forward.
    pub fn new_in(
        cfg: &MoEExpertsConfig,
        place: ExpertPlace,
        comm: &Arc<inference_quant::Comm>,
        quantization_config: &Option<QuantizedConfig>,
        act: Activation,
    ) -> Result<Self> {
        let ExpertPlace {
            vb,
            dir,
            layer_device,
            loading_isq,
        } = place;
        if !cfg.gated {
            #[cfg(feature = "cuda")]
            if let (Some(slots), Some(device)) =
                (vb.moe_expert_cache(), offload::cuda_device(&layer_device))
                && let Some(offloaded) = Self::load_offloaded_ungated(
                    cfg,
                    &vb.pp(dir),
                    comm,
                    slots,
                    device,
                    act,
                    quantization_config,
                )?
            {
                return Ok(Self::from_backend(
                    MoEExpertsBackendImpl::Offloaded(offloaded),
                    None,
                    cfg,
                    comm,
                    act,
                ));
            }
            let experts_vb = vb.pp(dir).set_device(layer_device);
            return Self::new_ungated(cfg, experts_vb, comm, quantization_config, act);
        }
        #[cfg(feature = "cuda")]
        if let (Some(slots), Some(device)) =
            (vb.moe_expert_cache(), offload::cuda_device(&layer_device))
            && let Some((offloaded, rotations)) = Self::load_offloaded(
                cfg,
                &vb.pp(dir),
                comm,
                slots,
                device,
                act,
                quantization_config,
            )?
        {
            return Ok(Self::from_backend(
                MoEExpertsBackendImpl::Offloaded(offloaded),
                None,
                cfg,
                comm,
                act,
            )
            .with_rotations(rotations));
        }
        if let Some(slots) = vb.moe_expert_cache().filter(|_| layer_device.is_vulkan())
            && let Some((offloaded, rotations)) = Self::load_vulkan_offloaded(
                cfg,
                &vb.pp(dir),
                comm,
                slots,
                act,
                &layer_device,
                quantization_config,
            )?
        {
            return Ok(Self::from_backend(
                MoEExpertsBackendImpl::VulkanOffloaded(Box::new(offloaded)),
                None,
                cfg,
                comm,
                act,
            )
            .with_rotations(rotations));
        }
        let experts_vb = vb.pp(dir).set_device(layer_device.clone());
        if layer_device.is_vulkan()
            && let Some((vulkan, rotations)) =
                Self::load_vulkan(&experts_vb, comm, act, &layer_device)?
        {
            return Ok(Self::from_backend(
                MoEExpertsBackendImpl::Vulkan(Box::new(vulkan)),
                None,
                cfg,
                comm,
                act,
            )
            .with_rotations(rotations));
        }
        // Vulkan's experts of a type its kernels do not take run on the CPU's kernels from host memory
        if (layer_device.is_cpu() || layer_device.is_vulkan())
            && let Some((mapped, rotations)) =
                Self::load_mapped_cpu(&experts_vb, comm, act, &layer_device)?
        {
            return Ok(Self::from_backend(
                MoEExpertsBackendImpl::MappedCpu(Box::new(mapped)),
                None,
                cfg,
                comm,
                act,
            )
            .with_rotations(rotations));
        }
        if let Some(fast) = FastExpertsWeights::from_weight_source(cfg, &experts_vb, comm)? {
            // ranks and LoRA deltas run in `FastExpertsWeights`
            if comm.world_size() == 1
                && experts_vb.lora_registry().is_none()
                && let Some(vulkan) = Self::vulkan_from_fast(&fast, act, experts_vb.device())?
            {
                return Ok(Self::from_backend(
                    MoEExpertsBackendImpl::Vulkan(Box::new(vulkan)),
                    None,
                    cfg,
                    comm,
                    act,
                ));
            }
            let lora_site = Self::register_lora_site(cfg, &experts_vb, comm, fast.sharded)?;
            return Ok(Self::from_backend(
                MoEExpertsBackendImpl::Fast(fast),
                lora_site,
                cfg,
                comm,
                act,
            ));
        }
        #[cfg(feature = "cutile")]
        if let Some(fp8) = CutileFp8ExpertsWeights::try_from_checkpoint(
            cfg,
            &experts_vb,
            comm,
            quantization_config,
            act,
        )? {
            let lora_site = Self::register_lora_site(cfg, &experts_vb, comm, false)?;
            return Ok(Self::from_backend(
                MoEExpertsBackendImpl::CutileFp8(fp8),
                lora_site,
                cfg,
                comm,
                act,
            ));
        }
        check_isq_gather_support()?;
        let choice = BackendChoice::new(
            layer_device,
            experts_vb.dtype(),
            loading_isq,
            quantization_config,
            act,
        );
        // only the stacked backends need a readable checkpoint; Fast detects with a dummy fallback
        let backend_impl = match MoEExpertsBackend::resolve(&choice)? {
            MoEExpertsBackend::Fused => MoEExpertsBackendImpl::Fused(FusedExpertsWeights {
                w: StackedExpertWeights::from_checkpoint(&ExpertCheckpoint::new(
                    cfg,
                    experts_vb.clone(),
                    comm,
                )?)?,
            }),
            #[cfg(feature = "cutile")]
            MoEExpertsBackend::Cutile => {
                MoEExpertsBackendImpl::Cutile(CutileExpertsWeights::from_checkpoint(
                    &ExpertCheckpoint::new(cfg, experts_vb.clone(), comm)?,
                )?)
            }
            #[cfg(feature = "cuda")]
            MoEExpertsBackend::Cutlass => {
                MoEExpertsBackendImpl::Cutlass(CutlassExpertsWeights::from_checkpoint(
                    &ExpertCheckpoint::new(cfg, experts_vb.clone(), comm)?,
                )?)
            }
            MoEExpertsBackend::Fast => {
                if experts_are_prequantized(quantization_config, &experts_vb) {
                    if dir != EXPERTS {
                        inference_tensor::bail!(
                            "pre-quantized experts are read from `{EXPERTS}`, not from `{dir}`"
                        );
                    }
                    let fast = FastExpertsWeights::load_prequantized(cfg, vb, quantization_config)?;
                    match Self::vulkan_from_fast(&fast, act, experts_vb.device())? {
                        Some(vulkan) => MoEExpertsBackendImpl::Vulkan(Box::new(vulkan)),
                        None => MoEExpertsBackendImpl::Fast(fast),
                    }
                } else {
                    MoEExpertsBackendImpl::Fast(FastExpertsWeights::load_unquantized(
                        cfg,
                        experts_vb.clone(),
                        comm,
                    )?)
                }
            }
        };
        let lora_sharded = match &backend_impl {
            MoEExpertsBackendImpl::Fast(weights) => weights.sharded,
            _ => comm.world_size() > 1,
        };
        let lora_site = Self::register_lora_site(cfg, &experts_vb, comm, lora_sharded)?;

        Ok(Self::from_backend(backend_impl, lora_site, cfg, comm, act))
    }

    /// Create MoEExperts from a VB already at the experts level (gemma4's flat `moe.*`, no
    /// `experts.*` sublevel).
    pub fn new_direct(
        cfg: &MoEExpertsConfig,
        experts_vb: ShardedVarBuilder,
        comm: &Arc<inference_quant::Comm>,
        loading_isq: bool,
        quantization_config: &Option<QuantizedConfig>,
        act: Activation,
    ) -> Result<Self> {
        if !cfg.gated {
            return Self::new_ungated(cfg, experts_vb, comm, quantization_config, act);
        }
        if experts_vb.device().is_vulkan()
            && let Some((vulkan, rotations)) =
                Self::load_vulkan(&experts_vb, comm, act, experts_vb.device())?
        {
            return Ok(Self::from_backend(
                MoEExpertsBackendImpl::Vulkan(Box::new(vulkan)),
                None,
                cfg,
                comm,
                act,
            )
            .with_rotations(rotations));
        }
        if let Some(fast) = FastExpertsWeights::from_weight_source(cfg, &experts_vb, comm)? {
            // ranks and LoRA deltas run in `FastExpertsWeights`
            if comm.world_size() == 1
                && experts_vb.lora_registry().is_none()
                && let Some(vulkan) = Self::vulkan_from_fast(&fast, act, experts_vb.device())?
            {
                return Ok(Self::from_backend(
                    MoEExpertsBackendImpl::Vulkan(Box::new(vulkan)),
                    None,
                    cfg,
                    comm,
                    act,
                ));
            }
            let lora_site = Self::register_lora_site(cfg, &experts_vb, comm, fast.sharded)?;
            return Ok(Self::from_backend(
                MoEExpertsBackendImpl::Fast(fast),
                lora_site,
                cfg,
                comm,
                act,
            ));
        }
        check_isq_gather_support()?;
        let choice = BackendChoice::new(
            experts_vb.device().clone(),
            experts_vb.dtype(),
            loading_isq,
            quantization_config,
            act,
        );
        // only the stacked backends need a readable checkpoint; Fast detects with a dummy fallback
        let backend_impl = match MoEExpertsBackend::resolve(&choice)? {
            MoEExpertsBackend::Fused => MoEExpertsBackendImpl::Fused(FusedExpertsWeights {
                w: StackedExpertWeights::from_checkpoint(&ExpertCheckpoint::new(
                    cfg,
                    experts_vb.clone(),
                    comm,
                )?)?,
            }),
            #[cfg(feature = "cutile")]
            MoEExpertsBackend::Cutile => {
                MoEExpertsBackendImpl::Cutile(CutileExpertsWeights::from_checkpoint(
                    &ExpertCheckpoint::new(cfg, experts_vb.clone(), comm)?,
                )?)
            }
            #[cfg(feature = "cuda")]
            MoEExpertsBackend::Cutlass => {
                MoEExpertsBackendImpl::Cutlass(CutlassExpertsWeights::from_checkpoint(
                    &ExpertCheckpoint::new(cfg, experts_vb.clone(), comm)?,
                )?)
            }
            MoEExpertsBackend::Fast => {
                if experts_are_prequantized(quantization_config, &experts_vb) {
                    inference_tensor::bail!(
                        "Pre-quantized experts are not supported for flat expert trees."
                    );
                }
                MoEExpertsBackendImpl::Fast(FastExpertsWeights::load_unquantized(
                    cfg,
                    experts_vb.clone(),
                    comm,
                )?)
            }
        };
        let lora_sharded = match &backend_impl {
            MoEExpertsBackendImpl::Fast(weights) => weights.sharded,
            _ => comm.world_size() > 1,
        };
        let lora_site = Self::register_lora_site(cfg, &experts_vb, comm, lora_sharded)?;

        Ok(Self::from_backend(backend_impl, lora_site, cfg, comm, act))
    }

    fn new_ungated(
        cfg: &MoEExpertsConfig,
        experts_vb: ShardedVarBuilder,
        comm: &Arc<inference_quant::Comm>,
        quantization_config: &Option<QuantizedConfig>,
        act: Activation,
    ) -> Result<Self> {
        let weights =
            ungated::UngatedExpertsWeights::load(cfg, experts_vb, comm, quantization_config)?;
        Ok(Self::from_backend(
            MoEExpertsBackendImpl::Ungated(weights),
            None,
            cfg,
            comm,
            act,
        ))
    }

    // GGUF stacks the block kernels run, left in the mapping; not when ISQ, LoRA or sharding needs layers of its own
    // SiLU-gated GGUF experts of types Vulkan's kernels take, copied to the device from their mapping
    fn load_vulkan(
        experts_vb: &ShardedVarBuilder,
        comm: &Arc<inference_quant::Comm>,
        act: Activation,
        device: &Device,
    ) -> Result<Option<(VulkanExperts, ExpertRotations)>> {
        let Some(act) = vulkan_glu_act(act) else {
            return Ok(None);
        };
        if comm.world_size() > 1
            || inference_quant::get_immediate_isq().is_some()
            || experts_vb.lora_registry().is_some()
        {
            return Ok(None);
        }
        let Some(source) = experts_vb.weight_source() else {
            return Ok(None);
        };
        let keys = inference_quant::QuantizedExpertKeys::new(&experts_vb.prefix());
        let kinded = |blocks: inference_quant::MappedBlocks| {
            (blocks.dims.len() == 3)
                .then_some(())
                .and_then(|()| Some((blocks.ty.vulkan_block_kind()?, blocks)))
        };
        let Some(rotations) = ExpertRotations::read(source.as_ref(), &keys, device)? else {
            return Ok(None);
        };
        let mapped = |key: &String| source.expert_blocks(key).and_then(kinded);
        let Some(down) = mapped(&keys.down) else {
            return Ok(None);
        };
        let upload = |(kind, blocks): (
            inference_tensor::vulkan::BlockKind,
            inference_quant::MappedBlocks,
        )| {
            inference_tensor::vulkan::BlockWeight::new(
                device,
                kind,
                (blocks.dims[0], blocks.dims[1], blocks.dims[2]),
                blocks.bytes(),
            )
        };
        let gate_up = match (mapped(&keys.gate), mapped(&keys.up)) {
            // one stack of each expert's gate rows then its up rows, as a GGUF's `ffn_gate_up_exps`: one matvec for
            // both (CUDA launches them as one too)
            (Some((kind, gate)), Some((up_kind, up)))
                if kind == up_kind && gate.dims == up.dims =>
            {
                let (experts, rows, cols) = (gate.dims[0], gate.dims[1], gate.dims[2]);
                let expert_bytes = gate.bytes().len() / experts;
                let mut bytes = Vec::with_capacity(2 * gate.bytes().len());
                for e in 0..experts {
                    let at = e * expert_bytes..(e + 1) * expert_bytes;
                    bytes.extend_from_slice(&gate.bytes()[at.clone()]);
                    bytes.extend_from_slice(&up.bytes()[at]);
                }
                VulkanGateUp::Fused(inference_tensor::vulkan::BlockWeight::new(
                    device,
                    kind,
                    (experts, 2 * rows, cols),
                    &bytes,
                )?)
            }
            (Some(gate), Some(up)) => VulkanGateUp::Separate([upload(gate)?, upload(up)?]),
            _ => match source.mapped_gate_up(&keys.gate, &keys.up).and_then(kinded) {
                Some(gate_up) => VulkanGateUp::Fused(upload(gate_up)?),
                None => return Ok(None),
            },
        };
        let experts = VulkanExperts {
            gate_up,
            down: upload(down)?,
            act,
            skips: false,
            scales: [None, None, None],
        };
        Ok(Some((experts, rotations)))
    }

    // stacks already on a Vulkan device (checkpoint NVFP4 or int4 experts as GGUF blocks) read by the expert matvecs
    fn vulkan_from_fast(
        fast: &FastExpertsWeights,
        act: Activation,
        device: &Device,
    ) -> Result<Option<VulkanExperts>> {
        let Some(act) = vulkan_glu_act(act) else {
            return Ok(None);
        };
        let projections = [
            &fast.fused_gate_proj,
            &fast.fused_up_proj,
            &fast.fused_down_proj,
        ];
        let Some([gate, up, down]) = projections
            .map(|p| p.vulkan_block_weight().filter(|w| w.dims().0 > 1))
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .and_then(|w| <[_; 3]>::try_from(w).ok())
        else {
            return Ok(None);
        };
        let mut scales = [None, None, None];
        for (scale, p) in scales.iter_mut().zip(projections) {
            let tensor_wide = p.vulkan_output_scale();
            *scale = match p.expert_scales() {
                Some(s) => Some(
                    s.to_dtype(inference_tensor::DType::F32)?
                        .affine(tensor_wide.into(), 0.)?,
                ),
                None if tensor_wide != 1.0 => {
                    Some(Tensor::full(tensor_wide, gate.dims().0, device)?)
                }
                None => None,
            };
        }
        Ok(Some(VulkanExperts {
            gate_up: VulkanGateUp::Separate([gate, up]),
            down,
            act,
            skips: false,
            scales,
        }))
    }

    // gated GGUF experts in host memory the device reads over the bus, with a cache of `slots` each on a Vulkan device
    fn load_vulkan_offloaded(
        cfg: &MoEExpertsConfig,
        experts_vb: &ShardedVarBuilder,
        comm: &Arc<inference_quant::Comm>,
        slots: usize,
        act: Activation,
        device: &Device,
        quantization_config: &Option<QuantizedConfig>,
    ) -> Result<Option<(vulkan_offload::VulkanOffloadedExperts, ExpertRotations)>> {
        let act = match backends::glu_activation(act) {
            Some(inference_quant::GluActivationType::Silu) => {
                inference_tensor::vulkan::GluAct::Silu
            }
            Some(inference_quant::GluActivationType::Gelu) => {
                inference_tensor::vulkan::GluAct::Gelu
            }
            _ => return Ok(None),
        };
        if comm.world_size() > 1
            || inference_quant::get_immediate_isq().is_some()
            || experts_vb.lora_registry().is_some()
        {
            return Ok(None);
        }
        let unrotated = |experts: Option<_>| experts.map(|e| (e, ExpertRotations::default()));
        let host_vb = experts_vb.clone().set_device(Device::Cpu);
        let Some(source) = host_vb.weight_source() else {
            return Self::load_vulkan_offloaded_checkpoint(
                cfg,
                &host_vb,
                quantization_config,
                slots,
                act,
                device,
            )
            .map(unrotated);
        };
        let keys = inference_quant::QuantizedExpertKeys::new(&host_vb.prefix());
        let Some(rotations) = ExpertRotations::read(source.as_ref(), &keys, device)? else {
            return Ok(None);
        };
        let stack = |key: &String| {
            let blocks = source.expert_blocks(key)?;
            let kind = blocks.ty.vulkan_block_kind()?;
            (blocks.dims.len() == 3 && kind != inference_tensor::vulkan::BlockKind::Mxfp4)
                .then_some((blocks, kind))
        };
        let [Some(gate), Some(up), Some(down)] = [&keys.gate, &keys.up, &keys.down].map(stack)
        else {
            return Self::load_vulkan_offloaded_scaled(cfg, &host_vb, comm, slots, act, device)
                .map(unrotated);
        };
        fn host(
            (blocks, kind): &(
                inference_quant::MappedBlocks,
                inference_tensor::vulkan::BlockKind,
            ),
        ) -> vulkan_offload::HostStack<'_> {
            vulkan_offload::HostStack {
                kind: *kind,
                dims: (blocks.dims[0], blocks.dims[1], blocks.dims[2]),
                bytes: blocks.bytes(),
            }
        }
        vulkan_offload::VulkanOffloadedExperts::new(
            host_vb.load_id(),
            [host(&gate), host(&up), host(&down)],
            slots,
            cfg.num_experts_per_tok,
            device,
            act,
            [None, None, None],
        )
        .map(|experts| Some((experts, rotations)))
    }

    // GGUF experts whose rows hold scales between their blocks (NVFP4_KS), split into both on the host
    fn load_vulkan_offloaded_scaled(
        cfg: &MoEExpertsConfig,
        host_vb: &ShardedVarBuilder,
        comm: &Arc<inference_quant::Comm>,
        slots: usize,
        act: inference_tensor::vulkan::GluAct,
        device: &Device,
    ) -> Result<Option<vulkan_offload::VulkanOffloadedExperts>> {
        let Some(fast) = FastExpertsWeights::from_weight_source(cfg, host_vb, comm)? else {
            return Ok(None);
        };
        let projections = [
            &fast.fused_gate_proj,
            &fast.fused_up_proj,
            &fast.fused_down_proj,
        ];
        let blocks = projections.map(|p| p.cpu_gguf_blocks());
        fn host<'a>(
            blocks: &'a Option<inference_quant::cpu_experts::CpuGgufBlocks>,
        ) -> Option<vulkan_offload::HostStack<'a>> {
            let blocks = blocks.as_ref()?;
            let kind = blocks.ty.vulkan_block_kind()?;
            let [experts, rows, cols] = *blocks.dims else {
                return None;
            };
            (kind != inference_tensor::vulkan::BlockKind::Mxfp4).then_some(
                vulkan_offload::HostStack {
                    kind,
                    dims: (experts, rows, cols),
                    bytes: &blocks.bytes,
                },
            )
        }
        let [Some(gate), Some(up), Some(down)] = blocks.each_ref().map(host) else {
            return Ok(None);
        };
        let [gate_scales, up_scales, down_scales] = projections.map(|p| {
            p.expert_scales()
                .map(|scales| scales.to_device(device))
                .transpose()
        });
        vulkan_offload::VulkanOffloadedExperts::new(
            host_vb.load_id(),
            [gate, up, down],
            slots,
            cfg.num_experts_per_tok,
            device,
            act,
            [gate_scales?, up_scales?, down_scales?],
        )
        .map(Some)
    }

    // a checkpoint's NVFP4 or int4 experts as host stacks of GGUF blocks, an NVFP4 expert's second level its scale
    fn load_vulkan_offloaded_checkpoint(
        cfg: &MoEExpertsConfig,
        host_vb: &ShardedVarBuilder,
        quantization_config: &Option<QuantizedConfig>,
        slots: usize,
        act: inference_tensor::vulkan::GluAct,
        device: &Device,
    ) -> Result<Option<vulkan_offload::VulkanOffloadedExperts>> {
        let Some(config) = quantization_config else {
            return Ok(None);
        };
        let names = cfg.expert_proj_names;
        let Some(stacks) = inference_quant::checkpoint_expert_stacks(
            config,
            host_vb,
            cfg.num_experts,
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            &[names.gate, names.up, names.down],
        )?
        else {
            return Ok(None);
        };
        let [gate, up, down] = &stacks[..] else {
            unreachable!("a stack for each name")
        };
        let Some(kind) = gate
            .ty
            .vulkan_block_kind()
            .filter(|&kind| kind != inference_tensor::vulkan::BlockKind::Mxfp4)
        else {
            return Ok(None);
        };
        fn host(
            s: &inference_quant::CheckpointExpertStack,
            kind: inference_tensor::vulkan::BlockKind,
        ) -> vulkan_offload::HostStack<'_> {
            vulkan_offload::HostStack {
                kind,
                dims: (s.dims[0], s.dims[1], s.dims[2]),
                bytes: &s.bytes,
            }
        }
        let scale = |s: &inference_quant::CheckpointExpertStack| {
            s.scales
                .as_ref()
                .map(|scales| Tensor::new(scales.as_slice(), device))
                .transpose()
        };
        vulkan_offload::VulkanOffloadedExperts::new(
            host_vb.load_id(),
            [host(gate, kind), host(up, kind), host(down, kind)],
            slots,
            cfg.num_experts_per_tok,
            device,
            act,
            [scale(gate)?, scale(up)?, scale(down)?],
        )
        .map(Some)
    }

    fn load_mapped_cpu(
        experts_vb: &ShardedVarBuilder,
        comm: &Arc<inference_quant::Comm>,
        act: Activation,
        device: &Device,
    ) -> Result<Option<(MappedCpuExperts, ExpertRotations)>> {
        let Some(act) = backends::moe_glu(act) else {
            return Ok(None);
        };
        if comm.world_size() > 1
            || inference_quant::get_immediate_isq().is_some()
            || experts_vb.lora_registry().is_some()
        {
            return Ok(None);
        }
        let Some(source) = experts_vb.weight_source() else {
            return Ok(None);
        };
        let keys = inference_quant::QuantizedExpertKeys::new(&experts_vb.prefix());
        let Some(rotations) = ExpertRotations::read(source.as_ref(), &keys, device)? else {
            return Ok(None);
        };
        let [Some(gate), Some(up), Some(down)] = [&keys.gate, &keys.up, &keys.down].map(|key| {
            source.expert_blocks(key).filter(|blocks| {
                blocks.dims.len() == 3
                    && inference_quant::cpu_experts::supports_resident(blocks.ty, blocks.dims[2])
            })
        }) else {
            return Ok(None);
        };
        let experts = MappedCpuExperts {
            stacks: [gate, up, down],
            act,
        };
        Ok(Some((experts, rotations)))
    }

    // ungated (squared ReLU) GGUF experts left in their mapping, with a device cache of `slots` per projection
    #[cfg(feature = "cuda")]
    fn load_offloaded_ungated(
        cfg: &MoEExpertsConfig,
        experts_vb: &ShardedVarBuilder,
        comm: &Arc<inference_quant::Comm>,
        slots: usize,
        device: &inference_tensor::CudaDevice,
        act: Activation,
        quantization_config: &Option<QuantizedConfig>,
    ) -> Result<Option<Box<offload::OffloadedExperts>>> {
        let Some(cap) = act.squared_relu_cap().filter(|_| comm.world_size() == 1) else {
            return Ok(None);
        };
        let host_vb = experts_vb.clone().set_device(Device::Cpu);
        let gate = offload::OffloadGate::SquaredRelu { cap };
        let Some(source) = host_vb.weight_source() else {
            return Self::load_offloaded_checkpoint(
                cfg,
                &host_vb,
                quantization_config,
                slots,
                device,
                gate,
            );
        };
        let keys = inference_quant::QuantizedExpertKeys::new(&host_vb.prefix());
        let [Some(up), Some(down)] = [&keys.up, &keys.down].map(|key| {
            source.mapped_blocks(key).filter(|blocks| {
                blocks.dims.len() == 3
                    && inference_quant::cpu_experts::supports(blocks.ty, blocks.dims[2])
            })
        }) else {
            return Ok(None);
        };
        let [up, down] =
            [up, down].map(|blocks| inference_quant::HostExpertStack::from_mapped(blocks, device));
        offload::OffloadedExperts::new(
            vec![up?, down?],
            slots,
            cfg.num_experts_per_tok,
            device,
            gate,
        )
        .map(|experts| Some(Box::new(experts)))
    }

    // GGUF experts read on the host, kept there in pinned memory with a device cache of `slots` per projection
    #[cfg(feature = "cuda")]
    fn load_offloaded(
        cfg: &MoEExpertsConfig,
        experts_vb: &ShardedVarBuilder,
        comm: &Arc<inference_quant::Comm>,
        slots: usize,
        device: &inference_tensor::CudaDevice,
        act: Activation,
        quantization_config: &Option<QuantizedConfig>,
    ) -> Result<Option<(Box<offload::OffloadedExperts>, ExpertRotations)>> {
        let Some(glu) = backends::moe_glu(act) else {
            return Ok(None);
        };
        if comm.world_size() > 1 {
            return Ok(None);
        }
        let host_vb = experts_vb.clone().set_device(Device::Cpu);
        // read in place from a GGUF mapping when the source holds the stacks there, sparing two copies of each
        if let Some(source) = host_vb.weight_source() {
            let keys = inference_quant::QuantizedExpertKeys::new(&host_vb.prefix());
            let mapped = [&keys.gate, &keys.up, &keys.down].map(|key| source.expert_blocks(key));
            let cuda = Device::Cuda(device.clone());
            if let Some(rotations) = ExpertRotations::read(source.as_ref(), &keys, &cuda)?
                && let [Some(gate), Some(up), Some(down)] = mapped
                && [&gate, &up, &down].iter().all(|blocks| {
                    blocks.dims.len() == 3
                        && inference_quant::cpu_experts::supports(blocks.ty, blocks.dims[2])
                })
            {
                let stacks = [gate, up, down]
                    .map(|blocks| inference_quant::HostExpertStack::from_mapped(blocks, device));
                let [gate, up, down] = stacks;
                return offload::OffloadedExperts::new_scaled(
                    vec![gate?, up?, down?],
                    slots,
                    cfg.num_experts_per_tok,
                    device,
                    offload::OffloadGate::Glu(glu),
                    [None, None, None],
                    rotations.down.clone(),
                )
                .map(|experts| Some((Box::new(experts), rotations)));
            }
        }
        let Some(fast) = FastExpertsWeights::from_weight_source(cfg, &host_vb, comm)? else {
            return Self::load_offloaded_checkpoint(
                cfg,
                &host_vb,
                quantization_config,
                slots,
                device,
                offload::OffloadGate::Glu(glu),
            )
            .map(|experts| experts.map(|e| (e, ExpertRotations::default())));
        };
        let mut stacks = Vec::with_capacity(3);
        let mut scales = [None, None, None];
        for (scale, projection) in scales.iter_mut().zip([
            &fast.fused_gate_proj,
            &fast.fused_up_proj,
            &fast.fused_down_proj,
        ]) {
            let Some(blocks) = projection.cpu_gguf_blocks() else {
                return Ok(None);
            };
            let Ok(dims) = <[usize; 3]>::try_from(blocks.dims) else {
                return Ok(None);
            };
            if !inference_quant::cpu_experts::supports(blocks.ty, dims[2]) {
                return Ok(None);
            }
            stacks.push(inference_quant::HostExpertStack::new(
                blocks.ty,
                dims,
                &blocks.bytes,
                device,
            )?);
            *scale = blocks.scales;
        }
        let [gate, up, down]: [inference_quant::HostExpertStack; 3] = stacks
            .try_into()
            .map_err(|_| inference_tensor::Error::msg("three expert projections"))?;
        offload::OffloadedExperts::new_scaled(
            vec![gate, up, down],
            slots,
            cfg.num_experts_per_tok,
            device,
            offload::OffloadGate::Glu(glu),
            scales,
            None,
        )
        .map(|experts| Some((Box::new(experts), ExpertRotations::default())))
    }

    // a checkpoint's FP4 or int4 experts as llama.cpp's blocks in pinned memory, NVFP4 with its second-level scales
    #[cfg(feature = "cuda")]
    fn load_offloaded_checkpoint(
        cfg: &MoEExpertsConfig,
        host_vb: &ShardedVarBuilder,
        quantization_config: &Option<QuantizedConfig>,
        slots: usize,
        device: &inference_tensor::CudaDevice,
        gate: offload::OffloadGate,
    ) -> Result<Option<Box<offload::OffloadedExperts>>> {
        let Some(config) = quantization_config else {
            return Ok(None);
        };
        if inference_quant::get_immediate_isq().is_some() || host_vb.lora_registry().is_some() {
            return Ok(None);
        }
        let names = cfg.expert_proj_names;
        let names = [names.gate, names.up, names.down];
        let Some(stacks) = inference_quant::checkpoint_expert_stacks(
            config,
            host_vb,
            cfg.num_experts,
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            &names[usize::from(!cfg.gated)..],
        )?
        else {
            return Ok(None);
        };
        // the ungated kernels take no scales
        if !cfg.gated && stacks.iter().any(|s| s.scales.is_some()) {
            return Ok(None);
        }
        if !stacks
            .iter()
            .all(|s| inference_quant::cpu_experts::supports(s.ty, s.dims[2]))
        {
            return Ok(None);
        }
        let host = stacks
            .iter()
            .map(|s| inference_quant::HostExpertStack::new(s.ty, s.dims, &s.bytes, device))
            .collect::<Result<Vec<_>>>()?;
        let mut scales = [None, None, None];
        for (scale, stack) in scales.iter_mut().zip(stacks).filter(|_| cfg.gated) {
            *scale = stack.scales;
        }
        offload::OffloadedExperts::new_scaled(
            host,
            slots,
            cfg.num_experts_per_tok,
            device,
            gate,
            scales,
            None,
        )
        .map(|experts| Some(Box::new(experts)))
    }

    fn from_backend(
        backend: MoEExpertsBackendImpl,
        lora_site: Option<Arc<LoraExpertSiteHandle>>,
        cfg: &MoEExpertsConfig,
        comm: &Arc<inference_quant::Comm>,
        act: Activation,
    ) -> Self {
        Self {
            backend,
            lora_site,
            act,
            num_experts: cfg.num_experts,
            num_experts_per_tok: cfg.num_experts_per_tok,
            all_reduce: SumAllReduce::new(comm),
            world_size: comm.world_size(),
            rotations: ExpertRotations::default(),
        }
    }

    fn with_rotations(self, rotations: ExpertRotations) -> Self {
        Self { rotations, ..self }
    }

    fn register_lora_site(
        cfg: &MoEExpertsConfig,
        experts_vb: &ShardedVarBuilder,
        comm: &Arc<inference_quant::Comm>,
        sharded: bool,
    ) -> Result<Option<Arc<LoraExpertSiteHandle>>> {
        let Some(registry) = experts_vb.lora_registry() else {
            return Ok(None);
        };
        let names = cfg.expert_proj_names;
        let (gate_up_output_shard, down_input_shard) = if sharded {
            (
                Shard::Simple {
                    dim: 0,
                    rank: comm.rank(),
                    world_size: comm.world_size(),
                },
                Shard::Simple {
                    dim: 1,
                    rank: comm.rank(),
                    world_size: comm.world_size(),
                },
            )
        } else {
            (Shard::default(), Shard::default())
        };
        let spec = LoraExpertSiteSpec::new(
            cfg.num_experts,
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            LoraExpertProjectionNames::new(names.gate, names.up, names.down),
            gate_up_output_shard,
            down_input_shard,
        )?;
        registry
            .register_expert(
                LoraSiteKey::new(experts_vb.prefix()),
                spec,
                experts_vb.dtype(),
                experts_vb.device().clone(),
            )
            .map(Some)
    }
    /// Forward pass through experts
    ///
    /// # Arguments
    /// * `xs` - Input tensor of shape [batch, seq_len, hidden_dim]
    /// * `topk_weights` - Top-k routing weights of shape [num_tokens, num_experts_per_tok]
    /// * `topk_ids` - Top-k expert indices of shape [num_tokens, num_experts_per_tok]
    ///
    /// # Returns
    /// Output tensor of shape [batch, seq_len, hidden_dim]
    pub fn forward(&self, xs: &Tensor, topk_weights: Tensor, topk_ids: &Tensor) -> Result<Tensor> {
        let (batch_size, seq_len, hidden_dim) = xs.dims3()?;
        let shape = MoEForwardShape::new(batch_size, seq_len, hidden_dim);
        let xs_flat = self.rotations.rotate_input(xs.reshape(shape.flat())?)?;
        let lora = self
            .lora_site
            .as_ref()
            .map(LoraExpertExecution::current)
            .transpose()?
            .flatten();
        let forward = MoEForward {
            xs,
            xs_flat: &xs_flat,
            topk_weights: &topk_weights,
            topk_ids,
            original_dtype: xs.dtype(),
            shape,
            lora,
            down_rotation: self.rotations.down.as_deref(),
        };

        let config = self.forward_config();
        let mut ys = self
            .backend
            .forward(&forward, config)
            .map_err(|err| err.context("moe experts forward"))?;

        // Sharded experts produce partial sums; replicated ones are already complete.
        let sharded = match &self.backend {
            MoEExpertsBackendImpl::Fast(w) => w.sharded,
            _ => true,
        };
        if self.world_size > 1 && sharded {
            ys = self.all_reduce.sum_all_reduce(&ys)?;
        }

        ys.reshape(forward.shape.output())
    }

    /// As [`Self::forward`], also returning `overlap`'s output: with experts offloaded it runs on the GPU while the CPU
    /// computes the step's missed experts, otherwise after the experts.
    pub fn forward_overlapping(
        &self,
        xs: &Tensor,
        topk_weights: Tensor,
        topk_ids: &Tensor,
        overlap: &mut dyn FnMut() -> Result<Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        #[cfg(feature = "cuda")]
        if let MoEExpertsBackendImpl::Offloaded(offloaded) = &self.backend
            && self.world_size == 1
        {
            let (batch_size, seq_len, hidden_dim) = xs.dims3()?;
            let shape = MoEForwardShape::new(batch_size, seq_len, hidden_dim);
            let xs_flat = self.rotations.rotate_input(xs.reshape(shape.flat())?)?;
            let forward = MoEForward {
                xs,
                xs_flat: &xs_flat,
                topk_weights: &topk_weights,
                topk_ids,
                original_dtype: xs.dtype(),
                shape,
                lora: None,
                down_rotation: self.rotations.down.as_deref(),
            };
            let (ys, side) = offloaded
                .forward(&forward, self.forward_config(), Some(overlap))
                .map_err(|err| err.context("moe experts offloaded"))?;
            let side = side.expect("an overlapping forward runs its overlap");
            return Ok((ys.reshape(shape.output())?, side));
        }
        let ys = self.forward(xs, topk_weights, topk_ids)?;
        Ok((ys, overlap()?))
    }

    /// Whether a decode step's experts run without reading their routes on the host, as a CUDA graph capture needs.
    pub fn decode_is_device_only(&self) -> bool {
        match &self.backend {
            MoEExpertsBackendImpl::Ungated(w) => w.decode_is_device_only(),
            _ => true,
        }
    }

    /// Before a captured Vulkan decode step replays: offloaded experts admit the routes landed so far into their cache.
    pub fn before_vulkan_replay(&self) -> Result<()> {
        match &self.backend {
            MoEExpertsBackendImpl::VulkanOffloaded(w) => w.before_replay(),
            _ => Ok(()),
        }
    }

    /// After capture `capture` replays: offloaded experts copy its routes out for a later admission.
    pub fn after_vulkan_replay(&self, capture: u64) -> Result<()> {
        match &self.backend {
            MoEExpertsBackendImpl::VulkanOffloaded(w) => w.after_replay(capture),
            _ => Ok(()),
        }
    }

    #[cfg(test)]
    pub(crate) fn is_vulkan_stack(&self) -> bool {
        matches!(self.backend, MoEExpertsBackendImpl::Vulkan(_))
    }

    /// Whether the experts live in host memory, a cache of them on the GPU.
    pub fn is_offloaded(&self) -> bool {
        #[cfg(feature = "cuda")]
        let offloaded = matches!(self.backend, MoEExpertsBackendImpl::Offloaded(_));
        #[cfg(not(feature = "cuda"))]
        let offloaded = false;
        offloaded || matches!(self.backend, MoEExpertsBackendImpl::VulkanOffloaded(_))
    }

    fn forward_config(&self) -> MoEForwardConfig {
        MoEForwardConfig {
            num_experts: self.num_experts,
            num_experts_per_tok: self.num_experts_per_tok,
            act: self.act,
        }
    }
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
mod vulkan_block_tests {
    use inference_quant::GgufType;
    use inference_tensor::vulkan::{BlockKind, BlockWeight};
    use inference_tensor::{Device, Result, Tensor};

    const EXPERTS: usize = 3;
    // not a multiple of the kernels' rows a workgroup, so a partial last group runs
    const ROWS: usize = 37;
    const COLS: usize = 512;
    // against the f32 product of the dequantized rows: the activations are int8 blocks on the device
    const RELATIVE_TOLERANCE: f32 = 2e-2;
    // a fused kernel against the separate ones, over the same int8 activations
    const FUSED_TOLERANCE: f32 = 1e-5;
    // a gate scale that moves SiLU off its linear part and an up scale unlike it, so a swap or a scale after the
    // activation shows
    const GLU_TEST_SCALES: [f32; 2] = [3.0, 0.25];

    // MXFP4's smallest test exponent: 2^(119 - 128) = 2^-9
    const MXFP4_EXPONENT: u8 = 119;
    // a UE4M3 sub-block scale with exponent field 1: 2^-6 to 2^-5, halved
    const NVFP4_SCALE: u8 = 0x08;
    // where an IQ1_M block's scale u16s start
    const IQ1_M_SCALES: usize = 48;

    // random blocks with each block's leading f16 scale small and finite
    fn blocks(ty: GgufType, rows: usize, seed: u64) -> Vec<u8> {
        blocks_of(ty, rows, COLS, seed)
    }

    fn blocks_of(ty: GgufType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let mut bytes: Vec<u8> = (0..rows * ty.row_bytes(cols).expect("whole blocks"))
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 56) as u8
            })
            .collect();
        // ik's row-scaled types: an f32 or f16 scale leading each row, any block bytes after it
        if ty.has_row_scale() {
            let row_bytes = ty.row_bytes(cols).expect("whole blocks");
            for (i, row) in bytes.chunks_exact_mut(row_bytes).enumerate() {
                let d = 0.0005 + 0.0002 * f32::from((i % 5) as u8);
                match ty.row_scale_bytes() {
                    2 => row[..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes()),
                    _ => row[..4].copy_from_slice(&d.to_le_bytes()),
                }
            }
            return bytes;
        }
        // where the type keeps its f16 d: first for the i-quants, last for Q3_K and the ternary types
        let d_at = if ty == GgufType::Q3K || ty.scale_ends_block() {
            ty.type_size() - 2
        } else {
            0
        };
        for block in bytes.chunks_exact_mut(ty.type_size()) {
            if ty == GgufType::Mxfp4 {
                // an E8M0 exponent: 2^-9 to 2^-6, halved, the order of the others' d
                block[0] = MXFP4_EXPONENT + block[3] % 4;
                continue;
            }
            if ty == GgufType::Nvfp4 {
                block[..4]
                    .iter_mut()
                    .for_each(|s| *s = NVFP4_SCALE + *s % 8);
                continue;
            }
            let d = half::f16::from_f32(0.002 + f32::from(block[3]) * 1e-5);
            if ty == GgufType::Iq1M {
                // IQ1_M spreads d over its four scale u16s' top nibbles
                let bits = d.to_bits();
                for (k, at) in (IQ1_M_SCALES..ty.type_size()).step_by(2).enumerate() {
                    block[at + 1] =
                        (block[at + 1] & 0x0f) | (((bits >> (4 * k)) as u8 & 0x0f) << 4);
                }
                continue;
            }
            block[d_at..d_at + 2].copy_from_slice(&d.to_le_bytes());
        }
        bytes
    }

    // ggml's reference values of `bytes`: the raw-GGUF dequantizer for the i-quants, Candle's for the k-quants it holds
    fn reference(ty: GgufType, bytes: &[u8], dims: (usize, usize, usize)) -> Result<Tensor> {
        use inference_tensor::quantized::{GgmlDType, QStorage, QTensor};
        if ty == GgufType::Q3K {
            let storage = QStorage::from_data(
                std::borrow::Cow::Borrowed(bytes),
                &Device::Cpu,
                GgmlDType::Q3K,
            )?;
            return QTensor::new(storage, dims)?.dequantize(&Device::Cpu);
        }
        Tensor::from_vec(
            inference_quant::dequantize_rows(ty, COLS, bytes)?,
            dims,
            &Device::Cpu,
        )
    }

    fn assert_close(got: &Tensor, want: &Tensor, what: &str) -> Result<()> {
        let got = got.to_device(&Device::Cpu)?;
        let scale = want.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        let diff = (got - want)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(
            diff <= RELATIVE_TOLERANCE * scale,
            "{what}: {diff} of {scale}"
        );
        Ok(())
    }

    // each type's blocks (the i-quants and Q3_K) through the expert matvec (decode's few routes and a prompt's many) and the dense matmul
    // (a step's rows and a prompt's), against ggml's reference dequantization
    #[test]
    fn vulkan_gguf_block_weights_match_their_dequantized_rows() -> Result<()> {
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        for (ty, kind) in [
            (GgufType::Iq4Xs, BlockKind::Iq4Xs),
            (GgufType::Iq3S, BlockKind::Iq3S),
            (GgufType::Q3K, BlockKind::Q3K),
            (GgufType::Mxfp4, BlockKind::Mxfp4),
            (GgufType::Iq4Nl, BlockKind::Iq4Nl),
            (GgufType::Iq4Ks, BlockKind::Iq4Ks),
            (GgufType::Nvfp4, BlockKind::Nvfp4),
            (GgufType::Iq2Xxs, BlockKind::Iq2Xxs),
            (GgufType::Iq2Xs, BlockKind::Iq2Xs),
            (GgufType::Iq2S, BlockKind::Iq2S),
            (GgufType::Iq3Xxs, BlockKind::Iq3Xxs),
            (GgufType::Iq1S, BlockKind::Iq1S),
            (GgufType::Iq1M, BlockKind::Iq1M),
            (GgufType::Iq2K, BlockKind::Iq2K),
            (GgufType::Iq3K, BlockKind::Iq3K),
            (GgufType::Iq4K, BlockKind::Iq4K),
            (GgufType::Iq2Ks, BlockKind::Iq2Ks),
            (GgufType::Iq3Ks, BlockKind::Iq3Ks),
            (GgufType::Iq4Kss, BlockKind::Iq4Kss),
            (GgufType::Iq2Kl, BlockKind::Iq2Kl),
            (GgufType::Iq1Kt, BlockKind::Iq1Kt),
            (GgufType::Iq2Kt, BlockKind::Iq2Kt),
            (GgufType::Iq3Kt, BlockKind::Iq3Kt),
            (GgufType::Iq4Kt, BlockKind::Iq4Kt),
            (GgufType::Iq5K, BlockKind::Iq5K),
            (GgufType::Iq6K, BlockKind::Iq6K),
            (GgufType::Iq5Ks, BlockKind::Iq5Ks),
            (GgufType::Tq1_0, BlockKind::Tq1_0),
            (GgufType::Tq2_0, BlockKind::Tq2_0),
            (GgufType::Ptq1_0, BlockKind::Ptq1_0),
            (GgufType::Q1_0, BlockKind::Q1_0),
            (GgufType::Q2_0, BlockKind::Q2_0),
        ] {
            let bytes = blocks(ty, EXPERTS * ROWS, 7);
            let w = reference(ty, &bytes, (EXPERTS, ROWS, COLS))?;
            let stack = BlockWeight::new(&vk, kind, (EXPERTS, ROWS, COLS), &bytes)?;
            for tokens in [3usize, 200] {
                let k = 2;
                let x = Tensor::randn(0f32, 1.0, (tokens, COLS), &cpu)?;
                let ids: Vec<u32> = (0..tokens * k)
                    .map(|s| ((s * 7 + s / k) % EXPERTS) as u32)
                    .collect();
                let id_t = Tensor::from_vec(ids.clone(), (tokens, k), &cpu)?;
                let got = stack.expert_mat_vec(&x.to_device(&vk)?, &id_t.to_device(&vk)?, k)?;
                let want = Tensor::cat(
                    &ids.iter()
                        .enumerate()
                        .map(|(slot, &e)| {
                            x.narrow(0, slot / k, 1)?.matmul(&w.get(e as usize)?.t()?)
                        })
                        .collect::<Result<Vec<_>>>()?,
                    0,
                )?;
                assert_close(&got, &want, &format!("{ty:?} experts, {tokens} tokens"))?;
            }
            let dense = BlockWeight::new(
                &vk,
                kind,
                (1, ROWS, COLS),
                &bytes[..ROWS * ty.row_bytes(COLS).expect("rows")],
            )?;
            for tokens in [3usize, 300] {
                let x = Tensor::randn(0f32, 1.0, (tokens, COLS), &cpu)?;
                let got = dense.matmul(&x.to_device(&vk)?)?;
                assert_close(
                    &got,
                    &x.matmul(&w.get(0)?.t()?)?,
                    &format!("{ty:?} dense, {tokens} rows"),
                )?;
            }
        }
        Ok(())
    }

    // the gather path's products, for a stack whose neighbours are of other types: every shape the experts call it with
    #[test]
    fn vulkan_gathers_run_a_stack_from_its_blocks() -> Result<()> {
        use inference_tensor::quantized::{GgmlDType, QMatMul, QTensor};
        const ROUTES: usize = 2;
        const BATCH: (usize, usize) = (2, 5);
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let (b, s) = BATCH;
        let w = Tensor::randn(0f32, 1.0, (EXPERTS, ROWS, COLS), &cpu)?;
        let picks: Vec<u32> = (0..b * s * ROUTES)
            .map(|j| ((j * 2 + j / 4) % EXPERTS) as u32)
            .collect();
        let ids = Tensor::from_vec(picks.clone(), (b, s, ROUTES), &vk)?;
        for dtype in [GgmlDType::Q5K, GgmlDType::Q6K] {
            let stack = QTensor::quantize_onto(&w, dtype, &vk)?;
            let dense = stack.dequantize(&cpu)?;
            let stack = QMatMul::from_qtensor(stack)?;
            for (per, dims) in [
                (1, vec![b, s, 1, 1, COLS]),
                (ROUTES, vec![b, s, ROUTES, COLS]),
            ] {
                let x = Tensor::randn(0f32, 1.0, (b * s, per, COLS), &cpu)?;
                let want = (0..b * s * ROUTES)
                    .map(|j| {
                        let row = x.get(j / ROUTES)?.narrow(0, j % ROUTES % per, 1)?;
                        row.matmul(&dense.get(picks[j] as usize)?.t()?)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let got = inference_quant::cpu_indexed_moe_forward(
                    &stack,
                    &x.reshape(dims.as_slice())?.to_device(&vk)?,
                    &ids,
                )?;
                assert_eq!(got.dims(), &[b, s, ROUTES, ROWS]);
                assert_close(
                    &got.reshape((b * s * ROUTES, ROWS))?,
                    &Tensor::cat(&want, 0)?,
                    &format!("{dtype:?}, {per} rows a token"),
                )?;
            }
        }
        Ok(())
    }

    // blocks wider than 64 values over rows of an odd count of them, so each kernel's last group of blocks is a partial one
    #[test]
    fn vulkan_wide_blocks_match_the_reference_over_uneven_rows() -> Result<()> {
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        for (ty, kind, widths) in [
            (GgufType::Tq1_0, BlockKind::Tq1_0, [256usize, 768]),
            (GgufType::Tq2_0, BlockKind::Tq2_0, [256, 768]),
            (GgufType::Ptq1_0, BlockKind::Ptq1_0, [128, 640]),
            (GgufType::Q1_0, BlockKind::Q1_0, [128, 640]),
            (GgufType::Q2_0, BlockKind::Q2_0, [64, 704]),
        ] {
            for cols in widths {
                let bytes = blocks_of(ty, EXPERTS * ROWS, cols, 23);
                let w = Tensor::from_vec(
                    inference_quant::dequantize_rows(ty, cols, &bytes)?,
                    (EXPERTS, ROWS, cols),
                    &cpu,
                )?;
                let stack = BlockWeight::new(&vk, kind, (EXPERTS, ROWS, cols), &bytes)?;
                let one = &bytes[..ROWS * ty.row_bytes(cols).expect("rows")];
                let dense = BlockWeight::new(&vk, kind, (1, ROWS, cols), one)?;
                // a decode, a verify step, the tiled prompt kernels and the matrix units' (from 128 rows)
                for tokens in [1usize, 5, 33, 129, 300] {
                    let x = Tensor::randn(0f32, 1.0, (tokens, cols), &cpu)?;
                    let ids: Vec<u32> = (0..tokens).map(|t| (t * 2 % EXPERTS) as u32).collect();
                    let id_t = Tensor::from_vec(ids.clone(), (tokens, 1), &cpu)?;
                    let got = stack.expert_mat_vec(&x.to_device(&vk)?, &id_t.to_device(&vk)?, 1)?;
                    let want = ids
                        .iter()
                        .enumerate()
                        .map(|(t, &e)| x.narrow(0, t, 1)?.matmul(&w.get(e as usize)?.t()?))
                        .collect::<Result<Vec<_>>>()?;
                    let what = format!("{ty:?} of {cols}, {tokens} tokens");
                    assert_close(&got, &Tensor::cat(&want, 0)?, &format!("experts {what}"))?;
                    assert_close(
                        &dense.matmul(&x.to_device(&vk)?)?,
                        &x.matmul(&w.get(0)?.t()?)?,
                        &format!("dense {what}"),
                    )?;
                }
            }
        }
        Ok(())
    }

    // a decode's gate and up as one GLU matvec, for Candle's block types and the raw i-quants: a step's row and a
    // verify step's, each activation, against the separate matvecs (tested against the CPU) and the GLU; past a decode's
    // rows, none
    #[test]
    fn vulkan_glu_matvec_matches_its_projections() -> Result<()> {
        use inference_quant::{GluActivationType as G, QuantMethod, QuantMethodConfig};
        use inference_tensor::quantized::{GgmlDType, QTensor};
        use std::sync::Arc;
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let mut pairs: Vec<(String, [Arc<dyn QuantMethod>; 2])> = Vec::new();
        for dtype in [
            GgmlDType::Q8_0,
            GgmlDType::Q4_1,
            GgmlDType::Q3K,
            GgmlDType::Q4K,
            GgmlDType::Q6K,
        ] {
            let layer = || -> Result<Arc<dyn QuantMethod>> {
                let w = Tensor::randn(0f32, 1.0, (ROWS, COLS), &vk)?;
                Ok(Arc::new(inference_quant::GgufMatMul::new(
                    QuantMethodConfig::Gguf {
                        q_weight: Arc::new(QTensor::quantize(&w, dtype)?),
                        b: None,
                    },
                )?))
            };
            pairs.push((format!("{dtype:?}"), [layer()?, layer()?]));
        }
        for ty in [
            GgufType::Iq4Xs,
            GgufType::Iq3S,
            GgufType::Mxfp4,
            GgufType::Iq4Nl,
            GgufType::Iq4Ks,
            GgufType::Tq1_0,
            GgufType::Tq2_0,
            GgufType::Ptq1_0,
            GgufType::Q1_0,
            GgufType::Q2_0,
        ] {
            let layer = |seed: u64| -> Result<Arc<dyn QuantMethod>> {
                let raw = inference_quant::RawGgufTensor::new(
                    ty,
                    &[ROWS, COLS],
                    blocks(ty, ROWS, seed),
                    &vk,
                )?;
                Ok(Arc::new(inference_quant::GgufRawMatMul::new(raw, None)))
            };
            pairs.push((format!("{ty:?}"), [layer(3)?, layer(4)?]));
        }
        // NVFP4's second level: each weight's own tensor-wide scale, the gate's inside the activation
        let scaled = |seed: u64, scale: f32| -> Result<Arc<dyn QuantMethod>> {
            let ty = GgufType::Nvfp4;
            let raw = inference_quant::RawGgufTensor::new(
                ty,
                &[ROWS, COLS],
                blocks(ty, ROWS, seed),
                &vk,
            )?;
            Ok(Arc::new(
                inference_quant::GgufRawMatMul::new(raw, None).with_output_scale(Some(scale)),
            ))
        };
        let [gate_scale, up_scale] = GLU_TEST_SCALES;
        pairs.push((
            "scaled Nvfp4".into(),
            [scaled(3, gate_scale)?, scaled(4, up_scale)?],
        ));
        let cases = [
            (G::Silu, 1usize),
            (G::Silu, 3),
            (G::GeluErf, 3),
            (G::Gelu, 1),
            (G::Relu, 1),
            (G::Sigmoid, 3),
        ];
        for (name, [gate, up]) in &pairs {
            for (act, rows) in cases {
                let x = Tensor::randn(0f32, 1.0, (1, rows, COLS), &vk)?;
                let got = inference_quant::try_fused_gate_up_vulkan(&x, &**gate, &**up, act)?
                    .unwrap_or_else(|| panic!("{name}: no GLU matvec"));
                let want = inference_quant::fused_glu(&gate.forward(&x)?, &up.forward(&x)?, act)?
                    .to_device(&cpu)?;
                let max = |t: Tensor| t.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>();
                let (diff, scale) = (max((got.to_device(&cpu)? - &want)?)?, max(want)?);
                assert!(
                    diff <= FUSED_TOLERANCE * scale,
                    "{name} {act:?}, {rows} rows: {diff} of {scale}"
                );
            }
            let prompt = Tensor::zeros((1, 9, COLS), inference_tensor::DType::F32, &vk)?;
            assert!(
                inference_quant::try_fused_gate_up_vulkan(&prompt, &**gate, &**up, G::Silu)?
                    .is_none()
            );
        }
        Ok(())
    }

    // the GLU past the verify matvec on matrix cores' weight size (IQ4_KS, 6 and 8 rows): its gate and up tiles and
    // its activation against the two projections, each on the same kernel (whose own check is the raw matmul test's)
    #[test]
    fn vulkan_matrix_core_glu_matvec_matches_its_projections() -> Result<()> {
        use inference_quant::{GluActivationType as G, QuantMethod};
        use std::sync::Arc;
        const MVC_ROWS: usize = 8193;
        const MVC_COLS: usize = 5120;
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let ty = GgufType::Iq4Ks;
        let layer = |seed: u64| -> Result<Arc<dyn QuantMethod>> {
            let raw = inference_quant::RawGgufTensor::new(
                ty,
                &[MVC_ROWS, MVC_COLS],
                blocks_of(ty, MVC_ROWS, MVC_COLS, seed),
                &vk,
            )?;
            Ok(Arc::new(inference_quant::GgufRawMatMul::new(raw, None)))
        };
        let [gate_scale, up_scale] = GLU_TEST_SCALES;
        let scaled = |seed: u64, scale: f32| -> Result<Arc<dyn QuantMethod>> {
            let raw = inference_quant::RawGgufTensor::new(
                ty,
                &[MVC_ROWS, MVC_COLS],
                blocks_of(ty, MVC_ROWS, MVC_COLS, seed),
                &vk,
            )?;
            Ok(Arc::new(
                inference_quant::GgufRawMatMul::new(raw, None).with_output_scale(Some(scale)),
            ))
        };
        let pairs = [
            (layer(3)?, layer(4)?),
            (scaled(3, gate_scale)?, scaled(4, up_scale)?),
        ];
        for ((gate, up), (act, rows)) in pairs
            .iter()
            .flat_map(|pair| [(G::Silu, 6), (G::Silu, 8), (G::GeluErf, 8)].map(|case| (pair, case)))
        {
            let x = Tensor::randn(0f32, 1.0, (1, rows, MVC_COLS), &vk)?;
            let got = inference_quant::try_fused_gate_up_vulkan(&x, &**gate, &**up, act)?
                .unwrap_or_else(|| panic!("no GLU matvec at {rows} rows"));
            let want = inference_quant::fused_glu(&gate.forward(&x)?, &up.forward(&x)?, act)?
                .to_device(&cpu)?;
            let max = |t: Tensor| t.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>();
            let (diff, scale) = (max((got.to_device(&cpu)? - &want)?)?, max(want)?);
            assert!(
                diff <= FUSED_TOLERANCE * scale,
                "{act:?}, {rows} rows: {diff} of {scale}"
            );
        }
        Ok(())
    }

    // a raw GGUF i-quant weight moved to Vulkan: its matmul (a step's rows and a prompt's) and its rows at ids
    #[test]
    fn vulkan_raw_gguf_iq_weights_match_the_cpu() -> Result<()> {
        use inference_quant::QuantMethod;
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        for ty in [
            GgufType::Iq4Xs,
            GgufType::Iq3S,
            GgufType::Mxfp4,
            GgufType::Iq4Nl,
            GgufType::Nvfp4,
            GgufType::Iq2Xxs,
            GgufType::Iq2Xs,
            GgufType::Iq2S,
            GgufType::Iq3Xxs,
            GgufType::Iq1S,
            GgufType::Iq1M,
            GgufType::Iq2K,
            GgufType::Iq3K,
            GgufType::Iq4K,
            GgufType::Iq2Ks,
            GgufType::Iq3Ks,
            GgufType::Iq4Kss,
            GgufType::Iq2Kl,
            GgufType::Iq1Kt,
            GgufType::Iq2Kt,
            GgufType::Iq3Kt,
            GgufType::Iq4Kt,
            GgufType::Iq5K,
            GgufType::Iq6K,
            GgufType::Iq5Ks,
            GgufType::Tq1_0,
            GgufType::Tq2_0,
            GgufType::Ptq1_0,
            GgufType::Q1_0,
            GgufType::Q2_0,
        ] {
            let bytes = blocks(ty, ROWS, 11);
            let w = Tensor::from_vec(
                inference_quant::dequantize_rows(ty, COLS, &bytes)?,
                (ROWS, COLS),
                &cpu,
            )?;
            let raw = inference_quant::RawGgufTensor::new(ty, &[ROWS, COLS], bytes, &vk)?;
            let layer = inference_quant::GgufRawMatMul::new(raw.clone(), None);
            for tokens in [2usize, 300] {
                let x = Tensor::randn(0f32, 1.0, (tokens, COLS), &cpu)?;
                let got = layer.forward_raw(&x.to_device(&vk)?)?;
                assert_close(
                    &got,
                    &x.matmul(&w.t()?)?,
                    &format!("{ty:?} raw, {tokens} rows"),
                )?;
            }
            let ids = Tensor::new(&[5u32, 0, 36, 5], &cpu)?;
            let got = raw.embedding(&ids.to_device(&vk)?)?;
            let diff = (got.to_device(&cpu)? - w.index_select(&ids, 0)?)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(diff < 1e-5, "{ty:?} rows: {diff}");
        }
        Ok(())
    }
}

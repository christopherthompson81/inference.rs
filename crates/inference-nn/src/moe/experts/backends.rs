use inference_quant::{
    DummyLayer, LoraExpertInputMode, LoraExpertProjection, PreQuantizedExperts, QuantMethod,
    QuantMethodConfig, QuantizedConfig, QuantizedExpertKeys, Shard, ShardedVarBuilder,
    UnquantLinear, apply_immediate_isq_with_key, should_apply_immediate_isq,
};
use inference_tensor::nn::Linear;
use inference_tensor::{D, DType, Device, Result, Tensor};
use std::sync::Arc;

use crate::cuda::moe;
use crate::layers::Activation;

use super::checkpoint::ExpertCheckpoint;
#[cfg(feature = "cuda")]
use super::config::gated_act;
use super::config::{ExpertProj, MoEExpertsConfig};
#[cfg(feature = "cuda")]
use super::forward::MoECudaFastPath;
use super::forward::{ExpertRotations, MoEForward, MoEForwardConfig};

#[cfg(feature = "cuda")]
pub(super) const GROUPED_PREFILL_MIN_TOKENS: usize = 32;

/// Canonical stacked expert weights, ENK [E, N, K] = [E, out, in]. The raw backends (Fused,
/// Cutile) hold exactly this; nothing else stores a layout.
#[derive(Clone)]
pub(super) struct StackedExpertWeights {
    pub(super) gate_up: Tensor,
    pub(super) down: Tensor,
    /// Intermediate size (after sharding) = gate_up.dim(1) / 2.
    pub(super) w_size_n: usize,
}

pub(super) struct FusedExpertsWeights {
    pub(super) w: StackedExpertWeights,
}

#[cfg(feature = "cutile")]
pub(super) struct CutileExpertsWeights {
    pub(super) w: StackedExpertWeights,
}

#[cfg(feature = "cuda")]
pub(super) struct CutlassExpertsWeights {
    pub(super) w: StackedExpertWeights,
}

/// Below this batch size the grouped-GEMM setup cost exceeds the fused decode kernels.
#[cfg(feature = "cuda")]
pub(super) const CUTLASS_MOE_MIN_TOKENS: usize = 64;

/// Gather-based experts (Metal / CPU / ISQ / pre-quantized).
pub(super) struct FastExpertsWeights {
    pub(super) fused_gate_proj: Arc<dyn QuantMethod>,
    pub(super) fused_up_proj: Arc<dyn QuantMethod>,
    pub(super) fused_down_proj: Arc<dyn QuantMethod>,
    /// Sharded across ranks (partial sums needing an all-reduce) vs replicated.
    pub(super) sharded: bool,
}

fn should_stage_prequantized_on_cpu(
    experts_vb: &ShardedVarBuilder,
    names: &super::config::ExpertProjNames,
) -> bool {
    [names.gate, names.up, names.down]
        .iter()
        .all(|name| should_apply_immediate_isq(&experts_vb.pp(name)))
}

#[cfg(feature = "cuda")]
enum GroupedGateUp {
    Packed(Tensor),
    // each projection's rows in flat assignment order, from gate and up of different GGUF types
    Pair { gate: Tensor, up: Tensor },
}

impl StackedExpertWeights {
    pub(super) fn from_checkpoint(ckpt: &ExpertCheckpoint) -> Result<StackedExpertWeights> {
        let (gate_up, down) = ckpt.stacked_enk()?;
        let w_size_n = gate_up.dim(1)? / 2;
        Ok(StackedExpertWeights {
            gate_up,
            down,
            w_size_n,
        })
    }
}

#[cfg(feature = "cuda")]
impl CutlassExpertsWeights {
    pub(super) fn from_checkpoint(ckpt: &ExpertCheckpoint) -> Result<CutlassExpertsWeights> {
        Ok(CutlassExpertsWeights {
            w: StackedExpertWeights::from_checkpoint(ckpt)?,
        })
    }

    pub(super) fn forward_impl(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Tensor> {
        if forward.lora.is_some() {
            return FusedExpertsWeights { w: self.w.clone() }.forward_impl(forward, config);
        }
        // Grouped GEMM launch overhead dominates tiny batches; decode goes through the fused
        // kernels instead (same weights, decode-optimized path).
        if forward.shape.num_tokens < CUTLASS_MOE_MIN_TOKENS {
            let fused = FusedExpertsWeights { w: self.w.clone() };
            return fused.forward_impl(forward, config);
        }
        let dev = forward.xs_flat.device().as_cuda_device()?;
        let act = gated_act(config.act)?;
        inference_quant::moe::cutlass_fused_moe(
            forward.xs_flat,
            &self.w.gate_up,
            &self.w.down,
            forward.topk_ids,
            forward.topk_weights,
            config.num_experts,
            act,
            dev,
        )
    }
}

/// Blockwise FP8 experts on the cuTile fused MoE.
#[cfg(feature = "cutile")]
pub(super) struct CutileFp8ExpertsWeights {
    w: inference_quant::cutile::CutileFp8MoeWeights,
}

#[cfg(feature = "cutile")]
impl CutileFp8ExpertsWeights {
    /// `None` when the checkpoint, device, or configuration is not one this backend serves.
    pub(super) fn try_from_checkpoint(
        cfg: &MoEExpertsConfig,
        experts_vb: &ShardedVarBuilder,
        comm: &Arc<inference_quant::Comm>,
        quantization_config: &Option<QuantizedConfig>,
        act: Activation,
    ) -> Result<Option<Self>> {
        use inference_quant::cutile::{FP8_MOE_GROUP, fp8_moe_supported};
        let Some(QuantizedConfig::Fp8 {
            weight_block_size: Some(block),
            activation_scheme,
            ..
        }) = quantization_config
        else {
            return Ok(None);
        };
        if block.as_slice() != [FP8_MOE_GROUP, FP8_MOE_GROUP]
            || *activation_scheme != Some(inference_quant::Fp8ActivationScheme::Dynamic)
            || comm.world_size() > 1
            || super::config::gated_act(act).is_err()
            || !matches!(
                super::config::MoEExpertsBackend::from_env(),
                None | Some(super::config::MoEExpertsBackend::Cutile)
            )
        {
            return Ok(None);
        }
        let Device::Cuda(dev) = experts_vb.device() else {
            return Ok(None);
        };
        if !inference_quant::cutile::device_supported(dev)
            || !fp8_moe_supported(dev, cfg.hidden_size, cfg.moe_intermediate_size)
        {
            return Ok(None);
        }
        let ckpt = ExpertCheckpoint::new(cfg, experts_vb.clone(), comm)?;
        let Some((gate_up, gate_up_scales, down, down_scales)) =
            ckpt.stacked_enk_fp8(FP8_MOE_GROUP)?
        else {
            return Ok(None);
        };
        let w = inference_quant::cutile::CutileFp8MoeWeights::new(
            gate_up,
            gate_up_scales,
            down,
            down_scales,
            cfg.num_experts,
            cfg.num_experts_per_tok,
        )?;
        inference_quant::cutile::register_moe_fp8_shape(&w);
        inference_quant::log::once_log_info(
            "MoE experts backend: cuTile blockwise FP8 grouped GEMM",
        );
        Ok(Some(Self { w }))
    }

    pub(super) fn forward_impl(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Tensor> {
        if forward.lora.is_some() {
            inference_tensor::bail!("dynamic LoRA is not supported on cuTile FP8 experts");
        }
        let activation = match config.act {
            Activation::Silu => inference_quant::GluActivationType::Silu,
            Activation::NewGelu | Activation::GeluPytorchTanh => {
                inference_quant::GluActivationType::Gelu
            }
            other => {
                inference_tensor::bail!(
                    "activation {other:?} is not supported by cuTile FP8 experts"
                )
            }
        };
        let dev = forward.xs_flat.device().as_cuda_device()?;
        let xs = forward.xs_flat.to_dtype(DType::BF16)?;
        inference_quant::cutile::cutile_fused_moe_fp8(
            &xs,
            &self.w,
            forward.topk_ids,
            forward.topk_weights,
            activation,
            dev,
        )
    }
}

#[cfg(feature = "cutile")]
impl CutileExpertsWeights {
    pub(super) fn from_checkpoint(ckpt: &ExpertCheckpoint) -> Result<CutileExpertsWeights> {
        let w = StackedExpertWeights::from_checkpoint(ckpt)?;
        inference_quant::cutile::register_moe_shape(
            w.gate_up.clone(),
            w.down.clone(),
            ckpt.cfg.num_experts,
            ckpt.cfg.num_experts_per_tok,
        );
        Ok(CutileExpertsWeights { w })
    }
}

/// Whether the checkpoint actually ships quantized expert tensors: FP8 configs sometimes come with plain weights.
pub(super) fn experts_are_prequantized(
    config: &Option<QuantizedConfig>,
    experts_vb: &ShardedVarBuilder,
) -> bool {
    match config {
        None => false,
        Some(QuantizedConfig::Fp8 { .. }) => {
            let expert = experts_vb.pp("0");
            inference_quant::has_stacked_fp8_experts(experts_vb)
                || crate::moe::ExpertProjNames::KNOWN
                    .iter()
                    .any(|names| inference_quant::has_fp8_codes(&expert.pp(names.gate)))
        }
        Some(_) => true,
    }
}

impl FastExpertsWeights {
    pub(super) fn from_weight_source(
        cfg: &MoEExpertsConfig,
        experts_vb: &ShardedVarBuilder,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<Option<FastExpertsWeights>> {
        let Some(source) = experts_vb.weight_source() else {
            return Ok(None);
        };
        let keys = QuantizedExpertKeys::new(&experts_vb.prefix());
        if !source.contains(&format!("{}.weight", keys.gate)) {
            return Ok(None);
        }

        let rank = comm.rank();
        let world_size = comm.world_size();
        let inter = cfg.moe_intermediate_size;
        let down_has_bias = source.contains(&format!("{}.bias", keys.down));
        // down shards its packed (input) dim, so the per-rank slice must be block-aligned.
        let sharded = world_size > 1
            && !down_has_bias
            && inter.is_multiple_of(world_size)
            && source
                .shard_alignment(&keys.down)
                .is_ok_and(|align| (inter / world_size).is_multiple_of(align));
        if world_size > 1 && !sharded {
            if down_has_bias {
                inference_quant::log::once_log_warn(
                    "Biased expert down projections require replication across ranks.",
                );
            } else {
                inference_quant::log::once_log_warn(
                    "Expert quantization geometry does not allow sharding; replicating experts per rank.",
                );
            }
        }

        let (gate_shard, down_shard) = if sharded {
            (
                Shard::Simple {
                    dim: 1,
                    rank,
                    world_size,
                },
                Shard::Simple {
                    dim: 2,
                    rank,
                    world_size,
                },
            )
        } else {
            (Shard::default(), Shard::default())
        };

        let load = |key: &str,
                    predicate_vb: ShardedVarBuilder,
                    shard: Shard|
         -> Result<Arc<dyn QuantMethod>> {
            let load_device = inference_quant::weight_source_load_device(&predicate_vb);
            let layer = source
                .load_linear(key, &load_device, shard)?
                .ok_or_else(|| {
                    inference_tensor::Error::Msg(format!("Missing expert weight `{key}`."))
                })?;
            apply_immediate_isq_with_key(layer, predicate_vb, Some(key.to_string()), Some(shard))
        };
        Ok(Some(FastExpertsWeights {
            fused_gate_proj: load(&keys.gate, experts_vb.pp("gate_proj"), gate_shard)?,
            fused_up_proj: load(&keys.up, experts_vb.pp("up_proj"), gate_shard)?,
            fused_down_proj: load(&keys.down, experts_vb.pp("down_proj"), down_shard)?,
            sharded,
        }))
    }

    /// Load unquantized experts in any on-disk layout via [`ExpertCheckpoint`], then ISQ-wrap.
    pub(super) fn load_unquantized(
        cfg: &MoEExpertsConfig,
        experts_vb: ShardedVarBuilder,
        comm: &Arc<inference_quant::Comm>,
    ) -> Result<FastExpertsWeights> {
        let shape_of = |rel: &str| experts_vb.tensor_shape(rel).map(|s| s.to_vec());
        let Some(layout) =
            super::checkpoint::ExpertSourceLayout::detect(&shape_of, crate::moe::ExpertProj::Gate)
        else {
            let dummy = || -> Result<Arc<dyn QuantMethod>> {
                Ok(Arc::new(DummyLayer::new(QuantMethodConfig::Dummy)?))
            };
            return Ok(FastExpertsWeights {
                fused_gate_proj: dummy()?,
                fused_up_proj: dummy()?,
                fused_down_proj: dummy()?,
                sharded: false,
            });
        };

        // ISQ predicates match source names, so the predicate VBs follow the on-disk layout.
        let (vb_gate, vb_up, vb_down) = match &layout {
            super::checkpoint::ExpertSourceLayout::Fused { .. } => {
                let gate_up = experts_vb.pp("gate_up_proj");
                (gate_up.clone(), gate_up, experts_vb.pp("down_proj"))
            }
            super::checkpoint::ExpertSourceLayout::PerExpert { names, .. } => {
                let expert0 = experts_vb.pp("0");
                (
                    expert0.pp(names.gate),
                    expert0.pp(names.up),
                    expert0.pp(names.down),
                )
            }
            super::checkpoint::ExpertSourceLayout::Stacked => (
                experts_vb.pp("gate_proj"),
                experts_vb.pp("up_proj"),
                experts_vb.pp("down_proj"),
            ),
            super::checkpoint::ExpertSourceLayout::FlatStacked { gate, up, down, .. } => (
                experts_vb.pp(*gate),
                experts_vb.pp(*up),
                experts_vb.pp(*down),
            ),
        };
        // a model's predicates may name the experts in another layout than the checkpoint's
        let selected = |source: ShardedVarBuilder, name: &str| {
            [&experts_vb, &experts_vb.pp("0")]
                .map(|vb| vb.pp(name))
                .into_iter()
                .find(|vb| !should_apply_immediate_isq(&source) && should_apply_immediate_isq(vb))
                .unwrap_or(source)
        };
        let vb_gate = selected(vb_gate, "gate_proj");
        let vb_up = selected(vb_up, "up_proj");
        let vb_down = selected(vb_down, "down_proj");

        // When immediate ISQ is active, read on CPU to avoid creating large GPU buffers that
        // would be immediately copied back for quantization (critical on unified memory).
        let isq = should_apply_immediate_isq(&vb_gate) || should_apply_immediate_isq(&vb_down);
        let read_vb = if isq && !experts_vb.device().is_cpu() {
            experts_vb.clone().set_device(Device::Cpu)
        } else {
            experts_vb.clone()
        };

        let wrap = |w: Tensor| -> Result<Arc<dyn QuantMethod>> {
            Ok(Arc::new(UnquantLinear::new(
                QuantMethodConfig::Unquantized(Linear::new(w, None)),
            )?))
        };
        let keys = QuantizedExpertKeys::new(&experts_vb.prefix());
        let shard = (comm.world_size() == 1).then(inference_quant::Shard::default);
        let checkpoint = ExpertCheckpoint::new(cfg, read_vb, comm)?;
        let load = |proj: ExpertProj,
                    vb: ShardedVarBuilder,
                    key: String|
         -> Result<Arc<dyn QuantMethod>> {
            let mut stack = checkpoint.stacked_proj(proj)?;
            if !should_apply_immediate_isq(&vb) {
                stack = stack.to_device(experts_vb.device())?;
            }
            apply_immediate_isq_with_key(wrap(stack)?, vb, Some(key), shard)
        };

        let fused_gate_proj = load(ExpertProj::Gate, vb_gate, keys.gate)?;
        let fused_up_proj = load(ExpertProj::Up, vb_up, keys.up)?;
        let fused_down_proj = load(ExpertProj::Down, vb_down, keys.down)?;
        Ok(FastExpertsWeights {
            fused_gate_proj,
            fused_up_proj,
            fused_down_proj,
            sharded: comm.world_size() > 1,
        })
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::moe::experts::forward::{MoEForwardPhase, MoEForwardShape};
    use inference_quant::{
        GgufMatMul, LoraExecution, LoraExpertExecution, LoraExpertProjectionNames,
        LoraExpertProjectionWeights, LoraExpertSiteSpec, LoraExpertWeights, LoraLayerRegistry,
        LoraSiteKey, with_lora_execution,
    };
    use inference_tensor::quantized::{GgmlDType, QTensor};

    fn values(len: usize, phase: f32) -> Vec<f32> {
        (0..len)
            .map(|index| {
                let index = u16::try_from(index % 4096).expect("index is bounded");
                (f32::from(index) * 0.017 + phase).sin() * 0.08
            })
            .collect()
    }

    fn tensor(shape: impl Into<inference_tensor::Shape>, phase: f32) -> Result<Tensor> {
        let shape = shape.into();
        Tensor::from_vec(values(shape.elem_count(), phase), shape, &Device::Cpu)
    }

    fn quant_method(weight: Tensor, device: &Device) -> Result<Arc<dyn QuantMethod>> {
        quant_method_as(weight, GgmlDType::Q4_0, device)
    }

    fn quant_method_as(
        weight: Tensor,
        dtype: GgmlDType,
        device: &Device,
    ) -> Result<Arc<dyn QuantMethod>> {
        let weight = QTensor::quantize_onto(&weight, dtype, device)?;
        Ok(Arc::new(GgufMatMul::new(QuantMethodConfig::Gguf {
            q_weight: Arc::new(weight),
            b: None,
        })?))
    }

    fn lora_projection(
        experts: usize,
        rank: usize,
        input: usize,
        output: usize,
        phase: f32,
        dtype: DType,
        device: &Device,
    ) -> Result<LoraExpertProjectionWeights> {
        LoraExpertProjectionWeights::new(
            tensor((experts, rank, input), phase)?
                .to_dtype(dtype)?
                .to_device(device)?,
            tensor((experts, output, rank), phase + 0.4)?
                .to_dtype(dtype)?
                .to_device(device)?,
            Tensor::from_vec(vec![0.7f32; experts], experts, device)?,
        )
    }

    inference_tensor::gpu_cases!(
        cuda_cases,
        [
            fused_decode_adds_the_experts_in_one_order,
            grouped_prefill_activation_without_glu_kernel_matches_gather,
            grouped_prefill_matching_gate_up_matches_gather,
            grouped_prefill_mixed_gate_up_types_matches_gather,
            grouped_prefill_mixed_types_without_glu_kernel_matches_gather,
            quantized_fast_decode_lora_matches_gather_pipeline,
            quantized_grouped_prefill_lora_bf16_matches_gather_pipeline,
            quantized_grouped_prefill_lora_f16_matches_gather_pipeline,
            quantized_grouped_prefill_lora_f32_matches_gather_pipeline,
            ungated_grouped_prefill_matches_gather,
            ungated_indexed_decode_matches_gather,
            mixed_gate_up_types_decode_matches_gather,
            unfused_activation_indexed_decode_matches_gather
        ]
    );

    fn quantized_fast_decode_lora_matches_gather_pipeline() -> Result<()> {
        const EXPERTS: usize = 3;
        const HIDDEN: usize = 64;
        const INTERMEDIATE: usize = 96;
        const RANK: usize = 8;
        const TOKENS: usize = 2;
        const TOPK: usize = 2;

        let device = Device::new_cuda(0)?;
        let fast = FastExpertsWeights {
            fused_gate_proj: quant_method(tensor((EXPERTS, INTERMEDIATE, HIDDEN), 0.1)?, &device)?,
            fused_up_proj: quant_method(tensor((EXPERTS, INTERMEDIATE, HIDDEN), 0.7)?, &device)?,
            fused_down_proj: quant_method(tensor((EXPERTS, HIDDEN, INTERMEDIATE), 1.3)?, &device)?,
            sharded: false,
        };

        let registry = LoraLayerRegistry::new();
        let site = registry.register_expert(
            LoraSiteKey::new("test.layers.0.experts"),
            LoraExpertSiteSpec::new(
                EXPERTS,
                HIDDEN,
                INTERMEDIATE,
                LoraExpertProjectionNames::new("gate_proj", "up_proj", "down_proj"),
                Shard::default(),
                Shard::default(),
            )?,
            DType::F32,
            device.clone(),
        )?;
        registry.finalize()?;
        let adapter = LoraExpertWeights::new(
            &site,
            Some(lora_projection(
                EXPERTS,
                RANK,
                HIDDEN,
                INTERMEDIATE,
                1.9,
                DType::F32,
                &device,
            )?),
            Some(lora_projection(
                EXPERTS,
                RANK,
                HIDDEN,
                INTERMEDIATE,
                2.3,
                DType::F32,
                &device,
            )?),
            Some(lora_projection(
                EXPERTS,
                RANK,
                INTERMEDIATE,
                HIDDEN,
                2.7,
                DType::F32,
                &device,
            )?),
        )?;
        let mut execution = LoraExecution::new(registry.runtime_id(), vec![Some(1); TOKENS]);
        execution.insert_expert(&site, 1, adapter)?;
        let execution = Arc::new(execution);
        let lora = with_lora_execution(Some(execution), || LoraExpertExecution::current(&site))?
            .expect("expert LoRA is active");

        let xs = tensor((TOKENS, 1, HIDDEN), 3.1)?.to_device(&device)?;
        let xs_flat = xs.reshape((TOKENS, HIDDEN))?;
        let topk_ids = Tensor::from_slice(&[0u32, 2, 1, 0], (TOKENS, TOPK), &device)?;
        let topk_weights = Tensor::from_slice(&[0.65f32, 0.35, 0.4, 0.6], (TOKENS, TOPK), &device)?;
        let forward = MoEForward {
            xs: &xs,
            xs_flat: &xs_flat,
            topk_weights: &topk_weights,
            topk_ids: &topk_ids,
            original_dtype: DType::F32,
            shape: MoEForwardShape {
                batch_size: TOKENS,
                seq_len: 1,
                hidden_dim: HIDDEN,
                num_tokens: TOKENS,
                phase: MoEForwardPhase::Decode,
            },
            lora: Some(lora),
            down_rotation: None,
        };
        let config = MoEForwardConfig {
            num_experts: EXPERTS,
            num_experts_per_tok: TOPK,
            act: Activation::Silu,
        };

        let actual = fast
            .forward_decode_lora(&forward, config)?
            .expect("Q4_0 uses the fast decode path");
        let expected = fast.forward_gather_lora(&forward, config)?;
        let error = (&actual - &expected)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(error <= 0.08, "fast decode max error {error}");
        Ok(())
    }

    fn run_quantized_grouped_prefill_lora(dtype: DType, tolerance: f32) -> Result<()> {
        const EXPERTS: usize = 3;
        const HIDDEN: usize = 64;
        const INTERMEDIATE: usize = 96;
        const RANK: usize = 8;
        const TOKENS: usize = GROUPED_PREFILL_MIN_TOKENS;
        const TOPK: usize = 2;

        let device = Device::new_cuda(0)?;
        let fast = FastExpertsWeights {
            fused_gate_proj: quant_method(
                (tensor((EXPERTS, INTERMEDIATE, HIDDEN), 0.1)? * 4.0)?,
                &device,
            )?,
            fused_up_proj: quant_method(
                (tensor((EXPERTS, INTERMEDIATE, HIDDEN), 0.7)? * 4.0)?,
                &device,
            )?,
            fused_down_proj: quant_method(
                (tensor((EXPERTS, HIDDEN, INTERMEDIATE), 1.3)? * 4.0)?,
                &device,
            )?,
            sharded: false,
        };

        let registry = LoraLayerRegistry::new();
        let site = registry.register_expert(
            LoraSiteKey::new("test.layers.0.experts"),
            LoraExpertSiteSpec::new(
                EXPERTS,
                HIDDEN,
                INTERMEDIATE,
                LoraExpertProjectionNames::new("gate_proj", "up_proj", "down_proj"),
                Shard::default(),
                Shard::default(),
            )?,
            dtype,
            device.clone(),
        )?;
        registry.finalize()?;
        let adapter = LoraExpertWeights::new(
            &site,
            Some(lora_projection(
                EXPERTS,
                RANK,
                HIDDEN,
                INTERMEDIATE,
                1.9,
                dtype,
                &device,
            )?),
            Some(lora_projection(
                EXPERTS,
                RANK,
                HIDDEN,
                INTERMEDIATE,
                2.3,
                dtype,
                &device,
            )?),
            Some(lora_projection(
                EXPERTS,
                RANK,
                INTERMEDIATE,
                HIDDEN,
                2.7,
                dtype,
                &device,
            )?),
        )?;
        let mut execution = LoraExecution::new(registry.runtime_id(), vec![Some(1); TOKENS]);
        execution.insert_expert(&site, 1, adapter)?;
        let execution = Arc::new(execution);
        let lora = with_lora_execution(Some(execution), || LoraExpertExecution::current(&site))?
            .expect("expert LoRA is active");

        let xs = (tensor((1, TOKENS, HIDDEN), 3.1)? * 4.0)?
            .to_dtype(dtype)?
            .to_device(&device)?;
        let xs_flat = xs.reshape((TOKENS, HIDDEN))?;
        let topk_ids = (0..TOKENS)
            .flat_map(|token| {
                [
                    u32::try_from(token % EXPERTS).expect("expert index is bounded"),
                    u32::try_from((token + 1) % EXPERTS).expect("expert index is bounded"),
                ]
            })
            .collect::<Vec<_>>();
        let topk_ids = Tensor::from_vec(topk_ids, (TOKENS, TOPK), &device)?;
        let topk_weights = (0..TOKENS)
            .flat_map(|token| {
                let cycle = u16::try_from(token % 5).expect("cycle is bounded");
                let first = 0.25 + 0.5 * f32::from(cycle) / 4.0;
                [first, 1.0 - first]
            })
            .collect::<Vec<_>>();
        let topk_weights = Tensor::from_vec(topk_weights, (TOKENS, TOPK), &device)?;
        let forward = MoEForward {
            xs: &xs,
            xs_flat: &xs_flat,
            topk_weights: &topk_weights,
            topk_ids: &topk_ids,
            original_dtype: dtype,
            shape: MoEForwardShape {
                batch_size: 1,
                seq_len: TOKENS,
                hidden_dim: HIDDEN,
                num_tokens: TOKENS,
                phase: MoEForwardPhase::Prefill,
            },
            lora: Some(lora),
            down_rotation: None,
        };
        let config = MoEForwardConfig {
            num_experts: EXPERTS,
            num_experts_per_tok: TOPK,
            act: Activation::Silu,
        };

        assert!(matches!(
            FastExpertsWeights::select_cuda_fast_path(&forward),
            Some(MoECudaFastPath::GroupedPrefill)
        ));
        assert!(fast.grouped_lora_preserves_route_order());
        let actual = fast
            .forward_grouped(&forward, config)?
            .expect("Q4_0 uses the grouped prefill path");
        let expected = fast.forward_gather_lora(&forward, config)?;
        assert_eq!(actual.dtype(), dtype);
        assert_eq!(expected.dtype(), dtype);
        let actual = actual.to_dtype(DType::F32)?;
        let expected = expected.to_dtype(DType::F32)?;
        let error = (&actual - &expected)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        let scale = expected.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            error <= tolerance * (1.0 + scale),
            "grouped prefill {dtype:?} max error {error} at reference scale {scale}"
        );
        Ok(())
    }

    // grouped prefill against the gather path, which runs the separate indexed-MoE kernels
    const PREFILL_EXPERTS: usize = 4;
    const PREFILL_HIDDEN: usize = 256;
    const PREFILL_INTERMEDIATE: usize = 512;
    const PREFILL_TOKENS: usize = 2 * GROUPED_PREFILL_MIN_TOKENS;
    const PREFILL_TOPK: usize = 2;
    const PREFILL_TOLERANCE: f32 = 0.05;

    // values() repeats every 4096 elements, which a whole expert spans, so scale each expert apart
    fn per_expert(weight: Tensor) -> Result<Tensor> {
        let scales = (0..PREFILL_EXPERTS)
            .map(|expert| {
                0.6 + 0.3 * f32::from(u16::try_from(expert).expect("expert index is bounded"))
            })
            .collect::<Vec<_>>();
        weight.broadcast_mul(&Tensor::from_vec(
            scales,
            (PREFILL_EXPERTS, 1, 1),
            &Device::Cpu,
        )?)
    }

    // one projection stack of `PREFILL_EXPERTS` experts as `dtype` on `device`
    fn prefill_projection(
        rows: usize,
        cols: usize,
        phase: f32,
        dtype: GgmlDType,
        device: &Device,
    ) -> Result<Arc<dyn QuantMethod>> {
        quant_method_as(
            per_expert((tensor((PREFILL_EXPERTS, rows, cols), phase)? * 4.0)?)?,
            dtype,
            device,
        )
    }

    /// A prefill-sized batch of tokens, each routed to two experts with uneven weights.
    struct PrefillCase {
        tokens: usize,
        xs: Tensor,
        xs_flat: Tensor,
        topk_ids: Tensor,
        topk_weights: Tensor,
    }

    impl PrefillCase {
        fn new(device: &Device) -> Result<Self> {
            Self::with_tokens(device, PREFILL_TOKENS)
        }

        fn with_tokens(device: &Device, count: usize) -> Result<Self> {
            let tokens = f32::from(u16::try_from(count).expect("token count is bounded"));
            let token_scales = (0..count)
                .map(|token| {
                    0.5 + f32::from(u16::try_from(token).expect("token index is bounded")) / tokens
                })
                .collect::<Vec<_>>();
            let xs = (tensor((1, count, PREFILL_HIDDEN), 3.1)? * 4.0)?
                .broadcast_mul(&Tensor::from_vec(
                    token_scales,
                    (1, count, 1),
                    &Device::Cpu,
                )?)?
                .to_dtype(DType::BF16)?
                .to_device(device)?;
            let xs_flat = xs.reshape((count, PREFILL_HIDDEN))?;
            let topk_ids = (0..count)
                .flat_map(|token| {
                    [
                        u32::try_from(token % PREFILL_EXPERTS).expect("expert index is bounded"),
                        u32::try_from((token * 3 + 1) % PREFILL_EXPERTS)
                            .expect("expert index is bounded"),
                    ]
                })
                .collect::<Vec<_>>();
            let topk_weights = (0..count)
                .flat_map(|token| {
                    let cycle = u16::try_from(token % 5).expect("cycle is bounded");
                    let first = 0.25 + 0.5 * f32::from(cycle) / 4.0;
                    [first, 1.0 - first]
                })
                .collect::<Vec<_>>();
            Ok(Self {
                tokens: count,
                xs,
                xs_flat,
                topk_ids: Tensor::from_vec(topk_ids, (count, PREFILL_TOPK), device)?,
                topk_weights: Tensor::from_vec(topk_weights, (count, PREFILL_TOPK), device)?,
            })
        }

        fn forward(&self) -> MoEForward<'_> {
            MoEForward {
                xs: &self.xs,
                xs_flat: &self.xs_flat,
                topk_weights: &self.topk_weights,
                topk_ids: &self.topk_ids,
                original_dtype: DType::BF16,
                shape: MoEForwardShape {
                    batch_size: 1,
                    seq_len: self.tokens,
                    hidden_dim: PREFILL_HIDDEN,
                    num_tokens: self.tokens,
                    phase: MoEForwardPhase::Prefill,
                },
                lora: None,
                down_rotation: None,
            }
        }

        fn config(act: Activation) -> MoEForwardConfig {
            MoEForwardConfig {
                num_experts: PREFILL_EXPERTS,
                num_experts_per_tok: PREFILL_TOPK,
                act,
            }
        }
    }

    fn assert_close(actual: &Tensor, expected: &Tensor, label: &str) -> Result<()> {
        let (actual, expected) = (actual.to_dtype(DType::F32)?, expected.to_dtype(DType::F32)?);
        let error = (&actual - &expected)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        let scale = expected.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            error <= PREFILL_TOLERANCE * (1.0 + scale),
            "{label} max error {error} at reference scale {scale}"
        );
        Ok(())
    }

    // grouped prefill against the gather path, which runs the separate indexed-MoE kernels
    fn run_quantized_grouped_prefill(projections: [GgmlDType; 3], act: Activation) -> Result<()> {
        let device = Device::new_cuda(0)?;
        let [gate, up, down] = projections;
        let (hidden, inter) = (PREFILL_HIDDEN, PREFILL_INTERMEDIATE);
        let fast = FastExpertsWeights {
            fused_gate_proj: prefill_projection(inter, hidden, 0.1, gate, &device)?,
            fused_up_proj: prefill_projection(inter, hidden, 0.7, up, &device)?,
            fused_down_proj: prefill_projection(hidden, inter, 1.3, down, &device)?,
            sharded: false,
        };
        let case = PrefillCase::new(&device)?;
        let (forward, config) = (case.forward(), PrefillCase::config(act));
        assert!(matches!(
            FastExpertsWeights::select_cuda_fast_path(&forward),
            Some(MoECudaFastPath::GroupedPrefill)
        ));
        let actual = fast
            .forward_grouped(&forward, config)?
            .expect("these types take the grouped prefill path");
        let expected = fast.forward_gather(&forward, config)?;
        assert_close(
            &actual,
            &expected,
            &format!("grouped prefill {projections:?} {act:?}"),
        )
    }

    // ungated experts (Nemotron-H's squared ReLU) through grouped mmq against their gather path
    fn ungated_grouped_prefill_matches_gather() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let (hidden, inter) = (PREFILL_HIDDEN, PREFILL_INTERMEDIATE);
        for [up, down] in [
            [GgmlDType::Q4_0, GgmlDType::Q5_0],
            [GgmlDType::Q4K, GgmlDType::Q8_0],
        ] {
            let experts = super::super::ungated::UngatedExpertsWeights {
                up: prefill_projection(inter, hidden, 0.7, up, &device)?,
                down: prefill_projection(hidden, inter, 1.3, down, &device)?,
            };
            let case = PrefillCase::new(&device)?;
            let (forward, config) = (case.forward(), PrefillCase::config(Activation::Relu2));
            let layers = [&experts.up, &experts.down];
            let actual = super::super::ungated::UngatedExpertsWeights::forward_cuda_grouped(
                layers, &forward, config,
            )?
            .expect("these types take the grouped prefill path");
            let expected = super::super::ungated::UngatedExpertsWeights::forward_gather(
                layers, &forward, config,
            )?;
            assert_close(
                &actual,
                &expected,
                &format!("ungated grouped prefill {up:?} {down:?}"),
            )?;
        }
        Ok(())
    }

    // ungated experts' decode steps through the expert-indexed matvec against their gather path
    fn ungated_indexed_decode_matches_gather() -> Result<()> {
        const DECODE_TOKENS: usize = 3;
        let device = Device::new_cuda(0)?;
        let (hidden, inter) = (PREFILL_HIDDEN, PREFILL_INTERMEDIATE);
        for [up, down] in [
            [GgmlDType::Q4_0, GgmlDType::Q5_0],
            [GgmlDType::Q4K, GgmlDType::Q8_0],
        ] {
            let experts = super::super::ungated::UngatedExpertsWeights {
                up: prefill_projection(inter, hidden, 0.7, up, &device)?,
                down: prefill_projection(hidden, inter, 1.3, down, &device)?,
            };
            let case = PrefillCase::with_tokens(&device, DECODE_TOKENS)?;
            let (forward, config) = (case.forward(), PrefillCase::config(Activation::Relu2));
            let layers = [&experts.up, &experts.down];
            let actual = super::super::ungated::UngatedExpertsWeights::forward_cuda_decode(
                layers, &forward, config,
            )?
            .expect("these types take the indexed decode path");
            let expected = super::super::ungated::UngatedExpertsWeights::forward_gather(
                layers, &forward, config,
            )?;
            assert_close(
                &actual,
                &expected,
                &format!("ungated indexed decode {up:?} {down:?}"),
            )?;
        }
        Ok(())
    }

    // the fused decode against the gather path, and against itself: a sum in the order the experts finish moves by a bit
    fn fused_decode_adds_the_experts_in_one_order() -> Result<()> {
        const EXPERTS: usize = 12;
        const TOKENS: usize = 16;
        const REPEATS: usize = 32;
        let device = Device::new_cuda(0)?;
        let (hidden, inter) = (PREFILL_HIDDEN, PREFILL_INTERMEDIATE);
        let project = |rows, cols, phase, dtype| {
            let weight = (tensor((EXPERTS, rows, cols), phase)? * 4.0)?;
            quant_method_as(weight, dtype, &device)
        };
        let xs = (tensor((1, TOKENS, hidden), 3.1)? * 4.0)?
            .to_dtype(DType::BF16)?
            .to_device(&device)?;
        let xs_flat = xs.reshape((TOKENS, hidden))?;
        for (dtype, topk) in [
            (GgmlDType::Q4_0, 3),
            (GgmlDType::Q4K, 8),
            (GgmlDType::Q8_0, 11),
        ] {
            let fast = FastExpertsWeights {
                fused_gate_proj: project(inter, hidden, 0.1, dtype)?,
                fused_up_proj: project(inter, hidden, 0.7, dtype)?,
                fused_down_proj: project(hidden, inter, 1.3, dtype)?,
                sharded: false,
            };
            let routes =
                (0..TOKENS).flat_map(|token| (0..topk).map(move |k| (token + k) % EXPERTS));
            let topk_ids = routes
                .map(|expert| u32::try_from(expert).expect("expert index is bounded"))
                .collect::<Vec<_>>();
            let topk_weights = (tensor((TOKENS, topk), 0.3)? * 5.0)?.to_device(&device)?;
            let topk_ids = Tensor::from_vec(topk_ids, (TOKENS, topk), &device)?;
            let forward = MoEForward {
                xs: &xs,
                xs_flat: &xs_flat,
                topk_weights: &topk_weights,
                topk_ids: &topk_ids,
                original_dtype: DType::F32,
                shape: MoEForwardShape {
                    batch_size: 1,
                    seq_len: TOKENS,
                    hidden_dim: hidden,
                    num_tokens: TOKENS,
                    phase: MoEForwardPhase::Decode,
                },
                lora: None,
                down_rotation: None,
            };
            let config = MoEForwardConfig {
                num_experts: EXPERTS,
                num_experts_per_tok: topk,
                act: Activation::Silu,
            };
            let run = || {
                let out = fast.forward_decode(&forward, config)?;
                Ok::<_, inference_tensor::Error>(out.expect("these types take the fused decode"))
            };
            let first = run()?;
            let label = format!("fused decode {dtype:?} top {topk}");
            assert_close(&first, &fast.forward_gather(&forward, config)?, &label)?;
            let first = first.flatten_all()?.to_vec1::<f32>()?;
            for repeat in 0..REPEATS {
                let again = run()?.flatten_all()?.to_vec1::<f32>()?;
                assert!(again == first, "{label}: repeat {repeat} differs");
            }
        }
        Ok(())
    }

    // the fused decode reads the gate and up as one type, so a mix decodes elsewhere
    fn mixed_gate_up_types_decode_matches_gather() -> Result<()> {
        const DECODE_TOKENS: usize = 3;
        let device = Device::new_cuda(0)?;
        let (hidden, inter) = (PREFILL_HIDDEN, PREFILL_INTERMEDIATE);
        let fast = FastExpertsWeights {
            fused_gate_proj: prefill_projection(inter, hidden, 0.1, GgmlDType::Q4K, &device)?,
            fused_up_proj: prefill_projection(inter, hidden, 0.7, GgmlDType::Q6K, &device)?,
            fused_down_proj: prefill_projection(hidden, inter, 1.3, GgmlDType::Q6K, &device)?,
            sharded: false,
        };
        let case = PrefillCase::with_tokens(&device, DECODE_TOKENS)?;
        let mut forward = case.forward();
        forward.shape.phase = MoEForwardPhase::Decode;
        let config = PrefillCase::config(Activation::Silu);
        let actual = fast
            .forward_cuda(&forward, config)?
            .expect("mixed types decode on the GPU");
        assert_close(
            &actual,
            &fast.forward_gather(&forward, config)?,
            "mixed gate and up decode",
        )
    }

    // an activation the matvec does not fuse (Inkling 2's softcapped SwiGLU) through the indexed decode, its gate and up
    // rows apart, against the gather path
    fn unfused_activation_indexed_decode_matches_gather() -> Result<()> {
        const DECODE_TOKENS: usize = 3;
        let device = Device::new_cuda(0)?;
        let (hidden, inter) = (PREFILL_HIDDEN, PREFILL_INTERMEDIATE);
        for [gate_up, down] in [
            [GgmlDType::Q4_0, GgmlDType::Q5_0],
            [GgmlDType::Q4K, GgmlDType::Q8_0],
        ] {
            let fast = FastExpertsWeights {
                fused_gate_proj: prefill_projection(inter, hidden, 0.1, gate_up, &device)?,
                fused_up_proj: prefill_projection(inter, hidden, 0.7, gate_up, &device)?,
                fused_down_proj: prefill_projection(hidden, inter, 1.3, down, &device)?,
                sharded: false,
            };
            let case = PrefillCase::with_tokens(&device, DECODE_TOKENS)?;
            let act = Activation::SoftcapSilu(4.0, 25.0);
            let (forward, config) = (case.forward(), PrefillCase::config(act));
            let actual = fast
                .forward_indexed_mmvq(&forward, config)?
                .expect("these types take the indexed decode path");
            let expected = fast.forward_gather(&forward, config)?;
            assert_close(
                &actual,
                &expected,
                &format!("indexed decode {gate_up:?} {down:?} {act:?}"),
            )?;
        }
        Ok(())
    }

    fn grouped_prefill_matching_gate_up_matches_gather() -> Result<()> {
        run_quantized_grouped_prefill(
            [GgmlDType::Q4K, GgmlDType::Q4K, GgmlDType::Q6K],
            Activation::Silu,
        )
    }

    fn grouped_prefill_mixed_gate_up_types_matches_gather() -> Result<()> {
        run_quantized_grouped_prefill(
            [GgmlDType::Q4K, GgmlDType::Q8_0, GgmlDType::Q6K],
            Activation::Silu,
        )
    }

    fn grouped_prefill_activation_without_glu_kernel_matches_gather() -> Result<()> {
        for act in [Activation::Sigmoid, Activation::QuickGelu] {
            run_quantized_grouped_prefill([GgmlDType::Q4K, GgmlDType::Q4K, GgmlDType::Q6K], act)?;
        }
        Ok(())
    }

    fn grouped_prefill_mixed_types_without_glu_kernel_matches_gather() -> Result<()> {
        run_quantized_grouped_prefill(
            [GgmlDType::Q5K, GgmlDType::Q4_0, GgmlDType::Q8_0],
            Activation::QuickGelu,
        )
    }

    fn quantized_grouped_prefill_lora_f32_matches_gather_pipeline() -> Result<()> {
        run_quantized_grouped_prefill_lora(DType::F32, 0.08)
    }

    fn quantized_grouped_prefill_lora_f16_matches_gather_pipeline() -> Result<()> {
        run_quantized_grouped_prefill_lora(DType::F16, 0.1)
    }

    fn quantized_grouped_prefill_lora_bf16_matches_gather_pipeline() -> Result<()> {
        run_quantized_grouped_prefill_lora(DType::BF16, 0.12)
    }
}

impl FastExpertsWeights {
    fn apply_immediate_isq(self, experts_vb: ShardedVarBuilder) -> Result<Self> {
        let keys = QuantizedExpertKeys::new(&experts_vb.prefix());
        let load = |layer: Arc<dyn QuantMethod>, name: &str, key: String| {
            apply_immediate_isq_with_key(
                layer,
                experts_vb.pp(name),
                Some(key),
                Some(Shard::default()),
            )
        };
        Ok(Self {
            fused_gate_proj: load(self.fused_gate_proj, "gate_proj", keys.gate)?,
            fused_up_proj: load(self.fused_up_proj, "up_proj", keys.up)?,
            fused_down_proj: load(self.fused_down_proj, "down_proj", keys.down)?,
            sharded: self.sharded,
        })
    }

    /// Pre-quantized standard tree (`experts.*` / `switch_mlp.*`).
    pub(super) fn load_prequantized(
        cfg: &MoEExpertsConfig,
        vb: ShardedVarBuilder,
        quantization_config: &Option<QuantizedConfig>,
    ) -> Result<FastExpertsWeights> {
        #[cfg(feature = "cutile")]
        inference_quant::cutile::register_nvfp4_routing(
            vb.device(),
            cfg.num_experts,
            cfg.num_experts_per_tok,
        )?;
        let experts_vb = vb.pp("experts");
        let names = &cfg.expert_proj_names;
        let read_vb =
            if should_stage_prequantized_on_cpu(&experts_vb, names) && !vb.device().is_cpu() {
                vb.set_device(Device::Cpu)
            } else {
                vb
            };
        let PreQuantizedExperts {
            fused_gate_proj,
            fused_up_proj,
            fused_down_proj,
        } = PreQuantizedExperts::new_with_names(
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            cfg.num_experts,
            quantization_config,
            [names.gate, names.up, names.down],
            read_vb,
        )?;
        FastExpertsWeights {
            fused_gate_proj,
            fused_up_proj,
            fused_down_proj,
            sharded: false,
        }
        .apply_immediate_isq(experts_vb)
    }
}

impl FusedExpertsWeights {
    pub(super) fn forward_impl(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Tensor> {
        if forward.lora.is_some() {
            return self.forward_lora(forward, config);
        }
        let is_prefill = forward.shape.phase.is_prefill();
        let (expert_ids, sorted_token_ids) = forward.topk_ids.flatten_all()?.sort_last_dim(true)?;

        let gate_up = moe::moe_gemm(
            forward.xs_flat,
            &self.w.gate_up,
            &None,
            &sorted_token_ids,
            &expert_ids,
            config.num_experts_per_tok,
            is_prefill,
        )?;

        let gate = gate_up
            .narrow(D::Minus1, 0, self.w.w_size_n)?
            .contiguous()?;
        let up = gate_up
            .narrow(D::Minus1, self.w.w_size_n, self.w.w_size_n)?
            .contiguous()?;

        let down_inputs =
            crate::ops::mul_and_act(&gate, &up, config.act)?.reshape(((), self.w.w_size_n))?;

        let ys = moe::moe_gemm(
            &down_inputs,
            &self.w.down,
            &Some(forward.topk_weights.clone()),
            &sorted_token_ids,
            &expert_ids,
            config.num_experts_per_tok,
            is_prefill,
        )?;

        ys.reshape((forward.shape.num_tokens, (), forward.shape.hidden_dim))?
            .sum(D::Minus2)
    }

    fn forward_lora(&self, forward: &MoEForward, config: MoEForwardConfig) -> Result<Tensor> {
        let is_prefill = forward.shape.phase.is_prefill();
        let (expert_ids, sorted_token_ids) = forward.topk_ids.flatten_all()?.sort_last_dim(true)?;
        let top_k = config.num_experts_per_tok;
        let num_tokens = forward.shape.num_tokens;
        let inter = self.w.w_size_n;

        let gate_up = moe::moe_gemm(
            forward.xs_flat,
            &self.w.gate_up,
            &None,
            &sorted_token_ids,
            &expert_ids,
            top_k,
            is_prefill,
        )?;
        let lora = forward.lora.as_ref().expect("LoRA path requires execution");
        let gate_up =
            lora.add_gate_up_delta_combined_owned(forward.xs_flat, gate_up, forward.topk_ids)?;
        let down_inputs = crate::ops::split_mul_and_act(&gate_up, inter, config.act)?;
        let down = moe::moe_gemm(
            &down_inputs.reshape((num_tokens * top_k, inter))?,
            &self.w.down,
            &Some(forward.topk_weights.clone()),
            &sorted_token_ids,
            &expert_ids,
            top_k,
            is_prefill,
        )?
        .reshape((num_tokens, top_k, forward.shape.hidden_dim))?;
        let down = lora.add_delta_owned(
            LoraExpertProjection::Down,
            &down_inputs,
            down,
            forward.topk_ids,
            Some(forward.topk_weights),
            LoraExpertInputMode::RoutedRows,
        )?;
        down.sum(D::Minus2)?.to_dtype(forward.original_dtype)
    }
}

#[cfg(feature = "cutile")]
impl CutileExpertsWeights {
    pub(super) fn forward_impl(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Tensor> {
        if forward.lora.is_some() {
            return self.forward_lora(forward, config);
        }
        use inference_tensor::Storage;

        let dev = forward.xs_flat.device().as_cuda_device()?;
        let num_tokens = forward.shape.num_tokens;
        let topk = config.num_experts_per_tok;
        let num_experts = config.num_experts;
        let inter = self.w.w_size_n;
        let num_valid = num_tokens * topk;

        let cfg = inference_quant::cutile::get_default_config(num_tokens, num_experts);

        let ti_flat = forward.topk_ids.flatten_all()?.contiguous()?;
        let (ti_storage, ti_layout) = ti_flat.storage_and_layout();
        let ti_slice = match &*ti_storage {
            Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => inference_tensor::bail!("topk_ids must be a cuda tensor"),
        };
        assert_eq!(ti_layout.start_offset(), 0, "expected contiguous topk_ids");

        let (sids, eids, ntpp, em) = inference_quant::moe::cuda::moe_align(
            ti_slice,
            num_tokens,
            num_experts,
            topk,
            cfg.bm,
            dev,
        )?;

        let ic1 = inference_quant::cutile::cutile_grouped_gemm(
            forward.xs_flat,
            &self.w.gate_up,
            &sids,
            &eids,
            &ntpp,
            None,
            em,
            num_valid,
            topk,
            false,
            cfg,
            dev,
        )?;

        let ic2 = inference_quant::moe::cuda::act_and_mul(&ic1, inter, gated_act(config.act)?)?;

        let tw_flat = forward
            .topk_weights
            .flatten_all()?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let (tw_storage, tw_layout) = tw_flat.storage_and_layout();
        let tw_slice = match &*tw_storage {
            Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
            _ => inference_tensor::bail!("topk_weights must be a cuda tensor"),
        };
        assert_eq!(
            tw_layout.start_offset(),
            0,
            "expected contiguous topk_weights"
        );

        let ic3 = inference_quant::cutile::cutile_grouped_gemm(
            &ic2,
            &self.w.down,
            &sids,
            &eids,
            &ntpp,
            Some(tw_slice),
            em,
            num_valid,
            1,
            true,
            cfg,
            dev,
        )?;

        inference_quant::moe::cuda::moe_sum_bf16(&ic3, num_tokens, topk, dev)
    }

    fn forward_lora(&self, forward: &MoEForward, config: MoEForwardConfig) -> Result<Tensor> {
        use inference_tensor::Storage;

        let dev = forward.xs_flat.device().as_cuda_device()?;
        let num_tokens = forward.shape.num_tokens;
        let topk = config.num_experts_per_tok;
        let num_experts = config.num_experts;
        let inter = self.w.w_size_n;
        let num_valid = num_tokens * topk;
        let cfg = inference_quant::cutile::get_default_config(num_tokens, num_experts);

        let ti_flat = forward.topk_ids.flatten_all()?.contiguous()?;
        let (ti_storage, ti_layout) = ti_flat.storage_and_layout();
        let ti_slice = match &*ti_storage {
            Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => inference_tensor::bail!("topk_ids must be a cuda tensor"),
        };
        assert_eq!(ti_layout.start_offset(), 0, "expected contiguous topk_ids");
        let (sids, eids, ntpp, em) = inference_quant::moe::cuda::moe_align(
            ti_slice,
            num_tokens,
            num_experts,
            topk,
            cfg.bm,
            dev,
        )?;
        let gate_up = inference_quant::cutile::cutile_grouped_gemm(
            forward.xs_flat,
            &self.w.gate_up,
            &sids,
            &eids,
            &ntpp,
            None,
            em,
            num_valid,
            topk,
            false,
            cfg,
            dev,
        )?;
        let lora = forward.lora.as_ref().expect("LoRA path requires execution");
        let gate_up =
            lora.add_gate_up_delta_combined_owned(forward.xs_flat, gate_up, forward.topk_ids)?;
        let down_inputs = crate::ops::split_mul_and_act(&gate_up, inter, config.act)?;

        let tw_flat = forward
            .topk_weights
            .flatten_all()?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let (tw_storage, tw_layout) = tw_flat.storage_and_layout();
        let tw_slice = match &*tw_storage {
            Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
            _ => inference_tensor::bail!("topk_weights must be a cuda tensor"),
        };
        assert_eq!(
            tw_layout.start_offset(),
            0,
            "expected contiguous topk_weights"
        );
        let down = inference_quant::cutile::cutile_grouped_gemm(
            &down_inputs.reshape((num_valid, inter))?,
            &self.w.down,
            &sids,
            &eids,
            &ntpp,
            Some(tw_slice),
            em,
            num_valid,
            1,
            true,
            cfg,
            dev,
        )?
        .reshape((num_tokens, topk, forward.shape.hidden_dim))?;
        let down = lora.add_delta_owned(
            LoraExpertProjection::Down,
            &down_inputs,
            down,
            forward.topk_ids,
            Some(forward.topk_weights),
            LoraExpertInputMode::RoutedRows,
        )?;
        inference_quant::moe::cuda::moe_sum_bf16(
            &down.reshape((num_valid, forward.shape.hidden_dim))?,
            num_tokens,
            topk,
            dev,
        )?
        .to_dtype(forward.original_dtype)
    }
}

impl FastExpertsWeights {
    // pending ISQ layers swapped for what they resolve to, so the fused and block paths see the quantized weights
    fn resolved(&self) -> Option<Self> {
        let resolved = [
            &self.fused_gate_proj,
            &self.fused_up_proj,
            &self.fused_down_proj,
        ]
        .map(|projection| projection.resolved_layer());
        if resolved.iter().all(Option::is_none) {
            return None;
        }
        let [gate, up, down] = resolved;
        Some(Self {
            fused_gate_proj: gate.unwrap_or_else(|| self.fused_gate_proj.clone()),
            fused_up_proj: up.unwrap_or_else(|| self.fused_up_proj.clone()),
            fused_down_proj: down.unwrap_or_else(|| self.fused_down_proj.clone()),
            sharded: self.sharded,
        })
    }

    // the projections over their blocks as stored and the rotations their inputs take, where any is folded
    fn folded(&self) -> Option<(Self, ExpertRotations)> {
        let projections = [
            &self.fused_gate_proj,
            &self.fused_up_proj,
            &self.fused_down_proj,
        ];
        let folded = projections.map(|p| p.folded());
        if folded.iter().all(Option::is_none) {
            return None;
        }
        let rotations =
            ExpertRotations::new(folded.each_ref().map(|f| f.as_ref().map(|f| f.1.clone())))?;
        let [gate, up, down] = folded.map(|f| f.map(|f| f.0));
        let stored = Self {
            fused_gate_proj: gate.unwrap_or_else(|| self.fused_gate_proj.clone()),
            fused_up_proj: up.unwrap_or_else(|| self.fused_up_proj.clone()),
            fused_down_proj: down.unwrap_or_else(|| self.fused_down_proj.clone()),
            sharded: self.sharded,
        };
        Some((stored, rotations))
    }

    pub(super) fn forward_impl(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Tensor> {
        if let Some(resolved) = self.resolved() {
            return resolved.forward_impl(forward, config);
        }
        if forward.lora.is_some() {
            #[cfg(feature = "cuda")]
            if self.fused_gate_proj.stats_snapshot().is_none() {
                match Self::select_cuda_fast_path(forward) {
                    Some(MoECudaFastPath::Decode) => {
                        if let Some(result) = self
                            .forward_decode_lora(forward, config)
                            .map_err(|err| err.context("moe experts LoRA fast decode"))?
                        {
                            return Ok(result);
                        }
                    }
                    Some(MoECudaFastPath::GroupedPrefill)
                        if self.grouped_lora_preserves_route_order() =>
                    {
                        if let Some(result) = self.forward_grouped(forward, config)? {
                            return Ok(result);
                        }
                    }
                    _ => {}
                }
            }
            return self.forward_gather_lora(forward, config);
        }
        if self.fused_gate_proj.stats_snapshot().is_none()
            && let Some((stored, rotations)) = self.folded()
        {
            let xs_flat = rotations.rotate_input(forward.xs_flat.clone())?;
            let xs = xs_flat.reshape(forward.xs.shape())?;
            let rotated = MoEForward {
                xs: &xs,
                xs_flat: &xs_flat,
                topk_weights: forward.topk_weights,
                topk_ids: forward.topk_ids,
                original_dtype: forward.original_dtype,
                shape: forward.shape,
                lora: None,
                down_rotation: rotations.down.as_deref(),
            };
            return stored.forward_impl(&rotated, config);
        }
        // while collecting, force the gather path; fused kernels never materialize the routed inputs
        #[cfg(feature = "cuda")]
        if self.fused_gate_proj.stats_snapshot().is_none()
            && let Some(result) = self.forward_cuda(forward, config)?
        {
            return Ok(result);
        }
        if self.fused_gate_proj.stats_snapshot().is_none()
            && let Some(result) = self.forward_cpu_blocks(forward, config)?
        {
            return Ok(result);
        }

        self.forward_gather(forward, config)
    }

    #[cfg(feature = "cuda")]
    fn grouped_lora_preserves_route_order(&self) -> bool {
        self.fused_gate_proj
            .kernel_weight()
            .zip(self.fused_up_proj.kernel_weight())
            .is_some_and(|(gate, up)| {
                gate.gguf_type() == up.gguf_type()
                    && inference_quant::supports_mmq(gate.gguf_type())
            })
    }

    #[cfg(feature = "cuda")]
    pub(super) fn select_cuda_fast_path(forward: &MoEForward) -> Option<MoECudaFastPath> {
        if !forward.xs.device().is_cuda() {
            return None;
        }

        if !forward.shape.phase.is_prefill()
            || forward.shape.num_tokens < GROUPED_PREFILL_MIN_TOKENS
        {
            Some(MoECudaFastPath::Decode)
        } else {
            Some(MoECudaFastPath::GroupedPrefill)
        }
    }

    #[cfg(feature = "cuda")]
    pub(super) fn forward_cuda(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Option<Tensor>> {
        if forward.down_rotation.is_none()
            && let Some(fused) = self.forward_exl3(forward, config)?
        {
            return Ok(Some(fused));
        }
        match Self::select_cuda_fast_path(forward) {
            Some(MoECudaFastPath::Decode) => match self
                .forward_decode(forward, config)
                .map_err(|err| err.context("moe experts fast decode"))?
            {
                // The fused decode kernels take Candle's types and SiLU/GELU only; other experts with kernel weights
                // (raw blocks, or Candle's types under another activation) run the expert-indexed matvec
                None if self.has_kernel_experts() => {
                    match self
                        .forward_indexed_mmvq(forward, config)
                        .map_err(|err| err.context("moe experts indexed mmvq decode"))?
                    {
                        Some(decoded) => Ok(Some(decoded)),
                        None => self
                            .forward_grouped(forward, config)
                            .map_err(|err| err.context("moe experts fast grouped decode")),
                    }
                }
                decoded => Ok(decoded),
            },
            Some(MoECudaFastPath::GroupedPrefill) => self
                .forward_grouped(forward, config)
                .map_err(|err| err.context("moe experts fast grouped")),
            None => Ok(None),
        }
    }

    // EXL3 experts at decode sizes: exllamav3's two fused launches for the whole layer
    #[cfg(feature = "cuda")]
    fn forward_exl3(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Option<Tensor>> {
        let (Some(gate), Some(up), Some(down)) = (
            self.fused_gate_proj.exl3_experts(),
            self.fused_up_proj.exl3_experts(),
            self.fused_down_proj.exl3_experts(),
        ) else {
            return Ok(None);
        };
        if !matches!(config.act, Activation::Silu) {
            return Ok(None);
        }
        inference_quant::exl3::Exl3Experts::fused_silu_moe(
            gate,
            up,
            down,
            forward.xs_flat,
            forward.topk_ids,
            forward.topk_weights,
        )?
        .map(|ys| ys.to_dtype(forward.original_dtype))
        .transpose()
    }

    #[cfg(feature = "cuda")]
    fn has_kernel_experts(&self) -> bool {
        [
            &self.fused_gate_proj,
            &self.fused_up_proj,
            &self.fused_down_proj,
        ]
        .iter()
        .all(|projection| projection.kernel_weight().is_some())
    }

    fn uses_flattened_gather(&self, device: &Device) -> bool {
        let projections = [
            &self.fused_gate_proj,
            &self.fused_up_proj,
            &self.fused_down_proj,
        ];
        // dense experts group a batch's rows only in this shape; in the other each row copies its experts' weights
        device.is_cuda()
            || (device.is_cpu() && projections.iter().all(|p| p.name() == "unquant-linear"))
            || projections.iter().any(|p| p.name() == "NVFP4")
    }

    // GGUF experts in host memory run from their blocks; the gather path would dequantize every expert it touches
    fn forward_cpu_blocks(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Option<Tensor>> {
        use inference_quant::cpu_experts::{CpuExpertGate, CpuExperts, supports_resident};
        if !forward.xs.device().is_cpu() {
            return Ok(None);
        }
        let Some(act) = moe_glu(config.act) else {
            return Ok(None);
        };
        let (Some(gate), Some(up), Some(down)) = (
            self.fused_gate_proj.cpu_gguf_blocks(),
            self.fused_up_proj.cpu_gguf_blocks(),
            self.fused_down_proj.cpu_gguf_blocks(),
        ) else {
            return Ok(None);
        };
        let (Some(gate), Some(up), Some(down)) = (
            gate.expert_projection(),
            up.expert_projection(),
            down.expert_projection(),
        ) else {
            return Ok(None);
        };
        // experts with scales keep f32 activations: these kernels round them to int8
        if ![gate, up, down]
            .iter()
            .all(|p| p.scales.is_none() && supports_resident(p.ty, p.cols))
        {
            return Ok(None);
        }
        run_cpu_experts(
            &CpuExperts {
                gate: CpuExpertGate::Glu { gate, act },
                up,
                down,
                down_rotation: forward.down_rotation,
            },
            forward,
            config,
            None,
        )
        .map(Some)
    }

    pub(super) fn forward_gather(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if let Some(out) = self.forward_tracked_grouped(forward, config)? {
            return Ok(out);
        }
        // Routed stats are fed here: only the block knows the token-to-expert pairing.
        let _span = inference_tensor::profile::span("moe.gather", Some(forward.xs.device()));
        let ids = forward.topk_ids;
        self.fused_gate_proj
            .process_routed_stats(forward.xs_flat, ids)?;
        self.fused_up_proj
            .process_routed_stats(forward.xs_flat, ids)?;
        let ys = if self.uses_flattened_gather(forward.xs.device()) {
            let xs =
                forward
                    .xs_flat
                    .reshape((forward.shape.num_tokens, 1, forward.shape.hidden_dim))?;
            let gate = self.fused_gate_proj.gather_forward(&xs, forward.topk_ids)?;
            let up = self.fused_up_proj.gather_forward(&xs, forward.topk_ids)?;
            let down_in = crate::ops::mul_and_act(&gate, &up, config.act)?;
            self.fused_down_proj.process_routed_stats(&down_in, ids)?;
            let down_in = rotated_down(forward, down_in)?;
            self.fused_down_proj
                .gather_forward(&down_in, forward.topk_ids)?
        } else {
            let xs = forward.xs.reshape((
                forward.shape.batch_size,
                forward.shape.seq_len,
                1,
                1,
                forward.shape.hidden_dim,
            ))?;
            let indices = forward.topk_ids.reshape((
                forward.shape.batch_size,
                forward.shape.seq_len,
                config.num_experts_per_tok,
            ))?;
            let gate = self.fused_gate_proj.gather_forward(&xs, &indices)?;
            let up = self.fused_up_proj.gather_forward(&xs, &indices)?;
            // AFQ's rows keep a dim of their own, which another method's do not
            let up = up.reshape(gate.shape())?;
            let down_in = crate::ops::mul_and_act(&gate, &up, config.act)?;
            let inter = down_in.dim(D::Minus1)?;
            self.fused_down_proj.process_routed_stats(
                &down_in.reshape((forward.shape.num_tokens, config.num_experts_per_tok, inter))?,
                ids,
            )?;
            let down_in = rotated_down(forward, down_in)?;
            let xs = self.fused_down_proj.gather_forward(&down_in, &indices)?;
            xs.squeeze(D::Minus2)?.reshape((
                forward.shape.num_tokens,
                config.num_experts_per_tok,
                forward.shape.hidden_dim,
            ))?
        };

        // one kernel reads the 16-bit route outputs and writes the layer's dtype, summing in f32 as below
        if forward.xs.device().is_vulkan()
            && (ys.dtype() == forward.original_dtype || ys.dtype() == DType::F32)
            && matches!(
                forward.original_dtype,
                DType::F32 | DType::BF16 | DType::F16
            )
        {
            let (tokens, k) = (forward.shape.num_tokens, config.num_experts_per_tok);
            return inference_tensor::vulkan::moe_combine(
                &ys.reshape((tokens * k, forward.shape.hidden_dim))?
                    .contiguous()?,
                &forward
                    .topk_weights
                    .to_dtype(DType::F32)?
                    .reshape((tokens, k))?
                    .contiguous()?,
                forward.original_dtype,
            )?
            .reshape(forward.shape.flat());
        }
        ys.to_dtype(DType::F32)?
            .broadcast_mul(&forward.topk_weights.unsqueeze(D::Minus1)?)?
            .sum(D::Minus2)?
            .to_dtype(forward.original_dtype)
    }

    // BF16 experts collecting their down projection's per-expert Hessians, through the grouped GEMMs instead of a
    // pass per expert: the kernels' GLU outputs, back in slot order, feed the statistics
    #[cfg(feature = "cuda")]
    fn forward_tracked_grouped(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Option<Tensor>> {
        let Device::Cuda(dev) = forward.xs.device() else {
            return Ok(None);
        };
        if forward.lora.is_some()
            || self.sharded
            || self.fused_down_proj.stats_snapshot().is_none()
            || forward.shape.num_tokens < CUTLASS_MOE_MIN_TOKENS
            || !inference_quant::moe::cutlass_moe_available(dev)
        {
            return Ok(None);
        }
        let Ok(act) = gated_act(config.act) else {
            return Ok(None);
        };
        let weight = |p: &Arc<dyn QuantMethod>| {
            p.unquant_weight_bias()
                .filter(|(w, bias)| bias.is_none() && w.dtype() == DType::BF16 && w.rank() == 3)
                .map(|(w, _)| w)
        };
        let (Some(gate), Some(up), Some(down)) = (
            weight(&self.fused_gate_proj),
            weight(&self.fused_up_proj),
            weight(&self.fused_down_proj),
        ) else {
            return Ok(None);
        };
        if forward.xs_flat.dtype() != DType::BF16 {
            return Ok(None);
        }
        let _span = inference_tensor::profile::span("moe.grouped", Some(forward.xs.device()));
        let ids = forward.topk_ids;
        self.fused_gate_proj
            .process_routed_stats(forward.xs_flat, ids)?;
        self.fused_up_proj
            .process_routed_stats(forward.xs_flat, ids)?;
        let gate_up = fused_gate_up(&gate, &up)?;
        let (out, down_in) = inference_quant::moe::cutlass_fused_moe_routed(
            forward.xs_flat,
            &gate_up,
            &down,
            &ids.to_dtype(DType::U32)?.contiguous()?,
            forward.topk_weights,
            config.num_experts,
            act,
            dev,
        )?;
        let inter = down_in.dim(D::Minus1)?;
        self.fused_down_proj.process_routed_stats(
            &down_in.reshape((forward.shape.num_tokens, config.num_experts_per_tok, inter))?,
            ids,
        )?;
        Ok(Some(out.to_dtype(forward.original_dtype)?))
    }

    fn forward_gather_lora(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Tensor> {
        let ids = forward.topk_ids;
        let num_tokens = forward.shape.num_tokens;
        let top_k = config.num_experts_per_tok;
        self.fused_gate_proj
            .process_routed_stats(forward.xs_flat, ids)?;
        self.fused_up_proj
            .process_routed_stats(forward.xs_flat, ids)?;

        let (gather_input, gather_ids) = if self.uses_flattened_gather(forward.xs.device()) {
            (
                forward
                    .xs_flat
                    .reshape((num_tokens, 1, forward.shape.hidden_dim))?,
                ids.clone(),
            )
        } else {
            (
                forward.xs.reshape((
                    forward.shape.batch_size,
                    forward.shape.seq_len,
                    1,
                    1,
                    forward.shape.hidden_dim,
                ))?,
                ids.reshape((forward.shape.batch_size, forward.shape.seq_len, top_k))?,
            )
        };
        let gate_base = self
            .fused_gate_proj
            .gather_forward(&gather_input, &gather_ids)?
            .to_dtype(forward.xs_flat.dtype())?;
        let inter = gate_base.dim(D::Minus1)?;
        let gate_base = gate_base.reshape((num_tokens, top_k, inter))?;
        let up_base = self
            .fused_up_proj
            .gather_forward(&gather_input, &gather_ids)?
            .to_dtype(forward.xs_flat.dtype())?
            .reshape((num_tokens, top_k, inter))?;
        let lora = forward.lora.as_ref().expect("LoRA path requires execution");
        let gate_up_base = Tensor::cat(&[&gate_base, &up_base], D::Minus1)?;
        let (gate, up) = lora.add_gate_up_delta_owned(forward.xs_flat, gate_up_base, ids)?;
        let down_input = crate::ops::mul_and_act(&gate, &up, config.act)?;
        self.fused_down_proj
            .process_routed_stats(&down_input, ids)?;
        let down_base = if self.uses_flattened_gather(forward.xs.device()) {
            self.fused_down_proj.gather_forward(&down_input, ids)?
        } else {
            self.fused_down_proj.gather_forward(
                &down_input.reshape((
                    forward.shape.batch_size,
                    forward.shape.seq_len,
                    top_k,
                    inter,
                ))?,
                &gather_ids,
            )?
        }
        .to_dtype(down_input.dtype())?
        .reshape((num_tokens, top_k, forward.shape.hidden_dim))?;
        let down = lora.add_delta_owned(
            LoraExpertProjection::Down,
            &down_input,
            down_base,
            ids,
            None,
            LoraExpertInputMode::RoutedRows,
        )?;
        down.to_dtype(DType::F32)?
            .broadcast_mul(&forward.topk_weights.unsqueeze(D::Minus1)?)?
            .sum(D::Minus2)?
            .to_dtype(forward.original_dtype)
    }

    #[cfg(feature = "cuda")]
    fn forward_decode_lora(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Option<Tensor>> {
        let Some(gate_qt) = self.fused_gate_proj.get_qtensor() else {
            return Ok(None);
        };
        let Some(up_qt) = self.fused_up_proj.get_qtensor() else {
            return Ok(None);
        };
        let Some(down_qt) = self.fused_down_proj.get_qtensor() else {
            return Ok(None);
        };
        let dev = forward.xs_flat.device().as_cuda_device()?;
        let topk_ids_flat = forward.topk_ids.flatten_all()?.contiguous()?;
        let (ids_storage, ids_layout) = topk_ids_flat.storage_and_layout();
        let inference_tensor::Storage::Cuda(ids_cuda) = &*ids_storage else {
            return Ok(None);
        };
        if ids_layout.start_offset() != 0 {
            return Ok(None);
        }
        let ids = ids_cuda.as_cuda_slice::<u32>()?;
        let weights = inference_quant::IndexedMoeLoraWeights::new(&gate_qt, &up_qt, &down_qt);
        let routing = inference_quant::IndexedMoeRouting::new(
            ids,
            forward.shape.num_tokens,
            config.num_experts_per_tok,
            config.num_experts,
            dev,
        );
        let Some(decode) = inference_quant::IndexedMoeLoraDecode::new(weights, routing)? else {
            return Ok(None);
        };
        let Some(gate_up) = decode.gate_up(forward.xs_flat)? else {
            return Ok(None);
        };

        let lora = forward.lora.as_ref().expect("LoRA path requires execution");
        let gate_up =
            lora.add_gate_up_delta_combined_owned(forward.xs_flat, gate_up, forward.topk_ids)?;
        let intermediate = gate_up.dim(D::Minus1)? / 2;
        let down_input = crate::ops::split_mul_and_act(&gate_up, intermediate, config.act)?;
        let down_input_flat = down_input.reshape((
            forward.shape.num_tokens * config.num_experts_per_tok,
            intermediate,
        ))?;
        let Some(down_base) = decode.down(&down_input_flat)? else {
            inference_tensor::bail!("indexed MoE LoRA down projection rejected a supported dtype");
        };
        let down = lora.add_delta_owned(
            LoraExpertProjection::Down,
            &down_input,
            down_base,
            forward.topk_ids,
            None,
            LoraExpertInputMode::RoutedRows,
        )?;

        let down = down.reshape((
            forward.shape.num_tokens * config.num_experts_per_tok,
            forward.shape.hidden_dim,
        ))?;
        let output = inference_quant::moe_weighted_reduce_flat_same_dtype(
            &down,
            forward.topk_weights,
            forward.shape.num_tokens,
            config.num_experts_per_tok,
            dev,
        )?;
        Ok(Some(output.to_dtype(forward.original_dtype)?))
    }

    /// Fused MoE decode path for CUDA. Returns Ok(Some) on success, Ok(None) to fall back.
    #[cfg(feature = "cuda")]
    pub(super) fn forward_decode(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Option<Tensor>> {
        use inference_tensor::cuda::cudarc::driver::DevicePtr;

        let dev = forward.xs_flat.device().as_cuda_device()?;

        // Get QTensors - bail to fallback if not quantized
        let gate_qt = match self.fused_gate_proj.get_qtensor() {
            Some(qt) => qt,
            None => return Ok(None),
        };
        let up_qt = match self.fused_up_proj.get_qtensor() {
            Some(qt) => qt,
            None => return Ok(None),
        };
        let down_qt = match self.fused_down_proj.get_qtensor() {
            Some(qt) => qt,
            None => return Ok(None),
        };

        // the kernel goes from the GLU to down with nothing between
        if gate_qt.dtype() != up_qt.dtype() || forward.down_rotation.is_some() {
            return Ok(None);
        }

        // Get topk_ids as contiguous u32 CudaSlice
        let topk_ids_flat = forward.topk_ids.flatten_all()?.contiguous()?;
        let (ti_storage, ti_layout) = topk_ids_flat.storage_and_layout();
        let ti_cuda = match &*ti_storage {
            inference_tensor::Storage::Cuda(c) => c,
            _ => return Ok(None),
        };
        let ti_u32_slice = ti_cuda.as_cuda_slice::<u32>()?;
        assert!(ti_layout.start_offset() == 0, "expected contiguous tensor");

        // Get topk_weights as contiguous f32 CudaSlice
        let tw_f32 = forward
            .topk_weights
            .flatten_all()?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let (tw_storage, tw_layout) = tw_f32.storage_and_layout();
        let tw_cuda = match &*tw_storage {
            inference_tensor::Storage::Cuda(c) => c,
            _ => return Ok(None),
        };
        let tw_slice = tw_cuda.as_cuda_slice::<f32>()?;
        let tw_ptr = tw_slice
            .slice(tw_layout.start_offset()..)
            .device_ptr(tw_slice.stream())
            .0 as *const f32;

        // Map activation to CUDA kernel act_type
        let act_type = match config.act {
            Activation::GeluPytorchTanh => inference_quant::ACT_GELU_PYTORCH_TANH,
            Activation::Silu | Activation::Swish => inference_quant::ACT_SILU,
            _ => return Ok(None),
        };

        // SAFETY: tw_ptr is a valid device pointer obtained from the topk_weights tensor above.
        let result = unsafe {
            inference_quant::indexed_moe_fused_decode(
                &gate_qt,
                &up_qt,
                &down_qt,
                forward.xs_flat,
                ti_u32_slice,
                tw_ptr,
                forward.shape.num_tokens,
                config.num_experts_per_tok,
                act_type,
                dev,
            )?
        };

        Ok(Some(result.to_dtype(forward.original_dtype)?))
    }

    /// Expert-indexed matvec decode over raw experts. Returns Ok(None) to fall back to grouped mmq.
    #[cfg(feature = "cuda")]
    fn forward_indexed_mmvq(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Option<Tensor>> {
        let (Some(gate), Some(up), Some(down)) = (
            self.fused_gate_proj.kernel_weight(),
            self.fused_up_proj.kernel_weight(),
            self.fused_down_proj.kernel_weight(),
        ) else {
            return Ok(None);
        };
        indexed_mmvq_scaled([gate, up, down], forward, config, self.expert_scales())
    }

    #[cfg(feature = "cuda")]
    fn expert_scales(&self) -> inference_quant::ExpertScales<'_> {
        inference_quant::ExpertScales {
            gate: self.fused_gate_proj.expert_scales(),
            up: self.fused_up_proj.expert_scales(),
            down: self.fused_down_proj.expert_scales(),
            down_rotation: None,
        }
    }

    /// Grouped MoE forward for CUDA prefill. Returns Ok(Some) on success, Ok(None) to fall back.
    #[cfg(feature = "cuda")]
    pub(super) fn forward_grouped(
        &self,
        forward: &MoEForward,
        config: MoEForwardConfig,
    ) -> Result<Option<Tensor>> {
        let (Some(gate), Some(up), Some(down)) = (
            self.fused_gate_proj.kernel_weight(),
            self.fused_up_proj.kernel_weight(),
            self.fused_down_proj.kernel_weight(),
        ) else {
            return Ok(None);
        };
        grouped_routes_with(
            [gate, up, down],
            forward,
            config,
            false,
            self.expert_scales(),
        )
    }
}

// the hidden rows as a folded down reads them
fn rotated_down(forward: &MoEForward, hidden: Tensor) -> Result<Tensor> {
    match forward.down_rotation {
        Some(rotation) => rotation.rotate(&hidden),
        None => Ok(hidden),
    }
}

// the gate's and up's rows each times their route's expert's scales, then the activation over both
#[cfg(feature = "cuda")]
fn scaled_act(
    gate: &Tensor,
    up: &Tensor,
    [gate_scales, up_scales]: [&Tensor; 2],
    topk_ids: &Tensor,
    act: Activation,
) -> Result<Tensor> {
    let ids = topk_ids.flatten_all()?;
    let scale = |rows: &Tensor, scales: &Tensor| -> Result<Tensor> {
        let per_route = scales.index_select(&ids, 0)?;
        let rows = rows.reshape((ids.dim(0)?, ()))?;
        rows.broadcast_mul(
            &per_route
                .to_dtype(rows.dtype())?
                .reshape((ids.dim(0)?, ()))?,
        )
    };
    let shape = gate.shape().clone();
    crate::ops::mul_and_act(
        &scale(gate, gate_scales)?.reshape(&shape)?,
        &scale(up, up_scales)?.reshape(&shape)?,
        act,
    )
}

#[cfg(feature = "cuda")]
thread_local! {
    // the last stack's gate and up as the grouped kernels take them, by the two tensors' ids: a streamed layer's every
    // call after its first reuses it, and the next layer's replaces it
    static FUSED_GATE_UP: std::cell::RefCell<Option<(inference_tensor::TensorId, inference_tensor::TensorId, Tensor)>> =
        const { std::cell::RefCell::new(None) };
}

// `[gate; up]` along the intermediate dim (the grouped kernels' `[E, 2I, H]`), made once a stack
#[cfg(feature = "cuda")]
fn fused_gate_up(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    let key = (gate.id(), up.id());
    let found = FUSED_GATE_UP.with_borrow(|cached| {
        cached
            .as_ref()
            .filter(|(g, u, _)| (*g, *u) == key)
            .map(|(.., fused)| fused.clone())
    });
    if let Some(fused) = found {
        return Ok(fused);
    }
    FUSED_GATE_UP.with_borrow_mut(|cached| *cached = None);
    let fused = Tensor::cat(&[gate, up], 1)?;
    FUSED_GATE_UP.with_borrow_mut(|cached| *cached = Some((key.0, key.1, fused.clone())));
    Ok(fused)
}

/// The expert-indexed matvec over `[gate, up, down]` kernel weights, for decode-sized batches.
#[cfg(all(feature = "cuda", test))]
pub(super) fn indexed_mmvq_with(
    weights: [&dyn inference_quant::KernelWeight; 3],
    forward: &MoEForward,
    config: MoEForwardConfig,
) -> Result<Option<Tensor>> {
    indexed_mmvq_scaled(
        weights,
        forward,
        config,
        inference_quant::ExpertScales::default(),
    )
}

#[cfg(feature = "cuda")]
pub(super) fn indexed_mmvq_scaled(
    [gate, up, down]: [&dyn inference_quant::KernelWeight; 3],
    forward: &MoEForward,
    config: MoEForwardConfig,
    scales: inference_quant::ExpertScales<'_>,
) -> Result<Option<Tensor>> {
    {
        if forward.lora.is_some()
            || !inference_quant::supports_indexed_moe_mmvq(gate, up, down)
            || forward.shape.num_tokens
                > inference_quant::indexed_moe_mmvq_max_tokens(&[gate, up, down])
        {
            return Ok(None);
        }
        let one_type = gate.gguf_type() == up.gguf_type();
        let scales = inference_quant::ExpertScales {
            down_rotation: forward.down_rotation,
            ..scales
        };
        let routed = match moe_glu(config.act).filter(|_| one_type) {
            Some(glu) => inference_quant::indexed_moe_mmvq(
                gate,
                up,
                down,
                forward.xs_flat,
                forward.topk_ids,
                config.num_experts_per_tok,
                glu,
                scales,
            )?,
            // an activation the matvec does not fuse, or a gate and up of two types, runs between the launches
            None => inference_quant::indexed_moe_mmvq_gated(
                gate,
                up,
                down,
                forward.xs_flat,
                forward.topk_ids,
                config.num_experts_per_tok,
                &|g, u| crate::ops::mul_and_act(g, u, config.act),
                scales,
            )?,
        };
        let out = weighted_reduce_f32(forward, &routed, config.num_experts_per_tok, None)?;
        Ok(Some(out.to_dtype(forward.original_dtype)?))
    }
}

/// The grouped mmq over `[gate, up, down]` kernel weights, for prefill-sized batches.
#[cfg(all(feature = "cuda", test))]
pub(super) fn grouped_with(
    weights: [&dyn inference_quant::KernelWeight; 3],
    forward: &MoEForward,
    config: MoEForwardConfig,
) -> Result<Option<Tensor>> {
    grouped_routes_with(
        weights,
        forward,
        config,
        false,
        inference_quant::ExpertScales::default(),
    )
}

/// The routes sorted by expert for grouped mmq, built on the GPU: each expert's bounds in the sorted order, and each
/// sorted route's assignment and token ids.
#[cfg(feature = "cuda")]
pub(super) struct GroupedDispatch<'a> {
    pub(super) dev: &'a inference_tensor::CudaDevice,
    pub(super) expert_bounds: inference_tensor::cuda_backend::cudarc::driver::CudaSlice<u32>,
    pub(super) sorted_token_ids: inference_tensor::cuda_backend::cudarc::driver::CudaSlice<u32>,
    pub(super) sorted_source_ids: inference_tensor::cuda_backend::cudarc::driver::CudaSlice<u32>,
}

/// [`GroupedDispatch`] for `forward`'s routes; `parked` sorts routes to expert `config.num_experts` past the rest.
#[cfg(feature = "cuda")]
pub(super) fn grouped_dispatch<'a>(
    forward: &MoEForward<'a>,
    config: MoEForwardConfig,
    parked: bool,
) -> Result<Option<GroupedDispatch<'a>>> {
    let topk = config.num_experts_per_tok;
    let dev = forward.xs_flat.device().as_cuda_device()?;
    let topk_ids_flat = forward.topk_ids.flatten_all()?.contiguous()?;
    let (ti_storage, ti_layout) = topk_ids_flat.storage_and_layout();
    let inference_tensor::Storage::Cuda(ti_cuda) = &*ti_storage else {
        return Ok(None);
    };
    assert!(ti_layout.start_offset() == 0, "expected contiguous tensor");
    let (expert_bounds, sorted_token_ids, sorted_source_ids) = inference_quant::moe_dispatch_build(
        ti_cuda.as_cuda_slice::<u32>()?,
        forward.shape.num_tokens * topk,
        config.num_experts + usize::from(parked),
        topk,
        dev,
    )?;
    Ok(Some(GroupedDispatch {
        dev,
        expert_bounds,
        sorted_token_ids,
        sorted_source_ids,
    }))
}

/// The grouped mmq over `[gate, up, down]`; with `parked`, a route to expert `config.num_experts` sorts past the experts
/// the kernels run and is never computed (its routing weight must be 0, which the weighted reduce skips). `None` too
/// where `scales` cannot apply: beside LoRA deltas, which read the unscaled rows, or on only one of gate and up.
#[cfg(feature = "cuda")]
pub(super) fn grouped_routes_with(
    [gate_qt, up_qt, down_qt]: [&dyn inference_quant::KernelWeight; 3],
    forward: &MoEForward,
    config: MoEForwardConfig,
    parked: bool,
    scales: inference_quant::ExpertScales<'_>,
) -> Result<Option<Tensor>> {
    {
        let scaled = scales.gate.is_some() || scales.up.is_some() || scales.down.is_some();
        if scales.gate.is_some() != scales.up.is_some() || (scaled && forward.lora.is_some()) {
            return Ok(None);
        }
        let gate_up_scales = scales.gate.zip(scales.up).map(|(gate, up)| [gate, up]);
        let topk = config.num_experts_per_tok;
        let num_experts = config.num_experts;
        let total_assignments = forward.shape.num_tokens * topk;

        // a weight grouped mmq cannot read runs the gather path
        if ![gate_qt, up_qt, down_qt]
            .into_iter()
            .all(inference_quant::supports_mmq_weight)
        {
            return Ok(None);
        }
        let Some(GroupedDispatch {
            dev,
            expert_bounds,
            sorted_token_ids,
            sorted_source_ids,
        }) = grouped_dispatch(forward, config, parked)?
        else {
            return Ok(None);
        };

        let packed = gate_qt.gguf_type() == up_qt.gguf_type();
        if forward.lora.is_some() && !packed {
            return Ok(None);
        }

        let gate_up = if packed {
            GroupedGateUp::Packed(inference_quant::grouped_moe_mmq_pair_packed(
                gate_qt,
                up_qt,
                forward.xs_flat,
                &sorted_source_ids,
                &sorted_token_ids,
                &expert_bounds,
                total_assignments,
                topk,
                num_experts,
                dev,
            )?)
        } else {
            let project = |qt: &dyn inference_quant::KernelWeight| {
                inference_quant::grouped_moe_mmq(
                    qt,
                    forward.xs_flat,
                    &sorted_source_ids,
                    &sorted_token_ids,
                    &expert_bounds,
                    total_assignments,
                    forward.shape.num_tokens,
                    num_experts,
                    dev,
                )
            };
            GroupedGateUp::Pair {
                gate: project(gate_qt)?,
                up: project(up_qt)?,
            }
        };

        let lora_activated = if let Some(lora) = forward.lora.as_ref() {
            let GroupedGateUp::Packed(gate_up) = &gate_up else {
                return Ok(None);
            };
            let gate_up = lora.add_gate_up_delta_combined_owned(
                forward.xs_flat,
                gate_up.to_dtype(forward.original_dtype)?,
                forward.topk_ids,
            )?;
            let intermediate = gate_up.dim(D::Minus1)? / 2;
            Some(crate::ops::split_mul_and_act(
                &gate_up,
                intermediate,
                config.act,
            )?)
        } else {
            None
        };

        let glu_activation = moe_glu(config.act);
        let row_experts = gate_up_scales
            .map(|_| forward.topk_ids.flatten_all())
            .transpose()?;
        let glu_scales =
            gate_up_scales
                .zip(row_experts.as_ref())
                .map(
                    |([gate, up], row_experts)| inference_quant::GluExpertScales {
                        row_experts,
                        gate,
                        up,
                    },
                );

        // a folded down reads the hidden rows rotated, which the fused GLU quantize would skip
        let glu_activation = glu_activation.filter(|_| forward.down_rotation.is_none());
        let down = if let (Some(glu_activation), None) = (glu_activation, &lora_activated) {
            let down_assignments = match &gate_up {
                GroupedGateUp::Packed(gate_up) => inference_quant::grouped_moe_mmq_from_glu_packed(
                    down_qt,
                    gate_up,
                    &sorted_token_ids,
                    &sorted_token_ids,
                    &expert_bounds,
                    total_assignments,
                    forward.shape.num_tokens,
                    num_experts,
                    glu_activation,
                    glu_scales,
                    dev,
                )?,
                GroupedGateUp::Pair { gate, up } => inference_quant::grouped_moe_mmq_from_glu_pair(
                    down_qt,
                    gate,
                    up,
                    &sorted_token_ids,
                    &sorted_token_ids,
                    &expert_bounds,
                    total_assignments,
                    forward.shape.num_tokens,
                    num_experts,
                    glu_activation,
                    glu_scales,
                    dev,
                )?,
            };
            weighted_reduce_f32(forward, &down_assignments, topk, scales.down)?
        } else {
            // LoRA's down delta, a folded down and activations with no fused GLU kernel take the activated rows explicitly
            let activated = match lora_activated {
                Some(activated) => activated,
                None => match (&gate_up, gate_up_scales) {
                    (GroupedGateUp::Packed(gate_up), Some(scales)) => {
                        let inter = gate_up.dim(D::Minus1)? / 2;
                        scaled_act(
                            &gate_up.narrow(D::Minus1, 0, inter)?,
                            &gate_up.narrow(D::Minus1, inter, inter)?,
                            scales,
                            forward.topk_ids,
                            config.act,
                        )?
                    }
                    (GroupedGateUp::Pair { gate, up }, Some(scales)) => {
                        scaled_act(gate, up, scales, forward.topk_ids, config.act)?
                    }
                    (GroupedGateUp::Packed(gate_up), None) => crate::ops::split_mul_and_act(
                        gate_up,
                        gate_up.dim(D::Minus1)? / 2,
                        config.act,
                    )?,
                    (GroupedGateUp::Pair { gate, up }, None) => {
                        crate::ops::mul_and_act(gate, up, config.act)?
                    }
                },
            };
            let intermediate = activated.dim(D::Minus1)?;
            let activated_flat = rotated_down(
                forward,
                activated.reshape((total_assignments, intermediate))?,
            )?;
            let down_assignments = inference_quant::grouped_moe_mmq(
                down_qt,
                &activated_flat,
                &sorted_token_ids,
                &sorted_token_ids,
                &expert_bounds,
                total_assignments,
                forward.shape.num_tokens,
                num_experts,
                dev,
            )?
            .to_dtype(activated.dtype())?
            .reshape((forward.shape.num_tokens, topk, forward.shape.hidden_dim))?;
            let down = match forward.lora.as_ref() {
                Some(lora) => lora.add_delta_owned(
                    LoraExpertProjection::Down,
                    &activated,
                    down_assignments,
                    forward.topk_ids,
                    None,
                    LoraExpertInputMode::RoutedRows,
                )?,
                None => down_assignments,
            };
            if scales.down.is_some() {
                let rows = down
                    .reshape((total_assignments, forward.shape.hidden_dim))?
                    .to_dtype(DType::F32)?;
                return weighted_reduce_f32(forward, &rows, topk, scales.down)?
                    .to_dtype(forward.original_dtype)
                    .map(Some);
            }
            inference_quant::moe_weighted_reduce_flat_same_dtype(
                &down.reshape((total_assignments, forward.shape.hidden_dim))?,
                forward.topk_weights,
                forward.shape.num_tokens,
                topk,
                dev,
            )?
        };

        if down.dtype() == forward.original_dtype {
            Ok(Some(down))
        } else {
            Ok(Some(down.to_dtype(forward.original_dtype)?))
        }
    }
}

// the GLU the expert matvec and the grouped GLU quantize fuse: `glu_activation`'s, and the softcapped SwiGLU (its
// caps small constants, exact in f32)
#[allow(clippy::cast_possible_truncation)]
pub(super) fn moe_glu(act: Activation) -> Option<inference_quant::MoeGlu> {
    match act {
        Activation::SoftcapSilu(gate, up) => Some(inference_quant::MoeGlu::SoftcapSilu {
            gate_cap: gate as f32,
            up_cap: up as f32,
        }),
        Activation::ClampedSilu(gate, up) => Some(inference_quant::MoeGlu::ClampedSilu {
            gate_cap: gate as f32,
            up_cap: up as f32,
        }),
        act => glu_activation(act).map(inference_quant::MoeGlu::Act),
    }
}

pub(super) fn glu_activation(act: Activation) -> Option<inference_quant::GluActivationType> {
    match act {
        Activation::Silu | Activation::Swish => Some(inference_quant::GluActivationType::Silu),
        Activation::NewGelu | Activation::GeluPytorchTanh => {
            Some(inference_quant::GluActivationType::Gelu)
        }
        Activation::Gelu => Some(inference_quant::GluActivationType::GeluErf),
        Activation::Relu => Some(inference_quant::GluActivationType::Relu),
        _ => None,
    }
}

// Sums each token's routed rows (F32, `[tokens * topk, hidden]`) by its router weights, in BF16 for a BF16 model; with
// `scales` (as `ExpertScales`' down), each row times its expert's first
#[cfg(feature = "cuda")]
pub(super) fn weighted_reduce_f32(
    forward: &MoEForward,
    routed: &Tensor,
    topk: usize,
    scales: Option<&Tensor>,
) -> Result<Tensor> {
    use inference_tensor::cuda::cudarc::driver::DevicePtr;
    let dev = forward.xs_flat.device().as_cuda_device()?;
    let tw_f32 = forward
        .topk_weights
        .flatten_all()?
        .to_dtype(DType::F32)?
        .contiguous()?;
    let (tw_storage, tw_layout) = tw_f32.storage_and_layout();
    let inference_tensor::Storage::Cuda(tw_cuda) = &*tw_storage else {
        inference_tensor::bail!("moe router weights must live on CUDA");
    };
    let tw_slice = tw_cuda.as_cuda_slice::<f32>()?;
    let tw_view = tw_slice.slice(tw_layout.start_offset()..);
    let (tw_ptr, _tw_guard) = tw_view.device_ptr(tw_slice.stream());
    let tw_ptr = tw_ptr as *const f32;
    let tokens = forward.shape.num_tokens;
    let scales = scales.map(|scales| inference_quant::RouteScales {
        experts: forward.topk_ids,
        scales,
    });
    // SAFETY: tw_ptr covers tokens * topk router weights, kept alive by tw_f32 for the launch
    unsafe {
        if forward.original_dtype == DType::BF16 {
            inference_quant::moe_weighted_reduce_flat_bf16(
                routed, tw_ptr, tokens, topk, scales, dev,
            )
        } else {
            inference_quant::moe_weighted_reduce_flat(routed, tw_ptr, tokens, topk, scales, dev)
        }
    }
}

#[cfg(test)]
mod immediate_isq_tests {
    use super::*;
    use inference_tensor::Device;
    use regex::Regex;
    use std::collections::HashMap;

    struct ClearImmediateIsq;

    impl Drop for ClearImmediateIsq {
        fn drop(&mut self) {
            inference_quant::clear_immediate_isq();
        }
    }

    fn dummy() -> Result<Arc<dyn QuantMethod>> {
        Ok(Arc::new(DummyLayer::new(QuantMethodConfig::Dummy)?))
    }

    fn experts_vb() -> ShardedVarBuilder {
        inference_quant::ShardedSafeTensors::wrap(HashMap::new(), DType::F32, Device::Cpu)
            .pp("model.layers.0.mlp.experts")
    }

    #[test]
    fn partial_prequantized_selection_keeps_original_load_device() {
        inference_quant::set_immediate_isq(
            Some(inference_quant::IsqType::Q8_0),
            vec![
                Regex::new(r"^model\.layers\.0\.mlp\.experts\.gate_proj\.weight$")
                    .expect("valid regex"),
            ],
            inference_quant::IsqCaptureMode::CaptureMatches,
        );
        let _clear = ClearImmediateIsq;

        assert!(!should_stage_prequantized_on_cpu(
            &experts_vb(),
            &crate::moe::ExpertProjNames::DEFAULT
        ));
    }

    #[test]
    fn prequantized_experts_register_canonical_immediate_isq_keys() -> Result<()> {
        let experts_vb = experts_vb();
        let tracker = experts_vb.tracker().clone();
        inference_quant::set_immediate_isq(
            Some(inference_quant::IsqType::Q8_0),
            vec![
                Regex::new(
                    r"^model\.layers\.0\.mlp\.experts\.(gate_proj|up_proj|down_proj)\.weight$",
                )
                .expect("valid regex"),
            ],
            inference_quant::IsqCaptureMode::CaptureMatches,
        );
        let _clear = ClearImmediateIsq;
        assert!(should_stage_prequantized_on_cpu(
            &experts_vb,
            &crate::moe::ExpertProjNames::DEFAULT
        ));

        FastExpertsWeights {
            fused_gate_proj: dummy()?,
            fused_up_proj: dummy()?,
            fused_down_proj: dummy()?,
            sharded: false,
        }
        .apply_immediate_isq(experts_vb)?;

        let modules = tracker.get().clone();
        assert_eq!(modules.len(), 3);
        assert_eq!(
            modules
                .iter()
                .map(|module| module.key.as_str())
                .collect::<Vec<_>>(),
            [
                "model.layers.0.mlp.experts.gate_proj",
                "model.layers.0.mlp.experts.up_proj",
                "model.layers.0.mlp.experts.down_proj",
            ]
        );
        for module in modules {
            module.ct.resolve()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod nvfp4_tests {
    use super::*;
    use crate::layers::Activation;
    use crate::moe::experts::forward::MoEForwardShape;
    use inference_quant::{Nvfp4ActivationMode, Nvfp4Layer, Nvfp4LayerParts};

    const FEATURES: usize = 16;
    const EXPERTS: usize = 2;
    const TOKENS: usize = 2;
    const TOPK: usize = 2;

    fn projection(values: [f32; EXPERTS], quantized: bool) -> Result<Arc<dyn QuantMethod>> {
        let device = &Device::Cpu;
        let globals = Tensor::from_vec(
            values
                .into_iter()
                .flat_map(|value| std::iter::repeat_n(value, FEATURES))
                .collect::<Vec<_>>(),
            (EXPERTS, FEATURES),
            device,
        )?;
        if quantized {
            Ok(Arc::new(Nvfp4Layer::from_parts(Nvfp4LayerParts {
                weight: Tensor::full(0x22u8, (EXPERTS, FEATURES, FEATURES / 2), device)?,
                scales: Tensor::ones((EXPERTS, FEATURES, 1), DType::F8E4M3, device)?,
                global_scales: globals,
                input_scale: None,
                activation: Nvfp4ActivationMode::None,
                bias: None,
                dtype: DType::F32,
            })?))
        } else {
            Ok(Arc::new(UnquantLinear::new(
                QuantMethodConfig::Unquantized(Linear::new(
                    globals
                        .unsqueeze(2)?
                        .broadcast_as((EXPERTS, FEATURES, FEATURES))?
                        .contiguous()?,
                    None,
                )),
            )?))
        }
    }

    #[test]
    fn cpu_gather_combines_nvfp4_and_unquantized_projections() -> Result<()> {
        let device = &Device::Cpu;
        let mut input = vec![0f32; TOKENS * FEATURES];
        input[0] = 1.0;
        input[FEATURES] = 2.0;
        let xs = Tensor::from_vec(input, (1, TOKENS, FEATURES), device)?;
        let xs_flat = xs.reshape((TOKENS, FEATURES))?;
        let ids = Tensor::new(&[[0u32, 1], [1, 0]], device)?;
        let weights = Tensor::new(&[[0.25f32, 0.75], [0.75, 0.25]], device)?;
        let forward = MoEForward {
            xs: &xs,
            xs_flat: &xs_flat,
            topk_weights: &weights,
            topk_ids: &ids,
            original_dtype: DType::F32,
            shape: MoEForwardShape::new(1, TOKENS, FEATURES),
            lora: None,
            down_rotation: None,
        };
        let config = MoEForwardConfig {
            num_experts: EXPERTS,
            num_experts_per_tok: TOPK,
            act: Activation::Relu,
        };
        for quantized_projection in 0..3 {
            let experts = FastExpertsWeights {
                fused_gate_proj: projection([1.0, 2.0], quantized_projection == 0)?,
                fused_up_proj: projection([3.0, 4.0], quantized_projection == 1)?,
                fused_down_proj: projection([1.0, 2.0], quantized_projection == 2)?,
                sharded: false,
            };
            let output = experts.forward_gather(&forward, config)?.to_vec2::<f32>()?;
            assert_eq!(output, vec![vec![204.0; FEATURES], vec![816.0; FEATURES]]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod cpu_block_tests {
    use super::*;
    use crate::moe::experts::forward::MoEForwardShape;
    use inference_quant::GgufMatMul;
    use inference_tensor::quantized::{GgmlDType, QTensor};

    const EXPERTS: usize = 4;
    const HIDDEN: usize = 256;
    const INTER: usize = 256;
    const TOKENS: usize = 3;
    const TOPK: usize = 2;

    // fixed values, so the activations' Q8_K rounding is the same on every run
    fn patterned(dims: &[usize], salt: usize, scale: f32) -> Result<Tensor> {
        let len = dims.iter().product::<usize>();
        let values = (0..len)
            .map(|i| {
                let step = u16::try_from((i * 37 + salt * 17) % 257).expect("below 257");
                (f32::from(step) / 128.0 - 1.0) * scale
            })
            .collect::<Vec<_>>();
        Tensor::from_vec(values, dims, &Device::Cpu)
    }

    fn projection(
        rows: usize,
        cols: usize,
        ty: GgmlDType,
        salt: usize,
    ) -> Result<Arc<dyn QuantMethod>> {
        let dense = patterned(&[EXPERTS, rows, cols], salt, 0.1)?;
        let qtensor = QTensor::quantize(&dense, ty)?;
        Ok(Arc::new(GgufMatMul::new(QuantMethodConfig::Gguf {
            q_weight: Arc::new(qtensor),
            b: None,
        })?))
    }

    fn mxfp4(rows: usize, cols: usize, salt: usize) -> Result<Arc<dyn QuantMethod>> {
        let dense = patterned(&[EXPERTS, rows, cols], salt, 0.1)?;
        let ty = inference_quant::GgufType::Mxfp4;
        let bytes = inference_quant::requantize::quantize_matrix(
            ty,
            cols,
            &dense.flatten_all()?.to_vec1::<f32>()?,
            None,
            EXPERTS * rows,
            inference_quant::requantize::Quantizer::default(),
        )?;
        inference_quant::gguf_linear(ty, &[EXPERTS, rows, cols], bytes, &Device::Cpu, false)
    }

    #[test]
    fn block_forward_matches_gather_routing() -> Result<()> {
        blocks_match_gather(&FastExpertsWeights {
            fused_gate_proj: projection(INTER, HIDDEN, GgmlDType::Q4K, 1)?,
            fused_up_proj: projection(INTER, HIDDEN, GgmlDType::Q4K, 2)?,
            fused_down_proj: projection(HIDDEN, INTER, GgmlDType::Q6K, 3)?,
            sharded: false,
        })
    }

    // the mix of MXFP4_MOE files; one type off the block kernels takes the whole layer off them
    #[test]
    fn mxfp4_experts_with_a_k_quant_down_run_from_their_blocks() -> Result<()> {
        blocks_match_gather(&FastExpertsWeights {
            fused_gate_proj: mxfp4(INTER, HIDDEN, 1)?,
            fused_up_proj: mxfp4(INTER, HIDDEN, 2)?,
            fused_down_proj: projection(HIDDEN, INTER, GgmlDType::Q5K, 3)?,
            sharded: false,
        })
    }

    fn blocks_match_gather(experts: &FastExpertsWeights) -> Result<()> {
        let xs = patterned(&[1, TOKENS, HIDDEN], 4, 1.0)?;
        let xs_flat = xs.reshape((TOKENS, HIDDEN))?;
        let ids = Tensor::new(&[[3u32, 0], [1, 3], [2, 1]], &Device::Cpu)?;
        let weights = Tensor::new(&[[0.6f32, 0.4], [0.9, 0.1], [0.5, 0.5]], &Device::Cpu)?;
        let forward = MoEForward {
            xs: &xs,
            xs_flat: &xs_flat,
            topk_weights: &weights,
            topk_ids: &ids,
            original_dtype: DType::F32,
            shape: MoEForwardShape::new(1, TOKENS, HIDDEN),
            lora: None,
            down_rotation: None,
        };
        let config = MoEForwardConfig {
            num_experts: EXPERTS,
            num_experts_per_tok: TOPK,
            act: Activation::Silu,
        };
        let blocks = experts
            .forward_cpu_blocks(&forward, config)?
            .expect("the experts run from their blocks");
        let gathered = experts.forward_gather(&forward, config)?;
        let err = (&blocks - &gathered)?
            .sqr()?
            .sum_all()?
            .sqrt()?
            .to_scalar::<f32>()?;
        let norm = gathered.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
        // the block path quantizes its activations to Q8_K
        assert!(err < 0.02 * norm, "relative error {}", err / norm);
        Ok(())
    }
}

// The block kernels over `forward`'s routes, on the host
/// The experts' output; with `hidden_rows`, each route's hidden row (`tokens x topk x inter`, F32) too.
pub(super) fn run_cpu_experts(
    experts: &inference_quant::cpu_experts::CpuExperts,
    forward: &MoEForward,
    config: MoEForwardConfig,
    hidden_rows: Option<&mut Vec<f32>>,
) -> Result<Tensor> {
    let xs = forward
        .xs_flat
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let ids = forward
        .topk_ids
        .to_dtype(DType::U32)?
        .flatten_all()?
        .to_vec1::<u32>()?;
    let weights = forward
        .topk_weights
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let routes = ids
        .iter()
        .zip(&weights)
        .enumerate()
        .map(
            |(i, (&expert, &weight))| inference_quant::cpu_experts::CpuExpertRoute {
                token: i / config.num_experts_per_tok,
                expert: expert as usize,
                weight,
            },
        )
        .collect::<Vec<_>>();
    let mut out = vec![0f32; xs.len()];
    match hidden_rows {
        Some(rows) => experts.forward_recording(&xs, &routes, &mut out, rows)?,
        None => experts.forward(&xs, &routes, &mut out)?,
    }
    Tensor::from_vec(out, forward.shape.flat(), forward.xs.device())?
        .to_dtype(forward.original_dtype)
}

#[cfg(test)]
mod afq_tests {
    use super::*;
    use crate::moe::experts::forward::MoEForwardShape;
    use inference_quant::{AfqBits, AfqGroupSize, AfqLayer};

    const EXPERTS: usize = 4;
    const TOP_K: usize = 2;
    const TOKENS: usize = 5;
    const FEATURES: usize = 64;
    // one over the root of the features
    const STD: f32 = 0.125;
    // what 8 bits a weight may move an output of about 1
    const TOLERANCE: f32 = 0.05;

    fn layer(weight: &Tensor, quantized: bool) -> Result<Arc<dyn QuantMethod>> {
        let linear = Linear::new(weight.clone(), None);
        if !quantized {
            return Ok(Arc::new(UnquantLinear::new(
                QuantMethodConfig::Unquantized(linear),
            )?));
        }
        Ok(Arc::new(AfqLayer::new(QuantMethodConfig::Afq {
            weight: weight.clone(),
            bias: None,
            bits: AfqBits::Eight,
            group_size: AfqGroupSize::Med,
        })?))
    }

    #[test]
    fn cpu_gather_combines_afq_and_unquantized_projections() -> Result<()> {
        let device = &Device::Cpu;
        let weight = || Tensor::randn(0f32, STD, (EXPERTS, FEATURES, FEATURES), device);
        let weights = [weight()?, weight()?, weight()?];
        let xs = Tensor::randn(0f32, 1f32, (1, TOKENS, FEATURES), device)?;
        let xs_flat = xs.squeeze(0)?;
        let ids = Tensor::new(&[[0u32, 3], [2, 1], [0, 2], [3, 1], [1, 0]], device)?;
        let topk_weights = Tensor::rand(0f32, 1f32, (TOKENS, TOP_K), device)?;
        let forward = MoEForward {
            xs: &xs,
            xs_flat: &xs_flat,
            topk_weights: &topk_weights,
            topk_ids: &ids,
            original_dtype: DType::F32,
            shape: MoEForwardShape::new(1, TOKENS, FEATURES),
            lora: None,
            down_rotation: None,
        };
        let config = MoEForwardConfig {
            num_experts: EXPERTS,
            num_experts_per_tok: TOP_K,
            act: Activation::Silu,
        };
        let through = |quantized: usize| {
            let layer = |i: usize| layer(&weights[i], quantized >> i & 1 == 1);
            let experts = FastExpertsWeights {
                fused_gate_proj: layer(0)?,
                fused_up_proj: layer(1)?,
                fused_down_proj: layer(2)?,
                sharded: false,
            };
            experts.forward_gather(&forward, config)
        };
        let dense = through(0)?;
        for quantized in 1..1 << weights.len() {
            let apart = (through(quantized)? - &dense)?.abs()?.max_all()?;
            let apart = apart.to_scalar::<f32>()?;
            assert!(apart < TOLERANCE, "{quantized:03b}: {apart}");
        }
        Ok(())
    }
}

#[cfg(test)]
mod dense_tests {
    use super::*;
    use crate::moe::experts::forward::{MoEForwardPhase, MoEForwardShape};

    const EXPERTS: usize = 5;
    const TOP_K: usize = 3;
    const HIDDEN: usize = 6;
    const INTER: usize = 7;
    const TOKENS: usize = 9;

    fn projection(out: usize, inp: usize) -> Result<Tensor> {
        Tensor::randn(0f32, 1f32, (EXPERTS, out, inp), &Device::Cpu)
    }

    fn layer(weight: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        let config = QuantMethodConfig::Unquantized(Linear::new(weight.clone(), None));
        Ok(Arc::new(UnquantLinear::new(config)?))
    }

    #[test]
    fn dense_experts_on_the_cpu_take_the_grouped_shape() -> Result<()> {
        let (gate, up) = (projection(INTER, HIDDEN)?, projection(INTER, HIDDEN)?);
        let down = projection(HIDDEN, INTER)?;
        let experts = FastExpertsWeights {
            fused_gate_proj: layer(&gate)?,
            fused_up_proj: layer(&up)?,
            fused_down_proj: layer(&down)?,
            sharded: false,
        };
        assert!(experts.uses_flattened_gather(&Device::Cpu));

        let xs = Tensor::randn(0f32, 1f32, (TOKENS, HIDDEN), &Device::Cpu)?;
        let weights = Tensor::rand(0f32, 1f32, (TOKENS, TOP_K), &Device::Cpu)?;
        let expert = |token: usize, route: usize| (token * 2 + route) % EXPERTS;
        let ids = (0..TOKENS * TOP_K)
            .map(|slot| u32::try_from(expert(slot / TOP_K, slot % TOP_K)).unwrap())
            .collect::<Vec<_>>();
        let ys = experts.forward_gather(
            &MoEForward {
                xs: &xs.unsqueeze(0)?,
                xs_flat: &xs,
                topk_weights: &weights,
                topk_ids: &Tensor::from_vec(ids, (TOKENS, TOP_K), &Device::Cpu)?,
                original_dtype: DType::F32,
                shape: MoEForwardShape {
                    batch_size: 1,
                    seq_len: TOKENS,
                    hidden_dim: HIDDEN,
                    num_tokens: TOKENS,
                    phase: MoEForwardPhase::Prefill,
                },
                lora: None,
                down_rotation: None,
            },
            MoEForwardConfig {
                num_experts: EXPERTS,
                num_experts_per_tok: TOP_K,
                act: Activation::Silu,
            },
        )?;

        let route_weights = weights.to_vec2::<f32>()?;
        for (token, route_weights) in route_weights.iter().enumerate() {
            let x = xs.narrow(0, token, 1)?;
            let mut want = Tensor::zeros((1, HIDDEN), DType::F32, &Device::Cpu)?;
            for (route, &route_weight) in route_weights.iter().enumerate() {
                let through = |w: &Tensor, x: &Tensor| x.matmul(&w.get(expert(token, route))?.t()?);
                let inner = (through(&gate, &x)?.silu()? * through(&up, &x)?)?;
                want = (want + (through(&down, &inner)? * f64::from(route_weight))?)?;
            }
            let got = ys.reshape((TOKENS, HIDDEN))?.narrow(0, token, 1)?;
            let error = (got - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert!(error < 1e-4, "token {token} is off by {error}");
        }
        Ok(())
    }
}

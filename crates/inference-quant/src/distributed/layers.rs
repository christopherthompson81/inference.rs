use std::sync::Arc;

use inference_tensor::nn::Linear;
use inference_tensor::{D, DType, Device, IndexOp, Result, Tensor};

use crate::{
    ActivationQuantizationScheme, ActivationScaleLayout, AfqLayer, BlockwiseFP8Linear,
    DistributedKind, LoraLinearSpec, LoraSiteKey, MXFP4Layer, QuantMethod, QuantMethodConfig,
    QuantizeOntoGuard, QuantizedActivation, QuantizedConfig, QuantizedSerde, Shard,
    ShardedVarBuilder, UnquantLinear,
    blockwise_fp8::{
        BlockwiseFp8ModuleKind, blockwise_fp8_module_kind, blockwise_fp8_moe, row_scaled_fp8_moe,
        scale_shard_from_weight_shard,
    },
    checkpoint_linear, distributed,
    lora::maybe_wrap_dynamic_lora_with_key,
    make_dummy_or_error, maybe_wrap_dynamic_lora, should_apply_immediate_isq,
    utils::isq::apply_immediate_isq_sharded,
};

use super::Comm;

// Pass-through `QuantMethod`/`QuantizedSerde` methods for a wrapper over one inner layer at `self.$inner`.
macro_rules! delegate_to {
    ($inner:tt: $($method:ident),+ $(,)?) => { $(delegate_to!(@method $inner $method);)+ };
    (@fn $inner:tt $(#[$attr:meta])* $name:ident($($arg:ident: $ty:ty),*) -> $ret:ty) => {
        $(#[$attr])* fn $name(&self, $($arg: $ty),*) -> $ret { self.$inner.$name($($arg),*) }
    };
    (@method $i:tt tracking) => {
        delegate_to!($i: dtype_and_device, plan_isq, begin_track_stats, begin_track_hessian, stats_snapshot,
            process_routed_stats, end_track_stats);
    };
    (@method $i:tt activations) => {
        delegate_to!($i: activation_quantization_scheme, activation_quantization_scheme_for,
            preferred_activation_scale_layout_for, nvfp4_input_calibration, activation_quantization_global_scale,
            quantize_activation, try_quantize_glu, quantized_act_type);
    };
    (@method $i:tt raw_weights) => {
        delegate_to!($i: get_qtensor, prepare_gguf_affine_raw, try_gguf_affine_forward_raw, afq_inner);
    };
    (@method $i:tt dynamic_lora) => { delegate_to!($i: is_dynamic_lora_active, preserve_dynamic_lora); };
    (@method $i:tt serde) => { delegate_to!($i: isq_serde_supported, name, uqff_type); };
    (@method $i:tt apply_isq) => {
        fn apply_isq(
            self: Arc<Self>,
            dtype: Option<crate::IsqType>,
            device: Device,
            n_quantized: &std::sync::atomic::AtomicUsize,
            imatrix_weight: Option<Vec<f32>>,
            guard: QuantizeOntoGuard,
        ) -> Result<Arc<dyn QuantMethod>> {
            self.$i.clone().apply_isq(dtype, device, n_quantized, imatrix_weight, guard)
        }
    };
    (@method $i:tt forward_raw) => { delegate_to!(@fn $i forward_raw(a: &Tensor) -> Result<Tensor>); };
    (@method $i:tt gather_forward_raw) => {
        delegate_to!(@fn $i gather_forward_raw(a: &Tensor, indices: &Tensor) -> Result<Tensor>);
    };
    (@method $i:tt embedding_forward) => {
        delegate_to!(@fn $i embedding_forward(ids: &Tensor, output_dtype: DType) -> Result<Tensor>);
    };
    (@method $i:tt embedding_forward_raw) => {
        delegate_to!(@fn $i embedding_forward_raw(ids: &Tensor) -> Result<Tensor>);
    };
    (@method $i:tt to_mapped_host) => {
        delegate_to!(@fn $i to_mapped_host() -> Result<Option<Arc<dyn QuantMethod>>>);
    };
    (@method $i:tt forward_quantized) => {
        delegate_to!(@fn $i forward_quantized(a: &QuantizedActivation) -> Result<Tensor>);
    };
    (@method $i:tt try_forward_fused_split_glu) => {
        delegate_to!(@fn $i #[cfg(feature = "cuda")] try_forward_fused_split_glu(
            input: &Tensor, split_size: usize, activation: crate::GluActivationType) -> Result<Option<Tensor>>);
    };
    (@method $i:tt add_delta_w) => {
        delegate_to!(@fn $i add_delta_w(delta: &Tensor) -> Result<Arc<dyn QuantMethod>>);
    };
    (@method $i:tt dequantize_w) => { delegate_to!(@fn $i dequantize_w() -> Result<Tensor>); };
    (@method $i:tt unquant_weight_bias) => {
        delegate_to!(@fn $i unquant_weight_bias() -> Option<(Tensor, Option<Tensor>)>);
    };
    (@method $i:tt has_bias) => { delegate_to!(@fn $i has_bias() -> bool); };
    (@method $i:tt dtype_and_device) => { delegate_to!(@fn $i dtype_and_device() -> (DType, Device)); };
    (@method $i:tt plan_isq) => {
        delegate_to!(@fn $i plan_isq(request: &crate::IsqRequest) -> Result<crate::IsqPlanParams>);
    };
    (@method $i:tt begin_track_stats) => { delegate_to!(@fn $i begin_track_stats() -> Result<()>); };
    (@method $i:tt begin_track_hessian) => { delegate_to!(@fn $i begin_track_hessian() -> Result<()>); };
    (@method $i:tt stats_snapshot) => { delegate_to!(@fn $i stats_snapshot() -> Option<(usize, usize)>); };
    (@method $i:tt process_routed_stats) => {
        delegate_to!(@fn $i process_routed_stats(x: &Tensor, ids: &Tensor) -> Result<()>);
    };
    (@method $i:tt end_track_stats) => { delegate_to!(@fn $i end_track_stats() -> Result<Tensor>); };
    (@method $i:tt activation_quantization_scheme) => {
        delegate_to!(@fn $i activation_quantization_scheme() -> Option<ActivationQuantizationScheme>);
    };
    (@method $i:tt activation_quantization_scheme_for) => {
        delegate_to!(@fn $i activation_quantization_scheme_for(a: &Tensor) -> Option<ActivationQuantizationScheme>);
    };
    (@method $i:tt preferred_activation_scale_layout_for) => {
        delegate_to!(@fn $i preferred_activation_scale_layout_for(a: &Tensor) -> Option<ActivationScaleLayout>);
    };
    (@method $i:tt nvfp4_input_calibration) => {
        delegate_to!(@fn $i nvfp4_input_calibration() -> Option<crate::Nvfp4InputCalibration<'_>>);
    };
    (@method $i:tt activation_quantization_global_scale) => {
        delegate_to!(@fn $i activation_quantization_global_scale() -> Option<f32>);
    };
    (@method $i:tt quantize_activation) => {
        delegate_to!(@fn $i quantize_activation(a: &Tensor) -> Result<QuantizedActivation>);
    };
    (@method $i:tt try_quantize_glu) => {
        delegate_to!(@fn $i try_quantize_glu(gate: &Tensor, value: &Tensor, activation: crate::GluActivationType)
            -> Result<Option<QuantizedActivation>>);
    };
    (@method $i:tt quantized_act_type) => { delegate_to!(@fn $i quantized_act_type() -> Option<DType>); };
    (@method $i:tt is_dynamic_lora_active) => { delegate_to!(@fn $i is_dynamic_lora_active() -> bool); };
    (@method $i:tt preserve_dynamic_lora) => {
        delegate_to!(@fn $i preserve_dynamic_lora(replacement: Arc<dyn QuantMethod>) -> Arc<dyn QuantMethod>);
    };
    (@method $i:tt get_qtensor) => {
        delegate_to!(@fn $i get_qtensor() -> Option<Arc<inference_tensor::quantized::QTensor>>);
    };
    (@method $i:tt prepare_gguf_affine_raw) => {
        delegate_to!(@fn $i #[cfg(all(feature = "cuda", has_marlin_kernels))] prepare_gguf_affine_raw(
            flat_batch: usize, dtype: DType, device: &Device) -> Result<bool>);
    };
    (@method $i:tt try_gguf_affine_forward_raw) => {
        delegate_to!(@fn $i #[cfg(all(feature = "cuda", has_marlin_kernels))] try_gguf_affine_forward_raw(
            a: &Tensor) -> Result<Option<Tensor>>);
    };
    (@method $i:tt afq_inner) => { delegate_to!(@fn $i afq_inner() -> Option<crate::AfqInner>); };
    (@method $i:tt isq_serde_supported) => { delegate_to!(@fn $i isq_serde_supported() -> bool); };
    (@method $i:tt name) => { delegate_to!(@fn $i name() -> &'static str); };
    (@method $i:tt uqff_type) => { delegate_to!(@fn $i uqff_type() -> Option<crate::IsqType>); };
    (@method $i:tt serialize_uqff) => {
        delegate_to!(@fn $i serialize_uqff(prefix: &str, ty: crate::IsqType) -> Result<Vec<crate::UqffTensor>>);
    };
}

fn shard(dim: usize, rank: usize, world_size: usize) -> Shard {
    Shard::Simple {
        dim,
        rank,
        world_size,
    }
}

pub(crate) fn load_weight_source_linear(
    vb: &ShardedVarBuilder,
) -> Result<Option<Arc<dyn QuantMethod>>> {
    load_weight_source_linear_shard(Shard::default(), vb)
}

fn load_weight_source_linear_shard(
    shard: Shard,
    vb: &ShardedVarBuilder,
) -> Result<Option<Arc<dyn QuantMethod>>> {
    let Some(source) = vb.weight_source() else {
        return Ok(None);
    };

    let Some(layer) =
        source.load_linear(&vb.prefix(), &crate::weight_source_load_device(vb), shard)?
    else {
        return Ok(None);
    };
    // sources hold unquantized layers in the model dtype; a CPU layer beside the GPU asks for F32
    Ok(Some(layer.unquantized_in(vb.dtype())?.unwrap_or(layer)))
}

/// A source's layer, its weight in full precision and its bias.
type SourceLayer = (Arc<dyn QuantMethod>, Tensor, Option<Tensor>);

fn load_weight_source_dense(vb: &ShardedVarBuilder, bias: bool) -> Result<Option<SourceLayer>> {
    let Some(layer) = load_weight_source_linear(vb)? else {
        return Ok(None);
    };
    let weight = layer.dequantize_w()?.to_dtype(vb.dtype())?.contiguous()?;
    let bias = if bias {
        let source = vb.weight_source().expect("weight source present");
        let name = crate::safetensors::full_tensor_name(vb, "bias");
        source
            .load_optional_tensor(&name, &crate::weight_source_load_device(vb))?
            .map(|bias| bias.to_dtype(vb.dtype()))
            .transpose()?
    } else {
        None
    };
    Ok(Some((layer, weight, bias)))
}

/// A source's layer as the file quantizes it, where it has the MatFormer slice's shape already.
fn sliced_weight_source(
    layer: Arc<dyn QuantMethod>,
    lora_spec: LoraLinearSpec,
    vb: &ShardedVarBuilder,
) -> Result<Arc<dyn QuantMethod>> {
    let layer = maybe_wrap_dynamic_lora(vb, layer, lora_spec)?;
    apply_immediate_isq_sharded(layer, vb.clone(), None)
}

fn checkpoint_parallel_linear(
    in_dim: usize,
    out_dim: usize,
    quant_conf: &QuantizedConfig,
    shard: Shard,
    comm: &Comm,
    vb: &ShardedVarBuilder,
) -> Result<Arc<dyn QuantMethod>> {
    // These formats load whole matrices, never a shard
    if matches!(
        quant_conf,
        QuantizedConfig::GptqAwq { .. }
            | QuantizedConfig::Bitsandbytes { .. }
            | QuantizedConfig::Afq { .. }
            | QuantizedConfig::MXFP4 {}
            | QuantizedConfig::Exl3 { .. }
            | QuantizedConfig::Bitnet { .. }
    ) && comm.world_size() != 1
    {
        inference_tensor::bail!(
            "GPTQ/AWQ, BNB, AFQ and MXFP4 linears do not support tensor parallelism, but got a world size of {}",
            comm.world_size()
        );
    }
    checkpoint_linear(in_dim, out_dim, quant_conf, false, shard, vb)
}

struct PackedWeights {
    packed: Arc<dyn QuantMethod>,
    constituents: Vec<Arc<dyn QuantMethod>>,
    rows: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedOutputLayout {
    runtime_to_canonical: Arc<[usize]>,
}

impl PackedOutputLayout {
    pub fn identity(rows: usize) -> Self {
        Self {
            runtime_to_canonical: (0..rows).collect::<Vec<_>>().into(),
        }
    }

    pub fn rank_local_interleaved_to_grouped(
        groups: usize,
        segment_sizes: &[usize],
        world_size: usize,
    ) -> Result<Self> {
        if groups == 0 || world_size == 0 || segment_sizes.is_empty() {
            inference_tensor::bail!(
                "packed output layout requires nonzero groups, world size, and segments"
            );
        }
        if !groups.is_multiple_of(world_size) || segment_sizes.contains(&0) {
            inference_tensor::bail!(
                "packed output groups {groups} and segments {segment_sizes:?} are incompatible with world size {world_size}"
            );
        }
        let group_width = segment_sizes.iter().try_fold(0usize, |width, &segment| {
            width
                .checked_add(segment)
                .ok_or_else(|| inference_tensor::Error::msg("packed output group width overflow"))
        })?;
        let local_groups = groups / world_size;
        let local_rows = local_groups.checked_mul(group_width).ok_or_else(|| {
            inference_tensor::Error::msg("packed output local row count overflow")
        })?;
        let total_rows = local_rows
            .checked_mul(world_size)
            .ok_or_else(|| inference_tensor::Error::msg("packed output row count overflow"))?;
        let mut runtime_to_canonical = Vec::with_capacity(total_rows);
        for rank in 0..world_size {
            let rank_start = rank * local_rows;
            let mut segment_start = 0;
            for &segment_size in segment_sizes {
                for group in 0..local_groups {
                    let canonical_start = rank_start + group * group_width + segment_start;
                    runtime_to_canonical.extend(canonical_start..canonical_start + segment_size);
                }
                segment_start += segment_size;
            }
        }
        Self::from_runtime_to_canonical(runtime_to_canonical)
    }

    pub fn runtime_to_canonical(&self) -> &[usize] {
        &self.runtime_to_canonical
    }

    pub fn from_runtime_to_canonical(runtime_to_canonical: Vec<usize>) -> Result<Self> {
        let mut seen = vec![false; runtime_to_canonical.len()];
        for &canonical in &runtime_to_canonical {
            let Some(slot) = seen.get_mut(canonical) else {
                inference_tensor::bail!("packed output row permutation is out of bounds");
            };
            if std::mem::replace(slot, true) {
                inference_tensor::bail!("packed output row permutation contains duplicates");
            }
        }
        Ok(Self {
            runtime_to_canonical: runtime_to_canonical.into(),
        })
    }

    fn is_identity(&self) -> bool {
        self.runtime_to_canonical
            .iter()
            .enumerate()
            .all(|(runtime, &canonical)| runtime == canonical)
    }

    fn local_runtime_to_canonical(
        &self,
        out_dim: usize,
        shard: Shard,
    ) -> Result<Option<Arc<[usize]>>> {
        if self.runtime_to_canonical.len() != out_dim {
            inference_tensor::bail!(
                "packed output layout has {} rows, expected {out_dim}",
                self.runtime_to_canonical.len()
            );
        }
        let (start, len) = match shard {
            Shard::Simple {
                dim: 0,
                rank,
                world_size,
            } => {
                if world_size == 0 || rank >= world_size || !out_dim.is_multiple_of(world_size) {
                    inference_tensor::bail!("invalid packed output shard");
                }
                let len = out_dim / world_size;
                (rank * len, len)
            }
            Shard::Offset {
                dim: 0,
                offset,
                len,
            } if offset.checked_add(len).is_some_and(|end| end <= out_dim) => (offset, len),
            _ => inference_tensor::bail!("packed output layouts require an output-dimension shard"),
        };
        let end = start + len;
        let local = self.runtime_to_canonical[start..end]
            .iter()
            .map(|&canonical| {
                if !(start..end).contains(&canonical) {
                    inference_tensor::bail!(
                        "packed output layout moves rows across tensor-parallel shard boundaries"
                    );
                }
                Ok(canonical - start)
            })
            .collect::<Result<Vec<_>>>()?;
        if local
            .iter()
            .enumerate()
            .all(|(runtime, &canonical)| runtime == canonical)
        {
            Ok(None)
        } else {
            Ok(Some(local.into()))
        }
    }
}

fn select_rows(tensor: &Tensor, rows: &[usize]) -> Result<Tensor> {
    let indices = rows
        .iter()
        .map(|&row| u32::try_from(row).map_err(inference_tensor::Error::wrap))
        .collect::<Result<Vec<_>>>()?;
    let len = indices.len();
    tensor.index_select(&Tensor::from_vec(indices, len, tensor.device())?, 0)
}

#[derive(Debug)]
struct RuntimeOutputLinear {
    inner: Arc<dyn QuantMethod>,
    runtime_to_canonical: Arc<[usize]>,
    canonical_to_runtime: Arc<[usize]>,
}

impl RuntimeOutputLinear {
    fn wrap(
        inner: Arc<dyn QuantMethod>,
        runtime_to_canonical: Option<Arc<[usize]>>,
    ) -> Arc<dyn QuantMethod> {
        let Some(runtime_to_canonical) = runtime_to_canonical else {
            return inner;
        };
        let mut canonical_to_runtime = vec![0; runtime_to_canonical.len()];
        for (runtime, &canonical) in runtime_to_canonical.iter().enumerate() {
            canonical_to_runtime[canonical] = runtime;
        }
        Arc::new(Self {
            inner,
            runtime_to_canonical,
            canonical_to_runtime: canonical_to_runtime.into(),
        })
    }

    fn canonical_weight(&self) -> Result<Tensor> {
        select_rows(&self.inner.dequantize_w()?, &self.canonical_to_runtime)
    }

    fn runtime_weight(&self, canonical: &Tensor) -> Result<Tensor> {
        select_rows(canonical, &self.runtime_to_canonical)
    }
}

impl QuantMethod for RuntimeOutputLinear {
    fn new(_method: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized,
    {
        inference_tensor::bail!("RuntimeOutputLinear requires an existing projection")
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        self.canonical_weight()
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        let inner = self.inner.add_delta_w(&self.runtime_weight(delta)?)?;
        Ok(Self::wrap(inner, Some(self.runtime_to_canonical.clone())))
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<crate::IsqType>,
        device: Device,
        n_quantized: &std::sync::atomic::AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        if guard.consumer() == Some(crate::IsqConsumer::UqffWrite) {
            let canonical = Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
                Linear::new(self.canonical_weight()?, None),
            ))?) as Arc<dyn QuantMethod>;
            return canonical.apply_isq(dtype, device, n_quantized, imatrix_weight, guard);
        }
        let inner =
            self.inner
                .clone()
                .apply_isq(dtype, device, n_quantized, imatrix_weight, guard)?;
        Ok(Self::wrap(inner, Some(self.runtime_to_canonical.clone())))
    }

    fn unquant_weight_bias(&self) -> Option<(Tensor, Option<Tensor>)> {
        let (weight, bias) = self.inner.unquant_weight_bias()?;
        let weight = select_rows(&weight, &self.canonical_to_runtime).ok()?;
        let bias = bias
            .map(|bias| select_rows(&bias, &self.canonical_to_runtime))
            .transpose()
            .ok()?;
        Some((weight, bias))
    }

    delegate_to!(
        inner:
        forward_raw, gather_forward_raw, raw_weights, activations, forward_quantized,
        try_forward_fused_split_glu, tracking, has_bias
    );
}

impl QuantizedSerde for RuntimeOutputLinear {
    fn isq_serde_supported(&self) -> bool {
        false
    }

    delegate_to!(inner: name);
}

enum PackedWeightKind {
    Unquantized,
    BlockwiseFp8 {
        block_size: [usize; 2],
        activation_scheme: Option<crate::Fp8ActivationScheme>,
    },
}

fn load_packed_weights(
    in_dim: usize,
    out_dims: &[usize],
    names: &[&str],
    config: &Option<QuantizedConfig>,
    shards: &[Shard],
    output_layouts: &[PackedOutputLayout],
    vb: ShardedVarBuilder,
) -> Result<Option<PackedWeights>> {
    if out_dims.is_empty()
        || out_dims.len() != names.len()
        || names.len() != shards.len()
        || names.len() != output_layouts.len()
    {
        inference_tensor::bail!(
            "packed projection requires matching nonempty output dimensions, names, and shards"
        );
    }
    if crate::get_immediate_isq().is_some() {
        return Ok(None);
    }

    let builders = names.iter().map(|name| vb.pp(name)).collect::<Vec<_>>();
    if builders
        .iter()
        .any(|builder| should_apply_immediate_isq(builder) || builder.weight_source().is_some())
    {
        return Ok(None);
    }
    if let Some(
        config @ (QuantizedConfig::ModelOpt { .. } | QuantizedConfig::CompressedTensors { .. }),
    ) = config
    {
        if output_layouts.iter().any(|layout| !layout.is_identity()) {
            return Ok(None);
        }
        let mut specs = Vec::with_capacity(builders.len());
        for (((builder, &out_dim), &shard), layout) in builders
            .iter()
            .zip(out_dims)
            .zip(shards)
            .zip(output_layouts)
        {
            layout.local_runtime_to_canonical(out_dim, shard)?;
            let Some(crate::CheckpointLinearSpec::Nvfp4(spec)) =
                config.resolve_checkpoint(&builder.prefix())?
            else {
                return Ok(None);
            };
            // each projection loads apart as GGUF blocks, which a packed ModelOpt layer never becomes
            if !builder.contains_tensor(spec.scale_names.weight)
                || crate::nvfp4::reads_gguf_blocks(builder.device())
            {
                return Ok(None);
            }
            specs.push(spec);
        }
        let layers = builders
            .iter()
            .zip(out_dims)
            .zip(shards)
            .zip(specs)
            .map(|(((builder, &out_dim), &shard), spec)| {
                crate::Nvfp4Layer::load(in_dim, out_dim, spec, false, shard, builder.clone())
            })
            .collect::<Result<Vec<_>>>()?;
        return Ok(
            crate::Nvfp4Layer::merge(layers)?.map(|group| PackedWeights {
                packed: group.packed,
                constituents: group.constituents,
                rows: group.rows_per_rank,
            }),
        );
    }
    if builders
        .iter()
        .any(|builder| !builder.contains_tensor("weight"))
    {
        return Ok(None);
    }

    let kind = match config {
        None => PackedWeightKind::Unquantized,
        Some(
            config @ QuantizedConfig::Fp8 {
                weight_block_size, ..
            },
        ) => {
            let Some(weight_block_size) = weight_block_size else {
                return Ok(None);
            };
            if builders.iter().any(|builder| {
                ["weight_scale", "scale"]
                    .iter()
                    .any(|name| builder.contains_tensor(name))
            }) {
                return Ok(None);
            }
            let module_kinds = builders
                .iter()
                .map(|builder| blockwise_fp8_module_kind(config, builder))
                .collect::<Result<Vec<_>>>()?;
            let Some(&first) = module_kinds.first() else {
                unreachable!()
            };
            if first == BlockwiseFp8ModuleKind::Missing
                || module_kinds.iter().any(|kind| *kind != first)
            {
                return Ok(None);
            }
            match first {
                BlockwiseFp8ModuleKind::Missing => unreachable!(),
                BlockwiseFp8ModuleKind::Unquantized => PackedWeightKind::Unquantized,
                BlockwiseFp8ModuleKind::Quantized => {
                    if vb.device().is_metal() {
                        return Ok(None);
                    }
                    let QuantizedConfig::Fp8 {
                        activation_scheme,
                        fmt,
                        ..
                    } = config
                    else {
                        unreachable!()
                    };
                    let [row_block, col_block]: [usize; 2] = weight_block_size
                        .as_slice()
                        .try_into()
                        .map_err(|_| {
                            inference_tensor::Error::msg(format!(
                                "expected FP8 weight block size with two dimensions, got {weight_block_size:?}"
                            ))
                        })?;
                    if row_block == 0 || col_block == 0 {
                        inference_tensor::bail!(
                            "expected nonzero FP8 weight block dimensions, got {weight_block_size:?}"
                        );
                    }
                    crate::fp8_config::validate_e4m3(fmt.as_deref())
                        .map_err(inference_tensor::Error::msg)?;
                    PackedWeightKind::BlockwiseFp8 {
                        block_size: [row_block, col_block],
                        activation_scheme: *activation_scheme,
                    }
                }
            }
        }
        Some(_) => return Ok(None),
    };

    match kind {
        PackedWeightKind::Unquantized => {
            let parts = builders
                .iter()
                .zip(out_dims)
                .zip(shards)
                .zip(output_layouts)
                .map(|(((builder, &out_dim), &shard), layout)| {
                    let weight = builder.get_with_hints((out_dim, in_dim), "weight", shard)?;
                    let output_map = layout.local_runtime_to_canonical(out_dim, shard)?;
                    let weight = match &output_map {
                        Some(output_map) => select_rows(&weight, output_map)?,
                        None => weight,
                    };
                    Ok((weight, output_map))
                })
                .collect::<Result<Vec<_>>>()?;
            let rows = parts
                .iter()
                .map(|(part, _)| part.dim(0))
                .collect::<Result<Vec<_>>>()?;
            let packed_weight =
                Tensor::cat(&parts.iter().map(|(part, _)| part).collect::<Vec<_>>(), 0)?;
            let packed = Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
                Linear::new(packed_weight.clone(), None),
            ))?) as Arc<dyn QuantMethod>;
            let mut constituents = Vec::with_capacity(parts.len());
            let mut offset = 0;
            for (&rows, (_, output_map)) in rows.iter().zip(parts) {
                let weight = packed_weight.narrow(0, offset, rows)?;
                let weight = Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
                    Linear::new(weight, None),
                ))?) as Arc<dyn QuantMethod>;
                constituents.push(RuntimeOutputLinear::wrap(weight, output_map));
                offset += rows;
            }
            Ok(Some(PackedWeights {
                packed,
                constituents,
                rows,
            }))
        }
        PackedWeightKind::BlockwiseFp8 {
            block_size,
            activation_scheme,
        } => {
            let mut weights = Vec::with_capacity(builders.len());
            let mut scales = Vec::with_capacity(builders.len());
            let mut rows = Vec::with_capacity(builders.len());
            let mut output_maps = Vec::with_capacity(builders.len());
            for ((((builder, &out_dim), &shard), name), layout) in builders
                .iter()
                .zip(out_dims)
                .zip(shards)
                .zip(names)
                .zip(output_layouts)
            {
                let scale_shard =
                    scale_shard_from_weight_shard([out_dim, in_dim], block_size, shard)?;
                let weight = builder.get_with_hints_dtype(
                    (out_dim, in_dim),
                    "weight",
                    shard,
                    DType::F8E4M3,
                )?;
                let local_rows = weight.dim(0)?;
                if !local_rows.is_multiple_of(block_size[0]) {
                    tracing::debug!(
                        projection = *name,
                        rows = local_rows,
                        block_rows = block_size[0],
                        "Skipping FP8 projection packing because an output boundary is not block aligned"
                    );
                    return Ok(None);
                }
                let scale = builder.get_with_hints_dtype(
                    (
                        out_dim.div_ceil(block_size[0]),
                        in_dim.div_ceil(block_size[1]),
                    ),
                    "weight_scale_inv",
                    scale_shard,
                    DType::F32,
                )?;
                if scale.dim(0)? != local_rows / block_size[0] {
                    inference_tensor::bail!(
                        "FP8 projection `{}` has {} local scale rows for {local_rows} weight rows and block size {}",
                        builder.prefix(),
                        scale.dim(0)?,
                        block_size[0]
                    );
                }
                let output_map = layout.local_runtime_to_canonical(out_dim, shard)?;
                let (weight, scale) = if let Some(output_map) = &output_map {
                    let mut block_rows = Vec::with_capacity(local_rows / block_size[0]);
                    for runtime_block in 0..local_rows / block_size[0] {
                        let runtime_start = runtime_block * block_size[0];
                        let canonical_start = output_map[runtime_start];
                        if !canonical_start.is_multiple_of(block_size[0])
                            || output_map[runtime_start..runtime_start + block_size[0]]
                                .iter()
                                .enumerate()
                                .any(|(offset, &canonical)| canonical != canonical_start + offset)
                        {
                            tracing::debug!(
                                projection = *name,
                                block_rows = block_size[0],
                                "Skipping FP8 projection packing because its output layout splits scale blocks"
                            );
                            return Ok(None);
                        }
                        block_rows.push(canonical_start / block_size[0]);
                    }
                    let weight_parts = block_rows
                        .iter()
                        .map(|&block| weight.narrow(0, block * block_size[0], block_size[0]))
                        .collect::<Result<Vec<_>>>()?;
                    let scale_parts = block_rows
                        .iter()
                        .map(|&block| scale.narrow(0, block, 1))
                        .collect::<Result<Vec<_>>>()?;
                    (
                        Tensor::cat(&weight_parts.iter().collect::<Vec<_>>(), 0)?,
                        Tensor::cat(&scale_parts.iter().collect::<Vec<_>>(), 0)?,
                    )
                } else {
                    (weight, scale)
                };
                rows.push(local_rows);
                weights.push(weight);
                scales.push(scale);
                output_maps.push(output_map);
            }

            let packed_weight = Tensor::cat(&weights.iter().collect::<Vec<_>>(), 0)?;
            let packed_scales = Tensor::cat(&scales.iter().collect::<Vec<_>>(), 0)?;
            let make_layer =
                |weight: Tensor, weight_scale_inv: Tensor| -> Result<Arc<dyn QuantMethod>> {
                    Ok(Arc::new(BlockwiseFP8Linear::new(
                        QuantMethodConfig::BlockwiseFP8 {
                            weight,
                            weight_scale_inv,
                            bias: None,
                            dequant_dtype: vb.dtype(),
                            weight_block_size: block_size.to_vec(),
                            activation_scheme,
                        },
                    )?))
                };
            let packed = make_layer(packed_weight.clone(), packed_scales.clone())?;
            let mut constituents = Vec::with_capacity(rows.len());
            let mut weight_offset = 0;
            let mut scale_offset = 0;
            for (&rows, output_map) in rows.iter().zip(output_maps) {
                let scale_rows = rows / block_size[0];
                let layer = make_layer(
                    packed_weight.narrow(0, weight_offset, rows)?,
                    packed_scales.narrow(0, scale_offset, scale_rows)?,
                )?;
                constituents.push(RuntimeOutputLinear::wrap(layer, output_map));
                weight_offset += rows;
                scale_offset += scale_rows;
            }
            Ok(Some(PackedWeights {
                packed,
                constituents,
                rows,
            }))
        }
    }
}

/// The first `selected` of a source layer's dimension as the file quantizes them; `None` where that would split a
/// block.
fn narrowed_weight_source(
    vb: &ShardedVarBuilder,
    dim: usize,
    selected: usize,
) -> Result<Option<Arc<dyn QuantMethod>>> {
    let Some(source) = vb.weight_source() else {
        return Ok(None);
    };
    // HQQ has no alignment to give, for it is not cut at all
    let Ok(alignment) = source.shard_alignment(&vb.prefix()) else {
        return Ok(None);
    };
    if dim == 1 && !selected.is_multiple_of(alignment) {
        return Ok(None);
    }
    let first = Shard::Offset {
        dim,
        offset: 0,
        len: selected,
    };
    load_weight_source_linear_shard(first, vb)
}

fn matformer_narrow(
    tensor: Tensor,
    dim: usize,
    original: usize,
    selected: usize,
    context: &str,
) -> Result<Tensor> {
    if selected > original {
        inference_tensor::bail!(
            "{context} selected dimension {selected} exceeds original dimension {original}"
        );
    }
    match tensor.dim(dim)? {
        size if size == original => tensor.narrow(dim, 0, selected)?.contiguous(),
        size if size == selected => Ok(tensor),
        size => inference_tensor::bail!(
            "{context} source dimension {dim} has size {size}, expected {original} or {selected}"
        ),
    }
}

/// This layer has a weight that is parallelized along the input dimension,
/// returning the "full" output dimension.
#[derive(Debug)]
pub struct RowParallelLayer {
    weight: Arc<dyn QuantMethod>,
    bias: Option<Tensor>,
    all_reduce: distributed::SumAllReduce,
}

impl RowParallelLayer {
    #[allow(clippy::new_ret_no_self)]
    pub fn new(
        in_dim: usize,
        out_dim: usize,
        config: &Option<QuantizedConfig>,
        bias: bool,
        comm: &Arc<crate::Comm>,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        let rank = comm.rank();
        let world_size = comm.world_size();
        let shard = shard(1, rank, world_size);
        Self::new_with_lora_spec(
            LoraLinearSpec::row(in_dim, out_dim, shard),
            config,
            bias,
            comm,
            vb,
        )
    }

    #[allow(clippy::new_ret_no_self)]
    pub fn new_with_lora_spec(
        lora_spec: LoraLinearSpec,
        config: &Option<QuantizedConfig>,
        bias: bool,
        comm: &Arc<crate::Comm>,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        let rank = comm.rank();
        let world_size = comm.world_size();
        let shard = shard(1, rank, world_size);
        if lora_spec.row_input_shard() != Some(shard) {
            inference_tensor::bail!(
                "row-parallel layer LoRA spec must use input shard {shard:?}, got {:?}",
                lora_spec.parallelism()
            );
        }
        let in_dim = lora_spec.in_features();
        let out_dim = lora_spec.out_features();

        let base_vb = vb.clone();
        if let Some(weight) = load_weight_source_linear_shard(shard, &base_vb)? {
            let weight = maybe_wrap_dynamic_lora(&base_vb, weight, lora_spec)?;
            let layer = if world_size == 1 {
                // Bias is embedded in the layer when the input dim is not actually sharded.
                weight
            } else {
                // Row-sharded deserializes skip the bias; it must be applied once, post-reduce.
                let bias = if bias {
                    let load_device = crate::weight_source_load_device(&base_vb);
                    base_vb
                        .weight_source()
                        .expect("weight source present")
                        .load_optional_tensor(&format!("{}.bias", base_vb.prefix()), &load_device)?
                } else {
                    None
                };
                Arc::new(Self {
                    weight,
                    bias,
                    all_reduce: distributed::SumAllReduce::new(comm),
                })
            };
            return apply_immediate_isq_sharded(layer, base_vb, Some(shard));
        }

        let vb = if should_apply_immediate_isq(&vb) {
            vb.set_device(Device::Cpu)
        } else {
            vb
        };

        let implied = crate::exl3::implied_config(config, &vb);
        let weight = if let Some(quant_conf) = implied.as_ref().or(config.as_ref()) {
            checkpoint_parallel_linear(in_dim, out_dim, quant_conf, shard, comm, &vb)?
        } else {
            if !vb.contains_tensor("weight") {
                make_dummy_or_error("row_parallel_linear", &vb, &["weight"])?
            } else {
                let weight = vb.get_with_hints((out_dim, in_dim), "weight", shard)?;

                let layer = <UnquantLinear as QuantMethod>::new(QuantMethodConfig::Unquantized(
                    Linear::new(weight, None),
                ))?;
                Arc::new(layer) as Arc<dyn QuantMethod>
            }
        };
        let weight = maybe_wrap_dynamic_lora(&base_vb, weight, lora_spec)?;

        // Handle the case where the layer is dummy (no tensors) during UQFF loading. Deserialize will handle it.
        let bias = if bias && vb.contains_tensor("bias") {
            Some(vb.get((out_dim,), "bias")?)
        } else {
            None
        };

        let this_unquant = Arc::new(Self {
            weight,
            bias,
            all_reduce: distributed::SumAllReduce::new(comm),
        });
        let this: Arc<dyn QuantMethod> =
            apply_immediate_isq_sharded(this_unquant, base_vb, Some(shard))?;
        Ok(this)
    }

    #[allow(clippy::new_ret_no_self)]
    pub fn new_matformer(
        in_dim: usize,
        out_dim: usize,
        orig_intermediate_size: usize,
        config: &Option<QuantizedConfig>,
        bias: bool,
        comm: &Arc<crate::Comm>,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        let rank = comm.rank();
        let world_size = comm.world_size();
        let shard = shard(1, rank, world_size);

        let base_vb = vb.clone();
        if let Some((layer, weight, bias)) = load_weight_source_dense(&base_vb, bias)? {
            if weight.rank() != 2 || weight.dim(0)? != out_dim {
                inference_tensor::bail!(
                    "row-parallel MatFormer source at `{}` has shape {:?}, expected [{out_dim}, {orig_intermediate_size}] or [{out_dim}, {in_dim}]",
                    base_vb.prefix(),
                    weight.dims()
                );
            }
            let lora_spec = LoraLinearSpec::row(in_dim, out_dim, shard);
            if world_size == 1 && weight.dims() == [out_dim, in_dim] {
                return sliced_weight_source(layer, lora_spec, &base_vb);
            }
            if world_size == 1
                && bias.is_none()
                && weight.dims() == [out_dim, orig_intermediate_size]
                && let Some(layer) = narrowed_weight_source(&base_vb, 1, in_dim)?
            {
                return sliced_weight_source(layer, lora_spec, &base_vb);
            }
            let weight = matformer_narrow(
                weight,
                1,
                orig_intermediate_size,
                in_dim,
                "row-parallel MatFormer",
            )?;
            let weight = shard.apply_to(&weight)?.contiguous()?;
            let weight = Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
                Linear::new(weight, None),
            ))?) as Arc<dyn QuantMethod>;
            let weight = maybe_wrap_dynamic_lora(&base_vb, weight, lora_spec)?;
            let layer = Arc::new(Self {
                weight,
                bias,
                all_reduce: distributed::SumAllReduce::new(comm),
            });
            return apply_immediate_isq_sharded(layer, base_vb, None);
        }
        let vb = if should_apply_immediate_isq(&vb) {
            vb.set_device(Device::Cpu)
        } else {
            vb
        };

        if config.is_some() {
            inference_tensor::bail!("Cannot load a matformer layer with a pre-quantized model.");
        }

        let weight = if !vb.contains_tensor("weight") {
            make_dummy_or_error("row_parallel_matformer_linear", &vb, &["weight"])?
        } else {
            let weight = vb
                .get_with_hints(
                    (out_dim, orig_intermediate_size),
                    "weight",
                    Default::default(),
                )?
                .i((.., ..in_dim))?
                .contiguous()?;

            let weight = shard.apply_to(&weight)?;

            let layer = <UnquantLinear as QuantMethod>::new(QuantMethodConfig::Unquantized(
                Linear::new(weight, None),
            ))?;
            Arc::new(layer) as Arc<dyn QuantMethod>
        };
        let weight = maybe_wrap_dynamic_lora(
            &base_vb,
            weight,
            LoraLinearSpec::row(in_dim, out_dim, shard),
        )?;

        // Handle the case where the layer is dummy (no tensors) during UQFF loading. Deserialize will handle it.
        let bias = if bias && vb.contains_tensor("bias") {
            Some(vb.get((out_dim,), "bias")?)
        } else {
            None
        };

        let this_unquant = Arc::new(Self {
            weight,
            bias,
            all_reduce: distributed::SumAllReduce::new(comm),
        });
        let this: Arc<dyn QuantMethod> = apply_immediate_isq_sharded(this_unquant, base_vb, None)?;
        Ok(this)
    }
}

impl QuantMethod for RowParallelLayer {
    fn weight_dims(&self) -> Option<Vec<usize>> {
        self.weight.weight_dims()
    }

    fn new(_method: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized,
    {
        inference_tensor::bail!(
            "RowParallelLayer should not be constructed with `QuantMethod::new`"
        )
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        let mut xs = self.weight.forward_raw(a)?;
        if !self.all_reduce.is_noop() {
            let xs_contiguous = xs.contiguous()?;
            xs = self.all_reduce.sum_all_reduce(&xs_contiguous)?;
        }
        if let Some(bias) = &self.bias {
            xs = xs.broadcast_add(bias)?;
        }
        Ok(xs)
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        let weight = self.weight.add_delta_w(delta)?;
        Ok(Arc::new(Self {
            weight,
            bias: self.bias.clone(),
            all_reduce: self.all_reduce.clone(),
        }))
    }

    fn forward_quantized(&self, a: &QuantizedActivation) -> Result<Tensor> {
        let mut xs = self.weight.forward_quantized(a)?;
        if !self.all_reduce.is_noop() {
            let xs_contiguous = xs.contiguous()?;
            xs = self.all_reduce.sum_all_reduce(&xs_contiguous)?;
        }
        if let Some(bias) = &self.bias {
            xs = xs.broadcast_add(bias)?;
        }
        Ok(xs)
    }

    #[cfg(feature = "cuda")]
    fn try_forward_fused_split_glu(
        &self,
        input: &Tensor,
        split_size: usize,
        activation: crate::GluActivationType,
    ) -> Result<Option<Tensor>> {
        let Some(mut output) = self
            .weight
            .try_forward_fused_split_glu(input, split_size, activation)?
        else {
            return Ok(None);
        };
        if !self.all_reduce.is_noop() {
            output = self.all_reduce.sum_all_reduce(&output.contiguous()?)?;
        }
        if let Some(bias) = &self.bias {
            output = output.broadcast_add(bias)?;
        }
        Ok(Some(output))
    }

    fn unquant_weight_bias(&self) -> Option<(Tensor, Option<Tensor>)> {
        if self.all_reduce.is_noop() {
            self.weight.unquant_weight_bias()
        } else {
            None
        }
    }

    fn has_bias(&self) -> bool {
        self.bias.is_some() || self.weight.has_bias()
    }

    fn get_qtensor(&self) -> Option<Arc<inference_tensor::quantized::QTensor>> {
        if self.all_reduce.is_noop() {
            self.weight.get_qtensor()
        } else {
            None
        }
    }

    #[cfg(all(feature = "cuda", has_marlin_kernels))]
    fn prepare_gguf_affine_raw(
        &self,
        flat_batch: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<bool> {
        if self.all_reduce.is_noop() {
            self.weight
                .prepare_gguf_affine_raw(flat_batch, dtype, device)
        } else {
            Ok(false)
        }
    }

    #[cfg(all(feature = "cuda", has_marlin_kernels))]
    fn try_gguf_affine_forward_raw(&self, a: &Tensor) -> Result<Option<Tensor>> {
        if self.all_reduce.is_noop() {
            self.weight.try_gguf_affine_forward_raw(a)
        } else {
            Ok(None)
        }
    }

    fn afq_inner(&self) -> Option<crate::AfqInner> {
        if self.all_reduce.is_noop() {
            self.weight.afq_inner()
        } else {
            None
        }
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<crate::IsqType>,
        device: inference_tensor::Device,
        n_quantized: &std::sync::atomic::AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        let weight =
            self.weight
                .clone()
                .apply_isq(dtype, device, n_quantized, imatrix_weight, guard)?;
        let bias = match &self.bias {
            Some(b) => {
                let (dtype, device) = weight.dtype_and_device();
                Some(b.to_device(&device)?.to_dtype(dtype)?)
            }
            None => None,
        };
        Ok(Arc::new(Self {
            weight,
            bias,
            all_reduce: self.all_reduce.clone(),
        }))
    }

    fn is_distributed(&self) -> Option<DistributedKind> {
        Some(DistributedKind::RowParallel)
    }

    delegate_to!(weight: dequantize_w, tracking, activations, dynamic_lora);
}

impl QuantizedSerde for RowParallelLayer {
    fn serialize_uqff(&self, prefix: &str, ty: crate::IsqType) -> Result<Vec<crate::UqffTensor>> {
        let mut tensors = self.weight.serialize_uqff(prefix, ty)?;
        if let Some(bias) = &self.bias {
            let bias_key = format!("{prefix}.bias");
            tensors.retain(|tensor| tensor.name() != bias_key);
            tensors.push(crate::UqffTensor::from_tensor(bias_key, bias)?);
        }
        Ok(tensors)
    }

    delegate_to!(weight: serde);
}

#[derive(Debug)]
/// This layer has a weight that is parallelized along the output dimension,
/// taking the "full" input dimension.
pub struct ColumnParallelLayer {
    weight: Arc<dyn QuantMethod>,
    bias: Option<Tensor>,
}

impl ColumnParallelLayer {
    #[allow(clippy::new_ret_no_self)]
    pub fn new_with_shard(
        in_dim: usize,
        out_dim: usize,
        config: &Option<QuantizedConfig>,
        bias: bool,
        comm: &Arc<crate::Comm>,
        shard: Shard,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        let site_key = LoraSiteKey::new(vb.prefix());
        Self::new_with_shard_and_key(in_dim, out_dim, config, bias, comm, shard, vb, site_key)
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_shard_and_key(
        in_dim: usize,
        out_dim: usize,
        config: &Option<QuantizedConfig>,
        bias: bool,
        comm: &Arc<crate::Comm>,
        shard: Shard,
        vb: ShardedVarBuilder,
        site_key: LoraSiteKey,
    ) -> Result<Arc<dyn QuantMethod>> {
        let base_vb = vb.clone();
        if let Some(layer) = load_weight_source_linear_shard(shard, &base_vb)? {
            let layer = maybe_wrap_dynamic_lora_with_key(
                &base_vb,
                layer,
                site_key,
                LoraLinearSpec::column(in_dim, out_dim, shard),
            )?;
            return apply_immediate_isq_sharded(layer, base_vb, Some(shard));
        }

        let vb = if should_apply_immediate_isq(&vb) {
            vb.set_device(Device::Cpu)
        } else {
            vb
        };

        let implied = crate::exl3::implied_config(config, &vb);
        let weight = if let Some(quant_conf) = implied.as_ref().or(config.as_ref()) {
            checkpoint_parallel_linear(in_dim, out_dim, quant_conf, shard, comm, &vb)?
        } else {
            if !vb.contains_tensor("weight") {
                make_dummy_or_error("column_parallel_linear", &vb, &["weight"])?
            } else {
                let weight = vb.get_with_hints((out_dim, in_dim), "weight", shard)?;

                let layer = <UnquantLinear as QuantMethod>::new(QuantMethodConfig::Unquantized(
                    Linear::new(weight, None),
                ))?;
                Arc::new(layer) as Arc<dyn QuantMethod>
            }
        };
        let weight = maybe_wrap_dynamic_lora_with_key(
            &base_vb,
            weight,
            site_key,
            LoraLinearSpec::column(in_dim, out_dim, shard),
        )?;

        // Handle the case where the layer is dummy (no tensors) during UQFF loading. Deserialize will handle it.
        let bias = if bias && vb.contains_tensor("bias") {
            Some(vb.get_with_hints((out_dim,), "bias", shard)?)
        } else {
            None
        };

        let this_unquant = Arc::new(Self { weight, bias });
        let this: Arc<dyn QuantMethod> =
            apply_immediate_isq_sharded(this_unquant, base_vb, Some(shard))?;
        Ok(this)
    }

    #[allow(clippy::new_ret_no_self)]
    pub fn new(
        in_dim: usize,
        out_dim: usize,
        config: &Option<QuantizedConfig>,
        bias: bool,
        comm: &Arc<crate::Comm>,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        let rank = comm.rank();
        let world_size = comm.world_size();
        let shard = shard(0, rank, world_size);

        Self::new_with_shard(in_dim, out_dim, config, bias, comm, shard, vb)
    }

    #[allow(clippy::new_ret_no_self)]
    pub fn new_matformer(
        in_dim: usize,
        out_dim: usize,
        orig_intermediate_size: usize,
        config: &Option<QuantizedConfig>,
        bias: bool,
        comm: &Arc<crate::Comm>,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        let rank = comm.rank();
        let world_size = comm.world_size();
        let shard = shard(0, rank, world_size);

        let base_vb = vb.clone();
        if let Some((layer, weight, bias)) = load_weight_source_dense(&base_vb, bias)? {
            if weight.rank() != 2 || weight.dim(1)? != in_dim {
                inference_tensor::bail!(
                    "column-parallel MatFormer source at `{}` has shape {:?}, expected [{orig_intermediate_size}, {in_dim}] or [{out_dim}, {in_dim}]",
                    base_vb.prefix(),
                    weight.dims()
                );
            }
            let lora_spec = LoraLinearSpec::column(in_dim, out_dim, shard);
            if world_size == 1 && weight.dims() == [out_dim, in_dim] {
                return sliced_weight_source(layer, lora_spec, &base_vb);
            }
            if world_size == 1
                && bias.is_none()
                && weight.dims() == [orig_intermediate_size, in_dim]
                && let Some(layer) = narrowed_weight_source(&base_vb, 0, out_dim)?
            {
                return sliced_weight_source(layer, lora_spec, &base_vb);
            }
            let weight = matformer_narrow(
                weight,
                0,
                orig_intermediate_size,
                out_dim,
                "column-parallel MatFormer",
            )?;
            let weight = shard.apply_to(&weight)?.contiguous()?;
            let bias = bias
                .map(|bias| {
                    matformer_narrow(
                        bias,
                        0,
                        orig_intermediate_size,
                        out_dim,
                        "column-parallel MatFormer bias",
                    )
                })
                .transpose()?
                .map(|bias| shard.apply_to(&bias).and_then(|bias| bias.contiguous()))
                .transpose()?;
            let weight = Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
                Linear::new(weight, None),
            ))?) as Arc<dyn QuantMethod>;
            let weight = maybe_wrap_dynamic_lora(&base_vb, weight, lora_spec)?;
            let layer = Arc::new(Self { weight, bias });
            return apply_immediate_isq_sharded(layer, base_vb, None);
        }
        let vb = if should_apply_immediate_isq(&vb) {
            vb.set_device(Device::Cpu)
        } else {
            vb
        };

        if config.is_some() {
            inference_tensor::bail!("Cannot load a matformer layer with a pre-quantized model.");
        }

        let weight = if !vb.contains_tensor("weight") {
            make_dummy_or_error("column_parallel_matformer_linear", &vb, &["weight"])?
        } else {
            let weight = vb
                .get_with_hints(
                    (orig_intermediate_size, in_dim),
                    "weight",
                    Default::default(),
                )?
                .i((..out_dim, ..))?
                .contiguous()?;

            let weight = shard.apply_to(&weight)?;

            let layer = <UnquantLinear as QuantMethod>::new(QuantMethodConfig::Unquantized(
                Linear::new(weight, None),
            ))?;
            Arc::new(layer) as Arc<dyn QuantMethod>
        };
        let weight = maybe_wrap_dynamic_lora(
            &base_vb,
            weight,
            LoraLinearSpec::column(in_dim, out_dim, shard),
        )?;

        // Handle the case where the layer is dummy (no tensors) during UQFF loading. Deserialize will handle it.
        let bias = if bias && vb.contains_tensor("bias") {
            Some(vb.get_with_hints((out_dim,), "bias", shard)?)
        } else {
            None
        };

        let this_unquant = Arc::new(Self { weight, bias });
        let this: Arc<dyn QuantMethod> = apply_immediate_isq_sharded(this_unquant, base_vb, None)?;
        Ok(this)
    }

    pub fn new_merged(
        in_dim: usize,
        out_dim: usize,
        chunks: usize,
        config: &Option<QuantizedConfig>,
        bias: bool,
        comm: &Arc<crate::Comm>,
        vb: ShardedVarBuilder,
    ) -> Result<Vec<Arc<dyn QuantMethod>>> {
        let mut vec_layers = Vec::<Arc<dyn QuantMethod>>::new();
        for chunk_idx in 0..chunks {
            let site_key = LoraSiteKey::with_slice(vb.prefix(), chunk_idx, chunks)?;
            let layer = ColumnParallelLayer::new_with_shard_and_key(
                in_dim,
                out_dim,
                config,
                bias,
                comm,
                shard(
                    0,
                    chunk_idx * comm.world_size() + comm.rank(),
                    chunks * comm.world_size(),
                ),
                vb.clone(),
                site_key,
            )?;
            vec_layers.push(layer);
        }
        Ok(vec_layers)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_packed(
        in_dim: usize,
        out_dims: &[usize],
        names: &[&str],
        config: &Option<QuantizedConfig>,
        bias: bool,
        comm: &Arc<crate::Comm>,
        shards: Option<&[Shard]>,
        vb: ShardedVarBuilder,
    ) -> Result<Option<PackedColumnParallel>> {
        let output_layouts = out_dims
            .iter()
            .map(|&rows| PackedOutputLayout::identity(rows))
            .collect::<Vec<_>>();
        Self::new_packed_with_output_layouts(
            in_dim,
            out_dims,
            names,
            &output_layouts,
            config,
            bias,
            comm,
            shards,
            vb,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_packed_with_output_layouts(
        in_dim: usize,
        out_dims: &[usize],
        names: &[&str],
        output_layouts: &[PackedOutputLayout],
        config: &Option<QuantizedConfig>,
        bias: bool,
        comm: &Arc<crate::Comm>,
        shards: Option<&[Shard]>,
        vb: ShardedVarBuilder,
    ) -> Result<Option<PackedColumnParallel>> {
        if bias {
            return Ok(None);
        }
        if output_layouts.len() != names.len() {
            inference_tensor::bail!(
                "packed projection output layout count does not match projection count"
            );
        }
        let default_shard = shard(0, comm.rank(), comm.world_size());
        if shards.is_some_and(|shards| shards.len() != names.len()) {
            inference_tensor::bail!(
                "packed projection shard count does not match projection count"
            );
        }
        let shards = (0..names.len())
            .map(|i| shards.map_or(default_shard, |shards| shards[i]))
            .collect::<Vec<_>>();
        let Some(loaded) = load_packed_weights(
            in_dim,
            out_dims,
            names,
            config,
            &shards,
            output_layouts,
            vb.clone(),
        )?
        else {
            return Ok(None);
        };

        let mut constituents = Vec::with_capacity(loaded.constituents.len());
        for ((((name, &out_dim), &shard), layout), weight) in names
            .iter()
            .zip(out_dims)
            .zip(&shards)
            .zip(output_layouts)
            .zip(loaded.constituents)
        {
            let vb_n = vb.pp(name);
            let mut lora_spec = LoraLinearSpec::column(in_dim, out_dim, shard);
            if !layout.is_identity() {
                lora_spec = lora_spec
                    .with_output_runtime_to_canonical(layout.runtime_to_canonical.clone())?;
            }
            let wrapped = maybe_wrap_dynamic_lora_with_key(
                &vb_n,
                weight,
                LoraSiteKey::new(vb_n.prefix()),
                lora_spec,
            )?;
            constituents.push(Arc::new(Self {
                weight: wrapped,
                bias: None,
            }) as Arc<dyn QuantMethod>);
        }
        Ok(Some(PackedLinear {
            packed: loaded.packed,
            constituents,
            rows_per_rank: loaded.rows,
        }))
    }

    /// Like `new_packed` for a checkpoint that already stores the projections fused in one
    /// tensor of `chunks` equal chunks (e.g. `gate_up_proj`): the fused tensor is loaded once and
    /// becomes the sole owner, constituents are chunk views. Single-rank only; tensor-parallel
    /// runs keep the sharded `new_merged` path.
    pub fn new_packed_from_fused(
        in_dim: usize,
        out_dim: usize,
        chunks: usize,
        config: &Option<QuantizedConfig>,
        comm: &Arc<crate::Comm>,
        vb: ShardedVarBuilder,
    ) -> Result<Option<PackedColumnParallel>> {
        if config.is_some() || crate::get_immediate_isq().is_some() || comm.world_size() != 1 {
            return Ok(None);
        }
        if should_apply_immediate_isq(&vb)
            || load_weight_source_linear_shard(Shard::default(), &vb)?.is_some()
            || !vb.contains_tensor("weight")
        {
            return Ok(None);
        }
        let packed_weight = vb.get_with_hints((out_dim, in_dim), "weight", Shard::default())?;
        let packed = Arc::new(<UnquantLinear as QuantMethod>::new(
            QuantMethodConfig::Unquantized(Linear::new(packed_weight.clone(), None)),
        )?) as Arc<dyn QuantMethod>;

        let rows = out_dim / chunks;
        let mut constituents = Vec::with_capacity(chunks);
        for chunk_idx in 0..chunks {
            let view = packed_weight.narrow(0, chunk_idx * rows, rows)?;
            let view_linear = Arc::new(<UnquantLinear as QuantMethod>::new(
                QuantMethodConfig::Unquantized(Linear::new(view, None)),
            )?) as Arc<dyn QuantMethod>;
            let wrapped = maybe_wrap_dynamic_lora_with_key(
                &vb,
                view_linear,
                LoraSiteKey::with_slice(vb.prefix(), chunk_idx, chunks)?,
                LoraLinearSpec::column(in_dim, out_dim, shard(0, chunk_idx, chunks)),
            )?;
            constituents.push(Arc::new(Self {
                weight: wrapped,
                bias: None,
            }) as Arc<dyn QuantMethod>);
        }
        Ok(Some(PackedLinear {
            packed,
            constituents,
            rows_per_rank: vec![rows; chunks],
        }))
    }
}

pub struct PackedLinear {
    pub packed: Arc<dyn QuantMethod>,
    pub constituents: Vec<Arc<dyn QuantMethod>>,
    pub rows_per_rank: Vec<usize>,
}

pub type PackedColumnParallel = PackedLinear;

impl QuantMethod for ColumnParallelLayer {
    fn weight_dims(&self) -> Option<Vec<usize>> {
        self.weight.weight_dims()
    }

    #[cfg(feature = "cuda")]
    fn exl3_layer(&self) -> Option<&crate::exl3::Exl3Layer> {
        self.bias
            .is_none()
            .then(|| self.weight.exl3_layer())
            .flatten()
    }

    fn new(_method: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized,
    {
        inference_tensor::bail!(
            "ColumnParallelLayer should not be constructed with `QuantMethod::new`"
        )
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        let mut xs = self.weight.forward_raw(a)?;
        if let Some(bias) = &self.bias {
            xs = xs.broadcast_add(bias)?;
        }
        Ok(xs)
    }

    fn gather_forward_raw(&self, a: &Tensor, indices: &Tensor) -> Result<Tensor> {
        let mut xs = self.weight.gather_forward_raw(a, indices)?;
        if let Some(bias) = &self.bias {
            xs = xs.broadcast_add(bias)?;
        }
        Ok(xs)
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        let weight = self.weight.add_delta_w(delta)?;
        Ok(Arc::new(Self {
            weight,
            bias: self.bias.clone(),
        }))
    }

    fn forward_quantized(&self, a: &QuantizedActivation) -> Result<Tensor> {
        let mut xs = self.weight.forward_quantized(a)?;
        if let Some(bias) = &self.bias {
            xs = xs.broadcast_add(bias)?;
        }
        Ok(xs)
    }

    #[cfg(feature = "cuda")]
    fn try_forward_fused_split_glu(
        &self,
        input: &Tensor,
        split_size: usize,
        activation: crate::GluActivationType,
    ) -> Result<Option<Tensor>> {
        let Some(mut output) = self
            .weight
            .try_forward_fused_split_glu(input, split_size, activation)?
        else {
            return Ok(None);
        };
        if let Some(bias) = &self.bias {
            output = output.broadcast_add(bias)?;
        }
        Ok(Some(output))
    }

    fn has_bias(&self) -> bool {
        self.bias.is_some() || self.weight.has_bias()
    }

    fn vulkan_block_weight(&self) -> Option<inference_tensor::vulkan::BlockWeight> {
        self.bias
            .is_none()
            .then(|| self.weight.vulkan_block_weight())
            .flatten()
    }

    fn vulkan_output_scale(&self) -> f32 {
        self.weight.vulkan_output_scale()
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<crate::IsqType>,
        device: inference_tensor::Device,
        n_quantized: &std::sync::atomic::AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        let weight =
            self.weight
                .clone()
                .apply_isq(dtype, device, n_quantized, imatrix_weight, guard)?;
        let bias = match &self.bias {
            Some(b) => {
                let (dtype, device) = weight.dtype_and_device();
                Some(b.to_device(&device)?.to_dtype(dtype)?)
            }
            None => None,
        };
        Ok(Arc::new(Self { weight, bias }))
    }

    fn is_distributed(&self) -> Option<DistributedKind> {
        Some(DistributedKind::ColumnParallel)
    }

    delegate_to!(
        weight:
        dequantize_w, tracking, activations, unquant_weight_bias, dynamic_lora, raw_weights
    );
}

impl QuantizedSerde for ColumnParallelLayer {
    fn serialize_uqff(&self, prefix: &str, ty: crate::IsqType) -> Result<Vec<crate::UqffTensor>> {
        let mut tensors = self.weight.serialize_uqff(prefix, ty)?;
        if let Some(bias) = &self.bias {
            let bias_key = format!("{prefix}.bias");
            tensors.retain(|tensor| tensor.name() != bias_key);
            tensors.push(crate::UqffTensor::from_tensor(bias_key, bias)?);
        }
        Ok(tensors)
    }

    delegate_to!(weight: serde);
}

#[derive(Debug)]
/// This layer has no parallelization
pub struct ReplicatedLayer(Arc<dyn QuantMethod>);

impl ReplicatedLayer {
    pub fn from_linear(lin: Linear, vb: ShardedVarBuilder) -> Result<Arc<dyn QuantMethod>> {
        let (out_dim, in_dim) = lin.weight().dims2()?;
        let spec = LoraLinearSpec::replicated(in_dim, out_dim);
        if let Some(layer) = load_weight_source_linear(&vb)? {
            let layer = maybe_wrap_dynamic_lora(&vb, layer, spec)?;
            return apply_immediate_isq_sharded(layer, vb, Some(Shard::default()));
        }

        let dev = lin.weight().device().clone();
        let vb = vb.set_device(dev.clone());
        let lin = if should_apply_immediate_isq(&vb) && !dev.is_cpu() {
            Linear::new(
                lin.weight().to_device(&Device::Cpu)?,
                lin.bias()
                    .map(|bias| bias.to_device(&Device::Cpu))
                    .transpose()?,
            )
        } else {
            lin
        };
        let layer: Arc<dyn QuantMethod> =
            Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(lin))?);
        let layer = maybe_wrap_dynamic_lora(&vb, layer, spec)?;
        apply_immediate_isq_sharded(layer, vb, None)
    }

    #[allow(clippy::new_ret_no_self)]
    pub fn new(
        in_dim: usize,
        out_dim: usize,
        config: &Option<QuantizedConfig>,
        bias: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        Self::new_with_lora_spec(
            LoraLinearSpec::replicated(in_dim, out_dim),
            config,
            bias,
            vb,
        )
    }

    #[allow(clippy::new_ret_no_self)]
    pub fn new_with_lora_spec(
        lora_spec: LoraLinearSpec,
        config: &Option<QuantizedConfig>,
        bias: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        if !lora_spec.is_replicated() {
            inference_tensor::bail!(
                "replicated layer LoRA spec must use replicated parallelism, got {:?}",
                lora_spec.parallelism()
            );
        }
        let in_dim = lora_spec.in_features();
        let out_dim = lora_spec.out_features();
        let base_vb = vb.clone();
        if let Some(layer) = load_weight_source_linear(&base_vb)? {
            let layer = maybe_wrap_dynamic_lora(&base_vb, layer, lora_spec)?;
            return apply_immediate_isq_sharded(layer, base_vb, Some(Shard::default()));
        }

        let vb = if should_apply_immediate_isq(&vb) {
            vb.set_device(Device::Cpu)
        } else {
            vb
        };

        let implied = crate::exl3::implied_config(config, &vb);
        let layer = if let Some(quant_conf) = implied.as_ref().or(config.as_ref()) {
            checkpoint_linear(in_dim, out_dim, quant_conf, bias, Shard::default(), &vb)?
        } else {
            if !vb.contains_tensor("weight") {
                make_dummy_or_error("replicated_linear", &vb, &["weight"])?
            } else {
                let weight = vb.get_with_hints((out_dim, in_dim), "weight", Default::default())?;

                let bias = if bias {
                    Some(vb.get_with_hints((out_dim,), "bias", Default::default())?)
                } else {
                    None
                };
                let layer = <UnquantLinear as QuantMethod>::new(QuantMethodConfig::Unquantized(
                    Linear::new(weight, bias),
                ))?;
                Arc::new(layer) as Arc<dyn QuantMethod>
            }
        };
        let layer = maybe_wrap_dynamic_lora(&base_vb, layer, lora_spec)?;

        let this_unquant = Arc::new(Self(layer));
        let this: Arc<dyn QuantMethod> =
            apply_immediate_isq_sharded(this_unquant, base_vb, Some(crate::Shard::default()))?;
        Ok(this)
    }

    pub fn new_packed(
        lora_specs: &[LoraLinearSpec],
        names: &[&str],
        config: &Option<QuantizedConfig>,
        bias: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Option<PackedLinear>> {
        let output_layouts = lora_specs
            .iter()
            .map(|spec| PackedOutputLayout::identity(spec.out_features()))
            .collect::<Vec<_>>();
        Self::new_packed_with_output_layouts(lora_specs, names, &output_layouts, config, bias, vb)
    }

    pub fn new_packed_with_output_layouts(
        lora_specs: &[LoraLinearSpec],
        names: &[&str],
        output_layouts: &[PackedOutputLayout],
        config: &Option<QuantizedConfig>,
        bias: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Option<PackedLinear>> {
        if bias || lora_specs.is_empty() || lora_specs.len() != names.len() {
            return Ok(None);
        }
        if output_layouts.len() != names.len() {
            inference_tensor::bail!(
                "packed projection output layout count does not match projection count"
            );
        }
        let in_dim = lora_specs[0].in_features();
        if lora_specs
            .iter()
            .any(|spec| !spec.is_replicated() || spec.in_features() != in_dim)
        {
            inference_tensor::bail!(
                "packed replicated projections must share an input dimension and replicated layout"
            );
        }
        let out_dims = lora_specs
            .iter()
            .map(LoraLinearSpec::out_features)
            .collect::<Vec<_>>();
        let shards = vec![Shard::default(); names.len()];
        let Some(loaded) = load_packed_weights(
            in_dim,
            &out_dims,
            names,
            config,
            &shards,
            output_layouts,
            vb.clone(),
        )?
        else {
            return Ok(None);
        };

        let mut constituents = Vec::with_capacity(loaded.constituents.len());
        for (((name, spec), layout), weight) in names
            .iter()
            .zip(lora_specs)
            .zip(output_layouts)
            .zip(loaded.constituents)
        {
            let vb_n = vb.pp(name);
            let mut spec = spec.clone();
            if !layout.is_identity() {
                spec =
                    spec.with_output_runtime_to_canonical(layout.runtime_to_canonical.clone())?;
            }
            let wrapped = maybe_wrap_dynamic_lora_with_key(
                &vb_n,
                weight,
                LoraSiteKey::new(vb_n.prefix()),
                spec,
            )?;
            constituents.push(Arc::new(Self(wrapped)) as Arc<dyn QuantMethod>);
        }
        Ok(Some(PackedLinear {
            packed: loaded.packed,
            constituents,
            rows_per_rank: loaded.rows,
        }))
    }

    /// A `[rows, cols]` table whose columns are `layers` groups side by side, with the `kept` groups alone, quantized as
    /// the load asks once it is cut.
    pub fn new_matformer_columns(
        rows: usize,
        cols: usize,
        kept: &Tensor,
        layers: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        if !cols.is_multiple_of(layers) {
            inference_tensor::bail!(
                "{cols} MatFormer columns are not divisible by {layers} layers"
            );
        }
        let width = cols / layers;
        let sliced = kept.elem_count() * width;
        let spec = LoraLinearSpec::replicated(sliced, rows);
        let weight = match load_weight_source_linear(&vb)? {
            Some(layer) => {
                let dims = layer
                    .get_qtensor()
                    .map(|weight| weight.shape().dims().to_vec())
                    .or_else(|| layer.weight_dims());
                if dims.is_some_and(|dims| dims == [rows, sliced]) {
                    return sliced_weight_source(layer, spec, &vb);
                }
                let weight = layer.dequantize_w()?.to_dtype(vb.dtype())?;
                if weight.dims() == [rows, sliced] {
                    return sliced_weight_source(layer, spec, &vb);
                }
                weight
            }
            None => {
                let vb = match should_apply_immediate_isq(&vb) {
                    true => vb.clone().set_device(Device::Cpu),
                    false => vb.clone(),
                };
                let cols = match vb.tensor_shape("weight") {
                    Some(&[_, stored]) if stored == sliced => sliced,
                    _ => cols,
                };
                vb.get_with_hints((rows, cols), "weight", Default::default())?
            }
        };
        let weight = match weight.dims2()? {
            (_, stored) if stored == sliced => weight,
            _ => weight
                .reshape((rows, layers, width))?
                .index_select(&kept.to_device(weight.device())?, 1)?
                .reshape((rows, sliced))?
                .contiguous()?,
        };
        let layer = UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(weight, None)))?;
        let layer = maybe_wrap_dynamic_lora(&vb, Arc::new(layer), spec)?;
        apply_immediate_isq_sharded(layer, vb, None)
    }

    #[allow(clippy::new_ret_no_self)]
    pub fn new_layers_matformer_indices(
        in_dim: usize,
        out_dim: usize,
        kept_layers_indices: Option<&Tensor>,
        orig_num_hidden_layers: usize,
        config: &Option<QuantizedConfig>,
        bias: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        let base_vb = vb.clone();
        if let Some((layer, mut weight, mut bias_tensor)) =
            load_weight_source_dense(&base_vb, bias)?
        {
            if weight.rank() != 2 || weight.dim(1)? != in_dim {
                inference_tensor::bail!(
                    "replicated MatFormer source at `{}` has shape {:?}, expected [{out_dim}, {in_dim}]",
                    base_vb.prefix(),
                    weight.dims()
                );
            }
            let kept_layers =
                kept_layers_indices.map_or(orig_num_hidden_layers, Tensor::elem_count);
            if !out_dim.is_multiple_of(orig_num_hidden_layers) {
                inference_tensor::bail!(
                    "replicated MatFormer output dimension {out_dim} is not divisible by {orig_num_hidden_layers} layers"
                );
            }
            let per_layer = out_dim / orig_num_hidden_layers;
            let selected_out = kept_layers * per_layer;
            let size = weight.dim(0)?;
            if size == selected_out {
                let lora_spec = LoraLinearSpec::replicated(in_dim, selected_out);
                return sliced_weight_source(layer, lora_spec, &base_vb);
            }
            let Some(kept_layers_indices) = kept_layers_indices.filter(|_| size == out_dim) else {
                inference_tensor::bail!(
                    "replicated MatFormer source output has size {size}, expected {out_dim} or {selected_out}"
                );
            };
            weight = weight
                .reshape((orig_num_hidden_layers, per_layer, in_dim))?
                .index_select(&kept_layers_indices.to_device(weight.device())?, 0)?
                .reshape((selected_out, in_dim))?
                .contiguous()?;
            bias_tensor = bias_tensor
                .map(|bias| -> Result<Tensor> {
                    bias.reshape((orig_num_hidden_layers, per_layer))?
                        .index_select(&kept_layers_indices.to_device(bias.device())?, 0)?
                        .reshape(selected_out)?
                        .contiguous()
                })
                .transpose()?;
            let layer = Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
                Linear::new(weight, bias_tensor),
            ))?) as Arc<dyn QuantMethod>;
            let layer = maybe_wrap_dynamic_lora(
                &base_vb,
                layer,
                LoraLinearSpec::replicated(in_dim, selected_out),
            )?;
            let layer = Arc::new(Self(layer));
            return apply_immediate_isq_sharded(layer, base_vb, None);
        }
        let vb = if should_apply_immediate_isq(&vb) {
            vb.set_device(Device::Cpu)
        } else {
            vb
        };

        let implied = crate::exl3::implied_config(config, &vb);
        let layer = if let Some(quant_conf) = implied.as_ref().or(config.as_ref()) {
            if kept_layers_indices.is_some() {
                inference_tensor::bail!(
                    "Cannot load a matformer layer with a pre-quantized model."
                );
            }

            checkpoint_linear(in_dim, out_dim, quant_conf, bias, Shard::default(), &vb)?
        } else {
            if !vb.contains_tensor("weight") {
                make_dummy_or_error("replicated_matformer_linear", &vb, &["weight"])?
            } else {
                let mut weight =
                    vb.get_with_hints((out_dim, in_dim), "weight", Default::default())?;

                if let Some(kept_layers_indices) = &kept_layers_indices {
                    let weight_reshaped = weight.reshape((
                        orig_num_hidden_layers,
                        weight.dim(0)? / orig_num_hidden_layers,
                        weight.dim(1)?,
                    ))?;

                    weight = weight_reshaped
                        .index_select(&kept_layers_indices.to_device(weight.device())?, 0)?
                        .reshape(((), weight_reshaped.dim(D::Minus1)?))?
                        .contiguous()?;
                }

                let bias = if bias {
                    Some(vb.get_with_hints((out_dim,), "bias", Default::default())?)
                } else {
                    None
                };
                let layer = <UnquantLinear as QuantMethod>::new(QuantMethodConfig::Unquantized(
                    Linear::new(weight, bias),
                ))?;
                Arc::new(layer) as Arc<dyn QuantMethod>
            }
        };
        let layer =
            maybe_wrap_dynamic_lora(&base_vb, layer, LoraLinearSpec::replicated(in_dim, out_dim))?;

        let this_unquant = Arc::new(Self(layer));
        let this: Arc<dyn QuantMethod> = apply_immediate_isq_sharded(this_unquant, base_vb, None)?;
        Ok(this)
    }
}

impl QuantMethod for ReplicatedLayer {
    fn weight_dims(&self) -> Option<Vec<usize>> {
        self.0.weight_dims()
    }

    #[cfg(feature = "cuda")]
    fn exl3_layer(&self) -> Option<&crate::exl3::Exl3Layer> {
        self.0.exl3_layer()
    }

    fn new(_method: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized,
    {
        inference_tensor::bail!("ReplicatedLayer should not be constructed with `QuantMethod::new`")
    }

    fn is_distributed(&self) -> Option<DistributedKind> {
        Some(DistributedKind::Replicated)
    }

    delegate_to!(
        0:
        forward_raw, embedding_forward, embedding_forward_raw, add_delta_w, dequantize_w, tracking, activations,
        forward_quantized, try_forward_fused_split_glu, unquant_weight_bias, dynamic_lora, has_bias,
        raw_weights, apply_isq, to_mapped_host
    );
}

impl QuantizedSerde for ReplicatedLayer {
    delegate_to!(0: serde, serialize_uqff);
}

struct CheckpointExpertLoad<'a> {
    config: &'a QuantizedConfig,
    experts_vb: &'a ShardedVarBuilder,
    num_experts: usize,
}

/// One projection of a checkpoint's experts as a stack of GGUF blocks `[experts, rows, cols]`, one expert after another,
/// with each expert's output scale where the format has one.
pub struct CheckpointExpertStack {
    pub ty: crate::GgufType,
    pub dims: [usize; 3],
    pub bytes: Vec<u8>,
    pub scales: Option<Vec<f32>>,
}

/// A checkpoint's NVFP4, MXFP4 or packed int4 experts under `experts_vb` (`<expert>.<projection>`) as stacks of llama.cpp
/// blocks, one for each of `names` (down's last), for a device to hold in host memory; None for other formats.
pub fn checkpoint_expert_stacks(
    config: &QuantizedConfig,
    experts_vb: &ShardedVarBuilder,
    num_experts: usize,
    hidden_size: usize,
    intermediate_size: usize,
    names: &[&str],
) -> Result<Option<Vec<CheckpointExpertStack>>> {
    use crate::fp8_config::CheckpointLinearSpec;

    let loader = CheckpointExpertLoad {
        config,
        experts_vb,
        num_experts,
    };
    let mut stacks = Vec::with_capacity(names.len());
    for (i, &name) in names.iter().enumerate() {
        let (in_dim, out_dim) = if i + 1 == names.len() {
            (intermediate_size, hidden_size)
        } else {
            (hidden_size, intermediate_size)
        };
        let (builders, spec) = loader.resolve(name)?;
        let (ty, bytes, scales) = match spec {
            Some(CheckpointLinearSpec::Nvfp4(spec)) => {
                let Some((bytes, scales)) = crate::nvfp4::Nvfp4Layer::gguf_block_expert_bytes(
                    in_dim, out_dim, spec, &builders,
                )?
                else {
                    return Ok(None);
                };
                (crate::GgufType::Nvfp4, bytes, Some(scales))
            }
            Some(CheckpointLinearSpec::PackedInt4) => (
                crate::GgufType::Q4_0,
                crate::packed_int4::expert_blocks(in_dim, out_dim, &builders)?,
                None,
            ),
            Some(CheckpointLinearSpec::Mxfp4(names)) => {
                let Some(bytes) =
                    crate::mxfp4::MXFP4Layer::expert_blocks(in_dim, out_dim, names, &builders)?
                else {
                    return Ok(None);
                };
                (crate::GgufType::Mxfp4, bytes, None)
            }
            _ => return Ok(None),
        };
        stacks.push(CheckpointExpertStack {
            ty,
            dims: [num_experts, out_dim, in_dim],
            bytes,
            scales,
        });
    }
    Ok(Some(stacks))
}

/// Ungated checkpoint experts under `experts_vb` as their `[up, down]` layers, kept in the checkpoint's format.
pub fn checkpoint_ungated_experts(
    config: &QuantizedConfig,
    experts_vb: &ShardedVarBuilder,
    num_experts: usize,
    [hidden_size, intermediate_size]: [usize; 2],
    [up, down]: [&str; 2],
) -> Result<[Arc<dyn QuantMethod>; 2]> {
    let loader = CheckpointExpertLoad {
        config,
        experts_vb,
        num_experts,
    };
    Ok([
        loader.projection(hidden_size, intermediate_size, up)?,
        loader.projection(intermediate_size, hidden_size, down)?,
    ])
}

impl CheckpointExpertLoad<'_> {
    // each expert's builder for projection `name`, and the spec they share
    fn resolve(
        &self,
        name: &str,
    ) -> Result<(
        Vec<ShardedVarBuilder>,
        Option<crate::fp8_config::CheckpointLinearSpec>,
    )> {
        let builders = (0..self.num_experts)
            .map(|expert| self.experts_vb.pp(expert).pp(name))
            .collect::<Vec<_>>();
        let specs = builders
            .iter()
            .map(|vb| self.config.resolve_checkpoint(&vb.prefix()))
            .collect::<Result<Vec<_>>>()?;
        let Some(first) = specs.first().cloned() else {
            inference_tensor::bail!("Checkpoint expert loading requires at least one expert");
        };
        if specs.iter().any(|spec| *spec != first) {
            inference_tensor::bail!(
                "Checkpoint experts at `{}.*.{name}` require the same quantization format and activation scheme within each projection",
                self.experts_vb.prefix()
            );
        }
        Ok((builders, first))
    }

    fn projection(
        &self,
        in_dim: usize,
        out_dim: usize,
        name: &str,
    ) -> Result<Arc<dyn QuantMethod>> {
        use crate::fp8_config::{
            CheckpointLinearSpec, Fp8ActivationMode, Fp8Storage, Fp8WeightScaleLayout,
        };

        let (builders, first) = self.resolve(name)?;
        let first = &first;
        match first {
            Some(CheckpointLinearSpec::Mxfp4(names)) => {
                crate::mxfp4::MXFP4Layer::checkpoint_experts(
                    in_dim,
                    out_dim,
                    *names,
                    &builders,
                    self.experts_vb.device(),
                )
            }
            Some(CheckpointLinearSpec::PackedInt4) => {
                crate::packed_int4::experts(in_dim, out_dim, &builders, self.experts_vb.device())
            }
            Some(CheckpointLinearSpec::Nvfp4(spec)) => {
                if let Some(stack) = crate::nvfp4::Nvfp4Layer::gguf_block_experts(
                    in_dim,
                    out_dim,
                    *spec,
                    &builders,
                    self.experts_vb.device(),
                )? {
                    return Ok(stack);
                }
                let layers = builders
                    .into_iter()
                    .map(|vb| {
                        crate::nvfp4::Nvfp4Layer::load(
                            in_dim,
                            out_dim,
                            *spec,
                            false,
                            Shard::default(),
                            vb,
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Arc::new(crate::nvfp4::Nvfp4Layer::stack(layers)?))
            }
            Some(CheckpointLinearSpec::Fp8(spec)) => {
                let mut weights = Vec::with_capacity(self.num_experts);
                let mut scales = Vec::with_capacity(self.num_experts);
                for vb in builders {
                    let scale_name = spec.scale_names.weight_name(&vb)?;
                    let scale_shape = vb
                        .tensor_shape(scale_name)
                        .map(<[usize]>::to_vec)
                        .unwrap_or(spec.weight_scale.logical_shape([out_dim, in_dim])?);
                    weights.push(vb.get_with_hints_dtype(
                        (out_dim, in_dim),
                        "weight",
                        Shard::default(),
                        DType::F8E4M3,
                    )?);
                    scales.push(spec.weight_scale.normalize(
                        vb.get_with_hints_dtype(
                            scale_shape,
                            scale_name,
                            Shard::default(),
                            DType::F32,
                        )?,
                        [out_dim, in_dim],
                    )?);
                }
                let weights = Tensor::stack(&weights, 0)?;
                let scales = Tensor::stack(&scales, 0)?;
                let dtype = self.experts_vb.dtype();
                let Fp8WeightScaleLayout::Block(block_size) = spec.weight_scale else {
                    // as the linears of such a checkpoint, whatever its activation scheme
                    let scales = scales.reshape((self.num_experts, (), 1))?;
                    let layer = row_scaled_fp8_moe(weights, &scales, dtype)?;
                    return match Fp8Storage::for_device(self.experts_vb.device(), in_dim) {
                        Fp8Storage::Native => Ok(layer),
                        Fp8Storage::Dequantized => Ok(Arc::new(UnquantLinear::new(
                            QuantMethodConfig::Unquantized(Linear::new(
                                layer.dequantize_w()?,
                                None,
                            )),
                        )?)),
                    };
                };
                let activation_scheme = match spec.activation {
                    Fp8ActivationMode::None => None,
                    Fp8ActivationMode::DynamicBlock(_) => Some(crate::Fp8ActivationScheme::Dynamic),
                    _ => inference_tensor::bail!(
                        "Checkpoint FP8 experts at `{}.*.{name}` do not support {:?} activation quantization",
                        self.experts_vb.prefix(),
                        spec.activation
                    ),
                };
                blockwise_fp8_moe(
                    weights,
                    scales,
                    block_size.to_vec(),
                    activation_scheme,
                    dtype,
                )
            }
            None => {
                for vb in &builders {
                    crate::fp8_config::reject_excluded_scale(self.config, vb)?;
                }
                let weights = builders
                    .iter()
                    .map(|vb| {
                        crate::fp8_config::require_plain_weight(vb)?;
                        vb.get((out_dim, in_dim), "weight")
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Arc::new(UnquantLinear::new(
                    QuantMethodConfig::Unquantized(Linear::new(Tensor::stack(&weights, 0)?, None)),
                )?))
            }
        }
    }
}

const FUSED_GATE_UP: &str = "gate_up_proj";
const FUSED_DOWN: &str = "down_proj";

fn stacked_scale_name(projection: &str) -> String {
    format!("{projection}_scale_inv")
}

/// Whether the experts under `vb` are stacked FP8 codes, whose scales sit beside them.
pub fn has_stacked_fp8_experts(vb: &ShardedVarBuilder) -> bool {
    vb.contains_tensor(&stacked_scale_name(FUSED_GATE_UP))
}

/// One stacked FP8 projection as `[experts, rows, columns]` with its scale per block and the blocks' size.
fn stacked_fp8_projection(
    vb: &ShardedVarBuilder,
    name: &str,
    (experts, rows, columns): (usize, usize, usize),
    transposed: bool,
) -> Result<(Tensor, Tensor, [usize; 2])> {
    let scale_name = stacked_scale_name(name);
    let Some(&[_, scale_rows, scale_columns]) = vb.tensor_shape(&scale_name) else {
        inference_tensor::bail!("`{}.{name}` has no scale per block", vb.prefix());
    };
    let (stored, blocks) = match transposed {
        true => ((experts, columns, rows), (scale_columns, scale_rows)),
        false => ((experts, rows, columns), (scale_rows, scale_columns)),
    };
    let read = |name: &str, shape: (usize, usize, usize), dtype: DType| {
        let tensor = vb.get_with_hints_dtype(shape, name, Default::default(), dtype)?;
        match transposed {
            true => tensor.transpose(1, 2)?.contiguous(),
            false => Ok(tensor),
        }
    };
    if !rows.is_multiple_of(blocks.0) || !columns.is_multiple_of(blocks.1) {
        inference_tensor::bail!(
            "`{}.{name}` of {rows}x{columns} has {}x{} scales",
            vb.prefix(),
            blocks.0,
            blocks.1
        );
    }
    Ok((
        read(name, stored, DType::F8E4M3)?,
        read(
            &scale_name,
            (experts, scale_rows, scale_columns),
            DType::F32,
        )?,
        [rows / blocks.0, columns / blocks.1],
    ))
}

/// The gate, up and down projections of stacked FP8 experts of `(experts, hidden, intermediate)`.
fn stacked_fp8_experts(
    config: &QuantizedConfig,
    vb: &ShardedVarBuilder,
    (experts, hidden, inter): (usize, usize, usize),
) -> Result<[Arc<dyn QuantMethod>; 3]> {
    let QuantizedConfig::Fp8 {
        activation_scheme, ..
    } = config
    else {
        inference_tensor::bail!("Unexpected quantization config.")
    };
    // the fused projection of a wide expert is square, so only this one tells the orientation
    let transposed = match vb.tensor_shape(FUSED_DOWN) {
        Some(shape) if shape == [experts, hidden, inter] => false,
        Some(shape) if shape == [experts, inter, hidden] => true,
        shape => inference_tensor::bail!("`{}.{FUSED_DOWN}` is {shape:?}", vb.prefix()),
    };
    let (gate_up, gate_up_scale, block) =
        stacked_fp8_projection(vb, FUSED_GATE_UP, (experts, 2 * inter, hidden), transposed)?;
    let (down, down_scale, down_block) =
        stacked_fp8_projection(vb, FUSED_DOWN, (experts, hidden, inter), transposed)?;
    let layer = |weight: Tensor, scale: Tensor, block: [usize; 2]| {
        let scheme = *activation_scheme;
        blockwise_fp8_moe(weight, scale, block.to_vec(), scheme, vb.dtype())
    };
    let half = |second: usize| {
        let weight = gate_up.narrow(1, second * inter, inter)?.contiguous()?;
        // a block that spans both halves gives them one scale
        if block[0] > inter {
            return layer(weight, gate_up_scale.clone(), [inter, block[1]]);
        }
        let rows = inter / block[0];
        let scale = gate_up_scale.narrow(1, second * rows, rows)?;
        layer(weight, scale.contiguous()?, block)
    };
    Ok([half(0)?, half(1)?, layer(down, down_scale, down_block)?])
}

#[derive(Debug)]
pub struct PreQuantizedExperts {
    pub fused_gate_proj: Arc<dyn QuantMethod>,
    pub fused_up_proj: Arc<dyn QuantMethod>,
    pub fused_down_proj: Arc<dyn QuantMethod>,
}

impl PreQuantizedExperts {
    pub fn new(
        hidden_size: usize,
        moe_intermediate_size: usize,
        num_experts: usize,
        quantization_config: &Option<QuantizedConfig>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        Self::new_with_names(
            hidden_size,
            moe_intermediate_size,
            num_experts,
            quantization_config,
            ["gate_proj", "up_proj", "down_proj"],
            vb,
        )
    }

    pub fn new_with_names(
        hidden_size: usize,
        moe_intermediate_size: usize,
        num_experts: usize,
        quantization_config: &Option<QuantizedConfig>,
        names: [&str; 3],
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let [gate_name, up_name, down_name] = names;
        // Detect if weights are in stacked format, as published (Mistral Small 4) or transposed (Qwen3 VL MoE):
        // - experts.gate_up_proj: (num_experts, intermediate_size * 2, hidden_size)
        // - experts.down_proj: (num_experts, hidden_size, intermediate_size)
        // Or per-expert format (e.g., Qwen3 MoE):
        // - experts.{i}.{gate_name,up_name,down_name}.weight
        let experts_vb = vb.pp("experts");
        let is_stacked_format = experts_vb.contains_tensor("gate_up_proj");

        let (fused_gate_proj, fused_up_proj, fused_down_proj) = if matches!(
            &quantization_config,
            Some(QuantizedConfig::Afq { .. })
        ) {
            let quantization_config = quantization_config.as_ref().unwrap();

            let fused_gate_proj = AfqLayer::afq_packed_linear_b(
                num_experts,
                hidden_size,
                moe_intermediate_size,
                quantization_config,
                false,
                vb.pp("switch_mlp.gate_proj"),
            )?;
            let fused_up_proj = AfqLayer::afq_packed_linear_b(
                num_experts,
                hidden_size,
                moe_intermediate_size,
                quantization_config,
                false,
                vb.pp("switch_mlp.up_proj"),
            )?;
            let fused_down_proj = AfqLayer::afq_packed_linear_b(
                num_experts,
                moe_intermediate_size,
                hidden_size,
                quantization_config,
                false,
                vb.pp("switch_mlp.down_proj"),
            )?;

            (fused_gate_proj, fused_up_proj, fused_down_proj)
        } else if matches!(quantization_config, Some(QuantizedConfig::Exl3 { .. })) {
            let (h, i, e) = (hidden_size, moe_intermediate_size, num_experts);
            (
                crate::exl3::experts_b(e, h, i, gate_name, &experts_vb)?,
                crate::exl3::experts_b(e, h, i, up_name, &experts_vb)?,
                crate::exl3::experts_b(e, i, h, down_name, &experts_vb)?,
            )
        } else if is_stacked_format
            && matches!(&quantization_config, Some(QuantizedConfig::Fp8 { .. }))
        {
            let Some(config) = quantization_config.as_ref() else {
                unreachable!()
            };
            let shape = (num_experts, hidden_size, moe_intermediate_size);
            stacked_fp8_experts(config, &experts_vb, shape)?.into()
        } else if is_stacked_format
            && matches!(&quantization_config, Some(QuantizedConfig::MXFP4 {}))
        {
            // Stacked format with MXFP4 quantization
            // For MXFP4, weights are stored as packed FP4 (2 values per byte)
            // with E8M0 scales
            let quantization_config = quantization_config.as_ref().unwrap();

            // Load MXFP4 packed experts using MXFP4Layer::packed_linear_b
            // The tensors are expected at:
            //   gate_proj.blocks: [num_experts, intermediate_size, hidden_size/2]
            //   gate_proj.scales: [num_experts, intermediate_size, hidden_size/32]
            let fused_gate_proj = MXFP4Layer::packed_linear_b(
                num_experts,
                hidden_size,
                moe_intermediate_size,
                quantization_config,
                false,
                experts_vb.pp("gate_proj"),
            )?;
            let fused_up_proj = MXFP4Layer::packed_linear_b(
                num_experts,
                hidden_size,
                moe_intermediate_size,
                quantization_config,
                false,
                experts_vb.pp("up_proj"),
            )?;
            let fused_down_proj = MXFP4Layer::packed_linear_b(
                num_experts,
                moe_intermediate_size,
                hidden_size,
                quantization_config,
                false,
                experts_vb.pp("down_proj"),
            )?;

            (fused_gate_proj, fused_up_proj, fused_down_proj)
        } else if matches!(
            quantization_config,
            Some(
                QuantizedConfig::Fp8 { .. }
                    | QuantizedConfig::ModelOpt { .. }
                    | QuantizedConfig::CompressedTensors { .. }
            )
        ) {
            let loader = CheckpointExpertLoad {
                config: quantization_config.as_ref().unwrap(),
                experts_vb: &experts_vb,
                num_experts,
            };
            (
                loader.projection(hidden_size, moe_intermediate_size, gate_name)?,
                loader.projection(hidden_size, moe_intermediate_size, up_name)?,
                loader.projection(moe_intermediate_size, hidden_size, down_name)?,
            )
        } else {
            inference_tensor::bail!(
                "PreQuantizedExperts loads pre-quantized expert formats only (AFQ, blockwise FP8, NVFP4, MXFP4, EXL3)."
            );
        };

        Ok(Self {
            fused_gate_proj,
            fused_up_proj,
            fused_down_proj,
        })
    }
}

fn validate_tp_kv_heads(total_num_kv_heads: usize, tensor_parallel_size: usize) -> Result<()> {
    if total_num_kv_heads == 0 {
        inference_tensor::bail!("Total number of KV heads must be greater than 0.");
    }
    if tensor_parallel_size <= total_num_kv_heads {
        if !total_num_kv_heads.is_multiple_of(tensor_parallel_size) {
            inference_tensor::bail!(
                "Total number of KV heads ({total_num_kv_heads}) must be divisible by tensor parallel size ({tensor_parallel_size}) when KV heads are partitioned."
            );
        }
    } else if !tensor_parallel_size.is_multiple_of(total_num_kv_heads) {
        inference_tensor::bail!(
            "Tensor parallel size ({tensor_parallel_size}) must be divisible by total number of KV heads ({total_num_kv_heads}) when KV heads are replicated."
        );
    }
    Ok(())
}

pub fn validate_tp_head_layout(
    total_num_attention_heads: usize,
    total_num_kv_heads: usize,
    tensor_parallel_size: usize,
) -> Result<()> {
    if total_num_attention_heads == 0 {
        inference_tensor::bail!("Total number of attention heads must be greater than 0.");
    }
    if !total_num_attention_heads.is_multiple_of(tensor_parallel_size) {
        inference_tensor::bail!(
            "Total number of attention heads ({total_num_attention_heads}) must be divisible by tensor parallel size ({tensor_parallel_size})."
        );
    }
    validate_tp_kv_heads(total_num_kv_heads, tensor_parallel_size)
}

/// Compute the appropriate KV shard. This handles KV head replication. Be sure to use `compute_n_kv_groups` in tandem.
pub fn compute_kv_shard(total_num_kv_heads: usize, head_dim: usize, comm: &Comm) -> Result<Shard> {
    if comm.world_size() == 1 {
        return Ok(Shard::default());
    }

    validate_tp_kv_heads(total_num_kv_heads, comm.world_size())?;
    let kv_replicate = if comm.world_size() > total_num_kv_heads {
        comm.world_size() / total_num_kv_heads
    } else {
        return Ok(Shard::Simple {
            dim: 0,
            rank: comm.rank(),
            world_size: comm.world_size(),
        });
    };

    let num_kv_heads = (total_num_kv_heads / comm.world_size()).max(1);
    let kv_shard_id = (comm.rank() / kv_replicate) * num_kv_heads;
    Ok(Shard::Offset {
        dim: 0,
        offset: kv_shard_id * head_dim,
        len: head_dim,
    })
}

/// Compute the number of KV groups, taking into account KV head replication.
pub fn compute_n_kv_groups(
    total_num_kv_heads: usize,
    num_attention_heads: usize,
    comm: &Comm,
) -> Result<usize> {
    validate_tp_head_layout(num_attention_heads, total_num_kv_heads, comm.world_size())?;
    let kv_replicate = if comm.world_size() > total_num_kv_heads {
        comm.world_size() / total_num_kv_heads
    } else {
        1
    };
    Ok((num_attention_heads / total_num_kv_heads)
        .checked_div(kv_replicate)
        .unwrap_or(num_attention_heads / total_num_kv_heads))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    use inference_tensor::{
        DType, Device, Tensor,
        quantized::{GgmlDType, QTensor},
    };
    use regex::Regex;

    use super::{
        ColumnParallelLayer, PackedOutputLayout, ReplicatedLayer, RowParallelLayer, distributed,
        validate_tp_head_layout,
    };
    use crate::{
        ActivationQuantizationScheme, Comm, Fp8ActivationScheme, Id, ImmediateIsqConfig,
        ImmediateIsqOverride, IsqCaptureMode, IsqConsumer, IsqExecutorConfig, IsqPlanParams,
        IsqRequest, IsqType, LoraLayerRegistry, LoraLinearSpec, QuantMethod, QuantMethodConfig,
        QuantizeOntoGuard, QuantizedActivation, QuantizedConfig, QuantizedSerde,
        QuantizedWeightSource, Shard, ShardedSafeTensors, UnquantLinear, create_isq_executor,
        set_immediate_isq_config,
    };

    #[test]
    fn modelopt_nvfp4_experts_preserve_scales_and_excluded_projections()
    -> inference_tensor::Result<()> {
        const HIDDEN: usize = 16;
        const INTERMEDIATE: usize = 16;
        const EXPERTS: usize = 2;

        let device = Device::Cpu;
        let config = serde_json::from_value::<QuantizedConfig>(serde_json::json!({
            "quant_method": "modelopt",
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
            "exclude_modules": [
                "model.layers.0.mlp.experts.*.up_proj",
                "model.layers.0.mlp.shared_experts"
            ]
        }))
        .map_err(inference_tensor::Error::msg)?;
        let mut tensors = HashMap::new();
        for (expert, global_scale) in [2f32, 4.].into_iter().enumerate() {
            for projection in ["gate_proj", "down_proj"] {
                let prefix = format!("model.layers.0.mlp.experts.{expert}.{projection}");
                tensors.insert(
                    format!("{prefix}.weight"),
                    Tensor::full(0x22u8, (INTERMEDIATE, HIDDEN / 2), &device)?,
                );
                tensors.insert(
                    format!("{prefix}.weight_scale"),
                    Tensor::ones((INTERMEDIATE, 1), DType::F8E4M3, &device)?,
                );
                tensors.insert(
                    format!("{prefix}.weight_scale_2"),
                    Tensor::new(global_scale, &device)?,
                );
            }
            tensors.insert(
                format!("model.layers.0.mlp.experts.{expert}.up_proj.weight"),
                Tensor::full(global_scale + 1., (INTERMEDIATE, HIDDEN), &device)?,
            );
        }
        tensors.insert(
            "model.layers.0.mlp.shared_experts.gate_proj.weight".to_string(),
            Tensor::full(7f32, (INTERMEDIATE, HIDDEN), &device)?,
        );
        let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device).pp("model.layers.0.mlp");
        let shared = crate::fp8_config::checkpoint_linear_b(
            HIDDEN,
            INTERMEDIATE,
            &config,
            false,
            Shard::default(),
            vb.pp("shared_experts.gate_proj"),
        )?;
        let experts =
            super::PreQuantizedExperts::new(HIDDEN, INTERMEDIATE, EXPERTS, &Some(config), vb)?;
        for projection in [&experts.fused_gate_proj, &experts.fused_down_proj] {
            let values = projection
                .dequantize_w()?
                .to_dtype(DType::F32)?
                .to_vec3::<f32>()?;
            for (values, expected) in values.iter().zip([2f32, 4.]) {
                assert!(values.iter().flatten().all(|value| *value == expected));
            }
        }
        let up = experts.fused_up_proj.dequantize_w()?.to_vec3::<f32>()?;
        for (values, expected) in up.iter().zip([3f32, 5.]) {
            assert!(values.iter().flatten().all(|value| *value == expected));
        }
        assert!(
            shared
                .dequantize_w()?
                .to_vec2::<f32>()?
                .iter()
                .flatten()
                .all(|value| *value == 7.)
        );
        Ok(())
    }

    /// Stacked experts as Mistral Small 4 publishes them (a scale each) and as Qwen3-VL-MoE does (transposed, in blocks).
    fn stacked_fp8_experts_keep_their_scales(
        device: &Device,
        dtype: DType,
    ) -> inference_tensor::Result<()> {
        const EXPERTS: usize = 3;
        const HIDDEN: usize = 32;
        const BLOCK: usize = 8;
        const TOLERANCE: f32 = 1e-2;
        let config = serde_json::from_value::<QuantizedConfig>(serde_json::json!({
            "quant_method": "fp8",
        }))
        .map_err(inference_tensor::Error::msg)?;
        for (transposed, inter, blocks) in [(false, 16, false), (true, 24, true)] {
            let stack = |rows: usize, columns: usize, seed: usize| -> inference_tensor::Result<_> {
                let value = |i: usize, step: usize| ((i * step + seed) % 23) as f32 - 11.;
                let codes = (0..EXPERTS * rows * columns).map(|i| value(i, 7) / 4.);
                let codes = Tensor::from_iter(codes, device)?.reshape((EXPERTS, rows, columns))?;
                let grid = match blocks {
                    true => (EXPERTS, rows / BLOCK, columns / BLOCK),
                    false => (EXPERTS, 1, 1),
                };
                let scales = (0..grid.0 * grid.1 * grid.2).map(|i| (i % 6 + 1) as f32 / 8.);
                let scales = Tensor::from_iter(scales, device)?.reshape(grid)?;
                let (high, wide) = (rows / grid.1, columns / grid.2);
                let spread = scales
                    .reshape((EXPERTS, grid.1, 1, grid.2, 1))?
                    .broadcast_as((EXPERTS, grid.1, high, grid.2, wide))?
                    .reshape((EXPERTS, rows, columns))?;
                Ok(((&codes * spread)?, codes, scales))
            };
            let (gate_up, gate_up_codes, gate_up_scales) = stack(2 * inter, HIDDEN, 3)?;
            let (down, down_codes, down_scales) = stack(HIDDEN, inter, 5)?;
            let mut tensors = HashMap::new();
            for (name, codes, scales) in [
                ("gate_up_proj", gate_up_codes, gate_up_scales),
                ("down_proj", down_codes, down_scales),
            ] {
                let stored = |t: Tensor, dtype| match transposed {
                    true => t.transpose(1, 2)?.contiguous()?.to_dtype(dtype),
                    false => t.to_dtype(dtype),
                };
                tensors.insert(format!("experts.{name}"), stored(codes, DType::F8E4M3)?);
                let scales = stored(scales, DType::BF16)?;
                tensors.insert(format!("experts.{name}_scale_inv"), scales);
            }
            let vb = ShardedSafeTensors::wrap(tensors, dtype, device.clone());
            let config = Some(config.clone());
            let experts = super::PreQuantizedExperts::new(HIDDEN, inter, EXPERTS, &config, vb)?;
            let routes = Tensor::new(&[[2u32, 0], [1, 2]], device)?;
            for (layer, weight) in [
                (&experts.fused_gate_proj, gate_up.narrow(1, 0, inter)?),
                (&experts.fused_up_proj, gate_up.narrow(1, inter, inter)?),
                (&experts.fused_down_proj, down),
            ] {
                let columns = weight.dim(2)?;
                let x = Tensor::arange(0f32, (2 * columns) as f32, device)?;
                let x = ((x.reshape((2, 1, columns))? / columns as f64)? - 0.7)?;
                let ours = layer.gather_forward(&x.to_dtype(dtype)?, &routes)?;
                let ours = ours.to_dtype(DType::F32)?.reshape((4, ()))?;
                let each = weight
                    .contiguous()?
                    .index_select(&routes.flatten_all()?, 0)?;
                let rows = Tensor::cat(&[&x, &x], 1)?.reshape((4, 1, columns))?;
                let exact = rows.matmul(&each.transpose(1, 2)?.contiguous()?)?;
                let exact = exact.reshape((4, ()))?;
                let size = exact.abs()?.max_all()?.to_scalar::<f32>()?;
                let apart = (ours - exact)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(
                    apart < TOLERANCE * size,
                    "transposed={transposed}: {apart} of {size}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn stacked_fp8_experts_on_the_cpu() -> inference_tensor::Result<()> {
        stacked_fp8_experts_keep_their_scales(&Device::Cpu, DType::F32)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn stacked_fp8_experts_on_cuda() -> inference_tensor::Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        stacked_fp8_experts_keep_their_scales(&device, DType::BF16)
    }

    #[test]
    fn compressed_tensors_nvfp4_experts_use_reciprocal_global_scales()
    -> inference_tensor::Result<()> {
        const HIDDEN: usize = 16;
        const EXPERTS: usize = 2;

        let device = Device::Cpu;
        let config = serde_json::from_value::<QuantizedConfig>(serde_json::json!({
            "quant_method": "compressed-tensors",
            "format": "nvfp4-pack-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 4,
                        "type": "float",
                        "strategy": "tensor_group",
                        "group_size": 16,
                        "dynamic": false,
                        "symmetric": true
                    },
                    "input_activations": null
                }
            }
        }))
        .map_err(inference_tensor::Error::msg)?;
        let mut tensors = HashMap::new();
        for (expert, global_scale) in [2f32, 4.].into_iter().enumerate() {
            for projection in ["gate_proj", "up_proj", "down_proj"] {
                let prefix = format!("model.layers.0.mlp.experts.{expert}.{projection}");
                tensors.insert(
                    format!("{prefix}.weight_packed"),
                    Tensor::full(0x22u8, (HIDDEN, HIDDEN / 2), &device)?,
                );
                tensors.insert(
                    format!("{prefix}.weight_scale"),
                    Tensor::ones((HIDDEN, 1), DType::F8E4M3, &device)?,
                );
                tensors.insert(
                    format!("{prefix}.weight_global_scale"),
                    Tensor::new(&[global_scale], &device)?,
                );
            }
        }
        let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device).pp("model.layers.0.mlp");
        let experts = super::PreQuantizedExperts::new(HIDDEN, HIDDEN, EXPERTS, &Some(config), vb)?;
        for projection in [
            &experts.fused_gate_proj,
            &experts.fused_up_proj,
            &experts.fused_down_proj,
        ] {
            let values = projection
                .dequantize_w()?
                .to_dtype(DType::F32)?
                .to_vec3::<f32>()?;
            for (values, expected) in values.iter().zip([0.5f32, 0.25]) {
                assert!(values.iter().flatten().all(|value| *value == expected));
            }
        }
        Ok(())
    }

    #[test]
    fn nvfp4_tensor_parallel_shards_preserve_fused_global_scale_groups()
    -> inference_tensor::Result<()> {
        const INPUT: usize = 32;
        const OUTPUT: usize = 4;
        const WORLD_SIZE: usize = 2;

        let device = Device::Cpu;
        let config = Some(
            serde_json::from_value::<QuantizedConfig>(serde_json::json!({
                "quant_method": "compressed-tensors",
                "format": "nvfp4-pack-quantized",
                "config_groups": {
                    "group_0": {
                        "targets": ["Linear"],
                        "weights": {
                            "num_bits": 4,
                            "type": "float",
                            "strategy": "tensor_group",
                            "group_size": 16,
                            "dynamic": false,
                            "symmetric": true
                        },
                        "input_activations": null
                    }
                }
            }))
            .map_err(inference_tensor::Error::msg)?,
        );
        let tensors = HashMap::from([
            (
                "gate_up_proj.weight_packed".to_string(),
                Tensor::full(0x22u8, (OUTPUT, INPUT / 2), &device)?,
            ),
            (
                "gate_up_proj.weight_scale".to_string(),
                Tensor::new(&[[1f32, 2.], [3., 4.], [5., 6.], [7., 8.]], &device)?
                    .to_dtype(DType::F8E4M3)?,
            ),
            (
                "gate_up_proj.weight_global_scale".to_string(),
                Tensor::new(&[2f32, 4.], &device)?,
            ),
        ]);
        let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone()).pp("gate_up_proj");
        let comm = Arc::new(Comm::from_device(Id::new(), &device, 1, WORLD_SIZE)?);
        let column = ColumnParallelLayer::new_with_shard(
            INPUT,
            OUTPUT,
            &config,
            false,
            &comm,
            Shard::Simple {
                dim: 0,
                rank: 1,
                world_size: WORLD_SIZE,
            },
            vb.clone(),
        )?;
        let column = column
            .dequantize_w()?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        assert_eq!(column.len(), OUTPUT / WORLD_SIZE);
        for (values, expected) in column.iter().zip([[1.25f32, 1.5], [1.75, 2.]]) {
            for (block, expected) in values
                .as_chunks::<{ INPUT / WORLD_SIZE }>()
                .0
                .iter()
                .zip(expected)
            {
                assert!(block.iter().all(|value| *value == expected));
            }
        }
        // CPU communicators always report one rank, so pass the input shard directly.
        let row = crate::fp8_config::checkpoint_linear_b(
            INPUT,
            OUTPUT,
            config.as_ref().unwrap(),
            false,
            Shard::Simple {
                dim: 1,
                rank: 1,
                world_size: WORLD_SIZE,
            },
            vb,
        )?;
        let row = row.dequantize_w()?.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        assert_eq!(row.len(), OUTPUT);
        for (values, expected) in row.iter().zip([1f32, 2., 1.5, 2.]) {
            assert_eq!(values.len(), INPUT / WORLD_SIZE);
            assert!(values.iter().all(|value| *value == expected));
        }
        Ok(())
    }

    #[test]
    fn native_fp8_experts_load_under_the_given_names() -> inference_tensor::Result<()> {
        const HIDDEN: usize = 8;
        const INTERMEDIATE: usize = 4;
        const EXPERTS: usize = 2;
        let config = |excluded: &[&str]| {
            serde_json::from_value::<QuantizedConfig>(serde_json::json!({
                "quant_method": "fp8",
                "fmt": "float8_e4m3fn",
                "activation_scheme": "dynamic",
                "weight_block_size": [4, 4],
                "modules_to_not_convert": excluded
            }))
            .map_err(inference_tensor::Error::msg)
        };
        let mut tensors = HashMap::new();
        for expert in 0..EXPERTS {
            for (name, rows, cols, value) in [
                ("w1", INTERMEDIATE, HIDDEN, 1f32),
                ("w2", HIDDEN, INTERMEDIATE, 2.),
                ("w3", INTERMEDIATE, HIDDEN, 3.),
            ] {
                let prefix = format!("moe.experts.{expert}.{name}");
                tensors.insert(
                    format!("{prefix}.weight"),
                    Tensor::ones((rows, cols), DType::F8E4M3, &Device::Cpu)?,
                );
                tensors.insert(
                    format!("{prefix}.weight_scale_inv"),
                    Tensor::full(
                        value + 10. * expert as f32,
                        (rows / 4, cols / 4),
                        &Device::Cpu,
                    )?,
                );
            }
        }
        let vb = ShardedSafeTensors::wrap(tensors, DType::F32, Device::Cpu).pp("moe");
        let load = |config| {
            super::PreQuantizedExperts::new_with_names(
                HIDDEN,
                INTERMEDIATE,
                EXPERTS,
                &Some(config),
                ["w1", "w3", "w2"],
                vb.clone(),
            )
        };
        let experts = load(config(&["lm_head"])?)?;
        for (projection, dims, value) in [
            (&experts.fused_gate_proj, [2, 4, 8], 1f32),
            (&experts.fused_up_proj, [2, 4, 8], 3.),
            (&experts.fused_down_proj, [2, 8, 4], 2.),
        ] {
            let weight = projection.dequantize_w()?;
            assert_eq!(weight.dims(), dims);
            for (rows, expected) in weight.to_vec3::<f32>()?.iter().zip([value, value + 10.]) {
                assert!(rows.iter().flatten().all(|w| *w == expected));
            }
        }

        let error = load(config(&["moe.experts.0.w3", "moe.experts.1.w3"])?).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("unexpectedly has a weight scale")
        );
        Ok(())
    }

    #[test]
    fn checkpoint_experts_reject_mixed_precision_within_projection() -> inference_tensor::Result<()>
    {
        let config = serde_json::from_value::<QuantizedConfig>(serde_json::json!({
            "quant_method": "modelopt",
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
            "exclude_modules": ["model.layers.0.mlp.experts.1.gate_proj"]
        }))
        .map_err(inference_tensor::Error::msg)?;
        let vb = ShardedSafeTensors::wrap(HashMap::new(), DType::F32, Device::Cpu)
            .pp("model.layers.0.mlp");
        let error = super::PreQuantizedExperts::new(16, 16, 2, &Some(config), vb)
            .unwrap_err()
            .to_string();
        assert!(error.contains("require the same quantization format and activation scheme"));
        Ok(())
    }

    #[derive(Debug)]
    struct SharedActivationWeight {
        output: Tensor,
        active_lora: bool,
        tracking_stats: bool,
    }

    impl QuantizedSerde for SharedActivationWeight {
        fn name(&self) -> &'static str {
            "shared-activation-weight"
        }
    }

    impl QuantMethod for SharedActivationWeight {
        fn new(_method: QuantMethodConfig) -> inference_tensor::Result<Self> {
            inference_tensor::bail!("test weight cannot be constructed from a quantization config")
        }

        fn dequantize_w(&self) -> inference_tensor::Result<Tensor> {
            Ok(self.output.clone())
        }

        fn forward_raw(&self, _a: &Tensor) -> inference_tensor::Result<Tensor> {
            Ok(self.output.clone())
        }

        fn activation_quantization_scheme(&self) -> Option<ActivationQuantizationScheme> {
            Some(ActivationQuantizationScheme {
                dtype: DType::F8E4M3,
                block_shape: [1, 4],
            })
        }

        fn quantize_activation(&self, a: &Tensor) -> inference_tensor::Result<QuantizedActivation> {
            let scheme = self.activation_quantization_scheme().unwrap();
            QuantizedActivation::new(
                Tensor::zeros(a.dims(), scheme.dtype, a.device())?,
                Tensor::ones((a.elem_count() / 4, 1), DType::F32, a.device())?,
                a.dims().to_vec(),
                a.dtype(),
                scheme,
            )
        }

        fn try_quantize_glu(
            &self,
            gate: &Tensor,
            value: &Tensor,
            activation: crate::GluActivationType,
        ) -> inference_tensor::Result<Option<QuantizedActivation>> {
            assert!(
                !self.active_lora && !self.tracking_stats,
                "guarded projection reached fused quantization"
            );
            if gate.shape() != value.shape()
                || !matches!(activation, crate::GluActivationType::Relu)
            {
                return Ok(None);
            }
            self.quantize_activation(gate).map(Some)
        }

        fn forward_quantized(&self, _a: &QuantizedActivation) -> inference_tensor::Result<Tensor> {
            Ok(self.output.clone())
        }

        fn is_dynamic_lora_active(&self) -> bool {
            self.active_lora
        }

        fn stats_snapshot(&self) -> Option<(usize, usize)> {
            self.tracking_stats.then_some((1, 1))
        }

        fn quantized_act_type(&self) -> Option<DType> {
            None
        }

        fn dtype_and_device(&self) -> (DType, Device) {
            (self.output.dtype(), self.output.device().clone())
        }

        fn plan_isq(&self, _request: &IsqRequest) -> inference_tensor::Result<IsqPlanParams> {
            inference_tensor::bail!("test weight cannot be quantized")
        }

        fn add_delta_w(&self, _delta: &Tensor) -> inference_tensor::Result<Arc<dyn QuantMethod>> {
            inference_tensor::bail!("test weight cannot apply deltas")
        }

        fn apply_isq(
            self: Arc<Self>,
            _dtype: Option<IsqType>,
            _device: Device,
            _n_quantized: &AtomicUsize,
            _imatrix_weight: Option<Vec<f32>>,
            _guard: QuantizeOntoGuard,
        ) -> inference_tensor::Result<Arc<dyn QuantMethod>> {
            Ok(self)
        }
    }

    struct DenseWeightSource;

    impl QuantizedWeightSource for DenseWeightSource {
        fn contains(&self, name: &str) -> bool {
            name == "model.embed_tokens.weight"
        }

        fn load_linear(
            &self,
            key: &str,
            device: &Device,
            _shard: Shard,
        ) -> inference_tensor::Result<Option<std::sync::Arc<dyn QuantMethod>>> {
            if key != "model.embed_tokens" {
                return Ok(None);
            }
            let weight = Tensor::zeros((64, 32), DType::F32, device)?;
            Ok(Some(std::sync::Arc::new(UnquantLinear::new(
                QuantMethodConfig::Unquantized(inference_tensor::nn::Linear::new(weight, None)),
            )?)))
        }

        fn load_optional_tensor(
            &self,
            _name: &str,
            _device: &Device,
        ) -> inference_tensor::Result<Option<Tensor>> {
            Ok(None)
        }

        fn shard_alignment(&self, _key: &str) -> inference_tensor::Result<usize> {
            Ok(1)
        }

        fn pack_factor(&self, _dtype: DType) -> inference_tensor::Result<crate::PackFactor> {
            Ok(crate::PackFactor::ONE)
        }

        fn pack_factor_for(
            &self,
            _key: &str,
            _dtype: DType,
        ) -> inference_tensor::Result<Option<crate::PackFactor>> {
            Ok(Some(crate::PackFactor::ONE))
        }
    }

    struct MatformerWeightSource;

    impl QuantizedWeightSource for MatformerWeightSource {
        fn contains(&self, name: &str) -> bool {
            matches!(name, "row.weight" | "column.weight" | "replicated.weight")
        }

        fn load_linear(
            &self,
            key: &str,
            device: &Device,
            _shard: Shard,
        ) -> inference_tensor::Result<Option<std::sync::Arc<dyn QuantMethod>>> {
            let shape = match key {
                "row" => (5, 8),
                "column" => (8, 4),
                "replicated" => (6, 4),
                _ => return Ok(None),
            };
            let weight = Tensor::zeros(shape, DType::F32, device)?;
            Ok(Some(std::sync::Arc::new(UnquantLinear::new(
                QuantMethodConfig::Unquantized(inference_tensor::nn::Linear::new(weight, None)),
            )?)))
        }

        fn load_optional_tensor(
            &self,
            name: &str,
            device: &Device,
        ) -> inference_tensor::Result<Option<Tensor>> {
            let size = match name {
                "row.bias" => 5,
                "column.bias" => 8,
                "replicated.bias" => 6,
                _ => return Ok(None),
            };
            Tensor::zeros(size, DType::F32, device).map(Some)
        }

        fn shard_alignment(&self, _key: &str) -> inference_tensor::Result<usize> {
            Ok(1)
        }

        fn pack_factor(&self, _dtype: DType) -> inference_tensor::Result<crate::PackFactor> {
            Ok(crate::PackFactor::ONE)
        }

        fn pack_factor_for(
            &self,
            _key: &str,
            _dtype: DType,
        ) -> inference_tensor::Result<Option<crate::PackFactor>> {
            Ok(Some(crate::PackFactor::ONE))
        }
    }

    fn install_immediate(ty: IsqType, overrides: Vec<ImmediateIsqOverride>) {
        let ty = Some(ty);
        let (executor, _) = create_isq_executor(IsqExecutorConfig::new(ty));
        let promoted = Regex::new(r"^model\.embed_tokens\.weight$").unwrap();
        set_immediate_isq_config(
            ImmediateIsqConfig::new(ty, vec![promoted.clone()], IsqCaptureMode::Immediate)
                .with_promoted_predicates(vec![promoted])
                .with_overrides(overrides),
            executor,
        );
    }

    fn tracked_from_linear() -> crate::TrackedModule {
        let vb = ShardedSafeTensors::wrap(
            HashMap::<String, inference_tensor::Tensor>::new(),
            inference_tensor::DType::F32,
            inference_tensor::Device::Cpu,
        )
        .pp("model")
        .pp("embed_tokens");
        let tracker = vb.tracker().clone();
        let linear = inference_tensor::nn::Linear::new(
            inference_tensor::Tensor::zeros(
                (64, 256),
                inference_tensor::DType::F32,
                &inference_tensor::Device::Cpu,
            )
            .unwrap(),
            None,
        );
        let _ = ReplicatedLayer::from_linear(linear, vb).unwrap();
        let tracked = tracker.get()[0].clone();
        crate::clear_immediate_isq();
        tracked
    }

    #[test]
    fn distributed_wrappers_preserve_shared_activation_forwarding() -> inference_tensor::Result<()>
    {
        let device = Device::Cpu;
        let output = Tensor::from_vec(vec![1f32, 2.], (1, 2), &device)?;
        let weight = Arc::new(SharedActivationWeight {
            output,
            active_lora: false,
            tracking_stats: false,
        }) as Arc<dyn QuantMethod>;
        let bias = Tensor::from_vec(vec![3f32, 4.], (2,), &device)?;
        let comm = Arc::new(Comm::from_device(Id::new(), &device, 0, 1)?);
        let activation_input = Tensor::zeros((1, 4), DType::BF16, &device)?;

        let row = RowParallelLayer {
            weight: weight.clone(),
            bias: Some(bias.clone()),
            all_reduce: distributed::SumAllReduce::new(&comm),
        };
        let column = ColumnParallelLayer {
            weight: weight.clone(),
            bias: Some(bias),
        };
        let replicated = ReplicatedLayer(weight);

        let expected_scheme = ActivationQuantizationScheme {
            dtype: DType::F8E4M3,
            block_shape: [1, 4],
        };
        for layer in [&row as &dyn QuantMethod, &column, &replicated] {
            assert_eq!(
                layer.activation_quantization_scheme(),
                Some(expected_scheme)
            );
        }

        for layer in [&row as &dyn QuantMethod, &column, &replicated] {
            let activation = layer
                .try_quantize_glu(
                    &activation_input,
                    &activation_input,
                    crate::GluActivationType::Relu,
                )?
                .expect("wrapper must preserve optional quantization capability");
            assert_eq!(activation.source_shape(), activation_input.dims());
            assert_eq!(
                layer.forward_quantized(&activation)?.to_vec2::<f32>()?,
                layer.forward(&activation_input)?.to_vec2::<f32>()?
            );
            assert!(
                layer
                    .try_quantize_glu(
                        &activation_input,
                        &activation_input,
                        crate::GluActivationType::Gelu,
                    )?
                    .is_none()
            );
        }

        let activation = row.quantize_activation(&activation_input)?;
        assert_eq!(
            row.forward_quantized(&activation)?.to_vec2::<f32>()?,
            vec![vec![4., 6.]]
        );
        assert_eq!(
            column.forward_quantized(&activation)?.to_vec2::<f32>()?,
            vec![vec![4., 6.]]
        );
        assert_eq!(
            replicated
                .forward_quantized(&activation)?
                .to_vec2::<f32>()?,
            vec![vec![1., 2.]]
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn fused_glu_wrapper_guards_preserve_lora_and_stats_inputs() -> inference_tensor::Result<()> {
        let device = Device::new_cuda(0)?;
        let input = Tensor::zeros((2, 4), DType::BF16, &device)?;
        let output = Tensor::zeros((2, 2), DType::BF16, &device)?;
        for (active_lora, tracking_stats) in [(true, false), (false, true)] {
            let weight = Arc::new(SharedActivationWeight {
                output: output.clone(),
                active_lora,
                tracking_stats,
            }) as Arc<dyn QuantMethod>;
            let column = ColumnParallelLayer { weight, bias: None };
            assert!(
                crate::try_forward_fused_quantized_glu(
                    &input,
                    &input,
                    &column,
                    crate::GluActivationType::Relu,
                )?
                .is_none()
            );
        }
        Ok(())
    }

    #[test]
    fn packed_column_shards_each_projection_before_concatenating() -> inference_tensor::Result<()> {
        let device = Device::Cpu;
        let matrix = |rows: usize, base: f32| {
            Tensor::from_vec(
                (0..rows)
                    .flat_map(|row| [base + row as f32, base + row as f32 + 0.5])
                    .collect::<Vec<_>>(),
                (rows, 2),
                &device,
            )
        };
        let tensors = HashMap::from([
            ("q.weight".to_string(), matrix(8, 0.)?),
            ("k.weight".to_string(), matrix(4, 100.)?),
            ("v.weight".to_string(), matrix(4, 200.)?),
        ]);
        let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
        let comm = Arc::new(Comm::from_device(Id::new(), &device, 1, 2)?);
        let shards = [
            Shard::Simple {
                dim: 0,
                rank: 1,
                world_size: 2,
            },
            Shard::Offset {
                dim: 0,
                offset: 0,
                len: 2,
            },
            Shard::Offset {
                dim: 0,
                offset: 2,
                len: 2,
            },
        ];
        let group = ColumnParallelLayer::new_packed(
            2,
            &[8, 4, 4],
            &["q", "k", "v"],
            &None,
            false,
            &comm,
            Some(&shards),
            vb,
        )?
        .expect("compatible projections should pack");

        assert_eq!(group.rows_per_rank, [4, 2, 2]);
        assert_eq!(
            group.packed.dequantize_w()?.to_vec2::<f32>()?,
            vec![
                vec![4., 4.5],
                vec![5., 5.5],
                vec![6., 6.5],
                vec![7., 7.5],
                vec![100., 100.5],
                vec![101., 101.5],
                vec![202., 202.5],
                vec![203., 203.5],
            ]
        );

        let input = Tensor::new(&[[2f32, -1.]], &device)?;
        let packed_output = group.packed.forward(&input)?;
        let mut offset = 0;
        for (projection, &rows) in group.constituents.iter().zip(&group.rows_per_rank) {
            assert_eq!(
                projection.forward(&input)?.to_vec2::<f32>()?,
                packed_output.narrow(1, offset, rows)?.to_vec2::<f32>()?
            );
            offset += rows;
        }
        Ok(())
    }

    #[test]
    fn packed_output_layout_stays_within_tp_shards_and_preserves_canonical_weights()
    -> inference_tensor::Result<()> {
        let device = Device::Cpu;
        let layout = PackedOutputLayout::rank_local_interleaved_to_grouped(4, &[1, 1], 2)?;
        assert_eq!(layout.runtime_to_canonical(), &[0, 2, 1, 3, 4, 6, 5, 7]);
        let weight = Tensor::from_vec(
            (0..8).flat_map(|row| [row as f32, 0.]).collect::<Vec<_>>(),
            (8, 2),
            &device,
        )?;
        let registry = Arc::new(LoraLayerRegistry::new());
        let vb = ShardedSafeTensors::wrap(
            HashMap::from([("q.weight".to_string(), weight)]),
            DType::F32,
            device.clone(),
        )
        .with_lora_registry(registry.clone());
        let comm = Arc::new(Comm::from_device(Id::new(), &device, 1, 2)?);
        let q_shard = Shard::Simple {
            dim: 0,
            rank: 1,
            world_size: 2,
        };
        let group = ColumnParallelLayer::new_packed_with_output_layouts(
            2,
            &[8],
            &["q"],
            &[layout],
            &None,
            false,
            &comm,
            Some(&[q_shard]),
            vb,
        )?
        .expect("rank-local row permutation should pack");

        assert_eq!(
            group.packed.dequantize_w()?.to_vec2::<f32>()?,
            vec![vec![4., 0.], vec![6., 0.], vec![5., 0.], vec![7., 0.]]
        );
        assert_eq!(
            group.constituents[0].dequantize_w()?.to_vec2::<f32>()?,
            vec![vec![4., 0.], vec![5., 0.], vec![6., 0.], vec![7., 0.]]
        );
        assert_eq!(
            group.constituents[0]
                .forward(&Tensor::new(&[[1f32, 0.]], &device)?)?
                .to_vec2::<f32>()?,
            vec![vec![4., 6., 5., 7.]]
        );
        assert_eq!(
            registry.sites()[0].spec().output_runtime_to_canonical(),
            Some(&[0, 2, 1, 3, 4, 6, 5, 7][..])
        );
        let uqff_layer = group.constituents[0].clone().apply_isq(
            None,
            device,
            &AtomicUsize::new(0),
            None,
            QuantizeOntoGuard::new().with_consumer(IsqConsumer::UqffWrite),
        )?;
        assert!(uqff_layer.isq_serde_supported());
        assert_eq!(
            uqff_layer.dequantize_w()?.to_vec2::<f32>()?,
            vec![vec![4., 0.], vec![5., 0.], vec![6., 0.], vec![7., 0.]]
        );
        Ok(())
    }

    #[test]
    fn packed_output_layout_permutates_fp8_scale_blocks() -> inference_tensor::Result<()> {
        let device = Device::Cpu;
        let scales = Tensor::new(&[[1f32, 1.], [2., 2.], [3., 3.], [4., 4.]], &device)?;
        let tensors = HashMap::from([
            (
                "q.weight".to_string(),
                Tensor::ones((8, 4), DType::F8E4M3, &device)?,
            ),
            ("q.weight_scale_inv".to_string(), scales),
        ]);
        let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
        let config = Some(QuantizedConfig::Fp8 {
            weight_block_size: Some(vec![2, 2]),
            activation_scheme: Some(Fp8ActivationScheme::Dynamic),
            fmt: Some("e4m3fn".to_string()),
            modules_to_not_convert: Vec::new(),
            mxfp4_experts: None,
        });
        let comm = Arc::new(Comm::from_device(Id::new(), &device, 0, 1)?);
        let layout = PackedOutputLayout::rank_local_interleaved_to_grouped(2, &[2, 2], 1)?;
        let group = ColumnParallelLayer::new_packed_with_output_layouts(
            4,
            &[8],
            &["q"],
            &[layout],
            &config,
            false,
            &comm,
            None,
            vb,
        )?
        .expect("block-preserving FP8 output layout should pack");

        let physical = group
            .packed
            .dequantize_w()?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        assert_eq!(
            physical.iter().map(|row| row[0]).collect::<Vec<_>>(),
            vec![1., 1., 3., 3., 2., 2., 4., 4.]
        );
        let canonical = group.constituents[0]
            .dequantize_w()?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        assert_eq!(
            canonical.iter().map(|row| row[0]).collect::<Vec<_>>(),
            vec![1., 1., 2., 2., 3., 3., 4., 4.]
        );
        Ok(())
    }

    #[test]
    fn packed_blockwise_fp8_weight_scale_alias_falls_back() -> inference_tensor::Result<()> {
        let device = Device::Cpu;
        let tensors = HashMap::from([
            (
                "q.weight".to_string(),
                Tensor::ones((4, 4), DType::F8E4M3, &device)?,
            ),
            (
                "q.weight_scale".to_string(),
                Tensor::ones((2, 2), DType::F32, &device)?,
            ),
        ]);
        let vb = ShardedSafeTensors::wrap(tensors, DType::BF16, device.clone());
        let config = Some(QuantizedConfig::Fp8 {
            weight_block_size: Some(vec![2, 2]),
            activation_scheme: Some(Fp8ActivationScheme::Dynamic),
            fmt: Some("e4m3".to_string()),
            modules_to_not_convert: Vec::new(),
            mxfp4_experts: None,
        });
        let comm = Arc::new(Comm::from_device(Id::new(), &device, 0, 1)?);
        assert!(
            ColumnParallelLayer::new_packed(
                4,
                &[4],
                &["q"],
                &config,
                false,
                &comm,
                None,
                vb.clone(),
            )?
            .is_none()
        );
        ColumnParallelLayer::new(4, 4, &config, false, &comm, vb.pp("q"))?;
        Ok(())
    }

    #[test]
    fn packed_output_layout_falls_back_if_fp8_blocks_are_split() -> inference_tensor::Result<()> {
        let device = Device::Cpu;
        let tensors = HashMap::from([
            (
                "q.weight".to_string(),
                Tensor::ones((4, 4), DType::F8E4M3, &device)?,
            ),
            (
                "q.weight_scale_inv".to_string(),
                Tensor::ones((2, 2), DType::F32, &device)?,
            ),
        ]);
        let vb = ShardedSafeTensors::wrap(tensors, DType::F32, device.clone());
        let config = Some(QuantizedConfig::Fp8 {
            weight_block_size: Some(vec![2, 2]),
            activation_scheme: Some(Fp8ActivationScheme::Dynamic),
            fmt: Some("e4m3".to_string()),
            modules_to_not_convert: Vec::new(),
            mxfp4_experts: None,
        });
        let comm = Arc::new(Comm::from_device(Id::new(), &device, 0, 1)?);
        let layout = PackedOutputLayout::rank_local_interleaved_to_grouped(2, &[1, 1], 1)?;
        assert!(
            ColumnParallelLayer::new_packed_with_output_layouts(
                4,
                &[4],
                &["q"],
                &[layout],
                &config,
                false,
                &comm,
                None,
                vb,
            )?
            .is_none()
        );
        Ok(())
    }

    #[test]
    fn checkpoint_linears_add_their_bias_once() -> inference_tensor::Result<()> {
        const IN: usize = 32;
        const BITS: usize = 8;
        let device = Device::Cpu;
        let bias = Tensor::new(&[1f32, 2.], &device)?;
        // zero codes, scales and biases dequantize to a zero weight, so the output is the bias alone
        let afq = HashMap::from([
            (
                "weight".to_string(),
                Tensor::zeros((2, IN * BITS / 32), DType::U32, &device)?,
            ),
            (
                "scales".to_string(),
                Tensor::zeros((2, 1), DType::F32, &device)?,
            ),
            (
                "biases".to_string(),
                Tensor::zeros((2, 1), DType::F32, &device)?,
            ),
            ("bias".to_string(), bias.clone()),
        ]);
        let cases = [
            (
                QuantizedConfig::Afq {
                    bits: BITS,
                    group_size: IN,
                },
                afq,
            ),
            // the CPU GPTQ loader reads a module left unquantized as a plain linear
            #[cfg(not(feature = "cuda"))]
            (
                QuantizedConfig::GptqAwq {
                    bits: 4,
                    group_size: None,
                    checkpoint_format: None,
                    is_awq: false,
                },
                HashMap::from([
                    (
                        "weight".to_string(),
                        Tensor::zeros((2, IN), DType::F32, &device)?,
                    ),
                    ("bias".to_string(), bias.clone()),
                ]),
            ),
        ];
        let comm = Arc::new(Comm::from_device(Id::new(), &device, 0, 1)?);
        let xs = Tensor::ones((1, IN), DType::F32, &device)?;
        for (config, tensors) in cases {
            let config = Some(config);
            let vb = || ShardedSafeTensors::wrap(tensors.clone(), DType::F32, device.clone());
            for layer in [
                ColumnParallelLayer::new(IN, 2, &config, true, &comm, vb())?,
                RowParallelLayer::new(IN, 2, &config, true, &comm, vb())?,
                ReplicatedLayer::new(IN, 2, &config, true, vb())?,
            ] {
                let out = layer.forward_raw(&xs)?.squeeze(0)?.to_vec1::<f32>()?;
                assert_eq!(out, bias.to_vec1::<f32>()?, "{config:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn packed_projection_missing_weights_falls_back() -> inference_tensor::Result<()> {
        let device = Device::Cpu;
        let vb = ShardedSafeTensors::wrap(HashMap::new(), DType::F32, device.clone());
        let comm = Arc::new(Comm::from_device(Id::new(), &device, 0, 1)?);
        assert!(
            ColumnParallelLayer::new_packed(
                4,
                &[4, 4],
                &["gate", "up"],
                &None,
                false,
                &comm,
                None,
                vb,
            )?
            .is_none()
        );
        Ok(())
    }

    #[test]
    fn packed_blockwise_fp8_preserves_scale_rows_and_outputs() -> inference_tensor::Result<()> {
        let device = Device::Cpu;
        let tensors = HashMap::from([
            (
                "gate.weight".to_string(),
                Tensor::ones((4, 4), DType::F8E4M3, &device)?,
            ),
            (
                "gate.weight_scale_inv".to_string(),
                Tensor::new(&[[2f32, 3.], [5., 7.]], &device)?,
            ),
            (
                "up.weight".to_string(),
                Tensor::ones((4, 4), DType::F8E4M3, &device)?,
            ),
            (
                "up.weight_scale_inv".to_string(),
                Tensor::new(&[[11f32, 13.], [17., 19.]], &device)?,
            ),
        ]);
        let vb = ShardedSafeTensors::wrap(tensors, DType::BF16, device.clone());
        let config = Some(QuantizedConfig::Fp8 {
            weight_block_size: Some(vec![2, 2]),
            activation_scheme: Some(Fp8ActivationScheme::Dynamic),
            fmt: Some("e4m3".to_string()),
            modules_to_not_convert: Vec::new(),
            mxfp4_experts: None,
        });
        let comm = Arc::new(Comm::from_device(Id::new(), &device, 0, 1)?);
        let group = ColumnParallelLayer::new_packed(
            4,
            &[4, 4],
            &["gate", "up"],
            &config,
            false,
            &comm,
            None,
            vb.clone(),
        )?
        .expect("aligned FP8 projections should pack");
        let gate = ColumnParallelLayer::new(4, 4, &config, false, &comm, vb.pp("gate"))?;
        let up = ColumnParallelLayer::new(4, 4, &config, false, &comm, vb.pp("up"))?;
        let expected_weight = Tensor::cat(&[&gate.dequantize_w()?, &up.dequantize_w()?], 0)?;
        assert_eq!(
            group
                .packed
                .dequantize_w()?
                .to_dtype(DType::F32)?
                .to_vec2::<f32>()?,
            expected_weight.to_dtype(DType::F32)?.to_vec2::<f32>()?
        );

        let input = Tensor::new(&[[1f32, 2., 3., 4.]], &device)?.to_dtype(DType::BF16)?;
        let packed_output = group.packed.forward(&input)?.to_dtype(DType::F32)?;
        for (index, projection) in group.constituents.iter().enumerate() {
            assert_eq!(
                projection
                    .forward(&input)?
                    .to_dtype(DType::F32)?
                    .to_vec2::<f32>()?,
                packed_output.narrow(1, index * 4, 4)?.to_vec2::<f32>()?
            );
        }
        Ok(())
    }

    #[test]
    fn packed_blockwise_fp8_falls_back_on_unaligned_boundary() -> inference_tensor::Result<()> {
        let device = Device::Cpu;
        let tensors = HashMap::from([
            (
                "first.weight".to_string(),
                Tensor::ones((3, 4), DType::F8E4M3, &device)?,
            ),
            (
                "first.weight_scale_inv".to_string(),
                Tensor::ones((2, 2), DType::F32, &device)?,
            ),
            (
                "second.weight".to_string(),
                Tensor::ones((4, 4), DType::F8E4M3, &device)?,
            ),
            (
                "second.weight_scale_inv".to_string(),
                Tensor::ones((2, 2), DType::F32, &device)?,
            ),
        ]);
        let vb = ShardedSafeTensors::wrap(tensors, DType::BF16, device.clone());
        let config = Some(QuantizedConfig::Fp8 {
            weight_block_size: Some(vec![2, 2]),
            activation_scheme: Some(Fp8ActivationScheme::Dynamic),
            fmt: Some("e4m3".to_string()),
            modules_to_not_convert: Vec::new(),
            mxfp4_experts: None,
        });
        let comm = Arc::new(Comm::from_device(Id::new(), &device, 0, 1)?);
        assert!(
            ColumnParallelLayer::new_packed(
                4,
                &[3, 4],
                &["first", "second"],
                &config,
                false,
                &comm,
                None,
                vb,
            )?
            .is_none()
        );
        Ok(())
    }

    #[test]
    fn replicated_from_linear_uses_sensitive_default() {
        install_immediate(IsqType::AFQ4, Vec::new());
        assert_eq!(tracked_from_linear().ty, Some(IsqType::AFQ6));
    }

    #[test]
    fn replicated_from_linear_preserves_explicit_type() {
        install_immediate(
            IsqType::AFQ4,
            vec![ImmediateIsqOverride {
                predicate: Some(Regex::new(r"^model\.embed_tokens\.weight$").unwrap()),
                layer_range: None,
                ty: Some(IsqType::AFQ2),
                device: None,
            }],
        );
        assert_eq!(tracked_from_linear().ty, Some(IsqType::AFQ2));
    }

    #[test]
    fn replicated_from_linear_promotes_q4k_sensitive_default() {
        install_immediate(IsqType::Q4K, Vec::new());
        assert_eq!(tracked_from_linear().ty, Some(IsqType::Q6K));
    }

    #[test]
    fn replicated_from_linear_promotes_q6k_sensitive_default() {
        install_immediate(IsqType::Q6K, Vec::new());
        assert_eq!(tracked_from_linear().ty, Some(IsqType::Q8_0));
    }

    #[test]
    fn replicated_from_linear_preserves_explicit_q_type() {
        install_immediate(
            IsqType::Q4K,
            vec![ImmediateIsqOverride {
                predicate: Some(Regex::new(r"^model\.embed_tokens\.weight$").unwrap()),
                layer_range: None,
                ty: Some(IsqType::Q4_0),
                device: None,
            }],
        );
        assert_eq!(tracked_from_linear().ty, Some(IsqType::Q4_0));
    }

    #[test]
    fn replicated_weight_source_is_tracked_for_immediate_isq() {
        install_immediate(IsqType::Q8_0, Vec::new());
        let vb =
            ShardedSafeTensors::wrap(HashMap::<String, Tensor>::new(), DType::F32, Device::Cpu)
                .with_weight_source(std::sync::Arc::new(DenseWeightSource))
                .pp("model")
                .pp("embed_tokens");
        let tracker = vb.tracker().clone();
        let layer = ReplicatedLayer::new(32, 64, &None, false, vb).unwrap();
        crate::clear_immediate_isq();

        layer
            .forward_raw(&Tensor::zeros((1, 32), DType::F32, &Device::Cpu).unwrap())
            .unwrap();
        assert_eq!(tracker.get().len(), 1);
        assert_eq!(tracker.get()[0].key, "model.embed_tokens");
    }

    #[test]
    fn weight_source_precedes_checkpoint_quantization_for_parallel_linears() {
        let config = Some(QuantizedConfig::GptqAwq {
            bits: 4,
            group_size: Some(128),
            checkpoint_format: None,
            is_awq: true,
        });
        let comm = std::sync::Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1).unwrap());
        let vb = || {
            ShardedSafeTensors::wrap(HashMap::<String, Tensor>::new(), DType::F32, Device::Cpu)
                .with_weight_source(std::sync::Arc::new(DenseWeightSource))
                .pp("model")
                .pp("embed_tokens")
        };

        let layers = [
            ReplicatedLayer::new(32, 64, &config, false, vb()).unwrap(),
            ColumnParallelLayer::new(32, 64, &config, false, &comm, vb()).unwrap(),
            RowParallelLayer::new(32, 64, &config, false, &comm, vb()).unwrap(),
        ];
        for layer in layers {
            assert_eq!(layer.name(), "unquant-linear");
            assert_eq!(
                layer
                    .forward_raw(&Tensor::zeros((1, 32), DType::F32, &Device::Cpu).unwrap())
                    .unwrap()
                    .dims(),
                &[1, 64]
            );
        }
    }

    #[test]
    fn matformer_factories_transform_weight_source_layers() -> inference_tensor::Result<()> {
        let ty = Some(IsqType::Q8_0);
        let (executor, _) = create_isq_executor(IsqExecutorConfig::new(ty));
        set_immediate_isq_config(
            ImmediateIsqConfig::new(
                ty,
                vec![Regex::new(r"^(row|column|replicated)\.weight$").unwrap()],
                IsqCaptureMode::CaptureMatches,
            ),
            executor,
        );
        let config = Some(QuantizedConfig::GptqAwq {
            bits: 4,
            group_size: Some(128),
            checkpoint_format: None,
            is_awq: true,
        });
        let comm = std::sync::Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1)?);
        let vb = |prefix| {
            let vb =
                ShardedSafeTensors::wrap(HashMap::<String, Tensor>::new(), DType::F32, Device::Cpu)
                    .with_weight_source(std::sync::Arc::new(MatformerWeightSource))
                    .pp(prefix);
            let tracker = vb.tracker().clone();
            (vb, tracker)
        };

        let (row_vb, row_tracker) = vb("row");
        let row = RowParallelLayer::new_matformer(4, 5, 8, &config, true, &comm, row_vb)?;
        let (column_vb, column_tracker) = vb("column");
        let column = ColumnParallelLayer::new_matformer(4, 4, 8, &config, true, &comm, column_vb)?;
        let kept = Tensor::new(&[0u32, 2], &Device::Cpu)?;
        let (replicated_vb, replicated_tracker) = vb("replicated");
        let replicated = ReplicatedLayer::new_layers_matformer_indices(
            4,
            6,
            Some(&kept),
            3,
            &config,
            true,
            replicated_vb,
        )?;
        crate::clear_immediate_isq();

        for tracker in [row_tracker, column_tracker, replicated_tracker] {
            let tracked = tracker.get();
            assert_eq!(tracked.len(), 1);
            assert!(tracked[0].shard.is_none());
        }

        for (layer, input, output) in [(row, 4, 5), (column, 4, 4), (replicated, 4, 4)] {
            assert_eq!(
                layer
                    .forward_raw(&Tensor::zeros((1, input), DType::F32, &Device::Cpu)?)?
                    .dims(),
                &[1, output]
            );
        }
        Ok(())
    }

    #[test]
    fn a_matformer_slice_keeps_the_blocks_of_a_whole_uqff() -> inference_tensor::Result<()> {
        const OUT: usize = 8;
        const IN: usize = 64;
        const QUANTIZED: &str = "gguf";
        let weight = Tensor::arange(0f32, (OUT * IN) as f32, &Device::Cpu)?.reshape((OUT, IN))?;
        let whole = QTensor::quantize(&weight, GgmlDType::Q8_0)?;
        let whole = crate::GgufMatMul::from_qtensor(whole, None)?;
        let mut tensors = crate::uqff_version_tensors();
        tensors.extend(whole.serialize_uqff("mlp", IsqType::Q8_0)?);
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("whole.uqff");
        let tensors = tensors.iter().map(|tensor| (tensor.name(), tensor));
        safetensors::serialize_to_file(tensors, None, &file)
            .map_err(inference_tensor::Error::wrap)?;
        let source = std::sync::Arc::new(crate::UqffReader::open(&[file])?);
        let comm = std::sync::Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1)?);
        let vb = || {
            ShardedSafeTensors::wrap(HashMap::<String, Tensor>::new(), DType::F32, Device::Cpu)
                .with_weight_source(source.clone())
                .pp("mlp")
        };

        let row = |cols| RowParallelLayer::new_matformer(cols, OUT, IN, &None, false, &comm, vb());
        let column = ColumnParallelLayer::new_matformer(IN, 3, OUT, &None, false, &comm, vb())?;
        let input = Tensor::ones((1, IN), DType::F32, &Device::Cpu)?;
        // half a block cannot be kept, so that slice is made dense
        for (layer, rows, cols, kept) in [
            (row(IN / 2)?, OUT, IN / 2, true),
            (row(IN / 4)?, OUT, IN / 4, false),
            (column, 3, IN, true),
        ] {
            assert_eq!(layer.name() == QUANTIZED, kept, "{rows} x {cols}");
            let slice = whole
                .dequantize_w()?
                .narrow(0, 0, rows)?
                .narrow(1, 0, cols)?;
            let got = layer.forward_raw(&input.narrow(1, 0, cols)?)?;
            let want = slice.sum(1)?.unsqueeze(0)?;
            let error = ((got - &want)? / &want)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(error < 1e-3, "{rows} x {cols}: {error}");
        }
        Ok(())
    }

    #[test]
    fn spec_aware_layers_register_exact_feature_maps() -> inference_tensor::Result<()> {
        let replicated_registry = std::sync::Arc::new(LoraLayerRegistry::new());
        let replicated_vb = ShardedSafeTensors::wrap(
            HashMap::from([(
                "replicated.weight".to_string(),
                Tensor::zeros((3, 4), DType::F32, &Device::Cpu)?,
            )]),
            DType::F32,
            Device::Cpu,
        )
        .with_lora_registry(replicated_registry.clone())
        .pp("replicated");
        let replicated_spec =
            LoraLinearSpec::replicated(4, 3).with_output_runtime_to_canonical(vec![2, 0, 1])?;
        ReplicatedLayer::new_with_lora_spec(replicated_spec.clone(), &None, false, replicated_vb)?;
        assert_eq!(replicated_registry.sites()[0].spec(), &replicated_spec);

        let comm = std::sync::Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1)?);
        let row_registry = std::sync::Arc::new(LoraLayerRegistry::new());
        let row_vb = ShardedSafeTensors::wrap(
            HashMap::from([(
                "row.weight".to_string(),
                Tensor::zeros((3, 4), DType::F32, &Device::Cpu)?,
            )]),
            DType::F32,
            Device::Cpu,
        )
        .with_lora_registry(row_registry.clone())
        .pp("row");
        let row_spec = LoraLinearSpec::row(
            4,
            3,
            Shard::Simple {
                dim: 1,
                rank: 0,
                world_size: 1,
            },
        )
        .with_input_runtime_to_canonical(vec![0, 2, 1, 3])?;
        RowParallelLayer::new_with_lora_spec(row_spec.clone(), &None, false, &comm, row_vb)?;
        assert_eq!(row_registry.sites()[0].spec(), &row_spec);
        Ok(())
    }

    #[test]
    fn spec_aware_layers_reject_wrong_parallelism() -> inference_tensor::Result<()> {
        let vb =
            ShardedSafeTensors::wrap(HashMap::<String, Tensor>::new(), DType::F32, Device::Cpu);
        let row_spec = LoraLinearSpec::row(
            4,
            3,
            Shard::Simple {
                dim: 1,
                rank: 0,
                world_size: 1,
            },
        );
        assert!(ReplicatedLayer::new_with_lora_spec(row_spec, &None, false, vb.clone()).is_err());

        let comm = std::sync::Arc::new(Comm::from_device(Id::new(), &Device::Cpu, 0, 1)?);
        assert!(
            RowParallelLayer::new_with_lora_spec(
                LoraLinearSpec::replicated(4, 3),
                &None,
                false,
                &comm,
                vb,
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn tp_head_layout_accepts_partitioned_kv_heads() {
        validate_tp_head_layout(48, 12, 3).unwrap();
    }

    #[test]
    fn tp_head_layout_accepts_replicated_kv_heads() {
        validate_tp_head_layout(32, 2, 4).unwrap();
    }

    #[test]
    fn tp_head_layout_rejects_attention_head_remainder() {
        let err = validate_tp_head_layout(40, 8, 6).unwrap_err();
        assert!(err.to_string().contains("attention heads (40)"));
    }

    #[test]
    fn tp_head_layout_rejects_partitioned_kv_remainder() {
        let err = validate_tp_head_layout(30, 8, 3).unwrap_err();
        assert!(err.to_string().contains("KV heads (8)"));
    }

    #[test]
    fn tp_head_layout_rejects_replicated_kv_remainder() {
        let err = validate_tp_head_layout(24, 2, 3).unwrap_err();
        assert!(err.to_string().contains("Tensor parallel size (3)"));
    }
}

//! Load-time ISQ planning: flag validation, capture-mode selection, pool install.

use std::{path::PathBuf, sync::Arc};

use anyhow::Result;
use inference_nn::moe::OFFLOAD_STAGING_EXPERTS;
use inference_quant::GgufType;
use inference_quant::{EndBytes, IsqType, QuantizedWeightSource};
use inference_tensor::{DType, Device};
use tracing::{debug, info};

use crate::{
    Topology, TryIntoDType,
    device_map::DeviceMapper,
    matformer::MatformerSliceConfig,
    paged_attention::ModelConfigLike,
    pipeline::loaders::{
        AutoDeviceMapQuantization, DeviceMappedModelLoader, QuantizationConfigShim,
    },
};

use super::super::isq::{IsqModelLoader, IsqOrganization, format_isq_types};

fn resolve_isq_predicates(
    loader: &dyn IsqModelLoader,
    config: &str,
    organization: IsqOrganization,
) -> Result<(Vec<regex::Regex>, Vec<regex::Regex>)> {
    let promoted = loader.promoted_isq_predicates(config)?;
    let mut selected = if matches!(organization, IsqOrganization::MoeExpertsOnly) {
        loader.immediate_isq_predicates_moqe(config)?
    } else {
        loader.immediate_isq_predicates(config)?
    };
    if !matches!(organization, IsqOrganization::MoeExpertsOnly) {
        selected.extend(promoted.iter().cloned());
    }
    Ok((selected, promoted))
}

pub(crate) struct IsqPlanInputs<'a> {
    pub in_situ_quant: Option<IsqType>,
    pub has_imatrix: bool,
    pub has_calibration: bool,
    pub has_calibrated_write: bool,
    pub write_uqff_types: Option<Vec<IsqType>>,
    pub has_write_uqff: bool,
    pub loading_from_uqff: bool,
    pub organization: IsqOrganization,
    pub topology_overrides: Vec<inference_quant::ImmediateIsqOverride>,
    pub loader: &'a dyn IsqModelLoader,
    pub config: &'a str,
    pub device: &'a Device,
}

pub(crate) struct IsqLoadPlan {
    pub wants_imatrix: bool,
    pub immediate_isq_installed: bool,
    pub capture: inference_quant::IsqCaptureMode,
    pub write_types: Option<Vec<IsqType>>,
    pub uqff_quantize_predicates: Option<Vec<regex::Regex>>,
    pub loading_isq: bool,
    pub load_device: Device,
    expects_quantized_selection: bool,
    _scope: ImmediateIsqScope,
}

impl IsqLoadPlan {
    pub fn validate_tracked_selection(
        &self,
        modules: &[inference_quant::TrackedModule],
    ) -> Result<()> {
        if !self.expects_quantized_selection {
            return Ok(());
        }

        let selected = if let Some(predicates) = &self.uqff_quantize_predicates {
            modules.iter().any(|module| {
                let weight_key = format!("{}.weight", module.key);
                module.ty.is_some()
                    || predicates
                        .iter()
                        .any(|predicate| predicate.is_match(&weight_key))
            })
        } else {
            !modules.is_empty()
        };
        if !selected {
            anyhow::bail!(
                "ISQ was requested, but no model weights matched the selected quantization predicates or typed topology overrides. This model's ISQ bindings may be incomplete or out of date."
            );
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AutoDeviceMapSizing {
    Uqff,
    Isq(IsqType),
    PreparedWeightSource,
    Checkpoint,
}

#[derive(Clone, Copy)]
pub(crate) struct AutoDeviceMapSizingInputs<'a> {
    pub loader: &'a dyn DeviceMappedModelLoader,
    pub config: &'a str,
    pub sizing: AutoDeviceMapSizing,
    pub weight_source: Option<&'a Arc<dyn QuantizedWeightSource>>,
    pub prepared_weight_source: Option<&'a Arc<dyn QuantizedWeightSource>>,
    pub topology: Option<&'a Topology>,
    pub organization: IsqOrganization,
    pub weight_filenames: &'a [PathBuf],
    pub has_lora: bool,
    pub matformer: Option<&'a MatformerSliceConfig>,
    // Multimodal towers are not in a prepared quantized source or an experts-only ISQ, so they size unpacked.
    pub non_mapped_unpacked: bool,
    // the token embedding loads into host memory, so it leaves the device budget
    pub embeddings_on_host: bool,
    /// Experts per layer kept on the GPU when MoE experts live in host memory.
    pub moe_expert_cache: Option<usize>,
    // Vulkan keeps some checkpoint tensors in its own layouts (FP8 as Q8_0, a large token table f16)
    pub vulkan: bool,
    // CUDA keeps FP8 checkpoint linears as their E4M3 bytes
    pub cuda: bool,
    /// What the caller takes of the primary device after this load, counted with the parts no layer holds.
    pub beside_bytes: usize,
}

impl AutoDeviceMapSizingInputs<'_> {
    /// The loader's model config, of the MatFormer slice if one loads.
    pub fn model_config(&self) -> Result<Box<dyn ModelConfigLike>> {
        match self.matformer {
            Some(slice) => self.loader.sliced_model_config(self.config, slice),
            None => self.loader.model_config(self.config),
        }
    }

    /// The layers the device map places.
    pub fn num_layers(&self) -> Result<usize> {
        match self.matformer {
            Some(_) => Ok(self.model_config()?.num_layers()),
            None => self.loader.num_layers(self.config),
        }
    }
}

impl AutoDeviceMapSizes {
    // The loaders size the embedding and head at the model's pack factor, not their own types'; the source knows their
    // bytes. Never below those bytes, should a loader have counted them with a larger pack factor.
    fn with_source_ends(mut self, ends: [Option<EndBytes>; 2], embedding_on_host: bool) -> Self {
        let (mut over, mut resident) = (0, 0);
        for end in ends
            .into_iter()
            .skip(usize::from(embedding_on_host))
            .flatten()
        {
            over += end.estimated.saturating_sub(end.resident);
            resident += end.resident;
        }
        let cut = over.min(self.non_mapped_size_in_bytes.saturating_sub(resident));
        self.non_mapped_size_in_bytes -= cut;
        self.total_model_size_in_bytes -= cut;
        self
    }

    // An embedding in host memory takes nothing on the devices; ISQ'd embeddings stay put, so callers skip ISQ.
    fn without_host_embedding(
        mut self,
        inputs: &AutoDeviceMapSizingInputs<'_>,
        dtype: DType,
        pack_factor: inference_quant::PackFactor,
        quantization: Option<&AutoDeviceMapQuantization<'_>>,
    ) -> Result<Self> {
        if !inputs.embeddings_on_host {
            return Ok(self);
        }
        if let Some(bytes) = inputs.loader.untied_embedding_size_in_bytes(
            inputs.config,
            dtype,
            pack_factor,
            quantization,
        )? {
            let bytes = bytes.min(self.non_mapped_size_in_bytes);
            self.non_mapped_size_in_bytes -= bytes;
            self.total_model_size_in_bytes -= bytes;
        }
        Ok(self)
    }
}

// The types a built-in MTP head's expert stacks requantize to while they stay on the GPU beside offloaded experts
// (qwen4exp investigation Run 45): Q2_K where a row is 256 wide, else the 32-wide Q4_0 (Qwen's 640, Super's 2688)
const MTP_HEAD_EXPERT_TYPE: (GgufType, IsqType) = (GgufType::Q2K, IsqType::Q2K);
const MTP_HEAD_NARROW_EXPERT_TYPE: (GgufType, IsqType) = (GgufType::Q4_0, IsqType::Q4_0);

/// A built-in MTP head's expert stacks the source holds, each with the type it requantizes to and its bytes there;
/// empty unless the source holds every one the loader names.
pub(crate) fn mtp_head_resident_experts(
    loader: &dyn DeviceMappedModelLoader,
    config: &str,
    source: &dyn QuantizedWeightSource,
) -> Result<Vec<(String, IsqType, usize)>> {
    let mut stacks = Vec::new();
    for name in loader.mtp_head_expert_weights(config)? {
        let Some(blocks) = source.mapped_blocks(&name) else {
            return Ok(Vec::new());
        };
        let row = blocks.dims.last().copied().unwrap_or(0);
        let (gguf, isq) = if row.is_multiple_of(MTP_HEAD_EXPERT_TYPE.0.block_size()) {
            MTP_HEAD_EXPERT_TYPE
        } else {
            MTP_HEAD_NARROW_EXPERT_TYPE
        };
        let elements = blocks.dims.iter().product::<usize>();
        stacks.push((name, isq, elements / gguf.block_size() * gguf.type_size()));
    }
    Ok(stacks)
}

impl AutoDeviceMapSizes {
    // Offloaded experts leave a layer's budget but for its cache slots (one more stays zeroed); prompts stage a group of
    // the largest layer's experts on the device
    fn without_offloaded_experts(
        self,
        inputs: &AutoDeviceMapSizingInputs<'_>,
        source: &dyn QuantizedWeightSource,
    ) -> Result<Self> {
        let Some(slots) = inputs.moe_expert_cache else {
            return Ok(self);
        };
        let Some((expert_bytes, experts)) = source.layer_expert_bytes()? else {
            return Ok(self);
        };
        let (expert_bytes, experts) = match inputs.loader.checkpoint_layer_groups(inputs.config)? {
            Some(groups) => (
                fold_layer_groups(&expert_bytes, &groups),
                fold_layer_groups(&experts, &groups),
            ),
            None => (expert_bytes, experts),
        };
        let head = mtp_head_resident_experts(inputs.loader, inputs.config, source)?;
        let head = (!head.is_empty()).then(|| head.iter().map(|(_, _, bytes)| bytes).sum());
        Ok(self.with_experts_cached(&expert_bytes, &experts, slots, head))
    }

    // `head`: an MTP head's experts' bytes when they stay on the GPU requantized, rather than cached like a layer's
    fn with_experts_cached(
        mut self,
        expert_bytes: &[usize],
        experts: &[usize],
        slots: usize,
        head: Option<usize>,
    ) -> Self {
        // a layer caches `slots` of its own experts and the zeroed miss slot; staging holds a group of them
        let per_expert = |bytes: usize, experts: usize| bytes.checked_div(experts).unwrap_or(0);
        let kept = |bytes: usize, experts: usize| {
            per_expert(bytes, experts) * (slots + 1).min(experts + 1)
        };
        let staged = |bytes: usize, experts: usize| {
            per_expert(bytes, experts) * OFFLOAD_STAGING_EXPERTS.min(experts)
        };
        let mapped = self.layer_sizes_in_bytes.len();
        let mut staging = 0;
        for ((size, &bytes), &experts) in self
            .layer_sizes_in_bytes
            .iter_mut()
            .zip(expert_bytes)
            .zip(experts)
        {
            *size = size.saturating_sub(bytes) + kept(bytes, experts);
            staging = staging.max(staged(bytes, experts));
        }
        // an MTP head's experts stay on the GPU requantized, or in host memory cached like a mapped layer's
        let from = mapped.min(expert_bytes.len());
        for ((size, &bytes), &experts) in self
            .non_mapped_layer_sizes_in_bytes
            .iter_mut()
            .zip(&expert_bytes[from..])
            .zip(&experts[from..])
        {
            let kept = size.saturating_sub(bytes)
                + match head {
                    Some(resident) => resident,
                    None => {
                        staging = staging.max(staged(bytes, experts));
                        kept(bytes, experts)
                    }
                };
            self.non_mapped_size_in_bytes =
                self.non_mapped_size_in_bytes.saturating_sub(*size) + kept;
            *size = kept;
        }
        self.non_mapped_size_in_bytes += staging;
        self.total_model_size_in_bytes =
            self.layer_sizes_in_bytes.iter().sum::<usize>() + self.non_mapped_size_in_bytes;
        self
    }

    // Each layer's bytes as the source holds them; layers past the loader's count (an MTP head) are non-mapped
    fn with_source_layers(mut self, mut resident: Vec<usize>) -> Self {
        let extra = resident.split_off(self.layer_sizes_in_bytes.len());
        for (size, bytes) in self.non_mapped_layer_sizes_in_bytes.iter_mut().zip(extra) {
            self.non_mapped_size_in_bytes =
                self.non_mapped_size_in_bytes.saturating_sub(*size) + bytes;
            *size = bytes;
        }
        self.total_model_size_in_bytes =
            resident.iter().sum::<usize>() + self.non_mapped_size_in_bytes;
        self.layer_sizes_in_bytes = resident;
        self
    }
}

// The checkpoint's own tensor sizes, when its layers map straight from them (no topology, LoRA or MatFormer slicing)
pub(crate) fn checkpoint_inventory(
    inputs: &AutoDeviceMapSizingInputs<'_>,
    dtype: DType,
) -> Result<Option<crate::pipeline::loaders::CheckpointDeviceMapSizes>> {
    if inputs.topology.is_some() || inputs.has_lora || inputs.matformer.is_some() {
        return Ok(None);
    }
    let num_layers = inputs.loader.num_layers(inputs.config)?;
    // an expert cache plan sizes many candidates, each reading every tensor's header: one inventory a checkpoint
    let key = InventoryKey {
        files: inputs.weight_filenames.to_vec(),
        config: inputs.config.to_string(),
        dtype,
        vulkan: inputs.vulkan,
        cuda: inputs.cuda,
        num_layers,
    };
    let mut last = LAST_INVENTORY.lock().expect("inventory memo poisoned");
    if let Some((cached, sizes)) = last.as_ref()
        && *cached == key
    {
        return Ok(sizes.clone());
    }
    let sizes = crate::pipeline::loaders::checkpoint_device_map_sizes(
        inputs.weight_filenames,
        num_layers,
        dtype,
        inputs.vulkan,
        inputs.cuda,
        |name| inputs.loader.checkpoint_layer_index(inputs.config, name),
        inputs.loader.checkpoint_tensor_bytes(inputs.config),
    )?;
    *last = Some((key, sizes.clone()));
    Ok(sizes)
}

#[derive(PartialEq)]
struct InventoryKey {
    files: Vec<PathBuf>,
    config: String,
    dtype: DType,
    vulkan: bool,
    cuda: bool,
    num_layers: usize,
}

type InventoryMemo = Option<(
    InventoryKey,
    Option<crate::pipeline::loaders::CheckpointDeviceMapSizes>,
)>;
static LAST_INVENTORY: std::sync::Mutex<InventoryMemo> = std::sync::Mutex::new(None);

pub(crate) struct AutoDeviceMapSizes {
    pub layer_sizes_in_bytes: Vec<usize>,
    pub non_mapped_size_in_bytes: usize,
    // the decoder layers `non_mapped_size_in_bytes` includes, after the mapped ones
    pub non_mapped_layer_sizes_in_bytes: Vec<usize>,
    pub total_model_size_in_bytes: usize,
}

fn packed_sizes(
    inputs: &AutoDeviceMapSizingInputs<'_>,
    dtype: DType,
    weight_pack_factor: inference_quant::PackFactor,
    non_mapped_pack_factor: inference_quant::PackFactor,
    quantization: Option<&AutoDeviceMapQuantization<'_>>,
) -> Result<AutoDeviceMapSizes> {
    let layer_sizes_in_bytes = inputs.loader.layer_sizes_in_bytes(
        inputs.config,
        dtype,
        weight_pack_factor,
        inputs.matformer,
    )?;
    let non_mapped_size_in_bytes = inputs.loader.non_mapped_size_in_bytes(
        inputs.config,
        dtype,
        non_mapped_pack_factor,
        quantization,
        inputs.matformer,
    )?;
    let non_mapped_layer_sizes_in_bytes = inputs.loader.non_mapped_layer_sizes_in_bytes(
        inputs.config,
        dtype,
        non_mapped_pack_factor,
    )?;
    let total_model_size_in_bytes =
        layer_sizes_in_bytes.iter().sum::<usize>() + non_mapped_size_in_bytes;
    Ok(AutoDeviceMapSizes {
        layer_sizes_in_bytes,
        non_mapped_size_in_bytes,
        non_mapped_layer_sizes_in_bytes,
        total_model_size_in_bytes,
    })
}

/// Per-layer and non-mapped weight sizes for automatic device mapping, following the weights that will be loaded.
// a checkpoint layer's bytes added into the mapped layer it belongs to; one past the groups keeps its own place after them
fn fold_layer_groups(resident: &[usize], groups: &[usize]) -> Vec<usize> {
    let mapped = groups.iter().max().map_or(0, |last| last + 1);
    let mut folded = vec![0; mapped];
    for (layer, &bytes) in resident.iter().enumerate() {
        match groups.get(layer) {
            Some(&group) => folded[group] += bytes,
            None => folded.push(bytes),
        }
    }
    folded
}

pub(crate) fn auto_device_map_sizes(
    inputs: AutoDeviceMapSizingInputs<'_>,
    dtype: DType,
) -> Result<AutoDeviceMapSizes> {
    let mut sizes = model_sizes(inputs, dtype)?;
    sizes.non_mapped_size_in_bytes += inputs.beside_bytes;
    sizes.total_model_size_in_bytes += inputs.beside_bytes;
    Ok(sizes)
}

fn model_sizes(inputs: AutoDeviceMapSizingInputs<'_>, dtype: DType) -> Result<AutoDeviceMapSizes> {
    match inputs.sizing {
        sizing @ (AutoDeviceMapSizing::Uqff | AutoDeviceMapSizing::PreparedWeightSource) => {
            let source = inputs
                .weight_source
                .expect("selected weight-source sizing requires a weight source");
            let quantization = if matches!(sizing, AutoDeviceMapSizing::Uqff) {
                AutoDeviceMapQuantization::weight_source(source.as_ref())
            } else {
                AutoDeviceMapQuantization::weight_source_with_topology(
                    source.as_ref(),
                    inputs.topology,
                )
            };
            let weight_pack_factor =
                quantization.conservative_pack_factor(dtype, source.pack_factor(dtype)?);
            let non_mapped_pack_factor =
                if inputs.non_mapped_unpacked && !matches!(sizing, AutoDeviceMapSizing::Uqff) {
                    inference_quant::PackFactor::ONE
                } else {
                    weight_pack_factor
                };
            let mut sizes = packed_sizes(
                &inputs,
                dtype,
                weight_pack_factor,
                non_mapped_pack_factor,
                Some(&quantization),
            )?;
            // One pack factor sizes a mixed low-bit file at its least packed layer; the source knows each layer's bytes
            if matches!(sizing, AutoDeviceMapSizing::PreparedWeightSource)
                && inputs.topology.is_none()
                && let Some(resident) = source.layer_resident_bytes(dtype)?
            {
                let resident = match inputs.loader.checkpoint_layer_groups(inputs.config)? {
                    Some(groups) => fold_layer_groups(&resident, &groups),
                    None => resident,
                };
                if resident.len() >= sizes.layer_sizes_in_bytes.len() {
                    sizes = sizes.with_source_layers(resident);
                }
            }
            let ends = if matches!(sizing, AutoDeviceMapSizing::PreparedWeightSource)
                && inputs.topology.is_none()
            {
                source.language_model_end_bytes(dtype)?
            } else {
                [None, None]
            };
            sizes
                .without_host_embedding(
                    &inputs,
                    dtype,
                    non_mapped_pack_factor,
                    Some(&quantization),
                )?
                .with_source_ends(ends, inputs.embeddings_on_host)
                .without_offloaded_experts(&inputs, source.as_ref())
        }
        AutoDeviceMapSizing::Isq(isq) => {
            let moqe = matches!(inputs.organization, IsqOrganization::MoeExpertsOnly);
            let source_pack_factor = if let Some(source) = inputs.prepared_weight_source {
                source.pack_factor(dtype)?
            } else {
                QuantizationConfigShim::get_quant_config_pack_factor(inputs.config, dtype)?
            };
            let target_pack_factor = isq.pack_factor(dtype);
            let (weight_pack_factor, non_mapped_pack_factor, quantization) = if moqe {
                let quantization = inputs.prepared_weight_source.map_or_else(
                    || AutoDeviceMapQuantization::isq(None, inputs.topology),
                    |source| {
                        AutoDeviceMapQuantization::weight_source_with_topology(
                            source.as_ref(),
                            inputs.topology,
                        )
                    },
                );
                (
                    quantization.conservative_moqe_pack_factor(dtype, source_pack_factor, isq),
                    if inputs.non_mapped_unpacked {
                        inference_quant::PackFactor::ONE
                    } else {
                        source_pack_factor
                    },
                    quantization,
                )
            } else {
                let quantization = AutoDeviceMapQuantization::isq(Some(isq), inputs.topology);
                (
                    quantization.conservative_pack_factor(dtype, target_pack_factor),
                    target_pack_factor,
                    quantization,
                )
            };
            packed_sizes(
                &inputs,
                dtype,
                weight_pack_factor,
                non_mapped_pack_factor,
                Some(&quantization),
            )
        }
        AutoDeviceMapSizing::Checkpoint => {
            if let Some(inventory) = checkpoint_inventory(&inputs, dtype)? {
                debug!(
                    model_mib = inventory.total_model_size_in_bytes / (1024 * 1024),
                    "Using checkpoint tensor inventory for automatic device mapping"
                );
                let pack_factor =
                    QuantizationConfigShim::get_quant_config_pack_factor(inputs.config, dtype)?;
                let sizes = AutoDeviceMapSizes {
                    layer_sizes_in_bytes: inventory.layer_sizes_in_bytes,
                    non_mapped_size_in_bytes: inventory.non_mapped_size_in_bytes,
                    non_mapped_layer_sizes_in_bytes: Vec::new(),
                    total_model_size_in_bytes: inventory.total_model_size_in_bytes,
                };
                // per-expert checkpoints (EXL3's) keep their experts in host memory with a cache of `slots` a layer
                let sizes = match inputs.moe_expert_cache {
                    Some(slots) if inventory.layer_experts.iter().any(|&e| e > 0) => sizes
                        .with_experts_cached(
                            &inventory.layer_expert_bytes,
                            &inventory.layer_experts,
                            slots,
                            None,
                        ),
                    _ => sizes,
                };
                return sizes.without_host_embedding(&inputs, dtype, pack_factor, None);
            }
            // The checkpoint itself may be prequantized.
            let weight_pack_factor =
                QuantizationConfigShim::get_quant_config_pack_factor(inputs.config, dtype)?;
            let quantization = inputs
                .topology
                .map(|topology| AutoDeviceMapQuantization::isq(None, Some(topology)));
            let weight_pack_factor = quantization.as_ref().map_or(weight_pack_factor, |q| {
                q.conservative_pack_factor(dtype, weight_pack_factor)
            });
            packed_sizes(
                &inputs,
                dtype,
                weight_pack_factor,
                weight_pack_factor,
                quantization.as_ref(),
            )?
            .without_host_embedding(
                &inputs,
                dtype,
                weight_pack_factor,
                quantization.as_ref(),
            )
        }
    }
}

pub(crate) fn resolve_auto_device_map_sizing(
    loading_from_uqff: bool,
    has_prepared_weight_source: bool,
    in_situ_quant: Option<IsqType>,
) -> AutoDeviceMapSizing {
    if loading_from_uqff {
        AutoDeviceMapSizing::Uqff
    } else if let Some(isq) = in_situ_quant {
        AutoDeviceMapSizing::Isq(isq)
    } else if has_prepared_weight_source {
        AutoDeviceMapSizing::PreparedWeightSource
    } else {
        AutoDeviceMapSizing::Checkpoint
    }
}

struct ImmediateIsqScope;

impl Drop for ImmediateIsqScope {
    fn drop(&mut self) {
        inference_quant::clear_immediate_isq();
    }
}

pub(crate) fn resolve_weight_load_dtype(
    dtype: &dyn TryIntoDType,
    mapper: &dyn DeviceMapper,
    available_devices: &[Device],
    write_uqff: bool,
) -> Result<DType> {
    if write_uqff {
        dtype.try_into_dtype(&available_devices.iter().collect::<Vec<_>>())
    } else {
        Ok(mapper.get_min_dtype(dtype)?)
    }
}

fn moqe_is_inert(
    organization: IsqOrganization,
    in_situ_quant: Option<IsqType>,
    has_write_uqff: bool,
    loading_from_uqff: bool,
) -> bool {
    matches!(organization, IsqOrganization::MoeExpertsOnly)
        && (loading_from_uqff || (in_situ_quant.is_none() && !has_write_uqff))
}

/// Validate the ISQ/imatrix/UQFF flag combination, install the immediate-ISQ thread pool and
/// capture mode, and resolve the load device. Shared by all pipeline loaders.
pub(crate) fn resolve_and_install_isq_plan(i: IsqPlanInputs<'_>) -> Result<IsqLoadPlan> {
    inference_quant::clear_immediate_isq();

    let wants_imatrix = i.has_imatrix || i.has_calibration;
    if i.has_imatrix && i.has_calibration {
        anyhow::bail!("`imatrix` and `calibration_file` were both specified, this is not allowed.");
    }
    if i.has_calibrated_write
        && (!i.has_calibration || i.in_situ_quant.is_some() || i.has_write_uqff)
    {
        anyhow::bail!(
            "collecting Hessians or writing EXL3 needs a calibration file and no ISQ type or UQFF write"
        );
    }
    // UQFF writes carry their ISQ types in `write_uqff.types` rather than `in_situ_quant`.
    if wants_imatrix && i.in_situ_quant.is_none() && !i.has_write_uqff && !i.has_calibrated_write {
        anyhow::bail!("imatrix quantization requires an ISQ type (e.g. `--isq q4k`).");
    }
    if i.has_write_uqff
        && i.write_uqff_types.as_ref().is_some_and(|t| t.is_empty())
        && i.in_situ_quant.is_none()
    {
        anyhow::bail!("UQFF serialization requires at least one ISQ type.");
    }
    if let Some(types) = &i.write_uqff_types {
        let mut seen = std::collections::HashSet::new();
        for ty in types {
            if !seen.insert(*ty) {
                anyhow::bail!("Duplicate UQFF output type `{ty}` was requested.");
            }
        }
    }
    if i.has_write_uqff && i.loading_from_uqff {
        anyhow::bail!(
            "Writing UQFF (`write_uqff`) while loading from UQFF (`from_uqff`) is not supported."
        );
    }
    if wants_imatrix && i.loading_from_uqff {
        anyhow::bail!(
            "Imatrix or calibration input cannot be combined with loading from UQFF; UQFF weights take precedence over applying ISQ."
        );
    }
    if moqe_is_inert(
        i.organization,
        i.in_situ_quant,
        i.has_write_uqff,
        i.loading_from_uqff,
    ) {
        tracing::warn!(
            "ISQ organization `moqe` has no effect without an active ISQ or UQFF-write target; pre-quantized GGUF/UQFF weights are loaded as-is. Use `--isq <type>` to quantize routed experts."
        );
    }
    let topology_overrides = if i.loading_from_uqff {
        i.topology_overrides
            .iter()
            .filter_map(|override_entry| {
                override_entry
                    .device
                    .as_ref()
                    .map(|device| inference_quant::ImmediateIsqOverride {
                        predicate: override_entry.predicate.clone(),
                        layer_range: override_entry.layer_range.clone(),
                        ty: None,
                        device: Some(device.clone()),
                    })
            })
            .collect::<Vec<_>>()
    } else {
        i.topology_overrides.clone()
    };

    // a Hessian collection or an EXL3 write tracks every layer unquantized, as a UQFF write does
    let allow_immediate_cli = !i.loading_from_uqff
        && (i.in_situ_quant.is_some() || i.has_write_uqff || i.has_calibrated_write);
    let write_types = if i.has_write_uqff {
        i.write_uqff_types.map(|types| {
            if types.is_empty() {
                i.in_situ_quant.into_iter().collect()
            } else {
                types
            }
        })
    } else {
        None
    };
    let (immediate_predicates, promoted_predicates) =
        resolve_isq_predicates(i.loader, i.config, i.organization)?;
    let has_typed_topology_override = topology_overrides
        .iter()
        .any(|override_entry| override_entry.ty.is_some());
    if allow_immediate_cli
        && matches!(i.organization, IsqOrganization::MoeExpertsOnly)
        && immediate_predicates.is_empty()
        && !has_typed_topology_override
    {
        anyhow::bail!(
            "MoQE quantization is not supported for this model because no routed-expert weights were identified. Use `--isq-organization default`, add a typed topology override, or choose a model with MoQE support."
        );
    }
    let uqff_quantize_predicates = (i.has_write_uqff
        && matches!(i.organization, IsqOrganization::MoeExpertsOnly))
    .then(|| immediate_predicates.clone());

    let mut immediate_ty = None;
    if allow_immediate_cli {
        immediate_ty = if i.has_write_uqff {
            None
        } else {
            i.in_situ_quant
        };
        if let Some(types) = &write_types {
            info!("Preparing UQFF output for [{}].", format_isq_types(types));
        } else if let Some(ty) = i.in_situ_quant {
            let sensitive_ty = ty.promote_for_sensitive_tensor();
            if sensitive_ty == ty || promoted_predicates.is_empty() {
                info!("Quantizing model weights to {ty}.");
            } else {
                info!(
                    "Quantizing model weights to {ty}, with sensitive tensors using {sensitive_ty}."
                );
            }
        }
        if immediate_predicates.is_empty() {
            tracing::warn!(
                "No predicates for this model and ISQ setting detected. ISQ will not be applied to any weights!"
            );
        }

        let capture = capture_mode(i.has_write_uqff, i.has_calibrated_write, wants_imatrix);
        let (executor, num_threads) = inference_quant::create_isq_executor(
            inference_quant::IsqExecutorConfig::new(immediate_ty),
        );
        tracing::debug!("Using {num_threads} worker thread(s) for weight quantization.");
        inference_quant::set_immediate_isq_config(
            inference_quant::ImmediateIsqConfig::new(immediate_ty, immediate_predicates, capture)
                .with_promoted_predicates(promoted_predicates.clone())
                .with_overrides(topology_overrides.clone()),
            executor,
        );
    } else if !topology_overrides.is_empty() {
        let (executor, num_threads) = inference_quant::create_isq_executor(
            inference_quant::IsqExecutorConfig::new(immediate_ty),
        );
        tracing::debug!("Using {num_threads} worker thread(s) for weight quantization.");
        inference_quant::set_immediate_isq_config(
            inference_quant::ImmediateIsqConfig::new(
                immediate_ty,
                Vec::new(),
                capture_mode(i.has_write_uqff, i.has_calibrated_write, wants_imatrix),
            )
            .with_promoted_predicates(promoted_predicates)
            .with_overrides(topology_overrides.clone()),
            executor,
        );
    }

    let use_immediate = allow_immediate_cli || !topology_overrides.is_empty();
    let loading_isq = !use_immediate && !i.loading_from_uqff && i.in_situ_quant.is_some();

    // Load onto the regular device if not using isq.
    // For immediate ISQ on discrete GPUs, load to CPU: the mapper will set the correct target
    // device per-layer, and linear constructors will override to CPU for ISQ-targeted weights.
    // On integrated/unified memory systems (e.g. Grace Blackwell), CPU and GPU share memory,
    // so we load directly to the device.
    let load_device = if i.has_write_uqff {
        Device::Cpu
    } else if i.has_calibrated_write {
        i.device.clone()
    } else if !loading_isq {
        if use_immediate && !crate::utils::normal::is_integrated_gpu(i.device) {
            Device::Cpu
        } else {
            i.device.clone()
        }
    } else {
        Device::Cpu
    };

    Ok(IsqLoadPlan {
        wants_imatrix,
        immediate_isq_installed: use_immediate,
        capture: capture_mode(i.has_write_uqff, i.has_calibrated_write, wants_imatrix),
        write_types,
        uqff_quantize_predicates,
        loading_isq,
        load_device,
        expects_quantized_selection: allow_immediate_cli,
        _scope: ImmediateIsqScope,
    })
}

fn capture_mode(
    has_write_uqff: bool,
    has_calibrated_write: bool,
    wants_imatrix: bool,
) -> inference_quant::IsqCaptureMode {
    if has_write_uqff {
        inference_quant::IsqCaptureMode::CaptureAll
    } else if has_calibrated_write {
        inference_quant::IsqCaptureMode::CaptureAllResident
    } else if wants_imatrix {
        inference_quant::IsqCaptureMode::CaptureMatches
    } else {
        inference_quant::IsqCaptureMode::Immediate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Nemotron-H: a mixer and its feed-forward are one mapped block, a Mamba layer with none is one alone, and a
    // layer past the groups (an MTP head) stays after them
    #[test]
    fn checkpoint_layers_fold_into_their_mapped_layers() {
        let resident = [10, 1, 20, 2, 30, 7];
        let groups = [0, 0, 1, 1, 2];
        assert_eq!(fold_layer_groups(&resident, &groups), vec![11, 22, 30, 7]);
    }

    // an embedding and head each charged 970 for 515: the plan keeps their bytes and what else it counted
    #[test]
    fn source_ends_replace_the_rounded_estimate() {
        let sizes = |non_mapped| AutoDeviceMapSizes {
            layer_sizes_in_bytes: vec![100],
            non_mapped_size_in_bytes: non_mapped,
            non_mapped_layer_sizes_in_bytes: Vec::new(),
            total_model_size_in_bytes: 100 + non_mapped,
        };
        let end = Some(EndBytes {
            estimated: 970,
            resident: 515,
        });
        let both = sizes(2000).with_source_ends([end, end], false);
        assert_eq!(both.non_mapped_size_in_bytes, 2000 - 2 * 455);
        assert_eq!(both.total_model_size_in_bytes, 100 + 2000 - 2 * 455);
        // the embedding already left with the host's: only the head's rounding comes off
        let host = sizes(1030).with_source_ends([end, end], true);
        assert_eq!(host.non_mapped_size_in_bytes, 1030 - 455);
        // a loader that charged less than the source's rounding: never below the ends' own bytes
        let low = sizes(1100).with_source_ends([end, end], false);
        assert_eq!(low.non_mapped_size_in_bytes, 1030);
    }

    struct Loader;

    struct NoMoqeLoader;

    impl IsqModelLoader for NoMoqeLoader {
        fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<regex::Regex>> {
            Ok(Vec::new())
        }
    }

    impl IsqModelLoader for Loader {
        fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<regex::Regex>> {
            Ok(vec![
                regex::Regex::new(r"^model\.embed_tokens\.weight$")?,
                regex::Regex::new(r"^lm_head\.weight$")?,
            ])
        }

        fn immediate_isq_predicates(&self, _config: &str) -> Result<Vec<regex::Regex>> {
            Ok(vec![regex::Regex::new(r"^model\.layers\.")?])
        }

        fn immediate_isq_predicates_moqe(&self, _config: &str) -> Result<Vec<regex::Regex>> {
            Ok(vec![regex::Regex::new(
                r"^model\.layers\.\d+\.mlp\.experts\.",
            )?])
        }
    }

    fn matches(predicates: &[regex::Regex], name: &str) -> bool {
        predicates.iter().any(|predicate| predicate.is_match(name))
    }

    fn tracked_module(key: &str, ty: Option<IsqType>) -> inference_quant::TrackedModule {
        let (_tx, rx) = inference_quant::pending_isq_channel();
        inference_quant::TrackedModule {
            key: key.to_string(),
            ct: std::sync::Arc::new(inference_quant::PendingIsqLayer::new(rx)),
            ty,
            promote_default: false,
            shard: None,
        }
    }

    #[test]
    fn default_selection_includes_model_declared_promoted_tensors() -> Result<()> {
        let (selected, promoted) = resolve_isq_predicates(&Loader, "", IsqOrganization::Default)?;
        assert!(matches(&selected, "model.layers.0.self_attn.q_proj.weight"));
        assert!(matches(&selected, "model.embed_tokens.weight"));
        assert!(matches(&promoted, "model.embed_tokens.weight"));
        Ok(())
    }

    #[test]
    fn moqe_selection_only_includes_experts() -> Result<()> {
        let (selected, promoted) =
            resolve_isq_predicates(&Loader, "", IsqOrganization::MoeExpertsOnly)?;
        assert!(matches(
            &selected,
            "model.layers.0.mlp.experts.0.gate_proj.weight"
        ));
        assert!(!matches(&selected, "lm_head.weight"));
        assert!(!matches(&selected, "model.embed_tokens.weight"));
        assert!(matches(&promoted, "model.embed_tokens.weight"));
        assert!(matches(&promoted, "lm_head.weight"));
        Ok(())
    }

    #[test]
    fn moqe_without_a_quantization_target_is_inert() {
        assert!(moqe_is_inert(
            IsqOrganization::MoeExpertsOnly,
            None,
            false,
            false
        ));
        assert!(moqe_is_inert(
            IsqOrganization::MoeExpertsOnly,
            Some(IsqType::Q4K),
            false,
            true
        ));
        assert!(!moqe_is_inert(
            IsqOrganization::MoeExpertsOnly,
            Some(IsqType::Q4K),
            false,
            false
        ));
        assert!(!moqe_is_inert(
            IsqOrganization::MoeExpertsOnly,
            None,
            true,
            false
        ));
        assert!(!moqe_is_inert(IsqOrganization::Default, None, false, false));
    }

    #[test]
    fn uqff_moqe_plan_preserves_expert_selection() -> Result<()> {
        let plan = resolve_and_install_isq_plan(IsqPlanInputs {
            in_situ_quant: None,
            has_imatrix: false,
            has_calibration: false,
            has_calibrated_write: false,
            write_uqff_types: Some(vec![IsqType::Q4K, IsqType::Q8_0]),
            has_write_uqff: true,
            loading_from_uqff: false,
            organization: IsqOrganization::MoeExpertsOnly,
            topology_overrides: Vec::new(),
            loader: &Loader,
            config: "",
            device: &Device::Cpu,
        })?;

        let predicates = plan
            .uqff_quantize_predicates
            .as_deref()
            .expect("MoQE UQFF writes must retain their expert selection");
        assert!(matches(
            predicates,
            "model.layers.0.mlp.experts.0.down_proj.weight"
        ));
        for native in [
            "lm_head.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.shared_expert.down_proj.weight",
            "model.layers.0.self_attn.q_proj.weight",
        ] {
            assert!(!matches(predicates, native), "{native} must remain native");
        }
        Ok(())
    }

    #[test]
    fn uqff_rejects_duplicate_output_types() {
        let result = resolve_and_install_isq_plan(IsqPlanInputs {
            in_situ_quant: None,
            has_imatrix: false,
            has_calibration: false,
            has_calibrated_write: false,
            write_uqff_types: Some(vec![IsqType::Q4K, IsqType::Q4K]),
            has_write_uqff: true,
            loading_from_uqff: false,
            organization: IsqOrganization::Default,
            topology_overrides: Vec::new(),
            loader: &Loader,
            config: "",
            device: &Device::Cpu,
        });

        let error = result.err().expect("duplicate UQFF types must fail");
        assert!(
            error
                .to_string()
                .contains("Duplicate UQFF output type `q4k`")
        );
    }

    #[test]
    fn uqff_moqe_rejects_models_without_expert_predicates() {
        let result = resolve_and_install_isq_plan(IsqPlanInputs {
            in_situ_quant: None,
            has_imatrix: false,
            has_calibration: false,
            has_calibrated_write: false,
            write_uqff_types: Some(vec![IsqType::Q4K]),
            has_write_uqff: true,
            loading_from_uqff: false,
            organization: IsqOrganization::MoeExpertsOnly,
            topology_overrides: Vec::new(),
            loader: &NoMoqeLoader,
            config: "",
            device: &Device::Cpu,
        });
        let err = result.err().expect("unsupported MoQE UQFF must fail");
        assert!(err.to_string().contains("no routed-expert weights"));
        assert!(err.to_string().contains("--isq-organization default"));
    }

    #[test]
    fn direct_moqe_rejects_models_without_expert_predicates() {
        let result = resolve_and_install_isq_plan(IsqPlanInputs {
            in_situ_quant: Some(IsqType::Q4K),
            has_imatrix: false,
            has_calibration: false,
            has_calibrated_write: false,
            write_uqff_types: None,
            has_write_uqff: false,
            loading_from_uqff: false,
            organization: IsqOrganization::MoeExpertsOnly,
            topology_overrides: Vec::new(),
            loader: &NoMoqeLoader,
            config: "",
            device: &Device::Cpu,
        });
        let err = result.err().expect("unsupported direct MoQE must fail");
        assert!(err.to_string().contains("no routed-expert weights"));
    }

    #[test]
    fn typed_topology_override_allows_moqe_without_model_predicates() -> Result<()> {
        let plan = resolve_and_install_isq_plan(IsqPlanInputs {
            in_situ_quant: None,
            has_imatrix: false,
            has_calibration: false,
            has_calibrated_write: false,
            write_uqff_types: Some(vec![IsqType::Q4K]),
            has_write_uqff: true,
            loading_from_uqff: false,
            organization: IsqOrganization::MoeExpertsOnly,
            topology_overrides: vec![inference_quant::ImmediateIsqOverride {
                predicate: Some(regex::Regex::new(r"^model\.layers\.0\.self_attn\.q_proj")?),
                layer_range: None,
                ty: Some(IsqType::Q8_0),
                device: None,
            }],
            loader: &NoMoqeLoader,
            config: "",
            device: &Device::Cpu,
        })?;

        plan.validate_tracked_selection(&[tracked_module(
            "model.layers.0.self_attn.q_proj",
            Some(IsqType::Q8_0),
        )])?;
        Ok(())
    }

    #[test]
    fn post_load_validation_rejects_predicates_that_match_no_modules() -> Result<()> {
        let plan = resolve_and_install_isq_plan(IsqPlanInputs {
            in_situ_quant: None,
            has_imatrix: false,
            has_calibration: false,
            has_calibrated_write: false,
            write_uqff_types: Some(vec![IsqType::Q4K]),
            has_write_uqff: true,
            loading_from_uqff: false,
            organization: IsqOrganization::MoeExpertsOnly,
            topology_overrides: Vec::new(),
            loader: &Loader,
            config: "",
            device: &Device::Cpu,
        })?;

        let error = plan
            .validate_tracked_selection(&[tracked_module("model.layers.0.self_attn.q_proj", None)])
            .unwrap_err();
        assert!(error.to_string().contains("no model weights matched"));
        Ok(())
    }

    #[test]
    fn device_only_topology_does_not_require_quantized_modules() -> Result<()> {
        let plan = resolve_and_install_isq_plan(IsqPlanInputs {
            in_situ_quant: None,
            has_imatrix: false,
            has_calibration: false,
            has_calibrated_write: false,
            write_uqff_types: None,
            has_write_uqff: false,
            loading_from_uqff: false,
            organization: IsqOrganization::Default,
            topology_overrides: vec![inference_quant::ImmediateIsqOverride {
                predicate: Some(regex::Regex::new(r"^model\.layers\.0\.")?),
                layer_range: None,
                ty: None,
                device: Some(Device::Cpu),
            }],
            loader: &Loader,
            config: "",
            device: &Device::Cpu,
        })?;

        plan.validate_tracked_selection(&[])?;
        Ok(())
    }

    #[test]
    fn uqff_precedence_suppresses_isq_topology_overrides() -> Result<()> {
        inference_quant::clear_immediate_isq();
        let plan = resolve_and_install_isq_plan(IsqPlanInputs {
            in_situ_quant: Some(IsqType::Q4K),
            has_imatrix: false,
            has_calibration: false,
            has_calibrated_write: false,
            write_uqff_types: None,
            has_write_uqff: false,
            loading_from_uqff: true,
            organization: IsqOrganization::Default,
            topology_overrides: vec![inference_quant::ImmediateIsqOverride {
                predicate: Some(regex::Regex::new(r"^model\.layers\.0\.")?),
                layer_range: None,
                ty: Some(IsqType::Q6K),
                device: None,
            }],
            loader: &Loader,
            config: "",
            device: &Device::Cpu,
        })?;

        assert!(!plan.immediate_isq_installed);
        assert!(!plan.loading_isq);
        assert!(inference_quant::get_immediate_isq().is_none());
        Ok(())
    }

    #[test]
    fn uqff_precedence_preserves_topology_device_overrides() -> Result<()> {
        inference_quant::clear_immediate_isq();
        let plan = resolve_and_install_isq_plan(IsqPlanInputs {
            in_situ_quant: Some(IsqType::Q4K),
            has_imatrix: false,
            has_calibration: false,
            has_calibrated_write: false,
            write_uqff_types: None,
            has_write_uqff: false,
            loading_from_uqff: true,
            organization: IsqOrganization::Default,
            topology_overrides: vec![inference_quant::ImmediateIsqOverride {
                predicate: Some(regex::Regex::new(r"^model\.vision_proj\.weight$")?),
                layer_range: None,
                ty: Some(IsqType::Q6K),
                device: Some(Device::Cpu),
            }],
            loader: &Loader,
            config: "",
            device: &Device::Cpu,
        })?;

        assert!(plan.immediate_isq_installed);
        assert!(!plan.loading_isq);
        let params = inference_quant::get_immediate_isq().expect("device override is installed");
        assert_eq!(params.ty, None);
        assert!(params.predicates.is_empty());
        assert_eq!(params.overrides.len(), 1);
        assert_eq!(params.overrides[0].ty, None);
        assert!(
            params.overrides[0]
                .device
                .as_ref()
                .is_some_and(Device::is_cpu)
        );
        assert!(
            params.overrides[0]
                .predicate
                .as_ref()
                .is_some_and(|predicate| predicate.is_match("model.vision_proj.weight"))
        );
        inference_quant::clear_immediate_isq();
        Ok(())
    }

    #[test]
    fn quantized_prepared_sources_keep_immediate_isq_enabled() -> Result<()> {
        inference_quant::clear_immediate_isq();
        let plan = resolve_and_install_isq_plan(IsqPlanInputs {
            in_situ_quant: Some(IsqType::Q4K),
            has_imatrix: false,
            has_calibration: false,
            has_calibrated_write: false,
            write_uqff_types: None,
            has_write_uqff: false,
            loading_from_uqff: false,
            organization: IsqOrganization::Default,
            topology_overrides: Vec::new(),
            loader: &Loader,
            config: "",
            device: &Device::Cpu,
        })?;

        assert!(plan.immediate_isq_installed);
        assert!(!plan.loading_isq);
        assert!(inference_quant::get_immediate_isq().is_some());
        inference_quant::clear_immediate_isq();
        Ok(())
    }

    #[test]
    fn inactive_plan_clears_stale_immediate_isq() -> Result<()> {
        inference_quant::set_immediate_isq(
            Some(IsqType::Q4K),
            vec![regex::Regex::new(r"^model\.layers\.")?],
            inference_quant::IsqCaptureMode::Immediate,
        );

        let _plan = resolve_and_install_isq_plan(IsqPlanInputs {
            in_situ_quant: None,
            has_imatrix: false,
            has_calibration: false,
            has_calibrated_write: false,
            write_uqff_types: None,
            has_write_uqff: false,
            loading_from_uqff: false,
            organization: IsqOrganization::Default,
            topology_overrides: Vec::new(),
            loader: &Loader,
            config: "",
            device: &Device::Cpu,
        })?;

        assert!(inference_quant::get_immediate_isq().is_none());
        Ok(())
    }

    #[test]
    fn dropping_plan_clears_immediate_isq() -> Result<()> {
        let plan = resolve_and_install_isq_plan(IsqPlanInputs {
            in_situ_quant: Some(IsqType::Q4K),
            has_imatrix: false,
            has_calibration: false,
            has_calibrated_write: false,
            write_uqff_types: None,
            has_write_uqff: false,
            loading_from_uqff: false,
            organization: IsqOrganization::Default,
            topology_overrides: Vec::new(),
            loader: &Loader,
            config: "",
            device: &Device::Cpu,
        })?;

        assert!(inference_quant::get_immediate_isq().is_some());
        drop(plan);
        assert!(inference_quant::get_immediate_isq().is_none());
        Ok(())
    }

    #[test]
    fn prepared_weight_source_requantization_sizes_for_target() {
        let dtype = DType::BF16;
        for target in [IsqType::Q8_0, IsqType::Q2K] {
            let sizing = resolve_auto_device_map_sizing(false, true, Some(target));
            let AutoDeviceMapSizing::Isq(selected) = sizing else {
                panic!("prepared source requantization should size for the target")
            };
            assert_eq!(selected.pack_factor(dtype), target.pack_factor(dtype));
        }
    }

    #[test]
    fn uqff_and_prepared_source_sizing_precedence_is_stable() {
        assert_eq!(
            resolve_auto_device_map_sizing(true, true, Some(IsqType::Q2K)),
            AutoDeviceMapSizing::Uqff
        );
        assert_eq!(
            resolve_auto_device_map_sizing(false, true, None),
            AutoDeviceMapSizing::PreparedWeightSource
        );
        assert_eq!(
            resolve_auto_device_map_sizing(false, false, None),
            AutoDeviceMapSizing::Checkpoint
        );
    }

    #[test]
    fn uqff_rejects_calibration_input() {
        let result = resolve_and_install_isq_plan(IsqPlanInputs {
            in_situ_quant: Some(IsqType::Q4K),
            has_imatrix: false,
            has_calibration: true,
            has_calibrated_write: false,
            write_uqff_types: None,
            has_write_uqff: false,
            loading_from_uqff: true,
            organization: IsqOrganization::Default,
            topology_overrides: Vec::new(),
            loader: &Loader,
            config: "",
            device: &Device::Cpu,
        });
        let Err(err) = result else {
            panic!("UQFF calibration input should be rejected");
        };

        assert!(err.to_string().contains("cannot be combined"));
        assert!(err.to_string().contains("UQFF weights take precedence"));
    }
    // Two mapped layers of 100 bytes (80 in experts) and an MTP head estimated at 500: the source holds the head at
    // 300 (240 in experts), and with 2 of 4 experts cached the head keeps its slots, the largest stack its staging
    #[test]
    fn an_mtp_head_takes_the_source_bytes_and_offloads_its_experts() {
        let sizes = AutoDeviceMapSizes {
            layer_sizes_in_bytes: vec![100, 100],
            non_mapped_size_in_bytes: 550,
            non_mapped_layer_sizes_in_bytes: vec![500],
            total_model_size_in_bytes: 750,
        }
        .with_source_layers(vec![100, 100, 300])
        .with_experts_cached(&[80, 80, 240], &[4, 4, 4], 2, None);
        assert_eq!(sizes.layer_sizes_in_bytes, [80, 80]);
        assert_eq!(sizes.non_mapped_layer_sizes_in_bytes, [240]);
        assert_eq!(sizes.non_mapped_size_in_bytes, 50 + 240 + 240);
        assert_eq!(sizes.total_model_size_in_bytes, 160 + 530);
    }

    // The same head with its experts resident at 90 bytes requantized: it keeps no slots, and only the mapped layers'
    // experts size the staging (80)
    #[test]
    fn a_resident_mtp_head_takes_its_requantized_bytes_and_no_staging() {
        let sizes = AutoDeviceMapSizes {
            layer_sizes_in_bytes: vec![100, 100],
            non_mapped_size_in_bytes: 550,
            non_mapped_layer_sizes_in_bytes: vec![500],
            total_model_size_in_bytes: 750,
        }
        .with_source_layers(vec![100, 100, 300])
        .with_experts_cached(&[80, 80, 240], &[4, 4, 4], 2, Some(90));
        assert_eq!(sizes.layer_sizes_in_bytes, [80, 80]);
        assert_eq!(sizes.non_mapped_layer_sizes_in_bytes, [150]);
        assert_eq!(sizes.non_mapped_size_in_bytes, 50 + 150 + 80);
        assert_eq!(sizes.total_model_size_in_bytes, 160 + 280);
    }

    // Puzzle's layers hold their own expert counts: 2 cached of 4 keeps 3 of 4 experts' bytes, 2 of 8 keeps 3 of 8, and
    // a dense layer keeps everything
    #[test]
    fn each_layer_caches_slots_of_its_own_experts() {
        let sizes = AutoDeviceMapSizes {
            layer_sizes_in_bytes: vec![100, 100, 100],
            non_mapped_size_in_bytes: 0,
            non_mapped_layer_sizes_in_bytes: Vec::new(),
            total_model_size_in_bytes: 300,
        }
        .with_experts_cached(&[80, 80, 0], &[4, 8, 0], 2, None);
        assert_eq!(sizes.layer_sizes_in_bytes, [20 + 60, 20 + 30, 100]);
        assert_eq!(sizes.non_mapped_size_in_bytes, 80);
    }
}

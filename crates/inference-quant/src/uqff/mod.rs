use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use inference_tensor::nn::var_builder::{Backend, VarBuilderArgs};
use inference_tensor::{DType, Device, Result, Shape, Tensor};
use safetensors::tensor::Dtype;

use crate::{QuantizedSerdeType, QuantizedWeightSource, Shard, ShardedSafeTensors};

mod cache;
mod reader;
mod report;
mod tensor;
mod tracker;

pub use cache::IsqCache;
pub use reader::UqffReader;
pub use report::{
    QuantizationIssue, QuantizationReport, UQFF_REPORT_JSON, UqffArtifactFile, UqffArtifactGroup,
    UqffArtifacts, UqffFallbackReport, UqffGeneratedBy, UqffInspection, UqffLayerReport,
    UqffMetadataSummary, UqffOutputReport, UqffReport, UqffReportOptions, UqffTensorSummary,
    UqffVerifyOptions, UqffVerifyResult, build_output_report_from_layers, build_uqff_report,
    build_uqff_report_from_artifacts, inspect_uqff_artifacts, inspect_uqff_path,
    stored_type_from_tensors, verify_uqff_artifacts, verify_uqff_path, write_uqff_report,
};
pub use tensor::UqffTensor;
pub use tracker::{TrackedModule, Tracker};

pub const UQFF_VERSION_MAJOR: u32 = 1;
pub const UQFF_VERSION_MINOR: u32 = 2;
pub const UQFF_VERSION_PATCH: u32 = 0;
pub(crate) const UQFF_VERSION_MAJOR_KEY: &str = "uqff.version.major";
pub(crate) const UQFF_VERSION_MINOR_KEY: &str = "uqff.version.minor";
pub(crate) const UQFF_VERSION_PATCH_KEY: &str = "uqff.version.patch";
pub(crate) const UQFF_WEIGHT_FORMAT_SUFFIX: &str = "weight.format";

#[derive(Clone, Debug)]
pub struct UqffTensorHeader {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct UqffLayerHeaderView<'a> {
    prefix: &'a str,
    tensors: &'a HashMap<String, UqffTensorHeader>,
}

impl<'a> UqffLayerHeaderView<'a> {
    pub fn new(prefix: &'a str, tensors: &'a HashMap<String, UqffTensorHeader>) -> Self {
        Self { prefix, tensors }
    }

    pub fn tensor(&self, suffix: &str) -> Option<&UqffTensorHeader> {
        self.tensors.get(&format!("{}.{suffix}", self.prefix))
    }

    pub fn has(&self, suffix: &str) -> bool {
        self.tensor(suffix).is_some()
    }

    pub fn scalar(&self, suffix: &str, dtype: Dtype) -> bool {
        self.tensor(suffix)
            .is_some_and(|tensor| tensor.dtype == dtype && tensor.shape.is_empty())
    }

    pub fn tensor_dtype(&self, suffix: &str, dtype: Dtype) -> bool {
        self.tensor(suffix)
            .is_some_and(|tensor| tensor.dtype == dtype && !tensor.shape.is_empty())
    }

    pub fn u32_vector(&self, suffix: &str) -> bool {
        self.tensor(suffix)
            .is_some_and(|tensor| tensor.dtype == Dtype::U32 && tensor.shape.len() == 1)
    }

    pub fn exact_weight_suffixes(&self, allowed: &[&str]) -> bool {
        let allowed = allowed.iter().copied().collect::<HashSet<_>>();
        self.tensors
            .keys()
            .filter_map(|name| self.weight_suffix(name))
            .all(|suffix| allowed.contains(suffix))
            && allowed.iter().all(|suffix| self.has(suffix))
    }

    fn weight_suffix<'b>(&self, name: &'b str) -> Option<&'b str> {
        let suffix = name.strip_prefix(self.prefix)?.strip_prefix('.')?;
        if suffix == "weight" || suffix.starts_with("weight.") {
            Some(suffix)
        } else {
            None
        }
    }
}

#[derive(Clone, Debug)]
pub struct UqffHeaderMatch {
    pub serde_type: QuantizedSerdeType,
}

/// Version tensors prepended to every UQFF tensor stream.
pub fn uqff_version_tensors() -> Vec<UqffTensor> {
    vec![
        UqffTensor::from_u32_scalar(UQFF_VERSION_MAJOR_KEY, UQFF_VERSION_MAJOR),
        UqffTensor::from_u32_scalar(UQFF_VERSION_MINOR_KEY, UQFF_VERSION_MINOR),
        UqffTensor::from_u32_scalar(UQFF_VERSION_PATCH_KEY, UQFF_VERSION_PATCH),
    ]
}

/// Resolve a shard against logical dims: `None` for a full load, else `(dim, start, len)`.
pub fn shard_range(shard: Shard, dims: &[usize]) -> Result<Option<(usize, usize, usize)>> {
    match shard {
        Shard::Simple {
            dim,
            rank,
            world_size,
        } => {
            let size = *dims.get(dim).ok_or_else(|| {
                inference_tensor::Error::Msg(format!(
                    "Cannot shard dimension {dim} of rank-{} tensor.",
                    dims.len()
                ))
            })?;
            if world_size == 0 {
                inference_tensor::bail!("Shard world size must be non-zero.");
            }
            if rank >= world_size {
                inference_tensor::bail!("Shard rank {rank} is outside world size {world_size}.");
            }
            if world_size == 1 {
                return Ok(None);
            }
            if !size.is_multiple_of(world_size) {
                inference_tensor::bail!(
                    "Weight shard dim {dim} of size {size} is not divisible by world size {world_size}."
                );
            }
            let len = size / world_size;
            Ok(Some((dim, rank * len, len)))
        }
        Shard::Offset { dim, offset, len } => {
            let size = *dims.get(dim).ok_or_else(|| {
                inference_tensor::Error::Msg(format!(
                    "Cannot shard dimension {dim} of rank-{} tensor.",
                    dims.len()
                ))
            })?;
            let end = offset
                .checked_add(len)
                .ok_or_else(|| inference_tensor::Error::Msg("Shard range overflow.".to_string()))?;
            if end > size {
                inference_tensor::bail!(
                    "Shard range {offset}..{end} exceeds dimension {dim} of size {size}."
                );
            }
            if offset == 0 && len == size {
                Ok(None)
            } else {
                Ok(Some((dim, offset, len)))
            }
        }
    }
}

/// How a shard maps onto a layer's bias.
pub enum BiasShard {
    /// Embed the full bias (no shard, or a shard the bias is independent of).
    Full,
    /// Do not embed: the input dim is sharded, so the caller adds the bias post-reduce.
    Skip,
    /// A non-input weight dim is sharded; embed the matching bias slice.
    Narrow {
        dim: usize,
        start: usize,
        len: usize,
    },
}

pub fn bias_shard(range: Option<(usize, usize, usize)>, weight_rank: usize) -> BiasShard {
    if weight_rank < 2 {
        return if range.is_none() {
            BiasShard::Full
        } else {
            BiasShard::Skip
        };
    }
    match range {
        None => BiasShard::Full,
        Some((dim, _, _)) if dim == weight_rank - 1 => BiasShard::Skip,
        Some((dim, start, len)) if dim < weight_rank - 1 => BiasShard::Narrow { dim, start, len },
        Some(_) => BiasShard::Skip,
    }
}

/// `range` of a weight on its packed counterpart, which stores `packing` values of `packed_axis` in one element.
pub(crate) fn packed_shard(
    range: Option<(usize, usize, usize)>,
    packed_axis: usize,
    packing: usize,
) -> Shard {
    let Some((dim, start, len)) = range else {
        return Shard::default();
    };
    let packing = if dim == packed_axis { packing } else { 1 };
    Shard::Offset {
        dim,
        offset: start / packing,
        len: len / packing,
    }
}

/// The `bias` beside a checkpoint weight of `[..dims, in]` loaded over `range`.
pub(crate) fn checkpoint_bias(
    vb: &ShardedVarBuilder,
    dims: &[usize],
    range: Option<(usize, usize, usize)>,
) -> Result<Option<Tensor>> {
    match bias_shard(range, dims.len() + 1) {
        BiasShard::Skip => Ok(None),
        BiasShard::Full => vb.get(dims, "bias").map(Some),
        BiasShard::Narrow { dim, start, len } => {
            let shard = Shard::Offset {
                dim,
                offset: start,
                len,
            };
            vb.get_with_hints(dims, "bias", shard).map(Some)
        }
    }
}

pub(crate) fn tensor_with_suffix<'a>(
    tensors: &'a [UqffTensor],
    prefix: &str,
    suffix: &str,
) -> Option<&'a UqffTensor> {
    let key = format!("{prefix}.{suffix}");
    tensors.iter().find(|tensor| tensor.name() == key)
}

pub(crate) fn u8_scalar_with_suffix(
    tensors: &[UqffTensor],
    prefix: &str,
    suffix: &str,
) -> Result<u8> {
    tensor_with_suffix(tensors, prefix, suffix)
        .ok_or_else(|| inference_tensor::Error::Msg(format!("Missing `{prefix}.{suffix}`")))?
        .scalar_u8()
}

pub(crate) fn u32_scalar_with_suffix(
    tensors: &[UqffTensor],
    prefix: &str,
    suffix: &str,
) -> Result<u32> {
    tensor_with_suffix(tensors, prefix, suffix)
        .ok_or_else(|| inference_tensor::Error::Msg(format!("Missing `{prefix}.{suffix}`")))?
        .scalar_u32()
}

/// Slice raw block-quantized data along `dim`. The last dim is packed: `block` elements per
/// `block_bytes` bytes, and rows must be whole blocks.
pub fn slice_blocked_data(
    data: &[u8],
    dims: &[usize],
    block: usize,
    block_bytes: usize,
    dim: usize,
    start: usize,
    len: usize,
) -> Result<Vec<u8>> {
    if block == 0 || block_bytes == 0 {
        inference_tensor::bail!("Packed block sizes must be non-zero.");
    }
    let Some(&last) = dims.last() else {
        inference_tensor::bail!("Cannot shard scalar packed data.");
    };
    let size = *dims.get(dim).ok_or_else(|| {
        inference_tensor::Error::Msg(format!(
            "Cannot shard dimension {dim} of rank-{} packed tensor.",
            dims.len()
        ))
    })?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| inference_tensor::Error::Msg("Packed shard range overflow.".to_string()))?;
    if end > size {
        inference_tensor::bail!(
            "Packed shard range {start}..{end} exceeds dimension {dim} of size {size}."
        );
    }
    if !last.is_multiple_of(block) {
        inference_tensor::bail!(
            "Cannot shard block-quantized data: last dim {last} is not a multiple of block size {block}."
        );
    }
    let row_bytes = (last / block).checked_mul(block_bytes).ok_or_else(|| {
        inference_tensor::Error::Msg("Packed row byte size overflow.".to_string())
    })?;
    let rows = dims[..dims.len() - 1]
        .iter()
        .try_fold(1usize, |count, size| {
            count.checked_mul(*size).ok_or_else(|| {
                inference_tensor::Error::Msg("Packed tensor row count overflow.".to_string())
            })
        })?;
    let expected_bytes = rows.checked_mul(row_bytes).ok_or_else(|| {
        inference_tensor::Error::Msg("Packed tensor byte size overflow.".to_string())
    })?;
    if data.len() < expected_bytes {
        inference_tensor::bail!(
            "Packed tensor needs {expected_bytes} bytes for shape {dims:?}, but only {} are available.",
            data.len()
        );
    }
    if dim == dims.len() - 1 {
        if !start.is_multiple_of(block) || !len.is_multiple_of(block) {
            inference_tensor::bail!(
                "Sharding the packed dim requires block alignment: start {start}, len {len}, block {block}."
            );
        }
        let off = start / block * block_bytes;
        let sub = len / block * block_bytes;
        let mut out = Vec::with_capacity(rows * sub);
        for row in 0..rows {
            let base = row * row_bytes + off;
            out.extend_from_slice(&data[base..base + sub]);
        }
        Ok(out)
    } else {
        let inner = dims[dim + 1..dims.len() - 1]
            .iter()
            .try_fold(1usize, |count, size| {
                count.checked_mul(*size).ok_or_else(|| {
                    inference_tensor::Error::Msg("Packed tensor inner size overflow.".to_string())
                })
            })?;
        let chunk_bytes = inner.checked_mul(row_bytes).ok_or_else(|| {
            inference_tensor::Error::Msg("Packed tensor chunk size overflow.".to_string())
        })?;
        let pre = dims[..dim].iter().try_fold(1usize, |count, size| {
            count.checked_mul(*size).ok_or_else(|| {
                inference_tensor::Error::Msg("Packed tensor outer size overflow.".to_string())
            })
        })?;
        let capacity = pre
            .checked_mul(len)
            .and_then(|value| value.checked_mul(chunk_bytes))
            .ok_or_else(|| {
                inference_tensor::Error::Msg("Packed shard byte size overflow.".to_string())
            })?;
        let mut out = Vec::with_capacity(capacity);
        for p in 0..pre {
            let base = (p * dims[dim] + start) * chunk_bytes;
            out.extend_from_slice(&data[base..base + len * chunk_bytes]);
        }
        Ok(out)
    }
}

pub struct QuantizedExpertKeys {
    pub gate: String,
    pub up: String,
    pub down: String,
}

impl QuantizedExpertKeys {
    pub fn new(experts_prefix: &str) -> Self {
        Self {
            gate: format!("{experts_prefix}.gate_proj"),
            up: format!("{experts_prefix}.up_proj"),
            down: format!("{experts_prefix}.down_proj"),
        }
    }
}

pub type UqffExpertKeys = QuantizedExpertKeys;

/// How a checkpoint stores a weight, when not as `[out, in]` with the heads in the model's order.
#[derive(Clone, Copy, Debug)]
pub enum StoredLayout {
    /// `[in, out]`, as GPT-2's `Conv1D` keeps its weights.
    Transposed,
    /// Along `dim`, `repeats` runs of `groups` heads: head `r * groups + g` reads as head `g * repeats + r`.
    TiledHeads {
        dim: usize,
        repeats: usize,
        groups: usize,
    },
    /// A fused q/k/v projection's rows as each K/V head's queries, key and value, one K/V head after another; read as
    /// all queries, then all keys, then all values (InternLM 2).
    QkvByKvHead { kv_heads: usize, queries: usize },
    /// Less this, which the module adds (PLaMo's norms).
    Offset(f64),
}

impl StoredLayout {
    // the others say how a weight alone is stored
    fn covers_bias(self) -> bool {
        matches!(self, Self::QkvByKvHead { .. })
    }

    fn read(self, stored: &Tensor) -> Result<Tensor> {
        match self {
            Self::Transposed => stored.t(),
            Self::Offset(offset) => stored + offset,
            Self::TiledHeads {
                dim,
                repeats,
                groups,
            } => {
                let dims = stored.dims();
                let mut split = dims[..dim].to_vec();
                split.extend([repeats, groups, dims[dim] / (repeats * groups)]);
                split.extend(&dims[dim + 1..]);
                stored
                    .reshape(split)?
                    .transpose(dim, dim + 1)?
                    .reshape(dims)
            }
            Self::QkvByKvHead { kv_heads, queries } => {
                let (rows, input) = (stored.dim(0)?, &stored.dims()[1..]);
                let head_dim = rows / (kv_heads * (queries + 2));
                let heads = stored.reshape([&[kv_heads, queries + 2, head_dim], input].concat())?;
                let part = |start, len| {
                    heads
                        .narrow(1, start, len)?
                        .contiguous()?
                        .reshape([&[kv_heads * len * head_dim], input].concat())
                };
                Tensor::cat(
                    &[part(0, queries)?, part(queries, 1)?, part(queries + 1, 1)?],
                    0,
                )
            }
        }
    }
}

/// A module whose rows are one of `of` equal parts of the module `within`, stored beside it (Refact's `kv`), or of each of
/// its `runs` equal runs of rows (MiniCPM5 MoE's heads, each a query and then its gate).
#[derive(Clone, Copy, Debug)]
pub struct StoredPart {
    pub module: &'static str,
    pub within: &'static str,
    pub index: usize,
    pub of: usize,
    pub runs: usize,
}

impl StoredPart {
    /// `module` by the name the checkpoint has it under.
    pub const fn whole(module: &'static str, within: &'static str) -> Self {
        Self {
            module,
            within,
            index: 0,
            of: 1,
            runs: 1,
        }
    }

    /// The name this part of the tensor `stored` goes by, where that is of the module it is within.
    pub fn of_tensor(self, stored: &str) -> Option<String> {
        let (path, kind) = stored.rsplit_once('.')?;
        let parent = path.strip_suffix(self.within)?;
        (parent.is_empty() || parent.ends_with('.'))
            .then(|| format!("{parent}{}.{kind}", self.module))
    }

    fn read(self, stored: &Tensor) -> Result<Tensor> {
        let rows = stored.dim(0)?;
        let parts = self.of * self.runs;
        if !rows.is_multiple_of(parts) {
            inference_tensor::bail!("{rows} rows of `{}` in {parts} parts", self.within);
        }
        let rows = rows / parts;
        if self.runs == 1 {
            return stored.narrow(0, self.index * rows, rows)?.contiguous();
        }
        let rest = &stored.dims()[1..];
        stored
            .reshape([&[self.runs, self.of, rows], rest].concat())?
            .narrow(1, self.index, 1)?
            .contiguous()?
            .reshape([&[self.runs * rows], rest].concat())
    }
}

static NEXT_LOAD_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Clone)]
pub struct ShardedVarBuilder {
    load_id: u64,
    base: VarBuilderArgs<'static, ShardedSafeTensors>,
    tracker: Tracker,
    weight_source: Option<Arc<dyn QuantizedWeightSource>>,
    shapes: Option<Arc<HashMap<String, Vec<usize>>>>,
    stored_dtypes: Arc<HashMap<String, ::safetensors::Dtype>>,
    lora_registry: Option<Arc<crate::LoraLayerRegistry>>,
    embeddings_on_host: bool,
    moe_expert_cache: Option<usize>,
    stored_layouts: Arc<[(&'static str, StoredLayout)]>,
    stored_parts: Arc<[StoredPart]>,
}

impl ShardedVarBuilder {
    pub fn from_varbuilder(base: VarBuilderArgs<'static, ShardedSafeTensors>) -> Self {
        Self {
            load_id: NEXT_LOAD_ID.fetch_add(1, Ordering::Relaxed),
            base,
            tracker: Tracker::new(),
            weight_source: None,
            shapes: None,
            stored_dtypes: Default::default(),
            lora_registry: None,
            embeddings_on_host: false,
            moe_expert_cache: None,
            stored_layouts: Arc::default(),
            stored_parts: Arc::default(),
        }
    }

    /// The same for every builder derived from one root: the layers of one model.
    pub fn load_id(&self) -> u64 {
        self.load_id
    }

    /// Token embedding tables built from this builder go to pinned host memory the GPU reads over the bus.
    pub fn with_embeddings_on_host(mut self, on: bool) -> Self {
        self.embeddings_on_host = on;
        self
    }

    pub fn embeddings_on_host(&self) -> bool {
        self.embeddings_on_host
    }

    /// MoE experts built from this builder stay in host memory, with this many per layer cached on the GPU.
    pub fn with_moe_expert_cache(mut self, experts: Option<usize>) -> Self {
        self.moe_expert_cache = experts;
        self
    }

    pub fn moe_expert_cache(&self) -> Option<usize> {
        self.moe_expert_cache
    }

    /// Weights of the modules with these names (`q_proj`) are rearranged from the layout the checkpoint has them in.
    pub fn with_stored_layouts(mut self, layouts: &[(&'static str, StoredLayout)]) -> Self {
        self.stored_layouts = layouts.into();
        self
    }

    /// Modules the checkpoint stores as parts of others; one it has under the module's own name is read as it is, unless
    /// that is what it is a part of.
    pub fn with_stored_parts(mut self, parts: &[StoredPart]) -> Self {
        self.stored_parts = parts.into();
        self
    }

    // the full name of the tensor that holds `name`, and which part of it that is
    fn stored_part(&self, name: &str) -> Option<(String, StoredPart)> {
        if self.stored_parts.is_empty() {
            return None;
        }
        let own = self.base.contains_tensor(name);
        let name = crate::safetensors::full_tensor_name(self, name);
        let (module, kind) = name.rsplit_once('.')?;
        let (parent, module) = module.rsplit_once('.')?;
        let part = *self
            .stored_parts
            .iter()
            .find(|part| part.module == module && (!own || part.within == module))?;
        let source = format!("{parent}.{}.{kind}", part.within);
        let stored = self.base.root().contains_tensor(&source);
        stored.then_some((source, part))
    }

    fn stored_layout(&self, name: &str) -> Option<StoredLayout> {
        // a GGUF's converter, or the model that wrote a UQFF, already read them
        if self.stored_layouts.is_empty() || self.weight_source.is_some() {
            return None;
        }
        let name = crate::safetensors::full_tensor_name(self, name);
        let (module, kind) = name.rsplit_once('.')?;
        let module = module.rsplit('.').next()?;
        let (_, layout) = *self
            .stored_layouts
            .iter()
            .find(|(stored, _)| *stored == module)?;
        (kind == "weight" || kind == "bias" && layout.covers_bias()).then_some(layout)
    }

    pub(crate) fn with_shapes(mut self, shapes: HashMap<String, Vec<usize>>) -> Self {
        self.shapes = Some(Arc::new(shapes));
        self
    }

    /// Shape of `name` under the current prefix, when the backing store exposes an index.
    pub fn tensor_shape(&self, name: &str) -> Option<&[usize]> {
        let full = crate::safetensors::full_tensor_name(self, name);
        self.shapes.as_ref()?.get(&full).map(|s| &s[..])
    }

    pub(crate) fn with_stored_dtypes(
        mut self,
        dtypes: HashMap<String, ::safetensors::Dtype>,
    ) -> Self {
        self.stored_dtypes = Arc::new(dtypes);
        self
    }

    /// The type `name`'s file stores it in, when the backing store tells.
    pub fn stored_dtype(&self, name: &str) -> Option<::safetensors::Dtype> {
        let full = crate::safetensors::full_tensor_name(self, name);
        self.stored_dtypes.get(&full).copied()
    }

    pub fn tensor_names(&self) -> Option<Vec<String>> {
        let mut names = self.shapes.as_ref()?.keys().cloned().collect::<Vec<_>>();
        names.sort();
        Some(names)
    }

    pub fn from_self(&self, base: VarBuilderArgs<'static, ShardedSafeTensors>) -> Self {
        Self {
            load_id: self.load_id,
            base,
            tracker: self.tracker.clone(),
            weight_source: self.weight_source.clone(),
            shapes: self.shapes.clone(),
            stored_dtypes: self.stored_dtypes.clone(),
            lora_registry: self.lora_registry.clone(),
            embeddings_on_host: self.embeddings_on_host,
            moe_expert_cache: self.moe_expert_cache,
            stored_layouts: self.stored_layouts.clone(),
            stored_parts: self.stored_parts.clone(),
        }
    }

    /// Returns the prefix of the `VarBuilder`.
    pub fn prefix(&self) -> String {
        self.base.prefix()
    }

    /// Returns a new `VarBuilder` using the root path.
    pub fn root(&self) -> Self {
        self.from_self(self.base.root())
    }

    /// Returns a new `VarBuilder` with the prefix set to `prefix`.
    pub fn set_prefix(&self, prefix: impl ToString) -> Self {
        self.from_self(self.base.set_prefix(prefix))
    }

    /// Return a new `VarBuilder` adding `s` to the current prefix. This can be think of as `cd`
    /// into a directory.
    pub fn push_prefix<S: ToString>(&self, s: S) -> Self {
        self.from_self(self.base.push_prefix(s))
    }

    /// Short alias for `push_prefix`.
    pub fn pp<S: ToString>(&self, s: S) -> Self {
        self.push_prefix(s)
    }

    /// The device used by default.
    pub fn device(&self) -> &Device {
        self.base.device()
    }

    /// The dtype used by default.
    pub fn dtype(&self) -> DType {
        self.base.dtype()
    }

    /// Clone the VarBuilder tweaking its dtype
    pub fn to_dtype(&self, dtype: DType) -> Self {
        self.from_self(self.base.to_dtype(dtype))
    }

    /// This returns true only if a tensor with the passed in name is available. E.g. when passed
    /// `a`, true is returned if `prefix.a` exists but false is returned if only `prefix.a.b`
    /// exists.
    pub fn contains_tensor(&self, tensor_name: &str) -> bool {
        self.base.contains_tensor(tensor_name) || self.stored_part(tensor_name).is_some()
    }

    /// Retrieve the tensor associated with the given name at the current path.
    pub fn get_with_hints<S: Into<Shape>>(
        &self,
        s: S,
        name: &str,
        hints: <ShardedSafeTensors as Backend>::Hints,
    ) -> Result<Tensor> {
        self.get_with_hints_dtype(s, name, hints, self.dtype())
    }

    /// Retrieve the tensor associated with the given name at the current path.
    pub fn get<S: Into<Shape>>(&self, s: S, name: &str) -> Result<Tensor> {
        self.get_with_hints(s, name, Default::default())
    }

    /// Retrieve the tensor associated with the given name at the current path.
    pub fn get_unchecked(&self, name: &str) -> Result<Tensor> {
        self.base.get_unchecked(name)
    }

    /// Retrieve the tensor associated with the given name & dtype at the current path.
    pub fn get_unchecked_dtype(&self, name: &str, dtype: DType) -> Result<Tensor> {
        self.base.get_unchecked_dtype(name, dtype)
    }

    /// Retrieve the tensor associated with the given name & dtype at the current path.
    pub fn get_with_hints_dtype<S: Into<Shape>>(
        &self,
        s: S,
        name: &str,
        hints: <ShardedSafeTensors as Backend>::Hints,
        dtype: DType,
    ) -> Result<Tensor> {
        self.get_shaped(s.into(), name, hints, dtype)
    }

    fn get_shaped(
        &self,
        expected: Shape,
        name: &str,
        hints: <ShardedSafeTensors as Backend>::Hints,
        dtype: DType,
    ) -> Result<Tensor> {
        let weight = if let Some((source, part)) = self.stored_part(name) {
            part.read(&self.base.root().get_unchecked_dtype(&source, dtype)?)?
        } else if let Some(layout) = self.stored_layout(name) {
            layout.read(&self.base.get_unchecked_dtype(name, dtype)?)?
        } else {
            return self.base.get_with_hints_dtype(expected, name, hints, dtype);
        };
        // callers name the whole tensor's shape, whatever part of it they take
        if weight.shape() != &expected {
            return Err(inference_tensor::Error::UnexpectedShape {
                msg: format!(
                    "shape mismatch for {}",
                    crate::safetensors::full_tensor_name(self, name)
                ),
                expected,
                got: weight.shape().clone(),
            });
        }
        hints.apply_to(&weight)?.contiguous()
    }

    /// Set the device of the VarBuilder.
    pub fn set_device(self, device: Device) -> Self {
        self.from_self(self.base.clone().set_device(device))
    }

    /// Set the dtype of the VarBuilder.
    pub fn set_dtype(self, dtype: DType) -> Self {
        self.from_self(self.base.clone().set_dtype(dtype))
    }

    pub fn tracker(&self) -> &Tracker {
        &self.tracker
    }

    pub fn with_weight_source(mut self, source: Arc<dyn QuantizedWeightSource>) -> Self {
        self.weight_source = Some(source);
        self
    }

    pub fn weight_source(&self) -> Option<&Arc<dyn QuantizedWeightSource>> {
        self.weight_source.as_ref()
    }

    pub fn is_gguf(&self) -> bool {
        self.weight_source
            .as_ref()
            .is_some_and(|source| source.is_gguf())
    }

    pub fn with_uqff_reader(self, reader: Arc<UqffReader>) -> Self {
        self.with_weight_source(reader)
    }

    pub fn with_lora_registry(mut self, registry: Arc<crate::LoraLayerRegistry>) -> Self {
        self.lora_registry = Some(registry);
        self
    }

    pub fn without_lora_registry(mut self) -> Self {
        self.lora_registry = None;
        self
    }

    pub fn lora_registry(&self) -> Option<&Arc<crate::LoraLayerRegistry>> {
        self.lora_registry.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestWeightSource;

    impl QuantizedWeightSource for TestWeightSource {
        fn contains(&self, name: &str) -> bool {
            name == "model.weight"
        }

        fn load_linear(
            &self,
            _key: &str,
            _device: &Device,
            _shard: Shard,
        ) -> Result<Option<Arc<dyn crate::QuantMethod>>> {
            Ok(None)
        }

        fn load_optional_tensor(&self, _name: &str, _device: &Device) -> Result<Option<Tensor>> {
            Ok(None)
        }

        fn shard_alignment(&self, _key: &str) -> Result<usize> {
            Ok(1)
        }

        fn pack_factor(&self, _dtype: DType) -> Result<crate::PackFactor> {
            Ok(crate::PackFactor::ONE)
        }

        fn pack_factor_for(&self, _key: &str, _dtype: DType) -> Result<Option<crate::PackFactor>> {
            Ok(Some(crate::PackFactor::ONE))
        }
    }

    #[test]
    fn weight_source_survives_builder_transforms() {
        let backend: HashMap<String, Tensor> = HashMap::new();
        let vb = ShardedSafeTensors::wrap(backend, DType::F32, Device::Cpu)
            .with_weight_source(Arc::new(TestWeightSource));
        let vb = vb.pp("model").to_dtype(DType::F64);

        assert!(
            vb.weight_source()
                .is_some_and(|source| source.contains("model.weight"))
        );
    }

    #[test]
    fn transposed_modules_read_as_linear_weights() -> Result<()> {
        let stored = Tensor::arange(0f32, 6., &Device::Cpu)?.reshape((2, 3))?;
        let backend = HashMap::from([
            ("h.0.c_fc.weight".to_string(), stored.clone()),
            ("h.0.ln.weight".to_string(), stored),
        ]);
        let vb = ShardedSafeTensors::wrap(backend, DType::F32, Device::Cpu)
            .with_stored_layouts(&[("c_fc", StoredLayout::Transposed)]);
        let layer = vb.pp("h").pp(0);
        let second = Shard::Offset {
            dim: 0,
            offset: 1,
            len: 2,
        };
        let weight = layer
            .pp("c_fc")
            .get_with_hints((3, 2), "weight", second)?
            .to_vec2::<f32>()?;
        assert_eq!(weight, [[1., 4.], [2., 5.]]);
        assert!(layer.pp("c_fc").get((2, 3), "weight").is_err());
        assert_eq!(layer.pp("ln").get((2, 3), "weight")?.dims(), [2, 3]);
        Ok(())
    }

    #[test]
    fn tiled_heads_read_as_groups() -> Result<()> {
        // three runs of two one-wide heads
        let stored = Tensor::arange(0f32, 6., &Device::Cpu)?;
        let layout = |dim| StoredLayout::TiledHeads {
            dim,
            repeats: 3,
            groups: 2,
        };
        let rows = layout(0).read(&stored.reshape((6, 1))?)?;
        let columns = layout(1).read(&stored.reshape((1, 6))?)?;
        for weight in [rows, columns] {
            assert_eq!(
                weight.flatten_all()?.to_vec1::<f32>()?,
                [0., 2., 4., 1., 3., 5.]
            );
        }
        Ok(())
    }

    #[test]
    fn qkv_by_kv_head_reads_as_queries_keys_values() -> Result<()> {
        // two K/V heads of two queries, one-wide heads
        let stored = Tensor::arange(0f32, 8., &Device::Cpu)?.reshape((8, 1))?;
        let layout = StoredLayout::QkvByKvHead {
            kv_heads: 2,
            queries: 2,
        };
        assert_eq!(
            layout.read(&stored)?.flatten_all()?.to_vec1::<f32>()?,
            [0., 1., 4., 5., 2., 6., 3., 7.]
        );
        Ok(())
    }

    #[test]
    fn a_bias_is_stored_by_heads_as_its_weight_is() -> Result<()> {
        // two one-wide heads
        let stored = Tensor::arange(0f32, 6., &Device::Cpu)?;
        let backend = HashMap::from([
            ("qkv.weight".to_string(), stored.reshape((6, 1))?),
            ("qkv.bias".to_string(), stored.clone()),
            ("fc.bias".to_string(), stored),
        ]);
        let by_head = StoredLayout::QkvByKvHead {
            kv_heads: 2,
            queries: 1,
        };
        let vb = ShardedSafeTensors::wrap(backend, DType::F32, Device::Cpu)
            .with_stored_layouts(&[("qkv", by_head), ("fc", StoredLayout::Transposed)]);
        let bias = |module: &str| vb.pp(module).get(6, "bias")?.to_vec1::<f32>();
        let weight = vb.pp("qkv").get((6, 1), "weight")?.flatten_all()?;
        assert_eq!(weight.to_vec1::<f32>()?, [0., 3., 1., 4., 2., 5.]);
        assert_eq!(bias("qkv")?, [0., 3., 1., 4., 2., 5.]);
        assert_eq!(bias("fc")?, [0., 1., 2., 3., 4., 5.]);
        Ok(())
    }

    #[test]
    fn modules_read_their_parts_of_a_fused_one() -> Result<()> {
        let stored = Tensor::arange(0f32, 8., &Device::Cpu)?.reshape((4, 2))?;
        let backend = HashMap::from([
            ("h.0.attn.kv.weight".to_string(), stored.clone()),
            ("h.1.attn.k_proj.weight".to_string(), stored),
        ]);
        let part = |module, index| StoredPart {
            module,
            within: "kv",
            index,
            of: 2,
            runs: 1,
        };
        let vb = ShardedSafeTensors::wrap(backend, DType::F32, Device::Cpu)
            .with_stored_parts(&[part("k_proj", 0), part("v_proj", 1)]);
        let attn = |layer: usize| vb.pp("h").pp(layer).pp("attn");
        let read = |vb: ShardedVarBuilder| vb.get((2, 2), "weight")?.to_vec2::<f32>();
        assert_eq!(read(attn(0).pp("k_proj"))?, [[0., 1.], [2., 3.]]);
        assert_eq!(read(attn(0).pp("v_proj"))?, [[4., 5.], [6., 7.]]);
        assert!(attn(0).pp("v_proj").contains_tensor("weight"));
        assert!(!attn(1).pp("v_proj").contains_tensor("weight"));
        assert_eq!(attn(1).pp("k_proj").get((4, 2), "weight")?.dims(), [4, 2]);
        Ok(())
    }

    #[test]
    fn modules_read_their_parts_of_every_head() -> Result<()> {
        let stored = Tensor::arange(0f32, 8., &Device::Cpu)?.reshape((8, 1))?;
        let backend = HashMap::from([("attn.q_proj.weight".to_string(), stored)]);
        let part = |module, index| StoredPart {
            module,
            within: "q_proj",
            index,
            of: 2,
            runs: 2,
        };
        let vb = ShardedSafeTensors::wrap(backend, DType::F32, Device::Cpu)
            .with_stored_parts(&[part("q_proj", 0), part("gate_proj", 1)])
            .pp("attn");
        let read = |name: &str| {
            vb.pp(name)
                .get((4, 1), "weight")?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        assert_eq!(read("q_proj")?, [0., 1., 4., 5.]);
        assert_eq!(read("gate_proj")?, [2., 3., 6., 7.]);
        Ok(())
    }

    #[test]
    fn a_renamed_module_is_read_in_shards() -> Result<()> {
        let stored = Tensor::arange(0f32, 8., &Device::Cpu)?.reshape((4, 2))?;
        let backend = HashMap::from([("mlp.dense_h_to_4h.weight".to_string(), stored)]);
        let vb = ShardedSafeTensors::wrap(backend, DType::F32, Device::Cpu)
            .with_stored_parts(&[StoredPart::whole("gate_up_proj", "dense_h_to_4h")])
            .pp("mlp")
            .pp("gate_up_proj");
        let up = Shard::Simple {
            dim: 0,
            rank: 1,
            world_size: 2,
        };
        let read = vb.get_with_hints((4, 2), "weight", up)?;
        assert_eq!(read.to_vec2::<f32>()?, [[4., 5.], [6., 7.]]);
        assert!(vb.get_with_hints((2, 2), "weight", up).is_err());
        Ok(())
    }

    #[test]
    fn a_norm_offset_is_added_to_that_norm_alone() -> Result<()> {
        let stored = Tensor::new(&[0.5f32, -0.25], &Device::Cpu)?;
        let backend = HashMap::from([
            ("layers.0.q_norm.weight".to_string(), stored.clone()),
            ("norm.weight".to_string(), stored),
        ]);
        let vb = ShardedSafeTensors::wrap(backend, DType::F32, Device::Cpu)
            .with_stored_layouts(&[("norm", StoredLayout::Offset(1.0))]);
        let read = |vb: ShardedVarBuilder| vb.get(2, "weight")?.to_vec1::<f32>();
        assert_eq!(read(vb.pp("norm"))?, [1.5, 0.75]);
        assert_eq!(read(vb.pp("layers").pp(0).pp("q_norm"))?, [0.5, -0.25]);
        let converted = vb.with_weight_source(Arc::new(TestWeightSource));
        assert_eq!(read(converted.pp("norm"))?, [0.5, -0.25]);
        Ok(())
    }

    #[test]
    fn lora_registry_can_be_removed_from_one_builder_subtree() {
        let backend: HashMap<String, Tensor> = HashMap::new();
        let registry = Arc::new(crate::LoraLayerRegistry::new());
        let vb = ShardedSafeTensors::wrap(backend, DType::F32, Device::Cpu)
            .with_lora_registry(registry.clone());
        let language = vb.pp("language_model");
        let vision = vb.pp("vision_model").without_lora_registry();

        assert!(
            language
                .lora_registry()
                .is_some_and(|candidate| Arc::ptr_eq(candidate, &registry))
        );
        assert!(vision.lora_registry().is_none());
        assert!(vb.lora_registry().is_some());
    }

    #[test]
    fn shard_range_resolves() -> Result<()> {
        let dims = [8, 64];
        assert!(shard_range(Shard::default(), &dims)?.is_none());
        assert_eq!(
            shard_range(
                Shard::Simple {
                    dim: 1,
                    rank: 1,
                    world_size: 2
                },
                &dims
            )?,
            Some((1, 32, 32))
        );
        assert_eq!(
            shard_range(
                Shard::Offset {
                    dim: 0,
                    offset: 2,
                    len: 4
                },
                &dims
            )?,
            Some((0, 2, 4))
        );
        assert!(
            shard_range(
                Shard::Offset {
                    dim: 0,
                    offset: 0,
                    len: 8
                },
                &dims
            )?
            .is_none()
        );
        assert!(
            shard_range(
                Shard::Simple {
                    dim: 1,
                    rank: 0,
                    world_size: 3
                },
                &dims
            )
            .is_err()
        );
        Ok(())
    }

    // 2 elements per block, 1 byte per block: byte value encodes the block index.
    fn rows(dims: &[usize]) -> Vec<u8> {
        let blocks: usize = dims.iter().product::<usize>() / 2;
        (0..blocks).map(|b| b as u8).collect()
    }

    #[test]
    fn slice_blocked_last_dim() -> Result<()> {
        let dims = [3, 8];
        let data = rows(&dims);
        let out = slice_blocked_data(&data, &dims, 2, 1, 1, 4, 4)?;
        assert_eq!(out, vec![2, 3, 6, 7, 10, 11]);
        assert!(slice_blocked_data(&data, &dims, 2, 1, 1, 1, 4).is_err());
        Ok(())
    }

    #[test]
    fn slice_blocked_outer_dim() -> Result<()> {
        let dims = [3, 8];
        let data = rows(&dims);
        let out = slice_blocked_data(&data, &dims, 2, 1, 0, 1, 2)?;
        assert_eq!(out, vec![4, 5, 6, 7, 8, 9, 10, 11]);
        Ok(())
    }

    #[test]
    fn slice_blocked_3d_middle_dim() -> Result<()> {
        let dims = [2, 4, 4];
        let data = rows(&dims);
        let out = slice_blocked_data(&data, &dims, 2, 1, 1, 2, 2)?;
        assert_eq!(out, vec![4, 5, 6, 7, 12, 13, 14, 15]);
        let out = slice_blocked_data(&data, &dims, 2, 1, 2, 2, 2)?;
        assert_eq!(out, vec![1, 3, 5, 7, 9, 11, 13, 15]);
        Ok(())
    }

    #[test]
    fn bias_follows_shard_semantics() {
        assert!(matches!(bias_shard(None, 2), BiasShard::Full));
        assert!(matches!(bias_shard(Some((1, 0, 4)), 2), BiasShard::Skip));
        assert!(matches!(
            bias_shard(Some((0, 4, 4)), 2),
            BiasShard::Narrow {
                dim: 0,
                start: 4,
                len: 4
            }
        ));
        assert!(matches!(bias_shard(Some((2, 0, 4)), 3), BiasShard::Skip));
        assert!(matches!(
            bias_shard(Some((1, 4, 4)), 3),
            BiasShard::Narrow {
                dim: 1,
                start: 4,
                len: 4
            }
        ));
        assert!(matches!(
            bias_shard(Some((0, 1, 2)), 3),
            BiasShard::Narrow {
                dim: 0,
                start: 1,
                len: 2
            }
        ));
    }
}

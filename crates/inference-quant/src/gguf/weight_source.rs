use crate::PackFactor;
use std::{collections::HashMap, sync::Arc};

use inference_tensor::nn::{Linear, var_builder::SimpleBackend};
use inference_tensor::quantized::{GgmlDType, QMatMul, gguf_file::same_but_for_unit_dims};
use inference_tensor::{D, DType, Device, Error, Result, Shape, Tensor};

use super::{
    GgufMatMul,
    archive::{
        GGML_F8_E4M3_B128, GGML_F8_E4M3_KS, GGML_NVFP4_KS, GgufArchive, GgufDType, GgufEndian,
        qtensor_from_gguf_data,
    },
    hadamard::{HadamardFolds, HadamardLayer, HadamardRotation},
    kernel::GgufType,
    raw::{GgufRawMatMul, RawGgufTensor},
};
use crate::{
    BiasShard, Fp8Storage, Fp8WeightScaleLayout, QuantMethod, QuantMethodConfig,
    QuantizedWeightSource, Shard, ShardedSafeTensors, ShardedVarBuilder, TensorShapes,
    UnquantLinear, bias_shard, block_pack_factor, blockwise_fp8::row_scaled_fp8_moe,
    fp8_w8a16_linear, shard_range, slice_blocked_data,
};

// llama.cpp's routed expert stacks (`ffn_gate_exps.weight`, ...); the shared expert is `_shexp`
const EXPERT_TENSOR_SUFFIX: &str = "_exps.weight";
// one E4M3 byte per element, scaled by the F32 tensor the file must store beside it
const GGML_TYPE_F8_E4M3: u32 = 43;
const FP8_BLOCK_COLS: usize = 128;
// the language model's token embedding and output head, by the end of their bound names
const EMBEDDING_SUFFIX: &str = "embed_tokens.weight";
const HEAD_SUFFIX: &str = "lm_head.weight";
// No per-rank column count is a multiple of this, so tensor parallelism replicates row-scaled and folded weights
const REPLICATED_SHARD_ALIGNMENT: usize = usize::MAX;
const DIRECT_GGUF_DTYPES: &str = "F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K through Q8_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, NVFP4, NVFP4_KS, MXFP4, F8_E4M3, F8_E4M3_KS, F8_E4M3_B128, IQ1_KT through IQ4_KT, IQ2_K through IQ6_K, and the IQ*_KS / IQ4_KSS / IQ2_KL types";

#[derive(Clone, Debug, PartialEq)]
pub enum GgufTensorBinding {
    Tensor(String),
    Mxfp4Blocks(String),
    Mxfp4Scales(String),
    Slice {
        input: Box<Self>,
        dim: usize,
        start: usize,
        len: usize,
    },
    Concat {
        inputs: Vec<Self>,
        dim: usize,
    },
    Stack {
        inputs: Vec<Self>,
        dim: usize,
    },
    Interleave {
        inputs: Vec<Self>,
        dim: usize,
    },
    Transpose {
        input: Box<Self>,
        dim1: usize,
        dim2: usize,
    },
    Permute {
        input: Box<Self>,
        dims: Vec<usize>,
    },
    Reshape {
        input: Box<Self>,
        dims: Vec<usize>,
    },
    Affine {
        input: Box<Self>,
        mul: f64,
        add: f64,
    },
    Log {
        input: Box<Self>,
    },
    InverseSoftplus {
        input: Box<Self>,
    },
    Cast {
        input: Box<Self>,
        dtype: DType,
    },
}

impl GgufTensorBinding {
    pub fn tensor(name: impl Into<String>) -> Self {
        Self::Tensor(name.into())
    }

    pub fn mxfp4_blocks(name: impl Into<String>) -> Self {
        Self::Mxfp4Blocks(name.into())
    }

    pub fn mxfp4_scales(name: impl Into<String>) -> Self {
        Self::Mxfp4Scales(name.into())
    }

    pub fn slice(self, dim: usize, start: usize, len: usize) -> Self {
        Self::Slice {
            input: Box::new(self),
            dim,
            start,
            len,
        }
    }

    pub fn concat(inputs: Vec<Self>, dim: usize) -> Self {
        Self::Concat { inputs, dim }
    }

    pub fn stack(inputs: Vec<Self>, dim: usize) -> Self {
        Self::Stack { inputs, dim }
    }

    pub fn interleave(inputs: Vec<Self>, dim: usize) -> Self {
        Self::Interleave { inputs, dim }
    }

    pub fn transpose(self, dim1: usize, dim2: usize) -> Self {
        Self::Transpose {
            input: Box::new(self),
            dim1,
            dim2,
        }
    }

    pub fn permute(self, dims: Vec<usize>) -> Self {
        Self::Permute {
            input: Box::new(self),
            dims,
        }
    }

    pub fn reshape(self, dims: Vec<usize>) -> Self {
        Self::Reshape {
            input: Box::new(self),
            dims,
        }
    }

    pub fn affine(self, mul: f64, add: f64) -> Self {
        Self::Affine {
            input: Box::new(self),
            mul,
            add,
        }
    }

    pub fn log(self) -> Self {
        Self::Log {
            input: Box::new(self),
        }
    }

    pub fn inverse_softplus(self) -> Self {
        Self::InverseSoftplus {
            input: Box::new(self),
        }
    }

    pub fn cast(self, dtype: DType) -> Self {
        Self::Cast {
            input: Box::new(self),
            dtype,
        }
    }

    fn direct_tensor(&self) -> Option<&str> {
        match self {
            Self::Tensor(name) => Some(name),
            _ => None,
        }
    }

    fn source_tensors<'a>(&'a self, out: &mut Vec<&'a str>) {
        match self {
            Self::Tensor(name) | Self::Mxfp4Blocks(name) | Self::Mxfp4Scales(name) => {
                out.push(name)
            }
            Self::Slice { input, .. }
            | Self::Transpose { input, .. }
            | Self::Permute { input, .. }
            | Self::Reshape { input, .. }
            | Self::Affine { input, .. }
            | Self::Log { input }
            | Self::InverseSoftplus { input }
            | Self::Cast { input, .. } => input.source_tensors(out),
            Self::Concat { inputs, .. }
            | Self::Stack { inputs, .. }
            | Self::Interleave { inputs, .. } => {
                inputs.iter().for_each(|input| input.source_tensors(out))
            }
        }
    }

    fn text_layer_index(&self) -> Option<usize> {
        fn source_layer(name: &str) -> Option<usize> {
            name.strip_prefix("blk.")?.split_once('.')?.0.parse().ok()
        }

        match self {
            Self::Tensor(name) | Self::Mxfp4Blocks(name) | Self::Mxfp4Scales(name) => {
                source_layer(name)
            }
            Self::Slice { input, .. }
            | Self::Transpose { input, .. }
            | Self::Permute { input, .. }
            | Self::Reshape { input, .. }
            | Self::Affine { input, .. }
            | Self::Log { input }
            | Self::InverseSoftplus { input }
            | Self::Cast { input, .. } => input.text_layer_index(),
            Self::Concat { inputs, .. }
            | Self::Stack { inputs, .. }
            | Self::Interleave { inputs, .. } => {
                let layer = inputs.first()?.text_layer_index()?;
                inputs
                    .iter()
                    .all(|input| input.text_layer_index() == Some(layer))
                    .then_some(layer)
            }
        }
    }
}

pub trait GgufBindingResolver: Send + Sync {
    fn native_names(&self) -> Vec<String>;

    fn resolve(&self, native_name: &str) -> Option<GgufTensorBinding>;
}

#[derive(Clone, Debug, Default)]
pub struct GgufBindingMap {
    bindings: HashMap<String, GgufTensorBinding>,
}

impl GgufBindingMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(
        &mut self,
        native_name: impl Into<String>,
        binding: GgufTensorBinding,
    ) -> Option<GgufTensorBinding> {
        self.bindings.insert(native_name.into(), binding)
    }

    pub fn with_binding(
        mut self,
        native_name: impl Into<String>,
        binding: GgufTensorBinding,
    ) -> Self {
        self.insert(native_name, binding);
        self
    }

    pub fn get(&self, native_name: &str) -> Option<&GgufTensorBinding> {
        self.bindings.get(native_name)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &GgufTensorBinding)> {
        self.bindings
            .iter()
            .map(|(name, binding)| (name.as_str(), binding))
    }
}

impl FromIterator<(String, GgufTensorBinding)> for GgufBindingMap {
    fn from_iter<T: IntoIterator<Item = (String, GgufTensorBinding)>>(iter: T) -> Self {
        Self {
            bindings: iter.into_iter().collect(),
        }
    }
}

impl GgufBindingResolver for GgufBindingMap {
    fn native_names(&self) -> Vec<String> {
        let mut names = self.bindings.keys().cloned().collect::<Vec<_>>();
        names.sort();
        names
    }

    fn resolve(&self, native_name: &str) -> Option<GgufTensorBinding> {
        self.bindings.get(native_name).cloned()
    }
}

impl GgufBindingResolver for HashMap<String, GgufTensorBinding> {
    fn native_names(&self) -> Vec<String> {
        let mut names = self.keys().cloned().collect::<Vec<_>>();
        names.sort();
        names
    }

    fn resolve(&self, native_name: &str) -> Option<GgufTensorBinding> {
        self.get(native_name).cloned()
    }
}

const GGML_TYPE_I32: u32 = 26;
const GGML_TYPE_I64: u32 = 27;

// an integer tensor's dtype, read as stored
fn integer_dtype(raw: u32) -> Option<DType> {
    match raw {
        GGML_TYPE_I32 => Some(DType::I32),
        GGML_TYPE_I64 => Some(DType::I64),
        _ => None,
    }
}

pub struct GgufWeightSource {
    archive: Arc<GgufArchive>,
    bindings: HashMap<String, GgufTensorBinding>,
    shapes: HashMap<String, Vec<usize>>,
    output_dtypes: HashMap<String, DType>,
    dtype: DType,
    multi_row_decode: bool,
    folds: Option<HadamardFolds>,
    // where the weights are meant to go, for sizing them before they load
    device: Device,
}

struct PackedBinding<'a> {
    dtype: GgufType,
    dims: Vec<usize>,
    data: std::borrow::Cow<'a, [u8]>,
}

/// F8_E4M3 codes on the host, with their F32 scales: the codes' dims but for a last one that counts the scales of a row,
/// each other one 1 where its scales are shared.
struct Fp8Tensor {
    codes: Tensor,
    scale: Tensor,
}

impl Fp8Tensor {
    // the values one scale of a row covers
    fn block_cols(&self) -> Result<usize> {
        Ok(self.codes.dim(D::Minus1)? / self.scale.dim(D::Minus1)?)
    }

    fn dequantize(&self) -> Result<Tensor> {
        let dims = self.codes.dims();
        let mut blocks = dims[..dims.len() - 1].to_vec();
        blocks.extend([self.scale.dim(D::Minus1)?, self.block_cols()?]);
        self.codes
            .to_dtype(DType::F32)?
            .reshape(blocks)?
            .broadcast_mul(&self.scale.unsqueeze(D::Minus1)?)?
            .reshape(dims)
    }

    fn narrow(&mut self, dim: usize, start: usize, len: usize) -> Result<()> {
        let block = match dim + 1 == self.codes.rank() {
            true => self.block_cols()?,
            false => 1,
        };
        if self.scale.dim(dim)? > 1 {
            if !start.is_multiple_of(block) || !len.is_multiple_of(block) {
                inference_tensor::bail!("cannot split FP8 rows inside a block of {block} values");
            }
            self.scale = self
                .scale
                .narrow(dim, start / block, len / block)?
                .contiguous()?;
        }
        self.codes = self.codes.narrow(dim, start, len)?.contiguous()?;
        Ok(())
    }
}

// NVFP4_KS rows as NVFP4 blocks, with their scales on the host (F32, the dims without the columns)
struct ScaledRows {
    dims: Vec<usize>,
    blocks: Vec<u8>,
    scales: Tensor,
}

impl ScaledRows {
    fn narrow(&mut self, dim: usize, start: usize, len: usize) -> Result<()> {
        let (unit, unit_bytes) = GgufType::Nvfp4.row_unit(self.dims[self.dims.len() - 1])?;
        self.blocks =
            slice_blocked_data(&self.blocks, &self.dims, unit, unit_bytes, dim, start, len)?;
        self.dims[dim] = len;
        if dim + 1 < self.dims.len() {
            self.scales = self.scales.narrow(dim, start, len)?.contiguous()?;
        }
        Ok(())
    }
}

// a type whose rows keep f32 scales between their codes, and the codes a scale covers (`None` for a whole row)
fn stored_scales(raw: u32) -> Option<Option<usize>> {
    match raw {
        GGML_NVFP4_KS | GGML_F8_E4M3_KS => Some(None),
        GGML_F8_E4M3_B128 => Some(Some(FP8_BLOCK_COLS)),
        _ => None,
    }
}

// the expert kernel reads half-precision inputs on CUDA; elsewhere a stack would be dequantized each call
fn fp8_stays_codes(dims: &[usize], dtype: DType, device: &Device) -> bool {
    let native = |cols| Fp8Storage::for_device(device, cols) == Fp8Storage::Native;
    match *dims {
        [_, cols] => native(cols),
        [_, _, cols] => {
            native(cols) && device.is_cuda() && matches!(dtype, DType::BF16 | DType::F16)
        }
        _ => false,
    }
}

impl std::fmt::Debug for GgufWeightSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufWeightSource")
            .field("archive", &self.archive)
            .field("bindings", &self.bindings)
            .field("dtype", &self.dtype)
            .finish()
    }
}

impl GgufWeightSource {
    pub fn new(
        archive: Arc<GgufArchive>,
        resolver: &dyn GgufBindingResolver,
        dtype: DType,
    ) -> Result<Self> {
        for shard in archive.shards() {
            if shard.endian() == GgufEndian::Big {
                inference_tensor::bail!(
                    "direct GGUF loading does not support big-endian shard `{}`",
                    shard.path().display()
                );
            }
        }
        let mut bindings = HashMap::new();
        let mut shapes = HashMap::new();
        let mut output_dtypes = HashMap::new();
        for native_name in resolver.native_names() {
            if bindings.contains_key(&native_name) {
                inference_tensor::bail!("duplicate native GGUF binding `{native_name}`");
            }
            let binding = resolver.resolve(&native_name).ok_or_else(|| {
                Error::msg(format!(
                    "GGUF binding resolver listed `{native_name}` but did not resolve it"
                ))
            })?;
            validate_binding_storage(&archive, &binding, &native_name)
                .map_err(|err| err.with_path(native_name.clone()))?;
            let shape = infer_binding_shape(&archive, &binding)
                .map_err(|err| err.with_path(native_name.clone()))?;
            let output_dtype = infer_binding_dtype(&archive, &binding, dtype)
                .map_err(|err| err.with_path(native_name.clone()))?;
            bindings.insert(native_name.clone(), binding);
            shapes.insert(native_name.clone(), shape);
            output_dtypes.insert(native_name, output_dtype);
        }
        let folds = HadamardFolds::read(&archive)?;
        Ok(Self {
            folds,
            archive,
            bindings,
            shapes,
            output_dtypes,
            dtype,
            multi_row_decode: false,
            device: Device::Cpu,
        })
    }

    /// Whether IQ4_KS weights on a tensor-core GPU are regrouped for 2-8 row decode steps (`RawGgufTensor::to_tiled`),
    /// which suits speculative verification but costs single-row decode some speed.
    pub fn with_multi_row_decode(mut self, multi_row_decode: bool) -> Self {
        self.multi_row_decode = multi_row_decode;
        self
    }

    /// The device the sizes this source reports are for: some types load as stored on one and dense on another.
    pub fn with_device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }

    pub fn archive(&self) -> &Arc<GgufArchive> {
        &self.archive
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn bindings(&self) -> &HashMap<String, GgufTensorBinding> {
        &self.bindings
    }

    pub fn tensor_shapes(&self) -> &HashMap<String, Vec<usize>> {
        &self.shapes
    }

    pub fn materialize_tensor(&self, native_name: &str, device: &Device) -> Result<Tensor> {
        let output_dtype = *self
            .output_dtypes
            .get(native_name)
            .expect("every GGUF binding has an output dtype");
        self.materialize_tensor_dtype(native_name, output_dtype, device)
    }

    fn materialize_tensor_dtype(
        &self,
        native_name: &str,
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        let binding = self.binding(native_name)?;
        self.materialize_binding(binding, device)?
            .to_dtype(dtype)?
            .contiguous()
    }

    pub fn sharded_var_builder(self: &Arc<Self>, device: Device) -> ShardedVarBuilder {
        let backend = GgufTensorBackend::new(self.clone());
        ShardedSafeTensors::wrap(backend, self.dtype, device).with_weight_source(self.clone())
    }

    fn binding(&self, native_name: &str) -> Result<&GgufTensorBinding> {
        self.bindings
            .get(native_name)
            .ok_or_else(|| Error::msg(format!("cannot find native GGUF binding `{native_name}`")))
    }

    fn layer_key<'a>(&self, key: &'a str) -> &'a str {
        key.strip_suffix(".weight").unwrap_or(key)
    }

    fn weight_name(&self, key: &str) -> String {
        format!("{}.weight", self.layer_key(key))
    }

    // A tensor Candle cannot hold, as its ggml blocks in little-endian order.
    fn raw_tensor(&self, name: &str) -> Result<PackedBinding<'_>> {
        let info = self.archive.tensor_info(name)?;
        if self.archive.shards()[info.shard_index()].endian() != GgufEndian::Little {
            inference_tensor::bail!("big-endian GGUF tensor loading is not supported");
        }
        Ok(PackedBinding {
            dtype: quant_type(info.dtype(), name)?,
            dims: info.shape().to_vec(),
            data: self.archive.tensor_data(name)?.into_bytes(),
        })
    }

    fn is_folded(&self, name: &str) -> bool {
        self.folds
            .as_ref()
            .is_some_and(|folds| folds.contains(name))
    }

    // a file may store the parts of one tensor in different types
    fn materialize_parts(
        &self,
        inputs: &[GgufTensorBinding],
        device: &Device,
    ) -> Result<Vec<Tensor>> {
        let parts = inputs
            .iter()
            .map(|input| self.materialize_binding(input, device))
            .collect::<Result<Vec<_>>>()?;
        match parts
            .windows(2)
            .all(|pair| pair[0].dtype() == pair[1].dtype())
        {
            true => Ok(parts),
            false => parts.iter().map(|part| part.to_dtype(DType::F32)).collect(),
        }
    }

    fn materialize_binding(&self, binding: &GgufTensorBinding, device: &Device) -> Result<Tensor> {
        let stored = self.materialize_stored(binding, device)?;
        let (Some(folds), Some(name)) = (&self.folds, binding.direct_tensor()) else {
            return Ok(stored);
        };
        match folds.rotation(name, stored.dim(D::Minus1)?, device)? {
            Some(rotation) => rotation.unfold(&stored),
            None => Ok(stored),
        }
    }

    fn materialize_stored(&self, binding: &GgufTensorBinding, device: &Device) -> Result<Tensor> {
        match binding {
            GgufTensorBinding::Tensor(name)
                if let Some(dtype) =
                    integer_dtype(self.archive.tensor_info(name)?.dtype().raw()) =>
            {
                let info = self.archive.tensor_info(name)?;
                let bytes = self.archive.tensor_data(name)?.into_bytes();
                Tensor::from_raw_buffer(&bytes, dtype, info.shape(), device)
            }
            GgufTensorBinding::Tensor(name) if self.is_fp8(name)? => {
                let dims = self.archive.tensor_info(name)?.shape();
                self.fp8_tensor(name)?
                    .dequantize()?
                    .reshape(dims)?
                    .to_device(device)
            }
            GgufTensorBinding::Tensor(name)
                if self.archive.tensor_info(name)?.dtype().raw() == GGML_NVFP4_KS =>
            {
                let (dims, blocks, scales) = self.scaled_rows(name)?;
                let cols = dims[dims.len() - 1];
                let mut values = super::raw::dequantize_rows(GgufType::Nvfp4, cols, &blocks)?;
                for (row, scale) in values.chunks_exact_mut(cols).zip(scales) {
                    row.iter_mut().for_each(|value| *value *= scale);
                }
                Tensor::from_vec(values, dims, &Device::Cpu)?.to_device(device)
            }
            GgufTensorBinding::Tensor(name)
                if self
                    .archive
                    .tensor_info(name)?
                    .dtype()
                    .candle_dtype()
                    .is_err() =>
            {
                let raw = self.raw_tensor(name)?;
                let cols = raw.dims.last().copied().unwrap_or(1);
                let values = super::raw::dequantize_rows(raw.dtype, cols, &raw.data)?;
                Tensor::from_vec(values, raw.dims, &Device::Cpu)?.to_device(device)
            }
            GgufTensorBinding::Tensor(name) => {
                let info = self.archive.tensor_info(name)?;
                // a float tensor's bytes are its values: they go to the device as stored, not through f32
                let float = match info.dtype().candle_dtype()? {
                    GgmlDType::F32 => Some(DType::F32),
                    GgmlDType::F16 => Some(DType::F16),
                    GgmlDType::BF16 => Some(DType::BF16),
                    _ => None,
                };
                match float {
                    Some(dtype)
                        if self.archive.shards()[info.shard_index()].endian()
                            == GgufEndian::Little =>
                    {
                        let _span = inference_tensor::profile::span("build.upload", Some(device));
                        let bytes = self.archive.tensor_data(name)?.into_bytes();
                        Tensor::from_raw_buffer(&bytes, dtype, info.shape(), device)
                    }
                    _ => self.archive.load_qtensor(name, device)?.dequantize(device),
                }
            }
            GgufTensorBinding::Mxfp4Blocks(name) => {
                self.materialize_mxfp4_component(name, false, device)
            }
            GgufTensorBinding::Mxfp4Scales(name) => {
                self.materialize_mxfp4_component(name, true, device)
            }
            GgufTensorBinding::Slice {
                input,
                dim,
                start,
                len,
            } => self
                .materialize_binding(input, device)?
                .narrow(*dim, *start, *len),
            GgufTensorBinding::Concat { inputs, dim } => {
                let tensors = self.materialize_parts(inputs, device)?;
                Tensor::cat(&tensors, *dim)
            }
            GgufTensorBinding::Stack { inputs, dim } => {
                let tensors = self.materialize_parts(inputs, device)?;
                Tensor::stack(&tensors, *dim)
            }
            GgufTensorBinding::Interleave { inputs, dim } => {
                let tensors = self.materialize_parts(inputs, device)?;
                let mut shape = tensors
                    .first()
                    .expect("interleave bindings are non-empty")
                    .dims()
                    .to_vec();
                shape[*dim] *= tensors.len();
                Tensor::stack(&tensors, dim + 1)?.reshape(Shape::from(shape))
            }
            GgufTensorBinding::Transpose { input, dim1, dim2 } => {
                let tensor = self.materialize_binding(input, device)?;
                let dims = at_least_rank(tensor.dims().to_vec(), dim1.max(dim2) + 1);
                tensor.reshape(dims)?.transpose(*dim1, *dim2)
            }
            GgufTensorBinding::Permute { input, dims } => {
                let tensor = self.materialize_binding(input, device)?;
                let lifted = at_least_rank(tensor.dims().to_vec(), dims.len());
                tensor.reshape(lifted)?.permute(&dims[..])
            }
            GgufTensorBinding::Reshape { input, dims } => self
                .materialize_binding(input, device)?
                .reshape(Shape::from(dims.clone())),
            // value transforms run in f32, as when every tensor dequantized to it
            GgufTensorBinding::Affine { input, mul, add } => self
                .materialize_binding(input, device)?
                .to_dtype(DType::F32)?
                .affine(*mul, *add),
            GgufTensorBinding::Log { input } => self
                .materialize_binding(input, device)?
                .to_dtype(DType::F32)?
                .log(),
            GgufTensorBinding::InverseSoftplus { input } => self
                .materialize_binding(input, device)?
                .to_dtype(DType::F32)?
                .exp()?
                .affine(1.0, -1.0)?
                .log(),
            GgufTensorBinding::Cast { input, dtype } => {
                self.materialize_binding(input, device)?.to_dtype(*dtype)
            }
        }
    }

    fn is_fp8(&self, name: &str) -> Result<bool> {
        Ok(matches!(
            self.archive.tensor_info(name)?.dtype().raw(),
            GGML_TYPE_F8_E4M3 | GGML_F8_E4M3_KS | GGML_F8_E4M3_B128
        ))
    }

    /// A tensor of a type with `stored_scales`: its dims (at least 2), its codes without the scales, and those.
    fn scaled_rows(&self, name: &str) -> Result<(Vec<usize>, Vec<u8>, Vec<f32>)> {
        let info = self.archive.tensor_info(name)?;
        if self.archive.shards()[info.shard_index()].endian() != GgufEndian::Little {
            inference_tensor::bail!("big-endian GGUF tensor loading is not supported");
        }
        let dims = at_least_rank(info.shape().to_vec(), 2);
        let dtype = info.dtype();
        let row = dtype.row_size(dims[dims.len() - 1]);
        let (Some(row), Some(block)) = (row, stored_scales(dtype.raw())) else {
            inference_tensor::bail!(
                "GGUF tensor `{name}` ({}) has no scales in its rows",
                dtype.name()
            );
        };
        // a scale leads each unit of `unit` bytes, its codes the unit's end
        let (unit, meta) = match block {
            Some(cols) => (size_of::<f32>() + cols, size_of::<f32>()),
            None => (row, dtype.row_meta_size()),
        };
        let data = self.archive.tensor_data(name)?;
        let units = data.bytes().chunks_exact(unit);
        let scales = units
            .clone()
            .map(|unit| f32::from_le_bytes([unit[0], unit[1], unit[2], unit[3]]))
            .collect();
        let codes = units.flat_map(|unit| &unit[meta..]).copied().collect();
        Ok((dims, codes, scales))
    }

    /// Whether a tensor's values are loaded at the model's dtype on `device`, rather than as the file stores them.
    fn loads_dense(&self, name: &str, dtype: DType, device: &Device) -> Result<bool> {
        let info = self.archive.tensor_info(name)?;
        Ok(match info.dtype().raw() {
            0 | 1 | 30 => true,
            raw @ (GGML_TYPE_F8_E4M3 | GGML_F8_E4M3_KS | GGML_F8_E4M3_B128) => {
                let mut dims = info.shape().to_vec();
                if raw == GGML_F8_E4M3_B128
                    && let Some(cols) = dims.last_mut()
                {
                    *cols = FP8_BLOCK_COLS;
                }
                !fp8_stays_codes(&dims, dtype, device)
            }
            _ => false,
        })
    }

    fn fp8_tensor(&self, name: &str) -> Result<Fp8Tensor> {
        let info = self.archive.tensor_info(name)?;
        if stored_scales(info.dtype().raw()).is_some() {
            let (dims, codes, scales) = self.scaled_rows(name)?;
            let mut scale_dims = dims.clone();
            let rows = dims[..dims.len() - 1].iter().product::<usize>().max(1);
            scale_dims[dims.len() - 1] = scales.len() / rows;
            return Ok(Fp8Tensor {
                codes: Tensor::from_raw_buffer(&codes, DType::F8E4M3, &dims, &Device::Cpu)?,
                scale: Tensor::from_vec(scales, scale_dims, &Device::Cpu)?,
            });
        }
        let dims = at_least_rank(info.shape().to_vec(), 2);
        let scale_name = format!("{}.scale", name.strip_suffix(".weight").unwrap_or(name));
        if self.archive.tensor_info(&scale_name).is_err() {
            inference_tensor::bail!("GGUF F8_E4M3 tensor `{name}` has no `{scale_name}`");
        }
        let scale = self
            .materialize_binding(&GgufTensorBinding::Tensor(scale_name.clone()), &Device::Cpu)?
            .to_dtype(DType::F32)?;
        // one a tensor, one an output row, one a stacked expert, or one a row of each expert
        let scale_dims = match (scale.dims(), &dims[..]) {
            (one, _) if one.iter().product::<usize>() == 1 => vec![1; dims.len()],
            ([n], [rows, _]) if n == rows => vec![*n, 1],
            ([n], [experts, _, _]) if n == experts => vec![*n, 1, 1],
            ([e, n], [experts, rows, _]) if e == experts && n == rows => vec![*e, *n, 1],
            (shape, _) => inference_tensor::bail!(
                "GGUF tensor `{scale_name}` of shape {shape:?} does not scale a weight of shape {dims:?}"
            ),
        };
        Ok(Fp8Tensor {
            codes: Tensor::from_raw_buffer(
                self.archive.tensor_data(name)?.bytes(),
                DType::F8E4M3,
                &dims,
                &Device::Cpu,
            )?,
            scale: scale.reshape(scale_dims)?,
        })
    }

    fn load_fp8_linear(
        &self,
        key: &str,
        source_name: &str,
        dtype: DType,
        device: &Device,
        shard: Shard,
    ) -> Result<Arc<dyn QuantMethod>> {
        let mut fp8 = self.fp8_tensor(source_name)?;
        let range = shard_range(shard, fp8.codes.dims())?;
        if let Some((dim, start, len)) = range {
            fp8.narrow(dim, start, len)?;
        }
        let codes = fp8.codes.to_device(device)?;
        let bias = self.load_bias(key, device, range, codes.rank())?;
        match *codes.dims() {
            [_, _] => {
                let layout = match *fp8.scale.dims() {
                    [1, 1] => Fp8WeightScaleLayout::Tensor,
                    [_, 1] => Fp8WeightScaleLayout::Channel,
                    _ => Fp8WeightScaleLayout::Block([1, fp8.block_cols()?]),
                };
                let scale = fp8.scale.flatten_all()?.to_device(device)?;
                fp8_w8a16_linear(codes, scale, layout, bias, dtype)
            }
            [_, _, _] if bias.is_none() => row_scaled_fp8_moe(codes, &fp8.scale, dtype),
            _ => inference_tensor::bail!(
                "GGUF F8_E4M3 `{key}` of shape {:?} cannot run as a linear",
                codes.dims()
            ),
        }
    }

    // an NVFP4_KS tensor, or output rows sliced from one (a fused gate and up stack's halves); `None` for others
    fn nvfp4_ks_rows(&self, binding: &GgufTensorBinding) -> Result<Option<ScaledRows>> {
        match binding {
            GgufTensorBinding::Tensor(name)
                if self.archive.tensor_info(name)?.dtype().raw() == GGML_NVFP4_KS =>
            {
                let (dims, blocks, scales) = self.scaled_rows(name)?;
                let scales = Tensor::from_vec(scales, &dims[..dims.len() - 1], &Device::Cpu)?;
                Ok(Some(ScaledRows {
                    dims,
                    blocks,
                    scales,
                }))
            }
            GgufTensorBinding::Slice {
                input,
                dim,
                start,
                len,
            } if !input
                .direct_tensor()
                .is_some_and(|name| self.is_folded(name)) =>
            {
                let Some(mut rows) = self.nvfp4_ks_rows(input)? else {
                    return Ok(None);
                };
                if dim + 1 >= rows.dims.len() {
                    return Ok(None);
                }
                rows.narrow(*dim, *start, *len)?;
                Ok(Some(rows))
            }
            _ => Ok(None),
        }
    }

    fn load_nvfp4_ks_linear(
        &self,
        key: &str,
        mut rows: ScaledRows,
        device: &Device,
        shard: Shard,
    ) -> Result<Arc<dyn QuantMethod>> {
        let range = shard_range(shard, &rows.dims)?;
        if let Some((dim, start, len)) = range {
            rows.narrow(dim, start, len)?;
        }
        let bias = self.load_bias(key, device, range, rows.dims.len())?;
        let ScaledRows {
            dims,
            blocks,
            scales,
        } = rows;
        if dims.len() == 3 {
            let weight = PackedBinding {
                dtype: GgufType::Nvfp4,
                dims,
                data: blocks.into(),
            };
            let scale = Some(GgufScale::Experts(scales));
            return quant_linear(weight, bias, scale, device, self.multi_row_decode);
        }
        let raw = RawGgufTensor::from_bytes(GgufType::Nvfp4, &dims, blocks.into(), device)?;
        let layer = GgufRawMatMul::new(raw, bias).with_row_scales(Some(scales.to_device(device)?));
        Ok(Arc::new(layer))
    }

    fn materialize_mxfp4_component(
        &self,
        name: &str,
        scales: bool,
        device: &Device,
    ) -> Result<Tensor> {
        let info = self.archive.tensor_info(name)?;
        validate_mxfp4(info.dtype().raw(), info.shape(), name)?;
        if self.is_folded(name) {
            inference_tensor::bail!(
                "GGUF tensor `{name}` is folded, so its MXFP4 parts are not its weight's"
            );
        }
        let data = self.archive.tensor_data(name)?;
        let block_count = info.elem_count()? / 32;
        let mut values = Vec::with_capacity(block_count * if scales { 1 } else { 16 });
        for block in data.bytes().as_chunks::<17>().0 {
            if scales {
                values.push(block[0]);
            } else {
                let packed = &block[1..];
                for index in (0..32).step_by(2) {
                    let low = if index < 16 {
                        packed[index] & 0x0f
                    } else {
                        packed[index - 16] >> 4
                    };
                    let high_index = index + 1;
                    let high = if high_index < 16 {
                        packed[high_index] & 0x0f
                    } else {
                        packed[high_index - 16] >> 4
                    };
                    values.push(low | (high << 4));
                }
            }
        }
        let mut shape = info.shape().to_vec();
        let last = shape.last_mut().expect("MXFP4 tensors are non-empty");
        *last /= if scales { 32 } else { 2 };
        Tensor::from_vec(values, Shape::from(shape), device)
    }

    fn load_bias(
        &self,
        key: &str,
        device: &Device,
        range: Option<(usize, usize, usize)>,
        weight_rank: usize,
    ) -> Result<Option<Tensor>> {
        let name = format!("{key}.bias");
        if !self.bindings.contains_key(&name) {
            return Ok(None);
        }
        match bias_shard(range, weight_rank) {
            BiasShard::Skip => Ok(None),
            BiasShard::Full => self.materialize_tensor(&name, device).map(Some),
            BiasShard::Narrow { dim, start, len } => self
                .materialize_tensor(&name, &Device::Cpu)?
                .narrow(dim, start, len)?
                .contiguous()?
                .to_device(device)
                .map(Some),
        }
    }

    // llama.cpp's `<weight>.scale`: one F32 the matmul's output is multiplied by, or one an expert of a stack
    fn load_scale(&self, key: &str) -> Result<Option<GgufScale>> {
        let name = format!("{key}.scale");
        if !self.bindings.contains_key(&name) {
            return Ok(self.residual_scale(key)?.map(GgufScale::Tensor));
        }
        // at F32, not the model's dtype: BF16 would round each expert's scale by up to 2^-9
        let scale = self
            .materialize_tensor_dtype(&name, DType::F32, &Device::Cpu)?
            .flatten_all()?;
        Ok(Some(match scale.elem_count() {
            1 => GgufScale::Tensor(scale.to_vec1::<f32>()?[0]),
            _ => GgufScale::Experts(scale),
        }))
    }

    // the part of a converted tensor's scale that its blocks could not hold
    fn residual_scale(&self, key: &str) -> Result<Option<f32>> {
        let mut names = Vec::new();
        if let Some(binding) = self.bindings.get(&self.weight_name(key)) {
            binding.source_tensors(&mut names);
        }
        match names[..] {
            [name] => self.archive.residual_scale(name),
            _ => Ok(None),
        }
    }

    fn load_direct_linear(
        &self,
        key: &str,
        source_name: &str,
        device: &Device,
        shard: Shard,
    ) -> Result<Arc<dyn QuantMethod>> {
        let info = self.archive.tensor_info(source_name)?;
        let mut dims = at_least_rank(info.shape().to_vec(), 2);
        let range = shard_range(shard, &dims)?;
        let weight = if let Some((dim, start, len)) = range {
            let shard_info = &self.archive.shards()[info.shard_index()];
            if shard_info.endian() != GgufEndian::Little {
                inference_tensor::bail!("big-endian GGUF tensor loading is not supported");
            }
            let dtype = quant_type(info.dtype(), source_name)?;
            let data = self.archive.tensor_data(source_name)?;
            let (unit, unit_bytes) = dtype.row_unit(dims[dims.len() - 1])?;
            let bytes = slice_blocked_data(data.bytes(), &dims, unit, unit_bytes, dim, start, len)?;
            dims[dim] = len;
            PackedBinding {
                dtype,
                dims: dims.clone(),
                data: bytes.into(),
            }
        } else if dims.len() != info.shape().len()
            || info.dtype().candle_dtype().is_err()
            || takes_expert_tiles(quant_type(info.dtype(), source_name)?, &dims, device)
        {
            PackedBinding {
                dims: dims.clone(),
                ..self.raw_tensor(source_name)?
            }
        } else {
            let weight = self.archive.load_qtensor(source_name, device)?;
            let bias = self.load_bias(key, device, range, dims.len())?;
            unscaled(key, self.load_scale(key)?)?;
            return Ok(Arc::new(GgufMatMul::from_qtensor(weight, bias)?));
        };
        let bias = self.load_bias(key, device, range, dims.len())?;
        let scale = self.load_scale(key)?;
        quant_linear(weight, bias, scale, device, self.multi_row_decode)
    }

    fn load_structural_linear(
        &self,
        key: &str,
        binding: &GgufTensorBinding,
        device: &Device,
        shard: Shard,
    ) -> Result<Option<Arc<dyn QuantMethod>>> {
        let Some(mut packed) = self.materialize_packed_binding(binding)? else {
            return Ok(None);
        };
        packed.dims = at_least_rank(packed.dims, 2);
        let range = shard_range(shard, &packed.dims)?;
        if let Some((dim, start, len)) = range {
            let (unit, unit_bytes) = packed.dtype.row_unit(packed.dims[packed.dims.len() - 1])?;
            packed.data = slice_blocked_data(
                &packed.data,
                &packed.dims,
                unit,
                unit_bytes,
                dim,
                start,
                len,
            )?
            .into();
            packed.dims[dim] = len;
        }
        let bias = self.load_bias(key, device, range, packed.dims.len())?;
        let scale = self.load_scale(key)?;
        quant_linear(packed, bias, scale, device, self.multi_row_decode).map(Some)
    }

    fn materialize_packed_binding(
        &self,
        binding: &GgufTensorBinding,
    ) -> Result<Option<PackedBinding<'_>>> {
        match binding {
            GgufTensorBinding::Tensor(name) => {
                let info = self.archive.tensor_info(name)?;
                if matches!(info.dtype().raw(), 0 | 1 | 30 | GGML_TYPE_F8_E4M3)
                    || stored_scales(info.dtype().raw()).is_some()
                    || self.is_folded(name)
                {
                    return Ok(None);
                }
                let dtype = quant_type(info.dtype(), name)?;
                Ok(Some(PackedBinding {
                    dtype,
                    dims: info.shape().to_vec(),
                    data: self.archive.tensor_data(name)?.into_bytes(),
                }))
            }
            GgufTensorBinding::Slice {
                input,
                dim,
                start,
                len,
            } => {
                let Some(mut packed) = self.materialize_packed_binding(input)? else {
                    return Ok(None);
                };
                let (unit, unit_bytes) =
                    packed.dtype.row_unit(packed.dims[packed.dims.len() - 1])?;
                packed.data = slice_blocked_data(
                    &packed.data,
                    &packed.dims,
                    unit,
                    unit_bytes,
                    *dim,
                    *start,
                    *len,
                )?
                .into();
                packed.dims[*dim] = *len;
                Ok(Some(packed))
            }
            GgufTensorBinding::Concat { inputs, dim } => {
                let mut packed = Vec::with_capacity(inputs.len());
                for input in inputs {
                    let Some(input) = self.materialize_packed_binding(input)? else {
                        return Ok(None);
                    };
                    packed.push(input);
                }
                concat_packed_bindings(packed, *dim).map(Some)
            }
            _ => Ok(None),
        }
    }

    fn structural_quant_dtype(&self, binding: &GgufTensorBinding) -> Result<Option<GgufType>> {
        match binding {
            GgufTensorBinding::Tensor(name) => {
                let info = self.archive.tensor_info(name)?;
                if matches!(info.dtype().raw(), 0 | 1 | 30 | GGML_TYPE_F8_E4M3)
                    || stored_scales(info.dtype().raw()).is_some()
                    || self.is_folded(name)
                {
                    Ok(None)
                } else {
                    Ok(info.dtype().gguf_type())
                }
            }
            GgufTensorBinding::Slice { input, .. } => self.structural_quant_dtype(input),
            GgufTensorBinding::Concat { inputs, .. } => {
                let mut dtype = None;
                for input in inputs {
                    let Some(input_dtype) = self.structural_quant_dtype(input)? else {
                        return Ok(None);
                    };
                    if dtype.is_some_and(|dtype| dtype != input_dtype) {
                        return Ok(None);
                    }
                    dtype = Some(input_dtype);
                }
                Ok(dtype)
            }
            _ => Ok(None),
        }
    }

    fn load_dense_linear(
        &self,
        key: &str,
        binding: &GgufTensorBinding,
        device: &Device,
        shard: Shard,
    ) -> Result<Arc<dyn QuantMethod>> {
        let mut weight = self.materialize_binding(binding, &Device::Cpu)?;
        if weight.rank() < 2 {
            weight = weight.unsqueeze(0)?;
        }
        let range = shard_range(shard, weight.dims())?;
        if let Some((dim, start, len)) = range {
            weight = weight.narrow(dim, start, len)?;
        }
        weight = weight
            .to_dtype(
                *self
                    .output_dtypes
                    .get(&self.weight_name(key))
                    .expect("every GGUF binding has an output dtype"),
            )?
            .contiguous()?
            .to_device(device)?;
        let bias = self.load_bias(key, device, range, weight.rank())?;
        Ok(Arc::new(UnquantLinear::new(
            QuantMethodConfig::Unquantized(Linear::new(weight, bias)),
        )?))
    }

    fn binding_storage(
        &self,
        native_name: &str,
        binding: &GgufTensorBinding,
        dtype: DType,
    ) -> Result<(usize, usize)> {
        let shape = self
            .shapes
            .get(native_name)
            .ok_or_else(|| Error::msg(format!("GGUF binding `{native_name}` has no shape")))?;
        let logical_elements = checked_elem_count(shape)?;
        let resident_bytes = match binding.direct_tensor() {
            Some(source_name) => {
                let info = self.archive.tensor_info(source_name)?;
                if self.loads_dense(source_name, dtype, &self.device)? {
                    logical_elements
                        .checked_mul(dtype.size_in_bytes())
                        .ok_or_else(|| Error::msg("GGUF dense resident byte estimate overflow"))?
                } else {
                    info.exact_byte_len()?
                }
            }
            None => match self.structural_quant_dtype(binding)? {
                Some(ggml_dtype) => packed_byte_len(shape, ggml_dtype)?,
                None => logical_elements
                    .checked_mul(
                        self.output_dtypes
                            .get(native_name)
                            .expect("every GGUF binding has an output dtype")
                            .size_in_bytes(),
                    )
                    .ok_or_else(|| Error::msg("GGUF resident byte estimate overflow"))?,
            },
        };
        Ok((logical_elements, resident_bytes))
    }

    fn binding_pack_factor(
        &self,
        native_name: &str,
        binding: &GgufTensorBinding,
        dtype: DType,
    ) -> Result<PackFactor> {
        let (logical_elements, resident_bytes) =
            self.binding_storage(native_name, binding, dtype)?;
        Ok(block_pack_factor(logical_elements, dtype, resident_bytes))
    }
}

impl QuantizedWeightSource for GgufWeightSource {
    fn is_gguf(&self) -> bool {
        true
    }

    fn contains(&self, name: &str) -> bool {
        self.bindings.contains_key(name)
    }

    fn load_linear(
        &self,
        key: &str,
        device: &Device,
        shard: Shard,
    ) -> Result<Option<Arc<dyn QuantMethod>>> {
        let key = self.layer_key(key);
        let weight_name = self.weight_name(key);
        let Some(binding) = self.bindings.get(&weight_name) else {
            return Ok(None);
        };
        let dtype = *self
            .output_dtypes
            .get(&weight_name)
            .expect("every GGUF binding has an output dtype");
        let Some(source_name) = binding.direct_tensor() else {
            if let Some(rows) = self.nvfp4_ks_rows(binding)? {
                return self
                    .load_nvfp4_ks_linear(key, rows, device, shard)
                    .map(Some);
            }
            return match self.load_structural_linear(key, binding, device, shard)? {
                Some(layer) => Ok(Some(layer)),
                None => self
                    .load_dense_linear(key, binding, device, shard)
                    .map(Some),
            };
        };
        // read through `materialize_binding`, which unfolds
        if self.loads_dense(source_name, dtype, device)? {
            return self
                .load_dense_linear(key, binding, device, shard)
                .map(Some);
        }
        let layer = if self.is_fp8(source_name)? {
            self.load_fp8_linear(key, source_name, dtype, device, shard)?
        } else if let Some(rows) = self.nvfp4_ks_rows(binding)? {
            self.load_nvfp4_ks_linear(key, rows, device, shard)?
        } else {
            self.load_direct_linear(key, source_name, device, shard)?
        };
        let Some(folds) = self
            .folds
            .as_ref()
            .filter(|folds| folds.contains(source_name))
        else {
            return Ok(Some(layer));
        };
        let dims = at_least_rank(self.archive.tensor_info(source_name)?.shape().to_vec(), 2);
        if shard_range(shard, &dims)?.is_some_and(|(dim, ..)| dim == dims.len() - 1) {
            inference_tensor::bail!(
                "the folded columns of GGUF tensor `{source_name}` cannot be split"
            );
        }
        Ok(Some(
            match folds.rotation(source_name, dims[dims.len() - 1], device)? {
                Some(rotation) => Arc::new(HadamardLayer::new(layer, rotation)),
                None => layer,
            },
        ))
    }

    fn load_optional_tensor(&self, name: &str, device: &Device) -> Result<Option<Tensor>> {
        if !self.bindings.contains_key(name) {
            return Ok(None);
        }
        self.materialize_tensor(name, device).map(Some)
    }

    fn shard_alignment(&self, key: &str) -> Result<usize> {
        let weight_name = self.weight_name(key);
        let binding = self.binding(&weight_name)?;
        if let Some(dtype) = self.structural_quant_dtype(binding)? {
            Ok(shard_unit(dtype))
        } else if let Some(source_name) = binding.direct_tensor() {
            let dtype = self.archive.tensor_info(source_name)?.dtype();
            if dtype.gguf_type().is_some_and(GgufType::has_row_scale) || self.is_folded(source_name)
            {
                return Ok(REPLICATED_SHARD_ALIGNMENT);
            }
            dtype.block_size().ok_or_else(|| {
                Error::msg(format!(
                    "GGUF tensor `{source_name}` has unknown shard alignment"
                ))
            })
        } else {
            Ok(1)
        }
    }

    fn pack_factor(&self, dtype: DType) -> Result<PackFactor> {
        let mut layers = HashMap::<usize, Vec<(usize, usize)>>::new();
        for (native_name, binding) in &self.bindings {
            if !native_name.ends_with(".weight")
                || self
                    .shapes
                    .get(native_name)
                    .is_none_or(|shape| shape.len() < 2)
            {
                continue;
            }
            let Some(layer) = binding.text_layer_index() else {
                continue;
            };
            layers.entry(layer).or_default().push(self.binding_storage(
                native_name,
                binding,
                dtype,
            )?);
        }
        let mut global_factor: Option<PackFactor> = None;
        for bindings in layers.into_values() {
            let logical_elements = bindings.iter().try_fold(0usize, |total, (logical, _)| {
                total
                    .checked_add(*logical)
                    .ok_or_else(|| Error::msg("GGUF logical element estimate overflow"))
            })?;
            let resident_bytes = bindings.iter().try_fold(0usize, |total, (_, resident)| {
                total
                    .checked_add(*resident)
                    .ok_or_else(|| Error::msg("GGUF resident byte estimate overflow"))
            })?;
            let factor = block_pack_factor(logical_elements, dtype, resident_bytes);
            global_factor = Some(global_factor.map_or(factor, |global| global.min(factor)));
        }
        Ok(global_factor.unwrap_or(PackFactor::ONE))
    }

    fn layer_resident_bytes(&self, dtype: DType) -> Result<Option<Vec<usize>>> {
        let mut layers = Vec::<usize>::new();
        // A fused tensor can back several bindings (whole and sliced); its packed bytes load once
        let mut counted = std::collections::HashSet::<&str>::new();
        for (native_name, binding) in &self.bindings {
            let Some(layer) = binding.text_layer_index() else {
                continue;
            };
            if layers.len() <= layer {
                layers.resize(layer + 1, 0);
            }
            let stays_packed = match binding.direct_tensor() {
                Some(source) => !self.loads_dense(source, dtype, &self.device)?,
                None => self.structural_quant_dtype(binding)?.is_some(),
            };
            let resident = if stays_packed {
                let mut sources = Vec::new();
                binding.source_tensors(&mut sources);
                let mut bytes = 0usize;
                for source in sources.into_iter().filter(|source| counted.insert(source)) {
                    bytes += self.archive.tensor_info(source)?.exact_byte_len()?;
                }
                bytes
            } else {
                self.binding_storage(native_name, binding, dtype)?.1
            };
            layers[layer] = layers[layer]
                .checked_add(resident)
                .ok_or_else(|| Error::msg("GGUF resident byte estimate overflow"))?;
        }
        Ok((!layers.is_empty() && !layers.contains(&0)).then_some(layers))
    }

    fn language_model_end_bytes(&self, dtype: DType) -> Result<[Option<crate::EndBytes>; 2]> {
        let mut ends = [None, None];
        let mut sources = [None, None];
        for (native_name, binding) in &self.bindings {
            let end = if native_name.ends_with(EMBEDDING_SUFFIX) {
                0
            } else if native_name.ends_with(HEAD_SUFFIX) {
                1
            } else {
                continue;
            };
            let Some(source) = binding.direct_tensor() else {
                continue;
            };
            if binding.text_layer_index().is_some() || sources[end] == Some(source) {
                continue;
            }
            // two different tensors under one suffix (a second model's): which one the map counted is unknown
            if sources[end].is_some() {
                return Ok([None, None]);
            }
            sources[end] = Some(source);
            let (elements, resident) = self.binding_storage(native_name, binding, dtype)?;
            let pack_factor = self.binding_pack_factor(native_name, binding, dtype)?;
            ends[end] = Some(crate::EndBytes {
                estimated: elements / pack_factor * dtype.size_in_bytes(),
                resident,
            });
        }
        // a tied head binds the embedding's tensor, which the map counts once
        if sources[0].is_some() && sources[0] == sources[1] {
            ends[1] = None;
        }
        Ok(ends)
    }

    fn mapped_blocks(&self, key: &str) -> Option<crate::MappedBlocks> {
        let native = self.weight_name(key);
        let source = self.bindings.get(&native)?.direct_tensor()?;
        if self.is_folded(source) {
            return None;
        }
        self.expert_blocks(key)
    }

    fn rotation(&self, key: &str, device: &Device) -> Result<Option<Arc<HadamardRotation>>> {
        let native = self.weight_name(key);
        let (Some(folds), Some(source), Some(&width)) = (
            &self.folds,
            self.bindings.get(&native).and_then(|b| b.direct_tensor()),
            self.shapes.get(&native).and_then(|dims| dims.last()),
        ) else {
            return Ok(None);
        };
        folds.rotation(source, width, device)
    }

    fn expert_blocks(&self, key: &str) -> Option<crate::MappedBlocks> {
        let native = self.weight_name(key);
        let source = self.bindings.get(&native)?.direct_tensor()?;
        let (shard, range) = self.archive.mapped_range(source)?;
        let ty = self.archive.tensor_info(source).ok()?.dtype().gguf_type()?;
        let dims = self.shapes.get(&native)?.clone();
        Some(crate::MappedBlocks::new(
            ty,
            dims,
            self.archive.clone(),
            shard,
            range,
        ))
    }

    fn mapped_gate_up(&self, gate: &str, up: &str) -> Option<crate::MappedBlocks> {
        let [gate, up] = [gate, up].map(|key| self.weight_name(key));
        let half = |native: &str| match self.bindings.get(native)? {
            GgufTensorBinding::Slice {
                input,
                dim: 1,
                start,
                len,
            } => Some((input.direct_tensor()?, *start, *len)),
            _ => None,
        };
        let ((source, 0, rows), (up_source, up_start, up_rows)) = (half(&gate)?, half(&up)?) else {
            return None;
        };
        if up_source != source || up_start != rows || up_rows != rows || self.is_folded(source) {
            return None;
        }
        let (shard, range) = self.archive.mapped_range(source)?;
        let ty = self.archive.tensor_info(source).ok()?.dtype().gguf_type()?;
        let mut dims = self.shapes.get(&gate)?.clone();
        *dims.get_mut(1)? = 2 * rows;
        Some(crate::MappedBlocks::new(
            ty,
            dims,
            self.archive.clone(),
            shard,
            range,
        ))
    }

    fn layer_expert_bytes(&self) -> Result<Option<(Vec<usize>, Vec<usize>)>> {
        let mut layers = Vec::<usize>::new();
        let mut experts = Vec::<usize>::new();
        let mut counted = std::collections::HashSet::<&str>::new();
        for (native_name, binding) in &self.bindings {
            let (Some(layer), Some(source)) = (binding.text_layer_index(), binding.direct_tensor())
            else {
                continue;
            };
            if !source.ends_with(EXPERT_TENSOR_SUFFIX) || !counted.insert(source) {
                continue;
            }
            let info = self.archive.tensor_info(source)?;
            // a stack the CPU expert path cannot run loads resident, so the layers do not offload
            let cols = self
                .shapes
                .get(native_name)
                .and_then(|dims| dims.get(2))
                .copied();
            let ty = match info.dtype().raw() {
                GGML_NVFP4_KS => Some(GgufType::Nvfp4),
                _ => info.dtype().gguf_type(),
            };
            let runs_on_cpu = ty
                .zip(cols)
                .is_some_and(|(ty, cols)| super::cpu_experts::supports(ty, cols));
            if !runs_on_cpu {
                return Ok(None);
            }
            if layers.len() <= layer {
                layers.resize(layer + 1, 0);
                experts.resize(layer + 1, 0);
            }
            layers[layer] += info.exact_byte_len()?;
            if let Some(&count) = self.shapes.get(native_name).and_then(|dims| dims.first()) {
                experts[layer] = count;
            }
        }
        Ok((!layers.is_empty()).then_some((layers, experts)))
    }

    fn pack_factor_for(&self, key: &str, dtype: DType) -> Result<Option<PackFactor>> {
        let weight_name = self.weight_name(key);
        let Some(binding) = self.bindings.get(&weight_name) else {
            return Ok(None);
        };
        self.binding_pack_factor(&weight_name, binding, dtype)
            .map(Some)
    }
}

fn concat_packed_bindings(
    inputs: Vec<PackedBinding<'_>>,
    dim: usize,
) -> Result<PackedBinding<'static>> {
    let Some(first) = inputs.first() else {
        inference_tensor::bail!("cannot concatenate zero packed GGUF bindings");
    };
    let dtype = first.dtype;
    let mut dims = first.dims.clone();
    if dim >= dims.len() {
        inference_tensor::bail!(
            "cannot concatenate dimension {dim} of rank-{} packed GGUF bindings",
            dims.len()
        );
    }
    for input in &inputs[1..] {
        if input.dtype != dtype
            || input.dims.len() != dims.len()
            || input
                .dims
                .iter()
                .enumerate()
                .any(|(index, size)| index != dim && *size != dims[index])
        {
            inference_tensor::bail!("cannot concatenate incompatible packed GGUF bindings");
        }
    }

    if dtype.has_row_scale() && dim == dims.len() - 1 {
        inference_tensor::bail!(
            "{dtype:?} rows start with their scale, so they cannot be concatenated end to end"
        );
    }
    let (block, block_bytes) = dtype.row_unit(dims[dims.len() - 1])?;
    if inputs
        .iter()
        .any(|input| !input.dims[input.dims.len() - 1].is_multiple_of(block))
    {
        inference_tensor::bail!(
            "packed GGUF concat inputs must have a block-aligned last dimension"
        );
    }
    let mut data = Vec::with_capacity(
        inputs
            .iter()
            .try_fold(0usize, |size, input| size.checked_add(input.data.len()))
            .ok_or_else(|| Error::msg("packed GGUF concat byte length overflow"))?,
    );
    if dim == dims.len() - 1 {
        if inputs
            .iter()
            .any(|input| !input.dims[dim].is_multiple_of(block))
        {
            inference_tensor::bail!(
                "concatenating the packed GGUF dimension requires block-aligned inputs"
            );
        }
        let rows = dims[..dim].iter().try_fold(1usize, |count, size| {
            count
                .checked_mul(*size)
                .ok_or_else(|| Error::msg("packed GGUF concat row count overflow"))
        })?;
        for row in 0..rows {
            for input in &inputs {
                let row_bytes = input.dims[dim] / block * block_bytes;
                let start = row * row_bytes;
                data.extend_from_slice(&input.data[start..start + row_bytes]);
            }
        }
    } else {
        let row_bytes = dims[dims.len() - 1] / block * block_bytes;
        let inner = dims[dim + 1..dims.len() - 1]
            .iter()
            .try_fold(1usize, |count, size| {
                count
                    .checked_mul(*size)
                    .ok_or_else(|| Error::msg("packed GGUF concat inner size overflow"))
            })?;
        let chunk_bytes = inner
            .checked_mul(row_bytes)
            .ok_or_else(|| Error::msg("packed GGUF concat chunk size overflow"))?;
        let outer = dims[..dim].iter().try_fold(1usize, |count, size| {
            count
                .checked_mul(*size)
                .ok_or_else(|| Error::msg("packed GGUF concat outer size overflow"))
        })?;
        for outer_index in 0..outer {
            for input in &inputs {
                let len = input.dims[dim] * chunk_bytes;
                let start = outer_index * len;
                data.extend_from_slice(&input.data[start..start + len]);
            }
        }
    }
    dims[dim] = inputs.iter().map(|input| input.dims[dim]).sum();
    Ok(PackedBinding {
        dtype,
        dims,
        data: data.into(),
    })
}

// The ggml type of a quantized source tensor, whether Candle holds it or our raw-block kernels do.
fn quant_type(dtype: GgufDType, name: &str) -> Result<GgufType> {
    dtype.gguf_type().ok_or_else(|| {
        Error::msg(format!(
            "GGUF tensor `{name}` uses dtype {} ({}), which no GGUF matmul here reads",
            dtype.name(),
            dtype.raw()
        ))
    })
}

// Candle's types run as GgufMatMul, which takes no output scale; no GGUF writer pairs one with them yet
/// NVFP4's second level: the whole tensor's or each stacked expert's (llama.cpp's `<weight>.scale`), or each output row's
/// of a stack (ik_llama.cpp's NVFP4_KS).
enum GgufScale {
    Tensor(f32),
    // `[experts]` or `[experts, rows]` F32, on the host
    Experts(Tensor),
}

fn unscaled(key: &str, scale: Option<GgufScale>) -> Result<()> {
    if scale.is_some() {
        inference_tensor::bail!(
            "GGUF `{key}` has a tensor-wide scale, read only for raw-block types such as NVFP4"
        );
    }
    Ok(())
}

// an expert stack Candle could hold stays raw blocks where a tile order serves its kernels on `device`
fn takes_expert_tiles(dtype: GgufType, dims: &[usize], device: &Device) -> bool {
    #[cfg(feature = "cuda")]
    {
        matches!(device, Device::Cuda(dev) if super::fast_mmvq::tensor_core_capable(dev))
            && matches!(*dims, [_, rows, cols]
                if RawGgufTensor::expert_tiling(dtype, rows, cols).is_some())
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (dtype, dims, device);
        false
    }
}

fn float_dtype(dtype: GgmlDType) -> Option<DType> {
    match dtype {
        GgmlDType::F32 => Some(DType::F32),
        GgmlDType::F16 => Some(DType::F16),
        GgmlDType::BF16 => Some(DType::BF16),
        _ => None,
    }
}

fn quant_linear(
    weight: PackedBinding<'_>,
    bias: Option<Tensor>,
    scale: Option<GgufScale>,
    device: &Device,
    multi_row_decode: bool,
) -> Result<Arc<dyn QuantMethod>> {
    let tile_experts = takes_expert_tiles(weight.dtype, &weight.dims, device);
    let layer = match weight.dtype.candle() {
        Some(dtype) if !tile_experts => {
            unscaled("a linear", scale)?;
            // the GPUs' quantized kernels take no float blocks (CUDA's dequantize went through the host each call): the
            // dense matmuls take the weight as stored
            if (device.is_vulkan() || device.is_cuda())
                && weight.dims.len() == 2
                && let Some(float) = float_dtype(dtype)
            {
                let w = Tensor::from_raw_buffer(&weight.data, float, &weight.dims, device)?;
                return Ok(Arc::new(GgufMatMul::from_parts(
                    QMatMul::Tensor(w),
                    bias,
                    crate::ImatrixLayerStats::empty(),
                )?));
            }
            return Ok(Arc::new(GgufMatMul::from_qtensor(
                qtensor_from_gguf_data(dtype, &weight.data, weight.dims, device)?,
                bias,
            )?));
        }
        _ => {
            #[cfg(feature = "cuda")]
            let raw = if multi_row_decode
                && RawGgufTensor::can_tile(weight.dtype, &weight.dims, device)
            {
                RawGgufTensor::tiled(&weight.dims, &weight.data, device)?
            } else {
                RawGgufTensor::from_bytes(weight.dtype, &weight.dims, weight.data, device)?
            };
            #[cfg(not(feature = "cuda"))]
            let raw = {
                let _ = multi_row_decode;
                RawGgufTensor::from_bytes(weight.dtype, &weight.dims, weight.data, device)?
            };
            let layer = GgufRawMatMul::new(raw, bias);
            match scale {
                None => layer,
                // the expert kernels read a stack's scale by expert
                Some(GgufScale::Tensor(scale)) if weight.dims.len() == 3 => {
                    let scales = Tensor::full(scale, weight.dims[0], device)?;
                    layer.with_expert_scales(Some(scales))
                }
                Some(GgufScale::Tensor(scale)) => layer.with_output_scale(Some(scale)),
                Some(GgufScale::Experts(scales)) => {
                    let whole = weight.dims.len() == 3
                        && (scales.dims() == &weight.dims[..1]
                            || scales.dims() == &weight.dims[..2]);
                    if !whole {
                        inference_tensor::bail!(
                            "a GGUF scale of shape {:?} for a weight of shape {:?}",
                            scales.shape(),
                            weight.dims
                        );
                    }
                    layer.with_expert_scales(Some(scales.to_device(device)?))
                }
            }
        }
    };
    Ok(Arc::new(layer))
}

// a weight stored as `ty`, as the archive would hand it over
fn stored_binding(ty: GgufType, dims: &[usize], bytes: Vec<u8>) -> Result<PackedBinding<'static>> {
    let stored = GgufDType::new(ty.id());
    let cols = dims.last().copied().unwrap_or(1);
    let (dtype, data) = match stored.loaded_as(cols).gguf_type() {
        Some(loaded) if loaded != ty => (loaded, super::archive::as_loaded(stored, cols, &bytes)?),
        _ => (ty, bytes),
    };
    Ok(PackedBinding {
        dtype,
        dims: dims.to_vec(),
        data: data.into(),
    })
}

/// A linear layer over GGUF blocks of `ty`, built as the GGUF loader builds one (no bias or scale).
pub fn gguf_linear(
    ty: GgufType,
    dims: &[usize],
    bytes: Vec<u8>,
    device: &Device,
    multi_row_decode: bool,
) -> Result<Arc<dyn QuantMethod>> {
    quant_linear(
        stored_binding(ty, dims, bytes)?,
        None,
        None,
        device,
        multi_row_decode,
    )
}

/// As [`gguf_linear`], with a bias (`(experts, rows)` for an expert stack).
pub fn gguf_linear_b(
    ty: GgufType,
    dims: &[usize],
    bytes: Vec<u8>,
    bias: Option<Tensor>,
    device: &Device,
) -> Result<Arc<dyn QuantMethod>> {
    quant_linear(stored_binding(ty, dims, bytes)?, bias, None, device, false)
}

// A row-scaled row keeps one scale for its whole length, so no column split lines up with it
fn shard_unit(dtype: GgufType) -> usize {
    if dtype.has_row_scale() {
        REPLICATED_SHARD_ALIGNMENT
    } else {
        dtype.block_size()
    }
}

fn packed_byte_len(dims: &[usize], dtype: GgufType) -> Result<usize> {
    let Some(&last) = dims.last() else {
        inference_tensor::bail!("packed GGUF tensors cannot be scalar");
    };
    let row_bytes = dtype.row_bytes(last).ok_or_else(|| {
        Error::msg(format!(
            "packed GGUF tensor last dimension {last} is not a whole {dtype:?} row (block size {})",
            dtype.block_size()
        ))
    })?;
    (checked_elem_count(dims)? / last.max(1))
        .checked_mul(row_bytes)
        .ok_or_else(|| Error::msg("packed GGUF tensor byte length overflow"))
}

#[derive(Clone, Debug)]
pub struct GgufTensorBackend {
    source: Arc<GgufWeightSource>,
}

impl GgufTensorBackend {
    pub fn new(source: Arc<GgufWeightSource>) -> Self {
        Self { source }
    }

    pub fn source(&self) -> &Arc<GgufWeightSource> {
        &self.source
    }
}

impl TensorShapes for GgufTensorBackend {
    fn tensor_shapes(&self) -> HashMap<String, Vec<usize>> {
        self.source.shapes.clone()
    }
}

impl SimpleBackend for GgufTensorBackend {
    fn get(
        &self,
        shape: Shape,
        name: &str,
        _: inference_tensor::nn::Init,
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        let expected = self
            .source
            .shapes
            .get(name)
            .ok_or_else(|| Error::CannotFindTensor {
                path: name.to_string(),
            })?;
        if !same_but_for_unit_dims(expected, shape.dims()) {
            return Err(Error::UnexpectedShape {
                msg: format!("shape mismatch for {name}"),
                expected: shape,
                got: Shape::from(expected.clone()),
            }
            .bt());
        }
        self.get_unchecked(name, dtype, device)?.reshape(shape)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, device: &Device) -> Result<Tensor> {
        self.source.materialize_tensor_dtype(name, dtype, device)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.source.contains(name)
    }
}

fn validate_binding_storage(
    archive: &GgufArchive,
    binding: &GgufTensorBinding,
    native_name: &str,
) -> Result<()> {
    match binding {
        GgufTensorBinding::Tensor(name) => {
            let dtype = archive.tensor_info(name)?.dtype();
            let own_path = integer_dtype(dtype.raw()).is_some()
                || dtype.raw() == GGML_TYPE_F8_E4M3
                || stored_scales(dtype.raw()).is_some();
            if !own_path && dtype.gguf_type().is_none() {
                inference_tensor::bail!(
                    "GGUF tensor `{name}` uses dtype {} ({}) for native binding `{native_name}`; \
                     direct GGUF loading currently supports {DIRECT_GGUF_DTYPES}",
                    dtype.name(),
                    dtype.raw()
                );
            }
        }
        GgufTensorBinding::Mxfp4Blocks(name) | GgufTensorBinding::Mxfp4Scales(name) => {
            let info = archive.tensor_info(name)?;
            validate_mxfp4(info.dtype().raw(), info.shape(), name)?;
        }
        GgufTensorBinding::Slice { input, .. }
        | GgufTensorBinding::Transpose { input, .. }
        | GgufTensorBinding::Permute { input, .. }
        | GgufTensorBinding::Reshape { input, .. }
        | GgufTensorBinding::Affine { input, .. }
        | GgufTensorBinding::Log { input }
        | GgufTensorBinding::InverseSoftplus { input }
        | GgufTensorBinding::Cast { input, .. } => {
            validate_binding_storage(archive, input, native_name)?;
        }
        GgufTensorBinding::Concat { inputs, .. }
        | GgufTensorBinding::Stack { inputs, .. }
        | GgufTensorBinding::Interleave { inputs, .. } => {
            for input in inputs {
                validate_binding_storage(archive, input, native_name)?;
            }
        }
    }
    Ok(())
}

/// `dims` with ones in front up to `rank`: a one-row matrix can be stored as a bare vector.
fn at_least_rank(mut dims: Vec<usize>, rank: usize) -> Vec<usize> {
    let missing = rank.saturating_sub(dims.len());
    dims.splice(0..0, std::iter::repeat_n(1, missing));
    dims
}

fn infer_binding_shape(archive: &GgufArchive, binding: &GgufTensorBinding) -> Result<Vec<usize>> {
    match binding {
        GgufTensorBinding::Tensor(name) => Ok(archive.tensor_info(name)?.shape().to_vec()),
        GgufTensorBinding::Mxfp4Blocks(name) => infer_mxfp4_component_shape(archive, name, false),
        GgufTensorBinding::Mxfp4Scales(name) => infer_mxfp4_component_shape(archive, name, true),
        GgufTensorBinding::Slice {
            input,
            dim,
            start,
            len,
        } => {
            let mut shape = infer_binding_shape(archive, input)?;
            let rank = shape.len();
            let size = shape.get_mut(*dim).ok_or_else(|| {
                Error::msg(format!(
                    "cannot slice dimension {dim} of rank-{rank} GGUF binding"
                ))
            })?;
            let end = start
                .checked_add(*len)
                .ok_or_else(|| Error::msg("GGUF binding slice overflow"))?;
            if end > *size {
                inference_tensor::bail!(
                    "GGUF binding slice {start}..{end} exceeds dimension {dim} of size {size}"
                );
            }
            *size = *len;
            Ok(shape)
        }
        GgufTensorBinding::Concat { inputs, dim } => {
            let mut shapes = inputs
                .iter()
                .map(|input| infer_binding_shape(archive, input))
                .collect::<Result<Vec<_>>>()?;
            let Some(mut shape) = shapes.pop() else {
                inference_tensor::bail!("cannot concatenate zero GGUF bindings");
            };
            if *dim >= shape.len() {
                inference_tensor::bail!(
                    "cannot concatenate dimension {dim} of rank-{} GGUF bindings",
                    shape.len()
                );
            }
            for other in shapes {
                if other.len() != shape.len()
                    || other
                        .iter()
                        .enumerate()
                        .any(|(index, size)| index != *dim && *size != shape[index])
                {
                    inference_tensor::bail!(
                        "cannot concatenate GGUF binding shapes {shape:?} and {other:?} along dimension {dim}"
                    );
                }
                shape[*dim] = shape[*dim]
                    .checked_add(other[*dim])
                    .ok_or_else(|| Error::msg("GGUF concat shape overflow"))?;
            }
            Ok(shape)
        }
        GgufTensorBinding::Stack { inputs, dim } => {
            let shapes = inputs
                .iter()
                .map(|input| infer_binding_shape(archive, input))
                .collect::<Result<Vec<_>>>()?;
            let Some(first) = shapes.first() else {
                inference_tensor::bail!("cannot stack zero GGUF bindings");
            };
            if shapes.iter().any(|shape| shape != first) {
                inference_tensor::bail!("cannot stack unequal GGUF binding shapes {shapes:?}");
            }
            if *dim > first.len() {
                inference_tensor::bail!(
                    "cannot stack at dimension {dim} for rank-{} GGUF bindings",
                    first.len()
                );
            }
            let mut shape = first.clone();
            shape.insert(*dim, shapes.len());
            Ok(shape)
        }
        GgufTensorBinding::Interleave { inputs, dim } => {
            let shapes = inputs
                .iter()
                .map(|input| infer_binding_shape(archive, input))
                .collect::<Result<Vec<_>>>()?;
            let Some(first) = shapes.first() else {
                inference_tensor::bail!("cannot interleave zero GGUF bindings");
            };
            if *dim >= first.len() {
                inference_tensor::bail!(
                    "cannot interleave dimension {dim} of rank-{} GGUF bindings",
                    first.len()
                );
            }
            if shapes.iter().any(|shape| shape != first) {
                inference_tensor::bail!("cannot interleave unequal GGUF binding shapes {shapes:?}");
            }
            let mut shape = first.clone();
            shape[*dim] = shape[*dim]
                .checked_mul(shapes.len())
                .ok_or_else(|| Error::msg("GGUF interleave shape overflow"))?;
            Ok(shape)
        }
        GgufTensorBinding::Transpose { input, dim1, dim2 } => {
            let shape = infer_binding_shape(archive, input)?;
            let mut shape = at_least_rank(shape, dim1.max(dim2) + 1);
            shape.swap(*dim1, *dim2);
            Ok(shape)
        }
        GgufTensorBinding::Permute { input, dims } => {
            let shape = at_least_rank(infer_binding_shape(archive, input)?, dims.len());
            if dims.len() != shape.len() {
                inference_tensor::bail!(
                    "GGUF permutation has {} dimensions for rank-{} binding",
                    dims.len(),
                    shape.len()
                );
            }
            let mut seen = vec![false; shape.len()];
            for &dim in dims {
                if dim >= shape.len() || std::mem::replace(&mut seen[dim], true) {
                    inference_tensor::bail!("invalid GGUF binding permutation {dims:?}");
                }
            }
            Ok(dims.iter().map(|dim| shape[*dim]).collect())
        }
        GgufTensorBinding::Reshape { input, dims } => {
            let shape = infer_binding_shape(archive, input)?;
            if checked_elem_count(&shape)? != checked_elem_count(dims)? {
                inference_tensor::bail!("cannot reshape GGUF binding from {shape:?} to {dims:?}");
            }
            Ok(dims.clone())
        }
        GgufTensorBinding::Affine { input, .. } => infer_binding_shape(archive, input),
        GgufTensorBinding::Log { input } => infer_binding_shape(archive, input),
        GgufTensorBinding::InverseSoftplus { input } => infer_binding_shape(archive, input),
        GgufTensorBinding::Cast { input, .. } => infer_binding_shape(archive, input),
    }
}

fn infer_mxfp4_component_shape(
    archive: &GgufArchive,
    name: &str,
    scales: bool,
) -> Result<Vec<usize>> {
    let info = archive.tensor_info(name)?;
    validate_mxfp4(info.dtype().raw(), info.shape(), name)?;
    let mut shape = info.shape().to_vec();
    let last = shape.last_mut().expect("MXFP4 tensors are non-empty");
    *last /= if scales { 32 } else { 2 };
    Ok(shape)
}

fn validate_mxfp4(dtype: u32, shape: &[usize], name: &str) -> Result<()> {
    if dtype != 39 {
        inference_tensor::bail!("GGUF tensor `{name}` has dtype {dtype}, expected MXFP4 dtype 39");
    }
    let Some(last) = shape.last() else {
        inference_tensor::bail!("GGUF MXFP4 tensor `{name}` has no dimensions");
    };
    if !last.is_multiple_of(32) {
        inference_tensor::bail!(
            "GGUF MXFP4 tensor `{name}` last dimension {last} is not divisible by 32"
        );
    }
    Ok(())
}

fn infer_binding_dtype(
    archive: &GgufArchive,
    binding: &GgufTensorBinding,
    source_dtype: DType,
) -> Result<DType> {
    match binding {
        GgufTensorBinding::Tensor(name) => {
            let raw = archive.tensor_info(name)?.dtype().raw();
            Ok(integer_dtype(raw).unwrap_or(source_dtype))
        }
        GgufTensorBinding::Mxfp4Blocks(name) | GgufTensorBinding::Mxfp4Scales(name) => {
            let info = archive.tensor_info(name)?;
            validate_mxfp4(info.dtype().raw(), info.shape(), name)?;
            Ok(DType::U8)
        }
        GgufTensorBinding::Slice { input, .. }
        | GgufTensorBinding::Transpose { input, .. }
        | GgufTensorBinding::Permute { input, .. }
        | GgufTensorBinding::Reshape { input, .. } => {
            infer_binding_dtype(archive, input, source_dtype)
        }
        GgufTensorBinding::Concat { inputs, .. }
        | GgufTensorBinding::Stack { inputs, .. }
        | GgufTensorBinding::Interleave { inputs, .. } => {
            let mut dtypes = inputs
                .iter()
                .map(|input| infer_binding_dtype(archive, input, source_dtype));
            let Some(first) = dtypes.next() else {
                inference_tensor::bail!("cannot combine zero GGUF bindings");
            };
            let first = first?;
            for dtype in dtypes {
                let dtype = dtype?;
                if dtype != first {
                    inference_tensor::bail!(
                        "cannot combine GGUF bindings with dtypes {first:?} and {dtype:?}"
                    );
                }
            }
            Ok(first)
        }
        GgufTensorBinding::Affine { input, .. }
        | GgufTensorBinding::Log { input }
        | GgufTensorBinding::InverseSoftplus { input } => {
            let dtype = infer_binding_dtype(archive, input, source_dtype)?;
            if dtype == DType::U8 {
                inference_tensor::bail!(
                    "cannot apply a floating-point transform to a U8 GGUF binding"
                );
            }
            Ok(dtype)
        }
        GgufTensorBinding::Cast { input, dtype } => {
            if *dtype == DType::U8 {
                inference_tensor::bail!("cannot cast a GGUF binding to U8");
            }
            let input_dtype = infer_binding_dtype(archive, input, source_dtype)?;
            if input_dtype == DType::U8 {
                inference_tensor::bail!("cannot cast a U8 GGUF binding");
            }
            Ok(*dtype)
        }
    }
}

fn checked_elem_count(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |count, dim| {
        count
            .checked_mul(*dim)
            .ok_or_else(|| Error::msg("GGUF binding element count overflow"))
    })
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use inference_tensor::quantized::{GgmlDType, QTensor, gguf_file};
    use tempfile::NamedTempFile;

    use super::*;
    use crate::MXFP4Layer;
    use crate::gguf::archive::tests::{DecodedGolden, TestTensor, write_test_gguf};

    const OUT_DIM: usize = 4;
    const IN_DIM: usize = 64;
    const EXPERTS: usize = 3;
    const EXPERT_ROWS: usize = 2;
    type Mxfp4Fixture = (NamedTempFile, Arc<GgufWeightSource>, Vec<u8>, Vec<u8>);

    const SCALED_GOLDENS: &str =
        include_str!("../../tests/fixtures/gguf_low_bit/scaled_goldens.json");

    // the rows' own scales reach the values, a layer's output and each half of a split layer
    fn check_rows_with_stored_scales(device: &Device) -> Result<()> {
        const NAME: &str = "blk.0.w.weight";
        const TOKENS: [usize; 2] = [1, 40];
        const EXPERTS: usize = 2;
        // BF16 activations and outputs
        const MAX_OFF: f32 = 0.01;
        let goldens: Vec<DecodedGolden> =
            serde_json::from_str(SCALED_GOLDENS).expect("valid goldens");
        assert_eq!(goldens.len(), 3);
        for golden in goldens {
            let (values, cols) = (golden.values(), golden.cols);
            let rows = values.len() / cols;
            let binding = GgufTensorBinding::tensor(NAME);
            let bindings = GgufBindingMap::new().with_binding("w.weight", binding.clone());
            let open = |experts| -> Result<(NamedTempFile, GgufWeightSource)> {
                let file = golden.file(NAME, experts);
                let archive = Arc::new(GgufArchive::open_file(file.path())?);
                assert_eq!(archive.tensor_info(NAME)?.dtype().name(), golden.ty);
                Ok((
                    file,
                    GgufWeightSource::new(archive, &bindings, DType::BF16)?,
                ))
            };
            let (_file, source) = open(None)?;
            let read = source.materialize_binding(&binding, &Device::Cpu)?;
            let read = read.flatten_all()?.to_vec1::<f32>()?;
            // the reference multiplies the scales in another order
            let same = |(a, b): (&f32, &f32)| (a - b).abs() <= b.abs() * 2.0 * f32::EPSILON;
            let equal = read.len() == values.len() && read.iter().zip(&values).all(same);
            assert!(equal, "{} rows hold other values", golden.ty);

            let check = |got: Tensor, want: Tensor, what: String| -> Result<()> {
                let got = got.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
                let largest = want.abs()?.max_all()?.to_scalar::<f32>()?;
                let off = (got - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(
                    off <= largest * MAX_OFF,
                    "{} {what}: off by {off} of {largest}",
                    golden.ty
                );
                Ok(())
            };
            let weight = Tensor::from_vec(values, (rows, cols), &Device::Cpu)?;
            let half = |dim| Shard::Simple {
                dim,
                rank: 1,
                world_size: 2,
            };
            for tokens in TOKENS {
                // whole numbers whose every 32 hold a 127, which int8 activations and BF16 both keep
                let xs = (0..tokens * cols)
                    .map(|i| {
                        if i % 32 == 0 {
                            127.0
                        } else {
                            ((i * 37) % 201) as f32 - 100.0
                        }
                    })
                    .collect::<Vec<_>>();
                let xs = Tensor::from_vec(xs, (tokens, cols), &Device::Cpu)?;
                let on_device = |xs: &Tensor| xs.to_dtype(DType::BF16)?.to_device(device);
                for (shard, weight, xs) in [
                    (Shard::default(), weight.clone(), xs.clone()),
                    (half(0), weight.narrow(0, rows / 2, rows / 2)?, xs.clone()),
                    (
                        half(1),
                        weight.narrow(1, cols / 2, cols / 2)?,
                        xs.narrow(1, cols / 2, cols / 2)?.contiguous()?,
                    ),
                ] {
                    let layer = source
                        .load_linear("w", device, shard)?
                        .expect("a bound weight");
                    let want = xs.matmul(&weight.t()?.contiguous()?)?;
                    let what = format!("{shard:?}, {tokens} tokens");
                    check(layer.forward(&on_device(&xs)?)?, want, what)?;
                }

                let (_file, stack) = open(Some(EXPERTS))?;
                let layer = stack.load_linear("w", device, Shard::default())?;
                // each token goes to both experts, whose outputs side by side are the matrix's
                let ids = (0..tokens * EXPERTS)
                    .map(|i| (i % EXPERTS) as u32)
                    .collect::<Vec<_>>();
                let ids = Tensor::from_vec(ids, (tokens, EXPERTS), device)?;
                let got = layer
                    .expect("a bound weight")
                    .gather_forward(&on_device(&xs)?.unsqueeze(1)?, &ids)?
                    .reshape((tokens, rows))?;
                let want = xs.matmul(&weight.t()?.contiguous()?)?;
                check(got, want, format!("experts, {tokens} tokens"))?;
            }
        }
        Ok(())
    }

    #[test]
    fn rows_with_stored_scales_match_the_reference() -> Result<()> {
        check_rows_with_stored_scales(&Device::Cpu)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn rows_with_stored_scales_match_the_reference_on_cuda() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        check_rows_with_stored_scales(&device)
    }

    #[test]
    fn rows_with_stored_scales_match_the_reference_on_vulkan() -> Result<()> {
        let Ok(device) = Device::new_vulkan(0) else {
            return Ok(());
        };
        check_rows_with_stored_scales(&device)
    }

    fn patterned(rows: usize, cols: usize, offset: usize) -> Result<Tensor> {
        let values = (0..rows * cols)
            .map(|index| ((index + offset) % 29) as f32 / 7.0 - 2.0)
            .collect::<Vec<_>>();
        Tensor::from_vec(values, (rows, cols), &Device::Cpu)
    }

    fn patterned_experts(offset: usize) -> Result<Tensor> {
        let values = (0..EXPERTS * EXPERT_ROWS * IN_DIM)
            .map(|index| ((index + offset) % 31) as f32 / 9.0 - 1.5)
            .collect::<Vec<_>>();
        Tensor::from_vec(values, (EXPERTS, EXPERT_ROWS, IN_DIM), &Device::Cpu)
    }

    fn align(value: usize, alignment: usize) -> usize {
        value.div_ceil(alignment) * alignment
    }

    fn push_tensor_header(bytes: &mut Vec<u8>, name: &str, offset: u64) {
        bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&3u32.to_le_bytes());
        for dim in [64u64, 2, 2] {
            bytes.extend_from_slice(&dim.to_le_bytes());
        }
        bytes.extend_from_slice(&39u32.to_le_bytes());
        bytes.extend_from_slice(&offset.to_le_bytes());
    }

    fn mxfp4_data(seed: u8) -> Vec<u8> {
        let mut data = Vec::new();
        for block in 0..8 {
            data.push(124 + ((block as u8 + seed) % 4));
            for index in 0..16 {
                let low = seed.wrapping_add((block * 3 + index) as u8) & 0x0f;
                let high = seed.wrapping_add((block * 3 + index + 7) as u8) & 0x0f;
                data.push(low | (high << 4));
            }
        }
        data
    }

    fn unsupported_dtype_archive() -> Result<(NamedTempFile, Arc<GgufArchive>)> {
        let name = "unsupported.weight";
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&256u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&219u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.resize(align(bytes.len(), 32), 0);
        bytes.extend_from_slice(&[0; 66]);
        bytes.resize(align(bytes.len(), 32), 0);

        let mut file = NamedTempFile::new().map_err(Error::wrap)?;
        file.as_file_mut().write_all(&bytes).map_err(Error::wrap)?;
        file.as_file_mut().flush().map_err(Error::wrap)?;
        let archive = Arc::new(GgufArchive::open_file(file.path())?);
        Ok((file, archive))
    }

    fn big_endian_archive() -> Result<(NamedTempFile, Arc<GgufArchive>)> {
        let name = "big.weight";
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"FUGG");
        bytes.extend_from_slice(&3u32.to_be_bytes());
        bytes.extend_from_slice(&1u64.to_be_bytes());
        bytes.extend_from_slice(&0u64.to_be_bytes());
        bytes.extend_from_slice(&(name.len() as u64).to_be_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.extend_from_slice(&1u32.to_be_bytes());
        bytes.extend_from_slice(&1u64.to_be_bytes());
        bytes.extend_from_slice(&0u32.to_be_bytes());
        bytes.extend_from_slice(&0u64.to_be_bytes());
        bytes.resize(align(bytes.len(), 32), 0);
        bytes.extend_from_slice(&0f32.to_be_bytes());
        bytes.resize(align(bytes.len(), 32), 0);

        let mut file = NamedTempFile::new().map_err(Error::wrap)?;
        file.as_file_mut().write_all(&bytes).map_err(Error::wrap)?;
        file.as_file_mut().flush().map_err(Error::wrap)?;
        let archive = Arc::new(GgufArchive::open_file(file.path())?);
        Ok((file, archive))
    }

    fn native_mxfp4_blocks(data: &[u8]) -> Vec<u8> {
        let mut blocks = Vec::new();
        for block in data.as_chunks::<17>().0 {
            for index in (0..32).step_by(2) {
                let nibble = |index: usize| {
                    if index < 16 {
                        block[index + 1] & 0x0f
                    } else {
                        block[index - 15] >> 4
                    }
                };
                blocks.push(nibble(index) | (nibble(index + 1) << 4));
            }
        }
        blocks
    }

    fn interleave_rows(lhs: &[u8], rhs: &[u8], outer: usize, rows: usize, width: usize) -> Vec<u8> {
        let mut values = Vec::with_capacity(lhs.len() + rhs.len());
        for outer_index in 0..outer {
            for row in 0..rows {
                let start = (outer_index * rows + row) * width;
                values.extend_from_slice(&lhs[start..start + width]);
                values.extend_from_slice(&rhs[start..start + width]);
            }
        }
        values
    }

    fn mxfp4_source() -> Result<Mxfp4Fixture> {
        let gate = mxfp4_data(0);
        let up = mxfp4_data(5);
        let second_offset = align(gate.len(), 32);

        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        push_tensor_header(&mut bytes, "blk.0.ffn_gate_exps.weight", 0);
        push_tensor_header(&mut bytes, "blk.0.ffn_up_exps.weight", second_offset as u64);
        bytes.resize(align(bytes.len(), 32), 0);
        bytes.extend_from_slice(&gate);
        bytes.resize(align(bytes.len(), 32), 0);
        bytes.extend_from_slice(&up);
        bytes.resize(align(bytes.len(), 32), 0);

        let mut file = NamedTempFile::new().map_err(Error::wrap)?;
        file.as_file_mut().write_all(&bytes).map_err(Error::wrap)?;
        file.as_file_mut().flush().map_err(Error::wrap)?;

        let archive = Arc::new(GgufArchive::open_file(file.path())?);
        let gate_blocks = GgufTensorBinding::mxfp4_blocks("blk.0.ffn_gate_exps.weight");
        let up_blocks = GgufTensorBinding::mxfp4_blocks("blk.0.ffn_up_exps.weight");
        let gate_scales = GgufTensorBinding::mxfp4_scales("blk.0.ffn_gate_exps.weight");
        let up_scales = GgufTensorBinding::mxfp4_scales("blk.0.ffn_up_exps.weight");
        let bindings = GgufBindingMap::new()
            .with_binding("gate.blocks", gate_blocks.clone())
            .with_binding("gate.scales", gate_scales.clone())
            .with_binding(
                "native.gate_up_proj_blocks",
                GgufTensorBinding::interleave(vec![gate_blocks, up_blocks], 1)
                    .reshape(vec![2, 4, 2, 16]),
            )
            .with_binding(
                "native.gate_up_proj_scales",
                GgufTensorBinding::interleave(vec![gate_scales, up_scales], 1),
            );
        let source = Arc::new(GgufWeightSource::new(archive, &bindings, DType::BF16)?);
        Ok((file, source, gate, up))
    }

    fn test_source() -> Result<(NamedTempFile, Arc<GgufWeightSource>, Tensor, Tensor)> {
        let weight = patterned(OUT_DIM, IN_DIM, 0)?;
        let other = patterned(OUT_DIM, IN_DIM, 11)?;
        let single_block = patterned(1, GgmlDType::Q4_0.block_size(), 7)?;
        let bias = Tensor::from_vec(vec![0.25f32, 0.5, 0.75, 1.0], OUT_DIM, &Device::Cpu)?;
        let norm = Tensor::from_vec(vec![1f32, 2.0, 3.0, 4.0], OUT_DIM, &Device::Cpu)?;

        let q_weight = QTensor::quantize(&weight, GgmlDType::Q4_0)?;
        let q_other = QTensor::quantize(&other, GgmlDType::Q4_0)?;
        let q_single_block = QTensor::quantize(&single_block, GgmlDType::Q4_0)?;
        let q_bias = QTensor::quantize(&bias, GgmlDType::F32)?;
        let q_norm = QTensor::quantize(&norm, GgmlDType::F32)?;
        let half_norm = QTensor::quantize(&norm, GgmlDType::F16)?;
        let expected_weight = q_weight.dequantize(&Device::Cpu)?;
        let expected_other = q_other.dequantize(&Device::Cpu)?;
        let float_weight = QTensor::quantize(&expected_weight, GgmlDType::F32)?;

        let mut file = NamedTempFile::new().map_err(Error::wrap)?;
        gguf_file::write(
            file.as_file_mut(),
            &[],
            &[
                ("blk.0.weight", &q_weight),
                ("blk.1.weight", &q_other),
                ("blk.0.single.weight", &q_single_block),
                ("blk.float.weight", &float_weight),
                ("blk.0.bias", &q_bias),
                ("norm.weight", &q_norm),
                ("norm.half.weight", &half_norm),
            ],
        )?;
        file.as_file_mut().flush().map_err(Error::wrap)?;

        let archive = Arc::new(GgufArchive::open_file(file.path())?);
        let bindings = GgufBindingMap::new()
            .with_binding(
                "model.linear.weight",
                GgufTensorBinding::tensor("blk.0.weight"),
            )
            .with_binding("model.linear.bias", GgufTensorBinding::tensor("blk.0.bias"))
            .with_binding(
                "model.float.weight",
                GgufTensorBinding::tensor("blk.float.weight"),
            )
            .with_binding(
                "model.single.weight",
                GgufTensorBinding::tensor("blk.0.single.weight"),
            )
            .with_binding(
                "model.slice.weight",
                GgufTensorBinding::tensor("blk.0.weight").slice(0, 1, 2),
            )
            .with_binding(
                "model.concat.weight",
                GgufTensorBinding::concat(
                    vec![
                        GgufTensorBinding::tensor("blk.0.weight").slice(0, 0, 2),
                        GgufTensorBinding::tensor("blk.1.weight").slice(0, 2, 2),
                    ],
                    0,
                ),
            )
            .with_binding(
                "model.stack.weight",
                GgufTensorBinding::stack(
                    vec![
                        GgufTensorBinding::tensor("blk.0.weight"),
                        GgufTensorBinding::tensor("blk.1.weight"),
                    ],
                    0,
                ),
            )
            .with_binding(
                "model.mixed.weight",
                GgufTensorBinding::stack(
                    vec![
                        GgufTensorBinding::tensor("norm.half.weight"),
                        GgufTensorBinding::tensor("norm.weight"),
                    ],
                    0,
                ),
            )
            .with_binding(
                "model.norm.weight",
                GgufTensorBinding::tensor("norm.weight").affine(1.0, 1.0),
            )
            .with_binding(
                "model.log.weight",
                GgufTensorBinding::tensor("norm.weight").log(),
            )
            .with_binding(
                "model.inverse_softplus.weight",
                GgufTensorBinding::tensor("norm.weight").inverse_softplus(),
            )
            .with_binding(
                "model.precise.weight",
                GgufTensorBinding::tensor("norm.weight").affine(1.0, 0.001),
            )
            .with_binding(
                "model.cast.weight",
                GgufTensorBinding::tensor("blk.float.weight").cast(DType::F32),
            )
            .with_binding(
                "model.layers.0.linear.weight",
                GgufTensorBinding::tensor("blk.0.weight"),
            )
            .with_binding(
                "model.layers.0.single.weight",
                GgufTensorBinding::tensor("blk.0.single.weight"),
            )
            .with_binding(
                "model.layers.1.linear.weight",
                GgufTensorBinding::tensor("blk.0.weight").slice(0, 0, OUT_DIM),
            );
        let source = Arc::new(GgufWeightSource::new(archive, &bindings, DType::F32)?);
        Ok((file, source, expected_weight, expected_other))
    }

    fn expert_source() -> Result<(NamedTempFile, Arc<GgufWeightSource>, Tensor, Tensor)> {
        let gate = QTensor::quantize(&patterned_experts(0)?, GgmlDType::Q4_0)?;
        let up = QTensor::quantize(&patterned_experts(17)?, GgmlDType::Q4_0)?;
        let gate_bias = Tensor::from_vec(
            (0..EXPERTS * EXPERT_ROWS)
                .map(|index| index as f32 / 10.0)
                .collect::<Vec<_>>(),
            (EXPERTS, EXPERT_ROWS),
            &Device::Cpu,
        )?;
        let up_bias = Tensor::from_vec(
            (0..EXPERTS * EXPERT_ROWS)
                .map(|index| 1.0 + index as f32 / 10.0)
                .collect::<Vec<_>>(),
            (EXPERTS, EXPERT_ROWS),
            &Device::Cpu,
        )?;
        let q_gate_bias = QTensor::quantize(&gate_bias, GgmlDType::F32)?;
        let q_up_bias = QTensor::quantize(&up_bias, GgmlDType::F32)?;
        let expected = Tensor::cat(
            &[gate.dequantize(&Device::Cpu)?, up.dequantize(&Device::Cpu)?],
            1,
        )?;
        let expected_bias = Tensor::cat(&[gate_bias, up_bias], 1)?;

        let mut file = NamedTempFile::new().map_err(Error::wrap)?;
        gguf_file::write(
            file.as_file_mut(),
            &[],
            &[
                ("experts.gate.weight", &gate),
                ("experts.up.weight", &up),
                ("experts.gate.bias", &q_gate_bias),
                ("experts.up.bias", &q_up_bias),
            ],
        )?;
        file.as_file_mut().flush().map_err(Error::wrap)?;
        let archive = Arc::new(GgufArchive::open_file(file.path())?);
        let bindings = GgufBindingMap::new()
            .with_binding(
                "model.experts.gate_up.weight",
                GgufTensorBinding::concat(
                    vec![
                        GgufTensorBinding::tensor("experts.gate.weight"),
                        GgufTensorBinding::tensor("experts.up.weight"),
                    ],
                    1,
                ),
            )
            .with_binding(
                "model.experts.gate_up.bias",
                GgufTensorBinding::concat(
                    vec![
                        GgufTensorBinding::tensor("experts.gate.bias"),
                        GgufTensorBinding::tensor("experts.up.bias"),
                    ],
                    1,
                ),
            )
            .with_binding(
                "model.experts.gate.weight",
                GgufTensorBinding::tensor("experts.gate.weight").slice(1, 0, EXPERT_ROWS),
            );
        let source = Arc::new(GgufWeightSource::new(archive, &bindings, DType::F32)?);
        Ok((file, source, expected, expected_bias))
    }

    fn assert_close(lhs: &Tensor, rhs: &Tensor) -> Result<()> {
        assert_eq!(lhs.dims(), rhs.dims());
        let max_diff = (lhs - rhs)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(max_diff <= 0.003, "max diff {max_diff}");
        Ok(())
    }

    // IQ3_KT rows of 288 elements are 120 bytes: the f32 scale, one block, one tail sub-block, then padding
    #[test]
    fn trellis_tensors_split_and_join_by_whole_rows() -> Result<()> {
        const COLS: usize = 288;
        const ROW_BYTES: usize = 120;
        let dtype = GgufType::Iq3Kt;
        let dims = [4, COLS];
        let data: Vec<u8> = (0..4 * ROW_BYTES).map(|i| (i % 251) as u8).collect();
        assert_eq!(packed_byte_len(&dims, dtype)?, data.len());
        let (unit, unit_bytes) = dtype.row_unit(COLS)?;
        let rows = slice_blocked_data(&data, &dims, unit, unit_bytes, 0, 1, 2)?;
        assert_eq!(rows, data[ROW_BYTES..3 * ROW_BYTES]);
        assert!(slice_blocked_data(&data, &dims, unit, unit_bytes, 1, 0, COLS / 2).is_err());
        let half = |range: std::ops::Range<usize>| PackedBinding {
            dtype,
            dims: vec![2, COLS],
            data: data[range].to_vec().into(),
        };
        let joined = concat_packed_bindings(vec![half(0..240), half(240..480)], 0)?;
        assert_eq!(
            (joined.dims, joined.data.into_owned()),
            (dims.to_vec(), data.clone())
        );
        assert!(concat_packed_bindings(vec![half(0..240), half(240..480)], 1).is_err());
        assert_eq!(shard_unit(dtype), REPLICATED_SHARD_ALIGNMENT);
        Ok(())
    }

    #[test]
    fn language_model_ends_report_their_bytes_beside_the_estimate() -> Result<()> {
        let weights = Tensor::randn(0f32, 1f32, (8, 64), &Device::Cpu)?;
        let wide = QTensor::quantize(&weights, GgmlDType::Q8_0)?;
        let mut file = NamedTempFile::new().map_err(Error::wrap)?;
        gguf_file::write(
            file.as_file_mut(),
            &[],
            &[("token_embd.weight", &wide), ("output.weight", &wide)],
        )?;
        file.as_file_mut().flush().map_err(Error::wrap)?;
        let archive = Arc::new(GgufArchive::open_file(file.path())?);
        let open = |head: &str| -> Result<GgufWeightSource> {
            let bindings = GgufBindingMap::new()
                .with_binding(
                    "model.embed_tokens.weight",
                    GgufTensorBinding::tensor("token_embd.weight"),
                )
                .with_binding("lm_head.weight", GgufTensorBinding::tensor(head));
            GgufWeightSource::new(archive.clone(), &bindings, DType::BF16)
        };
        let resident = wide.storage_size_in_bytes();
        // exact factors estimate the stored bytes themselves
        for dtype in [DType::BF16, DType::F32] {
            let end = crate::EndBytes {
                estimated: resident,
                resident,
            };
            let untied = open("output.weight")?.language_model_end_bytes(dtype)?;
            assert_eq!(untied, [Some(end), Some(end)]);
            let tied = open("token_embd.weight")?.language_model_end_bytes(dtype)?;
            assert_eq!(tied, [Some(end), None]);
        }
        Ok(())
    }

    // A Q4_0 layer and a Q8_0 one: each layer's own bytes, where one pack factor would size both at Q8_0's rate
    #[test]
    fn layer_resident_bytes_follow_each_layers_own_quantization() -> Result<()> {
        let weights = Tensor::randn(0f32, 1f32, (8, 64), &Device::Cpu)?;
        let packed = QTensor::quantize(&weights, GgmlDType::Q4_0)?;
        let wide = QTensor::quantize(&weights, GgmlDType::Q8_0)?;
        let mut file = NamedTempFile::new().map_err(Error::wrap)?;
        gguf_file::write(
            file.as_file_mut(),
            &[],
            &[
                ("blk.0.ffn.weight", &packed),
                ("blk.1.ffn.weight", &wide),
                ("blk.2.ffn.weight", &packed),
            ],
        )?;
        file.as_file_mut().flush().map_err(Error::wrap)?;
        let bindings = GgufBindingMap::new()
            .with_binding(
                "model.layers.0.mlp.weight",
                GgufTensorBinding::tensor("blk.0.ffn.weight"),
            )
            .with_binding(
                "model.layers.1.mlp.weight",
                GgufTensorBinding::tensor("blk.1.ffn.weight"),
            )
            // A fused tensor bound whole and as two row halves still loads once
            .with_binding(
                "model.layers.1.mlp.gate.weight",
                GgufTensorBinding::tensor("blk.1.ffn.weight").slice(0, 0, 4),
            )
            .with_binding(
                "model.layers.1.mlp.up.weight",
                GgufTensorBinding::tensor("blk.1.ffn.weight").slice(0, 4, 4),
            )
            // An MTP layer past the loader's count still reports; the planner keeps only the loader's layers
            .with_binding(
                "model.layers.2.mlp.weight",
                GgufTensorBinding::tensor("blk.2.ffn.weight"),
            );
        let archive = Arc::new(GgufArchive::open_file(file.path())?);
        let source = GgufWeightSource::new(archive, &bindings, DType::BF16)?;
        let resident = source.layer_resident_bytes(DType::BF16)?.unwrap();
        assert_eq!(
            resident,
            [
                packed.storage_size_in_bytes(),
                wide.storage_size_in_bytes(),
                packed.storage_size_in_bytes()
            ]
        );
        let one_factor =
            weights.elem_count() * DType::BF16.size_in_bytes() / source.pack_factor(DType::BF16)?;
        assert!(one_factor > resident[0]);
        Ok(())
    }

    // An expert stack two names bind (an MTP head's) is one stack on the host and in the planner's staging
    #[test]
    fn layer_expert_bytes_count_a_stack_once() -> Result<()> {
        let weights = Tensor::randn(0f32, 1f32, (4, 8, 64), &Device::Cpu)?;
        let stack = QTensor::quantize(&weights, GgmlDType::Q8_0)?;
        let mut file = NamedTempFile::new().map_err(Error::wrap)?;
        gguf_file::write(
            file.as_file_mut(),
            &[],
            &[("blk.0.ffn_up_exps.weight", &stack)],
        )?;
        file.as_file_mut().flush().map_err(Error::wrap)?;
        let bindings = GgufBindingMap::new()
            .with_binding(
                "model.layers.0.mlp.experts.up_proj.weight",
                GgufTensorBinding::tensor("blk.0.ffn_up_exps.weight"),
            )
            .with_binding(
                "mtp.layers.0.mlp.experts.up_proj.weight",
                GgufTensorBinding::tensor("blk.0.ffn_up_exps.weight"),
            );
        let archive = Arc::new(GgufArchive::open_file(file.path())?);
        let source = GgufWeightSource::new(archive, &bindings, DType::BF16)?;
        let (layers, experts) = source.layer_expert_bytes()?.unwrap();
        assert_eq!(layers, [stack.storage_size_in_bytes()]);
        assert_eq!(experts, [4]);
        Ok(())
    }

    // an NVFP4 weight `[experts.., ROWS, IN_DIM]` with llama.cpp's `<weight>.scale` of `scales`, and its blocks
    fn scaled_nvfp4(
        experts: Option<usize>,
        scales: &[f32],
        dtype: DType,
    ) -> Result<(NamedTempFile, Arc<GgufWeightSource>, Vec<u8>)> {
        const ROWS: usize = 2;
        let nvfp4 = GgufType::Nvfp4;
        let stacked = experts.unwrap_or(1);
        let blocks = stacked * ROWS * IN_DIM / nvfp4.block_size();
        let data = (0..blocks * nvfp4.type_size())
            .map(|i| {
                if i % nvfp4.type_size() < 4 {
                    0x30 + (i % 5) as u8
                } else {
                    (i * 37) as u8
                }
            })
            .collect::<Vec<_>>();
        let mut dims = vec![IN_DIM as u64, ROWS as u64];
        dims.extend(experts.map(|e| e as u64));
        let scale_offset = align(data.len(), 32);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        for (name, dims, ty, offset) in [
            ("blk.0.w.weight", dims, nvfp4.id(), 0),
            (
                "blk.0.w.scale",
                vec![scales.len() as u64],
                0,
                scale_offset as u64,
            ),
        ] {
            bytes.extend_from_slice(&(name.len() as u64).to_le_bytes());
            bytes.extend_from_slice(name.as_bytes());
            bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for dim in dims {
                bytes.extend_from_slice(&dim.to_le_bytes());
            }
            bytes.extend_from_slice(&ty.to_le_bytes());
            bytes.extend_from_slice(&offset.to_le_bytes());
        }
        bytes.resize(align(bytes.len(), 32), 0);
        bytes.extend_from_slice(&data);
        bytes.resize(align(bytes.len(), 32), 0);
        for scale in scales {
            bytes.extend_from_slice(&scale.to_le_bytes());
        }
        bytes.resize(align(bytes.len(), 32), 0);
        let mut file = NamedTempFile::new().map_err(Error::wrap)?;
        file.as_file_mut().write_all(&bytes).map_err(Error::wrap)?;
        file.as_file_mut().flush().map_err(Error::wrap)?;
        let archive = Arc::new(GgufArchive::open_file(file.path())?);
        let bindings = GgufBindingMap::new()
            .with_binding(
                "model.w.weight",
                GgufTensorBinding::tensor("blk.0.w.weight"),
            )
            .with_binding("model.w.scale", GgufTensorBinding::tensor("blk.0.w.scale"));
        let source = Arc::new(GgufWeightSource::new(archive, &bindings, dtype)?);
        Ok((file, source, data))
    }

    // the linear's output and its dequantized weight carry the tensor-wide scale
    #[test]
    fn a_raw_linear_applies_its_tensor_wide_scale() -> Result<()> {
        const SCALE: f32 = 0.25;
        const ACTIVATION_BLOCK: usize = 32;
        const MAX_OFF: f32 = 1e-5;
        let (_file, source, data) = scaled_nvfp4(None, &[SCALE], DType::F32)?;
        let linear = source
            .load_linear("model.w", &Device::Cpu, Shard::default())?
            .unwrap();
        let weight = Tensor::from_vec(
            super::super::raw::dequantize_rows(GgufType::Nvfp4, IN_DIM, &data)?,
            (2, IN_DIM),
            &Device::Cpu,
        )?;
        let xs = (0..3 * IN_DIM)
            .map(|i| (i as f32 * 0.7).sin() * 3.0)
            .collect::<Vec<_>>();
        // the CPU dot reads the activations in int8 blocks, as llama.cpp's NVFP4 dot does, but with an f32 step
        let mut rounded = xs.clone();
        for block in rounded.as_chunks_mut::<ACTIVATION_BLOCK>().0 {
            let largest = block.iter().fold(0f32, |m, v| m.max(v.abs()));
            for v in block {
                *v = (*v * (127.0 / largest)).round() * (largest / 127.0);
            }
        }
        let shape = (3, IN_DIM);
        let rounded = Tensor::from_vec(rounded, shape, &Device::Cpu)?;
        let expected = (rounded.matmul(&weight.t()?)? * f64::from(SCALE))?;
        let output = linear.forward(&Tensor::from_vec(xs, shape, &Device::Cpu)?)?;
        let off = (output - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(off < MAX_OFF, "off by {off}");
        assert_close(&linear.dequantize_w()?, &(weight * f64::from(SCALE))?)?;
        Ok(())
    }

    // a stack of NVFP4 experts with a scale each (llama.cpp's per-expert `<weight>.scale`): each expert's routed
    // outputs and its dequantized weight carry its own
    #[test]
    fn stacked_experts_apply_their_own_scales() -> Result<()> {
        const SCALES: [f32; 2] = [0.25, 3.0];
        let (_file, source, data) = scaled_nvfp4(Some(SCALES.len()), &SCALES, DType::F32)?;
        let experts = source
            .load_linear("model.w", &Device::Cpu, Shard::default())?
            .unwrap();
        let weight = Tensor::from_vec(
            super::super::raw::dequantize_rows(GgufType::Nvfp4, IN_DIM, &data)?,
            (SCALES.len(), 2, IN_DIM),
            &Device::Cpu,
        )?;
        let scales = Tensor::new(&SCALES, &Device::Cpu)?.reshape((SCALES.len(), 1, 1))?;
        assert_close(&experts.dequantize_w()?, &weight.broadcast_mul(&scales)?)?;
        let xs = Tensor::randn(0f32, 1f32, (2, IN_DIM), &Device::Cpu)?;
        // token 0 to expert 1, token 1 to expert 0
        let ids = Tensor::new(&[[1u32], [0u32]], &Device::Cpu)?;
        let routed = experts.gather_forward(&xs, &ids)?;
        for (token, expert) in [(0usize, 1usize), (1, 0)] {
            let expected = (xs.narrow(0, token, 1)?.matmul(&weight.get(expert)?.t()?)?
                * f64::from(SCALES[expert]))?;
            assert_close(&routed.get(token)?.reshape((1, 2))?, &expected)?;
        }
        Ok(())
    }

    // a BF16 model's experts keep their F32 scales: BF16 would round them by up to 2^-9
    #[test]
    fn a_bf16_model_keeps_its_experts_f32_scales() -> Result<()> {
        const SCALES: [f32; 2] = [4.505_967_4e-5, 1.0 + 1.0 / 4096.0];
        let (_file, source, _) = scaled_nvfp4(Some(SCALES.len()), &SCALES, DType::BF16)?;
        let experts = source
            .load_linear("model.w", &Device::Cpu, Shard::default())?
            .unwrap();
        let scales = experts.expert_scales().expect("a scale an expert");
        assert_eq!(scales.dtype(), DType::F32);
        assert_eq!(scales.to_vec1::<f32>()?, SCALES);
        Ok(())
    }

    #[test]
    fn direct_bindings_stay_packed_and_shard_before_loading() -> Result<()> {
        let (_file, source, expected, _) = test_source()?;

        let full = source
            .load_linear("model.linear", &Device::Cpu, Shard::default())?
            .unwrap();
        assert_eq!(
            full.get_qtensor().unwrap().shape().dims(),
            [OUT_DIM, IN_DIM]
        );
        assert!(full.has_bias());
        assert_close(&full.dequantize_w()?, &expected)?;

        let output_shard = source
            .load_linear(
                "model.linear",
                &Device::Cpu,
                Shard::Simple {
                    dim: 0,
                    rank: 1,
                    world_size: 2,
                },
            )?
            .unwrap();
        assert_eq!(
            output_shard.get_qtensor().unwrap().shape().dims(),
            [OUT_DIM / 2, IN_DIM]
        );
        assert!(output_shard.has_bias());
        assert_close(
            &output_shard.dequantize_w()?,
            &expected.narrow(0, OUT_DIM / 2, OUT_DIM / 2)?,
        )?;
        let zeros = Tensor::zeros((1, IN_DIM), DType::F32, &Device::Cpu)?;
        let output = output_shard.forward(&zeros)?;
        let expected_bias = Tensor::from_vec(vec![0.75f32, 1.0], (1, 2), &Device::Cpu)?;
        assert_close(&output, &expected_bias)?;

        let input_shard = source
            .load_linear(
                "model.linear",
                &Device::Cpu,
                Shard::Simple {
                    dim: 1,
                    rank: 0,
                    world_size: 2,
                },
            )?
            .unwrap();
        assert_eq!(
            input_shard.get_qtensor().unwrap().shape().dims(),
            [OUT_DIM, IN_DIM / 2]
        );
        assert!(!input_shard.has_bias());
        assert_eq!(source.shard_alignment("model.linear")?, 32);
        assert_eq!(
            source.pack_factor_for("model.linear.weight", DType::F32)?,
            Some(crate::PackFactor::new(128, 18))
        );
        assert_eq!(
            source.pack_factor_for("model.single.weight", DType::F32)?,
            Some(crate::PackFactor::new(128, 18))
        );

        let with_weight_suffix = source
            .load_linear("model.linear.weight", &Device::Cpu, Shard::default())?
            .unwrap();
        assert!(with_weight_suffix.has_bias());

        let float = source
            .load_linear("model.float", &Device::Cpu, Shard::default())?
            .unwrap();
        assert!(float.get_qtensor().is_none());
        assert_close(&float.dequantize_w()?, &expected)?;
        assert_eq!(
            source.pack_factor_for("model.float", DType::F32)?,
            Some(crate::PackFactor::ONE)
        );
        assert_eq!(
            source.pack_factor(DType::F32)?,
            crate::PackFactor::new(128, 18)
        );

        let uniform_bindings = GgufBindingMap::new().with_binding(
            "model.layers.0.linear.weight",
            GgufTensorBinding::tensor("blk.0.weight"),
        );
        let uniform =
            GgufWeightSource::new(source.archive().clone(), &uniform_bindings, DType::F32)?;
        assert_eq!(
            uniform.pack_factor(DType::F32)?,
            crate::PackFactor::new(128, 18)
        );

        let multimodal_bindings = GgufBindingMap::new()
            .with_binding(
                "model.language_model.layers.0.linear.weight",
                GgufTensorBinding::tensor("blk.0.weight"),
            )
            .with_binding(
                "model.vision_tower.encoder.layers.0.linear.weight",
                GgufTensorBinding::tensor("blk.float.weight"),
            );
        let multimodal =
            GgufWeightSource::new(source.archive().clone(), &multimodal_bindings, DType::F32)?;
        assert_eq!(
            multimodal.pack_factor(DType::F32)?,
            crate::PackFactor::new(128, 18)
        );
        Ok(())
    }

    #[test]
    fn structural_bindings_stay_packed() -> Result<()> {
        let (_file, source, expected, other) = test_source()?;

        let sliced = source
            .load_linear("model.slice", &Device::Cpu, Shard::default())?
            .unwrap();
        assert!(sliced.get_qtensor().is_some());
        assert_close(&sliced.dequantize_w()?, &expected.narrow(0, 1, 2)?)?;

        let concatenated = source
            .load_linear("model.concat", &Device::Cpu, Shard::default())?
            .unwrap();
        let expected_concat = Tensor::cat(&[expected.narrow(0, 0, 2)?, other.narrow(0, 2, 2)?], 0)?;
        assert!(concatenated.get_qtensor().is_some());
        assert_close(&concatenated.dequantize_w()?, &expected_concat)?;
        assert_eq!(
            source.pack_factor_for("model.concat", DType::F32)?,
            Some(crate::PackFactor::new(128, 18))
        );

        let stacked = source
            .load_linear("model.stack", &Device::Cpu, Shard::default())?
            .unwrap();
        assert_eq!(stacked.dequantize_w()?.dims(), [2, OUT_DIM, IN_DIM]);
        assert!(stacked.get_qtensor().is_none());
        Ok(())
    }

    #[test]
    fn rank_three_concat_preserves_layout_and_selects_expert_bias() -> Result<()> {
        let (_file, source, expected, expected_bias) = expert_source()?;
        let layer = source
            .load_linear("model.experts.gate_up", &Device::Cpu, Shard::default())?
            .unwrap();
        assert_eq!(
            layer.get_qtensor().unwrap().shape().dims(),
            [EXPERTS, EXPERT_ROWS * 2, IN_DIM]
        );
        assert_close(&layer.dequantize_w()?, &expected)?;

        let indices = Tensor::from_vec(vec![0u32, 2, 1, 0], (2, 2), &Device::Cpu)?;
        let zeros = Tensor::zeros((2, 1, IN_DIM), DType::F32, &Device::Cpu)?;
        let actual = layer.gather_forward(&zeros, &indices)?;
        let selected_bias = expected_bias
            .index_select(&indices.flatten_all()?, 0)?
            .reshape((2, 2, EXPERT_ROWS * 2))?;
        assert_close(&actual, &selected_bias)?;

        let gate = source
            .load_linear("model.experts.gate", &Device::Cpu, Shard::default())?
            .unwrap();
        assert!(gate.get_qtensor().is_some());
        assert_close(&gate.dequantize_w()?, &expected.narrow(1, 0, EXPERT_ROWS)?)?;

        let output_shard = source
            .load_linear(
                "model.experts.gate_up",
                &Device::Cpu,
                Shard::Simple {
                    dim: 1,
                    rank: 1,
                    world_size: 2,
                },
            )?
            .unwrap();
        let actual = output_shard.gather_forward(&zeros, &indices)?;
        let expected_bias = expected_bias
            .narrow(1, EXPERT_ROWS, EXPERT_ROWS)?
            .contiguous()?
            .index_select(&indices.flatten_all()?, 0)?
            .reshape((2, 2, EXPERT_ROWS))?;
        assert_close(&actual, &expected_bias)
    }

    #[test]
    fn lazy_backend_materializes_bound_residuals() -> Result<()> {
        let (_file, source, _, _) = test_source()?;
        let expected = Tensor::from_vec(vec![2f32, 3.0, 4.0, 5.0], OUT_DIM, &Device::Cpu)?;

        assert_close(
            &source.materialize_tensor("model.norm.weight", &Device::Cpu)?,
            &expected,
        )?;
        let expected_log = Tensor::from_vec(
            vec![0f32, 2f32.ln(), 3f32.ln(), 4f32.ln()],
            OUT_DIM,
            &Device::Cpu,
        )?;
        assert_close(
            &source.materialize_tensor("model.log.weight", &Device::Cpu)?,
            &expected_log,
        )?;
        let inverse_softplus =
            source.materialize_tensor("model.inverse_softplus.weight", &Device::Cpu)?;
        let reconstructed = inverse_softplus.exp()?.affine(1.0, 1.0)?.log()?;
        let original = Tensor::from_vec(vec![1f32, 2.0, 3.0, 4.0], OUT_DIM, &Device::Cpu)?;
        assert_close(&reconstructed, &original)?;
        // llama.cpp's Qwen2.5-Omni projectors hold one half of the patch embedding in F16 and the other in F32
        assert_close(
            &source.materialize_tensor("model.mixed.weight", &Device::Cpu)?,
            &Tensor::stack(&[&original, &original], 0)?,
        )?;
        let vb = source.sharded_var_builder(Device::Cpu);
        assert_eq!(
            vb.tensor_shape("model.norm.weight"),
            Some([OUT_DIM].as_slice())
        );
        let actual = vb.pp("model").pp("norm").get(OUT_DIM, "weight")?;
        assert_close(&actual, &expected)?;
        assert!(vb.contains_tensor("model.norm.weight"));

        let bf16_source = Arc::new(GgufWeightSource::new(
            source.archive().clone(),
            source.bindings(),
            DType::BF16,
        )?);
        let precise = bf16_source
            .sharded_var_builder(Device::Cpu)
            .pp("model")
            .pp("precise")
            .get_with_hints_dtype(OUT_DIM, "weight", Shard::default(), DType::F32)?;
        let expected_precise =
            Tensor::from_vec(vec![1.001f32, 2.001, 3.001, 4.001], OUT_DIM, &Device::Cpu)?;
        let max_diff = (&precise - expected_precise)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(max_diff < 0.0001, "max diff {max_diff}");

        let cast = bf16_source
            .load_linear("model.cast", &Device::Cpu, Shard::default())?
            .unwrap();
        assert_eq!(cast.dequantize_w()?.dtype(), DType::F32);
        Ok(())
    }

    #[test]
    fn mxfp4_bindings_extract_repack_and_interleave_raw_bytes() -> Result<()> {
        let (_file, source, gate_data, up_data) = mxfp4_source()?;
        let expected_gate_blocks = native_mxfp4_blocks(&gate_data);
        let expected_up_blocks = native_mxfp4_blocks(&up_data);
        let expected_gate_scales = gate_data
            .as_chunks::<17>()
            .0
            .iter()
            .map(|block| block[0])
            .collect::<Vec<_>>();
        let expected_up_scales = up_data
            .as_chunks::<17>()
            .0
            .iter()
            .map(|block| block[0])
            .collect::<Vec<_>>();

        let gate_blocks = source.materialize_tensor("gate.blocks", &Device::Cpu)?;
        let gate_scales = source.materialize_tensor("gate.scales", &Device::Cpu)?;
        assert_eq!(gate_blocks.dtype(), DType::U8);
        assert_eq!(gate_blocks.dims(), [2, 2, 32]);
        assert_eq!(
            gate_blocks.flatten_all()?.to_vec1::<u8>()?,
            expected_gate_blocks
        );
        assert_eq!(gate_scales.dtype(), DType::U8);
        assert_eq!(gate_scales.dims(), [2, 2, 2]);
        assert_eq!(
            gate_scales.flatten_all()?.to_vec1::<u8>()?,
            expected_gate_scales
        );

        let dequantized = MXFP4Layer::from_parts(gate_blocks, gate_scales, None).dequantize_w()?;
        let fp4 = [
            0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
            -6.0,
        ];
        let mut expected_dequantized = Vec::new();
        for block in gate_data.as_chunks::<17>().0 {
            let scale = f32::from_bits(u32::from(block[0]) << 23);
            for packed in &block[1..] {
                expected_dequantized.push(fp4[(packed & 0x0f) as usize] * scale);
            }
            for packed in &block[1..] {
                expected_dequantized.push(fp4[(packed >> 4) as usize] * scale);
            }
        }
        assert_close(
            &dequantized.to_dtype(DType::F32)?,
            &Tensor::from_vec(expected_dequantized, (2, 2, 64), &Device::Cpu)?,
        )?;

        let expected_interleaved_blocks =
            interleave_rows(&expected_gate_blocks, &expected_up_blocks, 2, 2, 32);
        let expected_interleaved_scales =
            interleave_rows(&expected_gate_scales, &expected_up_scales, 2, 2, 2);
        let vb = source.sharded_var_builder(Device::Cpu).pp("native");
        let blocks = vb.get_with_hints_dtype(
            (2, 4, 2, 16),
            "gate_up_proj_blocks",
            Shard::default(),
            DType::U8,
        )?;
        let scales = vb.get_with_hints_dtype(
            (2, 4, 2),
            "gate_up_proj_scales",
            Shard::default(),
            DType::U8,
        )?;
        assert_eq!(
            blocks.flatten_all()?.to_vec1::<u8>()?,
            expected_interleaved_blocks
        );
        assert_eq!(
            scales.flatten_all()?.to_vec1::<u8>()?,
            expected_interleaved_scales
        );
        Ok(())
    }

    // a size of 1 in front is lost where every entry has four dims: whoever asks for the shape gets it back
    #[test]
    fn unit_dims_come_back_in_the_shape_a_layer_asks_for() -> Result<()> {
        let values = (0..64).map(|v| v as f32).collect::<Vec<_>>();
        let q8 = [1u8; 34];
        let stored: [(&'static str, &[u64]); 6] = [
            ("vector", &[32]),
            ("row", &[1, 32]),
            ("column", &[32, 1]),
            ("kernel", &[1, 3, 4, 2]),
            ("one", &[1]),
            ("row_q8.weight", &[1, 32]),
        ];
        let asked: [(&str, &[usize]); 7] = [
            ("vector", &[32]),
            ("row", &[1, 32]),
            ("column", &[32, 1]),
            ("kernel", &[1, 3, 4, 2]),
            ("one", &[1]),
            ("transposed", &[32, 1]),
            ("permuted", &[3, 1, 4, 2]),
        ];
        let mut rows = Vec::new();
        for in_full in [false, true] {
            let tensors = stored
                .iter()
                .map(|&(name, shape)| {
                    let quantized = name.ends_with(".weight");
                    let count = shape.iter().product::<u64>() as usize;
                    let padding = if in_full { 4 - shape.len() } else { 0 };
                    TestTensor {
                        name,
                        shape: [&vec![1; padding][..], shape].concat(),
                        dtype: if quantized { 8 } else { 0 },
                        data: if quantized {
                            q8.to_vec()
                        } else {
                            values[..count]
                                .iter()
                                .flat_map(|v| v.to_le_bytes())
                                .collect()
                        },
                        offset: None,
                    }
                })
                .collect::<Vec<_>>();
            let file = write_test_gguf(&[], &tensors, 32);
            let archive = Arc::new(GgufArchive::open_file(file.path())?);
            let row = archive.tensor_info("row")?.shape();
            assert_eq!(row, if in_full { &[32][..] } else { &[1, 32] });
            assert_eq!(archive.tensor_info("vector")?.shape(), &[32]);
            let mut bindings = GgufBindingMap::new();
            for name in archive.tensors().keys() {
                bindings.insert(name.clone(), GgufTensorBinding::tensor(name.clone()));
            }
            bindings.insert(
                "transposed",
                GgufTensorBinding::tensor("row").transpose(0, 1),
            );
            bindings.insert(
                "permuted",
                GgufTensorBinding::tensor("kernel").permute(vec![1, 0, 2, 3]),
            );
            let source = Arc::new(GgufWeightSource::new(archive, &bindings, DType::F32)?);
            let vb = source.sharded_var_builder(Device::Cpu);
            for (name, shape) in asked {
                let got = vb.get(shape, name)?;
                assert_eq!(got.dims(), shape, "{name}");
                let count = got.elem_count();
                assert_eq!(
                    got.flatten_all()?.to_vec1::<f32>()?,
                    values[..count],
                    "{name}"
                );
            }
            assert!(vb.get(&[2, 16][..], "row").is_err());
            assert!(vb.get(&[4, 3, 2][..], "kernel").is_err());
            let xs = Tensor::ones((1, 32), DType::F32, &Device::Cpu)?;
            let layer = source
                .load_linear("row_q8", &Device::Cpu, Shard::default())?
                .expect("bound");
            rows.push(layer.forward(&xs)?.to_vec2::<f32>()?);
        }
        assert_eq!((rows[0].len(), rows[0][0].len()), (1, 1));
        assert_eq!(rows[0], rows[1]);
        Ok(())
    }

    #[test]
    fn invalid_binding_shapes_are_rejected_at_construction() -> Result<()> {
        let (_file, source, _, _) = test_source()?;
        let bindings = GgufBindingMap::new().with_binding(
            "bad.weight",
            GgufTensorBinding::tensor("blk.0.weight").slice(0, OUT_DIM, 1),
        );
        assert!(GgufWeightSource::new(source.archive().clone(), &bindings, DType::F32).is_err());
        Ok(())
    }

    #[test]
    fn unsupported_dtypes_are_rejected_at_construction() -> Result<()> {
        let (_file, archive) = unsupported_dtype_archive()?;
        let bindings = GgufBindingMap::new().with_binding(
            "model.layers.0.linear.weight",
            GgufTensorBinding::tensor("unsupported.weight"),
        );
        let error = GgufWeightSource::new(archive, &bindings, DType::F32)
            .expect_err("IQ1_S_R4 must be rejected before model construction")
            .to_string();
        assert!(error.contains("unsupported.weight"));
        assert!(error.contains("IQ1_S_R4 (219)"));
        assert!(error.contains("Q2_K through Q8_K"));
        Ok(())
    }

    #[test]
    fn big_endian_archives_are_rejected_at_construction() -> Result<()> {
        let (file, archive) = big_endian_archive()?;
        let bindings = GgufBindingMap::new().with_binding(
            "model.layers.0.linear.weight",
            GgufTensorBinding::tensor("big.weight"),
        );
        let error = GgufWeightSource::new(archive, &bindings, DType::F32)
            .expect_err("big-endian GGUF must be rejected before model construction")
            .to_string();
        assert!(error.contains("big-endian"));
        assert!(error.contains(&file.path().display().to_string()));
        Ok(())
    }
}

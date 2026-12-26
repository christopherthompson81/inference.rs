//! Weights a GGUF stores folded with a signed block Hadamard rotation (`prism.hadamard.*`, Prism's Ternary-Bonsai 2 and
//! 2.5): each row `w` of a listed tensor is kept as `(w * signs) H`. Rotating the activations the same way gives the
//! products of the unfolded weight, and undoing the rotation on a row gives the row. The metadata's reading follows
//! llama.cpp's `load_hparams_hadamard` and ik_llama.cpp's `llm_load_hadamard` (see `third_party/README.md`).

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex, atomic::AtomicUsize},
};

use inference_tensor::{
    DType, Device, Result, Tensor, nn::Linear, quantized::gguf_file::Value, vulkan,
};

use super::archive::GgufArchive;
use crate::{
    IsqPlanParams, IsqRequest, IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard,
    QuantizedSerde, UnquantLinear,
};

const VERSION: &str = "prism.hadamard.version";
const TRANSFORM: &str = "normalized-sylvester-walsh-hadamard";
const AXIS: &str = "input-last-dimension";
// the widest block a GPU multiplies by its whole matrix: reading 4 MiB costs less than the ops around two small ones
const MAX_WHOLE_BLOCK: usize = 1024;
// the one projection whose input the converters reorder, from value heads grouped by key head to tiled
const VALUE_HEAD_WEIGHT: &str = ".ssm_out.";

/// The value heads of a gated delta net's output: `per_key` of them for each of `keys` key heads.
#[derive(Clone, Copy, Debug)]
pub(super) struct ValueHeads {
    pub(super) keys: usize,
    pub(super) per_key: usize,
}

/// What a file's metadata says about its folded tensors.
pub(super) struct HadamardFolds {
    block: usize,
    // by input width; `None` when the file declares no signs
    signs: Option<HashMap<usize, Vec<f32>>>,
    tensors: HashSet<String>,
    value_heads: Option<ValueHeads>,
    rotations: Mutex<Vec<Arc<HadamardRotation>>>,
}

fn key(name: &str) -> String {
    format!("prism.hadamard.{name}")
}

fn value<'a>(archive: &'a GgufArchive, name: &str) -> Result<&'a Value> {
    archive.metadata_value(&key(name)).ok_or_else(|| {
        inference_tensor::Error::msg(format!("GGUF metadata is missing `{}`", key(name)))
    })
}

fn expect(archive: &GgufArchive, name: &str, known: &str) -> Result<()> {
    let found = value(archive, name)?.to_string()?;
    if found != known {
        inference_tensor::bail!(
            "GGUF `{}` is `{found}`, only `{known}` is supported",
            key(name)
        );
    }
    Ok(())
}

fn names(archive: &GgufArchive, name: &str) -> Result<Vec<String>> {
    match archive.metadata_value(&key(name)) {
        Some(names) => names
            .to_vec()?
            .iter()
            .map(|name| name.to_string().cloned())
            .collect(),
        None => Ok(Vec::new()),
    }
}

fn integers(archive: &GgufArchive, name: &str) -> Result<Vec<i64>> {
    value(archive, name)?
        .to_vec()?
        .iter()
        .map(|value| match value {
            Value::U32(value) => Ok(i64::from(*value)),
            Value::I8(value) => Ok(i64::from(*value)),
            Value::I32(value) => Ok(i64::from(*value)),
            Value::I64(value) => Ok(*value),
            other => inference_tensor::bail!("GGUF `{}` holds {other:?}", key(name)),
        })
        .collect()
}

fn read_signs(archive: &GgufArchive, block: usize) -> Result<Option<HashMap<usize, Vec<f32>>>> {
    match value(archive, "sign_mode")?.to_string()?.as_str() {
        "identity" => return Ok(None),
        "explicit" => {}
        other => inference_tensor::bail!("GGUF `{}` is `{other}`", key("sign_mode")),
    }
    let values = integers(archive, "sign_values")?;
    if values.iter().any(|value| value.abs() != 1) {
        inference_tensor::bail!(
            "GGUF `{}` holds values other than 1 and -1",
            key("sign_values")
        );
    }
    let mut left = values.as_slice();
    let mut signs = HashMap::new();
    for width in integers(archive, "sign_widths")? {
        let run = usize::try_from(width)
            .ok()
            .filter(|&width| width > 0 && width.is_multiple_of(block))
            .and_then(|width| left.split_at_checked(width));
        let Some((run, rest)) = run else {
            inference_tensor::bail!(
                "GGUF `{}` has no run of {width} values in blocks of {block}",
                key("sign_values")
            );
        };
        left = rest;
        if signs
            .insert(run.len(), run.iter().map(|&value| value as f32).collect())
            .is_some()
        {
            inference_tensor::bail!("GGUF `{}` lists {width} twice", key("sign_widths"));
        }
    }
    if !left.is_empty() {
        inference_tensor::bail!("GGUF `{}` is longer than its widths", key("sign_values"));
    }
    Ok(Some(signs))
}

impl HadamardFolds {
    /// The folds a file declares; an error for a declaration this can't follow, since the weights would read as noise.
    pub(super) fn read(archive: &GgufArchive) -> Result<Option<Self>> {
        let Some(version) = archive.metadata_value(VERSION) else {
            return Ok(None);
        };
        let version = version.to_u32()?;
        if !matches!(version, 1 | 2) {
            inference_tensor::bail!("GGUF `{VERSION}` {version} is not supported");
        }
        expect(archive, "transform", TRANSFORM)?;
        expect(archive, "axis", AXIS)?;
        let block = value(archive, "block_size")?.to_u32()? as usize;
        if !block.is_power_of_two() {
            inference_tensor::bail!("GGUF `{}` {block} is not a power of 2", key("block_size"));
        }
        let signs = read_signs(archive, block)?;

        // a table folded for lookups and a matmul's folded weight are stored alike, so one list serves
        let mut tensors = HashSet::new();
        for name in names(archive, "weight_names")?
            .into_iter()
            .chain(names(archive, "inverse_weight_names")?)
        {
            let shape = archive.tensor_info(&name)?.shape();
            let width = shape.last().copied().unwrap_or(0);
            if shape.len() < 2 || width == 0 || !width.is_multiple_of(block) {
                inference_tensor::bail!(
                    "GGUF tensor `{name}` of {shape:?} is folded in blocks of {block}"
                );
            }
            if signs
                .as_ref()
                .is_some_and(|signs| !signs.contains_key(&width))
            {
                inference_tensor::bail!(
                    "GGUF `{}` has no {width} for `{name}`",
                    key("sign_widths")
                );
            }
            tensors.insert(name);
        }
        if tensors.is_empty() {
            inference_tensor::bail!("GGUF `{}` is empty", key("weight_names"));
        }

        let grouped = match archive.metadata_value(&key("gdn_v_grouped")) {
            Some(value) => value.to_bool()?,
            None => false,
        };
        Ok(Some(Self {
            block,
            signs,
            tensors,
            value_heads: if grouped { value_heads(archive)? } else { None },
            rotations: Mutex::new(Vec::new()),
        }))
    }

    pub(super) fn contains(&self, name: &str) -> bool {
        self.tensors.contains(name)
    }

    /// The rotation `name` is folded with, on `device`; `None` for a tensor stored as it is.
    pub(super) fn rotation(
        &self,
        name: &str,
        width: usize,
        device: &Device,
    ) -> Result<Option<Arc<HadamardRotation>>> {
        if !self.contains(name) {
            return Ok(None);
        }
        let value_heads = self
            .value_heads
            .filter(|_| name.contains(VALUE_HEAD_WEIGHT));
        let mut rotations = self.rotations.lock().expect("rotations lock poisoned");
        if let Some(known) = rotations.iter().find(|known| {
            known.width == width
                && known.value_heads.is_some() == value_heads.is_some()
                && known.device.same_device(device)
        }) {
            return Ok(Some(known.clone()));
        }
        let signs = match &self.signs {
            Some(signs) => Some(Tensor::from_slice(&signs[&width], width, device)?),
            None => None,
        };
        let rotation = Arc::new(HadamardRotation::new(
            self.block,
            width,
            signs,
            value_heads,
            device,
        )?);
        rotations.push(rotation.clone());
        Ok(Some(rotation))
    }
}

// one value head a key head has the two orders alike
fn value_heads(archive: &GgufArchive) -> Result<Option<ValueHeads>> {
    let architecture = archive
        .metadata_value("general.architecture")
        .and_then(|name| name.to_string().ok())
        .cloned()
        .unwrap_or_default();
    let count = |name: &str| match archive.metadata_value(&format!("{architecture}.ssm.{name}")) {
        Some(count) => count.to_u32().map(|count| count as usize),
        None => inference_tensor::bail!(
            "GGUF `{}` needs `{architecture}.ssm.{name}`",
            key("gdn_v_grouped")
        ),
    };
    let (values, keys) = (count("time_step_rank")?, count("group_count")?);
    if keys == 0 || values == 0 || !values.is_multiple_of(keys) {
        inference_tensor::bail!("{values} value heads do not group by {keys} key heads");
    }
    let per_key = values / keys;
    Ok((per_key > 1).then_some(ValueHeads { keys, per_key }))
}

#[derive(Debug)]
enum Transform {
    /// The CUDA or Vulkan kernel does the whole rotation in one pass.
    Fused,
    // H of `a * b` is the Kronecker product of H of `a` and H of `b`: two small matmuls a block in
    // place of one large, where the first is not of 1
    Products([Tensor; 2]),
}

/// The signed block Hadamard rotation of rows of one width.
#[derive(Debug)]
pub struct HadamardRotation {
    pub(super) width: usize,
    pub(super) block: usize,
    pub(super) signs: Option<Tensor>,
    host_signs: Option<Vec<f32>>,
    pub(super) value_heads: Option<ValueHeads>,
    transform: Transform,
    device: Device,
}

impl Transform {
    fn new(block: usize, device: &Device) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if device.is_cuda() && block <= super::hadamard_cuda::MAX_BLOCK {
            return Ok(Self::Fused);
        }
        if device.is_vulkan() && block <= vulkan::HADAMARD_MAX_BLOCK {
            return Ok(Self::Fused);
        }
        let outer = match device {
            Device::Cpu => 1 << (block.ilog2() / 2),
            _ if block > MAX_WHOLE_BLOCK => 1 << (block.ilog2() / 2),
            _ => 1,
        };
        Ok(Self::Products([
            hadamard_matrix(outer, device)?,
            hadamard_matrix(block / outer, device)?,
        ]))
    }
}

fn hadamard_matrix(size: usize, device: &Device) -> Result<Tensor> {
    let scale = 1.0 / (size as f32).sqrt();
    let values = (0..size * size)
        .map(|at| match ((at / size) & (at % size)).count_ones() % 2 {
            0 => scale,
            _ => -scale,
        })
        .collect::<Vec<_>>();
    Tensor::from_vec(values, (size, size), device)
}

// symmetric, so it is its own inverse
fn hadamard([outer, inner]: &[Tensor; 2], xs: &Tensor) -> Result<Tensor> {
    let (a, b) = (outer.dim(0)?, inner.dim(0)?);
    let blocks = xs.elem_count() / (a * b);
    let rows = xs.reshape((blocks * a, b))?.matmul(inner)?;
    if a == 1 {
        return rows.reshape(xs.dims());
    }
    rows.reshape((blocks, a, b))?
        .transpose(1, 2)?
        .contiguous()?
        .reshape((blocks * b, a))?
        .matmul(outer)?
        .reshape((blocks, b, a))?
        .transpose(1, 2)?
        .contiguous()?
        .reshape(xs.dims())
}

impl HadamardRotation {
    fn new(
        block: usize,
        width: usize,
        signs: Option<Tensor>,
        value_heads: Option<ValueHeads>,
        device: &Device,
    ) -> Result<Self> {
        if let Some(ValueHeads { keys, per_key }) = value_heads
            && !width.is_multiple_of(keys * per_key)
        {
            inference_tensor::bail!("{} value heads do not divide {width}", keys * per_key);
        }
        let host_signs = signs.as_ref().map(Tensor::to_vec1).transpose()?;
        Ok(Self {
            width,
            block,
            signs,
            host_signs,
            value_heads,
            transform: Transform::new(block, device)?,
            device: device.clone(),
        })
    }

    pub fn to_device(&self, device: &Device) -> Result<Self> {
        let signs = self.signs.as_ref();
        let signs = signs.map(|s| s.to_device(device)).transpose()?;
        Self::new(self.block, self.width, signs, self.value_heads, device)
    }

    fn reorder_heads(&self, xs: &Tensor, from: usize, to: usize) -> Result<Tensor> {
        let rows = xs.elem_count() / self.width;
        xs.reshape((rows, from, to, self.width / (from * to)))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape(xs.dims())
    }

    fn apply_signs(&self, xs: Tensor) -> Result<Tensor> {
        match &self.signs {
            Some(signs) => xs.broadcast_mul(signs),
            None => Ok(xs),
        }
    }

    fn fused(&self, xs: &Tensor, unfold: bool) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if xs.device().is_cuda() {
            return super::hadamard_cuda::transform(self, xs, unfold);
        }
        let op = vulkan::HadamardBlocks {
            block: self.block,
            heads: self
                .value_heads
                .map_or((1, 1), |heads| (heads.keys, heads.per_key)),
            unfold,
        };
        vulkan::hadamard_blocks(xs, self.signs.as_ref(), op)
    }

    /// Activations as a folded weight reads them, in their own dtype.
    pub fn rotate(&self, xs: &Tensor) -> Result<Tensor> {
        let factors = match &self.transform {
            Transform::Fused => return self.fused(xs, false),
            Transform::Products(factors) => factors,
        };
        let mut rotated = xs.to_dtype(DType::F32)?;
        if let Some(ValueHeads { keys, per_key }) = self.value_heads {
            rotated = self.reorder_heads(&rotated, per_key, keys)?;
        }
        hadamard(factors, &self.apply_signs(rotated)?)?.to_dtype(xs.dtype())
    }

    /// Whether [`Self::rotate_row`] does this rotation: value heads are regrouped in tensors only.
    pub fn rotates_rows(&self) -> bool {
        self.value_heads.is_none()
    }

    /// [`Self::rotate`] of one row in host memory, in place.
    pub fn rotate_row(&self, row: &mut [f32]) {
        debug_assert!(row.len() == self.width && self.rotates_rows());
        if let Some(signs) = &self.host_signs {
            row.iter_mut().zip(signs).for_each(|(x, sign)| *x *= sign);
        }
        let scale = 1.0 / (self.block as f32).sqrt();
        for block in row.chunks_exact_mut(self.block) {
            let mut half = 1;
            while half < self.block {
                for pair in block.chunks_exact_mut(2 * half) {
                    let (low, high) = pair.split_at_mut(half);
                    for (a, b) in low.iter_mut().zip(high) {
                        (*a, *b) = (*a + *b, *a - *b);
                    }
                }
                half *= 2;
            }
            block.iter_mut().for_each(|x| *x *= scale);
        }
    }

    /// A folded weight's rows as they were, in their own dtype.
    pub(super) fn unfold(&self, rows: &Tensor) -> Result<Tensor> {
        let factors = match &self.transform {
            Transform::Fused => return self.fused(rows, true),
            Transform::Products(factors) => factors,
        };
        let mut unfolded = self.apply_signs(hadamard(factors, &rows.to_dtype(DType::F32)?)?)?;
        if let Some(ValueHeads { keys, per_key }) = self.value_heads {
            unfolded = self.reorder_heads(&unfolded, keys, per_key)?;
        }
        unfolded.to_dtype(rows.dtype())
    }
}

/// A layer whose weight is stored folded: it rotates what the weight multiplies and unfolds the rows a lookup takes.
/// Every accessor to the blocks keeps its default, so the fused kernels, which would skip the rotation, leave it alone.
#[derive(Debug)]
pub(super) struct HadamardLayer {
    folded: Arc<dyn QuantMethod>,
    rotation: Arc<HadamardRotation>,
}

impl HadamardLayer {
    pub(super) fn new(folded: Arc<dyn QuantMethod>, rotation: Arc<HadamardRotation>) -> Self {
        Self { folded, rotation }
    }
}

impl QuantizedSerde for HadamardLayer {
    fn name(&self) -> &'static str {
        "gguf-hadamard"
    }
}

impl QuantMethod for HadamardLayer {
    fn new(_method: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized,
    {
        inference_tensor::bail!("a folded layer wraps an existing one")
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        self.rotation.unfold(&self.folded.dequantize_w()?)
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        self.folded.forward_raw(&self.rotation.rotate(a)?)
    }

    fn gather_forward_raw(&self, a: &Tensor, indices: &Tensor) -> Result<Tensor> {
        self.folded
            .gather_forward_raw(&self.rotation.rotate(a)?, indices)
    }

    fn embedding_forward_raw(&self, ids: &Tensor) -> Result<Tensor> {
        self.rotation
            .unfold(&self.folded.embedding_forward(ids, DType::F32)?)
    }

    fn folded(&self) -> Option<(Arc<dyn QuantMethod>, Arc<HadamardRotation>)> {
        Some((self.folded.clone(), self.rotation.clone()))
    }

    fn to_mapped_host(&self) -> Result<Option<Arc<dyn QuantMethod>>> {
        Ok(self
            .folded
            .to_mapped_host()?
            .map(|folded| Arc::new(Self::new(folded, self.rotation.clone())) as _))
    }

    fn quantized_act_type(&self) -> Option<DType> {
        self.folded.quantized_act_type()
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        self.folded.dtype_and_device()
    }

    fn has_bias(&self) -> bool {
        self.folded.has_bias()
    }

    fn weight_dims(&self) -> Option<Vec<usize>> {
        let stored = || Some(self.folded.get_qtensor()?.shape().dims().to_vec());
        self.folded.weight_dims().or_else(stored)
    }

    fn plan_isq(&self, request: &IsqRequest) -> Result<IsqPlanParams> {
        self.folded.plan_isq(request)
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        let folded = self.folded.add_delta_w(&self.rotation.rotate(delta)?)?;
        Ok(Arc::new(Self::new(folded, self.rotation.clone())))
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        n_quantized: &AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        if dtype.is_none() {
            let rotation = Arc::new(self.rotation.to_device(&device)?);
            let folded =
                self.folded
                    .clone()
                    .apply_isq(None, device, n_quantized, imatrix_weight, guard)?;
            return Ok(Arc::new(Self::new(folded, rotation)));
        }
        if self.has_bias() {
            inference_tensor::bail!("a folded layer with a bias cannot be requantized");
        }
        // a new quantization gains nothing from the fold, so it starts from the unfolded weight
        let unfolded = Linear::new(self.dequantize_w()?, None);
        Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
            unfolded,
        ))?)
        .apply_isq(dtype, device, n_quantized, imatrix_weight, guard)
    }
}

#[cfg(test)]
mod tests {
    use super::super::archive::tests::{TestTensor, write_test_gguf};
    use super::*;

    const FOLDED: &str = "blk.0.ssm_out.weight";
    const WIDTH: usize = 24;
    // three value heads of 4 columns for each of two key heads
    const HEADS: ValueHeads = ValueHeads {
        keys: 2,
        per_key: 3,
    };

    fn declared() -> Vec<(&'static str, Value)> {
        let text = |value: &str| Value::String(value.to_string());
        let signs = (0..WIDTH).map(|at| Value::I32(if at % 3 == 0 { -1 } else { 1 }));
        vec![
            ("general.architecture", text("qwen35")),
            (
                "qwen35.ssm.time_step_rank",
                Value::U32((HEADS.keys * HEADS.per_key) as u32),
            ),
            ("qwen35.ssm.group_count", Value::U32(HEADS.keys as u32)),
            ("prism.hadamard.version", Value::U32(1)),
            ("prism.hadamard.block_size", Value::U32(8)),
            ("prism.hadamard.transform", text(TRANSFORM)),
            ("prism.hadamard.axis", text(AXIS)),
            ("prism.hadamard.sign_mode", text("explicit")),
            (
                "prism.hadamard.sign_widths",
                Value::Array(vec![Value::I32(WIDTH as i32)]),
            ),
            ("prism.hadamard.sign_values", Value::Array(signs.collect())),
            (
                "prism.hadamard.weight_names",
                Value::Array(vec![text(FOLDED)]),
            ),
            ("prism.hadamard.gdn_v_grouped", Value::Bool(true)),
        ]
    }

    fn read(metadata: &[(&str, Value)]) -> Result<Option<HadamardFolds>> {
        let tensor = TestTensor {
            name: FOLDED,
            shape: vec![1, WIDTH as u64],
            dtype: 0,
            offset: None,
            data: vec![0; 4 * WIDTH],
        };
        let file = write_test_gguf(metadata, &[tensor], 32);
        HadamardFolds::read(&GgufArchive::open_file(file.path())?)
    }

    #[test]
    fn a_rotation_follows_its_definition_and_undoes_itself() -> Result<()> {
        let folds = read(&declared())?.expect("the file declares folds");
        let rotation = folds
            .rotation(FOLDED, WIDTH, &Device::Cpu)?
            .expect("the tensor is folded");
        let row = (0..WIDTH)
            .map(|at| (at * at % 7) as f32)
            .collect::<Vec<_>>();
        let rows = Tensor::from_slice(&row, (1, 1, WIDTH), &Device::Cpu)?;
        let rotated = rotation.rotate(&rows)?;

        let ValueHeads { keys, per_key } = HEADS;
        let size = WIDTH / (keys * per_key);
        let signed = std::array::from_fn::<_, WIDTH, _>(|at| {
            let (key, nth) = (at / size / per_key, at / size % per_key);
            let tiled = (nth * keys + key) * size + at % size;
            row[tiled] * if at % 3 == 0 { -1.0 } else { 1.0 }
        });
        for (at, value) in rotated.flatten_all()?.to_vec1::<f32>()?.iter().enumerate() {
            let (block, i) = (at / 8 * 8, at % 8);
            let expected = (0..8usize)
                .map(|j| signed[block + j] * (1.0 - 2.0 * ((i & j).count_ones() % 2) as f32))
                .sum::<f32>()
                / 8f32.sqrt();
            assert!((value - expected).abs() < 1e-5, "{at}: {value} {expected}");
        }
        for (value, expected) in rotation
            .unfold(&rotated)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .zip(&row)
        {
            assert!((value - expected).abs() < 1e-5, "{value} {expected}");
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    inference_tensor::gpu_cases!(cuda_cases, [the_fused_kernel_matches_the_products]);

    #[test]
    fn the_vulkan_kernel_matches_the_products() -> Result<()> {
        match Device::new_vulkan(0) {
            Ok(device) => assert_fused_matches_the_products(&device),
            Err(_) => Ok(()),
        }
    }

    #[cfg(feature = "cuda")]
    fn the_fused_kernel_matches_the_products() -> Result<()> {
        assert_fused_matches_the_products(&Device::new_cuda(0)?)
    }

    fn assert_fused_matches_the_products(gpu: &Device) -> Result<()> {
        const ROWS: usize = 3;
        const BLOCKS: usize = 3;
        const TOLERANCE: f32 = 2e-6;
        let cpu = Device::Cpu;
        // three value heads for each of four key heads
        let heads = ValueHeads {
            keys: 4,
            per_key: 3,
        };
        for block in [8, 16, 512, 1024, 4096] {
            let width = block * BLOCKS;
            let signs = (0..width)
                .map(|at| if at * at % 7 < 3 { -1f32 } else { 1.0 })
                .collect::<Vec<_>>();
            let signs = Tensor::from_vec(signs, width, &cpu)?;
            let xs = Tensor::randn(0f32, 1.0, (1, ROWS, width), &cpu)?;
            for (signs, heads) in [
                (None, None),
                (Some(signs.clone()), None),
                (None, Some(heads)),
                (Some(signs), Some(heads)),
            ] {
                let products = HadamardRotation::new(block, width, signs, heads, &cpu)?;
                let fused = products.to_device(gpu)?;
                assert!(matches!(fused.transform, Transform::Fused));
                for (dtype, epsilon) in [
                    (DType::F32, 0.0),
                    (DType::F16, half::f16::EPSILON.to_f32()),
                    (DType::BF16, half::bf16::EPSILON.to_f32()),
                ] {
                    let on_cpu = xs.to_dtype(dtype)?;
                    let on_gpu = on_cpu.to_device(gpu)?;
                    for (label, got, want) in [
                        ("rotate", fused.rotate(&on_gpu)?, products.rotate(&on_cpu)?),
                        ("unfold", fused.unfold(&on_gpu)?, products.unfold(&on_cpu)?),
                    ] {
                        assert_eq!((got.dtype(), got.dims()), (dtype, want.dims()));
                        let got = got.to_dtype(DType::F32)?.to_device(&cpu)?;
                        let want = want.to_dtype(DType::F32)?;
                        let largest = want.abs()?.max_all()?.to_scalar::<f32>()?;
                        let apart = (got - want)?.abs()?.max_all()?.to_scalar::<f32>()?;
                        assert!(
                            apart <= (TOLERANCE + epsilon) * largest,
                            "{label} {block} {dtype:?} {heads:?}: {apart} of {largest}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    // Ternary-Bonsai 2's layers: PTQ1_0 rows folded in blocks, read by lookups, decode steps and prompts
    #[cfg(feature = "metal")]
    #[test]
    fn a_folded_ternary_layer_on_metal_answers_as_its_unfolded_weight() -> Result<()> {
        use crate::{GgufRawMatMul, GgufType, RawGgufTensor};
        const ROWS: usize = 24;
        const TOLERANCE: f32 = 1e-4;
        let (cpu, metal) = (Device::Cpu, Device::new_metal(0)?);
        let ty = GgufType::Ptq1_0;
        let heads = ValueHeads {
            keys: 4,
            per_key: 3,
        };
        for (block, blocks, heads) in [(128, 3, None), (128, 3, Some(heads)), (2048, 1, None)] {
            let width = block * blocks;
            let bytes = (0..ROWS * width / ty.block_size())
                .flat_map(|at| {
                    let codes = (0..ty.type_size() - 2).map(move |i| (at * 41 + i * 67) as u8);
                    let scale = half::f16::from_f32(0.01 * (1 + at % 5) as f32);
                    codes.chain(scale.to_le_bytes())
                })
                .collect::<Vec<_>>();
            let signs = (0..width).map(|at| if at * at % 7 < 3 { -1f32 } else { 1.0 });
            let signs = Tensor::from_vec(signs.collect::<Vec<_>>(), width, &cpu)?;
            let rotation = HadamardRotation::new(block, width, Some(signs), heads, &cpu)?;
            let layer = |rotation: HadamardRotation, device: &Device| -> Result<HadamardLayer> {
                let weight = RawGgufTensor::new(ty, &[ROWS, width], bytes.clone(), device)?;
                let folded = Arc::new(GgufRawMatMul::new(weight, None));
                Ok(HadamardLayer::new(folded, Arc::new(rotation)))
            };
            let on_metal = layer(rotation.to_device(&metal)?, &metal)?;
            let plain = layer(rotation, &cpu)?.dequantize_w()?;
            let close = |got: Tensor, want: &Tensor, what: &str| -> Result<()> {
                let largest = want.abs()?.max_all()?.to_scalar::<f32>()?;
                let apart = (got.to_device(&cpu)? - want)?.abs()?.max_all()?;
                let apart = apart.to_scalar::<f32>()?;
                assert!(
                    apart <= TOLERANCE * largest,
                    "{what} {block} {heads:?}: {apart} of {largest}"
                );
                Ok(())
            };
            close(on_metal.dequantize_w()?, &plain, "weight")?;
            let ids = Tensor::arange(0u32, ROWS as u32, &metal)?;
            close(on_metal.embedding_forward_raw(&ids)?, &plain, "lookup")?;
            for batch in [1, 5, 33] {
                let xs = Tensor::randn(0f32, 1.0, (batch, width), &cpu)?;
                let got = on_metal.forward_raw(&xs.to_device(&metal)?)?;
                close(got, &xs.matmul(&plain.t()?)?, "product")?;
            }
        }
        Ok(())
    }

    #[test]
    fn declarations_it_cannot_follow_are_refused() {
        let text = |value: &str| Value::String(value.to_string());
        let ones = |count: usize| Value::Array(vec![Value::I32(1); count]);
        for (name, value) in [
            ("version", Value::U32(3)),
            ("block_size", Value::U32(12)),
            ("block_size", Value::U32(32)),
            ("transform", text("haar")),
            ("axis", text("output")),
            ("sign_mode", text("implicit")),
            ("sign_widths", Value::Array(vec![Value::I32(8)])),
            ("sign_values", ones(WIDTH - 1)),
            ("sign_values", ones(WIDTH + 1)),
            ("sign_values", Value::Array(vec![Value::I32(2); WIDTH])),
            (
                "weight_names",
                Value::Array(vec![text("blk.0.absent.weight")]),
            ),
            ("weight_names", Value::Array(Vec::new())),
        ] {
            let mut metadata = declared();
            let entry = metadata.iter_mut().find(|(known, _)| *known == key(name));
            entry.expect("the key is declared").1 = value.clone();
            assert!(read(&metadata).is_err(), "{name} {value:?}");
        }
    }
}

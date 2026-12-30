use crate::{
    CpuStorage, D, DType, Device, Result, Shape, Storage, Tensor, backend::BackendStorage,
};
use k_quants::*;
use std::borrow::Cow;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod act32;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub mod avx;
mod dummy_cuda;
mod dummy_metal;
pub mod ggml_file;
pub mod gguf_file;
pub mod imatrix_file;
pub mod k_quants;
#[cfg(feature = "metal")]
pub mod metal;
pub mod q1_q2;
pub mod repack;
#[cfg(target_arch = "aarch64")]
mod repack_neon;
#[cfg(target_arch = "x86_64")]
pub(crate) mod repack_x86;
pub mod tq;
#[cfg(not(feature = "metal"))]
mod metal {
    pub use super::dummy_metal::*;
}
#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(not(feature = "cuda"))]
mod cuda {
    pub use super::dummy_cuda::*;
}

#[cfg(any(
    target_arch = "aarch64",
    all(target_arch = "arm", target_feature = "neon")
))]
pub mod neon;
pub mod utils;
use half::{bf16, f16};

pub use k_quants::{GgmlType, Quantizer};

/// One block of 32 activations as Q8: the scale `max |x| / 127` (returned) and each value times its inverse,
/// rounded half away from zero, as ggml's reference quantizer does.
pub fn quantize_block32(x: &[f32; 32], qs: &mut [i8; 32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::cpu::features::get().avx2 && crate::cpu::features::get().fma {
        // SAFETY: AVX2 and FMA were detected above
        return unsafe { avx::quantize_block32_avx2(x, qs) };
    }
    let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    for (q, v) in qs.iter_mut().zip(x) {
        *q = (v * id).round() as i8;
    }
    d
}

fn as_t_slice<T>(data: &[u8]) -> &[T] {
    let size = std::mem::size_of::<T>();
    assert_eq!(
        data.len() % size,
        0,
        "Data length must be a multiple of T's size"
    );
    let ptr = data.as_ptr();
    assert_eq!(
        (ptr as usize) % std::mem::align_of::<T>(),
        0,
        "Data pointer must be aligned to T's alignment"
    );
    unsafe { std::slice::from_raw_parts(ptr as *const T, data.len() / size) }
}

// Blocks one quantization task takes: a few hundred thousand values, enough to outweigh scheduling it
const QUANTIZE_BLOCKS_PER_TASK: usize = 1024;
// values decoded by one parallel task: small weights stay on one thread
const DEQUANTIZE_VALUES_PER_TASK: usize = 1 << 16;
const QUANTIZE_TASKS_PER_THREAD: usize = 4;

// whole rows per quantize task: QUANTIZE_BLOCKS_PER_TASK blocks, fewer when a call is too small to fill every thread
// (GPTQ encodes one block column at a time)
fn rows_per_task(rows: usize, block: usize, n_per_row: usize) -> usize {
    (QUANTIZE_BLOCKS_PER_TASK * block / n_per_row)
        .min(rows.div_ceil(rayon::current_num_threads() * QUANTIZE_TASKS_PER_THREAD))
        .max(1)
}
pub struct QTensor {
    storage: QStorage,
    shape: Shape,
    #[allow(dead_code)]
    repacked_qs: repack::PackedCache,
}

impl Device {
    fn qzeros(&self, elem_count: usize, dtype: GgmlDType) -> Result<QStorage> {
        match self {
            Device::Cpu => {
                let storage = dtype.cpu_zeros(elem_count);
                Ok(QStorage::Cpu(storage))
            }
            Device::Vulkan(device) => Ok(QStorage::Vulkan(QVulkanStorage::new(
                dtype.cpu_zeros(elem_count),
                device,
            ))),
            Device::Metal(metal) => {
                let storage = metal::QMetalStorage::zeros(metal, elem_count, dtype)?;
                Ok(QStorage::Metal(storage))
            }
            Device::Cuda(cuda) => {
                let storage = cuda::QCudaStorage::zeros(cuda, elem_count, dtype)?;
                Ok(QStorage::Cuda(storage))
            }
        }
    }
}

pub enum QStorage {
    Cpu(Box<dyn QuantizedType>),
    Metal(metal::QMetalStorage),
    Cuda(cuda::QCudaStorage),
    Vulkan(QVulkanStorage),
}

/// A Vulkan device's quantized weight. A type Vulkan's kernels take keeps its blocks only in memory the driver allocated
/// (mapped, so the CPU's kernels read the same pages); any other keeps them in host memory, copied there on first GPU
/// use. Importing the host blocks instead would cost every later submit the import's page validation, ~0.8 us a MB of
/// everything imported.
pub struct QVulkanStorage {
    dtype: GgmlDType,
    byte_len: usize,
    blocks: std::sync::OnceLock<Box<dyn QuantizedType>>,
    device: crate::VulkanDevice,
    #[cfg(feature = "vulkan")]
    gpu: std::sync::OnceLock<std::sync::Arc<inference_vulkan::Buffer>>,
    // every row's index, which a dequantize on the device gathers
    #[cfg(feature = "vulkan")]
    rows: std::sync::OnceLock<Tensor>,
}

impl QVulkanStorage {
    pub(crate) fn new(blocks: Box<dyn QuantizedType>, device: &crate::VulkanDevice) -> Self {
        #[cfg(feature = "vulkan")]
        if let Some(storage) = Self::mapped(blocks.as_ref(), device) {
            return storage;
        }
        let dtype = blocks.dtype();
        let byte_len = blocks.storage_size_in_bytes();
        let cell = std::sync::OnceLock::new();
        let _ = cell.set(blocks);
        Self {
            dtype,
            byte_len,
            blocks: cell,
            device: device.clone(),
            #[cfg(feature = "vulkan")]
            gpu: std::sync::OnceLock::new(),
            #[cfg(feature = "vulkan")]
            rows: std::sync::OnceLock::new(),
        }
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn from_gpu(
        dtype: GgmlDType,
        byte_len: usize,
        buffer: std::sync::Arc<inference_vulkan::Buffer>,
        device: &crate::VulkanDevice,
    ) -> Self {
        let gpu = std::sync::OnceLock::new();
        let _ = gpu.set(buffer);
        Self {
            dtype,
            byte_len,
            blocks: std::sync::OnceLock::new(),
            device: device.clone(),
            gpu,
            rows: std::sync::OnceLock::new(),
        }
    }

    // Returns the host blocks, lazily reading them back once from the GPU buffer when quantized on-device.
    fn host_blocks(&self) -> Result<&dyn QuantizedType> {
        if let Some(blocks) = self.blocks.get() {
            return Ok(blocks.as_ref());
        }
        #[cfg(feature = "vulkan")]
        if let Some(gpu) = self.gpu.get() {
            let mut raw = gpu.read().map_err(crate::vulkan_backend::vk_err)?;
            raw.truncate(self.byte_len);
            let elem_count = (self.byte_len / self.dtype.type_size()) * self.dtype.block_size();
            let qt =
                ggml_file::qtensor_from_ggml(self.dtype, &raw, vec![elem_count], &Device::Cpu)?;
            let QStorage::Cpu(cpu) = qt.storage else {
                unreachable!("CPU qtensor_from_ggml produces QStorage::Cpu")
            };
            return Ok(self.blocks.get_or_init(|| cpu).as_ref());
        }
        crate::bail!("QVulkanStorage has neither host nor GPU blocks")
    }

    fn host_blocks_mut(&mut self) -> Result<&mut Box<dyn QuantizedType>> {
        if self.blocks.get().is_none() {
            let _ = self.host_blocks()?;
        }
        Ok(self.blocks.get_mut().expect("host blocks initialized"))
    }

    // loaded blocks: on a discrete GPU they reach its memory now, so what is sized after the load (the KV cache)
    // sees them
    fn loaded(blocks: Box<dyn QuantizedType>, device: &crate::VulkanDevice) -> Self {
        let storage = Self::new(blocks, device);
        storage.filled();
        storage
    }

    // its blocks now hold their values (loaded, or quantized at load): a discrete GPU's copy is made now; a refused
    // copy is retried, and reported, on first use
    fn filled(&self) {
        #[cfg(feature = "vulkan")]
        if !self.device.context().is_unified() && vulkan_block_type(self.dtype).is_some() {
            let _ = self.gpu_copy();
        }
    }

    // a GPU-run type's blocks moved into one driver buffer that both sides read, or `None` (the type stays on the host,
    // the device has its own memory, or the driver refused the allocation and the lazy copy will report it)
    #[cfg(feature = "vulkan")]
    fn mapped(blocks: &dyn QuantizedType, device: &crate::VulkanDevice) -> Option<Self> {
        let bytes = blocks.data();
        let gpu_run = matches!(blocks.dtype(), GgmlDType::Q8_0 | GgmlDType::Q5_0);
        if !gpu_run || bytes.is_empty() || !device.context().is_unified() {
            return None;
        }
        let buffer = device.weight_copy(&bytes).ok()?;
        Self::over(blocks.dtype(), buffer, device)
    }

    // storage whose blocks are `buffer`'s mapping, which the GPU reads too; `None` for a type the kernels do not take
    #[cfg(feature = "vulkan")]
    fn over(
        dtype: GgmlDType,
        buffer: std::sync::Arc<inference_vulkan::Buffer>,
        device: &crate::VulkanDevice,
    ) -> Option<Self> {
        fn mapped<T: k_quants::GgmlType + Send + Sync + 'static>(
            buffer: &std::sync::Arc<inference_vulkan::Buffer>,
        ) -> Option<Box<dyn QuantizedType>> {
            Some(Box::new(MappedBlocks::<T>::new(buffer.clone())?))
        }
        let blocks = match dtype {
            GgmlDType::Q8_0 => mapped::<BlockQ8_0>(&buffer),
            GgmlDType::Q5_0 => mapped::<BlockQ5_0>(&buffer),
            GgmlDType::Q4_0 => mapped::<BlockQ4_0>(&buffer),
            GgmlDType::Q4_1 => mapped::<BlockQ4_1>(&buffer),
            GgmlDType::Q5_1 => mapped::<BlockQ5_1>(&buffer),
            GgmlDType::Q3K => mapped::<BlockQ3K>(&buffer),
            GgmlDType::Q4K => mapped::<BlockQ4K>(&buffer),
            GgmlDType::Q5K => mapped::<BlockQ5K>(&buffer),
            GgmlDType::Q6K => mapped::<BlockQ6K>(&buffer),
            _ => None,
        }?;
        let byte_len = blocks.storage_size_in_bytes();
        let cell = std::sync::OnceLock::new();
        let _ = cell.set(blocks);
        let gpu = std::sync::OnceLock::new();
        gpu.set(buffer).ok()?;
        Some(Self {
            dtype,
            byte_len,
            blocks: cell,
            device: device.clone(),
            gpu,
            rows: std::sync::OnceLock::new(),
        })
    }

    // the blocks moved to host memory a discrete GPU reads over the bus (a token table, of which a step reads a few
    // rows), held once for both sides; `None` on a unified device or for a type the kernels do not take
    #[cfg(feature = "vulkan")]
    fn to_mapped_host(&self) -> Result<Option<Self>> {
        // the kernels read Q8_1 blocks as uploaded (vulkan_upload), the host's as stored
        if self.device.context().is_unified()
            || vulkan_block_type(self.dtype).is_none()
            || self.dtype == GgmlDType::Q8_1
        {
            return Ok(None);
        }
        let blocks = self.host_blocks()?;
        // SAFETY: the pointer and size are the blocks' own
        let bytes =
            unsafe { std::slice::from_raw_parts(blocks.as_ptr(), blocks.storage_size_in_bytes()) };
        let buffer = self.device.host_weight_copy(bytes)?;
        Ok(Self::over(self.dtype, buffer, &self.device))
    }

    #[cfg(not(feature = "vulkan"))]
    fn to_mapped_host(&self) -> Result<Option<Self>> {
        Ok(None)
    }

    // the blocks in driver-allocated memory, copied on first use
    #[cfg(feature = "vulkan")]
    fn gpu_copy(&self) -> Result<std::sync::Arc<inference_vulkan::Buffer>> {
        if let Some(gpu) = self.gpu.get() {
            return Ok(gpu.clone());
        }
        let blocks = self.host_blocks()?;
        // SAFETY: the pointer and size are the blocks' own
        let bytes =
            unsafe { std::slice::from_raw_parts(blocks.as_ptr(), blocks.storage_size_in_bytes()) };
        let gpu = self.device.weight_copy(&vulkan_upload(self.dtype, bytes))?;
        Ok(self.gpu.get_or_init(|| gpu).clone())
    }

    // the rows of this `rows x hidden` weight at contiguous u32 Vulkan `ids`, gathered on the device
    #[cfg(feature = "vulkan")]
    fn embedding(
        &self,
        ids: &Tensor,
        rows: usize,
        hidden: usize,
    ) -> Result<Option<crate::VulkanStorage>> {
        let Some(ty) = vulkan_block_type(self.dtype) else {
            return Ok(None);
        };
        let (storage, layout) = ids.storage_and_layout();
        let crate::Storage::Vulkan(ids_storage) = &*storage else {
            return Ok(None);
        };
        let weights = self.gpu_copy()?;
        crate::vulkan_backend::quantized_embedding(
            (ids_storage.buffer(), layout.start_offset()),
            ids.elem_count(),
            &weights,
            ty,
            rows,
            hidden,
            &self.device,
        )
        .map(Some)
    }

    #[cfg(not(feature = "vulkan"))]
    fn embedding(&self, _: &Tensor, _: usize, _: usize) -> Result<Option<crate::VulkanStorage>> {
        Ok(None)
    }

    // the weight's floats, `rows x cols`, dequantized on the device: every row gathered as an embedding
    #[cfg(feature = "vulkan")]
    fn dequantize_on_device(
        &self,
        rows: usize,
        cols: usize,
    ) -> Result<Option<crate::VulkanStorage>> {
        if vulkan_block_type(self.dtype).is_none() {
            return Ok(None);
        }
        let ids = match self.rows.get() {
            Some(ids) => ids,
            None => {
                let device = crate::Device::Vulkan(self.device.clone());
                let ids = Tensor::arange(0u32, u32::try_from(rows)?, &device)?;
                self.rows.get_or_init(|| ids)
            }
        };
        self.embedding(ids, rows, cols)
    }

    // `xs` times this `shape` weight transposed, where a Vulkan kernel takes the type, dtype and row count
    #[cfg(feature = "vulkan")]
    fn mat_vec(
        &self,
        shape: &Shape,
        xs: &crate::VulkanStorage,
        l: &crate::Layout,
    ) -> Result<Option<(crate::VulkanStorage, Shape)>> {
        use crate::backend::BackendStorage;
        let Some(ty) = vulkan_block_type(self.dtype) else {
            return Ok(None);
        };
        let (n, k) = shape.dims2()?;
        let dims = l.shape().dims();
        if !matches!(xs.dtype(), DType::F32 | DType::BF16 | DType::F16)
            || !l.is_contiguous()
            || dims.last() != Some(&k)
        {
            return Ok(None);
        }
        let weights = self.gpu_copy()?;
        let out = crate::vulkan_backend::quantized_mat_vec(xs, l, &weights, ty, n, k)?;
        let mut out_dims = dims.to_vec();
        *out_dims.last_mut().expect("dims hold k") = n;
        Ok(Some((out, Shape::from(out_dims))))
    }
}

// a Q8_1 block's d and 32 values are Q8_0's; its sum of the values serves only activations
#[cfg(feature = "vulkan")]
const Q8_1_SUM_BYTES: std::ops::Range<usize> = 2..4;

// blocks as the Vulkan kernels read them: Q8_1's as Q8_0 (exact, the sums dropped), the rest as stored
#[cfg(feature = "vulkan")]
fn vulkan_upload(dtype: GgmlDType, bytes: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    if dtype != GgmlDType::Q8_1 {
        return bytes.into();
    }
    let blocks = bytes.as_chunks::<{ std::mem::size_of::<BlockQ8_1>() }>().0;
    let mut out = Vec::with_capacity(blocks.len() * std::mem::size_of::<BlockQ8_0>());
    for block in blocks {
        out.extend_from_slice(&block[..Q8_1_SUM_BYTES.start]);
        out.extend_from_slice(&block[Q8_1_SUM_BYTES.end..]);
    }
    out.into()
}

// the Vulkan kernels' name for a block type they take
#[cfg(feature = "vulkan")]
fn vulkan_block_type(dtype: GgmlDType) -> Option<inference_vulkan::BlockType> {
    use inference_vulkan::BlockType;
    Some(match dtype {
        // uploaded as Q8_0 blocks (vulkan_upload)
        GgmlDType::Q8_0 | GgmlDType::Q8_1 => BlockType::Q8_0,
        GgmlDType::Q5_0 => BlockType::Q5_0,
        GgmlDType::Q4_0 => BlockType::Q4_0,
        GgmlDType::Q4_1 => BlockType::Q4_1,
        GgmlDType::Q5_1 => BlockType::Q5_1,
        GgmlDType::Q3K => BlockType::Q3K,
        GgmlDType::Q2K => BlockType::Q2K,
        GgmlDType::Q8K => BlockType::Q8K,
        GgmlDType::Q4K => BlockType::Q4K,
        GgmlDType::Q5K => BlockType::Q5K,
        GgmlDType::Q6K => BlockType::Q6K,
        _ => return None,
    })
}

impl QStorage {
    pub fn from_data(data: Cow<'_, [u8]>, device: &Device, dtype: GgmlDType) -> Result<Self> {
        let data: &[u8] = &data;
        match device {
            Device::Cpu => Ok(Self::Cpu(dtype.from_data(Cow::Borrowed(data)))),
            Device::Vulkan(device) => Ok(Self::Vulkan(QVulkanStorage::loaded(
                dtype.from_data(Cow::Borrowed(data)),
                device,
            ))),
            Device::Metal(d) => match dtype {
                GgmlDType::F32 => metal::load_quantized(d, as_t_slice::<f32>(data)),
                GgmlDType::F16 => metal::load_quantized(d, as_t_slice::<f16>(data)),
                GgmlDType::Q4_0 => metal::load_quantized(d, as_t_slice::<BlockQ4_0>(data)),
                GgmlDType::Q4_1 => metal::load_quantized(d, as_t_slice::<BlockQ4_1>(data)),
                GgmlDType::Q5_0 => metal::load_quantized(d, as_t_slice::<BlockQ5_0>(data)),
                GgmlDType::Q5_1 => metal::load_quantized(d, as_t_slice::<BlockQ5_1>(data)),
                GgmlDType::Q8_0 => metal::load_quantized(d, as_t_slice::<BlockQ8_0>(data)),
                GgmlDType::Q8_1 => metal::load_quantized(d, as_t_slice::<BlockQ8_1>(data)),
                GgmlDType::Q2K => metal::load_quantized(d, as_t_slice::<BlockQ2K>(data)),
                GgmlDType::Q3K => metal::load_quantized(d, as_t_slice::<BlockQ3K>(data)),
                GgmlDType::Q4K => metal::load_quantized(d, as_t_slice::<BlockQ4K>(data)),
                GgmlDType::Q5K => metal::load_quantized(d, as_t_slice::<BlockQ5K>(data)),
                GgmlDType::Q6K => metal::load_quantized(d, as_t_slice::<BlockQ6K>(data)),
                GgmlDType::Q8K => metal::load_quantized(d, as_t_slice::<BlockQ8K>(data)),
                GgmlDType::BF16 => metal::load_quantized(d, as_t_slice::<bf16>(data)),
            },
            Device::Cuda(d) => match dtype {
                GgmlDType::F32 => cuda::load_quantized(d, as_t_slice::<f32>(data)),
                GgmlDType::F16 => cuda::load_quantized(d, as_t_slice::<f16>(data)),
                GgmlDType::Q4_0 => cuda::load_quantized(d, as_t_slice::<BlockQ4_0>(data)),
                GgmlDType::Q4_1 => cuda::load_quantized(d, as_t_slice::<BlockQ4_1>(data)),
                GgmlDType::Q5_0 => cuda::load_quantized(d, as_t_slice::<BlockQ5_0>(data)),
                GgmlDType::Q5_1 => cuda::load_quantized(d, as_t_slice::<BlockQ5_1>(data)),
                GgmlDType::Q8_0 => cuda::load_quantized(d, as_t_slice::<BlockQ8_0>(data)),
                GgmlDType::Q8_1 => cuda::load_quantized(d, as_t_slice::<BlockQ8_1>(data)),
                GgmlDType::Q2K => cuda::load_quantized(d, as_t_slice::<BlockQ2K>(data)),
                GgmlDType::Q3K => cuda::load_quantized(d, as_t_slice::<BlockQ3K>(data)),
                GgmlDType::Q4K => cuda::load_quantized(d, as_t_slice::<BlockQ4K>(data)),
                GgmlDType::Q5K => cuda::load_quantized(d, as_t_slice::<BlockQ5K>(data)),
                GgmlDType::Q6K => cuda::load_quantized(d, as_t_slice::<BlockQ6K>(data)),
                GgmlDType::Q8K => cuda::load_quantized(d, as_t_slice::<BlockQ8K>(data)),
                GgmlDType::BF16 => cuda::load_quantized(d, as_t_slice::<bf16>(data)),
            },
        }
    }

    fn block_size(&self) -> usize {
        match self {
            QStorage::Cpu(storage) => storage.block_size(),
            QStorage::Vulkan(storage) => storage.dtype.block_size(),
            QStorage::Metal(storage) => storage.dtype().block_size(),
            QStorage::Cuda(storage) => storage.dtype().block_size(),
        }
    }

    fn dtype(&self) -> GgmlDType {
        match self {
            QStorage::Cpu(storage) => storage.dtype(),
            QStorage::Vulkan(storage) => storage.dtype,
            QStorage::Metal(storage) => storage.dtype(),
            QStorage::Cuda(storage) => storage.dtype(),
        }
    }

    fn device(&self) -> Device {
        match self {
            QStorage::Cpu(_storage) => Device::Cpu,
            QStorage::Vulkan(storage) => Device::Vulkan(storage.device.clone()),
            QStorage::Metal(storage) => Device::Metal(storage.device().clone()),
            QStorage::Cuda(storage) => Device::Cuda(storage.device().clone()),
        }
    }

    fn size_in_bytes(&self) -> usize {
        match self {
            QStorage::Cpu(storage) => storage.storage_size_in_bytes(),
            QStorage::Vulkan(storage) => storage.byte_len,
            QStorage::Metal(storage) => storage.storage_size_in_bytes(),
            QStorage::Cuda(storage) => storage.storage_size_in_bytes(),
        }
    }

    fn quantize(&mut self, src: &Storage) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float(src.as_slice::<f32>()?);
            }
            (QStorage::Vulkan(storage), Storage::Vulkan(src)) => {
                storage
                    .host_blocks_mut()?
                    .from_float(src.to_cpu_storage()?.as_slice::<f32>()?);
                storage.filled();
            }
            (QStorage::Metal(storage), Storage::Metal(src)) => storage.quantize(src)?,
            (QStorage::Cuda(storage), Storage::Cuda(src)) => storage.quantize(src)?,
            _ => crate::bail!("Invalid quantize storage locations do not match"),
        }
        Ok(())
    }

    fn quantize_imatrix(
        &mut self,
        src: &Storage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float_imatrix(src.as_slice::<f32>()?, imatrix_weights, n_per_row);
            }
            (QStorage::Vulkan(storage), Storage::Vulkan(src)) => {
                let src = src.to_cpu_storage()?;
                storage.host_blocks_mut()?.from_float_imatrix(
                    src.as_slice::<f32>()?,
                    imatrix_weights,
                    n_per_row,
                );
                storage.filled();
            }
            (QStorage::Metal(storage), Storage::Metal(src)) => {
                storage.quantize_imatrix(src, imatrix_weights, n_per_row)?
            }
            (QStorage::Cuda(storage), Storage::Cuda(src)) => {
                storage.quantize_imatrix(src, imatrix_weights, n_per_row)?
            }
            _ => crate::bail!("Invalid quantize storage locations do not match"),
        }
        Ok(())
    }

    fn quantize_onto(&mut self, src: &Storage) -> Result<()> {
        match (self, src) {
            (QStorage::Cpu(storage), Storage::Cpu(src)) => {
                storage.from_float(src.as_slice::<f32>()?);
            }
            (QStorage::Metal(storage), Storage::Cpu(src)) => storage.quantize_onto(src)?,
            (QStorage::Vulkan(storage), Storage::Cpu(src)) => {
                storage
                    .host_blocks_mut()?
                    .from_float(src.as_slice::<f32>()?);
                storage.filled();
            }
            (QStorage::Cuda(storage), Storage::Cpu(src)) => storage.quantize_onto(src)?,
            _ => crate::bail!("Invalid quantize source storage locations: not on cpu"),
        }
        Ok(())
    }

    fn dequantize(&self, elem_count: usize) -> Result<Storage> {
        match self {
            QStorage::Cpu(storage) => Ok(Storage::Cpu(storage.dequantize(elem_count)?)),
            QStorage::Vulkan(storage) => Ok(Storage::Vulkan(
                crate::backend::BackendDevice::storage_from_cpu_storage_owned(
                    &storage.device,
                    storage.host_blocks()?.dequantize(elem_count)?,
                )?,
            )),
            QStorage::Metal(storage) => Ok(Storage::Metal(storage.dequantize(elem_count)?)),
            QStorage::Cuda(storage) => Ok(Storage::Cuda(storage.dequantize(elem_count)?)),
        }
    }

    fn data(&self) -> Result<Cow<'_, [u8]>> {
        match self {
            QStorage::Cpu(storage) => Ok(storage.data()),
            QStorage::Vulkan(storage) => Ok(storage.host_blocks()?.data()),
            QStorage::Cuda(storage) => Ok(Cow::from(storage.data()?)),
            QStorage::Metal(storage) => Ok(Cow::from(storage.data()?)),
        }
    }

    /// The blocks in host memory the CPU's kernels read: a CPU weight's, or a Vulkan one's.
    pub fn host_blocks(&self) -> Option<&dyn QuantizedType> {
        match self {
            QStorage::Cpu(blocks) => Some(blocks.as_ref()),
            QStorage::Vulkan(storage) => storage.host_blocks().ok(),
            QStorage::Metal(_) | QStorage::Cuda(_) => None,
        }
    }

    pub fn device_ptr(&self) -> Result<*const u8> {
        match self {
            QStorage::Cuda(storage) => storage.device_ptr(),
            QStorage::Metal(_) | QStorage::Cpu(_) | QStorage::Vulkan(_) => {
                crate::bail!("not implemented");
            }
        }
    }

    #[cfg(feature = "cuda")]
    pub fn device_ptr_with_guard<'a>(
        &'a self,
        stream: &'a crate::cuda_backend::cudarc::driver::CudaStream,
    ) -> Result<(
        *const u8,
        crate::cuda_backend::cudarc::driver::SyncOnDrop<'a>,
    )> {
        match self {
            QStorage::Cuda(storage) => storage.device_ptr_with_guard(stream),
            QStorage::Metal(_) | QStorage::Cpu(_) | QStorage::Vulkan(_) => {
                crate::bail!("not implemented");
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlDType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
}

/// Rows of `n_per_row` values quantized on the CPU to `dtype`'s raw blocks as `quantizer` does it, whole rows to a
/// thread; `imatrix` weighs a row's columns.
pub fn quantize_blocks(
    dtype: GgmlDType,
    xs: &[f32],
    imatrix: Option<&[f32]>,
    n_per_row: usize,
    quantizer: Quantizer,
) -> Result<Vec<u8>> {
    fn run<T: GgmlType>(
        xs: &[f32],
        imatrix: Option<&[f32]>,
        n_per_row: usize,
        quantizer: Quantizer,
    ) -> Vec<u8> {
        use rayon::prelude::*;
        let mut ys = vec![T::zeros(); xs.len() / T::BLCK_SIZE];
        let rows = rows_per_task(xs.len() / n_per_row, T::BLCK_SIZE, n_per_row);
        xs.par_chunks(rows * n_per_row)
            .zip(ys.par_chunks_mut(rows * n_per_row / T::BLCK_SIZE))
            .for_each(|(xs, ys)| {
                T::quantize_with(xs, ys, imatrix.map(|w| (w, n_per_row)), quantizer)
            });
        let bytes = std::mem::size_of_val(ys.as_slice());
        // the blocks are plain bytes (repr(C), no padding), as the GGUF layout is
        unsafe { std::slice::from_raw_parts(ys.as_ptr() as *const u8, bytes) }.to_vec()
    }
    if !n_per_row.is_multiple_of(dtype.block_size()) || !xs.len().is_multiple_of(n_per_row) {
        crate::bail!(
            "{} values in rows of {n_per_row} for {dtype:?} blocks",
            xs.len()
        )
    }
    Ok(match dtype {
        GgmlDType::Q4_0 => run::<BlockQ4_0>(xs, imatrix, n_per_row, quantizer),
        GgmlDType::Q4_1 => run::<BlockQ4_1>(xs, imatrix, n_per_row, quantizer),
        GgmlDType::Q5_0 => run::<BlockQ5_0>(xs, imatrix, n_per_row, quantizer),
        GgmlDType::Q5_1 => run::<BlockQ5_1>(xs, imatrix, n_per_row, quantizer),
        GgmlDType::Q8_0 => run::<BlockQ8_0>(xs, None, n_per_row, quantizer),
        GgmlDType::Q2K => run::<BlockQ2K>(xs, imatrix, n_per_row, quantizer),
        GgmlDType::Q3K => run::<BlockQ3K>(xs, imatrix, n_per_row, quantizer),
        GgmlDType::Q4K => run::<BlockQ4K>(xs, imatrix, n_per_row, quantizer),
        GgmlDType::Q5K => run::<BlockQ5K>(xs, imatrix, n_per_row, quantizer),
        GgmlDType::Q6K => run::<BlockQ6K>(xs, imatrix, n_per_row, quantizer),
        _ => crate::bail!("quantize_blocks: no block quantizer for {dtype:?}"),
    })
}

/// The types a GGUF writer offers, by llama.cpp's lowercase names.
pub const WRITABLE_TYPES: [(&str, GgmlDType); 10] = [
    ("f32", GgmlDType::F32),
    ("f16", GgmlDType::F16),
    ("bf16", GgmlDType::BF16),
    ("q8_0", GgmlDType::Q8_0),
    ("q6_k", GgmlDType::Q6K),
    ("q5_k", GgmlDType::Q5K),
    ("q5_0", GgmlDType::Q5_0),
    ("q4_k", GgmlDType::Q4K),
    ("q4_0", GgmlDType::Q4_0),
    ("q3_k", GgmlDType::Q3K),
];

impl GgmlDType {
    /// One of [`WRITABLE_TYPES`] by its name.
    pub fn from_name(name: &str) -> Result<Self> {
        match WRITABLE_TYPES.iter().find(|(n, _)| *n == name) {
            Some((_, d)) => Ok(*d),
            None => crate::bail!(
                "`{name}` is not one of {:?}",
                WRITABLE_TYPES.map(|(n, _)| n)
            ),
        }
    }

    /// The type's name in [`WRITABLE_TYPES`], if it is one.
    pub fn name(self) -> Option<&'static str> {
        WRITABLE_TYPES
            .iter()
            .find(|(_, d)| *d == self)
            .map(|(n, _)| *n)
    }

    pub(crate) fn from_u32(u: u32) -> Result<Self> {
        let dtype = match u {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            // https://github.com/ggerganov/ggml/blob/29d87fc6676e7ed0cdfdec0804b06001d9c2bb44/include/ggml.h#L389
            30 => Self::BF16,
            _ => crate::bail!("unknown dtype for tensor {u}"),
        };
        Ok(dtype)
    }

    pub(crate) fn to_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            // https://github.com/ggerganov/ggml/blob/29d87fc6676e7ed0cdfdec0804b06001d9c2bb44/include/ggml.h#L389
            Self::BF16 => 30,
        }
    }

    /// The block dtype
    pub fn cpu_zeros(&self, elem_count: usize) -> Box<dyn QuantizedType> {
        match self {
            Self::F32 => Box::new(vec![f32::zeros(); elem_count]),
            Self::F16 => Box::new(vec![f16::zeros(); elem_count]),
            Self::Q4_0 => Box::new(vec![BlockQ4_0::zeros(); elem_count / BlockQ4_0::BLCK_SIZE]),
            Self::Q4_1 => Box::new(vec![BlockQ4_1::zeros(); elem_count / BlockQ4_1::BLCK_SIZE]),
            Self::Q5_0 => Box::new(vec![BlockQ5_0::zeros(); elem_count / BlockQ5_0::BLCK_SIZE]),
            Self::Q5_1 => Box::new(vec![BlockQ5_1::zeros(); elem_count / BlockQ5_1::BLCK_SIZE]),
            Self::Q8_0 => Box::new(vec![BlockQ8_0::zeros(); elem_count / BlockQ8_0::BLCK_SIZE]),
            Self::Q8_1 => Box::new(vec![BlockQ8_1::zeros(); elem_count / BlockQ8_1::BLCK_SIZE]),
            Self::Q2K => Box::new(vec![BlockQ2K::zeros(); elem_count / BlockQ2K::BLCK_SIZE]),
            Self::Q3K => Box::new(vec![BlockQ3K::zeros(); elem_count / BlockQ3K::BLCK_SIZE]),
            Self::Q4K => Box::new(vec![BlockQ4K::zeros(); elem_count / BlockQ4K::BLCK_SIZE]),
            Self::Q5K => Box::new(vec![BlockQ5K::zeros(); elem_count / BlockQ5K::BLCK_SIZE]),
            Self::Q6K => Box::new(vec![BlockQ6K::zeros(); elem_count / BlockQ6K::BLCK_SIZE]),
            Self::Q8K => Box::new(vec![BlockQ8K::zeros(); elem_count / BlockQ8K::BLCK_SIZE]),
            Self::BF16 => Box::new(vec![bf16::zeros(); elem_count]),
        }
    }

    pub fn from_data(&self, data: Cow<'_, [u8]>) -> Box<dyn QuantizedType> {
        let data: &[u8] = &data;
        match self {
            Self::F32 => Box::new(as_t_slice::<f32>(data).to_vec()),
            Self::F16 => Box::new(as_t_slice::<f16>(data).to_vec()),
            Self::Q4_0 => Box::new(as_t_slice::<BlockQ4_0>(data).to_vec()),
            Self::Q4_1 => Box::new(as_t_slice::<BlockQ4_1>(data).to_vec()),
            Self::Q5_0 => Box::new(as_t_slice::<BlockQ5_0>(data).to_vec()),
            Self::Q5_1 => Box::new(as_t_slice::<BlockQ5_1>(data).to_vec()),
            Self::Q8_0 => Box::new(as_t_slice::<BlockQ8_0>(data).to_vec()),
            Self::Q8_1 => Box::new(as_t_slice::<BlockQ8_1>(data).to_vec()),
            Self::Q2K => Box::new(as_t_slice::<BlockQ2K>(data).to_vec()),
            Self::Q3K => Box::new(as_t_slice::<BlockQ3K>(data).to_vec()),
            Self::Q4K => Box::new(as_t_slice::<BlockQ4K>(data).to_vec()),
            Self::Q5K => Box::new(as_t_slice::<BlockQ5K>(data).to_vec()),
            Self::Q6K => Box::new(as_t_slice::<BlockQ6K>(data).to_vec()),
            Self::Q8K => Box::new(as_t_slice::<BlockQ8K>(data).to_vec()),
            Self::BF16 => Box::new(as_t_slice::<bf16>(data).to_vec()),
        }
    }

    /// The type size for blocks in bytes.
    pub fn type_size(&self) -> usize {
        use k_quants::*;
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => std::mem::size_of::<BlockQ4_0>(),
            Self::Q4_1 => std::mem::size_of::<BlockQ4_1>(),
            Self::Q5_0 => std::mem::size_of::<BlockQ5_0>(),
            Self::Q5_1 => std::mem::size_of::<BlockQ5_1>(),
            // https://github.com/ggerganov/llama.cpp/blob/468ea24fb4633a0d681f7ac84089566c1c6190cb/ggml.c#L932
            Self::Q8_0 => std::mem::size_of::<BlockQ8_0>(),
            Self::Q8_1 => std::mem::size_of::<BlockQ8_1>(),
            Self::Q2K => std::mem::size_of::<BlockQ2K>(),
            Self::Q3K => std::mem::size_of::<BlockQ3K>(),
            Self::Q4K => std::mem::size_of::<BlockQ4K>(),
            Self::Q5K => std::mem::size_of::<BlockQ5K>(),
            Self::Q6K => std::mem::size_of::<BlockQ6K>(),
            Self::Q8K => std::mem::size_of::<BlockQ8K>(),
        }
    }

    /// The block size, i.e. the number of elements stored in each block.
    pub fn block_size(&self) -> usize {
        match self {
            Self::F32 => 1,
            Self::F16 | Self::BF16 => 1,
            Self::Q4_0 => k_quants::QK4_0,
            Self::Q4_1 => k_quants::QK4_1,
            Self::Q5_0 => k_quants::QK5_0,
            Self::Q5_1 => k_quants::QK5_1,
            Self::Q8_0 => k_quants::QK8_0,
            Self::Q8_1 => k_quants::QK8_1,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8K => k_quants::QK_K,
        }
    }
}

// A version of GgmlType without `vec_dot` so that it can be dyn boxed.
pub trait QuantizedType: Send + Sync {
    fn dtype(&self) -> GgmlDType;
    fn matmul_t(&self, mkn: (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()>;
    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()>;
    fn embedding(&self, ids: &[u32], rows: usize, hidden: usize) -> Result<CpuStorage>;
    fn dequantize(&self, elem_count: usize) -> Result<CpuStorage>;
    fn storage_size_in_bytes(&self) -> usize;
    fn as_ptr(&self) -> *const u8;
    fn block_size(&self) -> usize;
    #[allow(clippy::wrong_self_convention)]
    fn from_float(&mut self, xs: &[f32]);
    #[allow(clippy::wrong_self_convention)]
    fn from_float_imatrix(&mut self, xs: &[f32], imatrix_weights: &[f32], n_per_row: usize);
    fn size(&self) -> usize;
    // the blocks as bytes; a storage held in another layout rebuilds them
    fn data(&self) -> Cow<'_, [u8]> {
        let bytes =
            unsafe { std::slice::from_raw_parts(self.as_ptr(), self.storage_size_in_bytes()) };
        Cow::Borrowed(bytes)
    }
    // tiles a storage keeps in place of its blocks, which the tiled matmuls take as they are
    #[cfg(target_arch = "x86_64")]
    #[allow(private_interfaces)]
    fn x86_tiles(&self) -> Option<&repack_x86::PackedX86> {
        None
    }
}

// the QuantizedType methods over a type whose blocks are a slice: `self.$blocks()` and `self.$blocks_mut()` give it
macro_rules! blocks_quantized_type {
    ($ty:ty, $blocks:ident, $blocks_mut:ident) => {
impl<T: k_quants::GgmlType + Send + Sync> QuantizedType for $ty {
    fn matmul_t(&self, mkn: (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()> {
        k_quants::matmul(mkn, lhs, self.$blocks(), dst)
    }
    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()> {
        k_quants::matmul_f16(mkn, lhs, self.$blocks(), dst)
    }

    fn embedding(&self, ids: &[u32], rows: usize, hidden: usize) -> Result<CpuStorage> {
        if !hidden.is_multiple_of(T::BLCK_SIZE) {
            crate::bail!(
                "quantized embedding hidden size {hidden} is not divisible by block size {}",
                T::BLCK_SIZE
            )
        }
        let row_blocks = hidden / T::BLCK_SIZE;
        if self.$blocks().len() != rows * row_blocks {
            crate::bail!(
                "quantized tensor has {} blocks, expected {}",
                self.$blocks().len(),
                rows * row_blocks
            )
        }
        let mut out = vec![0f32; ids.len() * hidden];
        for (out_row, &row_id) in ids.iter().enumerate() {
            let row = row_id as usize;
            if row >= rows {
                crate::bail!("embedding id {row} is out of range for {rows} rows")
            }
            let src = &self.$blocks()[row * row_blocks..(row + 1) * row_blocks];
            let dst = &mut out[out_row * hidden..(out_row + 1) * hidden];
            T::to_float(src, dst);
        }
        Ok(CpuStorage::F32(out))
    }

    fn size(&self) -> usize {
        self.$blocks().len() * core::mem::size_of::<T>()
    }

    // blocks quantize independently, so runs of them go to separate threads
    fn from_float(&mut self, xs: &[f32]) {
        use rayon::prelude::*;
        xs.par_chunks(QUANTIZE_BLOCKS_PER_TASK * T::BLCK_SIZE)
            .zip(self.$blocks_mut().par_chunks_mut(QUANTIZE_BLOCKS_PER_TASK))
            .for_each(|(xs, ys)| T::from_float(xs, ys));
    }

    // the importance weights index a row, so tasks take whole rows
    fn from_float_imatrix(&mut self, xs: &[f32], imatrix_weights: &[f32], n_per_row: usize) {
        use rayon::prelude::*;
        let rows = rows_per_task(xs.len() / n_per_row, T::BLCK_SIZE, n_per_row);
        xs.par_chunks(rows * n_per_row)
            .zip(self.$blocks_mut().par_chunks_mut(rows * n_per_row / T::BLCK_SIZE))
            .for_each(|(xs, ys)| T::from_float_imatrix(xs, ys, imatrix_weights, n_per_row));
    }

    fn dtype(&self) -> GgmlDType {
        T::DTYPE
    }

    fn block_size(&self) -> usize {
        T::BLCK_SIZE
    }

    fn dequantize(&self, elem_count: usize) -> Result<CpuStorage> {
        use rayon::prelude::*;
        let mut ys = vec![0.0f32; elem_count];
        let blocks = (DEQUANTIZE_VALUES_PER_TASK / T::BLCK_SIZE).max(1);
        self.$blocks()
            .par_chunks(blocks)
            .zip(ys.par_chunks_mut(blocks * T::BLCK_SIZE))
            .for_each(|(xs, ys)| T::to_float(xs, ys));
        Ok(CpuStorage::F32(ys))
    }

    fn storage_size_in_bytes(&self) -> usize {
        self.$blocks().len() * std::mem::size_of::<T>()
    }

    fn as_ptr(&self) -> *const u8 {
        self.$blocks().as_ptr() as *const u8
    }
}
    };
}

blocks_quantized_type!(Vec<T>, as_slice, as_mut_slice);

/// A Vulkan weight's blocks held only in the driver's mapped buffer the GPU reads, so a unified-memory device keeps one
/// copy: the CPU's kernels and conversions read (and quantizing writes) the same pages.
#[cfg(feature = "vulkan")]
pub(crate) struct MappedBlocks<T> {
    // keeps the mapping alive
    _buffer: std::sync::Arc<inference_vulkan::Buffer>,
    ptr: std::ptr::NonNull<T>,
    len: usize,
}

// SAFETY: the blocks are plain old data in a mapping the buffer owns, which is Send and Sync
#[cfg(feature = "vulkan")]
unsafe impl<T: Send> Send for MappedBlocks<T> {}
#[cfg(feature = "vulkan")]
unsafe impl<T: Sync> Sync for MappedBlocks<T> {}

#[cfg(feature = "vulkan")]
impl<T: k_quants::GgmlType> MappedBlocks<T> {
    // `None` for a buffer the CPU does not map
    fn new(buffer: std::sync::Arc<inference_vulkan::Buffer>) -> Option<Self> {
        let ptr = buffer.mapped_ptr()?.cast();
        let len = buffer.len() / std::mem::size_of::<T>();
        Some(Self {
            _buffer: buffer,
            ptr,
            len,
        })
    }

    fn blocks(&self) -> &[T] {
        // SAFETY: the mapping holds `len` blocks of `T` (plain old data, byte aligned), lives with the buffer, and the GPU
        // only reads it
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    fn blocks_mut(&mut self) -> &mut [T] {
        // SAFETY: as above; `&mut self` is the weight's quantizing write, before any kernel reads the buffer
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

#[cfg(feature = "vulkan")]
blocks_quantized_type!(MappedBlocks<T>, blocks, blocks_mut);

impl std::fmt::Debug for QTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "QTensor[{:?}; {:?}]", self.shape, self.dtype())
    }
}

fn check_shape(shape: &Shape, block_size: usize) -> Result<()> {
    let dims = shape.dims();
    if dims.is_empty() {
        crate::bail!("scalar tensor cannot be quantized {shape:?}")
    }
    if !dims[dims.len() - 1].is_multiple_of(block_size) {
        crate::bail!(
            "quantized tensor must have their last dim divisible by block size {shape:?} {}",
            block_size
        )
    }
    Ok(())
}

impl QTensor {
    fn from_storage(storage: QStorage, shape: Shape) -> Self {
        #[cfg(target_arch = "x86_64")]
        let storage = repack_x86::tile_cpu_storage(storage, &shape);
        Self {
            storage,
            shape,
            repacked_qs: repack::PackedCache::new(),
        }
    }

    pub fn new<S: Into<Shape>>(storage: QStorage, shape: S) -> Result<Self> {
        let shape = shape.into();
        check_shape(&shape, storage.block_size())?;
        Ok(Self::from_storage(storage, shape))
    }

    pub fn quantize(src: &Tensor, dtype: GgmlDType) -> Result<Self> {
        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = dense_f32(src)?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            )
        }
        let mut storage = src.device().qzeros(elem_count, dtype)?;
        storage.quantize(&src.storage())?;
        Ok(Self::from_storage(storage, shape.clone()))
    }

    pub fn quantize_imatrix(
        src: &Tensor,
        imatrix_weights: &[f32],
        dtype: GgmlDType,
    ) -> Result<Self> {
        // (n_per_row/QK_K-1)*QK_K+(QK_K/32-1)*32+32=n_per_row
        // Size of imatrix == last dim of tensor
        let n_per_row = src.dim(D::Minus1)?;
        if imatrix_weights.len() != n_per_row {
            crate::bail!(
                "imatrix weights must have the same length {} as the last dim of src {}",
                imatrix_weights.len(),
                src.dim(D::Minus1)?
            );
        }

        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = dense_f32(src)?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            );
        }
        let mut storage = src.device().qzeros(elem_count, dtype)?;
        storage.quantize_imatrix(&src.storage(), imatrix_weights, n_per_row)?;
        Ok(Self::from_storage(storage, shape.clone()))
    }

    /// Quantize `src` (currently on the CPU) to a QTensor on `dev`
    pub fn quantize_onto(src: &Tensor, dtype: GgmlDType, dev: &Device) -> Result<Self> {
        if !src.device().is_cpu() {
            crate::bail!(
                "`quantize_onto` expects a `src` to be on the cpu, got {:?}.",
                src.device()
            )
        }
        let shape = src.shape();
        let block_size = dtype.block_size();
        check_shape(shape, block_size)?;
        let src = dense_f32(src)?;
        let elem_count = shape.elem_count();
        if !elem_count.is_multiple_of(block_size) {
            crate::bail!(
                "tensor size ({shape:?}) is not divisible by block size {}",
                block_size
            )
        }
        // storage is on the `dev`, src is on `cpu`
        let mut storage = dev.qzeros(elem_count, dtype)?;
        storage.quantize_onto(&src.storage())?;
        Ok(Self::from_storage(storage, shape.clone()))
    }

    pub fn dtype(&self) -> GgmlDType {
        self.storage.dtype()
    }

    pub fn device(&self) -> Device {
        self.storage.device()
    }

    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    pub fn dequantize(&self, device: &Device) -> Result<Tensor> {
        let none = crate::op::BackpropOp::none();
        // a Vulkan weight's blocks live on the host: a host dequantize skips the device's copy of the floats
        if let (QStorage::Vulkan(storage), Device::Cpu) = (&self.storage, device) {
            let floats = storage.host_blocks()?.dequantize(self.shape.elem_count())?;
            return Ok(crate::tensor::from_storage(
                Storage::Cpu(floats),
                self.shape.clone(),
                none,
                false,
            ));
        }
        // on the GPU, not the host's blocks decoded and their floats uploaded each call
        #[cfg(feature = "vulkan")]
        if let (QStorage::Vulkan(storage), Device::Vulkan(_)) = (&self.storage, device)
            && let Some(&cols) = self.shape.dims().last()
            && cols > 0
            && let Some(floats) =
                storage.dequantize_on_device(self.shape.elem_count() / cols, cols)?
        {
            return crate::tensor::from_storage(
                Storage::Vulkan(floats),
                self.shape.clone(),
                none,
                false,
            )
            .to_device(device);
        }
        let storage = self.storage.dequantize(self.shape.elem_count())?;
        crate::tensor::from_storage(storage, self.shape.clone(), none, false).to_device(device)
    }

    pub fn dequantize_f16(&self, device: &Device) -> Result<Tensor> {
        // In the CUDA case, we have a specialized kernel as this can be useful for volta
        // architectures. https://github.com/huggingface/candle/issues/2136
        match &self.storage {
            QStorage::Cuda(s) => {
                let s = s.dequantize_f16(self.shape.elem_count())?;
                let none = crate::op::BackpropOp::none();
                crate::tensor::from_storage(Storage::Cuda(s), self.shape.clone(), none, false)
                    .to_device(device)
            }
            _ => {
                let s = self.dequantize(device)?.to_dtype(crate::DType::F16)?;
                Ok(s)
            }
        }
    }

    /// The weight in host memory its CUDA device or discrete Vulkan GPU reads over the bus (pinned and mapped on CUDA);
    /// `None` elsewhere.
    pub fn to_mapped_host(&self) -> Result<Option<Self>> {
        match &self.storage {
            #[cfg(feature = "cuda")]
            QStorage::Cuda(storage) => Ok(Some(Self::new(
                QStorage::Cuda(storage.to_mapped_host()?),
                self.shape.clone(),
            )?)),
            QStorage::Vulkan(storage) => match storage.to_mapped_host()? {
                Some(storage) => Ok(Some(Self::new(
                    QStorage::Vulkan(storage),
                    self.shape.clone(),
                )?)),
                None => Ok(None),
            },
            _ => Ok(None),
        }
    }

    pub fn embedding(&self, ids: &Tensor) -> Result<Tensor> {
        let (rows, hidden) = self.shape.dims2()?;
        if !hidden.is_multiple_of(self.dtype().block_size()) {
            crate::bail!(
                "quantized embedding hidden size {hidden} is not divisible by block size {}",
                self.dtype().block_size()
            )
        }
        let mut out_shape = ids.dims().to_vec();
        out_shape.push(hidden);
        let device = self.device();
        let ids = ids
            .to_device(&device)?
            .to_dtype(DType::U32)?
            .flatten_all()?
            .contiguous()?;
        let storage = match &self.storage {
            QStorage::Cpu(storage) => {
                let ids = ids.to_vec1::<u32>()?;
                Storage::Cpu(storage.embedding(&ids, rows, hidden)?)
            }
            QStorage::Vulkan(storage) => match storage.embedding(&ids, rows, hidden)? {
                Some(gathered) => Storage::Vulkan(gathered),
                None => {
                    let ids = ids.to_vec1::<u32>()?;
                    Storage::Vulkan(
                        crate::backend::BackendDevice::storage_from_cpu_storage_owned(
                            &storage.device,
                            storage.host_blocks()?.embedding(&ids, rows, hidden)?,
                        )?,
                    )
                }
            },
            QStorage::Metal(storage) => match &*ids.storage() {
                Storage::Metal(ids_storage) => {
                    Storage::Metal(storage.embedding(rows, hidden, ids_storage, ids.layout())?)
                }
                _ => unreachable!("ids were moved to the QTensor device"),
            },
            QStorage::Cuda(storage) => match &*ids.storage() {
                Storage::Cuda(ids_storage) => {
                    Storage::Cuda(storage.embedding(rows, hidden, ids_storage, ids.layout())?)
                }
                _ => unreachable!("ids were moved to the QTensor device"),
            },
        };
        let none = crate::op::BackpropOp::none();
        Ok(crate::tensor::from_storage(storage, out_shape, none, false))
    }

    pub fn storage_size_in_bytes(&self) -> usize {
        self.storage.size_in_bytes()
    }

    /// The floats of matrix `index` of this `(experts, rows, cols)` stack in host memory, `(rows, cols)`.
    pub fn dequantize_expert(&self, index: usize) -> Result<Tensor> {
        let (experts, rows, cols) = self.shape.dims3()?;
        if index >= experts {
            crate::bail!("expert {index} is out of range for {experts} experts");
        }
        let data = self.data()?;
        let bytes = data.len() / experts;
        let storage = QStorage::from_data(
            Cow::Borrowed(&data[index * bytes..][..bytes]),
            &Device::Cpu,
            self.dtype(),
        )?;
        let floats = storage.dequantize(rows * cols)?;
        Ok(crate::tensor::from_storage(
            floats,
            (rows, cols),
            crate::op::BackpropOp::none(),
            false,
        ))
    }

    pub fn data(&self) -> Result<Cow<'_, [u8]>> {
        self.storage.data()
    }

    pub fn device_ptr(&self) -> Result<*const u8> {
        match &self.storage {
            QStorage::Cuda(storage) => storage.device_ptr(),
            QStorage::Metal(_) | QStorage::Cpu(_) | QStorage::Vulkan(_) => {
                crate::bail!("not implemented");
            }
        }
    }

    #[cfg(feature = "cuda")]
    pub fn device_ptr_with_guard<'a>(
        &'a self,
        stream: &'a crate::cuda_backend::cudarc::driver::CudaStream,
    ) -> Result<(
        *const u8,
        crate::cuda_backend::cudarc::driver::SyncOnDrop<'a>,
    )> {
        self.storage.device_ptr_with_guard(stream)
    }
}

/// Set to run the CPU's reference path ([`cpu_exact`]).
pub const CPU_EXACT_ENV: &str = "INFERENCE_CPU_EXACT";

#[derive(Clone, Debug)]
pub enum QMatMul {
    QTensor(std::sync::Arc<QTensor>),
    Tensor(Tensor),
    TensorF16(Tensor),
}

thread_local! {
    static DEQUANTIZE_ALL: bool = {
        match std::env::var("CANDLE_DEQUANTIZE_ALL") {
            Ok(s) => {
                !s.is_empty() && s != "0"
            },
            Err(_) => false,
        }
    }
}

thread_local! {
    static DEQUANTIZE_ALL_F16: bool = {
        match std::env::var("CANDLE_DEQUANTIZE_ALL_F16") {
            Ok(s) => {
                !s.is_empty() && s != "0"
            },
            Err(_) => false,
        }
    }
}

impl QMatMul {
    pub fn from_arc(qtensor: std::sync::Arc<QTensor>) -> Result<Self> {
        let dequantize = match qtensor.dtype() {
            GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16 => true,
            _ => DEQUANTIZE_ALL.with(|b| *b),
        };
        let t = if dequantize {
            let tensor = qtensor.dequantize(&qtensor.device())?;
            Self::Tensor(tensor)
        } else if DEQUANTIZE_ALL_F16.with(|b| *b) {
            let tensor = qtensor.dequantize_f16(&qtensor.device())?;
            Self::TensorF16(tensor)
        } else {
            Self::QTensor(qtensor)
        };
        Ok(t)
    }

    pub fn from_qtensor(qtensor: QTensor) -> Result<Self> {
        Self::from_arc(std::sync::Arc::new(qtensor))
    }

    pub fn dequantize_f16(&self) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => t.dequantize_f16(&t.device()),
            Self::Tensor(t) => t.to_dtype(DType::F16),
            Self::TensorF16(t) => Ok(t.clone()),
        }
    }

    pub fn embedding(&self, ids: &Tensor) -> Result<Tensor> {
        match self {
            Self::QTensor(t) => t.embedding(ids),
            Self::Tensor(w) | Self::TensorF16(w) => {
                let mut final_dims = ids.dims().to_vec();
                final_dims.push(w.dim(D::Minus1)?);
                let ids = ids.to_device(w.device())?.flatten_all()?;
                w.index_select(&ids, 0)?.reshape(final_dims)
            }
        }
    }
}

impl QTensor {
    /// Fused m==1 matmul over same-dtype tensors sharing one lhs (e.g. qkv or gate+up in
    /// decode): one lhs quantization and one parallel region. None when unsupported.
    pub fn gemv_fused_shared_lhs(ts: &[&Self], lhs: &Tensor) -> Result<Option<Vec<Tensor>>> {
        if cpu_exact() {
            return Ok(None);
        }
        #[cfg(target_arch = "aarch64")]
        {
            if ts.is_empty() || !lhs.device().is_cpu() || lhs.dtype() != crate::DType::F32 {
                return Ok(None);
            }
            if !lhs.is_contiguous() {
                return Ok(None);
            }
            let dims = lhs.dims();
            let Some((&k, batch)) = dims.split_last() else {
                return Ok(None);
            };
            if batch.iter().product::<usize>() != 1 {
                return Ok(None);
            }
            let mut ns = Vec::with_capacity(ts.len());
            let mut parts: Vec<(&dyn QuantizedType, &repack::PackedCache)> =
                Vec::with_capacity(ts.len());
            for t in ts {
                let (n, tk) = t.shape.dims2()?;
                if tk != k {
                    return Ok(None);
                }
                let QStorage::Cpu(s) = &t.storage else {
                    return Ok(None);
                };
                ns.push(n);
                parts.push((s.as_ref(), &t.repacked_qs));
            }
            let storage = lhs.storage();
            let crate::Storage::Cpu(cpu) = &*storage else {
                return Ok(None);
            };
            let slice = cpu.as_slice::<f32>()?;
            let offset = lhs.layout().start_offset();
            let slice = &slice[offset..offset + k];
            let mut dsts: Vec<Vec<f32>> = ns.iter().map(|&n| vec![0f32; n]).collect();
            if !repack::try_gemv_fused(k, slice, &parts, &mut dsts)? {
                return Ok(None);
            }
            drop(storage);
            let outs = dsts
                .into_iter()
                .zip(&ns)
                .map(|(d, &n)| {
                    let mut shape = dims.to_vec();
                    *shape.last_mut().unwrap() = n;
                    Tensor::from_vec(d, shape, &crate::Device::Cpu)
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(Some(outs))
        }
        #[cfg(target_arch = "x86_64")]
        {
            // the fused kernel is 512-bit only; downlevel tiers fall through to
            // per-matmul calls which dispatch to the 256-bit kernels
            if repack_x86::level() != Some(repack_x86::X86Level::Avx512Vnni) {
                return Ok(None);
            }
            if ts.is_empty() || !lhs.device().is_cpu() || lhs.dtype() != crate::DType::F32 {
                return Ok(None);
            }
            if !lhs.is_contiguous() {
                return Ok(None);
            }
            let dims = lhs.dims();
            let Some((&k, batch)) = dims.split_last() else {
                return Ok(None);
            };
            let m: usize = batch.iter().product();
            if m == 0 {
                return Ok(None);
            }
            let dtype = ts[0].dtype();
            let mut shapes = Vec::with_capacity(ts.len());
            for t in ts {
                let Ok((n, tk)) = t.shape.dims2() else {
                    return Ok(None);
                };
                if tk != k
                    || t.dtype() != dtype
                    || !matches!(&t.storage, QStorage::Cpu(_))
                    || !repack_x86::select(dtype, m, n, k)
                {
                    return Ok(None);
                }
                shapes.push(n);
            }
            let guard = lhs.storage();
            let crate::Storage::Cpu(cpu) = &*guard else {
                return Ok(None);
            };
            let slice = cpu.as_slice::<f32>()?;
            let offset = lhs.layout().start_offset();
            let lhs_data = &slice[offset..offset + m * k];
            let lhs_q = act32::quantize_lhs(lhs_data, m, k);
            let packs: Vec<&repack_x86::PackedX86> = ts
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    let n = shapes[i];
                    let storage = t.storage_ref();
                    storage.x86_tiles().unwrap_or_else(|| {
                        t.repacked_qs
                            .x86_get_or_init(|| repack_x86::pack(dtype, storage, n, k))
                    })
                })
                .collect();
            let parts: Vec<(&repack_x86::PackedX86, usize)> = packs
                .iter()
                .zip(shapes.iter())
                .map(|(p, &n)| (*p, n))
                .collect();
            let mut dsts: Vec<Vec<f32>> = shapes.iter().map(|&n| vec![0f32; m * n]).collect();
            repack_x86::gemv_fused(&parts, &lhs_q, m, k, &mut dsts);
            drop(guard);
            let mut out = Vec::with_capacity(ts.len());
            let mut out_dims = dims.to_vec();
            for (dst, &n) in dsts.into_iter().zip(shapes.iter()) {
                *out_dims.last_mut().unwrap() = n;
                out.push(Tensor::from_vec(
                    dst,
                    out_dims.clone(),
                    &crate::Device::Cpu,
                )?);
            }
            Ok(Some(out))
        }

        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            let _ = (ts, lhs);
            Ok(None)
        }
    }
}

impl QTensor {
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn storage_ref(&self) -> &dyn QuantizedType {
        self.storage.host_blocks().expect("cpu-only path")
    }

    /// Indexed (MoE) matmul over stacked expert weights [n_experts, n_out, k]: each
    /// (token, expert-id) pair gemvs against its expert's rows via the repacked cache.
    /// Returns None when the layout, dtype, or device is unsupported.
    pub fn indexed_gemv(&self, x: &Tensor, ids: &Tensor) -> Result<Option<Tensor>> {
        if cpu_exact() {
            return Ok(None);
        }
        #[cfg(target_arch = "aarch64")]
        {
            if !x.device().is_cpu()
                || !matches!(x.dtype(), crate::DType::F32 | crate::DType::BF16)
                || !x.is_contiguous()
            {
                return Ok(None);
            }
            let Ok((n_experts, n_out, k)) = self.shape.dims3() else {
                return Ok(None);
            };
            let Ok((batch, x_t, xk)) = x.dims3() else {
                return Ok(None);
            };
            let Ok((ids_b, topk)) = ids.dims2() else {
                return Ok(None);
            };
            if xk != k || ids_b != batch || (x_t != 1 && x_t != topk) {
                return Ok(None);
            }
            let QStorage::Cpu(storage) = &self.storage else {
                return Ok(None);
            };
            let ids_v: Vec<u32> = ids
                .to_dtype(crate::DType::U32)?
                .flatten_all()?
                .to_vec1::<u32>()?;
            if ids_v.iter().any(|&e| e as usize >= n_experts) {
                crate::bail!("expert index out of range");
            }
            let guard = x.storage();
            let crate::Storage::Cpu(cpu) = &*guard else {
                return Ok(None);
            };
            let offset = x.layout().start_offset();
            let n_rows = batch * x_t;
            let widened;
            let lhs: &[f32] = if x.dtype() == crate::DType::BF16 {
                let bslice = cpu.as_slice::<half::bf16>()?;
                widened = widen_bf16(&bslice[offset..offset + n_rows * k]);
                &widened
            } else {
                let slice = cpu.as_slice::<f32>()?;
                &slice[offset..offset + n_rows * k]
            };
            let mut dst = vec![0f32; batch * topk * n_out];
            let ok = repack::try_indexed_gemv(
                storage.as_ref(),
                &self.repacked_qs,
                n_experts,
                n_out,
                k,
                lhs,
                n_rows,
                &ids_v,
                topk,
                &mut dst,
            )?;
            drop(guard);
            if !ok {
                return Ok(None);
            }
            let out = Tensor::from_vec(dst, (batch, topk, n_out), &crate::Device::Cpu)?;
            if x.dtype() == crate::DType::BF16 {
                Ok(Some(out.to_dtype(crate::DType::BF16)?))
            } else {
                Ok(Some(out))
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = (x, ids);
            Ok(None)
        }
    }
}

fn widen_bf16(src: &[half::bf16]) -> Vec<f32> {
    let mut out: Vec<f32> = Vec::with_capacity(src.len());
    let out_ptr = out.as_mut_ptr() as usize;
    let n_units = src.len().div_ceil(WIDEN_CHUNK);
    crate::utils::barrier_pool().execute_chunked(n_units, |range| {
        let out_ptr = out_ptr as *mut f32;
        for unit in range {
            let lo = unit * WIDEN_CHUNK;
            let hi = src.len().min(lo + WIDEN_CHUNK);
            for (i, v) in src[lo..hi].iter().enumerate() {
                unsafe { *out_ptr.add(lo + i) = v.to_f32() };
            }
        }
    });
    // SAFETY: every element written by exactly one unit.
    unsafe { out.set_len(src.len()) };
    out
}

fn narrow_bf16(src: &[f32]) -> Vec<half::bf16> {
    let mut out: Vec<half::bf16> = Vec::with_capacity(src.len());
    let out_ptr = out.as_mut_ptr() as usize;
    let n_units = src.len().div_ceil(WIDEN_CHUNK);
    crate::utils::barrier_pool().execute_chunked(n_units, |range| {
        let out_ptr = out_ptr as *mut half::bf16;
        for unit in range {
            let lo = unit * WIDEN_CHUNK;
            let hi = src.len().min(lo + WIDEN_CHUNK);
            for (i, v) in src[lo..hi].iter().enumerate() {
                unsafe { *out_ptr.add(lo + i) = half::bf16::from_f32(*v) };
            }
        }
    });
    // SAFETY: every element written by exactly one unit.
    unsafe { out.set_len(src.len()) };
    out
}

const WIDEN_CHUNK: usize = 32 * 1024;

impl QTensor {
    /// `y[slot] = W[ids[slot]] x[slot / x_div]` for this `(experts, rows, cols)` stack on Vulkan, with `x` f32 or bf16
    /// rows of `cols` and `ids` u32 `(tokens, k)`, a slot a route: `(slots, rows)` f32, or `None` where the Vulkan
    /// kernels do not take its type.
    pub fn vulkan_expert_mat_vec(
        &self,
        x: &Tensor,
        ids: &Tensor,
        x_div: usize,
    ) -> Result<Option<Tensor>> {
        #[cfg(feature = "vulkan")]
        if let QStorage::Vulkan(weight) = &self.storage
            && let Some(ty) = vulkan_block_type(weight.dtype)
        {
            let dims = self.shape.dims3()?;
            let weights = weight.gpu_copy()?;
            let routes = crate::vulkan_backend::ExpertRoutes {
                ids,
                x_div,
                skips: false,
                into: None,
                host: None,
            };
            return crate::vulkan_backend::expert_mat_vec(&weights, ty, dims, x, routes).map(Some);
        }
        let _ = (x, ids, x_div);
        Ok(None)
    }

    /// The blocks where they are on Metal, held as `kernel_dtype`.
    #[cfg(feature = "metal")]
    pub fn metal_storage(&self) -> Option<&metal::QMetalStorage> {
        match &self.storage {
            QStorage::Metal(storage) => Some(storage),
            _ => None,
        }
    }

    /// This `rows x cols` weight as a Vulkan block weight, where it is on Vulkan and the kernels take its type.
    pub fn vulkan_block_weight(&self) -> Result<Option<crate::vulkan::BlockWeight>> {
        #[cfg(feature = "vulkan")]
        if let QStorage::Vulkan(weight) = &self.storage
            && let Some(ty) = vulkan_block_type(weight.dtype)
            && let Ok((rows, cols)) = self.shape.dims2()
        {
            return Ok(Some(crate::vulkan::BlockWeight::from_buffer(
                weight.gpu_copy()?,
                ty,
                (1, rows, cols),
            )));
        }
        Ok(None)
    }
}

impl crate::CustomOp1 for QTensor {
    fn name(&self) -> &'static str {
        "qmatmul"
    }

    fn cpu_fwd(
        &self,
        storage: &crate::CpuStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::CpuStorage, Shape)> {
        if !layout.is_contiguous() {
            crate::bail!("input tensor is not contiguous {layout:?}")
        }
        let src_shape = layout.shape();
        // self is transposed so n is first then k.
        let (n, k) = self.shape.dims2()?;
        if src_shape.rank() < 2 {
            crate::bail!("input tensor has only one dimension {layout:?}")
        }
        let mut dst_shape = src_shape.dims().to_vec();
        let last_k = dst_shape.pop().unwrap();
        if last_k != k {
            crate::bail!("input tensor {layout:?} incompatible with {:?}", self.shape)
        }
        dst_shape.push(n);
        let dst_shape = Shape::from(dst_shape);
        #[allow(clippy::infallible_destructuring_match)]
        let Some(self_storage) = self.storage.host_blocks() else {
            crate::bail!("Invalid storage")
        };
        match storage.dtype() {
            DType::F32 => {
                let slice = storage.as_slice::<f32>()?;
                let slice =
                    &slice[layout.start_offset()..layout.start_offset() + src_shape.elem_count()];
                let mut dst_storage = vec![0f32; dst_shape.elem_count()];

                let mkn = (dst_shape.elem_count() / n, k, n);
                let used_packed = repack::try_matmul_f32(
                    self_storage,
                    &self.repacked_qs,
                    mkn,
                    slice,
                    &mut dst_storage,
                )?;
                if used_packed {
                    return Ok((crate::CpuStorage::F32(dst_storage), dst_shape));
                }

                self_storage.matmul_t(mkn, slice, &mut dst_storage)?;
                Ok((crate::CpuStorage::F32(dst_storage), dst_shape))
            }
            DType::F16 => {
                let slice = storage.as_slice::<f16>()?;
                let slice =
                    &slice[layout.start_offset()..layout.start_offset() + src_shape.elem_count()];
                let mut dst_storage = vec![f16::ZERO; dst_shape.elem_count()];
                self_storage.matmul_t_f16(
                    (dst_shape.elem_count() / n, k, n),
                    slice,
                    &mut dst_storage,
                )?;
                Ok((crate::CpuStorage::F16(dst_storage), dst_shape))
            }
            DType::BF16 => {
                // widen to f32 once and take the repacked path; output stays bf16
                let slice = storage.as_slice::<half::bf16>()?;
                let slice =
                    &slice[layout.start_offset()..layout.start_offset() + src_shape.elem_count()];
                let lhs = widen_bf16(slice);
                let mut dst_storage = vec![0f32; dst_shape.elem_count()];

                let mkn = (dst_shape.elem_count() / n, k, n);
                let used_packed = repack::try_matmul_f32(
                    self_storage,
                    &self.repacked_qs,
                    mkn,
                    &lhs,
                    &mut dst_storage,
                )?;
                if !used_packed {
                    self_storage.matmul_t(mkn, &lhs, &mut dst_storage)?;
                }
                let dst: Vec<half::bf16> = narrow_bf16(&dst_storage);
                Ok((crate::CpuStorage::BF16(dst), dst_shape))
            }
            _ => crate::bail!("Expected f32/f16/bf16"),
        }
    }

    fn vulkan_fwd(
        &self,
        storage: &crate::VulkanStorage,
        layout: &crate::Layout,
    ) -> Result<Option<(crate::VulkanStorage, Shape)>> {
        #[cfg(feature = "vulkan")]
        if let QStorage::Vulkan(weight) = &self.storage {
            return weight.mat_vec(&self.shape, storage, layout);
        }
        let _ = (storage, layout);
        Ok(None)
    }

    fn metal_fwd(
        &self,
        storage: &crate::MetalStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::MetalStorage, Shape)> {
        let self_storage = match &self.storage {
            QStorage::Metal(metal) => metal,
            _ => unreachable!("Cannot call metal matmul on non metal QTensor"),
        };
        self_storage.fwd(&self.shape, storage, layout)
    }

    fn cuda_fwd(
        &self,
        storage: &crate::CudaStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::CudaStorage, Shape)> {
        let self_storage = match &self.storage {
            QStorage::Cuda(cuda) => cuda,
            _ => unreachable!("Cannot call cuda matmul on non cuda QTensor"),
        };
        self_storage.fwd(&self.shape, storage, layout)
    }
}

/// Whether CPU matmuls take a quantized weight's floats and unrounded f32 activations, and 16-bit float ops that
/// accumulate run in f32 and round once ([`CPU_EXACT_ENV`]): slow, the reference faster kernels are measured against.
pub fn cpu_exact() -> bool {
    static EXACT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EXACT.get_or_init(|| std::env::var(CPU_EXACT_ENV).is_ok_and(|v| !v.is_empty() && v != "0"))
}

impl crate::Module for QMatMul {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::QTensor(t) if cpu_exact() && t.device().is_cpu() => {
                Self::Tensor(t.dequantize(&Device::Cpu)?).forward(xs)
            }
            Self::QTensor(t) => xs.apply_op1_no_bwd(t.as_ref()),
            Self::Tensor(w) => {
                // a weight kept as stored (a float GGUF linear) meets other activations in the wider dtype
                let in_dtype = xs.dtype();
                // other activations reach a 16-bit weight as f32 rows, not by widening the weight
                if xs.device().is_vulkan()
                    && in_dtype != w.dtype()
                    && w.dtype() != DType::F32
                    && let Some(out) =
                        crate::vulkan::linear_half_weight(&xs.to_dtype(DType::F32)?, w)?
                {
                    return out.to_dtype(in_dtype);
                }
                let dtype = if in_dtype == w.dtype() {
                    in_dtype
                } else {
                    DType::F32
                };
                let w = w.to_dtype(dtype)?;
                let w = match *xs.dims() {
                    [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
                    [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
                    _ => w.t()?,
                };
                xs.to_dtype(dtype)?.matmul(&w)?.to_dtype(in_dtype)
            }
            Self::TensorF16(w) => {
                let in_dtype = xs.dtype();
                let w = match *xs.dims() {
                    [b1, b2, _, _] => w.broadcast_left((b1, b2))?.t()?,
                    [bsize, _, _] => w.broadcast_left(bsize)?.t()?,
                    _ => w.t()?,
                };
                xs.to_dtype(DType::F16)?.matmul(&w)?.to_dtype(in_dtype)
            }
        }
    }
}

#[cfg(test)]
mod quantize_block32_tests {
    // the AVX2 quantizer gives the scalar one's bits: random blocks, and a block whose max is 127 so the values are
    // their own quants, with ties at every half (rounded away from zero) and values just under a half
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn the_avx2_block_quantizer_matches_the_scalar_one() {
        if !(crate::cpu::features::get().avx2 && crate::cpu::features::get().fma) {
            return;
        }
        let scalar = |x: &[f32; 32]| {
            let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            (d, x.map(|v| (v * id).round() as i8))
        };
        let mut blocks: Vec<[f32; 32]> = (0..64)
            .map(|b| {
                std::array::from_fn(|i| {
                    (((b * 32 + i) * 2_654_435_761usize % 1000) as f32 - 500.0) / 37.0
                })
            })
            .collect();
        blocks.push(std::array::from_fn(|i| match i {
            0 => 127.0,
            _ => (i as f32 - 16.0) + if i % 2 == 0 { 0.5 } else { 0.499_999_97 },
        }));
        blocks.push([0.0; 32]);
        for x in &blocks {
            let mut qs = [0i8; 32];
            // SAFETY: AVX2 and FMA were detected above
            let d = unsafe { super::avx::quantize_block32_avx2(x, &mut qs) };
            let (expected_d, expected) = scalar(x);
            assert_eq!((d.to_bits(), qs), (expected_d.to_bits(), expected), "{x:?}");
        }
    }
}

#[cfg(test)]
mod parallel_quantize_tests {
    use super::{GgmlDType, QStorage, QTensor};
    use crate::{DType, Device, Tensor};

    // a slice of a larger tensor (first row at offset 0, the last at an offset) quantizes as its own copy does
    #[test]
    fn a_view_quantizes_as_its_own_storage_does() -> crate::Result<()> {
        const ROWS: usize = 3;
        const COLS: usize = 64;
        let dev = Device::Cpu;
        let src = Tensor::randn(0f32, 1., (ROWS, COLS), &dev)?;
        for source in [src.clone(), src.to_dtype(DType::BF16)?] {
            for row in [0, ROWS - 1] {
                let view = source.get(row)?;
                let own =
                    Tensor::from_vec(view.to_dtype(DType::F32)?.to_vec1::<f32>()?, COLS, &dev)?;
                for dtype in [GgmlDType::F32, GgmlDType::Q8_0] {
                    let quantized = QTensor::quantize(&view, dtype)?.data()?.to_vec();
                    assert_eq!(
                        quantized,
                        QTensor::quantize(&own, dtype)?.data()?.to_vec(),
                        "{dtype:?} row {row}"
                    );
                }
            }
        }
        Ok(())
    }

    // Many tasks' worth of rows and a part of one, decoded at once, give the bits each row gives alone
    #[test]
    fn a_tensor_decodes_to_its_rows_decoded_alone() -> crate::Result<()> {
        const COLS: usize = 2048;
        const ROWS: usize = 3 * super::DEQUANTIZE_VALUES_PER_TASK / COLS + 5;
        let dev = Device::Cpu;
        let src = Tensor::randn(0f32, 1., (ROWS, COLS), &dev)?;
        let bits = |t: Tensor| -> crate::Result<Vec<u32>> {
            let values = t.flatten_all()?.to_vec1::<f32>()?;
            Ok(values.into_iter().map(f32::to_bits).collect())
        };
        for dtype in [
            GgmlDType::F32,
            GgmlDType::F16,
            GgmlDType::BF16,
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_0,
            GgmlDType::Q5_1,
            GgmlDType::Q8_0,
            GgmlDType::Q2K,
            GgmlDType::Q3K,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
            GgmlDType::Q8K,
        ] {
            let whole = QTensor::quantize(&src, dtype)?;
            let data = whole.data()?;
            let mut rows = Vec::with_capacity(ROWS * COLS);
            for row in data.chunks(data.len() / ROWS) {
                let row = QStorage::from_data(row.into(), &dev, dtype)?;
                rows.extend(bits(QTensor::new(row, (1, COLS))?.dequantize(&dev)?)?);
            }
            assert!(
                bits(whole.dequantize(&dev)?)? == rows,
                "{dtype:?} differs from its rows decoded alone"
            );
        }
        Ok(())
    }

    // Many tasks' worth of rows, quantized at once, give the bytes each row gets alone
    #[test]
    fn a_tensor_quantizes_to_its_rows_quantized_alone() -> crate::Result<()> {
        const ROWS: usize = 300;
        const COLS: usize = 2048;
        let dev = Device::Cpu;
        let src = Tensor::randn(0f32, 1., (ROWS, COLS), &dev)?;
        let host = src.to_vec2::<f32>()?;
        // each row quantized alone, from storage of its own
        let row = |r: usize| Tensor::from_slice(&host[r], (1, COLS), &dev);
        let imatrix = (0..COLS).map(|i| 1.0 + (i % 7) as f32).collect::<Vec<_>>();
        for dtype in [
            GgmlDType::Q4_0,
            GgmlDType::Q8_0,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
        ] {
            let whole = QTensor::quantize(&src, dtype)?.data()?.to_vec();
            let mut rows = Vec::new();
            for r in 0..ROWS {
                rows.extend_from_slice(&QTensor::quantize(&row(r)?, dtype)?.data()?);
            }
            assert!(
                whole == rows,
                "{dtype:?} differs from its rows quantized alone"
            );
            // only the k-quants take importance weights
            if !matches!(dtype, GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K) {
                continue;
            }
            let weighted = QTensor::quantize_imatrix(&src, &imatrix, dtype)?
                .data()?
                .to_vec();
            let mut weighted_rows = Vec::new();
            for r in 0..ROWS {
                weighted_rows.extend_from_slice(
                    &QTensor::quantize_imatrix(&row(r)?, &imatrix, dtype)?.data()?,
                );
            }
            assert!(
                weighted == weighted_rows,
                "{dtype:?} imatrix differs from its rows"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod cpu_matmul_tests {
    use super::{GgmlDType, QMatMul, QTensor};
    use crate::{Device, Module, Tensor};

    // Q4_0, Q5_0 and Q8_0 weights pair with Q8_0 activations, a scale per 32 values, as ggml's vec_dot_*_q8_0 do;
    // an outlier every 64 values puts one scale per 256 far off, so the tiled kernels must give each 32 values their
    // own; rows of 33 and 84 blocks pad the tiles' last superblock
    #[test]
    fn block32_matmuls_take_a_scale_per_32_activations() -> crate::Result<()> {
        use super::k_quants::{BlockQ4_0, BlockQ5_0, BlockQ8_0};
        for k in [1024, 1056, 2688] {
            block32_matmul_matches_ggml::<BlockQ4_0>(k)?;
            block32_matmul_matches_ggml::<BlockQ5_0>(k)?;
            block32_matmul_matches_ggml::<BlockQ8_0>(k)?;
        }
        Ok(())
    }

    // the K-quant kernels give each 32 activations their own scale too, where ggml's Q8_K gives 256 one; no whole
    // tiles make up 40 outputs, so the compact kernels run there at every row count
    #[test]
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn k_quants_take_a_scale_per_32_activations() -> crate::Result<()> {
        use super::GgmlType;
        use super::k_quants::{BlockQ8_0, QK8_0};
        const K: usize = 1024;
        const OUTLIER_EVERY: usize = 64;
        const OUTLIER: f32 = 60.0;
        const TOLERANCE: f32 = 1e-5;
        let dev = Device::Cpu;
        for (dtype, n) in [
            (GgmlDType::Q2K, 32),
            (GgmlDType::Q2K, 40),
            (GgmlDType::Q3K, 32),
            (GgmlDType::Q3K, 40),
            (GgmlDType::Q4K, 32),
            #[cfg(target_arch = "aarch64")]
            (GgmlDType::Q4K, 44),
            (GgmlDType::Q5K, 32),
            (GgmlDType::Q5K, 40),
            (GgmlDType::Q6K, 32),
            (GgmlDType::Q6K, 40),
        ] {
            let w = Tensor::randn(0f32, 1., (n, K), &dev)?;
            let q = QTensor::quantize(&w, dtype)?;
            let dense = q.dequantize(&dev)?;
            let qmm = QMatMul::from_qtensor(q)?;
            for m in [1, 4, 9, 40] {
                let mut x = Tensor::randn(0f32, 1., m * K, &dev)?.to_vec1::<f32>()?;
                x.iter_mut()
                    .step_by(OUTLIER_EVERY)
                    .for_each(|v| *v *= OUTLIER);
                let mut blocks = vec![BlockQ8_0::zeros(); x.len() / QK8_0];
                BlockQ8_0::from_float(&x, &mut blocks);
                let mut rounded = vec![0f32; x.len()];
                BlockQ8_0::to_float(&blocks, &mut rounded);
                let want = Tensor::from_vec(rounded, (m, K), &dev)?.matmul(&dense.t()?)?;
                let got = qmm.forward(&Tensor::from_vec(x, (m, K), &dev)?)?;
                let off = (got - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
                let most = want.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(
                    off < TOLERANCE * most,
                    "{dtype:?} n={n} m={m}: {off} of {most}"
                );
            }
        }
        Ok(())
    }

    fn block32_matmul_matches_ggml<T: super::GgmlType<VecDotType = super::k_quants::BlockQ8_0>>(
        k: usize,
    ) -> crate::Result<()> {
        use super::GgmlType;
        use super::k_quants::{BlockQ8_0, QK8_0};
        const N: usize = 32;
        const OUTLIER_EVERY: usize = 64;
        const OUTLIER: f32 = 60.0;
        const TERM_TOLERANCE: f32 = 1e-6;
        let dev = Device::Cpu;
        let w = Tensor::randn(0f32, 1., (N, k), &dev)?;
        let qmm = QMatMul::from_qtensor(QTensor::quantize(&w, T::DTYPE)?)?;
        let rows = |x: &[f32]| {
            let mut blocks = vec![BlockQ8_0::zeros(); x.len() / QK8_0];
            BlockQ8_0::from_float(x, &mut blocks);
            blocks
        };
        let weight_rows = |x: &[f32]| {
            let mut blocks = vec![T::zeros(); x.len() / QK8_0];
            T::from_float(x, &mut blocks);
            blocks
        };
        let terms = |x: &[f32], w: &[f32]| -> f32 {
            x.iter()
                .zip(w)
                .map(|(x, w)| (x * w).abs())
                .sum::<f32>()
                .max(1.0)
        };
        let w_rows = w.to_vec2::<f32>()?;
        for m in [1, 4, 9] {
            let mut x = Tensor::randn(0f32, 1., (m, k), &dev)?.to_vec2::<f32>()?;
            for row in x.iter_mut() {
                for v in row.iter_mut().step_by(OUTLIER_EVERY) {
                    *v *= OUTLIER;
                }
            }
            let actual = qmm
                .forward(&Tensor::new(x.clone(), &dev)?)?
                .to_vec2::<f32>()?;
            for (r, row) in x.iter().enumerate() {
                let a = rows(row);
                for (c, w_row) in w_rows.iter().enumerate() {
                    let w_blocks = weight_rows(w_row);
                    let expected = T::vec_dot_unopt(k, &w_blocks, &a);
                    let simd = T::vec_dot(k, &w_blocks, &a);
                    let got = actual[r][c];
                    assert!(
                        (simd - expected).abs() <= TERM_TOLERANCE * terms(row, w_row),
                        "{:?} k={k}: vec_dot {simd} against the scalar {expected}",
                        T::DTYPE
                    );
                    // the same integer products, summed in another order: the rounding scales with the terms, not
                    // with a sum the outliers can cancel to near zero
                    let tolerance = TERM_TOLERANCE * terms(row, w_row);
                    assert!(
                        (got - expected).abs() <= tolerance,
                        "{:?} k={k} m={m} [{r}][{c}]: {got} against ggml's {expected}",
                        T::DTYPE
                    );
                }
            }
        }
        Ok(())
    }

    // a CPU Q5_0 matrix is held as its tiles alone, so whatever reads it as blocks must get them back bit for bit;
    // 33 blocks a row pad the last superblock's tiles
    #[test]
    fn a_tiled_q5_0_matrix_gives_back_its_blocks() -> crate::Result<()> {
        use super::{GgmlType, QStorage, k_quants::BlockQ5_0};
        const N: usize = 48;
        let dev = Device::Cpu;
        for k in [512, 1056] {
            let w = Tensor::randn(0f32, 1., (N, k), &dev)?;
            let bytes = QTensor::quantize(&w, GgmlDType::Q5_0)?.data()?.into_owned();
            let mut blocks = vec![BlockQ5_0::zeros(); N * k / 32];
            BlockQ5_0::from_float(&w.flatten_all()?.to_vec1::<f32>()?, &mut blocks);
            let expected =
                unsafe { std::slice::from_raw_parts(blocks.as_ptr() as *const u8, bytes.len()) };
            assert_eq!(bytes, expected, "k={k}: quantized bytes");
            let q = QTensor::new(
                QStorage::from_data(bytes.clone().into(), &dev, GgmlDType::Q5_0)?,
                (N, k),
            )?;
            assert_eq!(&q.data()?[..], expected, "k={k}: bytes back from the tiles");
            let dense = q.dequantize(&dev)?.to_vec2::<f32>()?;
            let ids = [0u32, 17, N as u32 - 1];
            let rows = q.embedding(&Tensor::new(&ids, &dev)?)?.to_vec2::<f32>()?;
            for (&id, row) in ids.iter().zip(&rows) {
                assert_eq!(row, &dense[id as usize], "k={k}: embedding row {id}");
            }
        }
        Ok(())
    }

    // the tiled CPU kernels (taken past one row, and for every row count of Q4_K) against a dequantized matmul
    #[test]
    fn quantized_matmuls_match_their_dequantized_weights() -> crate::Result<()> {
        const K: usize = 512;
        const N: usize = 48;
        let dev = Device::Cpu;
        for dtype in [
            GgmlDType::Q4_0,
            GgmlDType::Q5_0,
            GgmlDType::Q4K,
            GgmlDType::Q6K,
            GgmlDType::Q8_0,
        ] {
            let w = Tensor::randn(0f32, 1., (N, K), &dev)?;
            let qw = QTensor::quantize(&w, dtype)?;
            let dense = qw.dequantize(&dev)?;
            let qmm = QMatMul::from_qtensor(qw)?;
            for m in [1, 3, 9, 33] {
                let x = Tensor::randn(0f32, 1., (m, K), &dev)?;
                let expected = x.matmul(&dense.t()?)?;
                let actual = qmm.forward(&x)?;
                let err = (&actual - &expected)?
                    .sqr()?
                    .sum_all()?
                    .sqrt()?
                    .to_scalar::<f32>()?;
                let norm = expected.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
                // the activations are quantized to Q8_K or Q8_0 on these paths
                assert!(
                    err < 0.02 * norm,
                    "{dtype:?} m={m}: relative error {}",
                    err / norm
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod cpu_matvec_bench {
    use super::*;
    use crate::{Device, Module, Tensor};

    // decode- and prompt-shaped matmuls of a 35B-A3B's dense layers, weights far larger than L3
    #[test]
    #[ignore = "benchmark"]
    fn decode_matvec_bandwidth() -> crate::Result<()> {
        for (dtype, k, n, iters) in [
            (GgmlDType::Q8_0, 2048, 8192, 200),
            (GgmlDType::Q8_0, 4096, 2048, 400),
            (GgmlDType::Q6K, 2048, 32768, 100),
            (GgmlDType::Q5K, 2048, 8192, 200),
            (GgmlDType::Q4K, 2048, 8192, 200),
            (GgmlDType::Q3K, 2048, 8192, 200),
            (GgmlDType::Q2K, 2048, 8192, 200),
        ] {
            let copies = 8;
            let mats = (0..copies)
                .map(|i| {
                    let w = Tensor::rand(-1f32, 1., (n, k), &Device::Cpu)?
                        .affine(1.0, i as f64 * 1e-3)?;
                    QMatMul::from_qtensor(QTensor::quantize(&w, dtype)?)
                })
                .collect::<crate::Result<Vec<_>>>()?;
            let x = Tensor::rand(-1f32, 1., (1, k), &Device::Cpu)?;
            for m in &mats {
                m.forward(&x)?;
            }
            let prompt = Tensor::rand(-1f32, 1., (512, k), &Device::Cpu)?;
            let start = std::time::Instant::now();
            mats[0].forward(&prompt)?;
            let secs = start.elapsed().as_secs_f64();
            println!(
                "{dtype:?} {k}x{n} x512: {:.1} ms, {:.0} GFLOP/s",
                secs * 1e3,
                (2 * 512 * n * k) as f64 / secs / 1e9
            );
            let start = std::time::Instant::now();
            for i in 0..iters {
                mats[i % copies].forward(&x)?;
            }
            let secs = start.elapsed().as_secs_f64();
            let bytes = n * k / dtype.block_size() * dtype.type_size();
            println!(
                "{dtype:?} {k}x{n}: {:.0} us, {:.1} GB/s",
                secs / iters as f64 * 1e6,
                (bytes * iters) as f64 / secs / 1e9
            );
        }
        Ok(())
    }

    // a router-shaped F32 matvec
    #[test]
    #[ignore = "benchmark"]
    fn router_matvec_bandwidth() -> crate::Result<()> {
        let (k, n, copies, iters) = (2048, 256, 40, 8000);
        let mats = (0..copies)
            .map(|_| {
                Ok(crate::nn::Linear::new(
                    Tensor::rand(-1f32, 1., (n, k), &Device::Cpu)?,
                    None,
                ))
            })
            .collect::<crate::Result<Vec<_>>>()?;
        let x = Tensor::rand(-1f32, 1., (1, k), &Device::Cpu)?;
        let start = std::time::Instant::now();
        for i in 0..iters {
            mats[i % copies].forward(&x)?;
        }
        let secs = start.elapsed().as_secs_f64();
        println!(
            "F32 {k}x{n}: {:.0} us, {:.1} GB/s",
            secs / iters as f64 * 1e6,
            (n * k * 4 * iters) as f64 / secs / 1e9
        );
        Ok(())
    }
}

/// `src` as F32 values filling a storage of their own, which every backend's quantizer reads whole, without a layout.
fn dense_f32(src: &Tensor) -> Result<Tensor> {
    if src.dtype() == crate::DType::F32 {
        // an F32 source may be a view (a narrowed or indexed slice) into a larger storage
        src.flatten_all()?.force_contiguous()
    } else {
        // the conversion writes a storage of exactly the tensor's elements
        src.to_dtype(crate::DType::F32)?.flatten_all()
    }
}

#[cfg(all(test, feature = "vulkan"))]
mod vulkan_storage_tests {
    use super::{GgmlDType, QStorage, QTensor};
    use crate::{Device, Result, Tensor};

    // the device's gather of a quantized embedding's rows against the CPU's, every type the kernels take
    #[test]
    fn a_vulkan_embedding_gathers_as_the_cpu_does() -> Result<()> {
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let w = Tensor::randn(0f32, 1., (40, 512), &Device::Cpu)?;
        let ids = [3u32, 0, 39, 3, 17];
        for dtype in [
            GgmlDType::Q8_0,
            GgmlDType::Q5_0,
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_1,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
        ] {
            let on_vulkan = QTensor::quantize(&w.to_device(&vk)?, dtype)?;
            let on_cpu = QTensor::quantize(&w, dtype)?;
            let got = on_vulkan.embedding(&Tensor::new(&ids, &vk)?)?;
            assert!(got.device().is_vulkan(), "{dtype:?}");
            let want = on_cpu
                .embedding(&Tensor::new(&ids, &Device::Cpu)?)?
                .to_vec2::<f32>()?;
            for (g, w) in got
                .to_vec2::<f32>()?
                .iter()
                .flatten()
                .zip(want.iter().flatten())
            {
                assert!(
                    (g - w).abs() <= 1e-5 * w.abs().max(1.0),
                    "{dtype:?}: {g} vs {w}"
                );
            }
        }
        Ok(())
    }

    // a table moved to host memory gathers on the device as its VRAM copy does, and its CPU view holds the same blocks
    #[test]
    fn a_host_mapped_vulkan_embedding_gathers_as_in_vram() -> Result<()> {
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let w = Tensor::randn(0f32, 1., (40, 512), &Device::Cpu)?;
        let ids = Tensor::new(&[3u32, 0, 39, 3, 17], &vk)?;
        for dtype in [
            GgmlDType::Q8_0,
            GgmlDType::Q5_0,
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_1,
            GgmlDType::Q3K,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
        ] {
            let in_vram = QTensor::quantize(&w.to_device(&vk)?, dtype)?;
            let mapped = in_vram.to_mapped_host()?;
            if vk.as_vulkan_device()?.context().is_unified() {
                assert!(
                    mapped.is_none(),
                    "{dtype:?}: an iGPU's memory is the host's already"
                );
                continue;
            }
            let mapped = mapped.expect("a discrete GPU maps every type its kernels take");
            let got = mapped.embedding(&ids)?.to_vec2::<f32>()?;
            assert_eq!(got, in_vram.embedding(&ids)?.to_vec2::<f32>()?, "{dtype:?}");
            let cpu_view = mapped.dequantize(&Device::Cpu)?.to_vec2::<f32>()?;
            assert_eq!(
                cpu_view,
                in_vram.dequantize(&Device::Cpu)?.to_vec2::<f32>()?,
                "{dtype:?}"
            );
        }
        Ok(())
    }

    // a weight dequantized on the device holds the CPU's floats, twice over the cached row ids
    #[test]
    fn a_vulkan_dequantize_runs_on_the_device_as_the_cpu_does() -> Result<()> {
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let w = Tensor::randn(0f32, 1., (40, 512), &Device::Cpu)?;
        for dtype in [GgmlDType::Q8_0, GgmlDType::Q4K, GgmlDType::Q6K] {
            let on_vulkan = QTensor::quantize(&w.to_device(&vk)?, dtype)?;
            let want = QTensor::quantize(&w, dtype)?
                .dequantize(&Device::Cpu)?
                .to_vec2::<f32>()?;
            for _ in 0..2 {
                let got = on_vulkan.dequantize(&vk)?;
                assert!(got.device().is_vulkan(), "{dtype:?}");
                assert_eq!(got.dims(), &[40, 512]);
                for (g, w) in got
                    .to_vec2::<f32>()?
                    .iter()
                    .flatten()
                    .zip(want.iter().flatten())
                {
                    assert!(
                        (g - w).abs() <= 1e-5 * w.abs().max(1.0),
                        "{dtype:?}: {g} vs {w}"
                    );
                }
            }
        }
        Ok(())
    }

    // a GPU-run type's blocks are one buffer the CPU and the GPU both read, quantized as on the CPU
    #[test]
    fn a_vulkan_weight_holds_its_blocks_once() -> Result<()> {
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let w = Tensor::randn(0f32, 1., (24, 256), &Device::Cpu)?;
        for dtype in [GgmlDType::Q8_0, GgmlDType::Q5_0] {
            let on_vulkan = QTensor::quantize(&w.to_device(&vk)?, dtype)?;
            let on_cpu = QTensor::quantize(&w, dtype)?;
            let QStorage::Vulkan(storage) = &on_vulkan.storage else {
                panic!("a Vulkan weight's storage is Vulkan's");
            };
            let gpu = storage.gpu_copy()?;
            // a discrete device's buffer is its own memory, beside the host blocks
            if let Some(mapped) = gpu.mapped_ptr() {
                assert_eq!(
                    storage.host_blocks()?.as_ptr(),
                    mapped.as_ptr().cast_const(),
                    "{dtype:?}"
                );
            }
            assert_eq!(
                storage.host_blocks()?.data(),
                on_cpu.storage.data()?,
                "{dtype:?}"
            );
            assert_eq!(
                on_vulkan.dequantize(&Device::Cpu)?.to_vec2::<f32>()?,
                on_cpu.dequantize(&Device::Cpu)?.to_vec2::<f32>()?
            );
        }
        Ok(())
    }
}

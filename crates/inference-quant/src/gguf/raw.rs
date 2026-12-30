//! GGUF weights in formats Candle has no `QTensor` for, kept as their ggml blocks and read by our own kernels.

use std::sync::{Arc, atomic::AtomicUsize};

use inference_tensor::nn::Linear;
use inference_tensor::{DType, Device, Result, Shape, Tensor};
use rayon::prelude::*;

use super::cpu::exact_on;
use super::kernel::GgufType;
use crate::{IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedSerde};

// ggml's IQ4_NL / IQ4_XS codebook (`kvalues_iq4nl` in ggml-common.h)
pub(super) const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];
const IQ4_NL_BLOCK: usize = 32;
const IQ4_XS_BLOCK: usize = 256;
const IQ4_XS_SUB_BLOCK: usize = 32;
// Byte ranges inside block_iq4_nl / block_iq4_xs, after the leading f16 scale
const IQ4_NL_QS: std::ops::Range<usize> = 2..18;
const IQ4_XS_SCALES_H: usize = 2;
const IQ4_XS_SCALES_L: std::ops::Range<usize> = 4..8;
const IQ4_XS_QS: std::ops::Range<usize> = 8..136;
// Zeroed blocks past the last row, as Candle pads its CUDA QTensors: mmq reads whole tiles of K
#[cfg(feature = "cuda")]
const MATRIX_ROW_PADDING: usize = 512;
// the rows a tile order groups (`nvfp4_tiled`, `q8_0_tiled`, `q6k_tiled`)
#[cfg(feature = "cuda")]
const TILE_GROUP_ROWS: usize = 16;
// Blocks per rayon task in the CPU dequantizers; one block is 32 to 256 values, too little work to schedule alone
// ggml-common.h's kvalues_fp4: E2M1 doubled, which the UE4M3 scale halves back
// 2^-128's f32 bits (a denormal), the halved scale of E8M0's 0
const E8M0_HALF_DENORMAL: u32 = 0x0020_0000;
pub(super) const KVALUES_FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
pub(super) const NVFP4_SCALES: usize = 4;
pub(super) const NVFP4_SUB_BLOCK: usize = 16;
const UE4M3_NAN: u8 = 0x7F;
const DEQUANT_MIN_BLOCKS_PER_TASK: usize = 64;

#[derive(Debug, Clone)]
enum RawStorage {
    Cpu(Arc<Vec<u8>>),
    #[cfg(feature = "cuda")]
    Cuda {
        blocks: Arc<inference_tensor::cuda_backend::cudarc::driver::CudaSlice<u8>>,
        len: usize,
        device: inference_tensor::CudaDevice,
    },
    // The blocks as a flat U8 tensor
    #[cfg(feature = "metal")]
    Metal(Tensor),
    // The blocks in the device's memory, run by its block kernels; not read back
    Vulkan {
        weight: inference_tensor::vulkan::BlockWeight,
        device: Device,
    },
}

/// A weight of ggml blocks, row-major: `[rows, cols]`, or `[experts, rows, cols]` for an MoE expert stack.
#[derive(Debug, Clone)]
pub struct RawGgufTensor {
    ty: GgufType,
    shape: Shape,
    storage: RawStorage,
}

impl RawGgufTensor {
    pub fn new(ty: GgufType, dims: &[usize], bytes: Vec<u8>, device: &Device) -> Result<Self> {
        Self::check_len(ty, dims, bytes.len())?;
        let cpu = Self {
            ty,
            shape: Shape::from(dims),
            storage: RawStorage::Cpu(Arc::new(bytes)),
        };
        cpu.to_device(device)
    }

    /// As [`Self::new`] from bytes that may be borrowed (a mapped file's): a GPU takes them without a host copy.
    pub fn from_bytes(
        ty: GgufType,
        dims: &[usize],
        bytes: std::borrow::Cow<'_, [u8]>,
        device: &Device,
    ) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if let Device::Cuda(cuda) = device {
            Self::check_len(ty, dims, bytes.len())?;
            let (ty, storage) = Self::cuda_upload(ty, dims, &bytes, cuda)?;
            return Ok(Self {
                ty,
                shape: Shape::from(dims),
                storage,
            });
        }
        Self::new(ty, dims, bytes.into_owned(), device)
    }

    #[cfg(feature = "cuda")]
    fn cuda_storage(
        ty: GgufType,
        bytes: &[u8],
        device: &inference_tensor::cuda_backend::CudaDevice,
    ) -> Result<RawStorage> {
        Self::cuda_storage_padded(ty, bytes, device, 1)
    }

    // the blocks, then zeroed padding for `rows` rows' reads past K (a tile order's prompt kernels read a whole tile
    // group's, so the last group's overrun stays in zeros)
    #[cfg(feature = "cuda")]
    fn cuda_storage_padded(
        ty: GgufType,
        bytes: &[u8],
        device: &inference_tensor::cuda_backend::CudaDevice,
        rows: usize,
    ) -> Result<RawStorage> {
        super::ffi::ensure_type_loaded(ty).map_err(inference_tensor::Error::msg)?;
        let padding = rows * MATRIX_ROW_PADDING * ty.type_size() / ty.block_size();
        let mut blocks = device.alloc_zeros::<u8>(bytes.len() + padding)?;
        device.memcpy_htod(bytes, &mut blocks.slice_mut(..bytes.len()))?;
        Ok(RawStorage::Cuda {
            blocks: Arc::new(blocks),
            len: bytes.len(),
            device: device.clone(),
        })
    }

    /// The form `ty` blocks of `dims` take on `device`: an NVFP4, Q8_0 or Q6_K expert stack on a GPU with int8 tensor
    /// cores is regrouped into its tile order (`expert_tiling`), which every CUDA kernel reading those experts takes.
    #[cfg(feature = "cuda")]
    fn cuda_upload(
        ty: GgufType,
        dims: &[usize],
        bytes: &[u8],
        device: &inference_tensor::cuda_backend::CudaDevice,
    ) -> Result<(GgufType, RawStorage)> {
        if let [experts, rows, cols] = *dims
            && let Some(tiled_ty) = Self::expert_tiling(ty, rows, cols)
            && super::fast_mmvq::tensor_core_capable(device)
        {
            let tiled = match tiled_ty {
                GgufType::Nvfp4Tiled => super::nvfp4_tiled::to_tiled(bytes, experts, rows, cols),
                GgufType::Q8_0Tiled => super::q8_0_tiled::to_tiled(bytes, experts, rows, cols),
                _ => super::q6k_tiled::to_tiled(bytes, experts, rows, cols),
            };
            let storage = Self::cuda_storage_padded(ty, &tiled, device, TILE_GROUP_ROWS)?;
            return Ok((tiled_ty, storage));
        }
        Ok((ty, Self::cuda_storage(ty, bytes, device)?))
    }

    /// The tile order a `ty` expert stack of `rows` x `cols` matrices takes on a GPU with int8 tensor cores.
    #[cfg(feature = "cuda")]
    pub fn expert_tiling(ty: GgufType, rows: usize, cols: usize) -> Option<GgufType> {
        match ty {
            GgufType::Nvfp4 if super::nvfp4_tiled::tiles(rows, cols) => Some(GgufType::Nvfp4Tiled),
            GgufType::Q8_0 if super::q8_0_tiled::tiles(rows, cols) => Some(GgufType::Q8_0Tiled),
            GgufType::Q6K if super::q6k_tiled::tiles(rows, cols) => Some(GgufType::Q6KTiled),
            _ => None,
        }
    }

    fn check_len(ty: GgufType, dims: &[usize], len: usize) -> Result<()> {
        let (rows, cols) = match *dims {
            [rows, cols] => (rows, cols),
            [experts, rows, cols] => (experts * rows, cols),
            _ => inference_tensor::bail!("{ty:?} weights must be rank 2 or 3, got {dims:?}"),
        };
        let Some(row_bytes) = ty.row_bytes(cols) else {
            inference_tensor::bail!(
                "{ty:?} rows of {cols} elements are not whole {}-element blocks",
                ty.block_size()
            );
        };
        let expected = rows * row_bytes;
        if len != expected {
            inference_tensor::bail!("{ty:?} {dims:?} takes {expected} bytes, got {len}");
        }
        Ok(())
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// The type its bytes take in a file: a tiled layout's row-major type.
    pub fn file_type(&self) -> GgufType {
        match self.ty {
            GgufType::Iq4KsTiled => GgufType::Iq4Ks,
            GgufType::Nvfp4Tiled => GgufType::Nvfp4,
            GgufType::Q8_0Tiled => GgufType::Q8_0,
            GgufType::Q6KTiled => GgufType::Q6K,
            ty => ty,
        }
    }

    /// Whether `tiled` takes a `ty` weight of `dims` on `device`: 2-D IQ4_KS on a GPU with int8 tensor cores.
    #[cfg(feature = "cuda")]
    pub fn can_tile(ty: GgufType, dims: &[usize], device: &Device) -> bool {
        ty == GgufType::Iq4Ks
            && dims.len() == 2
            && matches!(device, Device::Cuda(dev) if super::fast_mmvq::tensor_core_capable(dev))
    }

    /// An IQ4_KS weight regrouped into 16-row tiles on `device`, for decode steps of 2-8 rows (speculative
    /// verification). Repacked on the host, so the GPU never holds both layouts.
    #[cfg(feature = "cuda")]
    pub fn tiled(dims: &[usize], bytes: &[u8], device: &Device) -> Result<Self> {
        if !Self::can_tile(GgufType::Iq4Ks, dims, device) {
            inference_tensor::bail!("IQ4_KS {dims:?} cannot be tiled on {device:?}");
        }
        let Device::Cuda(dev) = device else {
            unreachable!("can_tile checked the device")
        };
        let (rows, cols) = (dims[0], dims[1]);
        let expected = GgufType::Iq4Ks.row_bytes(cols).map(|row| row * rows);
        if expected != Some(bytes.len()) {
            inference_tensor::bail!(
                "IQ4_KS {dims:?} takes {expected:?} bytes, got {}",
                bytes.len()
            );
        }
        super::ffi::ensure_type_loaded(GgufType::Iq4Ks).map_err(inference_tensor::Error::msg)?;
        let tiled = super::fast_mmvq::iq4_ks_to_tiled(bytes, rows, cols);
        let padding =
            MATRIX_ROW_PADDING * GgufType::Iq4Ks.type_size() / GgufType::Iq4Ks.block_size();
        let mut blocks = dev.alloc_zeros::<u8>(tiled.len() + padding)?;
        dev.memcpy_htod(&tiled, &mut blocks.slice_mut(..tiled.len()))?;
        let weight = Self {
            ty: GgufType::Iq4KsTiled,
            shape: Shape::from(dims),
            storage: RawStorage::Cuda {
                blocks: Arc::new(blocks),
                len: tiled.len(),
                device: dev.clone(),
            },
        };
        super::fast_mmvq::tune_tiled(&weight)?;
        Ok(weight)
    }

    // Every row of every expert, and the row length
    fn flat_dims(&self) -> (usize, usize) {
        let cols = *self.shape.dims().last().expect("rank 2 or 3");
        (self.shape.elem_count() / cols, cols)
    }

    pub fn device(&self) -> Device {
        match &self.storage {
            RawStorage::Cpu(_) => Device::Cpu,
            #[cfg(feature = "cuda")]
            RawStorage::Cuda { device, .. } => Device::Cuda(device.clone()),
            #[cfg(feature = "metal")]
            RawStorage::Metal(blocks) => blocks.device().clone(),
            RawStorage::Vulkan { device, .. } => device.clone(),
        }
    }

    /// The weight's bytes in its file layout (`file_type`).
    pub fn bytes(&self) -> Result<Vec<u8>> {
        match &self.storage {
            RawStorage::Cpu(bytes) => Ok(bytes.as_ref().clone()),
            #[cfg(feature = "cuda")]
            RawStorage::Cuda {
                blocks,
                len,
                device,
            } => {
                let mut bytes = device.clone_dtoh(&**blocks)?;
                bytes.truncate(*len);
                if self.ty == GgufType::Iq4KsTiled {
                    let (rows, cols) = self.shape.dims2()?;
                    return Ok(super::fast_mmvq::iq4_ks_from_tiled(&bytes, rows, cols));
                }
                if self.ty.is_expert_tiled() {
                    let (experts, rows, cols) = self.shape.dims3()?;
                    let untile = match self.ty {
                        GgufType::Nvfp4Tiled => super::nvfp4_tiled::from_tiled,
                        GgufType::Q8_0Tiled => super::q8_0_tiled::from_tiled,
                        _ => super::q6k_tiled::from_tiled,
                    };
                    return Ok(untile(&bytes, experts, rows, cols));
                }
                Ok(bytes)
            }
            #[cfg(feature = "metal")]
            RawStorage::Metal(blocks) => blocks.to_vec1::<u8>(),
            RawStorage::Vulkan { weight, .. } => weight.file_bytes(),
        }
    }

    /// The blocks in pinned host memory mapped into their CUDA device, read over the bus; `None` off CUDA.
    #[cfg(feature = "cuda")]
    pub fn to_mapped_host(&self) -> Result<Option<Self>> {
        let RawStorage::Cuda {
            blocks,
            len,
            device,
        } = &self.storage
        else {
            return Ok(None);
        };
        let stream = device.cuda_stream();
        let mut mapped = unsafe { stream.alloc_mapped_host::<u8>(blocks.len()) }
            .map_err(inference_tensor::Error::wrap)?;
        stream
            .memcpy_dtod(blocks.as_ref(), &mut mapped)
            .map_err(inference_tensor::Error::wrap)?;
        Ok(Some(Self {
            ty: self.ty,
            shape: self.shape.clone(),
            storage: RawStorage::Cuda {
                blocks: Arc::new(mapped),
                len: *len,
                device: device.clone(),
            },
        }))
    }

    pub fn to_device(&self, device: &Device) -> Result<Self> {
        if self.device().same_device(device) {
            return Ok(self.clone());
        }
        if self.ty != self.file_type() {
            return Self::new(self.file_type(), self.shape.dims(), self.bytes()?, device);
        }
        let storage = match device {
            Device::Cpu => RawStorage::Cpu(Arc::new(self.bytes()?)),
            #[cfg(feature = "cuda")]
            Device::Cuda(device) => {
                let owned;
                let bytes = match &self.storage {
                    RawStorage::Cpu(bytes) => bytes.as_slice(),
                    _ => {
                        owned = self.bytes()?;
                        owned.as_slice()
                    }
                };
                let (ty, storage) = Self::cuda_upload(self.ty, self.shape.dims(), bytes, device)?;
                return Ok(Self {
                    ty,
                    shape: self.shape.clone(),
                    storage,
                });
            }
            #[cfg(feature = "metal")]
            Device::Metal(_) => {
                let bytes = match &self.storage {
                    RawStorage::Cpu(bytes) => bytes.as_ref().clone(),
                    _ => self.bytes()?,
                };
                let len = bytes.len();
                RawStorage::Metal(Tensor::from_vec(bytes, len, device)?)
            }
            Device::Vulkan(_) if self.ty.vulkan_block_kind().is_some() => {
                let kind = self.ty.vulkan_block_kind().expect("checked above");
                let (rows, cols) = self.flat_dims();
                let experts = match self.shape.dims() {
                    [experts, _, _] => *experts,
                    _ => 1,
                };
                let owned;
                let bytes = match &self.storage {
                    RawStorage::Cpu(bytes) => bytes.as_slice(),
                    _ => {
                        owned = self.bytes()?;
                        owned.as_slice()
                    }
                };
                RawStorage::Vulkan {
                    weight: inference_tensor::vulkan::BlockWeight::new(
                        device,
                        kind,
                        (experts, rows / experts, cols),
                        bytes,
                    )?,
                    device: device.clone(),
                }
            }
            #[allow(unreachable_patterns)]
            other => {
                inference_tensor::bail!("{:?} weights are not supported on {other:?}", self.ty)
            }
        };
        Ok(Self {
            ty: self.ty,
            shape: self.shape.clone(),
            storage,
        })
    }

    /// Rows `ids` of the weight, dequantized to F32, shaped `ids.dims() + [cols]`, on the weight's device.
    pub fn embedding(&self, ids: &Tensor) -> Result<Tensor> {
        let (rows, cols) = self.shape.dims2()?;
        let row_bytes = self.ty.row_bytes(cols).expect("validated at construction");
        let mut dims = ids.dims().to_vec();
        dims.push(cols);
        let flat = ids.flatten_all()?.to_dtype(DType::U32)?;
        if flat.elem_count() == 0 {
            return Tensor::zeros(dims, DType::F32, &self.device());
        }
        let gathered = match &self.storage {
            RawStorage::Vulkan { weight, device } => {
                return weight.embedding(&flat.to_device(device)?)?.reshape(dims);
            }
            RawStorage::Cpu(bytes) => {
                let ids = flat.to_vec1::<u32>()?;
                if let Some(id) = ids.iter().find(|&&id| id as usize >= rows) {
                    inference_tensor::bail!("embedding id {id} is out of range for {rows} rows");
                }
                let rows = ids
                    .into_iter()
                    .flat_map(|id| {
                        bytes[id as usize * row_bytes..][..row_bytes]
                            .iter()
                            .copied()
                    })
                    .collect();
                Self::new(self.ty, &[flat.elem_count(), cols], rows, &Device::Cpu)?
            }
            #[cfg(feature = "cuda")]
            RawStorage::Cuda { .. } => self.gather_cuda(&flat, row_bytes)?,
            #[cfg(feature = "metal")]
            RawStorage::Metal(_) => {
                let ids = flat.to_device(&self.device())?;
                return self.metal_dequantize(DType::F32, Some(&ids))?.reshape(dims);
            }
        };
        #[cfg(feature = "cuda")]
        if gathered.device().is_cuda() && super::fast_mmvq::can_dequantize(gathered.ty, DType::F32)
        {
            return super::fast_mmvq::dequantize(&gathered, DType::F32)?.reshape(dims);
        }
        gathered.dequantize(&self.device())?.reshape(dims)
    }

    // The rows selected by `ids`, copied on the GPU into a weight of their own
    #[cfg(feature = "cuda")]
    fn gather_cuda(&self, ids: &Tensor, row_bytes: usize) -> Result<Self> {
        use inference_tensor::cuda_backend::cudarc::driver::DevicePtr;
        let RawStorage::Cuda { blocks, device, .. } = &self.storage else {
            inference_tensor::bail!("{:?} gather needs the weight on CUDA", self.ty);
        };
        let ids = ids.to_device(&Device::Cuda(device.clone()))?.contiguous()?;
        let (ids_storage, ids_layout) = ids.storage_and_layout();
        let inference_tensor::Storage::Cuda(ids_cuda) = &*ids_storage else {
            inference_tensor::bail!("embedding ids must live on CUDA");
        };
        let n = ids.elem_count();
        let len = n * row_bytes;
        let padding = MATRIX_ROW_PADDING * self.ty.type_size() / self.ty.block_size();
        let mut rows = device.alloc_zeros::<u8>(len + padding)?;
        let stream = device.cuda_stream();
        {
            let ids_slice = ids_cuda.as_cuda_slice::<u32>()?;
            let (ids_ptr, _ids_guard) =
                crate::utils::slice_ptr_on_stream(ids_slice, ids_layout.start_offset(), &stream);
            let (src_ptr, _src_guard) = blocks.device_ptr(&stream);
            let (dst_ptr, _dst_guard) =
                crate::utils::slice_ptr_mut_on_stream(&mut rows, 0, &stream);
            let (src, ids, dst) = (
                src_ptr as *const std::ffi::c_void,
                ids_ptr as *const std::ffi::c_void,
                dst_ptr as *mut std::ffi::c_void,
            );
            let stream_ptr = stream.cu_stream() as *mut std::ffi::c_void;
            let (nrows, ncols) = self.flat_dims();
            unsafe {
                if self.ty == GgufType::Iq4KsTiled {
                    super::ffi::launch_iq4_ks_untile_rows(
                        src,
                        ids,
                        dst,
                        n as i64,
                        ncols as i64,
                        stream_ptr,
                    )
                } else if self.ty.is_expert_tiled() {
                    let untile = match self.ty {
                        GgufType::Nvfp4Tiled => super::ffi::launch_nvfp4_untile_rows,
                        GgufType::Q8_0Tiled => super::ffi::launch_q8_0_untile_rows,
                        _ => super::ffi::launch_q6_k_untile_rows,
                    };
                    untile(src, ids, dst, n as i64, ncols as i64, stream_ptr)
                } else {
                    super::ffi::launch_gather_rows_u8(
                        src,
                        ids,
                        dst,
                        row_bytes as i64,
                        nrows as i64,
                        n as i64,
                        stream_ptr,
                    )
                }
            };
        }
        Ok(Self {
            ty: self.file_type(),
            shape: Shape::from((n, self.flat_dims().1)),
            storage: RawStorage::Cuda {
                blocks: Arc::new(rows),
                len,
                device: device.clone(),
            },
        })
    }

    /// The weight as an F32 tensor on `device`.
    pub fn dequantize(&self, device: &Device) -> Result<Tensor> {
        #[cfg(feature = "metal")]
        if matches!(self.storage, RawStorage::Metal(_)) && device.same_device(&self.device()) {
            return self
                .metal_dequantize(DType::F32, None)?
                .reshape(self.shape.clone());
        }
        let values = dequantize_rows(self.file_type(), self.flat_dims().1, &self.bytes()?)?;
        Tensor::from_vec(values, self.shape.clone(), &Device::Cpu)?.to_device(device)
    }

    /// Experts `ids` of an expert stack, dequantized to `dtype` as `[ids.len(), rows, cols]` on the weight's device.
    pub fn experts(&self, ids: &[u32], dtype: DType) -> Result<Tensor> {
        let (experts, rows, cols) = self.shape.dims3()?;
        if let Some(id) = ids.iter().find(|&&id| id as usize >= experts) {
            inference_tensor::bail!("expert {id} is out of range for {experts} experts");
        }
        let row_bytes = self.ty.row_bytes(cols).expect("validated at construction");
        let dims = (ids.len(), rows, cols);
        match &self.storage {
            RawStorage::Vulkan { .. } => inference_tensor::bail!(
                "{:?} experts on Vulkan run through its expert kernels, not dequantized",
                self.ty
            ),
            RawStorage::Cpu(bytes) => {
                let expert_bytes = rows * row_bytes;
                let selected = ids
                    .iter()
                    .flat_map(|&id| &bytes[id as usize * expert_bytes..][..expert_bytes])
                    .copied()
                    .collect::<Vec<_>>();
                let values = dequantize_rows(self.ty, cols, &selected)?;
                Tensor::from_vec(values, dims, &Device::Cpu)?.to_dtype(dtype)
            }
            #[cfg(feature = "cuda")]
            RawStorage::Cuda { device, .. } => {
                let row_ids = ids
                    .iter()
                    .flat_map(|&id| (0..rows as u32).map(move |r| id * rows as u32 + r))
                    .collect::<Vec<_>>();
                let n = row_ids.len();
                let row_ids = Tensor::from_vec(row_ids, n, &Device::Cuda(device.clone()))?;
                let gathered = self.gather_cuda(&row_ids, row_bytes)?;
                // a Candle type's rows (an untiled expert stack's) take Candle's dequantizer
                if let Some(ggml) = gathered.ty.candle() {
                    let RawStorage::Cuda { blocks, .. } = &gathered.storage else {
                        unreachable!("gathered on CUDA")
                    };
                    let storage = inference_tensor::quantized::QStorage::Cuda(
                        inference_tensor::quantized::cuda::QCudaStorage::from_device_blocks(
                            device,
                            blocks,
                            n * cols,
                            ggml,
                        )?,
                    );
                    return inference_tensor::quantized::QTensor::new(storage, (n, cols))?
                        .dequantize(&Device::Cuda(device.clone()))?
                        .to_dtype(dtype)?
                        .reshape(dims);
                }
                let compute = if super::fast_mmvq::can_dequantize(gathered.ty, dtype) {
                    dtype
                } else {
                    DType::F32
                };
                super::fast_mmvq::dequantize(&gathered, compute)?
                    .to_dtype(dtype)?
                    .reshape(dims)
            }
            #[cfg(feature = "metal")]
            RawStorage::Metal(_) => {
                let row_ids = ids
                    .iter()
                    .flat_map(|&id| (0..rows as u32).map(move |r| id * rows as u32 + r))
                    .collect::<Vec<_>>();
                let n = row_ids.len();
                let row_ids = Tensor::from_vec(row_ids, n, &self.device())?;
                let compute = if matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
                    dtype
                } else {
                    DType::F32
                };
                self.metal_dequantize(compute, Some(&row_ids))?
                    .to_dtype(dtype)?
                    .reshape(dims)
            }
        }
    }

    // Rows `ids` (u32, on the weight's Metal device) or every row, dequantized on the GPU as `[rows, cols]`
    #[cfg(feature = "metal")]
    fn metal_dequantize(&self, dtype: DType, ids: Option<&Tensor>) -> Result<Tensor> {
        use inference_tensor::{MetalStorage, Storage};
        let (rows, cols) = self.flat_dims();
        let n = ids.map_or(rows, Tensor::elem_count);
        let ids = ids.map(Tensor::contiguous).transpose()?;
        let ids_guard = ids.as_ref().map(Tensor::storage_and_layout);
        let ids = match &ids_guard {
            Some((storage, layout)) => {
                let Storage::Metal(storage) = &**storage else {
                    inference_tensor::bail!("{:?} row ids must be on Metal", self.ty);
                };
                let offset = layout.start_offset() * DType::U32.size_in_bytes();
                Some((storage.buffer(), offset, n))
            }
            None => None,
        };
        self.with_metal_blocks(|device, blocks| {
            let out = device.new_buffer(n * cols, dtype, "gguf-raw-dequantize")?;
            let encoder = device.command_encoder()?;
            encoder.set_label("gguf-raw-dequantize");
            crate::metal_kernels::call_gguf_raw_dequant(
                device.device(),
                &encoder,
                crate::metal_kernels::Kernels::global(),
                blocks,
                dtype,
                ids,
                &out,
            )
            .map_err(inference_tensor::Error::wrap)?;
            Ok(Tensor::from((
                Storage::Metal(MetalStorage::new(out, device.clone(), n * cols, dtype)),
                Shape::from((n, cols)),
            )))
        })
    }

    // `f` over the blocks' Metal buffer
    #[cfg(feature = "metal")]
    fn with_metal_blocks<T>(
        &self,
        f: impl FnOnce(
            &inference_tensor::MetalDevice,
            &crate::metal_kernels::GgufRawBlocks,
        ) -> Result<T>,
    ) -> Result<T> {
        let RawStorage::Metal(blocks) = &self.storage else {
            inference_tensor::bail!("{:?} Metal kernels need the weight on Metal", self.ty);
        };
        let (rows, cols) = self.flat_dims();
        let (storage, layout) = blocks.storage_and_layout();
        let inference_tensor::Storage::Metal(storage) = &*storage else {
            inference_tensor::bail!("{:?} blocks are not on Metal", self.ty);
        };
        let raw = crate::metal_kernels::GgufRawBlocks {
            ty: metal_tag(self.ty)?,
            buffer: storage.buffer(),
            offset: layout.start_offset(),
            rows,
            cols,
            row_bytes: self.ty.row_bytes(cols).expect("validated at construction"),
        };
        f(
            inference_tensor::backend::BackendStorage::device(storage),
            &raw,
        )
    }

    // x @ w^T for at most GGUF_RAW_MV_MAX_BATCH rows of `x`, read straight from the blocks
    #[cfg(feature = "metal")]
    fn metal_matvec(&self, x: &Tensor) -> Result<Tensor> {
        use inference_tensor::{MetalStorage, Storage};
        let (rows, cols) = self.shape.dims2()?;
        let x = x.contiguous()?;
        let batch = x.elem_count() / cols;
        let mut dims = x.dims().to_vec();
        *dims.last_mut().expect("rank 1 or more") = rows;
        let (x_storage, x_layout) = x.storage_and_layout();
        let Storage::Metal(x_storage) = &*x_storage else {
            inference_tensor::bail!("{:?} matvec input must be on Metal", self.ty);
        };
        let dtype = x.dtype();
        self.with_metal_blocks(|device, blocks| {
            let out = device.new_buffer(batch * rows, dtype, "gguf-raw-matvec")?;
            let encoder = device.command_encoder()?;
            encoder.set_label("gguf-raw-matvec");
            crate::metal_kernels::call_gguf_raw_mv(
                device.device(),
                &encoder,
                crate::metal_kernels::Kernels::global(),
                blocks,
                dtype,
                x_storage.buffer(),
                x_layout.start_offset() * dtype.size_in_bytes(),
                batch,
                &out,
            )
            .map_err(inference_tensor::Error::wrap)?;
            Ok(Tensor::from((
                Storage::Metal(MetalStorage::new(out, device.clone(), batch * rows, dtype)),
                Shape::from(dims),
            )))
        })
    }
}

// The decoder each raw type's Metal kernels are instantiated with (gguf_raw.metal)
#[cfg(feature = "metal")]
pub(super) fn metal_tag(ty: GgufType) -> Result<&'static str> {
    Ok(match ty {
        GgufType::Iq4Nl => "iq4_nl",
        GgufType::Iq4Xs => "iq4_xs",
        GgufType::Iq2Xxs => "iq2_xxs",
        GgufType::Iq2Xs => "iq2_xs",
        GgufType::Iq2S => "iq2_s",
        GgufType::Iq3Xxs => "iq3_xxs",
        GgufType::Iq3S => "iq3_s",
        GgufType::Iq1S => "iq1_s",
        GgufType::Iq1M => "iq1_m",
        GgufType::Iq1Kt => "iq1_kt",
        GgufType::Iq2Kt => "iq2_kt",
        GgufType::Iq3Kt => "iq3_kt",
        GgufType::Iq4Kt => "iq4_kt",
        GgufType::Iq2K => "iq2_k",
        GgufType::Iq3K => "iq3_k",
        GgufType::Iq4K => "iq4_k",
        GgufType::Iq5K => "iq5_k",
        GgufType::Iq6K => "iq6_k",
        GgufType::Iq4Ks => "iq4_ks",
        GgufType::Iq2Ks => "iq2_ks",
        GgufType::Iq4Kss => "iq4_kss",
        GgufType::Iq5Ks => "iq5_ks",
        GgufType::Iq3Ks => "iq3_ks",
        GgufType::Iq2Kl => "iq2_kl",
        GgufType::Q1_0 => "q1_0",
        GgufType::Q2_0 => "q2_0",
        GgufType::Tq1_0 => "tq1_0",
        GgufType::Tq2_0 => "tq2_0",
        GgufType::Ptq1_0 => "ptq1_0",
        GgufType::Mxfp4 => "mxfp4_block",
        GgufType::Nvfp4 => "nvfp4",
        ty if ty.is_agention() => {
            inference_tensor::bail!("{ty:?} GGUF tensors have no Metal kernel")
        }
        other => inference_tensor::bail!("{other:?} is held by Candle, not as raw GGUF blocks"),
    })
}

#[cfg(feature = "cuda")]
impl super::kernel::KernelWeight for RawGgufTensor {
    fn gguf_type(&self) -> GgufType {
        self.ty
    }

    fn kernel_shape(&self) -> &Shape {
        &self.shape
    }

    fn kernel_device(&self) -> Device {
        self.device()
    }

    fn kernel_ptr<'a>(
        &'a self,
        stream: &'a inference_tensor::cuda_backend::cudarc::driver::CudaStream,
    ) -> Result<(
        *const u8,
        inference_tensor::cuda_backend::cudarc::driver::SyncOnDrop<'a>,
    )> {
        use inference_tensor::cuda_backend::cudarc::driver::DevicePtr;
        let RawStorage::Cuda { blocks, .. } = &self.storage else {
            inference_tensor::bail!("{:?} kernels need the weight on CUDA", self.ty);
        };
        let (ptr, guard) = blocks.device_ptr(stream);
        Ok((ptr as *const u8, guard))
    }
}

// one row of a type whose decoder takes whole rows
pub(super) fn dequantize_row(ty: GgufType, row: &[u8], values: &mut [f32]) {
    if ty.is_agention() {
        super::agention::dequantize_row(ty, row, values);
    } else if ty.is_trellis() {
        super::kt_dequant::dequantize_row(ty, row, values);
    } else {
        super::iqk_dequant::dequantize_row(ty, row, values);
    }
}

/// ggml's reference dequantization (`dequantize_row_*` in ggml-quants.c, or ik_llama.cpp's) of rows of `cols`.
pub fn dequantize_rows(ty: GgufType, cols: usize, bytes: &[u8]) -> Result<Vec<f32>> {
    if ty.is_trellis() || ty.is_iqk() || ty.is_agention() {
        let row_bytes = ty.row_bytes(cols).ok_or_else(|| {
            inference_tensor::Error::Msg(format!("{ty:?} rows cannot hold {cols} elements"))
        })?;
        if !bytes.len().is_multiple_of(row_bytes) {
            inference_tensor::bail!("{ty:?} data of {} bytes is not whole rows", bytes.len());
        }
        let mut out = vec![0f32; bytes.len() / row_bytes * cols];
        bytes
            .par_chunks_exact(row_bytes)
            .zip(out.par_chunks_exact_mut(cols))
            .for_each(|(row, values)| dequantize_row(ty, row, values));
        return Ok(out);
    }
    let (block, size) = (ty.block_size(), ty.type_size());
    if !bytes.len().is_multiple_of(size) {
        inference_tensor::bail!("{ty:?} data of {} bytes is not whole blocks", bytes.len());
    }
    let dequantize_block: fn(&[u8], &mut [f32]) = match ty {
        GgufType::Iq4Nl => dequantize_iq4_nl,
        GgufType::Iq4Xs => dequantize_iq4_xs,
        GgufType::Iq2Xxs => super::iq_dequant::iq2_xxs,
        GgufType::Iq2Xs => super::iq_dequant::iq2_xs,
        GgufType::Iq2S => super::iq_dequant::iq2_s,
        GgufType::Iq3Xxs => super::iq_dequant::iq3_xxs,
        GgufType::Iq3S => super::iq_dequant::iq3_s,
        GgufType::Iq1S => super::iq_dequant::iq1_s,
        GgufType::Iq1M => super::iq_dequant::iq1_m,
        GgufType::Nvfp4 => dequantize_nvfp4,
        GgufType::Mxfp4 => dequantize_mxfp4,
        GgufType::Tq1_0 => dequantize_tq1_0_block,
        GgufType::Tq2_0 => dequantize_tq2_0_block,
        GgufType::Q1_0 => dequantize_q1_0_block,
        GgufType::Q2_0 => dequantize_q2_0_block,
        GgufType::Ptq1_0 => dequantize_ptq1_0_block,
        other => return dequantize_candle_rows(other, cols, bytes),
    };
    let mut out = vec![0f32; bytes.len() / size * block];
    bytes
        .par_chunks_exact(size)
        .zip(out.par_chunks_exact_mut(block))
        .with_min_len(DEQUANT_MIN_BLOCKS_PER_TASK)
        .for_each(|(block_bytes, values)| dequantize_block(block_bytes, values));
    Ok(out)
}

// a Candle type's rows (an expert stack held as raw blocks to take a tile order) through Candle's dequantizer
fn dequantize_candle_rows(ty: GgufType, cols: usize, bytes: &[u8]) -> Result<Vec<f32>> {
    let Some(dtype) = ty.candle() else {
        inference_tensor::bail!("{ty:?} has no dequantizer");
    };
    let rows = bytes.len() / ty.row_bytes(cols).unwrap_or(1).max(1);
    let storage = inference_tensor::quantized::QStorage::from_data(
        std::borrow::Cow::Borrowed(bytes),
        &Device::Cpu,
        dtype,
    )?;
    inference_tensor::quantized::QTensor::new(storage, (rows, cols))?
        .dequantize(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<f32>()
}

// block_nvfp4: a UE4M3 scale per 16 values, then 32 bytes; a sub-block's byte j holds its values j and j + 8
fn dequantize_nvfp4(block: &[u8], values: &mut [f32]) {
    let (scales, qs) = block.split_at(NVFP4_SCALES);
    let sub_blocks = qs
        .as_chunks::<{ NVFP4_SUB_BLOCK / 2 }>()
        .0
        .iter()
        .zip(values.as_chunks_mut::<NVFP4_SUB_BLOCK>().0);
    for (&scale, (qs, values)) in scales.iter().zip(sub_blocks) {
        let d = ue4m3_to_f32(scale);
        let (low, high) = values.split_at_mut(NVFP4_SUB_BLOCK / 2);
        for ((q, lo), hi) in qs.iter().zip(low).zip(high) {
            *lo = d * f32::from(KVALUES_FP4[usize::from(q & 0x0F)]);
            *hi = d * f32::from(KVALUES_FP4[usize::from(q >> 4)]);
        }
    }
}

// block_mxfp4: an E8M0 scale, then 16 bytes, value j in byte j % 16's low (j < 16) or high half
fn dequantize_mxfp4(block: &[u8], values: &mut [f32]) {
    let (&e, qs) = block.split_first().expect("a whole MXFP4 block");
    let d = e8m0_to_f32_half(e);
    let (low, high) = values.split_at_mut(qs.len());
    for ((q, lo), hi) in qs.iter().zip(low).zip(high) {
        *lo = d * f32::from(KVALUES_FP4[usize::from(q & 0x0F)]);
        *hi = d * f32::from(KVALUES_FP4[usize::from(q >> 4)]);
    }
}

fn dequantize_tq1_0_block(block: &[u8], values: &mut [f32]) {
    use inference_tensor::quantized::tq::{BlockTq1_0, QK_TQ, dequantize_tq1_0};
    let mut qs = [0u8; 48];
    qs.copy_from_slice(&block[..48]);
    let mut qh = [0u8; 4];
    qh.copy_from_slice(&block[48..52]);
    let d = half::f16::from_le_bytes([block[52], block[53]]);
    let blk = BlockTq1_0 { qs, qh, d };
    let out: &mut [f32; QK_TQ] = values.try_into().expect("a whole TQ1_0 output block");
    dequantize_tq1_0(&blk, out);
}

fn dequantize_tq2_0_block(block: &[u8], values: &mut [f32]) {
    use inference_tensor::quantized::tq::{BlockTq2_0, QK_TQ, dequantize_tq2_0};
    let mut qs = [0u8; 64];
    qs.copy_from_slice(&block[..64]);
    let d = half::f16::from_le_bytes([block[64], block[65]]);
    let blk = BlockTq2_0 { qs, d };
    let out: &mut [f32; QK_TQ] = values.try_into().expect("a whole TQ2_0 output block");
    dequantize_tq2_0(&blk, out);
}

fn dequantize_ptq1_0_block(block: &[u8], values: &mut [f32]) {
    use inference_tensor::quantized::tq::{BlockPtq1_0, dequantize_ptq1_0};
    let (qs, rest) = block.split_at(24);
    let blk = BlockPtq1_0 {
        qs: qs.try_into().expect("a whole PTQ1_0 block"),
        qh: rest[..2].try_into().expect("a whole PTQ1_0 block"),
        d: half::f16::from_le_bytes([rest[2], rest[3]]),
    };
    dequantize_ptq1_0(
        &blk,
        values.try_into().expect("a whole PTQ1_0 output block"),
    );
}

fn dequantize_q1_0_block(block: &[u8], values: &mut [f32]) {
    use inference_tensor::quantized::q1_q2::{BlockQ1_0, dequantize_q1_0};
    let blk = BlockQ1_0 {
        d: half::f16::from_le_bytes([block[0], block[1]]),
        qs: block[2..].try_into().expect("a whole Q1_0 block"),
    };
    dequantize_q1_0(&blk, values.try_into().expect("a whole Q1_0 output block"));
}

fn dequantize_q2_0_block(block: &[u8], values: &mut [f32]) {
    use inference_tensor::quantized::q1_q2::{BlockQ2_0, dequantize_q2_0};
    let blk = BlockQ2_0 {
        d: half::f16::from_le_bytes([block[0], block[1]]),
        qs: block[2..].try_into().expect("a whole Q2_0 block"),
    };
    dequantize_q2_0(&blk, values.try_into().expect("a whole Q2_0 output block"));
}

// ggml_e8m0_to_fp32_half: 2^(e - 127), halved for the doubled E2M1 table
pub(super) fn e8m0_to_f32_half(e: u8) -> f32 {
    f32::from_bits(match e {
        0 | 1 => E8M0_HALF_DENORMAL << e,
        _ => u32::from(e - 1) << 23,
    })
}

// ggml_ue4m3_to_fp32: E4M3 without its sign, halved for the doubled E2M1 table; 0x7F (NaN) reads as zero
pub(super) fn ue4m3_to_f32(x: u8) -> f32 {
    if x == 0 || x == UE4M3_NAN {
        return 0.0;
    }
    let exp = i32::from((x >> 3) & 0x0F);
    let man = f32::from(x & 0x07);
    let raw = if exp == 0 {
        man * 2f32.powi(-9)
    } else {
        (1.0 + man / 8.0) * 2f32.powi(exp - 7)
    };
    raw * 0.5
}

fn f16_at(bytes: &[u8], at: usize) -> f32 {
    half::f16::from_le_bytes([bytes[at], bytes[at + 1]]).to_f32()
}

// Each 16-byte group packs 32 values: low nibbles are the first 16, high nibbles the next 16.
fn unpack_iq4(scale: f32, qs: &[u8], values: &mut [f32]) {
    let (low, high) = values.split_at_mut(qs.len());
    for ((q, lo), hi) in qs.iter().zip(low).zip(high) {
        *lo = scale * f32::from(KVALUES_IQ4NL[usize::from(q & 0x0F)]);
        *hi = scale * f32::from(KVALUES_IQ4NL[usize::from(q >> 4)]);
    }
}

// block_iq4_nl: f16 d, 16 bytes of 4-bit indices
fn dequantize_iq4_nl(block: &[u8], values: &mut [f32]) {
    debug_assert_eq!(values.len(), IQ4_NL_BLOCK);
    unpack_iq4(f16_at(block, 0), &block[IQ4_NL_QS], values);
}

// block_iq4_xs: f16 d, u16 scales_h, 4 bytes scales_l, 128 index bytes; eight 32-value sub-blocks, 6-bit scales
fn dequantize_iq4_xs(block: &[u8], values: &mut [f32]) {
    debug_assert_eq!(values.len(), IQ4_XS_BLOCK);
    let d = f16_at(block, 0);
    let scales_h = u16::from_le_bytes([block[IQ4_XS_SCALES_H], block[IQ4_XS_SCALES_H + 1]]);
    let scales_l = &block[IQ4_XS_SCALES_L];
    let qs = &block[IQ4_XS_QS];
    let (qs, _) = qs.as_chunks::<{ IQ4_XS_SUB_BLOCK / 2 }>();
    let (values, _) = values.as_chunks_mut::<IQ4_XS_SUB_BLOCK>();
    for (ib, (qs, values)) in qs.iter().zip(values).enumerate() {
        let low = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F;
        let high = ((scales_h >> (2 * ib)) & 0x03) as u8;
        let ls = i32::from(low | (high << 4));
        unpack_iq4(d * (ls - 32) as f32, qs, values);
    }
}

/// A linear layer over a raw GGUF weight.
#[derive(Debug)]
pub struct GgufRawMatMul {
    w: RawGgufTensor,
    b: Option<Tensor>,
    scale: Option<f32>,
    // stacked experts' own scales, F32 `[experts]`, or one an output row, `[experts, rows]`
    expert_scales: Option<Tensor>,
    // a matrix's scale for each output row, `[rows]` F32, which no fused kernel applies
    row_scales: Option<Tensor>,
    stats: crate::ImatrixLayerStats,
}

impl GgufRawMatMul {
    pub fn new(w: RawGgufTensor, b: Option<Tensor>) -> Self {
        Self {
            w,
            b,
            scale: None,
            expert_scales: None,
            row_scales: None,
            stats: crate::ImatrixLayerStats::empty(),
        }
    }

    /// The weight's tensor-wide scale (llama.cpp's `<name>.scale`, NVFP4's second level), applied to each output.
    pub fn with_output_scale(mut self, scale: Option<f32>) -> Self {
        self.scale = scale;
        self
    }

    /// A scale per stacked expert (F32 `[experts]`, NVFP4's second level when each expert has its own), or per output
    /// row of each (`[experts, rows]`, ik_llama.cpp's NVFP4_KS).
    pub fn with_expert_scales(mut self, scales: Option<Tensor>) -> Self {
        self.expert_scales = scales;
        self
    }

    /// A scale per row of a matrix (F32 `[rows]`, ik_llama.cpp's NVFP4_KS).
    pub fn with_row_scales(mut self, scales: Option<Tensor>) -> Self {
        self.row_scales = scales;
        self
    }

    fn scaled(&self, x: Tensor) -> Result<Tensor> {
        match self.scale {
            Some(scale) => x.affine(f64::from(scale), 0.),
            None => Ok(x),
        }
    }

    // A few host rows dot the blocks in place, where dequantizing the whole weight would cost far more than the dots
    fn cpu_forward(&self, a: &Tensor) -> Result<Option<Tensor>> {
        let bytes = match &self.w.storage {
            RawStorage::Cpu(bytes) if a.device().is_cpu() => bytes,
            _ => return Ok(None),
        };
        let Ok((rows, cols)) = self.w.shape.dims2() else {
            return Ok(None);
        };
        if !super::cpu_dense::supports(self.w.ty, cols)
            || a.elem_count() / cols > super::cpu_dense::DENSE_DOT_MAX_TOKENS
        {
            return Ok(None);
        }
        let xs = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let out = super::cpu_dense::matmul(self.w.ty, bytes, rows, cols, &xs);
        let mut dims = a.dims().to_vec();
        *dims.last_mut().expect("a matmul input has a last dim") = rows;
        Ok(Some(
            Tensor::from_vec(out, dims, &Device::Cpu)?.to_dtype(a.dtype())?,
        ))
    }

    // `(slots, rows)` routed outputs scaled, each slot's expert scale and bias applied, shaped `out_dims`
    fn expert_tail(&self, out: Tensor, indices: &Tensor, out_dims: Vec<usize>) -> Result<Tensor> {
        let out = self.scaled(out)?;
        let out = match &self.expert_scales {
            Some(scales) => {
                let ids = indices.flatten_all()?.to_device(scales.device())?;
                let per_slot = scales.index_select(&ids, 0)?.reshape((ids.dim(0)?, ()))?;
                out.broadcast_mul(&per_slot.to_device(out.device())?.to_dtype(out.dtype())?)?
            }
            None => out,
        };
        let out = match &self.b {
            Some(b) => {
                let b = b.index_select(&indices.flatten_all()?.to_device(b.device())?, 0)?;
                out.broadcast_add(&b.to_device(out.device())?.to_dtype(out.dtype())?)?
            }
            None => out,
        };
        out.reshape(out_dims)
    }

    fn add_bias(&self, x: Tensor) -> Result<Tensor> {
        let x = self.scaled(x)?;
        let x = match &self.row_scales {
            Some(scales) => x.broadcast_mul(scales)?,
            None => x,
        };
        match &self.b {
            Some(b) => x.broadcast_add(&b.to_dtype(x.dtype())?),
            None => Ok(x),
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_forward(&self, a: &Tensor) -> Result<Option<Tensor>> {
        if !self.w.device().is_cuda() || !matches!(a.dtype(), DType::BF16 | DType::F16 | DType::F32)
        {
            return Ok(None);
        }
        let flat_batch = a.dims()[..a.rank().saturating_sub(1)]
            .iter()
            .product::<usize>();
        let out = match flat_batch {
            0 => return Ok(None),
            batch if super::fast_mmvq::prefers_mmvq(self.w.ty, batch) => {
                super::fast_mmvq::plain(&self.w, a)?
            }
            _ if super::fast_mmq::supports_shape(self.w.ty, self.w.shape.dims2()?.1) => {
                super::fast_mmq::plain(&self.w, a)?
            }
            // IQ1_M and trellis tail rows have no mmq tile; like ggml, prefill dequantizes to F16 for a dense matmul
            _ => {
                let compute = if a.dtype() == DType::F32 {
                    DType::F32
                } else {
                    DType::F16
                };
                let w = super::fast_mmvq::dequantize(&self.w, compute)?;
                inference_tensor::nn::Module::forward(&Linear::new(w, None), &a.to_dtype(compute)?)?
                    .to_dtype(a.dtype())?
            }
        };
        Ok(Some(out))
    }
}

#[cfg(feature = "metal")]
impl GgufRawMatMul {
    // the FP4 kernels take the scales and bias too, so that their output rounds once
    fn metal_fp4(&self, a: &Tensor) -> Option<crate::fp4_metal::Weight<'_>> {
        let RawStorage::Metal(blocks) = &self.w.storage else {
            return None;
        };
        let format = match self.w.ty {
            GgufType::Nvfp4 => crate::metal_kernels::Fp4Format::Nvfp4,
            GgufType::Mxfp4 => crate::metal_kernels::Fp4Format::Mxfp4,
            _ => return None,
        };
        if !a.device().is_metal()
            || !matches!(a.dtype(), DType::BF16 | DType::F16 | DType::F32)
            || a.elem_count() == 0
        {
            return None;
        }
        let dims = match *self.w.shape.dims() {
            [experts, rows, cols] => (experts, rows, cols),
            [rows, cols] => (1, rows, cols),
            _ => return None,
        };
        Some(crate::fp4_metal::Weight {
            format,
            codes: crate::fp4_metal::Codes::Gguf(blocks),
            dims,
            scale: self.scale.unwrap_or(1.0),
            scales: self.expert_scales.as_ref().or(self.row_scales.as_ref()),
            bias: self.b.as_ref(),
            input_scales: None,
        })
    }

    // Decode batches read the blocks in place; larger ones dequantize on the GPU for a dense matmul, as ggml does
    fn metal_forward(&self, a: &Tensor) -> Result<Option<Tensor>> {
        if !matches!(self.w.storage, RawStorage::Metal(_))
            || !a.device().is_metal()
            || !matches!(a.dtype(), DType::BF16 | DType::F16 | DType::F32)
        {
            return Ok(None);
        }
        let flat_batch = a.dims()[..a.rank().saturating_sub(1)]
            .iter()
            .product::<usize>();
        if flat_batch == 0 {
            return Ok(None);
        }
        if flat_batch <= crate::metal_kernels::GGUF_RAW_MV_MAX_BATCH {
            return self.w.metal_matvec(a).map(Some);
        }
        let w = self.w.metal_dequantize(a.dtype(), None)?;
        inference_tensor::nn::Module::forward(&Linear::new(w, None), a).map(Some)
    }
}

impl QuantMethod for GgufRawMatMul {
    fn new(_method: QuantMethodConfig) -> Result<Self> {
        inference_tensor::bail!("raw GGUF layers are built by the GGUF weight source")
    }

    fn weight_dims(&self) -> Option<Vec<usize>> {
        Some(self.w.shape.dims().to_vec())
    }

    // a quantized model's input statistics (an imatrix or Hessian from its own activations)
    fn begin_track_stats(&self) -> Result<()> {
        let dims = self.w.shape.dims();
        if dims.len() == 3 {
            self.stats.enable_routed(dims[0], dims[2], &self.w.device())
        } else {
            self.stats.enable(dims[dims.len() - 1], &self.w.device())
        }
    }

    fn begin_capture_inputs(&self) -> Result<()> {
        self.stats.enable_capture();
        Ok(())
    }

    fn take_captured_inputs(&self) -> Result<Vec<Tensor>> {
        self.stats.take_captured()
    }

    fn begin_track_hessian(&self) -> Result<()> {
        let dims = self.w.shape.dims();
        // stacked [E, out, in] experts collect one per expert, from the rows their router sends them
        if dims.len() == 3 {
            self.stats.enable_routed_hessian(dims[0], dims[2])
        } else {
            self.stats
                .enable_hessian(dims[dims.len() - 1], &self.w.device())
        }
    }

    fn process_routed_stats(&self, x: &Tensor, ids: &Tensor) -> Result<()> {
        self.stats.process_routed(x, ids)
    }

    fn stats_snapshot(&self) -> Option<(usize, usize)> {
        self.stats.snapshot()
    }

    fn end_track_stats(&self) -> Result<Tensor> {
        if self.stats.is_enabled() {
            let stats = self.stats.compute_imatrix();
            self.stats.clear()?;
            stats
        } else {
            inference_tensor::bail!("`{}` is not tracking stats.", self.name())
        }
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        let w = self.scaled(self.w.dequantize(&self.w.device())?)?;
        let w = match &self.row_scales {
            Some(scales) => w.broadcast_mul(&scales.to_dtype(w.dtype())?.unsqueeze(1)?)?,
            None => w,
        };
        match &self.expert_scales {
            Some(scales) => {
                let scales = scales.to_dtype(w.dtype())?;
                w.broadcast_mul(&scales.reshape((scales.dim(0)?, (), 1))?)
            }
            None => Ok(w),
        }
    }

    fn expert_scales(&self) -> Option<&Tensor> {
        self.expert_scales.as_ref()
    }

    fn embedding_forward_raw(&self, ids: &Tensor) -> Result<Tensor> {
        let rows = self.w.embedding(ids)?;
        match &self.row_scales {
            Some(scales) => {
                let of_ids = scales.index_select(&ids.flatten_all()?, 0)?;
                let mut dims = ids.dims().to_vec();
                dims.push(1);
                rows.broadcast_mul(&of_ids.reshape(dims)?.to_dtype(rows.dtype())?)
            }
            None => Ok(rows),
        }
    }

    #[cfg(feature = "cuda")]
    fn to_mapped_host(&self) -> Result<Option<Arc<dyn QuantMethod>>> {
        Ok(self.w.to_mapped_host()?.map(|w| {
            Arc::new(
                Self::new(w, self.b.clone())
                    .with_output_scale(self.scale)
                    .with_expert_scales(self.expert_scales.clone())
                    .with_row_scales(self.row_scales.clone()),
            ) as Arc<dyn QuantMethod>
        }))
    }

    #[cfg(feature = "cuda")]
    fn kernel_weight(&self) -> Option<&dyn super::kernel::KernelWeight> {
        self.row_scales.is_none().then_some(&self.w as _)
    }

    fn vulkan_block_weight(&self) -> Option<inference_tensor::vulkan::BlockWeight> {
        match &self.w.storage {
            RawStorage::Vulkan { weight, .. } if self.b.is_none() && self.row_scales.is_none() => {
                Some(weight.clone())
            }
            _ => None,
        }
    }

    fn vulkan_output_scale(&self) -> f32 {
        self.scale.unwrap_or(1.0)
    }

    fn cpu_gguf_blocks(&self) -> Option<super::cpu_experts::CpuGgufBlocks<'_>> {
        match &self.w.storage {
            RawStorage::Cpu(bytes) if self.b.is_none() && self.row_scales.is_none() => {
                let scales = self.expert_scales.as_ref();
                Some(super::cpu_experts::CpuGgufBlocks {
                    ty: self.w.ty,
                    dims: self.w.shape.dims(),
                    bytes: std::borrow::Cow::Borrowed(bytes.as_slice()),
                    scales: scales
                        .map(|s| s.flatten_all()?.to_vec1::<f32>())
                        .transpose()
                        .ok()?,
                })
            }
            _ => None,
        }
    }

    // One expert dequantized at a time, then its matmul over the inputs routed to it; `a` is per token or per slot
    fn gather_forward_raw(&self, a: &Tensor, indices: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "metal")]
        if let Some(w) = self.metal_fp4(a) {
            let k = indices.dim(inference_tensor::D::Minus1)?;
            let tokens = indices.elem_count() / k;
            let mut out_dims = indices.dims().to_vec();
            out_dims.push(w.dims.1);
            let x = a.reshape((tokens, (), w.dims.2))?;
            return crate::fp4_metal::gather(&w, &x, &indices.reshape((tokens, k))?)?
                .reshape(out_dims);
        }
        // F16 sums overflow as in `forward_raw`
        if a.dtype() != DType::F32
            && (self.expert_scales.as_ref().is_some_and(|s| s.rank() == 2) || exact_on(a))
        {
            return self
                .gather_forward_raw(&a.to_dtype(DType::F32)?, indices)?
                .to_dtype(a.dtype());
        }
        let (_, rows, cols) = self.w.shape.dims3()?;
        let slots = indices.elem_count();
        let k = indices.dim(inference_tensor::D::Minus1)?;
        let inputs = a.elem_count() / cols;
        let per_slot = match inputs {
            n if n == slots => true,
            n if n * k == slots => false,
            _ => inference_tensor::bail!(
                "gguf-raw gather: input {:?} does not fit indices {:?}",
                a.dims(),
                indices.dims()
            ),
        };
        let mut out_dims = indices.dims().to_vec();
        out_dims.push(rows);
        if slots == 0 {
            return Tensor::zeros(out_dims, a.dtype(), a.device());
        }
        if let RawStorage::Vulkan { weight, .. } = &self.w.storage
            && a.device().is_vulkan()
        {
            let ids = indices
                .flatten_all()?
                .to_dtype(DType::U32)?
                .reshape((slots / k, k))?;
            let x_div = if per_slot { 1 } else { k };
            let mut xs = a.reshape((inputs, cols))?;
            let row_scaled = self.expert_scales.as_ref().is_some_and(|s| s.rank() == 2);
            if row_scaled {
                xs = (xs * inference_tensor::vulkan::ROW_SCALED_INPUT)?;
            }
            let mut out = weight.expert_mat_vec(&xs, &ids, x_div)?;
            if row_scaled {
                out = (out / inference_tensor::vulkan::ROW_SCALED_INPUT)?;
            }
            return self.expert_tail(out.to_dtype(a.dtype())?, indices, out_dims);
        }
        let ids = indices
            .flatten_all()?
            .to_dtype(DType::U32)?
            .to_vec1::<u32>()?;
        // Slots grouped by expert, so each expert's inputs and outputs are contiguous; `order` maps them back
        let mut order = (0..slots as u32).collect::<Vec<_>>();
        order.sort_by_key(|&slot| ids[slot as usize]);
        let routed = order
            .iter()
            .map(|&slot| if per_slot { slot } else { slot / k as u32 })
            .collect::<Vec<_>>();
        let routed = Tensor::from_vec(routed, slots, a.device())?;
        let grouped = a.reshape((inputs, cols))?.index_select(&routed, 0)?;
        let mut outputs = Vec::new();
        let mut start = 0;
        while start < slots {
            let expert = ids[order[start] as usize];
            let len = order[start..]
                .iter()
                .take_while(|&&slot| ids[slot as usize] == expert)
                .count();
            let weight = self.w.experts(&[expert], a.dtype())?.squeeze(0)?;
            outputs.push(grouped.narrow(0, start, len)?.matmul(&weight.t()?)?);
            start += len;
        }
        let mut inverse = vec![0u32; slots];
        for (at, &slot) in order.iter().enumerate() {
            inverse[slot as usize] = at as u32;
        }
        let inverse = Tensor::from_vec(inverse, slots, a.device())?;
        self.expert_tail(
            Tensor::cat(&outputs, 0)?.index_select(&inverse, 0)?,
            indices,
            out_dims,
        )
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "metal")]
        if let Some(w) = self.metal_fp4(a) {
            self.stats.process(a)?;
            return crate::fp4_metal::matmul(&w, a);
        }
        // the blocks' values run to 2688 before their row's scale, past what F16 sums hold
        if a.dtype() != DType::F32 && (self.row_scales.is_some() || exact_on(a)) {
            return self
                .forward_raw(&a.to_dtype(DType::F32)?)?
                .to_dtype(a.dtype());
        }
        self.stats.process(a)?;
        #[cfg(feature = "cuda")]
        if let Some(out) = self.cuda_forward(a)? {
            return self.add_bias(out);
        }
        #[cfg(feature = "metal")]
        if let Some(out) = self.metal_forward(a)? {
            return self.add_bias(out);
        }
        if let RawStorage::Vulkan { weight, .. } = &self.w.storage
            && a.device().is_vulkan()
            && weight.dims().0 == 1
        {
            let out = weight.matmul(a)?.to_dtype(a.dtype())?;
            return self.add_bias(out);
        }
        if let Some(out) = self.cpu_forward(a)? {
            return self.add_bias(out);
        }
        let w = self.w.dequantize(a.device())?.to_dtype(a.dtype())?;
        let out = inference_tensor::nn::Module::forward(&Linear::new(w, None), a)?;
        self.add_bias(out)
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        (DType::F32, self.w.device())
    }

    fn plan_isq(&self, request: &crate::IsqRequest) -> Result<crate::IsqPlanParams> {
        Ok(crate::plan_weight_isq(
            DType::F32,
            self.w.device(),
            self.w.shape().dims().to_vec(),
            request,
            true,
        ))
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        let w = (self.dequantize_w()? + delta)?;
        Ok(Arc::new(crate::UnquantLinear::new(
            QuantMethodConfig::Unquantized(Linear::new(w, self.b.clone())),
        )?))
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        n_quantized: &AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        let Some(dtype) = dtype else {
            let b = self.b.as_ref().map(|b| b.to_device(&device)).transpose()?;
            let on_device =
                |scales: &Option<Tensor>| scales.as_ref().map(|s| s.to_device(&device)).transpose();
            return Ok(Arc::new(
                Self::new(self.w.to_device(&device)?, b)
                    .with_output_scale(self.scale)
                    .with_expert_scales(on_device(&self.expert_scales)?)
                    .with_row_scales(on_device(&self.row_scales)?),
            ));
        };
        let unquant = Arc::new(crate::UnquantLinear::new(QuantMethodConfig::Unquantized(
            Linear::new(self.dequantize_w()?, self.b.clone()),
        ))?) as Arc<dyn QuantMethod>;
        unquant.apply_isq(Some(dtype), device, n_quantized, imatrix_weight, guard)
    }

    fn has_bias(&self) -> bool {
        self.b.is_some()
    }
}

impl QuantizedSerde for GgufRawMatMul {
    fn name(&self) -> &'static str {
        "gguf-raw"
    }
    // MXFP4 (the layers a device without MXFP4Layer's kernels runs) writes MXFP4Layer's own UQFF
    fn isq_serde_supported(&self) -> bool {
        self.w.file_type() == GgufType::Mxfp4
    }
    fn uqff_type(&self) -> Option<IsqType> {
        self.isq_serde_supported().then_some(IsqType::MXFP4)
    }
    fn serialize_uqff(&self, prefix: &str, ty: IsqType) -> Result<Vec<crate::UqffTensor>> {
        if !self.isq_serde_supported() || self.scale.is_some() || self.expert_scales.is_some() {
            inference_tensor::bail!("`gguf-raw` does not support UQFF serialization for {ty}.");
        }
        let layer = crate::MXFP4Layer::from_gguf_blocks(
            &self.w.bytes()?,
            self.w.shape().dims(),
            self.b.clone(),
        )?;
        layer.serialize_uqff(prefix, ty)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // UE4M3 exponent 2 (2^-5), mantissa 0
    const NVFP4_TEST_SCALE: u8 = 0x10;
    // 2^(119 - 128) = 2^-9, MXFP4's halved scale
    const MXFP4_TEST_EXPONENT: u8 = 119;

    // Blocks and expected values from gguf-py's IQ dequantizers (tests/fixtures/gguf_iq/make_goldens.py).
    const GOLDENS: &str = include_str!("../../tests/fixtures/gguf_iq/goldens.json");
    // Rows and values from ik_llama.cpp's reference dequantizers (tests/fixtures/gguf_ik/make_goldens.py).
    const IK_GOLDENS: &str = include_str!("../../tests/fixtures/gguf_ik/goldens.json");

    #[derive(inference_json::FromJson)]
    struct Golden {
        ty: String,
        // ik goldens are rows of this many elements
        #[serde(default)]
        cols: Option<usize>,
        // Set where the reference computes values our kernels' tables round
        #[serde(default)]
        tolerance: Option<f32>,
        bytes: Vec<u8>,
        values: Vec<f32>,
    }

    const IQ1_M_SCALE_WORDS: usize = 48;
    // 480 columns end IQ3_KT / IQ4_KT rows in seven 32-element tail sub-blocks, reaching both scale nibbles
    #[cfg(feature = "cuda")]
    const KT_TAIL_TYPES: [GgufType; 2] = [GgufType::Iq3Kt, GgufType::Iq4Kt];
    #[cfg(feature = "cuda")]
    const KT_TAIL_COLS: usize = 480;

    // Row-scaled rows: a small finite f32 or f16 row scale, then arbitrary block bytes.
    fn random_rows(ty: GgufType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
        if !ty.has_row_scale() {
            return random_blocks(ty, rows * cols / ty.block_size(), seed);
        }
        let row_bytes = ty.row_bytes(cols).expect("valid row-scaled row");
        let mut bytes = random_blocks(GgufType::Q8_0, (rows * row_bytes).div_ceil(34), seed);
        bytes.truncate(rows * row_bytes);
        for (i, row) in bytes.chunks_exact_mut(row_bytes).enumerate() {
            let scale = 0.0005 + 0.0002 * (i % 5) as f32;
            match ty.row_scale_bytes() {
                2 => row[..2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes()),
                _ => row[..4].copy_from_slice(&scale.to_le_bytes()),
            }
        }
        bytes
    }

    // Deterministic blocks with a small finite f16 scale; every other byte is arbitrary scale bits and indices.
    // Candle's types that an expert stack on CUDA holds as raw blocks in a tile order
    #[cfg(feature = "cuda")]
    const TILED_CANDLE_TYPES: [GgufType; 2] = [GgufType::Q8_0, GgufType::Q6K];
    const Q6K_TEST_D: usize = 208;
    // the K step of the prompt kernels (mmq_gguf.cuh's MMQ_ITER_K)
    #[cfg(feature = "cuda")]
    const MMQ_ITER_K: usize = 256;

    fn random_blocks(ty: GgufType, blocks: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u8
        };
        (0..blocks)
            .flat_map(|i| {
                let mut block = (0..ty.type_size()).map(|_| next()).collect::<Vec<_>>();
                let scale = half::f16::from_f32(0.002 + 0.001 * (i % 7) as f32).to_bits();
                if ty == GgufType::Iq1M {
                    // IQ1_M's f16 is the top nibble of each of the four u16 scale words
                    for k in 0..4 {
                        let at = IQ1_M_SCALE_WORDS + 2 * k;
                        let word = u16::from_le_bytes([block[at], block[at + 1]]) & 0x0FFF
                            | ((scale >> (4 * k)) & 0xF) << 12;
                        block[at..at + 2].copy_from_slice(&word.to_le_bytes());
                    }
                } else if ty == GgufType::Mxfp4 {
                    // E8M0 scales of 2^-9 to 2^-6 (halved), the order of the others' f16 scales
                    block[0] = MXFP4_TEST_EXPONENT + (i % 4) as u8;
                } else if ty.scale_ends_block() {
                    // the ternary blocks close with their f16 scale
                    let at = block.len() - 2;
                    block[at..].copy_from_slice(&scale.to_le_bytes());
                } else if ty == GgufType::Q6K {
                    // Q6_K's f16 `d` closes the block, after the int8 sub-block scales
                    block[Q6K_TEST_D..].copy_from_slice(&scale.to_le_bytes());
                } else if ty == GgufType::Nvfp4 {
                    // UE4M3 scales of 2^-5 times 1 to 1.875, halved: the order of the others' f16 scales
                    for (k, scale) in block[..NVFP4_SCALES].iter_mut().enumerate() {
                        *scale = NVFP4_TEST_SCALE + ((i + k) % 8) as u8;
                    }
                } else {
                    block[..2].copy_from_slice(&scale.to_le_bytes());
                }
                block
            })
            .collect()
    }

    // The CPU and whichever GPUs this build and machine have
    // Metal has no Agention kernel
    fn has_gpu_kernels(ty: GgufType) -> bool {
        !ty.is_agention() || !cfg!(feature = "metal")
    }

    fn devices() -> Vec<Device> {
        std::iter::once(Device::Cpu)
            .chain(Device::new_cuda(0).ok().filter(|_| cfg!(feature = "cuda")))
            .chain(
                Device::new_metal(0)
                    .ok()
                    .filter(|_| cfg!(feature = "metal")),
            )
            .collect()
    }

    #[cfg(any(feature = "cuda", feature = "metal"))]
    fn cosine(a: &Tensor, b: &Tensor) -> Result<f32> {
        let (a, b) = (
            a.flatten_all()?.to_dtype(DType::F32)?,
            b.flatten_all()?.to_dtype(DType::F32)?,
        );
        let dot = (&a * &b)?.sum_all()?.to_scalar::<f32>()?;
        let norms =
            (a.sqr()?.sum_all()?.sqrt()? * b.sqr()?.sum_all()?.sqrt()?)?.to_scalar::<f32>()?;
        Ok(dot / norms)
    }

    #[cfg(feature = "cuda")]
    inference_tensor::gpu_cases!(
        cuda_cases,
        [
            cuda_dequantization_matches_the_cpu,
            cuda_nvfp4_scales_decode_as_the_cpu_for_every_byte,
            cuda_kernels_match_the_dequantized_weight,
            nvfp4_mmq_folds_each_scale_pair_into_one,
            grouped_mmq_reads_raw_expert_stacks,
            grouped_mmq_spans_experts_over_several_tiles,
            indexed_mmvq_matches_the_dequantized_experts,
            indexed_mmvq_applies_each_experts_scales,
            four_bit_kernels_differ_from_exact_products_by_int8_activations_alone,
            a_tall_q6k_weight_past_eight_rows_takes_mmq,
            row_major_tensor_core_matvecs_match_a_dense_matmul,
            tiled_iq4_ks_matches_the_row_major_weight,
            tiled_matvecs_share_one_inputs_quantized_activations,
            expert_stacks_tile_on_cuda_and_read_back_as_their_blocks,
            a_host_nvfp4_layer_moved_to_the_gpu_runs_as_gguf_blocks,
            a_host_nvfp4_expert_stack_moved_to_the_gpu_keeps_each_experts_scale
        ]
    );

    // a ModelOpt NVFP4 layer moved from the host onto a GPU without cuTile's NVFP4 (pre-Blackwell) runs as llama.cpp
    // NVFP4 blocks, matching its own dequantized weight and tensor scale
    #[cfg(feature = "cuda")]
    fn a_host_nvfp4_layer_moved_to_the_gpu_runs_as_gguf_blocks() -> Result<()> {
        use crate::{Nvfp4ActivationMode, Nvfp4Layer, Nvfp4LayerParts, QuantizeOntoGuard};
        const ROWS: usize = 48;
        const COLS: usize = 256;
        const TENSOR_SCALE: f32 = 0.5;
        let Ok(cuda) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        if !crate::nvfp4::reads_gguf_blocks(&cuda) {
            eprintln!("SKIP: cuTile runs NVFP4 on this device");
            return Ok(());
        }
        let codes = (0..ROWS * COLS / 2)
            .map(|i| (i * 37 % 251) as u8)
            .collect::<Vec<_>>();
        let scales = (0..ROWS * COLS / crate::NVFP4_BLOCK_SIZE)
            .map(|i| float8::F8E4M3::from_f32(0.25 + (i % 7) as f32 * 0.125))
            .collect::<Vec<_>>();
        let layer = Arc::new(Nvfp4Layer::from_parts(Nvfp4LayerParts {
            weight: Tensor::from_vec(codes, (ROWS, COLS / 2), &Device::Cpu)?,
            scales: Tensor::from_vec(scales, (ROWS, COLS / crate::NVFP4_BLOCK_SIZE), &Device::Cpu)?,
            global_scales: Tensor::full(TENSOR_SCALE, ROWS, &Device::Cpu)?,
            input_scale: None,
            activation: Nvfp4ActivationMode::None,
            bias: None,
            dtype: DType::BF16,
        })?);
        let weight = layer.dequantize_w()?.to_dtype(DType::F32)?;
        let moved = layer.apply_isq(
            None,
            cuda.clone(),
            &std::sync::atomic::AtomicUsize::new(0),
            None,
            QuantizeOntoGuard::new(),
        )?;
        assert_eq!(moved.weight_dims(), Some(vec![ROWS, COLS]));
        for batch in [1, 5] {
            let xs = Tensor::randn(0f32, 1f32, (batch, COLS), &Device::Cpu)?;
            let expected = xs.matmul(&weight.t()?)?;
            let actual = moved.forward(&xs.to_dtype(DType::BF16)?.to_device(&cuda)?)?;
            let similarity = cosine(&actual.to_device(&Device::Cpu)?, &expected)?;
            assert!(similarity > 0.999, "batch {batch}: cosine {similarity}");
        }
        Ok(())
    }

    // a ModelOpt expert stack moved off the host becomes one GGUF NVFP4 stack, each expert's tensor scale its own
    #[cfg(feature = "cuda")]
    fn a_host_nvfp4_expert_stack_moved_to_the_gpu_keeps_each_experts_scale() -> Result<()> {
        use crate::{Nvfp4ActivationMode, Nvfp4Layer, Nvfp4LayerParts, QuantizeOntoGuard};
        const ROWS: usize = 48;
        const COLS: usize = 256;
        const TENSOR_SCALES: [f32; 3] = [0.5, 0.125, 2.0];
        let Ok(cuda) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        if !crate::nvfp4::reads_gguf_blocks(&cuda) {
            eprintln!("SKIP: cuTile runs NVFP4 on this device");
            return Ok(());
        }
        let experts = TENSOR_SCALES.len();
        let codes = (0..experts * ROWS * COLS / 2)
            .map(|i| (i * 37 % 251) as u8)
            .collect::<Vec<_>>();
        let blocks = COLS / crate::NVFP4_BLOCK_SIZE;
        let scales = (0..experts * ROWS * blocks)
            .map(|i| float8::F8E4M3::from_f32(0.25 + (i % 7) as f32 * 0.125))
            .collect::<Vec<_>>();
        let layer = Arc::new(Nvfp4Layer::from_parts(Nvfp4LayerParts {
            weight: Tensor::from_vec(codes, (experts, ROWS, COLS / 2), &Device::Cpu)?,
            scales: Tensor::from_vec(scales, (experts, ROWS, blocks), &Device::Cpu)?,
            global_scales: Tensor::new(&TENSOR_SCALES, &Device::Cpu)?
                .unsqueeze(1)?
                .repeat((1, ROWS))?,
            input_scale: None,
            activation: Nvfp4ActivationMode::None,
            bias: None,
            dtype: DType::BF16,
        })?);
        let weight = layer.dequantize_w()?.to_dtype(DType::F32)?;
        let moved = layer.apply_isq(
            None,
            cuda.clone(),
            &std::sync::atomic::AtomicUsize::new(0),
            None,
            QuantizeOntoGuard::new(),
        )?;
        let moved = moved
            .dequantize_w()?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        assert_eq!(moved.dims(), weight.dims());
        let error = (moved - &weight)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert_eq!(error, 0.0);
        Ok(())
    }

    // the tiled form is CUDA's alone: read back and moved off the GPU, a stack is its GGUF blocks again
    #[cfg(feature = "cuda")]
    fn expert_stacks_tile_on_cuda_and_read_back_as_their_blocks() -> Result<()> {
        const DIMS: [usize; 3] = [3, 32, 512];
        let Ok(cuda) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        for (ty, tiled) in [
            (GgufType::Nvfp4, GgufType::Nvfp4Tiled),
            (GgufType::Q8_0, GgufType::Q8_0Tiled),
            (GgufType::Q6K, GgufType::Q6KTiled),
        ] {
            let bytes = random_rows(ty, DIMS[0] * DIMS[1], DIMS[2], 7);
            let stack = RawGgufTensor::new(ty, &DIMS, bytes.clone(), &cuda)?;
            assert_eq!((stack.ty, stack.file_type()), (tiled, ty));
            assert_eq!(stack.bytes()?, bytes, "{ty:?}");
            // the prompt kernels read a K tail's tiles for every row of the last group: zeros, not past the end
            let RawStorage::Cuda { blocks, len, .. } = &stack.storage else {
                unreachable!("on CUDA")
            };
            let tail = MMQ_ITER_K / ty.block_size() * ty.type_size();
            assert!(
                blocks.len() - len >= TILE_GROUP_ROWS * tail,
                "{ty:?} padding"
            );
            let cpu = stack.to_device(&Device::Cpu)?;
            assert_eq!((cpu.ty, cpu.bytes()?), (ty, bytes));
        }
        Ok(())
    }

    // Batches up to 8 take mmvq, larger ones mmq or IQ1_M's dense matmul; Q8_1 activations make it a cosine bound.
    #[cfg(feature = "cuda")]
    fn cuda_kernels_match_the_dequantized_weight() -> Result<()> {
        // An odd row count leaves the last mmvq row pair half empty
        const ROWS: usize = 63;
        // 288 columns leave IQ4_NL rows short of a whole mmq K tile, so the tail reads the padding
        const NL_COLS: usize = 288;
        // rows ending half way through an mmq K tile
        const AGENTION_COLS: usize = 384;
        const COLS: usize = 512;
        let Ok(cuda) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        for (ty, cols) in GgufType::RAW_BLOCKS
            .into_iter()
            .filter(|&ty| has_gpu_kernels(ty))
            .map(|ty| (ty, COLS))
            .chain([(GgufType::Iq4Nl, NL_COLS)])
            .chain([(GgufType::Tqk7, AGENTION_COLS)])
            .chain(KT_TAIL_TYPES.map(|ty| (ty, KT_TAIL_COLS)))
        {
            let bytes = random_rows(ty, ROWS, cols, 7);
            let cpu = RawGgufTensor::new(ty, &[ROWS, cols], bytes.clone(), &Device::Cpu)?;
            let gpu =
                GgufRawMatMul::new(RawGgufTensor::new(ty, &[ROWS, cols], bytes, &cuda)?, None);
            let weight = cpu.dequantize(&Device::Cpu)?;
            for batch in [1, 2, 3, 5, 8, 33] {
                let xs = Tensor::randn(0f32, 1f32, (batch, cols), &Device::Cpu)?;
                let expected = xs.matmul(&weight.t()?)?;
                for dtype in [DType::F32, DType::BF16, DType::F16] {
                    let actual = gpu.forward(&xs.to_dtype(dtype)?.to_device(&cuda)?)?;
                    let similarity = cosine(&actual.to_device(&Device::Cpu)?, &expected)?;
                    assert!(
                        similarity > 0.999,
                        "{ty:?} batch {batch} {dtype:?}: cosine {similarity}"
                    );
                }
            }
        }
        Ok(())
    }

    // NVFP4's mmq folds each pair of 16-wide scales into one per 32 (the smaller rounded to int8); its matvec keeps
    // them, so each row alone is the reference: equal pairs as unfolded, others to the rounding
    #[cfg(feature = "cuda")]
    fn nvfp4_mmq_folds_each_scale_pair_into_one() -> Result<()> {
        const ROWS: usize = 64;
        const COLS: usize = 512;
        const BATCH: usize = 33;
        // the two kernels apart unfolded (2.2e-4), and with the smaller scale of each pair rounded (3.3e-3)
        const MATVEC_ERROR: f32 = 5e-4;
        const FOLD_ERROR: f32 = 5e-3;
        let Ok(cuda) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let ty = GgufType::Nvfp4;
        let unequal = random_rows(ty, ROWS, COLS, 23);
        let mut equal = unequal.clone();
        for block in equal.chunks_exact_mut(ty.type_size()) {
            block[1] = block[0];
            block[3] = block[2];
        }
        let xs = Tensor::randn(0f32, 1f32, (BATCH, COLS), &cuda)?;
        let mut errors = Vec::new();
        for (bytes, bound) in [(equal, MATVEC_ERROR), (unequal, FOLD_ERROR)] {
            let gpu =
                GgufRawMatMul::new(RawGgufTensor::new(ty, &[ROWS, COLS], bytes, &cuda)?, None);
            let all = gpu.forward(&xs)?;
            let alone = (0..BATCH)
                .map(|t| gpu.forward(&xs.narrow(0, t, 1)?))
                .collect::<Result<Vec<_>>>()?;
            let alone = Tensor::cat(&alone, 0)?;
            let err = (&all - &alone)?
                .sqr()?
                .sum_all()?
                .sqrt()?
                .to_scalar::<f32>()?
                / alone.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
            errors.push((err, bound));
        }
        assert!(errors.iter().all(|&(err, bound)| err < bound), "{errors:?}");
        Ok(())
    }

    // The tiled layout's rows, padding group and uneven K splits (2560 columns over 16 warps) under every config
    #[cfg(feature = "cuda")]
    fn tiled_iq4_ks_matches_the_row_major_weight() -> Result<()> {
        const ROWS: usize = 63;
        let Ok(cuda) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let Device::Cuda(dev) = &cuda else {
            unreachable!()
        };
        if !super::super::fast_mmvq::tensor_core_capable(dev) {
            eprintln!("SKIP: no int8 tensor cores");
            return Ok(());
        }
        let ty = GgufType::Iq4Ks;
        for cols in [512, 2560] {
            let bytes = random_rows(ty, ROWS, cols, 11);
            let tiled = RawGgufTensor::tiled(&[ROWS, cols], &bytes, &cuda)?;
            assert_eq!(tiled.bytes()?, bytes);
            assert_eq!(tiled.to_device(&Device::Cpu)?.ty, ty);

            let weight = RawGgufTensor::new(ty, &[ROWS, cols], bytes, &Device::Cpu)?
                .dequantize(&Device::Cpu)?;
            let ids = Tensor::new(&[62u32, 0, 17, 17], &cuda)?;
            let rows = tiled.embedding(&ids)?.to_device(&Device::Cpu)?;
            let diff = (rows - weight.embedding(&ids.to_device(&Device::Cpu)?)?)?
                .abs()?
                .max_all()?;
            assert!(diff.to_scalar::<f32>()? < 1e-6);

            let gpu = GgufRawMatMul::new(tiled, None);
            // each 8 rows past the first take another activation half: 9, 12, 20 and 27 leave the last partial, 16, 24 and
            // 32 fill it, 33 is past the matvec
            for batch in [1, 2, 3, 5, 8, 9, 12, 16, 20, 24, 27, 32, 33] {
                let xs = Tensor::randn(0f32, 1f32, (batch, cols), &Device::Cpu)?;
                let expected = xs.matmul(&weight.t()?)?;
                for dtype in [DType::F32, DType::BF16, DType::F16] {
                    let xs = xs.to_dtype(dtype)?.to_device(&cuda)?;
                    let mut outputs = vec![gpu.forward(&xs)?];
                    if batch <= super::super::fast_mmvq::TILED_MAX_ROWS {
                        for cfg in 0..super::super::fast_mmvq::TILED_CONFIGS {
                            outputs.push(super::super::fast_mmvq::tiled_plain(&gpu.w, &xs, cfg)?);
                        }
                    }
                    for actual in outputs {
                        let similarity = cosine(&actual.to_device(&Device::Cpu)?, &expected)?;
                        assert!(
                            similarity > 0.999,
                            "{cols} cols batch {batch} {dtype:?}: cosine {similarity}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    // Row-major Q4_K / Q6_K through the tensor-core matvec: an odd superblock count leaves every other Q6_K row 2-byte
    // aligned, and 37 rows leave a partial 16-row group
    #[cfg(feature = "cuda")]
    fn row_major_tensor_core_matvecs_match_a_dense_matmul() -> Result<()> {
        const ROWS: usize = 37;
        let Ok(cuda) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let Device::Cuda(dev) = &cuda else {
            unreachable!()
        };
        if !super::super::fast_mmvq::tensor_core_capable(dev) {
            eprintln!("SKIP: no int8 tensor cores");
            return Ok(());
        }
        use inference_tensor::quantized::{GgmlDType, QStorage, QTensor};
        for ty in [GgmlDType::Q4K, GgmlDType::Q6K] {
            for cols in [768, 2560] {
                let dense = Tensor::randn(0f32, 1f32, (ROWS, cols), &Device::Cpu)?;
                let cpu = QTensor::quantize(&dense, ty)?;
                let weight = cpu.dequantize(&Device::Cpu)?;
                let storage = QStorage::from_data(cpu.data()?, &cuda, ty)?;
                let gpu = QTensor::new(storage, (ROWS, cols))?;
                for batch in 1..=super::super::fast_mmvq::TENSOR_CORE_MAX_ROWS {
                    let xs = Tensor::randn(0f32, 1f32, (batch, cols), &Device::Cpu)?;
                    let expected = xs.matmul(&weight.t()?)?;
                    for dtype in [DType::F32, DType::BF16, DType::F16] {
                        let xs = xs.to_dtype(dtype)?.to_device(&cuda)?;
                        for cfg in 0..super::super::fast_mmvq::TILED_CONFIGS {
                            let actual = super::super::fast_mmvq::tiled_plain(&gpu, &xs, cfg)?;
                            let similarity = cosine(&actual.to_device(&Device::Cpu)?, &expected)?;
                            assert!(
                                similarity > 0.9999,
                                "{ty:?} {cols} cols batch {batch} {dtype:?} cfg {cfg}: cosine {similarity}"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    // A Q6_K weight past the wide tensor-core matvec's rows (a vocabulary head) at 9-16 input rows: the dispatcher hands
    // it to MMQ rather than refusing it
    #[cfg(feature = "cuda")]
    fn a_tall_q6k_weight_past_eight_rows_takes_mmq() -> Result<()> {
        const ROWS: usize = 70_000;
        const COLS: usize = 256;
        const BATCH: usize = 12;
        let Ok(cuda) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        use inference_tensor::quantized::{GgmlDType, QStorage, QTensor};
        let dense = Tensor::randn(0f32, 1f32, (ROWS, COLS), &Device::Cpu)?;
        let cpu = QTensor::quantize(&dense, GgmlDType::Q6K)?;
        let weight = cpu.dequantize(&Device::Cpu)?;
        let gpu = QTensor::new(
            QStorage::from_data(cpu.data()?, &cuda, GgmlDType::Q6K)?,
            (ROWS, COLS),
        )?;
        assert!(super::super::fast_mmvq::prefers_mmvq(GgufType::Q6K, BATCH));
        let xs = Tensor::randn(0f32, 1f32, (BATCH, COLS), &Device::Cpu)?;
        let actual =
            super::super::fast_mmvq::plain(&gpu, &xs.to_dtype(DType::BF16)?.to_device(&cuda)?)?;
        let similarity = cosine(&actual.to_device(&Device::Cpu)?, &xs.matmul(&weight.t()?)?)?;
        assert!(similarity > 0.999, "cosine {similarity}");
        Ok(())
    }

    // Inside a shared-input scope back-to-back tiled matvecs on one input reuse its quantized activations; another input,
    // or the same one after the scope, quantizes again
    #[cfg(feature = "cuda")]
    fn tiled_matvecs_share_one_inputs_quantized_activations() -> Result<()> {
        const ROWS: usize = 64;
        const COLS: usize = 2560;
        // two activation halves, the second partial
        const BATCH: usize = 13;
        let Ok(cuda) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let Device::Cuda(dev) = &cuda else {
            unreachable!()
        };
        if !super::super::fast_mmvq::tensor_core_capable(dev) {
            eprintln!("SKIP: no int8 tensor cores");
            return Ok(());
        }
        let ty = GgufType::Iq4Ks;
        let layer = |seed| -> Result<(GgufRawMatMul, Tensor)> {
            let bytes = random_rows(ty, ROWS, COLS, seed);
            let weight = RawGgufTensor::new(ty, &[ROWS, COLS], bytes.clone(), &Device::Cpu)?
                .dequantize(&Device::Cpu)?;
            Ok((
                GgufRawMatMul::new(RawGgufTensor::tiled(&[ROWS, COLS], &bytes, &cuda)?, None),
                weight,
            ))
        };
        let ((gate, gate_w), (up, up_w)) = (layer(21)?, layer(22)?);
        let input = || Tensor::randn(0f32, 1f32, (BATCH, COLS), &Device::Cpu);
        let (a, b) = (input()?, input()?);
        let check = |actual: &Tensor, xs: &Tensor, weight: &Tensor| -> Result<()> {
            let similarity = cosine(&actual.to_device(&Device::Cpu)?, &xs.matmul(&weight.t()?)?)?;
            assert!(similarity > 0.999, "cosine {similarity}");
            Ok(())
        };
        let (a_gpu, b_gpu) = (
            a.to_dtype(DType::BF16)?.to_device(&cuda)?,
            b.to_dtype(DType::BF16)?.to_device(&cuda)?,
        );
        let tiled =
            |w: &GgufRawMatMul, xs: &Tensor| super::super::fast_mmvq::tiled_plain(&w.w, xs, 0);
        super::super::fast_mmvq::with_shared_input(|| {
            check(&tiled(&gate, &a_gpu)?, &a, &gate_w)?;
            check(&tiled(&up, &a_gpu)?, &a, &up_w)?;
            check(&tiled(&gate, &b_gpu)?, &b, &gate_w)?;
            check(&tiled(&up, &a_gpu)?, &a, &up_w)
        })?;
        check(&tiled(&up, &b_gpu)?, &b, &up_w)?;
        check(&tiled(&gate, &a_gpu)?, &a, &gate_w)?;
        Ok(())
    }

    inference_tensor::gpu_cases!(
        device_cases,
        [
            embedding_rows_match_the_dequantized_weight,
            expert_gather_matches_the_dequantized_stack
        ]
    );

    // Tied embeddings in ik's mixes are IQ*_K; one IQ4_NL row is less than the 256 elements its GPU dequantizer fills
    fn embedding_rows_match_the_dequantized_weight() -> Result<()> {
        const ROWS: usize = 40;
        const COLS: usize = 512;
        const NL_COLS: usize = 288;
        let ids = Tensor::new(&[[3u32, 0, 39], [17, 17, 8]], &Device::Cpu)?;
        let devices = devices();
        // 6 x 288 IQ4_NL elements leave the last of its 256-element super-blocks partly filled
        let cases = GgufType::RAW_BLOCKS
            .map(|ty| (ty, COLS))
            .into_iter()
            .chain([(GgufType::Iq4Nl, NL_COLS)]);
        for (ty, cols) in cases {
            let bytes = random_rows(ty, ROWS, cols, 5);
            let weight = RawGgufTensor::new(ty, &[ROWS, cols], bytes.clone(), &Device::Cpu)?;
            let expected = weight
                .dequantize(&Device::Cpu)?
                .embedding(&ids.flatten_all()?)?
                .reshape((2, 3, cols))?;
            for device in devices.iter().filter(|d| d.is_cpu() || has_gpu_kernels(ty)) {
                let weight = RawGgufTensor::new(ty, &[ROWS, cols], bytes.clone(), device)?;
                let actual = weight
                    .embedding(&ids.to_device(device)?)?
                    .to_device(&Device::Cpu)?;
                let diff = (actual - &expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(
                    diff < 1e-6,
                    "{ty:?} on {device:?}: embedding differs by {diff}"
                );
                #[cfg(feature = "cuda")]
                if let Some(mapped) = weight.to_mapped_host()? {
                    let from_host = mapped
                        .embedding(&ids.to_device(device)?)?
                        .to_device(&Device::Cpu)?;
                    let diff = (from_host - &expected)?
                        .abs()?
                        .max_all()?
                        .to_scalar::<f32>()?;
                    assert!(
                        diff < 1e-6,
                        "{ty:?} from mapped host memory differs by {diff}"
                    );
                }
                let empty = weight.embedding(&Tensor::zeros((0,), DType::U32, device)?)?;
                assert_eq!(empty.dims(), [0, cols]);
            }
            assert!(
                weight
                    .embedding(&Tensor::new(&[ROWS as u32], &Device::Cpu)?)
                    .is_err()
            );
        }
        Ok(())
    }

    // Relative to the largest output: IQ6_K's CUDA dequantizer rounds through its tables, the rest match exactly
    const GATHER_TOLERANCE: f32 = 1e-3;

    // Repeated experts, an unused one, and both input layouts: one input per token, or one per slot
    fn expert_gather_matches_the_dequantized_stack() -> Result<()> {
        const EXPERTS: usize = 5;
        const ROWS: usize = 16;
        const COLS: usize = 256;
        let ids = [[3u32, 0, 3], [1, 4, 0], [4, 4, 1], [0, 1, 3]];
        let (tokens, k) = (ids.len(), ids[0].len());
        let devices = devices();
        for ty in GgufType::RAW_BLOCKS {
            let bytes = random_rows(ty, EXPERTS * ROWS, COLS, 13);
            let stack =
                RawGgufTensor::new(ty, &[EXPERTS, ROWS, COLS], bytes.clone(), &Device::Cpu)?
                    .dequantize(&Device::Cpu)?;
            let shared = Tensor::randn(0f32, 1f32, (tokens, 1, COLS), &Device::Cpu)?;
            let per_slot = Tensor::randn(0f32, 1f32, (tokens, k, COLS), &Device::Cpu)?;
            for device in devices.iter().filter(|d| d.is_cpu() || has_gpu_kernels(ty)) {
                let layer = GgufRawMatMul::new(
                    RawGgufTensor::new(ty, &[EXPERTS, ROWS, COLS], bytes.clone(), device)?,
                    None,
                );
                let indices = Tensor::new(&ids, device)?;
                for (xs, per) in [(&shared, false), (&per_slot, true)] {
                    let actual = layer
                        .gather_forward(&xs.to_device(device)?, &indices)?
                        .to_device(&Device::Cpu)?;
                    assert_eq!(actual.dims(), [tokens, k, ROWS]);
                    for (t, row) in ids.iter().enumerate() {
                        for (j, &e) in row.iter().enumerate() {
                            let x = xs.get(t)?.get(if per { j } else { 0 })?;
                            let want = stack
                                .get(e as usize)?
                                .matmul(&x.unsqueeze(1)?)?
                                .squeeze(1)?;
                            let peak = want.abs()?.max_all()?.to_scalar::<f32>()?;
                            let diff = (actual.get(t)?.get(j)? - &want)?
                                .abs()?
                                .max_all()?
                                .to_scalar::<f32>()?;
                            assert!(
                                diff <= GATHER_TOLERANCE * peak,
                                "{ty:?} on {device:?} token {t} slot {j}: {diff} (peak {peak})"
                            );
                        }
                    }
                }
            }
        }
        assert!(
            RawGgufTensor::new(
                GgufType::Iq4Xs,
                &[2, 2, 2, 256],
                vec![0; 4 * 136],
                &Device::Cpu
            )
            .is_err()
        );
        Ok(())
    }

    // MoE prefill and raw-expert decode run grouped mmq over the stack; the gather path is the reference
    #[cfg(feature = "cuda")]
    fn grouped_mmq_reads_raw_expert_stacks() -> Result<()> {
        const EXPERTS: usize = 4;
        const ROWS: usize = 64;
        const COLS: usize = 512;
        let Ok(cuda) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let dev = cuda.as_cuda_device()?;
        let ids = [
            [2u32, 0],
            [3, 2],
            [0, 1],
            [2, 3],
            [1, 1],
            [3, 0],
            [2, 2],
            [0, 3],
            [1, 2],
        ];
        let (tokens, k) = (ids.len(), ids[0].len());
        let total = tokens * k;
        let indices = Tensor::new(&ids, &cuda)?;
        let flat = indices.flatten_all()?.contiguous()?;
        let (storage, _) = flat.storage_and_layout();
        let inference_tensor::Storage::Cuda(ids_cuda) = &*storage else {
            unreachable!()
        };
        let (bounds, sorted_tokens, sorted_sources) =
            crate::moe_dispatch_build(ids_cuda.as_cuda_slice::<u32>()?, total, EXPERTS, k, dev)?;
        let xs = Tensor::randn(0f32, 1f32, (tokens, COLS), &cuda)?.to_dtype(DType::BF16)?;
        for ty in GgufType::RAW_BLOCKS
            .into_iter()
            .chain(TILED_CANDLE_TYPES)
            .filter(|&ty| super::super::fast_mmq::supports_shape(ty, COLS))
        {
            let weight = RawGgufTensor::new(
                ty,
                &[EXPERTS, ROWS, COLS],
                random_rows(ty, EXPERTS * ROWS, COLS, 17),
                &cuda,
            )?;
            let grouped = super::super::fast_mmq::grouped(
                &weight,
                &xs,
                &sorted_sources,
                &sorted_tokens,
                &bounds,
                total,
                tokens,
                EXPERTS,
                dev,
            )?
            .reshape((tokens, k, ROWS))?;
            let gathered =
                GgufRawMatMul::new(weight, None).gather_forward(&xs.unsqueeze(1)?, &indices)?;
            let similarity = cosine(&grouped, &gathered)?;
            assert!(similarity > 0.999, "{ty:?}: cosine {similarity}");
        }
        Ok(())
    }

    // a prompt's experts each over several tiles of the width its average takes: every route as when its token runs
    // alone (one tile), to summation order, or to the requantization of the types that requantize past a width
    #[cfg(feature = "cuda")]
    fn grouped_mmq_spans_experts_over_several_tiles() -> Result<()> {
        const ROWS: usize = 64;
        const COLS: usize = 512;
        const TOKENS: usize = 40;
        const TOPK: usize = 2;
        // the same sums in other orders (stream-k splits K by the tiles), and the requantized weights' rounding
        const ORDER_ERROR: f32 = 1e-5;
        const REQUANT_ERROR: f32 = 1e-2;
        let Ok(cuda) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let dev = cuda.as_cuda_device()?;
        let xs = Tensor::randn(0f32, 1f32, (TOKENS, COLS), &cuda)?.to_dtype(DType::BF16)?;
        let mut failures = Vec::new();
        // 2 to 8 experts: averages of 40 to 10 routes, tiles of 40 to 16
        for experts in [2usize, 3, 4, 8] {
            // uneven loads: the first expert takes most tokens, so it spans the most tiles
            let routes = (0..TOKENS)
                .map(|t| {
                    let first = if t % 5 == 4 { experts - 1 } else { 0 };
                    // a token's routes are distinct experts
                    [
                        first as u32,
                        ((first + 1 + t % (experts - 1)) % experts) as u32,
                    ]
                })
                .collect::<Vec<_>>();
            let grouped =
                |weight: &RawGgufTensor, xs: &Tensor, ids: &[[u32; TOPK]]| -> Result<Tensor> {
                    let tokens = ids.len();
                    let flat = Tensor::from_iter(ids.iter().flatten().copied(), &cuda)?;
                    let (storage, _) = flat.storage_and_layout();
                    let inference_tensor::Storage::Cuda(ids_cuda) = &*storage else {
                        unreachable!()
                    };
                    let (bounds, sorted_tokens, sorted_sources) = crate::moe_dispatch_build(
                        ids_cuda.as_cuda_slice::<u32>()?,
                        tokens * TOPK,
                        experts,
                        TOPK,
                        dev,
                    )?;
                    super::super::fast_mmq::grouped(
                        weight,
                        xs,
                        &sorted_sources,
                        &sorted_tokens,
                        &bounds,
                        tokens * TOPK,
                        tokens,
                        experts,
                        dev,
                    )?
                    .reshape((tokens, TOPK, ROWS))
                };
            for ty in GgufType::RAW_BLOCKS
                .into_iter()
                .chain(TILED_CANDLE_TYPES)
                .filter(|&ty| super::super::fast_mmq::supports_shape(ty, COLS))
            {
                let weight = RawGgufTensor::new(
                    ty,
                    &[experts, ROWS, COLS],
                    random_rows(ty, experts * ROWS, COLS, 17),
                    &cuda,
                )?;
                let all = grouped(&weight, &xs, &routes)?;
                let alone = (0..TOKENS)
                    .map(|t| grouped(&weight, &xs.narrow(0, t, 1)?, &routes[t..t + 1]))
                    .collect::<Result<Vec<_>>>()?;
                let alone = Tensor::cat(&alone, 0)?;
                let err = (&all - &alone)?
                    .sqr()?
                    .sum_all()?
                    .sqrt()?
                    .to_scalar::<f32>()?
                    / alone.sqr()?.sum_all()?.sqrt()?.to_scalar::<f32>()?;
                let bound = if super::super::fast_mmq::requantizes_past_a_width(ty) {
                    REQUANT_ERROR
                } else {
                    ORDER_ERROR
                };
                if err >= bound {
                    failures.push(format!("{ty:?} over {experts} experts: {err}"));
                }
            }
        }
        assert!(failures.is_empty(), "{failures:?}");
        Ok(())
    }

    // MoE decode runs the expert-indexed matvec: every type it reads, and a trellis down row with a tail block
    // the GGUF kernels round activations to int8 as llama.cpp's do: with the same rounding, exact products match them
    #[cfg(feature = "cuda")]
    fn four_bit_kernels_differ_from_exact_products_by_int8_activations_alone() -> Result<()> {
        use super::super::fast_mmvq::{ExpertScales, moe_decode};
        const EXPERTS: usize = 4;
        const HIDDEN: usize = 512;
        const INTERMEDIATE: usize = 256;
        const TOKENS: usize = 33;
        const KERNEL_ERROR: f32 = 1e-5;
        const ROUNDING_ERROR: f32 = 1e-3;
        const GROUP: usize = 32;
        const INT8_MAX: f32 = 127.0;
        let Ok(cuda) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let cpu = &Device::Cpu;
        // seeded: a value on the edge between two int8 steps may round either way, 1e-4 of the output or more
        let normal = |rows: usize, seed: u32| -> Result<Tensor> {
            let mut state = seed;
            let mut uniform = move || {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 8) + 1) as f32 / (1u32 << 24) as f32
            };
            let values = (0..rows * HIDDEN)
                .map(|_| (-2.0 * uniform().ln()).sqrt() * (std::f32::consts::TAU * uniform()).cos())
                .collect::<Vec<_>>();
            Tensor::from_vec(values, (rows, HIDDEN), cpu)
        };
        let as_int8 = |xs: &Tensor, half_step: bool| -> Result<Tensor> {
            let mut values = xs.flatten_all()?.to_vec1::<f32>()?;
            for group in values.as_chunks_mut::<GROUP>().0 {
                let largest = group.iter().fold(0f32, |m, v| m.max(v.abs()));
                let (step, inverse) = (largest / INT8_MAX, INT8_MAX / largest);
                let stored = if half_step {
                    half::f16::from_f32(step).to_f32()
                } else {
                    step
                };
                for v in group {
                    // by the inverse, as the kernels do: a division rounds some values the other way
                    *v = (*v * inverse).round() * stored;
                }
            }
            Tensor::from_vec(values, xs.dims(), cpu)
        };
        let error = |actual: &Tensor, expected: &Tensor| -> Result<f32> {
            let actual = actual.to_device(cpu)?.to_dtype(DType::F32)?;
            let off = (actual - expected)?.sqr()?.sum_all()?.sqrt()?;
            (off / expected.sqr()?.sum_all()?.sqrt()?)?.to_scalar::<f32>()
        };
        for ty in [GgufType::Q4_0, GgufType::Mxfp4] {
            let mut errors = Vec::new();

            let bytes = random_rows(ty, INTERMEDIATE, HIDDEN, 7);
            let raw = RawGgufTensor::new(ty, &[INTERMEDIATE, HIDDEN], bytes, &cuda)?;
            let weight = raw.dequantize(cpu)?.t()?;
            let layer = GgufRawMatMul::new(raw, None);
            for tokens in [1, TOKENS] {
                let xs = normal(tokens, 17)?;
                let actual = layer.forward(&xs.to_device(&cuda)?)?;
                // MXFP4's prompt kernel alone keeps the activations' step in full precision
                let half_step = tokens == 1 || ty == GgufType::Q4_0;
                errors.push((
                    error(&actual, &as_int8(&xs, half_step)?.matmul(&weight)?)?,
                    error(&actual, &xs.matmul(&weight)?)?,
                ));
            }

            let stack = |rows, cols, seed| {
                let bytes = random_rows(ty, EXPERTS * rows, cols, seed);
                RawGgufTensor::new(ty, &[EXPERTS, rows, cols], bytes, &cuda)
            };
            let gate = stack(INTERMEDIATE, HIDDEN, 7)?;
            let up = stack(INTERMEDIATE, HIDDEN, 11)?;
            let down = stack(HIDDEN, INTERMEDIATE, 13)?;
            let xs = normal(EXPERTS, 19)?;
            let experts = Tensor::arange(0u32, EXPERTS as u32, &cuda)?.reshape((EXPERTS, 1))?;
            let silu = crate::MoeGlu::Act(crate::GluActivationType::Silu);
            let scales = ExpertScales::default();
            let actual = moe_decode(
                &gate,
                &up,
                &down,
                &xs.to_device(&cuda)?,
                &experts,
                1,
                silu,
                scales,
            )?;
            let run = |round: &dyn Fn(&Tensor) -> Result<Tensor>| -> Result<Tensor> {
                let project = |w: &RawGgufTensor, e: usize, x: &Tensor| {
                    round(x)?.matmul(&w.dequantize(cpu)?.get(e)?.t()?)
                };
                let rows = (0..EXPERTS).map(|e| {
                    let x = xs.narrow(0, e, 1)?;
                    let hidden = (project(&gate, e, &x)?.silu()? * project(&up, e, &x)?)?;
                    project(&down, e, &hidden)
                });
                Tensor::cat(&rows.collect::<Result<Vec<_>>>()?, 0)
            };
            let actual = actual.reshape((EXPERTS, HIDDEN))?;
            errors.push((
                error(&actual, &run(&|x| as_int8(x, true))?)?,
                error(&actual, &run(&|x| Ok(x.clone()))?)?,
            ));
            eprintln!(
                "{ty:?}: relative error with int8 activations, and against exact ones: {errors:?}"
            );
            assert!(
                errors
                    .iter()
                    .all(|&(kernel, exact)| kernel < KERNEL_ERROR && exact > ROUNDING_ERROR),
                "{ty:?}: {errors:?}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn indexed_mmvq_matches_the_dequantized_experts() -> Result<()> {
        use super::super::kernel::KernelWeight;
        use inference_tensor::quantized::{GgmlDType, QTensor};
        const EXPERTS: usize = 4;
        const HIDDEN: usize = 512;
        const INTERMEDIATE: usize = 256;
        // 5 whole 256-element blocks and a 128-element tail
        const TAIL_INTERMEDIATE: usize = 1408;
        const WIDE_TOKENS: usize = 32;
        let Ok(cuda) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        // tokens sharing an expert, a token routing to one twice, and more pairs on expert 2 than a group holds
        // and the widest step the tensor-core matvec takes (a 4-sequence verify), its pairs over several column chunks
        let wide = (0..WIDE_TOKENS as u32)
            .map(|t| [t % EXPERTS as u32, (t * 3 + 1) % EXPERTS as u32])
            .collect::<Vec<_>>();
        let routes: [&[[u32; 2]]; 4] = [
            &[[2, 0]],
            &[[3, 2], [1, 1], [0, 3]],
            &[[2, 2], [2, 1], [2, 2], [0, 2], [2, 2], [2, 3]],
            &wide,
        ];
        let check = |label: String, w: [&dyn KernelWeight; 3], dense: [Tensor; 3]| -> Result<()> {
            assert!(
                super::super::fast_mmvq::supports_moe(w[0], w[1], w[2]),
                "{label}"
            );
            for ids in routes {
                let (tokens, k) = (ids.len(), ids[0].len());
                let indices = Tensor::from_iter(ids.iter().flatten().copied(), &cuda)?
                    .reshape((tokens, k))?;
                let xs =
                    Tensor::randn(0f32, 1f32, (tokens, HIDDEN), &cuda)?.to_dtype(DType::BF16)?;
                let actual = super::super::fast_mmvq::moe_decode(
                    w[0],
                    w[1],
                    w[2],
                    &xs,
                    &indices,
                    k,
                    crate::MoeGlu::Act(crate::GluActivationType::Silu),
                    super::super::fast_mmvq::ExpertScales::default(),
                )?
                .to_device(&Device::Cpu)?;
                let xs = xs.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
                let mut expected = Vec::new();
                for (t, row) in ids.iter().enumerate() {
                    let x = xs.get(t)?.unsqueeze(1)?;
                    for &e in row {
                        let project = |m: &Tensor, v: &Tensor| m.get(e as usize)?.matmul(v);
                        let activated =
                            (project(&dense[0], &x)?.silu()? * project(&dense[1], &x)?)?;
                        expected.push(project(&dense[2], &activated)?.squeeze(1)?);
                    }
                }
                let similarity = cosine(&actual, &Tensor::stack(&expected, 0)?)?;
                assert!(
                    similarity > 0.999,
                    "{label} {tokens} tokens: cosine {similarity}"
                );
            }
            Ok(())
        };
        for ty in GgufType::RAW_BLOCKS.into_iter().chain(TILED_CANDLE_TYPES) {
            let intermediate = if ty.row_bytes(TAIL_INTERMEDIATE).is_some() && ty.is_trellis() {
                TAIL_INTERMEDIATE
            } else {
                INTERMEDIATE
            };
            let stack = |rows, cols, seed| {
                RawGgufTensor::new(
                    ty,
                    &[EXPERTS, rows, cols],
                    random_rows(ty, EXPERTS * rows, cols, seed),
                    &cuda,
                )
            };
            let w = [
                stack(intermediate, HIDDEN, 23)?,
                stack(intermediate, HIDDEN, 29)?,
                stack(HIDDEN, intermediate, 31)?,
            ];
            let dense = [0, 1, 2].map(|i| w[i].dequantize(&Device::Cpu));
            let [g, u, d] = dense;
            check(
                format!("{ty:?} x{intermediate}"),
                [&w[0], &w[1], &w[2]],
                [g?, u?, d?],
            )?;
        }
        for dtype in [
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
        ] {
            let stack = |rows, cols| -> Result<QTensor> {
                QTensor::quantize(
                    &Tensor::randn(0f32, 1f32, (EXPERTS, rows, cols), &cuda)?,
                    dtype,
                )
            };
            let w = [
                stack(INTERMEDIATE, HIDDEN)?,
                stack(INTERMEDIATE, HIDDEN)?,
                stack(HIDDEN, INTERMEDIATE)?,
            ];
            let dense = [0, 1, 2].map(|i| w[i].dequantize(&Device::Cpu));
            let [g, u, d] = dense;
            check(format!("{dtype:?}"), [&w[0], &w[1], &w[2]], [g?, u?, d?])?;
        }
        Ok(())
    }

    // every UE4M3 scale byte (the sign bit, subnormals and 0x7F's zero among them) decodes on the GPU exactly as on
    // the CPU
    #[cfg(feature = "cuda")]
    fn cuda_nvfp4_scales_decode_as_the_cpu_for_every_byte() -> Result<()> {
        let Ok(cuda) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let ty = GgufType::Nvfp4;
        let (scales_per_block, blocks) = (4, 64);
        let bytes = (0..blocks)
            .flat_map(|b| {
                let scales = (0..scales_per_block).map(move |i| (b * scales_per_block + i) as u8);
                // every code of both nibbles
                let qs = (0..32).map(|j| (j * 17 % 256) as u8);
                scales.chain(qs)
            })
            .collect::<Vec<_>>();
        let cols = blocks * ty.block_size();
        let expected = RawGgufTensor::new(ty, &[1, cols], bytes.clone(), &Device::Cpu)?
            .dequantize(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let gpu = RawGgufTensor::new(ty, &[1, cols], bytes, &cuda)?;
        let actual = super::super::fast_mmvq::dequantize(&gpu, DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(a.to_bits(), e.to_bits(), "value {i}: {a} against {e}");
        }
        Ok(())
    }

    // an NVFP4 stack's per-expert scales, applied in the matvec: the gate's and up's before the activation, fused or
    // not, and the softcapped SwiGLU fused
    #[cfg(feature = "cuda")]
    fn indexed_mmvq_applies_each_experts_scales() -> Result<()> {
        use super::super::fast_mmvq::{ExpertScales, moe_decode, moe_decode_gated};
        const EXPERTS: usize = 4;
        const HIDDEN: usize = 512;
        const INTERMEDIATE: usize = 256;
        let Ok(cuda) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let ty = GgufType::Nvfp4;
        let stack = |rows, cols, seed| {
            RawGgufTensor::new(
                ty,
                &[EXPERTS, rows, cols],
                random_rows(ty, EXPERTS * rows, cols, seed),
                &cuda,
            )
        };
        let w = [
            stack(INTERMEDIATE, HIDDEN, 23)?,
            stack(INTERMEDIATE, HIDDEN, 29)?,
            stack(HIDDEN, INTERMEDIATE, 31)?,
        ];
        let factors = [
            [0.5f32, 2.0, 0.25, 1.5],
            [3.0, 0.75, 1.25, 0.125],
            [0.2, 4.0, 1.0, 0.6],
        ];
        let [sg, su, sd] = [0, 1, 2].map(|i| Tensor::new(&factors[i], &cuda));
        let (sg, su, sd) = (sg?, su?, sd?);
        let scales = ExpertScales {
            gate: Some(&sg),
            up: Some(&su),
            down: Some(&sd),
            down_rotation: None,
        };
        let dense = [0, 1, 2].map(|i| w[i].dequantize(&Device::Cpu));
        let [g, u, d] = dense;
        let (g, u, d) = (g?, u?, d?);
        let ids: &[[u32; 2]] = &[[3, 1], [0, 3], [2, 2]];
        let (tokens, k) = (ids.len(), ids[0].len());
        let indices =
            Tensor::from_iter(ids.iter().flatten().copied(), &cuda)?.reshape((tokens, k))?;
        let xs = Tensor::randn(0f32, 1f32, (tokens, HIDDEN), &cuda)?.to_dtype(DType::BF16)?;
        let x_cpu = xs.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
        // the softcapped SwiGLU's caps, small enough that the matvec's outputs reach them
        const GATE_CAP: f32 = 1.5;
        const UP_CAP: f32 = 2.0;
        let softcapped = |g: &Tensor, u: &Tensor| -> Result<Tensor> {
            let cap = |x: &Tensor, c: f32| -> Result<Tensor> {
                x.affine(1.0 / f64::from(c), 0.)?
                    .tanh()?
                    .affine(f64::from(c), 0.)
            };
            cap(g, GATE_CAP)? * inference_tensor::nn::ops::sigmoid(g)? * cap(u, UP_CAP)?
        };
        let reference = |act: &dyn Fn(&Tensor, &Tensor) -> Result<Tensor>| -> Result<Tensor> {
            let mut expected = Vec::new();
            for (t, row) in ids.iter().enumerate() {
                let x = x_cpu.get(t)?.unsqueeze(1)?;
                for &e in row {
                    let e = e as usize;
                    let project = |m: &Tensor, v: &Tensor, f: &[f32; 4]| -> Result<Tensor> {
                        m.get(e)?.matmul(v)?.affine(f64::from(f[e]), 0.)
                    };
                    let activated = act(
                        &project(&g, &x, &factors[0])?,
                        &project(&u, &x, &factors[1])?,
                    )?;
                    expected.push(project(&d, &activated, &factors[2])?.squeeze(1)?);
                }
            }
            Tensor::stack(&expected, 0)
        };
        let expected = reference(&|g, u| g.silu()? * u)?;
        let expected_softcapped = reference(&softcapped)?;
        let fused = moe_decode(
            &w[0],
            &w[1],
            &w[2],
            &xs,
            &indices,
            k,
            crate::MoeGlu::Act(crate::GluActivationType::Silu),
            scales,
        )?
        .to_device(&Device::Cpu)?;
        let apart = moe_decode_gated(
            &w[0],
            &w[1],
            &w[2],
            &xs,
            &indices,
            k,
            &|g, u| g.silu()? * u,
            scales,
        )?
        .to_device(&Device::Cpu)?;
        let fused_softcapped = moe_decode(
            &w[0],
            &w[1],
            &w[2],
            &xs,
            &indices,
            k,
            crate::MoeGlu::SoftcapSilu {
                gate_cap: GATE_CAP,
                up_cap: UP_CAP,
            },
            scales,
        )?
        .to_device(&Device::Cpu)?;
        let similarity = cosine(&fused_softcapped, &expected_softcapped)?;
        assert!(similarity > 0.999, "fused softcapped: cosine {similarity}");
        for (label, actual) in [("fused", fused), ("apart", apart)] {
            let similarity = cosine(&actual, &expected)?;
            assert!(similarity > 0.999, "{label}: cosine {similarity}");
            let ratio = (actual.sqr()?.sum_all()?.to_scalar::<f32>()?
                / expected.sqr()?.sum_all()?.to_scalar::<f32>()?)
            .sqrt();
            assert!((ratio - 1.0).abs() < 0.02, "{label}: norm ratio {ratio}");
        }
        Ok(())
    }

    // A host dequant in an embedding lookup breaks the decode CUDA graph, so every raw type needs a GPU dequantizer
    #[cfg(feature = "cuda")]
    #[test]
    fn every_raw_type_dequantizes_on_the_gpu() {
        for ty in GgufType::RAW_BLOCKS
            .into_iter()
            .filter(|&ty| has_gpu_kernels(ty))
        {
            assert!(
                super::super::fast_mmvq::can_dequantize(ty, DType::F32),
                "{ty:?}"
            );
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_dequantization_matches_the_cpu() -> Result<()> {
        const ROWS: usize = 16;
        const COLS: usize = 512;
        let Ok(cuda) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let cases = GgufType::RAW_BLOCKS
            .into_iter()
            .filter(|&ty| has_gpu_kernels(ty))
            .map(|ty| (ty, COLS))
            .chain(KT_TAIL_TYPES.map(|ty| (ty, KT_TAIL_COLS)));
        for (ty, cols) in cases {
            let bytes = random_rows(ty, ROWS, cols, 11);
            let expected = RawGgufTensor::new(ty, &[ROWS, cols], bytes.clone(), &Device::Cpu)?
                .dequantize(&Device::Cpu)?;
            let peak = expected.abs()?.max_all()?.to_scalar::<f32>()?;
            let gpu = RawGgufTensor::new(ty, &[ROWS, cols], bytes, &cuda)?;
            // One rounding step of the target dtype, relative to the largest value
            for (dtype, tolerance) in [(DType::F32, 1e-6), (DType::F16, 1e-3), (DType::BF16, 8e-3)]
            {
                let actual = super::super::fast_mmvq::dequantize(&gpu, dtype)?
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?;
                let rounded = expected.to_dtype(dtype)?.to_dtype(DType::F32)?;
                let diff = (actual - rounded)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(
                    diff <= tolerance * peak,
                    "{ty:?} [{ROWS}, {cols}] CUDA dequantization to {dtype:?} differs by {diff} (peak {peak})"
                );
            }
        }
        Ok(())
    }

    // Rows the kernels' 256-value steps do not divide, and one shorter than a step
    #[cfg(feature = "metal")]
    const PARTIAL_STEPS: [(GgufType, usize); 8] = [
        (GgufType::Mxfp4, 288),
        (GgufType::Mxfp4, 32),
        (GgufType::Q1_0, 384),
        (GgufType::Q1_0, 128),
        (GgufType::Q2_0, 320),
        (GgufType::Q2_0, 64),
        (GgufType::Ptq1_0, 384),
        (GgufType::Ptq1_0, 128),
    ];

    // Batches up to 8 take the matvec, larger ones a dequantized dense matmul; activations stay in their dtype
    #[cfg(feature = "metal")]
    #[test]
    fn metal_kernels_match_the_dequantized_weight() -> Result<()> {
        const ROWS: usize = 63;
        const NL_COLS: usize = 288;
        const COLS: usize = 512;
        // F32 sums the same products in another order
        const F32_TOLERANCE: f32 = 1e-4;
        let metal = Device::new_metal(0)?;
        for (ty, cols) in GgufType::RAW_BLOCKS
            .into_iter()
            .filter(|&ty| has_gpu_kernels(ty))
            .map(|ty| (ty, COLS))
            .chain([(GgufType::Iq4Nl, NL_COLS)])
            .chain([GgufType::Iq3Kt, GgufType::Iq4Kt].map(|ty| (ty, 480)))
            .chain(PARTIAL_STEPS)
        {
            let bytes = random_rows(ty, ROWS, cols, 7);
            let cpu = RawGgufTensor::new(ty, &[ROWS, cols], bytes.clone(), &Device::Cpu)?;
            let gpu =
                GgufRawMatMul::new(RawGgufTensor::new(ty, &[ROWS, cols], bytes, &metal)?, None);
            let weight = cpu.dequantize(&Device::Cpu)?;
            for batch in [1, 2, 3, 5, 8, 33] {
                let xs = Tensor::randn(0f32, 1f32, (batch, cols), &Device::Cpu)?;
                let expected = xs.matmul(&weight.t()?)?;
                let peak = expected.abs()?.max_all()?.to_scalar::<f32>()?;
                for dtype in [DType::F32, DType::BF16, DType::F16] {
                    let actual = gpu
                        .forward(&xs.to_dtype(dtype)?.to_device(&metal)?)?
                        .to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?;
                    if dtype == DType::F32 {
                        let diff = (&actual - &expected)?
                            .abs()?
                            .max_all()?
                            .to_scalar::<f32>()?;
                        assert!(
                            diff <= F32_TOLERANCE * peak,
                            "{ty:?} batch {batch}: differs by {diff} (peak {peak})"
                        );
                    }
                    let similarity = cosine(&actual, &expected)?;
                    assert!(
                        similarity > 0.999,
                        "{ty:?} batch {batch} {dtype:?}: cosine {similarity}"
                    );
                }
            }
        }
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_dequantization_matches_the_cpu() -> Result<()> {
        const ROWS: usize = 16;
        const COLS: usize = 512;
        let metal = Device::new_metal(0)?;
        let cases = GgufType::RAW_BLOCKS
            .into_iter()
            .filter(|&ty| has_gpu_kernels(ty))
            .map(|ty| (ty, COLS))
            .chain([GgufType::Iq3Kt, GgufType::Iq4Kt].map(|ty| (ty, 480)))
            .chain(PARTIAL_STEPS);
        for (ty, cols) in cases {
            let bytes = random_rows(ty, ROWS, cols, 11);
            let expected = RawGgufTensor::new(ty, &[ROWS, cols], bytes.clone(), &Device::Cpu)?
                .dequantize(&Device::Cpu)?;
            let peak = expected.abs()?.max_all()?.to_scalar::<f32>()?;
            let gpu = RawGgufTensor::new(ty, &[ROWS, cols], bytes, &metal)?;
            // One rounding step of the target dtype, relative to the largest value
            for (dtype, tolerance) in [(DType::F32, 1e-6), (DType::F16, 1e-3), (DType::BF16, 8e-3)]
            {
                let actual = gpu
                    .metal_dequantize(dtype, None)?
                    .to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?;
                let rounded = expected.to_dtype(dtype)?.to_dtype(DType::F32)?;
                let diff = (actual - rounded)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(
                    diff <= tolerance * peak,
                    "{ty:?} [{ROWS}, {cols}] Metal dequantization to {dtype:?} differs by {diff} (peak {peak})"
                );
            }
            assert_eq!(gpu.bytes()?, gpu.to_device(&Device::Cpu)?.bytes()?);
            // as CUDA's gather: an id past the last row reads as zeros
            let past = gpu.embedding(&Tensor::new(&[0u32, ROWS as u32], &metal)?)?;
            let past = past.get(1)?.abs()?.max_all()?.to_scalar::<f32>()?;
            assert_eq!(past, 0.0, "{ty:?}");
            // the same rows as a stack of experts
            let bytes = random_rows(ty, ROWS, cols, 11);
            let stack = [2, ROWS / 2, cols];
            let ids = [1u32, 0, 1];
            let host = RawGgufTensor::new(ty, &stack, bytes.clone(), &Device::Cpu)?;
            let stacked = RawGgufTensor::new(ty, &stack, bytes, &metal)?;
            for dtype in [DType::F32, DType::F16, DType::BF16] {
                let got = stacked.experts(&ids, dtype)?;
                assert_eq!(got.dtype(), dtype);
                // both round the F32 value once
                let full = stacked.experts(&ids, DType::F32)?.to_device(&Device::Cpu)?;
                let got = got.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
                let once = full.to_dtype(dtype)?.to_dtype(DType::F32)?;
                let diff = (got - once)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(diff <= 1e-3 * peak, "{ty:?} experts as {dtype:?}: {diff}");
                let diff = (full - host.experts(&ids, DType::F32)?)?;
                let diff = diff.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(diff <= 1e-6 * peak, "{ty:?} experts: {diff}");
            }
        }
        Ok(())
    }

    // Over the rows, each byte of a block takes every value, under scales from zero to the largest
    #[cfg(feature = "metal")]
    #[test]
    fn metal_reads_every_low_bit_byte_in_every_place_as_the_cpu() -> Result<()> {
        const BYTES: usize = 256;
        const COLS: usize = 768;
        // odd, so the bytes of a row differ
        const BYTE_STEP: usize = 37;
        const SCALES: [half::f16; 6] = [
            half::f16::ONE,
            half::f16::ZERO,
            half::f16::MAX,
            half::f16::MIN,
            half::f16::MIN_POSITIVE_SUBNORMAL,
            half::f16::from_f32_const(0.0137),
        ];
        let metal = Device::new_metal(0)?;
        let one_hot = Tensor::eye(COLS, DType::F32, &metal)?;
        for ty in [
            GgufType::Q1_0,
            GgufType::Q2_0,
            GgufType::Tq1_0,
            GgufType::Tq2_0,
            GgufType::Ptq1_0,
        ] {
            let size = ty.type_size();
            let blocks = COLS / ty.block_size();
            let bytes = (0..BYTES * blocks)
                .flat_map(|at| {
                    let (row, block) = (at / blocks, at % blocks);
                    let byte = |i: usize| (row + i * BYTE_STEP) as u8;
                    let mut bytes = (0..size).map(byte).collect::<Vec<_>>();
                    let scale = if ty.scale_ends_block() { size - 2 } else { 0 };
                    bytes[scale..scale + 2]
                        .copy_from_slice(&SCALES[(row + block) % SCALES.len()].to_le_bytes());
                    bytes
                })
                .collect::<Vec<_>>();
            let expected = dequantize_rows(ty, COLS, &bytes)?;
            let weight = RawGgufTensor::new(ty, &[BYTES, COLS], bytes, &metal)?;
            let read = weight.dequantize(&metal)?.flatten_all()?.to_vec1::<f32>()?;
            assert!(read == expected, "{ty:?} dequantized");
            let batches = (0..COLS)
                .step_by(crate::metal_kernels::GGUF_RAW_MV_MAX_BATCH)
                .map(|at| {
                    let batch = crate::metal_kernels::GGUF_RAW_MV_MAX_BATCH;
                    weight.metal_matvec(&one_hot.narrow(0, at, batch)?)
                })
                .collect::<Result<Vec<_>>>()?;
            let columns = Tensor::cat(&batches, 0)?.t()?.flatten_all()?;
            assert!(columns.to_vec1::<f32>()? == expected, "{ty:?} multiplied");
        }
        Ok(())
    }

    // A dense 8B's projection beside the types nearest in size: a decode step, a verify batch and the prompt's dequantize
    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "a benchmark"]
    fn metal_low_bit_kernel_times() -> Result<()> {
        const DIM: usize = 4096;
        const LAUNCHES: u32 = 50;
        let metal = Device::new_metal(0)?;
        let timed = |launch: &dyn Fn() -> Result<Tensor>| -> Result<f64> {
            let round = || -> Result<f64> {
                let start = std::time::Instant::now();
                for _ in 0..LAUNCHES {
                    launch()?;
                }
                metal.synchronize()?;
                Ok((start.elapsed() / LAUNCHES).as_secs_f64() * 1e3)
            };
            // the first round brings the GPU up to speed
            round()?;
            round()
        };
        for ty in [
            GgufType::Iq1S,
            GgufType::Iq2Xxs,
            GgufType::Iq2K,
            GgufType::Q1_0,
            GgufType::Q2_0,
            GgufType::Tq1_0,
            GgufType::Tq2_0,
            GgufType::Ptq1_0,
        ] {
            let bytes = random_rows(ty, DIM, DIM, 3);
            let mib = bytes.len() as f64 / f64::from(1 << 20);
            let weight = RawGgufTensor::new(ty, &[DIM, DIM], bytes, &metal)?;
            let [one, eight] = [1, 8].map(|batch| {
                let x = Tensor::randn(0f32, 1f32, (batch, DIM), &metal)?.to_dtype(DType::BF16)?;
                timed(&|| weight.metal_matvec(&x))
            });
            let dense = timed(&|| weight.metal_dequantize(DType::BF16, None))?;
            println!(
                "{ty:?} {mib:.1} MiB: 1 row {:.3} ms, 8 rows {:.3} ms, dequantize {dense:.3} ms",
                one?, eight?
            );
        }
        Ok(())
    }

    #[test]
    fn dequantization_matches_the_references() -> Result<()> {
        let mut goldens: Vec<Golden> =
            serde_json::from_str(GOLDENS).map_err(inference_tensor::Error::wrap)?;
        goldens.extend(
            serde_json::from_str::<Vec<Golden>>(IK_GOLDENS)
                .map_err(inference_tensor::Error::wrap)?,
        );
        assert!(!goldens.is_empty());
        for golden in goldens {
            let ty = GgufType::RAW_BLOCKS
                .into_iter()
                .find(|ty| {
                    format!("{ty:?}").to_uppercase().replace('_', "") == golden.ty.replace('_', "")
                })
                .unwrap_or_else(|| panic!("unexpected golden type {}", golden.ty));
            let cols = golden.cols.unwrap_or(golden.values.len());
            let values = dequantize_rows(ty, cols, &golden.bytes)?;
            match golden.tolerance {
                Some(tolerance) => {
                    let peak = golden.values.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let diff = values
                        .iter()
                        .zip(&golden.values)
                        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                    assert!(
                        diff <= tolerance * peak,
                        "{ty:?}: differs by {diff} (peak {peak})"
                    );
                }
                None => assert_eq!(values, golden.values, "{ty:?}"),
            }
        }
        Ok(())
    }

    #[test]
    fn moving_a_stack_keeps_its_output_and_expert_scales() -> Result<()> {
        let (experts, rows, cols) = (2, 2, 32);
        let ty = GgufType::Q8_0;
        let bytes = random_blocks(ty, experts * rows * cols / ty.block_size(), 7);
        let w = RawGgufTensor::new(ty, &[experts, rows, cols], bytes, &Device::Cpu)?;
        let scales = Tensor::new(&[0.5f32, 3.0], &Device::Cpu)?;
        let layer = Arc::new(
            GgufRawMatMul::new(w, None)
                .with_output_scale(Some(2.0))
                .with_expert_scales(Some(scales)),
        );
        let before = layer.dequantize_w()?;
        let moved = layer.apply_isq(
            None,
            Device::Cpu,
            &AtomicUsize::new(0),
            None,
            QuantizeOntoGuard::new(),
        )?;
        assert!(moved.expert_scales().is_some());
        let diff = (moved.dequantize_w()? - before)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(diff, 0.0);
        Ok(())
    }

    #[test]
    #[ignore = "requires downloaded real GGUF weights under /mnt/data/models"]
    fn real_tq_gguf_dequant_smoke() {
        let cases = [
            (
                "/mnt/data/models/bitnet-b1.58-2B-4T-tq2_0/bitnet-2b4t-tq2_0.gguf",
                "bitnet",
                "blk.0.attn_q.weight",
                GgufType::Tq2_0,
                2560usize,
            ),
            (
                "/mnt/data/models/maple-preview-GGUF/maple-preview-TQ1_0-head-Q4_K.gguf",
                "maple",
                "blk.0.attn_q.weight",
                GgufType::Tq1_0,
                2048usize,
            ),
        ];

        for (path, arch, tensor_name, expect_ty, cols) in cases {
            let archive = super::super::archive::GgufArchive::open_file(std::path::Path::new(path))
                .expect("open real GGUF");
            let meta_arch = archive
                .metadata_value("general.architecture")
                .expect("general.architecture")
                .to_string()
                .expect("string metadata");
            assert_eq!(meta_arch, arch);
            let entry = archive.tensor_info(tensor_name).expect("tensor info");
            assert_eq!(entry.dtype().gguf_type(), Some(expect_ty));
            let data = archive.tensor_data(tensor_name).expect("tensor data");
            let values = dequantize_rows(expect_ty, cols, data.bytes()).expect("dequantize_rows");
            assert_eq!(values.len(), cols * cols);
            assert!(values.iter().all(|v| v.is_finite()));
            let nonzero = values.iter().filter(|&&v| v != 0.0).count();
            assert!(nonzero > 0, "{path}: expected non-zero ternary weights");
            let max_abs = values.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
            assert!(max_abs > 0.0 && max_abs < 10.0, "{path}: max_abs={max_abs}");
            println!(
                "{arch}: dequantized {tensor_name} ({expect_ty:?}) -> {} values, {nonzero} nonzero, max_abs={max_abs:.6}",
                values.len()
            );
        }
    }
}

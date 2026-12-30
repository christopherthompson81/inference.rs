use super::k_quants::{BlockQ8_0, BlockQ8_1, BlockQ8K, QK_K, QK8_0};
use super::{GgmlDType, QStorage, as_t_slice};
use crate::MetalError;
use crate::backend::BackendStorage;
use crate::{D, DType, Layout, MetalDevice, MetalStorage, Result, Shape};
use candle_metal_kernels::metal::{Buffer, ComputeCommandEncoder};
use candle_metal_kernels::source::Source;
use candle_metal_kernels::{Output, set_params};
use half::f16;
use objc2_metal::MTLSize;
use std::sync::Arc;

// columns the matrix kernel reads in one step
const MAT_MAT_COLS: usize = 32;

// candle's matvec kernel for a type, and the rows and threads of its threadgroup
struct MatVecKernel {
    name: &'static str,
    rows: usize,
    threads: usize,
}

impl MatVecKernel {
    fn new(ty: GgmlDType) -> Option<Self> {
        let (name, rows, threads) = match ty {
            GgmlDType::Q4_0 => ("kernel_mul_mv_q4_0_f32", 8, 64),
            GgmlDType::Q4_1 => ("kernel_mul_mv_q4_1_f32", 8, 64),
            GgmlDType::Q5_0 => ("kernel_mul_mv_q5_0_f32", 8, 64),
            GgmlDType::Q5_1 => ("kernel_mul_mv_q5_1_f32", 8, 64),
            GgmlDType::Q8_0 => ("kernel_mul_mv_q8_0_f32", 8, 64),
            GgmlDType::Q2K => ("kernel_mul_mv_q2_K_f32", 8, 64),
            GgmlDType::Q3K => ("kernel_mul_mv_q3_K_f32", 4, 64),
            GgmlDType::Q4K => ("kernel_mul_mv_q4_K_f32", 4, 32),
            GgmlDType::Q5K => ("kernel_mul_mv_q5_K_f32", 4, 64),
            GgmlDType::Q6K => ("kernel_mul_mv_q6_K_f32", 2, 64),
            GgmlDType::F32
            | GgmlDType::F16
            | GgmlDType::BF16
            | GgmlDType::Q8_1
            | GgmlDType::Q8K => return None,
        };
        Some(Self {
            name,
            rows,
            threads,
        })
    }
}

// the blocks a type's buffer holds: no kernel reads Q8_1 or Q8K, whose values are Q8_0's under another block layout
fn kernel_dtype(dtype: GgmlDType) -> GgmlDType {
    match dtype {
        GgmlDType::Q8_1 | GgmlDType::Q8K => GgmlDType::Q8_0,
        dtype => dtype,
    }
}

pub struct QMetalStorage {
    dtype: GgmlDType,
    device: MetalDevice,
    buffer: Arc<Buffer>,
    // a Q8K weight's f32 scales, one a block, which its Q8_0 blocks round to f16
    q8k_scales: Vec<f32>,
}

impl QMetalStorage {
    pub fn zeros(device: &MetalDevice, elem_count: usize, dtype: GgmlDType) -> Result<Self> {
        let held = kernel_dtype(dtype);
        let size = elem_count * held.type_size() / held.block_size();
        let q8k_scales = match dtype {
            GgmlDType::Q8K => vec![0.; elem_count / QK_K],
            _ => vec![],
        };
        let buffer = device
            .new_buffer_builder()
            .with_zeros(size)
            .with_label("qstorage_zeros")
            .build()?;
        Ok(Self {
            buffer,
            device: device.clone(),
            dtype,
            q8k_scales,
        })
    }

    pub fn dtype(&self) -> GgmlDType {
        self.dtype
    }

    pub fn device(&self) -> &MetalDevice {
        &self.device
    }

    /// The type of the blocks in [`Self::buffer`], which differs from [`Self::dtype`] for Q8_1 and Q8K.
    pub fn kernel_dtype(&self) -> GgmlDType {
        kernel_dtype(self.dtype)
    }

    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    fn host_copy(&self) -> Result<Arc<Buffer>> {
        let buffer = self
            .device
            .new_buffer_builder()
            .with_size(self.buffer.length())
            .with_label("qstorage_host_copy")
            .build()?;
        {
            let mut blit = self.device.blit_command_encoder()?;
            blit.set_label("blit_to_cpu");
            blit.copy_from_buffer(&self.buffer, 0, &buffer, 0, self.buffer.length());
        }
        self.device.flush_and_wait_current()?;
        Ok(buffer)
    }

    fn store(&mut self, blocks: &QStorage) -> Result<()> {
        let device = crate::Device::Metal(self.device.clone());
        let QStorage::Metal(stored) = QStorage::from_data(blocks.data()?, &device, self.dtype)?
        else {
            unreachable!("loaded onto Metal")
        };
        *self = stored;
        Ok(())
    }

    pub fn dequantize(&self, elem_count: usize) -> Result<MetalStorage> {
        use crate::quantized::k_quants::GgmlType;

        let buffer = self.host_copy()?;
        let mut out = vec![0.0; elem_count];
        let block_len = elem_count / self.dtype.block_size();
        match self.dtype {
            GgmlDType::F32 => {
                let vec: Vec<f32> = read_to_vec(&buffer, block_len);
                f32::to_float(&vec, &mut out);
            }
            GgmlDType::F16 => {
                let vec: Vec<half::f16> = read_to_vec(&buffer, block_len);
                half::f16::to_float(&vec, &mut out);
            }
            GgmlDType::BF16 => {
                let vec: Vec<half::bf16> = read_to_vec(&buffer, block_len);
                half::bf16::to_float(&vec, &mut out);
            }
            GgmlDType::Q4_0 => {
                let vec: Vec<crate::quantized::BlockQ4_0> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ4_0::to_float(&vec, &mut out);
            }
            GgmlDType::Q4_1 => {
                let vec: Vec<crate::quantized::BlockQ4_1> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ4_1::to_float(&vec, &mut out);
            }
            GgmlDType::Q5_0 => {
                let vec: Vec<crate::quantized::BlockQ5_0> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ5_0::to_float(&vec, &mut out);
            }
            GgmlDType::Q5_1 => {
                let vec: Vec<crate::quantized::BlockQ5_1> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ5_1::to_float(&vec, &mut out);
            }
            GgmlDType::Q8_0 | GgmlDType::Q8_1 => {
                let vec: Vec<crate::quantized::BlockQ8_0> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ8_0::to_float(&vec, &mut out);
            }
            GgmlDType::Q2K => {
                let vec: Vec<crate::quantized::BlockQ2K> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ2K::to_float(&vec, &mut out);
            }
            GgmlDType::Q3K => {
                let vec: Vec<crate::quantized::BlockQ3K> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ3K::to_float(&vec, &mut out);
            }
            GgmlDType::Q4K => {
                let vec: Vec<crate::quantized::BlockQ4K> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ4K::to_float(&vec, &mut out);
            }
            GgmlDType::Q5K => {
                let vec: Vec<crate::quantized::BlockQ5K> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ5K::to_float(&vec, &mut out);
            }
            GgmlDType::Q6K => {
                let vec: Vec<crate::quantized::BlockQ6K> = read_to_vec(&buffer, block_len);
                crate::quantized::BlockQ6K::to_float(&vec, &mut out);
            }
            GgmlDType::Q8K => {
                let vec: Vec<BlockQ8_0> = read_to_vec(&buffer, elem_count / QK8_0);
                BlockQ8K::to_float(&q8k_from_q8_0(&vec, &self.q8k_scales), &mut out);
            }
        }

        let buffer = self
            .device
            .new_buffer_builder()
            .with_data(&out)
            .with_label("qstorage_dequantized")
            .build()?;
        Ok(MetalStorage::new(
            buffer,
            self.device.clone(),
            elem_count,
            DType::F32,
        ))
    }

    pub fn quantize(&mut self, src: &MetalStorage) -> Result<()> {
        // Quantization only happens on CPU for now.
        let src = src.to_cpu::<f32>()?;
        let elem_count = src.len();
        let src = crate::Storage::Cpu(crate::CpuStorage::F32(src));
        let mut qcpu_storage = crate::Device::Cpu.qzeros(elem_count, self.dtype)?;
        qcpu_storage.quantize(&src)?;
        self.store(&qcpu_storage)
    }

    pub fn quantize_imatrix(
        &mut self,
        src: &MetalStorage,
        imatrix_weights: &[f32],
        n_per_row: usize,
    ) -> Result<()> {
        // Quantization only happens on CPU for now.
        let src = src.to_cpu::<f32>()?;
        let elem_count = src.len();
        let src = crate::Storage::Cpu(crate::CpuStorage::F32(src));
        let mut qcpu_storage = crate::Device::Cpu.qzeros(elem_count, self.dtype)?;
        qcpu_storage.quantize_imatrix(&src, imatrix_weights, n_per_row)?;
        self.store(&qcpu_storage)
    }

    pub fn quantize_onto(&mut self, src: &crate::CpuStorage) -> Result<()> {
        // Quantization only happens on CPU for now.
        let elem_count = src.as_slice::<f32>()?.len();
        let mut qcpu_storage = crate::Device::Cpu.qzeros(elem_count, self.dtype)?;

        if let QStorage::Cpu(storage) = &mut qcpu_storage {
            storage.from_float(src.as_slice::<f32>()?);
        } else {
            unreachable!()
        }

        self.store(&qcpu_storage)
    }

    /// The bytes of its blocks as `dtype` stores them, which a file holds.
    pub fn storage_size_in_bytes(&self) -> usize {
        let held = self.kernel_dtype();
        let elem_count = self.buffer.length() / held.type_size() * held.block_size();
        elem_count / self.dtype.block_size() * self.dtype.type_size()
    }

    pub fn embedding(
        &self,
        rows: usize,
        hidden: usize,
        ids: &MetalStorage,
        ids_l: &Layout,
    ) -> Result<MetalStorage> {
        if ids.dtype() != DType::U32 {
            crate::bail!("quantized embedding expects u32 ids, got {:?}", ids.dtype())
        }
        if !ids_l.is_contiguous() {
            crate::bail!("quantized embedding requires contiguous ids")
        }
        if !hidden.is_multiple_of(self.dtype.block_size()) {
            crate::bail!(
                "quantized embedding hidden size {hidden} is not divisible by block size {}",
                self.dtype.block_size()
            )
        }
        let expected_size = rows * hidden * self.dtype.type_size() / self.dtype.block_size();
        if self.storage_size_in_bytes() != expected_size {
            crate::bail!(
                "quantized tensor has {} bytes, expected {expected_size}",
                self.storage_size_in_bytes()
            )
        }
        let held = self.kernel_dtype();
        let ids_len = ids_l.shape().elem_count();
        let device = self.device.clone();
        let dst = device
            .new_buffer_builder()
            .with_size_for(ids_len * hidden, DType::F32)
            .with_label("qembedding")
            .build()?;
        let encoder = device.command_encoder()?;
        candle_metal_kernels::call_quantized_get_rows(
            device.device(),
            &encoder,
            device.kernels(),
            held.into(),
            hidden,
            hidden * held.type_size() / held.block_size(),
            ids_len,
            &self.buffer,
            ids.buffer(),
            ids_l.start_offset() * DType::U32.size_in_bytes(),
            &dst,
        )
        .map_err(MetalError::from)?;
        Ok(MetalStorage::new(
            dst,
            device.clone(),
            ids_len * hidden,
            DType::F32,
        ))
    }

    pub fn fwd(
        &self,
        self_shape: &Shape,
        storage: &MetalStorage,
        layout: &crate::Layout,
    ) -> Result<(MetalStorage, Shape)> {
        if !layout.is_contiguous() {
            crate::bail!("input tensor is not contiguous {layout:?}")
        }
        let src_shape = layout.shape();
        // self is transposed so n is first then k.
        if src_shape.rank() < 2 {
            crate::bail!("input tensor has only one dimension {layout:?}")
        }
        let n = self_shape.dim(D::Minus2)?;
        let k = self_shape.dim(D::Minus1)?;
        let mut dst_shape = src_shape.dims().to_vec();

        if src_shape.rank() < self_shape.rank() {
            crate::bail!(
                "input rank ({}) must be >= weight rank ({})",
                src_shape.rank(),
                self_shape.rank()
            )
        }
        let last_k = dst_shape.pop().unwrap();
        if last_k != k {
            crate::bail!("input tensor {layout:?} incompatible with {:?}", self_shape)
        }
        if storage.dtype() != DType::F32 {
            crate::bail!("quantized matmul expects f32, got {:?}", storage.dtype())
        }
        dst_shape.push(n);
        let dst_shape = Shape::from(dst_shape);
        if let Some(weight) = self.dense_for(self_shape)? {
            let product = self.dense_matmul(weight, self_shape, storage, layout)?;
            return Ok((product, dst_shape));
        }
        let device = storage.device().clone();
        let dst = device
            .new_buffer_builder()
            .with_size_for(dst_shape.elem_count(), DType::F32)
            .with_label("qmatmul")
            .build()?;
        self.encode_matmul(self_shape, storage, layout, &dst_shape, &dst)?;
        let dst_storage = MetalStorage::new(dst, device, dst_shape.elem_count(), DType::F32);
        Ok((dst_storage, dst_shape))
    }

    // The matrix kernel rounds weights to 16 bits and reads its columns in whole steps: other float weights run dense.
    fn dense_for(&self, self_shape: &Shape) -> Result<Option<DType>> {
        let whole_steps = self_shape.dim(D::Minus1)?.is_multiple_of(MAT_MAT_COLS);
        Ok(match self.dtype {
            GgmlDType::F32 if self_shape.rank() == 2 || !whole_steps => Some(DType::F32),
            GgmlDType::F16 if !whole_steps => Some(DType::F16),
            GgmlDType::BF16 if !whole_steps => Some(DType::BF16),
            _ => None,
        })
    }

    fn dense_matmul(
        &self,
        dtype: DType,
        self_shape: &Shape,
        storage: &MetalStorage,
        layout: &Layout,
    ) -> Result<MetalStorage> {
        let (n, k) = self_shape.dims2()?;
        let vectors = layout.shape().elem_count() / k;
        let weight_l = Layout::contiguous((n, k));
        let weight = MetalStorage::new(self.buffer.clone(), self.device.clone(), n * k, dtype);
        let weight = if dtype == DType::F32 {
            weight
        } else {
            weight.to_dtype(&weight_l, DType::F32)?
        };
        let x_l = Layout::contiguous_with_offset((vectors, k), layout.start_offset());
        storage.matmul(
            &weight,
            (1, vectors, n, k),
            &x_l,
            &weight_l.transpose(0, 1)?,
        )
    }

    fn encode_matmul(
        &self,
        self_shape: &Shape,
        storage: &MetalStorage,
        layout: &Layout,
        dst_shape: &Shape,
        dst: &Buffer,
    ) -> Result<()> {
        let src = (
            storage.buffer(),
            layout.start_offset() * DType::F32.size_in_bytes(),
        );
        if let (Some(kernel), Ok((n, k)), 1) = (
            MatVecKernel::new(self.kernel_dtype()),
            self_shape.dims2(),
            layout.shape().dim(D::Minus2)?,
        ) && n >= kernel.rows
        {
            let vectors = dst_shape.elem_count() / n;
            return self.encode_mat_vec(&kernel, (vectors, n, k), src, dst);
        }
        self.encode_mat_mat(self_shape, layout.shape(), src, dst_shape, dst)
    }

    // The kernel computes whole groups of rows, so rows left over run as the weight's last full group.
    fn encode_mat_vec(
        &self,
        kernel: &MatVecKernel,
        (vectors, n, k): (usize, usize, usize),
        src: (&Buffer, usize),
        dst: &Buffer,
    ) -> Result<()> {
        let device = &self.device;
        let pipeline = device
            .kernels()
            .load_pipeline(device.device(), Source::Quantized, kernel.name)
            .map_err(MetalError::from)?;
        let held = self.kernel_dtype();
        let row_bytes = k / held.block_size() * held.type_size();
        let guard = device.command_encoder()?;
        let encoder: &ComputeCommandEncoder = guard.as_ref();
        let dispatch = |first_row: usize, groups: usize| {
            encoder.set_compute_pipeline_state(&pipeline);
            // ggml's names: ne sizes, nb byte strides (unread here), 0 the weight, 1 the vectors
            let (ne0, ne1) = (n as i64, vectors as i64);
            let (ne00, ne01, ne02) = (k as i64, n as i64, 1i64);
            let (ne10, ne11, ne12) = (k as i64, vectors as i64, 1i64);
            let (nb, r2, r3) = (0u64, 1u32, 1u32);
            set_params!(
                encoder,
                (
                    (&*self.buffer, first_row * row_bytes),
                    src,
                    Output::with_offset(dst, first_row * DType::F32.size_in_bytes()),
                    ne00,
                    ne01,
                    ne02,
                    nb,
                    nb,
                    nb,
                    ne10,
                    ne11,
                    ne12,
                    nb,
                    nb,
                    nb,
                    ne0,
                    ne1,
                    r2,
                    r3
                )
            );
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: groups,
                    height: vectors,
                    depth: 1,
                },
                MTLSize {
                    width: kernel.threads,
                    height: 1,
                    depth: 1,
                },
            );
        };
        dispatch(0, n / kernel.rows);
        if !n.is_multiple_of(kernel.rows) {
            dispatch(n - kernel.rows, 1);
        }
        Ok(())
    }

    fn encode_mat_mat(
        &self,
        self_shape: &Shape,
        src_shape: &Shape,
        (src, src_offset): (&Buffer, usize),
        dst_shape: &Shape,
        dst: &Buffer,
    ) -> Result<()> {
        if self_shape.rank() > 4 {
            crate::bail!("weight rank ({}) must be <= 4", self_shape.rank())
        }
        let src0_l = crate::Layout::contiguous(
            [vec![1; 4 - self_shape.rank()], self_shape.dims().to_vec()].concat(),
        );
        let held = self.kernel_dtype();
        let src0_stride = src0_l
            .stride()
            .iter()
            .map(|x| (*x as f32 * (held.type_size() as f32 / held.block_size() as f32)) as usize)
            .collect::<Vec<_>>();

        if src_shape.rank() > 4 {
            crate::bail!("weight rank ({}) must be <= 4", src_shape.rank())
        }
        let src1_l = crate::Layout::contiguous(
            [vec![1; 4 - src_shape.rank()], src_shape.dims().to_vec()].concat(),
        );

        let device = &self.device;
        let encoder = device.command_encoder()?;
        candle_metal_kernels::call_quantized_matmul_mm_t(
            device.device(),
            &encoder,
            device.kernels(),
            held.into(),
            src0_l.dims(),
            &src0_stride,
            &self.buffer,
            src1_l.dims(),
            &src1_l
                .stride()
                .iter()
                .map(|x| x * DType::F32.size_in_bytes())
                .collect::<Vec<_>>(),
            src,
            src_offset,
            dst_shape.dims(),
            0,
            dst,
        )
        .map_err(MetalError::from)?;
        Ok(())
    }

    pub fn data(&self) -> Result<Vec<u8>> {
        let buffer = self.host_copy()?;
        // the copy's buffer can be longer than the weight's
        let blocks = self.buffer.length() / size_of::<BlockQ8_0>();
        let q8_0 = || read_to_vec::<BlockQ8_0>(&buffer, blocks);
        Ok(match self.dtype {
            GgmlDType::Q8_1 => block_bytes(&q8_1_from_q8_0(&q8_0())).to_vec(),
            GgmlDType::Q8K => block_bytes(&q8k_from_q8_0(&q8_0(), &self.q8k_scales)).to_vec(),
            _ => read_to_vec::<u8>(&buffer, self.storage_size_in_bytes()),
        })
    }
}

pub fn load_quantized<T: super::GgmlType + Send + Sync + 'static>(
    device: &MetalDevice,
    data: &[T],
) -> Result<QStorage> {
    load_blocks(device, block_bytes(data), T::DTYPE)
}

fn load_blocks(device: &MetalDevice, data: &[u8], dtype: GgmlDType) -> Result<QStorage> {
    let q8k_scales = match dtype {
        GgmlDType::Q8K => as_t_slice::<BlockQ8K>(data).iter().map(|b| b.d).collect(),
        _ => vec![],
    };
    let converted = match dtype {
        GgmlDType::Q8_1 => Some(q8_0_from_q8_1(as_t_slice(data))),
        GgmlDType::Q8K => Some(q8_0_from_q8k(as_t_slice(data))),
        _ => None,
    };
    let held = converted.as_deref().map_or(data, block_bytes);
    let buffer = device
        .new_buffer_builder()
        .with_data(held)
        .with_label("qstorage_load_quantized")
        .build()?;
    Ok(QStorage::Metal(QMetalStorage {
        dtype,
        device: device.clone(),
        buffer,
        q8k_scales,
    }))
}

fn q8_0_from_q8_1(blocks: &[BlockQ8_1]) -> Vec<BlockQ8_0> {
    blocks
        .iter()
        .map(|block| BlockQ8_0 {
            d: block.d,
            qs: block.qs,
        })
        .collect()
}

// the scaled sum as `BlockQ8_1::from_float` rounds it
fn q8_1_from_q8_0(blocks: &[BlockQ8_0]) -> Vec<BlockQ8_1> {
    blocks
        .iter()
        .map(|block| {
            let sum: i32 = block.qs.iter().map(|&q| i32::from(q)).sum();
            BlockQ8_1 {
                d: block.d,
                s: f16::from_f32(sum as f32) * block.d,
                qs: block.qs,
            }
        })
        .collect()
}

fn q8_0_from_q8k(blocks: &[BlockQ8K]) -> Vec<BlockQ8_0> {
    blocks
        .iter()
        .flat_map(|block| {
            let d = f16::from_f32(block.d);
            let (runs, _) = block.qs.as_chunks::<QK8_0>();
            runs.iter().map(move |&qs| BlockQ8_0 { d, qs })
        })
        .collect()
}

fn q8k_from_q8_0(blocks: &[BlockQ8_0], scales: &[f32]) -> Vec<BlockQ8K> {
    let (runs, _) = blocks.as_chunks::<{ QK_K / QK8_0 }>();
    runs.iter()
        .zip(scales)
        .map(|(run, &d)| {
            let mut qs = [0; QK_K];
            for (to, from) in qs.as_chunks_mut::<QK8_0>().0.iter_mut().zip(run) {
                *to = from.qs;
            }
            let mut bsums = [0; QK_K / 16];
            for (sum, qs) in bsums.iter_mut().zip(qs.as_chunks::<16>().0) {
                *sum = qs.iter().map(|&q| i16::from(q)).sum();
            }
            BlockQ8K { d, qs, bsums }
        })
        .collect()
}

fn block_bytes<T: super::GgmlType>(blocks: &[T]) -> &[u8] {
    // SAFETY: a block is repr(C) with no padding
    unsafe { std::slice::from_raw_parts(blocks.as_ptr().cast(), size_of_val(blocks)) }
}

fn read_to_vec<T: Clone>(buffer: &Buffer, n: usize) -> Vec<T> {
    let ptr = buffer.contents() as *const T;
    assert!(!ptr.is_null());
    let slice = unsafe { std::slice::from_raw_parts(ptr, n) };
    slice.to_vec()
}

impl From<GgmlDType> for candle_metal_kernels::GgmlDType {
    fn from(value: GgmlDType) -> Self {
        match value {
            GgmlDType::Q4_0 => candle_metal_kernels::GgmlDType::Q4_0,
            GgmlDType::Q4_1 => candle_metal_kernels::GgmlDType::Q4_1,
            GgmlDType::Q5_0 => candle_metal_kernels::GgmlDType::Q5_0,
            GgmlDType::Q5_1 => candle_metal_kernels::GgmlDType::Q5_1,
            GgmlDType::Q8_0 => candle_metal_kernels::GgmlDType::Q8_0,
            GgmlDType::Q8_1 => candle_metal_kernels::GgmlDType::Q8_1,
            GgmlDType::Q2K => candle_metal_kernels::GgmlDType::Q2K,
            GgmlDType::Q3K => candle_metal_kernels::GgmlDType::Q3K,
            GgmlDType::Q4K => candle_metal_kernels::GgmlDType::Q4K,
            GgmlDType::Q5K => candle_metal_kernels::GgmlDType::Q5K,
            GgmlDType::Q6K => candle_metal_kernels::GgmlDType::Q6K,
            GgmlDType::Q8K => candle_metal_kernels::GgmlDType::Q8K,
            GgmlDType::F16 => candle_metal_kernels::GgmlDType::F16,
            GgmlDType::F32 => candle_metal_kernels::GgmlDType::F32,
            GgmlDType::BF16 => candle_metal_kernels::GgmlDType::BF16,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantized::ggml_file::qtensor_from_ggml;
    use crate::quantized::{QMatMul, QTensor};
    use crate::{Device, IndexOp, Module, Storage, Tensor};

    // columns that put a leftover group's offset off a 4-byte boundary where the block allows it
    fn cols(dtype: GgmlDType) -> usize {
        if dtype.block_size() == 32 { 96 } else { 512 }
    }

    const TYPES: [GgmlDType; 12] = [
        GgmlDType::Q2K,
        GgmlDType::Q3K,
        GgmlDType::Q4K,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
        GgmlDType::Q8_0,
        GgmlDType::Q4_0,
        GgmlDType::Q4_1,
        GgmlDType::Q5_0,
        GgmlDType::Q5_1,
        GgmlDType::Q8_1,
        GgmlDType::Q8K,
    ];

    #[test]
    fn blocks_held_as_q8_0_read_back_as_stored() -> Result<()> {
        const DIMS: (usize, usize) = (9, 512);
        let metal = Device::new_metal(0)?;
        // rows from ordinary scales down to ones an f16 holds as subnormals or zero
        let decay = Tensor::arange(0f32, DIMS.0 as f32, &Device::Cpu)?;
        let decay = (decay * -2.0)?.exp()?.reshape((DIMS.0, 1))?;
        let w = Tensor::randn(0f32, 1., DIMS, &Device::Cpu)?.broadcast_mul(&decay)?;
        for dtype in [GgmlDType::Q8_1, GgmlDType::Q8K] {
            let host = QTensor::quantize(&w, dtype)?;
            let data = host.data()?;
            let floats = host.dequantize(&Device::Cpu)?.to_vec2::<f32>()?;
            let loaded = QStorage::from_data(data.clone(), &metal, dtype)?;
            for q in [
                QTensor::new(loaded, DIMS)?,
                qtensor_from_ggml(dtype, &data, vec![DIMS.0, DIMS.1], &metal)?,
                QTensor::quantize(&w.to_device(&metal)?, dtype)?,
                QTensor::quantize_onto(&w, dtype, &metal)?,
            ] {
                assert_eq!(q.dtype(), dtype);
                assert_eq!(q.storage_size_in_bytes(), data.len(), "{dtype:?}");
                assert!(q.data()? == data, "{dtype:?}: other blocks read back");
                let got = q.dequantize(&metal)?.to_vec2::<f32>()?;
                assert!(got == floats, "{dtype:?}: other floats read back");
            }
            let zeros = metal.qzeros(DIMS.0 * DIMS.1, dtype)?;
            assert_eq!(zeros.data()?.len(), data.len());
            assert!(zeros.data()?.iter().all(|&byte| byte == 0), "{dtype:?}");
        }
        Ok(())
    }

    #[test]
    fn products_write_only_their_rows() -> Result<()> {
        const MARK: f32 = -12345.0;
        const TOLERANCE: f32 = 1e-5;
        // the matrix kernel, which also takes a weight of less than a group, has f16 weights
        const F16_TOLERANCE: f32 = 5e-4;
        // Q8K's scale is f16 for the kernels and f32 in `dense`
        const Q8K_TOLERANCE: f32 = 1e-4;
        const MOST_GROUP_ROWS: usize = 8;
        let metal = Device::new_metal(0)?;
        let device = metal.as_metal_device()?.clone();
        let mut wrong = vec![];
        for dtype in TYPES {
            let cols = cols(dtype);
            for rows in [64, 70, 9, 8, 7, 3, 1] {
                let w = Tensor::randn(0f32, 1., (rows, cols), &Device::Cpu)?;
                let q = QTensor::quantize_onto(&w, dtype, &metal)?;
                let dense = q.dequantize(&metal)?.to_device(&Device::Cpu)?;
                for x_dims in [vec![1, cols], vec![5, 1, cols], vec![2, 3, cols]] {
                    let one_row = x_dims[x_dims.len() - 2] == 1;
                    let tolerance = match dtype {
                        _ if !one_row || rows < MOST_GROUP_ROWS => F16_TOLERANCE,
                        GgmlDType::Q8K => Q8K_TOLERANCE,
                        _ => TOLERANCE,
                    };
                    // the vectors start off their buffer's start
                    let mut wide = x_dims.clone();
                    wide[0] += 1;
                    let wide = Tensor::randn(0f32, 1., wide, &Device::Cpu)?;
                    let x = wide.i(1..)?;
                    let flat = x.reshape(((), cols))?;
                    let want = flat.matmul(&dense.t()?)?.flatten_all()?;
                    let scale = flat.abs()?.matmul(&dense.abs()?.t()?)?.flatten_all()?;
                    let x = wide.to_device(&metal)?.i(1..)?;

                    let count = want.elem_count();
                    let total = 2 * count + 64;
                    let dst = device.new_buffer_with_data(&vec![MARK; total])?;
                    let mut dst_dims = x_dims.clone();
                    *dst_dims.last_mut().unwrap() = rows;
                    {
                        let (storage, layout) = x.storage_and_layout();
                        let Storage::Metal(storage) = &*storage else {
                            unreachable!()
                        };
                        q.metal_storage().unwrap().encode_matmul(
                            q.shape(),
                            storage,
                            layout,
                            &dst_dims.into(),
                            &dst,
                        )?;
                    }
                    let out = MetalStorage::new(dst, device.clone(), total, DType::F32);
                    let out = Tensor::from((Storage::Metal(out), total)).to_vec1::<f32>()?;
                    let label = format!("{dtype:?}, {rows} rows, x {x_dims:?}");
                    let past = out[count..].iter().filter(|&&v| v != MARK).count();
                    assert_eq!(past, 0, "{label}: values written past the output");

                    let (want, scale) = (want.to_vec1::<f32>()?, scale.to_vec1::<f32>()?);
                    let off = |i: usize| (out[i] - want[i]).abs();
                    let is_wrong = |&i: &usize| off(i).is_nan() || off(i) > tolerance * scale[i];
                    if let Some(i) = (0..count).find(is_wrong) {
                        wrong.push(format!("{label}: {i} off by {} of {}", off(i), scale[i]));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "wrong products:\n{}", wrong.join("\n"));
        Ok(())
    }

    #[test]
    fn float_weights_match_their_values() -> Result<()> {
        const TOLERANCE: f32 = 1e-5;
        let metal = Device::new_metal(0)?;
        let mut wrong = vec![];
        for dtype in [GgmlDType::F32, GgmlDType::F16, GgmlDType::BF16] {
            for (rows, cols) in [(64, 512), (70, 96), (7, 50), (1, 32), (33, 1)] {
                let w = Tensor::randn(0f32, 1., (rows, cols), &Device::Cpu)?;
                let q = QTensor::quantize_onto(&w, dtype, &metal)?;
                let dense = q.dequantize(&metal)?.to_device(&Device::Cpu)?;
                for x_dims in [
                    vec![1, cols],
                    vec![5, 1, cols],
                    vec![3, cols],
                    vec![2, 3, cols],
                ] {
                    let mut wide = x_dims.clone();
                    wide[0] += 1;
                    let wide = Tensor::randn(0f32, 1., wide, &Device::Cpu)?;
                    let flat = wide.i(1..)?.reshape(((), cols))?;
                    let want = flat.matmul(&dense.t()?)?;
                    let most = flat.abs()?.matmul(&dense.abs()?.t()?)?;
                    let got = wide.to_device(&metal)?.i(1..)?.apply_op1_no_bwd(&q)?;
                    let got = got.to_device(&Device::Cpu)?.reshape(want.shape())?;
                    let off = (got - want)?.abs()?.broadcast_div(&most)?.max_all()?;
                    let off = off.to_scalar::<f32>()?;
                    if off.is_nan() || off > TOLERANCE {
                        wrong.push(format!(
                            "{dtype:?}, {rows}x{cols}, x {x_dims:?}: off by {off}"
                        ));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "wrong products:\n{}", wrong.join("\n"));
        Ok(())
    }

    // microseconds a product
    #[test]
    #[ignore = "a benchmark"]
    fn mat_vec_times() -> Result<()> {
        const PRODUCTS: usize = 4000;
        const ROUNDS: usize = 5;
        let metal = Device::new_metal(0)?;
        for (rows, cols) in [(1024, 1024), (1022, 1024), (4096, 1024)] {
            let w = Tensor::randn(0f32, 1., (rows, cols), &Device::Cpu)?;
            for dtype in TYPES {
                let q = QMatMul::from_qtensor(QTensor::quantize_onto(&w, dtype, &metal)?)?;
                let mut line = format!("{rows}x{cols} {dtype:?}:");
                for batch in [1, 8] {
                    let x = Tensor::randn(0f32, 1., (batch, 1, cols), &metal)?;
                    let calls = PRODUCTS / batch;
                    let mut best = f64::INFINITY;
                    // the first round only brings the GPU's clock up
                    for round in 0..=ROUNDS {
                        metal.synchronize()?;
                        let start = std::time::Instant::now();
                        for _ in 0..calls {
                            q.forward(&x)?;
                        }
                        metal.synchronize()?;
                        if round > 0 {
                            best = best.min(start.elapsed().as_secs_f64() * 1e6 / calls as f64);
                        }
                    }
                    line += &format!("  batch {batch} {best:.1}");
                }
                println!("{line}");
            }
        }
        Ok(())
    }
}

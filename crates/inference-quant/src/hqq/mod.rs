use inference_tensor::{DType, Device, Result, Shape, Tensor};

#[cfg(feature = "cuda")]
use inference_tensor::{
    CudaStorage, Storage,
    cuda::{CudaStorageSlice, cudarc::driver::DevicePtr},
};

#[cfg(feature = "metal")]
use inference_tensor::Storage;

#[cfg(feature = "cuda")]
use half::{bf16, f16};
use inference_tensor::nn::Linear;
use safetensors::tensor::Dtype;
use std::{
    num::NonZeroUsize,
    sync::{Arc, atomic::AtomicUsize},
};

use crate::uqff::{UqffHeaderMatch, UqffLayerHeaderView};
use crate::{
    IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedSerde, QuantizedSerdeType,
    Shard, UnquantLinear, UqffReader, UqffTensor,
    utils::{BitWiseOp, LeftshiftOp},
};

#[cfg(feature = "cuda")]
use crate::utils::get_cuda_device;

#[cfg(feature = "cuda")]
use ffi::{eight_bit, four_bit, one_bit, three_bit, two_bit};

#[cfg(feature = "cuda")]
mod ffi;

#[cfg(feature = "cuda")]
mod bitpack_ffi;

mod hqq_op;

mod optimize;
mod quantize;

pub(crate) const ISQ_HQQ_GROUP_SIZE: usize = 64;
pub(crate) const ISQ_HQQ_DEFAULT_OPT_STEPS: Option<usize> = Some(10);
pub(crate) const OPTIMIZER_HQQ_DEFAULT_STEPS: usize = 20;
const HQQ_EMBEDDING_CHUNK_ELEMENTS: usize = 1024 * 1024;
const HQQ_EMPTY_EMBEDDING_BACKING_ELEMENTS: usize = 1;
const HQQ4_HIGH_MASK: u8 = 0xf0;
const HQQ4_LOW_MASK: u8 = 0x0f;
const HQQ4_HIGH_MULTIPLIER: f32 = 1.0 / 16.0;
const HQQ4_LOW_MULTIPLIER: f32 = 1.0;

#[cfg(feature = "cuda")]
macro_rules! dequant_for_dtype {
    ($this:expr, w=$wq_t:ty, sz=$scale_t:ty, $dtype:ident, pack=$pack:expr, $dev:expr, $bit_thing:ident, $postfix:tt) => {{
        paste::paste! {
            let (wq, _) = $this.w_q.storage_and_layout();
            let wq = match &*wq {
                inference_tensor::Storage::Cuda(s) => s,
                _ => inference_tensor::bail!("wq must be a cuda tensor"),
            };
            let (w_slice, _w_guard) = crate::utils::slice_ptr(wq.as_cuda_slice::<$wq_t>()?, $this.w_q.layout().start_offset());

            let (scale, _) = $this.scales.storage_and_layout();
            let scale = match &*scale {
                inference_tensor::Storage::Cuda(s) => s,
                _ => inference_tensor::bail!("scale must be a cuda tensor"),
            };
            let (scale_slice, _scale_guard) = crate::utils::slice_ptr(scale.as_cuda_slice::<$scale_t>()?, $this.scales.layout().start_offset());

            let (zero, _) = $this.zeros.storage_and_layout();
            let zero = match &*zero {
                inference_tensor::Storage::Cuda(s) => s,
                _ => inference_tensor::bail!("zero must be a cuda tensor"),
            };
            let (zero_slice, _zero_guard) = crate::utils::slice_ptr(zero.as_cuda_slice::<$scale_t>()?, $this.zeros.layout().start_offset());

            let (h, w) = $this.w_q.dims2()?;
            let num_packed_elems = $pack;
            let out_shape = Shape::from_dims(&[num_packed_elems * h, w]);

            let out = unsafe { $dev.alloc::<$scale_t>(out_shape.elem_count())? };
            let (out_ptr, out_guard) = out.device_ptr(out.stream());
            unsafe {
                $bit_thing::[< dequantize_ $postfix >](
                    w_slice as *const $wq_t,
                    scale_slice as *const $scale_t,
                    zero_slice as *const $scale_t,
                    out_ptr as *mut $scale_t,
                    h as i32,
                    w as i32,
                );
            }
            drop(out_guard);

            let storage = CudaStorage {
                slice: CudaStorageSlice::$dtype(out),
                device: $dev.clone(),
            };
            let storage = Storage::Cuda(storage);

            Tensor::from((storage, out_shape))
        }
    }};
}

#[derive(Debug, Clone, Copy)]
pub enum HqqAxis {
    Zero = 0,
    One = 1,
}

impl TryFrom<usize> for HqqAxis {
    type Error = inference_tensor::Error;
    fn try_from(value: usize) -> std::result::Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Zero),
            1 => Ok(Self::One),
            other => inference_tensor::bail!("Unexpected value for HQQ axis {other}"),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum HqqBits {
    Eight = 8,
    Four = 4,
    Three = 3,
    Two = 2,
    One = 1,
}

impl TryFrom<usize> for HqqBits {
    type Error = inference_tensor::Error;
    fn try_from(value: usize) -> std::result::Result<Self, Self::Error> {
        match value {
            8 => Ok(Self::Eight),
            4 => Ok(Self::Four),
            3 => Ok(Self::Three),
            2 => Ok(Self::Two),
            1 => Ok(Self::One),
            other => inference_tensor::bail!("Unexpected value for HQQ bits {other}"),
        }
    }
}

impl HqqBits {
    // https://github.com/mobiusml/hqq/blob/306e30d9400629523c8e0af70101d8d7073cb3d5/hqq/core/bitpack.py#L10
    pub(crate) fn bitpack_type(&self) -> impl Fn(Tensor) -> Result<Tensor> + use<> {
        match self {
            Self::Eight => |wq: Tensor| -> Result<Tensor> {
                let device = wq.device();

                if device.is_vulkan() {
                    let wq_u8 = wq.to_dtype(DType::U8)?;
                    if let Some(packed) = inference_tensor::vulkan::hqq_bitpack(&wq_u8, 8)? {
                        return Ok(packed);
                    }
                }

                #[cfg(feature = "cuda")]
                if device.is_cuda() {
                    // Use CUDA kernel for 8-bit (which is essentially a copy)
                    let dev = get_cuda_device(&wq)?;
                    let wq = wq.to_dtype(DType::U8)?;
                    let (wq_storage, _) = wq.storage_and_layout();
                    let wq_storage = match &*wq_storage {
                        Storage::Cuda(s) => s,
                        _ => inference_tensor::bail!("Expected CUDA storage"),
                    };

                    let output_shape = wq.shape().clone();
                    let output = unsafe { dev.alloc::<u8>(output_shape.elem_count())? };

                    unsafe {
                        let (output_ptr, output_guard) = output.device_ptr(output.stream());
                        let (input_ptr, _input_guard) = crate::utils::slice_ptr(
                            wq_storage.as_cuda_slice::<u8>()?,
                            wq.layout().start_offset(),
                        );

                        bitpack_ffi::launch_pack_8bit_kernel(
                            input_ptr as *const u8,
                            output_ptr as *mut u8,
                            output_shape.elem_count(),
                            dev.cuda_stream().cu_stream(),
                        );
                        drop(output_guard);
                    }

                    let storage = CudaStorage::wrap_cuda_slice(output, dev.clone());
                    let storage = Storage::Cuda(storage);
                    return Ok(Tensor::from((storage, output_shape)));
                }

                wq.to_dtype(DType::U8)
            },
            Self::Four => |wq_in: Tensor| -> Result<Tensor> {
                let device = wq_in.device();

                if device.is_vulkan() {
                    let wq_u8 = wq_in.to_dtype(DType::U8)?;
                    if let Some(packed) = inference_tensor::vulkan::hqq_bitpack(&wq_u8, 4)? {
                        return Ok(packed);
                    }
                }

                #[cfg(feature = "cuda")]
                if device.is_cuda() {
                    // Use CUDA kernel for 4-bit packing
                    let dev = get_cuda_device(&wq_in)?;
                    let wq = wq_in.to_dtype(DType::U8)?;
                    let (wq_storage, _) = wq.storage_and_layout();
                    let wq_storage = match &*wq_storage {
                        Storage::Cuda(s) => s,
                        _ => inference_tensor::bail!("Expected CUDA storage"),
                    };

                    let output_height = wq.dims()[0] / 2;
                    let output_shape = Shape::from_dims(&[output_height, wq.dims()[1]]);
                    let output = unsafe { dev.alloc::<u8>(output_shape.elem_count())? };

                    unsafe {
                        let (output_ptr, output_guard) = output.device_ptr(output.stream());
                        let (input_ptr, _input_guard) = crate::utils::slice_ptr(
                            wq_storage.as_cuda_slice::<u8>()?,
                            wq.layout().start_offset(),
                        );

                        bitpack_ffi::launch_pack_4bit_kernel(
                            input_ptr as *const u8,
                            output_ptr as *mut u8,
                            wq.dims()[0],
                            wq.dims()[1],
                            dev.cuda_stream().cu_stream(),
                        );
                        drop(output_guard);
                    }

                    let storage = CudaStorage::wrap_cuda_slice(output, dev.clone());
                    let storage = Storage::Cuda(storage);
                    return Ok(Tensor::from((storage, output_shape)));
                }

                #[cfg(feature = "metal")]
                if device.is_metal() {
                    use inference_tensor::MetalStorage;

                    let dev = device.as_metal_device()?;
                    let wq = wq_in.to_dtype(DType::U8)?;
                    let encoder = dev.command_encoder()?;
                    encoder.set_label("hqq_pack_4bit");
                    let (wq_storage, _wq_layout) = wq.storage_and_layout();
                    let wq_storage = match &*wq_storage {
                        Storage::Metal(s) => s,
                        _ => inference_tensor::bail!("Expected Metal storage"),
                    };

                    let output_height = wq.dims()[0] / 2;
                    let output_shape = Shape::from_dims(&[output_height, wq.dims()[1]]);
                    let output = dev.new_buffer(
                        output_shape.elem_count(),
                        DType::U8,
                        "hqq_pack_4bit_output",
                    )?;

                    crate::metal_kernels::call_hqq_pack_4bit(
                        dev.device(),
                        &encoder,
                        crate::metal_kernels::Kernels::global(),
                        wq_storage.buffer(),
                        &output,
                        wq.dims()[0],
                        wq.dims()[1],
                    )
                    .map_err(inference_tensor::Error::wrap)?;

                    let storage = MetalStorage::new(
                        output,
                        dev.clone(),
                        output_shape.elem_count(),
                        DType::U8,
                    );
                    let storage = Storage::Metal(storage);

                    return Ok(Tensor::from((storage, output_shape)));
                }

                if let Some(packed) = inference_tensor::vulkan::pack_nibbles(&wq_in)? {
                    return Ok(packed);
                }
                // CPU fallback
                let wq = wq_in.to_dtype(DType::U8)?;
                let step = (wq.dims()[0] as f64 / 2.) as usize;

                let a = wq.narrow(0, 0, step)?;
                let b = wq.narrow(0, step, step)?;
                a.leftshift(4)?.bitwise_or(&b)
            },
            Self::Two => |wq_in: Tensor| -> Result<Tensor> {
                let device = wq_in.device();

                if device.is_vulkan() {
                    let wq_u8 = wq_in.to_dtype(DType::U8)?;
                    if let Some(packed) = inference_tensor::vulkan::hqq_bitpack(&wq_u8, 2)? {
                        return Ok(packed);
                    }
                }

                #[cfg(feature = "cuda")]
                if device.is_cuda() {
                    // Use CUDA kernel for 2-bit packing
                    let dev = get_cuda_device(&wq_in)?;
                    let wq = wq_in.to_dtype(DType::U8)?;
                    let (wq_storage, _) = wq.storage_and_layout();
                    let wq_storage = match &*wq_storage {
                        Storage::Cuda(s) => s,
                        _ => inference_tensor::bail!("Expected CUDA storage"),
                    };

                    let output_height = wq.dims()[0] / 4;
                    let output_shape = Shape::from_dims(&[output_height, wq.dims()[1]]);
                    let output = unsafe { dev.alloc::<u8>(output_shape.elem_count())? };

                    unsafe {
                        let (output_ptr, output_guard) = output.device_ptr(output.stream());
                        let (input_ptr, _input_guard) = crate::utils::slice_ptr(
                            wq_storage.as_cuda_slice::<u8>()?,
                            wq.layout().start_offset(),
                        );

                        bitpack_ffi::launch_pack_2bit_kernel(
                            input_ptr as *const u8,
                            output_ptr as *mut u8,
                            wq.dims()[0],
                            wq.dims()[1],
                            dev.cuda_stream().cu_stream(),
                        );
                        drop(output_guard);
                    }

                    let storage = CudaStorage::wrap_cuda_slice(output, dev.clone());
                    let storage = Storage::Cuda(storage);
                    Ok(Tensor::from((storage, output_shape)))
                } else {
                    // CPU fallback
                    let wq = wq_in.to_dtype(DType::U8)?;
                    let step = (wq.dims()[0] as f64 / 4.) as usize;

                    let a = wq.narrow(0, 0, step)?;
                    let b = wq.narrow(0, step, step)?;
                    let c = wq.narrow(0, step * 2, step)?;
                    let d = wq.narrow(0, step * 3, step)?;

                    a.leftshift(6)?
                        .bitwise_or(&b.leftshift(4)?)?
                        .bitwise_or(&c.leftshift(2)?)?
                        .bitwise_or(&d)
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let wq = wq_in.to_dtype(DType::U8)?;
                    let step = (wq.dims()[0] as f64 / 4.) as usize;

                    let a = wq.narrow(0, 0, step)?;
                    let b = wq.narrow(0, step, step)?;
                    let c = wq.narrow(0, step * 2, step)?;
                    let d = wq.narrow(0, step * 3, step)?;

                    a.leftshift(6)?
                        .bitwise_or(&b.leftshift(4)?)?
                        .bitwise_or(&c.leftshift(2)?)?
                        .bitwise_or(&d)
                }
            },
            Self::Three => |wq_in: Tensor| -> Result<Tensor> {
                let device = wq_in.device();

                // Pad input to multiple of 10
                let padded_height = (10. * (wq_in.dims()[0] as f64 / 10.).ceil()) as usize;
                let wq = Tensor::zeros((padded_height, wq_in.dims()[1]), DType::U32, device)?;
                let wq = wq.slice_assign(
                    &[0..wq_in.dims()[0], 0..wq.dims()[1]],
                    &wq_in.to_dtype(DType::U32)?,
                )?;

                if device.is_vulkan()
                    && let Some(packed) = inference_tensor::vulkan::hqq_bitpack(&wq, 3)?
                {
                    return Ok(packed);
                }

                #[cfg(feature = "cuda")]
                if device.is_cuda() {
                    // Use CUDA kernel for efficient 3-bit packing
                    let dev = get_cuda_device(&wq)?;
                    let (wq_storage, _) = wq.storage_and_layout();
                    let wq_storage = match &*wq_storage {
                        Storage::Cuda(s) => s,
                        _ => inference_tensor::bail!("Expected CUDA storage"),
                    };

                    let output_height = padded_height / 10;
                    let output_shape = Shape::from_dims(&[output_height, wq_in.dims()[1]]);
                    let output = unsafe { dev.alloc::<i32>(output_shape.elem_count())? };

                    unsafe {
                        let (output_ptr, output_guard) = output.device_ptr(output.stream());
                        let (input_ptr, _input_guard) = crate::utils::slice_ptr(
                            wq_storage.as_cuda_slice::<u32>()?,
                            wq.layout().start_offset(),
                        );

                        bitpack_ffi::launch_pack_3bit_kernel(
                            input_ptr as *const u32,
                            output_ptr as *mut i32,
                            padded_height,
                            wq_in.dims()[1],
                            dev.cuda_stream().cu_stream(),
                        );
                        drop(output_guard);
                    }

                    let storage = CudaStorage::wrap_cuda_slice(output, dev.clone());
                    let storage = Storage::Cuda(storage);
                    return Ok(Tensor::from((storage, output_shape)));
                }

                // CPU fallback implementation
                let wq = if wq.device().is_metal() {
                    // Metal doesn't support direct U32 to I32 conversion, use CPU as intermediate
                    let cpu_wq = wq.to_device(&Device::Cpu)?;
                    cpu_wq.to_dtype(DType::I32)?.to_device(wq.device())?
                } else {
                    wq.to_dtype(DType::I32)?
                };
                let step = (wq.dims()[0] as f64 / 10.) as usize;

                let a = wq.narrow(0, 0, step)?;
                let b = wq.narrow(0, step, step)?;
                let c = wq.narrow(0, step * 2, step)?;
                let d = wq.narrow(0, step * 3, step)?;
                let e = wq.narrow(0, step * 4, step)?;
                let f = wq.narrow(0, step * 5, step)?;
                let g = wq.narrow(0, step * 6, step)?;
                let h = wq.narrow(0, step * 7, step)?;
                let i = wq.narrow(0, step * 8, step)?;
                let j = wq.narrow(0, step * 9, step)?;

                a.leftshift(27)?
                    .bitwise_or(&b.leftshift(24)?)?
                    .bitwise_or(&c.leftshift(21)?)?
                    .bitwise_or(&d.leftshift(18)?)?
                    .bitwise_or(&e.leftshift(15)?)?
                    .bitwise_or(&f.leftshift(12)?)?
                    .bitwise_or(&g.leftshift(9)?)?
                    .bitwise_or(&h.leftshift(6)?)?
                    .bitwise_or(&i.leftshift(3)?)?
                    .bitwise_or(&j)
            },
            Self::One => |wq_in: Tensor| -> Result<Tensor> {
                let device = wq_in.device();

                if device.is_vulkan() {
                    let wq_u8 = wq_in.to_dtype(DType::U8)?;
                    if let Some(packed) = inference_tensor::vulkan::hqq_bitpack(&wq_u8, 1)? {
                        return Ok(packed);
                    }
                }

                #[cfg(feature = "cuda")]
                if device.is_cuda() {
                    // Use CUDA kernel for 1-bit packing
                    let dev = get_cuda_device(&wq_in)?;
                    let wq = wq_in.to_dtype(DType::U8)?;
                    let (wq_storage, _) = wq.storage_and_layout();
                    let wq_storage = match &*wq_storage {
                        Storage::Cuda(s) => s,
                        _ => inference_tensor::bail!("Expected CUDA storage"),
                    };

                    let output_height = wq.dims()[0] / 8;
                    let output_shape = Shape::from_dims(&[output_height, wq.dims()[1]]);
                    let output = unsafe { dev.alloc::<u8>(output_shape.elem_count())? };

                    unsafe {
                        let (output_ptr, output_guard) = output.device_ptr(output.stream());
                        let (input_ptr, _input_guard) = crate::utils::slice_ptr(
                            wq_storage.as_cuda_slice::<u8>()?,
                            wq.layout().start_offset(),
                        );

                        bitpack_ffi::launch_pack_1bit_kernel(
                            input_ptr as *const u8,
                            output_ptr as *mut u8,
                            wq.dims()[0],
                            wq.dims()[1],
                            dev.cuda_stream().cu_stream(),
                        );
                        drop(output_guard);
                    }

                    let storage = CudaStorage::wrap_cuda_slice(output, dev.clone());
                    let storage = Storage::Cuda(storage);
                    Ok(Tensor::from((storage, output_shape)))
                } else {
                    // CPU fallback
                    let wq = wq_in.to_dtype(DType::U8)?;
                    let step = (wq.dims()[0] as f64 / 8.) as usize;

                    let a = wq.narrow(0, 0, step)?;
                    let b = wq.narrow(0, step, step)?;
                    let c = wq.narrow(0, step * 2, step)?;
                    let d = wq.narrow(0, step * 3, step)?;
                    let e = wq.narrow(0, step * 4, step)?;
                    let f = wq.narrow(0, step * 5, step)?;
                    let g = wq.narrow(0, step * 6, step)?;
                    let h = wq.narrow(0, step * 7, step)?;

                    a.leftshift(7)?
                        .bitwise_or(&b.leftshift(6)?)?
                        .bitwise_or(&c.leftshift(5)?)?
                        .bitwise_or(&d.leftshift(4)?)?
                        .bitwise_or(&e.leftshift(3)?)?
                        .bitwise_or(&f.leftshift(2)?)?
                        .bitwise_or(&g.leftshift(1)?)?
                        .bitwise_or(&h)
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let wq = wq_in.to_dtype(DType::U8)?;
                    let step = (wq.dims()[0] as f64 / 8.) as usize;

                    let a = wq.narrow(0, 0, step)?;
                    let b = wq.narrow(0, step, step)?;
                    let c = wq.narrow(0, step * 2, step)?;
                    let d = wq.narrow(0, step * 3, step)?;
                    let e = wq.narrow(0, step * 4, step)?;
                    let f = wq.narrow(0, step * 5, step)?;
                    let g = wq.narrow(0, step * 6, step)?;
                    let h = wq.narrow(0, step * 7, step)?;

                    a.leftshift(7)?
                        .bitwise_or(&b.leftshift(6)?)?
                        .bitwise_or(&c.leftshift(5)?)?
                        .bitwise_or(&d.leftshift(4)?)?
                        .bitwise_or(&e.leftshift(3)?)?
                        .bitwise_or(&f.leftshift(2)?)?
                        .bitwise_or(&g.leftshift(1)?)?
                        .bitwise_or(&h)
                }
            },
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HqqConfig {
    pub bits: HqqBits,
    pub group_size: NonZeroUsize,
    pub axis: HqqAxis,
    pub optimization_steps: Option<usize>,
    pub round_zeros: bool,  // default false
    pub channel_wise: bool, // default true
}

#[derive(Debug)]
pub struct HqqLayer {
    pub(crate) w_q: Tensor,
    pub(crate) zeros: Tensor,
    pub(crate) scales: Tensor,
    pub(crate) bias: Option<Tensor>,
    pub(crate) w_shape: Shape,
    pub(crate) cfg: HqqConfig,
}

struct HqqEmbeddingSelection {
    packed_indices: Tensor,
    metadata_indices: Tensor,
    nibble_masks: Option<Tensor>,
    nibble_multipliers: Option<Tensor>,
}

impl HqqLayer {
    pub(crate) fn inspect_uqff_header(layer: &UqffLayerHeaderView<'_>) -> Option<UqffHeaderMatch> {
        const WEIGHT_SUFFIXES: &[&str] = &[
            "weight",
            "weight.format",
            "weight.scales",
            "weight.zeros",
            "weight.shape",
            "weight.bits",
            "weight.group_size",
            "weight.axis",
            "weight.optimization_steps",
            "weight.round_zeros",
            "weight.channel_wise",
        ];
        if layer.exact_weight_suffixes(WEIGHT_SUFFIXES)
            && layer.scalar("weight.format", Dtype::U8)
            && layer.scalar("weight.bits", Dtype::U8)
            && layer.scalar("weight.group_size", Dtype::U32)
            && layer.scalar("weight.axis", Dtype::U8)
            && layer.scalar("weight.optimization_steps", Dtype::U32)
            && layer.scalar("weight.round_zeros", Dtype::U8)
            && layer.scalar("weight.channel_wise", Dtype::U8)
            && layer.u32_vector("weight.shape")
        {
            Some(UqffHeaderMatch {
                serde_type: QuantizedSerdeType::Hqq,
            })
        } else {
            None
        }
    }

    pub(crate) fn stored_label_from_uqff_tensors(
        tensors: &[UqffTensor],
        prefix: &str,
    ) -> Result<String> {
        let bits = crate::uqff::u8_scalar_with_suffix(tensors, prefix, "weight.bits")?;
        Ok(format!("hqq{bits}"))
    }

    pub fn from_parts(
        w_q: Tensor,
        scales: Tensor,
        zeros: Tensor,
        bias: Option<Tensor>,
        w_shape: Shape,
        cfg: HqqConfig,
    ) -> Self {
        Self {
            w_q,
            zeros,
            scales,
            bias,
            w_shape,
            cfg,
        }
    }

    fn embedding_selection(
        &self,
        ids: &[u32],
        embedding_dim: usize,
        output_start: usize,
        output_len: usize,
        pack_factor: usize,
    ) -> Result<HqqEmbeddingSelection> {
        let (packed_height, metadata_width) = self.w_q.dims2()?;
        let mut packed_indices = Vec::with_capacity(output_len);
        let mut metadata_indices = Vec::with_capacity(output_len);
        let mut nibble_masks = (pack_factor == 2).then(|| Vec::with_capacity(output_len));
        let mut nibble_multipliers = (pack_factor == 2).then(|| Vec::with_capacity(output_len));

        for output_index in output_start..output_start + output_len {
            let token_id = ids[output_index / embedding_dim] as usize;
            let column_in_embedding = output_index % embedding_dim;
            let flat_index = token_id * embedding_dim + column_in_embedding;
            let quantized_row = flat_index / metadata_width;
            let metadata_index = flat_index % metadata_width;
            let packed_row = quantized_row % packed_height;
            packed_indices.push(u32::try_from(packed_row * metadata_width + metadata_index)?);
            metadata_indices.push(u32::try_from(metadata_index)?);

            if let (Some(masks), Some(multipliers)) = (&mut nibble_masks, &mut nibble_multipliers) {
                if quantized_row < packed_height {
                    masks.push(HQQ4_HIGH_MASK);
                    multipliers.push(HQQ4_HIGH_MULTIPLIER);
                } else {
                    masks.push(HQQ4_LOW_MASK);
                    multipliers.push(HQQ4_LOW_MULTIPLIER);
                }
            }
        }

        let device = self.w_q.device();
        let packed_indices = Tensor::from_vec(packed_indices, output_len, device)?;
        let metadata_indices = Tensor::from_vec(metadata_indices, output_len, device)?;
        let nibble_masks = nibble_masks
            .map(|masks| Tensor::from_vec(masks, output_len, device))
            .transpose()?;
        let nibble_multipliers = nibble_multipliers
            .map(|multipliers| {
                Tensor::from_vec(multipliers, output_len, device)?.to_dtype(self.scales.dtype())
            })
            .transpose()?;

        Ok(HqqEmbeddingSelection {
            packed_indices,
            metadata_indices,
            nibble_masks,
            nibble_multipliers,
        })
    }

    fn embedding_forward_raw_with_chunk_elements(
        &self,
        ids: &Tensor,
        chunk_elements: usize,
    ) -> Result<Tensor> {
        if !matches!(self.cfg.axis, HqqAxis::Zero) || !self.cfg.channel_wise {
            inference_tensor::bail!("HQQ embedding requires channel-wise axis-0 quantization.");
        }
        let pack_factor = match self.cfg.bits {
            HqqBits::Eight => 1,
            HqqBits::Four => 2,
            HqqBits::One | HqqBits::Two | HqqBits::Three => {
                inference_tensor::bail!("HQQ embedding supports only 4-bit and 8-bit weights.")
            }
        };
        let [vocab_size, embedding_dim] = self.w_shape.dims() else {
            inference_tensor::bail!(
                "HQQ embedding requires rank-2 weights, got {:?}.",
                self.w_shape.dims()
            );
        };
        let mut output_shape = ids.dims().to_vec();
        output_shape.push(*embedding_dim);
        if ids.elem_count() == 0 {
            return Tensor::zeros(
                HQQ_EMPTY_EMBEDDING_BACKING_ELEMENTS,
                self.scales.dtype(),
                self.w_q.device(),
            )?
            .narrow(0, 0, 0)?
            .reshape(Shape::from_dims(&output_shape));
        }

        let ids = ids
            .flatten_all()?
            .to_device(&Device::Cpu)?
            .to_vec1::<u32>()?;
        for &token_id in &ids {
            if token_id as usize >= *vocab_size {
                inference_tensor::bail!(
                    "HQQ embedding index {token_id} is out of bounds for vocabulary size {vocab_size}."
                );
            }
        }
        let output_elements = ids.len().checked_mul(*embedding_dim).ok_or_else(|| {
            inference_tensor::Error::Msg("HQQ embedding output element count overflowed.".into())
        })?;
        let w_q = self.w_q.flatten_all()?;
        let scales = self.scales.flatten_all()?;
        let zeros = self.zeros.flatten_all()?;
        let mut chunks = Vec::with_capacity(output_elements.div_ceil(chunk_elements));

        for output_start in (0..output_elements).step_by(chunk_elements) {
            let output_len = chunk_elements.min(output_elements - output_start);
            let selection = self.embedding_selection(
                &ids,
                *embedding_dim,
                output_start,
                output_len,
                pack_factor,
            )?;
            let packed = w_q.index_select(&selection.packed_indices, 0)?;
            let quantized = match (
                selection.nibble_masks.as_ref(),
                selection.nibble_multipliers.as_ref(),
            ) {
                (Some(masks), Some(multipliers)) => packed
                    .bitwise_and(masks)?
                    .to_dtype(self.scales.dtype())?
                    .mul(multipliers)?,
                (None, None) => packed.to_dtype(self.scales.dtype())?,
                _ => unreachable!(),
            };
            let scales = scales.index_select(&selection.metadata_indices, 0)?;
            let zeros = zeros.index_select(&selection.metadata_indices, 0)?;
            chunks.push(((quantized - zeros)? * scales)?);
        }

        let output = if chunks.len() == 1 {
            chunks.pop().unwrap()
        } else {
            Tensor::cat(&chunks.iter().collect::<Vec<_>>(), 0)?
        };
        output.reshape(Shape::from_dims(&output_shape))
    }

    fn from_uqff(reader: &UqffReader, key: &str, device: &Device, shard: Shard) -> Result<Self> {
        if !matches!(shard, Shard::Simple { world_size: 1, .. }) {
            inference_tensor::bail!("HQQ UQFF artifacts do not support sharded loading.");
        }
        let w_q = reader.load_tensor(&format!("{key}.weight"), device)?;
        let scales = reader.load_tensor(&format!("{key}.weight.scales"), device)?;
        let zeros = reader.load_tensor(&format!("{key}.weight.zeros"), device)?;
        let bias = reader.load_optional_tensor(&format!("{key}.bias"), device)?;
        let w_shape = Shape::from_dims(&reader.load_u32_vec(&format!("{key}.weight.shape"))?);
        let optimization_steps =
            match reader.load_u32_scalar(&format!("{key}.weight.optimization_steps"))? as usize {
                0 => None,
                steps => Some(steps),
            };
        let cfg = HqqConfig {
            bits: HqqBits::try_from(reader.load_u8_scalar(&format!("{key}.weight.bits"))? as usize)?,
            group_size: NonZeroUsize::try_from(
                reader.load_u32_scalar(&format!("{key}.weight.group_size"))? as usize,
            )?,
            axis: HqqAxis::try_from(reader.load_u8_scalar(&format!("{key}.weight.axis"))? as usize)?,
            optimization_steps,
            round_zeros: reader.load_u8_scalar(&format!("{key}.weight.round_zeros"))? != 0,
            channel_wise: reader.load_u8_scalar(&format!("{key}.weight.channel_wise"))? != 0,
        };
        Ok(Self::from_parts(w_q, scales, zeros, bias, w_shape, cfg))
    }

    /// Dequantize `self` into a tensor of shape `scales` or `zeros`.
    fn dequantize(&self) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if self.w_q.device().is_cuda() {
            return self.dequantize_cuda();
        }
        if self.w_q.device().is_vulkan() && self.cfg.axis as usize == 0 {
            let bits = self.cfg.bits as usize;
            if let Some(w) = inference_tensor::vulkan::hqq_dequantize(
                &self.w_q,
                &self.scales,
                &self.zeros,
                bits,
            )? {
                return w.reshape(&self.w_shape);
            }
        }
        self.dequantize_with_ops()
    }

    fn dequantize_with_ops(&self) -> Result<Tensor> {
        use crate::hqq::hqq_op::{Dequant1Bit, Dequant2Bit, Dequant3Bit, Dequant4Bit, Dequant8Bit};

        match (self.scales.dtype(), self.zeros.dtype()) {
            (DType::F16, DType::F16) | (DType::BF16, DType::BF16) | (DType::F32, DType::F32) => (),
            (a, b) => {
                inference_tensor::bail!("Expected all dtypes to be the same, got ({a:?}, {b:?}).")
            }
        }
        if !(self.w_q.is_contiguous() && self.scales.is_contiguous() && self.zeros.is_contiguous())
        {
            inference_tensor::bail!("All tensors must be contiguous!");
        }
        if self.cfg.axis as usize != 0 {
            inference_tensor::bail!(
                "CPU HQQ dequantization requires axis == 0, got {}.",
                self.cfg.axis as usize
            );
        }
        let (h, w) = self.w_q.dims2()?;

        match self.cfg.bits as usize {
            8 => self
                .w_q
                .apply_op3_no_bwd(&self.scales, &self.zeros, &Dequant8Bit { h, w })?
                .reshape(&self.w_shape),
            4 => self
                .w_q
                .apply_op3_no_bwd(&self.scales, &self.zeros, &Dequant4Bit { h, w })?
                .reshape(&self.w_shape),
            // ten values a word, the last ones padding
            3 => self
                .w_q
                .apply_op3_no_bwd(&self.scales, &self.zeros, &Dequant3Bit { h, w })?
                .narrow(0, 0, self.w_shape.elem_count() / w)?
                .reshape(&self.w_shape),
            2 => self
                .w_q
                .apply_op3_no_bwd(&self.scales, &self.zeros, &Dequant2Bit { h, w })?
                .reshape(&self.w_shape),
            1 => self
                .w_q
                .apply_op3_no_bwd(&self.scales, &self.zeros, &Dequant1Bit { h, w })?
                .reshape(&self.w_shape),
            b => inference_tensor::bail!("Unreachable bits {b}"),
        }
    }

    #[cfg(feature = "cuda")]
    fn dequantize_cuda(&self) -> Result<Tensor> {
        match (self.scales.dtype(), self.zeros.dtype()) {
            (DType::F16, DType::F16) | (DType::BF16, DType::BF16) | (DType::F32, DType::F32) => (),
            (a, b) => {
                inference_tensor::bail!("Expected all dtypes to be the same, got ({a:?}, {b:?}).")
            }
        }
        if !(self.w_q.is_contiguous() && self.scales.is_contiguous() && self.zeros.is_contiguous())
        {
            inference_tensor::bail!("All tensors must be contiguous!");
        }
        if self.cfg.axis as usize != 0 {
            inference_tensor::bail!(
                "CUDA HQQ dequantization requires axis == 0, got {}.",
                self.cfg.axis as usize
            );
        }
        let dev = get_cuda_device(&self.w_q)?;

        let inner = match (self.cfg.bits as usize, self.scales.dtype()) {
            // 8 bits
            (8, DType::F32) => {
                dequant_for_dtype!(
                    self,
                    w = u8,
                    sz = f32,
                    F32,
                    pack = 1,
                    dev,
                    eight_bit,
                    8bit_u8_kernel_f32
                )
            }
            (8, DType::F16) => {
                dequant_for_dtype!(
                    self,
                    w = u8,
                    sz = f16,
                    F16,
                    pack = 1,
                    dev,
                    eight_bit,
                    8bit_u8_kernel_f16
                )
            }
            (8, DType::BF16) => {
                dequant_for_dtype!(
                    self,
                    w = u8,
                    sz = bf16,
                    BF16,
                    pack = 1,
                    dev,
                    eight_bit,
                    8bit_u8_kernel_bf16
                )
            }

            // 4 bits
            (4, DType::F32) => {
                dequant_for_dtype!(
                    self,
                    w = u8,
                    sz = f32,
                    F32,
                    pack = 2,
                    dev,
                    four_bit,
                    4bit_u8_kernel_f32
                )
            }
            (4, DType::F16) => {
                dequant_for_dtype!(
                    self,
                    w = u8,
                    sz = f16,
                    F16,
                    pack = 2,
                    dev,
                    four_bit,
                    4bit_u8_kernel_f16
                )
            }
            (4, DType::BF16) => {
                dequant_for_dtype!(
                    self,
                    w = u8,
                    sz = bf16,
                    BF16,
                    pack = 2,
                    dev,
                    four_bit,
                    4bit_u8_kernel_bf16
                )
            }

            // 3 bits
            // https://github.com/mobiusml/hqq/blob/306e30d9400629523c8e0af70101d8d7073cb3d5/hqq/kernels/hqq_aten_cuda.cpp#L42-L45
            (3, DType::F32) => {
                let res = dequant_for_dtype!(
                    self,
                    w = i32,
                    sz = f32,
                    F32,
                    pack = 10,
                    dev,
                    three_bit,
                    3bit_32_kernel_f32
                );
                res.narrow(self.cfg.axis as usize, 0, self.cfg.group_size.into())?
            }
            (3, DType::F16) => {
                let res = dequant_for_dtype!(
                    self,
                    w = i32,
                    sz = f16,
                    F16,
                    pack = 10,
                    dev,
                    three_bit,
                    3bit_32_kernel_f16
                );
                res.narrow(self.cfg.axis as usize, 0, self.cfg.group_size.into())?
            }
            (3, DType::BF16) => {
                let res = dequant_for_dtype!(
                    self,
                    w = i32,
                    sz = bf16,
                    BF16,
                    pack = 10,
                    dev,
                    three_bit,
                    3bit_32_kernel_bf16
                );
                res.narrow(self.cfg.axis as usize, 0, self.cfg.group_size.into())?
            }

            // 2 bits
            (2, DType::F32) => {
                dequant_for_dtype!(
                    self,
                    w = u8,
                    sz = f32,
                    F32,
                    pack = 4,
                    dev,
                    two_bit,
                    2bit_u8_kernel_f32
                )
            }
            (2, DType::F16) => {
                dequant_for_dtype!(
                    self,
                    w = u8,
                    sz = f16,
                    F16,
                    pack = 4,
                    dev,
                    two_bit,
                    2bit_u8_kernel_f16
                )
            }
            (2, DType::BF16) => {
                dequant_for_dtype!(
                    self,
                    w = u8,
                    sz = bf16,
                    BF16,
                    pack = 4,
                    dev,
                    two_bit,
                    2bit_u8_kernel_bf16
                )
            }

            // 1 bit
            (1, DType::F32) => {
                dequant_for_dtype!(
                    self,
                    w = u8,
                    sz = f32,
                    F32,
                    pack = 8,
                    dev,
                    one_bit,
                    1bit_u8_kernel_f32
                )
            }
            (1, DType::F16) => {
                dequant_for_dtype!(
                    self,
                    w = u8,
                    sz = f16,
                    F16,
                    pack = 8,
                    dev,
                    one_bit,
                    1bit_u8_kernel_f16
                )
            }
            (1, DType::BF16) => {
                dequant_for_dtype!(
                    self,
                    w = u8,
                    sz = bf16,
                    BF16,
                    pack = 8,
                    dev,
                    one_bit,
                    1bit_u8_kernel_bf16
                )
            }
            (bits, dtype) => {
                inference_tensor::bail!("Unsupported bit width {bits} and dtype {dtype:?}")
            }
        };
        inner.reshape(&self.w_shape)
    }

    fn dequantize_matmul(&self, xs: &Tensor) -> Result<Tensor> {
        let w = self.dequantize()?;
        // Dispatch to unquant. This uses some cublaslt for bias & on cuda always, so it is better
        let unquant = UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(
            w,
            self.bias.clone(),
        )))?;
        unquant.forward(xs)
    }

    pub fn with_bias(mut self, bias: Tensor) -> Self {
        self.bias = Some(bias);
        self
    }
}

impl QuantMethod for HqqLayer {
    fn new(method: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized,
    {
        match method {
            QuantMethodConfig::Gguf { .. }
            | QuantMethodConfig::Unquantized(_)
            | QuantMethodConfig::GptqAwq { .. }
            | QuantMethodConfig::Dummy
            | QuantMethodConfig::FP8 { .. }
            | QuantMethodConfig::Bnb { .. }
            | QuantMethodConfig::BlockwiseFP8 { .. }
            | QuantMethodConfig::PerTensorFP8 { .. }
            | QuantMethodConfig::Afq { .. }
            | QuantMethodConfig::MXFP4 { .. } => {
                unreachable!()
            }
            QuantMethodConfig::Hqq {
                tensor,
                bits,
                group_size,
                axis,
                optimization_steps,
                round_zeros,
                channel_wise,
                bias,
            } => {
                let cfg = HqqConfig {
                    bits,
                    group_size,
                    axis,
                    optimization_steps,
                    round_zeros: round_zeros.unwrap_or(false),
                    channel_wise: channel_wise.unwrap_or(true),
                };

                let this = Self::quantize(&tensor, tensor.device(), cfg)?;
                if let Some(bias) = bias {
                    Ok(this.with_bias(bias))
                } else {
                    Ok(this)
                }
            }
        }
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        self.dequantize()
    }

    fn embedding_forward_raw(&self, ids: &Tensor) -> Result<Tensor> {
        self.embedding_forward_raw_with_chunk_elements(ids, HQQ_EMBEDDING_CHUNK_ELEMENTS)
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        /*
        if self.cfg.force_dequantize {
            self.dequantize_matmul(a)
        } else {
            todo!()
        } */
        self.dequantize_matmul(a)
    }

    fn quantized_act_type(&self) -> Option<DType> {
        Some(self.scales.dtype())
    }

    fn add_delta_w(&self, _delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        inference_tensor::bail!("HQQ quantization does not support adding weight delta.")
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        (self.scales.dtype(), self.scales.device().clone())
    }

    fn has_bias(&self) -> bool {
        self.bias.is_some()
    }

    fn plan_isq(&self, request: &crate::IsqRequest) -> Result<crate::IsqPlanParams> {
        Ok(crate::plan_weight_isq(
            self.scales.dtype(),
            self.scales.device().clone(),
            self.w_shape.dims().to_vec(),
            request,
            true,
        ))
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        n_quantized: &AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        if dtype.is_none() || dtype == self.uqff_type() && imatrix_weight.is_none() {
            if self.w_q.device().same_device(&device) {
                return Ok(self);
            }
            return Ok(Arc::new(Self::from_parts(
                self.w_q.to_device(&device)?,
                self.scales.to_device(&device)?,
                self.zeros.to_device(&device)?,
                self.bias
                    .as_ref()
                    .map(|bias| bias.to_device(&device))
                    .transpose()?,
                self.w_shape.clone(),
                self.cfg,
            )));
        }

        let bits = match dtype {
            Some(IsqType::HQQ8) => HqqBits::Eight,
            Some(IsqType::HQQ4) => HqqBits::Four,
            other => {
                return Arc::new(crate::UnquantLinear::new(QuantMethodConfig::Unquantized(
                    inference_tensor::nn::Linear::new(self.dequantize()?, self.bias.clone()),
                ))?)
                .apply_isq(other, device, n_quantized, imatrix_weight, guard);
            }
        };
        let _acquired_quantize_guard = guard.acquire(&device);
        if imatrix_weight.is_some() {
            inference_tensor::bail!("HQQ does not support imatrix.");
        }

        n_quantized.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let cfg = HqqConfig {
            bits,
            group_size: ISQ_HQQ_GROUP_SIZE.try_into()?,
            axis: HqqAxis::Zero,
            optimization_steps: ISQ_HQQ_DEFAULT_OPT_STEPS,
            round_zeros: false,
            channel_wise: true,
        };
        let dequant = self.dequantize()?;
        let res = Self::quantize(&dequant, &device, cfg)?;
        if let Some(ref bias) = self.bias {
            let bias = bias
                .to_device(&device)?
                .to_dtype(res.dtype_and_device().0)?;
            Ok(Arc::new(res.with_bias(bias)))
        } else {
            Ok(Arc::new(res))
        }
    }
}

impl QuantizedSerde for HqqLayer {
    fn isq_serde_supported(&self) -> bool {
        true
    }
    fn name(&self) -> &'static str {
        "hqq"
    }
    fn uqff_type(&self) -> Option<IsqType> {
        match self.cfg.bits {
            HqqBits::Eight => Some(IsqType::HQQ8),
            HqqBits::Four => Some(IsqType::HQQ4),
            HqqBits::One | HqqBits::Two | HqqBits::Three => None,
        }
    }
    fn serialize_uqff(&self, prefix: &str, ty: IsqType) -> Result<Vec<UqffTensor>> {
        let Some(actual_ty) = self.uqff_type() else {
            inference_tensor::bail!("Cannot serialize unsupported HQQ bit width as UQFF.")
        };
        if ty != actual_ty {
            inference_tensor::bail!(
                "Cannot serialize HQQ layer as {ty}; actual type is {actual_ty}."
            );
        }

        let mut data = vec![
            UqffTensor::from_u8_scalar(
                format!("{prefix}.weight.format"),
                QuantizedSerdeType::Hqq as u8,
            ),
            UqffTensor::from_tensor(format!("{prefix}.weight"), &self.w_q)?,
            UqffTensor::from_tensor(format!("{prefix}.weight.scales"), &self.scales)?,
            UqffTensor::from_tensor(format!("{prefix}.weight.zeros"), &self.zeros)?,
            UqffTensor::from_u32_vec(
                format!("{prefix}.weight.shape"),
                self.w_shape.dims().iter().map(|dim| *dim as u32).collect(),
                vec![self.w_shape.dims().len()],
            ),
            UqffTensor::from_u8_scalar(format!("{prefix}.weight.bits"), self.cfg.bits as u8),
            UqffTensor::from_u32_scalar(
                format!("{prefix}.weight.group_size"),
                self.cfg.group_size.get() as u32,
            ),
            UqffTensor::from_u8_scalar(format!("{prefix}.weight.axis"), self.cfg.axis as u8),
            UqffTensor::from_u32_scalar(
                format!("{prefix}.weight.optimization_steps"),
                self.cfg.optimization_steps.unwrap_or(0) as u32,
            ),
            UqffTensor::from_u8_scalar(
                format!("{prefix}.weight.round_zeros"),
                self.cfg.round_zeros as u8,
            ),
            UqffTensor::from_u8_scalar(
                format!("{prefix}.weight.channel_wise"),
                self.cfg.channel_wise as u8,
            ),
        ];
        if let Some(bias) = &self.bias {
            data.push(UqffTensor::from_tensor(format!("{prefix}.bias"), bias)?);
        }
        Ok(data)
    }
    fn deserialize_uqff(
        reader: &UqffReader,
        prefix: &str,
        device: &Device,
        shard: Shard,
    ) -> Result<Arc<dyn QuantMethod>> {
        Ok(Arc::new(Self::from_uqff(reader, prefix, device, shard)?))
    }
    fn isq_type_from_uqff(reader: &UqffReader, prefix: &str) -> Result<IsqType> {
        match HqqBits::try_from(reader.load_u8_scalar(&format!("{prefix}.weight.bits"))? as usize)?
        {
            HqqBits::Eight => Ok(IsqType::HQQ8),
            HqqBits::Four => Ok(IsqType::HQQ4),
            HqqBits::One | HqqBits::Two | HqqBits::Three => {
                inference_tensor::bail!("Cannot convert HQQ bit width to an ISQ type.")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, atomic::AtomicUsize};

    use inference_tensor::{DType, Device, Result, Tensor};

    use super::{HqqAxis, HqqBits, HqqConfig, HqqLayer};
    use crate::{
        IsqType, QuantMethod, QuantizeOntoGuard, QuantizedSerde, Shard, UqffReader,
        uqff_version_tensors,
    };

    const TEST_VOCAB_SIZE: usize = 96;
    const TEST_EMBEDDING_DIM: usize = 32;
    // A 4-bit grid over this weight's ~2.5 range steps by ~0.17, so the mean error sits well under it.
    const HQQ4_MEAN_ERROR_BOUND: f32 = 0.1;

    fn test_weight() -> Result<Tensor> {
        let values = (0..TEST_VOCAB_SIZE * TEST_EMBEDDING_DIM)
            .map(|index| {
                let index = index as f32;
                (index * 0.017).sin() + (index * 0.013).cos() * 0.25
            })
            .collect::<Vec<_>>();
        Tensor::from_vec(values, (TEST_VOCAB_SIZE, TEST_EMBEDDING_DIM), &Device::Cpu)
    }

    fn test_layer_on_device(bits: HqqBits, device: &Device) -> Result<HqqLayer> {
        let weight = test_weight()?;
        HqqLayer::quantize(
            &weight,
            device,
            HqqConfig {
                bits,
                group_size: super::ISQ_HQQ_GROUP_SIZE.try_into()?,
                axis: HqqAxis::Zero,
                optimization_steps: Some(2),
                round_zeros: false,
                channel_wise: true,
            },
        )
    }

    // Accelerator builds test their own dequantization kernels; the host path has its own test.
    fn test_device() -> Result<Device> {
        #[cfg(feature = "metal")]
        {
            Device::new_metal(0)
        }
        #[cfg(not(feature = "metal"))]
        {
            Device::cuda_if_available(0)
        }
    }

    fn test_layer(bits: HqqBits) -> Result<HqqLayer> {
        test_layer_on_device(bits, &test_device()?)
    }

    fn assert_embedding_matches_dequantized_gather(layer: &HqqLayer) -> Result<()> {
        let device = layer.w_q.device().clone();
        let ids = Tensor::from_vec(vec![0u32, 63, 95, 17, 63, 64], (2, 3), &device)?;
        let actual = layer.embedding_forward_raw(&ids)?;
        let expected = layer
            .dequantize()?
            .index_select(&ids.flatten_all()?, 0)?
            .reshape((2, 3, TEST_EMBEDDING_DIM))?;

        assert_eq!(actual.dims(), &[2, 3, TEST_EMBEDDING_DIM]);
        assert_eq!(actual.dtype(), DType::F32);
        assert_eq!(actual.device().location(), device.location());
        let max_diff = (actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(max_diff <= 1e-6, "max_diff={max_diff}");
        Ok(())
    }

    // The ISQ widths dequantize on the host in every build, the wider one closer to the weights.
    #[test]
    fn host_dequantization_tracks_the_weights() -> Result<()> {
        let weight = test_weight()?;
        let mean_error = |bits| -> Result<f32> {
            let dequantized = test_layer_on_device(bits, &Device::Cpu)?.dequantize()?;
            (dequantized - &weight)?
                .abs()?
                .mean_all()?
                .to_scalar::<f32>()
        };
        let (four, eight) = (mean_error(HqqBits::Four)?, mean_error(HqqBits::Eight)?);
        assert!(
            eight < four && four < HQQ4_MEAN_ERROR_BOUND,
            "mean errors: 4-bit {four}, 8-bit {eight}"
        );
        Ok(())
    }

    // every width and dtype, on rows that do not fill the last word of ten 3-bit codes
    #[cfg(feature = "metal")]
    #[test]
    fn metal_dequantization_matches_the_exact_weights() -> Result<()> {
        const ROWS: usize = 64;
        const COLS: usize = 33;
        const THREE_BIT_CODES: usize = 10;
        let metal = Device::new_metal(0)?;
        for (bits, per_word) in [
            (HqqBits::Eight, 1),
            (HqqBits::Four, 2),
            (HqqBits::Three, THREE_BIT_CODES),
            (HqqBits::Two, 4),
            (HqqBits::One, 8),
        ] {
            let width = bits as usize;
            let words = ROWS.div_ceil(per_word);
            let word = |i: usize| (i as u32).wrapping_mul(0x9E37_79B1) >> 2;
            let word_bits = if per_word == THREE_BIT_CODES { 30 } else { 8 };
            // the first row's code is the highest bits
            let code = |row: usize, col: usize| {
                let (chunk, at) = (row / words, row % words);
                let shift = word_bits - width * (chunk + 1);
                (word(at * COLS + col) >> shift) & ((1 << width) - 1)
            };
            for (dtype, unit) in [
                (DType::F32, f32::EPSILON),
                (DType::F16, half::f16::EPSILON.to_f32()),
                (DType::BF16, half::bf16::EPSILON.to_f32()),
            ] {
                let read = |device: &Device| -> Result<Vec<f32>> {
                    let shape = (words, COLS);
                    let n = words * COLS;
                    let w_q = if per_word == THREE_BIT_CODES {
                        Tensor::from_vec((0..n).map(|i| word(i) as i32).collect(), shape, device)?
                    } else {
                        Tensor::from_vec((0..n).map(|i| word(i) as u8).collect(), shape, device)?
                    };
                    let column = |f: fn(usize) -> f32| -> Result<Tensor> {
                        Tensor::from_vec((0..COLS).map(f).collect(), (1, COLS), device)?
                            .to_dtype(dtype)
                    };
                    let layer = HqqLayer::from_parts(
                        w_q,
                        column(scale)?,
                        column(zero)?,
                        None,
                        (ROWS, COLS).into(),
                        HqqConfig {
                            bits,
                            group_size: ROWS.try_into()?,
                            axis: HqqAxis::Zero,
                            optimization_steps: None,
                            round_zeros: false,
                            channel_wise: true,
                        },
                    );
                    layer
                        .dequantize_w()?
                        .to_device(&Device::Cpu)?
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1()
                };
                let (got, host) = (read(&metal)?, read(&Device::Cpu)?);
                assert_eq!(got, host, "{width} bits {dtype:?}");
                for (i, got) in got.iter().enumerate() {
                    let want = (code(i / COLS, i % COLS) as f32 - zero(i % COLS)) * scale(i % COLS);
                    let limit = 2.0 * unit * want.abs();
                    assert!(
                        (got - want).abs() <= limit,
                        "{width} bits {dtype:?} at {i}: {got} for {want}"
                    );
                }
            }
        }
        Ok(())
    }

    // both exact in 8 bits
    #[cfg(feature = "metal")]
    fn scale(col: usize) -> f32 {
        (col + 1) as f32 / 64.0
    }

    #[cfg(feature = "metal")]
    fn zero(col: usize) -> f32 {
        (col % 5) as f32 * 0.25
    }

    inference_tensor::gpu_cases!(
        cuda_cases,
        [
            hqq4_embedding_matches_dequantized_gather,
            hqq4_uqff_embedding_matches_dequantized_gather,
            hqq8_embedding_matches_dequantized_gather,
            hqq_apply_isq_supports_capture_and_cross_format_requantization,
            hqq_embedding_accepts_empty_ids,
            hqq_embedding_chunks_preserve_shape_and_values
        ]
    );

    fn hqq4_embedding_matches_dequantized_gather() -> Result<()> {
        assert_embedding_matches_dequantized_gather(&test_layer(HqqBits::Four)?)
    }

    fn hqq8_embedding_matches_dequantized_gather() -> Result<()> {
        assert_embedding_matches_dequantized_gather(&test_layer(HqqBits::Eight)?)
    }

    fn hqq_apply_isq_supports_capture_and_cross_format_requantization() -> Result<()> {
        let device = test_device()?;
        let source = Arc::new(
            test_layer_on_device(HqqBits::Four, &device)?.with_bias(Tensor::ones(
                TEST_VOCAB_SIZE,
                DType::F32,
                &device,
            )?),
        ) as Arc<dyn QuantMethod>;
        let n_quantized = AtomicUsize::new(0);
        let captured = source.clone().apply_isq(
            None,
            device.clone(),
            &n_quantized,
            None,
            QuantizeOntoGuard::new(),
        )?;
        assert!(Arc::ptr_eq(&source, &captured));
        assert_eq!(captured.uqff_type(), Some(IsqType::HQQ4));
        assert!(captured.has_bias());

        let exact = source.clone().apply_isq(
            Some(IsqType::HQQ4),
            device.clone(),
            &n_quantized,
            None,
            QuantizeOntoGuard::new(),
        )?;
        assert!(Arc::ptr_eq(&source, &exact));

        let quantized = source.apply_isq(
            Some(IsqType::Q4_0),
            device,
            &n_quantized,
            None,
            QuantizeOntoGuard::new(),
        )?;
        assert_eq!(quantized.uqff_type(), Some(IsqType::Q4_0));
        Ok(())
    }

    fn hqq_embedding_chunks_preserve_shape_and_values() -> Result<()> {
        const TEST_CHUNK_ELEMENTS: usize = 45;
        let device = test_device()?;
        let ids = Tensor::from_vec(vec![95u32, 0, 64, 63, 17, 95], (1, 2, 3), &device)?;

        for bits in [HqqBits::Four, HqqBits::Eight] {
            let layer = test_layer_on_device(bits, &device)?;
            let actual =
                layer.embedding_forward_raw_with_chunk_elements(&ids, TEST_CHUNK_ELEMENTS)?;
            let expected = layer
                .dequantize()?
                .index_select(&ids.flatten_all()?, 0)?
                .reshape((1, 2, 3, TEST_EMBEDDING_DIM))?;

            assert_eq!(actual.dims(), &[1, 2, 3, TEST_EMBEDDING_DIM]);
            let actual_values = actual
                .flatten_all()?
                .to_device(&Device::Cpu)?
                .to_vec1::<f32>()?;
            let expected_values = expected
                .flatten_all()?
                .to_device(&Device::Cpu)?
                .to_vec1::<f32>()?;
            let max_diff = actual_values
                .iter()
                .zip(expected_values)
                .map(|(actual, expected)| (actual - expected).abs())
                .fold(0f32, f32::max);
            assert!(max_diff <= 1e-6, "bits={bits:?}, max_diff={max_diff}");
        }
        Ok(())
    }

    fn hqq_embedding_accepts_empty_ids() -> Result<()> {
        let device = test_device()?;
        let layer = test_layer_on_device(HqqBits::Four, &device)?;
        let ids = Tensor::zeros(
            super::HQQ_EMPTY_EMBEDDING_BACKING_ELEMENTS,
            DType::U32,
            &device,
        )?
        .narrow(0, 0, 0)?
        .reshape((2, 0, 3))?;
        let output = layer.embedding_forward_raw(&ids)?;

        assert_eq!(output.dims(), &[2, 0, 3, TEST_EMBEDDING_DIM]);
        assert_eq!(output.dtype(), DType::F32);
        assert_eq!(output.device().location(), device.location());
        Ok(())
    }

    fn hqq4_uqff_embedding_matches_dequantized_gather() -> Result<()> {
        let device = test_device()?;
        let layer = test_layer_on_device(HqqBits::Four, &device)?;
        let mut tensors = uqff_version_tensors();
        tensors.extend(layer.serialize_uqff("test.embedding", IsqType::HQQ4)?);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "inference-hqq-embedding-{}-{stamp}.uqff",
            std::process::id()
        ));
        safetensors::serialize_to_file(
            tensors.iter().map(|tensor| (tensor.name(), tensor)),
            None,
            &path,
        )
        .map_err(inference_tensor::Error::wrap)?;
        let reader = UqffReader::open(std::slice::from_ref(&path))?;
        let loaded = reader
            .load_linear("test.embedding", &device, Shard::default())?
            .unwrap();
        let ids = Tensor::from_vec(vec![95u32, 0, 64, 95], (2, 2), &device)?;
        let actual = loaded.embedding_forward_raw(&ids)?;
        let expected = layer
            .dequantize()?
            .index_select(&ids.flatten_all()?, 0)?
            .reshape((2, 2, TEST_EMBEDDING_DIM))?;
        let max_diff = (actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;

        drop(reader);
        let _ = std::fs::remove_file(path);
        assert!(max_diff <= 1e-6, "max_diff={max_diff}");
        Ok(())
    }
}

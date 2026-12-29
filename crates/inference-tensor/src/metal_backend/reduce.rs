use super::{MetalStorage, ROW_READS, SIMD_WIDTH, buffer_o, kernels};
use crate::backend::BackendDevice;
use crate::{DType, Layout, Result};
use candle_metal_kernels::metal::{ComputeCommandEncoder, ComputePipeline};
use objc2_metal::MTLSize;

// the most values one thread sums rather than a threadgroup
const SHORT_SUM: usize = 32;

// `SumParams` in sum.metal
#[repr(C)]
struct SumParams {
    count: u32,
    outer_rank: u32,
    inner_rank: u32,
}

/// Dimensions with their strides as sum.metal reads them: neighbours that step evenly merged, and never none.
#[derive(Default)]
struct Dims {
    dims: Vec<u32>,
    strides: Vec<u32>,
}

impl Dims {
    fn push(&mut self, dim: usize, stride: usize) {
        let (dim, stride) = (dim as u32, stride as u32);
        if dim == 1 {
            return;
        }
        match (self.dims.last_mut(), self.strides.last_mut()) {
            (Some(outer), Some(outer_stride)) if *outer_stride == dim * stride => {
                *outer *= dim;
                *outer_stride = stride;
            }
            _ => {
                self.dims.push(dim);
                self.strides.push(stride);
            }
        }
    }

    fn finish(mut self) -> Self {
        if self.dims.is_empty() {
            self.dims.push(1);
            self.strides.push(0);
        }
        self
    }
}

/// The threads that share a row of `dim` values.
pub(super) fn row_threads(dim: usize, pipeline: &ComputePipeline) -> usize {
    dim.div_ceil(ROW_READS)
        .next_multiple_of(SIMD_WIDTH)
        .min(pipeline.max_total_threads_per_threadgroup())
}

/// A threadgroup of `threads` per row.
pub(super) fn dispatch_rows(encoder: &ComputeCommandEncoder, rows: usize, threads: usize) {
    // the kernels keep up to 16 bytes a simdgroup
    encoder.set_threadgroup_memory_length(0, threads * size_of::<f32>());
    let groups = MTLSize {
        width: rows,
        height: 1,
        depth: 1,
    };
    let group = MTLSize {
        width: threads,
        height: 1,
        depth: 1,
    };
    encoder.dispatch_thread_groups(groups, group);
}

impl MetalStorage {
    /// A 16-bit sum over `sum_dims`, kept in f32 and rounded once.
    pub(super) fn sum_half(&self, layout: &Layout, sum_dims: &[usize]) -> Result<Self> {
        let (mut outer, mut inner) = (Dims::default(), Dims::default());
        let (mut outputs, mut count) = (1, 1);
        for (dim, (&size, &stride)) in layout.dims().iter().zip(layout.stride()).enumerate() {
            if sum_dims.contains(&dim) {
                count *= size;
                inner.push(size, stride);
            } else {
                outputs *= size;
                outer.push(size, stride);
            }
        }
        if outputs == 0 || count == 0 {
            return self.device.zeros_impl(&outputs.into(), self.dtype);
        }
        let (outer, inner) = (outer.finish(), inner.finish());
        let short = count <= SHORT_SUM;
        let name = match (self.dtype, short) {
            (DType::F16, false) => "sum_f16",
            (DType::F16, true) => "short_sum_f16",
            (DType::BF16, false) => "sum_bf16",
            (DType::BF16, true) => "short_sum_bf16",
            (dtype, _) => crate::bail!("sum_half is not implemented for {dtype:?}"),
        };
        let dst = self
            .device
            .new_buffer_builder()
            .with_size_for(outputs, self.dtype)
            .with_label(name)
            .build()?;
        let out = Self::new(dst, self.device.clone(), outputs, self.dtype);
        let pipeline = kernels::pipeline(&self.device.device, name)?;
        let guard = self.device.command_encoder()?;
        guard.set_label(name);
        let encoder: &ComputeCommandEncoder = guard.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        let src = buffer_o(&self.buffer, layout, self.dtype);
        encoder.set_input_buffer(0, Some(src.buffer), src.offset_in_bytes);
        encoder.set_output_buffer(1, Some(&out.buffer), 0);
        encoder.set_bytes(
            2,
            &SumParams {
                count: count as u32,
                outer_rank: outer.dims.len() as u32,
                inner_rank: inner.dims.len() as u32,
            },
        );
        let lists = [&outer.dims, &outer.strides, &inner.dims, &inner.strides];
        for (index, list) in (3..).zip(lists) {
            encoder.set_bytes_directly(index, size_of_val(&list[..]), list.as_ptr().cast());
        }
        if short {
            let threads = MTLSize {
                width: outputs,
                height: 1,
                depth: 1,
            };
            let group = MTLSize {
                width: outputs.min(pipeline.max_total_threads_per_threadgroup()),
                ..threads
            };
            encoder.dispatch_threads(threads, group);
        } else {
            dispatch_rows(encoder, outputs, row_threads(count, &pipeline));
        }
        drop(guard);
        Ok(out)
    }

    /// A 16-bit softmax of contiguous rows of `dim`, in f32 but for the inputs and the one rounding of its output.
    pub(crate) fn softmax_half(&self, layout: &Layout, dim: usize) -> Result<Self> {
        let name = match self.dtype {
            DType::F16 => "softmax_f16",
            DType::BF16 => "softmax_bf16",
            dtype => crate::bail!("softmax_half is not implemented for {dtype:?}"),
        };
        let count = layout.shape().elem_count();
        let dst = self
            .device
            .new_buffer_builder()
            .with_size_for(count, self.dtype)
            .with_label(name)
            .build()?;
        let out = Self::new(dst, self.device.clone(), count, self.dtype);
        if count == 0 {
            return Ok(out);
        }
        let pipeline = kernels::pipeline(&self.device.device, name)?;
        let guard = self.device.command_encoder()?;
        guard.set_label(name);
        let encoder: &ComputeCommandEncoder = guard.as_ref();
        encoder.set_compute_pipeline_state(&pipeline);
        let src = buffer_o(&self.buffer, layout, self.dtype);
        encoder.set_input_buffer(0, Some(src.buffer), src.offset_in_bytes);
        encoder.set_output_buffer(1, Some(&out.buffer), 0);
        encoder.set_bytes(2, &(dim as u32));
        dispatch_rows(encoder, count / dim, row_threads(dim, &pipeline));
        drop(guard);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::super::rounding::{HALVES, half_steps_off};
    use crate::nn::ops::softmax_last_dim;
    use crate::{DType, Device, Result, Tensor};

    // one rounding, and the f32 arithmetic before it
    const LIMIT: f64 = 1.02;

    crate::gpu_cases!(
        metal_cases,
        [
            sums_round_once,
            long_sums_round_once,
            empty_inputs_read_nothing,
            softmax_rounds_once
        ]
    );

    fn wide(t: &Tensor) -> Result<Tensor> {
        t.to_device(&Device::Cpu)?.to_dtype(DType::F64)
    }

    fn check_sum(x: &Tensor, dims: &[usize], half_step: f64, layout: &str) -> Result<()> {
        // f32's rounding of a thread's partial sums, against the values summed
        const PARTIALS: f64 = 1e-6;
        let got = x.sum_keepdim(dims)?;
        let exact = wide(x)?;
        let want = exact.sum_keepdim(dims)?;
        let floor = exact.abs()?.sum_keepdim(dims)?.max_all()?;
        let floor = floor.to_scalar::<f64>()? * PARTIALS;
        assert_eq!((got.dims(), got.dtype()), (want.dims(), x.dtype()));
        let off = half_steps_off(&got, &want, half_step, floor)?;
        assert!(
            off <= LIMIT,
            "{:?} {layout} over {dims:?}: {off} roundings",
            x.dtype()
        );
        Ok(())
    }

    fn sums_round_once() -> Result<()> {
        let metal = Device::new_metal(0)?;
        let base = Tensor::randn(0.1f32, 1., (5, 7, 37, 129), &Device::Cpu)?;
        for (dtype, half_step) in HALVES {
            let x = base.to_dtype(dtype)?.to_device(&metal)?;
            let layouts = [
                ("contiguous", x.clone()),
                ("few of each", x.narrow(1, 2, 2)?.narrow(3, 7, 3)?),
                ("narrowed", x.narrow(3, 2, 100)?.narrow(1, 1, 5)?),
                ("permuted", x.permute((2, 0, 3, 1))?),
                (
                    "broadcast",
                    x.narrow(1, 3, 1)?.broadcast_as((5, 7, 37, 129))?,
                ),
            ];
            for (layout, x) in &layouts {
                let sums: [&[usize]; 7] = [
                    &[3],
                    &[0],
                    &[1, 2],
                    &[2, 3],
                    &[0, 3],
                    &[3, 1],
                    &[0, 1, 2, 3],
                ];
                for dims in sums {
                    check_sum(x, dims, half_step, layout)?;
                }
            }
        }
        Ok(())
    }

    // a 16-bit partial sum stops growing once it dwarfs each term
    fn long_sums_round_once() -> Result<()> {
        const LONG: usize = 1 << 20;
        let metal = Device::new_metal(0)?;
        let base = Tensor::rand(0f32, 0.05, (2, LONG), &Device::Cpu)?;
        for (dtype, half_step) in HALVES {
            let x = base.to_dtype(dtype)?.to_device(&metal)?;
            check_sum(&x, &[1], half_step, "long rows")?;
            check_sum(&x.t()?, &[0], half_step, "long columns")?;
        }
        Ok(())
    }

    fn empty_inputs_read_nothing() -> Result<()> {
        let metal = Device::new_metal(0)?;
        for (dtype, _) in HALVES {
            let x = Tensor::zeros((3, 0), dtype, &metal)?;
            let sums = x.sum(1)?.to_dtype(DType::F32)?;
            assert_eq!(sums.to_vec1::<f32>()?, [0.; 3]);
            assert_eq!(x.sum(0)?.dims(), [0]);
            assert_eq!(softmax_last_dim(&x)?.dims(), [3, 0]);
            assert_eq!(softmax_last_dim(&x.t()?.contiguous()?)?.dims(), [0, 3]);
        }
        Ok(())
    }

    fn softmax_rounds_once() -> Result<()> {
        // half a step of f16's subnormals
        const FLOOR: f64 = 3e-8;
        let metal = Device::new_metal(0)?;
        for dim in [1, 2, 31, 129, 5000, 50_000] {
            let x = Tensor::randn(0f32, 6., (3, dim), &Device::Cpu)?;
            let hidden = Tensor::full(f32::NEG_INFINITY, (1, dim / 2), &Device::Cpu)?;
            let x = if dim > 1 {
                x.slice_assign(&[1..2, 0..dim / 2], &hidden)?
            } else {
                x
            };
            for (dtype, half_step) in HALVES {
                let x = x.to_dtype(dtype)?.to_device(&metal)?;
                let got = softmax_last_dim(&x)?;
                let want = softmax_last_dim(&wide(&x)?)?;
                let off = half_steps_off(&got, &want, half_step, FLOOR)?;
                assert!(off <= LIMIT, "{dtype:?} rows of {dim}: {off} roundings");
            }
        }
        Ok(())
    }
}

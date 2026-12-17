use crate::{Result, Tensor};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy)]
struct ArgSort {
    asc: bool,
    last_dim: usize,
}

impl ArgSort {
    fn asort<T: crate::WithDType>(&self, vs: &[T], layout: &crate::Layout) -> Result<Vec<u32>> {
        let vs = match layout.contiguous_offsets() {
            None => crate::bail!("input has to be contiguous"),
            Some((o1, o2)) => &vs[o1..o2],
        };
        #[allow(clippy::uninit_vec)]
        // Safety: indexes are set later in the parallelized section.
        let mut sort_indexes = unsafe {
            let el_count = layout.shape().elem_count();
            let mut v = Vec::with_capacity(el_count);
            v.set_len(el_count);
            v
        };
        if self.asc {
            sort_indexes
                .par_chunks_exact_mut(self.last_dim)
                .zip(vs.par_chunks_exact(self.last_dim))
                .for_each(|(indexes, vs)| {
                    indexes
                        .iter_mut()
                        .enumerate()
                        .for_each(|(i, v)| *v = i as u32);
                    indexes.sort_by(|&i, &j| {
                        vs[i as usize]
                            .partial_cmp(&vs[j as usize])
                            .unwrap_or(std::cmp::Ordering::Greater)
                    })
                });
        } else {
            sort_indexes
                .par_chunks_exact_mut(self.last_dim)
                .zip(vs.par_chunks_exact(self.last_dim))
                .for_each(|(indexes, vs)| {
                    indexes
                        .iter_mut()
                        .enumerate()
                        .for_each(|(i, v)| *v = i as u32);
                    indexes.sort_by(|&j, &i| {
                        vs[i as usize]
                            .partial_cmp(&vs[j as usize])
                            .unwrap_or(std::cmp::Ordering::Greater)
                    })
                });
        }
        Ok(sort_indexes)
    }
}

// a row padded to at most this many columns sorts its indices in shared memory (4 bytes a column, under 48 KiB)
#[cfg(feature = "cuda")]
const CUDA_SHARED_SORT_MAX_COLS: usize = 8192;
#[cfg(feature = "cuda")]
const CUDA_SORT_BLOCK: usize = 1024;

#[cfg(feature = "cuda")]
impl ArgSort {
    fn cuda_sort<T>(
        &self,
        src: &crate::cuda_backend::cudarc::driver::CudaSlice<T>,
        layout: &crate::Layout,
        dev: &crate::CudaDevice,
    ) -> Result<crate::cuda_backend::cudarc::driver::CudaSlice<u32>>
    where
        T: crate::WithDType + crate::cuda_backend::cudarc::driver::DeviceRepr,
    {
        use crate::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use crate::cuda_backend::{WrapErr, kernel_name, kernels};

        let el = layout.shape().elem_count();
        // SAFETY: every element is written by the kernels below.
        let dst = unsafe { dev.alloc::<u32>(el)? };
        if el == 0 {
            return Ok(dst);
        }
        let src = src.slice(layout.start_offset()..);
        let ncols_pad = self.last_dim.next_power_of_two();
        let to_i32 = |v: usize| i32::try_from(v).map_err(crate::Error::wrap);
        let (nrows, ncols, pad) = (
            to_i32(el / self.last_dim)?,
            to_i32(self.last_dim)?,
            to_i32(ncols_pad)?,
        );
        let order = if self.asc { "asc" } else { "desc" };
        if ncols_pad <= CUDA_SHARED_SORT_MAX_COLS {
            let func = dev.get_or_load_func(
                &kernel_name::<T>(&format!("asort_rows_{order}")),
                &kernels::REDUCE,
            )?;
            let cfg = LaunchConfig {
                grid_dim: (nrows as u32, 1, 1),
                block_dim: (ncols_pad.min(CUDA_SORT_BLOCK) as u32, 1, 1),
                shared_mem_bytes: (ncols_pad * std::mem::size_of::<u32>()) as u32,
            };
            let mut builder = func.builder();
            builder.arg(&src);
            builder.arg(&dst);
            crate::builder_arg!(builder, ncols, pad);
            // SAFETY: ffi.
            unsafe { builder.launch(cfg) }.w()?;
            return Ok(dst);
        }
        let padded = el / self.last_dim * ncols_pad;
        let blocks = |n: usize| -> Result<LaunchConfig> {
            Ok(LaunchConfig {
                grid_dim: (
                    u32::try_from(n.div_ceil(CUDA_SORT_BLOCK)).map_err(crate::Error::wrap)?,
                    1,
                    1,
                ),
                block_dim: (CUDA_SORT_BLOCK as u32, 1, 1),
                shared_mem_bytes: 0,
            })
        };
        // SAFETY: the fill kernel writes every padded element.
        let vals = unsafe { dev.alloc::<T>(padded)? };
        let idx = unsafe { dev.alloc::<u32>(padded)? };
        let fill = dev.get_or_load_func(&kernel_name::<T>("asort_fill"), &kernels::REDUCE)?;
        let mut builder = fill.builder();
        builder.arg(&src);
        builder.arg(&vals);
        builder.arg(&idx);
        crate::builder_arg!(builder, nrows, ncols, pad, i32::from(self.asc));
        // SAFETY: ffi.
        unsafe { builder.launch(blocks(padded)?) }.w()?;
        let step = dev.get_or_load_func(
            &kernel_name::<T>(&format!("asort_step_{order}")),
            &kernels::REDUCE,
        )?;
        let mut k = 2;
        while k <= pad {
            let mut j = k / 2;
            while j > 0 {
                let mut builder = step.builder();
                builder.arg(&vals);
                builder.arg(&idx);
                crate::builder_arg!(builder, nrows, pad, j, k);
                // SAFETY: ffi.
                unsafe { builder.launch(blocks(padded)?) }.w()?;
                j /= 2;
            }
            k *= 2;
        }
        let unpad = dev.get_or_load_func("asort_unpad", &kernels::REDUCE)?;
        let mut builder = unpad.builder();
        builder.arg(&idx);
        builder.arg(&dst);
        crate::builder_arg!(builder, nrows, ncols, pad);
        // SAFETY: ffi.
        unsafe { builder.launch(blocks(el)?) }.w()?;
        Ok(dst)
    }
}

impl crate::CustomOp1 for ArgSort {
    fn name(&self) -> &'static str {
        "argsort"
    }

    fn cpu_fwd(
        &self,
        storage: &crate::CpuStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::CpuStorage, crate::Shape)> {
        let sort_indexes = match storage {
            crate::CpuStorage::U8(vs) => self.asort(vs, layout)?,
            crate::CpuStorage::U32(vs) => self.asort(vs, layout)?,
            crate::CpuStorage::I16(vs) => self.asort(vs, layout)?,
            crate::CpuStorage::I32(vs) => self.asort(vs, layout)?,
            crate::CpuStorage::I64(vs) => self.asort(vs, layout)?,
            crate::CpuStorage::BF16(vs) => self.asort(vs, layout)?,
            crate::CpuStorage::F16(vs) => self.asort(vs, layout)?,
            crate::CpuStorage::F32(vs) => self.asort(vs, layout)?,
            crate::CpuStorage::F64(vs) => self.asort(vs, layout)?,
            crate::CpuStorage::F8E4M3(vs) => self.asort(vs, layout)?,
            // Dummy types don't support sorting
            crate::CpuStorage::F6E2M3(_) => {
                return Err(
                    crate::Error::UnsupportedDTypeForOp(crate::DType::F6E2M3, "argsort").bt(),
                );
            }
            crate::CpuStorage::F6E3M2(_) => {
                return Err(
                    crate::Error::UnsupportedDTypeForOp(crate::DType::F6E3M2, "argsort").bt(),
                );
            }
            crate::CpuStorage::F4(_) => {
                return Err(crate::Error::UnsupportedDTypeForOp(crate::DType::F4, "argsort").bt());
            }
            crate::CpuStorage::F8E8M0(_) => {
                return Err(
                    crate::Error::UnsupportedDTypeForOp(crate::DType::F8E8M0, "argsort").bt(),
                );
            }
        };
        let sort_indexes = crate::CpuStorage::U32(sort_indexes);
        Ok((sort_indexes, layout.shape().into()))
    }

    fn vulkan_fwd(
        &self,
        storage: &crate::VulkanStorage,
        layout: &crate::Layout,
    ) -> Result<Option<(crate::VulkanStorage, crate::Shape)>> {
        #[cfg(feature = "vulkan")]
        return Ok(
            crate::vulkan_backend::arg_sort(storage, layout, self.asc, self.last_dim)?
                .map(|out| (out, layout.shape().clone())),
        );
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (storage, layout);
            Ok(None)
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        storage: &crate::CudaStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::CudaStorage, crate::Shape)> {
        use crate::backend::BackendStorage;
        use crate::cuda_backend::CudaStorageSlice as S;

        let dev = storage.device();
        let dst = match &storage.slice {
            S::U8(src) => self.cuda_sort(src, layout, dev)?,
            S::U32(src) => self.cuda_sort(src, layout, dev)?,
            S::I64(src) => self.cuda_sort(src, layout, dev)?,
            S::BF16(src) => self.cuda_sort(src, layout, dev)?,
            S::F16(src) => self.cuda_sort(src, layout, dev)?,
            S::F32(src) => self.cuda_sort(src, layout, dev)?,
            S::F64(src) => self.cuda_sort(src, layout, dev)?,
            _ => {
                return Err(crate::Error::UnsupportedDTypeForOp(storage.dtype(), "argsort").bt());
            }
        };
        let dst = crate::CudaStorage {
            slice: S::U32(dst),
            device: dev.clone(),
        };
        Ok((dst, layout.shape().clone()))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        storage: &crate::MetalStorage,
        layout: &crate::Layout,
    ) -> Result<(crate::MetalStorage, crate::Shape)> {
        use crate::DType;
        use crate::backend::BackendStorage;

        let name = {
            if self.asc {
                match storage.dtype() {
                    DType::BF16 => "asort_asc_bf16",
                    DType::F16 => "asort_asc_f16",
                    DType::F32 => "asort_asc_f32",
                    DType::F64 => "asort_asc_f64",
                    DType::U8 => "asort_asc_u8",
                    DType::U32 => "asort_asc_u32",
                    DType::I16 => "asort_asc_i16",
                    DType::I32 => "asort_asc_i32",
                    DType::I64 => "asort_asc_i64",
                    DType::F8E4M3 => crate::bail!("Metal device does not yet support F8E4M3."),
                    DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                        return Err(crate::Error::UnsupportedDTypeForOp(
                            storage.dtype(),
                            "argsort",
                        )
                        .bt());
                    }
                }
            } else {
                match storage.dtype() {
                    DType::BF16 => "asort_desc_bf16",
                    DType::F16 => "asort_desc_f16",
                    DType::F32 => "asort_desc_f32",
                    DType::F64 => "asort_desc_f64",
                    DType::U8 => "asort_desc_u8",
                    DType::U32 => "asort_desc_u32",
                    DType::I16 => "asort_desc_i16",
                    DType::I32 => "asort_desc_i32",
                    DType::I64 => "asort_desc_i64",
                    DType::F8E4M3 => crate::bail!("Metal device does not yet support F8E4M3."),
                    DType::F6E2M3 | DType::F6E3M2 | DType::F4 | DType::F8E8M0 => {
                        return Err(crate::Error::UnsupportedDTypeForOp(
                            storage.dtype(),
                            "argsort",
                        )
                        .bt());
                    }
                }
            }
        };
        let device = storage.device();
        let kernels = device.kernels();
        let command_encoder = device.command_encoder()?;
        let el = layout.shape().elem_count();
        let ncols = self.last_dim;
        let nrows = el / ncols;
        let src = crate::metal_backend::buffer_o(storage.buffer(), layout, storage.dtype());
        let dst = device
            .new_buffer_builder()
            .with_size_for(el, DType::U32)
            .with_label("asort")
            .build()?;
        let ncols_pad = ncols.next_power_of_two();
        if ncols_pad > METAL_MAX_THREADGROUP {
            metal_merge_arg_sort(
                device,
                &command_encoder,
                storage.dtype(),
                nrows,
                ncols,
                src,
                &dst,
            )?;
            let dst = crate::MetalStorage::new(dst, device.clone(), el, DType::U32);
            return Ok((dst, layout.shape().clone()));
        }
        candle_metal_kernels::call_arg_sort(
            device.metal_device(),
            &command_encoder,
            kernels,
            name,
            nrows,
            ncols,
            ncols_pad,
            src,
            &dst,
        )
        .map_err(crate::Error::wrap)?;
        let dst = crate::MetalStorage::new(dst, device.clone(), el, DType::U32);
        Ok((dst, layout.shape().clone()))
    }
}

// Threads in a Metal threadgroup; candle's bitonic argsort runs a row in one, a thread per padded column
#[cfg(feature = "metal")]
const METAL_MAX_THREADGROUP: usize = 1024;
#[cfg(feature = "metal")]
const MLX_SORT_TN: usize = 8;

// MLX's ascending merge sort, as candle's `call_mlx_arg_sort`, whose multi-block path always merges as float32 and
// copies the indices out with the key dtype's width.
#[cfg(feature = "metal")]
fn metal_merge_arg_sort(
    device: &crate::MetalDevice,
    ep: &candle_metal_kernels::metal::CommandsGuard<'_>,
    dtype: crate::DType,
    nrows: usize,
    ncols: usize,
    src: candle_metal_kernels::BufferOffset,
    dst: &candle_metal_kernels::metal::Buffer,
) -> Result<()> {
    use crate::DType;
    use candle_metal_kernels::source::Source;
    use candle_metal_kernels::utils::EncoderProvider;
    use candle_metal_kernels::{Output, RESOURCE_OPTIONS, set_params};
    use objc2_metal::MTLSize;

    let (dtype_str, mlx_dtype) = match dtype {
        DType::U8 => ("uint8", candle_metal_kernels::DType::U8),
        DType::U32 => ("uint32", candle_metal_kernels::DType::U32),
        DType::I64 => ("int64", candle_metal_kernels::DType::I64),
        DType::F16 => ("float16", candle_metal_kernels::DType::F16),
        DType::BF16 => ("bfloat16", candle_metal_kernels::DType::BF16),
        DType::F32 => ("float32", candle_metal_kernels::DType::F32),
        other => {
            crate::bail!(
                "metal argsort past {METAL_MAX_THREADGROUP} columns does not support {other:?}"
            )
        }
    };
    let metal = device.metal_device();
    let kernels = device.kernels();
    let tn = MLX_SORT_TN;
    let bn = match ncols.div_ceil(tn) {
        257.. if dtype.size_in_bytes() <= 4 => 512,
        129.. => 256,
        _ => 128,
    };
    let nblocks = ncols.div_ceil(bn * tn);
    if nblocks == 1 {
        return candle_metal_kernels::call_mlx_arg_sort(
            metal, ep, kernels, mlx_dtype, nrows, ncols, src, dst,
        )
        .map_err(crate::Error::wrap);
    }
    let mut passes = 0;
    while (1 << passes) < nblocks {
        passes += 1;
    }
    let el = nrows * ncols;
    let new_buffer = |bytes: usize| {
        metal
            .new_buffer(bytes, RESOURCE_OPTIONS)
            .map_err(crate::Error::wrap)
    };
    let vals = [
        new_buffer(el * dtype.size_in_bytes())?,
        new_buffer(el * dtype.size_in_bytes())?,
    ];
    // pass p merges from idxs[p % 2] into idxs[(p + 1) % 2], so the last pass lands in dst
    let scratch = new_buffer(el * DType::U32.size_in_bytes())?;
    let idxs = if passes % 2 == 0 {
        [dst, &scratch]
    } else {
        [&scratch, dst]
    };
    let partitions = new_buffer(nrows * (nblocks + 1) * DType::U32.size_in_bytes())?;

    let guard = ep.encoder();
    let encoder: &candle_metal_kernels::metal::ComputeCommandEncoder = guard.as_ref();
    let load = |name: String| {
        kernels
            .load_pipeline(metal, Source::MlxSort, name)
            .map_err(crate::Error::wrap)
    };
    let grid = |width, height| MTLSize {
        width,
        height,
        depth: 1,
    };

    encoder.set_compute_pipeline_state(&load(format!(
        "sort_mbsort_{dtype_str}_uint32_bn{bn}_tn{tn}"
    ))?);
    set_params!(
        encoder,
        (
            &src,
            Output::new(&vals[0]),
            Output::new(idxs[0]),
            ncols as i32,
            1i32,
            1i32,
            nrows as i32,
            ncols as i64
        )
    );
    encoder.dispatch_thread_groups(grid(nblocks, nrows), grid(bn, 1));

    let partition = load(format!("partition_mbsort_{dtype_str}_uint32_bn{bn}_tn{tn}"))?;
    let merge = load(format!("merge_mbsort_{dtype_str}_uint32_bn{bn}_tn{tn}"))?;
    let partition_threads = (nblocks + 1).min(METAL_MAX_THREADGROUP);
    for pass in 0..passes {
        let (from, to) = (pass % 2, (pass + 1) % 2);
        let merge_tiles = 2i32 << pass;
        encoder.set_compute_pipeline_state(&partition);
        set_params!(
            encoder,
            (
                Output::new(&partitions),
                &vals[from],
                idxs[from],
                ncols as i32,
                merge_tiles,
                nblocks as i32
            )
        );
        encoder.dispatch_thread_groups(grid(1, nrows), grid(partition_threads, 1));
        encoder.set_compute_pipeline_state(&merge);
        set_params!(
            encoder,
            (
                &partitions,
                &vals[from],
                idxs[from],
                Output::new(&vals[to]),
                Output::new(idxs[to]),
                ncols as i32,
                merge_tiles,
                nblocks as i32
            )
        );
        encoder.dispatch_thread_groups(grid(nblocks, nrows), grid(bn, 1));
    }
    Ok(())
}

impl Tensor {
    /// Returns the indices that sort the tensor along the last dimension.
    ///
    /// If `asc` is `true`, sorting is in ascending order. Otherwise sorting is performed in
    /// descending order. The sort is unstable so there is no guarantees on the final order when it
    /// comes to ties.
    pub fn arg_sort_last_dim(&self, asc: bool) -> Result<Tensor> {
        if !self.is_contiguous() {
            return Err(crate::Error::RequiresContiguous {
                op: "arg_sort_last_dim",
            });
        }
        let last_dim = match self.dims().last() {
            None => crate::bail!("empty last-dim in arg-sort"),
            Some(last_dim) => *last_dim,
        };
        #[cfg(feature = "metal")]
        if !asc && self.device().is_metal() && last_dim.next_power_of_two() > METAL_MAX_THREADGROUP
        {
            let ascending = self.apply_op1_no_bwd(&ArgSort {
                asc: true,
                last_dim,
            })?;
            let reversed = Tensor::from_iter((0..last_dim as u32).rev(), self.device())?;
            return ascending.index_select(&reversed, crate::D::Minus1);
        }
        // No need for a backward pass for arg sort.
        self.apply_op1_no_bwd(&ArgSort { asc, last_dim })
    }

    /// Sorts the tensor along the last dimension, returns the sorted tensor together with the
    /// sorted indexes.
    ///
    /// If `asc` is `true`, sorting is in ascending order. Otherwise sorting is performed in
    /// descending order. The sort is unstable so there is no guarantees on the final order when it
    /// comes to ties.
    pub fn sort_last_dim(&self, asc: bool) -> Result<(Tensor, Tensor)> {
        if !self.is_contiguous() {
            return Err(crate::Error::RequiresContiguous {
                op: "sort_last_dim",
            });
        }
        let asort = self.arg_sort_last_dim(asc)?;
        let sorted = self.gather(&asort, crate::D::Minus1)?;
        Ok((sorted, asort))
    }
}

#[cfg(all(test, feature = "metal"))]
mod metal_tests {
    use crate::{DType, Device, Result, Tensor};

    #[test]
    fn metal_arg_sort_last_dim_matches_cpu() -> Result<()> {
        let metal = Device::new_metal(0)?;
        // 1025 is the first bitonic overflow, 4096 one MLX block, 10_000 and 70_000 even and odd merge pass counts
        for &ncols in &[7usize, 1024, 1025, 4096, 10_000, 70_000] {
            let vals: Vec<f32> = (0..2 * ncols)
                .map(|i| ((i as u64 * 2_654_435_761) % 251) as f32)
                .collect();
            let keys = Tensor::from_vec(vals, (2, ncols), &Device::Cpu)?;
            for dtype in [
                DType::F32,
                DType::U32,
                DType::BF16,
                DType::F16,
                DType::U8,
                DType::I64,
            ] {
                let cpu = keys.to_dtype(dtype)?;
                let gpu = cpu.to_device(&metal)?;
                for asc in [true, false] {
                    let want = cpu.arg_sort_last_dim(asc)?;
                    let got = gpu.arg_sort_last_dim(asc)?.to_device(&Device::Cpu)?;
                    // ties may order differently, so compare the keys each permutation gathers
                    let sorted =
                        |idx: &Tensor| cpu.gather(idx, 1)?.to_dtype(DType::F32)?.to_vec2::<f32>();
                    assert_eq!(
                        sorted(&got)?,
                        sorted(&want)?,
                        "ncols {ncols} {dtype:?} asc {asc}"
                    );
                }
            }
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    use crate::{DType, Device, Result, Tensor};

    crate::gpu_cases!(
        cuda_cases,
        [
            cuda_sort_matches_the_cpu_on_both_kernels,
            cuda_sort_pads_a_row_with_negatives
        ]
    );

    // Distinct keys (a stride coprime to the length) so the unstable sort has one answer; unsigned dtypes shift up.
    #[allow(clippy::cast_precision_loss)]
    fn distinct_rows(rows: usize, cols: usize, dtype: DType) -> Result<Tensor> {
        const STRIDE: usize = 7919;
        let values = (0..rows * cols)
            .map(|i| ((i % cols) * STRIDE % cols + (i / cols) * 3) as f32 - cols as f32 / 2.0)
            .collect::<Vec<_>>();
        let keys = Tensor::from_vec(values, (rows, cols), &Device::Cpu)?;
        let keys = if matches!(dtype, DType::U8 | DType::U32) {
            keys.affine(1.0, (cols / 2) as f64)?
        } else {
            keys
        };
        keys.to_dtype(dtype)
    }

    fn cuda_sort_matches_the_cpu_on_both_kernels() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        // up to 8192 columns the shared-memory rows kernel runs (1500 loops past 1024 threads); past it the global one
        let cases = [
            (3usize, 5usize, DType::F32),
            (1500, 4, DType::F32),
            (8192, 2, DType::F32),
            (8193, 2, DType::F32),
            (20_000, 1, DType::F32),
            (1500, 3, DType::I64),
            (9000, 1, DType::I64),
            (300, 2, DType::F64),
            (9000, 1, DType::F64),
            (9000, 1, DType::U32),
            (200, 3, DType::BF16),
            (200, 3, DType::F16),
            (200, 2, DType::U8),
        ];
        for (cols, rows, dtype) in cases {
            // one extra leading row, narrowed off, puts the CUDA view at a nonzero offset
            let keys = distinct_rows(rows + 1, cols, dtype)?;
            let cpu = keys.narrow(0, 1, rows)?;
            let cuda = keys.to_device(&device)?.narrow(0, 1, rows)?;
            for asc in [true, false] {
                let expected = cpu.arg_sort_last_dim(asc)?.to_vec2::<u32>()?;
                assert_eq!(
                    cuda.arg_sort_last_dim(asc)?.to_vec2::<u32>()?,
                    expected,
                    "{cols} {dtype:?} {asc}"
                );
                let (values, indices) = cuda.sort_last_dim(asc)?;
                assert_eq!(
                    indices.to_vec2::<u32>()?,
                    expected,
                    "sort {cols} {dtype:?} {asc}"
                );
                let (expected_values, _) = cpu.sort_last_dim(asc)?;
                assert_eq!(
                    values.to_dtype(DType::F64)?.to_vec2::<f64>()?,
                    expected_values.to_dtype(DType::F64)?.to_vec2::<f64>()?,
                    "sort values {cols} {dtype:?} {asc}"
                );
            }
        }
        Ok(())
    }

    // Three columns pad to four, so the padding has to sort past every value in either direction and dtype.
    fn cuda_sort_pads_a_row_with_negatives() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let row = Tensor::new(&[[-3f32, -1., -2.]], &device)?;
        let (desc, desc_ids) = row.sort_last_dim(false)?;
        assert_eq!(desc.to_vec2::<f32>()?, [[-1., -2., -3.]]);
        assert_eq!(desc_ids.to_vec2::<u32>()?, [[1, 2, 0]]);
        let (asc, asc_ids) = row.sort_last_dim(true)?;
        assert_eq!(asc.to_vec2::<f32>()?, [[-3., -2., -1.]]);
        assert_eq!(asc_ids.to_vec2::<u32>()?, [[0, 2, 1]]);
        for dtype in [DType::BF16, DType::F16] {
            let row = Tensor::new(&[[-3f32, 1., -2.]], &device)?.to_dtype(dtype)?;
            assert_eq!(
                row.arg_sort_last_dim(false)?.to_vec2::<u32>()?,
                [[1, 2, 0]],
                "{dtype:?}"
            );
            let row = Tensor::new(&[[3f32, -1., 2.]], &device)?.to_dtype(dtype)?;
            assert_eq!(
                row.arg_sort_last_dim(true)?.to_vec2::<u32>()?,
                [[1, 2, 0]],
                "{dtype:?}"
            );
        }
        Ok(())
    }
}

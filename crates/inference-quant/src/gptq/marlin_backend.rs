use crate::utils::slice_ptr;

use super::marlin_ffi::{
    HAVE_MARLIN_KERNELS, awq_marlin_repack, gptq_marlin_repack, marlin_awq_4bit_bf16,
    marlin_awq_4bit_f16, marlin_gptq_4bit_bf16, marlin_gptq_4bit_f16,
};
use half::{bf16, f16};
use inference_tensor::backend::BackendStorage;
use inference_tensor::cuda_backend::cudarc::driver::DevicePtr;
use inference_tensor::{CpuStorage, CudaStorage, DType, Layout, Result, Shape, Storage, Tensor};

const BITS: i32 = 4;
// 4-bit codes in a word
const PACK: usize = 8;

struct MarlinMatMul {
    workspace: Tensor,
    // AWQ's; GPTQ's are all the middle code, which its kernel holds
    qzeros: Option<Tensor>,
}

impl MarlinMatMul {
    fn cuda_fwd_t<
        T: inference_tensor::cuda_backend::CudaDType
            + inference_tensor::cuda_backend::cudarc::driver::DeviceRepr,
    >(
        &self,
        x: &CudaStorage,
        x_l: &Layout,
        qweight: &CudaStorage,
        qweight_l: &Layout,
        scale: &CudaStorage,
        scale_l: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let dev = qweight.device();
        let x_shape = x_l.dims();
        let weight_shape = qweight_l.dims();
        let scale_shape = scale_l.dims();

        let size_k = weight_shape[0] * PACK * 2; //marlin format
        let size_n = weight_shape[1] / 2; //marlin format

        let (Some((&width, rows)), true) = (x_shape.split_last(), x_l.is_contiguous()) else {
            inference_tensor::bail!("Marlin takes contiguous rows")
        };
        if width != size_k {
            inference_tensor::bail!("Marlin layer of {size_k} inputs got {width}")
        }
        let size_m: usize = rows.iter().product();
        let out_shape = [rows, &[size_n]].concat();
        let oshape: Shape = out_shape.into();

        // Get cuda slices for all tensors
        let input = x.as_cuda_slice::<T>()?;
        let qw = qweight.as_cuda_slice::<i32>()?;
        let qs = scale.as_cuda_slice::<T>()?;

        // Get cuda views for all tensors
        let (input, _input_guard) = slice_ptr(input, x_l.start_offset());
        let (qw, _qw_guard) = slice_ptr(qw, qweight_l.start_offset());
        let (qs, _qs_guard) = slice_ptr(qs, scale_l.start_offset());

        let elem_count = oshape.elem_count();
        let out = unsafe { dev.alloc::<T>(elem_count) }?;

        let (out_ptr, out_guard) = out.device_ptr(out.stream());
        let in_ptr = input as *const core::ffi::c_void;
        let qw_ptr = qw as *const core::ffi::c_void;
        let qs_ptr = qs as *const core::ffi::c_void;
        let workspace_ptr = {
            let (workspace, workspace_l) = self.workspace.storage_and_layout();
            let workspace = match &*workspace {
                Storage::Cuda(p) => p,
                _ => inference_tensor::bail!("workspace must be a cuda tensor"),
            };
            let workspace_ = workspace.as_cuda_slice::<u32>()?;
            let (workspace_, _workspace_guard) = slice_ptr(workspace_, workspace_l.start_offset());
            workspace_ as *const core::ffi::c_void
        };

        let qzeros_ptr = if let Some(qzeros_tensor) = &self.qzeros {
            let (qzeros, qzeros_l) = qzeros_tensor.storage_and_layout();
            let qzeros = match &*qzeros {
                Storage::Cuda(p) => p,
                _ => inference_tensor::bail!("qzeros must be a cuda tensor"),
            };
            let qzeros_ = qzeros.as_cuda_slice::<i32>()?;
            let (qzeros_, _qzeros_guard) = slice_ptr(qzeros_, qzeros_l.start_offset());
            qzeros_ as *const core::ffi::c_void
        } else {
            std::ptr::null()
        };

        let groupsize: i32 = if scale_shape[0] == 1 {
            -1i32
        } else {
            (size_k / scale_shape[0]) as i32
        };
        if !HAVE_MARLIN_KERNELS {
            inference_tensor::bail!(
                "Marlin INT4xF16 matmul kernels were not compiled, please raise an issue."
            )
        }
        let status = unsafe {
            match (x.dtype(), self.qzeros.is_some()) {
                (DType::F16, true) => marlin_awq_4bit_f16(
                    in_ptr,
                    qw_ptr as *const i32,
                    qs_ptr,
                    qzeros_ptr,
                    out_ptr as *const core::ffi::c_void,
                    size_m as i32,
                    size_k as i32,
                    size_n as i32,
                    workspace_ptr,
                    groupsize,
                    dev.cuda_stream().cu_stream() as i64,
                ),
                (DType::F16, false) => marlin_gptq_4bit_f16(
                    in_ptr,
                    qw_ptr as *const i32,
                    qs_ptr,
                    qzeros_ptr,
                    out_ptr as *const core::ffi::c_void,
                    size_m as i32,
                    size_k as i32,
                    size_n as i32,
                    workspace_ptr,
                    groupsize,
                    dev.cuda_stream().cu_stream() as i64,
                ),
                (DType::BF16, true) => marlin_awq_4bit_bf16(
                    in_ptr,
                    qw_ptr as *const i32,
                    qs_ptr,
                    qzeros_ptr,
                    out_ptr as *const core::ffi::c_void,
                    size_m as i32,
                    size_k as i32,
                    size_n as i32,
                    workspace_ptr,
                    groupsize,
                    dev.cuda_stream().cu_stream() as i64,
                ),
                (DType::BF16, false) => marlin_gptq_4bit_bf16(
                    in_ptr,
                    qw_ptr as *const i32,
                    qs_ptr,
                    qzeros_ptr,
                    out_ptr as *const core::ffi::c_void,
                    size_m as i32,
                    size_k as i32,
                    size_n as i32,
                    workspace_ptr,
                    groupsize,
                    dev.cuda_stream().cu_stream() as i64,
                ),
                (dtype, _) => {
                    inference_tensor::bail!("Marlin does not support {dtype:?} activations")
                }
            }
        };
        if status != 0 {
            inference_tensor::bail!("Marlin matmul failed with CUDA status {status}");
        }

        drop(out_guard);

        let out = CudaStorage::wrap_cuda_slice(out, dev.clone());
        Ok((out, oshape))
    }
}

impl inference_tensor::CustomOp3 for MarlinMatMul {
    fn name(&self) -> &'static str {
        "MarlinMatMul"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        inference_tensor::bail!("no cpu support for MarlinMatMul")
    }

    fn cuda_fwd(
        &self,
        x: &CudaStorage,
        x_l: &Layout,
        qweight: &CudaStorage,
        qweight_l: &Layout,
        scale: &CudaStorage,
        scale_l: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        match x.dtype() {
            DType::F16 => self.cuda_fwd_t::<f16>(x, x_l, qweight, qweight_l, scale, scale_l),
            DType::BF16 => self.cuda_fwd_t::<bf16>(x, x_l, qweight, qweight_l, scale, scale_l),
            dt => {
                inference_tensor::bail!("MarlinMatMul is only supported for f16 and bf16 ({dt:?})")
            }
        }
    }
}

pub fn marlin_matmul(
    x: &Tensor,
    qweight: &Tensor,
    scale: &Tensor,
    qzeros: &Option<Tensor>,
    workspace: &Tensor,
) -> Result<Tensor> {
    let op = MarlinMatMul {
        qzeros: qzeros.to_owned(),
        workspace: workspace.to_owned(),
    };
    x.apply_op3(qweight, scale, op)
}

struct MarlinRepack {
    // GPTQ's inputs in the order of their groups; none for AWQ
    perm: Option<Tensor>,
    k: i32,
}

impl MarlinRepack {
    fn cuda_fwd_t<
        T: inference_tensor::cuda_backend::CudaDType
            + inference_tensor::cuda_backend::cudarc::driver::DeviceRepr,
    >(
        &self,
        qweight: &CudaStorage,
        qweight_l: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let dev = qweight.device();
        let q_shape = qweight_l.dims();
        let mut out_shape: Vec<usize> = q_shape.to_vec();
        if self.perm.is_none() {
            out_shape[0] = out_shape[0] / PACK / 2;
            out_shape[1] = out_shape[1] * PACK * 2;
        } else {
            out_shape[0] /= 2;
            out_shape[1] *= 2;
        }

        let oshape: Shape = out_shape.into();

        // Get cuda slices for all tensors
        let q = qweight.as_cuda_slice::<T>()?;

        let elem_count = oshape.elem_count();
        let out = unsafe { dev.alloc::<T>(elem_count) }?;

        let (out_ptr, out_guard) = out.device_ptr(out.stream());
        let (q_ptr, _q_guard) = slice_ptr(q, qweight_l.start_offset());

        let perm_ptr = if let Some(perm_tensor) = &self.perm {
            let (perm_, perm_l) = perm_tensor.storage_and_layout();
            let perm_ = match &*perm_ {
                Storage::Cuda(p) => p,
                _ => inference_tensor::bail!("perm must be a cuda tensor"),
            };
            let perm_ = perm_.as_cuda_slice::<u32>()?;
            let (perm_, _perm_guard) = slice_ptr(perm_, perm_l.start_offset());
            perm_ as *const core::ffi::c_void
        } else {
            std::ptr::null()
        };

        if HAVE_MARLIN_KERNELS {
            unsafe {
                if self.perm.is_none() {
                    awq_marlin_repack(
                        q_ptr as *const core::ffi::c_void,
                        perm_ptr,
                        out_ptr as *const core::ffi::c_void,
                        q_shape[0] as i32,
                        q_shape[1] as i32,
                        BITS,
                        dev.cuda_stream().cu_stream() as i64,
                    )
                } else {
                    gptq_marlin_repack(
                        q_ptr as *const core::ffi::c_void,
                        perm_ptr,
                        out_ptr as *const core::ffi::c_void,
                        self.k,
                        q_shape[1] as i32,
                        BITS,
                        dev.cuda_stream().cu_stream() as i64,
                    )
                }
            }
        } else {
            inference_tensor::bail!(
                "Not compiled with marlin kernels, but attempted to use one. Please raise an issue."
            );
        }

        drop(out_guard);

        let out = CudaStorage::wrap_cuda_slice(out, dev.clone());
        Ok((out, oshape))
    }
}

impl inference_tensor::CustomOp1 for MarlinRepack {
    fn name(&self) -> &'static str {
        "MarlinRepack"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        inference_tensor::bail!("no cpu support for MarlinRepack")
    }

    fn cuda_fwd(&self, qweight: &CudaStorage, qweight_l: &Layout) -> Result<(CudaStorage, Shape)> {
        match qweight.dtype() {
            DType::U32 => self.cuda_fwd_t::<u32>(qweight, qweight_l),
            DType::I32 => self.cuda_fwd_t::<i32>(qweight, qweight_l),
            dt => inference_tensor::bail!(
                "MarlinRepack is only supported for i32/u32 weight ({dt:?})"
            ),
        }
    }
}

pub fn marlin_weight_repack(
    qweight: &Tensor,
    perm: &Option<Tensor>,
    size_k: usize,
) -> Result<Tensor> {
    let op = MarlinRepack {
        perm: perm.to_owned(),
        k: size_k as i32,
    };
    qweight.apply_op1(op)
}

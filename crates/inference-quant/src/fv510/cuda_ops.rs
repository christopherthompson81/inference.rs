//! CUDA FFI and tensor wrappers for FV510 trellis and Neutrino-2 packed NF kernels.

#![allow(clippy::too_many_arguments)]

use std::ffi::c_void;

use inference_tensor::{CudaDevice, DType, Device, Result, Storage, Tensor};

use crate::utils::slice_ptr;

inference_tensor::kernel_library! {
    library = "inferencequant";
    path = option_env!("INFERENCE_KERNEL_LIB_INFERENCEQUANT").unwrap_or("");
    id = option_env!("INFERENCE_KERNEL_ID_INFERENCEQUANT").unwrap_or("");
    unsafe extern "C" {
        fn fv510_rotate_f32(
            src: *const f32,
            dst: *mut f32,
            signs: *const f32,
            q_mat: *const f32,
            num_rows: i32,
            in_features: i32,
            had_size: i32,
            q_size: i32,
            stream: *mut c_void,
        );

        fn fv510_tb_gemv_f32(
            x_rot: *const f32,
            tiles: *const u8,
            alphas: *const f32,
            lut_i8: *const i8,
            out: *mut f32,
            num_rows: i32,
            rows: i32,
            in_padded: i32,
            rate: i32,
            stream: *mut c_void,
        );

        fn fv510_tb_gather_gemv_f32(
            x_rot: *const f32,
            indices: *const u32,
            tiles: *const u8,
            rates: *const u8,
            expert_offsets: *const u32,
            alphas: *const f32,
            lut_i8: *const i8,
            bias: *const f32,
            out: *mut f32,
            total_pairs: i32,
            out_features: i32,
            in_padded: i32,
            topk: i32,
            x_has_topk: i32,
            stream: *mut c_void,
        );

        fn fv510_tb_grouped_gemm_f32(
            x_rot: *const f32,
            indices: *const u32,
            counts_scratch: *mut u32,
            offsets_scratch: *mut u32,
            sorted_pairs_scratch: *mut u32,
            tiles: *const u8,
            rates: *const u8,
            expert_offsets: *const u32,
            alphas: *const f32,
            lut_i8: *const i8,
            bias: *const f32,
            out: *mut f32,
            total_pairs: i32,
            num_experts: i32,
            out_features: i32,
            in_padded: i32,
            topk: i32,
            x_has_topk: i32,
            stream: *mut c_void,
        );

        fn neutrino_nf_gemv_f32(
            x_rot: *const f32,
            nf_data: *const u32,
            nf_table: *const i32,
            out: *mut f32,
            num_rows: i32,
            rows: i32,
            cols: i32,
            groups: i32,
            stride: i32,
            group_size: i32,
            bits: i32,
            stream: *mut c_void,
        );

        fn neutrino_nf_dequant_bf16(
            nf_data: *const u32,
            nf_table: *const i32,
            out_w: *mut half::bf16,
            rows: i32,
            cols: i32,
            groups: i32,
            stride: i32,
            group_size: i32,
            bits: i32,
            stream: *mut c_void,
        );

        fn fv510_tb_dequant_bf16(
            tiles: *const u8,
            alphas: *const f32,
            lut_i8: *const i8,
            out_w: *mut half::bf16,
            rows: i32,
            in_padded: i32,
            rate: i32,
            stream: *mut c_void,
        );

        fn neutrino_head_gather_f32(
            y4: *const f32,
            y3: *const f32,
            y_tail: *const f32,
            y_rest: *const f32,
            nf_pos: *const u32,
            out: *mut f32,
            num_rows: i32,
            vocab: i32,
            n4: i32,
            n3: i32,
            n_tail: i32,
            n_rest: i32,
            stream: *mut c_void,
        );
    }
}

fn cuda_dev(device: &Device) -> Result<&CudaDevice> {
    match device {
        Device::Cuda(dev) => Ok(dev),
        other => inference_tensor::bail!("FV510 CUDA kernel requires CUDA device, got {other:?}"),
    }
}

fn alloc_f32_cuda(device: &Device, shape: Vec<usize>) -> Result<Tensor> {
    unsafe { Tensor::empty(shape, DType::F32, device) }
}

pub fn cuda_rotate_f32(
    x_f32: &Tensor,
    signs: &Tensor,
    q_mat: &Tensor,
    num_rows: usize,
    in_features: usize,
    had_size: usize,
    q_size: usize,
) -> Result<Tensor> {
    let x_f32 = x_f32.contiguous()?;
    let dev = cuda_dev(x_f32.device())?;
    let in_padded = had_size * q_size;
    let out = alloc_f32_cuda(x_f32.device(), vec![num_rows, in_padded])?;

    {
        let (x_st, x_l) = x_f32.storage_and_layout();
        let (s_st, s_l) = signs.storage_and_layout();
        let (q_st, q_l) = q_mat.storage_and_layout();
        let (o_st, o_l) = out.storage_and_layout();

        let (Storage::Cuda(x_cs), Storage::Cuda(s_cs), Storage::Cuda(q_cs), Storage::Cuda(o_cs)) =
            (&*x_st, &*s_st, &*q_st, &*o_st)
        else {
            inference_tensor::bail!("fv510_rotate_f32 expects CUDA tensors");
        };

        let (x_ptr, _xg) = slice_ptr(x_cs.as_cuda_slice::<f32>()?, x_l.start_offset());
        let (s_ptr, _sg) = slice_ptr(s_cs.as_cuda_slice::<f32>()?, s_l.start_offset());
        let (q_ptr, _qg) = slice_ptr(q_cs.as_cuda_slice::<f32>()?, q_l.start_offset());
        let (o_ptr, _og) = slice_ptr(o_cs.as_cuda_slice::<f32>()?, o_l.start_offset());

        unsafe {
            fv510_rotate_f32(
                x_ptr as *const f32,
                o_ptr as *mut f32,
                s_ptr as *const f32,
                q_ptr as *const f32,
                num_rows as i32,
                in_features as i32,
                had_size as i32,
                q_size as i32,
                dev.cuda_stream().cu_stream() as *mut c_void,
            );
        }
    }
    Ok(out)
}

pub fn cuda_tb_gemv_f32(
    x_rot: &Tensor,
    tiles: &Tensor,
    alphas_f32: &Tensor,
    lut_u8: &Tensor,
    num_rows: usize,
    rows: usize,
    in_padded: usize,
    rate: u8,
) -> Result<Tensor> {
    // For prefill (M >= 16) on moderate-sized matrices, dequantize W_rot -> BF16 and use cuBLAS Tensor Cores.
    if num_rows >= 16 && rows <= 16_384 {
        let dev = cuda_dev(x_rot.device())?;
        let w_bf16 = unsafe { Tensor::empty((rows, in_padded), DType::BF16, x_rot.device())? };
        {
            let (t_st, t_l) = tiles.storage_and_layout();
            let (a_st, a_l) = alphas_f32.storage_and_layout();
            let (l_st, l_l) = lut_u8.storage_and_layout();
            let (w_st, w_l) = w_bf16.storage_and_layout();
            let (
                Storage::Cuda(t_cs),
                Storage::Cuda(a_cs),
                Storage::Cuda(l_cs),
                Storage::Cuda(w_cs),
            ) = (&*t_st, &*a_st, &*l_st, &*w_st)
            else {
                inference_tensor::bail!("fv510_tb_dequant_bf16 expects CUDA tensors");
            };
            let (t_ptr, _tg) = slice_ptr(t_cs.as_cuda_slice::<u8>()?, t_l.start_offset());
            let (a_ptr, _ag) = slice_ptr(a_cs.as_cuda_slice::<f32>()?, a_l.start_offset());
            let (l_ptr, _lg) = slice_ptr(l_cs.as_cuda_slice::<u8>()?, l_l.start_offset());
            let (w_ptr, _wg) = slice_ptr(w_cs.as_cuda_slice::<half::bf16>()?, w_l.start_offset());
            unsafe {
                fv510_tb_dequant_bf16(
                    t_ptr as *const u8,
                    a_ptr as *const f32,
                    l_ptr as *const i8,
                    w_ptr as *mut half::bf16,
                    rows as i32,
                    in_padded as i32,
                    i32::from(rate),
                    dev.cuda_stream().cu_stream() as *mut c_void,
                );
            }
        }
        let x_bf16 = x_rot.to_dtype(DType::BF16)?;
        return x_bf16.matmul(&w_bf16.t()?)?.to_dtype(DType::F32);
    }

    let dev = cuda_dev(x_rot.device())?;
    let out = alloc_f32_cuda(x_rot.device(), vec![num_rows, rows])?;

    {
        let (x_st, x_l) = x_rot.storage_and_layout();
        let (t_st, t_l) = tiles.storage_and_layout();
        let (a_st, a_l) = alphas_f32.storage_and_layout();
        let (l_st, l_l) = lut_u8.storage_and_layout();
        let (o_st, o_l) = out.storage_and_layout();

        let (
            Storage::Cuda(x_cs),
            Storage::Cuda(t_cs),
            Storage::Cuda(a_cs),
            Storage::Cuda(l_cs),
            Storage::Cuda(o_cs),
        ) = (&*x_st, &*t_st, &*a_st, &*l_st, &*o_st)
        else {
            inference_tensor::bail!("fv510_tb_gemv_f32 expects CUDA tensors");
        };

        let (x_ptr, _xg) = slice_ptr(x_cs.as_cuda_slice::<f32>()?, x_l.start_offset());
        let (t_ptr, _tg) = slice_ptr(t_cs.as_cuda_slice::<u8>()?, t_l.start_offset());
        let (a_ptr, _ag) = slice_ptr(a_cs.as_cuda_slice::<f32>()?, a_l.start_offset());
        let (l_ptr, _lg) = slice_ptr(l_cs.as_cuda_slice::<u8>()?, l_l.start_offset());
        let (o_ptr, _og) = slice_ptr(o_cs.as_cuda_slice::<f32>()?, o_l.start_offset());

        unsafe {
            fv510_tb_gemv_f32(
                x_ptr as *const f32,
                t_ptr as *const u8,
                a_ptr as *const f32,
                l_ptr as *const i8,
                o_ptr as *mut f32,
                num_rows as i32,
                rows as i32,
                in_padded as i32,
                i32::from(rate),
                dev.cuda_stream().cu_stream() as *mut c_void,
            );
        }
    }
    Ok(out)
}

pub fn cuda_tb_gather_gemv_f32(
    x_rot: &Tensor,
    indices_u32: &Tensor,
    tiles: &Tensor,
    rates: &Tensor,
    expert_offsets: &Tensor,
    alphas_f32: &Tensor,
    lut_u8: &Tensor,
    bias_f32: Option<&Tensor>,
    total_pairs: usize,
    num_experts: usize,
    out_features: usize,
    in_padded: usize,
    topk: usize,
    x_has_topk: bool,
) -> Result<Tensor> {
    let indices_u32 = indices_u32.to_dtype(DType::U32)?.contiguous()?;
    let dev = cuda_dev(x_rot.device())?;
    let out = alloc_f32_cuda(x_rot.device(), vec![total_pairs, out_features])?;
    let bias_f32_contig = bias_f32
        .map(|b| b.to_dtype(DType::F32)?.contiguous())
        .transpose()?;
    let use_grouped = total_pairs >= 32 && num_experts > 0;
    let (counts_buf, offsets_buf, sorted_buf) = if use_grouped {
        (
            Some(unsafe { Tensor::empty((num_experts,), DType::U32, x_rot.device())? }),
            Some(unsafe { Tensor::empty((num_experts + 1,), DType::U32, x_rot.device())? }),
            Some(unsafe { Tensor::empty((total_pairs,), DType::U32, x_rot.device())? }),
        )
    } else {
        (None, None, None)
    };

    {
        let (x_st, x_l) = x_rot.storage_and_layout();
        let (i_st, i_l) = indices_u32.storage_and_layout();
        let (t_st, t_l) = tiles.storage_and_layout();
        let (r_st, r_l) = rates.storage_and_layout();
        let (eo_st, eo_l) = expert_offsets.storage_and_layout();
        let (a_st, a_l) = alphas_f32.storage_and_layout();
        let (l_st, l_l) = lut_u8.storage_and_layout();
        let (o_st, o_l) = out.storage_and_layout();

        let (
            Storage::Cuda(x_cs),
            Storage::Cuda(i_cs),
            Storage::Cuda(t_cs),
            Storage::Cuda(r_cs),
            Storage::Cuda(eo_cs),
            Storage::Cuda(a_cs),
            Storage::Cuda(l_cs),
            Storage::Cuda(o_cs),
        ) = (
            &*x_st, &*i_st, &*t_st, &*r_st, &*eo_st, &*a_st, &*l_st, &*o_st,
        )
        else {
            inference_tensor::bail!("fv510_tb_gather_gemv_f32 expects CUDA tensors");
        };

        let (x_ptr, _xg) = slice_ptr(x_cs.as_cuda_slice::<f32>()?, x_l.start_offset());
        let (i_ptr, _ig) = slice_ptr(i_cs.as_cuda_slice::<u32>()?, i_l.start_offset());
        let (t_ptr, _tg) = slice_ptr(t_cs.as_cuda_slice::<u8>()?, t_l.start_offset());
        let (r_ptr, _rg) = slice_ptr(r_cs.as_cuda_slice::<u8>()?, r_l.start_offset());
        let (eo_ptr, _eog) = slice_ptr(eo_cs.as_cuda_slice::<u32>()?, eo_l.start_offset());
        let (a_ptr, _ag) = slice_ptr(a_cs.as_cuda_slice::<f32>()?, a_l.start_offset());
        let (l_ptr, _lg) = slice_ptr(l_cs.as_cuda_slice::<u8>()?, l_l.start_offset());
        let (o_ptr, _og) = slice_ptr(o_cs.as_cuda_slice::<f32>()?, o_l.start_offset());

        let b_lock = bias_f32_contig.as_ref().map(|b| b.storage_and_layout());
        let (b_ptr, _bg) = if let Some((ref st, l)) = b_lock {
            if let Storage::Cuda(b_cs) = &**st {
                let (p, g) = slice_ptr(b_cs.as_cuda_slice::<f32>()?, l.start_offset());
                (p as *const f32, Some(g))
            } else {
                inference_tensor::bail!("fv510_tb_gather_gemv_f32 bias must be on CUDA");
            }
        } else {
            (std::ptr::null(), None)
        };

        if let (Some(c_t), Some(o_t), Some(s_t)) = (&counts_buf, &offsets_buf, &sorted_buf) {
            let (c_st, c_l) = c_t.storage_and_layout();
            let (off_st, off_l) = o_t.storage_and_layout();
            let (sp_st, sp_l) = s_t.storage_and_layout();
            let (Storage::Cuda(c_cs), Storage::Cuda(off_cs), Storage::Cuda(sp_cs)) =
                (&*c_st, &*off_st, &*sp_st)
            else {
                inference_tensor::bail!("fv510_tb_grouped_gemm_f32 scratch must be on CUDA");
            };
            let (c_ptr, _cg) = slice_ptr(c_cs.as_cuda_slice::<u32>()?, c_l.start_offset());
            let (off_ptr, _offg) = slice_ptr(off_cs.as_cuda_slice::<u32>()?, off_l.start_offset());
            let (sp_ptr, _spg) = slice_ptr(sp_cs.as_cuda_slice::<u32>()?, sp_l.start_offset());
            unsafe {
                fv510_tb_grouped_gemm_f32(
                    x_ptr as *const f32,
                    i_ptr as *const u32,
                    c_ptr as *mut u32,
                    off_ptr as *mut u32,
                    sp_ptr as *mut u32,
                    t_ptr as *const u8,
                    r_ptr as *const u8,
                    eo_ptr as *const u32,
                    a_ptr as *const f32,
                    l_ptr as *const i8,
                    b_ptr,
                    o_ptr as *mut f32,
                    total_pairs as i32,
                    num_experts as i32,
                    out_features as i32,
                    in_padded as i32,
                    topk as i32,
                    i32::from(x_has_topk),
                    dev.cuda_stream().cu_stream() as *mut c_void,
                );
            }
        } else {
            unsafe {
                fv510_tb_gather_gemv_f32(
                    x_ptr as *const f32,
                    i_ptr as *const u32,
                    t_ptr as *const u8,
                    r_ptr as *const u8,
                    eo_ptr as *const u32,
                    a_ptr as *const f32,
                    l_ptr as *const i8,
                    b_ptr,
                    o_ptr as *mut f32,
                    total_pairs as i32,
                    out_features as i32,
                    in_padded as i32,
                    topk as i32,
                    i32::from(x_has_topk),
                    dev.cuda_stream().cu_stream() as *mut c_void,
                );
            }
        }
    }
    Ok(out)
}

pub fn cuda_nf_gemv_f32(
    x_rot: &Tensor,
    nf_data_u32: &Tensor,
    nf_table_u32: &Tensor,
    num_rows: usize,
    rows: usize,
    cols: usize,
    groups: usize,
    stride: usize,
    group_size: usize,
    bits: usize,
) -> Result<Tensor> {
    // For prefill (M >= 16) on attention/dense projections, dequantize W_rot -> BF16 and run cuBLAS Tensor Core GEMM.
    if num_rows >= 16 && rows <= 16_384 {
        let dev = cuda_dev(x_rot.device())?;
        let w_bf16 = unsafe { Tensor::empty((rows, cols), DType::BF16, x_rot.device())? };
        {
            let (d_st, d_l) = nf_data_u32.storage_and_layout();
            let (t_st, t_l) = nf_table_u32.storage_and_layout();
            let (w_st, w_l) = w_bf16.storage_and_layout();
            let (Storage::Cuda(d_cs), Storage::Cuda(t_cs), Storage::Cuda(w_cs)) =
                (&*d_st, &*t_st, &*w_st)
            else {
                inference_tensor::bail!("neutrino_nf_dequant_bf16 expects CUDA tensors");
            };
            let (d_ptr, _dg) = slice_ptr(d_cs.as_cuda_slice::<u32>()?, d_l.start_offset());
            let (t_ptr, _tg) = slice_ptr(t_cs.as_cuda_slice::<u32>()?, t_l.start_offset());
            let (w_ptr, _wg) = slice_ptr(w_cs.as_cuda_slice::<half::bf16>()?, w_l.start_offset());
            unsafe {
                neutrino_nf_dequant_bf16(
                    d_ptr as *const u32,
                    t_ptr as *const i32,
                    w_ptr as *mut half::bf16,
                    rows as i32,
                    cols as i32,
                    groups as i32,
                    stride as i32,
                    group_size as i32,
                    bits as i32,
                    dev.cuda_stream().cu_stream() as *mut c_void,
                );
            }
        }
        let x_bf16 = x_rot.to_dtype(DType::BF16)?;
        return x_bf16.matmul(&w_bf16.t()?)?.to_dtype(DType::F32);
    }

    let dev = cuda_dev(x_rot.device())?;
    let out = alloc_f32_cuda(x_rot.device(), vec![num_rows, rows])?;

    {
        let (x_st, x_l) = x_rot.storage_and_layout();
        let (d_st, d_l) = nf_data_u32.storage_and_layout();
        let (t_st, t_l) = nf_table_u32.storage_and_layout();
        let (o_st, o_l) = out.storage_and_layout();

        let (Storage::Cuda(x_cs), Storage::Cuda(d_cs), Storage::Cuda(t_cs), Storage::Cuda(o_cs)) =
            (&*x_st, &*d_st, &*t_st, &*o_st)
        else {
            inference_tensor::bail!("neutrino_nf_gemv_f32 expects CUDA tensors");
        };

        let (x_ptr, _xg) = slice_ptr(x_cs.as_cuda_slice::<f32>()?, x_l.start_offset());
        let (d_ptr, _dg) = slice_ptr(d_cs.as_cuda_slice::<u32>()?, d_l.start_offset());
        let (t_ptr, _tg) = slice_ptr(t_cs.as_cuda_slice::<u32>()?, t_l.start_offset());
        let (o_ptr, _og) = slice_ptr(o_cs.as_cuda_slice::<f32>()?, o_l.start_offset());

        unsafe {
            neutrino_nf_gemv_f32(
                x_ptr as *const f32,
                d_ptr as *const u32,
                t_ptr as *const i32,
                o_ptr as *mut f32,
                num_rows as i32,
                rows as i32,
                cols as i32,
                groups as i32,
                stride as i32,
                group_size as i32,
                bits as i32,
                dev.cuda_stream().cu_stream() as *mut c_void,
            );
        }
    }
    Ok(out)
}

pub fn cuda_head_gather_f32(
    y4: &Tensor,
    y3: &Tensor,
    y_tail: &Tensor,
    y_rest: &Tensor,
    nf_pos_u32: &Tensor,
    num_rows: usize,
    vocab: usize,
    n4: usize,
    n3: usize,
    n_tail: usize,
    n_rest: usize,
) -> Result<Tensor> {
    let dev = cuda_dev(y4.device())?;
    let out = alloc_f32_cuda(y4.device(), vec![num_rows, vocab])?;

    {
        let (y4_st, y4_l) = y4.storage_and_layout();
        let (y3_st, y3_l) = y3.storage_and_layout();
        let (yt_st, yt_l) = y_tail.storage_and_layout();
        let (yr_st, yr_l) = y_rest.storage_and_layout();
        let (p_st, p_l) = nf_pos_u32.storage_and_layout();
        let (o_st, o_l) = out.storage_and_layout();

        let (
            Storage::Cuda(y4_cs),
            Storage::Cuda(y3_cs),
            Storage::Cuda(yt_cs),
            Storage::Cuda(yr_cs),
            Storage::Cuda(p_cs),
            Storage::Cuda(o_cs),
        ) = (&*y4_st, &*y3_st, &*yt_st, &*yr_st, &*p_st, &*o_st)
        else {
            inference_tensor::bail!("neutrino_head_gather_f32 expects CUDA tensors");
        };

        let (y4_ptr, _g4) = slice_ptr(y4_cs.as_cuda_slice::<f32>()?, y4_l.start_offset());
        let (y3_ptr, _g3) = slice_ptr(y3_cs.as_cuda_slice::<f32>()?, y3_l.start_offset());
        let (yt_ptr, _gt) = slice_ptr(yt_cs.as_cuda_slice::<f32>()?, yt_l.start_offset());
        let (yr_ptr, _gr) = slice_ptr(yr_cs.as_cuda_slice::<f32>()?, yr_l.start_offset());
        let (p_ptr, _gp) = slice_ptr(p_cs.as_cuda_slice::<u32>()?, p_l.start_offset());
        let (o_ptr, _go) = slice_ptr(o_cs.as_cuda_slice::<f32>()?, o_l.start_offset());

        unsafe {
            neutrino_head_gather_f32(
                y4_ptr as *const f32,
                y3_ptr as *const f32,
                yt_ptr as *const f32,
                yr_ptr as *const f32,
                p_ptr as *const u32,
                o_ptr as *mut f32,
                num_rows as i32,
                vocab as i32,
                n4 as i32,
                n3 as i32,
                n_tail as i32,
                n_rest as i32,
                dev.cuda_stream().cu_stream() as *mut c_void,
            );
        }
    }
    Ok(out)
}

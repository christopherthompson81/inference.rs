use super::*;

#[cfg(feature = "cuda")]
pub fn cuda_apply_sparse_penalties_f32(
    input: &Tensor,
    token_ids: &Tensor,
    counts: &Tensor,
    frequency_penalty: f32,
    presence_penalty: f32,
    repetition_penalty: f32,
) -> Result<Tensor> {
    use inference_tensor::backend::BackendStorage;
    use inference_tensor::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
    use inference_tensor::cuda_backend::{CudaStorage, CudaStorageSlice};
    use std::ffi::c_void;

    if input.dtype() != DType::F32 {
        inference_tensor::bail!("cuda_apply_sparse_penalties_f32 requires F32 logits");
    }
    if token_ids.dtype() != DType::U32 {
        inference_tensor::bail!("cuda_apply_sparse_penalties_f32 requires U32 token ids");
    }
    if counts.dtype() != DType::F32 {
        inference_tensor::bail!("cuda_apply_sparse_penalties_f32 requires F32 counts");
    }
    if token_ids.elem_count() != counts.elem_count() {
        inference_tensor::bail!(
            "cuda_apply_sparse_penalties_f32 token ids/counts length mismatch: {} vs {}",
            token_ids.elem_count(),
            counts.elem_count()
        );
    }
    if !token_ids.device().same_device(input.device())
        || !counts.device().same_device(input.device())
    {
        inference_tensor::bail!(
            "cuda_apply_sparse_penalties_f32 tensors must be on the same CUDA device"
        );
    }
    let input = input.contiguous()?;
    let token_ids = token_ids.contiguous()?;
    let counts = counts.contiguous()?;

    let elem_count = input.elem_count();
    let n_tokens = token_ids.elem_count();
    if elem_count == 0 {
        inference_tensor::bail!("cuda_apply_sparse_penalties_f32 got empty logits");
    }
    if elem_count > i32::MAX as usize {
        inference_tensor::bail!(
            "cuda_apply_sparse_penalties_f32 input is too large: {elem_count} elements"
        );
    }
    if n_tokens > i32::MAX as usize {
        inference_tensor::bail!(
            "cuda_apply_sparse_penalties_f32 token list is too large: {n_tokens} elements"
        );
    }
    let elem_count_i32 = i32::try_from(elem_count).map_err(inference_tensor::Error::wrap)?;
    let n_tokens_i32 = i32::try_from(n_tokens).map_err(inference_tensor::Error::wrap)?;

    let (input_storage, input_layout) = input.storage_and_layout();
    let input_storage = match &*input_storage {
        inference_tensor::Storage::Cuda(s) => s,
        _ => inference_tensor::bail!("cuda_apply_sparse_penalties_f32 requires CUDA logits"),
    };
    let CudaStorageSlice::F32(src) = &input_storage.slice else {
        inference_tensor::bail!("cuda_apply_sparse_penalties_f32 only supports F32 logits");
    };

    let (token_storage, token_layout) = token_ids.storage_and_layout();
    let token_storage = match &*token_storage {
        inference_tensor::Storage::Cuda(s) => s,
        _ => inference_tensor::bail!("cuda_apply_sparse_penalties_f32 requires CUDA token ids"),
    };
    let CudaStorageSlice::U32(token_src) = &token_storage.slice else {
        inference_tensor::bail!("cuda_apply_sparse_penalties_f32 only supports U32 token ids");
    };

    let (count_storage, count_layout) = counts.storage_and_layout();
    let count_storage = match &*count_storage {
        inference_tensor::Storage::Cuda(s) => s,
        _ => inference_tensor::bail!("cuda_apply_sparse_penalties_f32 requires CUDA counts"),
    };
    let CudaStorageSlice::F32(count_src) = &count_storage.slice else {
        inference_tensor::bail!("cuda_apply_sparse_penalties_f32 only supports F32 counts");
    };
    let dev = input_storage.device();
    let stream = dev.cuda_stream();
    let mut out = unsafe { dev.alloc::<f32>(elem_count) }?;

    let (src_ptr, src_guard) = src.device_ptr(&stream);
    let (token_ptr, token_guard) = token_src.device_ptr(&stream);
    let (count_ptr, count_guard) = count_src.device_ptr(&stream);
    let (out_ptr, out_guard) = out.device_ptr_mut(&stream);

    let src_ptr = unsafe { (src_ptr as *const f32).add(input_layout.start_offset()) };
    let token_ptr = unsafe { (token_ptr as *const u32).add(token_layout.start_offset()) };
    let count_ptr = unsafe { (count_ptr as *const f32).add(count_layout.start_offset()) };

    unsafe {
        ffi::apply_sparse_penalties_f32(
            src_ptr as *const c_void,
            out_ptr as *mut c_void,
            token_ptr,
            count_ptr,
            elem_count_i32,
            n_tokens_i32,
            frequency_penalty,
            presence_penalty,
            repetition_penalty,
            stream.cu_stream() as i64,
        );
    }

    drop(src_guard);
    drop(token_guard);
    drop(count_guard);
    drop(out_guard);

    let out_storage = CudaStorage {
        slice: CudaStorageSlice::F32(out),
        device: dev.clone(),
    };
    Ok(Tensor::from((
        inference_tensor::Storage::Cuda(out_storage),
        input.shape().clone(),
    )))
}

/// Repetition, frequency and presence penalties over one sequence's `[rows, vocab]` F32 logits, from dense F32
/// counts of the tokens it has seen and generated; row `j` also counts `drafts[..j]` (a verify row's drafted tokens).
#[cfg(feature = "cuda")]
pub fn cuda_apply_dense_penalties_f32(
    logits: &Tensor,
    seen: &Tensor,
    generated: &Tensor,
    drafts: Option<&Tensor>,
    penalties: crate::sampler::CudaPenalties,
) -> Result<Tensor> {
    use inference_tensor::backend::BackendStorage;
    use inference_tensor::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
    use inference_tensor::cuda_backend::{CudaStorage, CudaStorageSlice};
    use std::ffi::c_void;

    let (rows, vocab) = logits.dims2()?;
    if logits.dtype() != DType::F32 || seen.dtype() != DType::F32 || generated.dtype() != DType::F32
    {
        inference_tensor::bail!("cuda_apply_dense_penalties_f32 requires F32 logits and counts");
    }
    if seen.dims() != [vocab] || generated.dims() != [vocab] {
        inference_tensor::bail!(
            "cuda_apply_dense_penalties_f32 counts must cover the {vocab}-token vocab"
        );
    }
    match drafts {
        Some(drafts) if drafts.dtype() != DType::U32 || drafts.elem_count() + 1 < rows => {
            inference_tensor::bail!(
                "cuda_apply_dense_penalties_f32 needs a U32 draft per row after the first"
            )
        }
        None if rows > 1 => {
            inference_tensor::bail!(
                "cuda_apply_dense_penalties_f32 rows after the first need their drafts"
            )
        }
        _ => {}
    }
    let rows_i32 = i32::try_from(rows).map_err(inference_tensor::Error::wrap)?;
    let vocab_i32 = i32::try_from(vocab).map_err(inference_tensor::Error::wrap)?;
    let logits = logits.contiguous()?;
    let drafts = drafts.map(Tensor::contiguous).transpose()?;

    let (logits_storage, logits_layout) = logits.storage_and_layout();
    let (seen_storage, seen_layout) = seen.storage_and_layout();
    let (generated_storage, generated_layout) = generated.storage_and_layout();
    let drafts_storage = drafts.as_ref().map(|d| d.storage_and_layout());
    let (
        inference_tensor::Storage::Cuda(logits_storage),
        inference_tensor::Storage::Cuda(seen_storage),
        inference_tensor::Storage::Cuda(generated_storage),
    ) = (&*logits_storage, &*seen_storage, &*generated_storage)
    else {
        inference_tensor::bail!("cuda_apply_dense_penalties_f32 requires CUDA tensors");
    };
    let (
        CudaStorageSlice::F32(src),
        CudaStorageSlice::F32(seen_src),
        CudaStorageSlice::F32(generated_src),
    ) = (
        &logits_storage.slice,
        &seen_storage.slice,
        &generated_storage.slice,
    )
    else {
        inference_tensor::bail!("cuda_apply_dense_penalties_f32 requires F32 storage");
    };
    let dev = logits_storage.device();
    let stream = dev.cuda_stream();
    let mut out = unsafe { dev.alloc::<f32>(rows * vocab) }?;

    let (src_ptr, src_guard) = src.device_ptr(&stream);
    let (seen_ptr, seen_guard) = seen_src.device_ptr(&stream);
    let (generated_ptr, generated_guard) = generated_src.device_ptr(&stream);
    let (out_ptr, out_guard) = out.device_ptr_mut(&stream);
    let mut drafts_guard = None;
    let drafts_ptr = match &drafts_storage {
        Some((storage, layout)) => {
            let inference_tensor::Storage::Cuda(storage) = &**storage else {
                inference_tensor::bail!("cuda_apply_dense_penalties_f32 requires CUDA drafts");
            };
            let CudaStorageSlice::U32(tokens) = &storage.slice else {
                inference_tensor::bail!("cuda_apply_dense_penalties_f32 requires U32 drafts");
            };
            let (ptr, guard) = tokens.device_ptr(&stream);
            drafts_guard = Some(guard);
            unsafe { (ptr as *const u32).add(layout.start_offset()) }
        }
        None => std::ptr::null(),
    };

    unsafe {
        ffi::apply_dense_penalties_f32(
            (src_ptr as *const f32).add(logits_layout.start_offset()) as *const c_void,
            out_ptr as *mut c_void,
            (seen_ptr as *const f32).add(seen_layout.start_offset()),
            (generated_ptr as *const f32).add(generated_layout.start_offset()),
            drafts_ptr,
            rows_i32,
            vocab_i32,
            penalties.frequency,
            penalties.presence,
            penalties.repetition,
            stream.cu_stream() as i64,
        );
    }
    drop((
        src_guard,
        seen_guard,
        generated_guard,
        out_guard,
        drafts_guard,
    ));

    let out_storage = CudaStorage {
        slice: CudaStorageSlice::F32(out),
        device: dev.clone(),
    };
    Ok(Tensor::from((
        inference_tensor::Storage::Cuda(out_storage),
        logits.shape().clone(),
    )))
}

#[cfg(feature = "cuda")]
pub fn cuda_apply_sparse_logits_bias_f32(
    input: &Tensor,
    token_ids: &Tensor,
    biases: &Tensor,
) -> Result<Tensor> {
    use inference_tensor::backend::BackendStorage;
    use inference_tensor::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
    use inference_tensor::cuda_backend::{CudaStorage, CudaStorageSlice};
    use std::ffi::c_void;

    if input.dtype() != DType::F32 {
        inference_tensor::bail!("cuda_apply_sparse_logits_bias_f32 requires F32 logits");
    }
    if token_ids.dtype() != DType::U32 {
        inference_tensor::bail!("cuda_apply_sparse_logits_bias_f32 requires U32 token ids");
    }
    if biases.dtype() != DType::F32 {
        inference_tensor::bail!("cuda_apply_sparse_logits_bias_f32 requires F32 biases");
    }
    if token_ids.elem_count() != biases.elem_count() {
        inference_tensor::bail!(
            "cuda_apply_sparse_logits_bias_f32 token ids/biases length mismatch: {} vs {}",
            token_ids.elem_count(),
            biases.elem_count()
        );
    }
    if !token_ids.device().same_device(input.device())
        || !biases.device().same_device(input.device())
    {
        inference_tensor::bail!(
            "cuda_apply_sparse_logits_bias_f32 tensors must be on the same CUDA device"
        );
    }
    let input = input.contiguous()?;
    let token_ids = token_ids.contiguous()?;
    let biases = biases.contiguous()?;

    let elem_count = input.elem_count();
    let n_tokens = token_ids.elem_count();
    if elem_count == 0 {
        inference_tensor::bail!("cuda_apply_sparse_logits_bias_f32 got empty logits");
    }
    if elem_count > i32::MAX as usize {
        inference_tensor::bail!(
            "cuda_apply_sparse_logits_bias_f32 input is too large: {elem_count} elements"
        );
    }
    if n_tokens > i32::MAX as usize {
        inference_tensor::bail!(
            "cuda_apply_sparse_logits_bias_f32 token list is too large: {n_tokens} elements"
        );
    }
    let elem_count_i32 = i32::try_from(elem_count).map_err(inference_tensor::Error::wrap)?;
    let n_tokens_i32 = i32::try_from(n_tokens).map_err(inference_tensor::Error::wrap)?;

    let (input_storage, input_layout) = input.storage_and_layout();
    let input_storage = match &*input_storage {
        inference_tensor::Storage::Cuda(s) => s,
        _ => inference_tensor::bail!("cuda_apply_sparse_logits_bias_f32 requires CUDA logits"),
    };
    let CudaStorageSlice::F32(src) = &input_storage.slice else {
        inference_tensor::bail!("cuda_apply_sparse_logits_bias_f32 only supports F32 logits");
    };

    let (token_storage, token_layout) = token_ids.storage_and_layout();
    let token_storage = match &*token_storage {
        inference_tensor::Storage::Cuda(s) => s,
        _ => inference_tensor::bail!("cuda_apply_sparse_logits_bias_f32 requires CUDA token ids"),
    };
    let CudaStorageSlice::U32(token_src) = &token_storage.slice else {
        inference_tensor::bail!("cuda_apply_sparse_logits_bias_f32 only supports U32 token ids");
    };

    let (bias_storage, bias_layout) = biases.storage_and_layout();
    let bias_storage = match &*bias_storage {
        inference_tensor::Storage::Cuda(s) => s,
        _ => inference_tensor::bail!("cuda_apply_sparse_logits_bias_f32 requires CUDA biases"),
    };
    let CudaStorageSlice::F32(bias_src) = &bias_storage.slice else {
        inference_tensor::bail!("cuda_apply_sparse_logits_bias_f32 only supports F32 biases");
    };
    let dev = input_storage.device();
    let stream = dev.cuda_stream();
    let mut out = unsafe { dev.alloc::<f32>(elem_count) }?;

    let (src_ptr, src_guard) = src.device_ptr(&stream);
    let (token_ptr, token_guard) = token_src.device_ptr(&stream);
    let (bias_ptr, bias_guard) = bias_src.device_ptr(&stream);
    let (out_ptr, out_guard) = out.device_ptr_mut(&stream);

    let src_ptr = unsafe { (src_ptr as *const f32).add(input_layout.start_offset()) };
    let token_ptr = unsafe { (token_ptr as *const u32).add(token_layout.start_offset()) };
    let bias_ptr = unsafe { (bias_ptr as *const f32).add(bias_layout.start_offset()) };

    unsafe {
        ffi::apply_sparse_logits_bias_f32(
            src_ptr as *const c_void,
            out_ptr as *mut c_void,
            token_ptr,
            bias_ptr,
            elem_count_i32,
            n_tokens_i32,
            stream.cu_stream() as i64,
        );
    }

    drop(src_guard);
    drop(token_guard);
    drop(bias_guard);
    drop(out_guard);

    let out_storage = CudaStorage {
        slice: CudaStorageSlice::F32(out),
        device: dev.clone(),
    };
    Ok(Tensor::from((
        inference_tensor::Storage::Cuda(out_storage),
        input.shape().clone(),
    )))
}

#[cfg(feature = "cuda")]
pub fn cuda_apply_causal_mask_f32(
    scores: &Tensor,
    q_offset: usize,
    prefix_len: usize,
) -> Result<()> {
    struct CausalMaskF32 {
        q_offset: usize,
        prefix_len: usize,
    }

    impl inference_tensor::InplaceOp1 for CausalMaskF32 {
        fn name(&self) -> &'static str {
            "causal-mask-f32"
        }

        fn cpu_fwd(
            &self,
            _storage: &mut inference_tensor::CpuStorage,
            _layout: &inference_tensor::Layout,
        ) -> Result<()> {
            inference_tensor::bail!("causal-mask-f32 requires CUDA storage")
        }

        fn cuda_fwd(
            &self,
            storage: &mut inference_tensor::CudaStorage,
            layout: &inference_tensor::Layout,
        ) -> Result<()> {
            use inference_tensor::backend::BackendStorage;
            use inference_tensor::cuda_backend::CudaStorageSlice;
            use inference_tensor::cuda_backend::cudarc::driver::DevicePtrMut;
            use std::ffi::c_void;

            let (batch_heads, q_len, kv_len) = layout.shape().dims3()?;
            let batch_heads = i32::try_from(batch_heads).map_err(inference_tensor::Error::wrap)?;
            let q_len = i32::try_from(q_len).map_err(inference_tensor::Error::wrap)?;
            let kv_len = i32::try_from(kv_len).map_err(inference_tensor::Error::wrap)?;
            let q_offset = i32::try_from(self.q_offset).map_err(inference_tensor::Error::wrap)?;
            let prefix_len =
                i32::try_from(self.prefix_len).map_err(inference_tensor::Error::wrap)?;
            if !layout.is_contiguous() {
                inference_tensor::bail!("causal-mask-f32 requires contiguous scores")
            }
            let dev = storage.device();
            let stream = dev.cuda_stream();
            let CudaStorageSlice::F32(scores) = &mut storage.slice else {
                inference_tensor::bail!("causal-mask-f32 requires F32 scores")
            };
            let (scores_ptr, scores_guard) = scores.device_ptr_mut(&stream);
            let scores_ptr =
                unsafe { (scores_ptr as *mut f32).add(layout.start_offset()) as *mut c_void };
            unsafe {
                ffi::apply_causal_mask_f32(
                    scores_ptr,
                    batch_heads,
                    q_len,
                    kv_len,
                    q_offset,
                    prefix_len,
                    stream.cu_stream() as i64,
                );
            }
            drop(scores_guard);
            Ok(())
        }
    }

    scores.inplace_op1(&CausalMaskF32 {
        q_offset,
        prefix_len,
    })
}

#[cfg(feature = "metal")]
pub fn metal_apply_sparse_penalties(
    input: &Tensor,
    token_ids: &Tensor,
    counts: &Tensor,
    frequency_penalty: f32,
    presence_penalty: f32,
    repetition_penalty: f32,
) -> Result<Tensor> {
    use inference_tensor::{MetalStorage, Shape, Storage, backend::BackendStorage};

    if input.dtype() != DType::F32 {
        inference_tensor::bail!("metal_apply_sparse_penalties requires F32 logits");
    }
    if token_ids.dtype() != DType::U32 || counts.dtype() != DType::F32 {
        inference_tensor::bail!("metal_apply_sparse_penalties token_ids must be u32, counts f32");
    }
    let n = input.elem_count();
    let n_tokens = token_ids.elem_count();
    if counts.elem_count() != n_tokens {
        inference_tensor::bail!("token_ids and counts length mismatch");
    }
    let input = input.contiguous()?;
    let token_ids = token_ids.contiguous()?;
    let counts = counts.contiguous()?;

    let (input_s, input_l) = input.storage_and_layout();
    let (tok_s, tok_l) = token_ids.storage_and_layout();
    let (cnt_s, cnt_l) = counts.storage_and_layout();
    let (Storage::Metal(input_s), Storage::Metal(tok_s), Storage::Metal(cnt_s)) =
        (&*input_s, &*tok_s, &*cnt_s)
    else {
        inference_tensor::bail!("metal_apply_sparse_penalties requires Metal tensors");
    };
    let device = input_s.device().clone();

    let out_buf = device.new_buffer(n, DType::F32, "penalties-out")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("penalties-copy");
    {
        use inference_quant::metal_kernels::Kernels;
        inference_quant::metal_kernels::call_copy_logits(
            device.device(),
            &encoder,
            Kernels::global(),
            input_s.buffer(),
            input_l.start_offset() * input.dtype().size_in_bytes(),
            &out_buf,
            n,
        )
        .map_err(|e| inference_tensor::Error::Msg(format!("metal copy: {e}")))?;
    }
    encoder.set_label("penalties-apply");
    inference_quant::metal_kernels::call_apply_sparse_penalties(
        device.device(),
        &encoder,
        inference_quant::metal_kernels::Kernels::global(),
        &out_buf,
        (
            tok_s.buffer(),
            tok_l.start_offset() * DType::U32.size_in_bytes(),
        ),
        (
            cnt_s.buffer(),
            cnt_l.start_offset() * DType::F32.size_in_bytes(),
        ),
        n,
        n_tokens,
        frequency_penalty,
        presence_penalty,
        repetition_penalty,
    )
    .map_err(|e| inference_tensor::Error::Msg(format!("metal penalties: {e}")))?;
    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(out_buf, device.clone(), n, DType::F32)),
        Shape::from(input.dims()),
    )))
}

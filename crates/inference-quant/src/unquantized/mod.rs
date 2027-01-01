use std::sync::{Arc, atomic::AtomicUsize};

use inference_tensor::nn::Linear;
use inference_tensor::{
    D, DType, Device, DeviceLocation, Result, Shape, Tensor, quantized::GgmlDType,
};
use safetensors::tensor::Dtype;

use crate::uqff::{UqffHeaderMatch, UqffLayerHeaderView};
use crate::{
    AfqBits, AfqGroupSize, AfqLayer, FP8Linear, GgufMatMul, ImatrixLayerStats, IsqType,
    QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedSerde, QuantizedSerdeType, Shard,
    UqffReader, UqffTensor,
    cublaslt::maybe_init_cublas_lt_wrapper,
    generate_isq, generate_isq_imatrix,
    hqq::{HqqAxis, HqqBits, HqqConfig, HqqLayer, ISQ_HQQ_DEFAULT_OPT_STEPS, ISQ_HQQ_GROUP_SIZE},
};

#[derive(Debug)]
pub struct UnquantLinear {
    w: Tensor,
    b: Option<Tensor>,
    stats: ImatrixLayerStats,
}

impl UnquantLinear {
    fn forward_cuda_gemm(&self, input: &Tensor) -> Result<Tensor> {
        let input_dim = input.dim(D::Minus1)?;
        let output_dim = self.w.dim(0)?;
        let rows: usize = input.dims()[..input.rank() - 1].iter().product();
        let mut output_shape = input.dims().to_vec();
        *output_shape.last_mut().unwrap() = output_dim;

        let input = input.contiguous()?.reshape((rows, input_dim))?;
        let output = input.matmul(&self.w.t()?)?;
        let output = match self.b.as_ref() {
            Some(bias) => output.broadcast_add(bias)?,
            None => output,
        };
        output.reshape(output_shape)
    }

    pub(crate) fn inspect_uqff_header(layer: &UqffLayerHeaderView<'_>) -> Option<UqffHeaderMatch> {
        const WEIGHT_SUFFIXES: &[&str] = &["weight", "weight.format"];
        if layer.exact_weight_suffixes(WEIGHT_SUFFIXES) && layer.scalar("weight.format", Dtype::U8)
        {
            Some(UqffHeaderMatch {
                serde_type: QuantizedSerdeType::Unquant,
            })
        } else {
            None
        }
    }

    pub(crate) fn stored_label_from_uqff_tensors(
        _tensors: &[UqffTensor],
        _prefix: &str,
    ) -> Result<String> {
        Ok("unquant".to_string())
    }

    fn add_gather_bias(&self, result: Tensor, indices: &Tensor) -> Result<Tensor> {
        let Some(bias) = &self.b else {
            return Ok(result);
        };
        let out_features = result.dim(D::Minus1)?;
        match bias.dims() {
            [bias_out] if *bias_out == out_features => result.broadcast_add(bias),
            [num_experts, bias_out]
                if *num_experts == self.w.dim(0)? && *bias_out == out_features =>
            {
                let selected = bias
                    .index_select(&indices.flatten_all()?, 0)?
                    .reshape(Shape::from_dims(result.dims()))?;
                result.broadcast_add(&selected)
            }
            dims => inference_tensor::bail!(
                "UnquantLinear::gather_forward: bias shape {:?} is incompatible with weight shape {:?}",
                dims,
                self.w.dims()
            ),
        }
    }
}

// past this many slots each expert multiplies its rows at once, instead of every slot reading a copy of its
// expert's weight (8192 slots of a 1024-token prefill at top-8 would copy the experts 128 times over)
const GROUPED_GATHER_MIN_SLOTS: usize = 64;

impl UnquantLinear {
    // `a` (tokens, 1 or k, in) through the experts `indices` (tokens, k) names, the rows grouped by expert: one matmul
    // each. Reads the indices on the host, so not inside a capture; None for shapes or batches it leaves alone.
    fn grouped_gather(&self, a: &Tensor, indices: &Tensor) -> Result<Option<Tensor>> {
        let (Ok((tokens, rows_per, _)), Ok((itokens, k))) = (a.dims3(), indices.dims2()) else {
            return Ok(None);
        };
        if self.w.rank() != 3 || itokens != tokens || (rows_per != 1 && rows_per != k) {
            return Ok(None);
        }
        let slots = tokens * k;
        // the CPU's matmul reads an expert in place, so grouping pays from the first row
        let few = !a.device().is_cpu() && slots <= GROUPED_GATHER_MIN_SLOTS;
        if few || in_graph_pass(a.device()) {
            return Ok(None);
        }
        rows_by_expert(a, indices, &|e| self.w.get(e)).map(Some)
    }

    // [`Self::grouped_gather`], also of the shapes that keep the batch apart: `(b, s, 1, 1, in)` or `(b, s, k, in)`
    // through `(b, s, k)` indices. Metal's are left to its batched matmul.
    fn grouped_batch_gather(&self, a: &Tensor, indices: &Tensor) -> Result<Option<Tensor>> {
        let Ok((b, s, k)) = indices.dims3() else {
            return self.grouped_gather(a, indices);
        };
        let (rows_per, in_dim) = match *a.dims() {
            [ab, a_s, 1, 1, in_dim] if (ab, a_s) == (b, s) => (1, in_dim),
            [ab, a_s, ak, in_dim] if (ab, a_s, ak) == (b, s, k) => (k, in_dim),
            _ => return Ok(None),
        };
        if a.device().is_metal() {
            return Ok(None);
        }
        let (a, indices) = (
            a.reshape((b * s, rows_per, in_dim))?,
            indices.reshape((b * s, k))?,
        );
        // a group has the rows for Vulkan's matrix cores, whose f16 inputs a route's own row would not round to
        let y = inference_tensor::vulkan::exact_f32_products(|| self.grouped_gather(&a, &indices))?;
        y.map(|y| y.reshape((b, s, k, ()))).transpose()
    }
}

// `a` (tokens, 1 or k, in) through the experts `indices` (tokens, k) names, each expert's `(out, in)` weight asked for
// once and multiplying its rows at once: `(tokens, k, out)`. Reads the indices on the host.
pub(crate) fn rows_by_expert(
    a: &Tensor,
    indices: &Tensor,
    weight: &dyn Fn(usize) -> Result<Tensor>,
) -> Result<Tensor> {
    let (tokens, rows_per, in_dim) = a.dims3()?;
    let k = indices.dim(1)?;
    let slots = tokens * k;
    let ids = indices
        .to_dtype(DType::U32)?
        .flatten_all()?
        .to_vec1::<u32>()?;
    let mut groups = std::collections::BTreeMap::<u32, Vec<u32>>::new();
    for (j, &e) in ids.iter().enumerate() {
        groups.entry(e).or_default().push(j as u32);
    }
    let x = a.reshape((tokens * rows_per, in_dim))?;
    let (mut outputs, mut order) = (
        Vec::with_capacity(groups.len()),
        Vec::<u32>::with_capacity(slots),
    );
    for (&e, members) in &groups {
        let rows = members
            .iter()
            .map(|&j| if rows_per == 1 { j / k as u32 } else { j })
            .collect::<Vec<_>>();
        let count = rows.len();
        let xe = x.index_select(&Tensor::from_vec(rows, count, a.device())?, 0)?;
        outputs.push(xe.matmul(&weight(e as usize)?.t()?)?);
        order.extend(members);
    }
    let mut place = vec![0u32; slots];
    for (i, &j) in order.iter().enumerate() {
        place[j as usize] = i as u32;
    }
    Tensor::cat(&outputs, 0)?
        .index_select(&Tensor::from_vec(place, slots, a.device())?, 0)?
        .reshape((tokens, k, ()))
}

// whether a graph is warmed up or captured on `device`, when a host read would break the capture
pub(crate) fn in_graph_pass(device: &Device) -> bool {
    #[cfg(feature = "cuda")]
    if let Device::Cuda(dev) = device {
        return dev.in_cuda_graph_pass();
    }
    let _ = device;
    false
}

impl QuantMethod for UnquantLinear {
    fn new(method: QuantMethodConfig) -> inference_tensor::Result<Self>
    where
        Self: Sized,
    {
        match method {
            QuantMethodConfig::Gguf { .. }
            | QuantMethodConfig::GptqAwq { .. }
            | QuantMethodConfig::Hqq { .. }
            | QuantMethodConfig::Dummy
            | QuantMethodConfig::FP8 { .. }
            | QuantMethodConfig::Bnb { .. }
            | QuantMethodConfig::BlockwiseFP8 { .. }
            | QuantMethodConfig::PerTensorFP8 { .. }
            | QuantMethodConfig::Afq { .. }
            | QuantMethodConfig::MXFP4 { .. } => unreachable!(),
            QuantMethodConfig::Unquantized(l) => Ok(Self {
                w: l.weight().clone(),
                b: l.bias().cloned(),
                stats: ImatrixLayerStats::empty(),
            }),
        }
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        Ok(self.w.clone())
    }

    fn embedding_forward_raw(&self, ids: &Tensor) -> Result<Tensor> {
        let mut final_dims = ids.dims().to_vec();
        final_dims.push(self.w.dim(D::Minus1)?);
        let ids = ids.flatten_all()?;
        self.w.index_select(&ids, 0)?.reshape(final_dims)
    }

    #[cfg(feature = "cuda")]
    fn to_mapped_host(&self) -> Result<Option<Arc<dyn QuantMethod>>> {
        match self.w.to_mapped_host()? {
            Some(w) => Ok(Some(Arc::new(Self::new(QuantMethodConfig::Unquantized(
                Linear::new(w, self.b.clone()),
            ))?))),
            None => Ok(None),
        }
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        // Batch matrix multiplication
        maybe_init_cublas_lt_wrapper(a.device().clone());

        self.stats.process(a)?;

        #[cfg(feature = "cuda")]
        if crate::gemv::should_use_gemv(a, &self.w) {
            return crate::gemv::gemv(a, &self.w, self.b.as_ref());
        }

        #[cfg(feature = "cuda")]
        if crate::gemv::should_use_wide_gemv(a, &self.w) {
            let output = crate::gemv::gemv(a, &self.w, None)?;
            return match self.b.as_ref() {
                Some(bias) => output.broadcast_add(bias),
                None => Ok(output),
            };
        }

        if a.device().is_cuda() && a.rank() > 2 {
            return self.forward_cuda_gemm(a);
        }

        let w = match *a.dims() {
            [b1, b2, _, _] => self.w.broadcast_left((b1, b2))?,
            [bsize, _, _] => self.w.broadcast_left(bsize)?,
            _ => self.w.clone(),
        };

        if let Some(b) = self.b.as_ref() {
            let mut tgt_shape = a.dims().to_vec();
            tgt_shape[a.dims().len() - 1] = w.dim(D::Minus2)?;
            let b = b.broadcast_as(Shape::from_dims(&tgt_shape))?;

            match a.device().location() {
                DeviceLocation::Cuda { .. }
                | DeviceLocation::Metal { .. }
                | DeviceLocation::Vulkan { .. } => {
                    let matmul_result = a.matmul(&w.t()?)?;
                    matmul_result.broadcast_add(&b)
                }
                DeviceLocation::Cpu => {
                    #[cfg(feature = "accelerate")]
                    {
                        let original_dtype = a.dtype();
                        let a_f32 = a.to_dtype(DType::F32)?;
                        let w_f32 = w.t()?.to_dtype(DType::F32)?;
                        let b_f32 = b.to_dtype(DType::F32)?;
                        let matmul_result = a_f32.matmul(&w_f32)?;
                        matmul_result
                            .broadcast_add(&b_f32)?
                            .to_dtype(original_dtype)
                    }
                    #[cfg(not(feature = "accelerate"))]
                    {
                        let matmul_result = a.matmul(&w.t()?)?;
                        matmul_result.broadcast_add(&b)
                    }
                }
            }
        } else {
            match a.device().location() {
                DeviceLocation::Cuda { .. }
                | DeviceLocation::Metal { .. }
                | DeviceLocation::Vulkan { .. } => a.matmul(&w.t()?),
                DeviceLocation::Cpu => {
                    #[cfg(feature = "accelerate")]
                    {
                        let original_dtype = a.dtype();
                        a.to_dtype(DType::F32)?
                            .matmul(&w.t()?.to_dtype(DType::F32)?)?
                            .to_dtype(original_dtype)
                    }
                    #[cfg(not(feature = "accelerate"))]
                    {
                        a.matmul(&w.t()?)
                    }
                }
            }
        }
    }

    fn gather_forward_raw(&self, a: &Tensor, indices: &Tensor) -> Result<Tensor> {
        // host-mapped layers run in f32 while an expert stack keeps its checkpoint's bf16 (f32 would double it)
        let a = &a.to_dtype(self.w.dtype())?;
        // AFQ's gather gives and takes a row dim after the experts
        if let [b, s, k, 1, in_dim] = *a.dims()
            && k > 1
        {
            let routed = a.reshape((b, s, k, in_dim))?;
            return self
                .gather_forward_raw(&routed, indices)?
                .unsqueeze(D::Minus2);
        }
        if let Some(y) = self.grouped_batch_gather(a, indices)? {
            return self.add_gather_bias(y, indices);
        }
        // Weights are [num_experts, out_features, in_features]
        // For Metal path:
        //   - a: (b_size, seq_len, 1, 1, hidden_dim) - 5D
        //   - indices: (b_size, seq_len, num_experts_per_tok) - 3D
        // For CUDA path:
        //   - a: (num_tokens, 1, hidden_dim) - 3D
        //   - indices: (num_tokens, num_experts_per_tok) - 2D

        let w = &self.w;
        let (_num_experts, out_features, _in_features) = w.dims3()?;

        let result = match a.dims() {
            // Metal path: 5D input (b_size, seq_len, 1, 1, hidden_dim)
            &[b_size, seq_len, 1, 1, hidden_dim] => {
                let (_b, _s, num_experts_per_tok) = indices.dims3()?;
                // Flatten indices to select experts
                let flat_indices = indices.reshape((b_size * seq_len * num_experts_per_tok,))?;

                // Select expert weights: [b*s*k, out_features, in_features]
                let selected_w = w.index_select(&flat_indices, 0)?;

                // Reshape input: [b*s, hidden_dim]
                let a_flat = a.reshape((b_size * seq_len, hidden_dim))?;

                // For each token, we need to compute with each selected expert
                // Broadcast a to match: [b*s, 1, hidden_dim] -> [b*s, k, hidden_dim]
                let a_expanded = a_flat
                    .unsqueeze(1)?
                    .broadcast_as((b_size * seq_len, num_experts_per_tok, hidden_dim))?
                    .reshape((b_size * seq_len * num_experts_per_tok, hidden_dim))?;

                // Matmul: [b*s*k, hidden_dim] @ [b*s*k, hidden_dim, out_features] -> [b*s*k, out_features]
                let result = a_expanded
                    .unsqueeze(1)?
                    .matmul(&selected_w.transpose(1, 2)?)?
                    .squeeze(1)?;

                // Reshape back to [b, s, k, out_features]
                result.reshape((b_size, seq_len, num_experts_per_tok, out_features))
            }
            // CUDA path: 3D input (num_tokens, 1, hidden_dim)
            &[num_tokens, 1, hidden_dim] => {
                let (_, num_experts_per_tok) = indices.dims2()?;

                // Flatten indices
                let flat_indices = indices.reshape((num_tokens * num_experts_per_tok,))?;

                // Select expert weights: [n*k, out_features, in_features]
                let selected_w = w.index_select(&flat_indices, 0)?;

                // Broadcast input: [n, 1, hidden] -> [n, k, hidden] -> [n*k, hidden]
                let a_expanded = a
                    .broadcast_as((num_tokens, num_experts_per_tok, hidden_dim))?
                    .reshape((num_tokens * num_experts_per_tok, hidden_dim))?;

                // Matmul: [n*k, hidden] @ [n*k, hidden, out] -> [n*k, out]
                let result = a_expanded
                    .unsqueeze(1)?
                    .matmul(&selected_w.transpose(1, 2)?)?
                    .squeeze(1)?;

                // Reshape to [n, k, out]
                result.reshape((num_tokens, num_experts_per_tok, out_features))
            }
            &[num_tokens, num_experts_per_tok, hidden_dim] => {
                let (indices_num_tokens, indices_num_experts_per_tok) = indices.dims2()?;
                if num_tokens != indices_num_tokens
                    || num_experts_per_tok != indices_num_experts_per_tok
                {
                    inference_tensor::bail!(
                        "UnquantLinear::gather_forward: input shape {:?} does not match indices shape {:?}",
                        a.dims(),
                        indices.dims()
                    );
                }

                let flat_indices = indices.reshape((num_tokens * num_experts_per_tok,))?;
                let selected_w = w.index_select(&flat_indices, 0)?;
                let a_flat = a.reshape((num_tokens * num_experts_per_tok, hidden_dim))?;

                let result = a_flat
                    .unsqueeze(1)?
                    .matmul(&selected_w.transpose(1, 2)?)?
                    .squeeze(1)?;

                result.reshape((num_tokens, num_experts_per_tok, out_features))
            }
            // Metal path stage 2: per-slot inputs (b, s, k, hidden) from a prior gather's output
            &[b_size, seq_len, num_experts_per_tok, hidden_dim] => {
                let (ib, is, ik) = indices.dims3()?;
                if (b_size, seq_len, num_experts_per_tok) != (ib, is, ik) {
                    inference_tensor::bail!(
                        "UnquantLinear::gather_forward: input shape {:?} does not match indices shape {:?}",
                        a.dims(),
                        indices.dims()
                    );
                }
                let flat = b_size * seq_len * num_experts_per_tok;
                let flat_indices = indices.reshape((flat,))?;
                let selected_w = w.index_select(&flat_indices, 0)?;
                let a_flat = a.reshape((flat, hidden_dim))?;

                let result = a_flat
                    .unsqueeze(1)?
                    .matmul(&selected_w.transpose(1, 2)?)?
                    .squeeze(1)?;

                result.reshape((b_size, seq_len, num_experts_per_tok, out_features))
            }
            dims => {
                inference_tensor::bail!(
                    "UnquantLinear::gather_forward: unsupported input shape {:?}",
                    dims
                );
            }
        }?;
        self.add_gather_bias(result, indices)
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        Ok(Arc::new(Self {
            w: (&self.w + delta)?,
            b: self.b.clone(),
            stats: self.stats.clone(),
        }))
    }

    fn dtype_and_device(&self) -> (DType, inference_tensor::Device) {
        (self.w.dtype(), self.w.device().clone())
    }

    fn unquantized_in(&self, dtype: DType) -> Result<Option<Arc<dyn QuantMethod>>> {
        if self.w.dtype() == dtype {
            return Ok(None);
        }
        Ok(Some(Arc::new(Self {
            w: self.w.to_dtype(dtype)?,
            b: self.b.as_ref().map(|b| b.to_dtype(dtype)).transpose()?,
            stats: self.stats.clone(),
        })))
    }

    fn plan_isq(&self, request: &crate::IsqRequest) -> Result<crate::IsqPlanParams> {
        if self.w.rank() == 3 && request.ty.is_some_and(|ty| !ty.supports_stacked_gather()) {
            inference_tensor::bail!(
                "Cannot quantize stacked expert weights to {}: that target does not support stacked expert gather. Use a Q*K/Q*_0/Q*_1 target, AFQ, or omit ISQ.",
                request.ty.expect("rank-3 rejection requires an ISQ target")
            );
        }
        Ok(crate::plan_weight_isq(
            self.w.dtype(),
            self.w.device().clone(),
            self.w.dims().to_vec(),
            request,
            false,
        ))
    }

    fn has_bias(&self) -> bool {
        self.b.is_some()
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        n_quantized: &AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        match dtype {
            /*Some(IsqType::HQQ1 | IsqType::HQQ2 | IsqType::HQQ3 | */
            Some(IsqType::HQQ4 | IsqType::HQQ8) => {
                let _acquired_quantize_guard = guard.acquire(&device);
                if imatrix_weight.is_some() {
                    // TODO just warn?
                    inference_tensor::bail!("HQQ does not support imatrix.");
                }

                n_quantized.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let bits = match dtype.unwrap() {
                    IsqType::HQQ8 => HqqBits::Eight,
                    IsqType::HQQ4 => HqqBits::Four,
                    // IsqType::HQQ3 => HqqBits::Three,
                    // IsqType::HQQ2 => HqqBits::Two,
                    // IsqType::HQQ1 => HqqBits::One,
                    _ => unreachable!(),
                };
                let cfg = HqqConfig {
                    bits,
                    group_size: ISQ_HQQ_GROUP_SIZE.try_into()?,
                    axis: HqqAxis::Zero,
                    optimization_steps: ISQ_HQQ_DEFAULT_OPT_STEPS,
                    round_zeros: false,
                    channel_wise: true,
                };
                let res = HqqLayer::quantize(&self.w.to_device(&device)?, &device, cfg)?;
                if let Some(bias) = &self.b {
                    let bias = bias
                        .to_device(&device)?
                        .to_dtype(res.dtype_and_device().0)?;
                    Ok(Arc::new(res.with_bias(bias)))
                } else {
                    Ok(Arc::new(res))
                }
            }
            Some(IsqType::AFQ2 | IsqType::AFQ3 | IsqType::AFQ4 | IsqType::AFQ6 | IsqType::AFQ8) => {
                if imatrix_weight.is_some() {
                    // TODO just warn?
                    inference_tensor::bail!("AFQ does not support imatrix.");
                }

                let bits = match dtype.unwrap() {
                    IsqType::AFQ8 => AfqBits::Eight,
                    IsqType::AFQ6 => AfqBits::Six,
                    IsqType::AFQ4 => AfqBits::Four,
                    IsqType::AFQ3 => AfqBits::Three,
                    IsqType::AFQ2 => AfqBits::Two,
                    _ => unreachable!(),
                };
                let group_size = AfqGroupSize::default();

                if self.w.rank() >= 2 && !crate::afq::ops::can_quantize(&self.w, group_size)? {
                    let shape = self.w.dims().to_vec();
                    crate::utils::isq::warn_skip_quantization(
                        Some(&guard),
                        guard.module_key(),
                        Some("AFQ"),
                        &shape,
                        &format!(
                            "last dim is not divisible by group size {}",
                            group_size as usize
                        ),
                    );
                    let w = self.w.to_device(&device)?;
                    let b = self.b.as_ref().map(|b| b.to_device(&device)).transpose()?;
                    return Ok(Arc::new(UnquantLinear::new(
                        QuantMethodConfig::Unquantized(Linear::new(w, b)),
                    )?));
                }

                let _acquired_quantize_guard = guard.acquire(&device);
                n_quantized.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

                Ok(Arc::new(AfqLayer::new(QuantMethodConfig::Afq {
                    weight: self.w.to_device(&device)?,
                    bias: self.b.as_ref().map(|b| b.to_device(&device)).transpose()?,
                    bits,
                    group_size,
                })?))
            }
            Some(
                IsqType::Q2K
                | IsqType::Q3K
                | IsqType::Q4K
                | IsqType::Q4_0
                | IsqType::Q4_1
                | IsqType::Q5K
                | IsqType::Q5_0
                | IsqType::Q5_1
                | IsqType::Q6K
                | IsqType::Q8K
                | IsqType::Q8_0
                | IsqType::Q8_1,
            ) => {
                let ty = dtype.unwrap();
                // routed imatrix vectors are per-expert; stacks quantize slab-by-slab
                if self.w.rank() == 3 && imatrix_weight.is_some() {
                    n_quantized.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let w = GgufMatMul::quantize_expert_stack(
                        &self.w,
                        ty,
                        imatrix_weight.as_deref(),
                        &device,
                        guard,
                    )?;
                    let b = match &self.b {
                        Some(b) => Some(b.to_dtype(DType::F32)?.to_device(&device)?),
                        None => None,
                    };
                    return Ok(Arc::new(GgufMatMul::from_qtensor(w, b)?));
                }
                let dtype: GgmlDType = ty.try_into()?;
                let res = if let Some(imatrix_weight) = imatrix_weight {
                    generate_isq_imatrix!(self.w, imatrix_weight, device, dtype, n_quantized, guard)
                } else {
                    generate_isq!(self.w, device, dtype, n_quantized, guard)
                };
                Ok(Arc::new(GgufMatMul::new(QuantMethodConfig::Gguf {
                    q_weight: res,
                    b: self
                        .b
                        .as_ref()
                        .map(|b| b.to_dtype(DType::F32)?.to_device(&device))
                        .transpose()?,
                })?))
            }
            Some(IsqType::F8E4M3) => {
                let _acquired_quantize_guard = guard.acquire(&device);
                if imatrix_weight.is_some() {
                    // TODO just warn?
                    inference_tensor::bail!("F8E4M3 does not support imatrix.");
                }

                let w = self.w.to_device(&device)?;
                let b = if let Some(b) = &self.b {
                    Some(b.to_device(&device)?)
                } else {
                    None
                };
                Ok(Arc::new(FP8Linear::new(QuantMethodConfig::FP8 {
                    lin: Linear::new(w, b),
                    dtype: DType::F8E4M3,
                })?))
            }
            Some(IsqType::MXFP4) => {
                let _acquired_quantize_guard = guard.acquire(&device);
                if imatrix_weight.is_some() {
                    inference_tensor::bail!("MXFP4 does not support imatrix.");
                }

                n_quantized.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let w = self.w.to_device(&device)?;
                let b = self.b.as_ref().map(|b| b.to_device(&device)).transpose()?;
                crate::MXFP4Layer::quantize(&w, b, &device)
            }
            Some(IsqType::FV510) => {
                let _acquired_quantize_guard = guard.acquire(&device);
                if imatrix_weight.is_some() {
                    inference_tensor::bail!("FV510 does not support imatrix.");
                }

                n_quantized.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let w = self.w.to_device(&device)?;
                let b = self.b.as_ref().map(|b| b.to_device(&device)).transpose()?;
                crate::Fv510Layer::quantize(&w, b, &device)
            }
            Some(IsqType::F8Q8) => {
                let _acquired_quantize_guard = guard.acquire(&device);
                if imatrix_weight.is_some() {
                    inference_tensor::bail!("F8Q8 does not support imatrix.");
                }

                let w = self.w.to_device(&device)?;
                let b = if let Some(b) = &self.b {
                    Some(b.to_device(&device)?)
                } else {
                    None
                };
                Ok(Arc::new(crate::F8Q8Linear::from_weight(&w, b)?))
            }
            None => {
                let _acquired_quantize_guard = guard.acquire(&device);
                // Ignore imatrix altogether

                let w = self.w.to_device(&device)?;
                let b = if let Some(b) = &self.b {
                    Some(b.to_device(&device)?)
                } else {
                    None
                };
                Ok(Arc::new(UnquantLinear::new(
                    QuantMethodConfig::Unquantized(Linear::new(w, b)),
                )?))
            }
        }
    }

    fn unquant_weight_bias(&self) -> Option<(Tensor, Option<Tensor>)> {
        Some((self.w.clone(), self.b.clone()))
    }

    fn begin_track_stats(&self) -> Result<()> {
        // Stacked [E, out, in] expert weights collect per expert via the routed path.
        if self.w.dims().len() == 3 {
            self.stats.enable_routed(
                self.w.dim(0)?,
                self.w.dim(inference_tensor::D::Minus1)?,
                self.w.device(),
            )
        } else {
            self.stats
                .enable(self.w.dim(inference_tensor::D::Minus1)?, self.w.device())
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
        let in_dim = self.w.dim(inference_tensor::D::Minus1)?;
        // stacked [E, out, in] experts collect one per expert, from the rows their router sends them
        if self.w.dims().len() == 3 {
            self.stats.enable_routed_hessian(self.w.dim(0)?, in_dim)
        } else {
            self.stats.enable_hessian(in_dim, self.w.device())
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
            let imatrix = self.stats.compute_imatrix();
            self.stats.clear()?;
            imatrix
        } else {
            inference_tensor::bail!("`{}` is not tracking stats.", self.name())
        }
    }
}

impl QuantizedSerde for UnquantLinear {
    fn isq_serde_supported(&self) -> bool {
        true
    }
    fn name(&self) -> &'static str {
        "unquant-linear"
    }
    fn serialize_uqff(&self, prefix: &str, ty: IsqType) -> Result<Vec<UqffTensor>> {
        if !ty.supports_uqff() {
            inference_tensor::bail!("UQFF serialization does not support {ty}.");
        }

        let mut data = vec![
            UqffTensor::from_u8_scalar(
                format!("{prefix}.weight.format"),
                QuantizedSerdeType::Unquant as u8,
            ),
            UqffTensor::from_tensor(format!("{prefix}.weight"), &self.w)?,
        ];
        if let Some(bias) = &self.b {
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
        let weight_name = format!("{prefix}.weight");
        let dims = reader.tensor_dims(&weight_name)?;
        let range = crate::uqff::shard_range(shard, &dims)?;
        let w = reader.load_tensor_sharded(&weight_name, device, range)?;
        let b = reader.load_bias(prefix, device, range, dims.len())?;
        Ok(Arc::new(Self::new(QuantMethodConfig::Unquantized(
            Linear::new(w, b),
        ))?))
    }
}

/// Checks a layer that requantizes through its dequantized weight: kept unquantized, to Q8_0, and AFQ on a last dim the
/// group does not divide, which stays unquantized.
#[cfg(test)]
pub(crate) fn assert_requantizes_its_dequantized_weight(layer: Arc<dyn QuantMethod>) -> Result<()> {
    let weight = layer.dequantize_w()?.flatten_all()?.to_vec1::<f32>()?;
    let requantize = |ty| {
        layer.clone().apply_isq(
            ty,
            Device::Cpu,
            &AtomicUsize::new(0),
            None,
            QuantizeOntoGuard::new(),
        )
    };
    for ty in [None, Some(IsqType::AFQ4)] {
        let kept = requantize(ty)?;
        assert_eq!(kept.uqff_type(), None);
        assert_eq!(
            kept.dequantize_w()?.flatten_all()?.to_vec1::<f32>()?,
            weight
        );
        assert_eq!(kept.has_bias(), layer.has_bias());
    }
    let q8 = requantize(Some(IsqType::Q8_0))?;
    assert_eq!(q8.uqff_type(), Some(IsqType::Q8_0));
    assert_eq!(q8.has_bias(), layer.has_bias());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // on the CPU even one token's rows go to their experts in groups, which reads the weights in place: one row per token
    // (gate, up) and one per slot (down)
    #[test]
    fn grouped_gathers_match_each_slot_through_its_expert() -> Result<()> {
        let device = Device::Cpu;
        let (experts, out, inp, k) = (4, 6, 5, 2);
        let w = Tensor::randn(0f32, 1f32, (experts, out, inp), &device)?;
        let layer =
            UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(w.clone(), None)))?;
        for tokens in [1, 40] {
            let ids = (0..tokens * k)
                .map(|j| ((j * 7 + j / 3) % experts) as u32)
                .collect::<Vec<_>>();
            let indices = Tensor::from_vec(ids.clone(), (tokens, k), &device)?;
            for rows_per in [1, k] {
                let a = Tensor::randn(0f32, 1f32, (tokens, rows_per, inp), &device)?;
                let actual = layer.grouped_gather(&a, &indices)?.expect("rows in groups");
                let rows = a.reshape((tokens * rows_per, inp))?;
                let expected = (0..tokens * k)
                    .map(|j| {
                        let row = if rows_per == 1 { j / k } else { j };
                        rows.narrow(0, row, 1)?
                            .matmul(&w.get(ids[j] as usize)?.t()?)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let expected = Tensor::cat(&expected, 0)?.reshape((tokens, k, out))?;
                let err = (actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
                assert!(
                    err < 1e-5,
                    "{tokens} tokens of {rows_per} rows: off by {err}"
                );
            }
        }
        Ok(())
    }

    fn test_layer(device: &Device) -> Result<UnquantLinear> {
        test_layer_with_bias(device, None)
    }

    fn test_layer_with_bias(device: &Device, bias: Option<Tensor>) -> Result<UnquantLinear> {
        let weight = Tensor::from_vec(
            vec![1f32, 0., 0., 0., 1., 0., 0., 0., 1., 1., 1., 1.],
            (2, 2, 3),
            device,
        )?;
        <UnquantLinear as QuantMethod>::new(QuantMethodConfig::Unquantized(Linear::new(
            weight, bias,
        )))
    }

    #[cfg(feature = "cuda")]
    inference_tensor::gpu_cases!(
        cuda_cases,
        [
            forward_cuda_bf16_preserves_batched_shapes,
            forward_cuda_flattens_large_non_contiguous_batch,
            imatrix_stats_count_gemv_batches
        ]
    );

    // a decode-sized batch takes the GEMV on CUDA; its activations still count toward the imatrix
    #[cfg(feature = "cuda")]
    fn imatrix_stats_count_gemv_batches() -> Result<()> {
        const OUT: usize = 64;
        const IN: usize = 128;
        let Ok(cuda) = Device::new_cuda(0) else {
            eprintln!("SKIP: no CUDA device");
            return Ok(());
        };
        let weight = Tensor::randn(0f32, 1., (OUT, IN), &cuda)?.to_dtype(DType::BF16)?;
        let input = Tensor::randn(0f32, 1., (1, IN), &cuda)?.to_dtype(DType::BF16)?;
        assert!(crate::gemv::should_use_gemv(&input, &weight));
        let layer = <UnquantLinear as QuantMethod>::new(QuantMethodConfig::Unquantized(
            Linear::new(weight, None),
        ))?;
        layer.begin_track_stats()?;
        layer.forward(&input)?;
        assert_eq!(layer.stats_snapshot(), Some((1, 1)));
        Ok(())
    }

    #[test]
    fn gather_forward_expands_single_route_input() -> Result<()> {
        let device = Device::Cpu;
        let layer = test_layer(&device)?;
        let input = Tensor::from_vec(vec![1f32, 2., 3., 4., 5., 6.], (2, 1, 3), &device)?;
        let indices = Tensor::from_vec(vec![0u32, 1, 1, 0], (2, 2), &device)?;

        let output = layer.gather_forward(&input, &indices)?;

        assert_eq!(output.dims(), &[2, 2, 2]);
        assert_eq!(
            output.flatten_all()?.to_vec1::<f32>()?,
            &[1., 2., 3., 6., 6., 15., 4., 5.]
        );
        Ok(())
    }

    #[test]
    fn gather_forward_takes_inputs_of_another_dtype() -> Result<()> {
        let device = Device::Cpu;
        let weight = test_layer(&device)?.w.to_dtype(DType::BF16)?;
        let layer = <UnquantLinear as QuantMethod>::new(QuantMethodConfig::Unquantized(
            Linear::new(weight, None),
        ))?;
        let input = Tensor::from_vec(vec![1f32, 2., 3., 4., 5., 6.], (2, 1, 3), &device)?;
        let indices = Tensor::from_vec(vec![0u32, 1, 1, 0], (2, 2), &device)?;

        let output = layer.gather_forward(&input, &indices)?;

        assert_eq!(
            output
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            &[1., 2., 3., 6., 6., 15., 4., 5.]
        );
        Ok(())
    }

    #[test]
    fn gather_forward_accepts_per_route_input() -> Result<()> {
        let device = Device::Cpu;
        let layer = test_layer(&device)?;
        let input = Tensor::from_vec(vec![1f32, 2., 3., 4., 5., 6.], (1, 2, 3), &device)?;
        let indices = Tensor::from_vec(vec![0u32, 1], (1, 2), &device)?;

        let output = layer.gather_forward(&input, &indices)?;

        assert_eq!(output.dims(), &[1, 2, 2]);
        assert_eq!(output.flatten_all()?.to_vec1::<f32>()?, &[1., 2., 6., 15.]);
        Ok(())
    }

    #[test]
    fn gather_forward_broadcasts_shared_bias() -> Result<()> {
        let device = Device::Cpu;
        let bias = Tensor::from_vec(vec![10f32, 20.], 2, &device)?;
        let layer = test_layer_with_bias(&device, Some(bias))?;
        let input = Tensor::from_vec(vec![1f32, 2., 3.], (1, 1, 3), &device)?;
        let indices = Tensor::from_vec(vec![0u32, 1], (1, 2), &device)?;

        let output = layer.gather_forward(&input, &indices)?;

        assert_eq!(
            output.flatten_all()?.to_vec1::<f32>()?,
            &[11., 22., 13., 26.]
        );
        Ok(())
    }

    #[test]
    fn gather_forward_selects_per_expert_bias() -> Result<()> {
        let device = Device::Cpu;
        let bias = Tensor::from_vec(vec![10f32, 20., 30., 40.], (2, 2), &device)?;
        let layer = test_layer_with_bias(&device, Some(bias))?;
        let input = Tensor::from_vec(vec![1f32, 2., 3.], (1, 1, 3), &device)?;
        let indices = Tensor::from_vec(vec![0u32, 1], (1, 2), &device)?;

        let output = layer.gather_forward(&input, &indices)?;

        assert_eq!(
            output.flatten_all()?.to_vec1::<f32>()?,
            &[11., 22., 33., 46.]
        );
        Ok(())
    }

    #[test]
    fn gather_forward_keeps_the_row_dim_of_routed_input() -> Result<()> {
        let device = Device::Cpu;
        let bias = Tensor::from_vec(vec![10f32, 20., 30., 40.], (2, 2), &device)?;
        let shared = bias.get(0)?;
        let input = Tensor::arange(1f32, 13., &device)?;
        let indices = Tensor::from_vec(vec![0u32, 1, 1, 0], (1, 2, 2), &device)?;
        for bias in [None, Some(shared), Some(bias)] {
            let layer = test_layer_with_bias(&device, bias)?;
            let flat = layer.gather_forward(&input.reshape((1, 2, 2, 3))?, &indices)?;

            let output = layer.gather_forward(&input.reshape((1, 2, 2, 1, 3))?, &indices)?;

            assert_eq!(output.dims(), &[1, 2, 2, 1, 2]);
            assert_eq!(
                output.flatten_all()?.to_vec1::<f32>()?,
                flat.flatten_all()?.to_vec1::<f32>()?
            );
        }
        Ok(())
    }

    #[test]
    fn gather_forward_without_bias_keeps_matmul_output() -> Result<()> {
        let device = Device::Cpu;
        let layer = test_layer(&device)?;
        let input = Tensor::from_vec(vec![1f32, 2., 3.], (1, 1, 3), &device)?;
        let indices = Tensor::from_vec(vec![0u32, 1], (1, 2), &device)?;

        let output = layer.gather_forward(&input, &indices)?;

        assert_eq!(output.flatten_all()?.to_vec1::<f32>()?, &[1., 2., 3., 6.]);
        Ok(())
    }

    #[test]
    fn afq_keeps_unsupported_shape_unquantized() -> Result<()> {
        let device = Device::Cpu;
        let weight = Tensor::zeros((2, 65), DType::BF16, &device)?;
        let layer = Arc::new(<UnquantLinear as QuantMethod>::new(
            QuantMethodConfig::Unquantized(Linear::new(weight, None)),
        )?);
        let n_quantized = AtomicUsize::new(0);

        let layer = layer.apply_isq(
            Some(IsqType::AFQ3),
            device,
            &n_quantized,
            None,
            QuantizeOntoGuard::new(),
        )?;

        assert_eq!(layer.name(), "unquant-linear");
        assert_eq!(layer.dtype_and_device().0, DType::BF16);
        assert_eq!(n_quantized.load(std::sync::atomic::Ordering::Relaxed), 0);
        let tensors = layer.serialize_uqff("test.linear", IsqType::AFQ3)?;
        assert!(
            tensors
                .iter()
                .any(|tensor| tensor.name() == "test.linear.weight")
        );
        assert!(
            tensors
                .iter()
                .any(|tensor| tensor.name() == "test.linear.weight.format")
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn forward_cuda_flattens_large_non_contiguous_batch() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let input = Tensor::randn(0., 1., (9, 4, 3), &device)?
            .to_dtype(DType::F32)?
            .transpose(1, 2)?;
        let weight = Tensor::randn(0., 1., (5, 4), &device)?.to_dtype(DType::F32)?;
        let bias = Tensor::randn(0., 1., 5, &device)?.to_dtype(DType::F32)?;
        let layer = <UnquantLinear as QuantMethod>::new(QuantMethodConfig::Unquantized(
            Linear::new(weight.clone(), Some(bias.clone())),
        ))?;

        assert!(!input.is_contiguous());
        let output = layer.forward(&input)?;
        assert_eq!(output.dims(), &[9, 3, 5]);
        let expected = input
            .matmul(&weight.broadcast_left(9)?.t()?)?
            .broadcast_add(&bias)?;
        let max_diff = (output - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;

        assert!(max_diff <= 1e-5, "max_diff={max_diff}");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn forward_cuda_bf16_preserves_batched_shapes() -> Result<()> {
        const TOLERANCE: f32 = 0.05;

        let device = Device::new_cuda(0)?;
        let weight = Tensor::from_vec(
            (0..20)
                .map(|index| ((index % 7) as f32 - 3.0) / 4.0)
                .collect::<Vec<_>>(),
            (5, 4),
            &device,
        )?
        .to_dtype(DType::BF16)?;
        let bias = Tensor::from_vec(vec![-0.2f32, -0.1, 0.0, 0.1, 0.2], 5, &device)?
            .to_dtype(DType::BF16)?;
        let input3 = Tensor::from_vec(
            (0..108)
                .map(|index| ((index % 11) as f32 - 5.0) / 8.0)
                .collect::<Vec<_>>(),
            (9, 3, 4),
            &device,
        )?
        .to_dtype(DType::BF16)?;
        let layer = <UnquantLinear as QuantMethod>::new(QuantMethodConfig::Unquantized(
            Linear::new(weight.clone(), Some(bias.clone())),
        ))?;

        let output3 = layer.forward(&input3)?;
        assert_eq!(output3.dims(), &[9, 3, 5]);
        let expected3 = input3
            .to_dtype(DType::F32)?
            .matmul(&weight.to_dtype(DType::F32)?.broadcast_left(9)?.t()?)?
            .broadcast_add(&bias.to_dtype(DType::F32)?)?;
        let max_diff3 = (output3.to_dtype(DType::F32)? - expected3)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(max_diff3 <= TOLERANCE, "max_diff={max_diff3}");

        let input4 = Tensor::from_vec(
            (0..120)
                .map(|index| ((index % 13) as f32 - 6.0) / 8.0)
                .collect::<Vec<_>>(),
            (2, 5, 3, 4),
            &device,
        )?
        .to_dtype(DType::BF16)?;
        let layer = <UnquantLinear as QuantMethod>::new(QuantMethodConfig::Unquantized(
            Linear::new(weight.clone(), None),
        ))?;

        let output4 = layer.forward(&input4)?;
        assert_eq!(output4.dims(), &[2, 5, 3, 5]);
        let expected4 = input4
            .to_dtype(DType::F32)?
            .matmul(&weight.to_dtype(DType::F32)?.broadcast_left((2, 5))?.t()?)?;
        let max_diff4 = (output4.to_dtype(DType::F32)? - expected4)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(max_diff4 <= TOLERANCE, "max_diff={max_diff4}");
        Ok(())
    }

    #[test]
    fn unquant_uqff_round_trips() -> Result<()> {
        let device = Device::Cpu;
        let weight = Tensor::zeros((2, 65), DType::BF16, &device)?;
        let layer = <UnquantLinear as QuantMethod>::new(QuantMethodConfig::Unquantized(
            Linear::new(weight, None),
        ))?;
        let mut tensors = crate::uqff_version_tensors();
        tensors.extend(layer.serialize_uqff("test.linear", IsqType::AFQ3)?);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "inference-unquant-uqff-{}-{stamp}.uqff",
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
            .load_linear("test.linear", &device, Shard::default())?
            .unwrap();
        let (weight, bias) = loaded.unquant_weight_bias().unwrap();
        assert_eq!(weight.dims(), &[2, 65]);
        assert_eq!(weight.dtype(), DType::BF16);
        assert!(bias.is_none());

        drop(reader);
        let _ = std::fs::remove_file(path);
        Ok(())
    }
}

#[cfg(all(test, feature = "cuda"))]
mod wide_gemv_tests;

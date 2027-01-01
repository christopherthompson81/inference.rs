//! Lightricks LTX-2.5 dual-stream audio-video diffusion model.

pub mod audio_vae;
pub mod pipeline;
pub mod rope;
pub mod text_encoder;
pub mod transformer;
pub mod upsampler;
pub mod video_vae;

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use inference_quant::{
    IsqType, QuantMethod, QuantMethodConfig, ShardedSafeTensors, ShardedVarBuilder, UnquantLinear,
};
use inference_tensor::nn::Linear;
use inference_tensor::{D, DType, Device, Module, Result, Tensor};
use serde_json::Value;

/// Reads the `__metadata__` JSON map from a `.safetensors` file header without loading tensors.
pub fn read_safetensors_metadata(path: &Path) -> Result<HashMap<String, String>> {
    let mut file = File::open(path).map_err(inference_tensor::Error::wrap)?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(inference_tensor::Error::wrap)?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    if header_len > 64 * 1024 * 1024 {
        inference_tensor::bail!("safetensors header too large: {header_len}");
    }
    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)
        .map_err(inference_tensor::Error::wrap)?;
    file.seek(SeekFrom::Start(0))
        .map_err(inference_tensor::Error::wrap)?;
    let header: Value =
        serde_json::from_slice(&header_bytes).map_err(inference_tensor::Error::wrap)?;
    let mut out = HashMap::new();
    if let Some(meta) = header.get("__metadata__").and_then(|v| v.as_object()) {
        for (k, v) in meta {
            if let Some(s) = v.as_str() {
                out.insert(k.clone(), s.to_string());
            }
        }
    }
    Ok(out)
}

/// Reads raw bytes of a single tensor (such as embedded `tokenizer_json`) from a `.safetensors` file.
pub fn read_safetensors_tensor_bytes(path: &Path, name: &str) -> Result<Option<Vec<u8>>> {
    let mut file = File::open(path).map_err(inference_tensor::Error::wrap)?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(inference_tensor::Error::wrap)?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    if header_len > 64 * 1024 * 1024 {
        inference_tensor::bail!("safetensors header too large: {header_len}");
    }
    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)
        .map_err(inference_tensor::Error::wrap)?;
    let header: Value =
        serde_json::from_slice(&header_bytes).map_err(inference_tensor::Error::wrap)?;
    let Some(entry) = header.get(name) else {
        return Ok(None);
    };
    let Some(offsets) = entry.get("data_offsets").and_then(|v| v.as_array()) else {
        return Ok(None);
    };
    let start = offsets.first().and_then(|v| v.as_u64()).unwrap_or(0);
    let end = offsets.get(1).and_then(|v| v.as_u64()).unwrap_or(0);
    if end < start {
        return Ok(None);
    }
    let n = (end - start) as usize;
    file.seek(SeekFrom::Start(8 + header_len as u64 + start))
        .map_err(inference_tensor::Error::wrap)?;
    let mut out = vec![0u8; n];
    file.read_exact(&mut out)
        .map_err(inference_tensor::Error::wrap)?;
    Ok(Some(out))
}

/// Opens a single `.safetensors` file as a `ShardedVarBuilder`.
pub fn open_safetensors(path: &Path, dtype: DType, device: &Device) -> Result<ShardedVarBuilder> {
    unsafe {
        ShardedSafeTensors::sharded(
            &[path.to_path_buf()],
            dtype,
            device,
            None,
            Arc::new(|_| true),
        )
    }
}

/// Parses the embedded `"config"` (or `"gemma_config"`) JSON object from safetensors metadata.
pub fn read_safetensors_config(path: &Path) -> Result<Value> {
    let meta = read_safetensors_metadata(path)?;
    match meta.get("config").or_else(|| meta.get("gemma_config")) {
        Some(raw) => serde_json::from_str(raw).map_err(inference_tensor::Error::wrap),
        None => Ok(Value::Object(Default::default())),
    }
}

/// Parameter-free RMS normalization along the last dimension (matches `ltx_core.utils.rms_norm`).
pub fn rms_norm(x: &Tensor, eps: f64) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let xf = x.to_dtype(DType::F32)?;
    let mean_sq = xf.sqr()?.mean_keepdim(D::Minus1)?;
    let inv_rms = (mean_sq + eps)?.sqrt()?.recip()?;
    xf.broadcast_mul(&inv_rms)?.to_dtype(orig_dtype)
}

/// Learnable RMS normalization along the last dimension (`torch.nn.RMSNorm`).
#[derive(Clone, Debug)]
pub struct RmsNormWeight {
    weight: Tensor,
    eps: f64,
}

impl RmsNormWeight {
    pub fn load(dim: usize, eps: f64, vb: ShardedVarBuilder) -> Result<Self> {
        let weight = vb.get(dim, "weight")?;
        Ok(Self { weight, eps })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dtype = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        let mean_sq = xf.sqr()?.mean_keepdim(D::Minus1)?;
        let inv_rms = (mean_sq + self.eps)?.sqrt()?.recip()?;
        let w = self.weight.to_dtype(DType::F32)?;
        xf.broadcast_mul(&inv_rms)?
            .broadcast_mul(&w)?
            .to_dtype(orig_dtype)
    }
}

/// Linear layer supporting dense BF16/F16/F32, ComfyUI INT8 (with optional ConvRot Hadamard), and ISQ.
#[derive(Clone, Debug)]
pub enum LtxLinear {
    Dense(Linear),
    /// Per-tensor or per-row INT8 weight stored as raw two's-complement U8 in VRAM (1 byte/weight).
    Int8Scaled {
        weight_u8: Tensor,
        scale: Tensor,
        bias: Option<Tensor>,
        act_dtype: DType,
        convrot_group: Option<usize>,
    },
    /// On-the-fly ISQ quantized linear via `inference_quant`.
    Isq {
        method: Arc<dyn QuantMethod>,
        act_dtype: DType,
    },
}

type HadamardCache = Mutex<HashMap<(usize, DType, String), Tensor>>;

/// Builds and caches a normalized regular Hadamard matrix of size `group_size` (power of 4, e.g. 256).
fn regular_hadamard(group_size: usize, dtype: DType, device: &Device) -> Result<Tensor> {
    static CACHE: OnceLock<HadamardCache> = OnceLock::new();
    let key = (group_size, dtype, format!("{device:?}"));
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(t) = guard.get(&key)
    {
        return Ok(t.clone());
    }
    let h4 = [
        [1.0f32, 1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0, 1.0],
    ];
    let mut mat = vec![1.0f32];
    let mut cur = 1usize;
    while cur < group_size {
        let next = cur * 4;
        let mut out = vec![0.0f32; next * next];
        for r in 0..cur {
            for c in 0..cur {
                let v = mat[r * cur + c];
                for (dr, row4) in h4.iter().enumerate() {
                    for (dc, &hval) in row4.iter().enumerate() {
                        out[(r * 4 + dr) * next + (c * 4 + dc)] = v * hval;
                    }
                }
            }
        }
        mat = out;
        cur = next;
    }
    let inv_sqrt = 1.0 / (group_size as f32).sqrt();
    for v in &mut mat {
        *v *= inv_sqrt;
    }
    let tensor = Tensor::from_vec(mat, (group_size, group_size), device)?.to_dtype(dtype)?;
    if let Ok(mut guard) = cache.lock() {
        guard.insert(key, tensor.clone());
    }
    Ok(tensor)
}

/// Applies ComfyUI ConvRot group-wise regular Hadamard rotation along the last dimension of a 2D tensor.
pub(crate) fn apply_convrot_2d(x: &Tensor, group_size: usize) -> Result<Tensor> {
    let (rows, cols) = x.dims2()?;
    if !cols.is_multiple_of(group_size) {
        return Ok(x.clone());
    }
    let n_groups = cols / group_size;
    let h = regular_hadamard(group_size, x.dtype(), x.device())?;
    x.reshape((rows * n_groups, group_size))?
        .matmul(&h)?
        .reshape((rows, cols))
}

pub(crate) fn parse_convrot_groupsize(vb: &ShardedVarBuilder) -> Option<usize> {
    if !vb.contains_tensor("comfy_quant") {
        return None;
    }
    // Try common metadata byte lengths (ComfyUI JSON is ~50-120 bytes).
    let raw = vb
        .get_unchecked_dtype("comfy_quant", DType::U8)
        .ok()?
        .to_device(&Device::Cpu)
        .ok()?
        .to_vec1::<u8>()
        .ok()?;
    let val: Value = serde_json::from_slice(&raw).ok()?;
    if val.get("convrot").and_then(|v| v.as_bool()) == Some(true) {
        let gs = val
            .get("convrot_groupsize")
            .and_then(|v| v.as_u64())
            .unwrap_or(256) as usize;
        Some(gs)
    } else {
        None
    }
}

impl LtxLinear {
    pub fn load(
        in_dim: usize,
        out_dim: usize,
        bias: bool,
        isq: Option<IsqType>,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let act_dtype = vb.dtype();
        let bias_t = if bias {
            Some(vb.get(out_dim, "bias")?)
        } else {
            None
        };

        // Detect ComfyUI int8-convrot checkpoints by presence of `weight_scale`.
        if vb.contains_tensor("weight_scale") {
            let weight_u8 = vb.get_with_hints_dtype(
                (out_dim, in_dim),
                "weight",
                Default::default(),
                DType::U8,
            )?;
            let scale = if let Ok(s) = vb.get_with_hints_dtype(
                (out_dim, 1),
                "weight_scale",
                Default::default(),
                DType::F32,
            ) {
                s
            } else if let Ok(s) =
                vb.get_with_hints_dtype((out_dim,), "weight_scale", Default::default(), DType::F32)
            {
                s.reshape((out_dim, 1))?
            } else {
                vb.get_with_hints_dtype((), "weight_scale", Default::default(), DType::F32)?
            };
            let convrot_group = parse_convrot_groupsize(&vb);
            if let Some(isq_ty) = isq
                && in_dim >= 32
                && out_dim >= 32
                && in_dim.is_multiple_of(32)
            {
                let wf = u8_twos_complement_to_f32(&weight_u8)?;
                let mut weight = wf.broadcast_mul(&scale)?.to_dtype(act_dtype)?;
                if let Some(gs) = convrot_group {
                    // H is symmetric & orthogonal: W_rot @ H = W @ H^T @ H = W.
                    weight = apply_convrot_2d(&weight, gs)?;
                }
                let linear = Linear::new(weight, bias_t);
                let unquant: Arc<dyn QuantMethod> =
                    Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(linear))?);
                let quantized = unquant.apply_isq(
                    Some(isq_ty),
                    vb.device().clone(),
                    &std::sync::atomic::AtomicUsize::new(0),
                    None,
                    inference_quant::QuantizeOntoGuard::default(),
                )?;
                return Ok(Self::Isq {
                    method: quantized,
                    act_dtype,
                });
            }
            return Ok(Self::Int8Scaled {
                weight_u8,
                scale,
                bias: bias_t,
                act_dtype,
                convrot_group,
            });
        }

        let weight = vb.get((out_dim, in_dim), "weight")?;
        if let Some(isq_ty) = isq
            && in_dim >= 32
            && out_dim >= 32
            && in_dim.is_multiple_of(32)
        {
            let linear = Linear::new(weight, bias_t);
            let unquant: Arc<dyn QuantMethod> =
                Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(linear))?);
            let quantized = unquant.apply_isq(
                Some(isq_ty),
                vb.device().clone(),
                &std::sync::atomic::AtomicUsize::new(0),
                None,
                inference_quant::QuantizeOntoGuard::default(),
            )?;
            return Ok(Self::Isq {
                method: quantized,
                act_dtype,
            });
        }

        Ok(Self::Dense(Linear::new(weight, bias_t)))
    }

    /// Moves a dense or INT8-scaled linear layer onto `dev` (used for layer-streamed GPU inference).
    pub(crate) fn to_device(&self, dev: &Device) -> Result<Self> {
        match self {
            Self::Dense(l) => {
                if l.weight().device().same_device(dev) {
                    return Ok(self.clone());
                }
                let w = l.weight().to_device(dev)?;
                let b = match l.bias() {
                    Some(b) => Some(b.to_device(dev)?),
                    None => None,
                };
                Ok(Self::Dense(Linear::new(w, b)))
            }
            Self::Int8Scaled {
                weight_u8,
                scale,
                bias,
                act_dtype,
                convrot_group,
            } => {
                if weight_u8.device().same_device(dev) {
                    return Ok(self.clone());
                }
                let b = match bias {
                    Some(b) => Some(b.to_device(dev)?),
                    None => None,
                };
                Ok(Self::Int8Scaled {
                    weight_u8: weight_u8.to_device(dev)?,
                    scale: scale.to_device(dev)?,
                    bias: b,
                    act_dtype: *act_dtype,
                    convrot_group: *convrot_group,
                })
            }
            Self::Isq { .. } => Ok(self.clone()),
        }
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(l) => {
                let target = l.weight().dtype();
                let x = if xs.dtype() == target {
                    xs.clone()
                } else {
                    xs.to_dtype(target)?
                };
                l.forward(&x)
            }
            Self::Int8Scaled {
                weight_u8,
                scale,
                bias,
                act_dtype,
                convrot_group,
            } => {
                let x = if xs.dtype() == *act_dtype {
                    xs.clone()
                } else {
                    xs.to_dtype(*act_dtype)?
                };
                let dims = x.dims();
                let (out_dim, _in_dim) = weight_u8.dims2()?;
                let (x2, out_dims) = if dims.len() == 2 {
                    (x, None)
                } else {
                    let last = dims[dims.len() - 1];
                    let lead: usize = dims[..dims.len() - 1].iter().product();
                    let mut od = dims[..dims.len() - 1].to_vec();
                    od.push(out_dim);
                    (x.reshape((lead, last))?, Some(od))
                };
                let x_rot = match convrot_group {
                    Some(gs) => apply_convrot_2d(&x2, *gs)?,
                    None => x2,
                };

                // Fast path on CUDA: native W8A8 INT8 Tensor Core GEMM (cuBLASLt IMMA)
                // with per-row dynamic activation quantization and fused BF16 epilogue.
                #[cfg(feature = "cuda")]
                if weight_u8.device().is_cuda()
                    && *act_dtype == DType::BF16
                    && _in_dim.is_multiple_of(4)
                    && out_dim.is_multiple_of(4)
                {
                    let (x_q, x_scale) =
                        inference_nn::cuda::dit::quant_bf16_to_int8_rowwise(&x_rot)?;
                    let y_i32 = inference_quant::cublaslt::int8_matmul_i32(&x_q, weight_u8)?;
                    let out2 = inference_nn::cuda::dit::dequant_i32_to_bf16(
                        &y_i32,
                        &x_scale,
                        scale,
                        bias.as_ref(),
                    )?;
                    return match out_dims {
                        Some(od) => out2.reshape(od),
                        None => Ok(out2),
                    };
                }

                // Fallback: dequantize per-layer on demand so peak VRAM stays at 1 byte/weight.
                #[cfg(feature = "cuda")]
                let w = if weight_u8.device().is_cuda() && *act_dtype == DType::BF16 {
                    inference_nn::cuda::dit::dequant_int8_bf16(weight_u8, scale)?
                } else {
                    u8_twos_complement_to_f32(weight_u8)?
                        .broadcast_mul(scale)?
                        .to_dtype(*act_dtype)?
                };
                #[cfg(not(feature = "cuda"))]
                let w = u8_twos_complement_to_f32(weight_u8)?
                    .broadcast_mul(scale)?
                    .to_dtype(*act_dtype)?;
                let out2 = x_rot.matmul(&w.t()?)?;
                let out = match out_dims {
                    Some(od) => out2.reshape(od)?,
                    None => out2,
                };
                match bias {
                    Some(b) => out.broadcast_add(&b.to_dtype(out.dtype())?),
                    None => Ok(out),
                }
            }
            Self::Isq { method, act_dtype } => {
                let x = if xs.dtype() == *act_dtype {
                    xs.clone()
                } else {
                    xs.to_dtype(*act_dtype)?
                };
                method.forward(&x)
            }
        }
    }

    pub fn out_features(&self) -> Result<usize> {
        match self {
            Self::Dense(l) => l.weight().dim(0),
            Self::Int8Scaled { weight_u8, .. } => weight_u8.dim(0),
            Self::Isq { .. } => Ok(0),
        }
    }
}

/// Converts raw two's-complement `i8` bytes stored in a `DType::U8` tensor to signed `f32`.
fn u8_twos_complement_to_f32(u: &Tensor) -> Result<Tensor> {
    let wf = u.to_dtype(DType::F32)?;
    let neg = wf.ge(128.0)?.to_dtype(DType::F32)?;
    wf - (neg * 256.0)?
}

/// Applies 3D convolution by decomposing over the temporal kernel dimension using 2D convs.
pub fn conv3d_ncdhw(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: (usize, usize, usize),
    padding: (usize, usize, usize),
) -> Result<Tensor> {
    let (b, _c_in, t_in, h_in, w_in) = x.dims5()?;
    let (c_out, _c_in_w, kt, kh, kw) = weight.dims5()?;
    let (st, sh, sw) = stride;
    let (pt, ph, pw) = padding;

    let x_padded = if pt > 0 {
        x.pad_with_zeros(2, pt, pt)?
    } else {
        x.clone()
    };
    let t_pad = t_in + 2 * pt;
    if t_pad < kt {
        inference_tensor::bail!("conv3d temporal dim {t_pad} < kernel {kt}");
    }
    let t_out = (t_pad - kt) / st + 1;
    let h_out = (h_in + 2 * ph - kh) / sh + 1;
    let w_out = (w_in + 2 * pw - kw) / sw + 1;

    let w_dtype = weight.dtype();
    let x_padded = if x_padded.dtype() == w_dtype {
        x_padded
    } else {
        x_padded.to_dtype(w_dtype)?
    };

    if ph != pw || sh != sw {
        inference_tensor::bail!("asymmetric spatial conv3d not supported");
    }

    let mut out_frames = Vec::with_capacity(t_out);
    for to in 0..t_out {
        let mut acc: Option<Tensor> = None;
        for k in 0..kt {
            let ti = to * st + k;
            let x_slice = x_padded.narrow(2, ti, 1)?.squeeze(2)?.contiguous()?;
            let w_slice = weight.narrow(2, k, 1)?.squeeze(2)?.contiguous()?;
            let y = x_slice.conv2d(&w_slice, ph, sh, 1, 1)?;
            acc = Some(match acc {
                None => y,
                Some(prev) => (prev + y)?,
            });
        }
        let frame = acc.expect("kt >= 1");
        out_frames.push(frame.unsqueeze(2)?);
    }
    let mut out = Tensor::cat(&out_frames, 2)?;
    debug_assert_eq!(out.dims(), &[b, c_out, t_out, h_out, w_out]);
    if let Some(b_t) = bias {
        let b_t = b_t.to_dtype(out.dtype())?.reshape((1, c_out, 1, 1, 1))?;
        out = out.broadcast_add(&b_t)?;
    }
    Ok(out)
}

/// Group normalization on 5D `(B, C, T, H, W)` or 4D `(B, C, H, W)` tensors in f32.
pub fn group_norm_nd(
    x: &Tensor,
    num_groups: usize,
    weight: &Tensor,
    bias: &Tensor,
    eps: f64,
) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let dims = x.dims().to_vec();
    let b = dims[0];
    let c = dims[1];
    let spatial: usize = dims[2..].iter().product();
    let g_size = c / num_groups;

    let xf = x
        .to_dtype(DType::F32)?
        .reshape((b, num_groups, g_size * spatial))?;
    let mean = xf.mean_keepdim(2)?;
    let centered = xf.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(2)?;
    let inv_std = (var + eps)?.sqrt()?.recip()?;
    let normed = centered.broadcast_mul(&inv_std)?.reshape((b, c, spatial))?;

    let w = weight.to_dtype(DType::F32)?.reshape((1, c, 1))?;
    let bi = bias.to_dtype(DType::F32)?.reshape((1, c, 1))?;
    normed
        .broadcast_mul(&w)?
        .broadcast_add(&bi)?
        .reshape(dims)?
        .to_dtype(orig_dtype)
}

/// Selects BF16 on CUDA, F32 on CPU/other devices.
pub fn preferred_dtype(device: &Device) -> DType {
    if device.is_cuda() {
        DType::BF16
    } else {
        DType::F32
    }
}
